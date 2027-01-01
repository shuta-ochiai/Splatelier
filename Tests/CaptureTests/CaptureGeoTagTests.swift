// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import simd
import Testing
@testable import Capture

/// A level camera looking at azimuth `a` (degrees clockwise from the world's -Z).
private func worldForward(_ a: Float) -> SIMD3<Float> {
    SIMD3(sin(a * .pi / 180), 0, -cos(a * .pi / 180))
}

/// A level camera looking at azimuth `a` from true north, as (north, west, up).
private func trueForward(_ a: Float) -> SIMD3<Float> {
    SIMD3(cos(a * .pi / 180), -sin(a * .pi / 180), 0)
}

@Test func headingSampleIsTheAzimuthOfWorldMinusZ() throws {
    // The camera is 30° clockwise of -Z in the world and looks east (90°): -Z points at 60°.
    let h = try #require(CaptureGeoTag.headingSample(worldForward: worldForward(30), trueForward: trueForward(90)))
    #expect(abs(h - 60) < 1e-3)
}

@Test func headingSampleRejectsVerticalAndMismatchedViews() {
    #expect(CaptureGeoTag.headingSample(worldForward: SIMD3(0, -1, 0), trueForward: SIMD3(0, 0, -1)) == nil)
    #expect(CaptureGeoTag.headingSample(worldForward: SIMD3(0, -0.5, -1), trueForward: SIMD3(1, 0, 0)) == nil)
}

@Test func meanHeadingWrapsAroundNorthAndDropsOutliers() throws {
    let samples = [Double](repeating: 358, count: 10) + [Double](repeating: 2, count: 10) + [120, 130]
    let mean = try #require(CaptureGeoTag.meanHeading(samples))
    #expect(abs(remainder(mean.degrees, 360)) < 1e-6)
    #expect(abs(mean.spread - 2) < 0.01)
    #expect(mean.count == 20)
}

@Test func meanHeadingNeedsEnoughAgreeingSamples() {
    #expect(CaptureGeoTag.meanHeading([10, 11]) == nil)
    let opposite = [Double](repeating: 0, count: 10) + [Double](repeating: 180, count: 10)
    #expect(CaptureGeoTag.meanHeading(opposite) == nil)
}

@Test func tagMovesTheBestFixToTheOrigin() throws {
    // -Z points east, and the camera was 100 m along -Z: 100 m east of the origin.
    let fix = { (accuracy: Double, latitude: Double) in
        CaptureGeoTag.Fix(latitude: latitude, longitude: 139, altitude: 12, horizontalAccuracy: accuracy,
                          verticalAccuracy: 3, cameraPosition: SIMD3(0, 2, -100))
    }
    let tag = try #require(CaptureGeoTag.make(
        fixes: [fix(50, 10), fix(5, 35)], headingSamples: [Double](repeating: 90, count: 10),
        capturedAt: Date(timeIntervalSince1970: 0)))
    #expect(abs(tag.latitude - 35) < 1e-7)
    #expect(abs((139 - tag.longitude) * 111_320 * cos(35 * .pi / 180) - 100) < 0.01)
    #expect(tag.altitude == 10)
    #expect(tag.horizontalAccuracy == 5)
}

@Test func sidecarRoundTripsWithAxesPerFile() throws {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }
    let model = dir.appendingPathComponent("capture_1.ply")
    let tag = CaptureGeoTag(latitude: 35, longitude: 139, altitude: nil, horizontalAccuracy: 5,
                            verticalAccuracy: nil, headingDegrees: 12, headingSpreadDegrees: 3,
                            headingSampleCount: 40, capturedAt: Date(timeIntervalSince1970: 1_000))
    try CaptureGeoSidecar.write(tag, files: ["capture_1.ply"], to: CaptureGeoSidecar.url(for: model))
    #expect(CaptureGeoSidecar.url(for: model).lastPathComponent == "capture_1.geo.json")
    #expect(CaptureGeoSidecar.load(for: model) == tag)
    #expect(CaptureGeoSidecar.Axes.of(file: "a.compressed.ply").up == [0, -1, 0])
    #expect(CaptureGeoSidecar.Axes.of(file: "a.spz").headingAxis == [0, 0, 1])
    #expect(CaptureGeoSidecar.Axes.of(file: "a.glb").up == [0, 1, 0])
}
