// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// How far the view may go: worked out from the capture's cameras and what stands in front of them,
// and applied without hard stops.

import Foundation
import Testing
import simd
@testable import SplatViewerKit

private let degree: Float = .pi / 180
private let noTurn = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)

/// The view from `azimuth` and `elevation` (degrees) at the origin, 2 m away.
private func view(_ azimuth: Float, _ elevation: Float = 10) -> SplatViewerOrbit {
    SplatViewerOrbit(azimuth: azimuth * degree, elevation: elevation * degree, distance: 2, center: .zero)
}

/// Photos of the origin from these directions, in a scene that `upright` stands upright.
private func cameras(_ azimuths: [Float], upright: simd_quatf = noTurn) -> [SplatViewerCaptureCameras.Camera] {
    azimuths.flatMap { azimuth in
        [Float(0), 20].map { elevation in
            let v = view(azimuth, elevation)
            let camera = SplatViewerCamera(
                azimuth: v.azimuth, elevation: v.elevation, distance: 2, center: .zero, fovyRadians: 1, aspect: 1,
                sceneRotation: upright)
            return .init(eye: camera.eye, forward: camera.forward)
        }
    }
}

private func estimate(
    _ azimuths: [Float], opening: SplatViewerOrbit = view(0), upright: simd_quatf = noTurn,
    hidden: @escaping SplatViewerRangeEstimate.HiddenShare = { _, _ in 0 }
) throws -> SplatViewerRange {
    try #require(SplatViewerRangeEstimate.estimate(
        cameras: cameras(azimuths, upright: upright), opening: opening, upright: upright, hiddenShare: hidden))
}

private let arc = Array(stride(from: Float(-50), through: 30, by: 5))

@Test func aCaptureFromAllAroundHasNoSidewaysLimit() throws {
    let range = try estimate(Array(stride(from: Float(0), to: 360, by: 10)))
    #expect(range.azimuth == nil)
    #expect(range.elevation.upperBound < 1.5)
}

/// Every photo's direction and the opening view are inside, the far side is not, and the file's axes
/// don't matter.
@Test(arguments: [noTurn, SplatViewerFileAxes.halfTurnZ])
func aOneSidedCaptureHoldsItsPhotos(upright: simd_quatf) throws {
    let range = try estimate(arc, upright: upright)
    let sideways = try #require(range.azimuth)
    for azimuth in arc {
        #expect(sideways.contains(azimuth * degree))
    }
    #expect(range.including(view(0)) == range)
    #expect(range.elevation.contains(0) && range.elevation.contains(20 * degree))
    #expect(sideways.lowerBound > -100 * degree && sideways.upperBound < 80 * degree)
    // The photos were taken from 2 m.
    #expect(range.distance.contains(5.9) && !range.distance.contains(6.1))
}

/// An opening view from a height where no other photo was taken doesn't narrow the sides.
@Test func aSteepOpeningViewKeepsTheSides() throws {
    let range = try estimate(arc, opening: view(0, 75)), sideways = try #require(range.azimuth)
    #expect(sideways.contains(-50 * degree) && range.elevation.contains(75 * degree))
}

/// Something opaque close to the camera ends the range before it; haze too thin to hide anything
/// doesn't.
@Test(arguments: [(opacity: Float(0.95), ends: true), (opacity: 0.1, ends: false)])
func theRangeEndsWhereSomethingHidesThePicture(opacity: Float, ends: Bool) throws {
    // A ball of splats between the origin and the camera at 45 degrees.
    let camera = SplatViewerCamera(
        azimuth: 45 * degree, elevation: 10 * degree, distance: 1.5, center: .zero, fovyRadians: 1, aspect: 1)
    let variance = SIMD3<Float>(repeating: 0.04)
    let splats = SplatViewerNearSplats(
        [.init(position: camera.eye, upper: SIMD3(variance.x, 0, 0), lower: SIMD3(variance.y, 0, variance.z), opacity: opacity)],
        center: .zero, radius: 3)
    let range = try estimate(arc) { splats.hiddenShare(from: $0, before: $1) }
    let open = try #require(estimate(arc).azimuth), sideways = try #require(range.azimuth)
    #expect(sideways.lowerBound == open.lowerBound)
    #expect((sideways.upperBound < 45 * degree) == ends)
    #expect(sideways.contains(0))
}

/// A drag past the edge gets harder but is never stopped, and the view comes back to the edge.
@Test func aDragPastTheEdgeComesBackToIt() throws {
    let range = try estimate(arc), edge = try #require(range.azimuth).upperBound
    var v = view(0), steps: [Float] = []
    for _ in 0..<40 {
        let next = range.turned(v, azimuth: 0.1, elevation: 0)
        steps.append(next.azimuth - v.azimuth)
        v = next
    }
    #expect(abs(steps[0] - 0.1) < 1e-5)
    #expect(v.azimuth > edge + 0.5)
    #expect(steps.last! > 0 && steps.last! < 0.05)
    v.distance = range.zoomed(range.distance.lowerBound, by: 1.5)
    #expect(v.distance < range.distance.lowerBound)
    for _ in 0..<120 { v = range.settled(v, seconds: 1 / 60) }
    #expect(v.azimuth == edge)
    #expect(v.distance == range.distance.lowerBound)
    #expect(v.elevation == view(0).elevation)
}

@MainActor private func settle(_ model: SplatViewerModel) {
    for _ in 0..<120 { model.settle(seconds: 1 / 60) }
}

/// A tool turns the view freely, and closing it doesn't pull the view back.
@MainActor @Test func toolsMoveFreely() throws {
    let model = SplatViewerModel()
    model.setRange(try estimate(arc))
    model.isCropping = true
    model.turn(azimuth: 2.5, elevation: 0)
    #expect(model.azimuth == 2.5)
    model.isCropping = false
    settle(model)
    #expect(model.azimuth == 2.5)
    // Back inside, the range counts again.
    model.turn(azimuth: -2.5, elevation: 0)
    settle(model)
    model.holds = [.turn]
    model.turn(azimuth: 2.5, elevation: 0)
    settle(model)
    let held = model.azimuth
    #expect(held > 1.5)
    model.holds = []
    settle(model)
    #expect(model.azimuth < held - 0.5)
}

/// Without the capture's cameras everything moves as far as it is dragged and stays there.
@MainActor @Test func withoutCamerasTheViewIsFree() {
    #expect(SplatViewerRangeEstimate.estimate(
        cameras: [], opening: view(0), upright: noTurn, hiddenShare: { _, _ in 0 }) == nil)
    let model = SplatViewerModel()
    model.setRange(nil)
    model.turn(azimuth: 9, elevation: 4)
    model.zoom(by: 1000)
    model.center = SIMD3(50, 0, 0)
    settle(model)
    #expect(model.azimuth == 9 && model.elevation == 1.5)
    #expect(model.distance == 0.05 && model.center == SIMD3(50, 0, 0))
}
