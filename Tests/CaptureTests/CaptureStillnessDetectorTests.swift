// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import Testing
import simd
@testable import Capture

private func pose(x: Float = 0, yaw: Float = 0) -> simd_float4x4 {
    var m = simd_float4x4(simd_quatf(angle: yaw, axis: SIMD3<Float>(0, 1, 0)))
    m.columns.3 = SIMD4<Float>(x, 0, 0, 1)
    return m
}

/// Feeds poses at 30 fps for `seconds` and returns the last result.
private func feed(_ detector: inout CaptureStillnessDetector, seconds: TimeInterval,
                  pose makePose: (Float) -> simd_float4x4 = { _ in pose() }) -> Bool {
    var still = false
    for t in stride(from: 0, through: seconds, by: 1.0 / 30) {
        still = detector.update(cameraToWorld: makePose(Float(t)), timestamp: t)
    }
    return still
}

/// Standing still is only reported after a while; sub-centimetre hand shake does not count as moving,
/// walking at 10 cm/s and turning in place at 10°/s (like the frame gate) do.
@Test
func stillnessDetectorTellsStandingFromMoving() {
    func still(after seconds: TimeInterval, _ pose: (Float) -> simd_float4x4) -> Bool {
        var detector = CaptureStillnessDetector()
        return feed(&detector, seconds: seconds, pose: pose)
    }
    #expect(!still(after: 1.5) { _ in pose() })
    #expect(still(after: 2.2) { _ in pose() })
    #expect(still(after: 3) { pose(x: 0.005 * sin($0 * 20)) })
    #expect(!still(after: 5) { pose(x: 0.1 * $0) })
    #expect(!still(after: 5) { pose(yaw: 0.17 * $0) })
}

/// The first movement clears it, and a reset starts the wait over.
@Test
func stillnessDetectorClears() {
    var detector = CaptureStillnessDetector()
    #expect(feed(&detector, seconds: 3))
    let moving = detector.update(cameraToWorld: pose(x: 0.05), timestamp: 3.1)
    #expect(!moving)

    #expect(feed(&detector, seconds: 3))
    detector.reset()
    let afterReset = [3.1, 4.0].map { detector.update(cameraToWorld: pose(), timestamp: $0) }
    #expect(afterReset == [false, false])
}
