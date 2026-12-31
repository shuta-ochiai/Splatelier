// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// LoopClosureResolver: poses and points come from the anchors' latest transforms (ARKit updates them
// after the capture), and what was bound to an anchor that disappeared is dropped.
// ARKit-independent, so it runs on macOS.

import Foundation
import MLX
import simd
import Testing
@testable import Capture

private let kept = UUID(), moved = UUID(), removed = UUID()
/// `removed` has no transform any more.
private let transforms: [UUID: simd_float4x4] = {
    var turned = simd_float4x4(simd_quatf(angle: .pi / 2, axis: SIMD3(0, 1, 0)))
    turned.columns.3 = SIMD4(10, 0, 0, 1)
    return [kept: matrix_identity_float4x4, moved: turned]
}()

@Test
func loopClosureResolverUsesLatestAnchorTransforms() {
    let anchors = [moved, removed, kept, moved]
    let settings = CameraSettings(exposureDuration: 0.004, exposureOffset: 0)
    let captured = simd_float4x4(simd_quatf(angle: 1, axis: SIMD3(1, 0, 0)))
    let records = anchors.enumerated().map { i, anchor in
        LoopClosureResolver.Record(
            anchorID: anchor, image: MLXArray.zeros([2, 2, 3]), intrinsics: (fx: 100, fy: 100, cx: 1, cy: 1),
            width: 2, height: 2, timestamp: Double(i), cameraSettings: settings, captureCameraToWorld: captured)
    }
    let frames = LoopClosureResolver.resolve(records: records, anchorTransforms: transforms)
    #expect(frames.map(\.anchorIdentifier) == [moved, kept, moved])
    #expect(frames.map(\.timestamp) == [0, 2, 3])
    for frame in frames {
        #expect(frame.viewmat == PoseConversion.viewmat(fromCameraToWorld: transforms[frame.anchorIdentifier!]!))
        // The pose as streamed when the frame was taken stays beside it.
        #expect(frame.captureViewmat == PoseConversion.viewmat(fromCameraToWorld: captured))
        #expect(frame.cameraSettings == settings)
    }
    #expect(LoopClosureResolver.resolve(records: [], anchorTransforms: [:]).isEmpty)
}

@Test
func anchoredPointsFollowTheirAnchors() {
    let points = [(moved, SIMD3<Float>(1, 2, 3)), (kept, SIMD3(1, 2, 3)), (removed, .zero), (moved, SIMD3(0, 0, 1))]
        .map { LoopClosureResolver.AnchoredPoint(anchorID: $0.0, localPos: $0.1) }
    let world = LoopClosureResolver.projectAnchoredPoints(points, anchorTransforms: transforms)
    // A quarter turn about y takes (x, y, z) to (z, y, -x), then the anchor's 10 m along x.
    let expected = [SIMD3<Float>(13, 2, -1), SIMD3(1, 2, 3), SIMD3(11, 0, 0)]
    #expect(world.count == expected.count)
    #expect(zip(world, expected).allSatisfy { simd_distance($0, $1) < 1e-5 }, "\(world)")
}
