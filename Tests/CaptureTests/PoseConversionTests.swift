// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// PoseConversion (ARKit ↔ trainer coordinate conventions). ARKit / MLX-independent.
// ARKit's camera is OpenGL's (+Y up, +Z toward the user), the trainer's OpenCV's (+Y down, +Z
// forward).

import Foundation
import simd
import Testing
import Trainer
@testable import Capture

/// A point at (x, y, z) in the ARKit camera's axes is at (x, -y, -z) in the trainer camera's, so
/// what is in front of the camera has a positive z (otherwise project_to_screen culls every splat
/// and training becomes a no-op). Checked at the origin and for random poses, from either direction
/// of ARKit's pose, and back.
@Test
func poseConversionFlipsTheCameraAxes() {
    var rng = SplitMix64(seed: 3)
    func random(_ range: ClosedRange<Float>) -> Float { .random(in: range, using: &rng) }
    var poses = [matrix_identity_float4x4]
    for _ in 0..<20 {
        let axis = simd_normalize(SIMD3(random(-1...1), random(-1...1), random(-1...1)))
        var pose = simd_float4x4(simd_quatf(angle: random(-3...3), axis: axis))
        pose.columns.3 = SIMD4(random(-3...3), random(-3...3), random(-3...3), 1)
        poses.append(pose)
    }
    for c2w in poses {
        let vm = PoseConversion.viewmat(fromCameraToWorld: c2w)
        for p in [SIMD3<Float>(0, 0, -5), SIMD3(1, 2, -3)] {
            let world = c2w * SIMD4(p, 1)
            #expect(simd_distance(toCamera(SIMD3(world.x, world.y, world.z), vm), SIMD3(p.x, -p.y, -p.z)) < 1e-5)
        }
        #expect(zip(vm[12...], [0, 0, 0, 1]).allSatisfy { abs($0 - $1) < 1e-6 })
        #expect(zip(PoseConversion.viewmat(fromWorldToCamera: c2w.inverse), vm).allSatisfy { abs($0 - $1) < 1e-5 })
        let back = PoseConversion.cameraToWorld(fromViewmat: vm)
        #expect((0..<4).allSatisfy { simd_distance(back[$0], c2w[$0]) < 1e-5 })
    }
}

/// Each axis scales by its own ratio.
@Test
func intrinsicsScaling() {
    let k = PoseConversion.scaledIntrinsics(
        fx: 1500, fy: 1600, cx: 960, cy: 720, originalWidth: 1920, originalHeight: 1440, scaledWidth: 960, scaledHeight: 360)
    #expect(k.0 == 750 && k.1 == 400 && k.2 == 480 && k.3 == 180)
}
