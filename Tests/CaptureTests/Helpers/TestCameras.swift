// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import MLX
import simd
@testable import Capture

/// Row-major world → camera matrix of a camera at `center` with the world → camera `rotation`.
func viewmat(_ rotation: simd_float3x3 = matrix_identity_float3x3, center: SIMD3<Float>) -> [Float] {
    let R = rotation.transpose, t = -(rotation * center)   // R's columns are the matrix's rows
    return [R[0].x, R[0].y, R[0].z, t.x, R[1].x, R[1].y, R[1].z, t.y, R[2].x, R[2].y, R[2].z, t.z, 0, 0, 0, 1]
}

/// A camera at `degrees` on a horizontal circle around the origin, looking at it.
func orbitViewmat(degrees: Float, radius: Float) -> [Float] {
    let a = degrees * .pi / 180, center = radius * SIMD3<Float>(cos(a), 0, sin(a))
    let z = simd_normalize(-center), x = simd_normalize(simd_cross(SIMD3<Float>(0, 1, 0), z))
    return viewmat(simd_float3x3(rows: [x, simd_cross(z, x), z]), center: center)
}

/// The world point in the camera's axes.
func toCamera(_ p: SIMD3<Float>, _ vm: [Float]) -> SIMD3<Float> {
    simd_float3x3(rows: [SIMD3(vm[0], vm[1], vm[2]), SIMD3(vm[4], vm[5], vm[6]), SIMD3(vm[8], vm[9], vm[10])]) * p
        + SIMD3(vm[3], vm[7], vm[11])
}

/// A frame without content, for tests that only read its pose.
func poseOnlyFrame(
    viewmat: [Float], intrinsics: (fx: Float, fy: Float, cx: Float, cy: Float) = (100, 100, 1, 1),
    width: Int = 2, height: Int = 2
) -> CapturedFrame {
    CapturedFrame(image: MLXArray.zeros([2, 2, 3]), viewmat: viewmat, intrinsics: intrinsics,
                  width: width, height: height, timestamp: 0)
}
