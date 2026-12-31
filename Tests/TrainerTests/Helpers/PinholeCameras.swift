// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import simd
@testable import Trainer

/// Row-major world → camera matrix of a camera at `center` with the world → camera `rotation`.
func viewmat(_ rotation: simd_float3x3 = matrix_identity_float3x3, center: SIMD3<Float>) -> [Float] {
    let R = rotation.transpose, t = -(rotation * center)   // R's columns are the matrix's rows
    return [R[0].x, R[0].y, R[0].z, t.x, R[1].x, R[1].y, R[1].z, t.y, R[2].x, R[2].y, R[2].z, t.z, 0, 0, 0, 1]
}

func rotation(degrees: Float, axis: SIMD3<Float>) -> simd_float3x3 {
    simd_float3x3(simd_quatf(angle: degrees * .pi / 180, axis: simd_normalize(axis)))
}

/// The rotation part of a row-major viewmat.
func rotation(of vm: [Float]) -> simd_float3x3 {
    simd_float3x3(rows: [SIMD3(vm[0], vm[1], vm[2]), SIMD3(vm[4], vm[5], vm[6]), SIMD3(vm[8], vm[9], vm[10])])
}

/// Angle between two rotations in degrees.
func angleDegrees(_ a: simd_float3x3, _ b: simd_float3x3) -> Float {
    let trace = simd_dot(a[0], b[0]) + simd_dot(a[1], b[1]) + simd_dot(a[2], b[2])
    return acos(max(-1, min(1, (trace - 1) / 2))) * 180 / .pi
}

/// The world point in the camera's axes.
func toCamera(_ p: SIMD3<Float>, _ vm: [Float]) -> SIMD3<Float> {
    rotation(of: vm) * p + SIMD3(vm[3], vm[7], vm[11])
}

/// Pinhole projection of a world point; nil behind the camera.
func project(_ p: SIMD3<Float>, _ vm: [Float], _ k: Intrinsics) -> SIMD2<Float>? {
    let c = toCamera(p, vm)
    return c.z > 1e-3 ? SIMD2(k.fx * c.x / c.z + k.cx, k.fy * c.y / c.z + k.cy) : nil
}

/// Every camera's exact view of every point.
func observations(of points: [SIMD3<Float>], from viewmats: [[Float]], _ k: Intrinsics)
    -> [BundleAdjustment.Observation] {
    viewmats.enumerated().flatMap { c, vm in
        points.enumerated().compactMap { j, p in
            project(p, vm, k).map { .init(cameraIndex: c, pointIndex: j, pixel: $0) }
        }
    }
}

/// `count` points on a circle of `radius` around the z axis, at three depths from `z` in steps of 0.5.
func ringOfPoints(_ count: Int, radius: Float, z: Float = 3) -> [SIMD3<Float>] {
    (0..<count).map {
        let angle = Float($0) / Float(count) * 2 * .pi
        return SIMD3(radius * cos(angle), radius * sin(angle), z + Float($0 % 3) * 0.5)
    }
}
