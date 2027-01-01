// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// MetalSplatter, Copyright (c) 2026 Sean Cier (MIT, see LICENSE). Local patches (AGPL-3.0-only, see VENDORED.md):
// Copyright 2026 Splatelier contributors.

import Foundation
import Metal
import simd
import SplatIO

#if arch(x86_64)
#warning("x86_64 targets are unsupported by MetalSplatter and will fail at runtime. MetalSplatter builds on x86_64 only because Xcode builds Swift Packages as universal binaries and provides no way to override this. When Swift supports Float16 on x86_64, this may be revisited.")
public typealias Float16 = Float
#endif

struct PackedHalf3 {
    var x: Float16
    var y: Float16
    var z: Float16
}

struct PackedRGBHalf4 {
    var r: Float16
    var g: Float16
    var b: Float16
    var a: Float16
}

// Keep in sync with Shaders.metal : Splat
public struct EncodedSplatPoint {
    var position: MTLPackedFloat3
    var colorSH0: PackedRGBHalf4 // sh0 color + opacity
    var covA: PackedHalf3
    var covB: PackedHalf3
}

// MARK: - Splat Conversion

extension EncodedSplatPoint {
    public init(_ splat: SplatPoint) {
        self.init(position: splat.position,
                  colorSH0: splat.color.sh0,
                  opacity: splat.opacity.asLinearFloat,
                  scale: splat.scale.asLinearFloat,
                  rotation: splat.rotation.normalized)
    }

    /// Creates a splat with explicit raw SH0 coefficients.
    /// - Parameters:
    ///   - position: World-space position
    ///   - colorSH0: SH degree-0 coefficients (NOT sRGB color; use `SplatPoint.Color.sh0` to convert)
    ///   - opacity: Linear opacity (0-1)
    ///   - scale: Linear scale
    ///   - rotation: Rotation quaternion
    public init(position: SIMD3<Float>,
                colorSH0: SIMD3<Float>,
                opacity: Float,
                scale: SIMD3<Float>,
                rotation: simd_quatf) {
        let transform = simd_float3x3(rotation) * simd_float3x3(diagonal: scale)
        let cov3D = transform * transform.transpose
        self.init(position: MTLPackedFloat3Make(position.x, position.y, position.z),
                  colorSH0: PackedRGBHalf4(r: Float16(colorSH0.x), g: Float16(colorSH0.y), b: Float16(colorSH0.z), a: Float16(opacity)),
                  covA: PackedHalf3(x: Float16(cov3D[0, 0]), y: Float16(cov3D[0, 1]), z: Float16(cov3D[0, 2])),
                  covB: PackedHalf3(x: Float16(cov3D[1, 1]), y: Float16(cov3D[1, 2]), z: Float16(cov3D[2, 2])))
    }
}

// MARK: - Read access

// LOCAL PATCH (see VENDORED.md): read the stored geometry back on the CPU (picking in a viewer).
extension EncodedSplatPoint {
    /// World-space position.
    public var worldPosition: SIMD3<Float> {
        SIMD3(position.x, position.y, position.z)
    }

    /// Linear opacity (0-1).
    public var linearOpacity: Float {
        Float(colorSH0.a)
    }

    /// The 3D covariance as stored (half precision): (xx, xy, xz) and (yy, yz, zz).
    public var covariance: (upper: SIMD3<Float>, lower: SIMD3<Float>) {
        (SIMD3(Float(covA.x), Float(covA.y), Float(covA.z)),
         SIMD3(Float(covB.x), Float(covB.y), Float(covB.z)))
    }
}

// MARK: - Deprecated

@available(*, deprecated, renamed: "EncodedSplatPoint")
public typealias EncodedSplat = EncodedSplatPoint
