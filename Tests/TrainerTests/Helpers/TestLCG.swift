// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import MLX

/// Deterministic uniform random numbers for tests (Numerical Recipes LCG). Values in [0, 1].
struct TestLCG {
    var state: UInt32

    init(seed: UInt32) { state = seed }

    mutating func next() -> Float {
        state = state &* 1664525 &+ 1013904223
        return Float(state) / Float(UInt32.max)
    }
}

/// `[height, width]` luma of independent random pixels.
func randomTexture(width: Int, height: Int, seed: UInt32) -> MLXArray {
    var rng = TestLCG(seed: seed)
    return MLXArray((0..<(width * height)).map { _ in rng.next() }, [height, width])
}

/// 64-bit version with 24 random bits per value, for scenes of thousands of points.
struct TestLCG64 {
    var state: UInt64

    init(seed: UInt64) { state = seed }

    /// Uniform in [0, 1).
    mutating func next() -> Float {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return Float(state >> 40) / Float(1 << 24)
    }

    mutating func uniform(_ lo: Float, _ hi: Float) -> Float { lo + (hi - lo) * next() }

    /// Standard normal (Box-Muller).
    mutating func gauss() -> Float {
        let u = max(next(), 1e-7), v = next()
        return (-2 * log(u)).squareRoot() * cos(2 * .pi * v)
    }

    /// Each component uniform in [-1, 1).
    mutating func vector() -> SIMD3<Float> { SIMD3(uniform(-1, 1), uniform(-1, 1), uniform(-1, 1)) }
    mutating func gaussVector() -> SIMD3<Float> { SIMD3(gauss(), gauss(), gauss()) }
}
