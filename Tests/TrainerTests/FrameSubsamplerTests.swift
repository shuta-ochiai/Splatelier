// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Frame selection (PocketGS Operator G, Sec. III-A 1).

import MLX
import Testing
@testable import Trainer

/// C = -Rᵀt from a row-major w2c `[R | t]`. 90° about z (R = [[0,-1,0],[1,0,0],[0,0,1]]) and t =
/// (1, 0, 3) give Rᵀt = (0, -1, 3), so C = (0, 1, -3).
@Test
func cameraCenterRotated() {
    let c = FrameSubsampler.cameraCenter(viewmat: [0, -1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 3, 0, 0, 0, 1])
    #expect(c == SIMD3(0, 1, -3))
}

/// A high-frequency checker is sharp; a smooth linear ramp is dull.
@Test
func sharpnessScoreCheckerHigherThanBlur() {
    let size = 32
    func score(_ value: (Int, Int) -> Float) -> Float {
        let pixels = (0..<(size * size)).flatMap { [Float](repeating: value($0 % size, $0 / size), count: 3) }
        return FrameSubsampler.sharpnessScore(rgb: MLXArray(pixels, [size, size, 3]), stride: 1)
    }
    let sharp = score { x, y in (x + y) % 2 == 0 ? 1 : 0 }
    let dull = score { x, _ in Float(x) / Float(size) }
    #expect(sharp > 0.3 && dull < 0.1, "checker \(sharp), ramp \(dull)")
}

/// `selectFrames` keeps the first frame and then every one at least τ_d from the last one kept
/// (not from the previous frame: steps of 0.03 m add up).
@Test
func selectFramesByDistanceFromTheLastKept() {
    func select(x: [Float]) -> [Int] {
        FrameSubsampler.selectFrames(viewmats: x.map { viewmat(center: SIMD3($0, 0, 0)) }, tauD: 0.05)
    }
    #expect(select(x: (0..<10).map { Float($0) * 0.03 }) == [0, 2, 4, 6, 8])
    #expect(select(x: [0, 0.01, 0.10, 0.11, 0.20, 0.21, 0.30, 0.31]) == [0, 2, 4, 6])
    #expect(select(x: [0]) == [0])
    #expect(select(x: []) == [])
}
