// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import MLX
import MLXRandom
import Testing
@testable import Trainer

// The MLX SSIM: known values, monotonicity, and its autograd against central differences. It is the
// reference for the fused kernels (SsimFusedTests).

private func randomImage(_ shape: [Int]) -> MLXArray { MLXRandom.normal(shape) * 0.2 + 0.5 }

@Test
func ssimOfConstantImagesMatchesLuminanceTerm() throws {
    // Between two constant images the local variance and covariance are 0, so the
    // contrast/structure terms are 1 and SSIM equals the luminance term (2·c1·c2 + C1) / (c1² + c2²
    // + C1).
    let shape = [24, 24, 3], c1v: Float = 0.5, c2v: Float = 0.6
    let map = SSIM.ssimMap(MLXArray.ones(shape) * c1v, MLXArray.ones(shape) * c2v)
    // The center pixel's window lies inside the image and is unaffected by the zero-pad border.
    let center = map[0, 12, 12, 0].item(Float.self)

    let bigC1: Float = 0.01 * 0.01
    let expected = (2 * c1v * c2v + bigC1) / (c1v * c1v + c2v * c2v + bigC1)
    // Tolerance 1e-3: in float32 the near-zero local variance suffers cancellation between ~c²
    // terms and is divided by a small C2, so it is off by ~2e-4.
    #expect(abs(center - expected) < 1e-3)
}

@Test
func ssimIsOneForTheSameImageAndDecreasesWithNoise() {
    seeded(3) {
        let x = randomImage([24, 24, 3]), noise = MLXRandom.normal([24, 24, 3])
        let same = SSIM.ssim(x, x).item(Float.self)
        let small = SSIM.ssim(x, x + noise * 0.02).item(Float.self)
        let large = SSIM.ssim(x, x + noise * 0.2).item(Float.self)
        #expect(abs(same - 1) < 1e-4)
        #expect(large < small && small < 1, "small noise \(small), large noise \(large)")
    }
}

@Test
func ssimGradientMatchesFiniteDifferences() throws {
    let (x, target) = seeded(7) { (randomImage([10, 10, 3]), randomImage([10, 10, 3])) }
    // D-SSIM loss differentiated by the trainer = 1 - SSIM.
    let loss: (MLXArray) -> MLXArray = { 1 - SSIM.ssim($0, target, windowSize: 5) }
    expectGradient("SSIM", grad(loss)(x), at: x) {
        loss($0).item(Float.self)
    }
}
