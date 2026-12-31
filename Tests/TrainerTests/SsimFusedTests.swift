// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import MLX
import MLXRandom
import Testing
@testable import Trainer

/// The kernel gives the map of the MLX reference `SSIM.ssimMap`, over several 16-px tiles and at sizes that are not
/// multiples of 16: tile borders, their halo, partial tiles and the zero-padded image border.
@Test(arguments: [[24, 40, 3], [33, 17, 3], [64, 48, 3]])
func fusedSsimMatchesReference(shape: [Int]) throws {
    let (a, b) = seeded(7) {
        (MLXRandom.uniform(low: Float(0), high: Float(1), shape), MLXRandom.uniform(low: Float(0), high: Float(1), shape))
    }
    // The map is fp16.
    let diff = maxAbsDiff(try FusedSSIM().map(a, b), SSIM.ssimMap(a, b))
    #expect(diff < 1e-3, "map off by \(diff)")
}
