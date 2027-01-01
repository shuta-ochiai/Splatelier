// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import MLX
import MLXRandom
import Testing
@testable import Trainer

// shN holds R rest bands per Gaussian (R = 3, 8 or 15 for degree 1, 2 or 3); the kernel gets
// (degree, R) in degree_buf. The reference (referenceShEvalDeg3) takes all 16 bands and ignores
// the ones above `degree`, so bands past R never matter as long as degree ≤ the degree R holds.

/// Rest bands for each foreground SH degree the model can carry.
private let restBandsByDegree = [1: 3, 2: 8, 3: 15]

private struct ShInputs {
    let n: Int, rest: Int
    let dirs: MLXArray     // [n, 3]
    let coeffs: MLXArray   // [n, 16, 3]
    var radii: MLXArray    // [n * 2]; 0 marks a culled splat

    init(seed: UInt64, n: Int, rest: Int) {
        (self.n, self.rest) = (n, rest)
        radii = MLXArray([Int32](repeating: 1, count: n * 2))
        (dirs, coeffs) = seeded(seed) {
            // Directions away from the origin so rsqrt is stable; small coefficients keep the color
            // (+0.5) above the clamp threshold.
            (MLXRandom.normal([n, 3]) * 1.5 + 0.4, MLXRandom.normal([n, 16, 3]) * 0.05)
        }
    }

    func color(degree: Int) throws -> MLXArray {
        // sh0 is band 0, shN bands 1...R.
        let buffers = [dirs, coeffs[0..., 0], coeffs[0..., 1...rest].reshaped([-1]),
                       MLXArray([Int32(degree), Int32(rest)]), MLXArray([Int32(n)]), radii]
        return try runSlang("sh_eval_deg3_fwd", buffers, items: n, group: 64, widths: [3])[0]
    }

    /// The kernel evaluates in fp32 and stores in half, so the reference is rounded to fp16 too
    /// (1e-3 tolerates rounding boundaries yet catches SH formula bugs (>>1e-2)).
    func expectColorMatchesReference(degree: Int) throws {
        let reference = referenceShEvalDeg3(degree: degree, dirs: dirs, coeffs: coeffs).asType(.float16)
        let diff = maxAbsDiff(try color(degree: degree), reference)
        #expect(diff < 1e-3, "degree \(degree) with \(rest) rest bands is off by \(diff)")
    }
}

/// The active degree can be below what shN holds.
@Test(arguments: [1, 2, 3])
func shEvalForwardMatchesMLXReference(held: Int) throws {
    let inputs = ShInputs(seed: 5, n: 6, rest: restBandsByDegree[held]!)
    for degree in 0...held { try inputs.expectColorMatchesReference(degree: degree) }
}

/// #0 visible, #1 culled (radii 0): #1's color is 0, #0 matches the no-cull result.
@Test(arguments: [1, 3])
func shEvalSkipsCulledGaussians(degree: Int) throws {
    let all = ShInputs(seed: 9, n: 2, rest: restBandsByDegree[degree]!)
    var culled = all
    culled.radii = MLXArray([Int32(1), 1, 0, 0])

    let color = try culled.color(degree: degree)
    #expect(maxAbsDiff(color[0], try all.color(degree: degree)[0]) < 1e-5)
    #expect(color[1].asArray(Float.self).allSatisfy { $0 == 0 })
}
