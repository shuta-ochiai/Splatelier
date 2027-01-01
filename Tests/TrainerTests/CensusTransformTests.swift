// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Census Transform (PocketGS Operator G). Bit layout follows slang/census_transform.slang
// (LSB-first, row-major, bit = pixel >= mean).

import MLX
import Testing
@testable import Trainer

/// The transform against its definition (CMCT, Fife & Archibald 2013: all 25 pixels compared with their mean),
/// on an image of five levels (many ties) and a uniform one. The border is replicated.
@Test
func censusMatchesItsDefinition() {
    let w = 11, h = 9
    var rng = TestLCG(seed: 3)
    let fiveLevels = (0..<(w * h)).map { _ in (rng.next() * 4).rounded() / 4 }
    for image in [fiveLevels, [Float](repeating: 0.5, count: w * h)] {
        var expected: [Int32] = []
        for y in 0..<h {
            for x in 0..<w {
                var window: [Float] = []
                for dy in -2...2 {
                    for dx in -2...2 {
                        window.append(image[min(max(y + dy, 0), h - 1) * w + min(max(x + dx, 0), w - 1)])
                    }
                }
                let mean = window.reduce(0, +) * (1.0 / 25)
                expected.append(window.enumerated().reduce(0) { $0 | ($1.element >= mean ? 1 << Int32($1.offset) : 0) })
            }
        }
        let luma = MLXArray(image, [h, w])
        #expect(CensusTransform.compute(luma: luma).asArray(Int32.self) == expected)
    }
}

/// `rgbToLuma` coefficients (R 0.299, G 0.587, B 0.114).
@Test
func rgbToLumaCoefficients() {
    let rgb = MLXArray([Float(1), 0, 0, 0, 1, 0, 0, 0, 1, 0.5, 0.5, 0.5], [1, 4, 3])
    let luma = CensusTransform.rgbToLuma(rgb).asArray(Float.self)
    #expect(zip(luma, [0.299, 0.587, 0.114, 0.5]).allSatisfy { abs($0 - $1) < 1e-5 }, "\(luma)")
}
