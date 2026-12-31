// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import MLX
import Testing
@testable import Trainer

/// Shrinking by 1/2 and 2/3 is the exact area average up to float rounding, for uint8 (scaled to
/// [0, 1]) and float input, with the edges that do not divide evenly cropped. The earlier float32
/// matmul formulation was off by up to ~1e-3 on the GPU.
@Test(arguments: [(1, 2), (2, 3)])
func areaResamplingMatchesExactAreaAverage(num: Int, den: Int) {
    let h = 31, w = 44
    var rng = TestLCG(seed: 5)
    let px = (0..<(h * w * 3)).map { _ in UInt8(rng.next() * 255) }
    let outH = h / den * num, outW = w / den * num
    let cell = Double(den) / Double(num)
    /// Share of output pixel `j` that input pixel `i` covers.
    func weight(_ i: Int, _ j: Int) -> Double {
        max(0, min(Double(i + 1), Double(j + 1) * cell) - max(Double(i), Double(j) * cell)) / cell
    }
    var exact: [Double] = []
    for y in 0..<outH { for x in 0..<outW { for ch in 0..<3 {
        var sum = 0.0
        for i in Int(Double(y) * cell)..<Int((Double(y + 1) * cell).rounded(.up)) {
            for j in Int(Double(x) * cell)..<Int((Double(x + 1) * cell).rounded(.up)) {
                sum += weight(i, y) * weight(j, x) * Double(px[(i * w + j) * 3 + ch])
            }
        }
        exact.append(sum / 255)
    } } }
    let bytes = MLXArray(px, [h, w, 3])
    for image in [bytes, bytes.asType(.float32) / 255.0] {
        let out = AreaResampling.resample(image, num: num, den: den)
        #expect(out.shape == [outH, outW, 3])
        let error = zip(out.asArray(Float.self), exact).map { abs(Double($0) - $1) }.max()!
        #expect(error < 1e-6, "\(image.dtype): max error vs exact area average \(error)")
    }
}
