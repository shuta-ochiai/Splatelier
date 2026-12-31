// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// SGM Aggregation (PocketGS Operator G).

import Foundation
import MLX
import Testing
@testable import Trainer

/// Bit-exact comparison of all 8 directions and their sum against a CPU reference (Hirschmüller 2008 eq. 13). W≠H
/// and 1-pixel-wide inputs catch mixed-up diagonal scan starts and lengths. The kernel
/// distributes depth indices across lanes, so K = 1 / 31 / 32 / 33 / 64 also check lane boundaries
/// and out-of-range slots.
@Test(arguments: [
    (7, 12, 6), (12, 7, 6), (1, 9, 6), (9, 1, 6),
    (5, 8, 1), (6, 9, 31), (9, 6, 32), (4, 7, 33), (8, 5, 64),
])
func sgmAllDirectionsMatchCPUReference(dimsHWK: (Int, Int, Int)) {
    let (h, w, k) = dimsHWK
    var rng = SystemRandomNumberGenerator()
    let costH = (0..<(h * w * k)).map { _ in Int32.random(in: 0...25, using: &rng) }
    let cost = MLXArray(costH, [h, w, k])
    let p1: Int32 = 2, p2: Int32 = 7
    let pen = SGMAggregation.Penalties(p1: p1, p2: p2)
    let steps: [(Int, Int)] = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (-1, 1), (1, -1)]
    var sum = [Int32](repeating: 0, count: h * w * k)
    for (dir, (dx, dy)) in steps.enumerated() {
        var ref = [Int32](repeating: 0, count: h * w * k)
        // Scan order: iterate dy/dx so the previous pixel (x-dx, y-dy) is finalized first.
        let ys = dy >= 0 ? Array(0..<h) : Array((0..<h).reversed())
        let xs = dx >= 0 ? Array(0..<w) : Array((0..<w).reversed())
        for y in ys {
            for x in xs {
                let px = x - dx, py = y - dy
                let base = (y * w + x) * k
                guard px >= 0, px < w, py >= 0, py < h else {
                    for d in 0..<k { ref[base + d] = costH[base + d] }
                    continue
                }
                let pb = (py * w + px) * k
                let prev = Array(ref[pb..<(pb + k)])
                let mn = prev.min()!
                for d in 0..<k {
                    var m = min(prev[d], mn + p2)
                    if d > 0 { m = min(m, prev[d - 1] + p1) }
                    if d < k - 1 { m = min(m, prev[d + 1] + p1) }
                    ref[base + d] = costH[base + d] + m - mn
                }
            }
        }
        for i in sum.indices { sum[i] += ref[i] }
        let got = SGMAggregation.aggregateSinglePath(costVolume: cost, direction: dir, penalties: pen)
        #expect(got.asArray(Int32.self) == ref, "direction \(dir) mismatch for H=\(h) W=\(w) K=\(k)")
    }
    #expect(SGMAggregation.aggregate(costVolume: cost, penalties: pen).asArray(Int32.self) == sum)
}
