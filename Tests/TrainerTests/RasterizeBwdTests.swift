// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import MLX
import MLXRandom
import Testing
@testable import Trainer

@Test
func rasterizeBwdMatchesFiniteDifferences() throws {
    let scene = RasterScene.twoOverlapping()
    let cotangents = scene.randomCotangents(seed: 42)
    scene.expectGradients(try scene.backward(cotangents), cotangents)
}

/// `rasterize_bwd_coop` (SIMD-group cooperative reduction) gives the gradients of the per-pixel
/// backward with multiple tiles, many splats and deep fragment lists (including partial warps, tile
/// borders and culls).
@Test
func rasterizeBwdCoopMatchesPerPixel() throws {
    let dim = 64, n = 3000, radius: Float = 3
    let scene = seeded(99) {
        func uniform(_ range: ClosedRange<Float>, _ count: Int) -> [Float] {
            MLXRandom.uniform(low: range.lowerBound, high: range.upperBound, [count]).asArray(Float.self)
        }
        let inv = 1 / (radius * radius)
        return RasterScene(
            width: dim, height: dim, means2d: uniform(0...Float(dim), n * 2),
            conics: (0..<n).flatMap { [inv, $0 % 2 == 0 ? 0 : 0.2 * inv, inv] },
            colors: uniform(0...1, n * 3), opacities: uniform(0.3...0.95, n),
            radii: [Int32](repeating: 9, count: n * 2), depths: uniform(0.5...6, n),
            background: [0.05, 0.1, 0.15])
    }
    let cotangents = scene.randomCotangents(seed: 5)
    let perPixel = try scene.backward(cotangents)
    let coop = try scene.backward(cotangents, kernel: "rasterize_bwd_coop")
    for (k, name) in ["means2d", "conics", "colors", "opacities"].enumerated() {
        // The atomic additions run in another order, so compare with a tolerance.
        let worst = zip(perPixel[k].asArray(Float.self), coop[k].asArray(Float.self))
            .map { abs($0 - $1) / max(abs($0), abs($1), 1e-4) }.max()!
        #expect(worst < 2e-3, "\(name) differs by \(worst)")
    }
}
