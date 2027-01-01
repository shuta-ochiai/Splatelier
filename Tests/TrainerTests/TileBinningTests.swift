// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import MLX
import MLXRandom
import Testing
@testable import Trainer

/// Random projected Gaussians as project_to_screen makes them: cov2d + 0.3 dilation, float inverse,
/// radii = opacity-dependent extent × sqrt(cov diagonal). A quarter are needles, some lie past the
/// image's edges, and every tenth is behind the camera.
private struct ScreenSplats {
    let width, height: Int
    var means: [SIMD2<Float>] = []
    var conics: [SIMD3<Float>] = []
    var opacities: [Float] = []
    var radii: [SIMD2<Int32>] = []
    var depths: [Float] = []
    var count: Int { opacities.count }

    init(count: Int, width: Int, height: Int, maxSigma: Float, seed: UInt64) {
        (self.width, self.height) = (width, height)
        var rng = TestLCG64(seed: seed)
        for g in 0..<count {
            let needle = g % 4 == 0
            let s1 = needle ? rng.uniform(maxSigma, maxSigma * 2) : rng.uniform(0.3, maxSigma)
            let s2 = needle ? rng.uniform(0, 0.2) : rng.uniform(0.3, s1)
            let angle = rng.uniform(0, .pi)
            let (cs, sn) = (cos(angle), sin(angle))
            let a = cs * cs * s1 * s1 + sn * sn * s2 * s2 + 0.3
            let b = cs * sn * (s1 * s1 - s2 * s2)
            let c = sn * sn * s1 * s1 + cs * cs * s2 * s2 + 0.3
            let det = a * c - b * b
            let opacity = rng.uniform(0.016, 0.99)
            let extent = min(3.33, (2 * log(opacity / (4.0 / 255.0))).squareRoot())
            means.append(SIMD2(rng.uniform(-30, Float(width) + 30), rng.uniform(-30, Float(height) + 30)))
            conics.append(SIMD3(c, -b, a) / det)
            opacities.append(opacity)
            radii.append(SIMD2(Int32((extent * a.squareRoot()).rounded(.up)), Int32((extent * c.squareRoot()).rounded(.up))))
            depths.append((g % 10 == 9 ? -1 : 1) * 0.05 * pow(4000, rng.next()))   // log-uniform over 0.05-200
        }
    }

    /// The splats of each 16-px tile, or 8-px tile in fours. With `ellipses`, only of the tiles the
    /// ellipse covers within its box.
    func lists(tileSize: Int = 16, ellipses: Bool) -> [[Int]] {
        let r = TileBinning.bin(
            means2d: MLXArray(means.flatMap { [$0.x, $0.y] }, [count, 2]),
            radii: MLXArray(radii.flatMap { [$0.x, $0.y] }, [count, 2]), depths: MLXArray(depths, [count]),
            conics: ellipses ? MLXArray(conics.flatMap { [$0.x, $0.y, $0.z] }, [count, 3]) : nil,
            opacities: ellipses ? MLXArray(opacities, [count]) : nil,
            imageWidth: width, imageHeight: height, tileSize: tileSize)
        #expect(r.numTilesX == (width + 15) / 16 * (16 / tileSize) && r.numTilesY == (height + 15) / 16 * (16 / tileSize))
        let ids = r.flattenIds.asArray(Int32.self).map(Int.init), offsets = r.tileOffsets.asArray(Int32.self).map(Int.init)
        #expect(offsets.count == r.numTiles + 1 && offsets.first == 0 && offsets.last! <= ids.count)
        return zip(offsets, offsets.dropFirst()).map { Array(ids[$0..<$1]) }
    }

    /// Lists are front to back; only depths within the sort key's precision may swap.
    func expectFrontToBack(_ lists: [[Int]], keyTiles: Int) {
        let quantum = 1 << TileBinning.sortKeyLayout(numTiles: keyTiles).depthShift
        for (tile, ids) in lists.enumerated() {
            for (a, b) in zip(ids, ids.dropFirst()) where depths[a] > depths[b] {
                #expect(Int(depths[a].bitPattern) - Int(depths[b].bitPattern) < quantum,
                        "tile \(tile): depth \(depths[a]) is placed before \(depths[b])")
            }
        }
    }
}

@Test
func tileBinningEmptyResultWhenAllBehindCamera() {
    let result = TileBinning.bin(
        means2d: MLXArray([Float(10), 10, 20, 20], [2, 2]), radii: MLXArray([Int32](repeating: 5, count: 4), [2, 2]),
        depths: MLXArray([Float(-1), -2], [2]), imageWidth: 64, imageHeight: 64, tileSize: 16)
    #expect(result.numTilesX == 4 && result.numTilesY == 4 && result.nIsects == 0)
    #expect(result.tileOffsets.asArray(Int32.self) == [Int32](repeating: 0, count: 17))
}

/// Without the ellipses, a tile lists the splats in front of the camera whose box (mean ± radii)
/// reaches it, once each, front to back.
@Test
func tileBinningListsEveryBoxFrontToBack() {
    let splats = ScreenSplats(count: 3000, width: 1024, height: 768, maxSigma: 15, seed: 2026)
    let (tilesX, tilesY) = (64, 48)
    var expected = Array(repeating: [Int](), count: tilesX * tilesY)
    for i in 0..<splats.count where splats.depths[i] > 0 {
        let r = SIMD2<Float>(splats.radii[i])
        let lo = ((splats.means[i] - r) / 16).rounded(.down), hi = ((splats.means[i] + r) / 16).rounded(.down)
        for ty in 0..<tilesY where Float(ty) >= lo.y && Float(ty) <= hi.y {
            for tx in 0..<tilesX where Float(tx) >= lo.x && Float(tx) <= hi.x { expected[ty * tilesX + tx].append(i) }
        }
    }
    let lists = splats.lists(ellipses: false)
    #expect(lists.map { $0.sorted() } == expected)
    splats.expectFrontToBack(lists, keyTiles: tilesX * tilesY)
}

/// With the ellipses, every tile holding a pixel the splat contributes to (alpha >= 4/255, as
/// rasterize) still lists it once, and few other tiles do (the boxes reach twice as many). 8-px
/// tiles split the sorted lists of 16-px ones.
@Test(arguments: [16, 8])
func tileBinningByEllipseKeepsEveryContributingPixel(tileSize: Int) {
    let (w, h) = (200, 152)
    let splats = ScreenSplats(count: 800, width: w, height: h, maxSigma: 50, seed: 7)
    let lists = splats.lists(tileSize: tileSize, ellipses: true)
    splats.expectFrontToBack(lists, keyTiles: 13 * 10)
    var needed = lists.map { _ in Set<Int>() }
    for g in 0..<splats.count where splats.depths[g] > 0 {
        let (mean, conic) = (splats.means[g], splats.conics[g])
        for y in 0..<h {
            for x in 0..<w {
                let d = SIMD2(Float(x), Float(y)) + 0.5 - mean
                let sigma = 0.5 * (conic.x * d.x * d.x + conic.z * d.y * d.y) + conic.y * d.x * d.y
                if sigma >= 0, min(0.99, splats.opacities[g] * exp(-sigma)) >= 0.01568627 {
                    needed[y / tileSize * ((w + 15) / 16 * (16 / tileSize)) + x / tileSize].insert(g)
                }
            }
        }
    }
    for (tile, (list, needed)) in zip(lists, needed).enumerated() {
        #expect(Set(list).count == list.count, "tile \(tile) lists a splat twice")
        #expect(needed.isSubset(of: list), "tile \(tile) lacks \(needed.subtracting(list).count) contributing splats")
    }
    let listed = lists.joined().count, contributing = needed.joined().count
    #expect(Double(listed) < 1.15 * Double(contributing), "\(listed) pairs, \(contributing) contribute")
}

@Test
func tileBinningKeepsOrderOfCloseDepths() {
    // Depths with a relative difference of 1e-3 (8x the ~1.2e-4 quantization step) still sort front
    // to back (tight condition at the 1024x768 tile count).
    let result = TileBinning.bin(
        means2d: MLXArray([Float](repeating: 8, count: 6), [3, 2]),
        radii: MLXArray([Int32](repeating: 3, count: 6), [3, 2]),
        depths: MLXArray([Float(5.0 * 1.002), 5.0, 5.0 * 1.001], [3]),
        imageWidth: 1024, imageHeight: 768, tileSize: 16)
    #expect(result.flattenIds.asArray(Int32.self) == [1, 2, 0])
}

@Test
func tileBinningSortKeyLayoutFitsInNonNegativeInt32() {
    // (tile_id << depthBits) | quantized depth fits in 31 bits (non-negative int32), and depth does
    // not spill into the tile bits.
    let nearBits = Int(Int32(bitPattern: TileBinning.nearPlane.bitPattern))
    let farBits = Int(Int32(bitPattern: TileBinning.farPlane.bitPattern))
    let maxDepthCode = { (shift: Int) in (farBits - nearBits) >> shift }
    for numTiles in [1, 2, 3, 768, 3072, 4096, 4097, 65_536] {
        let (depthBits, depthShift) = TileBinning.sortKeyLayout(numTiles: numTiles)
        #expect(maxDepthCode(depthShift) < (1 << depthBits),
                "numTiles \(numTiles): depth code spills into tile bits")
        let maxKey = ((numTiles - 1) << depthBits) | maxDepthCode(depthShift)
        #expect(maxKey <= Int(Int32.max), "numTiles \(numTiles): key exceeds 31 bits")
    }
    // 3072 tiles from 1024x768 divided into 16-px tiles: 12 bits of tile + 19 bits of depth.
    #expect(TileBinning.sortKeyLayout(numTiles: 3072).depthBits == 19)
}

@Test
func tileBinningFallbackArgSortsOrderKeys() {
    // The fallbacks used where MLX's argSort is wrong (as on an A14): MPSGraph's (with its padding to
    // a multiple of `sizeQuantum`) and the CPU's give a permutation that sorts the keys, ties and
    // keys equal to the padding included.
    var rng = SystemRandomNumberGenerator()
    for n in [1, 7, 1000, 5000, 70_000, MPSArgSort.sizeQuantum] {
        var keys = (0..<n).map { _ in Int32(truncatingIfNeeded: rng.next() % 5000) }
        keys[n / 2] = Int32.max
        let arr = MLXArray(keys, [n])
        #expect(ArgSortCheck.sorts(keys, by: MPSArgSort.cpuArgSort(arr).asArray(Int32.self)))
        if let mps = MPSArgSort.shared {
            #expect(ArgSortCheck.sorts(keys, by: mps.argSort(arr).asArray(Int32.self)))
        }
        if TileBinning.gpuArgSortWorks {
            #expect(ArgSortCheck.sorts(keys, by: TileBinning.argSortKeys(arr).asArray(Int32.self)))
        }
    }
}

/// The lists only leave out tiles a splat does not contribute to, so the render is bit-identical with
/// culling by box or by ellipse and with 8-px tiles, and the gradients match up to the order of
/// atomic adds.
@Test(arguments: [(16, false), (8, true)])
func tileListsDoNotChangeTheRender(tileSize: Int, scanlineCulling: Bool) throws {
    let n = 3000
    let model = seeded(11) {
        // Mix in shapes long along only one axis (needles / slabs).
        let stretch = MLXRandom.uniform(low: 0, high: 2.5, [n, 1]) * MLXArray([Float(1), 0, 0], [1, 3])
        return GaussianModel(
            means: MLX.concatenated([MLXRandom.uniform(low: -1.2, high: 1.2, [n, 2]),
                                     MLXRandom.uniform(low: 2.5, high: 6.0, [n, 1])], axis: 1),
            quats: MLXRandom.normal([n, 4]),
            logScales: MLXRandom.uniform(low: -4.5, high: -2.5, [n, 3]) + stretch,
            logitOpacities: MLXRandom.uniform(low: -4, high: 4, [n]),
            sh0: MLXRandom.uniform(low: -1, high: 1, [n, 3]),
            shN: MLXRandom.normal([n, GaussianModel.shRestBands, 3]) * 0.1)
    }
    let (w, h) = (200, 150)
    let features = seeded(5) { MLXRandom.uniform(low: -1, high: 1, [n, 3]) }
    let (vColor, vAlpha) = seeded(3) { (MLXRandom.normal([w * h * 3]) * 0.01, MLXRandom.normal([w * h]) * 0.01) }
    func render(tileSize: Int, scanlineCulling: Bool) throws
        -> (color: [Float], alpha: [Float], gradients: [MLXArray]) {
        let renderer = try GaussianRenderer()
        renderer.scanlineTileCulling = scanlineCulling
        let camera = Camera(
            viewmat: MLXArray(viewmat(center: .zero), [16]), intrinsics: MLXArray([Float(150), 150, 100, 75], [4]),
            width: w, height: h, tileSize: tileSize, background: MLXArray([Float(0.1), 0.2, 0.3], [3]))
        let out = renderer.forward(model: model, camera: camera, shDegree: 1)
        let g = renderer.backwardFeatures(
            model: model, camera: camera, cache: out.cache, features: features, rendered: out.renderColor,
            vRendered: vColor, vRenderAlpha: vAlpha)
        return (out.renderColor.asArray(Float.self), out.renderAlpha.asArray(Float.self),
                [g.dMeans, g.dQuats, g.dLogScales, g.dLogitOpacities, g.vFeatures])
    }
    let reference = try render(tileSize: 16, scanlineCulling: true)
    let other = try render(tileSize: tileSize, scanlineCulling: scanlineCulling)
    #expect(other.color == reference.color)
    #expect(other.alpha == reference.alpha)
    for (i, (a, b)) in zip(other.gradients, reference.gradients).enumerated() {
        #expect(maxRelDiff(a, b) <= 3e-4, "gradient \(i)")
    }
}
