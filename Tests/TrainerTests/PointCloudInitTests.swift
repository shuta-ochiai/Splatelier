// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import MLX
import simd
import Testing
@testable import Trainer

@Test
func pointCloudInitBasics() {
    // Unit-spaced 3x3x3 grid, center z = 5.
    let points = (0..<27).flatMap { (i: Int) -> [Float] in [Float(i / 9), Float(i / 3 % 3), Float(i % 3 + 4)] }
    let colors = MLXArray(points, [27, 3]) / 6
    let model = GaussianModel.fromPointCloud(positions: MLXArray(points, [27, 3]), colors: colors, initOpacity: 0.1)
    #expect(model.means.asArray(Float.self) == points)
    // Random in [0,1)^4 (gsplat convention, normalized inside the renderer), so never all zero.
    let quats = model.quats.asArray(Float.self)
    #expect(quats.count == 27 * 4 && quats.allSatisfy { $0 >= 0 && $0 < 1 } && quats.prefix(4).contains { $0 > 0 })
    #expect(model.opacities().asArray(Float.self).allSatisfy { abs($0 - 0.1) < 1e-3 })
    // The nearest-neighbor distance is 1. Generous tolerance.
    #expect(model.scales().asArray(Float.self).allSatisfy { $0 > 0.5 && $0 < 2 })
}

@Test
func evenSubsampleIndicesPicksExactCount() {
    // Even when total is 1-2× count (where an integer stride cannot give exactly count items),
    // the result has exactly count items, ascending, no duplicates, in range.
    for (total, count) in [(383_258, 300_000), (105_329, 100_000), (100, 20), (7, 7)] {
        let idx = GaussianModel.evenSubsampleIndices(total: total, count: count).asArray(Int32.self)
        #expect(idx.count == count)
        #expect(idx.first == 0 && Int(idx.last!) < total)
        #expect(zip(idx, idx.dropFirst()).allSatisfy { $0 < $1 })
    }
    let row = MLXArray((0..<300).map { Float($0) }, [100, 3])
    #expect(GaussianModel.fromPointCloud(positions: row, colors: row / 300, maxPoints: 20).count == 20)
}

// MARK: - PocketGS Operator I (Sec. III-B)

/// `knnIndicesAndDistances` of the corners of a cube matches the sorted full distance matrix. With
/// equal distances the order of the indices is not unique, so they are only checked for the point
/// itself.
@Test
func knnIndicesAndDistancesMatchesHostArgsort() {
    let points = (0..<8).map { SIMD3<Float>(Float($0 & 1), Float($0 >> 1 & 1), Float($0 >> 2)) }
    let knn = GaussianModel.knnIndicesAndDistances(MLXArray(points.flatMap { [$0.x, $0.y, $0.z] }, [8, 3]), k: 3)
    #expect(knn.0.shape == [8, 3] && knn.1.shape == [8, 3])
    let indices = knn.0.asArray(Int32.self), distances = knn.1.asArray(Float.self)
    for i in 0..<8 {
        let expected = (0..<8).filter { $0 != i }.map { simd_distance(points[i], points[$0]) }.sorted().prefix(3)
        #expect(zip(distances[(i * 3)..<(i * 3 + 3)], expected).allSatisfy { abs($0 - $1) < 1e-5 }, "point \(i)")
        #expect(!indices[(i * 3)..<(i * 3 + 3)].contains(Int32(i)), "point \(i) is its own neighbor")
    }
}

/// R(q)·ẑ of `[N, 4]` quaternions, the third column of R.
private func normals(_ quats: MLXArray) -> [SIMD3<Float>] {
    let q = quats.asArray(Float.self)
    return stride(from: 0, to: q.count, by: 4).map { i in
        let (w, x, y, z) = (q[i], q[i + 1], q[i + 2], q[i + 3])
        return SIMD3(2 * (x * z + w * y), 2 * (y * z - w * x), w * w + z * z - x * x - y * y)
    }
}

/// `quatFromZToNormals` satisfies R(q)·ẑ ≈ n (within 1e-5) for any unit normal n: along each axis,
/// opposite to ẑ (the fallback path) and in between.
@Test
func quatFromZToNormalsMapsZToN() {
    let expected = [SIMD3<Float>(0, 0, 1), SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, -1),
                    SIMD3(0.5, 0.5, 0.7071), SIMD3(-0.6, 0.7, 0.387298)].map { simd_normalize($0) }
    let quats = GaussianModel.quatFromZToNormals(MLXArray(expected.flatMap { [$0.x, $0.y, $0.z] }, [6, 3]))
    for (got, n) in zip(normals(quats), expected) { #expect(simd_distance(got, n) < 1e-5, "\(got) for \(n)") }
}

/// PocketGS disc-like init: the quaternion turns ẑ to the PCA normal (`pca_normals_3x3.slang`,
/// closed-form eigenvalues) of the plane the points lie on, and the scales are equal along the plane
/// and thin across it (r_normal = 0.1 → log difference ≈ 2.3).
@Test(arguments: 0..<3)
func pointCloudInitMakesDiscsOnPlanes(normalAxis: Int) {
    // 8×8 points, spacing ~1, a little noise in the plane and less across it.
    var rng = TestLCG(seed: 1)
    let points = (0..<64).flatMap { i in
        var p = [Float(i / 8) + (rng.next() - 0.5) * 0.05, Float(i % 8) + (rng.next() - 0.5) * 0.05]
        p.insert((rng.next() - 0.5) * 0.01, at: normalAxis)
        return p
    }
    let model = GaussianModel.fromPointCloudDisc(
        positions: MLXArray(points, [64, 3]), colors: MLXArray([Float](repeating: 0.5, count: 192), [64, 3]),
        kN: 16, kS: 3, rNormal: 0.1, initOpacity: 0.1)
    #expect(model.count == 64)
    // Border points have neighbors on one side only and their normals can tilt, so require 70%.
    let aligned = normals(model.quats).filter { abs($0[normalAxis]) > 0.9 }.count
    #expect(aligned >= 45, "only \(aligned)/64 normals across the plane")
    let logScales = model.logScales.asArray(Float.self)
    let s = stride(from: 0, to: 192, by: 3).map { (x: logScales[$0], y: logScales[$0 + 1], z: logScales[$0 + 2]) }
    #expect(s.allSatisfy { abs($0.x - $0.y) < 1e-3 })
    let discs = s.filter { $0.x - $0.z > 1.5 }.count
    #expect(discs >= 45, "only \(discs)/64 discs")
    #expect(abs(model.opacities().asArray(Float.self)[0] - 0.1) < 1e-3)
}

/// On a sphere the normals differ from point to point: they do not collapse to the degenerate
/// fallback (0, 0, 1).
@Test
func pcaNormalsDoNotCollapseOnASphere() {
    var rng = TestLCG64(seed: 4)
    let points = (0..<100).flatMap { _ in
        let p = simd_normalize(rng.gaussVector())
        return [p.x, p.y, p.z]
    }
    let model = GaussianModel.fromPointCloudDisc(
        positions: MLXArray(points, [100, 3]), colors: MLXArray([Float](repeating: 0.5, count: 300), [100, 3]),
        kN: 16, kS: 3, rNormal: 0.1, initOpacity: 0.1, initScale: 1.0, scaleCap: .infinity)
    let fallback = normals(model.quats).filter { abs($0.z) > 0.95 }.count
    #expect(fallback < 25, "\(fallback)/100 normals collapsed to the fallback")
}

/// Grid K-nearest neighbors exactly match brute force in both index and distance. Mixes 2 planes +
/// a solid blob + duplicates at the same position + far isolated points (not settled within the
/// shell limit, so they fall back to brute force).
@Test
func knnGridMatchesBruteForce() {
    var lcg = TestLCG(seed: 2026)
    var pts: [Float] = []
    for _ in 0..<3000 { pts += [lcg.next() * 2, lcg.next() * 1.5, 0.5 * lcg.next() * 0.001] }      // nearly planar
    for _ in 0..<2000 { pts += [1.2 + 0.001 * lcg.next(), lcg.next(), lcg.next() * 2] }           // perpendicular plane
    for _ in 0..<800 { pts += [3 + 0.3 * lcg.next(), 0.3 * lcg.next(), 0.3 * lcg.next()] }        // solid blob
    for i in 0..<40 { pts += Array(pts[(i * 37 * 3)..<(i * 37 * 3 + 3)]) }                        // duplicates
    for i in 0..<5 { pts += [20 + Float(i) * 7, -15, 9] }                                         // isolated points
    let n = pts.count / 3
    #expect(n >= GaussianModel.knnGridMinPoints)
    let points = MLXArray(pts, [n, 3])
    let grid = GaussianModel.knnGrid(points, k: 16)!
    let brute = GaussianModel.knnBruteForce(points, k: 16)
    #expect(grid.indices.asArray(Int32.self) == brute.indices.asArray(Int32.self))
    #expect(grid.distances.asArray(Float.self) == brute.distances.asArray(Float.self))
}
