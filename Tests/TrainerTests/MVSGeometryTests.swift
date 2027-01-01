// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// MVS geometry helpers (ReferenceSelection / DepthRangeEstimator, PocketGS Operator G).

import Foundation
import Testing
@testable import Trainer

// MARK: - ReferenceSelection

private let scene = SIMD3<Float>(0, 0, 5)

/// The score is 1 when the baseline is the preferred one and the angle seen from the scene center is
/// the minimum angle, and with neither baseline nor angle asked for (rejecting target == ref is
/// selectTopK's job).
@Test
func referenceScoreIsOneAtThePreferredBaseline() {
    let d: Float = 0.5
    let pair = ReferenceSelection.score(
        targetCenter: SIMD3(-d / 2, 0, 0), refCenter: SIMD3(d / 2, 0, 0), sceneCenter: scene,
        parameters: .init(bTarget: d, sigmaB: 1, alphaMin: 2 * atan(d / 2 / scene.z)))
    let same = ReferenceSelection.score(
        targetCenter: .zero, refCenter: .zero, sceneCenter: scene,
        parameters: .init(bTarget: 0, sigmaB: 1, alphaMin: 0.1))
    #expect(abs(pair - 1) < 1e-4 && abs(same - 1) < 1e-5, "got \(pair) and \(same)")
}

/// The best k in descending score, never the target itself, and no more than there are.
@Test
func referenceSelectTopKReturnsScoreDescending() {
    let centers = [SIMD3<Float>(0, 0, 0), SIMD3(0.05, 0, 0), SIMD3(0.5, 0, 0), SIMD3(3, 0, 0)]
    let params = ReferenceSelection.Parameters(bTarget: 0.5, sigmaB: 0.3, alphaMin: 0.01)
    func select(_ count: Int, k: Int) -> [Int] {
        ReferenceSelection.selectTopK(
            targetIndex: 0, cameraCenters: Array(centers.prefix(count)), sceneCenter: scene, k: k, parameters: params)
    }
    let scores = centers.map {
        ReferenceSelection.score(targetCenter: centers[0], refCenter: $0, sceneCenter: scene, parameters: params)
    }
    let ranked = [1, 2, 3].sorted { scores[$0] > scores[$1] }
    #expect(ranked[0] == 2, "the preferred baseline scores best")
    #expect(select(4, k: 2) == Array(ranked.prefix(2)))
    #expect(select(4, k: 10) == ranked)
    #expect(select(1, k: 5) == [])
}

/// A camera facing the same way but shifted sideways sees almost all of target's sparse points; one
/// facing the opposite way sees none.
@Test
func referenceCovisibilityDependsOnViewingDirection() {
    let intr: Intrinsics = (fx: 100, fy: 100, cx: 50, cy: 50)
    func view(_ vm: [Float]) -> ReferenceSelection.View {
        ReferenceSelection.View(viewmat: vm, intrinsics: intr, width: 100, height: 100)
    }
    let target = view(viewmat(center: .zero))
    let shifted = view(viewmat(center: SIMD3(0.5, 0, 0)))
    let opposite = view(viewmat(rotation(degrees: 180, axis: SIMD3(0, 1, 0)), center: .zero))
    // Grid points inside target's view (z=5, ±2m).
    var points: [SIMD3<Float>] = []
    for i in 0..<20 { for j in 0..<20 {
        points.append(SIMD3<Float>(Float(i) * 0.2 - 1.9, Float(j) * 0.2 - 1.9, 5))
    } }
    let cov = ReferenceSelection.covisibility(
        targetIndex: 0, views: [target, shifted, opposite], points: points, maxSamples: 64)!
    #expect(cov[0] == 1)
    #expect(cov[1] > 0.8, "got \(cov[1])")
    #expect(cov[2] == 0)
    // nil if no points are visible in target.
    #expect(ReferenceSelection.covisibility(
        targetIndex: 2, views: [target, shifted, opposite], points: points) == nil)
}

/// Candidates meeting the covisibility floor are picked first in score order (even the top-score
/// candidate goes later if its covisibility is low). If too few meet it, the rest follow in
/// covisibility × score order.
@Test
func referenceSelectTopKPrefersCovisibleCandidates() {
    let centers = [SIMD3<Float>(0, 0, 0), SIMD3(0.5, 0, 0), SIMD3(0.45, 0, 0), SIMD3(0.3, 0, 0)]   // scores are 1 > 2 > 3
    func select(floor: Float?, covisibility: [Float]) -> [Int] {
        var params = ReferenceSelection.Parameters(bTarget: 0.5, sigmaB: 0.3, alphaMin: 0.01)
        if let floor { params.minCovisibility = floor }
        return ReferenceSelection.selectTopK(
            targetIndex: 0, cameraCenters: centers, sceneCenter: scene, k: 2, parameters: params,
            covisibility: covisibility)
    }
    #expect(select(floor: nil, covisibility: [1, 0, 0.9, 0.7]) == [1, 2], "ignored without a floor")
    #expect(select(floor: 0.6, covisibility: [1, 0, 0.9, 0.7]) == [2, 3])
    #expect(select(floor: 0.6, covisibility: [1, 0.1, 0.5, 0.2]) == [2, 1])
}

// MARK: - OrderStatistic

/// quickselect matches a[k] of the sorted array (including arrays with many equal values, 1
/// element, and sub-ranges).
@Test
func orderStatisticMatchesSortedArray() {
    var rng = TestLCG64(seed: 9)
    for n in [1, 2, 3, 7, 64, 1000] {
        for distinct in [1, 3, 50, 100_000] {
            let base = (0..<n).map { _ in (rng.next() * Float(distinct)).rounded(.down) * 0.25 }
            let sorted = base.sorted()
            for k in Set([0, n / 2, n - 1, Int(Float(n) * 0.05), Int(Float(n) * 0.95)].map { min(n - 1, $0) }) {
                var a = base
                #expect(OrderStatistic.select(&a, k) == sorted[k], "n=\(n) distinct=\(distinct) k=\(k)")
                #expect(a[k] == sorted[k])
                #expect(a[..<k].allSatisfy { $0 <= sorted[k] } && a[(k + 1)...].allSatisfy { $0 >= sorted[k] })
                // Pick the larger rank first, then a smaller rank from the range before it (same
                // usage as DepthRangeEstimator)
                let lowK = k / 3
                if lowK < k {
                    #expect(OrderStatistic.select(&a, lowK, in: 0..<k) == sorted[lowK])
                }
            }
        }
    }
}

// MARK: - DepthRangeEstimator

/// The range is the 0.05 / 0.95 quantiles of the depths in view times the default factors 0.5 / 1.5;
/// points behind the camera or outside the image do not count, and without any there is no range.
@Test
func depthRangeOfThePointsInView() {
    func estimate(_ points: [SIMD3<Float>]) -> (minDepth: Float, maxDepth: Float)? {
        DepthRangeEstimator.estimate(
            viewmat: viewmat(center: .zero), imageWidth: 128, imageHeight: 128,
            intrinsics: (100, 100, 64, 64), points: points
        ).map { ($0.minDepth, $0.maxDepth) }
    }
    let onAxis = (1...100).map { SIMD3<Float>(0, 0, Float($0)) }
    let behind = (1...50).map { SIMD3<Float>(0, 0, -Float($0)) }
    let besideTheImage = (1...50).map { SIMD3<Float>(1000, 0, Float($0) * 0.01) }
    // Index Int(100·0.05) = 5 → depth 6, Int(100·0.95) = 95 → depth 96.
    let range = estimate(besideTheImage + onAxis + behind)
    #expect(range.map { abs($0.minDepth - 6 * 0.5) < 1e-4 && abs($0.maxDepth - 96 * 1.5) < 1e-4 } == true, "\(range as Any)")
    #expect(estimate(behind) == nil)
}
