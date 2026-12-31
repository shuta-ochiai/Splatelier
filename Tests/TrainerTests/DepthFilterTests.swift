// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Depth filter (PocketGS Operator G). confidence = 1 - best/second, where second is searched
// outside winner ± excludeRadius (default 2).

import MLX
import Testing
@testable import Trainer

/// The aggregated costs of one pixel per depth hypothesis, and what the filter makes of them.
private struct Case {
    var name: String
    var costs: [Int32]
    var depth: Float
    var confidence: Float
}

/// The depth hypotheses are 1, 2, 3 …, so bin i has depth i + 1; -1 is a rejected pixel. The
/// winner's neighbors cost the same, which leaves the sub-pixel step at 0.
@Test
func depthFilterPicksTheConfidentWinner() {
    let cases = [
        // The two bins on each side of the winner are close, like an SGM valley: without the
        // exclusion around the winner the confidence would be 0.2.
        Case(name: "clear winner", costs: [5, 4, 5, 6, 8, 20, 20, 20], depth: 2, confidence: 0.5),
        Case(name: "close rival further away", costs: [6, 4, 6, 6, 5, 20, 20, 20], depth: -1, confidence: 0.2),
        Case(name: "first bin wins", costs: [1, 10, 10, 10, 10, 10, 10, 10], depth: 1, confidence: 0.9),
        Case(name: "middle bin wins", costs: [10, 10, 10, 10, 10, 3, 10, 10], depth: 6, confidence: 0.7),
        Case(name: "last bin wins", costs: [10, 10, 10, 10, 10, 10, 10, 4], depth: 8, confidence: 0.6),
    ]
    let result = DepthFilter.filter(
        aggregatedCost: MLXArray(cases.flatMap(\.costs), [1, cases.count, 8]),
        depths: (1...8).map { Float($0) }, threshold: 0.4)
    let depth = result.depthMap.asArray(Float.self), confidence = result.confidence.asArray(Float.self)
    for (i, c) in cases.enumerated() {
        #expect(abs(depth[i] - c.depth) < 1e-5, "\(c.name): depth \(depth[i])")
        #expect(abs(confidence[i] - c.confidence) < 1e-3, "\(c.name): confidence \(confidence[i])")
    }
}

/// With every other bin inside the exclusion range (or none at all) the confidence is 0, which only
/// a zero threshold accepts.
@Test
func depthFilterWithoutASecondBin() {
    func depth(_ costs: [Int32], depths: [Float], threshold: Float) -> Float {
        DepthFilter.filter(aggregatedCost: MLXArray(costs, [1, 1, costs.count]), depths: depths, threshold: threshold)
            .depthMap.item(Float.self)
    }
    #expect(depth([5, 4, 5], depths: [1, 2, 3], threshold: 0) == 2)
    #expect(depth([5, 4, 5], depths: [1, 2, 3], threshold: 0.4) == -1)
    #expect(depth([3], depths: [5], threshold: 0.4) == -1)
}

/// Sub-pixel refinement (parabola fit). Hypotheses are evenly spaced in inverse depth (0.2-1.2).
/// - Interior bin [10,4,8] → δ=(cm-cp)/(2(cm-2c0+cp))=0.1, w=0.4+0.1·0.2=0.42 → z≈2.381 (pulled
///   toward the lower cost).
/// - If an edge bin wins, no refinement; the bin value is kept.
@Test
func depthFilterSubPixelRefinement() {
    let depths: [Float] = [5.0, 2.5, 1.0 / 0.6, 1.25, 1.0, 1.0 / 1.2]
    let costs: [Int32] = [
        10, 4, 8, 12, 8, 20,
        4, 10, 12, 10, 20, 20,
    ]
    let result = DepthFilter.filter(
        aggregatedCost: MLXArray(costs, [1, 2, depths.count]), depths: depths, threshold: 0.4)
    let depth = result.depthMap.asArray(Float.self)
    #expect(abs(depth[0] - 2.380952) < 1e-3, "interior bin: \(depth[0])")
    #expect(abs(depth[1] - 5.0) < 1e-5, "edge bin: \(depth[1])")
}
