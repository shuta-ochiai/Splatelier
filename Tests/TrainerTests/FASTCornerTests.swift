// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// FAST-9 corner detector.

import MLX
import Testing
@testable import Trainer

/// Score map of a black 32×32 image with bright 5×5 squares at `corners` (their top left pixels).
private func scores(ofSquaresAt corners: [(Int, Int)]) -> MLXArray {
    var pixels = [Float](repeating: 0, count: 32 * 32)
    for (cx, cy) in corners {
        for i in 0..<25 { pixels[(cy + i / 5) * 32 + cx + i % 5] = 1 }
    }
    return FASTCorner.score(luma: MLXArray(pixels, [32, 32]), threshold: 0.1)
}

/// Each small square has keypoints, the plain image around them none.
@Test
func fastCornerFindsSmallSquares() {
    #expect(scores(ofSquaresAt: []).asArray(Int32.self).allSatisfy { $0 == 0 })
    let squares = [(6, 6), (6, 21), (21, 6), (21, 21)]
    let (coords, _) = FASTCorner.extractKeypoints(scoreMap: scores(ofSquaresAt: squares), maxKeypoints: 100)
    func holds(_ square: (Int, Int), _ p: (x: Int, y: Int)) -> Bool {
        (square.0..<square.0 + 5).contains(p.x) && (square.1..<square.1 + 5).contains(p.y)
    }
    #expect(squares.allSatisfy { square in coords.contains { holds(square, $0) } })
    #expect(coords.allSatisfy { p in squares.contains { holds($0, p) } }, "\(coords)")
}

/// Only local maxima of the score become keypoints, the highest first, up to the maximum count.
@Test
func fastCornerKeepsTheHighestLocalMaxima() {
    let map: [Int32] = [
        0, 0, 0, 0, 0, 0, 0,
        0, 3, 4, 0, 0, 9, 0,
        0, 2, 3, 0, 0, 1, 0,
        0, 0, 0, 0, 0, 0, 0,
        0, 6, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0,
    ]
    func keypoints(_ count: Int) -> [[Int]] {
        FASTCorner.extractKeypoints(scoreMap: MLXArray(map, [6, 7]), maxKeypoints: count).coords.map { [$0.x, $0.y] }
    }
    #expect(keypoints(10) == [[5, 1], [1, 4], [2, 1]])
    #expect(keypoints(2) == [[5, 1], [1, 4]])
}
