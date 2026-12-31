// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// ORB pipeline (FAST + BRIEF + matcher + symmetric check).

import Foundation
import MLX
import Testing
@testable import Trainer

private func features(_ luma: MLXArray, keypoints: Int = 200) -> ORBPipeline.FrameFeatures {
    ORBPipeline.extract(luma: luma, fastThreshold: 0.05, maxKeypoints: keypoints)
}

private func match(_ a: ORBPipeline.FrameFeatures, _ b: ORBPipeline.FrameFeatures) -> [ORBPipeline.Match] {
    ORBPipeline.matchBatch([(a: a, b: b, epipolar: nil)], loweRatio: 0.8)[0]
}

/// Two different random textures barely match (at most 30% of the keypoints).
@Test
func orbPipelineRandomImagesFewMatches() {
    let a = features(randomTexture(width: 64, height: 64, seed: 11))
    let b = features(randomTexture(width: 64, height: 64, seed: 99))
    #expect(a.coords.count > 0 && b.coords.count > 0)
    let matches = match(a, b)
    #expect(matches.count * 100 <= max(a.coords.count, b.coords.count) * 30,
            "\(matches.count) matches of \(a.coords.count)/\(b.coords.count) keypoints")
}

/// Two crops of a texture 4 px apart: most matches are 4 px apart.
@Test
func orbPipelineTranslationMatches() {
    let canvas = randomTexture(width: 72, height: 64, seed: 31)
    let a = features(canvas[0..., 0..<64]), b = features(canvas[0..., 4..<68])
    let matches = match(a, b)
    let shifted = matches.filter {
        let p = a.coords[$0.queryIdx], q = b.coords[$0.trainIdx]
        return p.x == q.x + 4 && p.y == q.y
    }.count
    #expect(shifted >= 10 && shifted * 10 >= matches.count * 8, "\(shifted) of \(matches.count) matches")
}

/// Rotation invariance (steered BRIEF). An image rotated exactly 90° by index remap matches
/// consistently with the rotated geometry. Non-rotated BRIEF gets nearly 0 matches.
@Test
func orbPipelineRotationInvariance() {
    let n = 64
    let texture = randomTexture(width: n, height: n, seed: 71)
    let a = texture.asArray(Float.self)
    // B = A rotated 90° clockwise: B[r'][c'] = A[N-1-c'][r'], i.e. A's (x, y) → B's (N-1-y, x).
    var b = [Float](repeating: 0, count: n * n)
    for rp in 0..<n {
        for cp in 0..<n {
            b[rp * n + cp] = a[(n - 1 - cp) * n + rp]
        }
    }
    let fA = features(texture, keypoints: 300), fB = features(MLXArray(b, [n, n]), keypoints: 300)
    let matches = match(fA, fB)

    // Count matches consistent with (xB, yB) ≈ (N-1-yA, xA).
    var consistent = 0
    for m in matches {
        let pa = fA.coords[m.queryIdx]
        let pb = fB.coords[m.trainIdx]
        let predX = (n - 1) - pa.y
        let predY = pa.x
        if abs(pb.x - predX) <= 2 && abs(pb.y - predY) <= 2 { consistent += 1 }
    }
    // Threshold kept low to be safe.
    #expect(consistent >= 10,
        "rotation-invariant matches expected; got \(consistent) consistent of \(matches.count) matches")
}

/// The matches do not depend on how many pairs are evaluated together (covering pairs with and
/// without a band, pairs with no keypoints, and more pairs than fit in one evaluation), and an image
/// matches itself at every keypoint with distance 0.
@Test
func orbPipelineMatchBatchEqualsPerPairMatch() {
    let frames = (0..<4).map { features(randomTexture(width: 64, height: 64, seed: 97 + $0), keypoints: 150) }
    let empty = ORBPipeline.FrameFeatures(coords: [], descriptors: MLXArray.zeros([0, 8], dtype: .int32))
    let guide = ORBPipeline.EpipolarGuide(fundamentalAB: [0, 0, 0, 0, 0, -1, 0, 1, 0], bandPx: 6)
    var pairs: [(a: ORBPipeline.FrameFeatures, b: ORBPipeline.FrameFeatures, epipolar: ORBPipeline.EpipolarGuide?)] = []
    for i in 0..<4 { for j in 0..<4 { pairs.append((frames[i], frames[j], (i + j) % 2 == 0 ? guide : nil)) } }
    pairs.append((frames[0], empty, nil))
    let batched = ORBPipeline.matchBatch(pairs, loweRatio: 0.8, pairsPerEval: 5)
    #expect(batched == pairs.map { ORBPipeline.matchBatch([$0], loweRatio: 0.8)[0] })
    #expect(batched[0].map(\.queryIdx) == Array(frames[0].coords.indices))
    #expect(batched[0].allSatisfy { $0.trainIdx == $0.queryIdx && $0.distance == 0 })
    #expect(batched.last!.isEmpty)
    // Mutual: with every nearest neighbor let through, no keypoint is matched twice.
    let mutual = ORBPipeline.matchBatch([(frames[0], frames[1], nil)], loweRatio: 1)[0]
    #expect(mutual.count > 10 && Set(mutual.map(\.trainIdx)).count == mutual.count)
}

/// A texture shot 1.5× larger matches the original through the coarse pyramid level, and the
/// coarse keypoints come back in the larger image's coordinates.
@Test
func orbCoarseLevelsMatchAcrossScale() {
    // The same smooth random texture rendered at two scales (sums of sinusoids, so both are exact).
    var lcg = TestLCG(seed: 7)
    let waves = (0..<24).map { _ in (kx: (lcg.next() - 0.5) * 0.9, ky: (lcg.next() - 0.5) * 0.9, phase: lcg.next() * 6.28) }
    func texture(size: Int, scale: Float) -> MLXArray {
        var pixels = [Float](repeating: 0, count: size * size)
        for y in 0..<size {
            for x in 0..<size {
                let u = (Float(x) + 0.5) / scale, v = (Float(y) + 0.5) / scale
                var s: Float = 0
                for w in waves { s += sin(w.kx * u + w.ky * v + w.phase) }
                pixels[y * size + x] = 0.5 + 0.08 * s
            }
        }
        return MLXArray(pixels, [size, size])
    }
    let small = texture(size: 160, scale: 1)
    let large = texture(size: 240, scale: 1.5)

    let a = ORBPipeline.extract(luma: small, fastThreshold: 0.03, maxKeypoints: 400)
    let b = ORBPipeline.extractCoarseLevels(luma: large, fastThreshold: 0.03, maxKeypoints: 400, levels: 1)
    #expect(a.coords.count > 20 && b.coords.count > 20, "keypoints \(a.coords.count) / \(b.coords.count)")
    #expect(b.coords.allSatisfy { $0.x >= 0 && $0.x < 240 && $0.y >= 0 && $0.y < 240 },
            "coarse keypoints are in the large image's coordinates")

    let matches = match(a, b)
    // The same texture point: (index + 0.5) × 1.5 − 0.5 in the large image.
    let errors = matches.map { m -> Float in
        let p = a.coords[m.queryIdx], q = b.coords[m.trainIdx]
        return hypot((Float(p.x) + 0.5) * 1.5 - 0.5 - Float(q.x), (Float(p.y) + 0.5) * 1.5 - 0.5 - Float(q.y))
    }.sorted()
    #expect(matches.count >= 10, "only \(matches.count) matches across scale")
    #expect((errors.isEmpty ? .infinity : errors[errors.count / 2]) <= 2, "median position error \(errors.isEmpty ? -1 : errors[errors.count / 2]) px")
}
