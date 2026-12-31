// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Plane Sweep Cost Volume (PocketGS Operator G). Checked with known relative poses and random
// textures.

import Foundation
import MLX
import simd
import Testing
@testable import Trainer

// MARK: - relativePose

/// target → ref: the point p of the target camera's axes is R·p + t in the ref camera's.
@Test
func relativePoseMapsBetweenCameras() {
    let target = viewmat(rotation(degrees: 30, axis: SIMD3(0.3, 1, -0.2)), center: SIMD3(2, 3, 4))
    let ref = viewmat(rotation(degrees: -50, axis: SIMD3(1, 0.1, 0.5)), center: SIMD3(-1, 0.5, 2))
    let rt = PlaneSweepCostVolume.relativePose(targetViewmat: target, refViewmat: ref)
    let R = simd_float3x3(rows: [SIMD3(rt[0], rt[1], rt[2]), SIMD3(rt[3], rt[4], rt[5]), SIMD3(rt[6], rt[7], rt[8])])
    for world in [SIMD3<Float>(0, 0, 0), SIMD3(1, -2, 5), SIMD3(-3, 4, 1)] {
        let mapped = R * toCamera(world, target) + SIMD3(rt[9], rt[10], rt[11])
        #expect(simd_distance(mapped, toCamera(world, ref)) < 1e-4)
    }
}

// MARK: - plane sweep kernel: same viewpoint

/// From the same viewpoint every depth hypothesis samples the same pixel, so the Hamming cost
/// inside the frustum is 0.
@Test
func planeSweepIdentityCostIsZero() {
    let w = 16, h = 16
    let census = CensusTransform.compute(luma: randomTexture(width: w, height: h, seed: 7))
    let vm = viewmat(center: .zero)
    let rt = PlaneSweepCostVolume.relativePose(targetViewmat: vm, refViewmat: vm)
    let intr: [Float] = [20, 20, 8, 8]
    let depths: [Float] = [1.0, 2.0, 5.0, 10.0]
    let cv = PlaneSweepCostVolume.compute(
        targetCensus: census, refCensus: census,
        intrinsicsTarget: intr, intrinsicsRef: intr,
        relativeRT: rt, depths: depths
    )
    let arr = cv.asArray(Int32.self)
    // Projections can fall outside near the border, so only check the central region that is surely
    // inside the frustum.
    var worst: Int32 = 0
    for y in 4..<(h - 4) {
        for i in ((y * w + 4) * depths.count)..<((y * w + w - 4) * depths.count) { worst = max(worst, arr[i]) }
    }
    #expect(worst == 0)
}

// MARK: - plane sweep kernel: minimum cost at the true depth

/// Simulate horizontal-baseline rectified stereo by shifting the image sideways; minimum cost lands
/// near Z = fx·B / shift.
@Test
func planeSweepMinimumNearTrueDepth() {
    let w = 32, h = 16
    let fx: Float = 50, fy: Float = 50, cx: Float = Float(w) / 2, cy: Float = Float(h) / 2
    let baseline: Float = 1.0    // 1.0 m along x
    let trueDepth: Float = 5.0
    let shiftPixels = Int((fx * baseline / trueDepth).rounded())   // = 10

    // The ref camera is on the world -x side, so the same point appears at u_r = u_t + fx·B/Z = u_t
    // + 10. Reproduce this by slicing target from the center and ref from left of center of a
    // shared canvas.
    let extW = w + shiftPixels + 4
    let extLuma = randomTexture(width: extW, height: h, seed: 13)
    let targetLuma = extLuma[0..., shiftPixels..<(shiftPixels + w)]
    let refLuma = extLuma[0..., 0..<w]
    let targetCensus = CensusTransform.compute(luma: targetLuma)
    let refCensus = CensusTransform.compute(luma: refLuma)

    let rt = PlaneSweepCostVolume.relativePose(
        targetViewmat: viewmat(center: .zero), refViewmat: viewmat(center: SIMD3(-baseline, 0, 0)))

    // Depth hypotheses: a wide set containing the true value 5.0
    let depths: [Float] = [2.0, 3.0, 4.0, 4.5, 5.0, 5.5, 6.0, 8.0, 12.0]
    let intr: [Float] = [fx, fy, cx, cy]
    let cv = PlaneSweepCostVolume.compute(
        targetCensus: targetCensus, refCensus: refCensus,
        intrinsicsTarget: intr, intrinsicsRef: intr,
        relativeRT: rt, depths: depths
    )
    let arr = cv.asArray(Int32.self)

    // Total cost per depth hypothesis over the central region inside the frustum.
    var costPerDepth = [Int](repeating: 0, count: depths.count)
    for y in 4..<(h - 4) {
        for x in 8..<(w - 8) {
            for k in depths.indices { costPerDepth[k] += Int(arr[(y * w + x) * depths.count + k]) }
        }
    }
    let best = depths.indices.min { costPerDepth[$0] < costPerDepth[$1] }!
    #expect(abs(depths[best] - trueDepth) <= 0.5, "minimum at \(depths[best]), costs \(costPerDepth)")
}
