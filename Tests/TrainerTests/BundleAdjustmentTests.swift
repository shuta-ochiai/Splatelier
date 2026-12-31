// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Bundle Adjustment (PocketGS Operator G) on small synthetic scenes with moved cameras. Camera 0 is
// gauge-fixed, so what is checked is relative-pose consistency, not absolute pose.

import simd
import Testing
@testable import Trainer

private let k: Intrinsics = (fx: 200, fy: 200, cx: 128, cy: 128)
private let threeCameras = [Float(-1), 0, 1].map { viewmat(center: SIMD3($0, 0, 0)) }

private func refine(
    _ viewmats: [[Float]], _ points: [SIMD3<Float>], _ observations: [BundleAdjustment.Observation],
    _ parameters: BundleAdjustment.Parameters
) -> BundleAdjustment.Result {
    BundleAdjustment.refine(
        state: .init(viewmats: viewmats, points: points),
        intrinsics: Array(repeating: k, count: viewmats.count), observations: observations, parameters: parameters)
}

/// Moved cameras and points come back to a residual below a tenth of the first, without a step that
/// raises it, and camera 0 stays fixed: from a small move, and from one of 0.3 m, where the
/// linearization is poor.
@Test(arguments: [Float(0.05), 0.3])
func bundleAdjustmentConverges(move: Float) {
    let points = ringOfPoints(12, radius: 0.6)
    var moved = threeCameras
    moved[1][3] += move; moved[1][7] += 0.03
    moved[2][3] -= 0.08; moved[2][11] += 0.06
    let result = refine(moved, points.map { $0 + SIMD3(0.02, -0.01, 0) }, observations(of: points, from: threeCameras, k),
                        .init(iterations: 8, lmInitialDamping: 1e-3))
    let norms = result.residualNorms
    #expect(norms[0] > 1, "the moved cameras should give a residual to reduce")
    #expect(norms.last! < 0.1 * norms[0], "\(norms)")
    #expect(zip(norms, norms.dropFirst()).allSatisfy { $1 <= 1.1 * $0 }, "\(norms)")
    #expect(result.state.viewmats[0] == threeCameras[0])
}

/// With one observation turned into a +200 px outlier, Huber gives a pose closer to ground truth
/// than pure L2.
@Test
func bundleAdjustmentHuberSuppressesOutlier() {
    let points = ringOfPoints(12, radius: 0.6)
    var observed = observations(of: points, from: threeCameras, k)
    observed[0] = .init(cameraIndex: 0, pointIndex: 0, pixel: observed[0].pixel + 200)
    var moved = threeCameras
    moved[1][3] += 0.02
    moved[2][3] -= 0.02
    // One step (more of them break the L2's linearization on the outlier).
    func camera2Error(huber: Float?) -> Float {
        let result = refine(moved, points, observed, .init(iterations: 1, huberThreshold: huber, lmInitialDamping: 0.01))
        return simd_distance(toCamera(.zero, result.state.viewmats[2]), toCamera(.zero, threeCameras[2]))
    }
    let huber = camera2Error(huber: 2), l2 = camera2Error(huber: nil)
    #expect(huber < l2, "Huber \(huber) m, L2 \(l2) m")
}

/// The scale-aware gauge removes only the baseline-axis (cam0→cam1) component from camera 1's
/// translation update. With camera 0 fixed, the only gauge freedom left is the global scale ("shift
/// cam 1 along the baseline and scale all point depths proportionally", a null direction for
/// reprojection error); the two orthogonal components are set by the data and converge to ground
/// truth. Baseline on the x axis; noise on cam 1's x (gauge) and y/z (orthogonal).
@Test
func bundleAdjustmentScaleAwareGaugeConstrainsCam1Translation() {
    let truth = [Float(-0.5), 0.5].map { viewmat(center: SIMD3($0, 0, 0)) }
    let points = ringOfPoints(8, radius: 0.4)
    var moved = truth
    for row in 0..<3 { moved[1][row * 4 + 3] += 0.05 }
    let result = refine(moved, points, observations(of: points, from: truth, k),
                        .init(iterations: 5, scaleAwareGauge: true)).state.viewmats

    // The 0.05 noise along the baseline remains, as gauge. The y/z noise tilts the baseline ~3° off
    // world x, so the y/z correction and rotation terms leak a few mm into x; the threshold is 1/5 of
    // the noise.
    #expect(abs(result[1][3] - moved[1][3]) < 1e-2)
    // The orthogonal components converge to the truth, 0.
    #expect(abs(result[1][7]) < 1e-4 && abs(result[1][11]) < 1e-4)
    // The invariant itself: the length of the baseline, i.e. the global scale. Without the gauge the
    // x noise changes it by ~5%.
    func baseline(_ vms: [[Float]]) -> Float {
        simd_distance(FrameSubsampler.cameraCenter(viewmat: vms[0]), FrameSubsampler.cameraCenter(viewmat: vms[1]))
    }
    #expect(abs(baseline(result) - baseline(moved)) < 1e-2)
}
