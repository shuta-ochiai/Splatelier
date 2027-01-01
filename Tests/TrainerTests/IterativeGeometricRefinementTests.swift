// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Iterative Geometric Refinement (PocketGS Operator G, end of Sec. III-A 2).

import simd
import Testing
@testable import Trainer

private let k: Intrinsics = (fx: 100, fy: 100, cx: 50, cy: 50)

private func cameras(atX xs: Float...) -> [[Float]] { xs.map { viewmat(center: SIMD3($0, 0, 0)) } }

/// With 2 cameras + 1 point and noise-free observations, DLT re-triangulation returns to GT from a
/// far-off initial value.
@Test
func retriangulateRecoversGroundTruth() {
    let viewmats = cameras(atX: -0.5, 0.5), truth = SIMD3<Float>(0.2, -0.1, 3)
    let found = IterativeGeometricRefinement.retriangulate(
        state: .init(viewmats: viewmats, points: [SIMD3(0, 0, 1)]), intrinsics: [k, k],
        observations: observations(of: [truth], from: viewmats, k))[0]
    #expect(simd_distance(found, truth) < 1e-3)
}

@Test
func filterBehindCameraDropsBehindObs() {
    let kept = IterativeGeometricRefinement.filterBehindCamera(
        state: .init(viewmats: cameras(atX: 0), points: [SIMD3(0, 0, 3), SIMD3(0, 0, -3)]),
        observations: (0..<2).map { .init(cameraIndex: 0, pointIndex: $0, pixel: .zero) })
    #expect(kept.map(\.pointIndex) == [0])
}

@Test
func filterReprojectionDropsBadObs() {
    // The point projects to (50, 50); the observations are off by 0, 10 and ~1.4 px.
    let pixels = [SIMD2<Float>(50, 50), SIMD2(60, 50), SIMD2(51, 51)]
    let kept = IterativeGeometricRefinement.filterReprojection(
        state: .init(viewmats: cameras(atX: 0), points: [SIMD3(0, 0, 1)]), intrinsics: [k],
        observations: pixels.map { .init(cameraIndex: 0, pointIndex: 0, pixel: $0) }, thresholdPx: 2)
    #expect(kept.map(\.pixel) == [pixels[0], pixels[2]])
}

/// Of two points, one 100 m away (triangulation angle ~1°) and one 3 m away (~37°), a limit of 2°
/// keeps the near one.
@Test
func filterTriangulationAngleDropsLowAngle() {
    let viewmats = cameras(atX: -1, 1), points = [SIMD3<Float>(0, 0, 100), SIMD3(0, 0, 3)]
    let kept = IterativeGeometricRefinement.filterTriangulationAngle(
        points: points, intrinsics: [k, k], observations: observations(of: points, from: viewmats, k),
        viewmats: viewmats, minAngleRadians: 2 * .pi / 180)
    #expect(kept.map(\.pointIndex) == [1, 1])
}

/// 3 cameras + 8 points + 1 outlier observation (+30 px). Iterating drops the outlier and the final
/// BA residual is under 1 px.
@Test
func iterativeRefinementConvergesAndDropsOutlier() {
    let k: Intrinsics = (300, 300, 128, 128)
    let truth = cameras(atX: -0.6, 0, 0.6), points = ringOfPoints(8, radius: 0.4)
    var observed = observations(of: points, from: truth, k)
    observed[0] = .init(cameraIndex: 0, pointIndex: 0, pixel: observed[0].pixel + SIMD2(30, 0))
    var moved = truth
    moved[1][3] += 0.02
    moved[2][3] -= 0.01

    let result = IterativeGeometricRefinement.refine(
        state: .init(viewmats: moved, points: points), intrinsics: [k, k, k], observations: observed,
        parameters: .init(maxRounds: 3, reprojectionThresholdPx: 3), log: { _ in })
    #expect(!result.observations.contains(observed[0]))
    #expect(result.rounds.last!.baResidualPx < 1)
}

/// A small object 30 cm away, and cameras that drifted 8 to 20 mm (as many pixels), with rounds too short to bring them
/// back at once: a 2 px threshold from the start throws true matches away for good, a first threshold of 32 px that is
/// halved every round keeps them all.
@Test
func wideFirstThresholdRecoversDriftedCameras() {
    let k: Intrinsics = (300, 300, 128, 128)
    let truth = cameras(atX: -0.06, -0.03, 0, 0.03, 0.06)
    let points = ringOfPoints(24, radius: 0.4).map { $0 / 10 }
    let observed = observations(of: points, from: truth, k)
    var moved = truth
    moved[2][3] += 0.012
    moved[3][7] -= 0.02
    moved[4][3] -= 0.008
    func refine(first: Float?) -> IterativeGeometricRefinement.Result {
        var parameters = IterativeGeometricRefinement.Parameters(
            maxRounds: 3, baIterationsPerRound: 1, reprojectionThresholdPx: 2)
        parameters.firstReprojectionThresholdPx = first
        return IterativeGeometricRefinement.refine(
            state: .init(viewmats: moved, points: points), intrinsics: [Intrinsics](repeating: k, count: 5),
            observations: observed, parameters: parameters, log: { _ in })
    }
    let tight = refine(first: nil), wide = refine(first: 32)
    #expect(tight.observations.count < observed.count * 3 / 4)
    #expect(wide.observations.count == observed.count)
    #expect(wide.rounds.last!.baResidualPx < tight.rounds.last!.baResidualPx)
}
