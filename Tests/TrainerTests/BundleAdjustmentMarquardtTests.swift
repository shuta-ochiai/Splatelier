// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Regression tests on synthetic scenes at capture-data scale (focal length ~760 px, subject ~1 m),
// with the parameters of the iterative refinement. An earlier damping, an absolute λ=1 on the reduced
// system's diagonal, did nothing against Hessian diagonals of ~1e6 at this scale: every step was
// rejected and the poses never moved.

import simd
import Testing
@testable import Trainer

private let k: Intrinsics = (fx: 760, fy: 760, cx: 540, cy: 405)

/// Cameras on an arc around a box of points 0.6-1.1 m away, turning about y.
private struct ArcScene {
    var rng: TestLCG64
    let truth: [[Float]]
    let points: [SIMD3<Float>]
    var observations: [BundleAdjustment.Observation] = []

    init(seed: UInt64, cameras n: Int, stepDegrees: Float, points count: Int) {
        rng = TestLCG64(seed: seed)
        truth = (0..<n).map { i in
            let degrees = (Float(i) - Float(n - 1) / 2) * stepDegrees, a = degrees * .pi / 180
            return viewmat(rotation(degrees: degrees, axis: SIMD3(0, 1, 0)),
                           center: SIMD3(-0.8 * sin(a), 0.01 * Float(i % 3), 0.8 - 0.8 * cos(a)))
        }
        var points: [SIMD3<Float>] = []
        for _ in 0..<count {
            points.append(SIMD3((rng.next() - 0.5) * 0.6, (rng.next() - 0.5) * 0.45, 0.6 + rng.next() * 0.5))
        }
        self.points = points
    }

    /// Camera `c` sees point `j` with Gaussian noise of `sigma` px, inside a 1080 x 810 image.
    mutating func observe(camera c: Int, point j: Int, sigma: Float = 0.3, outliers: Float = 0) {
        guard var pixel = project(points[j], truth[c], k) else { return }
        pixel += sigma * SIMD2(rng.gauss(), rng.gauss())
        if rng.next() < outliers { pixel += SIMD2(20 + 20 * rng.next(), -20 - 20 * rng.next()) }
        guard pixel.x >= 0, pixel.x < 1080, pixel.y >= 0, pixel.y < 810 else { return }
        observations.append(.init(cameraIndex: c, pointIndex: j, pixel: pixel))
    }

    /// The true pose of camera `c` turned by `degrees` in place, its center moved by `shift`.
    func turned(_ c: Int, degrees: Float, axis: SIMD3<Float>, shift: SIMD3<Float> = .zero) -> [Float] {
        viewmat(rotation(degrees: degrees, axis: axis) * rotation(of: truth[c]),
                center: FrameSubsampler.cameraCenter(viewmat: truth[c]) + shift)
    }

    /// Refines from `start`, which is also the prior unless another one is given, and returns how far
    /// camera `c`'s rotation ends up from the truth.
    func rotationErrors(from start: [[Float]], prior: [[Float]], _ parameters: BundleAdjustment.Parameters) -> [Float] {
        let result = BundleAdjustment.refine(
            state: .init(viewmats: start, points: points), intrinsics: Array(repeating: k, count: truth.count),
            observations: observations, parameters: parameters, priorViewmats: prior)
        return zip(result.state.viewmats, truth).map { angleDegrees(rotation(of: $0), rotation(of: $1)) }
    }
}

private func refinementDefaults(iterations: Int) -> BundleAdjustment.Parameters {
    var p = IterativeGeometricRefinement.Parameters().baParameters
    p.iterations = iterations
    return p
}

/// The whole refinement (BA → re-triangulation → outlier removal, up to 3 rounds) on over 1000
/// points, which is the GPU Schur path.
@Test
func marquardtBARefinesPhoneScalePosesOnGPUSchurPath() {
    let nCam = 12
    var scene = ArcScene(seed: 42, cameras: nCam, stepDegrees: 2.5, points: 3000)
    // As with real ORB matches, half the points are seen only by 2 consecutive cameras (small
    // parallax, so the per-point Hessian H_pp is nearly singular). The other half are tracks over 4
    // consecutive cameras (like ARKit tracks / loop matches; they pin the poses down uniquely). 5%
    // of observations are outliers off by 20-40 px.
    for j in scene.points.indices {
        let span = j % 2 == 0 ? 2 : 4, first = (j / 2) % (nCam - span + 1)
        for c in first..<(first + span) { scene.observe(camera: c, point: j, outliers: 0.05) }
    }
    // 0.3° rotation and 5 mm translation noise on every pose except camera 0 (gauge-fixed), 5 mm on
    // the points too.
    var start = scene.truth
    for c in 1..<nCam {
        start[c] = scene.turned(c, degrees: 0.3, axis: scene.rng.gaussVector(), shift: 0.005 * scene.rng.gaussVector())
    }
    let points = scene.points.map { $0 + 0.005 * scene.rng.gaussVector() }
    let intrinsics = Array(repeating: k, count: nCam)

    let state = BundleAdjustment.State(viewmats: start, points: points)
    let before = BundleAdjustment.residualNorm(state: state, intrinsics: intrinsics, observations: scene.observations)
    let result = IterativeGeometricRefinement.refine(
        state: state, intrinsics: intrinsics, observations: scene.observations, log: { _ in })
    let after = BundleAdjustment.residualNorm(
        state: result.state, intrinsics: intrinsics, observations: result.observations)
    #expect(after < 0.5 * before && after < 0.6, "residual \(before) → \(after) px, the noise is 0.3 px")

    // With a narrow field of view and points linked only across nearby frames, absolute rotation vs
    // ground truth can accumulate error along the chain (several solutions have nearly the same
    // residual), so evaluate the relative rotation between neighbors, which the problem determines.
    func neighborError(_ vms: [[Float]]) -> Float {
        func step(_ v: [[Float]], _ i: Int) -> simd_float3x3 { rotation(of: v[i + 1]) * rotation(of: v[i]).transpose }
        return (0..<(nCam - 1)).map { angleDegrees(step(vms, $0), step(scene.truth, $0)) }.reduce(0, +) / Float(nCam - 1)
    }
    let wrong = neighborError(start), left = neighborError(result.state.viewmats)
    #expect(left < 0.5 * wrong, "rotation between neighbors off by \(wrong)° → \(left)°")
}

/// A camera with very few, very noisy observations has an orientation the data alone cannot fix.
/// With the priors on ARKit poses (IGR default: loose on the poses, tight on the motion between
/// consecutive cameras), that camera stays near its prior pose.
@Test
func posePriorHoldsWeaklyObservedCamera() {
    let last = 5
    var scene = ArcScene(seed: 11, cameras: last + 1, stepDegrees: 4, points: 1500)
    // The last camera observes only 6 points, with 3 px noise.
    for j in scene.points.indices { for c in 0..<last { scene.observe(camera: c, point: j) } }
    for j in 0..<6 { scene.observe(camera: last, point: j, sigma: 3) }
    // It starts off by 0.4°. The prior poses are ground truth.
    var start = scene.truth
    start[last] = scene.turned(last, degrees: 0.4, axis: SIMD3(1, 0.3, -0.2))

    let withPrior = refinementDefaults(iterations: 20)
    var noPrior = withPrior
    noPrior.priorRotationSigmaDeg = nil; noPrior.priorPositionSigma = nil
    noPrior.relativePriorRotationSigmaDeg = nil; noPrior.relativePriorPositionSigma = nil
    let held = scene.rotationErrors(from: start, prior: scene.truth, withPrior)[last]
    let free = scene.rotationErrors(from: start, prior: scene.truth, noPrior)[last]
    #expect(held < 0.8 * free && held < 0.4, "with prior \(held)°, without \(free)°")
}

/// The prior trajectory has a step (its source re-anchored the second half by 1° and 3 cm), and
/// the two halves are tied only by a few shared points. The absolute pose prior holds the second
/// half at the stepped poses; with the relative prior between consecutive cameras only the edge
/// across the step disagrees, its Huber cap lets go, and the shared points pull the second half
/// back.
@Test
func relativePriorLetsGoOfAStepInThePriorTrajectory() {
    var scene = ArcScene(seed: 7, cameras: 6, stepDegrees: 4, points: 740)
    // 350 points per half seen only by that half, 40 seen by every camera.
    for j in scene.points.indices {
        for c in j < 350 ? 0...2 : j < 700 ? 3...5 : 0...5 { scene.observe(camera: c, point: j) }
    }
    // Prior and start: ground truth, with cameras 3...5 moved rigidly.
    let step = rotation(degrees: 1, axis: SIMD3(0.3, 1, 0.2))
    let stepped = scene.truth.enumerated().map { c, vm in
        c < 3 ? vm : viewmat(rotation(of: vm) * step.transpose,
                             center: step * FrameSubsampler.cameraCenter(viewmat: vm) + SIMD3(0.03, 0, 0))
    }
    var absolute = refinementDefaults(iterations: 30)
    absolute.priorRotationSigmaDeg = 0.25; absolute.priorPositionSigma = 0.01
    absolute.relativePriorRotationSigmaDeg = nil; absolute.relativePriorPositionSigma = nil
    let held = scene.rotationErrors(from: stepped, prior: stepped, absolute)[3...].max()!
    let freed = scene.rotationErrors(from: stepped, prior: stepped, refinementDefaults(iterations: 30))[3...].max()!
    #expect(freed < 0.5 * held && freed < 0.3, "default prior \(freed)°, absolute prior only \(held)°")
}
