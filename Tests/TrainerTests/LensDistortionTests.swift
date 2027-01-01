// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Estimating radial lens distortion (k1, k2) and undistorting images.

import Foundation
import MLX
import simd
import Testing
@testable import Trainer

@Suite struct LensDistortionTests {

    static let width = 640, height = 480
    static let k: Intrinsics = (fx: 500, fy: 500, cx: 320, cy: 240)

    /// Distorted observations of points in a box seen from 8 cameras lined up along x (no
    /// rotation).
    static func syntheticScene(
        distortion: RadialDistortion, noisePx: Float = 0
    ) -> (state: BundleAdjustment.State, observations: [BundleAdjustment.Observation]) {
        var rng = TestLCG64(seed: 7)
        let viewmats: [[Float]] = (0..<8).map { i in
            viewmat(center: SIMD3(Float(i) * 0.15 - 0.5, 0, 0))
        }
        let points: [SIMD3<Float>] = (0..<600).map { _ in
            SIMD3(rng.uniform(-2.6, 2.6), rng.uniform(-1.9, 1.9), rng.uniform(2.0, 4.0))
        }
        var obs: [BundleAdjustment.Observation] = []
        for (c, vm) in viewmats.enumerated() {
            for (j, p) in points.enumerated() {
                let pc = toCamera(p, vm)
                let pd = distortion.distort(SIMD2(pc.x / pc.z, pc.y / pc.z))
                let uv = SIMD2(k.fx * pd.x + k.cx + noisePx * rng.uniform(-1, 1),
                               k.fy * pd.y + k.cy + noisePx * rng.uniform(-1, 1))
                guard uv.x >= 0, uv.y >= 0, uv.x < Float(width), uv.y < Float(height) else { continue }
                obs.append(BundleAdjustment.Observation(cameraIndex: c, pointIndex: j, pixel: uv))
            }
        }
        return (BundleAdjustment.State(viewmats: viewmats, points: points), obs)
    }

    static func problem(
        _ scene: (state: BundleAdjustment.State, observations: [BundleAdjustment.Observation]),
        parameters: LensDistortionEstimation.Parameters = .init()
    ) -> LensDistortionEstimation.Problem {
        let n = scene.state.viewmats.count
        return LensDistortionEstimation.Problem(
            state: scene.state, intrinsics: Array(repeating: k, count: n),
            sizes: Array(repeating: (width: width, height: height), count: n),
            observations: scene.observations, inlierObservations: scene.observations,
            parameters: parameters)
    }

    @Test func undistortInvertsDistort() {
        let d = RadialDistortion(k1: -0.08, k2: 0.02)
        for p in [SIMD2<Float>(0, 0), SIMD2(0.3, -0.2), SIMD2(-0.6, 0.45), SIMD2(0.7, 0.5)] {
            guard let back = d.undistort(d.distort(p)) else {
                Issue.record("undistort failed for \(p)")
                continue
            }
            #expect(simd_length(back - p) < 1e-5)
        }
        let uv = SIMD2<Float>(37.5, 451.5)
        let pd = SIMD2((uv.x - Self.k.cx) / Self.k.fx, (uv.y - Self.k.cy) / Self.k.fy)
        let u = d.undistortPixel(uv, Self.k)!
        let pu = SIMD2((u.x - Self.k.cx) / Self.k.fx, (u.y - Self.k.cy) / Self.k.fy)
        #expect(simd_length(d.distort(pu) - pd) < 1e-5)
        #expect(d.roundTripValid(Self.k, width: Self.width, height: Self.height))
    }

    /// Where the distorted radius is not monotonic (no inverse exists), the inverse map reports
    /// failure and the round-trip check fails.
    @Test func undistortFailsBeyondInvertibleRange() {
        // r·(1 − 0.5 r²) peaks at 0.544 at r = 0.816. Distorted radii beyond that have no solution.
        let d = RadialDistortion(k1: -0.5, k2: 0)
        #expect(d.undistort(SIMD2(0.6, 0)) == nil)
        #expect(d.undistort(SIMD2(0.3, 0)) != nil)
        // An image whose corner normalized radius is 0.8 (> 0.544) fails the round-trip check.
        #expect(!d.roundTripValid(Self.k, width: Self.width, height: Self.height))
    }

    /// k1, k2 are recovered from noisy observations and adopted, also when the BA points have shifted
    /// to absorb the distortion (points and k are solved jointly).
    @Test(arguments: [Float(0), 0.02])
    func estimateRecoversSyntheticDistortion(pointShift: Float) {
        let truth = RadialDistortion(k1: -0.06, k2: 0.015)
        var scene = Self.syntheticScene(distortion: truth, noisePx: 0.4)
        var rng = TestLCG64(seed: 11)
        scene.state = BundleAdjustment.State(
            viewmats: scene.state.viewmats, points: scene.state.points.map { $0 + pointShift * rng.vector() })
        let p = Self.problem(scene)
        let est = p.estimate(.init())
        #expect(est.accepted, "\(est.rejectReason ?? "")")
        #expect(abs(est.distortion.k1 - truth.k1) < 0.003)
        #expect(abs(est.distortion.k2 - truth.k2) < 0.005)
        #expect(abs(est.cornerShiftPx - p.cornerShiftPx(truth)) < 0.3)
        // After correction the outer residuals shrink.
        let before = p.radialProfile(distortion: .none), after = p.radialProfile(distortion: est.distortion)
        #expect(after.last!.medianPx < 0.5 * before.last!.medianPx)
    }

    /// Points seen from only 2 views are not used for estimation by default (track length 3 or
    /// more).
    @Test func estimateIgnoresTwoViewTracks() {
        let truth = RadialDistortion(k1: -0.06, k2: 0.015)
        var scene = Self.syntheticScene(distortion: truth, noisePx: 0.3)
        var seen = [Int: Int]()
        scene.observations = scene.observations.filter { o in
            seen[o.pointIndex, default: 0] += 1
            return seen[o.pointIndex]! <= 2
        }
        let strict = Self.problem(scene).estimate(.init())
        #expect(strict.pointCount == 0)
        #expect(!strict.accepted)
        let loose = LensDistortionEstimation.Parameters(minTrackLength: 2)
        let est = Self.problem(scene, parameters: loose).estimate(loose)
        #expect(est.pointCount > 0)
        #expect(abs(est.distortion.k1 - truth.k1) < 0.01)
    }

    /// Without distortion it is not adopted (correction below the threshold).
    @Test func estimateRejectsWithoutDistortion() {
        let p = Self.problem(Self.syntheticScene(distortion: .none, noisePx: 0.5))
        let est = p.estimate(.init())
        #expect(!est.accepted)
        #expect(abs(est.cornerShiftPx) < 0.5)
    }

    /// Without observations near the image edges k is undetermined, so it is not adopted.
    @Test func estimateRejectsWithoutEdgeObservations() {
        let truth = RadialDistortion(k1: -0.06, k2: 0.015)
        var scene = Self.syntheticScene(distortion: truth, noisePx: 0.5)
        scene.observations = scene.observations.filter {
            abs($0.pixel.x - Self.k.cx) < 120 && abs($0.pixel.y - Self.k.cy) < 90
        }
        let est = Self.problem(scene).estimate(.init(minObservations: 100))
        #expect(!est.accepted)
    }

    /// When BA returns ground truth, the alternating estimation converges in one correction and
    /// returns the true distortion.
    @Test func refineAlternatingConverges() {
        let truth = RadialDistortion(k1: -0.06, k2: 0.015)
        let scene = Self.syntheticScene(distortion: truth, noisePx: 0.3)
        let n = scene.state.viewmats.count
        let initial = IterativeGeometricRefinement.Result(
            state: scene.state, observations: scene.observations, rounds: [])
        var solveCalls = 0
        var logs: [String] = []
        let (_, d) = LensDistortionEstimation.refineAlternating(
            initial: initial, intrinsics: Array(repeating: Self.k, count: n),
            sizes: Array(repeating: (width: Self.width, height: Self.height), count: n),
            observations: scene.observations, parameters: .init(maxAlternations: 3),
            solve: { obs in
                solveCalls += 1
                return IterativeGeometricRefinement.Result(state: scene.state, observations: obs, rounds: [])
            },
            log: { logs.append($0) })
        #expect(solveCalls == 1)
        #expect(logs.contains { $0.contains("converged") })
        #expect(abs(d.k1 - truth.k1) < 0.003)
    }

    @Test func refineAlternatingDisabledIsIdentity() {
        let scene = Self.syntheticScene(distortion: RadialDistortion(k1: -0.06, k2: 0), noisePx: 0)
        let initial = IterativeGeometricRefinement.Result(
            state: scene.state, observations: scene.observations, rounds: [])
        let (_, d) = LensDistortionEstimation.refineAlternating(
            initial: initial, intrinsics: [], sizes: [], observations: scene.observations,
            parameters: .disabled, solve: { _ in fatalError("must not re-solve") }, log: { _ in })
        #expect(d.isNone)
    }

    /// Barrel shrinks the focal length to widen the field of view; pincushion stretches it to avoid
    /// black borders. No distortion keeps K as is.
    @Test func undistortedIntrinsicsKeepsBorderInside() {
        let k = Self.k
        let same = LensUndistortion.undistortedIntrinsics(k, width: Self.width, height: Self.height, distortion: .none)
        #expect(same?.fx == k.fx)
        for (d, shrinks) in [(RadialDistortion(k1: -0.05, k2: 0), true), (RadialDistortion(k1: 0.05, k2: 0), false)] {
            guard let t = LensUndistortion.undistortedIntrinsics(
                k, width: Self.width, height: Self.height, distortion: d) else {
                Issue.record("no crop found for \(d)")
                continue
            }
            #expect(shrinks ? t.fx < k.fx : t.fx > k.fx)
            #expect(t.cx == k.cx && t.cy == k.cy)
            // The output's 4 corners and edge midpoints all sample within the range of input pixel
            // centers.
            let w = Float(Self.width), h = Float(Self.height)
            for (u, v) in [(0.5, 0.5), (w - 0.5, 0.5), (0.5, h - 0.5), (w - 0.5, h - 0.5),
                           (w / 2, 0.5), (0.5, h / 2)] as [(Float, Float)] {
                let p = d.distort(SIMD2((u - t.cx) / t.fx, (v - t.cy) / t.fy))
                let ui = k.fx * p.x + k.cx, vi = k.fy * p.y + k.cy
                // The search picks right at the boundary (1e-3 px tolerance), so the check allows a
                // 0.01 px margin.
                #expect(ui >= 0.49 && ui <= w - 0.49 && vi >= 0.49 && vi <= h - 0.49, "\(d): (\(ui), \(vi))")
            }
        }
    }

    /// With no distortion and the same K, pixels are unchanged (Catmull-Rom is the identity at
    /// integer positions).
    @Test func undistortImageIdentity() {
        var rng = TestLCG64(seed: 3)
        let h = 24, w = 32
        let bytes = (0..<(h * w * 3)).map { _ in UInt8(rng.uniform(0, 255.99)) }
        let image = MLXArray(bytes, [h, w, 3])
        let k: Intrinsics = (fx: 30, fy: 30, cx: 16, cy: 12)
        let out = LensUndistortion.undistortImage(image, source: k, target: k, distortion: .none)
        #expect(out.dtype == .uint8)
        #expect(out.asArray(UInt8.self) == bytes)
    }

    /// The kernel matches a naive bicubic implementation pixel for pixel (a high-frequency noise image also
    /// catches tap offset errors).
    @Test func undistortImageMatchesCPUReference() {
        var rng = TestLCG64(seed: 5)
        let h = 37, w = 53
        let pixels = (0..<(h * w * 3)).map { _ in rng.next() }
        let source: Intrinsics = (fx: 40, fy: 41, cx: 26.3, cy: 18.1)
        let target: Intrinsics = (fx: 40 * 1.03, fy: 41 * 1.03, cx: 26.3, cy: 18.1)
        let d = RadialDistortion(k1: 0.07, k2: -0.04)
        func weights(_ t: Float) -> [Float] {
            let t2 = t * t, t3 = t2 * t
            return [0.5 * (-t3 + 2 * t2 - t), 0.5 * (3 * t3 - 5 * t2 + 2),
                    0.5 * (-3 * t3 + 4 * t2 + t), 0.5 * (t3 - t2)]
        }
        var expected: [Float] = []
        for y in 0..<h {
            for x in 0..<w {
                let xu = (Float(x) + 0.5 - target.cx) / target.fx
                let yu = (Float(y) + 0.5 - target.cy) / target.fy
                let f = d.factor(r2: xu * xu + yu * yu)
                let ui = source.fx * xu * f + source.cx - 0.5
                let vi = source.fy * yu * f + source.cy - 0.5
                let x0 = ui.rounded(.down), y0 = vi.rounded(.down)
                let wx = weights(ui - x0), wy = weights(vi - y0)
                for c in 0..<3 {
                    var v: Float = 0
                    for j in 0..<4 {
                        let sy = min(max(Int(y0) + j - 1, 0), h - 1)
                        for i in 0..<4 {
                            let sx = min(max(Int(x0) + i - 1, 0), w - 1)
                            v += wy[j] * wx[i] * pixels[(sy * w + sx) * 3 + c]
                        }
                    }
                    expected.append(v)
                }
            }
        }
        let image = MLXArray(pixels, [h, w, 3]), reference = MLXArray(expected)
        let undistorted = LensUndistortion.undistortImage(image, source: source, target: target, distortion: d)
        #expect(maxAbsDiff(undistorted, MLX.clip(reference, min: 0, max: 1)) < 1e-4)
    }
}
