// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The lens shared by all cameras (focal scale, k1, k2) as BA unknowns beside the principal points: the step
// against a dense solve with finite-difference Jacobians, and recovery of a known lens on the GPU path.

import Accelerate
import Foundation
import simd
import Testing
@testable import Trainer

@Suite struct BundleAdjustmentSharedCameraTests {

    typealias Base = BundleAdjustmentPointQRTests

    /// Projection in double precision: pose moved by the left perturbation `d` ([ω, v]), principal point by
    /// `offset`, `lens` = (focal scale, k1, k2).
    static func project(_ vm: [Float], _ d: [Double], _ p: SIMD3<Double>, _ offset: SIMD2<Double>, _ lens: SIMD3<Double>) -> SIMD2<Double> {
        let (R, O) = BundleAdjustment.PosePrior.perturbed(
            BundleAdjustment.PosePrior.rot(vm), BundleAdjustment.PosePrior.center(vm), d)
        let c = R * (p - O), n = SIMD2(c.x / c.z, c.y / c.z), r2 = simd_length_squared(n)
        let f = lens.x * (1 + lens.y * r2 + lens.z * r2 * r2), k = Base.k
        return SIMD2(Double(k.fx) * f * n.x + Double(k.cx) + offset.x, Double(k.fy) * f * n.y + Double(k.cy) + offset.y)
    }

    @Test func stepMatchesDenseFiniteDifferenceSolve() {
        let nPt = 40
        var (state, observations) = Base.scene(points: nPt, farFraction: 0, distortion: RadialDistortion(k1: 0.02, k2: -0.03))
        state.distortion = RadialDistortion(k1: 0.03, k2: -0.02)
        state.focalScale = 1.004
        let nCam = state.viewmats.count
        state.principalPointOffsets = (0..<nCam).map { SIMD2(Float($0 % 3) - 1, 0.5 * Float($0 % 4)) }
        let huber: Float = 2, lambda = 1e-2, weight = 0.05, focalWeight = 1e4

        // Unknowns: 6 per camera but the first | 2 per camera | lens | 3 per point
        let pOff = 6 * (nCam - 1), lOff = pOff + 2 * nCam, xOff = lOff + 3, D = xOff + 3 * nPt
        let lens = SIMD3(Double(state.focalScale), Double(state.distortion.k1), Double(state.distortion.k2))
        var H = [Double](repeating: 0, count: D * D), g = [Double](repeating: 0, count: D)
        let zero = [Double](repeating: 0, count: 6), h = 1e-6
        for o in observations {
            let c = o.cameraIndex, vm = state.viewmats[c], X = SIMD3<Double>(state.points[o.pointIndex])
            let s = SIMD2<Double>(state.principalPointOffsets[c])
            let r = Self.project(vm, zero, X, s, lens) - SIMD2<Double>(o.pixel)
            let w = min(1, Double(huber) / max(simd_length(r), 1e-12))
            var columns: [(index: Int, J: SIMD2<Double>)] = []
            func add(_ index: Int, _ f: (Double) -> SIMD2<Double>) { columns.append((index, (f(h) - f(-h)) / (2 * h))) }
            for a in 0..<6 where c > 0 { add(6 * (c - 1) + a) { var d = zero; d[a] = $0; return Self.project(vm, d, X, s, lens) } }
            for a in 0..<2 { add(pOff + 2 * c + a) { var d = s; d[a] += $0; return Self.project(vm, zero, X, d, lens) } }
            for a in 0..<3 { add(lOff + a) { var d = lens; d[a] += $0; return Self.project(vm, zero, X, s, d) } }
            for a in 0..<3 { add(xOff + 3 * o.pointIndex + a) { var d = X; d[a] += $0; return Self.project(vm, zero, d, s, lens) } }
            for (i, Ji) in columns {
                g[i] -= w * simd_dot(Ji, r)
                for (j, Jj) in columns { H[i * D + j] += w * simd_dot(Ji, Jj) }
            }
        }
        for c in 0..<nCam {
            for a in 0..<2 {
                H[(pOff + 2 * c + a) * (D + 1)] += weight
                g[pOff + 2 * c + a] -= weight * Double(state.principalPointOffsets[c][a])
            }
        }
        H[lOff * (D + 1)] += focalWeight
        g[lOff] -= focalWeight * (lens.x - 1)
        for i in 0..<D { H[i * (D + 1)] = H[i * (D + 1)] * (1 + lambda) + 1e-9 }
        var n = __LAPACK_int(D), lda = n, ldb = n, nrhs = __LAPACK_int(1), info = __LAPACK_int(0)
        var uplo = Int8(UInt8(ascii: "U"))
        dposv_(&uplo, &n, &nrhs, &H, &lda, &g, &ldb, &info)
        #expect(info == 0)

        let next = BundleAdjustment.singleGaussNewtonStep(
            state: state, intrinsics: Array(repeating: Base.k, count: nCam), observations: observations,
            freezeFirstCamera: true, huberThreshold: huber, lmDamping: Float(lambda),
            principalPointWeight: Float(weight), focalWeight: Float(focalWeight))
        let step = [Double(next.focalScale - state.focalScale), Double(next.distortion.k1 - state.distortion.k1),
                    Double(next.distortion.k2 - state.distortion.k2)]
        for a in 0..<3 {
            #expect(abs(step[a] - g[lOff + a]) < 5e-3 * abs(g[lOff + a]) + 2e-7, "lens unknown \(a): \(step[a]), dense \(g[lOff + a])")
        }
        func check(_ got: [Double], _ first: Int, _ what: String) {
            let want = g[first ..< first + got.count]
            let worst = zip(got, want).map { abs($0 - $1) }.max()!, largest = want.map(abs).max()!
            #expect(worst < 3e-3 * largest, "\(what) step off by \(worst) of \(largest)")
        }
        check(zip(next.principalPointOffsets, state.principalPointOffsets).flatMap { [Double($0.x - $1.x), Double($0.y - $1.y)] }, pOff, "offset")
        check(zip(next.points, state.points).flatMap { a, b in (0..<3).map { Double(a[$0] - b[$0]) } }, xOff, "point")
    }

    /// Images of a lens 0.8 % longer than the given one: BA finds it, with its distortion, from the nominal lens
    /// and from beyond it, and the points and poses fit to the noise.
    @Test func recoversLens() {
        let truth = RadialDistortion(k1: 0.03, k2: -0.05), scale: Float = 1.008
        let (state, observations) = Base.scene(points: 3000, farFraction: 0.05, distortion: truth)
        let given: Intrinsics = (fx: Base.k.fx / scale, fy: Base.k.fy / scale, cx: Base.k.cx, cy: Base.k.cy)
        var p = BundleAdjustment.Parameters(iterations: 40, freezeFirstCamera: true, huberThreshold: 2, lmInitialDamping: 1e-3)
        p.principalPointSigmaPx = 0.5
        p.focalSigma = 0.02
        p.relativeTolerance = 1e-6
        p.freezeFirstCamera = false   // as the capture's last BA: a loose pose prior holds the gauge
        p.priorRotationSigmaDeg = 1
        p.priorPositionSigma = 0.04
        for start: Float in [1, 1.02] {
            var s = state
            s.focalScale = start
            let r = BundleAdjustment.refine(state: s, intrinsics: Array(repeating: given, count: s.viewmats.count),
                                            observations: observations, parameters: p, priorViewmats: state.viewmats)
            #expect(abs(r.state.focalScale - scale) < 1e-3, "focal scale \(r.state.focalScale) from \(start)")
            #expect(abs(r.state.distortion.k1 - truth.k1) < 4e-3 && abs(r.state.distortion.k2 - truth.k2) < 8e-3,
                    "k1 \(r.state.distortion.k1), k2 \(r.state.distortion.k2)")
            #expect(r.residualNorms.last! < 0.36)
        }
    }
}
