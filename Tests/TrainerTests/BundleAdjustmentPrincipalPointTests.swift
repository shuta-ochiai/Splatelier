// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Per-camera principal point offsets as BA unknowns: the step against a dense solve with
// finite-difference Jacobians, the GPU linearization against the CPU one, and recovery of known shifts.

import Accelerate
import Foundation
import simd
import Testing
@testable import Trainer

@Suite struct BundleAdjustmentPrincipalPointTests {

    typealias Base = BundleAdjustmentPointQRTests

    static let distortion = RadialDistortion(k1: 0.02, k2: -0.03)

    /// Projection in double precision with the pose moved by a left perturbation `d` ([ω, v]) and the
    /// principal point by `offset`.
    static func project(_ vm: [Float], _ d: [Double], _ p: SIMD3<Double>, _ offset: SIMD2<Double>) -> SIMD2<Double> {
        let (R, O) = BundleAdjustment.PosePrior.perturbed(
            BundleAdjustment.PosePrior.rot(vm), BundleAdjustment.PosePrior.center(vm), d)
        let c = R * (p - O)
        let n = SIMD2(c.x / c.z, c.y / c.z), r2 = simd_length_squared(n)
        let f = 1 + Double(distortion.k1) * r2 + Double(distortion.k2) * r2 * r2
        let k = Base.k
        return SIMD2(Double(k.fx) * f * n.x + Double(k.cx) + offset.x, Double(k.fy) * f * n.y + Double(k.cy) + offset.y)
    }

    /// One damped Gauss-Newton step equals the solution of the full normal equations over poses, offsets and
    /// points, whose Jacobians come from central differences.
    @Test func stepMatchesDenseFiniteDifferenceSolve() {
        let nPt = 40
        var (state, observations) = Base.scene(points: nPt, farFraction: 0, distortion: Self.distortion)
        state.distortion = Self.distortion
        let nCam = state.viewmats.count
        state.principalPointOffsets = (0..<nCam).map { SIMD2(Float($0 % 3) - 1, 0.5 * Float($0 % 4)) }
        let huber: Float = 2, lambda = 1e-2, weight = 0.05

        // Unknowns: 6 per camera but the first | 2 per camera | 3 per point
        let pOff = 6 * (nCam - 1), xOff = pOff + 2 * nCam, D = xOff + 3 * nPt
        var H = [Double](repeating: 0, count: D * D), g = [Double](repeating: 0, count: D)
        for o in observations {
            let c = o.cameraIndex, vm = state.viewmats[c], X = SIMD3<Double>(state.points[o.pointIndex])
            let s = SIMD2<Double>(state.principalPointOffsets[c])
            let zero = [Double](repeating: 0, count: 6)
            let r = Self.project(vm, zero, X, s) - SIMD2<Double>(o.pixel)
            let w = min(1, Double(huber) / max(simd_length(r), 1e-12))
            var columns: [(index: Int, J: SIMD2<Double>)] = []
            let h = 1e-6
            for a in 0..<6 where c > 0 {
                var d = zero; d[a] = h
                var m = zero; m[a] = -h
                columns.append((6 * (c - 1) + a, (Self.project(vm, d, X, s) - Self.project(vm, m, X, s)) / (2 * h)))
            }
            for a in 0..<2 {
                var d = SIMD2<Double>(0, 0); d[a] = h
                columns.append((pOff + 2 * c + a, (Self.project(vm, zero, X, s + d) - Self.project(vm, zero, X, s - d)) / (2 * h)))
            }
            for a in 0..<3 {
                var d = SIMD3<Double>(0, 0, 0); d[a] = h
                columns.append((xOff + 3 * o.pointIndex + a, (Self.project(vm, zero, X + d, s) - Self.project(vm, zero, X - d, s)) / (2 * h)))
            }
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
        for i in 0..<D { H[i * (D + 1)] = H[i * (D + 1)] * (1 + lambda) + 1e-9 }
        var n = __LAPACK_int(D), lda = n, ldb = n, nrhs = __LAPACK_int(1), info = __LAPACK_int(0)
        var uplo = Int8(UInt8(ascii: "U"))
        dposv_(&uplo, &n, &nrhs, &H, &lda, &g, &ldb, &info)
        #expect(info == 0)

        let next = BundleAdjustment.singleGaussNewtonStep(
            state: state, intrinsics: Array(repeating: Base.k, count: nCam), observations: observations,
            freezeFirstCamera: true, huberThreshold: huber, lmDamping: Float(lambda),
            principalPointWeight: Float(weight))
        var worstOffset = 0.0, worstPoint = 0.0, largestOffset = 0.0, largestPoint = 0.0
        for c in 0..<nCam {
            for a in 0..<2 {
                let step = Double(next.principalPointOffsets[c][a] - state.principalPointOffsets[c][a])
                worstOffset = max(worstOffset, abs(step - g[pOff + 2 * c + a]))
                largestOffset = max(largestOffset, abs(g[pOff + 2 * c + a]))
            }
        }
        for j in 0..<nPt {
            for a in 0..<3 {
                let step = Double(next.points[j][a] - state.points[j][a])
                worstPoint = max(worstPoint, abs(step - g[xOff + 3 * j + a]))
                largestPoint = max(largestPoint, abs(g[xOff + 3 * j + a]))
            }
        }
        #expect(worstOffset < 2e-3 * largestOffset, "offset step off by \(worstOffset) of \(largestOffset)")
        #expect(worstPoint < 2e-3 * largestPoint, "point step off by \(worstPoint) of \(largestPoint)")
        for c in 1..<nCam {
            let want = BundleAdjustment.applyLeftSE3Perturbation(
                viewmat: state.viewmats[c],
                omega: SIMD3(Float(g[6 * (c - 1)]), Float(g[6 * (c - 1) + 1]), Float(g[6 * (c - 1) + 2])),
                v: SIMD3(Float(g[6 * (c - 1) + 3]), Float(g[6 * (c - 1) + 4]), Float(g[6 * (c - 1) + 5])))
            #expect(zip(want, next.viewmats[c]).allSatisfy { abs($0 - $1) < 2e-5 })
        }
    }

    /// The offset rows from the GPU's linearization and point elimination match those from the
    /// double-precision ones.
    @Test func gpuMatchesCPU() {
        var (state, observations) = Base.scene(points: 3000, farFraction: 0.1, distortion: Self.distortion)
        state.distortion = Self.distortion
        let nCam = state.viewmats.count, extra = 2 * nCam, first = 6 * (nCam - 1), D = first + extra
        state.principalPointOffsets = (0..<nCam).map { SIMD2(Float($0 % 3) - 1, 0.5 * Float($0 % 4)) }
        let intr = Array(repeating: Base.k, count: nCam)
        let layout = BundleAdjustment.ObservationLayout(intrinsics: intr, observations: observations, nPt: state.points.count)
        var gpu = BundleAdjustment.reduceGPU(state: state, layout: layout, huberThreshold: 2, pointDamping: 1e-3,
                                             firstFree: 1, estimateDistortion: false, appendedRows: extra)
        let gpuDiagonal = BundleAdjustment.reducePrincipalPoints(
            lin: gpu.lin.asArray(Float.self), pdata: gpu.pdata.asArray(Float.self), layout: layout, huberThreshold: 2,
            firstFree: 1, first: first, dimension: D, lhs: &gpu.system.lhs, rhs: &gpu.system.rhs)
        let lin = BundleAdjustment.linearizeCPU(
            state: state, intrinsics: BundleAdjustment.shifted(intr, by: state.principalPointOffsets), layout: layout, huberThreshold: 2)
        let pdata = BundleAdjustment.pointQRCPU(lin: lin, layout: layout, lambda: 1e-3)
        var cpu = BundleAdjustment.pointReduceCPU(lin: lin, pdata: pdata, layout: layout, firstFree: 1,
                                                  estimateDistortion: false, appendedRows: extra)
        let cpuDiagonal = BundleAdjustment.reducePrincipalPoints(
            lin: lin, pdata: pdata, layout: layout, huberThreshold: 2, firstFree: 1, first: first, dimension: D,
            lhs: &cpu.lhs, rhs: &cpu.rhs)
        let relErr = Base.relErr
        #expect(relErr(gpu.system.lhs, cpu.lhs) < 1e-4)
        #expect(relErr(gpu.system.rhs, cpu.rhs) < 1e-3)
        #expect(relErr(gpuDiagonal, cpuDiagonal) < 1e-5)
        // Symmetric, as the Cholesky solve assumes
        for i in stride(from: 0, to: D, by: 7) {
            for j in stride(from: 0, to: D, by: 5) {
                #expect(abs(cpu.lhs[i * D + j] - cpu.lhs[j * D + i]) <= 1e-3 * max(1, abs(cpu.lhs[i * D + j])))
            }
        }
    }

    /// Shifted images: BA with free principal points finds the shifts and reaches the noise; without them it
    /// cannot, and the offsets stay unset.
    @Test func recoversShifts() {
        var (state, observations) = Base.scene(points: 3000, farFraction: 0.05, distortion: Self.distortion)
        state.distortion = Self.distortion
        let nCam = state.viewmats.count
        let truth = (0..<nCam).map { SIMD2<Float>(3 * sin(Float($0) * 2.1), 3 * cos(Float($0) * 1.3)) }
        observations = observations.map {
            BundleAdjustment.Observation(cameraIndex: $0.cameraIndex, pointIndex: $0.pointIndex, pixel: $0.pixel + truth[$0.cameraIndex])
        }
        var p = BundleAdjustment.Parameters(
            iterations: 15, freezeFirstCamera: true, huberThreshold: 2,
            lmInitialDamping: 1e-3)
        let intr = Array(repeating: Base.k, count: nCam)
        let fixed = BundleAdjustment.refine(state: state, intrinsics: intr, observations: observations, parameters: p)
        #expect(fixed.state.principalPointOffsets.isEmpty)
        p.principalPointSigmaPx = 10
        let free = BundleAdjustment.refine(state: state, intrinsics: intr, observations: observations, parameters: p)
        // The noise is uniform within ±0.5 px on each axis: 0.41 px RMS before the fit.
        #expect(free.residualNorms.last! < 0.36)
        #expect(free.residualNorms.last! < 0.95 * fixed.residualNorms.last!)
        let error = zip(free.state.principalPointOffsets, truth).map { simd_length($0 - $1) }.reduce(0, +) / Float(nCam)
        #expect(error < 0.9, "mean offset error \(error) px")

        // Fixed cameras keep the offset they are given, and the others are found as well.
        p.fixedPrincipalPoints = [2, 5]
        var start = state
        start.principalPointOffsets = (0..<nCam).map { p.fixedPrincipalPoints.contains($0) ? truth[$0] : SIMD2(0, 0) }
        let partly = BundleAdjustment.refine(state: start, intrinsics: intr, observations: observations, parameters: p)
        for c in p.fixedPrincipalPoints { #expect(partly.state.principalPointOffsets[c] == truth[c]) }
        #expect(partly.residualNorms.last! < 0.36)
        let others = (0..<nCam).filter { !p.fixedPrincipalPoints.contains($0) }
        let partlyError = others.map { simd_length(partly.state.principalPointOffsets[$0] - truth[$0]) }.reduce(0, +) / Float(others.count)
        #expect(partlyError < 0.9, "mean offset error \(partlyError) px with fixed cameras")
    }
}
