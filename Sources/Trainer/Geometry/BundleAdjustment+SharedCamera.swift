// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The lens shared by all cameras as extra BA unknowns (with `Parameters.focalSigma`, self-calibration): one
// scale s of the given focal lengths, held near 1 by a Gaussian prior, and the radial distortion k1, k2:
//   π = (s·fx·f·n.x + cx, s·fy·f·n.y + cy),  ∂π/∂s = (π − c)/s,  cost += 0.5·(σpx/σ)²·(s − 1)².
// A focal length trades with the distortion, the depths and the cameras' positions, so all are solved
// together. The three are appended to the reduced system after the poses and the principal points
// (BundleAdjustment+PrincipalPoint.swift), from the same linearization and elimination of the points.

import Foundation
import simd

extension BundleAdjustment {

    static let sharedCameraUnknowns = 3

    /// The given intrinsics as `state` has them: principal points moved, focal lengths scaled.
    static func solvedIntrinsics(_ intrinsics: [Intrinsics], _ state: State) -> [Intrinsics] {
        let k = shifted(intrinsics, by: state.principalPointOffsets), s = state.focalScale
        return s == 1 ? k : k.map { (fx: $0.fx * s, fy: $0.fy * s, cx: $0.cx, cy: $0.cy) }
    }

    /// Weight of (s − 1)² in the cost (`0.5·w·(s − 1)²`); 0 without the unknowns.
    static func focalWeight(_ p: Parameters) -> Float {
        guard let sigma = p.focalSigma else { return 0 }
        let r = p.priorPixelSigma / sigma
        return r * r
    }

    static func focalCost(_ state: State, weight: Float) -> Float {
        weight > 0 ? 0.5 * weight * (state.focalScale - 1) * (state.focalScale - 1) : 0
    }

    /// √w-weighted Jacobian of an observation to (s, k1, k2), one column per residual row. `intrinsics` are the
    /// solved ones of its camera.
    @inline(__always)
    static func sharedJacobian<T: BinaryFloatingPoint & SIMDScalar>(
        _ lin: UnsafeBufferPointer<T>, _ observation: Int, rootWeight sw: T, layout: ObservationLayout,
        intrinsics k: Intrinsics, focalScale s: T
    ) -> (SIMD3<Double>, SIMD3<Double>) {
        let b = observation * linStride
        // √w·(π − c) = √w·r + √w·(pixel − c)
        let u = (lin[b + 22] + sw * T(layout.pixels[observation * 2] - k.cx)) / s
        let v = (lin[b + 23] + sw * T(layout.pixels[observation * 2 + 1] - k.cy)) / s
        return (SIMD3(Double(u), Double(lin[b + 18]), Double(lin[b + 19])),
                SIMD3(Double(v), Double(lin[b + 20]), Double(lin[b + 21])))
    }

    /// Adds the shared unknowns' rows and columns, the last three of the reduced system: with the poses, the
    /// principal points (from `offsets`, nil without them) and each other. Returns their undamped diagonal.
    static func reduceSharedCamera<T: BinaryFloatingPoint & SIMDScalar>(
        lin: [T], pdata: [T], layout: ObservationLayout, intrinsics: [Intrinsics], focalScale: Float,
        huberThreshold: Float?, firstFree: Int, offsets: Int?, dimension D: Int, system: inout ReducedSystem
    ) -> SIMD3<Double> {
        let n = sharedCameraUnknowns, first = D - n
        var rows = [Double](repeating: 0, count: n * D), right = SIMD3<Double>(repeating: 0), diagonal = SIMD3<Double>(repeating: 0)
        lin.withUnsafeBufferPointer { lin in pdata.withUnsafeBufferPointer { pd in rows.withUnsafeMutableBufferPointer { rows in
            for j in 0..<layout.nPt {
                let start = Int(layout.pointStarts[j]), count = Int(layout.pointCounts[j])
                guard count > 0 else { continue }
                let o = j * pointDataStride
                func value(_ k: Int) -> Double { Double(pd[o + k]) }
                let s0 = SIMD3(value(0), value(1), value(2)), s1 = SIMD3(value(3), value(4), value(5)), s2 = SIMD3(value(6), value(7), value(8))
                let w0 = SIMD3(value(18), value(19), value(20)), w1 = SIMD3(value(19), value(21), value(22))
                let w2 = SIMD3(value(20), value(22), value(23)), q = SIMD3(value(9), value(10), value(11))
                func projected(_ b: Int) -> (SIMD3<Double>, SIMD3<Double>) {   // (S·R⁻¹)ᵀ·J̃pᵀ
                    (s0 * Double(lin[b + 12]) + s1 * Double(lin[b + 13]) + s2 * Double(lin[b + 14]),
                     s0 * Double(lin[b + 15]) + s1 * Double(lin[b + 16]) + s2 * Double(lin[b + 17]))
                }
                // The point's C of the shared unknowns, a sum over its observations, times W.
                var c = (SIMD3<Double>(repeating: 0), SIMD3<Double>(repeating: 0), SIMD3<Double>(repeating: 0))
                for a in 0..<count {
                    let i = Int(layout.sortedObs[start + a]), (p0, p1) = projected(i * linStride)
                    let sw = rootWeight(lin, i, huberThreshold: huberThreshold)
                    let (ju, jv) = sharedJacobian(lin, i, rootWeight: sw, layout: layout,
                                                  intrinsics: intrinsics[Int(layout.camIdx[i])], focalScale: T(focalScale))
                    c.0 += p0 * ju.x + p1 * jv.x
                    c.1 += p0 * ju.y + p1 * jv.y
                    c.2 += p0 * ju.z + p1 * jv.z
                }
                func applyW(_ v: SIMD3<Double>) -> SIMD3<Double> { w0 * v.x + w1 * v.y + w2 * v.z }
                let wc = [applyW(c.0), applyW(c.1), applyW(c.2)], cs = [c.0, c.1, c.2]
                for a in 0..<n {
                    right[a] += simd_dot(wc[a], q)
                    for b in 0..<n { rows[a * D + first + b] -= simd_dot(wc[a], cs[b]) }
                }
                for l in 0..<count {
                    let i = Int(layout.sortedObs[start + l]), b = i * linStride, cam = Int(layout.camIdx[i])
                    let sw = rootWeight(lin, i, huberThreshold: huberThreshold), (p0, p1) = projected(b)
                    let (ju, jv) = sharedJacobian(lin, i, rootWeight: sw, layout: layout, intrinsics: intrinsics[cam], focalScale: T(focalScale))
                    right -= ju * Double(lin[b + 22]) + jv * Double(lin[b + 23])
                    diagonal += ju * ju + jv * jv
                    for a in 0..<n {
                        for e in 0..<n { rows[a * D + first + e] += ju[a] * ju[e] + jv[a] * jv[e] }
                        if cam >= firstFree {
                            let column = a * D + 6 * (cam - firstFree)
                            for y in 0..<6 {
                                let u = Double(lin[b + y]), v = Double(lin[b + 6 + y])
                                rows[column + y] += ju[a] * u + jv[a] * v - simd_dot(wc[a], p0 * u + p1 * v)
                            }
                        }
                        if let offsets {
                            let column = a * D + offsets + 2 * cam, w = Double(sw)
                            rows[column] += w * (ju[a] - simd_dot(wc[a], p0))
                            rows[column + 1] += w * (jv[a] - simd_dot(wc[a], p1))
                        }
                    }
                }
            }
        } } }
        for a in 0..<n {
            system.rhs[first + a] += Float(right[a])
            for i in 0..<D {
                system.lhs[(first + a) * D + i] = Float(rows[a * D + i])
                system.lhs[i * D + first + a] = Float(rows[a * D + i])
            }
        }
        return diagonal
    }

    /// The shared unknowns' part of the points' back-substitution, −S·R⁻¹·C·δ, added to `deltaPt`.
    static func backSubstituteSharedCamera<T: BinaryFloatingPoint & SIMDScalar>(
        lin: [T], pdata: [T], layout: ObservationLayout, intrinsics: [Intrinsics], focalScale: Float,
        huberThreshold: Float?, delta: SIMD3<Double>, deltaPt: inout [Float]
    ) {
        lin.withUnsafeBufferPointer { lin in pdata.withUnsafeBufferPointer { pd in
            for j in 0..<layout.nPt {
                let o = j * pointDataStride
                var v = SIMD3<Double>(repeating: 0)
                for a in 0..<Int(layout.pointCounts[j]) {
                    let i = Int(layout.sortedObs[Int(layout.pointStarts[j]) + a]), b = i * linStride
                    let (ju, jv) = sharedJacobian(
                        lin, i, rootWeight: rootWeight(lin, i, huberThreshold: huberThreshold), layout: layout,
                        intrinsics: intrinsics[Int(layout.camIdx[i])], focalScale: T(focalScale))
                    let e0 = simd_dot(ju, delta), e1 = simd_dot(jv, delta)
                    v += SIMD3(Double(lin[b + 12]), Double(lin[b + 13]), Double(lin[b + 14])) * e0
                    v += SIMD3(Double(lin[b + 15]), Double(lin[b + 16]), Double(lin[b + 17])) * e1
                }
                func row(_ k: Int) -> SIMD3<Double> { SIMD3(Double(pd[o + k]), Double(pd[o + k + 1]), Double(pd[o + k + 2])) }
                let h = row(0) * v.x + row(3) * v.y + row(6) * v.z
                for k in 0..<3 { deltaPt[j * 3 + k] -= Float(simd_dot(row(3 * k), h)) }
            }
        } }
    }
}
