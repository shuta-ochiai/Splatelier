// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Per-camera principal point as extra BA unknowns (with `Parameters.principalPointSigmaPx`, which the last
// BA of a capture sets). Optical image stabilization moves the lens from frame to frame, which shifts the
// image by pixels, and the principal point the camera reports follows only part of it. Each camera gets an
// offset (du, dv) from its given principal point, held near 0 by a Gaussian prior:
//   π = (fx·f·n.x + cx + du, fy·f·n.y + cy + dv),  ∂π/∂(du, dv) = I,  cost += 0.5·(σpx/σ)²·|(du, dv)|².
// A shift looks almost like a small rotation of the camera, so it is only solved together with the poses.
//
// The offsets are appended to the reduced system after the poses: [6 per free camera | 2 per camera] (a
// fixed camera's principal point is still free). The kernels build the pose part as without them; this file
// adds the offset rows, which need only the linearization and the per-point QR data the kernels return, so
// the points are eliminated by the same QR (see slang/ba_point_qr.slang).

import Foundation
import simd

extension BundleAdjustment {

    /// `intrinsics` with the principal points moved by `offsets` (empty: unchanged).
    static func shifted(_ intrinsics: [Intrinsics], by offsets: [SIMD2<Float>]) -> [Intrinsics] {
        guard !offsets.isEmpty else { return intrinsics }
        precondition(offsets.count == intrinsics.count, "principal point offsets / intrinsics count mismatch")
        return zip(intrinsics, offsets).map { (fx: $0.fx, fy: $0.fy, cx: $0.cx + $1.x, cy: $0.cy + $1.y) }
    }

    /// Weight of an offset's squared length in the cost (`0.5·w·|offset|²`); 0 without the unknowns.
    static func principalPointWeight(_ p: Parameters) -> Float {
        guard let sigma = p.principalPointSigmaPx else { return 0 }
        let r = p.priorPixelSigma / sigma
        return r * r
    }

    static func principalPointCost(_ state: State, weight: Float) -> Float {
        weight > 0 ? 0.5 * weight * state.principalPointOffsets.reduce(0) { $0 + simd_length_squared($1) } : 0
    }

    /// √w of an observation (w = Huber IRLS weight), which is its Jacobian to the offset (√w·I). The
    /// linearization stores √w·r, so |√w·r| = √(h·|r|) above the threshold h. 0 for observations behind the
    /// camera, whose rows are 0.
    @inline(__always)
    static func rootWeight<T: BinaryFloatingPoint & SIMDScalar>(
        _ lin: UnsafeBufferPointer<T>, _ observation: Int, huberThreshold: Float?
    ) -> T {
        let b = observation * linStride
        guard lin[b + 3] != 0 || lin[b + 4] != 0 else { return 0 }
        guard let huberThreshold, huberThreshold > 0 else { return 1 }
        let h = T(huberThreshold)
        let n2 = lin[b + 22] * lin[b + 22] + lin[b + 23] * lin[b + 23]
        return n2 > h * h ? h / n2.squareRoot() : 1
    }

    /// Adds the offsets' rows and columns, starting at `first`, to the reduced system. Same terms as the pose
    /// blocks of `pointReduceCPU` with J̃c replaced by √w·I. Returns the undamped diagonal Σ w per camera.
    static func reducePrincipalPoints<T: BinaryFloatingPoint & SIMDScalar>(
        lin: [T], pdata: [T], layout: ObservationLayout, huberThreshold: Float?, firstFree: Int,
        first: Int, dimension D: Int, lhs: inout [Float], rhs: inout [Float]
    ) -> [Float] {
        var diagonal = [Float](repeating: 0, count: layout.nCam)
        // C = (S·R⁻¹)ᵀ·J̃pᵀ·J̃ of each of a point's observations, one column (3-vector) per unknown: 6 pose,
        // then 2 offset columns.
        var columns: [SIMD3<T>] = []
        lin.withUnsafeBufferPointer { lin in pdata.withUnsafeBufferPointer { pd in
        layout.sortedObs.withUnsafeBufferPointer { sorted in layout.camIdx.withUnsafeBufferPointer { cams in
        lhs.withUnsafeMutableBufferPointer { lhs in rhs.withUnsafeMutableBufferPointer { rhs in
            for j in 0..<layout.nPt {
                let start = Int(layout.pointStarts[j]), count = Int(layout.pointCounts[j])
                guard count > 0 else { continue }
                let o = j * pointDataStride
                let s0 = SIMD3(pd[o], pd[o + 1], pd[o + 2]), s1 = SIMD3(pd[o + 3], pd[o + 4], pd[o + 5])
                let s2 = SIMD3(pd[o + 6], pd[o + 7], pd[o + 8])
                let w0 = SIMD3(pd[o + 18], pd[o + 19], pd[o + 20]), w1 = SIMD3(pd[o + 19], pd[o + 21], pd[o + 22])
                let w2 = SIMD3(pd[o + 20], pd[o + 22], pd[o + 23])
                func applyW(_ v: SIMD3<T>) -> SIMD3<T> { w0 * v.x + w1 * v.y + w2 * v.z }
                let q = SIMD3(pd[o + 9], pd[o + 10], pd[o + 11])
                columns.removeAll(keepingCapacity: true)
                for a in 0..<count {
                    let i = Int(sorted[start + a]), b = i * linStride
                    // (S·R⁻¹)ᵀ·J̃pᵀ, one column per residual row
                    let p0 = s0 * lin[b + 12] + s1 * lin[b + 13] + s2 * lin[b + 14]
                    let p1 = s0 * lin[b + 15] + s1 * lin[b + 16] + s2 * lin[b + 17]
                    for y in 0..<6 { columns.append(p0 * lin[b + y] + p1 * lin[b + 6 + y]) }
                    let sw = rootWeight(lin, i, huberThreshold: huberThreshold)
                    columns.append(p0 * sw)
                    columns.append(p1 * sw)
                }
                for a in 0..<count {
                    let i = Int(sorted[start + a]), b = i * linStride, cam = Int(cams[i])
                    let sw = rootWeight(lin, i, huberThreshold: huberThreshold)
                    diagonal[cam] += Float(sw * sw)
                    for axis in 0..<2 {
                        let row = first + 2 * cam + axis
                        let wc = applyW(columns[a * 8 + 6 + axis])
                        rhs[row] += Float((wc * q).sum() - sw * lin[b + 22 + axis])
                        for l in 0..<count {
                            let other = Int(cams[Int(sorted[start + l])])
                            if other >= firstFree {
                                let col = 6 * (other - firstFree)
                                for y in 0..<6 {
                                    var v = -(wc * columns[l * 8 + y]).sum()
                                    if l == a { v += sw * lin[b + axis * 6 + y] }
                                    lhs[row * D + col + y] += Float(v)
                                    lhs[(col + y) * D + row] += Float(v)
                                }
                            }
                            for c in 0..<2 {
                                var v = -(wc * columns[l * 8 + 6 + c]).sum()
                                if l == a && c == axis { v += sw * sw }
                                lhs[row * D + first + 2 * other + c] += Float(v)
                            }
                        }
                    }
                }
            }
        } } } } } }
        return diagonal
    }

    /// The offsets' part of the points' back-substitution, −S·R⁻¹·Σ C_i·δ_i, added to `deltaPt`.
    static func backSubstitutePrincipalPoints<T: BinaryFloatingPoint & SIMDScalar>(
        lin: [T], pdata: [T], layout: ObservationLayout, huberThreshold: Float?,
        delta: [SIMD2<Float>], deltaPt: inout [Float]
    ) {
        lin.withUnsafeBufferPointer { lin in pdata.withUnsafeBufferPointer { pd in
            for j in 0..<layout.nPt {
                let o = j * pointDataStride
                var v = SIMD3<T>(repeating: 0)
                for a in 0..<Int(layout.pointCounts[j]) {
                    let i = Int(layout.sortedObs[Int(layout.pointStarts[j]) + a]), b = i * linStride
                    let sw = rootWeight(lin, i, huberThreshold: huberThreshold)
                    let d = delta[Int(layout.camIdx[i])]
                    let e0 = sw * T(d.x), e1 = sw * T(d.y)
                    v += SIMD3(lin[b + 12], lin[b + 13], lin[b + 14]) * e0
                    v += SIMD3(lin[b + 15], lin[b + 16], lin[b + 17]) * e1
                }
                let s0 = SIMD3(pd[o], pd[o + 1], pd[o + 2]), s1 = SIMD3(pd[o + 3], pd[o + 4], pd[o + 5])
                let s2 = SIMD3(pd[o + 6], pd[o + 7], pd[o + 8])
                let h = s0 * v.x + s1 * v.y + s2 * v.z
                deltaPt[j * 3] -= Float((s0 * h).sum())
                deltaPt[j * 3 + 1] -= Float((s1 * h).sum())
                deltaPt[j * 3 + 2] -= Float((s2 * h).sum())
            }
        } }
    }
}
