// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Wide-angle tracks measured from a first bundle adjustment, as Furukawa & Ponce (IJCV 2009, "Accurate Camera
// Calibration from Multi-View Stereo and Bundle Adjustment") tighten a structure-from-motion solution: the solution's own geometry
// says where a surface patch appears in views that see it from other directions, so the correspondence is measured there instead of
// searched for, and a second bundle adjustment gets tracks across the passes. Per anchor (a point of the first solution):
// - the surface normal is that of its neighbouring points (principal axes), and the patch around its pixel in the most frontal of
//   its views is the reference;
// - of the views 12-75 degrees away from it, a few are picked, preferring pairs of passes that have few tracks yet;
// - the patch, warped by the plane through the anchor, is aligned to sub-pixel by Gauss-Newton on the zero-mean normalized
//   difference: translation at half and full size, then the affine map too. Views where it does not correlate (occlusion, a wrong
//   normal, gloss) drop out.

import Foundation
import MLX
import simd
import Trainer

extension CaptureBA {

    public struct GuidedTrackParameters: Sendable {
        public init() {}
        var maxAnchors = 30_000
        /// Points triangulated from views less than this apart have too noisy a depth.
        var minTriangulationDeg: Float = 3
        /// Neighbours for the normal: within this many pixels of the reference view.
        var normalReachPx: Float = 40
        var radius = 7
        var minNCC: Float = 0.7
        /// Where the neighbours give no plane, take the patch as facing its reference view instead of dropping the point.
        var frontalFallback = false
        /// How far the poses may put a patch from where it is (px).
        var searchPx: Float = 8
        /// Views per anchor by angle to the reference ray.
        var bands: [(from: Float, to: Float, count: Int)] = [(12, 25, 1), (25, 40, 2), (40, 55, 2), (55, 75, 1)]
    }

    /// 8-bit luma of a frame (row-major) with its half-size version, so all frames of a capture fit in memory.
    struct LumaPyramid: Sendable {
        let width: Int, height: Int
        let full: [UInt8], half: [UInt8]

        init(full: [UInt8], width: Int, height: Int) {
            self.width = width; self.height = height; self.full = full
            let w = width / 2, h = height / 2
            var out = [UInt8](repeating: 0, count: w * h)
            for y in 0..<h { for x in 0..<w {
                let i = y * 2 * width + x * 2
                out[y * w + x] = UInt8((Int(full[i]) + Int(full[i + 1]) + Int(full[i + width]) + Int(full[i + width + 1]) + 2) / 4)
            } }
            half = out
        }

        init(_ frame: CapturedFrame) {
            let luma = CensusTransform.rgbToLuma(frame.imageFloat)
            self.init(full: (luma * 255).round().asType(.uint8).hostValues(UInt8.self), width: frame.width, height: frame.height)
        }
    }

    /// Aligns the patch around `p` (pixel centers at +0.5) of `a` to `b`, starting at `q` with the affine map `M` (pixels of a → b).
    /// nil when it leaves the image or moves more than `maxMove`; otherwise where it ends, its map and the correlation.
    static func alignPatch(_ a: UnsafePointer<UInt8>, _ b: UnsafePointer<UInt8>, wa: Int, ha: Int, wb: Int, hb: Int, p: SIMD2<Float>,
                           q: SIMD2<Float>, M: simd_float2x2, radius: Int, maxMove: Float, affine: Bool, steps: Int) -> (q: SIMD2<Float>, M: simd_float2x2, ncc: Float)? {
        @inline(__always) func sample(_ l: UnsafePointer<UInt8>, _ w: Int, _ x: Float, _ y: Float) -> Float {
            let fx = x - 0.5, fy = y - 0.5, x0 = Int(fx), y0 = Int(fy), ax = fx - Float(x0), ay = fy - Float(y0), i = y0 * w + x0
            return (Float(l[i]) * (1 - ax) + Float(l[i + 1]) * ax) * (1 - ay) + (Float(l[i + w]) * (1 - ax) + Float(l[i + w + 1]) * ax) * ay
        }
        let side = 2 * radius + 1, area = side * side, r = Float(radius)
        guard p.x > r + 2, p.y > r + 2, p.x < Float(wa) - r - 2, p.y < Float(ha) - r - 2 else { return nil }
        return withUnsafeTemporaryAllocation(of: Float.self, capacity: area * 4) { buf -> (q: SIMD2<Float>, M: simd_float2x2, ncc: Float)? in
            let ref = buf.baseAddress!, cur = ref + area, gx = cur + area, gy = gx + area
            var mean: Float = 0
            for y in 0..<side { for x in 0..<side { let s = sample(a, wa, p.x + Float(x - radius), p.y + Float(y - radius)); ref[y * side + x] = s; mean += s } }
            mean /= Float(area)
            var norm: Float = 0
            for i in 0..<area { ref[i] -= mean; norm += ref[i] * ref[i] }
            norm = norm.squareRoot()
            guard norm / Float(side) > 2 else { return nil }   // no texture (standard deviation, 8-bit levels)
            for i in 0..<area { ref[i] /= norm }
            var c = q, A = M, ncc: Float = -1
            for step in 0...steps {
                let ex = A.columns.0, ey = A.columns.1, reach = SIMD2(abs(ex.x) + abs(ey.x), abs(ex.y) + abs(ey.y)) * r + 2.5
                guard c.x > reach.x, c.y > reach.y, c.x < Float(wb) - reach.x, c.y < Float(hb) - reach.y else { return nil }
                var mc: Float = 0
                for y in 0..<side { for x in 0..<side {
                    let z = c + ex * Float(x - radius) + ey * Float(y - radius), i = y * side + x
                    cur[i] = sample(b, wb, z.x, z.y)
                    gx[i] = (sample(b, wb, z.x + 1, z.y) - sample(b, wb, z.x - 1, z.y)) / 2
                    gy[i] = (sample(b, wb, z.x, z.y + 1) - sample(b, wb, z.x, z.y - 1)) / 2
                    mc += cur[i]
                } }
                mc /= Float(area)
                var nc: Float = 0
                for i in 0..<area { cur[i] -= mc; nc += cur[i] * cur[i] }
                nc = max(nc.squareRoot(), 1e-6)
                ncc = 0
                for i in 0..<area { ncc += cur[i] / nc * ref[i] }
                if step == steps { break }
                // normal equations of (ref scaled to cur) - cur over position and, if asked, the map's four entries; the
                // Jacobian's mean goes with the patch's
                let gain = nc * max(ncc, 0.1), n = affine ? 6 : 2
                @inline(__always) func row(_ i: Int) -> SIMD8<Float> {
                    guard affine else { return SIMD8(gx[i], gy[i], 0, 0, 0, 0, 0, 0) }
                    let ox = Float(i % side - radius) / r, oy = Float(i / side - radius) / r
                    return SIMD8(gx[i], gy[i], gx[i] * ox, gx[i] * oy, gy[i] * ox, gy[i] * oy, 0, 0)
                }
                var m = SIMD8<Float>(repeating: 0)
                for i in 0..<area { m += row(i) }
                m /= Float(area)
                var h0 = SIMD8<Float>(repeating: 0), h1 = h0, h2 = h0, h3 = h0, h4 = h0, h5 = h0, g = h0
                for i in 0..<area {
                    let v = row(i) - m, e = ref[i] * gain - cur[i]
                    g += v * e; h0 += v * v[0]; h1 += v * v[1]
                    if affine { h2 += v * v[2]; h3 += v * v[3]; h4 += v * v[4]; h5 += v * v[5] }
                }
                let trace = h0[0] + h1[1], det = h0[0] * h1[1] - h0[1] * h0[1]
                guard trace > 0, det > 1e-3 * trace * trace else { return nil }   // an edge does not fix the point
                var H = [h0, h1, h2, h3, h4, h5]
                for s in 0..<n { H[s][s] *= 1.001; if s >= 2 { H[s][s] += 0.05 * trace } }   // the map stays near the plane's
                guard let u = solveSPD(H, g, n) else { return nil }
                var d = SIMD2(u[0], u[1])
                let l = simd_length(d)
                if l > 1.5 { d *= 1.5 / l }
                c += d
                if affine { A.columns.0 += SIMD2(u[2], u[4]) / r; A.columns.1 += SIMD2(u[3], u[5]) / r }
                if simd_length(c - q) > maxMove { return nil }
                if l < 0.01 && !affine { break }
                if l < 0.005 { break }
            }
            return (c, A, ncc)
        }
    }

    /// Solves H u = g in the first `n` unknowns for a symmetric positive definite H, given by its rows.
    private static func solveSPD(_ H: [SIMD8<Float>], _ g: SIMD8<Float>, _ n: Int) -> SIMD8<Float>? {
        var L = H, y = g
        for i in 0..<n { for j in 0...i {
            var s = H[j][i]
            for k in 0..<j { s -= L[i][k] * L[j][k] }
            if i == j { guard s > 1e-12 else { return nil }; L[i][i] = s.squareRoot() } else { L[i][j] = s / L[j][j] }
        } }
        for i in 0..<n { for k in 0..<i { y[i] -= L[i][k] * y[k] }; y[i] /= L[i][i] }
        for i in stride(from: n - 1, through: 0, by: -1) { for k in (i + 1)..<n { y[i] -= L[k][i] * y[k] }; y[i] /= L[i][i] }
        return y
    }

    /// Unit normal (smallest principal axis) of points, with the ratio of the smallest to the middle standard deviation.
    static func planeNormal(_ q: [SIMD3<Float>]) -> (normal: SIMD3<Float>, flatness: Float)? {
        guard q.count >= 5 else { return nil }
        let mean = q.reduce(SIMD3<Float>(0, 0, 0), +) / Float(q.count)
        var C = simd_double3x3(0)
        for p in q { let d = SIMD3<Double>(p - mean); C += simd_double3x3(d * d.x, d * d.y, d * d.z) }
        // Jacobi rotations
        var V = matrix_identity_double3x3
        for _ in 0..<12 {
            for (i, j) in [(0, 1), (0, 2), (1, 2)] {
                let a = C[i][j]
                if abs(a) < 1e-20 { continue }
                let th = 0.5 * atan2(2 * a, C[j][j] - C[i][i]), c = cos(th), s = sin(th)
                var J = matrix_identity_double3x3
                J[i][i] = c; J[j][j] = c; J[j][i] = s; J[i][j] = -s
                C = J.transpose * C * J; V = V * J
            }
        }
        let e = [(C[0][0], V[0]), (C[1][1], V[1]), (C[2][2], V[2])].sorted { $0.0 < $1.0 }
        guard e[1].0 > 0 else { return nil }
        return (simd_normalize(SIMD3<Float>(e[0].1)), Float((max(e[0].0, 0) / e[1].0).squareRoot()))
    }

    /// Measures guided tracks from the solution `first` and solves again with them, from the capture's poses
    /// (`priorViewmats`, which the prior terms keep pulling toward) and points triangulated with the first
    /// solution's. Returns that solution and the captured observations it had to explain, the tracks' last; their
    /// points come after the others.
    static func addGuidedTracks(
        to first: IterativeGeometricRefinement.Result, frames: [CapturedFrame], priorViewmats: [[Float]],
        capturedObservations: [BundleAdjustment.Observation], intrinsics: [Intrinsics], distortion: RadialDistortion,
        refinement: IterativeGeometricRefinement.Parameters, parameters: GuidedTrackParameters,
        report: PreparationPoseReport? = nil, log: (String) -> Void
    ) -> (result: IterativeGeometricRefinement.Result, capturedObservations: [BundleAdjustment.Observation]) {
        let start = Date()
        MLX.Memory.clearCache()   // the buffers kept from the feature matching would add to the lumas at the peak
        let guided = guidedWideTracks(
            viewmats: first.state.viewmats, points: first.state.points, observations: first.observations, intrinsics: intrinsics,
            distortion: distortion, sizes: frames.map { ($0.width, $0.height) },
            luma: { f in autoreleasepool { LumaPyramid(frames[f]) } }, parameters: parameters)
        MLX.Memory.clearCache()
        log("guided tracks: \(guided.summary)")
        guard !guided.tracks.isEmpty else { return (first, capturedObservations) }
        let measured = Date(), nPoints = first.state.points.count
        var observations = capturedObservations
        for (t, track) in guided.tracks.enumerated() {
            for o in track { observations.append(.init(cameraIndex: o.frame, pointIndex: nPoints + t, pixel: o.pixel)) }
        }
        let undistorted = distortion.isNone ? observations : observations.compactMap { o in
            distortion.undistortPixel(o.pixel, intrinsics[o.cameraIndex]).map {
                BundleAdjustment.Observation(cameraIndex: o.cameraIndex, pointIndex: o.pointIndex, pixel: $0)
            }
        }
        let zero = [SIMD3<Float>](repeating: SIMD3<Float>(0, 0, 0), count: nPoints + guided.tracks.count)
        let points = IterativeGeometricRefinement.retriangulate(
            state: BundleAdjustment.State(viewmats: first.state.viewmats, points: zero), intrinsics: intrinsics, observations: undistorted)
        let result = IterativeGeometricRefinement.refine(
            state: BundleAdjustment.State(viewmats: priorViewmats, points: points), intrinsics: intrinsics,
            observations: undistorted, parameters: refinement,
            onRound: report.map { r in { r.adjusted($0, observations: $1, intrinsics: intrinsics) } }, log: log)
        let kept = result.observations.reduce(0) { $0 + ($1.pointIndex >= nPoints ? 1 : 0) }
        log(String(format: "guided tracks: BA kept %d of their %d observations; %.2fs measuring, %.2fs solving",
                   kept, observations.count - capturedObservations.count,
                   measured.timeIntervalSince(start), Date().timeIntervalSince(measured)))
        return (result, observations)
    }

    struct GuidedTracks {
        var tracks: [[TrackObservation]] = []
        var summary = ""
    }

    /// Tracks as described at the top of the file, in captured (distorted) pixels. `observations` are the first solution's surviving
    /// ones, undistorted; `luma` reads a frame, and at most two thirds of them are held at a time (1.1 MB each).
    static func guidedWideTracks(
        viewmats: [[Float]], points: [SIMD3<Float>], observations: [BundleAdjustment.Observation], intrinsics: [Intrinsics],
        distortion: RadialDistortion, sizes: [(width: Int, height: Int)], luma: (Int) -> LumaPyramid, parameters p: GuidedTrackParameters = .init()
    ) -> GuidedTracks {
        let start = Date(), n = viewmats.count
        let R = viewmats.map { v in simd_float3x3(rows: [SIMD3(v[0], v[1], v[2]), SIMD3(v[4], v[5], v[6]), SIMD3(v[8], v[9], v[10])]) }
        let T = viewmats.map { v in SIMD3(v[3], v[7], v[11]) }
        let C = (0..<n).map { -(R[$0].transpose * T[$0]) }
        @Sendable func project(_ f: Int, _ P: SIMD3<Float>) -> SIMD2<Float>? {
            let c = R[f] * P + T[f]
            guard c.z > 0.05 else { return nil }
            let d = distortion.distort(SIMD2(c.x, c.y) / c.z), k = intrinsics[f]
            return SIMD2(k.fx * d.x + k.cx, k.fy * d.y + k.cy)
        }
        var seen = [[(Int32, SIMD2<Float>)]](repeating: [], count: points.count)
        for o in observations { seen[o.pointIndex].append((Int32(o.cameraIndex), o.pixel)) }
        // points with a depth worth using
        let cosMin = cos(p.minTriangulationDeg * .pi / 180)
        let good = points.indices.filter { j in
            let s = seen[j]
            guard s.count >= 2 else { return false }
            let d = [s.first!, s[s.count / 2], s.last!].map { simd_normalize(C[Int($0.0)] - points[j]) }
            return min(simd_dot(d[0], d[2]), simd_dot(d[0], d[1]), simd_dot(d[1], d[2])) < cosMin
        }
        // grid over them for the neighbours
        let cell: Float = 0.05
        func key(_ q: SIMD3<Float>) -> SIMD3<Int32> { SIMD3<Int32>((q / cell).rounded(.down)) }
        var grid: [SIMD3<Int32>: [Int]] = [:]
        for j in good { grid[key(points[j]), default: []].append(j) }
        struct Anchor { let point: SIMD3<Float>, normal: SIMD3<Float>, frame: Int, pixel: SIMD2<Float> }
        // spread over the surface: rounds over the cells, each giving one point more
        let cells = grid.keys.sorted { ($0.x, $0.y, $0.z) < ($1.x, $1.y, $1.z) }
        var order: [Int] = [], depthRound = 0
        while order.count < p.maxAnchors * 2 {
            var any = false
            for k in cells { let g = grid[k]!; if depthRound < g.count { order.append(g[(depthRound * 7919) % g.count]); any = true } }
            depthRound += 1
            if !any { break }
        }
        order = Array(NSOrderedSet(array: order)) as! [Int]
        var anchors: [Anchor] = [], noNormal = 0
        for j in order {
            if anchors.count >= p.maxAnchors { break }
            let P = points[j], f0 = Int(seen[j][0].0), z = simd_length(C[f0] - P), reach = min(p.normalReachPx * z / intrinsics[f0].fx, cell)
            var near: [SIMD3<Float>] = []
            let k = key(P)
            for dx in Int32(-1)...1 { for dy in Int32(-1)...1 { for dz in Int32(-1)...1 {
                for i in grid[k &+ SIMD3(dx, dy, dz)] ?? [] where simd_length_squared(points[i] - P) < reach * reach { near.append(points[i]) }
            } } }
            var normal = simd_normalize(C[Int(seen[j][seen[j].count / 2].0)] - P)
            if let (axis, flatness) = planeNormal(near), flatness < 0.6 { normal = axis } else {
                noNormal += 1
                if !p.frontalFallback { continue }
            }
            // reference: the most frontal view
            let best = seen[j].max { abs(simd_dot(normal, simd_normalize(C[Int($0.0)] - P))) < abs(simd_dot(normal, simd_normalize(C[Int($1.0)] - P))) }!
            let f = Int(best.0), dir = simd_normalize(C[f] - P), side: Float = simd_dot(normal, dir) < 0 ? -1 : 1
            guard side * simd_dot(normal, dir) > 0.4 else { continue }
            // the observed pixel, distorted back, and the point on its ray at the solved depth
            let kf = intrinsics[f], x = SIMD2((best.1.x - kf.cx) / kf.fx, (best.1.y - kf.cy) / kf.fy), d = distortion.distort(x)
            let depth = (R[f] * P + T[f]).z
            guard depth > 0.05 else { continue }
            let Q = R[f].transpose * (SIMD3(x.x, x.y, 1) * depth - T[f])
            anchors.append(Anchor(point: Q, normal: normal * side, frame: f, pixel: SIMD2(kf.fx * d.x + kf.cx, kf.fy * d.y + kf.cy)))
        }
        // views to measure in
        let block = 8, nb = (n + block - 1) / block
        var used = [Int32](repeating: 0, count: nb * nb)
        struct Task { let anchor: Int, frame: Int, band: Int }
        var tasks: [Task] = [], firstTask: [Int] = []
        let cosBand = p.bands.map { (cos($0.to * .pi / 180), cos($0.from * .pi / 180)) }
        for (i, a) in anchors.enumerated() {
            firstTask.append(tasks.count)
            let dir = simd_normalize(C[a.frame] - a.point)
            var byBand = [[(Int, Float)]](repeating: [], count: p.bands.count)
            for f in 0..<n where f != a.frame {
                let v = C[f] - a.point, dist = simd_length(v), d = v / dist, front = simd_dot(d, a.normal)
                guard front > 0.35 else { continue }
                let c = simd_dot(d, dir)
                guard let b = cosBand.firstIndex(where: { c > $0.0 && c <= $0.1 }) else { continue }
                let scale = simd_length(C[a.frame] - a.point) / dist
                guard scale > 0.5, scale < 2, let q = project(f, a.point) else { continue }
                let m = Float(p.radius) * 2 + 6
                guard q.x > m, q.y > m, q.x < Float(sizes[f].width) - m, q.y < Float(sizes[f].height) - m else { continue }
                byBand[b].append((f, front))
            }
            let ra = a.frame / block
            for (b, band) in p.bands.enumerated() {
                var taken: [Int] = []
                for _ in 0..<band.count {
                    var best: (Int, Float)?
                    for (f, front) in byBand[b] where !taken.contains(where: { abs($0 - f) < block }) {
                        let fb = f / block, s = Float(used[ra * nb + fb]) - front * 0.5
                        if best == nil || s < best!.1 { best = (f, s) }
                    }
                    guard let (f, _) = best else { break }
                    taken.append(f); used[ra * nb + f / block] += 1; used[f / block * nb + ra] += 1
                    tasks.append(Task(anchor: i, frame: f, band: b))
                }
            }
        }
        firstTask.append(tasks.count)
        let picked = Date()
        // alignment, by the thirds of the capture the two frames lie in
        let third = n / 3 + 1
        var groups: [[Int]] = Array(repeating: [], count: 9)
        for (t, task) in tasks.enumerated() {
            let x = anchors[task.anchor].frame / third, y = task.frame / third
            groups[min(x, y) * 3 + max(x, y)].append(t)
        }
        var lumas = [LumaPyramid?](repeating: nil, count: n), reading = 0.0
        var found = [SIMD2<Float>?](repeating: nil, count: tasks.count), moved = [Float](repeating: 0, count: tasks.count)
        for (held, pairs) in [([0, 1], [0, 1, 4]), ([0, 2], [2, 8]), ([1, 2], [5])] {
            let readStart = Date()
            for f in 0..<n where !held.contains(f / third) { lumas[f] = nil }
            for f in 0..<n where held.contains(f / third) && lumas[f] == nil { lumas[f] = luma(f) }
            reading += Date().timeIntervalSince(readStart)
            let group = pairs.flatMap { groups[$0] }, lumas = lumas
            found.withUnsafeMutableBufferPointer { found in moved.withUnsafeMutableBufferPointer { moved in
            nonisolated(unsafe) let found = found, moved = moved
            let anchors = anchors, tasks = tasks
            DispatchQueue.concurrentPerform(iterations: (group.count + 63) / 64) { g in
                for t in group[(g * 64)..<min(group.count, g * 64 + 64)] {
                    let a = anchors[tasks[t].anchor], f = tasks[t].frame
                    guard let la = lumas[a.frame], let lb = lumas[f] else { continue }
                    // the plane's affine map between the two images, from two steps along it of about a pixel
                    let u = simd_normalize(simd_cross(a.normal, abs(a.normal.x) < 0.9 ? SIMD3(1, 0, 0) : SIMD3(0, 1, 0))), v = simd_cross(a.normal, u)
                    let h = simd_length(C[a.frame] - a.point) / intrinsics[a.frame].fx * 2
                    guard let a0 = project(a.frame, a.point), let au = project(a.frame, a.point + u * h), let av = project(a.frame, a.point + v * h),
                          let b0 = project(f, a.point), let bu = project(f, a.point + u * h), let bv = project(f, a.point + v * h) else { continue }
                    let Ja = simd_float2x2(au - a0, av - a0), Jb = simd_float2x2(bu - b0, bv - b0)
                    guard abs(Ja.determinant) > 0.05 else { continue }
                    let M = Jb * Ja.inverse
                    guard M.determinant > 0.15, M.determinant < 6 else { continue }
                    la.full.withUnsafeBufferPointer { fa in la.half.withUnsafeBufferPointer { ha in
                        lb.full.withUnsafeBufferPointer { fb in lb.half.withUnsafeBufferPointer { hb in
                            guard let coarse = alignPatch(
                                ha.baseAddress!, hb.baseAddress!, wa: la.width / 2, ha: la.height / 2, wb: lb.width / 2, hb: lb.height / 2,
                                p: a.pixel / 2, q: b0 / 2, M: M, radius: p.radius, maxMove: p.searchPx / 2, affine: false, steps: 12),
                                  coarse.ncc > 0.5,
                                  let fine = alignPatch(
                                    fa.baseAddress!, fb.baseAddress!, wa: la.width, ha: la.height, wb: lb.width, hb: lb.height,
                                    p: a.pixel, q: coarse.q * 2, M: M, radius: p.radius, maxMove: 3, affine: false, steps: 10),
                                  let last = alignPatch(
                                    fa.baseAddress!, fb.baseAddress!, wa: la.width, ha: la.height, wb: lb.width, hb: lb.height,
                                    p: a.pixel, q: fine.q, M: M, radius: p.radius, maxMove: 1.5, affine: true, steps: 8),
                                  last.ncc >= p.minNCC else { return }
                            found[t] = last.q; moved[t] = simd_length(last.q - b0)
                        } }
                    } }
                }
            }
            } }
        }
        var out = GuidedTracks(), perBand = [(Int, Int)](repeating: (0, 0), count: p.bands.count), wide = 0
        for (i, a) in anchors.enumerated() {
            var track = [TrackObservation(frame: a.frame, pixel: a.pixel)], far = false
            for t in firstTask[i]..<firstTask[i + 1] {
                perBand[tasks[t].band].0 += 1
                guard let q = found[t] else { continue }
                perBand[tasks[t].band].1 += 1
                far = far || p.bands[tasks[t].band].from >= 25
                track.append(TrackObservation(frame: tasks[t].frame, pixel: q))
            }
            guard track.count >= 2, far else { continue }
            wide += 1
            out.tracks.append(track.sorted { $0.frame < $1.frame })
        }
        let m = tasks.indices.filter { found[$0] != nil }.map { moved[$0] }.sorted()
        out.summary = String(format: "%d points with depth, %d anchors (%d without a normal) → %d tracks across wide angles, %d observations; aligned by angle %@; "
                             + "moved from the first solution by median %.2f px, p90 %.2f px; %.2f s picking + %.2f s reading the frames + %.2f s aligning",
                             good.count, anchors.count, noNormal, wide, out.tracks.reduce(0) { $0 + $1.count },
                             zip(p.bands, perBand).map { String(format: "%.0f-%.0f° %d/%d", $0.from, $0.to, $1.1, $1.0) }.joined(separator: ", "),
                             m.isEmpty ? 0 : m[m.count / 2], m.isEmpty ? 0 : m[m.count * 9 / 10],
                             picked.timeIntervalSince(start), reading, Date().timeIntervalSince(picked) - reading)
        return out
    }
}
