// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Error-bounded simplification of a `TriangleMesh` by quadric edge collapse (Garland & Heckbert,
// "Surface Simplification Using Quadric Error Metrics", SIGGRAPH 1997), in a threshold-sweep form
// that needs no priority queue: each pass collapses every edge whose quadric error stays under the
// bound (at most one collapse per triangle per pass), then compacts the mesh, until a pass
// collapses nothing. Marching cubes puts a few triangles in every voxel a surface crosses, flat
// walls included; collapsing only where the surface stays within a fraction of a voxel keeps the
// detail and drops most of the triangles on flat, evenly colored surfaces.

import Foundation
import simd

extension TriangleMesh {

    public struct DecimationParameters: Sendable {
        /// Collapse an edge only while the merged vertex's quadric error (the sum of its squared
        /// distances to the planes of the triangles merged into it, m²) stays under maxError².
        public var maxError: Float
        /// Keep edges whose ends differ in color by more than this (largest RGB channel, 0...1), so
        /// the color detail the vertices carry survives on flat surfaces.
        public var maxColorDifference: Float
        /// A collapse may not tilt a surrounding triangle's normal to a dot product below this
        /// with its normal at the start of the pass (flips and slivers).
        public var minNormalDot: Float
        public var maxPasses: Int

        public init(maxError: Float, maxColorDifference: Float = 0.06, minNormalDot: Float = 0.5,
                    maxPasses: Int = 60) {
            precondition(maxError > 0 && maxColorDifference >= 0 && maxPasses > 0)
            self.maxError = maxError
            self.maxColorDifference = maxColorDifference
            self.minNormalDot = minNormalDot
            self.maxPasses = maxPasses
        }
    }

    /// Collapses edges of `mesh` under `parameters` (see `DecimationParameters`). Boundary edges
    /// (holes, the mesh's outline) are kept. `mesh`'s arrays are released while the decimator works
    /// (when the caller holds no other copy), so the input and the decimator's copy of it do not
    /// coexist.
    public static func decimate(_ mesh: inout TriangleMesh, _ parameters: DecimationParameters) {
        guard mesh.triangleCount > 0 else { return }
        var d = Decimator(mesh: mesh, parameters: parameters)
        mesh = TriangleMesh(positions: [], normals: [], colors: [], indices: [])
        d.run()
        mesh = d.result()
    }
}

/// Symmetric 4×4 quadric, upper triangle row by row: a00 a01 a02 a03 a11 a12 a13 a22 a23 a33.
private struct Quadric {
    var a00 = 0.0, a01 = 0.0, a02 = 0.0, a03 = 0.0, a11 = 0.0, a12 = 0.0, a13 = 0.0
    var a22 = 0.0, a23 = 0.0, a33 = 0.0

    init() {}

    /// Squared distance to the plane n·p + d = 0 (|n| = 1).
    init(n: SIMD3<Double>, d: Double) {
        a00 = n.x * n.x; a01 = n.x * n.y; a02 = n.x * n.z; a03 = n.x * d
        a11 = n.y * n.y; a12 = n.y * n.z; a13 = n.y * d
        a22 = n.z * n.z; a23 = n.z * d; a33 = d * d
    }

    static func + (a: Quadric, b: Quadric) -> Quadric {
        var r = Quadric()
        r.a00 = a.a00 + b.a00; r.a01 = a.a01 + b.a01; r.a02 = a.a02 + b.a02; r.a03 = a.a03 + b.a03
        r.a11 = a.a11 + b.a11; r.a12 = a.a12 + b.a12; r.a13 = a.a13 + b.a13
        r.a22 = a.a22 + b.a22; r.a23 = a.a23 + b.a23; r.a33 = a.a33 + b.a33
        return r
    }

    func error(_ p: SIMD3<Double>) -> Double {
        let (x, y, z) = (p.x, p.y, p.z)
        return a00 * x * x + 2 * a01 * x * y + 2 * a02 * x * z + 2 * a03 * x
            + a11 * y * y + 2 * a12 * y * z + 2 * a13 * y
            + a22 * z * z + 2 * a23 * z + a33
    }

    /// The point of least error, nil where the 3×3 part is (nearly) singular: flat or cylindrical
    /// neighborhoods, whose minima form a plane or a line.
    func minimizer() -> SIMD3<Double>? {
        let (a, b, c, e, f, i) = (a00, a01, a02, a11, a12, a22)
        let det = a * (e * i - f * f) - b * (b * i - f * c) + c * (b * f - e * c)
        let trace = a + e + i
        guard trace > 0, abs(det) > 1e-6 * trace * trace * trace else { return nil }
        let (u, v, w) = (-a03, -a13, -a23)
        let x = (u * (e * i - f * f) - b * (v * i - f * w) + c * (v * f - e * w)) / det
        let y = (a * (v * i - w * f) - u * (b * i - f * c) + c * (b * w - v * c)) / det
        let z = (a * (e * w - f * v) - b * (b * w - v * c) + u * (b * f - e * c)) / det
        return SIMD3(x, y, z)
    }
}

/// A growable array on manually managed memory, for the decimator's hot loops: its element
/// access involves no reference counting or uniqueness checks (Swift arrays held by a struct pay
/// those on every access from a method). Freed explicitly.
private struct Buffer<T> {
    private(set) var base: UnsafeMutablePointer<T>
    private(set) var count: Int
    private var capacity: Int

    init(repeating value: T, count: Int) {
        capacity = Swift.max(count, 1)
        base = .allocate(capacity: capacity)
        base.initialize(repeating: value, count: count)
        self.count = count
    }

    init<S: Collection>(_ elements: S) where S.Element == T {
        capacity = Swift.max(elements.count, 1)
        base = .allocate(capacity: capacity)
        _ = UnsafeMutableBufferPointer(start: base, count: elements.count).initialize(from: elements)
        count = elements.count
    }

    @inline(__always) subscript(i: Int) -> T {
        get { base[i] }
        nonmutating set { base[i] = newValue }
    }

    mutating func append(_ value: T) {
        if count == capacity {
            let grown = UnsafeMutablePointer<T>.allocate(capacity: capacity * 2)
            grown.moveInitialize(from: base, count: count)
            base.deallocate()
            base = grown
            capacity *= 2
        }
        (base + count).initialize(to: value)
        count += 1
    }

    /// `count` elements set to `value`, reusing the memory when it is large enough.
    mutating func reset(count n: Int, to value: T) {
        if n > capacity {
            base.deallocate()
            capacity = n
            base = .allocate(capacity: capacity)
        }
        base.initialize(repeating: value, count: n)
        count = n
    }

    mutating func truncate(to n: Int) { count = Swift.min(count, n) }

    func copy() -> Buffer<T> { Buffer(UnsafeBufferPointer(start: base, count: count)) }

    func free() { base.deallocate() }
}

private struct Decimator {
    let parameters: TriangleMesh.DecimationParameters
    /// Positions are kept relative to the mesh's centroid, which keeps the quadrics' plane offsets
    /// small next to the errors measured.
    let center: SIMD3<Double>
    var pos: Buffer<SIMD3<Double>>
    var col: Buffer<SIMD3<Float>>
    var quadric: Buffer<Quadric>
    var border: Buffer<Bool>
    var tstart: Buffer<Int32>
    var tcount: Buffer<Int32>
    // Triangles: corners, 3 edge errors + their minimum, normal at the pass start, flags.
    var tv: Buffer<Int32>
    var terr: Buffer<Float>
    var tnormal: Buffer<SIMD3<Float>>
    var tdeleted: Buffer<Bool>
    var tdirty: Buffer<Bool>
    // Vertex → (triangle, corner) references; collapses append, compaction rebuilds.
    var refT = Buffer<Int32>(repeating: 0, count: 0)
    var refS = Buffer<UInt8>(repeating: 0, count: 0)

    init(mesh: TriangleMesh, parameters: TriangleMesh.DecimationParameters) {
        self.parameters = parameters
        var c = SIMD3<Double>(repeating: 0)
        for p in mesh.positions { c += SIMD3<Double>(p) }
        c /= Double(Swift.max(1, mesh.vertexCount))
        center = c
        pos = Buffer(mesh.positions.lazy.map { SIMD3<Double>($0) - c })
        col = Buffer(mesh.colors)
        quadric = Buffer(repeating: Quadric(), count: mesh.vertexCount)
        border = Buffer(repeating: false, count: mesh.vertexCount)
        tstart = Buffer(repeating: 0, count: mesh.vertexCount)
        tcount = Buffer(repeating: 0, count: mesh.vertexCount)
        tv = Buffer(mesh.indices.lazy.map { Int32($0) })
        let nt = mesh.triangleCount
        terr = Buffer(repeating: 0, count: nt * 4)
        tnormal = Buffer(repeating: .zero, count: nt)
        tdeleted = Buffer(repeating: false, count: nt)
        tdirty = Buffer(repeating: false, count: nt)
    }

    mutating func run() {
        let threshold = parameters.maxError * parameters.maxError
        var deleted0: [Bool] = [], deleted1: [Bool] = []
        rebuildReferences()
        accumulateQuadrics()
        for t in 0..<tdeleted.count { edgeErrors(t) }
        markBoundary()
        for _ in 0..<parameters.maxPasses {
            var collapsed = 0
            for t in 0..<tdeleted.count {
                if tdeleted[t] || tdirty[t] || terr[t * 4 + 3] > threshold { continue }
                for j in 0..<3 where terr[t * 4 + j] < threshold {
                    let i0 = Int(tv[t * 3 + j]), i1 = Int(tv[t * 3 + (j + 1) % 3])
                    if border[i0] || border[i1] { continue }
                    let dc = col[i0] - col[i1]
                    if Swift.max(Swift.abs(dc.x), Swift.abs(dc.y), Swift.abs(dc.z)) > parameters.maxColorDifference {
                        continue
                    }
                    let p = collapse(i0, i1).position
                    let c = 0.5 * (col[i0] + col[i1])
                    deleted0.removeAll(keepingCapacity: true)
                    deleted0.append(contentsOf: repeatElement(false, count: Int(tcount[i0])))
                    deleted1.removeAll(keepingCapacity: true)
                    deleted1.append(contentsOf: repeatElement(false, count: Int(tcount[i1])))
                    if flipped(p, c, i0, i1, &deleted0) || flipped(p, c, i1, i0, &deleted1) { continue }
                    pos[i0] = p
                    quadric[i0] = quadric[i0] + quadric[i1]
                    col[i0] = c
                    let start = Int32(refT.count)
                    collapsed += update(i0, from: i0, deleted0)
                    collapsed += update(i0, from: i1, deleted1)
                    tstart[i0] = start
                    tcount[i0] = Int32(refT.count) - start
                    break
                }
            }
            // The last passes find few edges left under the bound; stop once a pass removes
            // under 0.5% of the triangles rather than sweep the whole mesh for them.
            if collapsed * 200 < tdeleted.count { break }
            dropDeletedTriangles()
            rebuildReferences()
        }
    }

    /// Error and position of collapsing edge (i0, i1): the quadric's minimizer where it is
    /// defined and stays near the edge, else the best of the ends and the midpoint.
    func collapse(_ i0: Int, _ i1: Int) -> (error: Double, position: SIMD3<Double>) {
        let q = quadric[i0] + quadric[i1]
        let (a, b) = (pos[i0], pos[i1])
        let mid = 0.5 * (a + b)
        if let p = q.minimizer() {
            let l = b - a, off = p - mid
            if (off * off).sum() <= (l * l).sum() { return (q.error(p), p) }
        }
        var best = (error: q.error(a), position: a)
        let eb = q.error(b)
        if eb < best.error { best = (eb, b) }
        let em = q.error(mid)
        if em < best.error { best = (em, mid) }
        return best
    }

    /// Largest RGB difference among three colors.
    static func spread(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>) -> Float {
        let lo = simd_min(a, simd_min(b, c)), hi = simd_max(a, simd_max(b, c))
        let d = hi - lo
        return Swift.max(d.x, d.y, d.z)
    }

    /// Whether moving `i0` to `p` with color `c` (merging `i1` into it) flips or degenerates one
    /// of `i0`'s triangles, or reshapes one that spans a color edge (colors differing by more than
    /// the bound); marks in `deleted` those the collapse removes (they hold both).
    func flipped(_ p: SIMD3<Double>, _ c: SIMD3<Float>, _ i0: Int, _ i1: Int, _ deleted: inout [Bool]) -> Bool {
        let s0 = Int(tstart[i0])
        let moves = p != pos[i0]
        for k in 0..<Int(tcount[i0]) {
            let t = Int(refT[s0 + k]), s = Int(refS[s0 + k])
            if tdeleted[t] { continue }
            let id1 = Int(tv[t * 3 + (s + 1) % 3]), id2 = Int(tv[t * 3 + (s + 2) % 3])
            if id1 == i1 || id2 == i1 {
                deleted[k] = true
                continue
            }
            var d1 = pos[id1] - p, d2 = pos[id2] - p
            let l1 = (d1 * d1).sum().squareRoot(), l2 = (d2 * d2).sum().squareRoot()
            guard l1 > 0, l2 > 0 else { return true }
            d1 /= l1
            d2 /= l2
            if abs((d1 * d2).sum()) > 0.999 { return true }
            var n = SIMD3(d1.y * d2.z - d1.z * d2.y, d1.z * d2.x - d1.x * d2.z, d1.x * d2.y - d1.y * d2.x)
            n /= (n * n).sum().squareRoot()
            if (SIMD3<Float>(n) * tnormal[t]).sum() < parameters.minNormalDot { return true }
            // A triangle across a color edge keeps its shape: moving its corner would move the
            // edge or blend the colors over a longer span.
            if moves && Decimator.spread(c, col[id1], col[id2]) > parameters.maxColorDifference { return true }
        }
        return false
    }

    /// Points `v`'s surviving triangles at `i0` (or deletes those marked), refreshes their edge
    /// errors and appends their references for `i0`. Returns the triangles deleted.
    mutating func update(_ i0: Int, from v: Int, _ deleted: [Bool]) -> Int {
        var removed = 0
        let s0 = Int(tstart[v])
        for k in 0..<Int(tcount[v]) {
            let t = Int(refT[s0 + k]), s = refS[s0 + k]
            if tdeleted[t] { continue }
            if deleted[k] {
                tdeleted[t] = true
                removed += 1
                continue
            }
            tv[t * 3 + Int(s)] = Int32(i0)
            tdirty[t] = true
            edgeErrors(t)
            refT.append(Int32(t))
            refS.append(s)
        }
        return removed
    }

    mutating func edgeErrors(_ t: Int) {
        var lo = Float.infinity
        for j in 0..<3 {
            let e = Float(collapse(Int(tv[t * 3 + j]), Int(tv[t * 3 + (j + 1) % 3])).error)
            terr[t * 4 + j] = e
            lo = Swift.min(lo, e)
        }
        terr[t * 4 + 3] = lo
    }

    func plane(of t: Int) -> (n: SIMD3<Double>, d: Double)? {
        let a = pos[Int(tv[t * 3])], b = pos[Int(tv[t * 3 + 1])], c = pos[Int(tv[t * 3 + 2])]
        let u = b - a, w = c - a
        var n = SIMD3(u.y * w.z - u.z * w.y, u.z * w.x - u.x * w.z, u.x * w.y - u.y * w.x)
        let len = (n * n).sum().squareRoot()
        guard len > 0 else { return nil }
        n /= len
        return (n, -(n * a).sum())
    }

    /// Compacts the triangles kept, in order (their normals are left to `rebuildReferences`).
    mutating func dropDeletedTriangles() {
        var dst = 0
        for t in 0..<tdeleted.count where !tdeleted[t] {
            if dst != t {
                for j in 0..<3 { tv[dst * 3 + j] = tv[t * 3 + j] }
                for j in 0..<4 { terr[dst * 4 + j] = terr[t * 4 + j] }
            }
            dst += 1
        }
        tv.truncate(to: dst * 3)
        terr.truncate(to: dst * 4)
        tdeleted.reset(count: dst, to: false)
        tnormal.truncate(to: dst)
    }

    /// Starts a pass: clears the dirty flags and rebuilds the normals and the vertices' references.
    mutating func rebuildReferences() {
        let nt = tdeleted.count
        tdirty.reset(count: nt, to: false)
        for t in 0..<nt { tnormal[t] = plane(of: t).map { SIMD3<Float>($0.n) } ?? .zero }
        for v in 0..<tcount.count { tcount[v] = 0 }
        for i in 0..<(nt * 3) { tcount[Int(tv[i])] += 1 }
        var acc: Int32 = 0
        for v in 0..<tcount.count {
            tstart[v] = acc
            acc += tcount[v]
        }
        refT.reset(count: nt * 3, to: 0)
        refS.reset(count: nt * 3, to: 0)
        let fill = tstart.copy()
        defer { fill.free() }
        for t in 0..<nt {
            for s in 0..<3 {
                let v = Int(tv[t * 3 + s])
                refT[Int(fill[v])] = Int32(t)
                refS[Int(fill[v])] = UInt8(s)
                fill[v] += 1
            }
        }
    }

    /// Adds each triangle's plane to its corners' quadrics.
    mutating func accumulateQuadrics() {
        for t in 0..<tdeleted.count {
            guard let (n, d) = plane(of: t) else { continue }
            let q = Quadric(n: n, d: d)
            for s in 0..<3 { quadric[Int(tv[t * 3 + s])] = quadric[Int(tv[t * 3 + s])] + q }
        }
    }

    /// A vertex is on the boundary if one of its edges has a single triangle.
    mutating func markBoundary() {
        var neighbors: [Int32] = []
        for v in 0..<tcount.count {
            neighbors.removeAll(keepingCapacity: true)
            let s0 = Int(tstart[v])
            for k in 0..<Int(tcount[v]) {
                let t = Int(refT[s0 + k]), s = Int(refS[s0 + k])
                neighbors.append(tv[t * 3 + (s + 1) % 3])
                neighbors.append(tv[t * 3 + (s + 2) % 3])
            }
            border[v] = VertexFaces.hasUnpairedNeighbor(&neighbors)
        }
    }

    func result() -> TriangleMesh {
        defer {
            pos.free(); col.free(); quadric.free(); border.free(); tstart.free(); tcount.free()
            tv.free(); terr.free(); tnormal.free(); tdeleted.free(); tdirty.free(); refT.free(); refS.free()
        }
        var remap = [Int32](repeating: -1, count: pos.count)
        var positions: [SIMD3<Float>] = [], colors: [SIMD3<Float>] = [], indices: [UInt32] = []
        for t in 0..<tdeleted.count where !tdeleted[t] {
            for s in 0..<3 {
                let v = Int(tv[t * 3 + s])
                if remap[v] < 0 {
                    remap[v] = Int32(positions.count)
                    positions.append(SIMD3<Float>(pos[v] + center))
                    colors.append(col[v])
                }
                indices.append(UInt32(remap[v]))
            }
        }
        let normals = TriangleMesh.vertexNormals(positions: positions, indices: indices)
        return TriangleMesh(positions: positions, normals: normals, colors: colors, indices: indices)
    }
}
