// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation

/// Makes a coarse copy of a mesh while it is built from low to high z, for a display: the vertices in a cube of edge `cell`
/// become one at their mean, and triangles that then have no area are dropped. Every call gives what is new; a piece takes
/// its corners at the border from the one before, so that there is no gap. Only triangles with all corners within `reach` of
/// `center` along every axis are taken.
public struct MeshCoarsener {
    private let cell: Float, corner: SIMD3<Float>, side: Int
    /// First triangle not looked at yet, those that wait for the rest of their cubes, and the vertices of finished cubes in
    /// the last layers.
    private var next = 0, waiting: [Int] = [], seen = 0
    private var done: [Int: (position: SIMD3<Float>, color: SIMD3<Float>)] = [:], doneBelow = 0

    public init(cell: Float, center: SIMD3<Float>, reach: Float) {
        precondition(cell > 0 && reach > 0)
        self.cell = cell
        corner = center - SIMD3<Float>(repeating: reach)
        side = Swift.max(1, Int((2 * reach / cell).rounded(.up)))
    }

    /// The copy of what `builder` has gained; no triangle that comes later has a corner below `end`.
    public mutating func add(_ builder: MarchingCubes.SlabMeshBuilder, end: Float) -> TriangleMesh {
        add(positions: builder.positions, colors: builder.colors, indices: builder.indices, end: end)
    }

    mutating func add(positions: [SIMD3<Float>], colors: [SIMD3<Float>], indices: [UInt32], end: Float) -> TriangleMesh {
        if waiting.isEmpty, next == indices.count / 3 { return TriangleMesh(positions: [], normals: [], colors: [], indices: []) }
        // Cubes in layers below this one are complete.
        let complete = Int(Swift.max(0, Swift.min(Float(side), ((end - corner.z) / cell).rounded(.down))))
        var out = TriangleMesh(positions: [], normals: [], colors: [], indices: []), counts: [Float] = []
        let layers = complete - doneBelow + 2, first = Swift.max(0, doneBelow - 2)
        var slots = [Int32](repeating: -1, count: Swift.max(0, layers) * side * side), stillWaiting: [Int] = []
        var known = 0
        // The cube of a vertex as one number (z slowest), -1 outside; of the new vertices at once, as each has six triangles.
        let corner = corner, scale = 1 / cell, side = side, high = Float(side), layer = Int32(side * side)
        func cube(_ p: SIMD3<Float>) -> Int32 {
            let c = (p - corner) * scale
            guard c.x >= 0, c.y >= 0, c.z >= 0, c.x < high, c.y < high, c.z < high else { return -1 }
            return (Int32(c.z) * Int32(side) + Int32(c.y)) * Int32(side) + Int32(c.x)
        }
        let old = seen
        let cubes = positions.withUnsafeBufferPointer { p in
            [Int32](unsafeUninitializedCapacity: p.count - old) { to, n in
                n = p.count - old
                for i in 0..<n { to[i] = cube(p[old + i]) }
            }
        }
        seen = positions.count
        for (key, v) in done {
            slots[key - first * side * side] = Int32(out.positions.count)
            out.positions.append(v.position)
            out.colors.append(v.color)
            counts.append(0)
        }
        known = out.positions.count
        func vertex(_ i: UInt32, _ c: Int32) -> UInt32 {
            let s = Int(c) - first * side * side
            if slots[s] < 0 {
                slots[s] = Int32(out.positions.count)
                out.positions.append(.zero)
                out.colors.append(.zero)
                counts.append(0)
            }
            let k = Int(slots[s])
            if k >= known {
                out.positions[k] += positions[Int(i)]
                out.colors[k] += colors[Int(i)]
                counts[k] += 1
            }
            return UInt32(k)
        }
        indices.withUnsafeBufferPointer { indices in
            positions.withUnsafeBufferPointer { positions in
                cubes.withUnsafeBufferPointer { cubes in
                    func of(_ i: UInt32) -> Int32 { Int(i) >= old ? cubes[Int(i) - old] : cube(positions[Int(i)]) }
                    func take(_ t: Int) {
                        let i = (indices[3 * t], indices[3 * t + 1], indices[3 * t + 2])
                        let a = of(i.0), b = of(i.1), c = of(i.2)
                        // Most have no area in the copy.
                        guard a >= 0, b >= 0, c >= 0, a != b, b != c, a != c else { return }
                        if Swift.max(a, b, c) >= Int32(complete) * layer { stillWaiting.append(t); return }
                        out.indices += [vertex(i.0, a), vertex(i.1, b), vertex(i.2, c)]
                    }
                    for t in waiting { take(t) }
                    for t in next..<(indices.count / 3) { take(t) }
                }
            }
        }
        (next, waiting) = (indices.count / 3, stillWaiting)
        for k in known..<Swift.max(known, out.positions.count) {
            out.positions[k] /= counts[k]
            out.colors[k] /= counts[k]
        }
        // A triangle that waits reaches at most into the layer before its highest: marching cubes' are smaller than a cube.
        done = [:]
        for z in Swift.max(first, complete - 2)..<Swift.max(first, complete) {
            for s in (z - first) * side * side..<(z - first + 1) * side * side where slots[s] >= 0 {
                done[s + first * side * side] = (out.positions[Int(slots[s])], out.colors[Int(slots[s])])
            }
        }
        doneBelow = complete
        out.normals = TriangleMesh.vertexNormals(positions: out.positions, indices: out.indices)
        return out
    }
}
