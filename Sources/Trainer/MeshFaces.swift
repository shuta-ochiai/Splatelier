// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Per-triangle geometry and vertex adjacency of an indexed triangle mesh, for the passes that work
// face by face (`TriangleMesh.smoothed`, `MeshPlanarity`).

import simd

/// Each triangle's centroid, unit normal (zero for a degenerate triangle) and area.
struct MeshFaces {
    var centroid: [SIMD3<Float>]
    var normal: [SIMD3<Float>]
    var area: [Float]

    init(positions: [SIMD3<Float>], indices: [UInt32]) {
        let n = indices.count / 3
        centroid = []; normal = []; area = []
        centroid.reserveCapacity(n); normal.reserveCapacity(n); area.reserveCapacity(n)
        for t in 0..<n {
            let a = positions[Int(indices[3 * t])], b = positions[Int(indices[3 * t + 1])]
            let c = positions[Int(indices[3 * t + 2])]
            let cr = cross(b - a, c - a)
            let len = length(cr)
            centroid.append((a + b + c) / 3)
            normal.append(len > 0 ? cr / len : .zero)
            area.append(len / 2)
        }
    }

    var count: Int { area.count }
}

/// The triangles around each vertex: `faces[range(of: v)]`, in ascending order.
struct VertexFaces {
    private let start: [Int32]
    let faces: [Int32]

    init(vertexCount: Int, indices: [UInt32]) {
        var start = [Int32](repeating: 0, count: vertexCount + 1)
        for i in indices { start[Int(i) + 1] += 1 }
        for v in 0..<vertexCount { start[v + 1] += start[v] }
        var faces = [Int32](repeating: 0, count: indices.count)
        var fill = start
        for (k, i) in indices.enumerated() {
            faces[Int(fill[Int(i)])] = Int32(k / 3)
            fill[Int(i)] += 1
        }
        self.start = start
        self.faces = faces
    }

    @inline(__always)
    func range(of v: Int) -> Range<Int> { Int(start[v])..<Int(start[v + 1]) }

    /// Vertices on an edge that only one triangle uses (some neighbor appears once around them).
    func boundaryVertices(indices: [UInt32]) -> [Bool] {
        var neighbors: [UInt32] = []
        return (0..<(start.count - 1)).map { v in
            neighbors.removeAll(keepingCapacity: true)
            for s in range(of: v) {
                let f = Int(faces[s])
                for k in 0..<3 where indices[3 * f + k] != UInt32(v) { neighbors.append(indices[3 * f + k]) }
            }
            return VertexFaces.hasUnpairedNeighbor(&neighbors)
        }
    }

    /// Whether some vertex occurs once in `neighbors`, the other corners of the triangles around a
    /// vertex: the edge to it has a single triangle. Sorts `neighbors`.
    static func hasUnpairedNeighbor<Index: Comparable>(_ neighbors: inout [Index]) -> Bool {
        neighbors.sort()
        var i = 0
        while i < neighbors.count {
            var j = i + 1
            while j < neighbors.count && neighbors[j] == neighbors[i] { j += 1 }
            if j - i == 1 { return true }
            i = j
        }
        return false
    }
}
