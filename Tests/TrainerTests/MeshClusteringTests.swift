// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import simd
import Testing
@testable import Trainer

struct MeshClusteringTests {
    /// The coarse copy of a finely tessellated square has fewer triangles, the same area, plane, side and color.
    @Test
    func aCoarseCopyKeepsTheSurface() {
        let n = 101
        var positions: [SIMD3<Float>] = [], indices: [UInt32] = []
        for y in 0..<n { for x in 0..<n { positions.append(SIMD3<Float>(Float(x), Float(y), 50) / 100) } }
        for y in 0..<(n - 1) {
            for x in 0..<(n - 1) {
                let a = UInt32(y * n + x), b = a + 1, c = a + UInt32(n), d = c + 1
                indices += [a, b, c, b, d, c]
            }
        }
        let colors = [SIMD3<Float>](repeating: SIMD3<Float>(0.2, 0.4, 0.6), count: positions.count)
        func area(_ m: TriangleMesh) -> Float {
            stride(from: 0, to: m.indices.count, by: 3).reduce(0) { sum, t in
                let p = (0..<3).map { m.positions[Int(m.indices[t + $0])] }
                return sum + simd_cross(p[1] - p[0], p[2] - p[0]).z / 2
            }
        }
        func coarsener(_ reach: Float) -> MeshCoarsener { MeshCoarsener(cell: 0.05, center: SIMD3<Float>(0.5, 0.5, 0.5), reach: reach) }
        var whole = coarsener(0.6)
        let coarse = whole.add(positions: positions, colors: colors, indices: indices, end: .greatestFiniteMagnitude)
        #expect(coarse.triangleCount > 300 && coarse.triangleCount < indices.count / 3 / 10)
        #expect(area(coarse) > 0.88 && area(coarse) <= 1)
        #expect(coarse.positions.allSatisfy { abs($0.z - 0.5) < 1e-5 } && coarse.normals.allSatisfy { $0.z > 0.999 })
        #expect(coarse.colors.allSatisfy { simd_distance($0, colors[0]) < 1e-4 })
        #expect(whole.add(positions: positions, colors: colors, indices: indices, end: .greatestFiniteMagnitude).triangleCount == 0)
        var inner = coarsener(0.2)
        let part = inner.add(positions: positions, colors: colors, indices: indices, end: .greatestFiniteMagnitude)
        #expect(part.triangleCount > 0 && part.positions.allSatisfy { abs($0.x - 0.5) <= 0.2 && abs($0.y - 0.5) <= 0.2 })
    }

    /// Slab by slab along z the pieces meet without a gap and are together the copy made at once.
    @Test
    func piecesMeet() {
        // A wall in the y-z plane, its rows of triangles in the order of z
        let n = 101
        var positions: [SIMD3<Float>] = [], indices: [UInt32] = []
        for z in 0..<n { for y in 0..<n { positions.append(SIMD3<Float>(50, Float(y), Float(z)) / 100) } }
        for z in 0..<(n - 1) {
            for y in 0..<(n - 1) {
                let a = UInt32(z * n + y), b = a + 1, c = a + UInt32(n), d = c + 1
                indices += [a, b, c, b, d, c]
            }
        }
        let colors = [SIMD3<Float>](repeating: SIMD3<Float>(0.5, 0.5, 0.5), count: positions.count)
        func triangles(_ m: TriangleMesh) -> [[SIMD3<Float>]] {
            stride(from: 0, to: m.indices.count, by: 3).map { t in (0..<3).map { m.positions[Int(m.indices[t + $0])] } }
        }
        func corners(_ t: [[SIMD3<Float>]]) -> Set<SIMD3<Int32>> { Set(t.flatMap { $0 }.map { SIMD3<Int32>(($0 * 10_000).rounded(.toNearestOrEven)) }) }
        var whole = MeshCoarsener(cell: 0.047, center: SIMD3<Float>(0.5, 0.5, 0.5), reach: 0.6), slabs = whole
        let once = triangles(whole.add(positions: positions, colors: colors, indices: indices, end: .greatestFiniteMagnitude))
        var pieces: [[SIMD3<Float>]] = []
        for end in [13, 27, 60, 100] {
            pieces += triangles(slabs.add(positions: positions, colors: colors, indices: Array(indices[..<(end * (n - 1) * 6)]), end: Float(end) / 100))
        }
        pieces += triangles(slabs.add(positions: positions, colors: colors, indices: indices, end: .greatestFiniteMagnitude))
        #expect(pieces.count == once.count)
        #expect(corners(pieces).count == corners(once).count)
    }
}
