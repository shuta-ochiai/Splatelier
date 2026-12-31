// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

@testable import Trainer

/// An n × n grid of 1 cm quads (2 triangles each) over x and y: vertex (i, j), at index
/// j (n + 1) + i, lies at z = height(x, y) with `color(i, j)`.
func gridMesh(n: Int, height: (Float, Float) -> Float = { _, _ in 0 },
              color: (Int, Int) -> SIMD3<Float> = { _, _ in SIMD3(0.5, 0.5, 0.5) }) -> TriangleMesh {
    var positions: [SIMD3<Float>] = [], colors: [SIMD3<Float>] = [], indices: [UInt32] = []
    for j in 0...n {
        for i in 0...n {
            let (x, y) = (Float(i) * 0.01, Float(j) * 0.01)
            positions.append(SIMD3(x, y, height(x, y)))
            colors.append(color(i, j))
        }
    }
    for j in 0..<n {
        for i in 0..<n {
            let a = UInt32(j * (n + 1) + i), b = a + 1, c = a + UInt32(n + 1), d = c + 1
            indices += [a, b, d, a, d, c]
        }
    }
    let normals = TriangleMesh.vertexNormals(positions: positions, indices: indices)
    return TriangleMesh(positions: positions, normals: normals, colors: colors, indices: indices)
}
