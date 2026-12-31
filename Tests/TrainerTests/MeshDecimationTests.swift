// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import Testing
@testable import Trainer

private extension TriangleMesh {
    func decimated(_ parameters: DecimationParameters) -> TriangleMesh {
        var mesh = self
        TriangleMesh.decimate(&mesh, parameters)
        return mesh
    }
}

/// A flat, evenly colored grid collapses to a few triangles, keeps its outline and stays flat.
@Test
func decimationCollapsesFlatSurfaces() {
    let mesh = gridMesh(n: 40)
    let out = mesh.decimated(.init(maxError: 0.001))
    #expect(out.triangleCount < mesh.triangleCount / 10)
    #expect(out.positions.allSatisfy { abs($0.z) < 1e-6 })
    // The outline (boundary vertices) is kept: the corners are still there.
    for corner in [SIMD3<Float>(0, 0, 0), SIMD3(0.4, 0, 0), SIMD3(0, 0.4, 0), SIMD3(0.4, 0.4, 0)] {
        #expect(out.positions.contains { (($0 - corner) * ($0 - corner)).sum() < 1e-10 })
    }
    #expect(out.normals.allSatisfy { $0.z > 0.999 })
}

/// A color edge across a flat grid stops collapses across it.
@Test
func decimationKeepsColorEdges() {
    let mesh = gridMesh(n: 40, color: { x, _ in x < 20 ? SIMD3(0.1, 0.1, 0.1) : SIMD3(0.9, 0.9, 0.9) })
    let out = mesh.decimated(.init(maxError: 0.001, maxColorDifference: 0.1))
    #expect(out.triangleCount < mesh.triangleCount / 4)
    // No colors are blended across the edge, and both of its sides keep vertices.
    #expect(out.colors.allSatisfy { $0.x < 0.2 || $0.x > 0.8 })
    let dark = out.positions.indices.filter { abs(out.positions[$0].x - 0.19) < 1e-4 }
    let light = out.positions.indices.filter { abs(out.positions[$0].x - 0.20) < 1e-4 }
    #expect(dark.count >= 2 && light.count >= 2)
    #expect(dark.allSatisfy { out.colors[$0].x < 0.2 } && light.allSatisfy { out.colors[$0].x > 0.8 })
    // Every triangle that spans the edge strip has its dark corners at x = 0.19.
    for t in stride(from: 0, to: out.indices.count, by: 3) {
        let xs = (0..<3).map { out.positions[Int(out.indices[t + $0])].x }
        if xs.contains(where: { $0 > 0.195 }) && xs.contains(where: { $0 < 0.195 }) {
            #expect(xs.allSatisfy { abs($0 - 0.19) < 1e-4 || $0 > 0.195 })
        }
    }
}

/// On a curved surface the vertices stay within the error bound of it.
@Test
func decimationStaysNearCurvedSurfaces() {
    func dome(_ x: Float, _ y: Float) -> Float { 2 * ((x - 0.2) * (x - 0.2) + (y - 0.2) * (y - 0.2)) }
    let mesh = gridMesh(n: 40, height: dome)
    let bound: Float = 0.0005
    let out = mesh.decimated(.init(maxError: bound))
    #expect(out.triangleCount < mesh.triangleCount)
    #expect(out.triangleCount > 50)
    #expect(out.positions.allSatisfy { abs($0.z - dome($0.x, $0.y)) < bound })
}
