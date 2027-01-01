// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Feature-preserving denoising of a `TriangleMesh` by bilateral normal filtering (Zheng et al.,
// "Bilateral Normal Filtering for Mesh Denoising", TVCG 2011) followed by the vertex update that
// fits the vertices to the filtered face normals (Sun et al., "Fast and Effective Feature-Preserving
// Mesh Denoising", TVCG 2007). A face's normal is averaged with those of the faces around it,
// weighted by area, by distance and by how alike the normals already are, so the noise on a flat
// or smoothly curved surface averages out while a crease between differently facing surfaces
// (whose normals differ by more than the range) stays sharp.

import Foundation
import simd

extension TriangleMesh {

    public struct SmoothingParameters: Sendable {
        /// Passes of normal filtering.
        public var normalIterations: Int
        /// Passes of the vertex update toward the filtered normals.
        public var vertexIterations: Int
        /// Spatial range (m) of the normal filter's Gaussian weight over face centroid distance.
        public var spatialSigma: Float
        /// Range of the normal filter's weight over |n_i - n_j| (2 sin(angle / 2)): faces turned
        /// by much more than about 2 asin(rangeSigma / 2) barely count, which keeps creases.
        public var rangeSigma: Float
        /// No vertex moves farther than this (m) from where it started.
        public var maxDisplacement: Float

        public init(normalIterations: Int = 3, vertexIterations: Int = 8, spatialSigma: Float,
                    rangeSigma: Float = 0.35, maxDisplacement: Float) {
            precondition(normalIterations >= 0 && vertexIterations >= 0)
            precondition(spatialSigma > 0 && rangeSigma > 0 && maxDisplacement >= 0)
            self.normalIterations = normalIterations
            self.vertexIterations = vertexIterations
            self.spatialSigma = spatialSigma
            self.rangeSigma = rangeSigma
            self.maxDisplacement = maxDisplacement
        }
    }

    /// The mesh denoised under `parameters` (same vertices, triangles and colors; new positions
    /// and normals). Boundary vertices (holes, the outline) keep their positions.
    public func smoothed(_ parameters: SmoothingParameters) -> TriangleMesh {
        let nv = vertexCount, nf = triangleCount
        guard nf > 0, parameters.vertexIterations > 0 else { return self }
        let around = VertexFaces(vertexCount: nv, indices: indices)
        let border = around.boundaryVertices(indices: indices)
        var pos = positions
        var faces = MeshFaces(positions: positions, indices: indices)

        // Bilateral normal filtering over each face's vertex ring.
        let invS = 1 / (2 * parameters.spatialSigma * parameters.spatialSigma)
        let invR = 1 / (2 * parameters.rangeSigma * parameters.rangeSigma)
        var filtered = faces.normal
        faces.normal = []
        var next = filtered
        for _ in 0..<parameters.normalIterations {
            for f in 0..<nf {
                let ci = faces.centroid[f], ni = filtered[f]
                var acc = SIMD3<Float>.zero
                for k in 0..<3 {
                    for s in around.range(of: Int(indices[3 * f + k])) {
                        let g = Int(around.faces[s])
                        let d = faces.centroid[g] - ci
                        let dn = filtered[g] - ni
                        let w = faces.area[g] * exp(-simd_length_squared(d) * invS - simd_length_squared(dn) * invR)
                        acc += w * filtered[g]
                    }
                }
                let len = simd_length(acc)
                next[f] = len > 0 ? acc / len : ni
            }
            swap(&filtered, &next)
        }
        next = []

        // Vertices fitted to the filtered normals: each moves toward the planes of its faces
        // (through their current centroids, with the filtered normals).
        let maxD2 = parameters.maxDisplacement * parameters.maxDisplacement
        for _ in 0..<parameters.vertexIterations {
            for v in 0..<nv where !border[v] {
                let ring = around.range(of: v)
                guard !ring.isEmpty else { continue }
                var delta = SIMD3<Float>.zero
                for s in ring {
                    let g = Int(around.faces[s])
                    let n = filtered[g]
                    delta += n * simd_dot(n, faces.centroid[g] - pos[v])
                }
                var p = pos[v] + delta / Float(ring.count)
                let off = p - positions[v]
                let d2 = simd_length_squared(off)
                if d2 > maxD2 { p = positions[v] + off * (parameters.maxDisplacement / d2.squareRoot()) }
                pos[v] = p
            }
            for f in 0..<nf {
                faces.centroid[f] = (pos[Int(indices[3 * f])] + pos[Int(indices[3 * f + 1])] + pos[Int(indices[3 * f + 2])]) / 3
            }
        }
        let normals = TriangleMesh.vertexNormals(positions: pos, indices: indices)
        return TriangleMesh(positions: pos, normals: normals, colors: colors, indices: indices)
    }
}
