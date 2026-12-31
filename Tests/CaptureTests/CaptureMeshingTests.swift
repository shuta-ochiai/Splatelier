// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import Testing
@testable import Capture
import Trainer

/// The adaptive voxel is `pixels` × the median depth / focal length, clamped to its range.
@Test
func adaptiveVoxelFollowsThePixelFootprint() {
    func view(depth: Float) -> CostVolumeMVS.DepthView {
        CostVolumeMVS.DepthView(
            width: 4, height: 4, depth: [Float](repeating: depth, count: 16),
            rgb: [UInt8](repeating: 0, count: 48),
            viewmat: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
            intrinsics: (fx: 400, fy: 400, cx: 2, cy: 2))
    }
    // Three views at 0.4 m and one at 4 m: the median footprint is 0.4 / 400 = 1 mm.
    let views = [view(depth: 0.4), view(depth: 0.4), view(depth: 0.4), view(depth: 4)]
    let footprint = CaptureMeshing.medianPixelFootprint(views)
    #expect(footprint.map { abs($0 - 0.001) < 1e-6 } == true)
    // Pixels beyond maxDepth are left out.
    #expect(CaptureMeshing.medianPixelFootprint([view(depth: 4)], maxDepth: 1) == nil)
    let adaptive = CaptureMeshing.AdaptiveVoxel(pixels: 2, minSize: 0.0015, maxSize: 0.005)
    #expect(abs(adaptive.voxelSize(pixelFootprint: 0.001) - 0.002) < 1e-7)
    #expect(adaptive.voxelSize(pixelFootprint: 0.0001) == 0.0015)
    #expect(adaptive.voxelSize(pixelFootprint: 0.01) == 0.005)
}

/// The fragment threshold scales with the voxel's area when a reference voxel is given.
@Test
func componentThresholdScalesWithVoxelArea() {
    var p = CaptureMeshing.Parameters(minComponentTriangles: 200)
    #expect(p.minComponentTriangles(voxelSize: 0.0025) == 200)
    p.componentReferenceVoxel = 0.005
    #expect(p.minComponentTriangles(voxelSize: 0.0025) == 800)
    #expect(p.minComponentTriangles(voxelSize: 0.005) == 200)
}

/// The post-processing length is the footprint of the given depth pixels, never below the voxel, and
/// the voxel without the switch or without a depth pixel to measure in.
@Test
func postProcessingLengthFollowsTheDepthPixel() {
    let adaptive = CaptureMeshing.AdaptiveVoxel(pixels: 1, minSize: 0.001, maxSize: 0.02)
    func length(_ pixels: Float?, voxel: Float, footprint: Float?, _ a: CaptureMeshing.AdaptiveVoxel? = adaptive) -> Float {
        CaptureMeshing.postProcessingLength(pixels: pixels, voxelSize: voxel, pixelFootprint: footprint, adaptive: a)
    }
    // A 1-pixel voxel of 2 mm, measured at 2 pixels: 4 mm.
    #expect(abs(length(2, voxel: 0.002, footprint: 0.002) - 0.004) < 1e-7)
    #expect(length(nil, voxel: 0.002, footprint: 0.002) == 0.002)
    #expect(length(2, voxel: 0.002, footprint: nil) == 0.002)
    #expect(length(2, voxel: 0.002, footprint: 0.002, nil) == 0.002)
    // A voxel the cap on allocated voxels widened beyond that footprint stays the measure.
    #expect(length(2, voxel: 0.005, footprint: 0.002) == 0.005)
    // The adaptive voxel's range bounds it as it bounds the voxel.
    #expect(length(2, voxel: 0.015, footprint: 0.015) == 0.02)
}

/// The threshold of observations falls with the share of the cameras depth is rendered from.
@Test
func minWeightFollowsTheShareOfViews() {
    var parameters = CaptureMeshing.Parameters(minWeight: 3)
    #expect(parameters.minWeight(views: 120, of: 240) == 3)
    parameters.minWeightFollowsViews = true
    #expect(parameters.minWeight(views: 240, of: 240) == 3 && parameters.minWeight(views: 49, of: 49) == 3)
    #expect(parameters.minWeight(views: 120, of: 140) == 3 && parameters.minWeight(views: 120, of: 176) == 2)
    // One view alone never makes a surface, unless the threshold asked for no more.
    #expect(parameters.minWeight(views: 120, of: 2400) == 2)
    parameters.minWeight = 1
    #expect(parameters.minWeight(views: 120, of: 240) == 1)
}

/// An n × n grid of squares of `spacing`, two triangles each, at z = `noise` × a deterministic value
/// in ±1.
private func noisyPlane(n: Int, spacing: Float, noise: Float) -> TriangleMesh {
    var state: UInt32 = 12345
    func random() -> Float {
        state = state &* 1_664_525 &+ 1_013_904_223
        return Float(state >> 8) / Float(1 << 24) * 2 - 1
    }
    var positions: [SIMD3<Float>] = []
    for y in 0...n {
        for x in 0...n { positions.append(SIMD3(Float(x) * spacing, Float(y) * spacing, noise * random())) }
    }
    var indices: [UInt32] = []
    for y in 0..<n {
        for x in 0..<n {
            let a = UInt32(y * (n + 1) + x), b = a + 1, c = a + UInt32(n + 1), d = c + 1
            indices += [a, b, d, a, d, c]
        }
    }
    return TriangleMesh(
        positions: positions, normals: TriangleMesh.vertexNormals(positions: positions, indices: indices),
        colors: [SIMD3<Float>](repeating: SIMD3(repeating: 0.5), count: positions.count), indices: indices)
}

/// A voxel of half the preset's depth pixels with the post-processing left at the preset's scale
/// (`AppPreset.finestMeshParameters`): a noisy plane comes out flatter and in fewer triangles than
/// with the post-processing measured in that voxel.
@Test
func postProcessingAtThePresetScaleFlattensAndSimplifiesAFinerVoxelMore() {
    let voxel: Float = 0.001
    let n = 60
    let inVoxels = CaptureTraining.AppPreset.fineMeshParameters(pixels: 1)
    let atScale = CaptureTraining.AppPreset.finestMeshParameters
    func processed(_ parameters: CaptureMeshing.Parameters) -> TriangleMesh {
        var mesh = noisyPlane(n: n, spacing: voxel, noise: 0.0001)
        CaptureMeshing.denoiseAndDecimate(&mesh, voxelSize: voxel, pixelFootprint: voxel, parameters: parameters,
                                          log: { _ in })
        return mesh
    }
    // RMS height away from the outline, which neither pass moves.
    func rms(_ mesh: TriangleMesh) -> Float {
        let inner = mesh.positions.filter {
            Swift.min($0.x, $0.y) > 5 * voxel && Swift.max($0.x, $0.y) < Float(n - 5) * voxel
        }
        return (inner.reduce(0) { $0 + $1.z * $1.z } / Float(inner.count)).squareRoot()
    }
    let a = processed(inVoxels), b = processed(atScale)
    #expect(b.triangleCount < a.triangleCount, "\(b.triangleCount) against \(a.triangleCount) triangles")
    #expect(rms(b) < rms(a), "rms \(rms(b)) against \(rms(a))")
}
