// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import MLX
import simd
import Testing
@testable import Capture

@Test
func lidarSamplesAreAveragedPerVoxel() {
    // Samples of one surface scattered within a voxel become their confidence-weighted mean; a
    // sample in another voxel stays separate.
    let a = SIMD3<Float>(0.001, 0.002, 0.003)
    let b = SIMD3<Float>(0.009, 0.008, 0.007)
    let far = SIMD3<Float>(0.5, -0.5, 1.25)
    let grey = SIMD3<Float>(repeating: 0.5)
    let out = CaptureTraining.voxelAverage([(a, 1, 1, grey), (b, 1, 3, grey), (far, 0.5, 2, grey)], voxelSize: 0.01)
    #expect(out.count == 2)
    #expect(out.contains { simd_distance($0.position, (a + b) / 2) < 1e-6 && $0.confidence == 1 && $0.depth == 2 })
    #expect(out.contains { simd_distance($0.position, far) < 1e-6 && $0.confidence == 0.5 })
    #expect(CaptureTraining.voxelAverage([], voxelSize: 0.01).isEmpty)
}

@Test
func lidarConfidenceFallsAtEdgesAndRange() {
    let flat = LiDARSample(cameraPoint: SIMD3(0, 0, 1), confidenceLevel: 2, depthSpread: 0)
    #expect(abs(flat.confidence() - 0.8) < 1e-6)             // range term 1 − 1/5
    let medium = LiDARSample(cameraPoint: SIMD3(0, 0, 1), confidenceLevel: 1, depthSpread: 0)
    #expect(abs(medium.confidence() - 0.4) < 1e-6)
    // Spread of 10% of the depth (a depth edge): mixed pixel, no confidence.
    let edge = LiDARSample(cameraPoint: SIMD3(0, 0, 1), confidenceLevel: 2, depthSpread: 0.1)
    #expect(edge.confidence() == 0)
}

@Test
func lidarSamplesTakeTheColorOfTheirPixel() {
    // A 2×2 image with a distinct color per pixel; a sample straight ahead of pixel (1, 0) takes
    // that pixel's color.
    let pixels: [UInt8] = [255, 0, 0,  0, 255, 0,  0, 0, 255,  255, 255, 255]
    let sample = LiDARSample(cameraPoint: SIMD3(0.5, -0.5, 1), confidenceLevel: 2, depthSpread: 0)
    let frame = CapturedFrame(
        image: MLXArray(pixels, [2, 2, 3]),
        viewmat: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        intrinsics: (fx: 1, fy: 1, cx: 1, cy: 1), width: 2, height: 2, timestamp: 0,
        lidarSamples: [sample])
    let scene = CapturedScene(frames: [frame], sparsePoints: [])
    #expect(scene.lidarWorldSamples(colors: true)[0].color == SIMD3(0, 1, 0))
    #expect(scene.lidarWorldSamples(colors: false)[0].color == SIMD3(repeating: 0.5))
}

@Test
func liveLiDARShowsOnlyWellSeenCellsWithoutMVS() {
    func surfel(_ p: SIMD3<Float>, views: Int) -> CaptureSurfelMap.Surfel {
        CaptureSurfelMap.Surfel(position: p, normal: SIMD3(0, 0, 1), color: .zero, cellMeters: 0.01,
                                level: 1, pointCount: 4, viewCount: views)
    }
    let lidar = [surfel(SIMD3(0.005, 0, 0), views: 5),   // MVS shows this spot → hidden
                 surfel(SIMD3(0.5, 0, 0), views: 1),     // one glance → hidden
                 surfel(SIMD3(1.0, 0, 0), views: 3)]     // shown
    let mvs = [surfel(SIMD3(0.01, 0.01, 0.01), views: 2)]
    let shown = LiveLiDARSurfels.shown(lidar, minViews: 3, mvs: mvs, coverCell: 0.03)
    #expect(shown.map(\.position) == [SIMD3(1.0, 0, 0)])
}

@Test
func liveLiDARColorsAreHalfDesaturated() {
    let red = CaptureSurfelMap.Surfel(position: .zero, normal: SIMD3(0, 0, 1), color: SIMD3(1, 0, 0),
                                      cellMeters: 0.01, level: 1, pointCount: 4, viewCount: 3)
    let faded = LiveLiDARSurfels.desaturated(red, keep: 0.5).color
    let luma: Float = 0.299
    #expect(simd_distance(faded, SIMD3(luma + 0.5 * (1 - luma), 0.5 * luma, 0.5 * luma)) < 1e-6)
    #expect(LiveLiDARSurfels.desaturated(red, keep: 1).color == red.color)
}
