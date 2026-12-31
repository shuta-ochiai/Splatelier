// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Splatelier contributors

import Testing
import Trainer
@testable import Capture

/// `CaptureTraining.AppPreset`: the app's Hybrid schedule (start 1/5, stop 3/4, 16 fires, at least
/// 25 iterations apart).
@Test
func appPresetScheduleMatchesTheApp() {
    // (iterations, start, stop, every, fires)
    let cases = [
        (200, 100, 150, 25, 2),
        (500, 100, 375, 25, 11),
        (1200, 240, 900, 41, 16),
        (2400, 480, 1800, 82, 16),
        (5000, 1000, 3750, 171, 16),
    ]
    for (iterations, start, stop, every, fires) in cases {
        let s = CaptureTraining.AppPreset.schedule(iterations: iterations)
        #expect(s.refineStartIter == start, "\(iterations) iters")
        #expect(s.refineStopIter == stop, "\(iterations) iters")
        #expect(s.refineEvery == every, "\(iterations) iters")
        #expect(s.approximateFireCount == fires, "\(iterations) iters")
    }
}

@Test
func appPresetStrategyIsHybrid() {
    let strategy = CaptureTraining.AppPreset.strategy(iterations: 1200, cap: 300_000)
    #expect(strategy.capMax == 300_000)
    #expect(strategy.refineStartIter == 240)
    #expect(strategy.refineStopIter == 900)
    #expect(strategy.refineEvery == 41)
    #expect(strategy.minOpacity == 0.15)
    #expect(strategy.pruneDeadGaussians)
    #expect(strategy.bloatScaleMultiple == 100)
    #expect(strategy.faintPruneScaleMultiple == 1)
}

/// The app makes the finest mesh, and the fine one where memory is short.
@Test
func meshPresetFollowsTheFreeMemory() {
    #expect(CaptureTraining.AppPreset.meshPreset(freeMemory: 4 << 30) == .finest)
    #expect(CaptureTraining.AppPreset.meshPreset(freeMemory: 1 << 30) == .fine)
    #expect(CaptureTraining.AppPreset.meshPreset(freeMemory: 0) == .fine)
    #expect(CaptureTraining.AppPreset.MeshPreset.finest.maxDepthViews == CaptureTraining.AppPreset.finestMeshDepthViews)
    #expect(CaptureTraining.AppPreset.MeshPreset.fine.maxDepthViews == 0)
}

@Test
func fixedAndFineMeshParameters() {
    let app = CaptureTraining.AppPreset.meshParameters
    #expect(app.tsdf.voxelSize == 0.005 && app.tsdf.maxVoxels == 12_000_000)
    #expect(app.adaptiveVoxel == nil && app.slabVoxels == 0 && app.decimationVoxels == nil)
    #expect(!app.tsdf.bilinearDepth && !app.tsdf.viewAngleWeight && !app.tsdf.behindFalloff)
    let fine = CaptureTraining.AppPreset.fineMeshParameters
    #expect(fine.adaptiveVoxel?.pixels == 2 && fine.slabVoxels == 4_000_000 && fine.decimationVoxels == 0.25)
    #expect(fine.tsdf.bilinearDepth && fine.tsdf.viewAngleWeight && fine.tsdf.behindFalloff)
    #expect(fine.tsdf.truncationVoxels == 6 && fine.smoothingVoxels == 0.5)
    #expect(app.smoothingVoxels == nil)
}

/// The finest mesh: a voxel of 1 depth pixel with the post-processing at the fine mesh's 2.
@Test
func finestMeshKeepsTheFineMeshScaleOfPostProcessing() {
    let fine = CaptureTraining.AppPreset.fineMeshParameters
    let finest = CaptureTraining.AppPreset.finestMeshParameters
    #expect(finest.adaptiveVoxel?.pixels == 1 && finest.tsdf.maxVoxels == 128_000_000)
    #expect(finest.tsdf.truncationVoxels == 9 && finest.tsdf.allocationVoxels == 6)
    #expect(finest.smoothingPixels == fine.adaptiveVoxel?.pixels && finest.decimationPixels == fine.adaptiveVoxel?.pixels)
    #expect(finest.decimationBeforeSmoothing && finest.minWeightFollowsViews && finest.minWeight == fine.minWeight)
    #expect(finest.smoothingVoxels == fine.smoothingVoxels && finest.decimationVoxels == fine.decimationVoxels)
    // The fine mesh itself uses none of it.
    #expect(fine.tsdf.allocationVoxels == nil && !fine.minWeightFollowsViews && !fine.decimationBeforeSmoothing)
    #expect(fine.smoothingPixels == nil && fine.decimationPixels == nil)
}

/// The fine mesh with another voxel changes the voxel, the truncation and the cap, and nothing else.
@Test
func fineMeshVoxelVariantKeepsTheRestOfThePreset() {
    let fine = CaptureTraining.AppPreset.fineMeshParameters
    let same = CaptureTraining.AppPreset.fineMeshParameters(pixels: 2)
    #expect(same.adaptiveVoxel?.pixels == 2 && same.tsdf.truncationVoxels == fine.tsdf.truncationVoxels)
    #expect(same.tsdf.maxVoxels == fine.tsdf.maxVoxels)
    let finer = CaptureTraining.AppPreset.fineMeshParameters(pixels: 1.5, truncationVoxels: 8, maxVoxels: 96_000_000)
    #expect(finer.adaptiveVoxel?.pixels == 1.5 && finer.tsdf.truncationVoxels == 8 && finer.tsdf.maxVoxels == 96_000_000)
    #expect(finer.adaptiveVoxel?.minSize == fine.adaptiveVoxel?.minSize)
    #expect(finer.adaptiveVoxel?.maxSize == fine.adaptiveVoxel?.maxSize)
    #expect(finer.slabVoxels == fine.slabVoxels && finer.decimationVoxels == fine.decimationVoxels)
    #expect(finer.smoothingVoxels == fine.smoothingVoxels && finer.minWeight == fine.minWeight)
    #expect(finer.tsdf.bilinearDepth && finer.tsdf.viewAngleWeight && finer.tsdf.behindFalloff)
}
