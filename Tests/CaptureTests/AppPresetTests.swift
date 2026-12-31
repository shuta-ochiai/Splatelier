// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Testing
import Trainer
@testable import Capture

/// What the app trains with: InstantGS with upstream's options, in the app variant with the picker's cap.
@Test
func appPresetTrainsWithTheInstantGSAppVariant() {
    let (options, variant) = CaptureTraining.AppPreset.instantGS(gaussianCap: 150_000)
    // The settings the app shows: 1000 iterations, SH degree 3, SSIM 0.2, black background.
    #expect(options.iterations == 1000 && options.shDegreeIterations.count == 3)
    #expect(options.lambdaDSSIM == 0.2 && !options.whiteBackground)
    #expect(variant.gaussianCap == 150_000 && variant.iterations == nil)
    // The geometric regularization keeps the trained model for the mesh (`Result.meshSource`).
    #expect(variant.geometry?.mvsTruncation == CaptureTraining.AppPreset.geometryRegularization?.mvsTruncation)
    #expect(variant.geometry != nil && variant.nearPlane == 0.01)
    #expect(variant.photometricGains != nil && variant.freeSpace != nil)
    #expect(CaptureTraining.AppPreset.instantGS().variant.gaussianCap == CaptureTraining.AppPreset.defaultGaussianCap)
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
