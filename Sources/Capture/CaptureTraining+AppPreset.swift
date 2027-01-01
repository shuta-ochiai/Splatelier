// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import Trainer

extension CaptureTraining {
    /// The app's configuration: it trains with InstantGS (`instantGS(gaussianCap:)`) from the seed of
    /// `MVSMode`. CLI `train-capture` trains with the same values, which its env variables override.
    public enum AppPreset {
        /// What the app trains with: InstantGS with upstream's options (1000 iterations, SH degree 3),
        /// in the app variant (`InstantGSVariant.app`: `geometryRegularization` on the MVS depth, so the
        /// mesh can use the trained Gaussians' surface depth, and Splatelier's near plane, photometric
        /// gains and free-space term) with `gaussianCap` as its soft cap. `train-capture`'s default too.
        public static func instantGS(gaussianCap: Int = defaultGaussianCap)
            -> (options: InstantGSOptions, variant: InstantGSVariant) {
            (InstantGSOptions(), InstantGSVariant.app(geometry: geometryRegularization, gaussianCap: gaussianCap))
        }

        /// The app's Gaussian cap. Caps both the initial count and growth (InstantGS's growth softly: the step that
        /// reaches it can end somewhat above). With 600k, held-out PSNR over nine captures moved by -0.6 to +0.2 dB and
        /// varied more from run to run.
        public static let defaultGaussianCap = 300_000
        /// Most initial Gaussians for `cap`: 5/6 of it (250k of 300k), which leaves room to densify.
        public static func initialGaussianCap(cap: Int) -> Int { cap * 5 / 6 }
        /// Opacity of the seed Gaussians. Starting opaque (rather than 3DGS's 0.1) lets a short run
        /// settle on opaque surfaces instead of stacks of faint discs.
        public static let seedOpacity: Float = 0.5
        /// Tile size in pixels of Splatelier's rasterizer. A pair's cost is per pixel of its tile and most Gaussians
        /// are small, so 8×8 tiles rasterize at about 60% of the cost of 16×16. Their lists are split
        /// from sorted 16×16 ones (`TileBinning.binSplit`), which keeps the extra pairs out of the
        /// sort.
        public static let tileSize = 8
        /// Geometric regularization (G³S surface depth with normal consistency and the MVS depth,
        /// every 8 iterations from 30% of training), so the Gaussians' surface depth gives a flat
        /// TSDF mesh (generated after training in the app). The MVS depth loss weighs ten times
        /// G³S's: at 0.05 the surface drifted into 10-50 cm bows on plain walls even where the
        /// coarse-to-fine MVS (`MVSMode`) measured them flat. Samples more than 8% off the MVS depth
        /// are left out, so where MVS is wrong (a thin bar's depth spread onto the floor behind it)
        /// the strong loss does not drag the surface. Over 11 captures the planes' spread fell in 8
        /// (by up to a third on a glossy panel) at the same held-out PSNR.
        public static let geometryRegularization: GeometryRegularization? =
            GeometryRegularization(mvsDepthWeight: 0.5, mvsTruncation: 0.08)
        /// The meshes after training. The app makes the finest one its free memory allows (`meshPreset(freeMemory:)`).
        public enum MeshPreset: String, Sendable, CaseIterable {
            /// Fixed 5 mm voxels (`meshParameters`), the app's before the two below; for comparisons (CLI).
            case fixed
            /// Voxels of 2 depth pixels (`fineMeshParameters`).
            case fine
            /// Voxels of 1 depth pixel (`finestMeshParameters`).
            case finest

            public var parameters: CaptureMeshing.Parameters {
                switch self {
                case .fixed: meshParameters
                case .fine: fineMeshParameters
                case .finest: finestMeshParameters
                }
            }
            /// The most views the surface depth is rendered from (0: every training view).
            public var maxDepthViews: Int { self == .finest ? finestMeshDepthViews : 0 }
        }

        /// The finest mesh, or the fine one where less than `finestMeshFreeMemory` bytes are free when it starts.
        public static func meshPreset(freeMemory: Int) -> MeshPreset {
            freeMemory >= finestMeshFreeMemory ? .finest : .fine
        }
        /// On an iPhone 16 Pro the finest mesh added 1.4-1.5 GB to the app's footprint (486 and 380 frames; 2.1 and
        /// 2.3 GB in all), the fine one 0.2 GB.
        public static let finestMeshFreeMemory = 2 << 30

        /// 5 mm voxels, at most 12 million allocated (≈ 145MB; beyond that the voxel size is widened automatically).
        public static let meshParameters = CaptureMeshing.Parameters(
            tsdf: TSDFFusion.Parameters(voxelSize: 0.005, maxVoxels: 12_000_000, voxelsPerDispatch: 1_000_000))

        /// A finer, cleaner mesh, the app's where memory is short (developer builds: SPLATELIER_FINE_MESH=1; CLI
        /// mesh-app: MESH_PRESET=fine). The voxel is 2 depth pixels at the median depth (1 mm-2 cm)
        /// instead of a fixed 5 mm, so a close-up of a small object gets voxels as fine as its
        /// depth maps resolve, and a room about the size the voxel cap gave it before. The grid is
        /// fused and meshed in slabs of 4 million voxels (48 MB), so up to 48 million fit in less
        /// memory than the 12 million held at once before. The depth is read bilinearly, grazing
        /// views and the far side of thin parts weigh less, and the truncation spans 6 voxels
        /// (4 left holes on far, noisier surfaces once the voxels shrank). The mesh is then
        /// denoised within half a voxel and simplified within a quarter voxel where that keeps
        /// the color. Over eight captures (Mac, mesh-eval) the mesh's color PSNR on held-out views
        /// moved by -0.02 to +0.75 dB (+0.25 to +0.45 at close range), the depth roughness fell by
        /// 37-62% on all eight, the triangles were 46-90% of the fixed-voxel mesh's, and the step
        /// took 2.4-3.8 s longer at a peak footprint no higher than before these changes.
        public static let fineMeshParameters = CaptureMeshing.Parameters(
            tsdf: TSDFFusion.Parameters(
                voxelSize: 0.005, truncationVoxels: 6, maxVoxels: 48_000_000, voxelsPerDispatch: 1_000_000,
                behindFalloff: true, viewAngleWeight: true, minViewCosine: 0.1, bilinearDepth: true),
            adaptiveVoxel: CaptureMeshing.AdaptiveVoxel(pixels: 2, minSize: 0.001, maxSize: 0.02),
            slabVoxels: 4_000_000,
            decimationVoxels: 0.25,
            smoothingVoxels: 0.5)

        /// `fineMeshParameters` with another voxel: `pixels` depth pixels at the median depth instead of 2, a
        /// truncation of `truncationVoxels` voxels instead of 6 and at most `maxVoxels` allocated voxels instead of
        /// 48 million (above that the voxel is widened). The allocated voxels grow about as 1 / pixels² at the same
        /// truncation in voxels, and so do the fusion time and the triangles before decimation.
        static func fineMeshParameters(
            pixels: Float, truncationVoxels: Float? = nil, maxVoxels: Int? = nil
        ) -> CaptureMeshing.Parameters {
            var parameters = fineMeshParameters
            parameters.adaptiveVoxel?.pixels = pixels
            if let truncationVoxels { parameters.tsdf.truncationVoxels = truncationVoxels }
            if let maxVoxels { parameters.tsdf.maxVoxels = maxVoxels }
            return parameters
        }

        /// The app's mesh, finer than `fineMeshParameters` (developer builds: SPLATELIER_FINE_MESH=2 whatever memory is
        /// free; CLI mesh-app: the default, MESH_PRESET=finest), for depth from `finestMeshDepthViews` views. The voxel is 1
        /// depth pixel, so thin parts such as rails come out round, with these changes to pay for it and
        /// to keep the rest as it was:
        /// - The denoising and the simplification stay at the scale of 2 depth pixels, the fine preset's
        ///   voxel, and the mesh is simplified before the denoising too, so its passes stay cheap.
        /// - The truncation is 9 depth pixels, between the fine preset's 12 and the 6 its 6 voxels would
        ///   be here: where few views see a surface their depths disagree by several pixels, and a narrow
        ///   truncation leaves holes there; a wider one is less accurate on DTU. Blocks are allocated
        ///   within 6 voxels all the same.
        /// - Blocks are also allocated beyond the trimmed grid box where at least 4 views' depth lies. The box
        ///   cuts off the extremes of the depth points, which in a room are its corners and edges, and its
        ///   margin is counted in voxels: with voxels half the size every such corner had a slit.
        /// - The observation threshold follows the share of views rendered.
        /// - At most 128 million voxels: above that the voxel widens, which bounds the time, the memory
        ///   and the file of a large scene.
        ///
        /// The color bound of the simplification stays the fine preset's 0.06. A bound of 0.15 blurred painted patterns
        /// and lettering on flat surfaces: over five captures the simplified mesh, drawn from 8 cameras, was 2-10 dB
        /// farther from the unsimplified one than with 0.06, whose files are 1.4-3.0× as large (81-143 MB).
        ///
        /// With the bound of 0.15, over eight captures (two runs each, Mac, mesh-eval) against `fineMeshParameters`,
        /// color PSNR came out 0.05 dB lower on average (0.09 higher to 0.23 lower), coverage rose by 1.1 points (on all
        /// eight), the open share of the inner corners fell from 2.6 to 1.8% and that of the rest of the inside from
        /// 3.0 to 2.6%, the roughness fell by 0.14° (on six of the eight), thin-structure recall rose by
        /// 2 points (most of it on one capture), and the mean Chamfer distance on three DTU scans was
        /// 1.111 mm against 1.120.
        public static let finestMeshParameters: CaptureMeshing.Parameters = {
            var parameters = fineMeshParameters(pixels: 1, truncationVoxels: 9, maxVoxels: 128_000_000)
            parameters.tsdf.allocationVoxels = 6
            parameters.tsdf.minViewsBeyondBounds = 4
            parameters.minWeightFollowsViews = true
            parameters.smoothingPixels = 2
            parameters.smoothingPassPower = 1
            parameters.decimationPixels = 2
            parameters.decimationBeforeSmoothing = true
            return parameters
        }()
        /// Views the surface depth of `finestMeshParameters` is rendered from (evenly spaced; the fine
        /// preset uses every training view), which pays for part of the finer voxels' time.
        public static let finestMeshDepthViews = 120
    }
}
