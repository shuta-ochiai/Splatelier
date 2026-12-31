// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Splatelier contributors

import Foundation
import Trainer

extension CaptureTraining {
    /// The app's training configuration, fixed by a parameter sweep. `train`'s defaults are these
    /// values (with `MVSMode` for the seed), so the app only passes what changes per run, and CLI
    /// `train-capture` uses them as the defaults that its env variables override.
    public enum AppPreset {
        /// Gaussian cap (the app's picker default). Caps both the initial count and growth.
        public static let defaultGaussianCap = 300_000
        /// Initial Gaussian count for `cap`: 5/6 of it (250k of 300k), and Hybrid's edge splits grow
        /// it to the cap during the run. This matches a full-cap start in PSNR at slightly lower GPU
        /// energy; starting at 2/3 does not grow to the cap and loses PSNR.
        public static func initialGaussianCap(cap: Int) -> Int { cap * 5 / 6 }
        /// Opacity and scale regularization weight, a tenth of gsplat MCMC's 0.01: at 0.01 it held
        /// most Gaussians near transparent through a short run, so the scene was drawn by many faint
        /// layers and looked hazy.
        public static let regularization: Float = 0.001
        /// Opacity of the seed Gaussians. Starting opaque (rather than 3DGS's 0.1) lets a short run
        /// settle on opaque surfaces instead of stacks of faint discs.
        public static let seedOpacity: Float = 0.5
        /// Learning rate of the view-dependent (degree ≥ 1) SH coefficients: the DC colour's, not
        /// gsplat's DC / 20. A view is drawn about ten times a run, and at a twentieth of the rate
        /// these coefficients hardly moved, so glossy surfaces such as stainless steel came out flat and dull.
        public static let shNLearningRate: Float = 2.5e-3
        /// Weight λ of the D-SSIM term. Above 3DGS's 0.2 it keeps more of the local contrast and
        /// edges, at about 0.1 dB of held-out PSNR.
        public static let lambdaSSIM: Float = 0.5
        /// Backward rasterizer. Off: the coop backward, which sums each SIMD group's gradients
        /// before its atomic adds. The replay cache's backward adds per pixel, and those atomics
        /// made it the larger part of a step: coop takes a step from 18.6 to 12.0 ms and from 142
        /// to 105 mJ of GPU energy on a Mac, and a run from 110 to 67 s on an iPhone 16 Pro, with
        /// the same gradients.
        public static let replayCache: ReplayCacheMode = .off
        /// Fragment slots per pixel of the replay cache, when it is on (a margin covering the
        /// overlap at the center pixel).
        public static let replayKMax = 96
        /// Fraction of iterations in the coarse phase.
        public static let coarseToFineFraction: Float = 0.5
        /// Coarse-phase downscale relative to the capture: 1/3 = 360×270, half the fine resolution.
        public static let coarseToFineFactor = 3
        /// Fine-phase resolution: 2/3 of the capture = 720×540. It matches full resolution in PSNR
        /// at well under half the energy.
        public static let fineResample: (num: Int, den: Int) = (2, 3)
        /// A last phase at another resolution (fraction of the iterations, num/den); nil: none.
        /// The last quarter at the captured resolution (1080×810), with 8-px tiles, gave +0.002
        /// held-out SSIM on average over four captures (none lower) and -0.05 dB PSNR for about the
        /// Mac GPU energy of the old 16-px-tile runs, but on an iPhone 16 Pro its steps take 46 ms
        /// against 32 ms at 2/3: a run took 85-95 s instead of 73-75 s and came to the edge of the
        /// serious thermal state, so it is off. CLI `FINAL_RES=full` and the app's
        /// `SPLATELIER_FINAL_FRAC` turn it on for A/B runs.
        public static let finalResample: (fraction: Float, num: Int, den: Int)? = nil
        /// Rasterizer tile size in pixels. A pair's cost is per pixel of its tile and most Gaussians
        /// are small, so 8×8 tiles rasterize at about 60% of the cost of 16×16. Their lists are split
        /// from sorted 16×16 ones (`TileBinning.binSplit`), which keeps the extra pairs out of the
        /// sort. 15% less GPU energy per run on a Mac than 16×16 tiles at the same held-out PSNR /
        /// SSIM (within run-to-run noise); on an iPhone 16 Pro, with the split done per 16-px tile, a
        /// whole step came out about a fifth shorter than with 16×16 tiles in the step benchmark.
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
        /// A gain per frame on the render (exposure and white balance), fitted from 30% of training
        /// on. Frames shot before the exposure lock, or under a changing light, then do not pull
        /// the scene's colours; with a locked exposure the gains stay near 1.
        public static let photometricGains: PhotometricGainConfig? = PhotometricGainConfig()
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
        /// Over eight captures (two runs each, Mac, mesh-eval) against `fineMeshParameters`, color PSNR came out
        /// 0.05 dB lower on average (0.09 higher to 0.23 lower, beyond the run-to-run spread on four), the looser
        /// color bound's price for files of 0.7-1.5× the size. Coverage rose by 1.1 points (on all eight), the
        /// open share of the inner corners fell from 2.6 to 1.8% and that of the rest of the inside from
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
            parameters.decimationColorDifference = 0.15
            return parameters
        }()
        /// Views the surface depth of `finestMeshParameters` is rendered from (evenly spaced; the fine
        /// preset uses every training view), which pays for part of the finer voxels' time.
        public static let finestMeshDepthViews = 120

        /// When Hybrid densifies (its IGS+ part).
        public struct Schedule: Sendable, Equatable {
            public let refineStartIter: Int
            public let refineStopIter: Int
            public let refineEvery: Int

            public var approximateFireCount: Int {
                guard refineEvery > 0, refineStopIter > refineStartIter else { return 0 }
                return max(1, (refineStopIter - refineStartIter) / refineEvery)
            }
        }

        public static func schedule(iterations: Int) -> Schedule {
            let horizon = max(1, iterations)
            let start = max(100, horizon / 5)
            let stop = max(start + 1, (horizon * 3) / 4)
            // IGS+ LAS is deterministic and edge-guided, so it uses fewer, higher-confidence splits
            // than MCMC. The number of splits sets how fine the Gaussians end up: 16 instead of
            // about 11 makes them 10-16% smaller, where a run twice as long but with 11 splits does
            // not.
            let targetFireCount = 16
            return Schedule(
                refineStartIter: start, refineStopIter: stop,
                refineEvery: max(25, max(1, stop - start) / targetFireCount))
        }

        /// Hybrid: IGS+ LAS growth + MCMC dead prune. The budget freed by pruning goes to edges, and
        /// bloatScaleMultiple also cleans up bloated blobs. The prune takes the faint (opacity ≤ 0.15)
        /// Gaussians larger than the median, which veil the scene, and keeps the faint small ones
        /// that draw fine detail such as text; minOpacity also keeps faint Gaussians from being
        /// split and floors the split halves' opacity. With the SH background, the coarse phase
        /// at half the fine resolution and 4 iter/frame, it beats MCMC + environment sphere in PSNR
        /// at lower energy.
        public static func strategy(iterations: Int, cap: Int) -> IGSPlusStrategy {
            let s = schedule(iterations: iterations)
            return IGSPlusStrategy(
                capMax: cap,
                refineStartIter: s.refineStartIter,
                refineStopIter: s.refineStopIter,
                refineEvery: s.refineEvery,
                minOpacity: 0.15,
                pruneDeadGaussians: true,
                bloatScaleMultiple: 100,
                faintPruneScaleMultiple: 1)
        }
    }
}
