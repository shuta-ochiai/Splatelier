// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import MLX
import MLXFast

/// Gaussian Splatting renderer: projection → tile binning → rasterize. `backwardFeatures` gives the gradients of the
/// raw (pre-activation) geometry parameters through the alpha weights, for the geometric regularization.
public final class GaussianRenderer {

    public struct ForwardCache {
        public let means2d: MLXArray         // [N, 2]
        public let conics: MLXArray          // [N, 3]
        public let depths: MLXArray          // [N]
        public let radii: MLXArray           // [N, 2] int32 (radius_x, radius_y)
        public let scales: MLXArray          // [N, 3] exp(logScales)
        public let opacities: MLXArray       // [N] sigmoid(logitOpacities)
        public let bin: TileBinningResult
        public let renderAlpha: MLXArray     // [H, W]
        public let lastIds: MLXArray         // [H, W] int32
    }

    private let projectFwd: MLXFast.MLXFastKernel
    private let projectBwd: MLXFast.MLXFastKernel
    private let rasterizeFwd: MLXFast.MLXFastKernel
    /// SIMD-group cooperative version (`rasterize_bwd_coop`). Same gradients as `rasterize_bwd`,
    /// with atomics reduced to per-warp.
    private let rasterizeBwd: MLXFast.MLXFastKernel
    private let shEvalFwd: MLXFast.MLXFastKernel

    /// In tile binning, drop tiles inside the AABB that the ellipse does not cover (TileBinning's
    /// scanline culling). Reduces intersections (sort / rasterize work) without changing the
    /// render. false uses every tile in the AABB (the tests compare the two).
    public var scanlineTileCulling: Bool = true

    /// Highest SH degree that `restBands` higher-order coefficients per channel can hold
    /// (3 → 1, 8 → 2, 15 → 3).
    static func shDegree(restBands: Int) -> Int {
        restBands >= 15 ? 3 : restBands >= 8 ? 2 : restBands >= 3 ? 1 : 0
    }

    public init() throws {
        self.projectFwd = try SlangCompiledKernel.load(name: "project_to_screen_fwd")
        self.projectBwd = try SlangCompiledKernel.load(name: "project_to_screen_bwd")
        self.rasterizeFwd = try SlangCompiledKernel.load(name: "rasterize_fwd")
        self.rasterizeBwd = try SlangCompiledKernel.load(name: "rasterize_bwd_coop")
        self.shEvalFwd = try SlangCompiledKernel.load(name: "sh_eval_deg3_fwd")
    }

    /// Renders `model` from `camera` and returns color, alpha, and the cache that the surface depth and
    /// `backwardFeatures` read.
    public func forward(
        model: GaussianModel, camera: Camera, shDegree: Int = 3
    ) -> (renderColor: MLXArray, renderAlpha: MLXArray, cache: ForwardCache) {
        let n = model.count
        let scales = model.scales()
        let opacities = model.opacities()

        let imageDims = MLXArray([Float(camera.width), Float(camera.height)], [2])
        let nBufProj = MLXArray([Int32(n)], [1])
        let projOut = projectFwd(
            [model.means, model.quats, scales, camera.viewmat, camera.intrinsics,
             imageDims, opacities, nBufProj],
            grid: (((n + 63) / 64) * 64, 1, 1),
            threadGroup: (64, 1, 1),
            outputShapes: [[n * 2], [n * 3], [n], [n * 2]],
            outputDTypes: [.float32, .float32, .float32, .int32]
        )
        let means2d = projOut[0].reshaped([n, 2])
        let conics  = projOut[1].reshaped([n, 3])
        let depths  = projOut[2]
        let radii   = projOut[3].reshaped([n, 2])

        let bin = TileBinning.bin(
            means2d: means2d, radii: radii, depths: depths,
            conics: scanlineTileCulling ? conics : nil,
            opacities: scanlineTileCulling ? opacities : nil,
            imageWidth: camera.width, imageHeight: camera.height,
            tileSize: camera.tileSize
        )

        // SH color = clamp(SH_eval(coeffs, dir) + 0.5, 0), dir = normalize(means - campos), campos
        // = -Rᵀt. The kernel takes the unit direction (as gsplat does).
        let vm = camera.viewmat.reshaped([4, 4])
        let camR = vm[0..<3, 0..<3]
        let camT = vm[0..<3, 3..<4]
        // A matrix-vector product stays full float32 (MLX uses TF32 only for wider matmuls).
        let campos = (-camR.transposed().matmul(camT)).reshaped([3])
        let shDirsUnnorm = model.means - campos                                   // [N, 3]
        let shDirsLen = MLX.sqrt(MLX.maximum(
            (shDirsUnnorm * shDirsUnnorm).sum(axis: 1, keepDims: true),
            MLXArray(1e-12 as Float)
        ))                                                                        // [N, 1]
        let shDirs = shDirsUnnorm / shDirsLen                                     // [N, 3] unit vectors
        // Pass sh0 and shN as separate buffers (the reshape does not copy). The kernel skips
        // higher-order loads based on degree.
        let sh0 = model.sh0                                                       // [N, 3]
        let restBands = model.shN.shape[1]
        let shNFlat = model.shN.reshaped([n, restBands * 3])                      // [N, R*3]
        let activeDegree = Swift.min(shDegree, Self.shDegree(restBands: restBands))
        let degBuf = MLXArray([Int32(activeDegree), Int32(restBands)], [2])
        let nBuf = MLXArray([Int32(n)], [1])
        // Pass radii so SH evaluation is skipped for culled Gaussians (same visibility test as
        // tile_binning). Colors are stored as fp16 to halve bandwidth. The rasterizer reads them
        // promoted to fp32; accumulation is fp32.
        let shOut = shEvalFwd(
            [shDirs, sh0, shNFlat, degBuf, nBuf, radii],
            grid: (((n + 63) / 64) * 64, 1, 1),
            threadGroup: (64, 1, 1),
            outputShapes: [[n * 3]],
            outputDTypes: [.float16]
        )
        let rgb = shOut[0].reshaped([n, 3])   // fp16

        let totalPixels = camera.width * camera.height

        func cache(alpha: MLXArray, lastIds: MLXArray) -> ForwardCache {
            ForwardCache(means2d: means2d, conics: conics, depths: depths, radii: radii, scales: scales,
                         opacities: opacities, bin: bin, renderAlpha: alpha, lastIds: lastIds)
        }

        // If every Gaussian is culled, flattenIds is empty. Binding a zero-size buffer SIGABRTs,
        // so short-circuit and return the background color with alpha=0.
        if bin.flattenIds.shape[0] == 0 {
            let renderColor = MLX.broadcast(
                camera.background.reshaped([1, 1, 3]),
                to: [camera.height, camera.width, 3]
            )
            let renderAlpha = MLXArray.zeros([camera.height, camera.width])
            let lastIds = MLXArray.zeros([totalPixels], dtype: .int32)
            eval(renderColor, renderAlpha, lastIds)
            return (renderColor, renderAlpha, cache(alpha: renderAlpha, lastIds: lastIds))
        }

        let dims4 = MLXArray(
            [Int32(camera.width), Int32(camera.height),
             Int32(camera.tileSize), Int32(bin.numTilesX)],
            [4]
        )
        let rasterOut = rasterizeFwd(
            [
                means2d, conics, rgb, opacities,
                bin.flattenIds, bin.tileOffsets,
                dims4, camera.background,
            ],
            grid: (camera.width, camera.height, 1),
            threadGroup: (camera.tileSize, camera.tileSize, 1),
            outputShapes: [[totalPixels * 3], [totalPixels], [totalPixels]],
            outputDTypes: [.float32, .float32, .int32]
        )
        let renderColor = rasterOut[0].reshaped([camera.height, camera.width, 3])
        let renderAlpha = rasterOut[1].reshaped([camera.height, camera.width])
        return (renderColor, renderAlpha, cache(alpha: renderAlpha, lastIds: rasterOut[2]))
    }

    /// Gradients of the raw means / quats / log-scales / logit-opacities from the screen-space
    /// cotangents of a rasterize backward (activation derivatives included). Project bwd takes only
    /// the means2d / conics cotangents (depth / cov2d are 0 inside the kernel).
    private func projectionBackward(
        model: GaussianModel, camera: Camera, cache: ForwardCache,
        vMeans2d: MLXArray, vConics: MLXArray, vOpacities: MLXArray
    ) -> (dMeans: MLXArray, dQuats: MLXArray, dLogScales: MLXArray, dLogitOpacities: MLXArray) {
        let n = model.count
        let imageDims = MLXArray([Float(camera.width), Float(camera.height)], [2])
        let nBufProj = MLXArray([Int32(n)], [1])
        let projBwd = projectBwd(
            [
                model.means, model.quats, cache.scales,
                camera.viewmat, camera.intrinsics, imageDims, nBufProj,
                vMeans2d, vConics,
            ],
            grid: (((n + 63) / 64) * 64, 1, 1),
            threadGroup: (64, 1, 1),
            outputShapes: [[n * 3], [n * 4], [n * 3]],
            outputDTypes: [.float32, .float32, .float32]
        )
        // Activation derivatives: exp → scale, sigmoid → opacity * (1 - opacity).
        return (projBwd[0].reshaped([n, 3]), projBwd[1].reshaped([n, 4]),
                projBwd[2].reshaped([n, 3]) * cache.scales,
                vOpacities * (cache.opacities * (1.0 - cache.opacities)))
    }

    /// Backward of `geometryForward`'s composite (`rendered`) of `features`: the parameter gradients through the
    /// alpha weights and dL/d(features) [N, 3]. `vRenderAlpha` adds a cotangent of the forward's alpha.
    public func backwardFeatures(
        model: GaussianModel, camera: Camera, cache: ForwardCache, features: MLXArray, rendered: MLXArray,
        vRendered: MLXArray, vRenderAlpha: MLXArray
    ) -> (dMeans: MLXArray, dQuats: MLXArray, dLogScales: MLXArray, dLogitOpacities: MLXArray, vFeatures: MLXArray) {
        let n = model.count
        let totalPixels = camera.width * camera.height
        guard cache.bin.flattenIds.shape[0] > 0 else {
            return (MLXArray.zeros([n, 3]), MLXArray.zeros([n, 4]), MLXArray.zeros([n, 3]), MLXArray.zeros([n]),
                    MLXArray.zeros([n, 3]))
        }
        let dims4 = MLXArray(
            [Int32(camera.width), Int32(camera.height), Int32(camera.tileSize), Int32(cache.bin.numTilesX)], [4])
        let out = rasterizeBwd(
            [cache.means2d, cache.conics, features.asType(.float16), cache.opacities,
             cache.bin.flattenIds, cache.bin.tileOffsets, dims4, MLXArray.zeros([3]),
             cache.renderAlpha.reshaped([totalPixels]), cache.lastIds,
             vRendered.reshaped([totalPixels * 3]), vRenderAlpha.reshaped([totalPixels])],
            grid: (camera.width, camera.height, 1),
            threadGroup: (camera.tileSize, camera.tileSize, 1),
            outputShapes: [[n * 2], [n * 3], [n * 3], [n]],
            outputDTypes: [.float32, .float32, .float32, .float32],
            initValue: 0.0
        )
        let g = projectionBackward(
            model: model, camera: camera, cache: cache,
            vMeans2d: out[0].reshaped([n, 2]), vConics: out[1].reshaped([n, 3]), vOpacities: out[3])
        return (g.dMeans, g.dQuats, g.dLogScales, g.dLogitOpacities, out[2].reshaped([n, 3]))
    }
}

extension GaussianRenderer {
    /// A forward without colours for a loss on the Gaussians' geometry (the InstantGS app variant's geometric
    /// regularization, which has no colour forward of this renderer to reuse): the projection and tile binning of
    /// `forward`, then the rasterizer compositing `features(scales)` (a per-Gaussian 3-vector from the activated
    /// scales) over a zero background. Returns the composite [H, W, 3], the features, and the cache `forward` would
    /// give, as `GeometryRegularization.gradients` reads it. nil if no Gaussian is in view.
    /// `binning` (a check of the variant's native kernels): tile lists to use instead of binning here.
    func geometryForward(model: GaussianModel, camera: Camera, features: (MLXArray) -> MLXArray,
                         binning: TileBinningResult? = nil)
        -> (rendered: MLXArray, features: MLXArray, cache: ForwardCache)? {
        let n = model.count
        let scales = model.scales()
        let opacities = model.opacities()
        let projOut = projectFwd(
            [model.means, model.quats, scales, camera.viewmat, camera.intrinsics,
             MLXArray([Float(camera.width), Float(camera.height)], [2]), opacities, MLXArray([Int32(n)], [1])],
            grid: (((n + 63) / 64) * 64, 1, 1),
            threadGroup: (64, 1, 1),
            outputShapes: [[n * 2], [n * 3], [n], [n * 2]],
            outputDTypes: [.float32, .float32, .float32, .int32]
        )
        let means2d = projOut[0].reshaped([n, 2])
        let conics = projOut[1].reshaped([n, 3])
        let depths = projOut[2]
        let radii = projOut[3].reshaped([n, 2])
        let bin = binning ?? TileBinning.bin(
            means2d: means2d, radii: radii, depths: depths,
            conics: scanlineTileCulling ? conics : nil,
            opacities: scanlineTileCulling ? opacities : nil,
            imageWidth: camera.width, imageHeight: camera.height,
            tileSize: camera.tileSize
        )
        guard bin.flattenIds.shape[0] > 0 else { return nil }
        let values = features(scales)
        let totalPixels = camera.width * camera.height
        let out = rasterizeFwd(
            [means2d, conics, values.asType(.float16), opacities, bin.flattenIds, bin.tileOffsets,
             MLXArray([Int32(camera.width), Int32(camera.height), Int32(camera.tileSize), Int32(bin.numTilesX)], [4]),
             MLXArray.zeros([3])],
            grid: (camera.width, camera.height, 1),
            threadGroup: (camera.tileSize, camera.tileSize, 1),
            outputShapes: [[totalPixels * 3], [totalPixels], [totalPixels]],
            outputDTypes: [.float32, .float32, .int32]
        )
        let cache = ForwardCache(
            means2d: means2d, conics: conics, depths: depths, radii: radii, scales: scales, opacities: opacities,
            bin: bin, renderAlpha: out[1].reshaped([camera.height, camera.width]), lastIds: out[2]
        )
        return (out[0].reshaped([camera.height, camera.width, 3]), values, cache)
    }
}
