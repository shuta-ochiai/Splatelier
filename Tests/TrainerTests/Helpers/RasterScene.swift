// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import MLX
import MLXRandom
import Testing
@testable import Trainer

/// Splats already on the screen and binned into tiles: the input of the rasterizer kernels.
struct RasterScene {
    let width, height, tileSize: Int
    let means2d, conics, colors, opacities, background: MLXArray
    let bin: TileBinningResult
    var count: Int { opacities.shape[0] }
    var pixels: Int { width * height }

    init(width: Int = 16, height: Int = 16, tileSize: Int = 16,
         means2d: [Float], conics: [Float], colors: [Float], opacities: [Float],
         radii: [Int32], depths: [Float], background: [Float] = [0, 0, 0]) {
        let n = opacities.count
        (self.width, self.height, self.tileSize) = (width, height, tileSize)
        self.means2d = MLXArray(means2d, [n, 2])
        self.conics = MLXArray(conics, [n, 3])
        self.colors = MLXArray(colors, [n, 3])
        self.opacities = MLXArray(opacities, [n])
        self.background = MLXArray(background, [3])
        bin = TileBinning.bin(
            means2d: self.means2d, radii: MLXArray(radii, [n, 2]), depths: MLXArray(depths, [n]),
            imageWidth: width, imageHeight: height, tileSize: tileSize)
    }

    /// Two splats overlapping at different depths in one tile, so front-to-back compositing and the
    /// (1 - alpha) chain matter.
    static func twoOverlapping() -> RasterScene {
        RasterScene(
            means2d: [7, 8, 9, 8], conics: [0.04, 0, 0.04, 0.03, 0.005, 0.03],
            colors: [1, 0.2, 0.1, 0.1, 0.8, 0.6], opacities: [0.7, 0.6],
            radii: [8, 8, 8, 8], depths: [1.5, 3])
    }

    /// The rasterizers' dims buffer; `extra` is the replay's cache depth.
    func dims(_ extra: Int...) -> MLXArray {
        MLXArray(([width, height, tileSize, (width + tileSize - 1) / tileSize] + extra).map { Int32($0) })
    }

    /// Runs a kernel with one thread per pixel and one threadgroup per tile.
    func run(_ name: String, _ inputs: [MLXArray], shapes: [[Int]], dtypes: [DType],
             initValue: Float? = nil) throws -> [MLXArray] {
        let outputs = try SlangCompiledKernel.load(name: name)(
            inputs, grid: (width, height, 1), threadGroup: (tileSize, tileSize, 1),
            outputShapes: shapes, outputDTypes: dtypes, initValue: initValue)
        eval(outputs)
        return outputs
    }

    func forward() throws -> (color: MLXArray, alpha: MLXArray, lastIds: MLXArray) {
        let out = try run(
            "rasterize_fwd",
            [means2d, conics, colors, opacities, bin.flattenIds, bin.tileOffsets, dims(), background],
            shapes: [[pixels * 3], [pixels], [pixels]], dtypes: [.float32, .float32, .int32])
        return (out[0], out[1], out[2])
    }

    /// The gradients of means2d, conics, colors and opacities. `extra` are the inputs that follow the
    /// splats in the kernel's argument list.
    func gradients(_ name: String, _ extra: [MLXArray]) throws -> [MLXArray] {
        try run(name, [means2d, conics, colors, opacities] + extra,
                shapes: [[count * 2], [count * 3], [count * 3], [count]],
                dtypes: [.float32, .float32, .float32, .float32], initValue: 0)
    }

    func backward(_ cotangents: (color: MLXArray, alpha: MLXArray), kernel name: String = "rasterize_bwd") throws
        -> [MLXArray] {
        let fwd = try forward()
        return try gradients(name, [bin.flattenIds, bin.tileOffsets, dims(), background,
                                    fwd.alpha, fwd.lastIds, cotangents.color, cotangents.alpha])
    }

    func randomCotangents(seed: UInt64) -> (color: MLXArray, alpha: MLXArray) {
        seeded(seed) { (MLXRandom.normal([pixels * 3]) * 0.05, MLXRandom.normal([pixels]) * 0.05) }
    }

    /// The CPU reference's render, with some of the splats' values replaced.
    func reference(means2d: MLXArray? = nil, conics: MLXArray? = nil, colors: MLXArray? = nil,
                   opacities: MLXArray? = nil) -> CPURasterizeResult {
        func host(_ x: MLXArray) -> [Float] { x.asArray(Float.self) }
        return referenceRasterize(
            means2d: host(means2d ?? self.means2d), conics: host(conics ?? self.conics),
            colors: host(colors ?? self.colors), opacities: host(opacities ?? self.opacities),
            flattenIds: bin.flattenIds.asArray(Int32.self), tileOffsets: bin.tileOffsets.asArray(Int32.self),
            imageWidth: width, imageHeight: height, tileSize: tileSize, background: host(background))
    }

    /// Compares `gradients` with the central differences of Σ cotangent · render of the reference.
    func expectGradients(_ gradients: [MLXArray], _ cotangents: (color: MLXArray, alpha: MLXArray)) {
        let cotColor = cotangents.color.asArray(Float.self), cotAlpha = cotangents.alpha.asArray(Float.self)
        func loss(_ render: CPURasterizeResult) -> Float {
            zip(cotColor + cotAlpha, render.renderColor + render.renderAlpha).reduce(0) { $0 + $1.0 * $1.1 }
        }
        expectGradient("means2d", gradients[0], at: means2d) { loss(reference(means2d: $0)) }
        // Nonlinear through exp(-sigma).
        expectGradient("conics", gradients[1], at: conics, eps: 1e-4, tol: 1e-3) { loss(reference(conics: $0)) }
        expectGradient("colors", gradients[2], at: colors, tol: 1e-3) { loss(reference(colors: $0)) }
        expectGradient("opacities", gradients[3], at: opacities, tol: 3e-3) { loss(reference(opacities: $0)) }
    }
}
