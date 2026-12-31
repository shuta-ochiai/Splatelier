// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import MLX
import MLXFast

/// SSIM map on the GPU by the tiled, separable Slang kernel `ssim_fwd` (after rahul-goel/fused-ssim, MIT); the fast
/// version of the pure-MLX ``SSIM`` for the evaluation.
public final class FusedSSIM {

    private let kernel: MLXFast.MLXFastKernel
    private let gauss: MLXArray
    private let windowSize: Int

    /// `windowSize`: up to 11 (the kernel's tiles have a fixed halo of 5 px).
    public init(windowSize: Int = 11, sigma: Float = 1.5) throws {
        precondition(windowSize <= 11, "the window must be at most 11 px")
        self.kernel = try SlangCompiledKernel.load(name: "ssim_fwd")
        self.windowSize = windowSize
        self.gauss = MLXArray(SSIM.gaussian1D(size: windowSize, sigma: sigma), [windowSize])
    }

    /// The per-pixel SSIM map `[H, W, C]` of two images. It is fp16, so upcast to float32 before taking the mean
    /// (otherwise the sum overflows to inf).
    public func map(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
        let h = a.shape[0], w = a.shape[1], c = a.shape[2]
        let total = h * w * c
        let dims = MLXArray([Int32(h), Int32(w), Int32(c), Int32(windowSize / 2)], [4])
        // The grid is padded to a multiple of 16, so edge threadgroups also get the full 256 threads and the
        // cooperative load misses nothing.
        return kernel(
            [a.reshaped([total]), b.reshaped([total]), gauss, dims],
            grid: (((w + 15) / 16) * 16, ((h + 15) / 16) * 16, 1),
            threadGroup: (16, 16, 1),
            outputShapes: [[total]],
            outputDTypes: [.float16]
        )[0].reshaped([h, w, c])
    }
}
