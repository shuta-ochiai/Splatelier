// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Census Transform (PocketGS Operator G 3b-1, Sec. III-A 3). Input to plane sweep / SGM. Reference:
// Fife & Archibald 2013, "Improved Census Transforms for Resource-Optimized Stereo Vision".

import Foundation
import MLX
import MLXFast

/// Computes a 5×5 Center-Mean Census (all 25 pixels compared with their mean: robust to center-pixel noise,
/// and better than the classic center comparison in low-texture and dark regions) in a single Slang kernel
/// dispatch.
public enum CensusTransform {

    private static let kernel = SlangCompiledKernel.required("improved_census_transform")

    /// BT.601 luma. `[H, W, 3]` → `[H, W]` float32.
    public static func rgbToLuma(_ rgb: MLXArray) -> MLXArray {
        precondition(rgb.shape.count == 3 && rgb.shape[2] == 3,
                     "rgb must be [H, W, 3]")
        let r = rgb[0..., 0..., 0]
        let g = rgb[0..., 0..., 1]
        let b = rgb[0..., 0..., 2]
        return 0.299 * r + 0.587 * g + 0.114 * b
    }

    /// 5×5 Census. `luma` `[H, W]` float32 → `[H, W]` int32 signature.
    /// See `slang/census_transform.slang` for the bit layout.
    public static func compute(luma: MLXArray) -> MLXArray {
        precondition(luma.shape.count == 2, "luma must be [H, W]")
        let h = luma.shape[0]
        let w = luma.shape[1]
        let dims = MLXArray([Int32(w), Int32(h)], [2])
        let lumaFlat = luma.reshaped([h * w])
        let outputs = kernel(
            [lumaFlat, dims],
            grid: (w, h, 1),
            threadGroup: (16, 16, 1),
            outputShapes: [[h * w]],
            outputDTypes: [.int32]
        )
        return outputs[0].reshaped([h, w])
    }
}
