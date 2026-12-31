// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Splatelier contributors

import Foundation
import MLX

// Coarse-to-fine resolution conversion (internal, since tests use it).
extension TrainingDriver {

    /// Shrinks the camera by 1/factor (viewmat unchanged, intrinsics and resolution × 1/factor).
    /// Projection is linear in resolution, so gradient directions are preserved.
    static func coarseCamera(_ cam: Camera, factor f: Int) -> Camera {
        Camera(
            viewmat: cam.viewmat, intrinsics: cam.intrinsics * (1.0 / Float(f)),
            width: cam.width / f, height: cam.height / f,
            tileSize: cam.tileSize, background: cam.background
        )
    }

    /// Downscales target [H, W, 3] by a factor×factor box average (edges that don't divide evenly
    /// are cropped). Takes uint8 directly (never builds a full-res float32); the result is float
    /// ([0,1] for uint8). The box average is the area resampling 1/factor.
    static func coarseDownsample(_ img: MLXArray, factor f: Int) -> MLXArray {
        AreaResampling.resample(img, num: 1, den: f)
    }

    /// Rational-ratio version of coarseCamera (intrinsics and resolution × num/den). Resolution
    /// must follow the same crop rule as `AreaResampling.resample` (width/den*num) so they match.
    public static func coarseCameraScaled(_ cam: Camera, num: Int, den: Int) -> Camera {
        Camera(
            viewmat: cam.viewmat, intrinsics: cam.intrinsics * (Float(num) / Float(den)),
            width: cam.width / den * num, height: cam.height / den * num,
            tileSize: cam.tileSize, background: cam.background
        )
    }
}
