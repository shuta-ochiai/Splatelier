// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import MLX

/// A training view (camera and downscaled target image).
public struct TrainView {
    public let camera: Camera
    /// Kept resident as [H, W, 3] uint8 (0..255) (lossless since it comes from 8-bit; 1/4 of
    /// float32). Use `imageFloat` where float is needed.
    public let image: MLXArray
    /// Float [0,1] version. Converted on each use; do not cache it (converting every view to float
    /// brings resident memory back to 4x).
    public var imageFloat: MLXArray {
        image.dtype == .uint8 ? image.asType(.float32) / 255.0 : image
    }
    public let name: String

    public init(camera: Camera, image: MLXArray, name: String) {
        self.camera = camera
        self.image = image
        self.name = name
    }
}

/// Helper that builds training views from a COLMAP scene (image loading and intrinsics scaling live
/// here to keep the loader pure).
public enum ColmapTraining {

    /// Loads each camera's image with the long side at most `maxDimension` and scales intrinsics to
    /// match the resolution. Views whose image is missing or unreadable are skipped.
    public static func makeViews(
        scene: ColmapScene,
        imagesDirectory: URL,
        maxDimension: Int,
        tileSize: Int = 16,
        background: MLXArray
    ) -> [TrainView] {
        var views: [TrainView] = []
        for cam in scene.cameras {
            let url = imagesDirectory.appendingPathComponent(cam.imageName)
            guard FileManager.default.fileExists(atPath: url.path) else { continue }
            guard let image = try? ImageLoader.loadRGB(url: url, maxDimension: maxDimension) else {
                continue
            }
            let h = image.shape[0]
            let w = image.shape[1]
            // Rounding can shift the x/y ratio, so scale per axis.
            let sx = Float(w) / Float(cam.width)
            let sy = Float(h) / Float(cam.height)
            let intrinsics = MLXArray(
                [cam.fx * sx, cam.fy * sy, cam.cx * sx, cam.cy * sy], [4]
            )
            let camera = Camera(
                viewmat: MLXArray(cam.viewmat, [16]),
                intrinsics: intrinsics,
                width: w, height: h, tileSize: tileSize,
                background: background
            )
            // TrainView.image is contractually uint8 (loadRGB returns float [0,1]).
            let imageU8 = (MLX.clip(image, min: 0.0, max: 1.0) * 255.0 + 0.5).asType(.uint8)
            eval(camera.viewmat, camera.intrinsics, imageU8)
            views.append(TrainView(camera: camera, image: imageU8, name: cam.imageName))
        }
        return views
    }
}
