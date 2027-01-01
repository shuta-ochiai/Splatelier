// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import MLX

extension TrainingDriver {

    /// Renders every view and writes the best match as the thumbnail and the viewer's initial pose (`<thumbnail
    /// base>.preview.json`). Nothing without views. `finished`: the model the picture shows, if it is not the one that is
    /// compared with the photos.
    static func writeThumbnail(model exportModel: GaussianModel, finished: GaussianModel? = nil, renderer: GaussianRenderer, views: [TrainView],
                               to thumbnailPNG: URL, log: (String) -> Void) {
        guard !views.isEmpty else { return }
        // Render every view and use the one the render matches best (highest PSNR against its
        // photo) as the thumbnail and the viewer's initial pose.
        var bestColor: MLXArray?
        var bestView: TrainView?
        var bestPSNR = -Float.infinity
        var bestCoverage: Float = 0
        for view in views {
            // A pool per view, as the training steps drain one per step: nothing autoreleased
            // while rendering a view outlives it.
            autoreleasepool {
                let out = renderer.forward(model: exportModel, camera: view.camera, shDegree: 3)
                let diff = out.renderColor - view.imageFloat
                let mse = (diff * diff).mean()
                let cov = out.renderAlpha.mean()
                eval(mse, cov)
                let mseHost = mse.item(Float.self)
                guard mseHost.isFinite else { return }
                let psnr: Float = mseHost > 1e-12 ? -10 * Foundation.log10(mseHost) : 200
                if psnr > bestPSNR {
                    eval(out.renderColor)
                    bestPSNR = psnr
                    bestCoverage = cov.item(Float.self)
                    bestColor = out.renderColor
                    bestView = view
                }
            }
        }
        if let finished, let bestView {
            bestColor = renderer.forward(model: finished, camera: bestView.camera, shDegree: 3).renderColor
        }
        if let bestColor {
            do {
                try ImagePNG.write(bestColor, to: thumbnailPNG, maxDim: 512)
                if let bestView {
                    try writePreviewCameraMetadata(
                        view: bestView,
                        psnr: bestPSNR,
                        coverage: bestCoverage,
                        to: thumbnailPNG.deletingPathExtension()
                            .appendingPathExtension("preview.json")
                    )
                }
                log(String(format: "wrote thumbnail (%@, PSNR %.2f dB) to %@",
                           bestView?.name ?? "-", bestPSNR, thumbnailPNG.path))
            } catch {
                log("thumbnail render failed: \(error)")
            }
        }
    }

    private struct PreviewCameraMetadata: Codable {
        let version: Int
        let sourceViewName: String
        let psnr: Float
        let coverage: Float
        let width: Int
        let height: Int
        let viewmat: [Float]
        let intrinsics: [Float]
    }

    private static func writePreviewCameraMetadata(
        view: TrainView,
        psnr: Float,
        coverage: Float,
        to url: URL
    ) throws {
        eval(view.camera.viewmat, view.camera.intrinsics)
        let metadata = PreviewCameraMetadata(
            version: 1,
            sourceViewName: view.name,
            psnr: psnr,
            coverage: coverage,
            width: view.camera.width,
            height: view.camera.height,
            viewmat: view.camera.viewmat.asArray(Float.self),
            intrinsics: view.camera.intrinsics.asArray(Float.self)
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(metadata).write(to: url, options: .atomic)
    }
}
