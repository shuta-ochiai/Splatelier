// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// train-capture's PREVIEW_DIR: the pictures of the model the app shows while it trains, as PNG files.

import Foundation
import MLX
import Trainer

/// A handler for `CaptureTraining.train`'s `onPreview` that writes each picture to `folder` as
/// `preview_<n>_<ms since the first>.png`, in sensor orientation as the frame comes (the app turns it upright). It
/// encodes on a queue of its own, so training waits for it no longer than for the app's handler.
func trainingPreviewWriter(folder: URL) -> (TrainingPreviewFrame) -> Void {
    try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    let queue = DispatchQueue(label: "splatelier.preview-files")
    var count = 0
    var first: Date?
    return { frame in
        let now = Date()
        let elapsed = now.timeIntervalSince(first ?? now)
        first = first ?? now
        let url = folder.appendingPathComponent(String(format: "preview_%02d_%06d.png", count, Int(elapsed * 1000)))
        count += 1
        queue.async {
            var rgb = [Float]()
            rgb.reserveCapacity(frame.width * frame.height * 3)
            for p in 0..<(frame.width * frame.height) {
                for c in 0..<3 { rgb.append(Float(frame.rgba[p * 4 + c]) / 255) }
            }
            do {
                try ImagePNG.write(MLXArray(rgb, [frame.height, frame.width, 3]), to: url)
            } catch {
                FileHandle.standardError.write(Data("PREVIEW_DIR: \(url.lastPathComponent): \(error)\n".utf8))
            }
        }
    }
}
