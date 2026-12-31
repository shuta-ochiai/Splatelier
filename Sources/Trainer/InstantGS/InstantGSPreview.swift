// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The live picture of the model during an InstantGS training of the app path (`TrainingDriver.trainInstantGS`; not
// upstream): a `TrainingPreviewFrame` with the first step, then one every `TrainingPreviewFrame.interval` seconds,
// drawn with InstantGS's own rasterizer from the parameters the last step left.

import Foundation
import Metal

/// Draws the training previews. One per training; call `afterStep` between two training steps.
///
/// Training is not changed by it: the draw only reads the parameters, has its own pair capacities, overflow flag and
/// readback slots (`InstantGSRasterizer.init(sharingStateOf:)`), and starts once the last step's command buffer has
/// completed and ends before the next one is encoded. The draw's work buffers are the training draws', which every step
/// writes anew, so a preview needs no memory of its own. A step whose pairs overflowed has skipped its update until it
/// is replayed, so what is drawn then is the model before that step.
public final class InstantGSPreview {
    /// A training view a preview can be drawn from.
    public struct View {
        /// The camera in the scene's axes at the training image's size.
        public var camera: InstantGSCamera
        /// Row-major world→camera in the capture's world, passed on so the app can turn the picture upright.
        public var viewmat: [Float]

        public init(camera: InstantGSCamera, viewmat: [Float]) {
            self.camera = camera
            self.viewmat = viewmat
        }
    }

    let views: [View]
    let interval: TimeInterval
    let maxWidth: Int
    let onFrame: (TrainingPreviewFrame) -> Void

    private var raster: InstantGSRasterizer?
    private var lastAt = Date.distantPast
    private var failure: String?
    private var aborts = 0
    /// Pictures sent, and what they added to the training's wall time (seconds, the callback included).
    public private(set) var sent = 0
    public private(set) var seconds = 0.0

    /// `views` in the training frames' order.
    public init(views: [View], interval: TimeInterval = TrainingPreviewFrame.interval, maxWidth: Int = 720,
                onFrame: @escaping (TrainingPreviewFrame) -> Void) {
        self.views = views
        self.interval = interval
        self.maxWidth = maxWidth
        self.onFrame = onFrame
    }

    /// Sends a picture when one is due. A draw that fails ends the previews, not the training.
    func afterStep(_ trainer: InstantGSTrainer, log: (String) -> Void) {
        guard !views.isEmpty, failure == nil, Date().timeIntervalSince(lastAt) >= interval else { return }
        // The steps already on their way have to run anyway: not part of the preview's time.
        trainer.stepper.lastCommandBuffer?.waitUntilCompleted()
        // A step that failed is the training's to deal with: nothing to show until it has.
        let errors = trainer.dev.commandErrors
        guard !errors.hasFailure else { return }
        let start = Date()
        lastAt = start
        do {
            let view = views[TrainingPreviewFrame.viewIndex(forPreview: sent, viewCount: views.count)]
            if let frame = try autoreleasepool(invoking: { try render(trainer, view: view) }) {
                onFrame(frame)
                sent += 1
            }
        } catch {
            // A draw only reads what the training keeps, and nothing of the training is on the queue: its failure is no
            // reason to go back. The pair capacities may have learnt from it.
            errors.settle()
            errors.clear()
            raster = nil
            aborts += 1
            if InstantGSGPUAbort(error) == nil || aborts > 3 { failure = "\(error)" }
            log("[InstantGS] \(failure == nil ? "a training preview is left out" : "no more training previews"), a draw failed: \(error)")
        }
        seconds += Date().timeIntervalSince(start)
    }

    /// `view` at 1/n of its size, at most `maxWidth` wide (`TrainingPreviewFrame.render`'s rule), as the training draws
    /// see the model. nil when its pairs overflowed the capacity twice (the next preview draws again).
    func render(_ trainer: InstantGSTrainer, view: View) throws -> TrainingPreviewFrame? {
        let factor = Swift.max(1, (view.camera.width + maxWidth - 1) / maxWidth)
        let w = view.camera.width / factor, h = view.camera.height / factor
        guard w > 0, h > 0, trainer.storage.count > 0 else { return nil }
        let camera = view.camera.resized(width: w, height: h)
        let raster = self.raster ?? InstantGSRasterizer(sharingStateOf: trainer.stepper.raster)
        self.raster = raster
        InstantGSProfiler.shared?.phase = "preview"
        trainer.storage.flush()
        var scene = trainer.storage.sceneBuffers
        scene.degree = trainer.activeSHDegree
        // A training draw's settings, so its compiled pipelines serve the preview too (the byte render's would first
        // have to be compiled on the device).
        var draw = InstantGSRasterizer.DrawSettings(depthScale: trainer.scene.radius)
        draw.compactBoxMult = Float(trainer.options.compactBoxMult)
        draw.background = trainer.background
        draw.nearPlane = trainer.nearPlane
        // The shared emit counter is no longer the one a training draw's publish left zeroed.
        defer { trainer.stepper.raster.replay.forgetZeroedCounters() }
        for _ in 0..<2 {
            try raster.forward(scene: scene, cameras: [camera], settings: draw)
            let slot = raster.state.pairSlot
            if slot < 0 || !raster.replay.single.consumeRender(slot) {
                return TrainingPreviewFrame(width: w, height: h, rgba: raster.trainingColorRGBA(),
                                            viewmat: view.viewmat)
            }
        }
        return nil
    }

    /// The end-of-training log line.
    func summary(trainSeconds: Double) -> String {
        String(format: "[InstantGS] training previews: %d, %.1f ms each (%.2f%% of the training time)", sent,
               1000 * seconds / Double(Swift.max(1, sent)), 100 * seconds / Swift.max(trainSeconds, 1e-9))
    }
}

extension InstantGSRasterizer {
    /// The colour of the last single-view training draw as RGBA8 (alpha 255), clamped to [0, 1] and scaled as
    /// `TrainingPreviewFrame.render` does.
    func trainingColorRGBA() -> [UInt8] {
        let w = state.W, h = state.H, plane = w * 2 * ((h + 1) / 2)
        let color = state.buffer("color_px2", bytes: 3 * plane * 2).pointer(Float16.self)
        return [UInt8](unsafeUninitializedCapacity: w * h * 4) { out, count in
            for y in 0..<h {
                // px2 layout: two rows interleaved, pixel (x, y) at 2 (W ⌊y / 2⌋ + x) + (y mod 2).
                let row = 2 * w * (y >> 1) + (y & 1)
                for x in 0..<w {
                    let o = 4 * (y * w + x)
                    for c in 0..<3 {
                        let v = Float(color[c * plane + row + 2 * x])
                        // Written so that a NaN gives 0.
                        out[o + c] = v > 0 ? UInt8(Swift.min(v, 1) * 255) : 0
                    }
                    out[o + 3] = 255
                }
            }
            count = w * h * 4
        }
    }
}
