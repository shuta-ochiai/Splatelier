// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Trains an on-device capture (`CapturedScene`) from the geometry stage on, and builds TrainView[] from its frames
// (counterpart of `ColmapTraining`). CapturedFrame intrinsics are already scaled to
// PixelBufferToBytes' output resolution (by convention ARKitCaptureSession applies
// `PoseConversion.scaledIntrinsics` before storing), so no rescaling is needed.

import Foundation
import MLX
import Trainer
import simd

public enum CaptureTraining {

    /// Recommended cap on training views: 0.4 view/frame, at least 120 (300 frames → 120, 600 →
    /// 240), so a longer capture keeps the same share of views as a 300-frame capture. Views beyond
    /// the cap are thinned by viewpoint coverage (FPS).
    public static func recommendedTrainingViewCap(frameCount: Int) -> Int {
        Swift.max(120, Swift.max(0, frameCount) * 2 / 5)
    }

    /// Builds TrainView[] from `frames`. `background` is the background color [3] shared by all views.
    public static func makeViews(
        frames: [CapturedFrame], tileSize: Int = 16, background: MLXArray
    ) -> [TrainView] {
        var views: [TrainView] = []
        views.reserveCapacity(frames.count)
        for (idx, frame) in frames.enumerated() {
            // Frames marked for undistortion rebuild `image` on every read, so read it only once.
            let image = frame.image
            precondition(
                image.shape.count == 3
                    && image.shape[0] == frame.height
                    && image.shape[1] == frame.width
                    && image.shape[2] == 3,
                "frame.image shape mismatch: expected [\(frame.height), \(frame.width), 3], got \(image.shape)"
            )
            let camera = frame.camera(tileSize: tileSize, background: background)
            // Keep images resident as uint8 (callers convert to float on demand; no caching).
            eval(camera.viewmat, camera.intrinsics, image)
            views.append(TrainView(camera: camera, image: image, name: String(format: "capture_%06d.png", idx)))
        }
        return views
    }

    /// Trains an on-device capture from its geometry (`prepareGeometry`, shared with meshing) with InstantGS
    /// (CaptureTraining+InstantGS.swift). The seed fuses LiDAR and MVS dense points with Operator G; with none of
    /// them, a spherical random seed.
    public static func train(
        geometry: CaptureGeometry,
        // InstantGS's options (upstream's defaults).
        options: InstantGSOptions = InstantGSOptions(),
        // The app variant of InstantGS (not upstream; `InstantGSVariant`: Splatelier's geometric regularization on the
        // geometry stage's MVS depth, Splatelier's near plane, and a model the Gaussian-surface mesh can use), as
        // `AppPreset.instantGS` has it. nil: upstream's InstantGS.
        variant: InstantGSVariant? = nil,
        // With `variant`: the result gets the tone finish of its photos (`ToneFinish`); the scores do not see it.
        toneFinish: Bool = true,
        // With `variant`: the saved model is without its haze splats (`HazeSplats`); the scores and the mesh do not see it.
        removeHaze: Bool = true,
        tileSize: Int = AppPreset.tileSize,
        // If >0, hold out every Nth training view and log PSNR/SSIM after training. BA / seed use
        // all frames.
        evalHoldoutEvery: Int = 0,
        // Take the held-out views from all frames before thinning to trainingViewCap (every Nth
        // frame), instead of from the thinned training views. Keeps the held-out set the same
        // across different trainingViewCap values so they can be compared.
        evalHoldoutBeforeViewSelection: Bool = false,
        // Cap on training views. Beyond it, thin with viewpoint-coverage priority (FPS) (seed uses
        // all frames). 0 disables; nil is the app's `recommendedTrainingViewCap` for the capture.
        trainingViewCap: Int? = nil,
        // Cap on the initial Gaussians; nil: `AppPreset.initialGaussianCap` of the default cap.
        maxInitGaussians: Int? = nil,
        outputPLY: URL? = nil,
        thumbnailPNG: URL? = nil,
        // Write the pre-training seed point cloud + camera poses to a PLY for inspection. nil is a
        // no-op.
        seedInspectionPLY: URL? = nil,
        onThermalThrottle: ((ThermalThrottleState) -> Void)? = nil,
        onPreview: ((TrainingPreviewFrame) -> Void)? = nil,
        // Copies the splats every few steps, for a display that draws them itself (`SplatScene`).
        splats: InstantGSSplatStream? = nil,
        log: (String) -> Void = { print($0) }
    ) throws -> TrainingDriver.Result {
        let start = Date()
        let (trainingFrames, heldOutFrames) = selectTrainingFrames(
            geometry.scene.frames,
            cap: trainingViewCap ?? recommendedTrainingViewCap(frameCount: geometry.capturedFrameCount),
            sceneScale: geometry.sceneScale,
            holdoutEvery: evalHoldoutEvery, holdoutBeforeSelection: evalHoldoutBeforeViewSelection,
            log: log)
        ProcessMemoryProbe.mark("frame selection", log: log)
        return try trainInstantGS(
            geometry: geometry, trainingFrames: trainingFrames, heldOutFrames: heldOutFrames, options: options,
            variant: variant, toneFinish: toneFinish, removeHaze: removeHaze, maxInitGaussians: maxInitGaussians,
            tileSize: tileSize, outputPLY: outputPLY, thumbnailPNG: thumbnailPNG, seedInspectionPLY: seedInspectionPLY, preTrainingStart: start,
            onThermalThrottle: onThermalThrottle, onPreview: onPreview, splats: splats, log: log)
    }

    /// MVS dense seed of the app's configuration (the app always trains in this mode; the rest is
    /// `AppPreset`). Agreement checks reduce points, so all frames + 3mm voxel keep the point count
    /// up.
    public enum MVSMode {
        /// cost mode: multi-view cost (m=5) + agreement in 3+ views + depth averaged over agreeing
        /// views, 3mm voxel. Requiring 3 agreeing views instead of 2 reduces the initial points'
        /// offset from planes, far outliers and floating opaque Gaussians after training, at a
        /// small cost in held-out PSNR.
        /// References prefer covisibility ≥ 0.6: selecting by camera position alone mixes in refs
        /// that do not see the pixels, splitting walls with gaps between them.
        /// Coarse-to-fine: the whole depth range at 1/4 of the MVS input (1/8 of a 1080px frame),
        /// then ±6% of that depth with 8 hypotheses at the input's 1/2. The finer pass measures
        /// faint texture (plain walls, glossy panels) the 1/4 pass averaged away, so with the
        /// stronger MVS depth loss (`AppPreset.geometryRegularization`) flat surfaces bow less, for
        /// about 10% more MVS time than one pass at 1/4.
        public static var mvsParameters: CostVolumeMVS.Parameters {
            var p = liveParameters
            p.bandRefinement = CostVolumeMVS.BandRefinement(factor: 4, hypotheses: 8, halfWidth: 0.06)
            return p
        }

        /// One pass at `liveMVSTargetLongSide`: the capture-time MVS (`LiveMVSReconstructor`),
        /// which has to keep up with the camera.
        public static var liveParameters: CostVolumeMVS.Parameters {
            .mobile3DRecon(
                m: 5, voxelDedupSize: 0.003,
                fusionConsistency: CostVolumeMVS.FusionConsistency(vMin: 3),
                refSelection: ReferenceSelection.Parameters(minCovisibility: 0.6))
        }
    }

    /// Target long side (px) of the MVS input. With `mvsDownscale == nil`, box-downscale by the
    /// smallest integer factor making the long side ≤ this (1080px → 1/2): the fine pass of
    /// `MVSMode.mvsParameters`' coarse-to-fine search.
    public static let mvsTargetLongSide = 640
    /// Target long side (px) of the capture-time MVS (1080px → 1/4). In one pass, 1/4 beats full
    /// size and 1/2 in both plane error and multi-view agreement rate.
    public static let liveMVSTargetLongSide = 320
}
