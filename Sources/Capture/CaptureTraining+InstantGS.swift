// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// How `CaptureTraining.train` trains a capture (in the app and with `train-capture`): after the geometry stage the
// training views become an InstantGS scene in memory, the same scene `export-colmap` writes and
// `InstantGSScene.load` reads (`CaptureColmapLayout`: centred crops, PINHOLE, turned axes; the 250k-point seed), and
// the InstantGS port trains it with upstream's defaults. Uses the InstantGS port
// (Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won).

import Foundation
import MLX
import Trainer

extension CaptureTraining {
    /// The InstantGS scene of `views` (training views laid out by `CaptureColmapLayout.layout(_:crop: true)`) and the
    /// seed (`turned` centres, 8-bit colours), in memory: what `InstantGSScene.load` reads from `export-colmap`'s
    /// folder, view for view and byte for byte, without writing it (views sorted by name, cameras through the
    /// COLMAP records' doubles, images as the PNG round trip gives them, loaded when the trainer asks for them).
    public static func instantGSScene(views: [CaptureColmapLayout.View], turned: [SIMD3<Float>],
                                      colors: [SIMD3<UInt8>]) -> InstantGSScene {
        let sceneViews = views.map { v -> InstantGSScene.View in
            var view = instantGSView(v)
            view.memoryImage = InstantGSMemoryImage(width: v.size.x, height: v.size.y) { instantGSImageBytes(v) }
            return view
        }.sorted { $0.name < $1.name }
        var points = [Float](), pointColors = [Float]()
        points.reserveCapacity(turned.count * 3)
        pointColors.reserveCapacity(turned.count * 3)
        for (p, c) in zip(turned, colors) {
            // points3D.bin stores the float centres as doubles: the same floats come back.
            points += [Float(Double(p.x)), Float(Double(p.y)), Float(Double(p.z))]
            pointColors += [c.x, c.y, c.z].map(InstantGSScene.colmapColor)
        }
        return InstantGSScene(views: sceneViews, points: points, colors: pointColors)
    }

    /// The InstantGS view of a laid-out frame (no image): its COLMAP record and PINHOLE camera as `export-colmap`
    /// writes them.
    public static func instantGSView(_ v: CaptureColmapLayout.View) -> InstantGSScene.View {
        let (q, t) = v.colmapPose
        return InstantGSScene.colmapView(
            imageName: v.name, imagePath: URL(fileURLWithPath: "images", isDirectory: true).appendingPathComponent(v.name),
            qvec: [q.x, q.y, q.z, q.w], tvec: [t.x, t.y, t.z], cameraModel: 1, width: v.size.x, height: v.size.y,
            params: v.pinholeParameters)
    }

    /// The view's image as CHW bytes, as `export-colmap` writes it (`ImagePNG.write`: clamped to [0, 1], × 255,
    /// rounded) and `InstantGSScene.loadImageCHW` decodes it.
    public static func instantGSImageBytes(_ v: CaptureColmapLayout.View) -> [UInt8] {
        let w = v.size.x, h = v.size.y
        let host = CaptureColmapLayout.image(v).reshaped([h * w * 3]).asArray(Float.self)
        var out = [UInt8](repeating: 0, count: 3 * w * h)
        for i in 0..<(w * h) {
            for c in 0..<3 { out[c * w * h + i] = UInt8((Swift.max(0, Swift.min(1, host[i * 3 + c])) * 255).rounded()) }
        }
        return out
    }

    /// The held-out views as `eval-holdout` scores them on an export: each frame's part of its canvas
    /// (`CaptureColmapLayout.layout(_:crop: false)`), with the camera of that part and the canvas image there, and the
    /// part's place in the canvas.
    static func instantGSHeldOutViews(_ views: [CaptureColmapLayout.View], tileSize: Int)
        -> [(view: TrainView, x0: Int, y0: Int)] {
        views.map { v in
            let x0 = Swift.max(0, v.origin.x), y0 = Swift.max(0, v.origin.y)
            let width = Swift.min(v.size.x, v.origin.x + v.frame.width) - x0
            let height = Swift.min(v.size.y, v.origin.y + v.frame.height) - y0
            let k = v.frame.intrinsics
            let camera = Camera(
                viewmat: v.frame.viewmat,
                intrinsics: (k.fx, k.fy, k.cx + Float(v.origin.x - x0), k.cy + Float(v.origin.y - y0)),
                width: width, height: height, tileSize: tileSize)
            let image = CaptureColmapLayout.image(v)[y0 ..< (y0 + height), x0 ..< (x0 + width), 0...]
            eval(camera.viewmat, camera.intrinsics, image)
            return (TrainView(camera: camera, image: image, name: v.name), x0, y0)
        }
    }

    /// `train` after the frame selection: the seed and scene as `export-colmap` makes
    /// them, InstantGS training (`TrainingDriver.trainInstantGS`), the PLY and thumbnail
    /// (`TrainingDriver.exportInstantGS`), and with held-out frames their scores with Splatelier's renderer (as
    /// `eval-holdout <export> <ply>` scores the model) and with InstantGS's (as `eval-holdout <export> <renders>`
    /// scores `instantgs-train --renders`).
    /// The Gaussian-surface mesh needs the geometric regularization: with `variant` (the app variant, not
    /// upstream) and its `geometry`, the regularization runs on the geometry stage's MVS depth and the result's
    /// `meshSource` carries the model for the mesh; otherwise the mesh falls back to the MVS depth.
    /// With `variant` and `toneFinish` the model leaves with the tone finish of the training photos (`ToneFinish`): in
    /// the PLY, the thumbnail and the mesh's colours. With `variant` and `removeHaze` the PLY and the thumbnail are without
    /// the haze splats (`HazeSplats`). The scores and the mesh's geometry are those of the model before both.
    static func trainInstantGS(
        geometry: CaptureGeometry, trainingFrames: [CapturedFrame], heldOutFrames: [CapturedFrame],
        options: InstantGSOptions, variant: InstantGSVariant? = nil, toneFinish: Bool, removeHaze: Bool, maxInitGaussians: Int?,
        tileSize: Int, outputPLY: URL?, thumbnailPNG: URL?,
        seedInspectionPLY: URL?, preTrainingStart: Date, onThermalThrottle: ((ThermalThrottleState) -> Void)?,
        onPreview: ((TrainingPreviewFrame) -> Void)?, splats: InstantGSSplatStream?, log: (String) -> Void
    ) throws -> TrainingDriver.Result {
        let maxInit = maxInitGaussians ?? AppPreset.initialGaussianCap(cap: AppPreset.defaultGaussianCap)
        let (_, turned, colors) = CaptureColmapLayout.seedPoints(geometry: geometry, maxInitGaussians: maxInit, log: log) {
            model in
            guard let seedInspectionPLY else { return }
            do {
                let n = try writeSeedInspectionPLY(model: model, frames: geometry.scene.frames,
                                                   sceneScale: geometry.sceneScale, to: seedInspectionPLY)
                log("wrote seed inspection PLY (\(n) gaussians: seed=initial colors/cameras=red) "
                    + "to \(seedInspectionPLY.lastPathComponent)")
            } catch {
                log("[warn] seed inspection PLY write failed: \(error)")
            }
        }
        ProcessMemoryProbe.mark("seed", log: log)
        let training = CaptureColmapLayout.layout(trainingFrames, crop: true)
        let heldOut = CaptureColmapLayout.layout(heldOutFrames, crop: false)
        let scene = instantGSScene(views: training, turned: turned, colors: colors)
        ProcessMemoryProbe.mark("scene", log: log)
        if let first = training.first {
            log("[InstantGS] training with upstream's defaults: \(training.count) views "
                + "\(first.size.x)x\(first.size.y) (frames \(first.frame.width)x\(first.frame.height), centred crops), "
                + "\(turned.count) seed points")
        }
        // render.py draws the test cameras at the loaded image size (image_shape at --resolution).
        let heldOutCameras = heldOut.map { v -> InstantGSCamera in
            let camera = instantGSView(v).camera
            let shape = InstantGSScene.imageShape(width: camera.width, height: camera.height, resolution: scene.resolution)
            return camera.resized(width: shape.width, height: shape.height)
        }
        // Handed over: the training keeps its own copy, and nothing here holds the arrays while it runs.
        let targets = variant?.geometry == nil ? InstantGSDepthTargets()
            : instantGSDepthTargets(geometry: geometry, scene: scene, training: training, log: log)
        MLX.Memory.clearCache()
        ProcessMemoryProbe.mark("depth targets", log: log)
        let run = try TrainingDriver.trainInstantGS(
            scene: scene, options: options, variant: variant, depthTargets: targets, tileSize: tileSize,
            renderCameras: heldOutCameras, preTrainingStart: preTrainingStart,
            onThermalThrottle: onThermalThrottle,
            // The training frames in their order.
            preview: onPreview.map { onFrame in
                InstantGSPreview(views: training.map { .init(camera: instantGSView($0).camera, viewmat: $0.frame.viewmat) },
                                 onFrame: onFrame)
            },
            splats: splats,
            log: log)
        ProcessMemoryProbe.mark("InstantGS returned", log: log)
        // The training views for the thumbnail and the training-view scores.
        let views = thumbnailPNG == nil && heldOut.isEmpty ? []
            : makeViews(frames: trainingFrames, tileSize: tileSize, background: MLXArray([Float(0), 0, 0], [3]))
        ProcessMemoryProbe.mark("training views", log: log)
        let finish = variant != nil && toneFinish ? Self.toneFinish(trainingFrames: trainingFrames, views: views, log: log) : nil
        let (trained, _, saved) = try TrainingDriver.exportInstantGS(
            run.parameters, views: views, outputPLY: outputPLY, thumbnailPNG: thumbnailPNG,
            nearPlane: variant?.nearPlane, finish: finish,
            haze: { table in
                variant != nil && removeHaze
                    ? hazeSplats(table, geometry: geometry, trainingFrames: trainingFrames, log: log) : nil
            },
            log: log)
        ProcessMemoryProbe.mark("export", log: log)
        if !heldOut.isEmpty {
            try scoreInstantGSRun(run, model: trained, heldOut: heldOut, heldOutCameras: heldOutCameras, trainingViews: views,
                                  tileSize: tileSize, log: log)
        }
        ProcessMemoryProbe.mark("eval", log: log)
        var result = TrainingDriver.Result(gaussianCount: saved, viewCount: training.count)
        if variant?.geometry != nil {
            // The training views' cameras at the frames' size.
            result.meshSource = TrainingDriver.GaussianMeshSource(
                model: trained, cameras: trainingFrames.map { $0.camera(tileSize: tileSize) },
                shDegree: GaussianModel.maxShDegree, finish: finish)
        }
        return result
    }

    /// The tone finish of the training photos: read from `views` (the training views in the same order) where they are
    /// made already, else from the frames. nil, with a line in the log, when the photos give none.
    private static func toneFinish(trainingFrames: [CapturedFrame], views: [TrainView], log: (String) -> Void) -> ToneFinish? {
        let start = Date()
        let photos = ToneFinish.sampleIndices(count: trainingFrames.count).lazy.map {
            views.isEmpty ? trainingFrames[$0].image : views[$0].image
        }
        let finish = ToneFinish(photos: photos)
        let ms = Date().timeIntervalSince(start) * 1000
        log(finish.map {
            String(format: "[tone] black %.3f, white %.3f, pivot %.3f, slope %.3f from %d photos in %.1f ms",
                   $0.black, $0.white, $0.pivot, $0.slope, photos.count, ms)
        } ?? "[tone] no finish: too few photos, or no contrast in them")
        return finish
    }

    /// The haze among the finished splats (in the capture's world), judged from every captured frame and its MVS depth. nil,
    /// with a line in the log, when there is nothing to judge by: the model is then saved whole.
    static func hazeSplats(_ table: SplatTable, geometry: CaptureGeometry, trainingFrames: [CapturedFrame],
                           log: (String) -> Void) -> [Bool]? {
        MLX.Memory.clearCache()
        let memory = MemoryFootprintSampler(interval: 0.02, resetMLXPeak: false)
        defer { log(memory.stageLine("haze")) }
        do {
            guard let maps = try geometry.depthMapReader() else { throw HazeSplats.Unusable.noDepth }
            let training = Set(trainingFrames.map(\.timestamp))
            let views = geometry.scene.frames.map { f in
                HazeSplats.View(viewmat: f.viewmat, intrinsics: f.intrinsics, width: f.width, height: f.height,
                                isTraining: training.contains(f.timestamp), depth: maps.depth(viewmat: f.viewmat))
            }
            return try autoreleasepool { try HazeSplats.find(HazeSplats.Splats(table), views: views, log: log).isHaze }
        } catch {
            log("[haze] nothing removed: \(error)")
            return nil
        }
    }

    /// The variant's MVS depth targets by scene view (the views are sorted by name, "NNNN" = training index): each
    /// training frame's depth map of the geometry stage. Empty with a warning when that stage has none.
    private static func instantGSDepthTargets(geometry: CaptureGeometry, scene: InstantGSScene,
                                              training: [CaptureColmapLayout.View],
                                              log: (String) -> Void) -> InstantGSDepthTargets {
        var targets: [Int: DepthTarget] = [:]
        do {
            var byPose: [[Float]: CostVolumeMVS.DepthView] = [:]
            for map in try geometry.depthViews() { byPose[map.viewmat] = map }
            for (k, view) in scene.views.enumerated() {
                guard let i = Int(view.name), i >= 0, i < training.count,
                      let map = byPose[training[i].frame.viewmat] else { continue }
                targets[k] = DepthTarget(width: map.width, height: map.height, depth: map.depth, intrinsics: map.intrinsics)
            }
        } catch {
            log("[warn] no MVS depth for the geometric regularization: \(error)")
        }
        return InstantGSDepthTargets(targets)
    }

    /// Logs the PSNR of the held-out views with both renderers, then of the training views.
    private static func scoreInstantGSRun(
        _ run: TrainingDriver.InstantGSRun, model: GaussianModel, heldOut: [CaptureColmapLayout.View],
        heldOutCameras: [InstantGSCamera], trainingViews: [TrainView], tileSize: Int, log: (String) -> Void
    ) throws {
        try withMLXCacheLimit {
            let renderer = try GaussianRenderer()
            let evalViews = instantGSHeldOutViews(heldOut, tileSize: tileSize)
            func render(_ v: TrainView) -> MLXArray {
                MLX.clip(renderer.forward(model: model, camera: v.camera, shDegree: GaussianModel.maxShDegree).renderColor,
                         min: 0, max: 1)
            }
            log("[eval-holdout] held-out views, Splatelier's renderer (SH degree \(GaussianModel.maxShDegree)):")
            _ = try TrainingDriver.evaluate(views: evalViews.map(\.view), log: log, render: render)
            log("[eval-holdout] held-out views, InstantGS's renderer (as trained):")
            var index = 0
            _ = try TrainingDriver.evaluate(views: evalViews.map(\.view), log: log) { v in
                defer { index += 1 }
                let camera = heldOutCameras[index], (x0, y0) = (evalViews[index].x0, evalViews[index].y0)
                let chw = MLXArray(run.renders[index], [3, camera.height, camera.width]).asType(.float32) / Float(255)
                return chw.transposed(1, 2, 0)[y0 ..< (y0 + v.camera.height), x0 ..< (x0 + v.camera.width), 0...]
            }
            log("[eval-holdout] training views, Splatelier's renderer:")
            _ = try TrainingDriver.evaluate(views: trainingViews, log: log, render: render)
        }
    }
}
