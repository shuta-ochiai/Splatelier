// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// `export-colmap <dataset.valset> <outDir>`: the views train-capture trains on, as a COLMAP scene
// another 3DGS trainer can read, and `eval-holdout <exportDir> <model>...`: that trainer's result
// scored on the views train-capture holds out, with train-capture's metric code.
//
// The export runs the same intake, BA, undistortion and MVS as train-capture
// (`CaptureTraining.prepareGeometry`), takes the same training / held-out split
// (`EvaluationSplit.frames`: EVAL_HOLDOUT, default 8, or EVAL_SPLIT; VIEW_CAP and EVAL_HOLDOUT_ALL
// as in training) and the same initial points (`CaptureTraining.seedPoints` + `initialModel`, the
// 250k-point seed with its colours). It writes:
//   images/NNNN.png, sparse/0/{cameras,images,points3D}.bin   the training views (PINHOLE)
//   heldout/images/NNNN.png, heldout/sparse/0/...             the held-out views, for rendering
//   split.json                                                the split, by frame timestamp
//   export.json                                               each frame's pose, intrinsics and
//                                                             place in its image
// Most 3DGS trainers ignore the principal point and put it at the image centre, so each training
// frame is cropped to centre its principal point (a few pixels at one edge) and each held-out
// frame is placed on a slightly larger canvas with its principal point at the centre; the
// sub-pixel rest is folded into the pose as a small rotation about the camera centre
// (`CaptureColmapLayout`, shared with the app's in-memory InstantGS scene). The world is
// turned 180° about Z from the capture's Y-up world to the usual 3DGS axes, as train-capture's PLY
// is; a PLY trained on the export carries `PLYAxes.turnedComment` when converted back, so
// `PLYReader` turns it back. BA and undistortion differ slightly from run to run, so an export is
// the reference for everything trained and scored on it.
//
// `eval-holdout` renders each model at the export's held-out views (its photos, poses and
// intrinsics, the frame's own pixel grid) and scores it with `TrainingDriver.evaluate` (the PSNR /
// SSIM train-capture logs for its held-out views). A model is a PLY (rendered here, foreground SH
// degree 3 unless SPLATELIER_SH_DEGREE says otherwise, clipped to [0, 1], black background) or a
// folder of PNG renders of `heldout/images` in name order (cropped back to the frame).
// EVAL_SET=training scores the training views instead; EVAL_PNG=<dir> writes the first views'
// photo and renders; EVAL_NEAR=<z> leaves out Gaussians nearer than z to the camera.

import CoreGraphics
import Foundation
import ImageIO
import MLX
import Trainer
import Capture
import simd

/// Where the exported frames sit in their images (`<exportDir>/export.json`).
struct ColmapExportInfo: Codable {
    struct Image: Codable {
        /// File name under `images/` (training) or `heldout/images/`.
        var name: String
        var timestamp: TimeInterval
        var heldOut: Bool
        /// Where the frame's top-left pixel lands in the exported image (negative for a crop).
        var origin: [Int]
        /// Exported image [width, height].
        var size: [Int]
        /// The principal point's offset from the image centre left after the integer placement
        /// (pixels), folded into the pose as a rotation.
        var residual: [Float]
        /// The frame's own intrinsics [fx, fy, cx, cy] and size [width, height].
        var intrinsics: [Float]
        var frameSize: [Int]
        /// The frame's world-to-camera pose (row-major, capture world) the export was made from.
        var viewmat: [Float]?
    }
    var world: String
    var seedPoints: Int
    var images: [Image]
}

enum ColmapExport {
    typealias View = CaptureColmapLayout.View

    struct BinaryWriter {
        var data = Data()
        mutating func u8(_ v: UInt8) { data.append(v) }
        mutating func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        mutating func i32(_ v: Int32) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        mutating func u64(_ v: UInt64) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        mutating func f64(_ v: Double) { withUnsafeBytes(of: v.bitPattern.littleEndian) { data.append(contentsOf: $0) } }
        mutating func cString(_ s: String) { data.append(contentsOf: Array(s.utf8)); data.append(0) }
    }

    /// Writes `views` (images and sparse/0) under `dir`, with `points` (turned world) and their
    /// 8-bit colours.
    static func writeScene(_ views: [View], points: [SIMD3<Float>], colors: [SIMD3<UInt8>], to dir: URL) throws {
        let fm = FileManager.default
        let imagesDir = dir.appendingPathComponent("images")
        let sparseDir = dir.appendingPathComponent("sparse/0")
        try fm.createDirectory(at: imagesDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: sparseDir, withIntermediateDirectories: true)
        var cameras = BinaryWriter(), images = BinaryWriter(), points3D = BinaryWriter()
        cameras.u64(UInt64(views.count))
        images.u64(UInt64(views.count))
        for (i, v) in views.enumerated() {
            let id = UInt32(i + 1)
            cameras.u32(id)
            cameras.i32(1)   // PINHOLE: fx, fy, cx, cy
            cameras.u64(UInt64(v.size.x))
            cameras.u64(UInt64(v.size.y))
            for p in v.pinholeParameters { cameras.f64(p) }
            let (q, t) = v.colmapPose
            images.u32(id)
            for c in [q.x, q.y, q.z, q.w] { images.f64(c) }
            for c in [t.x, t.y, t.z] { images.f64(c) }
            images.u32(id)
            images.cString(v.name)
            images.u64(0)
            try writeImage(v, to: imagesDir.appendingPathComponent(v.name))
        }
        points3D.u64(UInt64(points.count))
        for (i, p) in points.enumerated() {
            points3D.u64(UInt64(i + 1))
            for c in [p.x, p.y, p.z] { points3D.f64(Double(c)) }
            points3D.u8(colors[i].x); points3D.u8(colors[i].y); points3D.u8(colors[i].z)
            points3D.f64(0)
            points3D.u64(0)
        }
        try cameras.data.write(to: sparseDir.appendingPathComponent("cameras.bin"))
        try images.data.write(to: sparseDir.appendingPathComponent("images.bin"))
        try points3D.data.write(to: sparseDir.appendingPathComponent("points3D.bin"))
    }

    /// The frame's image (undistorted as training reads it) cropped to, or placed on, its view.
    static func writeImage(_ v: View, to url: URL) throws {
        try ImagePNG.write(CaptureColmapLayout.image(v), to: url)
    }

    static func info(_ v: View, heldOut: Bool) -> ColmapExportInfo.Image {
        let k = v.frame.intrinsics
        return ColmapExportInfo.Image(
            name: v.name, timestamp: v.frame.timestamp, heldOut: heldOut, origin: [v.origin.x, v.origin.y],
            size: [v.size.x, v.size.y], residual: [v.residual.x, v.residual.y],
            intrinsics: [k.fx, k.fy, k.cx, k.cy], frameSize: [v.frame.width, v.frame.height],
            viewmat: v.frame.viewmat)
    }

    /// Reads the written training scene back with `ColmapLoader` and compares, for a sample of the
    /// seed points, where each camera puts them against where the frame's own camera does (shifted
    /// by the crop): the axes, the pose, the intrinsics and the principal point placement at once.
    static func roundTrip(_ dir: URL, views: [View], points: [SIMD3<Float>], log: (String) -> Void) throws {
        let scene = try ColmapLoader.load(directory: dir)
        precondition(scene.cameras.count == views.count, "round trip: \(scene.cameras.count) cameras, \(views.count) views")
        precondition(scene.pointPositions.shape[0] == points.count, "round trip: point count")
        let loaded = scene.pointPositions.asArray(Float.self)
        var sum = 0.0, maxErr = 0.0, count = 0, maxPointErr: Float = 0
        let stride = Swift.max(1, points.count / 4000)
        for i in Swift.stride(from: 0, to: points.count, by: stride) {
            let p = points[i], q = SIMD3(loaded[i * 3], loaded[i * 3 + 1], loaded[i * 3 + 2])
            // The written points are turned; turn them back for the frames' own cameras.
            maxPointErr = Swift.max(maxPointErr, simd_length(SIMD3(-q.x, -q.y, q.z) - p))
        }
        for (cam, v) in zip(scene.cameras, views) {
            precondition(cam.imageName == v.name, "round trip: \(cam.imageName) vs \(v.name)")
            let vm = v.frame.viewmat, k = v.frame.intrinsics, lv = cam.viewmat
            for i in Swift.stride(from: 0, to: points.count, by: stride) {
                let p = points[i]
                let z = vm[8] * p.x + vm[9] * p.y + vm[10] * p.z + vm[11]
                guard z > 0.05 else { continue }
                let u = k.fx * (vm[0] * p.x + vm[1] * p.y + vm[2] * p.z + vm[3]) / z + k.cx + Float(v.origin.x)
                let w = k.fy * (vm[4] * p.x + vm[5] * p.y + vm[6] * p.z + vm[7]) / z + k.cy + Float(v.origin.y)
                guard u >= 0, u < Float(v.size.x), w >= 0, w < Float(v.size.y) else { continue }
                let q = SIMD3(loaded[i * 3], loaded[i * 3 + 1], loaded[i * 3 + 2])
                let z2 = lv[8] * q.x + lv[9] * q.y + lv[10] * q.z + lv[11]
                let u2 = cam.fx * (lv[0] * q.x + lv[1] * q.y + lv[2] * q.z + lv[3]) / z2 + Float(cam.width) / 2
                let w2 = cam.fy * (lv[4] * q.x + lv[5] * q.y + lv[6] * q.z + lv[7]) / z2 + Float(cam.height) / 2
                let e = Double(simd_length(SIMD2(u2 - u, w2 - w)))
                sum += e; maxErr = Swift.max(maxErr, e); count += 1
            }
        }
        log(String(format: "round trip through ColmapLoader: %d cameras, %d points (max position change %.2e m); "
                   + "reprojection against the frames' own cameras over %d samples: mean %.4f px, max %.4f px",
                   scene.cameras.count, points.count, maxPointErr, count, sum / Double(Swift.max(1, count)), maxErr))
    }
}

func runColmapExport(valsetURL: URL, outDir: URL, log: (String) -> Void) throws {
    let env = ProcessInfo.processInfo.environment
    let fm = FileManager.default
    try fm.createDirectory(at: outDir, withIntermediateDirectories: true)
    let scene = try CaptureDatasetStore.load(from: valsetURL)
    log("loaded \(scene.frames.count) frames")
    let geometry = try prepareTrainingGeometry(scene: scene, log: log)
    let split = try EvaluationSplit.frames(geometry: geometry, defaultEvery: 8)
        ?? (CaptureTraining.evaluationSplit(geometry: geometry, holdoutEvery: 0,
                                            trainingViewCap: env["VIEW_CAP"].flatMap { Int($0) }).training, [])
    log("split: \(split.training.count) training / \(split.heldOut.count) held-out views of \(geometry.scene.frames.count) frames")
    try EvaluationSplit.write(training: split.training, heldOut: split.heldOut,
                              to: outDir.appendingPathComponent("split.json"))

    // The initial Gaussians train-capture starts from, as points with their colours.
    let cap = CaptureTraining.AppPreset.defaultGaussianCap
    let maxInit = env["INIT_CAP"].flatMap { Int($0) } ?? CaptureTraining.AppPreset.initialGaussianCap(cap: cap)
    let (points, turned, pointColors) = CaptureColmapLayout.seedPoints(geometry: geometry, maxInitGaussians: maxInit,
                                                                       log: log)
    let n = points.count

    let training = CaptureColmapLayout.layout(split.training, crop: true)
    let heldOut = CaptureColmapLayout.layout(split.heldOut, crop: false)
    try ColmapExport.writeScene(training, points: turned, colors: pointColors, to: outDir)
    if !heldOut.isEmpty {
        try ColmapExport.writeScene(heldOut, points: [], colors: [], to: outDir.appendingPathComponent("heldout"))
    }
    let info = ColmapExportInfo(
        world: "turned 180 degrees about z from the capture's y-up world (usual 3DGS axes)",
        seedPoints: n,
        images: training.map { ColmapExport.info($0, heldOut: false) } + heldOut.map { ColmapExport.info($0, heldOut: true) })
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(info).write(to: outDir.appendingPathComponent("export.json"))
    for (label, views) in [("training", training), ("held-out", heldOut)] where !views.isEmpty {
        let res = views.map { simd_length($0.residual) }
        log(String(format: "%@: %d views %dx%d (frames %dx%d), principal point residual mean %.3f px, max %.3f px (folded into the pose)",
                   label, views.count, views[0].size.x, views[0].size.y, views[0].frame.width, views[0].frame.height,
                   res.reduce(0, +) / Float(res.count), res.max() ?? 0))
    }
    try ColmapExport.roundTrip(outDir, views: training, points: points, log: log)
    print("export-colmap: wrote \(training.count) training views, \(heldOut.count) held-out views and \(n) seed points to \(outDir.path)")
}

/// An 8-bit RGB(A) PNG as [H, W, 3] float without colour management (the bytes as stored).
func readPNGBytes(_ url: URL) throws -> MLXArray {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil),
          image.bitsPerComponent == 8, let data = image.dataProvider?.data,
          let bytes = CFDataGetBytePtr(data) else {
        throw ImageLoader.Error.decodeFailed(url.path)
    }
    let w = image.width, h = image.height, bpp = image.bitsPerPixel / 8, row = image.bytesPerRow
    guard bpp >= 3 else { throw ImageLoader.Error.decodeFailed(url.path + " (not RGB)") }
    var rgb = [Float](repeating: 0, count: w * h * 3)
    for y in 0..<h {
        for x in 0..<w {
            for c in 0..<3 { rgb[(y * w + x) * 3 + c] = Float(bytes[y * row + x * bpp + c]) / 255 }
        }
    }
    return MLXArray(rgb, [h, w, 3])
}

func runHoldoutEvaluation(exportDir: URL, modelURLs: [URL], log: (String) -> Void) throws {
    let env = ProcessInfo.processInfo.environment
    // A trained PLY of another 3DGS trainer has degree-3 SH; render all of it.
    if env["SPLATELIER_SH_DEGREE"] == nil { GaussianModel.configuredShDegree = 3 }
    let info = try JSONDecoder().decode(
        ColmapExportInfo.self, from: Data(contentsOf: exportDir.appendingPathComponent("export.json")))
    // The views as the export wrote them: BA, undistortion and the split differ slightly from run to
    // run, so the photos, poses and intrinsics are the export's (those the model was trained with),
    // not a new run's.
    let useTraining = env["EVAL_SET"] == "training"
    let entries = info.images.filter { $0.heldOut != useTraining }.sorted { $0.name < $1.name }
    let imagesDir = exportDir.appendingPathComponent(useTraining ? "images" : "heldout/images")
    // The part of each exported image the frame covers, and the camera of that part.
    struct Region { let x0: Int; let y0: Int; let width: Int; let height: Int }
    let regions = entries.map { e -> Region in
        let x0 = Swift.max(0, e.origin[0]), y0 = Swift.max(0, e.origin[1])
        return Region(x0: x0, y0: y0, width: Swift.min(e.size[0], e.origin[0] + e.frameSize[0]) - x0,
                      height: Swift.min(e.size[1], e.origin[1] + e.frameSize[1]) - y0)
    }
    var views: [TrainView] = []
    for (e, r) in zip(entries, regions) {
        guard let viewmat = e.viewmat else { throw ImageLoader.Error.decodeFailed("export.json has no poses") }
        let photo = try readPNGBytes(imagesDir.appendingPathComponent(e.name))
        let k = e.intrinsics
        let camera = Camera(
            viewmat: MLXArray(viewmat, [16]),
            intrinsics: MLXArray([k[0], k[1], k[2] + Float(e.origin[0] - r.x0), k[3] + Float(e.origin[1] - r.y0)], [4]),
            width: r.width, height: r.height, tileSize: CaptureTraining.AppPreset.tileSize,
            background: MLXArray([Float(0), 0, 0], [3]))
        views.append(TrainView(camera: camera, image: photo[r.y0 ..< (r.y0 + r.height), r.x0 ..< (r.x0 + r.width), 0...],
                               name: e.name))
    }
    log("\(views.count) \(useTraining ? "training" : "held-out") views of \(exportDir.lastPathComponent)")
    let renderer = try GaussianRenderer()
    let pngDir = env["EVAL_PNG"].map { URL(fileURLWithPath: $0) }
    if let pngDir { try FileManager.default.createDirectory(at: pngDir, withIntermediateDirectories: true) }
    var firstRenders: [[MLXArray]] = []
    for url in modelURLs {
        var isDir: ObjCBool = false
        FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir)
        var renders: [MLXArray] = []
        let render: (Int, TrainView) throws -> MLXArray
        if isDir.boolValue {
            // The renders of the exported images in name order (00000.png ...), cropped to the frame.
            render = { i, v in
                let image = try readPNGBytes(url.appendingPathComponent(String(format: "%05d.png", i)))
                let r = regions[i]
                return image[r.y0 ..< (r.y0 + r.height), r.x0 ..< (r.x0 + r.width), 0...]
            }
        } else {
            let model = try PLYReader.readTrainedGaussianPLY(url: url)
            log("\(url.lastPathComponent): \(model.count) Gaussians, SH degree \(GaussianModel.maxShDegree)")
            // EVAL_NEAR=<z>: leave out the Gaussians nearer than z to each camera (a trainer whose
            // near plane is farther than this renderer's never saw them).
            let near = env["EVAL_NEAR"].flatMap { Float($0) } ?? 0
            render = { _, v in
                var m = model
                if near > 0 {
                    let vm = v.camera.viewmat.reshaped([4, 4])
                    let z = MLX.matmul(model.means, vm[2, 0 ..< 3].reshaped([3, 1])).reshaped([-1]) + vm[2, 3]
                    m = model.shallowCopy()
                    m.logitOpacities = MLX.which(z .< near, MLXArray(Float(-30)), model.logitOpacities)
                }
                return MLX.clip(renderer.forward(model: m, camera: v.camera, shDegree: GaussianModel.maxShDegree).renderColor,
                                min: 0, max: 1)
            }
        }
        var index = 0
        var failure: Error?
        let result = try TrainingDriver.evaluate(views: views, log: { _ in }) { v in
            defer { index += 1 }
            do {
                let r = try render(index, v)
                eval(r)
                if index < 3 { renders.append(r) }
                return r
            } catch {
                failure = error
                return MLXArray.zeros([v.camera.height, v.camera.width, 3])
            }
        }
        if let failure { throw failure }
        firstRenders.append(renders)
        if let pngDir {
            for (i, r) in renders.enumerated() {
                try ImagePNG.write(r, to: pngDir.appendingPathComponent("view\(i)_\(firstRenders.count - 1).png"))
            }
        }
        print(String(format: "%@: %d %@ views  PSNR %.3f dB  SSIM %.4f  (color-corrected PSNR %.3f, SSIM %.4f; min PSNR %.2f)",
                     url.path, result.perViewPSNR.count, useTraining ? "training" : "held-out", result.meanPSNR,
                     result.meanSSIM, result.meanPSNRCC, result.meanSSIMCC, result.minPSNR))
    }
    if let pngDir {
        for (i, v) in views.prefix(3).enumerated() { try ImagePNG.write(v.imageFloat, to: pngDir.appendingPathComponent("view\(i)_photo.png")) }
    }
    // Agreement of the first two models' renders on the first views (e.g. the same model rendered
    // here and by its own trainer).
    if firstRenders.count >= 2 {
        for (a, b) in zip(firstRenders[0], firstRenders[1]) {
            let mse = ((a - b) * (a - b)).mean().item(Float.self)
            print(String(format: "agreement of the first two models' renders: %.2f dB", -10 * log10(Swift.max(mse, 1e-12))))
        }
    }
}
