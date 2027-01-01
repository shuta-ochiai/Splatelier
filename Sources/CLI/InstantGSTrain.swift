// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// `instantgs-train <COLMAP export dir> <out float.ply> [--<upstream_argument> value ...] [--preset quality]
// [--eval] [--images <folder>] [--renders <dir>]`: trains a COLMAP scene with the InstantGS port (train.py of InstantGS, Apache-2.0, Copyright
// 2026 Jongyoon Kim and Jungdam Won) and writes the float PLY Splatelier's viewer and eval-holdout read (turned
// axes when the scene is one of `export-colmap`'s). `--renders` also writes the held-out views
// (`<dir>/heldout`, name order) rendered with upstream's renderer settings as render.py does, as PNGs for
// `eval-holdout <export> <ply> <renders dir>`.

import CoreGraphics
import Foundation
import ImageIO
import Trainer
import UniformTypeIdentifiers

/// The process's wall time so far (from its start time).
func processWallSeconds() -> Double {
    var info = kinfo_proc()
    var size = MemoryLayout<kinfo_proc>.stride
    var mib: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_PID, getpid()]
    guard sysctl(&mib, 4, &info, &size, nil, 0) == 0 else { return 0 }
    let start = info.kp_proc.p_un.__p_starttime
    let started = Double(start.tv_sec) + Double(start.tv_usec) / 1e6
    return Date().timeIntervalSince1970 - started
}

func writeCHWPNG(_ bytes: [UInt8], width: Int, height: Int, to url: URL) throws {
    var rgb = [UInt8](repeating: 0, count: 3 * width * height)
    for c in 0..<3 {
        for i in 0..<(width * height) { rgb[3 * i + c] = bytes[c * width * height + i] }
    }
    let provider = CGDataProvider(data: Data(rgb) as CFData)!
    guard let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: 3 * width,
                              space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGBitmapInfo(rawValue: 0),
                              provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
          let destination = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)
    else { throw InstantGSTrainerError.unsupported("cannot write \(url.path)") }
    CGImageDestinationAddImage(destination, image, nil)
    guard CGImageDestinationFinalize(destination) else { throw InstantGSTrainerError.unsupported("cannot write \(url.path)") }
}

func runInstantGSTrain(_ arguments: [String]) throws {
    let source = URL(fileURLWithPath: arguments[0])
    let output = URL(fileURLWithPath: arguments[1])
    var rest = Array(arguments.dropFirst(2))
    var rendersDir: URL?
    if let r = rest.firstIndex(of: "--renders"), r + 1 < rest.count {
        rendersDir = URL(fileURLWithPath: rest[r + 1])
        rest.removeSubrange(r...(r + 1))
    }
    // Scene arguments (add_scene_arguments): --images/-i, --eval, --resolution/-r.
    var images = "images"
    for flag in ["--images", "-i"] {
        if let r = rest.firstIndex(of: flag), r + 1 < rest.count {
            images = rest[r + 1]
            rest.removeSubrange(r...(r + 1))
        }
    }
    let eval = rest.contains("--eval")
    rest.removeAll { $0 == "--eval" }
    var resolution = -1
    for flag in ["--resolution", "-r"] {
        if let r = rest.firstIndex(of: flag), r + 1 < rest.count {
            // check_arguments: -1 or at least 1.
            guard let value = Int(rest[r + 1]), value == -1 || value >= 1 else {
                throw InstantGSTrainerError.unsupported("--resolution/-r must be -1 or at least 1, got \(rest[r + 1])")
            }
            resolution = value
            rest.removeSubrange(r...(r + 1))
        }
    }
    for flag in ["--metrics_only", "--skip_lpips"] where rest.contains(flag) {
        throw InstantGSTrainerError.unsupported("\(flag): score the PLY or --renders with eval-holdout instead")
    }
    let options = try InstantGSOptions.parse(rest)
    let log = { (s: String) in FileHandle.standardError.write(Data((s + "\n").utf8)) }

    var scene = try InstantGSScene.load(directory: source, images: images, eval: eval)
    scene.resolution = resolution
    log("scene: \(scene.views.count) views, \(scene.points.count / 3) points, radius \(scene.radius)")
    let trainer = try InstantGSTrainer(scene: scene, options: options)
    // Diagnostic (not upstream): IGS_TRAIN_CAP=<n> the app variant's Gaussian cap on this run.
    let env = ProcessInfo.processInfo.environment
    if let cap = env["IGS_TRAIN_CAP"].flatMap({ Int($0) }), cap > 0 {
        trainer.densifier.growthLimit = cap
    }
    log(String(format: "prepare %.2f s (structure tensor %.4f s), %d initial Gaussians", trainer.prepareSeconds,
               trainer.structureTensorSeconds, trainer.storage.count))
    var maxCount = trainer.storage.count
    let report = try trainer.train(progress: { iteration in
        maxCount = Swift.max(maxCount, trainer.storage.count)
        if iteration % 100 == 0 { log("iteration \(iteration): \(trainer.storage.count) Gaussians") }
    }, log: log)
    if let cap = trainer.densifier.growthLimit {
        log("cap \(cap) (soft): most live Gaussians after an "
            + "iteration \(maxCount); " + (trainer.densifier.growthStoppedAt.map {
                "growth stopped from the event at iteration \($0.iteration) (\($0.live) live)" } ?? "never reached"))
    }
    let parameters = try trainer.parameters()
    let turned = FileManager.default.fileExists(atPath: source.appendingPathComponent("export.json").path)
    try InstantGSPLY.writeFloat(parameters, to: output, turned: turned)

    if let rendersDir {
        let heldout = source.appendingPathComponent("heldout")
        let views = try InstantGSScene.load(directory: heldout, requirePointCloud: false).views
        try FileManager.default.createDirectory(at: rendersDir, withIntermediateDirectories: true)
        let renderer = InstantGSRenderer(extent: scene.radius)
        renderer.compactBoxMult = Float(options.compactBoxMult)
        renderer.background = options.whiteBackground ? SIMD3<Float>(1, 1, 1) : .zero
        var buffers = trainer.storage.sceneBuffers
        buffers.degree = trainer.activeSHDegree
        for (i, view) in views.enumerated() {
            // render.py draws the test cameras at the loaded image size (image_shape at --resolution).
            let shape = InstantGSScene.imageShape(width: view.camera.width, height: view.camera.height, resolution: resolution)
            let camera = view.camera.resized(width: shape.width, height: shape.height)
            let bytes = try renderer.render(buffers, camera: camera)
            try writeCHWPNG(bytes, width: camera.width, height: camera.height,
                            to: rendersDir.appendingPathComponent(String(format: "%05d.png", i)))
        }
        log("wrote \(views.count) held-out renders to \(rendersDir.path)")
    }
    let mb = { (b: Double) in String(format: "%.1f MB", b / (1024 * 1024)) }
    print(String(format: "training time %.3f s (loop + finalize), whole process %.2f s", report.trainSeconds,
                 processWallSeconds()))
    print("Gaussian number: \(report.gaussianCount), iterations: \(report.iterations)")
    if trainer.overflowReplays > 0 {
        print("pair overflows replayed: \(trainer.overflowReplays) (\(trainer.replayedCalls) calls encoded again)")
    }
    print("peak memory: physical footprint \(mb(Double(report.peakPhysicalFootprint))), "
          + "Metal allocated \(mb(Double(report.peakAllocatedBytes)))")
    print("wrote \(output.path)\(turned ? " (turned axes)" : "")")
}
