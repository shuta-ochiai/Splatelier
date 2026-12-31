// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// `instantgs-capture-scene <dataset.valset> [scratchDir] [exportDir]`: checks the in-memory InstantGS scene the
// app trains (`CaptureTraining.instantGSScene`) against the file round trip it
// stands for, `export-colmap`'s scene read back by `InstantGSScene.load` (the InstantGS port's
// read_colmap_scene_info, Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won). Both come from one geometry run
// (intake, BA, undistortion, MVS and seed are not deterministic across runs), so everything must match exactly:
// view names and order, the COLMAP pose doubles, the packed cameras, the image bytes, the seed points and colours,
// and the scene radius. With `exportDir` (an earlier `export-colmap` of the same capture) it also reports how far
// that export's cameras and images are from this run's, which is the run-to-run spread, not an error.

import Foundation
import Trainer
import Capture
import simd

func runInstantGSCaptureSceneCheck(valsetURL: URL, scratchDir: URL?, exportDir: URL?, log: (String) -> Void) throws {
    let env = ProcessInfo.processInfo.environment
    let scene = try CaptureDatasetStore.load(from: valsetURL)
    log("loaded \(scene.frames.count) frames")
    // As export-colmap prepares and splits it.
    let geometry = try prepareTrainingGeometry(scene: scene, log: { _ in })
    let split = try EvaluationSplit.frames(geometry: geometry, defaultEvery: 8)
        ?? (CaptureTraining.evaluationSplit(geometry: geometry, holdoutEvery: 0,
                                            trainingViewCap: env["VIEW_CAP"].flatMap { Int($0) }).training, [])
    let maxInit = env["INIT_CAP"].flatMap { Int($0) }
        ?? CaptureTraining.AppPreset.initialGaussianCap(cap: CaptureTraining.AppPreset.defaultGaussianCap)
    let (_, turned, colors) = CaptureColmapLayout.seedPoints(geometry: geometry, maxInitGaussians: maxInit, log: { _ in })
    let training = CaptureColmapLayout.layout(split.training, crop: true)
    log("split: \(split.training.count) training / \(split.heldOut.count) held-out views, \(turned.count) seed points")

    let dir = scratchDir ?? FileManager.default.temporaryDirectory
        .appendingPathComponent("instantgs-capture-scene-\(ProcessInfo.processInfo.processIdentifier)")
    let start = Date()
    try ColmapExport.writeScene(training, points: turned, colors: colors, to: dir)
    let written = try InstantGSScene.load(directory: dir)
    let writeSeconds = Date().timeIntervalSince(start)
    let memoryStart = Date()
    let memory = CaptureTraining.instantGSScene(views: training, turned: turned, colors: colors)
    let memorySeconds = Date().timeIntervalSince(memoryStart)

    func bits(_ a: [Float]) -> [UInt32] { a.map(\.bitPattern) }
    func bits(_ a: [Double]) -> [UInt64] { a.map(\.bitPattern) }
    var failures: [String] = []
    func report(_ name: String, _ differing: Int, of total: Int, _ detail: String = "") {
        log(name.padding(toLength: 26, withPad: " ", startingAt: 0)
            + (differing == 0 ? "identical (\(total))" : "\(differing) of \(total) differ") + detail)
        if differing != 0 { failures.append(name) }
    }
    report("views (names, order)", written.views.map(\.name) == memory.views.map(\.name) ? 0 : 1, of: 1,
           " — \(memory.views.count) views")
    guard written.views.count == memory.views.count else { throw InstantGSScene.Error.badFile("view count differs") }
    let pairs = Array(zip(written.views, memory.views))
    func differing(_ differs: (InstantGSScene.View, InstantGSScene.View) -> Bool) -> Int {
        pairs.filter { differs($0.0, $0.1) }.count
    }
    func centre(_ c: InstantGSCamera) -> [Float] { [c.center.x, c.center.y, c.center.z] }
    report("pose R, T (double)", differing { a, b in
        bits(a.rotation) != bits(b.rotation) || bits(a.translation) != bits(b.translation) }, of: pairs.count)
    report("fov x, y (double)", differing { a, b in
        a.fovX.bitPattern != b.fovX.bitPattern || a.fovY.bitPattern != b.fovY.bitPattern }, of: pairs.count)
    report("camera world-view", differing { a, b in bits(a.camera.worldView) != bits(b.camera.worldView) },
           of: pairs.count)
    report("camera centre, rotation", differing { a, b in
        bits(centre(a.camera)) != bits(centre(b.camera)) || bits(a.camera.viewRotation) != bits(b.camera.viewRotation) },
           of: pairs.count)
    report("camera tan fov, size", differing { a, b in
        a.camera.tanFovX.bitPattern != b.camera.tanFovX.bitPattern || a.camera.tanFovY.bitPattern != b.camera.tanFovY.bitPattern
            || a.camera.width != b.camera.width || a.camera.height != b.camera.height }, of: pairs.count)
    var differingBytes = 0, totalBytes = 0, maxDelta = 0, differingImages = 0
    let imageStart = Date()
    for (w, m) in pairs {
        let file = try InstantGSScene.loadImageCHW(w.imagePath, resolution: written.resolution)
        guard let image = m.memoryImage else { throw InstantGSScene.Error.badFile("\(m.name): no memory image") }
        let held = InstantGSScene.atResolution((try image.load(), image.width, image.height), resolution: memory.resolution)
        guard file.width == held.width, file.height == held.height, file.bytes.count == held.bytes.count else {
            differingImages += 1
            continue
        }
        var differing = 0
        for (a, b) in zip(file.bytes, held.bytes) where a != b {
            differing += 1
            maxDelta = Swift.max(maxDelta, abs(Int(a) - Int(b)))
        }
        differingBytes += differing
        totalBytes += file.bytes.count
        if differing > 0 { differingImages += 1 }
    }
    report("image bytes", differingImages, of: pairs.count,
           String(format: " (%d of %d bytes differ, max |Δ| %d; decode + compare %.1f s)", differingBytes, totalBytes,
                  maxDelta, Date().timeIntervalSince(imageStart)))
    report("seed points", bits(written.points) == bits(memory.points) ? 0 : 1, of: 1, " — \(memory.points.count / 3) points")
    report("seed colours", bits(written.colors) == bits(memory.colors) ? 0 : 1, of: 1)
    report("radius", written.radius.bitPattern == memory.radius.bitPattern ? 0 : 1, of: 1,
           String(format: " — %.6f", memory.radius))
    log(String(format: "written scene: write + load %.1f s; in-memory scene %.2f s (images load when training asks)",
               writeSeconds, memorySeconds))
    if scratchDir == nil { try? FileManager.default.removeItem(at: dir) }

    if let exportDir {
        // An earlier export of the capture: its own BA, undistortion and MVS.
        let earlier = try InstantGSScene.load(directory: exportDir)
        let byName = Dictionary(uniqueKeysWithValues: earlier.views.map { ($0.name, $0) })
        var centres: [Float] = [], imageDiffs: [Double] = []
        for v in memory.views {
            guard let e = byName[v.name] else { continue }
            centres.append(simd_length(v.camera.center - e.camera.center))
            if imageDiffs.count < 8, let image = v.memoryImage {
                let a = try image.load(), b = try InstantGSScene.loadImageCHW(e.imagePath)
                if a.count == b.bytes.count {
                    imageDiffs.append(zip(a, b.bytes).reduce(0.0) { $0 + Double(abs(Int($1.0) - Int($1.1))) } / Double(a.count))
                }
            }
        }
        let sorted = centres.sorted()
        log(String(format: "earlier export %@: %d / %d views by name, %d vs %d seed points, radius %.4f vs %.4f; "
                   + "camera centres differ by median %.2e, max %.2e; first %d images mean |Δ| %.2f levels",
                   exportDir.lastPathComponent, centres.count, memory.views.count, earlier.points.count / 3,
                   memory.points.count / 3, earlier.radius, memory.radius,
                   sorted.isEmpty ? 0 : sorted[sorted.count / 2], sorted.last ?? 0, imageDiffs.count,
                   imageDiffs.isEmpty ? 0 : imageDiffs.reduce(0, +) / Double(imageDiffs.count)))
    }
    if !failures.isEmpty { throw InstantGSScene.Error.badFile("in-memory scene differs: \(failures.joined(separator: ", "))") }
    print("instantgs-capture-scene: the in-memory scene matches export-colmap + InstantGSScene.load "
          + "(\(memory.views.count) views, \(memory.points.count / 3) points)")
}
