// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The moving picture of the whole processing (Capture's ProcessingRenderer) as a video:
//   splatelier processing-film record <dataset.valset> <folder>   prepares, trains and meshes a capture as the app does and
//       keeps what the display gets
//   splatelier processing-film draw <folder> <video.mp4>          film of what was kept, and the splats and the mesh from a
//       photo's camera (check_splats.png, check_mesh.png). SIZE=<width>x<height>, TITLES=0 (only printed, with their times),
//       PREPARE_SECONDS (of it, READ_SECONDS for reading the photos and MATCH_SECONDS for matching them), TRAIN_SECONDS,
//       MEASURE_SECONDS, BUILD_SECONDS and HOLD_SECONDS change it, MESH=0 ends it on the splats

import AVFoundation
import Capture
import Foundation
import Metal
import MLX
import Trainer

/// What the display got, on disk.
private struct FilmRecord: Codable {
    struct Event: Codable { var time: Double; var event: PreparationEvent }
    struct Snapshot: Codable { var iteration: Int, iterations: Int, count: Int, ancestors: Bool, continues: Bool }
    enum Meshing: Codable { case measured([Float], [PreparationPoint]); case built(file: String, end: Float, triangles: Int); case finished(file: String) }
    var preparation: [Event] = [], snapshots: [Snapshot] = [], meshing: [Meshing] = []
    var photoCamera: PreparationCamera?
}

private func save<T>(_ values: [T], _ url: URL) throws { try values.withUnsafeBytes { Data($0) }.write(to: url) }
private func load<T>(_ type: T.Type, _ url: URL) throws -> [T] {
    let data = try Data(contentsOf: url)
    return [T](unsafeUninitializedCapacity: data.count / MemoryLayout<T>.stride) { out, n in
        n = data.copyBytes(to: UnsafeMutableRawBufferPointer(out)) / MemoryLayout<T>.stride
    }
}
private func save(_ m: TriangleMesh, _ base: URL) throws {
    try save(m.positions, base.appendingPathExtension("p")); try save(m.normals, base.appendingPathExtension("n"))
    try save(m.colors, base.appendingPathExtension("c")); try save(m.indices, base.appendingPathExtension("i"))
}
private func loadMesh(_ base: URL) throws -> TriangleMesh {
    TriangleMesh(positions: try load(SIMD3<Float>.self, base.appendingPathExtension("p")), normals: try load(SIMD3<Float>.self, base.appendingPathExtension("n")),
                 colors: try load(SIMD3<Float>.self, base.appendingPathExtension("c")), indices: try load(UInt32.self, base.appendingPathExtension("i")))
}

/// Writes the copies of the splats as they come.
private final class Snapshots: @unchecked Sendable {
    private let queue = DispatchQueue(label: "film.snapshots"), folder: URL
    private var list: [FilmRecord.Snapshot] = []
    init(_ folder: URL) { self.folder = folder }
    func add(_ s: InstantGSSplatSnapshot) {
        queue.async { [self] in
            let k = list.count
            list.append(.init(iteration: s.iteration, iterations: s.iterations, count: s.count, ancestors: s.ancestors != nil, continues: s.continues))
            try? Data(bytes: s.splats.contents(), count: s.splats.length).write(to: folder.appendingPathComponent("splats\(k)"))
            if let a = s.ancestors { try? Data(bytes: a.contents(), count: s.count * 4).write(to: folder.appendingPathComponent("ancestors\(k)")) }
        }
    }
    func finish() -> [FilmRecord.Snapshot] { queue.sync { list } }
}

private func recordFilm(_ dataset: URL, _ folder: URL) throws {
    let env = ProcessInfo.processInfo.environment
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    var record = FilmRecord()
    let recorder = PreparationRecorder()
    let geometry = try CaptureTraining.prepareGeometry(
        scene: try CaptureDatasetStore.load(from: dataset), progress: { recorder.record($0) },
        wideLoopModels: env["WIDE_LOOP_MODELS"].map { URL(fileURLWithPath: $0) }, log: { _ in })
    record.preparation = recorder.events.map { .init(time: $0.time, event: $0.event) }
    let frame = geometry.scene.frames[geometry.scene.frames.count / 3]
    record.photoCamera = PreparationCamera(viewmat: frame.viewmat, halfSize: SIMD2<Float>(Float(frame.width) / (2 * frame.intrinsics.fx), Float(frame.height) / (2 * frame.intrinsics.fy)), sceneDepth: nil)
    try ImagePNG.write(frame.imageFloat[.stride(by: 2), .stride(by: 2)], to: folder.appendingPathComponent("photo.png"))
    let (options, variant) = CaptureTraining.AppPreset.instantGS()
    let kept = Snapshots(folder)
    let result = try CaptureTraining.train(geometry: geometry, options: options, variant: variant, outputPLY: folder.appendingPathComponent("film.ply"),
                                           splats: InstantGSSplatStream { kept.add($0) })
    record.snapshots = kept.finish()

    // The orbit's subject, as the display has it at that point
    let scene = PreparationScene()
    for e in record.preparation { scene.receive(e.event) }
    scene.advance(to: 0.1)
    if let source = result.meshSource {
        let preset = CaptureTraining.AppPreset.MeshPreset.finest
        var depth = GaussianOpacityField.DepthParameters(profile: .stochasticSolid), events: [MeshingEvent] = []
        depth.maxViews = preset.maxDepthViews
        MLX.Memory.clearCache()
        _ = try CaptureMeshing.reconstruct(model: source.model, cameras: source.cameras, shDegree: source.shDegree, finish: source.finish,
                                           parameters: preset.parameters, depth: depth, progress: MeshingReporter(subject: scene.subject, range: scene.range) { events.append($0) })
        for (k, e) in events.enumerated() {
            let base = "mesh\(k)"
            switch e {
            case .started: continue
            case .measured(let v, let p): record.meshing.append(.measured(v, p))
            case .built(let m, let end, let n):
                try save(m, folder.appendingPathComponent(base))
                record.meshing.append(.built(file: base, end: end, triangles: n))
            case .finished(let m):
                try save(m, folder.appendingPathComponent(base))
                record.meshing.append(.finished(file: base))
            }
        }
    }
    let encoder = PropertyListEncoder()
    encoder.outputFormat = .binary
    try encoder.encode(record).write(to: folder.appendingPathComponent("record.plist"))
}

/// Writes BGRA pictures as a video of 30 pictures a second.
private final class FilmWriter {
    let writer: AVAssetWriter, input: AVAssetWriterInput, adaptor: AVAssetWriterInputPixelBufferAdaptor, width: Int, height: Int
    private var count = 0
    init(_ url: URL, width: Int, height: Int) throws {
        try? FileManager.default.removeItem(at: url)
        (self.width, self.height) = (width, height)
        writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: width, AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 9_000_000]])
        adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height])
        writer.add(input)
        writer.startWriting()
        writer.startSession(atSourceTime: .zero)
    }
    func add(_ bytes: [UInt8], title: String, detail: String) {
        var made: CVPixelBuffer?
        guard let pool = adaptor.pixelBufferPool, CVPixelBufferPoolCreatePixelBuffer(nil, pool, &made) == 0, let buffer = made else { return }
        CVPixelBufferLockBaseAddress(buffer, [])
        let row = CVPixelBufferGetBytesPerRow(buffer)
        if let base = CVPixelBufferGetBaseAddress(buffer) {
            bytes.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
                for y in 0..<height { (base + y * row).copyMemory(from: raw.baseAddress! + y * width * 4, byteCount: width * 4) }
            }
            writeCaption([(title, 34, CGColor(red: 1, green: 1, blue: 1, alpha: 1)), (detail, 24, CGColor(red: 0.75, green: 0.78, blue: 0.95, alpha: 1))],
                         on: base, width: width, height: height, row: row)
        }
        CVPixelBufferUnlockBaseAddress(buffer, [])
        while !input.isReadyForMoreMediaData { Thread.sleep(forTimeInterval: 0.002) }
        adaptor.append(buffer, withPresentationTime: CMTime(value: CMTimeValue(count), timescale: 30))
        count += 1
    }
    func finish() throws {
        input.markAsFinished()
        let done = DispatchSemaphore(value: 0)
        writer.finishWriting { done.signal() }
        done.wait()
        if let error = writer.error { throw error }
    }
}

private func number(_ n: Int) -> String { n.formatted(.number.locale(Locale(identifier: "en_US"))) }

private func drawFilm(_ folder: URL, _ url: URL) throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw CocoaError(.featureUnsupported) }
    let record = try PropertyListDecoder().decode(FilmRecord.self, from: Data(contentsOf: folder.appendingPathComponent("record.plist")))
    let env = ProcessInfo.processInfo.environment
    func seconds(_ name: String, _ usual: Double) -> Double { env[name].flatMap { Double($0) } ?? usual }
    // The reading of the photos, over almost at once when everything is sped up alike, and the matching can be given their own time.
    let preparing = seconds("PREPARE_SECONDS", 13), reading = seconds("READ_SECONDS", preparing * 1.2 / 13)
    let matching = seconds("MATCH_SECONDS", (preparing - reading) * 3 / 11.8), pace = (preparing - reading - matching) / 8.8
    let times = PreparationTimes(idle: min(0.4, reading / 3), reading: reading - min(0.4, reading / 3), comparing: matching, adjusting: 4.8 * pace, depth: 2 * pace, seed: 2 * pace)
    let prepared = times.total, trained = prepared + seconds("TRAIN_SECONDS", 12)
    let measuring = seconds("MEASURE_SECONDS", 3), building = seconds("BUILD_SECONDS", 4.5), hold = seconds("HOLD_SECONDS", 6)
    // FROM=<s>: the first second of the film that is drawn, to look at a part
    let from = seconds("FROM", 0), size = (env["SIZE"] ?? "720x900").split(separator: "x").compactMap { Int($0) }
    guard size.count == 2, size.allSatisfy({ $0 > 0 && $0 % 2 == 0 }) else { throw CocoaError(.formatting) }
    let (width, height) = (size[0], size[1]), showsTitles = env["TITLES"] != "0"
    let scene = PreparationScene(), renderer = try ProcessingRenderer(scene: ProcessingScene(preparation: scene, device: device))

    var steps: [(time: Double, run: () throws -> Void)] = []
    for e in times.placed(record.preparation.map { ($0.time, $0.event) }) { steps.append((e.time, { scene.receive(e.event) })) }
    let last = Double(record.snapshots.last?.iteration ?? 1), each = (trained - prepared) / Double(max(1, record.snapshots.count))
    for (k, s) in record.snapshots.enumerated() {
        steps.append((prepared + (trained - prepared - each) * Double(s.iteration) / last, {
            func buffer(_ name: String) throws -> MTLBuffer? {
                let d = try Data(contentsOf: folder.appendingPathComponent(name))
                return d.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared) }
            }
            guard let splats = try buffer("splats\(k)") else { return }
            renderer.show(InstantGSSplatSnapshot(iteration: s.iteration, iterations: s.iterations, count: s.count, splats: splats,
                                                 ancestors: s.ancestors ? try buffer("ancestors\(k)") : nil, continues: s.continues),
                          within: Float(each))
        }))
    }
    // MESH=0: as an app without the mesh, which ends on the splats
    let meshing = env["MESH"] == "0" ? [] : record.meshing
    var end = trained + (meshing.isEmpty ? 5 : 0.6)
    let measured = meshing.filter { if case .measured = $0 { true } else { false } }.count
    let whole = PreparationScene()
    for e in record.preparation { whole.receive(e.event) }
    whole.advance(to: 0.1)
    let subject = whole.subject
    // Only the slabs through what is shown take time in the film.
    func isShown(_ m: FilmRecord.Meshing) throws -> Bool {
        guard case .built(let f, let end, _) = m, end > subject.z - 0.8 * subject.w * whole.range else { return false }
        return try !load(UInt32.self, folder.appendingPathComponent(f).appendingPathExtension("i")).isEmpty
    }
    let built = try meshing.filter(isShown).count
    for m in meshing {
        switch m {
        case .measured(let v, let p): steps.append((end, { renderer.receive(.measured(viewmat: v, points: p)) })); end += measuring / Double(measured)
        case .built(let f, let z, let n): steps.append((end, { try renderer.receive(.built(piece: loadMesh(folder.appendingPathComponent(f)), end: z, triangles: n)) })); if try isShown(m) { end += building / Double(max(1, built)) }
        case .finished(let f): steps.append((end + 0.5, { try renderer.receive(.finished(loadMesh(folder.appendingPathComponent(f)))) })); end += 0.5 + hold
        }
    }
    let film = try FilmWriter(url, width: width, height: height)
    var lastTitle = ""
    var next = 0, frames = 0, gpu = [0.0, 0.0, 0.0], drawn = [0, 0, 0], most = (splats: 0, mesh: 0, drawn: 0), checked = false
    func check(_ name: String) throws {
        guard let camera = record.photoCamera else { return }
        let w = 960, h = Int(Float(w) * camera.halfSize.y / camera.halfSize.x)
        guard let bytes = renderer.image(for: .init(viewport: SIMD2<Float>(Float(w), Float(h)), scale: 2, viewProjection: PreparationScene.viewProjection(of: camera))) else { return }
        try ImagePNG.write(MLXArray(bytes, [h, w, 4])[0..., 0..., MLXArray([Int32(2), 1, 0])].asType(.float32) / 255, to: url.deletingLastPathComponent().appendingPathComponent(name))
    }
    for f in 0..<Int(end * 30) {
        let time = Double(f) / 30
        while next < steps.count, steps[next].time <= time { try steps[next].run(); next += 1 }
        renderer.advance(to: time)
        if time >= trained + 0.55, !checked { try check("check_splats.png"); checked = true }
        guard time >= from else { continue }
        let part = time < prepared ? 0 : renderer.mesh == nil ? 1 : 2, was = renderer.gpuSeconds
        guard let bytes = renderer.image(for: .init(viewport: SIMD2<Float>(Float(width), Float(height)), scale: 2)) else { continue }
        gpu[part] += renderer.gpuSeconds - was
        drawn[part] += 1
        most = (max(most.splats, renderer.splats.bytes), max(most.mesh, renderer.mesh?.bytes ?? 0), max(most.drawn, renderer.splats.drawn))
        var title = caption(scene.stage), detail = ""
        if let mesh = renderer.mesh {
            title = mesh.finishing ? "The finished mesh" : mesh.hasSurface ? "Building the mesh" : "Measuring the surface"
            detail = mesh.triangles > 0 ? "\(number(mesh.triangles)) triangles" : ""
        } else if renderer.splats.count > 0 {
            title = meshing.isEmpty && time > trained ? "The finished splats" : "Training the splats"
            detail = "\(number(renderer.splats.count)) splats · step \(number(renderer.splats.iteration)) of \(number(record.snapshots.last?.iterations ?? 0))"
        }
        if title != lastTitle { print(String(format: "title %.3f ", time - from) + title) }
        lastTitle = title
        film.add(bytes, title: showsTitles ? title : "", detail: showsTitles ? detail : "")
        frames += 1
    }
    try film.finish()
    if renderer.mesh != nil { try check("check_mesh.png") }
    print(String(format: "%d frames; training from %.1f s, mesh from %.1f s, end %.1f s; shown %.2f x the radius", frames, prepared, trained + 0.6, end, whole.range))
    for (i, name) in ["preparation", "training", "mesh"].enumerated() { print(String(format: "GPU a frame, %@: %.2f ms", name, 1000 * gpu[i] / Double(max(1, drawn[i])))) }
    print(String(format: "splats: up to %d drawn, %.1f MB; preparing a copy %.1f ms, sorting a frame %.2f ms; mesh display %.1f MB", most.drawn, Double(most.splats) / 1e6,
                 1000 * renderer.splats.prepareSeconds / Double(max(1, record.snapshots.count)), 1000 * renderer.splats.sortSeconds / Double(max(1, drawn[1])), Double(most.mesh) / 1e6))
}

func runProcessingFilmCommand(args: [String]) {
    guard args.count == 5, ["record", "draw"].contains(args[2]) else {
        print("usage: splatelier processing-film record <dataset.valset> <folder> | draw <folder> <video.mp4>")
        exit(1)
    }
    do {
        let a = URL(fileURLWithPath: args[3]), b = URL(fileURLWithPath: args[4])
        if args[2] == "record" { try recordFilm(a, b) } else { try drawFilm(a, b) }
    } catch {
        print("processing-film failed: \(error)")
        exit(1)
    }
}
