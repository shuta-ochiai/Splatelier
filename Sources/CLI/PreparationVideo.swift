// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// `splatelier preparation-video <dataset.valset> <output folder>`: runs the preparation before training and writes videos
// of what the app shows meanwhile (PreparationScene): preparation.mp4 with the stages as long as on a phone,
// preparation-short.mp4 of 20 s and correction.mp4 of the pose correction alone. The events keep their order and, within a
// stage, their spacing. A caption tells the stage, how far the cameras moved and whether that is shown enlarged.

import AVFoundation
import Capture
import CoreText
import Foundation
import Metal
import MLX
import Trainer

/// Keeps the events with their times. `record` is called on the threads of the stages.
private final class PreparationRecorder: @unchecked Sendable {
    private let lock = NSLock(), start = Date()
    private var list: [(time: Double, event: PreparationEvent)] = []
    func record(_ event: PreparationEvent) {
        let t = Date().timeIntervalSince(start)
        lock.withLock { list.append((t, event)) }
    }
    var events: [(time: Double, event: PreparationEvent)] { lock.withLock { list } }
}

/// The stages' lengths in a video (s).
private struct PreparationTimes {
    var idle = 4.0, reading = 4.0, comparing = 54.0, adjusting = 16.0, depth = 14.0, seed = 5.0
    var total: Double { idle + reading + comparing + adjusting + depth + seed }
    /// 20 s; the correction keeps the time to be followed.
    static let short = PreparationTimes(idle: 1, reading: 1.5, comparing: 5.5, adjusting: 7, depth: 3, seed: 2)
    /// The correction, with the stages before it hurried through.
    static let correction = PreparationTimes(idle: 0.5, reading: 0.5, comparing: 3, adjusting: 11, depth: 0, seed: 0)

    /// The events at their times in the video.
    func placed(_ events: [(time: Double, event: PreparationEvent)]) -> [(time: Double, event: PreparationEvent)] {
        func stage(_ e: PreparationEvent, _ now: Int) -> Int {
            switch e {
            case .started: return 0
            case .reading: return max(now, 1)
            case .kept: return max(now, 1)
            case .features, .preparingModels, .compared: return max(now, 2)
            case .adjusted, .posesFinished: return max(now, 3)
            case .depth, .depthChecked: return max(now, 4)
            case .seed: return 5
            }
        }
        var stages: [Int] = [], now = 0
        for e in events {
            now = stage(e.event, now)
            stages.append(now)
        }
        let lengths: [Double] = [idle, reading, comparing, adjusting, depth, seed]
        var out: [(time: Double, event: PreparationEvent)] = [], begin = 0.0
        for (s, length) in lengths.enumerated() {
            let own = zip(events, stages).filter { $0.1 == s }.map(\.0)
            if let first = own.first?.time, let last = own.last?.time {
                for e in own {
                    // The seed is one event at its stage's start; the others fill nine tenths of theirs.
                    let part = last > first ? (e.time - first) / (last - first) * 0.9 : 0
                    out.append((begin + part * length, e.event))
                }
            }
            begin += length
        }
        return out
    }
}

private func caption(_ stage: PreparationScene.Stage) -> String {
    switch stage {
    case .waiting: return ""
    case .reading: return "Reading the photos"
    case .comparing: return "Matching the photos"
    case .adjusting: return "Correcting the camera positions"
    case .depth: return "Measuring depth"
    case .seed: return "Preparing to train"
    }
}

/// Writes `lines` centered at the bottom of a BGRA picture.
private func write(_ lines: [(text: String, size: CGFloat, color: CGColor)], on base: UnsafeMutableRawPointer, width: Int, height: Int, row: Int) {
    guard let c = CGContext(data: base, width: width, height: height, bitsPerComponent: 8, bytesPerRow: row, space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue) else { return }
    var y: CGFloat = 36
    for l in lines.reversed() {
        let font = CTFontCreateUIFontForLanguage(.emphasizedSystem, l.size, nil) ?? CTFontCreateWithName("Helvetica-Bold" as CFString, l.size, nil)
        let attributes = [kCTFontAttributeName: font, kCTForegroundColorAttributeName: l.color] as CFDictionary
        defer { y += l.size * 1.45 }
        guard let text = CFAttributedStringCreate(nil, l.text as CFString, attributes) else { continue }
        let line = CTLineCreateWithAttributedString(text), w = CTLineGetTypographicBounds(line, nil, nil, nil)
        c.setShadow(offset: .zero, blur: 8, color: CGColor(red: 0.05, green: 0.06, blue: 0.2, alpha: 1))
        c.textPosition = CGPoint(x: (CGFloat(width) - w) / 2, y: y)
        CTLineDraw(line, c)
    }
}

/// `from`: the time in the events at which the video begins.
private func writePreparationVideo(_ events: [(time: Double, event: PreparationEvent)], from: Double = 0, length: Double, to url: URL,
                                   width: Int, height: Int) throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw CocoaError(.featureUnsupported) }
    let scene = PreparationScene(), renderer = try PreparationRenderer(scene: scene, device: device)
    try? FileManager.default.removeItem(at: url)
    let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
    let settings: [String: Any] = [AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: width, AVVideoHeightKey: height,
                                   AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 5_000_000]]
    let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
    let attributes: [String: Any] = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                                     kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height]
    let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: attributes)
    writer.add(input)
    writer.startWriting()
    writer.startSession(atSourceTime: .zero)
    var next = 0, cpu = 0.0
    let count = Int(length * 30), skipped = Int(from * 30)
    var told: PreparationScene.Correction?
    for f in 0..<count {
        let time = Double(f) / 30
        let start = Date()
        while next < events.count, events[next].time <= time {
            scene.receive(events[next].event)
            next += 1
        }
        scene.advance(to: time)
        cpu += Date().timeIntervalSince(start)
        if scene.correction != told, let c = scene.correction {
            print(String(format: "%@ %.1f s: moves shown %dx; real: 90 %% under %.2f mm, largest %.2f mm", url.lastPathComponent,
                         time - from, c.factor, c.typical * 1000, c.largest * 1000))
        }
        told = scene.correction
        guard f >= skipped else { continue }
        guard let bytes = renderer.image(width: width, height: height, scale: 2), let pool = adaptor.pixelBufferPool else { continue }
        var made: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, pool, &made)
        guard let buffer = made else { continue }
        CVPixelBufferLockBaseAddress(buffer, [])
        let row = CVPixelBufferGetBytesPerRow(buffer)
        if let base = CVPixelBufferGetBaseAddress(buffer) {
            bytes.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
                for y in 0..<height { (base + y * row).copyMemory(from: raw.baseAddress! + y * width * 4, byteCount: width * 4) }
            }
            let moved = scene.correction.map { "Moved by up to \(Int($0.distance.value)) \($0.distance.unit.symbol)" } ?? ""
            write([(caption(scene.stage), 34, CGColor(red: 1, green: 1, blue: 1, alpha: 1)),
                   (moved, 28, CGColor(red: 1, green: 0.72, blue: 0.32, alpha: 1)),
                   (scene.correction?.enlarged == true ? "motion enlarged" : "", 20, CGColor(red: 0.69, green: 0.61, blue: 1, alpha: 1))], on: base, width: width, height: height, row: row)
        }
        CVPixelBufferUnlockBaseAddress(buffer, [])
        while !input.isReadyForMoreMediaData { Thread.sleep(forTimeInterval: 0.002) }
        adaptor.append(buffer, withPresentationTime: CMTime(value: CMTimeValue(f - skipped), timescale: 30))
    }
    input.markAsFinished()
    let done = DispatchSemaphore(value: 0)
    writer.finishWriting { done.signal() }
    done.wait()
    if let error = writer.error { throw error }
    print(String(format: "%@: %d frames; a frame takes %.2f ms to update and %.2f ms of GPU", url.lastPathComponent, count,
                 cpu / Double(count) * 1000, renderer.gpuSeconds / Double(count) * 1000))
}

/// A photo beside the seed points from the same camera: both must show the same thing the same way round.
private func writeCheck(_ events: [(time: Double, event: PreparationEvent)], frame: CapturedFrame, to url: URL) throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw CocoaError(.featureUnsupported) }
    let scene = PreparationScene(), renderer = try PreparationRenderer(scene: scene, device: device)
    for e in events { scene.receive(e.event) }
    for i in 0...300 { scene.advance(to: Double(i) / 30) }
    let w = frame.width / 2, h = frame.height / 2
    let half = SIMD2<Float>(Float(frame.width) / (2 * frame.intrinsics.fx), Float(frame.height) / (2 * frame.intrinsics.fy))
    let camera = PreparationCamera(viewmat: frame.viewmat, halfSize: half, sceneDepth: nil)
    guard let bytes = renderer.image(width: w, height: h, scale: 3, viewProjection: PreparationScene.viewProjection(of: camera)) else { return }
    let drawn = MLXArray(bytes, [h, w, 4])[0..., 0..., MLXArray([Int32(2), 1, 0])].asType(.float32) / 255
    let photo = frame.imageFloat[.stride(to: h * 2, by: 2), .stride(to: w * 2, by: 2)]
    try ImagePNG.write(MLX.concatenated([photo, drawn], axis: 1), to: url)
}

func runPreparationVideoCommand(args: [String]) {
    guard args.count == 4 else {
        print("usage: splatelier preparation-video <dataset.valset> <output folder>  (WIDE_LOOP_MODELS=<folder> as for train-capture)")
        exit(1)
    }
    let folder = URL(fileURLWithPath: args[3])
    let env = ProcessInfo.processInfo.environment
    do {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let scene = try CaptureDatasetStore.load(from: URL(fileURLWithPath: args[2]))
        let recorder = PreparationRecorder()
        // PREPARATION_PROGRESS=0: without the reports and videos, to compare the time and the poses (POSE_DUMP=<json>);
        // =only: with the reports, no videos
        let on = env["PREPARATION_PROGRESS"] != "0"
        let record: @Sendable (PreparationEvent) -> Void = { recorder.record($0) }
        let geometry = try CaptureTraining.prepareGeometry(
            scene: scene, progress: on ? record : nil, wideLoopModels: env["WIDE_LOOP_MODELS"].map { URL(fileURLWithPath: $0) },
            poseDumpURL: env["POSE_DUMP"].map { URL(fileURLWithPath: $0) })
        guard on, env["PREPARATION_PROGRESS"] != "only" else { return }
        let events = recorder.events, times = PreparationTimes(), short = PreparationTimes.short, step = PreparationTimes.correction
        print("\(events.count) events")
        try writeCheck(events, frame: geometry.scene.frames[geometry.scene.frames.count / 3], to: folder.appendingPathComponent("check.png"))
        func video(_ t: PreparationTimes, _ name: String, from: Double = 0) throws {
            try writePreparationVideo(t.placed(events), from: from, length: t.total, to: folder.appendingPathComponent(name), width: 720, height: 900)
        }
        try video(step, "correction.mp4", from: step.total - step.adjusting)
        try video(short, "preparation-short.mp4")
        try video(times, "preparation.mp4")
    } catch {
        print("preparation-video failed: \(error)")
        exit(1)
    }
}
