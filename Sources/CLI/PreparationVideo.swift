// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// `splatelier preparation-video <dataset.valset> <output folder>`: runs the preparation before training and writes videos
// of what the app shows meanwhile (PreparationScene): preparation.mp4 with the stages as long as on a phone, and
// preparation-short.mp4 of 20 s. The events keep their order and, within a stage, their spacing.

import AVFoundation
import Capture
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
    func scaled(to length: Double) -> PreparationTimes {
        let s = length / total
        return PreparationTimes(idle: idle * s, reading: reading * s, comparing: comparing * s, adjusting: adjusting * s, depth: depth * s, seed: seed * s)
    }

    /// The events at their times in the video.
    func placed(_ events: [(time: Double, event: PreparationEvent)]) -> [(time: Double, event: PreparationEvent)] {
        func stage(_ e: PreparationEvent, _ now: Int) -> Int {
            switch e {
            case .started: return 0
            case .reading: return max(now, 1)
            case .kept: return max(now, 1)
            case .features, .compared: return max(now, 2)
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

private func writePreparationVideo(_ events: [(time: Double, event: PreparationEvent)], length: Double, to url: URL,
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
    let count = Int(length * 30)
    for f in 0..<count {
        let time = Double(f) / 30
        let start = Date()
        while next < events.count, events[next].time <= time {
            scene.receive(events[next].event)
            next += 1
        }
        scene.advance(to: time)
        cpu += Date().timeIntervalSince(start)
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
        }
        CVPixelBufferUnlockBaseAddress(buffer, [])
        while !input.isReadyForMoreMediaData { Thread.sleep(forTimeInterval: 0.002) }
        adaptor.append(buffer, withPresentationTime: CMTime(value: CMTimeValue(f), timescale: 30))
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
        let events = recorder.events, times = PreparationTimes(), short = PreparationTimes().scaled(to: 20)
        print("\(events.count) events")
        try writeCheck(events, frame: geometry.scene.frames[geometry.scene.frames.count / 3], to: folder.appendingPathComponent("check.png"))
        try writePreparationVideo(times.placed(events), length: times.total, to: folder.appendingPathComponent("preparation.mp4"), width: 720, height: 900)
        try writePreparationVideo(short.placed(events), length: short.total, to: folder.appendingPathComponent("preparation-short.mp4"), width: 720, height: 900)
    } catch {
        print("preparation-video failed: \(error)")
        exit(1)
    }
}
