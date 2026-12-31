// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Going on after an aborted command buffer (`InstantGSRecovery`), with injected aborts: the work of the chosen command
// buffer is spoilt while the ones behind it run, and before the restore every buffer that training writes is filled with
// random bytes. The restore has to give the snapshot's state bit for bit; the finished models can only be compared by
// their pictures, as the order of the GPU's atomic float sums makes every training a little different.

import Foundation
import Metal
import Testing
@testable import Trainer

/// The app variant with everything that keeps state between the iterations, on `previewScene`.
private struct RecoveryRun {
    /// PSNR of the finished model's pictures over the training views.
    var psnr = 0.0
    var count = 0
    var aborts: [InstantGSRecovery.Abort] = []
    var snapshots = 0
    var log: [String] = []
}

/// A trainer with the app variant on `previewScene`: structure events at 20, 40 and 60 (the last frees the downscaled
/// images), geometry and gains from 30, neighbours from 60, the EMA from 75.
func recoveryTrainer(lean: Bool = true) throws -> (trainer: InstantGSTrainer, terms: InstantGSVariantTerms) {
    let scene = previewScene()
    let options = previewOptions()
    let trainer = try InstantGSTrainer(scene: scene, options: options, leanMemory: lean)
    let (w, h) = (240, 180)
    let depth = DepthTarget(width: w, height: h, depth: [Float](repeating: 2.5, count: w * h),
                            intrinsics: Intrinsics(fx: 225, fy: 225, cx: 120, cy: 90))
    let targets = Dictionary(uniqueKeysWithValues: scene.views.indices.map { ($0, depth) })
    let terms = try InstantGSVariantTerms(
        attaching: .app(geometry: GeometryRegularization(mvsTruncation: 0.08)), to: trainer, scene: scene, options: options,
        depthTargets: InstantGSDepthTargets(targets), tileSize: 16, log: { _ in })
    return (trainer, terms)
}

private func train(_ points: String = "", code: Int = 14, recovery: Bool = true) throws -> RecoveryRun {
    let (trainer, _) = try recoveryTrainer()
    if recovery { trainer.recovery = try InstantGSRecovery() }
    trainer.dev.commandErrors.injections.points = InstantGSAbortInjection.parse(points).map {
        var point = $0
        point.lowLevelCode = code
        return point
    }
    defer { trainer.dev.commandErrors.injections.points = [] }
    var run = RecoveryRun()
    try trainer.train(log: { run.log.append($0) })
    #expect(trainer.dev.commandErrors.injections.points.allSatisfy { $0.times == 0 })
    run.psnr = try psnr(trainer)
    run.count = trainer.storage.count
    run.aborts = trainer.recovery?.aborts ?? []
    run.snapshots = trainer.recovery?.snapshots ?? 0
    return run
}

private func psnr(_ trainer: InstantGSTrainer) throws -> Double {
    try trainer.synchronize()
    let renderer = InstantGSRenderer(extent: trainer.scene.radius)
    renderer.nearPlane = trainer.nearPlane
    var scene = trainer.storage.sceneBuffers
    scene.degree = trainer.activeSHDegree
    var sum = 0.0, n = 0
    for view in trainer.scene.views {
        for (a, b) in zip(try renderer.render(scene, camera: view.camera), try view.memoryImage!.load()) {
            sum += (Double(a) - Double(b)) * (Double(a) - Double(b))
            n += 1
        }
    }
    return 10 * log10(255 * 255 * Double(n) / sum)
}

/// Everything that lives from one iteration to the next, as the snapshot takes it.
private func liveState(_ trainer: InstantGSTrainer, _ terms: InstantGSVariantTerms) throws -> [String: Data] {
    try trainer.settle()
    let s = trainer.storage
    var state: [String: Data] = [:]
    for t in InstantGSStorage.Tensor.allCases where s.defined(t) {
        state["\(t)"] = Data(bytes: s.buffer(t).contents(), count: s.liveBytes(t))
    }
    for (i, buffer) in trainer.stateBuffers.enumerated() where !s.tensors.contains(where: { $0 === buffer }) {
        state["other \(i - s.tensors.compactMap { $0 }.count)"] = Data(bytes: buffer.contents(), count: buffer.length)
    }
    let trackers = [trainer.pairReplay.single, trainer.pairReplay.batch].map { t in
        "\([t.dueCount, Int(t.head), Int(t.tail), Int(t.capRun), t.tilesValid, t.tilesSeeding, Int(t.seedsAtSize), Int(t.calls)])"
            + "\([t.ratioMax, t.sizeRatioMax]) \(t.slots.map { "\($0.readyAt) \($0.cap) \($0.call) \($0.pending) \($0.due)" })"
    }
    let host = "\([s.capacity, s.count, s.probeSlotsUsed, s.momentsZeroedStep]) \(s.probes) \(trackers) "
        + "\(trainer.activeSHDegree) \(trainer.nextSequence) \(trainer.replayLog.keys.sorted()) \(trainer.entropy.lastSlot) "
        + "\(trainer.pairReplay.trainingSlots.map { "\($0.idx) \($0.call)" }) \(trainer.pairReplay.replayTraining) "
        + "\(trainer.ema.map { [$0.count, $0.steps, $0.baseStep] } ?? []) \(terms.viewGains?.fittedDraws ?? -1) "
        + "\(terms.regularizer?.steps ?? -1) \(terms.regularizer?.multiView?.pairs ?? -1)"
    state["host"] = Data(host.utf8)
    return state
}

/// One at a time: they share the GPU device and its injected aborts.
@Suite(.serialized, .instantGSDevice)
struct InstantGSRecoveryTests {
    @Test func theSnapshotFileGivesBackWhatItTook() throws {
        let file = try InstantGSSnapshotFile()
        for _ in 0..<2 {
            file.rewind()
            let a = (0..<100_003).map { UInt8(truncatingIfNeeded: $0 &* 31 &+ 7) }, zeros = [UInt8](repeating: 0, count: 50_000)
            var late = zeros
            late[49_999] = 1
            let pieces = try [a, zeros, late, []].map { bytes in
                try bytes.withUnsafeBytes { try file.write($0.baseAddress ?? UnsafeRawPointer(bitPattern: 16)!, bytes: $0.count) }
            }
            #expect(pieces.map(\.zero) == [false, true, false, true])
            for (piece, bytes) in zip(pieces, [a, zeros, late, []]) {
                var back = [UInt8](repeating: 0xff, count: bytes.count + 100)
                try back.withUnsafeMutableBytes { try file.read(piece, into: $0.baseAddress!, length: $0.count) }
                #expect(back == bytes + [UInt8](repeating: 0, count: 100))
            }
        }
    }

    /// From the state after several iterations over the next ones, their events included, and back.
    @Test(arguments: [1, 7, 19, 29, 39, 58, 61, 74, 80])
    func theRestoreGivesTheSnapshotsState(iteration: Int) throws {
        let (trainer, terms) = try recoveryTrainer()
        func run(_ iterations: Range<Int>) throws {
            for i in iterations {
                try trainer.trainStep(i)
                if trainer.schedule.densityEvents[i] != nil { try trainer.densifyAndPrune(i) }
            }
        }
        try run(1..<iteration)
        let before = try liveState(trainer, terms)
        let restore = try trainer.saveState(to: InstantGSSnapshotFile())
        for _ in 0..<2 {
            // Stops short of 60, which frees images that these iterations need: training has a snapshot right there.
            try run(iteration..<Swift.min(iteration + 13, iteration < 60 ? 60 : 100))
            try trainer.settle()
            for buffer in trainer.stateBuffers + Array(trainer.workBuffers.values) {
                arc4random_buf(buffer.contents(), buffer.length)
            }
            try restore()
            let after = try liveState(trainer, terms)
            #expect(after.keys.sorted() == before.keys.sorted())
            #expect(after.filter { before[$0.key] != $0.value }.keys.sorted() == [])
            #expect(trainer.workBuffers.keys.filter { !$0.hasPrefix("InstantGSViewGains") } == [])
        }
    }

    /// The scaled schedule: see `recoveryTrainer`.
    @Test func endsLikeAnUndisturbedTraining() throws {
        let plain = try (0..<3).map { _ in try train(recovery: false) }
        let undisturbed = try train()
        #expect(plain.allSatisfy { $0.count > 0 && $0.snapshots == 0 })
        #expect(undisturbed.aborts.isEmpty && undisturbed.snapshots >= 2)
        print("recovery: undisturbed", (plain + [undisturbed]).map { "\($0.count) \($0.psnr)" })
        for points in ["photo step@1", "pair count@1", "photo step@2", "photo step@25", "geometry@30", "geometry@45", "geometry@61",
                       "density event@20", "density event@24", "density event@60", "photo step@60", "photo step@61",
                       "photo step@76", "photo step@99", "EMA@100",
                       "photo step@10x3,geometry@50,density event@40,photo step@99x2"] {
            let run = try train(points)
            print("recovery:", points, run.count, run.psnr, run.aborts.map(\.repeated), run.snapshots)
            #expect(abs(run.psnr - plain.map(\.psnr).reduce(0, +) / 3) < 1, "\(points)")
            let expected = InstantGSAbortInjection.parse(points).map(\.times).reduce(0, +)
            #expect(run.aborts.count == expected, "\(points)")
            #expect(run.log.filter { $0.contains("GPU abort") }.count == expected, "\(points)")
        }
    }

    @Test func givesUpWhenItKeepsComingBack() throws {
        #expect(throws: InstantGSCommandFailure.self) { try train("photo step@12x50") }
        // Too long twice: the same work would be too long again.
        #expect(try train("photo step@12", code: 2).aborts.count == 1)
        #expect(throws: InstantGSCommandFailure.self) { try train("photo step@12x2", code: 2) }
    }

    @Test func otherErrorsEndTheTraining() throws {
        // A page fault, no memory, shut out, in the background.
        for code in [11, 8, 4, 6] {
            #expect(throws: InstantGSCommandFailure.self) { try train("photo step@12", code: code) }
        }
        #expect(throws: InstantGSCommandFailure.self) { try train("photo step@12", recovery: false) }
    }
}
