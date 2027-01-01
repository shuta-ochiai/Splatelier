// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The splats of a running InstantGS training for a display that draws them itself (Capture's SplatScene; not upstream):
// every few steps a compact copy, and for each splat the one of the copy before that it comes from, so that the display
// can show it grow, move and split in between.

import Foundation
import Metal

/// The splats after a training step, in the capture's world.
public struct InstantGSSplatSnapshot: @unchecked Sendable {
    /// A splat as `igs_display_splats` writes it (32 bytes).
    public struct Splat {
        public var x: Float, y: Float, z: Float
        /// r | g << 8 | b << 16 | opacity << 24, without the view-dependent part.
        public var color: UInt32
        public var logScale: (Float16, Float16, Float16)
        var unused: Float16
        /// w, x, y, z × 32767.
        public var rotation: (Int16, Int16, Int16, Int16)
        public var position: SIMD3<Float> { SIMD3<Float>(x, y, z) }
        public var opacity: Float { Float(color >> 24) / 255 }
    }

    public let iteration: Int, iterations: Int
    public let count: Int
    /// `count` × `Splat`.
    public let splats: MTLBuffer
    /// `count` × UInt32: the splat of the snapshot before that each one is, or was split from. nil: the same index.
    public let ancestors: MTLBuffer?
    /// False: no relation to the snapshot before (the first one, or training went back).
    public let continues: Bool

    public init(iteration: Int, iterations: Int, count: Int, splats: MTLBuffer, ancestors: MTLBuffer?, continues: Bool) {
        (self.iteration, self.iterations, self.count) = (iteration, iterations, count)
        (self.splats, self.ancestors, self.continues) = (splats, ancestors, continues)
    }

    /// The same where the one before did not arrive.
    public var unrelated: InstantGSSplatSnapshot {
        InstantGSSplatSnapshot(iteration: iteration, iterations: iterations, count: count, splats: splats, ancestors: nil, continues: false)
    }
}

/// Copies the splats every `every` steps. Training is not changed: the copy is a command buffer of its own behind the last
/// step's, which only reads the parameters, and nothing waits for it. `onSnapshot` is called on a Metal thread.
public final class InstantGSSplatStream {
    private let every: Int?
    private let onSnapshot: @Sendable (InstantGSSplatSnapshot) -> Void
    private var iterations = 1, interval = 1, last = 0
    private var lineage: MTLBuffer?
    private var continues = false
    private var failure: String?
    private let times = Times()
    /// Snapshots taken and what they and the lineage took of the training thread (s).
    public private(set) var taken = 0
    public private(set) var hostSeconds = 0.0
    /// GPU time of the copies (s).
    public var gpuSeconds: Double { times.seconds }

    private final class Times: @unchecked Sendable {
        private let lock = NSLock()
        private var sum = 0.0, isBroken = false
        func add(_ s: Double) { lock.withLock { sum += s } }
        var seconds: Double { lock.withLock { sum } }
        /// Whether the copy before came through; notes it for this one.
        func follows(_ completed: Bool) -> Bool {
            lock.withLock {
                defer { isBroken = !completed }
                return !isBroken
            }
        }
    }

    /// `every`: steps between two copies; nil: 40 copies in all.
    public init(every: Int? = nil, onSnapshot: @escaping @Sendable (InstantGSSplatSnapshot) -> Void) {
        (self.every, self.onSnapshot) = (every, onSnapshot)
    }

    /// Before the first step: follows the splats through the density events from here on.
    func attach(to trainer: InstantGSTrainer) {
        iterations = trainer.options.iterations
        interval = every ?? Swift.max(1, iterations / 40)
        trainer.storage.onGather = { [weak self] storage, indices, count, sources in
            self?.follow(storage, indices, count, sources)
        }
        trainer.storage.onRestore = { [weak self] in self?.start() }
    }

    /// The next copy has no relation to the one before.
    private func start() { (lineage, continues) = (nil, false) }

    private func follow(_ s: InstantGSStorage, _ indices: MTLBuffer, _ count: Int, _ sources: ShRestSources) {
        guard continues, failure == nil else { return }
        let start = Date()
        defer { hostSeconds += Date().timeIntervalSince(start) }
        struct Args { var count: UInt32, hasPrevious: UInt32, appendStart: UInt64, cloneCount: UInt64 }
        var args = Args(count: UInt32(count), hasPrevious: lineage == nil ? 0 : 1, appendStart: UInt64(sources.appendStart),
                        cloneCount: UInt64(sources.cloneCount))
        do {
            let pipeline = try s.dev.pipeline("igs_display_lineage")
            guard let out = s.dev.device.makeBuffer(length: Swift.max(4, count * 4), options: .storageModeShared) else {
                (lineage, continues) = (nil, false)
                return
            }
            s.compute { enc in
                enc.setBuffer(indices, offset: 0, index: 0)
                enc.setBuffer(sources.cloneSources ?? indices, offset: 0, index: 1)
                enc.setBuffer(sources.splitParents ?? indices, offset: 0, index: 2)
                enc.setBuffer(lineage ?? indices, offset: 0, index: 3)
                enc.setBytes(&args, length: MemoryLayout<Args>.stride, index: 4)
                enc.setBuffer(out, offset: 0, index: 5)
                enc.dispatch(pipeline, groups: igsBlocks(count, 256), threads: 256)
            }
            lineage = out
        } catch { failure = "\(error)" }
    }

    /// Takes a copy when one is due (`finished`: in any case).
    func afterStep(_ trainer: InstantGSTrainer, iteration: Int, finished: Bool = false) {
        guard failure == nil, trainer.storage.count > 0,
              finished || last == 0 || iteration >= last + interval else { return }
        let start = Date(), storage = trainer.storage, count = storage.count
        defer { hostSeconds += Date().timeIntervalSince(start) }
        storage.flush()
        let scene = storage.sceneBuffers
        guard let pipeline = try? storage.dev.pipeline("igs_display_splats"),
              let out = storage.dev.device.makeBuffer(length: count * MemoryLayout<InstantGSSplatSnapshot.Splat>.stride,
                                                      options: .storageModeShared),
              let commands = storage.dev.queue.makeCommandBuffer(), let enc = commands.makeComputeCommandEncoder() else { return }
        for (i, b) in [scene.xyz, scene.scales, scene.rotations, scene.opacities, scene.dc].enumerated() {
            enc.setBuffer(b, offset: 0, index: i)
        }
        var args = SIMD2<UInt32>(UInt32(count), 1)
        enc.setBytes(&args, length: 8, index: 5)
        enc.setBuffer(out, offset: 0, index: 6)
        enc.setComputePipelineState(pipeline)
        enc.dispatchThreadgroups(MTLSize(width: igsBlocks(count, 256), height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
        let snapshot = InstantGSSplatSnapshot(iteration: iteration, iterations: iterations, count: count, splats: out,
                                              ancestors: lineage, continues: continues)
        let onSnapshot = onSnapshot, times = times
        commands.addCompletedHandler { c in
            times.add(c.gpuEndTime - c.gpuStartTime)
            let completed = c.status == .completed, follows = times.follows(completed)
            if completed { onSnapshot(follows ? snapshot : snapshot.unrelated) }
        }
        commands.commit()
        (lineage, continues, last) = (nil, true, iteration)
        taken += 1
    }

    /// The end-of-training log line.
    func summary(trainSeconds: Double) -> String {
        String(format: "[InstantGS] splats for the display: %d copies, %.1f ms of the training thread and %.1f ms of the GPU in all "
               + "(training %.2f s)%@", taken, 1000 * hostSeconds, 1000 * gpuSeconds, trainSeconds, failure.map { "; ended: \($0)" } ?? "")
    }
}
