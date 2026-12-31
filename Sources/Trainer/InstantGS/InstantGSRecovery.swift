// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Going on after the system aborted a command buffer of the training (not upstream; `InstantGSGPUAbort`).
//
// Metal does not say what an aborted command buffer has written, nor what the ones queued behind it made of that. So
// nothing that was on the GPU then is kept: training goes back to a snapshot and does the iterations since again. A
// snapshot is taken between two iterations once every command buffer so far has ended without an error, and lies in a
// file, where no command buffer reaches it. It holds everything that lives from one iteration to the next: the
// storage's tensors, the EMA residuals, the entropy counters, the pair capacities, the variant's gains and turns and
// the host's counts. Everything else is work space that each draw or event fills before it reads it; it is dropped, as
// are the cached tile orders (they only say in which order tiles are drawn).

import Foundation
import Metal

/// A part of a training variant with buffers or counts of its own.
protocol InstantGSTrainingPart: AnyObject {
    /// Copies what lives from one iteration to the next (the GPU idle); the returned closure puts it back and drops the
    /// work buffers.
    func save() -> () -> Void
    /// The buffers `save` copies, and the ones that hold nothing from one use to the next (for the test hooks).
    var stateBuffers: [MTLBuffer] { get }
    var workBuffers: [String: MTLBuffer] { get }
}

/// What the loop does next: the iteration's step, or its density event when the step is done.
struct InstantGSTrainingPosition: Equatable {
    var iteration: Int
    var stepDone = false
}

/// The snapshot's file, in the temporary folder and already unlinked: it goes with the process.
final class InstantGSSnapshotFile {
    struct Piece {
        var offset: Int
        var bytes: Int
        /// All zeros, not in the file (fresh moments and statistics).
        var zero: Bool
    }
    private let descriptor: Int32
    private(set) var size = 0
    private static let chunk = 4 << 20
    private static let page = 16384

    init() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("instantgs-\(UUID().uuidString)")
        descriptor = open(url.path, O_RDWR | O_CREAT | O_EXCL, 0o600)
        guard descriptor >= 0 else { throw Self.error() }
        unlink(url.path)
        // Its pages are not worth keeping in memory: they are read back once, if ever.
        _ = fcntl(descriptor, F_NOCACHE, 1)
    }

    deinit { close(descriptor) }

    private static func error() -> Error { NSError(domain: NSPOSIXErrorDomain, code: Int(errno)) }

    /// The next `write` goes to the start, over what is there.
    func rewind() { size = 0 }

    func write(_ source: UnsafeRawPointer, bytes: Int) throws -> Piece {
        let piece = Piece(offset: size, bytes: bytes, zero: Self.isZero(source, bytes))
        guard !piece.zero else { return piece }
        var done = 0
        while done < bytes {
            let n = pwrite(descriptor, source + done, Swift.min(Self.chunk, bytes - done), off_t(size + done))
            guard n > 0 else { throw Self.error() }
            done += n
        }
        size += (bytes + Self.page - 1) / Self.page * Self.page
        return piece
    }

    /// The piece at the start of `length` bytes, zeros behind it.
    func read(_ piece: Piece, into destination: UnsafeMutableRawPointer, length: Int) throws {
        var done = 0
        while !piece.zero, done < piece.bytes {
            let n = pread(descriptor, destination + done, Swift.min(Self.chunk, piece.bytes - done), off_t(piece.offset + done))
            guard n > 0 else { throw Self.error() }
            done += n
        }
        memset(destination + done, 0, length - done)
    }

    static func isZero(_ p: UnsafeRawPointer, _ bytes: Int) -> Bool {
        let head = Swift.min(bytes, 4096)
        return (0..<head).allSatisfy { p.load(fromByteOffset: $0, as: UInt8.self) == 0 }
            && (bytes <= head || memcmp(p, p + head, bytes - head) == 0)
    }
}

/// The recovery of one training (`InstantGSTrainer.recovery`), and what it did, for the log.
public final class InstantGSRecovery {
    /// An abort the training went on from.
    public struct Abort: Sendable {
        public var kind: InstantGSGPUAbort
        /// The command buffer that failed: what was encoded in it and for which iteration.
        public var stage: String
        public var iteration: Int
        /// The iterations done again.
        public var repeated: Int
    }
    public private(set) var aborts: [Abort] = []
    public private(set) var snapshots = 0
    public private(set) var snapshotSeconds = 0.0
    public private(set) var largestSnapshot = 0
    public private(set) var restoreSeconds = 0.0

    /// Give up after this many aborts in one training, only so that it ends. Work that cannot get through is noticed much
    /// earlier, by the aborts in a row without a new iteration (`InstantGSGPUAbort.retries`).
    static let maximumAborts = 100
    /// Snapshots may take this share of the time; the wait for the next one follows from the time the last one took.
    static let share = 0.007

    private let file: InstantGSSnapshotFile
    private var restoring: (position: InstantGSTrainingPosition, body: () throws -> Void)?
    private var lastSeconds = 0.0
    private var lastEnd = Date.distantPast
    /// The furthest iteration that met an abort, and the aborts since training last got past it.
    private var furthest = 0
    private var inARow = 0
    /// Test hook: called before a restore, with the GPU idle.
    var beforeRestoring: (() -> Void)?

    public init() throws { file = try InstantGSSnapshotFile() }

    var position: InstantGSTrainingPosition? { restoring?.position }

    /// Whether another snapshot is worth its time. After an abort more are likely: the share doubles with each.
    var isDue: Bool {
        let share = Swift.min(0.05, Self.share * Double(1 << Swift.min(aborts.count, 4)))
        return Date().timeIntervalSince(lastEnd) >= lastSeconds / share
    }

    /// Takes the snapshot at `position`, over the last one. `save` writes the state to the file and returns what puts it
    /// back. Without one (no space left, …) an abort ends the training, as it does without recovery.
    func take(at position: InstantGSTrainingPosition, log: (String) -> Void,
              save: (InstantGSSnapshotFile) throws -> () throws -> Void) {
        let start = Date()
        restoring = nil
        file.rewind()
        do {
            restoring = (position, try save(file))
            snapshots += 1
            largestSnapshot = Swift.max(largestSnapshot, file.size)
        } catch {
            log("[InstantGS] no snapshot before iteration \(position.iteration): \(error)")
        }
        lastEnd = Date()
        lastSeconds = lastEnd.timeIntervalSince(start)
        snapshotSeconds += lastSeconds
        if restoring == nil { lastSeconds = Swift.max(lastSeconds, 0.05) }
    }

    /// Puts the state of the last snapshot back after `failure`, noticed at `position`, and returns where to go on.
    /// Throws the failure if it is not the system's, if it keeps coming back or if there is no snapshot.
    func restore(after failure: InstantGSCommandFailure, at position: InstantGSTrainingPosition,
                 log: (String) -> Void) throws -> InstantGSTrainingPosition {
        guard let kind = InstantGSGPUAbort(failure) else { throw failure }
        inARow = position.iteration > furthest ? 1 : inARow + 1
        furthest = Swift.max(furthest, position.iteration)
        guard let restoring, inARow <= kind.retries, aborts.count < Self.maximumAborts else {
            log("[InstantGS] GPU abort (\(kind)) in iteration \(failure.iteration) (\(failure.stage)): giving up, "
                + (restoring == nil ? "no snapshot" : "\(inARow) in a row, \(aborts.count + 1) in all"))
            throw failure
        }
        // The system wanted the GPU for something else: leave it alone for a moment.
        Thread.sleep(forTimeInterval: 0.2 * Double(inARow))
        let start = Date()
        beforeRestoring?()
        try restoring.body()
        lastEnd = Date()   // nothing is gained by a snapshot right after this one was put back
        restoreSeconds += lastEnd.timeIntervalSince(start)
        aborts.append(Abort(kind: kind, stage: failure.stage, iteration: failure.iteration,
                            repeated: position.iteration - restoring.position.iteration))
        log(String(format: "[InstantGS] GPU abort %d (%@) in iteration %d (%@, after %.0f ms): going on from iteration %d. %@",
                   aborts.count, "\(kind)", failure.iteration, failure.stage, 1000 * failure.gpuSeconds,
                   restoring.position.iteration, failure.reason))
        return restoring.position
    }

    /// The end-of-training log line.
    public func summary(trainSeconds: Double) -> String {
        let list = aborts.map { "iteration \($0.iteration) (\($0.stage))" }.joined(separator: ", ")
        return "[InstantGS] GPU aborts: \(aborts.count)"
            + (aborts.isEmpty ? "" : " in " + list + String(format: ", %d iterations done again, %.2f s restoring",
                                                             aborts.map(\.repeated).reduce(0, +), restoreSeconds))
            + String(format: "; %d snapshots, %.2f s (%.2f%% of the training time), up to %.0f MB on disk", snapshots,
                     snapshotSeconds, 100 * snapshotSeconds / Swift.max(trainSeconds, 1e-9), Double(largestSnapshot) / 1_048_576)
    }
}

extension InstantGSDevice {
    /// Runs `body`, and again when the system aborted one of its command buffers: for GPU work outside the training loop
    /// that starts from inputs it does not change (the setup, the renders of the finished model).
    func retryingAborts<T>(_ what: String, log: (String) -> Void, _ body: () throws -> T) throws -> T {
        var attempt = 0
        while true {
            do {
                return try body()
            } catch {
                commandErrors.settle()
                commandErrors.clear()
                attempt += 1
                guard let kind = InstantGSGPUAbort(error), attempt <= kind.retries else { throw error }
                log("[InstantGS] GPU abort (\(kind)) in \(what), done again: \(error)")
                Thread.sleep(forTimeInterval: 0.2 * Double(attempt))
            }
        }
    }
}

extension InstantGSTrainer {
    /// Waits for everything on the queue and throws what went wrong there.
    func settle() throws {
        storage.flush()
        dev.commandErrors.settle()
        try dev.commandErrors.check()
    }

    /// Takes a snapshot of the training at `position` (between two iterations, or between a step and its event).
    func takeSnapshot(at position: InstantGSTrainingPosition, log: (String) -> Void) throws {
        guard let recovery else { return }
        try settle()
        // A draw whose pairs overflowed has not trained: it is replayed first, and the next snapshot is not far.
        guard pairReplay.isClear else { return }
        recovery.take(at: position, log: log, save: saveState)
    }

    /// Copies everything that lives from one iteration to the next (the GPU idle); the returned closure puts it back and
    /// drops the work buffers.
    func saveState(to file: InstantGSSnapshotFile) throws -> () throws -> Void {
        let storage = try storage.save(to: file)
        let ema = try saveEMA(to: file)
        let host = saveHost()
        return {
            try storage()
            try ema()
            host()
        }
    }

    private func saveEMA(to file: InstantGSSnapshotFile) throws -> () throws -> Void {
        guard let ema else { return { [self] in self.ema = nil } }
        let buffers = [ema.opacity, ema.scaling]
        let pieces = try buffers.map { try file.write($0.contents(), bytes: $0.length) }
        return { [self] in
            for (buffer, piece) in zip(buffers, pieces) { try file.read(piece, into: buffer.contents(), length: buffer.length) }
            self.ema = ema
        }
    }

    /// Everything outside the storage and the EMA that lives from one iteration to the next.
    private func saveHost() -> () -> Void {
        let parts = [entropy.save(), pairReplay.save(), densifier.save()] + parts.map { $0.save() }
        let (degree, replayLog, nextSequence) = (model.activeSHDegree, replayLog, nextSequence)
        let testShrunk = stepper.raster.testShrunk
        return { [self] in
            parts.forEach { $0() }
            (model.activeSHDegree, self.replayLog, self.nextSequence) = (degree, replayLog, nextSequence)
            stepper.raster.testShrunk = testShrunk
            openCall = nil
            lastEMACommand = nil
            stepper.forgetWork()
            tileOrders.reset()
        }
    }

    /// After an error at `position`: where the loop goes on, or throws what ended the training.
    func recover(from error: Error, at position: InstantGSTrainingPosition, log: (String) -> Void) throws
        -> InstantGSTrainingPosition {
        guard let recovery else { throw error }
        // Work that was encoded but not committed is dropped by the restore; the rest has to end first.
        dev.commandErrors.settle()
        let failures = [error as? InstantGSCommandFailure, dev.commandErrors.take()].compactMap { $0 }
        // Any other error may come from counts that a failed command buffer left behind.
        guard let failure = failures.min(by: { $0.order < $1.order }) else { throw error }
        return try recovery.restore(after: failure, at: position, log: log)
    }

    /// The events that free what earlier iterations need (the downscaled images, the frequency statistics' cameras):
    /// training cannot go back past them, so each has a snapshot right before it.
    func freesInputs(_ iteration: Int) -> Bool {
        iteration == schedule.downscaledReleaseIteration || iteration == densifier.settings.structureStatsUntil
    }
}
