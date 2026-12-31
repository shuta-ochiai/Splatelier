// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// What went wrong on the InstantGS queue: which command buffer failed first, whether the system only took the GPU
// away from it (`InstantGSGPUAbort`), and the test hook that makes healthy command buffers count as such.

import Foundation
import Metal

/// The errors of a command buffer that the system ended although nothing is wrong with the work in it. Metal reports
/// most of them as `MTLCommandBufferError.internal`, whose documentation says that the low-level code is in the
/// description; the codes themselves are not documented (the names are the ones the descriptions carry).
public enum InstantGSGPUAbort: Int, Sendable {
    /// It ran for too long.
    case timeout = 2
    /// It made no progress for too long.
    case hang = 3
    /// It was in the way when the GPU recovered from an error of other work.
    case innocentVictim = 5
    /// The app was in the background.
    case background = 6
    /// The user interface had to wait for it.
    case impactingInteractivity = 14

    /// nil: another error (a page fault, no memory, an invalid resource, access revoked after too many errors, …), which
    /// the same work would meet again.
    public init?(_ error: Error) {
        let error = (error as? InstantGSCommandFailure)?.underlying ?? error
        let e = error as NSError
        guard e.domain == MTLCommandBufferErrorDomain else { return nil }
        let underlying = e.userInfo[NSUnderlyingErrorKey] as? NSError
        if let code = underlying.flatMap({ $0.domain == "IOGPUCommandQueueErrorDomain" ? $0.code : nil })
            ?? Self.lowLevelCode(in: e.localizedDescription) {
            guard let known = Self(rawValue: code) else { return nil }
            self = known
        } else if e.code == Int(MTLCommandBufferError.timeout.rawValue) {
            self = .timeout
        } else if e.code == Int(MTLCommandBufferError.notPermitted.rawValue) {
            self = .background
        } else {
            return nil
        }
    }

    /// The code in "… (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)".
    static func lowLevelCode(in description: String) -> Int? {
        guard let r = description.range(of: "\\([0-9a-fA-F]{8}:kIOGPU", options: .regularExpression) else { return nil }
        return Int(description[r].dropFirst().prefix(8), radix: 16)
    }

    /// How many of them in a row, without training getting past the furthest iteration so far, it goes on from. Work that
    /// takes too long by itself does so every time, and the system shuts out an app that keeps doing it. In the background
    /// nothing can run at all.
    var retries: Int {
        switch self {
        case .impactingInteractivity, .innocentVictim: return 8
        case .timeout, .hang: return 1
        case .background: return 0
        }
    }
}

/// A command buffer of the InstantGS queue that ended with an error.
public struct InstantGSCommandFailure: Error, CustomStringConvertible {
    /// What was encoded in it, and the training iteration it belongs to (0: none).
    public let stage: String
    public let iteration: Int
    public let underlying: Error
    /// How long the GPU worked on it, as far as Metal says.
    public let gpuSeconds: Double
    /// Its encoders that did not complete (known with `InstantGSProfiler.logsLongest`).
    public var encoders: [String] = []
    /// Its place among the watched command buffers.
    let order: Int

    public var description: String {
        String(format: "GPU command buffer failed (%@, iteration %d, after %.0f ms): ", stage, iteration, 1000 * gpuSeconds)
            + reason
    }
    var reason: String {
        "\(underlying)" + (encoders.isEmpty ? "" : "; encoders not completed: " + encoders.joined(separator: ", "))
    }
}

/// Watches the queue's command buffers. Most are not waited for one by one: without this the failure of one that has
/// been replaced as the last one would go unnoticed, and training would continue on a step that was not (or only partly)
/// executed.
final class InstantGSCommandErrors: @unchecked Sendable {
    private let lock = NSLock()
    private var first: InstantGSCommandFailure?
    private var watched = 0
    private let running = DispatchGroup()
    /// The training iteration being encoded (0: none).
    var iteration = 0
    var injections = InstantGSAbortInjection.fromEnvironment()

    /// Notes `cb`'s error when it completes. Call right before its commit.
    func watch(_ cb: MTLCommandBuffer, _ stage: String) {
        lock.lock()
        watched += 1
        let order = watched, iteration = iteration
        lock.unlock()
        let injection = injections.claim(stage: stage, iteration: iteration)
        InstantGSProfiler.shared?.time(cb, stage: stage, iteration: iteration)
        running.enter()
        cb.addCompletedHandler { [self] done in
            injection?.partialWrites?()
            if let error = done.error ?? injection?.error {
                var failure = InstantGSCommandFailure(stage: stage, iteration: iteration, underlying: error,
                                                      gpuSeconds: done.gpuEndTime - done.gpuStartTime, order: order)
                let info = (error as NSError).userInfo[MTLCommandBufferEncoderInfoErrorKey] as? [MTLCommandBufferEncoderInfo]
                failure.encoders = (info ?? []).filter { $0.errorState != .completed }.map { encoder in
                    let states: [MTLCommandEncoderErrorState: String] = [.affected: "affected", .pending: "not started",
                                                                         .faulted: "faulted"]
                    return "\(encoder.label) (\(states[encoder.errorState] ?? "unknown"))"
                }
                record(failure)
            }
            running.leave()
        }
    }

    /// Of several failures the one committed first counts: what ran behind it worked on its undefined results.
    func record(_ failure: InstantGSCommandFailure) {
        lock.lock()
        defer { lock.unlock() }
        if first.map({ failure.order < $0.order }) ?? true { first = failure }
    }

    var hasFailure: Bool {
        lock.lock()
        defer { lock.unlock() }
        return first != nil
    }

    /// The first failure noted since the last call, which is forgotten.
    func take() -> InstantGSCommandFailure? {
        lock.lock()
        defer { first = nil; lock.unlock() }
        return first
    }

    /// Throws the first failure noted since the last check, once.
    func check() throws {
        if let failure = take() { throw failure }
    }

    /// After waiting for `cb` (watched): throws if it or a command buffer before it failed, so before the host uses
    /// anything the GPU has written.
    func check(_ cb: MTLCommandBuffer) throws {
        try check()
        if let error = cb.error { throw error }
    }

    /// Waits until every watched command buffer has ended and its error, if any, is noted.
    func settle() { running.wait() }

    /// Forgets the failures of an earlier use of the device.
    func clear() { _ = take() }
}

/// Test hook: command buffers that count as aborted by the system once they have run, chosen by stage and training
/// iteration. IGS_INJECT_ABORT="photo step@10,geometry@450x3" (x3: three times in a row; an iteration of 0 takes the
/// first of that stage). It is not the real thing: the GPU does all the work and is not reset; `partialWrites` stands in
/// for what an interrupted one leaves behind (InstantGSRecovery+Checks.swift).
struct InstantGSAbortInjection {
    struct Point: Equatable {
        var stage: String
        var iteration: Int
        var times = 1
        /// Errors other than the system's aborts, for the tests.
        var lowLevelCode = InstantGSGPUAbort.impactingInteractivity.rawValue
    }
    struct Claim: @unchecked Sendable {
        var error: Error
        var partialWrites: (() -> Void)?
    }
    var points: [Point] = []
    /// Called when the command buffer is committed; what it returns runs on Metal's completion thread, before anyone sees
    /// the command buffer as ended.
    var partialWrites: (() -> () -> Void)?

    static func fromEnvironment() -> Self {
        Self(points: parse(ProcessInfo.processInfo.environment["IGS_INJECT_ABORT"] ?? ""))
    }

    static func parse(_ list: String) -> [Point] {
        list.split(separator: ",").compactMap { item in
            let parts = item.split(separator: "@")
            guard parts.count == 2 else { return nil }
            let numbers = parts[1].split(separator: "x").compactMap { Int($0) }
            guard let iteration = numbers.first else { return nil }
            return Point(stage: String(parts[0]), iteration: iteration, times: numbers.count > 1 ? numbers[1] : 1)
        }
    }

    mutating func claim(stage: String, iteration: Int) -> Claim? {
        guard let i = points.firstIndex(where: {
            $0.times > 0 && $0.stage == stage && ($0.iteration == iteration || $0.iteration == 0) }) else { return nil }
        points[i].times -= 1
        return Claim(error: Self.error(points[i].lowLevelCode), partialWrites: partialWrites?())
    }

    /// An error as Metal reports an abort with a low-level code.
    static func error(_ code: Int) -> NSError {
        NSError(domain: MTLCommandBufferErrorDomain, code: Int(MTLCommandBufferError.internal.rawValue), userInfo: [
            NSLocalizedDescriptionKey: String(format: "injected (%08x:kIOGPUCommandBufferCallbackErrorInjected)", code),
            NSUnderlyingErrorKey: NSError(domain: "IOGPUCommandQueueErrorDomain", code: code)])
    }
}
