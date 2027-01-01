// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Going on after the system aborted GPU work of MLX (`InstantGSGPUAbort`; InstantGS's own command buffers have
// `InstantGSRecovery`). MLX notes a failed command buffer and raises the error where the host next waits for that stream,
// possibly one wait late, and without an error handler it ends the process there. With one, the wait returns; the arrays
// hold whatever was in their memory, and ones evaluated later may have no memory at all. So a stage (`run`) notes the
// error, reads its results with `hostValues`, throws at a `check` before the host uses them in a way that wrong numbers
// could break, and is run again from its input.

import Foundation
import MLX
#if os(iOS)
import UIKit
#endif

public enum GPUStage {
    /// A stage that could not be finished.
    public struct Failure: Error, CustomStringConvertible {
        public let stage: String
        public let message: String
        /// nil: not an abort by the system, so the same work would fail again.
        var abort: InstantGSGPUAbort? { InstantGSGPUAbort.lowLevelCode(in: message).flatMap(InstantGSGPUAbort.init) }
        public var description: String { "GPU work failed (\(stage)): \(message)" }
    }

    /// One attempt at a stage, shared by its threads.
    public final class Attempt: @unchecked Sendable {
        let stage: String
        private let lock = NSLock()
        private var message: String?
        private var checks = 0

        init(stage: String) { self.stage = stage }

        /// The first error counts: the later ones may come from work on its undefined results.
        func note(_ error: String) { lock.withLock { message = message ?? error } }
        var failure: Failure? { lock.withLock { message.map { Failure(stage: stage, message: $0) } } }
        func countCheck() -> Int { lock.withLock { checks += 1; return checks } }
    }

    @TaskLocal public static var current: Attempt?
    /// How often a stage is run again.
    static let retries = 2

    /// Test hook, as IGS_INJECT_ABORT: MLX_INJECT_ABORT="poses@3,MVS@1x3" lets the 3rd `check` of the pose stage and three
    /// times in a row the first one of MVS find an abort.
    private static let injectionLock = NSLock()
    nonisolated(unsafe) static var injections = InstantGSAbortInjection(
        points: InstantGSAbortInjection.parse(ProcessInfo.processInfo.environment["MLX_INJECT_ABORT"] ?? ""))

    /// Runs `body`, which must start from inputs it does not change, and runs it again when the system aborted some of
    /// its GPU work, at most twice. Throws a `Failure` after that, or at once for any other GPU error.
    public static func run<T>(_ stage: String, log: (String) -> Void, _ body: () throws -> T) throws -> T {
        for attempt in 0... {
            let current = Attempt(stage: stage)
            do {
                return try join(current) {
                    let result = try body()
                    try check()
                    return result
                }
            } catch {
                // What `body` throws may be a consequence.
                guard let failure = current.failure else { throw error }
                guard failure.abort != nil, attempt < retries else { throw failure }
                log("[GPU] \(failure); running the stage again (\(attempt + 1) of \(retries))")
                MLX.Memory.clearCache()
                waitForForeground()
            }
        }
        fatalError("unreachable")
    }

    /// Runs `body` as a part of `attempt`, for a stage's other threads (they do not inherit it).
    public static func join<T>(_ attempt: Attempt?, _ body: () throws -> T) rethrows -> T {
        guard let attempt else { return try body() }
        return try $current.withValue(attempt) { try withErrorHandler(attempt.note, body) }
    }

    /// Waits for this thread's GPU work and throws if some of the stage's failed. Outside of a stage it does nothing.
    public static func check() throws {
        guard let current else { return }
        Stream.defaultStream.synchronize()
        let count = current.countCheck()
        if let claim = injectionLock.withLock({ injections.claim(stage: current.stage, iteration: count) }) {
            current.note(claim.error.localizedDescription)
        }
        if let failure = current.failure { throw failure }
    }

    /// `check` where nothing can be thrown.
    public static var failed: Bool {
        do { try check(); return false } catch { return true }
    }

    /// In the background no GPU work can run (and iOS soon suspends the app, this wait included).
    private static func waitForForeground() {
        #if os(iOS)
        guard !Thread.isMainThread else { return }
        while DispatchQueue.main.sync(execute: { UIApplication.shared.applicationState == .background }) {
            Thread.sleep(forTimeInterval: 0.5)
        }
        #endif
    }
}

extension MLXArray {
    /// `asArray` for a stage's results: zeros once some of its GPU work failed.
    public func hostValues<T: HasDType>(_ type: T.Type) -> [T] {
        guard let attempt = GPUStage.current else { return asArray(type) }
        let array = dtype == T.dtype ? self : asType(type)
        if attempt.failure == nil { MLX.eval(array) }
        guard attempt.failure == nil else {
            return [T](unsafeUninitializedCapacity: size) { memory, count in
                UnsafeMutableRawBufferPointer(memory).initializeMemory(as: UInt8.self, repeating: 0)
                count = size
            }
        }
        return array.asArray(type)
    }
}
