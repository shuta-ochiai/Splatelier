// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The process's physical footprint (what iOS counts against an app's memory limit: CPU arrays and
// GPU buffers alike), sampled on a background thread for its peak. The training log has a line of it for
// each stage (poses, MVS, fusion, training), the CLI's mesh-app and the app's mesh log report the mesh
// step's; `ProcessMemoryProbe` reads the peak between finer stage boundaries.

import Foundation
import MLX

public final class MemoryFootprintSampler: @unchecked Sendable {
    private let lock = NSLock()
    /// The largest footprint since the start or the last `takePeak`.
    private var peak: UInt64
    private var running = true
    /// The footprint when sampling started.
    public let start: UInt64

    /// Starts sampling every `interval` seconds, and resets MLX's peak when `resetMLXPeak`.
    public init(interval: TimeInterval = 0.005, resetMLXPeak: Bool = true,
                qualityOfService: QualityOfService = .default) {
        if resetMLXPeak { MLX.Memory.peakMemory = 0 }
        start = ProcessMemoryProbe.footprint().current
        peak = start
        let thread = Thread { [weak self] in
            while let sampler = self, sampler.sample() {
                Thread.sleep(forTimeInterval: interval)
            }
        }
        thread.qualityOfService = qualityOfService
        thread.start()
    }

    private func sample() -> Bool {
        let now = ProcessMemoryProbe.footprint().current
        lock.lock()
        defer { lock.unlock() }
        peak = Swift.max(peak, now)
        return running
    }

    /// The largest footprint since the start or the last call, `current` (read just now) included;
    /// the next one starts from `current`.
    func takePeak(current: UInt64) -> UInt64 {
        lock.lock()
        defer { lock.unlock() }
        defer { peak = current }
        return Swift.max(peak, current)
    }

    /// A log line for the pipeline stage that ends here: the largest footprint since the start or the last line, and
    /// the footprint now.
    public func stageLine(_ stage: String) -> String {
        let now = ProcessMemoryProbe.footprint().current
        return "[memory] \(stage): peak footprint \(Self.megabytes(takePeak(current: now))), "
            + "\(Self.megabytes(now)) at its end"
    }

    /// Stops sampling: (peak footprint, peak above the footprint at the start, MLX peak), in bytes.
    public func stop() -> (peak: UInt64, delta: UInt64, mlxPeak: Int) {
        _ = sample()
        lock.lock()
        running = false
        let p = peak
        lock.unlock()
        return (p, p > start ? p - start : 0, MLX.Memory.peakMemory)
    }

    public static func megabytes(_ bytes: UInt64) -> String { String(format: "%.0f MB", Double(bytes) / (1024 * 1024)) }
}
