// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Memory at stage boundaries, for finding where a pipeline's peak goes (`MEM_PROBE=1` in train-capture): the
// physical footprint (what iOS's per-app memory limit counts; on Apple silicon it includes Metal buffers), the
// largest footprint a background sampler saw since the previous mark, Metal's allocated size on the system device
// (MLX's buffers included) and MLX's own counters. Off unless `start()` was called; marks are then one log line.

import Darwin
import Foundation
import Metal
import MLX

public final class ProcessMemoryProbe: @unchecked Sendable {
    /// The running probe (nil: marks do nothing).
    nonisolated(unsafe) public private(set) static var shared: ProcessMemoryProbe?

    private let sampler: MemoryFootprintSampler
    private var paused = false
    private let device = MTLCreateSystemDefaultDevice()

    private init(interval: TimeInterval) {
        sampler = MemoryFootprintSampler(interval: interval, resetMLXPeak: false, qualityOfService: .utility)
    }

    /// Starts the probe, sampling the footprint every `interval` seconds.
    public static func start(interval: TimeInterval = 0.002) {
        if shared == nil { shared = ProcessMemoryProbe(interval: interval) }
    }

    /// The physical footprint now and the process's peak (task_vm_info).
    public static func footprint() -> (current: UInt64, peak: UInt64) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return (0, 0) }
        return (info.phys_footprint, UInt64(Swift.max(0, info.ledger_phys_footprint_peak)))
    }

    /// The bytes of MLX's live arrays and of its buffer cache.
    static func mlxBytes() -> (active: Int, cache: Int) {
        let s = MLX.Memory.snapshot()
        return (s.activeMemory, s.cacheMemory)
    }

    /// One line for `label` (nil when the probe is off): footprint now, the largest since the previous mark, the
    /// process peak, Metal's allocated size, MLX's active / cache bytes. Resets the since-mark maximum.
    public static func mark(_ label: String) -> String? {
        guard let probe = shared else { return nil }
        let f = footprint()
        let window = probe.sampler.takePeak(current: f.current)
        let metal = probe.device?.currentAllocatedSize ?? 0
        let mlx = MLX.Memory.snapshot()
        func gb<T: BinaryInteger>(_ b: T) -> String { String(format: "%.2f", Double(b) / 1_073_741_824) }
        // MEM_PROBE_PAUSE=<text>: sleep 20 s at the first mark whose label contains it (for `footprint <pid>`).
        if let pause = ProcessInfo.processInfo.environment["MEM_PROBE_PAUSE"], label.contains(pause), !probe.paused {
            probe.paused = true
            FileHandle.standardError.write(Data("[mem] pausing at \(label), pid \(getpid())\n".utf8))
            sleep(20)
        }
        var lifetime = ""
        #if os(macOS)
        var usage = rusage_info_v4()
        let ok = withUnsafeMutablePointer(to: &usage) {
            $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0) }
        }
        if ok == 0 { lifetime = ", rusage max \(gb(usage.ri_lifetime_max_phys_footprint))" }
        #endif
        return "[mem] \(label): footprint \(gb(f.current)) GB (max since last mark \(gb(window)), process peak "
            + "\(gb(f.peak))\(lifetime)), Metal \(gb(metal)) GB, MLX active \(gb(mlx.activeMemory)) / cache \(gb(mlx.cacheMemory)) GB"
    }

    /// `mark` passed to `log` when the probe is on.
    public static func mark(_ label: String, log: (String) -> Void) {
        if let line = mark(label) { log(line) }
    }

    /// `mark` written to standard error when the probe is on (for code without a log closure).
    public static func markToStandardError(_ label: String) {
        if let line = mark(label) { FileHandle.standardError.write(Data((line + "\n").utf8)) }
    }
}
