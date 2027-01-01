// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// GPU profiling of the InstantGS port (InstantGS, Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won, has
// no counterpart; upstream is profiled with Nsight). Off unless IGS_PROFILE=1 or `logsLongest`.

import Foundation
import Metal

/// IGS_PROFILE=1: GPU time of every labelled compute encoder (stage-boundary timestamps), grouped by a phase the
/// trainer sets (draw size × batch, density events, finalize), plus each command buffer's GPU span and the host's
/// waits, so the GPU idle time between command buffers shows. Off, `encoder(_:_:)` is a plain encoder.
/// Kernels of the photo step and of the added terms that do not depend on each other can overlap on the GPU, and each is
/// then given the whole time it ran: for times of the photo step alone, profile a training without the terms.
public final class InstantGSProfiler: @unchecked Sendable {
    /// Logs the longest command buffers and encoders at the end of a training: the system aborts work that keeps the user
    /// interface from the GPU for too long (`InstantGSGPUAbort`), and a failed command buffer then says which of its
    /// encoders had not completed. train-capture: `IGS_GPU_TIMES=1`; the app's unattended runs set it. Read when the GPU
    /// is first used.
    public nonisolated(unsafe) static var logsLongest = ProcessInfo.processInfo.environment["IGS_GPU_TIMES"] == "1"

    /// Logs the GPU time per kernel and draw size, and the GPU's idle time, at the end of a training. train-capture:
    /// `IGS_PROFILE=1`; the app's unattended runs set it. Read when the GPU is first used.
    public nonisolated(unsafe) static var logsKernels = ProcessInfo.processInfo.environment["IGS_PROFILE"] == "1"

    static let shared: InstantGSProfiler? = {
        guard logsKernels || logsLongest else { return nil }
        return InstantGSProfiler(device: InstantGSDevice.shared.device)
    }()

    private let sampleBuffer: MTLCounterSampleBuffer?
    private let capacity = 4096   // 32 KB of timestamps, the sample buffer's limit
    private var next = 0
    private let lock = NSLock()
    /// The phase new encoders are accounted to.
    var phase = "setup"

    private struct Stage { var seconds = 0.0; var count = 0 }
    private struct Phase {
        var stages: [String: Stage] = [:]
        var order: [String] = []
        var steps = 0
        var gpuSeconds = 0.0
        var commandBuffers = 0
    }
    private var phases: [String: Phase] = [:]
    private var phaseOrder: [String] = []
    private var pending: [ObjectIdentifier: [(label: String, phase: String, iteration: Int, index: Int)]] = [:]
    /// Every watched command buffer on the GPU's clock, and when the host began each training iteration (the same clock).
    private struct Span { var start, end: Double; var stage: String; var iteration: Int }
    private var spans: [Span] = []
    private var iterationStarts: [(iteration: Int, time: Double)] = []
    /// The longest time under each name (stage or encoder, and draw), where it was, and the sum and number of all.
    private struct Longest { var seconds = 0.0; var iteration = 0; var sum = 0.0; var count = 0 }
    private var longestBuffers: [String: Longest] = [:]
    private var longestEncoders: [String: Longest] = [:]
    private var hostWaits: [String: Stage] = [:]
    private var hostWaitOrder: [String] = []

    private init(device: MTLDevice) {
        var buffer: MTLCounterSampleBuffer?
        if device.supportsCounterSampling(.atStageBoundary),
           let set = device.counterSets?.first(where: { $0.name == MTLCommonCounterSet.timestamp.rawValue }) {
            let d = MTLCounterSampleBufferDescriptor()
            d.counterSet = set
            d.sampleCount = capacity
            d.storageMode = .shared
            do { buffer = try device.makeCounterSampleBuffer(descriptor: d) } catch { print("profile: no counter sample buffer: \(error)") }
        }
        sampleBuffer = buffer
    }

    /// Counts one training step of the current phase.
    func countStep() {
        lock.lock(); defer { lock.unlock() }
        update(phase) { $0.steps += 1 }
        iterationStarts.append((InstantGSDevice.shared.commandErrors.iteration, ProcessInfo.processInfo.systemUptime))
    }

    private func update(_ name: String, _ body: (inout Phase) -> Void) {
        if phases[name] == nil { phases[name] = Phase(); phaseOrder.append(name) }
        body(&phases[name]!)
    }

    /// A compute encoder whose GPU time is accounted to `label` in the current phase.
    func encoder(_ cb: MTLCommandBuffer, _ label: String) -> MTLComputeCommandEncoder {
        guard let sampleBuffer else { return cb.makeComputeCommandEncoder()! }
        lock.lock()
        let index = next
        next = (next + 2) % capacity
        let key = ObjectIdentifier(cb)
        let first = pending[key] == nil
        pending[key, default: []].append((label, phase, InstantGSDevice.shared.commandErrors.iteration, index))
        let cbPhase = phase
        lock.unlock()
        if first {
            cb.addCompletedHandler { [weak self] done in self?.resolve(done, key: key, phase: cbPhase) }
        }
        let d = MTLComputePassDescriptor()
        d.sampleBufferAttachments[0].sampleBuffer = sampleBuffer
        d.sampleBufferAttachments[0].startOfEncoderSampleIndex = index
        d.sampleBufferAttachments[0].endOfEncoderSampleIndex = index + 1
        let enc = cb.makeComputeCommandEncoder(descriptor: d)!
        enc.label = label
        return enc
    }

    private func resolve(_ cb: MTLCommandBuffer, key: ObjectIdentifier, phase cbPhase: String) {
        lock.lock(); defer { lock.unlock() }
        let list = pending.removeValue(forKey: key) ?? []
        update(cbPhase) {
            $0.gpuSeconds += cb.gpuEndTime - cb.gpuStartTime
            $0.commandBuffers += 1
        }
        guard let sampleBuffer else { return }
        for item in list {
            guard let data = try? sampleBuffer.resolveCounterRange(item.index..<(item.index + 2)) else { continue }
            let ts = data.withUnsafeBytes { Array($0.bindMemory(to: MTLCounterResultTimestamp.self)) }
            guard ts.count == 2, ts[0].timestamp != MTLCounterErrorValue, ts[1].timestamp != MTLCounterErrorValue,
                  ts[1].timestamp >= ts[0].timestamp else { continue }
            let seconds = Double(ts[1].timestamp - ts[0].timestamp) * 1e-9
            Self.add(seconds, item.iteration, to: &longestEncoders["\(item.label), \(item.phase)", default: Longest()])
            update(item.phase) {
                if $0.stages[item.label] == nil { $0.order.append(item.label) }
                $0.stages[item.label, default: Stage()].seconds += seconds
                $0.stages[item.label, default: Stage()].count += 1
            }
        }
    }

    private static func add(_ seconds: Double, _ iteration: Int, to longest: inout Longest) {
        if seconds > longest.seconds { (longest.seconds, longest.iteration) = (seconds, iteration) }
        longest.sum += seconds
        longest.count += 1
    }

    /// Times the watched command buffer `cb` (before its commit).
    func time(_ cb: MTLCommandBuffer, stage: String, iteration: Int) {
        let name = "\(stage), \(phase)"
        cb.addCompletedHandler { [self] done in
            lock.lock()
            defer { lock.unlock() }
            Self.add(done.gpuEndTime - done.gpuStartTime, iteration, to: &longestBuffers[name, default: Longest()])
            spans.append(Span(start: done.gpuStartTime, end: done.gpuEndTime, stage: stage, iteration: iteration))
        }
    }

    /// The log lines of `logsLongest`, the longest first. An encoder is one dispatch, or a few short ones in a row; the
    /// geometry's are timed apart only with `InstantGSGeometryRegularizer.profileLevel` 2, a command buffer each.
    func longestTimes(_ lines: Int = 40) -> [String] {
        lock.lock()
        defer { lock.unlock() }
        return [("command buffers", longestBuffers), ("encoders", longestEncoders)].flatMap { title, times in
            ["[InstantGS] longest GPU times, \(title) (ms: longest at iteration, mean, number):"]
                + times.sorted { $0.value.seconds > $1.value.seconds }.prefix(lines).map { name, t in
                    String(format: "  %@: %.1f at %d, mean %.1f, %d", name, 1000 * t.seconds, t.iteration,
                           1000 * t.sum / Double(t.count), t.count)
                }
        }
    }

    /// Accounts a host wait (a `waitUntilCompleted` or readback) to `label`.
    func hostWait(_ label: String, seconds: Double) {
        lock.lock(); defer { lock.unlock() }
        if hostWaits[label] == nil { hostWaitOrder.append(label) }
        hostWaits[label, default: Stage()].seconds += seconds
        hostWaits[label, default: Stage()].count += 1
    }

    /// Times `body` as a host wait.
    func timeWait<T>(_ label: String, _ body: () throws -> T) rethrows -> T {
        let t0 = CFAbsoluteTimeGetCurrent()
        defer { hostWait(label, seconds: CFAbsoluteTimeGetCurrent() - t0) }
        return try body()
    }

    /// The log lines of `logsKernels`: per draw size the GPU time per step of every kernel, the largest first; per hundred
    /// iterations the host's time, the GPU's and its idle time; between which command buffers it was idle; the host's
    /// waits. Call with the GPU idle.
    func kernelTimes(wallSeconds: Double) -> [String] {
        lock.lock(); defer { lock.unlock() }
        var lines: [String] = []
        for name in phaseOrder {
            guard let p = phases[name], p.commandBuffers > 0 else { continue }
            let encoded = p.stages.values.reduce(0) { $0 + $1.seconds }
            let per = p.steps > 0 ? 1000 / Double(p.steps) : 1000
            lines.append(String(format: "[InstantGS] GPU time per kernel, %@ (%d steps, %.3f s in kernels, %.3f ms%@): ", name, p.steps,
                                encoded, encoded * per, p.steps > 0 ? " per step" : "")
                + p.stages.sorted { $0.value.seconds > $1.value.seconds }
                    .map { String(format: "%@ %.3f", $0.key, $0.value.seconds * per) }.joined(separator: ", "))
        }
        // The busy time is the union of the spans: neighbours can overlap on the GPU's clock.
        struct Range { var busy = 0.0, idle = 0.0 }
        var ranges: [Int: Range] = [:], gaps: [String: Stage] = [:]
        let trained = spans.filter { $0.iteration > 0 }.sorted { ($0.start, $0.end) < ($1.start, $1.end) }
        var last: Span?
        for s in trained {
            let from = Swift.max(s.start, last?.end ?? s.start)
            if let last, from > last.end {
                ranges[s.iteration / 100, default: Range()].idle += from - last.end
                gaps[last.stage + " -> " + s.stage, default: Stage()].seconds += from - last.end
                gaps[last.stage + " -> " + s.stage, default: Stage()].count += 1
            }
            ranges[s.iteration / 100, default: Range()].busy += Swift.max(0, s.end - from)
            if s.end > last?.end ?? 0 { last = s }
        }
        let starts = iterationStarts.filter { $0.iteration > 0 }
        for hundred in ranges.keys.sorted() {
            guard let first = starts.first(where: { $0.iteration / 100 == hundred })?.time else { continue }
            let next = starts.first { $0.iteration / 100 > hundred }?.time ?? last?.end ?? first
            lines.append(String(format: "[InstantGS] GPU timeline, iterations %d-%d: host %.3f s, GPU busy %.3f s, idle %.3f s",
                                hundred * 100, hundred * 100 + 99, next - first, ranges[hundred]!.busy, ranges[hundred]!.idle))
        }
        let sums = ranges.values.reduce(into: Range()) { $0.busy += $1.busy; $0.idle += $1.idle }
        lines.append(String(format: "[InstantGS] GPU timeline, all: training %.3f s, GPU busy %.3f s, idle %.3f s in %d gaps: ",
                            wallSeconds, sums.busy, sums.idle, gaps.values.map(\.count).reduce(0, +))
            + gaps.sorted { $0.value.seconds > $1.value.seconds }.prefix(8)
                .map { String(format: "%@ %.3f s (%d)", $0.key, $0.value.seconds, $0.value.count) }.joined(separator: ", "))
        lines.append("[InstantGS] host waits: " + hostWaitOrder.map {
            String(format: "%@ %.3f s (%d)", $0, hostWaits[$0]!.seconds, hostWaits[$0]!.count) }.joined(separator: ", "))
        return lines
    }
}

extension MTLCommandBuffer {
    /// A compute encoder labelled for IGS_PROFILE (a plain encoder otherwise).
    func igsEncoder(_ label: String) -> MTLComputeCommandEncoder {
        if let profiler = InstantGSProfiler.shared { return profiler.encoder(self, label) }
        return makeComputeCommandEncoder()!
    }
}
