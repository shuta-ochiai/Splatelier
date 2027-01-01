// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Test hooks of the recovery (InstantGSRecovery.swift): the partial writes of an injected abort (IGS_INJECT_ABORT), the
// worst case of what an abort may leave behind, and the check that work buffers are what the recovery takes them for,
// space that nothing reads before it is written (IGS_SCRAMBLE_WORK). Off unless asked for.

import Foundation
import Metal

extension InstantGSTrainer {
    /// Every buffer that holds nothing from one step or event to the next, by name.
    var workBuffers: [String: MTLBuffer] {
        var all: [String: MTLBuffer] = [:]
        func add(_ buffers: [String: MTLBuffer], _ owner: String) {
            for (name, buffer) in buffers { all["\(owner): \(name)"] = buffer }
        }
        add(stepper.raster.state.buffers, "draw")
        add(densifier.sorter.state.buffers, "event sort")
        add(storage.pool, "event")
        add(densifier.optimizerPruneWorkspace.map { ["optimizer prune": $0] } ?? [:], "event")
        for part in parts { add(part.workBuffers, "\(type(of: part))") }
        return all
    }

    /// Every buffer that training changes and reads again in a later iteration.
    var stateBuffers: [MTLBuffer] {
        storage.tensors.compactMap { $0 } + [entropy.counts, entropy.reciprocals]
            + (ema.map { [$0.opacity, $0.scaling] } ?? [])
            + [pairReplay.single.words, pairReplay.batch.words, pairReplay.overflowFlag, pairReplay.capacityFault]
            + parts.flatMap(\.stateBuffers)
    }

    /// Sets the hooks of an injected abort, if any is asked for.
    func attachChecks() {
        guard !dev.commandErrors.injections.points.isEmpty else { return }
        dev.commandErrors.injections.partialWrites = { [weak self] in
            guard let self else { return {} }
            let tensors = storage.tensors.compactMap { $0 }, counts = [pairReplay.single.words, pairReplay.batch.words]
            return { Self.writePartially(tensors, counts: counts) }
        }
        // Then, with the GPU idle: nothing at all of what training writes survives.
        recovery?.beforeRestoring = { [weak self] in
            guard let self else { return }
            for buffer in stateBuffers + Array(workBuffers.values) + Array(storage.scratch.values)
            where buffer.storageMode == .shared { arc4random_buf(buffer.contents(), buffer.length) }
        }
    }

    /// As if a kernel had done some of its threadgroups and not the others: every other 4 KB of each tensor holds the
    /// values of its neighbour, plausible ones in the wrong place, which the command buffers behind go on to use. The pair
    /// counts are impossible ones.
    private static func writePartially(_ tensors: [MTLBuffer], counts: [MTLBuffer]) {
        let stripe = 4096
        for buffer in tensors {
            for offset in stride(from: stripe, to: buffer.length - stripe, by: 2 * stripe) {
                memcpy(buffer.contents() + offset, buffer.contents() + offset - stripe, stripe)
            }
        }
        for buffer in counts { memset(buffer.contents(), 0xff, buffer.length / 2) }
    }

    /// IGS_SCRAMBLE_WORK=1: overwrites every work buffer with 0xFF (NaN as a float) before each step and event, which
    /// waits for the GPU each time. Results that then differ from a run without it read something stale.
    static let scramblesWork = ProcessInfo.processInfo.environment["IGS_SCRAMBLE_WORK"] == "1"

    func scrambleWork() throws {
        try settle()
        for buffer in workBuffers.values where buffer.storageMode == .shared {
            memset(buffer.contents(), 0xff, buffer.length)
        }
        pairReplay.forgetZeroedCounters()
    }
}
