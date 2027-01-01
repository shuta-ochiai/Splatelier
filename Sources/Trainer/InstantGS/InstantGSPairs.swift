// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Pair capacity planning and pair-overflow detection of the InstantGS port: rasterizer/pairs.h, pairs.cpp and
// common/overflow.* of InstantGS (Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won).
//
// Upstream publishes each capacity-path draw's pair count into a mapped host word with a ready sentinel; here the
// publish kernel writes a shared-buffer slot and the slot is ready once the command buffer that wrote it has
// completed (the host's wait is `waitUntilCompleted` instead of spinning on the sentinel). The overflow flag and
// the capacity-fault word are device words the training kernels test (`pair_overflow::overflowed()`).

import Foundation
import Metal

/// A training draw's pair count exceeded its capacity: training calls from `call` on are replayed.
public struct InstantGSPairOverflow: Error, CustomStringConvertible {
    public let call: Int64
    public var description: String { "pair overflow at training call \(call)" }
}

public enum InstantGSPairError: Error, CustomStringConvertible {
    case capacityFault
    case exactCountTooLarge(UInt32)
    case flagNotClear(UInt32)

    public var description: String {
        switch self {
        case .capacityFault: return "contributors of a pixel must be below the contributor word limit, got the limit"
        case .exactCountTooLarge(let n):
            return "exact pair count must be at most \(InstantGSPairCountTracker.maxItems), got \(n)"
        case .flagNotClear(let v): return "pair overflow flag must be 0 after training, got \(v)"
        }
    }
}

/// pair_capacity::PairCountTracker: the pair capacity of the next draw from the largest pairs-per-Gaussian ratio
/// seen so far at a draw size, seeded with exact counts until the ratio converges at that size.
final class InstantGSPairCountTracker {
    static let factor = 1.5
    static let saturatedCapacity: UInt32 = 4_000_000_000
    static let slotCount = 64
    /// radix_sort::kMaxItems
    static let maxItems: UInt32 = ((UInt32(1) << 28) - 1) / 4096 * 4096

    struct Slot {
        var readyAt: UInt32 = 0
        var commandBuffer: MTLCommandBuffer?
        var cap: UInt32 = 0
        var P = 0
        var call: Int64 = 0
        var pending = false, due = false, overflowed = false
    }

    /// [count × 64, ready × 64] words written by igs_publish_pair_count.
    let words: MTLBuffer
    private let errors: InstantGSCommandErrors
    var slots = [Slot](repeating: Slot(), count: slotCount)
    /// The emit counter the last publish zeroed (prepareBinningState skips its clear).
    weak var zeroedCounter: MTLBuffer?
    var dueCount = 0
    var head: Int64 = 0, tail: Int64 = 0
    var ratioMax = 0.0
    var capRun: UInt32 = 0
    var tilesValid = 0
    var tilesSeeding = 0
    var seedsAtSize: Int64 = 0
    var sizeRatioMax = 0.0
    var calls: Int64 = 0

    init(device: InstantGSDevice) {
        errors = device.commandErrors
        words = device.device.makeBuffer(length: 2 * Self.slotCount * 4, options: .storageModeShared)!
        memset(words.contents(), 0, words.length)
    }

    var pending: Int64 { head - tail }

    private func count(_ slot: Int) -> UInt32 { words.pointer(UInt32.self)[slot] }

    func sentinelReady(_ slot: Int) -> Bool {
        // None in a slot put back by `InstantGSRecovery`: the draw had ended.
        if let cb = slots[slot].commandBuffer, cb.status != .completed, cb.status != .error { return false }
        return words.pointer(UInt32.self)[Self.slotCount + slot] == slots[slot].readyAt
    }

    func waitSentinel(_ slot: Int) {
        guard let cb = slots[slot].commandBuffer else { return }
        precondition(cb.status != .notEnqueued, "a pair count readback waited on before its command buffer was committed")
        if let profiler = InstantGSProfiler.shared {
            profiler.timeWait("pair count slot") { cb.waitUntilCompleted() }
        } else {
            cb.waitUntilCompleted()
        }
    }

    func grow(_ wantPairs: Double, tiles: Int) {
        let want = Swift.max(wantPairs, Double(tiles))
        let w = want >= Double(Self.saturatedCapacity) ? Self.saturatedCapacity : UInt32(want.rounded(.up))
        if w > capRun { capRun = w }
    }

    @discardableResult
    func consume(_ idx: Int64) -> Bool {
        let slot = Int(idx % Int64(Self.slotCount))
        slots[slot].pending = false
        // A count from a failed command buffer or one behind it is none, and nothing may be sized by it (the next check
        // of the errors throws the failure). The wait is for the completion handlers: the buffer itself has ended.
        slots[slot].commandBuffer?.waitUntilCompleted()
        if errors.hasFailure {
            slots[slot].overflowed = false
            slots[slot].commandBuffer = nil
            return false
        }
        let c = count(slot)
        let overflow = c > slots[slot].cap
        slots[slot].overflowed = overflow
        ratioMax = Swift.max(ratioMax, Double(c) / Double(slots[slot].P))
        slots[slot].commandBuffer = nil
        return overflow
    }

    func consumeDue(keepLast: Bool) {
        var idx = tail
        while dueCount > 0 && idx < head {
            defer { idx += 1 }
            let slot = Int(idx % Int64(Self.slotCount))
            if !slots[slot].due || (keepLast && slots[slot].call == calls) { continue }
            slots[slot].due = false
            dueCount -= 1
            waitSentinel(slot)
            consume(idx)
        }
    }

    func poll(block: Bool) {
        consumeDue(keepLast: !block)
        while tail < head {
            let slot = Int(tail % Int64(Self.slotCount))
            if !slots[slot].pending { tail += 1; continue }
            if slots[slot].due { break }
            if !sentinelReady(slot) {
                if !block { break }
                waitSentinel(slot)
            }
            consume(tail)
            tail += 1
        }
    }

    /// The capacity of a draw of `P` (flat) Gaussians over `tiles` tiles, 0 for an exact-count draw.
    func planCapacity(P: Int, tiles: Int) -> UInt32 {
        poll(block: pending >= Int64(Self.slotCount - 1))
        calls += 1
        if P <= 0 || tiles <= 0 || tiles > tilesValid { return 0 }
        grow(Self.factor * ratioMax * Double(P), tiles: tiles)
        return capRun <= Self.maxItems ? capRun : 0
    }

    /// Claims the next readback slot for a capacity draw in `commandBuffer`; returns its index and slot.
    func claimReadback(counter: MTLBuffer, cap: UInt32, P: Int, commandBuffer: MTLCommandBuffer) -> (index: Int64, slot: Int, readyAt: UInt32) {
        let slot = Int(head % Int64(Self.slotCount))
        if slots[slot].pending {
            waitSentinel(slot)
            consume(head - Int64(Self.slotCount))
        }
        slots[slot].readyAt = UInt32(truncatingIfNeeded: head + 1)
        words.pointer(UInt32.self)[Self.slotCount + slot] = 0
        slots[slot].commandBuffer = commandBuffer
        zeroedCounter = counter
        slots[slot].cap = cap
        slots[slot].P = P
        slots[slot].call = calls
        slots[slot].pending = true
        slots[slot].overflowed = false
        let index = head
        head += 1
        return (index, slot, slots[slot].readyAt)
    }

    func consumeRender(_ idx: Int64) -> Bool {
        let slot = Int(idx % Int64(Self.slotCount))
        if !slots[slot].pending { return slots[slot].overflowed }
        waitSentinel(slot)
        return consume(idx)
    }

    func consumeTraining(_ idx: Int64, discard: Bool) -> Bool {
        let slot = Int(idx % Int64(Self.slotCount))
        if !slots[slot].pending { return !discard && slots[slot].overflowed }
        if slots[slot].due { slots[slot].due = false; dueCount -= 1 }
        waitSentinel(slot)
        if discard {
            slots[slot].pending = false
            slots[slot].commandBuffer = nil
            return false
        }
        return consume(idx)
    }

    func peekTraining(_ idx: Int64) -> Bool {
        let slot = Int(idx % Int64(Self.slotCount))
        if !slots[slot].pending { return slots[slot].overflowed }
        waitSentinel(slot)
        return count(slot) > slots[slot].cap
    }

    func markDue(_ idx: Int64) {
        let slot = Int(idx % Int64(Self.slotCount))
        if slots[slot].pending && !slots[slot].due {
            slots[slot].due = true
            dueCount += 1
        }
    }

    func learnExactCount(_ exactCount: UInt32, P: Int, tiles: Int) {
        consumeDue(keepLast: false)
        let newSize = tiles > tilesValid
        if tiles != tilesSeeding { tilesSeeding = tiles; seedsAtSize = 0; sizeRatioMax = 0 }
        seedsAtSize += 1
        let ratio = Double(exactCount) / Double(P)
        let converged = seedsAtSize > 1 && ratio <= sizeRatioMax
        sizeRatioMax = Swift.max(sizeRatioMax, ratio)
        if newSize { ratioMax = sizeRatioMax }
        ratioMax = Swift.max(ratioMax, ratio)
        grow(Self.factor * Double(exactCount), tiles: tiles)
        if newSize && converged { tilesValid = tiles }
    }

    func drain() { poll(block: true) }

    /// The tracker as it is now, for `InstantGSRecovery` (the GPU idle): the returned closure puts it back.
    func save() -> () -> Void {
        let words = words.saved()
        let (dueCount, head, tail, ratioMax, capRun) = (dueCount, head, tail, ratioMax, capRun)
        // Without their command buffers, which have ended: they would keep the draws' buffers in memory.
        var slots = slots
        for i in slots.indices { slots[i].commandBuffer = nil }
        let (tilesValid, tilesSeeding, seedsAtSize, sizeRatioMax, calls) =
            (tilesValid, tilesSeeding, seedsAtSize, sizeRatioMax, calls)
        return { [self] in
            words()
            (self.slots, self.dueCount, self.head, self.tail, self.ratioMax, self.capRun) =
                (slots, dueCount, head, tail, ratioMax, capRun)
            (self.tilesValid, self.tilesSeeding, self.seedsAtSize, self.sizeRatioMax, self.calls) =
                (tilesValid, tilesSeeding, seedsAtSize, sizeRatioMax, calls)
            zeroedCounter = nil
        }
    }
}

/// pair_capacity::PairReplayState with the pairs.cpp functions around it: one tracker for single-view draws and
/// one for batches, the device overflow flag and capacity-fault word, and the training draws' readback slots.
final class InstantGSPairReplay {
    let dev: InstantGSDevice
    let single: InstantGSPairCountTracker
    let batch: InstantGSPairCountTracker
    /// pair_overflow c_overflow_flag (one word; set by the publish kernel, tested by the training kernels).
    let overflowFlag: MTLBuffer
    /// c_capacity_fault (one word; set by the render when a pixel's contributor count reaches the word limit).
    let capacityFault: MTLBuffer
    var replayTraining = false
    var trainingSlots: [(tracker: InstantGSPairCountTracker, idx: Int64, call: Int64)] = []

    init(device: InstantGSDevice) {
        dev = device
        single = InstantGSPairCountTracker(device: device)
        batch = InstantGSPairCountTracker(device: device)
        overflowFlag = device.buffer(UInt32.self, count: 1)
        capacityFault = device.buffer(UInt32.self, count: 1)
        overflowFlag.pointer(UInt32.self)[0] = 0
        capacityFault.pointer(UInt32.self)[0] = 0
    }

    func tracker(views: Int) -> InstantGSPairCountTracker { views == 1 ? single : batch }

    func forgetZeroedCounters() {
        single.zeroedCounter = nil
        batch.zeroedCounter = nil
    }

    func checkTrainingCapacityFault() throws {
        if capacityFault.pointer(UInt32.self)[0] == 204 { throw InstantGSPairError.capacityFault }
    }

    /// The first overflowed training call up to `upto` (its later slots discarded), or -1.
    func detectTrainingOverflow(upto: Int64) throws -> Int64 {
        try checkTrainingCapacityFault()
        while let s = trainingSlots.first, s.call <= upto {
            trainingSlots.removeFirst()
            if !s.tracker.consumeTraining(s.idx, discard: false) { continue }
            for later in trainingSlots { _ = later.tracker.consumeTraining(later.idx, discard: true) }
            trainingSlots.removeAll()
            return s.call
        }
        return -1
    }

    /// pair_capacity::throwIfOverflowed.
    func throwIfOverflowed(upto: Int64) throws {
        let c = try detectTrainingOverflow(upto: upto)
        if c >= 0 {
            clearPairOverflow()
            throw InstantGSPairOverflow(call: c)
        }
    }

    /// clearPairOverflow: zeroes the flag in queue order (after the draws that already saw it).
    func clearPairOverflow() {
        let cb = dev.queue.makeCommandBuffer()!
        let blit = cb.makeBlitCommandEncoder()!
        blit.fill(buffer: overflowFlag, range: 0..<4, value: 0)
        blit.endEncoding()
        dev.commandErrors.watch(cb, "overflow flag")
        cb.commit()
    }

    /// setPairOverflowReplayEnabled. Turning it off waits for the GPU and checks the flag is clear.
    func setReplayEnabled(_ on: Bool) throws {
        var stale: UInt32 = 0
        if !on && replayTraining {
            let cb = dev.queue.makeCommandBuffer()!
            cb.commit()
            cb.waitUntilCompleted()
            stale = overflowFlag.pointer(UInt32.self)[0]
        }
        clearPairOverflow()
        if !on && replayTraining { try checkTrainingCapacityFault() }
        replayTraining = on
        trainingSlots.removeAll()
        if stale != 0 { throw InstantGSPairError.flagNotClear(stale) }
    }

    /// checkPairOverflow: the first overflowed training call so far, or -1.
    func checkPairOverflow() throws -> Int64 {
        replayTraining ? try detectTrainingOverflow(upto: Int64.max) : -1
    }

    /// trainingOverflowed: whether any pending training draw overflowed (waits for their counts).
    func trainingOverflowed() throws -> Bool {
        try checkTrainingCapacityFault()
        for s in trainingSlots where s.tracker.peekTraining(s.idx) { return true }
        return false
    }

    func drain() {
        single.drain()
        batch.drain()
    }

    /// No draw so far has set the overflow flag or the capacity fault (the GPU idle).
    var isClear: Bool {
        overflowFlag.pointer(UInt32.self)[0] == 0 && capacityFault.pointer(UInt32.self)[0] == 0
    }

    /// The state as it is now, for `InstantGSRecovery` (the GPU idle and `isClear`): the returned closure puts it back.
    func save() -> () -> Void {
        let trackers = [single.save(), batch.save()]
        let (replayTraining, trainingSlots) = (replayTraining, trainingSlots)
        return { [self] in
            trackers.forEach { $0() }
            (self.replayTraining, self.trainingSlots) = (replayTraining, trainingSlots)
            overflowFlag.pointer(UInt32.self)[0] = 0
            capacityFault.pointer(UInt32.self)[0] = 0
        }
    }
}
