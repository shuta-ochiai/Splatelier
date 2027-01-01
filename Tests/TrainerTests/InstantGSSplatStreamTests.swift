// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The copies of the splats for the display (`InstantGSSplatStream`): they leave the training as it is, hold its splats in
// the capture's world, and tell which splat each one comes from across the density events.

import Foundation
import Metal
import simd
import Testing
@testable import Trainer

private final class Received: @unchecked Sendable {
    private let lock = NSLock()
    private var list: [InstantGSSplatSnapshot] = []
    func add(_ s: InstantGSSplatSnapshot) { lock.withLock { list.append(s) } }
    var all: [InstantGSSplatSnapshot] { lock.withLock { list.sorted { $0.iteration < $1.iteration } } }
}

private func splats(_ s: InstantGSSplatSnapshot) -> [InstantGSSplatSnapshot.Splat] {
    Array(UnsafeBufferPointer(start: s.splats.contents().assumingMemoryBound(to: InstantGSSplatSnapshot.Splat.self), count: s.count))
}

@Suite(.serialized, .instantGSDevice)
struct InstantGSSplatStreamTests {
    @Test
    func aCopyLeavesTheTrainingStateUntouchedAndHoldsTheSplatsTurned() throws {
        let trainer = try InstantGSTrainer(scene: previewScene(), options: previewOptions(), leanMemory: true)
        let received = Received(), stream = InstantGSSplatStream { received.add($0) }
        stream.attach(to: trainer)
        for iteration in 1..<40 {
            try trainer.trainStep(iteration)
            if trainer.schedule.densityEvents[iteration] != nil { try trainer.densifyAndPrune(iteration) }
        }
        let before = try trainingState(trainer)
        stream.afterStep(trainer, iteration: 40, finished: true)
        #expect(try trainingState(trainer) == before)
        let copy = splats(try #require(received.all.last)), n = trainer.storage.count
        #expect(copy.count == n)
        let xyz = trainer.storage.floats(trainer.storage.xyz, 3), opacity = trainer.storage.floats(trainer.storage.opacity, 1)
        for i in 0..<n {
            #expect(copy[i].x == -xyz[3 * i] && copy[i].y == -xyz[3 * i + 1] && copy[i].z == xyz[3 * i + 2])
            #expect(abs(copy[i].opacity - 1 / (1 + exp(-opacity[i]))) < 0.003)
        }
    }

    @Test
    func ancestorsAreTheSplatsBeforeTheDensityEvents() throws {
        let trainer = try InstantGSTrainer(scene: previewScene(), options: previewOptions(), leanMemory: true)
        let received = Received(), stream = InstantGSSplatStream { received.add($0) }
        stream.attach(to: trainer)
        var events: [Int] = []
        // A copy right before and one right after every event: only the event is between them.
        for iteration in 1..<100 {
            try trainer.trainStep(iteration)
            guard trainer.schedule.densityEvents[iteration] != nil else { continue }
            stream.afterStep(trainer, iteration: 2 * iteration, finished: true)
            try trainer.densifyAndPrune(iteration)
            stream.afterStep(trainer, iteration: 2 * iteration + 1, finished: true)
            events.append(iteration)
        }
        try trainer.synchronize()
        let all = received.all
        #expect(all.count == 2 * events.count)
        var kept = 0, added = 0
        for k in stride(from: 1, to: all.count, by: 2) {
            guard let from = all[k].ancestors else { continue }
            let was = splats(all[k - 1]), now = splats(all[k])
            #expect(all[k].continues)
            let ancestors = UnsafeBufferPointer(start: from.contents().assumingMemoryBound(to: UInt32.self), count: now.count)
            for (i, a) in ancestors.enumerated() {
                let parent = try #require(Int(a) < was.count ? was[Int(a)] : nil)
                if parent.position == now[i].position { kept += 1; continue }
                added += 1
                let size = exp(Float(max(parent.logScale.0, parent.logScale.1, parent.logScale.2)))
                #expect(simd_distance(parent.position, now[i].position) < 4 * size)
            }
        }
        #expect(kept > 0 && added > 0)
        // Training went back after an abort: the next copy has no relation to the last one.
        trainer.storage.onRestore?()
        stream.afterStep(trainer, iteration: 1000, finished: true)
        try trainer.synchronize()
        #expect(received.all.last?.continues == false && received.all.last?.ancestors == nil)
    }
}
