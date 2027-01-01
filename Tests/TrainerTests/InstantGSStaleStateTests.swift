// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// What the recovery relies on (InstantGSRecovery.swift): an iteration depends on nothing but the state that the snapshot
// holds. From the same state, iterations with density events, geometry and neighbours are run with work buffers that are
// new and with used ones full of NaN. The results differ by what the order of the GPU's atomic float sums changes.

import Foundation
import Metal
import Testing
@testable import Trainer

private typealias Tensor = InstantGSStorage.Tensor

/// The work buffers of a trainer, to put back after a restore has dropped them.
private struct Work {
    var draw: [String: MTLBuffer], drawSizes: [String: Int], sort: [String: MTLBuffer], sortSizes: [String: Int]
    var event: [String: MTLBuffer], scratch: [String: MTLBuffer]
    var geometry: [String: MTLBuffer], gradients: MTLBuffer?, freeSpace: [String: MTLBuffer]

    init(_ t: InstantGSTrainer, _ terms: InstantGSVariantTerms) {
        (draw, drawSizes) = (t.stepper.raster.state.buffers, t.stepper.raster.state.sizes)
        (sort, sortSizes) = (t.densifier.sorter.state.buffers, t.densifier.sorter.state.sizes)
        (event, scratch) = (t.storage.pool, t.storage.scratch)
        (geometry, gradients) = (terms.regularizer?.native?.named ?? [:], terms.regularizer?.gradientBuffer)
        freeSpace = terms.freeSpace?.buffers ?? [:]
    }

    func installSpoilt(_ t: InstantGSTrainer, _ terms: InstantGSVariantTerms) {
        // The gather scratch of the SH records has to be zero in the coefficients that are not in use yet (`shRecords`):
        // the one kind of work buffer that is not free to hold anything. A restore drops it.
        let zeroed = Set(Tensor.allCases.filter(\.shRecords).map(\.scratchKey))
        let spoilt = [draw, sort, event, geometry, freeSpace, scratch.filter { !zeroed.contains($0.key) }].flatMap(\.values)
            + (gradients.map { [$0] } ?? [])
        for buffer in spoilt { memset(buffer.contents(), 0xff, buffer.length) }
        (t.stepper.raster.state.buffers, t.stepper.raster.state.sizes) = (draw, drawSizes)
        (t.densifier.sorter.state.buffers, t.densifier.sorter.state.sizes) = (sort, sortSizes)
        (t.storage.pool, t.storage.scratch) = (event, scratch)
        terms.regularizer?.native?.named = geometry
        terms.regularizer?.gradientBuffer = gradients
        terms.freeSpace?.buffers = freeSpace
    }
}

@Suite(.serialized, .instantGSDevice)
struct InstantGSStaleStateTests {
    @Test(arguments: [true, false]) func iterationsReadNothingStale(lean: Bool) throws {
        let (trainer, terms) = try recoveryTrainer(lean: lean)
        let file = try InstantGSSnapshotFile()
        struct Outcome { var count = 0; var values: [Tensor: [Float]] = [:] }
        func distance(_ a: Outcome, _ b: Outcome) -> Float {
            guard a.count == b.count else { return .infinity }
            var worst: Float = 0
            for t in [Tensor.xyz, .dc, .opacity, .scale, .rotation] {
                let (x, y) = (a.values[t]!, b.values[t]!)
                var d: Float = 0, n: Float = 0
                for i in x.indices { d += (x[i] - y[i]) * (x[i] - y[i]); n += x[i] * x[i] }
                worst = Swift.max(worst, (d / Swift.max(n, 1e-20)).squareRoot())
                if d.isNaN { return .infinity }
            }
            return worst
        }
        for iteration in 1..<trainer.options.iterations {
            guard trainer.schedule.densityEvents[iteration] != nil else {
                try trainer.trainStep(iteration)
                continue
            }
            try trainer.settle()
            file.rewind()
            let restore = try trainer.saveState(to: file)
            func run(_ window: Int = 3) throws -> Outcome {
                for i in iteration..<Swift.min(iteration + window, trainer.options.iterations) {
                    trainer.dev.commandErrors.iteration = i
                    try trainer.trainStep(i)
                    if trainer.schedule.densityEvents[i] != nil {
                        let stacks = trainer.stacks, batches = trainer.batches, draws = trainer.freqDraws
                        try trainer.densifyAndPrune(i)
                        (trainer.stacks, trainer.batches, trainer.freqDraws) = (stacks, batches, draws)
                    }
                }
                try trainer.settle()
                let s = trainer.storage
                var o = Outcome(count: s.count)
                for t in [Tensor.xyz, .dc, .opacity, .scale, .rotation] {
                    let k = t.rowBytes / 4, v = s.buffer(t).array(Float.self, count: s.count * k)
                    // Sorted: rows with equal codes may swap.
                    o.values[t] = v.sorted()
                }
                return o
            }
            _ = try run()
            try restore()
            var new = [try run()], spoilt: [Outcome] = []
            for _ in 0..<3 {
                try restore()
                new.append(try run())
                // Of the run that has just ended: its gather scratch is not among the tensors, which a restore keeps.
                let used = Work(trainer, terms)
                try restore()
                used.installSpoilt(trainer, terms)
                spoilt.append(try run())
                // The run drew into the spoilt buffer, unless it ended with a few more Gaussians than that one holds.
                let drawn = try #require(trainer.stepper.raster.state.buffers["projected_grads"])
                let installed = try #require(used.draw["projected_grads"])
                #expect(drawn === installed || drawn.length > installed.length)
            }
            // The closest pair: now and then the last bit of a sum decides whether a Gaussian splits, with new buffers
            // too. NaN that is read shows in every run.
            let noise = new.indices.flatMap { i in new[..<i].map { distance($0, new[i]) } }.filter(\.isFinite).max() ?? 0
            let closest = spoilt.flatMap { s in new.map { distance($0, s) } }.min()!
            #expect(closest < Swift.max(1e-3, 10 * noise), "iteration \(iteration)")
            try restore()
            _ = try run(1)
        }
    }
}
