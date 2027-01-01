// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import Testing
@testable import Trainer

@Suite(.serialized, .instantGSDevice)
struct InstantGSGrowthCeilingTests {
    /// A structure event that clones every Gaussian: untouched below twice the cap, and thinned to just under it above.
    @Test func structureEventStaysUnderTheCeiling() throws {
        func cloneAll(cap: (Int) -> Int?) throws -> (before: Int, live: Int, ceiling: Int?, cutFrom: Int?) {
            let (trainer, _) = try recoveryTrainer()
            for i in 1...20 { try trainer.trainStep(i) }
            try trainer.settle()
            let (s, densifier) = (trainer.storage, trainer.densifier), n = s.count
            densifier.growthLimit = cap(n)
            let parents = InstantGSDensifier.StructureParents(
                clone: s.temp("test_clone", bytes: n), splitCandidates: s.temp("test_split", bytes: n),
                prune: s.temp("test_prune", bytes: n))
            memset(parents.clone.contents(), 1, n)
            memset(parents.splitCandidates.contents(), 0, n)
            memset(parents.prune.contents(), 0, n)
            memset(s.opacity.contents(), 0, 4 * n)   // half opaque: none is pruned
            let event = try #require(densifier.event(iteration: 20))
            let live = try densifier.structureDensifyWithCapacityRetry(parents, event: event).live
            try trainer.settle()
            let finite = s.buffer(.xyz).array(Float.self, count: 3 * live).allSatisfy { $0.isFinite }
            #expect(finite)
            return (n, live, densifier.growthCeiling, densifier.growthCutAt?.live)
        }
        let free = try cloneAll { _ in nil }, below = try cloneAll { $0 }, above = try cloneAll { $0 * 2 / 3 }
        #expect(free.live == 2 * free.before && free.cutFrom == nil)
        #expect(below.live == free.live && below.cutFrom == nil)
        let ceiling = try #require(above.ceiling)
        #expect(above.cutFrom == free.live && above.live <= ceiling && above.live > ceiling * 95 / 100)
    }
}
