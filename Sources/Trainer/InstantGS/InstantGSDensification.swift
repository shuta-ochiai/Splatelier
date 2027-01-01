// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Density events of the InstantGS port (training/densification/densification.{h,cpp} and the event part of
// training/training.cpp / train_step.cpp of InstantGS, Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won):
// structure densification with the optimizer prune, long-axis splits, opacity reset / decay, opacity prunes, each
// followed by a Morton-ordered gather of the storage. As upstream, every count stays on the GPU; the host waits
// once per event attempt for the event counts (the Morton order is already queued behind them), and not at all
// for the optimizer prune, the opacity reset / decay or the zeroed statistics.

import Foundation
import Metal

public enum InstantGSDensityError: Swift.Error, CustomStringConvertible {
    case splitGridOverflow
    case noSurvivors(String)
    public var description: String {
        switch self {
        case .splitGridOverflow: return "structure_densify_and_prune: split grid cells must be in the int32 range, got more"
        case .noSurvivors(let entry): return "\(entry): kept Gaussians must be at least 1, got 0"
        }
    }
}

/// DensitySettings (arguments/schedule.py compile): the selection thresholds, the long-axis split and the prunes.
public struct InstantGSDensitySettings {
    // StructureSelection
    public var splitRatioGradThreshold, splitRatioThreshold, pruneRatioThreshold: Double
    public var structureGradThreshold, structureGradAbsThreshold, denseExtentThreshold, importanceScoreThreshold: Double
    // StructureDensity
    public var probeSplitRatioThreshold, probeLossRatioThreshold, structureChildOpacityScale, structureChildScalePower: Double
    // LongAxisDensity
    public var densifySplitThreshold, densifyChildShrink, densifyChildOpacityScale, densifyChildOffset: Double
    public var densifyPruneMinOpacity: Double
    public var opacityResetDecay: Double
    public var structureStatsUntil, densificationStatsUntil: Int
    public var pruneMinOpacity, pruneMaxScale: Double

    public init(options o: InstantGSOptions, extent: Double, schedule: InstantGSSchedule) {
        splitRatioGradThreshold = o.splitRatioGradThreshold
        splitRatioThreshold = o.splitRatioThreshold
        pruneRatioThreshold = o.pruneRatioThreshold
        structureGradThreshold = o.structureGradThreshold
        structureGradAbsThreshold = o.structureGradAbsThreshold
        denseExtentThreshold = o.percentDense * extent
        importanceScoreThreshold = o.importanceScoreThreshold
        probeSplitRatioThreshold = o.probeSplitRatioThreshold
        probeLossRatioThreshold = o.probeLossRatioThreshold
        structureChildOpacityScale = o.structureChildOpacityScale
        structureChildScalePower = o.structureChildScalePower
        densifySplitThreshold = o.densifyGradAbsThreshold * o.densifyGradConsistencyThresholdMult
        densifyChildShrink = o.densifyChildShrink
        densifyChildOpacityScale = o.densifyChildOpacityScale
        densifyChildOffset = o.densifyChildOffset
        densifyPruneMinOpacity = o.densifyPruneMinOpacity
        opacityResetDecay = o.opacityResetDecay
        structureStatsUntil = schedule.structureStatsUntil
        densificationStatsUntil = schedule.densificationStatsUntil
        pruneMinOpacity = o.pruneMinOpacity
        pruneMaxScale = o.pruneMaxScale * extent
    }
}

/// CompiledDensityEvent.
public struct InstantGSDensityEvent {
    public var iteration: Int
    public var plan: InstantGSSchedule.DensityStep
    public var retainStructure: Bool
    public var retainDensification: Bool
    public var shRestCoefficients: Int
    public var releaseOptimizerPruneWorkspace: Bool
    var retained: DensityRetain { DensityRetain(structure: retainStructure, densification: retainDensification) }
}

/// densify_and_prune between training steps: `densifyAndPrune(iteration:)` runs the scheduled event of that
/// iteration on the storage. The caller (the training loop) checks the pair overflow before, and afterwards
/// invalidates the tile orders, re-registers the appearance Adam and starts the EMA as the returned plan says.
public final class InstantGSDensifier {
    public let storage: InstantGSStorage
    public let schedule: InstantGSSchedule
    public let settings: InstantGSDensitySettings
    public let adamBeta2: Double
    /// TrainingState::probes (structure statistics with a probe split threshold).
    public let probes: Bool
    /// The pair-overflow flag word of the training step, if any (the opacity decay skips itself when it is set).
    public var pairOverflow: MTLBuffer?
    let sorter: InstantGSRasterizer
    var optimizerPruneWorkspace: MTLBuffer?
    /// Device-side counts of the last event (clones, split parents, children, survivors; or long-axis children and
    /// survivors), for checks.
    public private(set) var lastCounts: [String: Int] = [:]
    /// The app variant's soft Gaussian cap (not upstream; nil: none): an event that starts with at least this many
    /// live Gaussians selects no clone, split or long-axis parents, and runs the rest of its plan (prunes, opacity
    /// reset or decay, statistics) as upstream does. The event that crosses the cap adds all it selected, up to
    /// `growthCeiling`.
    public var growthLimit: Int?
    /// No event ends with more live Gaussians than this, twice the soft cap. A long-axis split at most doubles the count,
    /// so only the structure event, whose parents get several children, has to look (`thinGrowth`).
    var growthCeiling: Int? { growthLimit.map { 2 * $0 } }
    /// The last event `growthCeiling` cut (iteration, live Gaussians it would have ended with).
    public private(set) var growthCutAt: (iteration: Int, live: Int)?
    /// The first event `growthLimit` stopped (iteration, live Gaussians at its start).
    public private(set) var growthStoppedAt: (iteration: Int, live: Int)?

    static let probeLossEpsilon = 1.0e-12
    static let opacityCeiling = 0.8
    static let optimizerScoreDenominatorFloor: Float = 1.0e-6

    public init(storage: InstantGSStorage, schedule: InstantGSSchedule, options: InstantGSOptions, extent: Double) {
        self.storage = storage
        self.schedule = schedule
        settings = InstantGSDensitySettings(options: options, extent: extent, schedule: schedule)
        adamBeta2 = options.adamBeta2
        probes = storage.probes && options.probeSplitRatioThreshold > 0
        sorter = InstantGSRasterizer(device: storage.dev)
    }

    var dev: InstantGSDevice { storage.dev }

    /// `growthLimit` reached: the event grows nothing.
    var growthStopped: Bool {
        guard let growthLimit else { return false }
        return storage.count >= growthLimit
    }

    /// What the log says about the events so far, for `InstantGSRecovery` (the GPU idle): the returned closure puts it back
    /// and drops the work buffers.
    func save() -> () -> Void {
        let (lastCounts, growthStoppedAt, growthCutAt) = (lastCounts, growthStoppedAt, growthCutAt)
        return { [self] in
            (self.lastCounts, self.growthStoppedAt, self.growthCutAt) = (lastCounts, growthStoppedAt, growthCutAt)
            optimizerPruneWorkspace = nil
            sorter.state.removeAll()
        }
    }

    /// DensityPlan::event.
    public func event(iteration: Int) -> InstantGSDensityEvent? {
        guard iteration < schedule.steps.count, schedule.steps[iteration].scheduled else { return nil }
        let degree = schedule.settings[iteration].shDegree
        return InstantGSDensityEvent(iteration: iteration, plan: schedule.steps[iteration],
                                     retainStructure: iteration < settings.structureStatsUntil,
                                     retainDensification: iteration < settings.densificationStatsUntil,
                                     shRestCoefficients: (degree + 1) * (degree + 1) - 1,
                                     releaseOptimizerPruneWorkspace: iteration == schedule.lastOptimizerPrune)
    }

    /// densifyAndPruneGaussians for the event of `iteration` (nil if none is scheduled). The work is committed
    /// without a final wait.
    @discardableResult
    public func densifyAndPrune(iteration: Int) throws -> InstantGSDensityEvent? {
        guard let event = event(iteration: iteration) else { return nil }
        lastCounts = [:]
        let plan = event.plan
        if growthStoppedAt == nil, growthStopped, plan.kind != .none { growthStoppedAt = (iteration, storage.count) }
        switch plan.kind {
        case .structure, .structureWithOptimizerPrune:
            try structureDensifyAndPrune(event)
            if plan.opacityDecayPlacement == .afterStructureCap {
                try decayOpacity(event, clearMoments: false)
            }
        case .longAxis, .longAxisWithOpacityGate:
            try longAxisSplitAndRebind(event, probesRead: probes && event.retainStructure,
                                       resetMoments: plan.opacityDecayPlacement == .duringLongAxisRebind)
        case .none:
            if plan.opacityDecayPlacement == .standalone {
                try decayOpacity(event, clearMoments: true)
            }
        }
        if plan.opacityPrune {
            let mask = try pruneMask()
            try gatherMortonOrderedGaussians(event, pruneMask: mask)
        }
        storage.flush()
        return event
    }

    /// GatherInitialGaussiansCUDA for add_initial_gaussians' `initialGather` (storage, SH-rest coefficient count).
    public static func gatherInitialGaussians(_ storage: InstantGSStorage, shRestCoefficients: Int) throws {
        let o = InstantGSOptions()
        try InstantGSDensifier(storage: storage, schedule: InstantGSSchedule(options: o), options: o, extent: 1)
            .gatherInitialGaussians(shRestCoefficients: shRestCoefficients)
    }

    /// GatherInitialGaussiansCUDA (add_initial_gaussians): the live Gaussians gathered into Morton order, every
    /// retained tensor copied, the SH records and moments re-blocked with rounding step 0.
    public func gatherInitialGaussians(shRestCoefficients: Int) throws {
        let s = storage
        let live = s.count
        let retain = DensityRetain(structure: s.hasFrequencyStatistics, densification: s.hasDensificationStatistics)
        let request = s.historyGatherRequest(retain, coefficients: shRestCoefficients, iteration: 0)
        let gaussians = s.temp("initial_gaussians", bytes: live * 8)
        let count = s.temp("initial_count", bytes: 16)
        count.pointer(Int64.self)[0] = Int64(live)
        try s.compute { enc in
            enc.setBuffer(gaussians, offset: 0, index: 0)
            enc.setU32(UInt32(live), index: 1)
            enc.dispatch(try dev.pipeline("igs_iota_long"), groups: igsBlocks(live, 256), threads: 256)
        }
        let order = try enqueueMortonOrder(kept: gaussians, upper: live, count: count, countOffset: 0, gate: nil,
                                           lo: 0, hi: 0)
        try s.gatherGaussians(s.prepareGather(request, reblockOnly: false), indices: order, m: live, sources: .none)
        s.flush()
    }

    // MARK: building blocks

    /// cub::DeviceSelect::Flagged (or If with !flag) over a counting iterator: the selected indices in order (int64)
    /// and their int64 count at `countOffset` of `count`.
    func selectFlagged(_ flags: MTLBuffer, n: Int, invert: Bool, out: MTLBuffer, count: MTLBuffer, countOffset: Int,
                       tag: String) throws {
        let s = storage
        let words = s.temp("select_words_\(tag)", bytes: n * 4)
        let inclusive = s.temp("select_inclusive_\(tag)", bytes: n * 4)
        var args = SIMD2<UInt32>(UInt32(n), invert ? 1 : 0)
        if n > 0 {
            try s.compute { enc in
                enc.setBuffer(flags, offset: 0, index: 0)
                enc.setBytes(&args, length: 8, index: 1)
                enc.setBuffer(words, offset: 0, index: 2)
                enc.dispatch(try dev.pipeline("igs_select_flag_words"), groups: igsBlocks(n, 256), threads: 256)
            }
            try sorter.encodeScan(s.commandBuffer(), input: words, output: inclusive, n: n)
        }
        try s.compute { enc in
            enc.setBuffer(flags, offset: 0, index: 0)
            enc.setBuffer(inclusive, offset: 0, index: 1)
            enc.setBytes(&args, length: 8, index: 2)
            enc.setBuffer(out, offset: 0, index: 3)
            enc.setBuffer(count, offset: countOffset, index: 4)
            enc.dispatch(try dev.pipeline("igs_select_flagged_scatter"), groups: igsBlocks(Swift.max(n, 1), 256), threads: 256)
        }
    }

    /// cub::DeviceScan::ExclusiveSum of int64 child counts.
    func exclusiveChildSum(_ repeats: MTLBuffer, _ starts: MTLBuffer, n: Int) throws {
        guard n > 0 else { return }
        let blocks = igsBlocks(n, 1024)
        let totals = storage.temp("scan64_totals", bytes: blocks * 8)
        try storage.compute { enc in
            enc.setBuffer(repeats, offset: 0, index: 0)
            enc.setU32(UInt32(n), index: 1)
            enc.setBuffer(starts, offset: 0, index: 2)
            enc.setBuffer(totals, offset: 0, index: 3)
            enc.dispatch(try dev.pipeline("igs_scan64_blocks"), groups: blocks, threads: 256)
            enc.setBuffer(totals, offset: 0, index: 0)
            enc.setU32(UInt32(blocks), index: 1)
            enc.dispatch(try dev.pipeline("igs_scan64_totals"), groups: 1, threads: 256)
            enc.setBuffer(starts, offset: 0, index: 0)
            enc.setBuffer(totals, offset: 0, index: 1)
            enc.setU32(UInt32(n), index: 2)
            enc.dispatch(try dev.pipeline("igs_scan64_add"), groups: blocks, threads: 256)
        }
    }

    /// enqueueMortonOrder / mortonOrder: bounds of the kept Gaussians, 63-bit Morton codes, two stable radix sorts
    /// over the code's low and high words; the ordered Gaussians (int64, `upper` slots, the live count on the GPU).
    func enqueueMortonOrder(kept: MTLBuffer, upper: Int, count: MTLBuffer, countOffset: Int, gate: MTLBuffer?,
                            gateOffset: Int = 0, lo: Int64, hi: Int64) throws -> MTLBuffer {
        let s = storage
        let keys = s.temp("morton_keys", bytes: upper * 8)
        let spare = s.temp("morton_spare", bytes: upper * 8)
        let high = s.temp("morton_high", bytes: upper * 4)
        let sortCount = s.temp("morton_sort_count", bytes: 16)
        let ordered = s.temp("morton_ordered", bytes: upper * 8)
        let blocks = Swift.min(igsBlocks(upper, 256), 1024)
        let work = s.temp("morton_work", bytes: (blocks * 6 + 6) * 4)
        var live = IGSPlan()
        live.i64(Int(lo)); live.i64(Int(hi)); live.u32(gate != nil ? 1 : 0); live.u32(upper)
        let grid = igsBlocks(upper, 256)
        let xyz = s.xyz
        try s.compute { enc in
            enc.setBuffer(xyz, offset: 0, index: 0)
            enc.setBuffer(kept, offset: 0, index: 1)
            enc.setBuffer(count, offset: countOffset, index: 2)
            enc.setBuffer(gate ?? count, offset: gate != nil ? gateOffset : countOffset, index: 3)
            live.set(enc, index: 4)
            enc.setBuffer(work, offset: 0, index: 5)
            enc.dispatch(try dev.pipeline("igs_morton_bounds_partial"), groups: blocks, threads: 256)
            enc.setBuffer(work, offset: 0, index: 0)
            var b = Int32(blocks)
            enc.setBytes(&b, length: 4, index: 1)
            enc.setBuffer(work, offset: blocks * 6 * 4, index: 2)
            enc.setBuffer(count, offset: countOffset, index: 3)
            enc.setBuffer(gate ?? count, offset: gate != nil ? gateOffset : countOffset, index: 4)
            live.set(enc, index: 5)
            enc.setBuffer(sortCount, offset: 0, index: 6)
            enc.dispatch(try dev.pipeline("igs_morton_bounds_final"), groups: 1, threads: 256)
            enc.setBuffer(xyz, offset: 0, index: 0)
            enc.setBuffer(kept, offset: 0, index: 1)
            enc.setBuffer(work, offset: blocks * 6 * 4, index: 2)
            enc.setBuffer(keys, offset: 0, index: 3)
            enc.setBuffer(high, offset: 0, index: 4)
            enc.setBuffer(count, offset: countOffset, index: 5)
            enc.setBuffer(gate ?? count, offset: gate != nil ? gateOffset : countOffset, index: 6)
            live.set(enc, index: 7)
            enc.dispatch(try dev.pipeline("igs_morton_keys"), groups: grid, threads: 256)
        }
        let cb = s.commandBuffer()
        let low = try sorter.encodeRadixSort(cb, keys: keys, spare: spare, cap: upper, countBuffer: sortCount, beginBit: 32, endBit: 64)
        let other = low === keys ? spare : keys
        try s.compute { enc in
            enc.setBuffer(low, offset: 0, index: 0)
            enc.setBuffer(high, offset: 0, index: 1)
            enc.setBuffer(other, offset: 0, index: 2)
            enc.setBuffer(sortCount, offset: 0, index: 3)
            enc.dispatch(try dev.pipeline("igs_morton_high_keys"), groups: grid, threads: 256)
        }
        let sorted = try sorter.encodeRadixSort(cb, keys: other, spare: low, cap: upper, countBuffer: sortCount, beginBit: 32, endBit: 64)
        try s.compute { enc in
            enc.setBuffer(sorted, offset: 0, index: 0)
            enc.setBuffer(kept, offset: 0, index: 1)
            enc.setBuffer(ordered, offset: 0, index: 2)
            enc.setBuffer(sortCount, offset: 0, index: 3)
            enc.dispatch(try dev.pipeline("igs_morton_gather"), groups: grid, threads: 256)
        }
        return ordered
    }

    /// pruneMaskCUDA<Live, SURVIVORS> (Live: 0 all, 1 long-axis children, 2 structure event).
    func encodePruneMask(gaussianCount: Int, liveKind: Int, n: Int, liveCounts: MTLBuffer?, survivors: Bool,
                         minOpacity: Double, custom: MTLBuffer?, customCount: Int, parents: MTLBuffer?, out: MTLBuffer) throws {
        let s = storage
        var args = IGSPlan()
        args.i64(s.capacity); args.i32(gaussianCount); args.i32(n); args.u32(liveKind); args.u32(survivors ? 1 : 0)
        args.f32(Float(minOpacity)); args.i32(settings.pruneMaxScale > 0 ? 1 : 0); args.f32(Float(settings.pruneMaxScale))
        args.i32(custom != nil ? customCount : 0); args.u32(custom != nil ? 1 : 0); args.u32(parents != nil ? 1 : 0)
        args.pad(to: 48)
        try s.compute { enc in
            enc.setBuffer(liveCounts ?? s.placeholder, offset: 0, index: 0)
            enc.setBuffer(s.opacity, offset: 0, index: 1)
            enc.setBuffer(s.scale, offset: 0, index: 2)
            args.set(enc, index: 3)
            enc.setBuffer(custom ?? s.placeholder, offset: 0, index: 4)
            enc.setBuffer(parents ?? s.placeholder, offset: 0, index: 5)
            enc.setBuffer(out, offset: 0, index: 6)
            enc.dispatch(try dev.pipeline("igs_prune_mask"), groups: igsBlocks(gaussianCount, 256), threads: 256)
        }
    }

    // MARK: opacity

    /// decayOpacity: opacity × decay; with ClearNow the moments are zeroed and moments_zeroed_step moves.
    func decayOpacity(_ event: InstantGSDensityEvent, clearMoments: Bool) throws {
        let s = storage
        var moments: [InstantGSStorage.WordRange] = []
        if clearMoments {
            moments = s.momentTensors(s.count)
            s.momentsZeroedStep = event.iteration
        }
        try s.updateOpacityAndZeroMoments(ceiling: false, value: settings.opacityResetDecay, moments: moments,
                                          resetSlots: false, pairOverflow: pairOverflow)
    }

    // MARK: structure densification

    struct StructureParents { var clone, splitCandidates, prune: MTLBuffer }

    /// selectStructureParents: StructureDensifySelectCUDA, then the optimizer prune.
    func selectStructureParents(_ event: InstantGSDensityEvent) throws -> StructureParents {
        let s = storage
        let n = s.count
        let optimizerPrune = event.plan.kind == .structureWithOptimizerPrune
        let parents = StructureParents(clone: s.temp("structure_clone_mask", bytes: n),
                                       splitCandidates: s.temp("structure_split_candidates", bytes: n),
                                       prune: s.temp("structure_prune_mask", bytes: n))
        let protected = optimizerPrune ? s.temp("structure_protected_parents", bytes: n) : nil
        var args = IGSPlan()
        args.u32(n)
        for v in [settings.splitRatioGradThreshold, settings.splitRatioThreshold, settings.pruneRatioThreshold,
                  settings.structureGradThreshold, settings.structureGradAbsThreshold, settings.denseExtentThreshold,
                  settings.importanceScoreThreshold] { args.f32(Float(v)) }
        args.u32(optimizerPrune ? 1 : 0)
        try s.compute { enc in
            enc.setBuffer(s.density, offset: 0, index: 0)
            enc.setBuffer(s.freqStats, offset: 0, index: 1)
            enc.setBuffer(s.scale, offset: 0, index: 2)
            args.set(enc, index: 3)
            enc.setBuffer(parents.clone, offset: 0, index: 4)
            enc.setBuffer(parents.splitCandidates, offset: 0, index: 5)
            enc.setBuffer(parents.prune, offset: 0, index: 6)
            enc.setBuffer(protected ?? s.placeholder, offset: 0, index: 7)
            enc.dispatch(try dev.pipeline("igs_structure_densify_select"), groups: igsBlocks(n, 256), threads: 256)
        }
        if let protected {
            try markOptimizerPrune(prune: parents.prune, protected: protected, iteration: event.iteration,
                                   fraction: event.plan.optimizerPruneFraction, minOpacity: settings.pruneMinOpacity,
                                   release: event.releaseOptimizerPruneWorkspace)
        }
        if growthStopped {
            s.fill(parents.clone, bytes: n)
            s.fill(parents.splitCandidates, bytes: n)
        }
        return parents
    }

    static let pruneCut = 2 * 2048 + 1024
    static let pruneTies = pruneCut + 3
    static func pruneStatsOffset(_ p: Int) -> Int { (p + 31) / 32 * 32 }
    static func pruneWorkspaceWords(_ p: Int) -> Int { pruneStatsOffset(p) + pruneTies + igsBlocks(p, 8192) }

    /// TrainingStorage::markOptimizerPrune / prune_select::select: the max_remove smallest optimizer scores of the
    /// Gaussians neither pruned nor protected join the prune mask (ties by index), without a host round trip.
    func markOptimizerPrune(prune: MTLBuffer, protected: MTLBuffer, iteration: Int, fraction: Double, minOpacity: Double,
                            release: Bool) throws {
        let s = storage
        let words = s.capacity > 0 ? Self.pruneWorkspaceWords(s.capacity) : 0
        if optimizerPruneWorkspace == nil || optimizerPruneWorkspace!.length < words * 4 {
            optimizerPruneWorkspace = dev.device.makeBuffer(length: Swift.max(16, words * 4), options: .storageModeShared)!
        }
        let workspace = optimizerPruneWorkspace!
        defer {
            s.keepAlive([workspace])
            if release { optimizerPruneWorkspace = nil }
        }
        let p = s.count
        let maxRemove = Swift.min(Int(Double(p) * fraction), p - 1)
        guard maxRemove > 0 else { return }
        let wsOffset = Self.pruneStatsOffset(p) * 4
        s.fill(workspace, offset: wsOffset, bytes: Self.pruneCut * 4)
        var args = IGSPlan()
        args.i32(p); args.i32(maxRemove); args.i32(s.momentsZeroedStep); args.i32(iteration)
        args.f32(log2(Float(adamBeta2))); args.f32(Float(minOpacity)); args.f32(Self.optimizerScoreDenominatorFloor); args.u32(0)
        let blocks = igsBlocks(p, 8192)
        try s.compute { enc in
            enc.setBuffer(s.opacity, offset: 0, index: 0)
            enc.setBuffer(s.opacityMoments, offset: 0, index: 1)
            enc.setBuffer(s.opacityExponents, offset: 0, index: 2)
            enc.setBuffer(prune, offset: 0, index: 3)
            enc.setBuffer(protected, offset: 0, index: 4)
            enc.setBuffer(s.density, offset: 0, index: 5)
            args.set(enc, index: 6)
            enc.setBuffer(workspace, offset: 0, index: 7)
            enc.setBuffer(workspace, offset: wsOffset, index: 8)
            enc.dispatch(try dev.pipeline("igs_prune_select_keys"), groups: blocks, threads: 256)
            enc.setBuffer(workspace, offset: 0, index: 0)
            enc.setBuffer(workspace, offset: wsOffset, index: 1)
            args.set(enc, index: 2)
            for depth in 1...2 {
                var d = Int32(depth)
                enc.setBytes(&d, length: 4, index: 3)
                enc.dispatch(try dev.pipeline("igs_prune_select_digit"), groups: blocks, threads: 256)
            }
            enc.setBuffer(prune, offset: 0, index: 3)
            enc.dispatch(try dev.pipeline("igs_prune_select_mark"), groups: blocks, threads: 256)
            enc.dispatch(try dev.pipeline("igs_prune_select_ties"), groups: blocks, threads: 256)
        }
    }

    struct StructureResult {
        var live: Int, clones: Int, children: Int
        /// Nothing was gathered: the storage is too small, or `live` is above `growthCeiling`.
        var retry = false, over = false
    }

    /// StructureDensifyAndPruneCUDA: the split plan, clones and split children appended after the live Gaussians,
    /// the survivors selected and Morton-ordered, one wait for the event counts, then the gather (if all fit).
    func structureDensifyAndPruneOnce(_ parents: StructureParents, event: InstantGSDensityEvent,
                                      request: GatherRequest) throws -> StructureResult {
        let s = storage
        let n = s.count
        let capacity = s.capacity
        let probeUsed = probes ? s.probeSlotsUsed : 0
        let fullGrid = !probes
        // enqueueStructureEventPlan
        let counts = s.temp("structure_event_counts", bytes: 6 * 8)
        s.fill(counts, bytes: 6 * 8)
        let cloneGaussians = s.temp("structure_clone_gaussians", bytes: n * 8)
        let splitGaussians = s.temp("structure_split_gaussians", bytes: n * 8)
        let splitK = s.temp("structure_split_k", bytes: n * 12)
        let full = s.temp("structure_full", bytes: n * 8)
        let repeats = s.temp("structure_repeats", bytes: n * 8)
        let starts = s.temp("structure_starts", bytes: n * 8)
        let keepBits = fullGrid ? s.placeholder : s.temp("structure_keep_bits", bytes: n * 4)
        try selectFlagged(parents.clone, n: n, invert: false, out: cloneGaussians, count: counts, countOffset: 0, tag: "structure")
        try selectFlagged(parents.splitCandidates, n: n, invert: false, out: splitGaussians, count: counts, countOffset: 8,
                          tag: "structure")
        try s.compute { enc in
            enc.setBuffer(splitGaussians, offset: 0, index: 0)
            enc.setBuffer(counts, offset: 8, index: 1)
            enc.setBuffer(s.freqStats, offset: 0, index: 2)
            var a = Int32(n)
            enc.setBytes(&a, length: 4, index: 3)
            enc.setBuffer(splitK, offset: 0, index: 4)
            enc.setBuffer(full, offset: 0, index: 5)
            enc.dispatch(try dev.pipeline("igs_plan_split_grid"), groups: igsBlocks(n, 256), threads: 256)
            var args = IGSPlan()
            args.i32(n); args.f32(Float(settings.probeSplitRatioThreshold)); args.f32(Float(settings.probeLossRatioThreshold))
            args.f32(Float(Self.probeLossEpsilon)); args.u32(fullGrid ? 1 : 0); args.u32(0)
            enc.setBuffer(counts, offset: 8, index: 0)
            enc.setBuffer(splitGaussians, offset: 0, index: 1)
            enc.setBuffer(splitK, offset: 0, index: 2)
            enc.setBuffer(full, offset: 0, index: 3)
            enc.setBuffer(fullGrid ? s.placeholder : s.probeSlot, offset: 0, index: 4)
            enc.setBuffer(fullGrid ? s.placeholder : s.probeCount, offset: 0, index: 5)
            enc.setBuffer(fullGrid ? s.placeholder : s.probeLossgrad, offset: 0, index: 6)
            args.set(enc, index: 7)
            enc.setBuffer(keepBits, offset: 0, index: 8)
            enc.setBuffer(repeats, offset: 0, index: 9)
            enc.setBuffer(counts, offset: 3 * 8, index: 10)
            enc.dispatch(try dev.pipeline("igs_split_parent_keep_count"), groups: igsBlocks(n, 128), threads: 128)
        }
        try exclusiveChildSum(repeats, starts, n: n)
        try s.compute { enc in
            var args = IGSPlan()
            args.i64(n); args.i64(capacity); args.i64(probeUsed); args.i32(probes ? 1 : 0); args.i32(0)
            enc.setBuffer(starts, offset: 0, index: 0)
            enc.setBuffer(repeats, offset: 0, index: 1)
            enc.setBuffer(counts, offset: 0, index: 2)
            args.set(enc, index: 3)
            enc.dispatch(try dev.pipeline("igs_split_plan_totals"), groups: 1, threads: 1)
        }
        // emitStructureChildrenAndSelectSurvivors
        let room = Swift.max(capacity - n, 1)
        let childParents = s.temp("structure_child_parents", bytes: room * 8)
        let parentMarks = s.temp("structure_parent_marks", bytes: capacity)
        func gridStride(_ upper: Int) -> Int { Swift.max(1, Swift.min(igsBlocks(upper, 256), 1024)) }
        try s.compute { enc in
            var plan = IGSPlan()
            let fields: [InstantGSStorage.Tensor] = [.xyz, .dc, .opacity, .scale, .rotation]
            for (i, t) in fields.enumerated() {
                plan.pointer(s.buffer(t))
                plan.i64(t.rowBytes)
                plan.pad(to: (i + 1) * 16)
            }
            plan.pad(to: 8 * 16)
            plan.i32(fields.count)
            plan.pad(to: 136)
            var args = IGSPlan()
            args.i64(n); args.i64(probeUsed); args.u32(probes ? 1 : 0); args.u32(0)
            plan.set(enc, index: 0)
            enc.setBuffer(counts, offset: 0, index: 1)
            enc.setBuffer(cloneGaussians, offset: 0, index: 2)
            args.set(enc, index: 3)
            enc.setBuffer(probes ? s.probeSlot : s.placeholder, offset: 0, index: 4)
            enc.dispatch(try dev.pipeline("igs_densify_and_clone"), groups: gridStride(n), threads: 256)
        }
        s.fill(parentMarks, bytes: capacity)
        if capacity > n {
            try s.compute { enc in
                var args = IGSPlan()
                args.i32(n); args.u32(fullGrid ? 1 : 0); args.i64(probeUsed)
                args.f32(Float(settings.structureChildScalePower)); args.f32(Float(settings.structureChildOpacityScale))
                args.u32(probes ? 1 : 0); args.u32(0)
                enc.setBuffer(counts, offset: 0, index: 0)
                enc.setBuffer(splitGaussians, offset: 0, index: 1)
                enc.setBuffer(splitK, offset: 0, index: 2)
                enc.setBuffer(starts, offset: 0, index: 3)
                enc.setBuffer(keepBits, offset: 0, index: 4)
                args.set(enc, index: 5)
                enc.setBuffer(childParents, offset: 0, index: 6)
                enc.setBuffer(parentMarks, offset: 0, index: 7)
                enc.setBuffer(s.xyz, offset: 0, index: 8)
                enc.setBuffer(s.scale, offset: 0, index: 9)
                enc.setBuffer(s.rotation, offset: 0, index: 10)
                enc.setBuffer(s.dc, offset: 0, index: 11)
                enc.setBuffer(s.opacity, offset: 0, index: 12)
                enc.setBuffer(probes ? s.probeSlot : s.placeholder, offset: 0, index: 13)
                enc.dispatch(try dev.pipeline("igs_densify_and_split"), groups: gridStride(capacity - n), threads: 256)
            }
        }
        let survivorMask = s.temp("structure_survivor_mask", bytes: capacity)
        try encodePruneMask(gaussianCount: capacity, liveKind: 2, n: n, liveCounts: counts, survivors: true,
                            minOpacity: settings.pruneMinOpacity, custom: parents.prune, customCount: n, parents: parentMarks,
                            out: survivorMask)
        let survivorIndices = s.temp("structure_survivor_indices", bytes: capacity * 8)
        try selectFlagged(survivorMask, n: capacity, invert: false, out: survivorIndices, count: counts, countOffset: 5 * 8,
                          tag: "survivors")
        // beginEventReadback; the Morton order is queued behind it
        let readback = s.flush()
        let order = try enqueueMortonOrder(kept: survivorIndices, upper: capacity, count: counts, countOffset: 5 * 8,
                                           gate: counts, gateOffset: 4 * 8, lo: 1, hi: Int64.max)
        s.flush()
        let gather = s.prepareGather(request, reblockOnly: false)
        try s.wait(readback)
        let host = Array(UnsafeBufferPointer(start: counts.pointer(Int64.self), count: 6)).map { Int($0) }
        lastCounts = ["clones": host[0], "split parents": host[1], "children": host[2], "fits": host[4], "survivors": host[5]]
        guard host[3] == 0 else { throw InstantGSDensityError.splitGridOverflow }
        if host[4] == 0 { return StructureResult(live: 0, clones: host[0], children: host[2], retry: true) }
        if let growthCeiling, host[5] > Swift.max(growthCeiling, n) {
            return StructureResult(live: host[5], clones: host[0], children: host[2], over: true)
        }
        guard host[5] > 0 else { throw InstantGSDensityError.noSurvivors("structure_densify_and_prune") }
        try s.gatherGaussians(gather, indices: order, m: host[5],
                              sources: .of(n, cloneSources: cloneGaussians, cloneCount: host[0],
                                           splitParents: host[2] > 0 ? childParents : nil, splitCount: host[2]))
        return StructureResult(live: host[5], clones: host[0], children: host[2])
    }

    /// Drops parents to clone and split, evenly over the Gaussians' Morton order, so that an event that would end with
    /// `live` Gaussians ends with about `growthCeiling` at most. The GPU is done with the masks.
    func thinGrowth(_ parents: StructureParents, live: Int, ceiling: Int) {
        let n = storage.count
        let share = Double(Swift.max(ceiling - n, 0)) / Double(live - n)
        for buffer in [parents.clone, parents.splitCandidates] {
            let mask = buffer.pointer(UInt8.self)
            var due = 0.0
            for i in 0..<n where mask[i] != 0 {
                due += share
                if due >= 1 { due -= 1 } else { mask[i] = 0 }
            }
        }
    }

    /// structureDensifyWithCapacityRetry: grow the storage, or compact the probe slots, until the event fits; with a
    /// `growthCeiling`, also select less until the result does.
    func structureDensifyWithCapacityRetry(_ parents: StructureParents, event: InstantGSDensityEvent) throws -> (live: Int, added: Int) {
        let s = storage
        let gaussianCount = s.count
        let coefficients = event.shRestCoefficients
        let request = GatherRequest(groups: s.gatherGroups(DensityRetain(structure: false, densification: false)),
                                    skipMoments: true, adamCoefficients: coefficients, parameterCoefficients: coefficients,
                                    momentReset: false, roundingStep: UInt32(event.iteration))
        while true {
            let result = try structureDensifyAndPruneOnce(parents, event: event, request: request)
            let added = result.clones + result.children
            if result.over, let growthCeiling {
                if growthCutAt?.iteration != event.iteration { growthCutAt = (event.iteration, result.live) }
                thinGrowth(parents, live: result.live, ceiling: growthCeiling)
                continue
            }
            if result.retry {
                if gaussianCount + added > s.capacity {
                    try s.growStorage(need: gaussianCount + added)
                } else {
                    try s.compactProbeTensors(gaussianCount)
                    s.probeSlotsUsed = gaussianCount
                }
                continue
            }
            return (result.live, added)
        }
    }

    /// densifyAndPrune (structure): densify, then reset the opacity to the 0.8 ceiling, zero the moments and the
    /// accumulated statistics, and drop the structure statistics after the last structure event.
    func structureDensifyAndPrune(_ event: InstantGSDensityEvent) throws {
        let s = storage
        let retain = event.retained
        let parents = try selectStructureParents(event)
        let retainProbeSlots = retain.structure && probes
        let result = try structureDensifyWithCapacityRetry(parents, event: event)
        let live = result.live
        let probeClearEnd = s.probeSlotsUsed + result.added
        var accumulators: [InstantGSStorage.WordRange] = []
        if retain.structure {
            accumulators.append(.init(buffer: s.freqStats, words: live * 3))
            if probes {
                accumulators.append(.init(buffer: s.probeCount, words: probeClearEnd * InstantGSStorage.probeCells))
                accumulators.append(.init(buffer: s.probeLossgrad, words: probeClearEnd * InstantGSStorage.probeCells))
            }
        }
        if retain.densification { accumulators.append(.init(buffer: s.density, words: live * 3)) }
        s.probeSlotsUsed = probes ? live : 0
        s.count = live
        s.momentsZeroedStep = event.iteration
        try s.updateOpacityAndZeroMoments(ceiling: true, value: Self.opacityCeiling, moments: s.momentTensors(live),
                                          resetSlots: retainProbeSlots, pairOverflow: nil)
        try s.zeroTensors(accumulators)
        if !retain.structure {
            s.releaseStructureStatistics()
            s.probeSlotsUsed = 0
            s.gatherGroupCache.removeAll()
        }
    }

    // MARK: long-axis split

    /// selectLongAxisParents: score = |mean abs gradient| · (0.8 + 25 (1 - r)¹¹) with r the gradient consistency.
    func selectLongAxisParents(opacityGate: Bool) throws -> MTLBuffer {
        let s = storage
        let n = s.count
        let mask = s.temp("long_axis_parent_mask", bytes: n)
        var args = IGSPlan()
        args.u32(n); args.f32(Float(settings.densifySplitThreshold))
        args.f32(Float(opacityGate ? settings.densifyChildOpacityScale : 0)); args.f32(Float(opacityGate ? settings.pruneMinOpacity : 0))
        args.f32(0.8); args.f32(25.0); args.f32(1.0e-8); args.u32(opacityGate ? 1 : 0)
        try s.compute { enc in
            enc.setBuffer(s.density, offset: 0, index: 0)
            enc.setBuffer(opacityGate ? s.opacity : s.placeholder, offset: 0, index: 1)
            args.set(enc, index: 2)
            enc.setBuffer(mask, offset: 0, index: 3)
            enc.dispatch(try dev.pipeline("igs_select_long_axis_parents"), groups: igsBlocks(n, 256), threads: 256)
        }
        if growthStopped { s.fill(mask, bytes: n) }
        return mask
    }

    enum LongAxisOutcome { case growStorage(children: Int), gathered(live: Int, probeSlotsUsed: Int) }

    /// LongAxisSplitAndPruneCUDA.
    func longAxisSplitAndPruneOnce(_ parents: MTLBuffer, probesRead: Bool, probeUsed: Int,
                                   request: GatherRequest) throws -> LongAxisOutcome {
        let s = storage
        let n = s.count
        let capacity = s.capacity
        let hasProbe = probesRead
        let out = s.temp("long_axis_counts", bytes: 16)
        let maskGaussians = Swift.min(2 * n, capacity)
        let gaussians = s.temp("long_axis_parents", bytes: n * 8)
        let survivorMask = s.temp("long_axis_survivor_mask", bytes: maskGaussians)
        let kept = s.temp("long_axis_kept", bytes: maskGaussians * 8)
        try selectFlagged(parents, n: n, invert: false, out: gaussians, count: out, countOffset: 0, tag: "long_axis")
        // DENSIFICATION::longAxisSplit
        let splitBlocks = igsBlocks(n, 128)
        let probeTensors: [MTLBuffer] = hasProbe ? [s.probeCount, s.probeLossgrad] : []
        let probeWords = InstantGSStorage.probeCells
        let probeWindowsPerTensor = (probeWords * 4 + 12 + 15) >> 4
        let probeWindows = probeTensors.count * probeWindowsPerTensor
        let maxElements = n * (1 + probeWindows)
        precondition(maxElements < (1 << 32), "long_axis_split_and_prune: units must be below 4294967296, got \(maxElements)")
        let probeBlocks = probeTensors.isEmpty ? 0 : Swift.min(Swift.max(igsBlocks(maxElements, 128), 1), 2048)
        let shrink = Float(settings.densifyChildShrink)
        let logLong = log(Swift.max(1.0 - shrink, 1e-6 as Float))
        let logOther = 0.5 * log(Swift.max(Float(1).addingProduct(-shrink, shrink), 1e-6 as Float))
        var args = IGSPlan()
        args.i64(capacity); args.i64(hasProbe ? probeUsed : 0); args.i32(n)
        args.f32(logLong); args.f32(logOther); args.f32(Float(settings.densifyChildOpacityScale)); args.f32(Float(settings.densifyChildOffset))
        args.u32(splitBlocks); args.u32(probeWindows); args.u32(hasProbe ? 1 : 0)
        for k in 0..<4 { args.pointer(k < probeTensors.count ? probeTensors[k] : nil) }
        for k in 0..<4 { args.i32(k < probeTensors.count ? probeWords : 0) }
        args.i32(probeTensors.count); args.u32(0)
        args.pad(to: 104)
        try s.compute { enc in
            enc.setBuffer(out, offset: 0, index: 0)
            enc.setBuffer(gaussians, offset: 0, index: 1)
            args.set(enc, index: 2)
            enc.setBuffer(s.xyz, offset: 0, index: 3)
            enc.setBuffer(s.scale, offset: 0, index: 4)
            enc.setBuffer(s.rotation, offset: 0, index: 5)
            enc.setBuffer(s.dc, offset: 0, index: 6)
            enc.setBuffer(s.opacity, offset: 0, index: 7)
            enc.setBuffer(hasProbe ? s.probeSlot : s.placeholder, offset: 0, index: 8)
            enc.dispatch(try dev.pipeline("igs_long_axis_split"), groups: splitBlocks + probeBlocks, threads: 128)
        }
        try encodePruneMask(gaussianCount: maskGaussians, liveKind: 1, n: n, liveCounts: out, survivors: true,
                            minOpacity: settings.densifyPruneMinOpacity, custom: nil, customCount: 0, parents: nil,
                            out: survivorMask)
        try selectFlagged(survivorMask, n: maskGaussians, invert: false, out: kept, count: out, countOffset: 8, tag: "long_axis")
        let readback = s.flush()
        let order = try enqueueMortonOrder(kept: kept, upper: maskGaussians, count: out, countOffset: 8, gate: out,
                                           gateOffset: 0, lo: Int64.min, hi: Int64(capacity - n))
        s.flush()
        var gather = s.prepareGather(request, reblockOnly: false)
        try s.wait(readback)
        let k = Int(out.pointer(Int64.self)[0]), survivors = Int(out.pointer(Int64.self)[1])
        lastCounts = ["children": k, "survivors": survivors]
        if n + k > capacity { return .growStorage(children: k) }
        guard survivors > 0 else { throw InstantGSDensityError.noSurvivors("long_axis_split_and_prune") }
        let probeFull = hasProbe && probeUsed + k > capacity
        var firstChildSlot = probeUsed
        if probeFull {
            try s.compactProbeTensors(n)
            firstChildSlot = n
            try s.assignProbeSlots(first: n, base: firstChildSlot, k: k)
            var allCoefficients = request
            allCoefficients.parameterCoefficients = 15
            gather = s.prepareGather(allCoefficients, reblockOnly: false)
        }
        try s.gatherGaussians(gather, indices: order, m: survivors, sources: .of(n, cloneSources: gaussians, cloneCount: k))
        return .gathered(live: survivors, probeSlotsUsed: hasProbe ? firstChildSlot + k : probeUsed)
    }

    /// longAxisSplitAndRebind: select, split (growing the storage until the children fit), rebind, and the decay
    /// with zeroed moments when the opacity reset falls on this event.
    func longAxisSplitAndRebind(_ event: InstantGSDensityEvent, probesRead: Bool, resetMoments: Bool) throws {
        let s = storage
        let parents = try selectLongAxisParents(opacityGate: event.plan.kind == .longAxisWithOpacityGate)
        let gaussianCount = s.count
        let probeUsed = s.probeSlotsUsed
        let coefficients = event.shRestCoefficients
        let request = GatherRequest(groups: s.gatherGroups(event.retained), skipMoments: resetMoments,
                                    adamCoefficients: coefficients, parameterCoefficients: coefficients, momentReset: true,
                                    momentResetMask: parents, momentResetFrom: gaussianCount,
                                    roundingStep: UInt32(event.iteration))
        var live = 0
        loop: while true {
            switch try longAxisSplitAndPruneOnce(parents, probesRead: probesRead, probeUsed: probeUsed, request: request) {
            case .growStorage(let children):
                try s.growStorage(need: gaussianCount + children)
            case .gathered(let survivors, let used):
                s.probeSlotsUsed = used
                live = survivors
                break loop
            }
        }
        s.count = live
        if resetMoments { try decayOpacity(event, clearMoments: true) }
    }

    // MARK: opacity prune

    /// PruneMaskCUDA: opacity below prune_min_opacity (or a scale above prune_max_scale, when set).
    func pruneMask() throws -> MTLBuffer {
        let n = storage.count
        let mask = storage.temp("opacity_prune_mask", bytes: n)
        try encodePruneMask(gaussianCount: n, liveKind: 0, n: n, liveCounts: nil, survivors: false,
                            minOpacity: settings.pruneMinOpacity, custom: nil, customCount: 0, parents: nil, out: mask)
        return mask
    }

    /// gatherMortonOrderedGaussians / GatherSurvivorsCUDA: the unpruned Gaussians gathered in Morton order; when
    /// none is pruned and the event allows it, the storage is only re-blocked in place order.
    func gatherMortonOrderedGaussians(_ event: InstantGSDensityEvent, pruneMask mask: MTLBuffer) throws {
        let s = storage
        let n = s.count
        let request = s.historyGatherRequest(event.retained, coefficients: event.shRestCoefficients, iteration: event.iteration)
        let reuse = event.plan.reuseMortonOrderIfUnchanged
        let kept = s.temp("survivors_kept", bytes: n * 8)
        let count = s.temp("survivors_count", bytes: 16)
        try selectFlagged(mask, n: n, invert: true, out: kept, count: count, countOffset: 0, tag: "survivors")
        let readback = s.flush()
        if reuse {
            try s.wait(readback)
            if Int(count.pointer(Int64.self)[0]) == n {
                try s.gatherGaussians(s.prepareGather(request, reblockOnly: true), indices: kept, m: n, sources: .none)
                lastCounts["prune survivors"] = n
                return
            }
        }
        let order = try enqueueMortonOrder(kept: kept, upper: n, count: count, countOffset: 0, gate: nil, lo: 0, hi: 0)
        s.flush()
        let gather = s.prepareGather(request, reblockOnly: false)
        if !reuse { try s.wait(readback) }
        let m = Int(count.pointer(Int64.self)[0])
        lastCounts["prune survivors"] = m
        guard m > 0 else { throw InstantGSDensityError.noSurvivors("gather_survivors") }
        try s.gatherGaussians(gather, indices: order, m: m, sources: .none)
        s.count = m
    }
}
