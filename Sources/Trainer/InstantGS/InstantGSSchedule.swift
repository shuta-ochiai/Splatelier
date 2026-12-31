// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Arguments and training schedule of the InstantGS port: arguments/__init__.py and arguments/schedule.py of
// InstantGS (Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won). Every upstream training argument is
// here with its default; the schedule compiles them into per-iteration settings and density events.

import Foundation

/// Upstream's training arguments (add_scene_arguments / add_training_arguments) with their defaults.
public struct InstantGSOptions: Sendable {
    // scene
    public var whiteBackground = false
    public var pcdInitOpacity = 0.2
    public var initialCapacity = 2_000_000
    // schedule
    public var iterations = 1000
    public var shDegreeIterations = [150, 350, 550]
    public var resDownscales: [Double] = [4.0, 2.0]
    public var resDownscaleUntilIter = [400, 600]
    public var batchSizes = [4, 2]
    public var batchSizeUntilIter = [800]
    // learning rates
    public var positionLRInit = 0.00016
    public var positionLRFinal = 5e-06
    public var featureLR = 0.0025
    public var featureRestLR = 0.00065
    public var opacityLR = 0.05
    public var scalingLRInit = 0.04
    public var scalingLRFinal = 0.01
    public var rotationLRInit = 0.004
    public var rotationLRFinal = 0.002
    // Adam
    public var adamBeta1 = 0.6
    public var adamBeta2 = 0.9985
    public var adamEps = 1e-8
    public var sparseAdamFromIter = 0
    public var emaDecay = 0.98
    // loss
    public var lambdaDSSIM = 0.2
    public var lambdaL2 = 6.0
    public var lambdaOpacityEntropy = 0.03
    public var opacityEntropyWindow = 100
    public var opacityEntropyStride = 2
    public var lambdaScaleReg = 1e-07
    // densification
    public var densificationInterval = 40
    public var densifyFromIter = 60
    public var densifyUntilIter = 700
    public var densifyGradAbsThreshold = 0.0005
    public var densifyGradConsistencyThresholdMult = 1.5
    public var densifyPruneMinOpacity = 0.005
    public var densifyChildShrink = 0.45
    public var densifyChildOffset = 1.0
    public var densifyChildOpacityScale = 0.8
    // structure densification
    public var structureDensificationInterval = 200
    public var opacityResetAfterStructureDensify = 50
    public var opacityResetDecay = 0.9
    public var structureGradThreshold = 0.0002
    public var structureGradAbsThreshold = 0.0002
    public var percentDense = 0.001
    public var importanceScoreThreshold = 0.5
    public var splitRatioThreshold = 0.8
    public var splitRatioGradThreshold = 1e-05
    public var structureChildScalePower = 1.0
    public var structureChildOpacityScale = 1.0
    // pruning
    public var pruneRatioThreshold = 0.8
    public var pruneMinOpacity = 0.05
    public var pruneMaxScale = 0.0
    public var pruneIterations = [500, 750]
    public var optimizerPruneFraction = 0.25
    // probe
    public var probeRadius = 1.0
    public var probeSplitRatioThreshold = 0.6
    public var probeLossRatioThreshold = 0.7
    // frequency statistics
    public var freqStatsInterval = 20
    public var freqOpacityThreshold = 0.4
    public var freqTransmittanceThreshold = 0.9
    public var etaHighThreshold = 0.75
    public var etaLowThreshold = 0.1
    // scene bounds
    public var noSampleBboxFaces = false
    public var compactBoxMult = 1.0

    public init() {}

    /// full_eval.py's `--preset quality` overrides (supported; the default preset is the parity and evaluation
    /// target). `lambdaL2` is per dataset there (50 for Mip-NeRF360, 15 otherwise) and is left to the caller.
    public static var quality: InstantGSOptions {
        var o = InstantGSOptions()
        o.iterations = 1600
        o.batchSizes = [8, 2]
        o.batchSizeUntilIter = [900]
        o.resDownscales = [8, 4, 2]
        o.resDownscaleUntilIter = [400, 500, 750]
        o.shDegreeIterations = [50, 150, 300]
        o.structureDensificationInterval = 100
        o.densifyUntilIter = 900
        o.pruneIterations = Array(stride(from: 400, through: 1000, by: 50))
        o.pruneMinOpacity = 0.01
        o.optimizerPruneFraction = 0.1
        o.lambdaOpacityEntropy = 0.001
        o.densifyGradConsistencyThresholdMult = 1.15
        o.structureChildScalePower = 0.5
        o.densifyChildShrink = 0.2
        o.densifyChildOpacityScale = 0.5
        o.positionLRFinal = 0.000001
        o.scalingLRInit = 0.02
        o.scalingLRFinal = 0.005
        return o
    }
}

/// arguments/schedule.py, compiled.
public struct InstantGSSchedule {
    public struct DensityEvent: Equatable {
        public var structureDensify = false
        public var longAxisSplit = false
        public var reset = false
        public var prune = false
    }

    public enum DensityKind { case none, structure, structureWithOptimizerPrune, longAxis, longAxisWithOpacityGate }
    public enum OpacityDecayPlacement { case none, duringLongAxisRebind, afterStructureCap, standalone }
    public enum EmaOrder { case none, afterAdamWithoutDensity, afterDensity }

    public struct DensityStep {
        public var kind = DensityKind.none
        public var opacityDecayPlacement = OpacityDecayPlacement.none
        public var opacityPrune = false
        public var scheduled = false
        public var movesGaussians = false
        public var invalidatesTileOrder = false
        public var downscaledTarget = false
        public var reuseMortonOrderIfUnchanged = false
        public var emaOrder = EmaOrder.none
        public var optimizerPruneFraction = 0.0
    }

    public struct IterationSettings {
        public var batchSize: Int
        public var resolutionIndex: Int     // 0 full, k ≥ 1: resolutionSchedule[k - 1]
        public var collectFrequencyStats: Bool
        public var collectDensificationStats: Bool
        public var entropyWeight: Double
        public var useSparseAdam: Bool
        public var shDegree: Int
        public var scaleReg: Double
    }

    public var resolutionSchedule: [(scale: Double, end: Int)]
    public var densityEvents: [Int: DensityEvent]
    public var steps: [DensityStep]
    public var settings: [IterationSettings]
    public var structureStatsUntil: Int
    public var densificationStatsUntil: Int
    public var lastOptimizerPrune: Int
    /// The first scheduled event at full resolution after downscaled draws (the downscaled targets are released).
    public var downscaledReleaseIteration: Int
    public var windowSteps: Int
    public var emaDecay: Double

    public static func densificationRange(_ o: InstantGSOptions, interval: Int) -> StrideTo<Int> {
        let first = Swift.max(1, o.densifyFromIter / interval + 1) * interval
        return stride(from: first, to: Swift.min(o.densifyUntilIter, o.iterations), by: interval)
    }

    public init(options o: InstantGSOptions) {
        resolutionSchedule = zip(o.resDownscales, o.resDownscaleUntilIter)
            .filter { $0.0 > 1 && $0.1 > 1 && o.iterations > 1 }.map { (scale: $0.0, end: $0.1) }
        let cutoffs = resolutionSchedule.map(\.end)
        var degrees: [Int: Int] = [:]
        for (degree, step) in o.shDegreeIterations.enumerated() { degrees[step] = degree + 1 }
        let structure = Array(Self.densificationRange(o, interval: o.structureDensificationInterval))
        let structureSet = Set(structure)
        let structureStop = Swift.min(o.densifyUntilIter, o.iterations)
        let longAxis = Set(Self.densificationRange(o, interval: o.densificationInterval)).subtracting(structureSet)
        let delay = o.opacityResetAfterStructureDensify
        var resets = Set<Int>()
        if delay != 0 { for i in structureSet where i + delay < structureStop { resets.insert(i + delay) } }
        let prune = Set(o.pruneIterations)
        var events: [Int: DensityEvent] = [:]
        for i in structureSet.union(longAxis).union(resets).union(prune) {
            events[i] = DensityEvent(structureDensify: structureSet.contains(i), longAxisSplit: longAxis.contains(i),
                                     reset: resets.contains(i), prune: prune.contains(i))
        }
        densityEvents = events

        // iteration plan
        var plan: [(batch: Int, resolution: Int)] = []
        let batchStarts = [0] + o.batchSizeUntilIter
        let batchEnds = o.batchSizeUntilIter + [o.iterations + 1]
        for (k, size) in o.batchSizes.enumerated() {
            let start = batchStarts[k], end = Swift.min(batchEnds[k], o.iterations + 1)
            guard start < end else { continue }
            for i in start..<end {
                // bisect.bisect_right(cutoffs, i)
                let index = cutoffs.filter { $0 <= i }.count
                let resolution = (0 < i && i < o.iterations && index < cutoffs.count) ? index + 1 : 0
                plan.append((size, resolution))
            }
        }

        // compile
        let structureUntil = events.filter { $0.value.structureDensify }.map(\.key).max() ?? -1
        let densificationUntil = events.filter { $0.value.structureDensify || $0.value.longAxisSplit }.map(\.key).max() ?? -1
        let lastIteration = plan.count - 1
        let tail = Swift.max(1, Swift.max(o.densifyUntilIter, events.filter { $0.value.prune }.map(\.key).max() ?? -1))
        let tailStart = (o.emaDecay > 0 && tail < lastIteration) ? tail : -1
        windowSteps = tailStart >= 0 ? lastIteration - 1 - tailStart : 0
        lastOptimizerPrune = o.optimizerPruneFraction != 0 ? structureUntil : -1
        var entropyWeight = [Double](repeating: 0, count: plan.count)
        if o.lambdaOpacityEntropy > 0 {
            for (i, event) in events where event.structureDensify {
                var j = i + 1
                while j < Swift.min(lastIteration, i + o.opacityEntropyWindow + 1) {
                    entropyWeight[j] = o.lambdaOpacityEntropy
                    j += o.opacityEntropyStride
                }
            }
        }
        var steps: [DensityStep] = []
        var settings: [IterationSettings] = []
        var degree = 0
        var downscaledRelease = 0
        var sawDownscaled = false
        for (i, entry) in plan.enumerated() {
            let scheduled = events[i] != nil
            if scheduled && entry.resolution == 0 && sawDownscaled && downscaledRelease == 0 { downscaledRelease = i }
            sawDownscaled = sawDownscaled || entry.resolution != 0
            let e = events[i] ?? DensityEvent()
            var kind = DensityKind.none
            if e.structureDensify {
                kind = o.optimizerPruneFraction != 0 ? .structureWithOptimizerPrune : .structure
            } else if e.longAxisSplit {
                kind = e.prune ? .longAxisWithOpacityGate : .longAxis
            }
            var decay = OpacityDecayPlacement.none
            if e.reset {
                decay = e.structureDensify ? .afterStructureCap : e.longAxisSplit ? .duringLongAxisRebind : .standalone
            }
            var ema = EmaOrder.none
            if i == tailStart { ema = scheduled ? .afterDensity : .afterAdamWithoutDensity }
            steps.append(DensityStep(
                kind: kind, opacityDecayPlacement: decay, opacityPrune: e.prune, scheduled: scheduled,
                movesGaussians: e.structureDensify || e.longAxisSplit || e.prune,
                invalidatesTileOrder: e.structureDensify || e.prune, downscaledTarget: entry.resolution != 0,
                reuseMortonOrderIfUnchanged: e.structureDensify || e.longAxisSplit, emaOrder: ema,
                optimizerPruneFraction: e.structureDensify ? o.optimizerPruneFraction : 0))
            degree = degrees[i] ?? degree
            settings.append(IterationSettings(
                batchSize: entry.batch, resolutionIndex: entry.resolution,
                collectFrequencyStats: i <= structureUntil && i % o.freqStatsInterval == 0,
                collectDensificationStats: i <= densificationUntil, entropyWeight: entropyWeight[i],
                useSparseAdam: i >= o.sparseAdamFromIter, shDegree: degree,
                scaleReg: i <= o.densifyUntilIter ? o.lambdaScaleReg : 0))
        }
        self.steps = steps
        self.settings = settings
        downscaledReleaseIteration = downscaledRelease
        structureStatsUntil = structureUntil
        densificationStatsUntil = densificationUntil
        emaDecay = o.emaDecay
    }
}

/// CPython's `random` (MT19937 seeded with init_by_array, shuffle via _randbelow_with_getrandbits), so the
/// camera order matches upstream's under `safe_state` (random.seed(0)).
public struct PythonRandom {
    private var mt = [UInt32](repeating: 0, count: 624)
    private var index = 625

    public init(seed: UInt32) {
        initGenrand(19650218)
        let key = [seed]
        var i = 1, j = 0
        for _ in 0..<Swift.max(624, key.count) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) &* 1664525)) &+ key[j] &+ UInt32(j)
            i += 1; j += 1
            if i >= 624 { mt[0] = mt[623]; i = 1 }
            if j >= key.count { j = 0 }
        }
        for _ in 0..<623 {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) &* 1566083941)) &- UInt32(i)
            i += 1
            if i >= 624 { mt[0] = mt[623]; i = 1 }
        }
        mt[0] = 0x80000000
        index = 624
    }

    private mutating func initGenrand(_ s: UInt32) {
        mt[0] = s
        for i in 1..<624 { mt[i] = 1812433253 &* (mt[i - 1] ^ (mt[i - 1] >> 30)) &+ UInt32(i) }
        index = 624
    }

    public mutating func genrandUInt32() -> UInt32 {
        if index >= 624 {
            for k in 0..<624 {
                let y = (mt[k] & 0x80000000) | (mt[(k + 1) % 624] & 0x7fffffff)
                mt[k] = mt[(k + 397) % 624] ^ (y >> 1) ^ ((y & 1) != 0 ? 0x9908b0df : 0)
            }
            index = 0
        }
        var y = mt[index]
        index += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9d2c5680
        y ^= (y << 15) & 0xefc60000
        y ^= y >> 18
        return y
    }

    /// getrandbits(k) for 0 < k <= 32.
    public mutating func getrandbits(_ k: Int) -> UInt32 { genrandUInt32() >> UInt32(32 - k) }

    public mutating func randbelow(_ n: Int) -> Int {
        let k = (Int.bitWidth - n.leadingZeroBitCount)
        var r = Int(getrandbits(k))
        while r >= n { r = Int(getrandbits(k)) }
        return r
    }

    public mutating func shuffle<T>(_ x: inout [T]) {
        guard x.count > 1 else { return }
        for i in stride(from: x.count - 1, to: 0, by: -1) {
            let j = randbelow(i + 1)
            x.swapAt(i, j)
        }
    }
}

/// scene/__init__.py's training camera shuffle and scene/cameras.py sample_camera_batches (all views of one
/// shape): the per-iteration batches as indices into `scene.views`.
public enum InstantGSCameraBatches {
    /// random.shuffle(train.indices), random.shuffle(test.indices): the camera order (row → view index, views
    /// sorted by image name) and the generator after both shuffles (`testCount` views held out by `--eval`).
    public static func cameraOrder(viewCount: Int, testCount: Int = 0, seed: UInt32 = 0) -> (order: [Int], random: PythonRandom) {
        var random = PythonRandom(seed: seed)
        var shuffled = Array(0..<viewCount)          // rows sorted by image name
        random.shuffle(&shuffled)                     // random.shuffle(train.indices)
        var test = Array(0..<testCount)
        random.shuffle(&test)                         // random.shuffle(test.indices)
        return (shuffled, random)
    }

    /// Scene's camera shuffle and CameraSet.sample_camera_batches: each iteration's batch as view indices.
    /// `viewShapes` (per view) keeps a batch to one image size, as upstream's resolution keys do.
    public static func sample(viewCount: Int, schedule: InstantGSSchedule, iterations: Int, seed: UInt32 = 0,
                              viewShapes: [Int]? = nil, testCount: Int = 0) -> [[Int]] {
        let order = cameraOrder(viewCount: viewCount, testCount: testCount, seed: seed)
        let shuffled = order.order
        var random = order.random
        let rows = Array(0..<viewCount)
        let shapes = rows.map { viewShapes?[shuffled[$0]] ?? 0 }
        var counts: [Int: Int] = [:]
        for shape in shapes { counts[shape, default: 0] += 1 }
        var stack = Array(rows.reversed())
        var batches: [[Int]] = []
        for iteration in 1..<iterations {
            let size = schedule.settings[iteration].batchSize
            var batch: [Int] = []
            var shape = 0
            while batch.count < size {
                if stack.isEmpty {
                    var indices = rows
                    random.shuffle(&indices)
                    stack = indices.reversed()
                }
                if batch.isEmpty {
                    batch.append(stack.removeLast())
                    shape = shapes[batch[0]]
                    continue
                }
                if batch.count == counts[shape]! { break }
                var j = stack.count - 1
                while j >= 0, shapes[stack[j]] != shape || batch.contains(stack[j]) { j -= 1 }
                if j < 0 {
                    var indices = rows
                    random.shuffle(&indices)
                    stack = indices.reversed() + stack
                    continue
                }
                batch.append(stack[j])
                stack[j] = stack[stack.count - 1]
                stack.removeLast()
            }
            batches.append(batch.map { shuffled[$0] })
        }
        return batches
    }
}
