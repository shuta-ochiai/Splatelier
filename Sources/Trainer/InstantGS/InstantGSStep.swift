// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// One training step of the InstantGS port (training/train_step.cpp and tensors.cpp backwardAndApplyAdam of
// InstantGS, Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won): forward, fused loss gradient, projected
// gradient clear with the entropy view counts, bucket backward, and the per-Gaussian backward with the fused
// Adam step.

import Foundation
import Metal

/// The per-iteration step rates (optimizer.cpp adamStepRates): learning rates divided by the first bias
/// correction, and 1/sqrt of the second.
public struct InstantGSStepRates {
    public var xyz, dc, opacity, scale, rotation, sh: Float          // step sizes (lr / (1 - β1^t))
    public var opacityLR: Float                                       // raw opacity lr (penalties)
    public var scaleLR: Float                                         // raw scale lr (scale DAR)
    public var invBiasCorrection2Sqrt: Float

    public static func at(step: Int, lrs: (xyz: Double, dc: Double, opacity: Double, scale: Double, rotation: Double,
                                           sh: Double), beta1: Double, beta2: Double) -> InstantGSStepRates {
        let correction1 = 1.0 - pow(beta1, Double(step))
        let correction2Sqrt = (1.0 - pow(beta2, Double(step))).squareRoot()
        return InstantGSStepRates(
            xyz: Float(lrs.xyz / correction1), dc: Float(lrs.dc / correction1), opacity: Float(lrs.opacity / correction1),
            scale: Float(lrs.scale / correction1), rotation: Float(lrs.rotation / correction1), sh: Float(lrs.sh / correction1),
            opacityLR: Float(lrs.opacity), scaleLR: Float(lrs.scale), invBiasCorrection2Sqrt: Float(1.0 / correction2Sqrt))
    }
}

public struct InstantGSStepSettings {
    public var degree: Int
    public var collectDensificationStats: Bool
    public var collectFrequencyStats: Bool
    public var entropyWeight: Float
    public var sparse: Bool
    public var scaleReg: Float
    public var rates: InstantGSStepRates
    public var beta1: Float
    public var beta2: Float
    public var eps: Float
    public var adamStep: Int
    public var lambdaDSSIM: Float
    public var lambdaL2: Float
    public var emaWeight: Float? = nil
    public var compactBoxMult: Float = 1
    public var background: SIMD3<Float> = .zero
    /// freq_transmittance_threshold (Execution's freq_transmittance_gate).
    public var freqTransmittanceThreshold: Double = 0.9
    /// Whether the densification statistics are bound to the Adam step (bindStep: only while the storage retains
    /// them); `collectDensificationStats` alone selects the abs-gradient backward variant.
    public var densificationStatsBound = true
    /// The app variant's near plane (InstantGSVariant.nearPlane); nil: upstream's 0.2.
    public var nearPlane: Float? = nil
}

/// The targets of a draw: one uint8 CHW image per view inside `buffer`, view v at byte `offsets[v]` (upstream's
/// per-view target pointers into the camera image stacks).
public struct InstantGSStepTargets {
    public var buffer: MTLBuffer
    public var offsets: [Int]

    public init(buffer: MTLBuffer, offsets: [Int]) {
        self.buffer = buffer
        self.offsets = offsets
    }
}

/// Optimizer's double-buffered entropy view counters (optimizer.cpp bindEntropyCounters, tensors.cpp
/// recordProjectedGradClear): each entropy step counts into the slot the previous one did not use and clears the
/// other slot on the GPU, so no host write touches counters the GPU may still read.
public final class InstantGSEntropyCounters {
    static let views = 8
    let counts: MTLBuffer          // [2, 8] int
    let reciprocals: MTLBuffer     // [2, 8] float
    var lastSlot = -1

    init(device dev: InstantGSDevice) {
        counts = dev.buffer(UInt32.self, count: 2 * Self.views)
        reciprocals = dev.buffer(Float.self, count: 2 * Self.views)
        memset(counts.contents(), 0, counts.length)
        memset(reciprocals.contents(), 0, reciprocals.length)
    }

    /// The counters as they are now, for `InstantGSRecovery` (the GPU idle): the returned closure puts them back.
    func save() -> () -> Void {
        let buffers = [counts.saved(), reciprocals.saved()], lastSlot = lastSlot
        return { [self] in
            buffers.forEach { $0() }
            self.lastSlot = lastSlot
        }
    }

    /// bindEntropyCounters: the slot of the next entropy step.
    func nextSlot() -> Int { lastSlot == 0 ? 1 : 0 }
}

/// The EMA residuals bound to a step (Optimizer::bindEmaToStep): fp16 residuals of opacity [P] and scaling [P, 3]
/// and the step's update weight β^-offset.
public struct InstantGSStepEMA {
    public var opacity: MTLBuffer
    public var scaling: MTLBuffer
    public var weight: Float
}

/// What a training-variant hook sees of a draw: the step's command buffer position is given by the hook point.
public struct InstantGSDrawContext {
    public var iteration: Int
    public var cameras: [InstantGSCamera]
    public var views: Int
    public var points: Int
    public var width: Int
    public var height: Int
    /// Training colour and dL/dpixel, fp16 px2 [B, 3, ceil(H/2), W, 2] (dL/dpixel scaled by the pixel-gradient scale).
    public var colorPx2: MTLBuffer
    public var gradientPx2: MTLBuffer?
    /// Projected gradient records [B·P, 8] (dL/dmean2D xy, dL/dconic abc, dL/dcolour rgb), abs [B·P, 2], opacity [P].
    public var projectedGrads: MTLBuffer?
    public var absGrads: MTLBuffer?
    public var opacityGrads: MTLBuffer?
    public var visibility: MTLBuffer
    public var storage: InstantGSStorage
    public var settings: InstantGSStepSettings
    /// The draw's targets, and its views as indices into `InstantGSScene.views` (empty when the caller has none).
    public var targets: InstantGSStepTargets
    public var viewIndices: [Int]
    /// The pair overflow flag word: kernels that change a variant's state skip once it is set, as the training kernels
    /// do, so a replayed call starts from the state its first encoding saw.
    public var pairOverflow: MTLBuffer
    /// The forward's per-pixel contributor words (last contributor and final transmittance, px2 layout [B, ceil(H/2), W, 2]).
    public var nContrib: MTLBuffer
    /// The forward's tile lists and splat records, for a variant's own pass over them (nil before the forward).
    public var forward: InstantGSForwardBuffers?
}

/// The forward state a variant's extra rasterizer pass reads (the bucket backward's inputs): per tile the range in the
/// sorted pair list and the largest contributor count, the pair list's splat indices (camera · P + Gaussian), the
/// packed splat records and the tile grid.
public struct InstantGSForwardBuffers {
    public var ranges: MTLBuffer
    public var pointList: MTLBuffer
    public var maxContrib: MTLBuffer
    public var means2DConicOpacity: MTLBuffer
    public var rgbOpacity: MTLBuffer
    public var totalTiles: Int
    public var tilesPerImage: Int
    public var horizontalBlocks: Int
}

/// What the `parameterGradients` hook sees of a step, before its forward: the parameters it starts from (after
/// `waitForPreviousSteps`).
public struct InstantGSParameterGradientContext {
    public var iteration: Int
    public var cameras: [InstantGSCamera]
    /// The scene views of `cameras` (indices into `InstantGSScene.views`); empty when the caller has none.
    public var viewIndices: [Int]
    public var storage: InstantGSStorage
    public var settings: InstantGSStepSettings
    /// Waits for every step committed so far, so the storage holds the parameters this step starts from.
    public var waitForPreviousSteps: () throws -> Void
}

/// Insertion points for a training variant. With every hook `nil` the faithful step encodes exactly upstream's
/// kernels, unchanged.
///
/// (e) `viewGains`: a gain per view and channel that the render is multiplied by before the loss (Splatelier's
///     photometric gains), encoded after the forward: a buffer of B × 3 floats bound to the loss's function-constant-7
///     specialisation, which scales the render by it and dL/dpixel by it on the way back; nil for none.
/// (b) `afterLoss` / `beforeOptimizer`: extra loss terms with their own gradient kernels, encoded into the step's
///     command buffer after the fused loss gradient (adding into dL/dpixel) or after the bucket backward (adding
///     into the projected / opacity gradients the fused preprocess-backward + Adam step reads).
/// (c) `afterOptimizer`: extra optimizer parameter groups, encoded after the fused Adam step with the step's rates.
/// (d) `parameterGradients`: gradients w.r.t. the raw xyz, scale, rotation and opacity of a loss outside the
///     rasterizer (the app variant's geometric regularization), computed before the step's forward from the
///     parameters it starts from: a buffer of 12 floats per Gaussian (xyz 0-2, log-scale 3-5, rotation 6-9, logit
///     opacity 10, 11 unused) for the step's P Gaussians, or nil for none. The fused preprocess-backward + Adam
///     step adds them to its own (function constant 6 of `igs_preprocess_and_step`; Gaussians the step does not
///     update, as sparse Adam leaves out Gaussians no view of the draw sees, ignore them). A replayed call asks
///     again, from the parameters it is replayed on.
public struct InstantGSTrainingHooks {
    public var viewGains: ((MTLCommandBuffer, InstantGSDrawContext) throws -> MTLBuffer?)?
    public var afterLoss: ((MTLCommandBuffer, InstantGSDrawContext) throws -> Void)?
    public var beforeOptimizer: ((MTLCommandBuffer, InstantGSDrawContext) throws -> Void)?
    public var afterOptimizer: ((MTLCommandBuffer, InstantGSDrawContext) throws -> Void)?
    public var parameterGradients: ((InstantGSParameterGradientContext) throws -> MTLBuffer?)?

    public init() {}
    public var isEmpty: Bool {
        viewGains == nil && afterLoss == nil && beforeOptimizer == nil && afterOptimizer == nil
            && parameterGradients == nil
    }
}

public enum InstantGSStepError: Swift.Error, CustomStringConvertible {
    case unsupported(String)
    public var description: String {
        switch self { case .unsupported(let what): return "InstantGS step: \(what)" }
    }
}

/// The frequency-statistics update of a frequency-statistics step (train_step.cpp: UpdateFreqStatsCUDA after
/// backwardAndApplyAdam, on the same stream): the draw's views and the statistics it updates.
public struct InstantGSStepFrequencyStatistics {
    public var cameras: [InstantGSFreqCamera]
    public var settings: InstantGSFreqSettings
    public var freqStats: MTLBuffer
    public var probeCount: MTLBuffer
    public var probeLossgradSum: MTLBuffer
    public var probeSlot: MTLBuffer
    public var probes: Bool

    public init(cameras: [InstantGSFreqCamera], settings: InstantGSFreqSettings, freqStats: MTLBuffer,
                probeCount: MTLBuffer, probeLossgradSum: MTLBuffer, probeSlot: MTLBuffer, probes: Bool) {
        self.cameras = cameras
        self.settings = settings
        self.freqStats = freqStats
        self.probeCount = probeCount
        self.probeLossgradSum = probeLossgradSum
        self.probeSlot = probeSlot
        self.probes = probes
    }
}

final class InstantGSStepper {
    let dev: InstantGSDevice
    let raster: InstantGSRasterizer
    let extent: Float

    /// Test hook run after the forward (before the loss): parity checks substitute reference buffers.
    var afterForward: ((InstantGSForwardState) -> Void)?
    /// Test hook run after the loss gradient (before the backward).
    var afterLoss: ((InstantGSForwardState) -> Void)?

    init(device: InstantGSDevice, extent: Float) {
        dev = device
        raster = InstantGSRasterizer(device: device)
        self.extent = extent
    }

    /// The projected gradient buffers of the last step: records [B·P, 8], abs [B·P, 2], opacity [P].
    var projected: MTLBuffer { raster.state.buffer("projected_grads", bytes: raster.state.B * raster.state.P * 32) }
    var absGrads: MTLBuffer { raster.state.buffer("abs_grads", bytes: raster.state.B * raster.state.P * 8) }
    var opacityGrads: MTLBuffer { raster.state.buffer("opacity_grads", bytes: raster.state.P * 4) }

    /// One training step that waits for completion (component checks). Targets are contiguous; the entropy
    /// counters start from zero.
    func step(storage: InstantGSStorage, cameras: [InstantGSCamera], targets: MTLBuffer, settings: InstantGSStepSettings,
              emaOpacity: MTLBuffer? = nil, emaScaling: MTLBuffer? = nil,
              frequency: InstantGSStepFrequencyStatistics? = nil) throws {
        let ema = settings.emaWeight.flatMap { weight in
            emaOpacity.flatMap { o in emaScaling.map { InstantGSStepEMA(opacity: o, scaling: $0, weight: weight) } }
        }
        let cb = try encodeStep(storage: storage, cameras: cameras,
                                targets: InstantGSStepTargets(buffer: targets, offsets: (0..<cameras.count).map {
                                    $0 * 3 * cameras[0].width * cameras[0].height }),
                                settings: settings, entropy: InstantGSEntropyCounters(device: dev), ema: ema,
                                frequency: frequency)
        cb.waitUntilCompleted()
        try dev.commandErrors.check(cb)
    }

    /// The last committed step. The host encodes the next step while it runs (the pair-count checks bound the
    /// lead to about one step); host work that writes shared buffers waits for it.
    private(set) var lastCommandBuffer: MTLCommandBuffer?

    /// Drops what the draws keep only within a step (`InstantGSRecovery`; the GPU idle).
    func forgetWork() {
        lastCommandBuffer = nil
        raster.state.removeAll()
    }

    func waitForLastStep() throws {
        guard let last = lastCommandBuffer else { return }
        last.waitUntilCompleted()
        try dev.commandErrors.check(last)
        lastCommandBuffer = nil
    }

    /// train_step without a host sync: the forward (exact-count draws still read their pair count back while a draw
    /// size is seeded), then loss, projected-gradient clear, bucket backward, fused preprocess backward + Adam and the frequency
    /// statistics in the forward's last command buffer, committed and returned (upstream launches the
    /// iteration's graph and returns).
    func encodeStep(storage: InstantGSStorage, cameras: [InstantGSCamera], targets: InstantGSStepTargets,
                    settings: InstantGSStepSettings, entropy: InstantGSEntropyCounters, ema: InstantGSStepEMA?,
                    frequency: InstantGSStepFrequencyStatistics?, iteration: Int = 0, trainingCall: Int64 = -1,
                    tileOrder: InstantGSTileOrderDraw? = nil,
                    hooks: InstantGSTrainingHooks = InstantGSTrainingHooks(),
                    viewIndices: [Int] = []) throws -> MTLCommandBuffer {
        // The earlier steps' too: this one replaces `lastCommandBuffer` while that may still run.
        try dev.commandErrors.check()
        if let last = lastCommandBuffer, last.status == .completed || last.status == .error {
            try dev.commandErrors.check(last)
            lastCommandBuffer = nil
        }
        if let profiler = InstantGSProfiler.shared {
            profiler.phase = "\(cameras[0].width)x\(cameras[0].height) B\(cameras.count)"
            profiler.countStep()
        }
        // The variant's extra parameter gradients, from the parameters this step starts from.
        var extraGradients: MTLBuffer?
        if let hook = hooks.parameterGradients {
            extraGradients = try hook(InstantGSParameterGradientContext(
                iteration: iteration, cameras: cameras, viewIndices: viewIndices, storage: storage, settings: settings,
                waitForPreviousSteps: { [weak self] in
                    try storage.sync()
                    try self?.waitForLastStep()
                }))
            if let extra = extraGradients, extra.length < storage.count * 12 * 4 {
                throw InstantGSStepError.unsupported("parameter gradients for \(extra.length / 48) of \(storage.count) Gaussians")
            }
        }
        var scene = storage.sceneBuffers
        scene.degree = settings.degree
        var draw = InstantGSRasterizer.DrawSettings(depthScale: extent)
        draw.nearPlane = settings.nearPlane
        draw.compactBoxMult = settings.compactBoxMult
        draw.background = settings.background
        draw.storeCov2D = settings.collectFrequencyStats
        draw.training = true
        var cb = try raster.forward(scene: scene, cameras: cameras, settings: draw, keepOpen: true,
                                    trainingCall: trainingCall, tileOrder: tileOrder)!

        let s = raster.state
        let B = s.B, P = s.P
        if let afterForward {
            cb.commit()
            cb.waitUntilCompleted()
            afterForward(s)
            cb = dev.queue.makeCommandBuffer()!
        }
        let projected = self.projected, absGrads = self.absGrads, opacityGrads = self.opacityGrads
        let words = (P + 31) / 32
        let visibility = s.buffer("visibility", bytes: B * words * 4)
        let colorPlane = s.W * 2 * ((s.H + 1) / 2)
        func context(gradient: MTLBuffer?, withGradients: Bool) -> InstantGSDrawContext {
            InstantGSDrawContext(
                iteration: iteration, cameras: cameras, views: B, points: P, width: s.W, height: s.H,
                colorPx2: s.buffer("color_px2", bytes: B * 3 * colorPlane * 2), gradientPx2: gradient,
                projectedGrads: withGradients ? projected : nil, absGrads: withGradients ? absGrads : nil,
                opacityGrads: withGradients ? opacityGrads : nil, visibility: visibility, storage: storage,
                settings: settings, targets: targets, viewIndices: viewIndices, pairOverflow: raster.replay.overflowFlag,
                nContrib: s.buffer("n_contrib", bytes: B * colorPlane * 4),
                forward: InstantGSForwardBuffers(
                    ranges: s.buffer("ranges", bytes: s.totalTiles * 8),
                    pointList: s.buffer("point_list", bytes: Swift.max(s.pairCount, 1) * 4),
                    maxContrib: s.buffer("max_contrib", bytes: s.totalTiles * 4),
                    means2DConicOpacity: s.buffer("means2D_conic_opacity", bytes: B * P * 16),
                    rgbOpacity: s.buffer("rgb_opacity", bytes: B * P * 8),
                    totalTiles: s.totalTiles, tilesPerImage: s.totalTiles / B, horizontalBlocks: (s.W + 15) / 16))
        }
        let viewGains = try hooks.viewGains?(cb, context(gradient: nil, withGradients: false))
        let gradient = try raster.encodeLoss(cb, targets: targets.buffer, offsets: targets.offsets,
                                             settings: .init(lambdaDSSIM: settings.lambdaDSSIM, lambdaL2: settings.lambdaL2),
                                             viewGains: viewGains)
        if let afterLoss {
            cb.commit()
            cb.waitUntilCompleted()
            afterLoss(s)
            cb = dev.queue.makeCommandBuffer()!
        }
        func context(withGradients: Bool) -> InstantGSDrawContext { context(gradient: gradient, withGradients: withGradients) }
        if let hook = hooks.afterLoss { try hook(cb, context(withGradients: false)) }

        // recordProjectedGradClear: the entropy step counts into its slot and clears the other one.
        let useEntropy = settings.entropyWeight != 0
        let slot = useEntropy ? entropy.nextSlot() : 0
        let slotBytes = InstantGSEntropyCounters.views * 4
        var zp = IGSParams()
        zp.u(B); zp.u(P); zp.u(useEntropy ? 1 : 0); zp.u(useEntropy ? 1 : 0)
        let e0 = cb.igsEncoder("grad clear")
        e0.setBuffer(visibility, offset: 0, index: 0)
        e0.setParams(zp, index: 1)
        e0.setBuffer(projected, offset: 0, index: 2)
        e0.setBuffer(absGrads, offset: 0, index: 3)
        e0.setBuffer(opacityGrads, offset: 0, index: 4)
        e0.setBuffer(entropy.counts, offset: slot * slotBytes, index: 5)
        e0.setBuffer(entropy.counts, offset: (1 - slot) * slotBytes, index: 6)
        e0.setBuffer(raster.replay.overflowFlag, offset: 0, index: 7)
        // zeroVisibleProjectedGradsCUDA: one thread per Gaussian, one SIMD group per visibility word (upstream's
        // 32-thread blocks); 256-thread threadgroups (P4).
        e0.dispatch(try dev.pipeline("igs_zero_projected_grads"), groups: (words + 7) / 8, threads: 256)
        if useEntropy {
            e0.setBuffer(entropy.counts, offset: slot * slotBytes, index: 0)
            e0.setBuffer(entropy.reciprocals, offset: slot * slotBytes, index: 1)
            e0.setBuffer(raster.replay.overflowFlag, offset: 0, index: 2)
            e0.dispatch(try dev.pipeline("igs_entropy_reciprocals"), groups: 1, threads: 8)
            entropy.lastSlot = slot
        }
        e0.endEncoding()

        // bucket backward
        var bp = IGSParams()
        bp.u(s.W); bp.u(s.H); bp.u((s.W + 15) / 16); bp.u(s.totalTiles / B); bp.u(P)
        bp.u(s.bucketCapacity); bp.u(s.totalTiles)
        bp.f(1.0 / InstantGSRasterizer.pixelGradientScale(s.H * s.W))
        bp.u(Self.freqTransmittanceGate(settings.freqTransmittanceThreshold))
        let bg = settings.background
        bp.u(bg != .zero ? 1 : 0)
        for c in [bg.x, bg.y, bg.z] {
            let h = Float16(c).bitPattern
            bp.u(UInt32(h) | (UInt32(h) << 16))
        }
        let cov = s.buffer("cov2D_depth", bytes: settings.collectFrequencyStats ? B * P * 20 : 16)
        let abs = settings.collectDensificationStats || settings.collectFrequencyStats
        let e1 = cb.igsEncoder("backward")
        e1.setBuffer(s.buffer("ranges", bytes: s.totalTiles * 8), offset: 0, index: 0)
        e1.setBuffer(s.buffer("point_list", bytes: Swift.max(s.pairCount, 1) * 4), offset: 0, index: 1)
        e1.setBuffer(s.buffer("bucket_offsets", bytes: s.totalTiles * 4), offset: 0, index: 2)
        e1.setBuffer(s.buffer("bucket_to_tile", bytes: s.bucketCapacity * 4), offset: 0, index: 3)
        e1.setBuffer(s.buffer("sampled_T_ar", bytes: s.bucketCapacity * 128 * 8), offset: 0, index: 4)
        e1.setBuffer(s.buffer("means2D_conic_opacity", bytes: B * P * 16), offset: 0, index: 5)
        e1.setBuffer(s.buffer("rgb_opacity", bytes: B * P * 8), offset: 0, index: 6)
        e1.setBuffer(s.buffer("n_contrib", bytes: B * colorPlane * 4), offset: 0, index: 7)
        e1.setBuffer(s.buffer("max_contrib", bytes: s.totalTiles * 4), offset: 0, index: 8)
        e1.setBuffer(s.buffer("color_px2", bytes: B * 3 * colorPlane * 2), offset: 0, index: 9)
        e1.setBuffer(gradient, offset: 0, index: 10)
        e1.setBuffer(projected, offset: 0, index: 11)
        e1.setBuffer(absGrads, offset: 0, index: 12)
        e1.setBuffer(opacityGrads, offset: 0, index: 13)
        e1.setBuffer(cov, offset: 0, index: 14)
        e1.setBuffer(s.buffer("image_plan", bytes: 8), offset: 0, index: 15)
        e1.setParams(bp, index: 16)
        // BucketQueue: the work counter, order_base and the work order of the draw's forward.
        let queue = s.buffer("bucket_queue", bytes: 8)
        e1.setBuffer(queue, offset: 0, index: 17)
        e1.setBuffer(queue, offset: 4, index: 18)
        e1.setBuffer(s.buffer("work_order", bytes: Swift.max(1, Swift.min(s.bucketCapacity,
                                                                        InstantGSRasterizer.workOrderWindow)) * 4),
                     offset: 0, index: 19)
        // A resident grid of one-SIMD-group threadgroups (upstream: min(cap blocks, resident blocks)).
        e1.dispatch(try dev.pipeline("igs_backward_buckets", constants: [2: abs, 3: settings.collectFrequencyStats]),
                    groups: raster.policy.bucketGroups(buckets: s.bucketCapacity), threads: 32)
        e1.endEncoding()
        // backward(): the draw's readback slot is due (consumed at a later draw's capacity planning).
        if s.pairSlot >= 0 { raster.replay.tracker(views: B).markDue(s.pairSlot) }

        if let hook = hooks.beforeOptimizer { try hook(cb, context(withGradients: true)) }

        // preprocess backward + Adam
        var views: [Float] = []
        var centers: [Float] = []
        for c in cameras {
            views += c.worldView
            centers += [c.center.x, c.center.y, c.center.z]
        }
        let r = settings.rates
        var sp = IGSParams()
        sp.u(B); sp.u(P); sp.i(Int32(settings.degree)); sp.u(settings.sparse ? 1 : 0)
        sp.u(settings.collectDensificationStats && settings.densificationStatsBound ? 1 : 0)
        sp.u(ema != nil ? 1 : 0)
        sp.u(s.W); sp.u(s.H)
        sp.f(r.opacityLR); sp.f(settings.entropyWeight); sp.f(1e-6); sp.f(10.0)
        sp.f(r.xyz); sp.f(r.dc); sp.f(r.opacity); sp.f(r.scale); sp.f(r.rotation); sp.f(r.sh)
        sp.f(r.scaleLR); sp.f(settings.scaleReg)
        sp.f(settings.beta1); sp.f(settings.beta2); sp.f(settings.eps)
        sp.f(r.invBiasCorrection2Sqrt)
        sp.u(settings.adamStep)
        sp.f(ema?.weight ?? 0)
        for v in 0..<8 {
            if v < B {
                let c = cameras[v]
                sp.f(1.3 * c.tanFovX); sp.f(1.3 * c.tanFovY)
                sp.f(Float(s.W) / (2.0 * c.tanFovX)); sp.f(Float(s.H) / (2.0 * c.tanFovY))
                sp.f(1.0 / c.tanFovX); sp.f(1.0 / c.tanFovY)
            } else {
                for _ in 0..<6 { sp.f(0) }
            }
        }
        let clamped = s.buffer("clamped", bytes: 3 * B * words * 4)
        let dummyHalf = s.buffer("dummy_half", bytes: 16)
        let e2 = cb.igsEncoder("preprocess bwd + adam")
        e2.setBuffer(storage.xyz, offset: 0, index: 0)
        e2.setBuffer(visibility, offset: 0, index: 1)
        e2.setBuffer(storage.scale, offset: 0, index: 2)
        e2.setBuffer(storage.rotation, offset: 0, index: 3)
        e2.setBuffer(dev.buffer(views), offset: 0, index: 4)
        e2.setBuffer(storage.shRest, offset: 0, index: 5)
        e2.setBuffer(clamped, offset: 0, index: 6)
        e2.setBuffer(dev.buffer(centers), offset: 0, index: 7)
        e2.setBuffer(projected, offset: 0, index: 8)
        e2.setBuffer(absGrads, offset: 0, index: 9)
        e2.setBuffer(opacityGrads, offset: 0, index: 10)
        e2.setBuffer(storage.dc, offset: 0, index: 11)
        e2.setBuffer(storage.opacity, offset: 0, index: 12)
        e2.setBuffer(storage.xyzMoments, offset: 0, index: 13)
        e2.setBuffer(storage.xyzExponents, offset: 0, index: 14)
        e2.setBuffer(storage.opacityMoments, offset: 0, index: 15)
        e2.setBuffer(storage.opacityExponents, offset: 0, index: 16)
        e2.setBuffer(storage.scaleMoments, offset: 0, index: 17)
        e2.setBuffer(storage.scaleExponents, offset: 0, index: 18)
        e2.setBuffer(storage.rotationMoments, offset: 0, index: 19)
        e2.setBuffer(storage.rotationExponents, offset: 0, index: 20)
        e2.setBuffer(storage.shState, offset: 0, index: 21)
        e2.setBuffer(storage.shExponents, offset: 0, index: 22)
        e2.setBuffer(storage.density, offset: 0, index: 23)
        e2.setBuffer(entropy.reciprocals, offset: slot * slotBytes, index: 24)
        e2.setBuffer(ema?.opacity ?? dummyHalf, offset: 0, index: 25)
        e2.setBuffer(ema?.scaling ?? dummyHalf, offset: 0, index: 26)
        e2.setParams(sp, index: 27)
        e2.setBuffer(raster.replay.overflowFlag, offset: 0, index: 28)
        if let extraGradients { e2.setBuffer(extraGradients, offset: 0, index: 29) }
        e2.dispatch(try dev.pipeline("igs_preprocess_and_step", constants: extraGradients != nil ? [6: true] : [:]),
                    groups: (P + 127) / 128, threads: 128)
        e2.endEncoding()
        if let hook = hooks.afterOptimizer { try hook(cb, context(withGradients: true)) }

        // Frequency statistics after the step, from this draw's forward statistics and gradients.
        if settings.collectFrequencyStats, let frequency {
            let e3 = cb.igsEncoder("freq stats")
            let buffers = InstantGSFreqBuffers(
                visibility: visibility, cov2DDepth: cov, means2DConicOpacity: s.buffer("means2D_conic_opacity", bytes: B * P * 16),
                opacityRaw: storage.opacity, scalingRaw: storage.scale, rotationRaw: storage.rotation,
                projectedGrads: projected, pixelGradient: gradient, freqStats: frequency.freqStats,
                probeCount: frequency.probeCount, probeLossgradSum: frequency.probeLossgradSum, probeSlot: frequency.probeSlot,
                pairOverflow: raster.replay.overflowFlag)
            try InstantGSStatistics.encodeUpdate(e3, device: dev, views: B, points: P, imageHeight: s.H, imageWidth: s.W,
                                                 cameras: frequency.cameras, settings: frequency.settings, buffers: buffers,
                                                 probes: frequency.probes)
            e3.endEncoding()
        }
        dev.commandErrors.watch(cb, "photo step")
        cb.commit()
        lastCommandBuffer = cb
        return cb
    }

    /// freqTransmittanceGate: fp16 of threshold × 128, rounded down, in both halves.
    static func freqTransmittanceGate(_ threshold: Double) -> UInt32 {
        let scaled = Float(threshold) * 128
        var h = Float16(scaled)
        if Float(h) > scaled { h = h.nextDown }
        let bits = UInt32(h.bitPattern)
        return bits | (bits << 16)
    }
}
