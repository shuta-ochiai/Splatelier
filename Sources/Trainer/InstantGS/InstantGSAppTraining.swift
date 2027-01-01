// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// The InstantGS port as the trainer of the app and train-capture (`CaptureTraining.train`): upstream's training
// (train.py's loop with InstantGS's defaults) behind the app's thermal guard and progress lines, and its result as
// Splatelier's PLY and `GaussianModel`, marked with the rasterizer conventions it was trained with. Uses the
// InstantGS port (Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won).
//
// Renderer conventions. InstantGS trains with its own rasterizer (projection.cuh / forward.cuh): a 2D filter of
// variance 0.1 added to the projected covariance, near plane 0.2, alpha cut off below 1/256 and clamped to
// 255/256. Splatelier's renderer dilates by 0.3, culls nearer than 0.01 and cuts alpha below 4/255, which costs a few
// tenths of a dB on a model InstantGS trained (held-out PSNR, see PARITY.md). The export records the conventions
// in the PLY header (`InstantGSRendererConventions.plyComment`); the viewer reads the filter and the alpha cutoff from
// there (SplatViewerKit's `SplatViewerFileFilter`).

import Foundation
import MLX

/// The rasterizer settings a model trained by InstantGS expects (igs_forward.metal, upstream projection.cuh).
public enum InstantGSRendererConventions {
    /// Variance added to the projected 2D covariance (Splatelier: 0.3).
    public static let filterVariance: Float = 0.1
    /// Gaussians nearer than this view depth are skipped (Splatelier: 0.01).
    public static let nearPlane: Float = 0.2
    /// Fragments below this alpha are skipped (Splatelier: 4/255).
    public static let minAlpha: Float = 1.0 / 256
    /// Alpha is clamped to this.
    public static let maxAlpha: Float = 255.0 / 256
    /// The PLY header line that marks a model InstantGS trained, with the conventions above.
    public static let plyComment = "comment splatelier: trained by InstantGS (experimental); its rasterizer: "
        + "2D filter variance 0.1, near 0.2, alpha cutoff 1/256, alpha clamp 255/256"

    /// The header line of a model the InstantGS app variant trained with near plane `nearPlane` (nil: upstream's,
    /// `plyComment`).
    public static func plyComment(nearPlane: Float?) -> String {
        guard let nearPlane else { return plyComment }
        return "comment splatelier: trained by InstantGS, app variant (experimental); its rasterizer: "
            + "2D filter variance 0.1, near \(nearPlane), alpha cutoff 1/256, alpha clamp 255/256"
    }

    /// The size gate of the alpha cut a header's comment records: earlier app variants could cut only the splats whose
    /// projected major-axis standard deviation exceeds `sigma` pixels at image width `width`. nil when it has none.
    public static func alphaCutMinSigma(fromComment line: Substring) -> (sigma: Float, width: Int)? {
        guard let r = line.range(of: "above σ "), let w = line.range(of: " px at width ") else { return nil }
        guard let sigma = Float(line[r.upperBound..<w.lowerBound]),
              let width = Int(line[w.upperBound...].prefix { $0.isNumber }), width > 0 else { return nil }
        return (sigma, width)
    }

    /// The alpha cut a header's comment records, as a fraction or a value (1/256, or what an earlier app variant was
    /// trained with); nil when it has none.
    public static func alphaCut(fromComment line: Substring) -> Float? {
        guard let r = line.range(of: "alpha cutoff ") else { return nil }
        let token = line[r.upperBound...].prefix { "0123456789./e-".contains($0) }
        let parts = token.split(separator: "/")
        if parts.count == 2, let a = Float(parts[0]), let b = Float(parts[1]), b > 0 { return a / b }
        return Float(token)
    }
}

extension SplatTable {
    /// The live Gaussians of an InstantGS training as a table in the scene's axes (SH degree 3, f_rest dequantized
    /// as the float PLY writes it, quaternions normalized), with `PLYWriter.CullOptions` applied as
    /// `fromModel` applies them.
    public static func fromInstantGS(_ p: InstantGSParameters, cull: PLYWriter.CullOptions = PLYWriter.CullOptions())
        -> (table: SplatTable, stats: PLYWriter.CullStats) {
        let n = p.count
        let rc = 15
        var rest = [Float](repeating: 0, count: n * rc * 3)
        for g in 0..<n {
            for ch in 0..<3 {
                for c in 0..<rc {
                    let code = p.shRest[InstantGSParameters.codeOffset(g, coefficient: c, channel: ch)]
                    let e = Int(p.shRest[InstantGSParameters.exponentOffset(block: g / 32, coefficient: c, channel: ch)])
                    rest[(g * 3 + ch) * rc + c] = Float(code) * Float(sign: .plus, exponent: e, significand: 1)
                }
            }
        }
        var keep = [Bool](repeating: true, count: n)
        var nNonFinite = 0, nLowOpac = 0, nGiant = 0, nOutlier = 0
        if cull.enabled {
            for i in 0..<n {
                let finite = (0..<3).allSatisfy { p.xyz[i * 3 + $0].isFinite && p.dc[i * 3 + $0].isFinite
                                                  && p.scaling[i * 3 + $0].isFinite }
                    && p.opacity[i].isFinite && (0..<4).allSatisfy { p.rotation[i * 4 + $0].isFinite }
                    && (0..<(rc * 3)).allSatisfy { rest[i * rc * 3 + $0].isFinite }
                if !finite { keep[i] = false; nNonFinite += 1; continue }
                let opac = 1.0 / (1.0 + expf(-p.opacity[i]))
                if opac <= cull.minOpacity { keep[i] = false; nLowOpac += 1; continue }
                let sMax = (0..<3).map { expf(p.scaling[i * 3 + $0]) }.max()!
                if sMax >= cull.maxScale { keep[i] = false; nGiant += 1; continue }
                if (0..<3).contains(where: { abs(p.xyz[i * 3 + $0]) >= cull.maxAbsCoord }) {
                    keep[i] = false; nOutlier += 1; continue
                }
            }
        }
        let kept = keep.reduce(0) { $0 + ($1 ? 1 : 0) }
        var tPos = [Float](), tScale = [Float](), tQuat = [Float](), tOpac = [Float](), tSh0 = [Float](), tRest = [Float]()
        tPos.reserveCapacity(kept * 3); tScale.reserveCapacity(kept * 3); tQuat.reserveCapacity(kept * 4)
        tOpac.reserveCapacity(kept); tSh0.reserveCapacity(kept * 3); tRest.reserveCapacity(kept * rc * 3)
        for i in 0..<n where keep[i] {
            for k in 0..<3 {
                tPos.append(p.xyz[i * 3 + k])
                tScale.append(p.scaling[i * 3 + k])
                tSh0.append(p.dc[i * 3 + k])
            }
            tOpac.append(p.opacity[i])
            let q = (0..<4).map { p.rotation[i * 4 + $0] }
            let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).squareRoot()
            let inv = norm > 0 ? 1 / norm : 1
            tQuat += q.map { $0 * inv }
            tRest.append(contentsOf: rest[(i * rc * 3) ..< ((i + 1) * rc * 3)])
        }
        let table = SplatTable(positions: tPos, logScales: tScale, quats: tQuat, logitOpacities: tOpac, sh0: tSh0,
                               shRest: tRest, shDegree: 3)
        let stats = PLYWriter.CullStats(total: n, kept: kept, droppedNonFinite: nNonFinite, droppedLowOpacity: nLowOpac,
                                        droppedGiantScale: nGiant, droppedOutlierPosition: nOutlier, keptEnvironment: 0)
        return (table, stats)
    }

    /// The table as a `GaussianModel` of this process's SH degree (`GaussianModel.shRestBands`: the table's first
    /// coefficients per channel, zeros beyond them), as `PLYReader` reads a PLY.
    public func gaussianModel() -> GaussianModel {
        let n = count, bands = GaussianModel.shRestBands, rc = restCoeffs
        var shN = [Float](repeating: 0, count: n * bands * 3)
        for i in 0..<n {
            for ch in 0..<3 {
                for band in 0..<Swift.min(bands, rc) { shN[(i * bands + band) * 3 + ch] = shRest[(i * 3 + ch) * rc + band] }
            }
        }
        return GaussianModel(means: MLXArray(positions, [n, 3]), quats: MLXArray(quats, [n, 4]),
                             logScales: MLXArray(logScales, [n, 3]), logitOpacities: MLXArray(logitOpacities, [n]),
                             sh0: MLXArray(sh0, [n, 3]), shN: MLXArray(shN, [n, bands, 3]))
    }
}

/// Runs `body` with MLX's buffer cache bounded to `bytes` (then cleared, and the previous limit restored): for
/// render loops over many views, whose buffer sizes differ per view, so an unbounded cache only grows.
public func withMLXCacheLimit<T>(_ bytes: Int = 256 << 20, _ body: () throws -> T) rethrows -> T {
    let limit = MLX.Memory.cacheLimit
    MLX.Memory.cacheLimit = bytes
    defer {
        MLX.Memory.cacheLimit = limit
        MLX.Memory.clearCache()
    }
    return try body()
}

/// How the app path (`TrainingDriver.trainInstantGS`) holds InstantGS's memory. Not
/// upstream: `lean` sizes the storage from the seed instead of upstream's fixed 2M-Gaussian `initial_capacity`
/// (create_training_storage's own floor, ceil(1.5 N), with upstream's growth path at the density events as the
/// safety net) and frees what training no longer needs as soon as it can (see PARITY.md, "Memory"). `upstream`
/// keeps every upstream default (to compare; `IGS_LEAN=0` in train-capture). The faithful CLI path
/// (`instantgs-train`) never uses this.
public enum InstantGSAppMemoryPlan: Sendable {
    case lean
    case upstream

    /// `options` with the plan's capacity: lean replaces upstream's default `initial_capacity` (an explicit
    /// `--initial_capacity` stays).
    public func options(_ options: InstantGSOptions) -> InstantGSOptions {
        var o = options
        if self == .lean && o.initialCapacity == InstantGSOptions().initialCapacity { o.initialCapacity = 0 }
        return o
    }
}

extension TrainingDriver {
    /// The app path's InstantGS memory plan (train-capture's `IGS_LEAN=0` sets `.upstream`).
    public nonisolated(unsafe) static var instantGSMemoryPlan = InstantGSAppMemoryPlan.lean
    /// The app path goes on after a command buffer that the system aborted (`InstantGSRecovery`; train-capture's
    /// `IGS_RECOVERY=0` ends the training there instead, and takes no snapshots).
    public nonisolated(unsafe) static var instantGSRecovery = true

    /// An InstantGS training's result.
    public struct InstantGSRun {
        public let parameters: InstantGSParameters
        public let report: InstantGSTrainingReport
        public let overflowReplays: Int
        /// `renderCameras` rendered with upstream's renderer settings as render.py does (CHW bytes at the camera's
        /// size).
        public let renders: [[UInt8]]
        /// The app variant's geometric regularization, when it ran: regularized steps and their host time.
        public var geometrySteps = 0
        public var geometrySeconds = 0.0
    }

    /// Trains `scene` with InstantGS (`options`, upstream's defaults unless changed): `InstantGSTrainer` and its
    /// `train` loop as `instantgs-train` runs them, with the app's thermal guard between iterations (critical
    /// pauses until cooled, serious sleeps one step time per step, as `runTrainingLoop` does) and an
    /// `iter <N>: <count> gaussians (InstantGS)` line every `logEvery` iterations. Logs the end of the
    /// preparation (`[timing] === pre-training total`, timed from `preTrainingStart`) once the images, camera
    /// batches and structure tensors are ready. The trainer and its buffers are released on return.
    ///
    /// `variant` (the app variant, not upstream): its near plane for the training draws and the renders, and its
    /// geometric regularization (`InstantGSGeometryRegularizer`) with `depthTargets`, the MVS depth by scene view
    /// index, rendered with Splatelier's renderer at `tileSize`. The training takes the targets out of `depthTargets`
    /// and keeps one copy of each map.
    ///
    /// `preview` gets a picture of the model every few seconds, drawn between two steps; nil: none. `splats` copies the
    /// splats every few steps, for a display that draws them itself.
    ///
    /// The whole run is one autorelease pool: Metal command buffers are autoreleased and keep every buffer they
    /// bound alive, so without it the storage and the replaced buffers would outlive the trainer on a thread
    /// whose pool never drains (the CLI's main thread, a long work item on a dispatch queue).
    public static func trainInstantGS(
        scene: InstantGSScene, options: InstantGSOptions, variant: InstantGSVariant? = nil,
        depthTargets: InstantGSDepthTargets = InstantGSDepthTargets(), tileSize: Int = 16, renderCameras: [InstantGSCamera] = [],
        logEvery: Int = 10, preTrainingStart: Date = Date(),
        onThermalThrottle: ((ThermalThrottleState) -> Void)? = nil, preview: InstantGSPreview? = nil, splats: InstantGSSplatStream? = nil,
        log: (String) -> Void
    ) throws -> InstantGSRun {
        let memory = MemoryFootprintSampler(interval: 0.02, resetMLXPeak: false)
        let run = try autoreleasepool {
            try trainInstantGSInPool(scene: scene, options: options, variant: variant, depthTargets: depthTargets,
                                     tileSize: tileSize, renderCameras: renderCameras, logEvery: logEvery,
                                     preTrainingStart: preTrainingStart, onThermalThrottle: onThermalThrottle,
                                     preview: preview, splats: splats, log: log)
        }
        log(memory.stageLine("training"))
        ProcessMemoryProbe.mark("InstantGS released", log: log)
        return run
    }

    private static func trainInstantGSInPool(
        scene: InstantGSScene, options: InstantGSOptions, variant: InstantGSVariant?, depthTargets: InstantGSDepthTargets,
        tileSize: Int, renderCameras: [InstantGSCamera], logEvery: Int, preTrainingStart: Date,
        onThermalThrottle: ((ThermalThrottleState) -> Void)?, preview: InstantGSPreview?, splats: InstantGSSplatStream?,
        log: (String) -> Void
    ) throws -> InstantGSRun {
        let plan = instantGSMemoryPlan
        var options = plan.options(options)
        if let iterations = variant?.iterations {
            options = scaledInstantGSOptions(options, to: Swift.max(2, iterations), views: scene.views.count, log: log)
        }
        let device = InstantGSDevice.shared
        let trainer = try device.retryingAborts("the training's setup", log: log) {
            try InstantGSTrainer(scene: scene, options: options, leanMemory: plan == .lean)
        }
        if instantGSRecovery {
            do { trainer.recovery = try InstantGSRecovery() } catch {
                log("[InstantGS] no file for snapshots, a GPU abort will end the training: \(error)")
            }
        }
        if plan == .lean {
            log("[InstantGS] app memory plan (not upstream): storage capacity \(trainer.storage.capacity) from the seed "
                + "(upstream: \(InstantGSOptions().initialCapacity)), grown by upstream's path when an event needs more")
        }
        ProcessMemoryProbe.mark("InstantGS prepare", log: log)
        let terms = try variant.map {
            try InstantGSVariantTerms(attaching: $0, to: trainer, scene: scene, options: options, depthTargets: depthTargets,
                                      tileSize: tileSize, log: log)
        }
        log(String(format: "[InstantGS] prepare %.2f s (structure tensor %.4f s): %d views, %d initial Gaussians, "
                   + "radius %.4f, %d iterations", trainer.prepareSeconds, trainer.structureTensorSeconds,
                   scene.views.count, trainer.storage.count, scene.radius, options.iterations))
        log(String(format: "[timing] === pre-training total = %.2fs (training starts) ===",
                   Date().timeIntervalSince(preTrainingStart)))
        splats?.attach(to: trainer)
        let report = try runInstantGSLoop(trainer, iterations: options.iterations, terms: terms, logEvery: logEvery,
                                          onThermalThrottle: onThermalThrottle, preview: preview, splats: splats, log: log)
        splats?.afterStep(trainer, iteration: options.iterations, finished: true)
        ProcessMemoryProbe.mark("InstantGS loop", log: log)
        log(String(format: "[InstantGS] trained in %.2f s (loop + finalize): %d Gaussians, peak Metal allocation %.0f MB",
                   report.trainSeconds, report.gaussianCount, Double(report.peakAllocatedBytes) / (1024 * 1024)))
        if let preview { log(preview.summary(trainSeconds: report.trainSeconds)) }
        if let splats { log(splats.summary(trainSeconds: report.trainSeconds)) }
        if let recovery = trainer.recovery { log(recovery.summary(trainSeconds: report.trainSeconds)) }
        try terms?.logReport(trainer, log: log)
        if trainer.overflowReplays > 0 {
            log("[InstantGS] pair overflows replayed: \(trainer.overflowReplays) (\(trainer.replayedCalls) calls encoded again)")
        }
        let parameters = try trainer.parameters()
        if plan == .lean { try trainer.releaseTrainingBuffers() }
        let renders = try renderInstantGS(trainer, cameras: renderCameras, options: options, variant: variant,
                                          extent: scene.radius, log: log)
        ProcessMemoryProbe.mark("InstantGS parameters + renders", log: log)
        var run = InstantGSRun(parameters: parameters, report: report, overflowReplays: trainer.overflowReplays,
                               renders: renders)
        run.geometrySteps = terms?.regularizer?.steps ?? 0
        run.geometrySeconds = terms?.regularizer?.seconds ?? 0
        return run
    }

    /// `options` with `n` iterations and the schedule scaled to them; logs both.
    private static func scaledInstantGSOptions(_ options: InstantGSOptions, to n: Int, views: Int,
                                               log: (String) -> Void) -> InstantGSOptions {
        log(String(format: "[InstantGS] app variant iterations (not upstream): %d for %d training views (%.2f per "
                   + "view; upstream's schedule of %d scaled ×%.3f)", n, views,
                   Double(n) / Double(Swift.max(1, views)), options.iterations,
                   Double(n) / Double(options.iterations)))
        let options = options.scaled(to: n)
        let sch = InstantGSSchedule(options: options)
        func list(_ f: (InstantGSSchedule.DensityEvent) -> Bool) -> String {
            sch.densityEvents.filter { f($0.value) }.map(\.key).sorted().map(String.init).joined(separator: " ")
        }
        log("[InstantGS] scaled schedule: resolution " + sch.resolutionSchedule.map { "1/\(Int($0.scale)) until \($0.end)" }
            .joined(separator: ", ") + ", batch \(options.batchSizes) until \(options.batchSizeUntilIter), SH degree "
            + "steps \(options.shDegreeIterations), structure densification at " + list(\.structureDensify)
            + ", long-axis splits at " + list(\.longAxisSplit) + ", opacity resets at " + list(\.reset)
            + ", prunes at " + list(\.prune) + ", EMA tail \(sch.windowSteps) steps")
        return options
    }

    /// The training loop with what the app does between two steps: progress lines, the preview and the thermal guard.
    private static func runInstantGSLoop(
        _ trainer: InstantGSTrainer, iterations: Int, terms: InstantGSVariantTerms?, logEvery: Int,
        onThermalThrottle: ((ThermalThrottleState) -> Void)?, preview: InstantGSPreview?, splats: InstantGSSplatStream?,
        log: (String) -> Void
    ) throws -> InstantGSTrainingReport {
        var thermal = ThermalGovernor(seriousThrottleFactor: 1.0, onChange: onThermalThrottle)
        var stepStart = Date()
        // `train` calls the progress closure only while it runs.
        return try withoutActuallyEscaping(log) { log in
            try trainer.train(progress: { iteration in
                // The host encodes about one step ahead of the GPU, so the time between calls is the step time and
                // a pause here lets the GPU run dry.
                let stepSeconds = Date().timeIntervalSince(stepStart)
                if iteration % logEvery == 0 { log("iter \(iteration): \(trainer.storage.count) gaussians (InstantGS)") }
                terms?.logProgress(iteration: iteration, log: log)
                preview?.afterStep(trainer, log: log)
                splats?.afterStep(trainer, iteration: iteration)
                if iteration + 1 < iterations {
                    thermal.beforeStep(iteration: iteration + 1, lastStepSeconds: stepSeconds, log: log)
                }
                stepStart = Date()
            }, log: log)
        }
    }

    /// The trained model of `trainer` from `cameras` (`InstantGSRun.renders`), with the variant's near plane.
    private static func renderInstantGS(_ trainer: InstantGSTrainer, cameras: [InstantGSCamera], options: InstantGSOptions,
                                        variant: InstantGSVariant?, extent: Float,
                                        log: (String) -> Void) throws -> [[UInt8]] {
        guard !cameras.isEmpty else { return [] }
        let renderer = InstantGSRenderer(extent: extent)
        renderer.compactBoxMult = Float(options.compactBoxMult)
        renderer.background = options.whiteBackground ? SIMD3<Float>(1, 1, 1) : .zero
        renderer.nearPlane = variant?.nearPlane
        var buffers = trainer.storage.sceneBuffers
        buffers.degree = trainer.activeSHDegree
        return try cameras.map { camera in
            try InstantGSDevice.shared.retryingAborts("a render", log: log) { try renderer.render(buffers, camera: camera) }
        }
    }

    /// Hands an InstantGS result to the app's save path: `outputPLY` (Splatelier's PLY: the table of
    /// `SplatTable.fromInstantGS` in the scene's axes, which for a capture are the turned ones
    /// (`sceneAxesTurned`), with `PLYWriter.versionComment`, `PLYAxes.turnedComment` and
    /// `InstantGSRendererConventions.plyComment`; no background sidecar, as there is no background) and the thumbnail
    /// as `runTrainingLoop` picks it from `views` (the capture's world). With `finish` the PLY (which says so in its
    /// header) and the thumbnail have it. `haze` says which splats of the model in the capture's world are haze
    /// (`HazeSplats`; nil: none): the PLY (which says how many) and the thumbnail are without them. Returns the whole
    /// model in the capture's world before the finish, for scores against the photos and for the mesh, and how many
    /// splats were saved.
    @discardableResult
    public static func exportInstantGS(
        _ parameters: InstantGSParameters, sceneAxesTurned: Bool = true, views: [TrainView],
        outputPLY: URL?, thumbnailPNG: URL?, nearPlane: Float? = nil, finish: ToneFinish? = nil,
        haze: (SplatTable) -> [Bool]? = { _ in nil }, log: (String) -> Void
    ) throws -> (trained: GaussianModel, stats: PLYWriter.CullStats, saved: Int) {
        var (table, stats) = SplatTable.fromInstantGS(parameters)
        func model(of table: SplatTable) -> GaussianModel {
            (sceneAxesTurned ? table.turnedAboutZ() : table).gaussianModel()
        }
        let trained = model(of: table)
        var hazeCount = 0
        if let isHaze = haze(sceneAxesTurned ? table.turnedAboutZ() : table), isHaze.count == table.count {
            hazeCount = isHaze.reduce(0) { $0 + ($1 ? 1 : 0) }
            if hazeCount > 0 { table = table.keeping(isHaze.map { !$0 }) }
        }
        if let finish {
            let start = Date()
            table.apply(finish)
            log(String(format: "[tone] finish applied to %d gaussians in %.1f ms", table.count,
                       Date().timeIntervalSince(start) * 1000))
        }
        if let outputPLY {
            var comments = [PLYWriter.versionComment]
            if sceneAxesTurned { comments.append(PLYAxes.turnedComment) }
            comments.append(InstantGSRendererConventions.plyComment(nearPlane: nearPlane))
            if let finish { comments.append(finish.plyComment) }
            if hazeCount > 0 { comments.append(HazeSplats.plyComment(removed: hazeCount)) }
            try PLYWriter.write(table, to: outputPLY, comments: comments)
            log("wrote \(table.count) gaussians to \(outputPLY.path) (InstantGS, its renderer conventions in the header)")
            do {
                try PLYWriter.writeBackgroundSidecar(splatCount: 0, siblingOf: outputPLY)
            } catch {
                log("background sidecar write failed: \(error)")
            }
            if stats.kept < stats.total {
                log("  PLY cull: \(stats.total) → \(stats.kept) kept (NaN/Inf \(stats.droppedNonFinite), "
                    + "low-opac \(stats.droppedLowOpacity), giant-scale \(stats.droppedGiantScale), "
                    + "outlier-pos \(stats.droppedOutlierPosition))")
            }
        }
        if let thumbnailPNG {
            let renderer = try GaussianRenderer()
            // Each view's render allocates buffers of its own sizes; MLX would keep them all for reuse (GBs with a
            // million Gaussians over a hundred views).
            withMLXCacheLimit { writeThumbnail(model: trained, finished: finish == nil && hazeCount == 0 ? nil : model(of: table), renderer: renderer,
                                               views: views, to: thumbnailPNG, log: log) }
        }
        return (trained, stats, table.count)
    }
}
