// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// The app variant of the InstantGS port (not upstream, and labelled as such): upstream's InstantGS training
// (InstantGS, Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won) with Splatelier's own terms for the app's
// captures and mesh. Built on the trainer's hooks: with no variant the trainer encodes upstream's kernels exactly.
// The measurements behind the settings are in PARITY.md, "App variant".
//
// (a) Geometry. `GeometryRegularization` (G³S surface depth at the 0.5 crossing of the stochastic-solid
//     transmittance, differentiated to every Gaussian on the ray; normal consistency; relative MVS depth with
//     truncation) on the InstantGS parameters: every `every`-th iteration from `startFraction` of the iterations, on
//     the first view of the step's batch at the draw's resolution. Its gradients w.r.t. the raw parameters go to the
//     step's fused Adam (`InstantGSTrainingHooks.parameterGradients`), which adds them to InstantGS's own. InstantGS's
//     photometric loss is the mean over the batch's views, so one view's geometric loss with the weights × `every` is,
//     on average, the same objective per view at any interval. The app regularizes every iteration (`appEvery`) and
//     multiplies the weights (`appWeightScale`, `appMVSExtraScale`), as InstantGS runs few iterations.
//     Two implementations of the same math: `InstantGSNativeGeometry` (`nativeGeometry`, the default), the
//     Slang-compiled kernels dispatched straight on the InstantGS storage ahead of the step; and, as the reference it
//     is checked against, the MLX path on copies of the parameters (`GaussianRenderer.geometryForward` +
//     `GeometryRegularization.gradients`). IGS_VARIANT_CHECK=1-4 (train-capture) compares them on the same parameters.
// (b) Photometric gains (`InstantGSViewGains`): a gain per view and channel multiplies the render in the loss (the
//     loss kernel's `kViewGains` specialisation), refitted after every step in closed form (Σ render·photo / Σ render²,
//     rate 0.5, log gain within ±0.7, the log gains' mean removed) from 30 % of the iterations on; training only, so
//     renders and the export are the scene at the mean gain. On in the app variant (`appPhotometricGains`).
// (c) Free space and multi-view terms: `InstantGSFreeSpace` (`appFreeSpace`), `InstantGSMultiView` (`appMultiView`).
// (d) Near plane. Splatelier's renderer and surface depth skip Gaussians nearer than 0.01 in the scene's
//     units (gs_math.slang's near/far cull, `TileBinning.nearPlane`, `GaussianSurfaceDepth.Parameters`): a capture's
//     world is metric (ARKit), so 1 cm, with no term from the scene's extent. The app variant's scene is that world
//     turned 180° about Z (a rotation; the principal-point folds are rotations about each camera centre), so the
//     same 0.01 applies, in place of upstream's 0.2.
// (e) Gaussian cap. A soft cap on the live count (`gaussianCap`, `InstantGSDensifier.growthLimit`): a density
//     event that starts at the cap or above selects no parents to clone, split or long-axis split, and runs the rest
//     of its plan (prunes, opacity reset or decay, statistics) as upstream does. The event that crosses it may end with
//     twice the cap at most. On in the app variant (`appGaussianCap`; `IGS_VARIANT_CAP=<n>` sets another one, 0 none).
// (f) Iterations. Upstream trains a fixed 1,000 iterations whatever the capture. `iterations` takes another count and
//     scales every iteration-valued entry of upstream's schedule with it (`InstantGSOptions.scaled(to:)`), so the run
//     keeps upstream's shape. nil in the app variant (`IGS_VARIANT_ITERS=n<count>`).

import Foundation
import Metal
import MLX

/// The InstantGS app variant's options (nil members: upstream's behaviour for that part).
public struct InstantGSVariant: Sendable {
    /// Splatelier's geometric regularization with its schedule (`startFraction`, `every`) taken over InstantGS's
    /// iterations; nil: none.
    public var geometry: GeometryRegularization?
    /// The near plane of the training draws, frequency statistics and renders; nil: upstream's 0.2.
    public var nearPlane: Float?
    /// Views of the step's batch regularized on a regularized iteration (the first ones; the losses are their mean).
    public var geometryViews = 1
    /// Share of the iterations after which the regularization stops (1: it runs to the last iteration).
    public var geometryEndFraction: Float = 1
    /// The regularization's kernels dispatched straight on the InstantGS storage (`InstantGSNativeGeometry`) instead
    /// of Splatelier's MLX path on copies; the same math, faster (PARITY.md, Native regularizer).
    public var nativeGeometry = true
    /// Splatelier's per-view photometric gains (`InstantGSViewGains`, InstantGSViewGains.swift); nil: none.
    public var photometricGains: PhotometricGainConfig?
    /// Soft cap on the live Gaussian count (`InstantGSDensifier.growthLimit`); nil: upstream's uncapped growth.
    public var gaussianCap: Int?
    /// The free-space term on the views with MVS depth (`InstantGSFreeSpace`, not a Splatelier method); nil: none.
    public var freeSpace: InstantGSFreeSpaceConfig?
    /// The iteration count, with upstream's whole schedule scaled to it (`InstantGSOptions.scaled(to:)`), so the
    /// resolution and batch switches, the SH degree steps, the densification, opacity reset and prune events and the
    /// learning-rate decays fall at the same fractions of the run (the variant's own terms start at fractions already);
    /// nil: upstream's schedule (1,000 iterations by default).
    public var iterations: Int?
    /// The multi-view photo and cycle terms on the regularized views (`InstantGSMultiView`, native kernels only; the app
    /// variant's: `appMultiView`); nil: none.
    public var multiView: InstantGSMultiViewConfig?

    public init(geometry: GeometryRegularization?, nearPlane: Float?) {
        self.geometry = geometry
        self.nearPlane = nearPlane
    }

    /// Splatelier's near plane in the scene's units (see the file comment).
    public static let splatelierNearPlane: Float = TileBinning.nearPlane

    /// The interval of the regularized iterations in the app variant (see the file comment).
    public static let appEvery = 1

    /// The factor on the app's normal and MVS depth weights in the app variant. InstantGS runs few iterations, so with
    /// the weights as they are the regularization's share of the updates is too small and the meshes stay rough.
    public static let appWeightScale: Float = 4

    /// A further factor on the MVS depth weight over `appWeightScale` (MVS depth ×8, normal ×4 in all): the meshes
    /// agree better with the MVS depth and get a little rougher, at the same training time and held-out PSNR.
    public static let appMVSExtraScale: Float = 2

    /// Splatelier's per-view photometric gains in the app variant: the meshes agree better with the MVS depth and get
    /// flatter. Held-out PSNR rises after a per-image colour correction while the raw PSNR falls, as the held-out
    /// photos keep their own exposure and the model is the scene at the average gain.
    public static let appPhotometricGains: PhotometricGainConfig? = PhotometricGainConfig()

    /// The app variant's soft Gaussian cap: the app's default cap (`CaptureTraining.AppPreset.defaultGaussianCap`,
    /// whose 5/6 the seed starts from; the app passes that cap). Where it engages, training is faster and the
    /// meshes are flatter at the same held-out PSNR. Soft: an event that starts below the cap adds all it selected, so
    /// a long-axis event after an optimizer prune can end well above it.
    public static let appGaussianCap = 300_000

    /// The app variant's free-space term (`InstantGSFreeSpace`, the variant's own): weight 4 on the first view of every
    /// 2nd draw from 30 %. It cuts the floating alpha in front of the MVS depth on held-out views (floater-eval) to
    /// less than half for about 0.1 dB of raw held-out PSNR.
    public static let appFreeSpace: InstantGSFreeSpaceConfig? = {
        var c = InstantGSFreeSpaceConfig()
        c.weight = 4
        return c
    }()

    /// The app variant's multi-view terms (`InstantGSMultiView`): a quarter of the paper's weights, from 60 % of the
    /// iterations. On DTU scans 24, 110 and 114 they take the meshes' mean Chamfer distance from 1.09 to 0.78 mm. On the
    /// eight captures the meshes are 0.09° rougher (some of it finer relief, some of it grooves along the joints of a
    /// floor that is plain in between) with coverage, thin parts, held-out PSNR and SSIM as before; looked at side by
    /// side, three are better, four equal and one is worse (PARITY.md, App variant).
    public static let appMultiView: InstantGSMultiViewConfig? = {
        var c = InstantGSMultiViewConfig()
        c.photoWeight = 0.15
        c.cycleWeight = 0.005
        return c
    }()

    /// The app's variant: `geometry` (the app's `GeometryRegularization`, its start, its normal and MVS depth weights
    /// × `appWeightScale`, the MVS depth weight also × `appMVSExtraScale`, regularizing every `appEvery`-th iteration)
    /// and Splatelier's near plane.
    public static func app(geometry: GeometryRegularization?, gaussianCap: Int? = appGaussianCap) -> InstantGSVariant {
        var g = geometry
        g?.every = appEvery
        g?.normalWeight *= appWeightScale
        g?.mvsDepthWeight *= appWeightScale * appMVSExtraScale
        var v = InstantGSVariant(geometry: g, nearPlane: splatelierNearPlane)
        v.photometricGains = appPhotometricGains
        v.gaussianCap = gaussianCap
        v.freeSpace = appFreeSpace
        v.multiView = appMultiView
        return v
    }

    public var summary: String {
        let g = geometry.map {
            String(format: "geometry from %.0f%%%@ every %d, %d view%@ (normal %.3f, MVS depth %.3f, truncation %@, "
                   + "%d samples across%@)", 100 * $0.startFraction,
                   geometryEndFraction < 1 ? String(format: " to %.0f%%", 100 * geometryEndFraction) : "",
                   $0.every, geometryViews, geometryViews == 1 ? "" : "s", $0.normalWeight, $0.mvsDepthWeight,
                   $0.mvsTruncation.map { String(format: "%.2f", $0) } ?? "none", $0.sampleWidth,
                   $0.depth.bisectionIterations == GeometryRegularization().depth.bisectionIterations ? ""
                       : ", \($0.depth.bisectionIterations)-step depth search")
        } ?? "no geometry"
        let gains = photometricGains.map {
            String(format: ", photometric gains from %.0f%% (rate %.2f, ±%.2f stops max)", 100 * $0.startFraction, $0.rate,
                   $0.maxLogGain / Float(Foundation.log(2.0)))
        } ?? ""
        return (iterations.map { "\($0) iterations, schedule scaled, " } ?? "")
            + g + (geometry != nil ? (nativeGeometry ? ", native kernels" : ", MLX path") : "") + ", near "
            + (nearPlane.map { String(format: "%g", $0) } ?? "0.2 (upstream)")
            + gains
            + (multiView.map {
                String(format: ", multi-view terms from %.0f%% (photo %.3f, cycle %.3f, patch %d every %d px, %d neighbours",
                       100 * $0.startFraction, $0.photoWeight, $0.cycleWeight, 2 * $0.patchRadius + 1, $0.patchStep,
                       $0.neighbours)
                    + ($0.sampleWidth.map { ", \($0) samples across" } ?? "")
                    + ")"
            } ?? "")
            + (gaussianCap.map { ", Gaussian cap \($0) (soft)" } ?? "")
            + (freeSpace.map {
                String(format: ", free-space term %.2f from %.0f%% every %d, %d view%@ (margin max(%.0f cm, %.0f%%))",
                       $0.weight, 100 * $0.startFraction, $0.every, $0.views, $0.views == 1 ? "" : "s",
                       100 * $0.marginAbs, 100 * $0.marginRel)
            } ?? "")
    }
}

extension InstantGSOptions {
    /// These options with `iterations` iterations and every iteration-valued schedule entry scaled by
    /// iterations / self.iterations (rounded, intervals at least 1); the rest unchanged: the learning-rate decays run
    /// over `iterations` already, and the EMA tail keeps its per-step decay (it averages the steps' noise), so its
    /// window follows the scaled densification and prune ends.
    public func scaled(to iterations: Int) -> InstantGSOptions {
        guard iterations != self.iterations, self.iterations > 0 else { return self }
        let s = Double(iterations) / Double(self.iterations)
        func at(_ i: Int) -> Int { Int((Double(i) * s).rounded()) }
        func every(_ i: Int) -> Int { Swift.max(1, at(i)) }
        var o = self
        o.iterations = iterations
        o.shDegreeIterations = shDegreeIterations.map(at)
        o.resDownscaleUntilIter = resDownscaleUntilIter.map(at)
        o.batchSizeUntilIter = batchSizeUntilIter.map(at)
        o.sparseAdamFromIter = at(sparseAdamFromIter)
        o.opacityEntropyWindow = at(opacityEntropyWindow)
        o.densificationInterval = every(densificationInterval)
        o.densifyFromIter = at(densifyFromIter)
        o.densifyUntilIter = at(densifyUntilIter)
        o.structureDensificationInterval = every(structureDensificationInterval)
        o.opacityResetAfterStructureDensify = at(opacityResetAfterStructureDensify)
        o.pruneIterations = pruneIterations.map(at)
        o.freqStatsInterval = every(freqStatsInterval)
        return o
    }
}

/// The variant's geometric regularization as the trainer's `parameterGradients` hook.
public final class InstantGSGeometryRegularizer: InstantGSTrainingPart {
    public let regularization: GeometryRegularization
    /// The first regularized iteration (InstantGS's iterations run 1 ..< iterations).
    public let start: Int
    /// Regularized iterations are before this one.
    public let end: Int
    /// Views of the batch per regularized iteration.
    public let views: Int
    /// The MVS depth for the MLX path (empty where only the native one runs).
    let depthTargets: [Int: DepthTarget]
    let tileSize: Int
    let renderer: GaussianRenderer
    let device: MTLDevice
    var gradientBuffer: MTLBuffer?
    var checkBuffer: MTLBuffer?
    var lossesReader: (() -> GeometryRegularization.Losses)?
    public private(set) var steps = 0
    public private(set) var seconds = 0.0
    public private(set) var viewsWithDepth = 0
    public private(set) var regularizedViews = 0
    /// The multi-view terms of the regularized views (native path only); nil: none.
    public var multiView: InstantGSMultiView?

    /// `depthTargets`: the MVS depth of the scene's views (keyed by index into `InstantGSScene.views`), in each view's
    /// camera space (the capture frame's, which the view's differs from by its principal-point fold, a rotation of at
    /// most half a pixel: depths agree to about 3e-4 relative, sample positions within half a pixel). `depthMaps`: the
    /// same maps on the GPU, for the native path.
    init(regularization: GeometryRegularization, iterations: Int, depthTargets: [Int: DepthTarget],
                depthMaps: [Int: InstantGSDepthMap], views: Int = 1, endFraction: Float = 1, native: Bool = false,
                tileSize: Int = 16, device: MTLDevice = InstantGSDevice.shared.device) throws {
        self.regularization = regularization
        start = Swift.max(1, Int(Float(iterations) * Swift.min(1, regularization.startFraction)))
        end = endFraction >= 1 ? iterations : Int(Float(iterations) * Swift.max(0, endFraction))
        self.views = Swift.max(1, views)
        self.depthTargets = Self.readsDepthTargets(native: native) ? depthTargets : [:]
        self.tileSize = tileSize
        renderer = try GaussianRenderer()
        self.device = device
        self.native = native || Self.checkNative
            ? try InstantGSNativeGeometry(regularization: regularization, depthMaps: depthMaps, tileSize: tileSize)
            : nil
        useNative = native
    }

    /// The native path's GPU profile in the training log (train-capture: `IGS_GEO_PROFILE=1`; the app's unattended
    /// runs set it): 1 times each stage of a regularized view per draw size, 2 each kernel, 3 also runs the MLX
    /// path's surface-depth and composite-backward kernels on every 8th view's inputs and compares the results with
    /// the view's. Diagnostic: every timed piece is a command buffer of its own, which costs a little time itself (3
    /// also waits for the views it compares). Read when a training starts.
    public nonisolated(unsafe) static var profileLevel = Int(ProcessInfo.processInfo.environment["IGS_GEO_PROFILE"] ?? "") ?? 0

    /// How the native path runs a view (train-capture: `IGS_GEO_KERNELS`): 2 on compact data where the samples are apart
    /// (igs_geometry_view.metal), the same depths bit for bit and the same terms in the sums; 1 on the Slang-compiled
    /// kernels, with the surface depth and the composite's backward in the forms that do the same with less work
    /// (gof_depth_native.slang's kernels, and thread groups on one tile where every pixel is a sample); 0 those two
    /// with the MLX path's kernels and thread groups (profile level 3 compares 1 and 0 in the log). Read when a
    /// training starts.
    public nonisolated(unsafe) static var kernels = Int(ProcessInfo.processInfo.environment["IGS_GEO_KERNELS"] ?? "") ?? 2

    /// IGS_VARIANT_CHECK=1: on the first regularized steps and every 25th, both paths run on the same parameters and
    /// the native gradients are compared with the MLX path's (one line each); the chosen path's are used.
    static let checkMode = Int(ProcessInfo.processInfo.environment["IGS_VARIANT_CHECK"] ?? "") ?? 0
    static var checkNative: Bool { checkMode > 0 }
    /// Whether the MLX path runs, on its own or to be compared with the native one: it reads the depth targets.
    static func readsDepthTargets(native: Bool) -> Bool { !native || checkNative }
    let native: InstantGSNativeGeometry?
    let useNative: Bool

    public func isActive(_ iteration: Int) -> Bool {
        iteration >= start && iteration < end && (iteration - start) % regularization.every == 0
    }

    var stateBuffers: [MTLBuffer] { multiView.map { [$0.stats] } ?? [] }
    var workBuffers: [String: MTLBuffer] {
        (native?.named ?? [:]).merging(gradientBuffer.map { ["gradients": $0] } ?? [:]) { a, _ in a }
    }

    func save() -> () -> Void {
        let multiView = multiView?.save()
        let (steps, seconds, viewsWithDepth, regularizedViews) = (steps, seconds, viewsWithDepth, regularizedViews)
        return { [self] in
            multiView?()
            (self.steps, self.seconds, self.viewsWithDepth, self.regularizedViews) =
                (steps, seconds, viewsWithDepth, regularizedViews)
            gradientBuffer = nil
            native?.forgetWork()
        }
    }

    /// The losses of the last regularized step (reads them back).
    public func lastLosses() -> GeometryRegularization.Losses? {
        useNative ? native?.lastLosses() : lossesReader?()
    }

    /// The regularizer's Metal buffers by kind (memory diagnostics, `InstantGSTrainer.memorySources`).
    func memoryBreakdown() -> [(name: String, bytes: Int)] {
        var items = [(name: "geometry term: gradients (12 floats per Gaussian)", bytes: gradientBuffer?.length ?? 0)]
        if let native {
            let bytes = native.allocatedBytes
            items.append(("MVS maps of the geometry and free-space terms (\(native.mvs.count) views)", bytes.maps))
            items.append(("geometry term: work buffers (\(bytes.work.count))", bytes.work.map(\.bytes).reduce(0, +)))
            for w in bytes.work.sorted(by: { $0.bytes > $1.bytes }) where w.bytes >= 1 << 20 {
                items.append(("  geometry " + w.name, w.bytes))
            }
        }
        return items
    }

    private func outputBuffer(_ n: Int) -> MTLBuffer? {
        let bytes = n * 12 * 4
        if gradientBuffer == nil || gradientBuffer!.length < bytes {
            gradientBuffer = device.makeBuffer(length: Swift.max(bytes, (gradientBuffer?.length ?? 0) * 5 / 4),
                                               options: .storageModeShared)
        }
        return gradientBuffer
    }

    /// The native path: encoded ahead of the step on the training queue.
    private func nativeGradients(_ c: InstantGSParameterGradientContext, into out: MTLBuffer) throws -> Int {
        guard let native else { return 0 }
        let count = Swift.min(views, c.cameras.count)
        var list: [InstantGSNativeGeometry.View] = []
        var withDepth = 0
        for k in 0 ..< count {
            let map = k < c.viewIndices.count ? native.mvs[c.viewIndices[k]] : nil
            if map != nil { withDepth += 1 }
            var view = InstantGSNativeGeometry.view(c.cameras[k], mvs: map)
            if let multiView, k < c.viewIndices.count {
                view.pair = multiView.pair(view: c.viewIndices[k], camera: c.cameras[k], iteration: c.iteration)
            }
            list.append(view)
        }
        try native.encode(storage: c.storage, views: list, out: out)
        return withDepth
    }

    /// The Splatelier camera of an InstantGS view: row-major world-to-camera, the pinhole of the draw's size with the
    /// principal point at the image centre (3DGS's projection), as InstantGS's preprocess projects.
    static func camera(_ c: InstantGSCamera, tileSize: Int) -> Camera {
        var viewmat = [Float](repeating: 0, count: 16)
        for row in 0..<4 { for col in 0..<4 { viewmat[row * 4 + col] = c.worldView[col * 4 + row] } }
        let fx = Float(c.width) / (2 * c.tanFovX), fy = Float(c.height) / (2 * c.tanFovY)
        return Camera(viewmat: MLXArray(viewmat, [16]),
                      intrinsics: MLXArray([fx, fy, Float(c.width) / 2, Float(c.height) / 2], [4]),
                      width: c.width, height: c.height, tileSize: tileSize, background: MLXArray.zeros([3]))
    }

    /// The live Gaussians' geometry as a `GaussianModel` (copies; the colour arrays are never evaluated).
    static func model(_ storage: InstantGSStorage) -> GaussianModel {
        let n = storage.count
        func array(_ buffer: MTLBuffer, _ shape: [Int]) -> MLXArray {
            let count = shape.reduce(1, *)
            return MLXArray(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self), count: count),
                            shape)
        }
        return GaussianModel(means: array(storage.xyz, [n, 3]), quats: array(storage.rotation, [n, 4]),
                             logScales: array(storage.scale, [n, 3]), logitOpacities: array(storage.opacity, [n]),
                             sh0: MLXArray.zeros([n, 3]), shN: MLXArray.zeros([n, GaussianModel.shRestBands, 3]))
    }

    /// Splatelier's MLX path on copies of the parameters: the packed gradients of the first `count` views (their mean).
    private func mlxGradients(_ c: InstantGSParameterGradientContext, n: Int, count: Int,
                              binning: TileBinningResult? = nil) -> (packed: MLXArray?, withDepth: Int) {
        var packed: MLXArray?
        var withDepth = 0
        autoreleasepool {
            let model = Self.model(c.storage)
            var sum: MLXArray?
            for k in 0 ..< count {
                let mvs = k < c.viewIndices.count ? depthTargets[c.viewIndices[k]] : nil
                let camera = Self.camera(c.cameras[k], tileSize: tileSize)
                guard let forward = renderer.geometryForward(model: model, camera: camera, features: { scales in
                    GeometryRegularization.cameraNormals(means: model.means, quats: model.quats, scales: scales,
                                                         camera: camera)
                }, binning: k == 0 ? binning : nil), let g = regularization.gradients(
                    model: model, renderer: renderer, camera: camera, cache: forward.cache, mvsDepth: mvs,
                    normals: (forward.features, forward.rendered)) else { continue }
                if k == 0 { lossesReader = g.losses }
                if mvs != nil { withDepth += 1 }
                let p = MLX.concatenated([g.dMeans, g.dLogScales, g.dQuats, g.dLogitOpacities.reshaped([n, 1]),
                                          MLXArray.zeros([n, 1])], axis: 1)
                sum = sum.map { $0 + p } ?? p
                if count > 1 { eval(sum!) }
            }
            guard var p = sum else { return }
            if count > 1 { p = p / Float(count) }
            eval(p)
            packed = p
        }
        return (packed, withDepth)
    }

    /// The hook: on a regularized iteration, the gradients of the geometric losses on the batch's first `views`
    /// views (their mean).
    public func gradients(_ c: InstantGSParameterGradientContext) throws -> MTLBuffer? {
        guard isActive(c.iteration), !c.cameras.isEmpty else { return nil }
        let t0 = Date()
        let n0 = c.storage.count
        guard n0 > 0 else { return nil }
        let checking = Self.checkNative && (steps < 3 || steps % 25 == 0)
        if useNative && !checking {
            guard let out = outputBuffer(n0) else { return nil }
            let withDepth = try nativeGradients(c, into: out)
            steps += 1
            viewsWithDepth += withDepth
            regularizedViews += Swift.min(views, c.cameras.count)
            seconds += Date().timeIntervalSince(t0)
            return out
        }
        try c.waitForPreviousSteps()
        let n = c.storage.count
        guard n > 0 else { return nil }
        let count = Swift.min(views, c.cameras.count)
        let probing = ProcessMemoryProbe.shared != nil && (steps < 3 || steps % 25 == 0)
        if probing { MLX.Memory.peakMemory = 0 }
        let (packed, withDepth) = mlxGradients(c, n: n, count: count)
        let first = c.cameras[0]
        guard let packed else { return nil }
        let bytes = n * 12 * 4
        guard var buffer = outputBuffer(n) else { return nil }
        let data = packed.asData(access: .noCopyIfContiguous)
        data.data.withUnsafeBytes { raw in buffer.contents().copyMemory(from: raw.baseAddress!, byteCount: bytes) }
        if checking {
            // Mode 1: native vs MLX; 2: MLX vs MLX and 3: native vs native (the noise floors: atomics, sort order).
            if checkBuffer == nil || checkBuffer!.length < bytes {
                checkBuffer = device.makeBuffer(length: bytes * 5 / 4, options: .storageModeShared)
            }
            let other = checkBuffer!
            let m = lossesReader?()
            var label = "native vs MLX"
            if Self.checkMode == 4, let native {
                // The MLX path on the native path's tile lists (ties in the sort keys ordered alike): the rest of the
                // math alone.
                label = "native vs MLX on its tile lists"
                native.keepBinning = true
                _ = try nativeGradients(c, into: other)
                native.lastCommand?.waitUntilCompleted()
                if let b = native.lastBinning {
                    let bin = TileBinningResult(flattenIds: MLXArray(b.flatten), tileOffsets: MLXArray(b.offsets),
                                                numTilesX: b.tilesX, numTilesY: b.tilesY)
                    checkIntermediates(c, native: native, binning: bin)
                    if let again = mlxGradients(c, n: n, count: 1, binning: bin).packed {
                        let d = again.asData(access: .noCopyIfContiguous)
                        d.data.withUnsafeBytes { raw in buffer.contents().copyMemory(from: raw.baseAddress!, byteCount: bytes) }
                    }
                }
            } else if Self.checkMode == 2 {
                label = "MLX vs MLX"
                if let again = mlxGradients(c, n: n, count: count).packed {
                    let d = again.asData(access: .noCopyIfContiguous)
                    d.data.withUnsafeBytes { raw in other.contents().copyMemory(from: raw.baseAddress!, byteCount: bytes) }
                }
            } else {
                _ = try nativeGradients(c, into: other)
                native?.lastCommand?.waitUntilCompleted()
                if Self.checkMode == 3 {
                    label = "native vs native"
                    buffer.contents().copyMemory(from: other.contents(), byteCount: bytes)
                    _ = try nativeGradients(c, into: other)
                    native?.lastCommand?.waitUntilCompleted()
                }
            }
            let l = native?.lastLosses()
            FileHandle.standardError.write(Data(String(
                format: "[geo check] iteration %d, %d Gaussians, %dx%d: %@: %@; losses normal %.5f/%.5f MVS %.5f/%.5f coverage %.4f/%.4f\n",
                c.iteration, n, first.width, first.height, label, Self.compare(other, buffer, n: n),
                l?.normal ?? -1, m?.normal ?? -1, l?.mvsDepth ?? -1, m?.mvsDepth ?? -1,
                l?.depthCoverage ?? -1, m?.depthCoverage ?? -1).utf8))
            if useNative && (Self.checkMode == 1 || Self.checkMode == 4) { buffer = other }
        }
        if probing {
            let s = MLX.Memory.snapshot()
            ProcessMemoryProbe.markToStandardError(String(
                format: "geometry step %d (iteration %d, %d Gaussians, %dx%d): MLX peak %.2f GB, cache %.2f GB", steps,
                c.iteration, n, first.width, first.height, Double(s.peakMemory) / 1_073_741_824,
                Double(s.cacheMemory) / 1_073_741_824))
        }
        // MLX keeps freed buffers for reuse; between regularized steps the InstantGS step needs that memory (and the
        // Gaussian count changes, so the sizes rarely match again).
        MLX.Memory.clearCache()
        steps += 1
        viewsWithDepth += withDepth
        regularizedViews += count
        seconds += Date().timeIntervalSince(t0)
        return buffer
    }
}
