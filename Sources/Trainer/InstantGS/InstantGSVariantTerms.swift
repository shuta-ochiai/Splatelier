// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The app variant's parts on one trainer (not upstream): `init(attaching:to:)` sets the trainer's options and hooks
// from the variant before the loop, `logProgress` adds the geometry's line during it, and `logReport` says after it
// what each part did. From then on the trainer's hooks hold the parts, so they live as long as the trainer.

import Foundation
import Metal
import MLX

struct InstantGSVariantTerms {
    let variant: InstantGSVariant
    private(set) var regularizer: InstantGSGeometryRegularizer?
    private(set) var viewGains: InstantGSViewGains?
    private(set) var freeSpace: InstantGSFreeSpace?
    private(set) var trace: InstantGSVariantTrace?

    /// `options`: the ones `trainer` trains `scene` with (after any scaling). Takes the MVS depth out of
    /// `depthTargets`.
    init(attaching variant: InstantGSVariant, to trainer: InstantGSTrainer, scene: InstantGSScene,
         options: InstantGSOptions, depthTargets: InstantGSDepthTargets, tileSize: Int, log: (String) -> Void) throws {
        self.variant = variant
        // One copy of the MVS depth for both terms: the MLX arrays stay only where the MLX path reads them.
        var targets = depthTargets.take()
        var depthMaps: [Int: InstantGSDepthMap] = [:]
        for view in targets.keys.sorted() {
            depthMaps[view] = InstantGSDepthMap(targets[view]!)
            if !InstantGSGeometryRegularizer.readsDepthTargets(native: variant.nativeGeometry) { targets[view] = nil }
        }
        MLX.Memory.clearCache()
        trainer.nearPlane = variant.nearPlane
        trainer.densifier.growthLimit = variant.gaussianCap
        if let g = variant.geometry {
            let r = try InstantGSGeometryRegularizer(regularization: g, iterations: options.iterations,
                                                     depthTargets: targets, depthMaps: depthMaps,
                                                     views: variant.geometryViews, endFraction: variant.geometryEndFraction,
                                                     native: variant.nativeGeometry, tileSize: tileSize)
            trainer.hooks.parameterGradients = { try r.gradients($0) }
            trainer.memorySources.append { r.memoryBreakdown() }
            trainer.parts.append(r)
            if let config = variant.multiView, variant.nativeGeometry {
                r.multiView = Self.multiView(config, regularizer: r, trainer: trainer, scene: scene,
                                             iterations: options.iterations, log: log)
            }
            regularizer = r
        }
        if let config = variant.photometricGains {
            let g = InstantGSViewGains(viewCount: scene.views.count, iterations: options.iterations, config: config)
            trainer.hooks.viewGains = { try g.encodeGains($0, $1) }
            trainer.hooks.afterLoss = { try g.encodeFit($0, $1) }
            trainer.parts.append(g)
            viewGains = g
        }
        if let config = variant.freeSpace, !depthMaps.isEmpty {
            let fs = InstantGSFreeSpace(config: config, iterations: options.iterations, depthMaps: depthMaps)
            trainer.memorySources.append { [("free-space term: work buffers", fs.allocatedBytes)] }
            trainer.hooks.beforeOptimizer = Self.alphaPass(fs)
            trainer.parts.append(fs)
            freeSpace = fs
        }
        if ProcessInfo.processInfo.environment["IGS_VARIANT_TRACE"] == "1" {
            // Diagnostic snapshots (InstantGSVariantTrace), after the loss hooks of the draw.
            let t = InstantGSVariantTrace()
            let previous = trainer.hooks.afterLoss
            trainer.hooks.afterLoss = { cb, c in
                try previous?(cb, c)
                t.encode(cb, c)
            }
            trace = t
        }
        log("[InstantGS] app variant (not upstream): \(variant.summary)"
            + (regularizer.map { ", from iteration \($0.start), \(depthMaps.count)/\(scene.views.count) views with MVS depth" } ?? ""))
    }

    /// The multi-view terms of the views `r` regularizes; chooses their neighbours now.
    private static func multiView(_ config: InstantGSMultiViewConfig, regularizer r: InstantGSGeometryRegularizer,
                                  trainer: InstantGSTrainer, scene: InstantGSScene, iterations: Int,
                                  log: (String) -> Void) -> InstantGSMultiView {
        let t0 = Date()
        let steps = (iterations - r.start) / r.regularization.every + 1
        // Twice the steps: a replayed step encodes its pair again.
        let terms = InstantGSMultiView(
            config: config, iterations: iterations, cameras: scene.views.map(\.camera), points: scene.points,
            maxPairs: 2 * steps * r.views,
            photo: { [weak trainer] in trainer?.photo(view: $0, like: $1, width: $2, height: $3) })
        log(String(format: "[InstantGS] multi-view terms: neighbours chosen in %.2f s", Date().timeIntervalSince(t0)))
        return terms
    }

    /// The `beforeOptimizer` hook of the free-space term: the float alpha pass after the bucket backward, with its
    /// check (IGS_VARIANT_ALPHA_CHECK).
    private static func alphaPass(_ freeSpace: InstantGSFreeSpace)
        -> (MTLCommandBuffer, InstantGSDrawContext) throws -> Void {
        let alphaCheck = InstantGSVariantAlphaCheck()
        return { cb, c in
            if let line = alphaCheck.pendingLine() { print(line) }
            guard let fs = try freeSpace.encodePrepare(cb, c), let f = c.forward, let projected = c.projectedGrads,
                  let opacityGrads = c.opacityGrads else { return }
            try InstantGSVariantAlphaPass.encode(
                device: .shared, cb, c, forward: f, freeSpace: fs, projected: projected, opacityGrads: opacityGrads,
                groups: f.tilesPerImage * fs.activeViews)
            try alphaCheck.encode(cb, c, forward: f, freeSpace: fs)
        }
    }

    /// The geometric losses, on every tenth regularized step.
    func logProgress(iteration: Int, log: (String) -> Void) {
        guard let r = regularizer, r.isActive(iteration), r.steps % 10 == 1, let l = r.lastLosses() else { return }
        log(String(format: "  geometry (iter %d, step %d): normal %.4f, MVS depth %.4f, depth coverage %.2f, "
                   + "%.1f ms per step so far", iteration, r.steps, l.normal, l.mvsDepth, l.depthCoverage,
                   1000 * r.seconds / Double(r.steps)))
    }

    /// What the variant's parts did in the run that has just ended.
    func logReport(_ trainer: InstantGSTrainer, log: (String) -> Void) throws {
        if let r = regularizer {
            log(String(format: "[InstantGS] geometric regularization: %d steps (%d views, %d with MVS depth), %.2f s host time",
                       r.steps, r.regularizedViews, r.viewsWithDepth, r.seconds)
                + (r.native.map { String(format: ", native kernels: GPU %.2f s projection + count, %.2f s the rest, up to %d tile pairs",
                                         $0.gpuSeconds.count, $0.gpuSeconds.rest, $0.maxPairs) } ?? ""))
            if r.useNative { r.native?.timingSummary().forEach(log) }
            if let m = r.multiView {
                try trainer.synchronize()
                log(m.summary())
            }
        }
        if let g = viewGains {
            try trainer.synchronize()
            let e = g.exposureSummary()
            log(String(format: "photometric gains: exposure %+.2f … %+.2f stops over %d views (std %.2f), fitted from iteration %d"
                       + " (%d draws)", e.minStops, e.maxStops, g.viewCount, e.stdStops, g.start, g.fittedDraws))
            log(g.traceSummary())
        }
        if let fs = freeSpace {
            try trainer.synchronize()
            log(fs.summary())
        }
        if let trace {
            try trainer.synchronize()
            trace.summary().forEach(log)
        }
        if let cap = variant.gaussianCap {
            log("[InstantGS] Gaussian cap \(cap): " + (trainer.densifier.growthStoppedAt.map {
                "growth stopped from the event at iteration \($0.iteration) (\($0.live) live)" } ?? "never reached")
                + (trainer.densifier.growthCutAt.map { "; the event at iteration \($0.iteration) cut, from \($0.live)" } ?? ""))
        }
    }
}
