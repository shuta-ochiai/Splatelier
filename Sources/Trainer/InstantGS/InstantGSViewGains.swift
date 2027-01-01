// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The InstantGS app variant's appearance terms (not upstream; opt-in): Splatelier's per-view photometric gains
// (PhotometricGains.swift) on InstantGS's training draws, through the trainer's hooks (igs_variant.metal, the loss's
// function-constant-7 specialisation). With no variant the trainer encodes upstream's kernels exactly.
//
// Photometric gains. A gain per view and colour channel multiplies the render (the composite
// the loss sees) before it meets the image, and every cotangent is scaled by it on its way back; the gain is fitted in
// closed form, each visit of a view moving its stored log gain `rate` of the way from its current gain (the mean of
// the stored log gains over the views removed) to log(Σ render·image / Σ render²), clamped to ±`maxLogGain`; the gains
// stay 1 until `startFraction` of the iterations and exist only in training. With InstantGS's batches
// a draw renders B views, so the draw's loss uses the B gains as they were before it, and the B views are then fitted
// in the batch's order.
// The state lives on the GPU (the host encodes about one step ahead), so the fit runs in a one-thread kernel.

import Foundation
import Metal

/// Splatelier's per-view photometric gains as the InstantGS trainer's `viewGains` and `afterLoss` hooks.
public final class InstantGSViewGains: InstantGSTrainingPart {
    public let config: PhotometricGainConfig
    public let viewCount: Int
    /// The first iteration whose draws fit their views' gains (InstantGS's iterations run 1 ..< iterations).
    public let start: Int
    let device: InstantGSDevice
    /// Stored natural log gains [views, 3] and their sum over the views [3] (PhotometricGains.logGains / logSum).
    let logGains: MTLBuffer
    let logSum: MTLBuffer
    /// The draw's gains [8, 3] and fit sums [8, 3, 2].
    let gains: MTLBuffer
    let sums: MTLBuffer
    public private(set) var fittedDraws = 0
    /// Snapshots of the stored log gains and their sum after the fit of every `traceEvery`-th iteration from `start`
    /// (blit copies in the step's command buffer, read after the run) for the log.
    public let traceEvery = 50
    let trace: MTLBuffer
    let traceSlots: Int

    public init(viewCount: Int, iterations: Int, config: PhotometricGainConfig = PhotometricGainConfig(),
                device: InstantGSDevice = .shared) {
        self.config = config
        self.viewCount = viewCount
        // As runTrainingLoop: Int(iterations × startFraction), the fraction clamped to [0, 1].
        start = Int(Float(iterations) * Swift.min(1, Swift.max(0, config.startFraction)))
        self.device = device
        logGains = device.buffer(Float.self, count: Swift.max(1, viewCount) * 3)
        logSum = device.buffer(Float.self, count: 4)
        gains = device.buffer(Float.self, count: kMaxViews * 3)
        sums = device.buffer(Float.self, count: kMaxViews * 6)
        memset(logGains.contents(), 0, logGains.length)
        memset(logSum.contents(), 0, logSum.length)
        traceSlots = Swift.max(0, iterations - start) / traceEvery + 1
        trace = device.buffer(Float.self, count: traceSlots * (Swift.max(1, viewCount) * 3 + 4))
        memset(trace.contents(), 0, trace.length)
    }

    let kMaxViews = 8

    private func params(_ c: InstantGSDrawContext) throws -> IGSParams {
        guard c.viewIndices.count == c.views, c.views <= kMaxViews else {
            throw InstantGSStepError.unsupported("photometric gains need the draw's scene views")
        }
        var p = IGSParams()
        p.u(c.views); p.u(viewCount); p.f(config.rate); p.f(config.maxLogGain); p.u(c.width); p.u(c.height)
        for k in 0..<kMaxViews { p.u(k < c.views ? c.viewIndices[k] : 0) }
        return p
    }

    var stateBuffers: [MTLBuffer] { [logGains, logSum, trace] }
    var workBuffers: [String: MTLBuffer] { ["gains": gains, "gain sums": sums] }

    func save() -> () -> Void {
        let buffers = stateBuffers.map { $0.saved() }, fittedDraws = fittedDraws
        return { [self] in
            buffers.forEach { $0() }
            self.fittedDraws = fittedDraws
        }
    }

    /// The `viewGains` hook: the draw's gains (and cleared fit sums).
    public func encodeGains(_ cb: MTLCommandBuffer, _ c: InstantGSDrawContext) throws -> MTLBuffer? {
        let enc = cb.igsEncoder("variant gains")
        enc.setBuffer(logGains, offset: 0, index: 0)
        enc.setBuffer(logSum, offset: 0, index: 1)
        enc.setParams(try params(c), index: 2)
        enc.setBuffer(gains, offset: 0, index: 3)
        enc.setBuffer(sums, offset: 0, index: 4)
        enc.dispatch(try device.pipeline("igs_variant_view_gains"), groups: 1, threads: 32)
        enc.endEncoding()
        return gains
    }

    /// The `afterLoss` hook: from `start` on, the sums of the draw's render and image and the fit of its views.
    public func encodeFit(_ cb: MTLCommandBuffer, _ c: InstantGSDrawContext) throws {
        guard c.iteration >= start else { return }
        let p = try params(c)
        var offsets = [UInt64](repeating: 0, count: kMaxViews)
        for (k, o) in c.targets.offsets.prefix(kMaxViews).enumerated() { offsets[k] = UInt64(o) }
        let enc = cb.igsEncoder("variant gain fit")
        enc.setBuffer(c.colorPx2, offset: 0, index: 0)
        enc.setBuffer(c.targets.buffer, offset: 0, index: 1)
        enc.setParams(p, index: 2)
        offsets.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 3) }
        enc.setBuffer(sums, offset: 0, index: 4)
        enc.setBuffer(c.pairOverflow, offset: 0, index: 5)
        let pipeline = try device.pipeline("igs_variant_gain_sums")
        enc.setComputePipelineState(pipeline)
        let blocks = Swift.max(1, Swift.min(64, (c.width * c.height + 4095) / 4096))
        enc.dispatchThreadgroups(MTLSize(width: blocks, height: c.views, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.setBuffer(logGains, offset: 0, index: 0)
        enc.setBuffer(logSum, offset: 0, index: 1)
        enc.setParams(p, index: 2)
        enc.setBuffer(sums, offset: 0, index: 3)
        enc.setBuffer(c.pairOverflow, offset: 0, index: 4)
        enc.dispatch(try device.pipeline("igs_variant_gain_fit"), groups: 1, threads: 32)
        enc.endEncoding()
        fittedDraws += 1
        let k = (c.iteration - start) / traceEvery
        if (c.iteration - start) % traceEvery == 0, k < traceSlots, let blit = cb.makeBlitCommandEncoder() {
            let stride = (viewCount * 3 + 4) * 4
            blit.copy(from: logGains, sourceOffset: 0, to: trace, destinationOffset: k * stride, size: viewCount * 12)
            blit.copy(from: logSum, sourceOffset: 0, to: trace, destinationOffset: k * stride + viewCount * 12, size: 12)
            blit.endEncoding()
        }
    }

    /// The exposure spread (std, min, max in stops) at each snapshot (read after the trainer synchronized).
    public func traceSummary() -> String {
        let stride = viewCount * 3 + 4
        let all = trace.array(Float.self, count: traceSlots * stride)
        var parts: [String] = []
        for k in 0..<traceSlots {
            let base = k * stride
            let mean = SIMD3(all[base + viewCount * 3], all[base + viewCount * 3 + 1], all[base + viewCount * 3 + 2])
                / Float(Swift.max(1, viewCount))
            let stops = (0..<viewCount).map { v -> Float in
                let l = SIMD3(all[base + 3 * v], all[base + 3 * v + 1], all[base + 3 * v + 2]) - mean
                return (l.sum() / 3) / Float(Foundation.log(2.0))
            }
            guard viewCount > 0 else { break }
            let m = stops.reduce(0, +) / Float(viewCount)
            let sd = (stops.reduce(0) { $0 + ($1 - m) * ($1 - m) } / Float(viewCount)).squareRoot()
            parts.append(String(format: "%d %.2f/%+.2f/%+.2f", start + k * traceEvery, sd, stops.min()!, stops.max()!))
        }
        return "photometric gains by iteration (exposure std / min / max, stops): " + parts.joined(separator: ", ")
    }

    /// The stored log gains with the mean removed, [views][3] (read after the trainer synchronized).
    public func logGainsByView() -> [SIMD3<Float>] {
        let stored = logGains.array(Float.self, count: viewCount * 3)
        let sum = logSum.array(Float.self, count: 3)
        let mean = SIMD3(sum[0], sum[1], sum[2]) / Float(Swift.max(1, viewCount))
        return (0..<viewCount).map { SIMD3(stored[3 * $0], stored[3 * $0 + 1], stored[3 * $0 + 2]) - mean }
    }

    /// PhotometricGains.exposureSummary: the spread of each view's exposure (mean log gain over the channels, in
    /// stops) over the views.
    public func exposureSummary() -> (minStops: Float, maxStops: Float, stdStops: Float) {
        guard viewCount > 0 else { return (0, 0, 0) }
        let stops = logGainsByView().map { ($0.sum() / 3) / Float(Foundation.log(2.0)) }
        let mean = stops.reduce(0, +) / Float(viewCount)
        let variance = stops.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(viewCount)
        return (stops.min() ?? 0, stops.max() ?? 0, variance.squareRoot())
    }
}
