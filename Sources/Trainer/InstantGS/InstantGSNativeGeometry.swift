// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The InstantGS app variant's geometric regularization on the GPU without MLX (not upstream; opt-in). The same math as
// `GeometryRegularization.gradients` on a `GaussianRenderer.geometryForward` (what `InstantGSGeometryRegularizer`
// runs through MLX), with the same kernels: Splatelier's Slang-compiled Metal (projection, tile binning, the normal
// composite and its backward, the G³S surface depth and its backward, the camera normals, the frame and projection
// backwards) dispatched straight on the InstantGS storage's buffers, plus `igs_geometry.metal` for the glue (the
// losses and their gradients, which the MLX path takes from `vjp`). Differences from the MLX path, none of which
// changes the result beyond float rounding and the order of equal sort keys: the normal composite and its backward
// run only at the loss's sample pixels (the forward's other pixels are never read, the backward's carry a zero
// cotangent), the tile pairs are sorted with the InstantGS port's stable radix sort, and all of it is encoded into
// the training queue ahead of the step, with one host wait per view for the pair count (the MLX path waits for the
// step in flight, copies the parameters out and the gradients back, and syncs inside its binning). After the
// projection, the per-Gaussian kernels of a view run on the list of the Gaussians in some tile (`listed`) instead of
// on every Gaussian: the others are in no tile list, so their results are never read and their gradients are zero.
// The surface depth, its backward and the composite's backward run in forms that do the same with less work (the
// same depth bit for bit, the same terms in the backwards' sums: gof_depth_native.slang's kernels, and thread groups
// that keep a SIMD group's lanes on one tile list where every pixel is a sample);
// `InstantGSGeometryRegularizer.kernels` 0 runs them as the MLX path does, and profile level 3 compares the two.
// Where the samples are apart, all of a view runs on compact data instead (InstantGSNativeGeometry+Compact.swift).

import Foundation
import Metal

/// Splatelier's Slang-compiled kernels (the `.metal` sources `SlangCompiledKernel` hands to MLX), each compiled as a
/// library of its own for direct dispatch.
final class SlangMetalKernels: @unchecked Sendable {
    static let shared = SlangMetalKernels()
    let device: MTLDevice
    private var pipelines: [String: MTLComputePipelineState] = [:]
    private let lock = NSLock()

    init(device: MTLDevice = InstantGSDevice.shared.device) { self.device = device }

    enum Error: Swift.Error, CustomStringConvertible {
        case missingSource(String), patchFailed(String), missingFunction(String)
        var description: String {
            switch self {
            case .missingSource(let s): return "Slang Metal source not found: \(s)"
            case .patchFailed(let s): return "Slang Metal source patch did not apply: \(s)"
            case .missingFunction(let s): return "Slang Metal function not found: \(s)"
            }
        }
    }

    static func source(_ name: String) throws -> String {
        let bundle = Bundle.module
        if let url = bundle.url(forResource: name, withExtension: "metal", subdirectory: "Slang")
            ?? bundle.url(forResource: name, withExtension: "metal") {
            return try String(contentsOf: url, encoding: .utf8)
        }
        if let root = bundle.resourceURL {
            let url = root.appendingPathComponent("Slang/\(name).metal")
            if FileManager.default.fileExists(atPath: url.path) { return try String(contentsOf: url, encoding: .utf8) }
        }
        throw Error.missingSource(name)
    }

    /// The kernel `name` of `Slang/<name>.metal`. `strided`: the per-pixel rasterizer kernels with their pixel taken
    /// as (tid · dims[4] + dims[5]) instead of tid, so a dispatch over the samples composites every dims[4]-th pixel
    /// from dims[5] on, exactly as the full dispatch does there. `listed`: the per-Gaussian kernels with their
    /// Gaussian taken from a list of indices (buffer 30) at tid instead of tid itself, so a dispatch over the list
    /// does for its Gaussians exactly what the full dispatch does for them (an entry past the kernel's own count is
    /// turned away by the kernel's bound check).
    func pipeline(_ name: String, strided: Bool = false, listed: Bool = false) throws -> MTLComputePipelineState {
        let key = name + (strided ? "|strided" : "") + (listed ? "|listed" : "")
        lock.lock()
        defer { lock.unlock() }
        if let p = pipelines[key] { return p }
        var source = try Self.source(name)
        func patch(_ plain: String, _ replacement: String, count: Int) throws {
            let found = source.components(separatedBy: plain).count - 1
            guard found == count else { throw Error.patchFailed("\(name): \(plain) found \(found) times") }
            source = source.replacingOccurrences(of: plain, with: replacement)
        }
        if strided {
            for axis in ["x", "y"] {
                try patch("int pixel_\(axis)_0 = int(tid_0.\(axis));",
                          "int pixel_\(axis)_0 = int(tid_0.\(axis)) * dims_1[4] + dims_1[5];", count: 1)
            }
        }
        if listed {
            try patch("(uint3 tid_0 [[thread_position_in_grid]], ",
                      "(uint3 tid_0 [[thread_position_in_grid]], int device* listed_0 [[buffer(30)]], ", count: 1)
            if source.contains("int i_0 = int(tid_0.x);") {
                try patch("int i_0 = int(tid_0.x);", "int i_0 = listed_0[tid_0.x];", count: 1)
            } else {
                try patch("uint i_0 = tid_0.x;", "uint i_0 = uint(listed_0[tid_0.x]);", count: 1)
            }
        }
        let options = MTLCompileOptions()
        options.mathMode = .safe
        let library = try device.makeLibrary(source: source, options: options)
        guard let function = library.makeFunction(name: name) else { throw Error.missingFunction(name) }
        let p = try device.makeComputePipelineState(function: function)
        pipelines[key] = p
        return p
    }
}

/// The native regularizer's buffers and encoders (one instance per training). The training thread owns it; the completion
/// handlers of its command buffers only touch the times that `gpuLock` guards.
final class InstantGSNativeGeometry: @unchecked Sendable {
    let regularization: GeometryRegularization
    let tileSize: Int
    let dev = InstantGSDevice.shared
    let slang: SlangMetalKernels
    /// MVS depth maps by scene view, uploaded once.
    let mvs: [Int: InstantGSDepthMap]

    var capacity = 0
    var pairCapacity = 0
    /// The compact form's room for a view's pairs.
    var pairBytes = 0
    private var pixelCapacity = 0
    var sampleCapacity = 0
    var named: [String: MTLBuffer] = [:]
    /// Per view slot: the loss statistics (counts and sums) for the losses of the step's first view.
    var stats: [MTLBuffer] = []
    var lastCommand: MTLCommandBuffer?
    var lastStats: MTLBuffer?
    /// The surface depth of the last view's samples, row by row (tests; 0: none).
    var lastDepth: MTLBuffer? { named["depth"] }
    /// igs_mv_pair's 8 floats per sample of the last pair (tests).
    var lastPairSamples: MTLBuffer? { named["mv_grads"] }
    /// The pair counts seen (for the log).
    var maxPairs = 0
    /// Summed over the views: the Gaussians in view (the per-Gaussian kernels' work) and all of them.
    var listedGaussians = 0
    var allGaussians = 0
    var lastSamples = 1
    /// GPU time of the regularizer's command buffers (projection + count, the rest), seconds (waits for the GPU).
    var gpuSeconds: (count: Double, rest: Double) {
        lastCommand?.waitUntilCompleted()
        gpuLock.lock()
        defer { gpuLock.unlock() }
        resolveSpans()
        return gpuTotals
    }
    private var gpuTotals = (count: 0.0, rest: 0.0)
    let gpuLock = NSLock()
    /// The pair count's readback: host seconds blocked on it, from its end on the GPU to the host running again, and
    /// from there to the view's first commit; GPU seconds between the count's end and the view's start (idle: nothing
    /// else is queued while the host waits).
    var countWait = (blocked: 0.0, wakeUp: 0.0, encode: 0.0, gpuIdle: 0.0)
    /// `InstantGSGeometryRegularizer.profileLevel` at init: 1 a command buffer per stage, 2 per kernel, each timed; 3
    /// also runs the MLX path's kernels on every 8th view's inputs and compares the results.
    let profileLevel: Int
    /// `InstantGSGeometryRegularizer.kernels` at init is 0: the surface depth, its backward and the composite's
    /// backward run as the MLX path runs them, not in their faster forms.
    let plainKernels: Bool
    /// `InstantGSGeometryRegularizer.kernels` at init is 2: the views whose samples are apart run on compact data
    /// (InstantGSNativeGeometry+Compact.swift). Where every pixel is a sample that is not faster.
    let compact: Bool
    /// The form of the last views, whose work buffers `named` holds.
    private var onCompactData = false
    /// The compact form's counters of each view encoded, 4 words, in a ring (igs_gv_forward's `counters`).
    lazy var sampleCounters: MTLBuffer = dev.buffer([UInt32](repeating: 0, count: 4 * Self.countedSteps))
    static let countedSteps = 4096
    /// The samples searched in those views, for the log.
    var searchedSamples = 0
    /// Tests: the compact form's 64-bit tile pairs, which it takes where a tile and a rank do not fit in 32 bits.
    var wideKeys = false
    /// gof_depth_native.slang's kernels (their buffers sit one index above gof_depth.slang's), and the surface-depth
    /// kernels dispatched with a thread per pixel (the others: a SIMD group per sample).
    private static let nativeDepthKernels: Set = ["gof_depth_coop_listed", "gof_depth_bwd_coop_listed",
                                                  "gof_depth_bwd_tile"]
    private static let perPixelDepthKernels: Set = ["gof_depth_train", "gof_depth_bwd", "gof_depth_bwd_tile"]
    /// Profile: GPU seconds per draw width and stage (in the order encoded), and the views per width.
    private var stageSeconds: [Int: [String: Double]] = [:]
    private var stageOrder: [String] = []
    var profiledViews: [Int: Int] = [:]
    /// A timed command buffer's span on the GPU's clock, and where its time goes: the totals (`rest` or the count's;
    /// neither if `extra`: a profile-only piece) and, under the profile, `stage` of the draws `width` wide. `order`: of the commits.
    private struct Span {
        var order: Int
        var start: Double, end: Double
        var rest: Bool, extra: Bool
        var stage: String?
        var width: Int
    }
    private var spans: [Span] = []
    private var timedCommands = 0
    func timeGPU(_ cb: MTLCommandBuffer, rest: Bool, stage: String? = nil, width: Int = 0, extra: Bool = false) {
        if let stage, !stageOrder.contains(stage) { stageOrder.append(stage) }
        dev.commandErrors.watch(cb, stage.map { "geometry: " + $0 } ?? "geometry")
        timedCommands += 1
        let order = timedCommands
        cb.addCompletedHandler { [weak self] cb in
            guard let self else { return }
            self.gpuLock.lock()
            self.spans.append(Span(order: order, start: cb.gpuStartTime, end: cb.gpuEndTime, rest: rest, extra: extra,
                                   stage: stage, width: width))
            self.gpuLock.unlock()
        }
    }
    /// The end of the last span resolved, and the seconds spans ran before the span ahead of them had ended.
    private var lastEnd = 0.0
    private(set) var overlapSeconds = 0.0
    /// Adds the completed spans to the times, in the order they were committed in (call with `gpuLock` held, after a
    /// wait for the last command buffer). On the GPU's clock a command buffer can start before the one ahead of it has
    /// ended, or even before that one started; it is given the time from that end on, so that the times add up to the
    /// time the GPU was busy.
    private func resolveSpans() {
        for span in spans.sorted(by: { $0.order < $1.order }) {
            let start = Swift.max(span.start, lastEnd)
            let t = Swift.max(0, span.end - start)
            overlapSeconds += Swift.min(span.end, start) - span.start
            lastEnd = Swift.max(lastEnd, span.end)
            if span.extra {} else if span.rest { gpuTotals.rest += t } else { gpuTotals.count += t }
            if let stage = span.stage { stageSeconds[span.width, default: [:]][stage, default: 0] += t }
        }
        spans.removeAll(keepingCapacity: true)
    }

    /// Profile level 3, per draw width: the kernels that ran against the MLX path's on the same inputs.
    private struct ReferenceCheck {
        var views = 0, samples = 0
        /// Samples whose surface depth / slope differ in any bit.
        var depthDiffers = 0, slopeDiffers = 0
        /// Largest relative L2 difference of the depth backward's two outputs and of the composite backward's four
        /// (the largest of them), and the same between two runs of the MLX path's kernels (their atomic sums' order).
        var frames = 0.0, opacity = 0.0, framesFloor = 0.0, opacityFloor = 0.0
        var composite = 0.0, compositeFloor = 0.0
        /// Of the samples with a depth: tile lists longer than the search's list, slopes the search measured, and
        /// the listed Gaussians.
        var valid = 0, longLists = 0, measured = 0, listedEntries = 0
    }
    private var referenceChecks: [Int: ReferenceCheck] = [:]

    /// The log lines of the pair-count wait and, under the profile, of the stages per draw width (waits for the GPU).
    func timingSummary() -> [String] {
        lastCommand?.waitUntilCompleted()
        gpuLock.lock()
        defer { gpuLock.unlock() }
        resolveSpans()
        let views = Double(Swift.max(1, countedViews))
        var lines = [String(format: "[InstantGS] geometric regularization pair-count wait: host blocked %.2f s, GPU idle "
                            + "after it %.2f s (%.2f ms per view: host wake-up %.2f, encoding %.2f); command buffers "
                            + "overlapped on the GPU's clock for %.2f s (counted once)", countWait.blocked,
                            Swift.max(0, countWait.gpuIdle), 1000 * Swift.max(0, countWait.gpuIdle) / views,
                            1000 * countWait.wakeUp / views, 1000 * countWait.encode / views, overlapSeconds),
                     String(format: "[InstantGS] geometric regularization per-Gaussian kernels: on the Gaussians in view, "
                            + "%.1f%% of all on average", 100 * Double(listedGaussians) / Double(Swift.max(1, allGaussians)))]
        if compact, countedViews > 0 {
            let c = sampleCounters.array(UInt32.self, count: 4 * Swift.min(countedViews, Self.countedSteps))
            let sums = (0..<4).map { k in stride(from: k, to: c.count, by: 4).reduce(0.0) { $0 + Double(c[$1]) } }
            let samples = Double(Swift.max(1, searchedSamples))
            lines.append(String(format: "[InstantGS] geometric regularization samples: %.1f Gaussians listed for the "
                                + "backward and %.2f walks of the search on average over the samples of the views and their "
                                + "neighbours; %.3f%% with more terms than kept, %.3f%% without a list", sums[0] / samples,
                                sums[1] / samples, 100 * sums[2] / samples, 100 * sums[3] / samples))
        }
        for width in stageSeconds.keys.sorted() {
            let stages = stageSeconds[width] ?? [:]
            let n = Double(Swift.max(1, profiledViews[width] ?? 1))
            let total = stages.values.reduce(0, +)
            lines.append(String(format: "[InstantGS] geometric regularization GPU stages at %d px (%d views, %.2f s, "
                                + "%.2f ms per view): ", width, profiledViews[width] ?? 0, total, 1000 * total / n)
                         + stageOrder.compactMap { name in stages[name].map { String(format: "%@ %.2f", name, 1000 * $0 / n) } }
                             .joined(separator: ", "))
        }
        for width in referenceChecks.keys.sorted() {
            guard let c = referenceChecks[width] else { continue }
            let valid = Double(Swift.max(1, c.valid))
            lines.append(String(
                format: "[InstantGS] geometric regularization kernels against the MLX path's at %d px (%d views, %d "
                    + "samples): surface depth differs at %d, slope at %d; depth backward relative L2 at most %.1e "
                    + "(frames) %.1e (opacity), two runs of the MLX path's %.1e %.1e; composite backward %.1e, two "
                    + "runs of the MLX path's %.1e; tile lists past the search's list %.2f%%, slopes measured by the "
                    + "search %.2f%%, %.1f Gaussians listed per sample",
                width, c.views, c.samples, c.depthDiffers, c.slopeDiffers, c.frames, c.opacity, c.framesFloor,
                c.opacityFloor, c.composite, c.compositeFloor, 100 * Double(c.longLists) / valid,
                100 * Double(c.measured) / valid, Double(c.listedEntries) / valid))
        }
        return lines
    }
    var countedViews = 0

    init(regularization: GeometryRegularization, depthMaps: [Int: InstantGSDepthMap], tileSize: Int,
         kernels: Int = InstantGSGeometryRegularizer.kernels,
         profileLevel: Int = InstantGSGeometryRegularizer.profileLevel) throws {
        self.regularization = regularization
        self.tileSize = tileSize
        self.profileLevel = profileLevel
        plainKernels = kernels == 0
        compact = kernels >= 2
        slang = SlangMetalKernels.shared
        mvs = depthMaps
        // Compile up front (outside the timed loop).
        if compact { try compileCompact() }
        for name in ["project_to_screen_fwd", "tile_aabb", "tile_lower_bound", "gof_prepare", "gof_depth_train", "gof_depth_coop",
                     "gof_depth_bwd", "gof_depth_bwd_coop", "rasterize_bwd_coop"] + Self.nativeDepthKernels {
            _ = try slang.pipeline(name)
        }
        for name in ["igs_mv_gray", "igs_mv_pair", "igs_mv_apply"] { _ = try dev.pipeline(name) }
        for name in ["tile_emit_pairs", "geo_normals_fwd", "gof_frame_bwd", "project_to_screen_bwd", "geo_normals_bwd"] {
            _ = try slang.pipeline(name, listed: true)
        }
        _ = try slang.pipeline("rasterize_fwd", strided: true)
        _ = try slang.pipeline("rasterize_bwd", strided: true)
    }

    /// The bytes of the MVS maps and of each work buffer (memory diagnostics).
    var allocatedBytes: (maps: Int, work: [(name: String, bytes: Int)]) {
        (mvs.values.map(\.buffer.length).reduce(0, +), named.map { ($0.key, $0.value.length) })
    }

    func buffer(_ name: String, bytes: Int) -> MTLBuffer {
        if let b = named[name], b.length >= bytes { return b }
        let b = dev.device.makeBuffer(length: Swift.max(16, bytes), options: .storageModeShared)!
        named[name] = b
        return b
    }

    /// Per-Gaussian buffers for `n` (grown by 1.25×).
    func perGaussian(_ name: String, _ n: Int, _ elementBytes: Int) -> MTLBuffer {
        buffer(name, bytes: capacity * elementBytes)
    }

    func reserve(gaussians n: Int) {
        if n > capacity { capacity = Swift.max(n, capacity * 5 / 4) }
    }

    /// Drops the work buffers (`InstantGSRecovery`; the GPU idle).
    func forgetWork() { named.removeAll() }

    // MARK: encoding helpers

    func encoder(_ cb: MTLCommandBuffer, _ label: String) -> MTLComputeCommandEncoder {
        let e = cb.makeComputeCommandEncoder()!
        e.label = label
        return e
    }

    func dispatch(_ e: MTLComputeCommandEncoder, _ p: MTLComputePipelineState, _ grid: (Int, Int),
                          _ group: (Int, Int)) {
        e.setComputePipelineState(p)
        e.dispatchThreads(MTLSize(width: grid.0, height: grid.1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: group.0, height: group.1, depth: 1))
    }

    func setInts(_ e: MTLComputeCommandEncoder, _ values: [Int32], _ index: Int) {
        values.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: index) }
    }

    func setFloats(_ e: MTLComputeCommandEncoder, _ values: [Float], _ index: Int) {
        values.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: index) }
    }

    func zero(_ cb: MTLCommandBuffer, _ buffers: [(MTLBuffer, Int)]) {
        let b = cb.makeBlitCommandEncoder()!
        for (buffer, bytes) in buffers where bytes > 0 { b.fill(buffer: buffer, range: 0 ..< bytes, value: 0) }
        b.endEncoding()
    }

    /// Exclusive scan of `n` uints (the InstantGS port's block scan).
    func encodeScan(_ cb: MTLCommandBuffer, input: MTLBuffer, output: MTLBuffer, n: Int) throws {
        guard n > 0 else { return }
        let blocks = (n + 1023) / 1024
        let totals = buffer("scan_totals", bytes: blocks * 4)
        var p = IGSParams()
        p.u(n)
        p.u(1)
        let e = encoder(cb, "geo scan")
        e.setBuffer(input, offset: 0, index: 0)
        e.setParams(p, index: 1)
        e.setBuffer(output, offset: 0, index: 2)
        e.setBuffer(totals, offset: 0, index: 3)
        e.dispatch(try dev.pipeline("igs_scan_blocks"), groups: blocks, threads: 256)
        if blocks > 1 {
            e.setBuffer(totals, offset: 0, index: 0)
            e.setU32(UInt32(blocks), index: 1)
            e.dispatch(try dev.pipeline("igs_scan_totals"), groups: 1, threads: 256)
            e.setBuffer(output, offset: 0, index: 0)
            e.setBuffer(totals, offset: 0, index: 1)
            e.setParams(p, index: 2)
            e.dispatch(try dev.pipeline("igs_scan_add"), groups: blocks, threads: 256)
        }
        e.endEncoding()
    }

    /// The port's stable LSD radix sort over bits [begin, end) of `count` (on the GPU, ≤ cap) ulong keys.
    func encodeSort(_ cb: MTLCommandBuffer, keys: MTLBuffer, spare: MTLBuffer, cap: Int, count: MTLBuffer,
                    countOffset: Int = 0, begin: Int, end: Int) throws -> MTLBuffer {
        let blocks = Swift.max(1, (cap + 4095) / 4096)
        let hist = buffer("radix_hist", bytes: blocks * 256 * 4)
        let offsets = buffer("radix_offsets", bytes: blocks * 256 * 4)
        var src = keys, dst = spare
        var shift = begin
        while shift < end {
            let bits = Swift.min(8, end - shift)
            var p = IGSParams()
            p.u(cap); p.u(shift); p.u(bits); p.u(blocks)
            let e = encoder(cb, "geo sort.histogram")
            e.setBuffer(src, offset: 0, index: 0)
            e.setBuffer(count, offset: countOffset, index: 1)
            e.setParams(p, index: 2)
            e.setBuffer(hist, offset: 0, index: 3)
            e.dispatch(try dev.pipeline("igs_radix_histogram"), groups: blocks, threads: 256)
            e.endEncoding()
            try encodeScan(cb, input: hist, output: offsets, n: blocks * 256)
            let e2 = encoder(cb, "geo sort.scatter")
            e2.setBuffer(src, offset: 0, index: 0)
            e2.setBuffer(count, offset: countOffset, index: 1)
            e2.setParams(p, index: 2)
            e2.setBuffer(offsets, offset: 0, index: 3)
            e2.setBuffer(dst, offset: 0, index: 4)
            e2.dispatch(try dev.pipeline("igs_radix_scatter"), groups: blocks, threads: 256)
            e2.endEncoding()
            swap(&src, &dst)
            shift += bits
        }
        return src
    }

    // MARK: the regularized step

    /// One view of the step: what the encoders need of its camera.
    struct View {
        var viewmat: [Float]       // row-major world-to-camera
        var intrinsics: [Float]    // fx, fy, cx, cy
        var width: Int
        var height: Int
        var mvs: InstantGSDepthMap?
        /// The multi-view terms' neighbour for this view (nil: none on this step).
        var pair: Pair?
    }

    /// The neighbour of a view for the multi-view terms (`InstantGSMultiView`): its camera, the two photos (uint8 CHW at
    /// the draws' sizes, with their byte offsets), where igs_mv_pair's sums go, and the settings.
    struct Pair {
        var viewmat: [Float]
        var intrinsics: [Float]
        var width: Int
        var height: Int
        var photo: (MTLBuffer, Int)
        var neighbourPhoto: (MTLBuffer, Int)
        var stats: (MTLBuffer, Int)
        var config: InstantGSMultiViewConfig
    }

    /// igs_multiview.metal's MVPairParams of a view and its neighbour with these samples.
    static func pairParams(_ v: View, _ p: Pair, stride: Int, neighbourStride: Int, weight: Float) -> IGSParams {
        var q = IGSParams()
        for (w, h, s, k) in [(v.width, v.height, stride, v.intrinsics), (p.width, p.height, neighbourStride, p.intrinsics)] {
            q.u(h / s); q.u(w / s); q.u(w); q.u(s); q.u(s / 2)
            for x in k { q.f(x) }
        }
        q.u(v.height); q.u(p.height)
        q.u(p.config.patchRadius); q.u(p.config.patchStep)
        // X_nb = R X_ref + T from the two world-to-camera matrices.
        let a = v.viewmat.map(Double.init), b = p.viewmat.map(Double.init)
        var r = [Double](repeating: 0, count: 9)
        for i in 0..<3 { for j in 0..<3 { for k in 0..<3 { r[3 * i + j] += b[4 * i + k] * a[4 * j + k] } } }
        for x in r { q.f(Float(x)) }
        for i in 0..<3 { q.f(Float(b[4 * i + 3] - (0..<3).reduce(0) { $0 + r[3 * i + $1] * a[4 * $1 + 3] })) }
        q.f(p.config.photoWeight * weight); q.f(p.config.cycleWeight * weight)
        q.f(p.config.maxError); q.f(p.config.minCosine); q.f(p.config.minDeviation * p.config.minDeviation)
        q.f(p.config.depthEdge)
        return q
    }

    /// The stride of the samples on a draw `width` wide (GeometryRegularization.gradients).
    func sampleStride(_ width: Int, _ pair: Pair?) -> Int {
        Swift.max(1, Int((Float(width) / Float(pair?.config.sampleWidth ?? regularization.sampleWidth)).rounded()))
    }

    static func view(_ c: InstantGSCamera, mvs: InstantGSDepthMap?) -> View {
        var viewmat = [Float](repeating: 0, count: 16)
        for row in 0..<4 { for col in 0..<4 { viewmat[row * 4 + col] = c.worldView[col * 4 + row] } }
        let fx = Float(c.width) / (2 * c.tanFovX), fy = Float(c.height) / (2 * c.tanFovY)
        return View(viewmat: viewmat, intrinsics: [fx, fy, Float(c.width) / 2, Float(c.height) / 2],
                    width: c.width, height: c.height, mvs: mvs)
    }

    /// Encodes the gradients of the geometric losses of `views` (the mean over them) into `out` (12 floats per
    /// Gaussian, cleared first) from the storage's parameters, ahead of the step on the training queue. Waits once per
    /// view for that view's pair count.
    func encode(storage: InstantGSStorage, views: [View], out: MTLBuffer) throws {
        let n = storage.count
        guard n > 0, !views.isEmpty else { return }
        _ = storage.flush()
        let apart = compact && views.allSatisfy { sampleStride($0.width, $0.pair) > 1 }
        if apart != onCompactData {
            // The forms share few buffers and a training changes from one to the other once: do not hold both sets.
            // (A command buffer in flight keeps the ones it uses.)
            named.removeAll()
            onCompactData = apart
        }
        if apart {
            try encodeCompact(storage: storage, views: views, out: out)
            return
        }
        reserve(gaussians: n)
        let queue = dev
        let scales = perGaussian("scales", n, 12), opac = perGaussian("opacities", n, 4)
        let means2d = perGaussian("means2d", n, 8), conics = perGaussian("conics", n, 12)
        let depths = perGaussian("depths", n, 4), radii = perGaussian("radii", n, 8)
        let aabb = perGaussian("aabb", n, 16), counts = perGaussian("counts", n, 4)
        let starts = perGaussian("starts", n, 4)
        let normals = perGaussian("normals", n, 12), normalsHalf = perGaussian("normals_half", n, 6)
        let frames = perGaussian("frames", n, 48), extents = perGaussian("extents", n, 4)
        let vFrames = perGaussian("v_frames", n, 48), vFrameOpac = perGaussian("v_frame_opac", n, 4)
        let dmg = perGaussian("dmg", n, 12), dqg = perGaussian("dqg", n, 16), dsg = perGaussian("dsg", n, 12)
        let vMeans2d = perGaussian("v_means2d", n, 8), vConics = perGaussian("v_conics", n, 12)
        let vColors = perGaussian("v_colors", n, 12), vOpac = perGaussian("v_opac", n, 4)
        let dmn = perGaussian("dmn", n, 12), dqn = perGaussian("dqn", n, 16), dsn = perGaussian("dsn", n, 12)
        let dmf = perGaussian("dmf", n, 12), dqf = perGaussian("dqf", n, 16), dsf = perGaussian("dsf", n, 12)
        let total = buffer("total", bytes: 16)
        // The Gaussians in view: flags, their scan, and the list (with the entries igs_geo_in_view_list adds behind it).
        let inView = perGaussian("in_view", n, 4), inViewStarts = perGaussian("in_view_starts", n, 4)
        let list = buffer("in_view_list", bytes: (capacity + 256) * 4)
        let count = [Int32(n)]
        let groups64 = ((n + 63) / 64) * 64
        let viewWeight = 1 / Float(views.count)
        let every = Float(regularization.every)

        let cb0 = queue.makeCommandBuffer()!
        cb0.label = "geo activate"
        zero(cb0, [(out, n * 48)])
        let e0 = encoder(cb0, "geo activate")
        e0.setBuffer(storage.scale, offset: 0, index: 0)
        e0.setBuffer(storage.opacity, offset: 0, index: 1)
        e0.setU32(UInt32(n), index: 2)
        e0.setBuffer(scales, offset: 0, index: 3)
        e0.setBuffer(opac, offset: 0, index: 4)
        e0.dispatch(try dev.pipeline("igs_geo_activate"), groups: (n + 255) / 256, threads: 256)
        e0.endEncoding()
        // Outside the totals (as before the profile timed it); the profile shows it with the first view's stages.
        if profileLevel > 0 {
            timeGPU(cb0, rest: false, stage: "activation", width: views[0].width, extra: true)
        } else {
            dev.commandErrors.watch(cb0, "geometry")
        }
        cb0.commit()

        while stats.count < views.count { stats.append(dev.device.makeBuffer(length: 32, options: .storageModeShared)!) }
        // A view with a neighbour for the multi-view terms comes after a pass of the neighbour's own: its surface depth
        // at the samples alone, into `nb_depth`.
        var passes: [(slot: Int, view: View, neighbour: Bool)] = []
        for (k, v) in views.enumerated() {
            if let p = v.pair {
                passes.append((k, View(viewmat: p.viewmat, intrinsics: p.intrinsics, width: p.width, height: p.height,
                                       mvs: nil, pair: p), true))
            }
            passes.append((k, v, false))
        }
        var neighbourReady = false
        for (k, v, neighbourPass) in passes {
            if neighbourPass { neighbourReady = false }
            let W = v.width, H = v.height
            let numTilesX = (W + tileSize - 1) / tileSize, numTilesY = (H + tileSize - 1) / tileSize
            let numTiles = numTilesX * numTilesY
            let imageDims: [Float] = [Float(W), Float(H)]
            let aabbDims: [Int32] = [Int32(numTilesX), Int32(numTilesY), Int32(tileSize), Int32(n), 1]

            // Projection, tile counts and their scan; the pair count read back.
            var cb = queue.makeCommandBuffer()!
            cb.label = "geo project"
            var e = encoder(cb, "geo project")
            // IGS_GEO_PROFILE: a command buffer per stage (1; `stage` empty: none here) or per kernel (2), each timed.
            var counting = true
            var firstOfView: Double?
            func split(_ stage: String, _ kernel: String? = nil) {
                guard profileLevel >= 2 || (profileLevel == 1 && !stage.isEmpty) else { return }
                e.endEncoding()
                timeGPU(cb, rest: !counting, stage: profileLevel >= 2 ? kernel ?? stage : stage, width: W)
                cb.commit()
                if !counting, firstOfView == nil { firstOfView = ProcessInfo.processInfo.systemUptime }
                cb = queue.makeCommandBuffer()!
                e = encoder(cb, kernel ?? stage)
            }
            e.setBuffer(storage.xyz, offset: 0, index: 0)
            e.setBuffer(storage.rotation, offset: 0, index: 1)
            e.setBuffer(scales, offset: 0, index: 2)
            setFloats(e, v.viewmat, 3)
            setFloats(e, v.intrinsics, 4)
            setFloats(e, imageDims, 5)
            e.setBuffer(opac, offset: 0, index: 6)
            setInts(e, count, 7)
            e.setBuffer(means2d, offset: 0, index: 8)
            e.setBuffer(conics, offset: 0, index: 9)
            e.setBuffer(depths, offset: 0, index: 10)
            e.setBuffer(radii, offset: 0, index: 11)
            dispatch(e, try slang.pipeline("project_to_screen_fwd"), (groups64, 1), (64, 1))
            split("", "projection")
            e.setBuffer(means2d, offset: 0, index: 0)
            e.setBuffer(radii, offset: 0, index: 1)
            e.setBuffer(depths, offset: 0, index: 2)
            e.setBuffer(conics, offset: 0, index: 3)
            e.setBuffer(opac, offset: 0, index: 4)
            setInts(e, aabbDims, 5)
            e.setBuffer(aabb, offset: 0, index: 6)
            e.setBuffer(counts, offset: 0, index: 7)
            dispatch(e, try slang.pipeline("tile_aabb"), (n, 1), (256, 1))
            e.endEncoding()
            try encodeScan(cb, input: counts, output: starts, n: n)
            e = encoder(cb, "geo total")
            e.setBuffer(counts, offset: 0, index: 0)
            e.setBuffer(starts, offset: 0, index: 1)
            e.setU32(UInt32(n), index: 2)
            e.setBuffer(total, offset: 0, index: 3)
            e.dispatch(try dev.pipeline("igs_geo_total"), groups: 1, threads: 32)
            split("", "tile counts")
            e.setBuffer(counts, offset: 0, index: 0)
            e.setU32(UInt32(n), index: 1)
            e.setBuffer(inView, offset: 0, index: 2)
            e.dispatch(try dev.pipeline("igs_geo_in_view"), groups: (n + 255) / 256, threads: 256)
            e.endEncoding()
            try encodeScan(cb, input: inView, output: inViewStarts, n: n)
            e = encoder(cb, "geo in view")
            e.setBuffer(inView, offset: 0, index: 0)
            e.setBuffer(inViewStarts, offset: 0, index: 1)
            e.setU32(UInt32(n), index: 2)
            e.setBuffer(list, offset: 0, index: 3)
            e.setBuffer(total, offset: 0, index: 4)
            e.dispatch(try dev.pipeline("igs_geo_in_view_list"), groups: (n + 255) / 256, threads: 256)
            e.endEncoding()
            timeGPU(cb, rest: false, stage: profileLevel >= 2 ? "in-view list" : profileLevel == 1 ? "projection + count" : nil,
                    width: W)
            cb.commit()
            // The surface-depth search's ray frames and extents of the Gaussians (gof_prepare, of every Gaussian: the
            // largest extent is taken over all the projection kept) need nothing of the count, so they run while the
            // host waits for it and encodes the view, instead of leaving the GPU idle for that long.
            let frameCommands = queue.makeCommandBuffer()!
            frameCommands.label = "geo frames"
            let depthParams = buffer("depth_params_\(k)", bytes: 16)
            do {
                let e = encoder(frameCommands, "geo frames")
                e.setBuffer(storage.xyz, offset: 0, index: 0)
                e.setBuffer(storage.rotation, offset: 0, index: 1)
                e.setBuffer(scales, offset: 0, index: 2)
                setFloats(e, v.viewmat, 3)
                setInts(e, count, 4)
                e.setBuffer(frames, offset: 0, index: 5)
                e.setBuffer(extents, offset: 0, index: 6)
                dispatch(e, try slang.pipeline("gof_prepare"), (groups64, 1), (64, 1))
                e.setBuffer(extents, offset: 0, index: 0)
                e.setBuffer(radii, offset: 0, index: 1)
                e.setU32(UInt32(n), index: 2)
                setFloats(e, [regularization.depth.nearPlane, Float(regularization.depth.profile.rawValue)], 3)
                e.setBuffer(depthParams, offset: 0, index: 4)
                e.dispatch(try dev.pipeline("igs_geo_depth_params"), groups: 1, threads: 1024)
                e.endEncoding()
            }
            timeGPU(frameCommands, rest: true, stage: profileLevel >= 2 ? "depth frames" : profileLevel == 1 ? "surface depth" : nil,
                    width: W)
            frameCommands.addCompletedHandler { [weak self] cb in
                guard let self else { return }
                self.gpuLock.lock()
                self.countWait.gpuIdle -= cb.gpuEndTime - cb.gpuStartTime
                self.gpuLock.unlock()
            }
            frameCommands.commit()
            let waitStart = ProcessInfo.processInfo.systemUptime
            cb.waitUntilCompleted()
            let waitEnd = ProcessInfo.processInfo.systemUptime
            try dev.commandErrors.check(cb)
            let countEnd = cb.gpuEndTime
            counting = false
            let pairs = Int(total.contents().load(as: UInt32.self))
            maxPairs = Swift.max(maxPairs, pairs)
            guard pairs > 0 else { continue }
            // The per-Gaussian kernels from here on run on the list (`listed` long; the Slang ones in groups of 64).
            let listed = Int(total.contents().load(fromByteOffset: 4, as: UInt32.self))
            let listed64 = ((listed + 63) / 64) * 64
            listedGaussians += listed
            allGaussians += n
            if pairs > pairCapacity { pairCapacity = Swift.max(pairs, pairCapacity * 5 / 4) }
            let tileIds = buffer("tile_ids", bytes: pairCapacity * 4)
            let sortKeys = buffer("sort_keys", bytes: pairCapacity * 4)
            let gauss = buffer("gauss", bytes: pairCapacity * 4)
            let keys = buffer("keys", bytes: pairCapacity * 8), spare = buffer("keys_spare", bytes: pairCapacity * 8)
            let flatten = buffer("flatten", bytes: pairCapacity * 4)
            let sortedTiles = buffer("sorted_tiles", bytes: pairCapacity * 4)
            let tileOffsets = buffer("tile_offsets", bytes: (numTiles + 1) * 4)
            let stride = sampleStride(W, v.pair)
            let offset = stride / 2
            let (hs, ws) = (H / stride, W / stride)
            if W * H > pixelCapacity { pixelCapacity = W * H }
            if hs * ws > sampleCapacity { sampleCapacity = hs * ws }
            let renderColor = buffer("render_color", bytes: pixelCapacity * 12)
            let renderAlpha = buffer("render_alpha", bytes: pixelCapacity * 4)
            let lastIds = buffer("last_ids", bytes: pixelCapacity * 4)
            let vRenderColor = buffer("v_render_color", bytes: pixelCapacity * 12)
            let vRenderAlpha = buffer("v_render_alpha", bytes: pixelCapacity * 4)
            let depthMap = buffer(neighbourPass ? "nb_depth" : "depth", bytes: sampleCapacity * 4), slope = buffer("slope", bytes: sampleCapacity * 4)
            let vDepth = buffer("v_depth", bytes: sampleCapacity * 4)
            let st = stats[k]
            let layout = TileBinning.sortKeyLayout(numTiles: numTiles)
            let rasterDims: [Int32] = [Int32(W), Int32(H), Int32(tileSize), Int32(numTilesX), Int32(stride), Int32(offset)]
            let camera = v.viewmat + v.intrinsics
            var depthDims: [Int32] = [Int32(W), Int32(H), Int32(tileSize), Int32(numTilesX),
                                      Int32(regularization.depth.bisectionIterations), Int32(stride)]
            let sampleGrid = (ws, hs)

            cb = queue.makeCommandBuffer()!
            cb.label = "geo view"
            // The GPU's wait for this view after the count (the host's wake-up and encoding; the frames' time, which
            // lies in it, is taken off where they complete).
            cb.addCompletedHandler { [weak self] cb in
                guard let self else { return }
                self.gpuLock.lock()
                self.countWait.gpuIdle += Swift.max(0, cb.gpuStartTime - countEnd)
                self.gpuLock.unlock()
            }
            // The checks (against the MLX path, and profile level 3's on every 8th view) read the per-Gaussian results
            // of every Gaussian: zero where not listed.
            let checked = profileLevel >= 3 && countedViews % 8 == 0 && !neighbourPass
            zero(cb, [(st, 32)] + (!(keepBinning || checked) ? [] : [
                (vFrames, n * 48), (vFrameOpac, n * 4), (vMeans2d, n * 8), (vConics, n * 12), (vColors, n * 12),
                (vOpac, n * 4), (dmg, n * 12), (dqg, n * 16), (dsg, n * 12), (dmn, n * 12), (dqn, n * 16), (dsn, n * 12),
                (dmf, n * 12), (dqf, n * 16), (dsf, n * 12)]))
            e = encoder(cb, "geo binning")
            e.setBuffer(list, offset: 0, index: 0)
            e.setU32(UInt32(n), index: 1)
            for (i, b) in [vFrames, vFrameOpac, vMeans2d, vConics, vColors, vOpac].enumerated() {
                e.setBuffer(b, offset: 0, index: 2 + i)
            }
            e.dispatch(try dev.pipeline("igs_geo_clear"), groups: (listed + 255) / 256, threads: 256)
            split("", "clear")
            // Tile pairs, sorted by (tile, depth), and the tile ranges (TileBinning.binSorted).
            e.setBuffer(aabb, offset: 0, index: 8)
            e.setBuffer(counts, offset: 0, index: 9)
            e.setBuffer(starts, offset: 0, index: 10)
            e.setBuffer(depths, offset: 0, index: 11)
            setInts(e, [Int32(numTilesX), Int32(n), Int32(layout.depthBits), Int32(layout.depthShift),
                        Int32(bitPattern: TileBinning.nearPlane.bitPattern),
                        Int32(bitPattern: TileBinning.farPlane.bitPattern)], 12)
            e.setBuffer(means2d, offset: 0, index: 13)
            e.setBuffer(radii, offset: 0, index: 14)
            e.setBuffer(conics, offset: 0, index: 15)
            e.setBuffer(opac, offset: 0, index: 16)
            setInts(e, aabbDims, 17)
            e.setBuffer(tileIds, offset: 0, index: 18)
            e.setBuffer(sortKeys, offset: 0, index: 19)
            e.setBuffer(gauss, offset: 0, index: 20)
            e.setBuffer(list, offset: 0, index: 30)
            dispatch(e, try slang.pipeline("tile_emit_pairs", listed: true), (listed, 1), (256, 1))
            split("", "emit pairs")
            e.setBuffer(sortKeys, offset: 0, index: 0)
            e.setBuffer(gauss, offset: 0, index: 1)
            e.setBuffer(total, offset: 0, index: 2)
            e.setBuffer(keys, offset: 0, index: 3)
            e.dispatch(try dev.pipeline("igs_geo_pack_keys"), groups: (pairs + 255) / 256, threads: 256)
            e.endEncoding()
            e = encoder(cb, "geo emit")
            split("emit", "pack keys")
            e.endEncoding()
            let sorted = try encodeSort(cb, keys: keys, spare: spare, cap: pairs, count: total, begin: 32, end: 63)
            e = encoder(cb, "geo ranges")
            split("sort")
            e.setBuffer(sorted, offset: 0, index: 0)
            e.setBuffer(total, offset: 0, index: 1)
            e.setU32(UInt32(layout.depthBits), index: 2)
            e.setBuffer(flatten, offset: 0, index: 3)
            e.setBuffer(sortedTiles, offset: 0, index: 4)
            e.dispatch(try dev.pipeline("igs_geo_unpack_keys"), groups: (pairs + 255) / 256, threads: 256)
            split("", "unpack keys")
            e.setBuffer(sortedTiles, offset: 0, index: 21)
            setInts(e, [Int32(pairs), Int32(numTiles)], 22)
            e.setBuffer(tileOffsets, offset: 0, index: 23)
            dispatch(e, try slang.pipeline("tile_lower_bound"), (numTiles + 1, 1), (128, 1))

            split("ranges", "tile ranges")
            // Camera normals and their composite with alpha at the samples (geometryForward's rasterizer).
            func encodeCameraNormals(_ e: MTLComputeCommandEncoder) throws {
                e.setBuffer(storage.xyz, offset: 0, index: 0)
                e.setBuffer(storage.rotation, offset: 0, index: 1)
                e.setBuffer(scales, offset: 0, index: 2)
                setFloats(e, v.viewmat, 3)
                setInts(e, count, 4)
                e.setBuffer(normals, offset: 0, index: 7)
                e.setBuffer(list, offset: 0, index: 30)
                dispatch(e, try slang.pipeline("geo_normals_fwd", listed: true), (listed64, 1), (64, 1))
            }
            if !neighbourPass {
                try encodeCameraNormals(e)
                e.setBuffer(normals, offset: 0, index: 0)
                e.setBuffer(list, offset: 0, index: 1)
                e.setU32(UInt32(n), index: 2)
                e.setBuffer(normalsHalf, offset: 0, index: 3)
                e.dispatch(try dev.pipeline("igs_geo_to_half"), groups: (listed + 255) / 256, threads: 256)
                split("", "camera normals")
            }
            // Where every pixel is a sample, a SIMD group of the per-pixel kernels takes 8 × 4 pixels of one tile,
            // whose lanes walk the same tile list in step (the MLX path: thread groups of 16 × 16 pixels, with two or
            // three tiles' pixels in a SIMD group; each pixel's result is the same either way).
            let coop = stride > 1
            let tileGroups = !plainKernels && !coop && tileSize % 8 == 0
            let pixelGroup = tileGroups ? (8, 4) : (16, 16)
            if !neighbourPass {
                e.setBuffer(means2d, offset: 0, index: 0)
                e.setBuffer(conics, offset: 0, index: 1)
                e.setBuffer(normalsHalf, offset: 0, index: 2)
                e.setBuffer(opac, offset: 0, index: 3)
                e.setBuffer(flatten, offset: 0, index: 4)
                e.setBuffer(tileOffsets, offset: 0, index: 5)
                setInts(e, rasterDims, 6)
                setFloats(e, [0, 0, 0], 7)
                e.setBuffer(renderColor, offset: 0, index: 8)
                e.setBuffer(renderAlpha, offset: 0, index: 9)
                e.setBuffer(lastIds, offset: 0, index: 10)
                dispatch(e, try slang.pipeline("rasterize_fwd", strided: true), sampleGrid, pixelGroup)

                split("normals + composite", "composite")
            }
            // G³S surface depth at the samples (GaussianSurfaceDepth.render) on the frames above, and further down its
            // backward: a SIMD group per sample where the samples are apart, a thread per pixel otherwise
            // (GaussianSurfaceDepth's choice). Where the samples are apart, gof_depth_native.slang's search, which
            // also lists each sample's Gaussians (18 words per sample), and its backward on that list; where every
            // pixel is a sample, its backward of a tile's pixels in one SIMD group.
            typealias DepthKernel = (name: String, group: (Int, Int))
            let listedDepth = !plainKernels && coop
            let contributors = buffer("contributors", bytes: listedDepth ? sampleCapacity * 72 : 16)
            let plainSearch: DepthKernel = coop ? ("gof_depth_coop", (32, 4)) : ("gof_depth_train", (16, 16))
            let plainDepthBackward: DepthKernel = coop ? ("gof_depth_bwd_coop", (32, 4)) : ("gof_depth_bwd", (16, 16))
            /// Binds the surface-depth kernels' inputs and returns the index behind them.
            func bindDepth(_ e: MTLComputeCommandEncoder, _ kernel: String) -> Int {
                let shift = Self.nativeDepthKernels.contains(kernel) ? 1 : 0
                if shift == 1 { e.setBuffer(contributors, offset: 0, index: 0) }
                e.setBuffer(frames, offset: 0, index: 7 + shift)
                e.setBuffer(extents, offset: 0, index: 8 + shift)
                e.setBuffer(depths, offset: 0, index: 9 + shift)
                e.setBuffer(opac, offset: 0, index: 10 + shift)
                e.setBuffer(means2d, offset: 0, index: 11 + shift)
                e.setBuffer(conics, offset: 0, index: 12 + shift)
                e.setBuffer(flatten, offset: 0, index: 13 + shift)
                e.setBuffer(tileOffsets, offset: 0, index: 14 + shift)
                setInts(e, depthDims, 15 + shift)
                setFloats(e, camera, 16 + shift)
                e.setBuffer(depthParams, offset: 0, index: 17 + shift)
                return 18 + shift
            }
            func depthGrid(_ kernel: String) -> (Int, Int) {
                Self.perPixelDepthKernels.contains(kernel) ? (ws, hs) : (ws * 32, hs)
            }
            func encodeDepth(_ e: MTLComputeCommandEncoder, _ kernel: DepthKernel, depth: MTLBuffer, slope: MTLBuffer) throws {
                let out = bindDepth(e, kernel.name)
                e.setBuffer(depth, offset: 0, index: out)
                e.setBuffer(slope, offset: 0, index: out + 1)
                dispatch(e, try slang.pipeline(kernel.name), depthGrid(kernel.name), kernel.group)
            }
            func encodeDepthBackward(_ e: MTLComputeCommandEncoder, _ kernel: DepthKernel, depth: MTLBuffer,
                                     slope: MTLBuffer, vFrames: MTLBuffer, vFrameOpac: MTLBuffer) throws {
                let out = bindDepth(e, kernel.name) + 2
                e.setBuffer(depth, offset: 0, index: out)
                e.setBuffer(slope, offset: 0, index: out + 1)
                e.setBuffer(vDepth, offset: 0, index: out + 2)
                e.setBuffer(vFrames, offset: 0, index: out + 3)
                e.setBuffer(vFrameOpac, offset: 0, index: out + 4)
                dispatch(e, try slang.pipeline(kernel.name), depthGrid(kernel.name), kernel.group)
            }
            try encodeDepth(e, listedDepth ? ("gof_depth_coop_listed", (32, 1)) : coop ? plainSearch : ("gof_depth_train", pixelGroup),
                            depth: depthMap, slope: slope)

            split("surface depth", neighbourPass ? "neighbour depth" : nil)
            if neighbourPass {
                e.endEncoding()
                timeGPU(cb, rest: true)
                cb.commit()
                lastCommand = cb
                neighbourReady = true
                if profileLevel > 0 { profiledViews[W, default: 0] += 1 }
                continue
            }
            // Profile level 3, every 8th view: the MLX path's kernels on the same inputs, each in a command buffer of
            // its own outside the view's times, and their results compared with the view's when it is done.
            func apart(_ body: (MTLCommandBuffer) throws -> Void) rethrows {
                let other = queue.makeCommandBuffer()!
                other.label = "geo reference"
                try body(other)
                timeGPU(other, rest: true, extra: true)
                other.commit()
            }
            let refDepth = buffer("ref_depth", bytes: checked ? sampleCapacity * 4 : 16)
            let refSlope = buffer("ref_slope", bytes: checked ? sampleCapacity * 4 : 16)
            // Two runs of each backward: they differ by the order of their atomic sums.
            let refFrames = (0..<2).map { buffer("ref_v_frames_\($0)", bytes: checked ? capacity * 48 : 16) }
            let refFrameOpac = (0..<2).map { buffer("ref_v_frame_opac_\($0)", bytes: checked ? capacity * 4 : 16) }
            let refComposite = (0..<2).map { i in
                [8, 12, 12, 4].enumerated().map { part, bytes in
                    buffer("ref_composite_\(i)_\(part)", bytes: checked ? capacity * bytes : 16)
                }
            }
            if checked {
                try apart { other in
                    let e = encoder(other, "geo reference search")
                    try encodeDepth(e, plainSearch, depth: refDepth, slope: refSlope)
                    e.endEncoding()
                }
            }
            let maps = SampleMaps(depth: depthMap, normal: renderColor, alpha: renderAlpha, vDepth: vDepth,
                                  vNormal: vRenderColor, vAlpha: vRenderAlpha, perSample: false)
            try encodeLosses(e, v, maps, stats: st, stride: stride, weight: every * viewWeight)
            split("losses")
            if let p = v.pair, neighbourReady {
                try encodeMultiView(e, v, p, maps, grays: encodeGrays(e, v, p), stride: stride, weight: every * viewWeight)
                split("multi-view terms")
            }
            // Surface-depth backward (GaussianSurfaceDepth.backward).
            depthDims[4] = 0
            try encodeDepthBackward(e, listedDepth ? ("gof_depth_bwd_coop_listed", (32, 1)) : coop ? plainDepthBackward
                                        : tileGroups ? ("gof_depth_bwd_tile", (8, 4)) : ("gof_depth_bwd", pixelGroup),
                                    depth: depthMap, slope: slope, vFrames: vFrames, vFrameOpac: vFrameOpac)
            split("", "depth backward")
            e.setBuffer(storage.xyz, offset: 0, index: 0)
            e.setBuffer(storage.rotation, offset: 0, index: 1)
            e.setBuffer(scales, offset: 0, index: 2)
            setFloats(e, v.viewmat, 3)
            setInts(e, count, 4)
            e.setBuffer(vFrames, offset: 0, index: 6)
            e.setBuffer(dmg, offset: 0, index: 8)
            e.setBuffer(dqg, offset: 0, index: 9)
            e.setBuffer(dsg, offset: 0, index: 10)
            e.setBuffer(list, offset: 0, index: 30)
            dispatch(e, try slang.pipeline("gof_frame_bwd", listed: true), (listed64, 1), (64, 1))

            split("surface depth backward", "frame backward")
            if checked {
                for i in 0..<2 {
                    try apart { other in
                        zero(other, [(refFrames[i], n * 48), (refFrameOpac[i], n * 4)])
                        let e = encoder(other, "geo reference depth backward")
                        try encodeDepthBackward(e, plainDepthBackward, depth: refDepth, slope: refSlope,
                                                vFrames: refFrames[i], vFrameOpac: refFrameOpac[i])
                        e.endEncoding()
                    }
                }
            }
            // Normal-composite backward (GaussianRenderer.backwardFeatures) and the camera normals' backward. Where
            // every pixel is a sample, GaussianRenderer's own cooperative kernel: a tile's pixels in one SIMD group,
            // their sums added once.
            func encodeCompositeBackward(_ e: MTLComputeCommandEncoder, plain: Bool, sums: [MTLBuffer]) throws {
                e.setBuffer(means2d, offset: 0, index: 0)
                e.setBuffer(conics, offset: 0, index: 1)
                e.setBuffer(normalsHalf, offset: 0, index: 2)
                e.setBuffer(opac, offset: 0, index: 3)
                e.setBuffer(flatten, offset: 0, index: 4)
                e.setBuffer(tileOffsets, offset: 0, index: 5)
                setInts(e, rasterDims, 6)
                setFloats(e, [0, 0, 0], 7)
                e.setBuffer(renderAlpha, offset: 0, index: 8)
                e.setBuffer(lastIds, offset: 0, index: 9)
                e.setBuffer(vRenderColor, offset: 0, index: 10)
                e.setBuffer(vRenderAlpha, offset: 0, index: 11)
                for (i, b) in sums.enumerated() { e.setBuffer(b, offset: 0, index: 12 + i) }
                if !plain && tileGroups {
                    dispatch(e, try slang.pipeline("rasterize_bwd_coop"), sampleGrid, (8, 4))
                } else {
                    dispatch(e, try slang.pipeline("rasterize_bwd", strided: true), sampleGrid, (16, 16))
                }
            }
            try encodeCompositeBackward(e, plain: false, sums: [vMeans2d, vConics, vColors, vOpac])
            split("", "composite backward")
            if checked {
                for sums in refComposite {
                    try apart { other in
                        zero(other, [(sums[0], n * 8), (sums[1], n * 12), (sums[2], n * 12), (sums[3], n * 4)])
                        let e = encoder(other, "geo reference composite backward")
                        try encodeCompositeBackward(e, plain: true, sums: sums)
                        e.endEncoding()
                    }
                }
            }
            e.setBuffer(storage.xyz, offset: 0, index: 12)
            e.setBuffer(storage.rotation, offset: 0, index: 13)
            e.setBuffer(scales, offset: 0, index: 14)
            setFloats(e, v.viewmat, 15)
            setFloats(e, v.intrinsics, 16)
            setFloats(e, imageDims, 17)
            setInts(e, count, 18)
            e.setBuffer(vMeans2d, offset: 0, index: 19)
            e.setBuffer(vConics, offset: 0, index: 20)
            e.setBuffer(dmn, offset: 0, index: 21)
            e.setBuffer(dqn, offset: 0, index: 22)
            e.setBuffer(dsn, offset: 0, index: 23)
            e.setBuffer(list, offset: 0, index: 30)
            dispatch(e, try slang.pipeline("project_to_screen_bwd", listed: true), (listed64, 1), (64, 1))
            split("", "projection backward")
            e.setBuffer(storage.xyz, offset: 0, index: 0)
            e.setBuffer(storage.rotation, offset: 0, index: 1)
            e.setBuffer(scales, offset: 0, index: 2)
            setFloats(e, v.viewmat, 3)
            setInts(e, count, 4)
            e.setBuffer(vColors, offset: 0, index: 5)
            e.setBuffer(dmf, offset: 0, index: 8)
            e.setBuffer(dqf, offset: 0, index: 9)
            e.setBuffer(dsf, offset: 0, index: 10)
            e.setBuffer(list, offset: 0, index: 30)
            dispatch(e, try slang.pipeline("geo_normals_bwd", listed: true), (listed64, 1), (64, 1))

            split("composite + normals backward", "normals backward")
            // Sum into the step's buffer.
            let parts = [scales, opac, dmg, dqg, dsg, vFrameOpac, dmn, dqn, dsn, vOpac, dmf, dqf, dsf]
            for (i, b) in parts.enumerated() { e.setBuffer(b, offset: 0, index: i) }
            e.setU32(UInt32(n), index: 13)
            e.setBuffer(out, offset: 0, index: 14)
            e.setBuffer(list, offset: 0, index: 15)
            e.dispatch(try dev.pipeline("igs_geo_combine"), groups: (listed + 255) / 256, threads: 256)
            split("combine")
            e.endEncoding()
            timeGPU(cb, rest: true)
            cb.commit()
            let committed = firstOfView ?? ProcessInfo.processInfo.systemUptime
            gpuLock.lock()
            countWait.blocked += waitEnd - waitStart
            countWait.wakeUp += Swift.max(0, waitEnd - countEnd)
            countWait.encode += committed - waitEnd
            countedViews += 1
            if profileLevel > 0 { profiledViews[W, default: 0] += 1 }
            gpuLock.unlock()
            lastCommand = cb
            lastGrid = (hs, ws, stride, offset, W)
            if checked {
                cb.waitUntilCompleted()
                compareWithReference(width: W, samples: hs * ws, gaussians: n, depth: (depthMap, refDepth),
                                     slope: (slope, refSlope), contributors: listedDepth ? contributors : nil,
                                     frames: [vFrames] + refFrames, opacity: [vFrameOpac] + refFrameOpac,
                                     composite: [[vMeans2d, vConics, vColors, vOpac]] + refComposite)
            }
            if keepBinning {
                cb.waitUntilCompleted()
                let f = flatten.contents().assumingMemoryBound(to: Int32.self)
                let o = tileOffsets.contents().assumingMemoryBound(to: Int32.self)
                lastBinning = (Array(UnsafeBufferPointer(start: f, count: pairs)),
                               Array(UnsafeBufferPointer(start: o, count: numTiles + 1)), numTilesX, numTilesY)
            }
            if k == 0 {
                lastStats = st
                lastSamples = hs * ws
            }
        }
    }

    /// What the losses read and write of a view, row by row: `depth` and `vDepth` one per sample, the composited normal
    /// (3 floats) and alpha and their cotangents one per pixel of the draw, or one per sample (`perSample`).
    struct SampleMaps {
        var depth: MTLBuffer, normal: MTLBuffer, alpha: MTLBuffer
        var vDepth: MTLBuffer, vNormal: MTLBuffer, vAlpha: MTLBuffer
        var perSample: Bool
        /// igs_geometry.metal's kGeoSampleMaps.
        var constants: [Int: Bool] { perSample ? [21: true] : [:] }
    }

    /// The losses and their cotangents (GeometryRegularization.gradients' lossFn and vjp) of a view, its sums in `st`.
    /// `weight`: the losses' common factor (the interval over the number of views).
    func encodeLosses(_ e: MTLComputeCommandEncoder, _ v: View, _ maps: SampleMaps, stats st: MTLBuffer, stride: Int,
                      weight: Float) throws {
        let W = v.width, (hs, ws) = (v.height / stride, W / stride), sampleGrid = (ws, hs)
        let target = buffer("mvs_target", bytes: sampleCapacity * 4), targetMask = buffer("mvs_mask", bytes: sampleCapacity * 4)
        let nmask = buffer("nmask", bytes: sampleCapacity * 4), mmask = buffer("mmask", bytes: sampleCapacity * 4)
        let gab = buffer("gab", bytes: sampleCapacity * 24)
        var grid = IGSParams()
        grid.u(hs); grid.u(ws); grid.u(W); grid.u(stride); grid.u(stride / 2)
        for x in v.intrinsics { grid.f(x) }
        var lp = IGSParams()
        lp.f(regularization.normalWeight * weight)
        lp.f(regularization.mvsDepthWeight * weight)
        lp.f(regularization.mvsTruncation ?? -1)
        lp.u(v.mvs != nil ? 1 : 0)
        if let m = v.mvs {
            var mp = IGSParams()
            mp.u(m.width); mp.u(m.height)
            mp.f(m.intrinsics.fx); mp.f(m.intrinsics.fy); mp.f(m.intrinsics.cx); mp.f(m.intrinsics.cy)
            e.setBuffer(m.buffer, offset: 0, index: 0)
            e.setParams(mp, index: 1)
            e.setParams(grid, index: 2)
            e.setBuffer(target, offset: 0, index: 3)
            e.setBuffer(targetMask, offset: 0, index: 4)
            dispatch(e, try dev.pipeline("igs_geo_mvs_samples"), sampleGrid, (16, 16))
        }
        e.setBuffer(maps.depth, offset: 0, index: 0)
        e.setBuffer(maps.normal, offset: 0, index: 1)
        e.setBuffer(maps.alpha, offset: 0, index: 2)
        e.setBuffer(target, offset: 0, index: 3)
        e.setBuffer(targetMask, offset: 0, index: 4)
        e.setParams(grid, index: 5)
        e.setParams(lp, index: 6)
        e.setBuffer(nmask, offset: 0, index: 7)
        e.setBuffer(mmask, offset: 0, index: 8)
        e.setBuffer(st, offset: 0, index: 9)
        dispatch(e, try dev.pipeline("igs_geo_loss_masks", constants: maps.constants), sampleGrid, (16, 16))
        e.setBuffer(maps.depth, offset: 0, index: 0)
        e.setBuffer(maps.normal, offset: 0, index: 1)
        e.setBuffer(nmask, offset: 0, index: 2)
        e.setParams(grid, index: 3)
        e.setParams(lp, index: 4)
        e.setBuffer(st, offset: 0, index: 5)
        e.setBuffer(gab, offset: 0, index: 6)
        e.setBuffer(maps.vNormal, offset: 0, index: 7)
        e.setBuffer(maps.vAlpha, offset: 0, index: 8)
        dispatch(e, try dev.pipeline("igs_geo_loss_centers", constants: maps.constants), sampleGrid, (16, 16))
        e.setBuffer(maps.depth, offset: 0, index: 0)
        e.setBuffer(gab, offset: 0, index: 1)
        e.setBuffer(mmask, offset: 0, index: 2)
        e.setBuffer(target, offset: 0, index: 3)
        e.setParams(grid, index: 4)
        e.setParams(lp, index: 5)
        e.setBuffer(st, offset: 0, index: 6)
        e.setBuffer(maps.vDepth, offset: 0, index: 7)
        dispatch(e, try dev.pipeline("igs_geo_loss_depth"), sampleGrid, (16, 16))
    }

    /// The pair's photos in grey.
    func encodeGrays(_ e: MTLComputeCommandEncoder, _ v: View, _ p: Pair) throws -> (own: MTLBuffer, neighbour: MTLBuffer) {
        let W = v.width, H = v.height
        let gray = buffer("mv_gray", bytes: W * H * 2), nbGray = buffer("mv_nb_gray", bytes: p.width * p.height * 2)
        for (photo, w, h, out) in [(p.photo, W, H, gray), (p.neighbourPhoto, p.width, p.height, nbGray)] {
            e.setBuffer(photo.0, offset: photo.1, index: 0)
            var size = SIMD2<UInt32>(UInt32(w), UInt32(h))
            e.setBytes(&size, length: 8, index: 1)
            e.setBuffer(out, offset: 0, index: 2)
            dispatch(e, try dev.pipeline("igs_mv_gray"), (w, h), (32, 8))
        }
        return (gray, nbGray)
    }

    /// The multi-view terms' cotangents on top (InstantGSMultiView), from the neighbour's surface depth in `nb_depth`.
    func encodeMultiView(_ e: MTLComputeCommandEncoder, _ v: View, _ p: Pair, _ maps: SampleMaps,
                         grays: (own: MTLBuffer, neighbour: MTLBuffer), stride: Int, weight: Float) throws {
        let sampleGrid = (v.width / stride, v.height / stride)
        let params = Self.pairParams(v, p, stride: stride, neighbourStride: sampleStride(p.width, p), weight: weight)
        let grads = buffer("mv_grads", bytes: sampleCapacity * 32)
        e.setParams(params, index: 0)
        for (i, b) in [maps.depth, maps.normal, buffer("nb_depth", bytes: 4), grays.own, grays.neighbour, grads].enumerated() {
            e.setBuffer(b, offset: 0, index: 1 + i)
        }
        e.setBuffer(p.stats.0, offset: p.stats.1, index: 7)
        dispatch(e, try dev.pipeline("igs_mv_pair", constants: maps.constants), sampleGrid, (8, 8))
        e.setBuffer(grads, offset: 0, index: 1)
        e.setBuffer(p.stats.0, offset: p.stats.1, index: 2)
        e.setBuffer(maps.vDepth, offset: 0, index: 3)
        e.setBuffer(maps.vNormal, offset: 0, index: 4)
        dispatch(e, try dev.pipeline("igs_mv_apply", constants: maps.constants), sampleGrid, (16, 16))
    }

    private static func words(_ b: MTLBuffer, _ count: Int) -> UnsafeBufferPointer<UInt32> {
        UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: UInt32.self), count: count)
    }
    private static func floats(_ b: MTLBuffer, _ count: Int) -> UnsafeBufferPointer<Float> {
        UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: Float.self), count: count)
    }
    /// ‖a − b‖ / ‖b‖.
    private static func relative(_ a: MTLBuffer, _ b: MTLBuffer, _ count: Int) -> Double {
        let x = floats(a, count), y = floats(b, count)
        var difference = 0.0, norm = 0.0
        for i in 0..<count {
            let d = Double(x[i]) - Double(y[i])
            difference += d * d
            norm += Double(y[i]) * Double(y[i])
        }
        return norm > 0 ? (difference / norm).squareRoot() : difference > 0 ? .infinity : 0
    }

    /// Profile level 3, after a checked view: the results of the kernels that ran against the MLX path's kernels' on
    /// the same inputs (`depth`, `slope`: the view's, the MLX path's; `frames`, `opacity`, `composite`: the view's
    /// backward sums, then two runs of the MLX path's).
    private func compareWithReference(width: Int, samples: Int, gaussians n: Int, depth: (MTLBuffer, MTLBuffer),
                                      slope: (MTLBuffer, MTLBuffer), contributors: MTLBuffer?, frames: [MTLBuffer],
                                      opacity: [MTLBuffer], composite: [[MTLBuffer]]) {
        let words = Self.words, floats = Self.floats, relative = Self.relative
        var c = referenceChecks[width] ?? ReferenceCheck()
        c.views += 1
        c.samples += samples
        let d0 = words(depth.0, samples), d1 = words(depth.1, samples)
        let s0 = words(slope.0, samples), s1 = words(slope.1, samples)
        let found = floats(depth.0, samples)
        let list = contributors.map { words($0, samples * 18) }
        for i in 0..<samples {
            if d0[i] != d1[i] { c.depthDiffers += 1 }
            if s0[i] != s1[i] { c.slopeDiffers += 1 }
            guard found[i] > 0 else { continue }
            c.valid += 1
            if let list {
                let state = list[i * 18 + 16]
                if state & 1 != 0 { c.longLists += 1 }
                if state & 2 != 0 { c.measured += 1 }
                for chunk in 0..<Swift.min(16, Int(state >> 8)) { c.listedEntries += list[i * 18 + chunk].nonzeroBitCount }
            }
        }
        c.frames = Swift.max(c.frames, relative(frames[0], frames[1], n * 12))
        c.opacity = Swift.max(c.opacity, relative(opacity[0], opacity[1], n))
        c.framesFloor = Swift.max(c.framesFloor, relative(frames[2], frames[1], n * 12))
        c.opacityFloor = Swift.max(c.opacityFloor, relative(opacity[2], opacity[1], n))
        // v_means2d, v_conics, v_colors, v_opacities.
        for (i, floatsEach) in [2, 3, 3, 1].enumerated() {
            c.composite = Swift.max(c.composite, relative(composite[0][i], composite[1][i], n * floatsEach))
            c.compositeFloor = Swift.max(c.compositeFloor, relative(composite[2][i], composite[1][i], n * floatsEach))
        }
        gpuLock.lock()
        referenceChecks[width] = c
        gpuLock.unlock()
    }

    /// The last view's tile lists (a check against the MLX path): (flatten ids, tile offsets, tiles across, down).
    private(set) var lastBinning: (flatten: [Int32], offsets: [Int32], tilesX: Int, tilesY: Int)?
    var keepBinning = false
    /// A named work buffer (a check against the MLX path) and the last view's sample grid (hs, ws, stride, offset, W).
    func debugBuffer(_ name: String) -> MTLBuffer? { named[name] }
    var lastGrid = (hs: 0, ws: 0, stride: 1, offset: 0, width: 0)

    /// The first view's losses of the last regularized step (waits for it).
    func lastLosses() -> GeometryRegularization.Losses? {
        guard let cb = lastCommand, let st = lastStats else { return nil }
        cb.waitUntilCompleted()
        let u = st.contents().assumingMemoryBound(to: UInt32.self)
        let f = st.contents().assumingMemoryBound(to: Float.self)
        let nCount = Float(u[0]), mCount = Float(u[1])
        var l = GeometryRegularization.Losses()
        l.normal = f[3] / Swift.max(nCount, 1)
        l.mvsDepth = f[4] / Swift.max(mCount, 1)
        l.depthCoverage = Float(u[2]) / Float(lastSamples)
        return l
    }
}
