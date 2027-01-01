// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Host side of the InstantGS forward rasterizer (rasterizer/rasterizer.cpp forwardImpl, binning.cu and
// pairs.cpp of InstantGS, Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won).

import Foundation
import Metal
#if os(macOS)
import IOKit
#endif

/// One view at one resolution, as upstream's Camera: the world-view transform in upstream's memory layout
/// (`transformPoint4x3` reads it column-major), the camera centre, the world-to-camera rotation (row-major)
/// and tan(fov/2). The principal point is the image centre, as upstream assumes.
public struct InstantGSCamera: Sendable {
    public var worldView: [Float]
    public var center: SIMD3<Float>
    public var viewRotation: [Float]
    public var tanFovX: Float
    public var tanFovY: Float
    public var width: Int
    public var height: Int

    public init(worldView: [Float], center: SIMD3<Float>, viewRotation: [Float], tanFovX: Float, tanFovY: Float,
                width: Int, height: Int) {
        self.worldView = worldView
        self.center = center
        self.viewRotation = viewRotation
        self.tanFovX = tanFovX
        self.tanFovY = tanFovY
        self.width = width
        self.height = height
    }

    /// The same view at another resolution.
    public func resized(width: Int, height: Int) -> InstantGSCamera {
        var c = self
        c.width = width
        c.height = height
        return c
    }
}

/// The Gaussian buffers the rasterizer reads.
public struct InstantGSSceneBuffers {
    public var xyz: MTLBuffer
    public var scales: MTLBuffer
    public var rotations: MTLBuffer
    public var opacities: MTLBuffer
    public var dc: MTLBuffer
    public var shRest: MTLBuffer
    public var count: Int
    public var degree: Int
}

/// GPU-dependent scheduling constants (upstream's TileSplitRoute from SM count and occupancy, P4).
public struct InstantGSSchedulingPolicy {
    /// Streaming multiprocessors in upstream; GPU cores here.
    public var multiprocessors: Int
    /// Resident warps of the bucket backward per multiprocessor (bucketActiveWarps).
    public var bucketWarpsPerMultiprocessor: Int

    public static func current(device: MTLDevice) -> InstantGSSchedulingPolicy {
        InstantGSSchedulingPolicy(multiprocessors: gpuCoreCount(device: device), bucketWarpsPerMultiprocessor: 32)
    }

    static func gpuCoreCount(device: MTLDevice) -> Int {
        #if os(macOS)
        let matching = IOServiceMatching("AGXAccelerator")
        var iterator: io_iterator_t = 0
        if IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iterator) == KERN_SUCCESS {
            defer { IOObjectRelease(iterator) }
            var service = IOIteratorNext(iterator)
            while service != 0 {
                defer { IOObjectRelease(service) }
                if let value = IORegistryEntryCreateCFProperty(service, "gpu-core-count" as CFString,
                                                               kCFAllocatorDefault, 0)?.takeRetainedValue() as? Int,
                   value > 0 {
                    return value
                }
                service = IOIteratorNext(iterator)
            }
        }
        return 10
        #else
        // iPhone 16 Pro (A18 Pro) has 6 GPU cores; older A-series 4–5.
        return 6
        #endif
    }

    /// largeSplatGridBlocks (upstream: the large-splat walk's resident grid from its occupancy; here 8 resident
    /// 128-thread threadgroups per GPU core, P4).
    public var largeSplatGridBlocks: Int { multiprocessors * 8 }

    /// bucketResidentBlocks (upstream: SMs × the bucket backward's occupancy per SM, one warp per block; here the
    /// bucket warps per GPU core above, P4): the backward's persistent grid.
    public var bucketResidentGroups: Int { multiprocessors * bucketWarpsPerMultiprocessor }

    /// The backward's threadgroups for up to `buckets` buckets.
    func bucketGroups(buckets: Int) -> Int { Swift.max(1, Swift.min(buckets, bucketResidentGroups)) }

    // pairs.cpp constants
    static let tileSplitPairsCoefficient = 16.0
    static let tileSplitMin: UInt32 = 128
    static let tileSplitDepthFactor = 2.0
    static let lightBucketWaves = 1.0
    static let heavyBucketWaves = 8.0
    static let depthCapMultiplier = 1.0 + 1.0 / tileSplitDepthFactor
}

/// Rasterizer::TileOrder of a training draw: per camera, the word offset of the order the render reads (`cache`)
/// and of the slot this draw's schedule writes (`target`), and whether the cached order is ready or stale.
public struct InstantGSTileOrderDraw {
    public var buffer: MTLBuffer
    public var cache: [Int]
    public var target: [Int]
    public var ready: [Bool]
    public var stale: [Bool]
}

/// The training cameras' heavy-first tile orders (upstream's tile caches and TileOrderState): two slots of
/// tiles-per-camera words per (camera, image size), in one buffer.
public final class InstantGSTileOrderCache {
    struct Entry {
        var offset: Int
        var tiles: Int
        var slot = 0
        var assigned = false
        var ready = false
    }
    static let none = 0, stale = 1, ready = 2
    var entries: [Entry] = []
    var buffer: MTLBuffer?

    /// The entry of a camera with `tiles` tiles (allocated by `allocate`).
    func add(tiles: Int) -> Int {
        let offset = entries.last.map { $0.offset + 2 * $0.tiles } ?? 0
        entries.append(Entry(offset: offset, tiles: tiles))
        return entries.count - 1
    }

    func allocate(device: MTLDevice) {
        let words = entries.last.map { $0.offset + 2 * $0.tiles } ?? 0
        buffer = device.makeBuffer(length: Swift.max(16, words * 4), options: .storageModePrivate)
    }

    /// TileOrderState::encodedOrder: slot | kind << 1.
    func encoded(_ i: Int) -> Int {
        let e = entries[i]
        return e.assigned ? ((e.ready ? Self.ready : Self.stale) << 1) | e.slot : Self.none
    }

    /// tileOrder(): the draw's table from the saved states (a replay draws non-ready caches as never assigned).
    func draw(_ indices: [Int], states: [Int], replay: Bool) -> InstantGSTileOrderDraw {
        var d = InstantGSTileOrderDraw(buffer: buffer!, cache: [], target: [], ready: [], stale: [])
        for (k, i) in indices.enumerated() {
            let saved = states[k]
            let state = replay && (saved >> 1) != Self.ready ? (saved & 1) : saved
            let kind = state >> 1, slot = state & 1
            let e = entries[i]
            let target = e.offset + (slot ^ 1) * e.tiles
            d.cache.append(kind == Self.none ? target : e.offset + slot * e.tiles)
            d.target.append(target)
            d.ready.append(kind == Self.ready)
            d.stale.append(kind == Self.stale)
        }
        return d
    }

    /// After a successful training draw: the scheduled caches become ready in their target slot.
    func commit(_ indices: [Int], states: [Int]) {
        for (k, i) in indices.enumerated() where !entries[i].ready {
            entries[i].ready = true
            entries[i].assigned = true
            entries[i].slot = (states[k] & 1) ^ 1
        }
    }

    /// Forgets every cached order: the next draws schedule their own, as the first ones did.
    func reset() {
        for i in entries.indices { entries[i] = Entry(offset: entries[i].offset, tiles: entries[i].tiles) }
    }

    /// invalidates_tile_order: every cached order goes stale (still drawn from until rescheduled).
    func invalidate() {
        for i in entries.indices { entries[i].ready = false }
    }
}

/// Reused per-draw state (upstream's GeometryState, BinningState, ImageState and SampleState).
final class InstantGSForwardState {
    let dev: InstantGSDevice
    init(dev: InstantGSDevice) { self.dev = dev }

    var sizes: [String: Int] = [:]
    var buffers: [String: MTLBuffer] = [:]
    /// Drops every buffer (the next draw allocates what it needs).
    func removeAll() {
        buffers.removeAll()
        sizes.removeAll()
    }

    /// The bytes of each named buffer (memory diagnostics).
    var allocatedBytes: [(name: String, bytes: Int)] { buffers.map { ($0.key, $0.value.length) } }

    /// A buffer that has to grow gets 25 % headroom (fewer reallocations); false (the app path's lean memory plan):
    /// exactly what is asked for.
    var growthHeadroom = true
    /// Waits for the commands in flight before a large buffer is replaced (the app path's lean memory plan), so the old
    /// one is freed before the new one is made: a step's pair buffers add up to hundreds of MB. nil: no wait.
    var beforeReplacing: (() -> Void)?

    func buffer(_ name: String, bytes: Int) -> MTLBuffer {
        let need = Swift.max(16, bytes)
        if let b = buffers[name], sizes[name]! >= need { return b }
        if let beforeReplacing, sizes[name] ?? 0 >= 1 << 20 {
            buffers[name] = nil
            beforeReplacing()
        }
        let size = growthHeadroom ? need + need / 4 : need
        let b = dev.device.makeBuffer(length: size, options: .storageModeShared)!
        buffers[name] = b
        sizes[name] = size
        return b
    }

    // results of the last draw
    var B = 0, P = 0, W = 0, H = 0
    /// The exact pair count (exact-count draws) or the sort capacity (capacity draws).
    var pairCount = 0
    /// The pair buffers' capacity of the draw (upstream's sort_capacity).
    var sortCapacity = 0
    /// The draw's readback slot index (capacity draws), else -1.
    var pairSlot: Int64 = -1
    var totalTiles = 0
    var bucketCapacity = 0
    var splitCap = 0
}

public final class InstantGSRasterizer {
    let dev: InstantGSDevice
    let policy: InstantGSSchedulingPolicy
    let state: InstantGSForwardState
    /// Pair capacities and the overflow replay state (upstream's g_pair_replay, per scene).
    let replay: InstantGSPairReplay

    var testOverflowPeriod = Int(ProcessInfo.processInfo.environment["IGS_TEST_OVERFLOW"] ?? "") ?? 0
    var testShrunk = Set<Int64>()

    /// tile_schedule::kBins
    static let tileScheduleBins = 1024

    /// FORWARD::kLargeSplatTiles, kLargeSplatThreads
    static let largeSplatTiles: UInt32 = 64
    /// kWorkOrderWindow: the last 1024 × 8 buckets of a draw are claimed in the work order.
    static let workOrderWindow = 8192
    static let largeSplatThreads: UInt32 = 128

    public init(device: InstantGSDevice = .shared) {
        dev = device
        policy = InstantGSSchedulingPolicy.current(device: device.device)
        state = InstantGSForwardState(dev: device)
        replay = InstantGSPairReplay(device: device)
    }

    /// A second rasterizer for draws between the training steps (InstantGSPreview): `other`'s work buffers, which hold
    /// nothing from one draw to the next, with pair capacities, an overflow flag and readback slots of its own.
    init(sharingStateOf other: InstantGSRasterizer) {
        dev = other.dev
        policy = other.policy
        state = other.state
        replay = InstantGSPairReplay(device: other.dev)
    }

    static func higherMsb(_ n: UInt32) -> Int { n == 0 ? 0 : 32 - n.leadingZeroBitCount }

    // MARK: scans and sort

    /// Inclusive (or exclusive) scan of `n` uints from `input` into `output`.
    func encodeScan(_ cb: MTLCommandBuffer, input: MTLBuffer, inputOffset: Int = 0, output: MTLBuffer, n: Int,
                    exclusive: Bool = false, label: String = "scan") throws {
        guard n > 0 else { return }
        let blocks = (n + 1023) / 1024
        let totals = state.buffer("scan_totals_\(ObjectIdentifier(output).hashValue)", bytes: blocks * 4)
        var p = IGSParams()
        p.u(n)
        p.u(exclusive ? 1 : 0)
        let enc = cb.igsEncoder(label)
        enc.setBuffer(input, offset: inputOffset, index: 0)
        enc.setParams(p, index: 1)
        enc.setBuffer(output, offset: 0, index: 2)
        enc.setBuffer(totals, offset: 0, index: 3)
        enc.dispatch(try dev.pipeline("igs_scan_blocks"), groups: blocks, threads: 256)
        if blocks > 1 {
            enc.setBuffer(totals, offset: 0, index: 0)
            enc.setU32(UInt32(blocks), index: 1)
            enc.dispatch(try dev.pipeline("igs_scan_totals"), groups: 1, threads: 256)
            enc.setBuffer(output, offset: 0, index: 0)
            enc.setBuffer(totals, offset: 0, index: 1)
            enc.setParams(p, index: 2)
            enc.dispatch(try dev.pipeline("igs_scan_add"), groups: blocks, threads: 256)
        }
        enc.endEncoding()
    }

    /// Stable LSD radix sort of `count` ulong keys over bits [beginBit, endBit); the result ends in `keys` or
    /// `spare` (returned). `countBuffer` holds the live count on the GPU, `cap` bounds it.
    func encodeRadixSort(_ cb: MTLCommandBuffer, keys: MTLBuffer, spare: MTLBuffer, cap: Int, countBuffer: MTLBuffer,
                         beginBit: Int, endBit: Int) throws -> MTLBuffer {
        let blocks = Swift.max(1, (cap + 4095) / 4096)
        let hist = state.buffer("radix_hist", bytes: blocks * 256 * 4)
        let offsets = state.buffer("radix_offsets", bytes: blocks * 256 * 4)
        var src = keys, dst = spare
        var shift = beginBit
        while shift < endBit {
            let bits = Swift.min(8, endBit - shift)
            var p = IGSParams()
            p.u(cap); p.u(shift); p.u(bits); p.u(blocks)
            let enc = cb.igsEncoder("sort.histogram")
            enc.setBuffer(src, offset: 0, index: 0)
            enc.setBuffer(countBuffer, offset: 0, index: 1)
            enc.setParams(p, index: 2)
            enc.setBuffer(hist, offset: 0, index: 3)
            enc.dispatch(try dev.pipeline("igs_radix_histogram"), groups: blocks, threads: 256)
            enc.endEncoding()
            try encodeScan(cb, input: hist, output: offsets, n: blocks * 256, exclusive: true, label: "sort.scan")
            let enc2 = cb.igsEncoder("sort.scatter")
            enc2.setBuffer(src, offset: 0, index: 0)
            enc2.setBuffer(countBuffer, offset: 0, index: 1)
            enc2.setParams(p, index: 2)
            enc2.setBuffer(offsets, offset: 0, index: 3)
            enc2.setBuffer(dst, offset: 0, index: 4)
            enc2.dispatch(try dev.pipeline("igs_radix_scatter"), groups: blocks, threads: 256)
            enc2.endEncoding()
            swap(&src, &dst)
            shift += bits
        }
        return src
    }

    /// IGS_SYNC=1: commit and wait after each stage (to locate GPU faults).
    static let syncStages = ProcessInfo.processInfo.environment["IGS_SYNC"] == "1"

    func syncStage(_ cb: inout MTLCommandBuffer, _ stage: String) throws {
        guard Self.syncStages else { return }
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw NSError(domain: "InstantGS", code: 1, userInfo: [NSLocalizedDescriptionKey: "\(stage): \(error)"]) }
        cb = dev.makeCommandBuffer()!
    }

    // MARK: forward

    public struct DrawSettings {
        public var compactBoxMult: Float = 1.0
        public var depthScale: Float
        public var background: SIMD3<Float> = .zero
        public var storeCov2D = false
        public var training = true
        public var renderFP16 = false
        /// The app variant's near plane (InstantGSVariant.nearPlane); nil: upstream's 0.2.
        public var nearPlane: Float? = nil
        /// Stops after the tiles' sorted splat lists (HazeWeights); only with `keepOpen`.
        public var listsOnly = false
    }

    /// The float function constants of the kernels with the near-plane test (none for upstream's 0.2).
    static func nearPlaneConstants(_ nearPlane: Float?) -> [Int: Float] { nearPlane.map { [5: $0] } ?? [:] }

    /// Upstream forwardImpl for a draw of `cameras` (all the same size). Training draws produce the px2 colour
    /// buffer, contributor words and bucket checkpoints for the backward pass.
    ///
    /// With `keepOpen` the last stage's command buffer is returned uncommitted, so a training step encodes its
    /// loss, backward and optimizer step behind the forward in one command buffer (upstream's per-iteration graph).
    ///
    /// `trainingCall` is the training call's sequence number (upstream's training_sequence): its draw checks the
    /// overflow of calls two back and, on the capacity path, sets the overflow flag when its pairs exceed the
    /// capacity. Throws `InstantGSPairOverflow` for the caller to replay.
    @discardableResult
    func forward(scene: InstantGSSceneBuffers, cameras: [InstantGSCamera], settings: DrawSettings,
                 keepOpen: Bool = false, trainingCall: Int64 = -1,
                 tileOrder: InstantGSTileOrderDraw? = nil) throws -> MTLCommandBuffer? {
        let B = cameras.count
        precondition(B >= 1 && B <= 8)
        let W = cameras[0].width, H = cameras[0].height
        let P = scene.count
        let Pflat = B * P
        let gridX = (W + 15) / 16, gridY = (H + 7) / 8
        let tilesPerImage = gridX * gridY
        let totalTiles = B * tilesPerImage
        let packedBegin = Self.higherMsb(UInt32(totalTiles))
        let packedEnd = 32 + packedBegin
        let sortBegin = packedBegin + 8
        let s = state
        s.B = B; s.P = P; s.W = W; s.H = H; s.totalTiles = totalTiles

        // camera tables
        var views: [Float] = []
        var centers: [Float] = []
        for c in cameras {
            views += c.worldView
            centers += [c.center.x, c.center.y, c.center.z]
        }
        let viewBuffer = dev.buffer(views)
        let centerBuffer = dev.buffer(centers)

        let geo = s.buffer("means2D_conic_opacity", bytes: Pflat * 16)
        let rgb = s.buffer("rgb_opacity", bytes: Pflat * 8)
        let tileLists = try usesTileLists(packedBegin: packedBegin)
        let tiles = s.buffer("tiles_touched", bytes: tileLists ? 16 : Pflat * 4)
        let offsets = s.buffer("point_offsets", bytes: tileLists ? 16 : Pflat * 4)
        let cov = s.buffer("cov2D_depth", bytes: settings.storeCov2D ? Pflat * 5 * 4 : 16)
        let words = (P + 31) / 32
        let vis = s.buffer("visibility", bytes: B * words * 4)
        let clamped = s.buffer("clamped", bytes: 3 * B * words * 4)

        var pp = IGSParams()
        pp.u(B); pp.u(P); pp.u(scene.degree)
        pp.f(settings.compactBoxMult)
        pp.f(0.5 * Float(W - 1)); pp.f(0.5 * Float(H - 1))
        pp.f(Float(W - 1)); pp.f(Float(H - 1))
        pp.u(gridX); pp.u(gridY)
        pp.u(settings.storeCov2D ? 1 : 0)
        pp.u(settings.training ? 1 : 0)
        // offGridBounds
        let gx = Float(16 * gridX), gy = Float(8 * gridY)
        pp.f(gx); pp.f(gy); pp.f(gx + 16); pp.f(gy + 16)
        pp.f(settings.compactBoxMult * 11.1)
        pp.f(settings.compactBoxMult * (11.1 * 1.001 * (1.0 + 1.0 / 2048.0)))
        for v in 0..<8 {
            if v < B {
                let c = cameras[v]
                pp.f(1.3 * c.tanFovX); pp.f(1.3 * c.tanFovY)
                pp.f(Float(W) / (2.0 * c.tanFovX)); pp.f(Float(H) / (2.0 * c.tanFovY))
                pp.f(1.0 / c.tanFovX); pp.f(1.0 / c.tanFovY)
            } else {
                for _ in 0..<6 { pp.f(0) }
            }
        }
        for v in 0..<8 { pp.u(v < B ? v : 0) }

        // planCapacity: 0 = exact-count draw (seeding a draw size), else the capacity path sized on the host from
        // the largest pairs-per-Gaussian ratio seen, with the count published for the overflow check.
        let pairs = replay.tracker(views: B)
        if settings.training && trainingCall >= 0 { try replay.throwIfOverflowed(upto: trainingCall - 2) }
        var cap = pairs.planCapacity(P: Pflat, tiles: totalTiles)
        try dev.commandErrors.check()
        // IGS_TEST_OVERFLOW=n (replay test): every n-th training call's first draw gets half its capacity.
        if cap > 0, testOverflowPeriod > 0, settings.training, trainingCall >= 0,
           trainingCall % Int64(testOverflowPeriod) == 0, !testShrunk.contains(trainingCall) {
            testShrunk.insert(trainingCall)
            cap = Swift.max(cap / 2, 1)
        }
        let emitCounter = s.buffer("emit_counter", bytes: 16)
        pp.u(cap)
        let countedLargeCap = cap / (Self.largeSplatTiles + 1) + 1          // largeSplatCapacity
        pp.u(cap > 0 ? countedLargeCap : 0)
        pp.f(settings.depthScale)
        pp.i(Int32(packedBegin)); pp.i(Int32(packedEnd))

        let ranges = s.buffer("ranges", bytes: totalTiles * 8)
        let lists = tileLists ? TileListDraw(
            points: P, splats: Pflat, totalTiles: totalTiles, gridX: gridX, gridY: gridY,
            compactBoxMult: settings.compactBoxMult, lastPixel: SIMD2(Float(W - 1), Float(H - 1)), geometry: geo,
            counter: emitCounter, splatList: s.buffer("splat_list", bytes: Pflat * 8),
            tileCounts: s.buffer("tile_counts", bytes: totalTiles * 4), ranges: ranges,
            arguments: s.buffer("tile_list_args", bytes: 4 * 12)) : nil

        var cb = dev.makeCommandBuffer()!
        let keyCap: Int
        let keys: MTLBuffer, spare: MTLBuffer, countBuffer: MTLBuffer
        var exactPairs = -1
        func encodePreprocess(_ cb: MTLCommandBuffer, emit: Bool, keys: MTLBuffer?, large: MTLBuffer?) throws {
            let enc = cb.igsEncoder("preprocess")
            enc.setBuffer(scene.xyz, offset: 0, index: 0)
            enc.setBuffer(scene.scales, offset: 0, index: 1)
            enc.setBuffer(scene.rotations, offset: 0, index: 2)
            enc.setBuffer(scene.opacities, offset: 0, index: 3)
            enc.setBuffer(scene.dc, offset: 0, index: 4)
            enc.setBuffer(scene.shRest, offset: 0, index: 5)
            enc.setBuffer(viewBuffer, offset: 0, index: 6)
            enc.setBuffer(centerBuffer, offset: 0, index: 7)
            enc.setParams(pp, index: 8)
            enc.setBuffer(geo, offset: 0, index: 9)
            enc.setBuffer(rgb, offset: 0, index: 10)
            enc.setBuffer(tiles, offset: 0, index: 11)
            enc.setBuffer(cov, offset: 0, index: 12)
            enc.setBuffer(vis, offset: 0, index: 13)
            enc.setBuffer(clamped, offset: 0, index: 14)
            if emit {
                enc.setBuffer(keys, offset: 0, index: 15)
                enc.setBuffer(emitCounter, offset: 0, index: 16)
                enc.setBuffer(large, offset: 0, index: 17)
            }
            if let lists {
                enc.setBuffer(emitCounter, offset: 0, index: 18)
                enc.setBuffer(lists.tileCounts, offset: 0, index: 19)
                enc.setBuffer(lists.splatList, offset: 0, index: 20)
            }
            enc.dispatch(try dev.pipeline("igs_preprocess", constants: tileLists ? [4: false, 9: true] : [4: emit],
                                          floats: Self.nearPlaneConstants(settings.nearPlane)),
                         groups: B * ((P + 63) / 64), threads: 64)
            enc.endEncoding()
        }
        if let lists {
            let blit = cb.makeBlitCommandEncoder()!
            if pairs.zeroedCounter !== emitCounter { blit.fill(buffer: emitCounter, range: 0..<12, value: 0) }
            blit.fill(buffer: lists.tileCounts, range: 0..<(totalTiles * 4), value: 0)
            blit.endEncoding()
            replay.forgetZeroedCounters()
            try encodePreprocess(cb, emit: false, keys: nil, large: nil)
            try encodeLargeSplatCounts(cb, lists)
        }
        if cap > 0, tileLists {
            keyCap = Int(cap)
            keys = s.buffer("keys_unsorted", bytes: keyCap * 8)
            spare = s.buffer("keys_sorted", bytes: keyCap * 8)
            countBuffer = emitCounter
        } else if cap > 0 {
            // prepareBinningState: the emit counter is cleared unless the last publish zeroed it.
            keyCap = Int(cap)
            keys = s.buffer("keys_unsorted", bytes: keyCap * 8)
            spare = s.buffer("keys_sorted", bytes: keyCap * 8)
            let large = s.buffer("large_splat_list", bytes: (Int(countedLargeCap) + (Pflat + 1) / 2) * 16)
            if pairs.zeroedCounter !== emitCounter {
                let blit = cb.makeBlitCommandEncoder()!
                blit.fill(buffer: emitCounter, range: 0..<12, value: 0)
                blit.endEncoding()
            }
            replay.forgetZeroedCounters()
            try encodePreprocess(cb, emit: true, keys: keys, large: large)
            var wp = IGSParams()
            wp.u(cap); wp.u(countedLargeCap); wp.u(Pflat)
            wp.f(settings.compactBoxMult)
            wp.u(gridX); wp.u(gridY)
            wp.f(Float(W - 1)); wp.f(Float(H - 1))
            wp.u(P)
            wp.i(Int32(packedBegin)); wp.i(Int32(packedEnd))
            let walk = cb.igsEncoder("large splat walk")
            walk.setBuffer(large, offset: 0, index: 0)
            walk.setBuffer(emitCounter, offset: 0, index: 1)
            walk.setBuffer(geo, offset: 0, index: 2)
            walk.setParams(wp, index: 3)
            walk.setBuffer(keys, offset: 0, index: 4)
            walk.dispatch(try dev.pipeline("igs_walk_large_splats"),
                          groups: Swift.max(1, Swift.min(policy.largeSplatGridBlocks, Int(countedLargeCap) + Pflat)),
                          threads: Int(Self.largeSplatThreads))
            walk.endEncoding()
            countBuffer = emitCounter
        } else {
            if !tileLists {
                try encodePreprocess(cb, emit: false, keys: nil, large: nil)
                try encodeScan(cb, input: tiles, output: offsets, n: Pflat, label: "pair scan")
            }
            // exactPairCount: the count is read back (the draw size is still being seeded).
            dev.commandErrors.watch(cb, keepOpen ? "pair count" : settings.training ? "preview" : "render")
            cb.commit()
            if let profiler = InstantGSProfiler.shared {
                profiler.timeWait("pair count readback") { cb.waitUntilCompleted() }
            } else {
                cb.waitUntilCompleted()
            }
            try dev.commandErrors.check(cb)
            if settings.training && trainingCall >= 0 { try replay.throwIfOverflowed(upto: trainingCall - 1) }
            let n = lists.map { $0.tileCounts.array(UInt32.self, count: totalTiles).reduce(0, &+) }
                ?? (Pflat > 0 ? offsets.pointer(UInt32.self)[Pflat - 1] : 0)
            if n > InstantGSPairCountTracker.maxItems { throw InstantGSPairError.exactCountTooLarge(n) }
            if n > 0 { pairs.learnExactCount(n, P: Pflat, tiles: totalTiles) }
            replay.forgetZeroedCounters()
            exactPairs = Int(n)
            keyCap = Swift.max(Int(n), 1)
            keys = s.buffer("keys_unsorted", bytes: keyCap * 8)
            spare = s.buffer("keys_sorted", bytes: keyCap * 8)
            countBuffer = s.buffer("pair_count", bytes: 4)
            countBuffer.pointer(UInt32.self)[0] = n
            cb = dev.makeCommandBuffer()!
        }
        s.pairCount = exactPairs >= 0 ? exactPairs : keyCap
        s.sortCapacity = keyCap
        let pointList = s.buffer("point_list", bytes: keyCap * 4)

        // tile split rule (pairs.cpp derivePolicy / rasterizer.cpp imageTileSplitRule, P4)
        let sms = Double(policy.multiprocessors)
        let bucketWaveWarps = Double(policy.bucketWarpsPerMultiprocessor) * sms
        let ppp = UInt32(Swift.max(1.0, (InstantGSSchedulingPolicy.tileSplitPairsCoefficient * sms).rounded()))
        func bound(_ x: Double) -> UInt32 { x <= 0 ? 0 : UInt32(Swift.min(x.rounded(.up), Double(UInt32.max))) }
        let light = bound(32.0 * (InstantGSSchedulingPolicy.lightBucketWaves * bucketWaveWarps - Double(totalTiles)))
        let heavy = bound(32.0 * (InstantGSSchedulingPolicy.heavyBucketWaves * bucketWaveWarps - Double(totalTiles)))
        let byList = InstantGSSchedulingPolicy.depthCapMultiplier * Double(keyCap) / Double(InstantGSSchedulingPolicy.tileSplitMin)
        let byRule = InstantGSSchedulingPolicy.depthCapMultiplier * Double(ppp)
            * (1.0 + 1.0 / Double(InstantGSSchedulingPolicy.tileSplitMin)) + 1.0
        let splitCap = Int(Swift.min(byList, byRule)) + 1
        s.splitCap = splitCap
        func buckets(_ len: Int, _ shift: Int) -> Int { (len + (1 << shift) - 1) >> shift }
        // A draw that stops at the lists fills no bucket: it leaves the work buffers of the buckets as they are.
        let bucketCap = settings.listsOnly ? 1 : Swift.max(buckets(Swift.min(keyCap, Int(light)), 4), buckets(Swift.min(keyCap, Int(heavy)), 5),
                                  buckets(keyCap, 6)) + totalTiles + 256
        s.bucketCapacity = bucketCap

        let bucketCounts = s.buffer("bucket_counts", bytes: totalTiles * 4)
        let bucketOffsets = s.buffer("bucket_offsets", bytes: totalTiles * 4)
        let tileSplitFirst = s.buffer("tile_split_first", bytes: totalTiles * 4)
        let tileSplitList = s.buffer("tile_split_list", bytes: splitCap * 4)
        let tileSplitCount = s.buffer("tile_split_count", bytes: 4)
        let imagePlan = s.buffer("image_plan", bytes: 8)
        // BucketStatusTail's backward_work_counter and order_base, and SampleState's work_order.
        let bucketQueue = s.buffer("bucket_queue", bytes: 8)
        let workOrder = s.buffer("work_order", bytes: Swift.max(1, Swift.min(bucketCap, Self.workOrderWindow)) * 4)
        let maxContrib = s.buffer("max_contrib", bytes: totalTiles * 4)
        let colorPlane = W * 2 * ((H + 1) / 2)
        let nContrib = s.buffer("n_contrib", bytes: B * colorPlane * 4)
        let bucketToTile = s.buffer("bucket_to_tile", bytes: bucketCap * 4)
        let sampled = s.buffer("sampled_T_ar", bytes: bucketCap * 128 * 8)
        let color = s.buffer("color_px2", bytes: B * 3 * colorPlane * 2)

        // recordForwardClear: tile ranges and the split count (upstream's bucket status region).
        let clear = cb.makeBlitCommandEncoder()!
        if !tileLists || exactPairs == 0 { clear.fill(buffer: ranges, range: 0..<(totalTiles * 8), value: 0) }
        clear.fill(buffer: tileSplitCount, range: 0..<4, value: 0)
        clear.fill(buffer: bucketQueue, range: 0..<8, value: 0)
        clear.endEncoding()

        var sorted = keys
        if let lists, exactPairs != 0 {
            try encodeTileLists(cb, lists, capacity: keyCap, pairs: keys, spare: spare, pointList: pointList)
            try syncStage(&cb, "tile lists")
        } else if cap > 0 || exactPairs > 0 {
            if cap == 0 {
                var dp = IGSParams()
                dp.u(B); dp.u(P); dp.u(Pflat)
                dp.f(settings.compactBoxMult)
                dp.u(gridX); dp.u(gridY)
                dp.f(Float(W - 1)); dp.f(Float(H - 1))
                dp.i(Int32(packedBegin)); dp.i(Int32(packedEnd))
                dp.f(settings.depthScale)
                for v in 0..<8 { dp.u(v < B ? v : 0) }
                let e = cb.igsEncoder("duplicate")
                e.setBuffer(scene.xyz, offset: 0, index: 0)
                e.setBuffer(viewBuffer, offset: 0, index: 1)
                e.setBuffer(geo, offset: 0, index: 2)
                e.setBuffer(offsets, offset: 0, index: 3)
                e.setParams(dp, index: 4)
                e.setBuffer(keys, offset: 0, index: 5)
                e.dispatch(try dev.pipeline("igs_duplicate_keys"), groups: (Pflat + 255) / 256, threads: 256)
                e.endEncoding()
                try syncStage(&cb, "duplicate")
            }
            sorted = try encodeRadixSort(cb, keys: keys, spare: spare, cap: keyCap, countBuffer: countBuffer,
                                         beginBit: sortBegin, endBit: packedEnd)
            try syncStage(&cb, "sort")
            var tp = IGSParams()
            tp.u(keyCap); tp.u(totalTiles); tp.i(Int32(packedBegin))
            tp.u((UInt32(1) << UInt32(packedBegin)) - 1)
            tp.u(UInt32.max >> UInt32(32 - 8 - packedBegin))
            let e2 = cb.igsEncoder("tile ranges")
            e2.setBuffer(countBuffer, offset: 0, index: 0)
            e2.setParams(tp, index: 1)
            e2.setBuffer(sorted, offset: 0, index: 2)
            e2.setBuffer(pointList, offset: 0, index: 3)
            e2.setBuffer(ranges, offset: 0, index: 4)
            e2.dispatch(try dev.pipeline("igs_tile_ranges"), groups: (keyCap + 255) / 256, threads: 256)
            e2.endEncoding()
            try syncStage(&cb, "ranges")
        }
        // recordPairReadback (capacity draws): count into a slot, overflow flag for training calls, counters zeroed.
        s.pairSlot = -1
        func publishPairCount() throws {
            guard cap > 0 else { return }
            let claim = pairs.claimReadback(counter: emitCounter, cap: cap, P: Pflat, commandBuffer: cb)
            s.pairSlot = claim.index
            let training = settings.training && trainingCall >= 0
            if training { replay.trainingSlots.append((pairs, claim.index, trainingCall)) }
            var rb = IGSParams()
            rb.u(claim.slot); rb.u(cap); rb.u(training && replay.replayTraining ? 1 : 0); rb.u(claim.readyAt)
            let e = cb.igsEncoder("pair readback")
            e.setBuffer(emitCounter, offset: 0, index: 0)
            e.setBuffer(pairs.words, offset: 0, index: 1)
            e.setBuffer(replay.overflowFlag, offset: 0, index: 2)
            e.setParams(rb, index: 3)
            e.dispatch(try dev.pipeline("igs_publish_pair_count"), groups: 1, threads: 32)
            e.endEncoding()
        }
        if settings.listsOnly {
            try publishPairCount()
            return cb
        }
        var rp = IGSParams()
        rp.u(keyCap); rp.u(totalTiles); rp.u(InstantGSSchedulingPolicy.tileSplitMin); rp.u(ppp)
        rp.f(Float(InstantGSSchedulingPolicy.tileSplitDepthFactor)); rp.u(light); rp.u(heavy); rp.u(splitCap)
        let e3 = cb.igsEncoder("bucket count")
        e3.setBuffer(countBuffer, offset: 0, index: 0)
        e3.setParams(rp, index: 1)
        e3.setBuffer(ranges, offset: 0, index: 2)
        e3.setBuffer(bucketCounts, offset: 0, index: 3)
        e3.setBuffer(tileSplitFirst, offset: 0, index: 4)
        e3.setBuffer(tileSplitList, offset: 0, index: 5)
        e3.setBuffer(tileSplitCount, offset: 0, index: 6)
        e3.setBuffer(imagePlan, offset: 0, index: 7)
        e3.dispatch(try dev.pipeline("igs_count_tile_buckets"), groups: (totalTiles + 255) / 256, threads: 256)
        e3.endEncoding()
        try encodeScan(cb, input: bucketCounts, output: bucketOffsets, n: totalTiles, label: "bucket scan")
        try syncStage(&cb, "buckets")
        try publishPairCount()

        var renderParams = IGSParams()
        renderParams.u(W); renderParams.u(H); renderParams.u(gridX); renderParams.u(tilesPerImage)
        renderParams.u(totalTiles)
        renderParams.f(settings.background.x); renderParams.f(settings.background.y); renderParams.f(settings.background.z)
        renderParams.u(splitCap)
        // recordTileOrder: training draws read each camera's cached heavy-first order (scheduling the cameras whose
        // order is not ready into their target slot from this draw's ranges); render draws schedule every time.
        var orderBuffer = s.buffer("render_tile_order", bytes: tilesPerImage * 4)
        var orderOffsets = [Int](repeating: 0, count: 8)
        var useOrder = false
        var scheduleSlots: [(rangeOffset: Int, out: Int)] = []
        if settings.training, let order = tileOrder {
            orderBuffer = order.buffer
            useOrder = true
            for cam in 0..<B {
                orderOffsets[cam] = order.cache[cam]
                if order.ready[cam] { continue }
                scheduleSlots.append((cam * tilesPerImage, order.target[cam]))
            }
            if B == 1 && !order.ready[0] && !order.stale[0] { useOrder = false }
        } else if !settings.training && (cap > 0 || exactPairs > 0) {
            useOrder = true
            scheduleSlots.append((0, 0))
        }
        if !scheduleSlots.isEmpty {
            let binWords = Self.tileScheduleBins * scheduleSlots.count
            let bins = s.buffer("tile_schedule_bins", bytes: 8 * Self.tileScheduleBins * 4)
            let used = s.buffer("tile_schedule_used", bytes: 8 * Self.tileScheduleBins * 4)
            let blit = cb.makeBlitCommandEncoder()!
            blit.fill(buffer: bins, range: 0..<(binWords * 4), value: 0)
            blit.fill(buffer: used, range: 0..<(binWords * 4), value: 0)
            blit.endEncoding()
            var tsp = IGSParams()
            tsp.u(tilesPerImage)
            for k in 0..<8 { tsp.u(k < scheduleSlots.count ? scheduleSlots[k].rangeOffset : 0) }
            for k in 0..<8 { tsp.u(k < scheduleSlots.count ? scheduleSlots[k].out : 0) }
            let grid = MTLSize(width: (tilesPerImage + 127) / 128, height: scheduleSlots.count, depth: 1)
            let group = MTLSize(width: 128, height: 1, depth: 1)
            let eh = cb.igsEncoder("tile schedule")
            eh.setBuffer(ranges, offset: 0, index: 0)
            eh.setParams(tsp, index: 1)
            eh.setBuffer(bins, offset: 0, index: 2)
            eh.setComputePipelineState(try dev.pipeline("igs_tile_schedule_histogram"))
            eh.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
            eh.setBuffer(used, offset: 0, index: 3)
            eh.setBuffer(orderBuffer, offset: 0, index: 4)
            eh.setComputePipelineState(try dev.pipeline("igs_tile_schedule_scatter"))
            eh.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
            eh.endEncoding()
        }
        // recordBucketWorkOrder (training draws): the backward's queue order for the tail of the bucket list.
        if settings.training {
            var wp = IGSParams()
            wp.i(Int32(totalTiles)); wp.u(bucketCap)
            let ew = cb.igsEncoder("work order")
            ew.setBuffer(ranges, offset: 0, index: 0)
            ew.setBuffer(bucketOffsets, offset: 0, index: 1)
            ew.setBuffer(imagePlan, offset: 0, index: 2)
            ew.setParams(wp, index: 3)
            ew.setBuffer(workOrder, offset: 0, index: 4)
            ew.setBuffer(bucketQueue, offset: 4, index: 5)
            ew.dispatch(try dev.pipeline("igs_bucket_work_order"), groups: 1, threads: Self.workOrderWindow / 8)
            ew.endEncoding()
        }
        renderParams.u(useOrder ? 1 : 0)
        renderParams.u(B)
        for k in 0..<8 { renderParams.u(orderOffsets[k]) }
        let constants: [Int: Bool] = [0: settings.training, 1: settings.renderFP16]
        let outByte = s.buffer("color_bytes", bytes: settings.training ? 16 : B * 3 * W * H)
        let e4 = cb.igsEncoder("render")
        e4.setBuffer(ranges, offset: 0, index: 0)
        e4.setBuffer(pointList, offset: 0, index: 1)
        e4.setBuffer(bucketOffsets, offset: 0, index: 2)
        e4.setBuffer(bucketToTile, offset: 0, index: 3)
        e4.setBuffer(sampled, offset: 0, index: 4)
        e4.setBuffer(geo, offset: 0, index: 5)
        e4.setBuffer(rgb, offset: 0, index: 6)
        e4.setBuffer(nContrib, offset: 0, index: 7)
        e4.setBuffer(maxContrib, offset: 0, index: 8)
        e4.setBuffer(color, offset: 0, index: 9)
        e4.setBuffer(outByte, offset: 0, index: 10)
        e4.setBuffer(tileSplitFirst, offset: 0, index: 11)
        e4.setParams(renderParams, index: 12)
        e4.setBuffer(replay.capacityFault, offset: 0, index: 13)
        e4.setBuffer(orderBuffer, offset: 0, index: 14)
        e4.dispatch(try dev.pipeline("igs_render_tiles", constants: constants), groups: totalTiles, threads: 128)
        e4.endEncoding()
        try syncStage(&cb, "render")

        // split parts (P2): local exit T, scaled part renders, composite
        let localT = s.buffer("tile_split_local_T", bytes: splitCap * 128 * 2)
        let exitWords = s.buffer("tile_split_exit", bytes: splitCap * 128 * 8)
        let lastWords = s.buffer("tile_split_last", bytes: splitCap * 128 * 4)
        let slotEnd = s.buffer("tile_split_slot_end", bytes: splitCap * 128 * 4)
        let ownColor = s.buffer("tile_split_own_color", bytes: splitCap * 128 * 12)
        let e5 = cb.igsEncoder("split local T")
        e5.setBuffer(ranges, offset: 0, index: 0)
        e5.setBuffer(pointList, offset: 0, index: 1)
        e5.setBuffer(geo, offset: 0, index: 2)
        e5.setBuffer(rgb, offset: 0, index: 3)
        e5.setBuffer(tileSplitFirst, offset: 0, index: 4)
        e5.setBuffer(tileSplitList, offset: 0, index: 5)
        e5.setBuffer(tileSplitCount, offset: 0, index: 6)
        e5.setBuffer(imagePlan, offset: 0, index: 7)
        e5.setBuffer(localT, offset: 0, index: 8)
        e5.setParams(renderParams, index: 9)
        e5.dispatch(try dev.pipeline("igs_render_split_local_T", constants: constants), groups: splitCap, threads: 128)
        e5.endEncoding()
        let e6 = cb.igsEncoder("split parts")
        e6.setBuffer(ranges, offset: 0, index: 0)
        e6.setBuffer(pointList, offset: 0, index: 1)
        e6.setBuffer(bucketOffsets, offset: 0, index: 2)
        e6.setBuffer(sampled, offset: 0, index: 3)
        e6.setBuffer(geo, offset: 0, index: 4)
        e6.setBuffer(rgb, offset: 0, index: 5)
        e6.setBuffer(tileSplitFirst, offset: 0, index: 6)
        e6.setBuffer(tileSplitList, offset: 0, index: 7)
        e6.setBuffer(tileSplitCount, offset: 0, index: 8)
        e6.setBuffer(imagePlan, offset: 0, index: 9)
        e6.setBuffer(localT, offset: 0, index: 10)
        e6.setBuffer(exitWords, offset: 0, index: 11)
        e6.setBuffer(lastWords, offset: 0, index: 12)
        e6.setBuffer(slotEnd, offset: 0, index: 13)
        e6.setBuffer(ownColor, offset: 0, index: 14)
        e6.setParams(renderParams, index: 15)
        e6.dispatch(try dev.pipeline("igs_render_split_parts", constants: constants), groups: splitCap, threads: 128)
        e6.endEncoding()
        let e7 = cb.igsEncoder("split composite")
        e7.setBuffer(ranges, offset: 0, index: 0)
        e7.setBuffer(bucketOffsets, offset: 0, index: 1)
        e7.setBuffer(bucketToTile, offset: 0, index: 2)
        e7.setBuffer(sampled, offset: 0, index: 3)
        e7.setBuffer(nContrib, offset: 0, index: 4)
        e7.setBuffer(maxContrib, offset: 0, index: 5)
        e7.setBuffer(color, offset: 0, index: 6)
        e7.setBuffer(outByte, offset: 0, index: 7)
        e7.setBuffer(tileSplitFirst, offset: 0, index: 8)
        e7.setBuffer(tileSplitList, offset: 0, index: 9)
        e7.setBuffer(tileSplitCount, offset: 0, index: 10)
        e7.setBuffer(imagePlan, offset: 0, index: 11)
        e7.setBuffer(exitWords, offset: 0, index: 12)
        e7.setBuffer(lastWords, offset: 0, index: 13)
        e7.setBuffer(slotEnd, offset: 0, index: 14)
        e7.setBuffer(ownColor, offset: 0, index: 15)
        e7.setParams(renderParams, index: 16)
        e7.setBuffer(replay.capacityFault, offset: 0, index: 17)
        e7.dispatch(try dev.pipeline("igs_render_split_composite", constants: constants), groups: splitCap, threads: 128)
        e7.endEncoding()
        if keepOpen { return cb }
        dev.commandErrors.watch(cb, settings.training ? "preview" : "render")
        cb.commit()
        cb.waitUntilCompleted()
        try dev.commandErrors.check(cb)
        return nil
    }

    public struct LossSettings {
        public var lambdaDSSIM: Float
        public var lambdaL2: Float
        public var c1: Float = Float(0.01 * 0.01)
        public var c2: Float = Float(0.03 * 0.03)
    }

    /// recordLoss: dL/dpixel (fp16 px2, scaled by pixelGradientScale) of the last training draw against `targets`
    /// (B uint8 CHW images of the draw's size; view v at `offsets[v]` bytes, contiguous when `nil`, as upstream's
    /// per-view target pointers), into the state's "gradient_px2" buffer.
    /// `viewGains` (the app variant's photometric gains, B × 3 floats): the loss's function-constant-7 specialisation
    /// multiplies each view's render by its gains and dL/dpixel by them; nil: upstream's kernel.
    func encodeLoss(_ cb: MTLCommandBuffer, targets: MTLBuffer, offsets: [Int]? = nil, settings: LossSettings,
                    viewGains: MTLBuffer? = nil) throws -> MTLBuffer {
        let s = state
        let plane = s.W * 2 * ((s.H + 1) / 2)
        let color = s.buffer("color_px2", bytes: s.B * 3 * plane * 2)
        let gradient = s.buffer("gradient_px2", bytes: s.B * 3 * plane * 2)
        let stripRows = 32
        let stripsX = (s.W + 27) / 28
        let strips = stripsX * ((s.H + stripRows - 1) / stripRows)
        let blocks = (strips + 1) / 2
        let channelGroups = 3
        var p = IGSParams()
        p.i(Int32(s.H)); p.i(Int32(s.W)); p.i(3); p.i(Int32(stripRows))
        p.f(settings.c1); p.f(settings.c2)
        p.f(1 - settings.lambdaDSSIM); p.f(settings.lambdaDSSIM); p.f(settings.lambdaL2)
        p.f(Float(s.B) * Self.pixelGradientScale(s.H * s.W))
        p.u(s.B); p.i(Int32(channelGroups)); p.u(stripsX)
        p.u(0)
        for v in 0..<8 {
            let offset = v < s.B ? UInt64(offsets?[v] ?? v * 3 * s.H * s.W) : 0
            p.u(UInt32(truncatingIfNeeded: offset)); p.u(UInt32(truncatingIfNeeded: offset >> 32))
        }
        let enc = cb.igsEncoder("loss")
        enc.setBuffer(color, offset: 0, index: 0)
        enc.setBuffer(targets, offset: 0, index: 1)
        enc.setParams(p, index: 2)
        enc.setBuffer(gradient, offset: 0, index: 3)
        if let viewGains { enc.setBuffer(viewGains, offset: 0, index: 4) }
        enc.setComputePipelineState(try dev.pipeline("igs_loss", constants: viewGains != nil ? [7: true] : [:]))
        enc.dispatchThreadgroups(MTLSize(width: blocks, height: 1, depth: s.B * channelGroups),
                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
        return gradient
    }

    static func pixelGradientScale(_ pixels: Int) -> Float {
        var shift = -8
        var p = pixels
        while p > 1 { shift += 1; p >>= 1 }
        return Float(1 << Swift.max(shift, 0))
    }

    /// Unpacks a px2 fp16 buffer of the last draw into [B, 3, H, W] floats.
    func unpackPx2(_ name: String) -> [Float] {
        let s = state
        let plane = s.W * 2 * ((s.H + 1) / 2)
        let src = s.buffer(name, bytes: s.B * 3 * plane * 2).pointer(Float16.self)
        var out = [Float](repeating: 0, count: s.B * 3 * s.H * s.W)
        for b in 0..<s.B {
            for c in 0..<3 {
                for y in 0..<s.H {
                    for x in 0..<s.W {
                        out[((b * 3 + c) * s.H + y) * s.W + x] = Float(src[(b * 3 + c) * plane + 2 * (s.W * (y >> 1) + x) + (y & 1)])
                    }
                }
            }
        }
        return out
    }

    /// The training colour of the last draw as [B, 3, H, W] floats (unpacked from the px2 layout).
    func trainingColor() -> [Float] {
        let s = state
        let plane = s.W * 2 * ((s.H + 1) / 2)
        let color = s.buffer("color_px2", bytes: s.B * 3 * plane * 2).pointer(Float16.self)
        var out = [Float](repeating: 0, count: s.B * 3 * s.H * s.W)
        for b in 0..<s.B {
            for c in 0..<3 {
                for y in 0..<s.H {
                    for x in 0..<s.W {
                        let id = 2 * (s.W * (y >> 1) + x) + (y & 1)
                        out[((b * 3 + c) * s.H + y) * s.W + x] = Float(color[(b * 3 + c) * plane + id])
                    }
                }
            }
        }
        return out
    }
}
