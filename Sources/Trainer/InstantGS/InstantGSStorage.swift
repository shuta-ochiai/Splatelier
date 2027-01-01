// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Training storage of the InstantGS port (training/storage/storage.{h,cpp} and gather.cpp of InstantGS,
// Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won): capacity-sized buffers updated in place. Parameters
// are float32 except the SH rest values, int8 records with a power-of-two exponent per 32-Gaussian block and
// channel. Adam moments are fp8 e4m3 pairs (moment1, sqrt v) with per-block exponent records; the appearance Adam
// keeps one 32-bit word (m1 r, g, b, shared sqrt v) per SH coefficient row (row 0 is DC).
//
// Density events rebuild the storage with gathers. As upstream, tensors that share a per-Gaussian shape, dtype
// and Adam state slot share one scratch buffer: a gather writes the first tensor of such a group into the scratch,
// the next one into the first one's old buffer, and so on (waves), then the buffers rotate.

import Foundation
import Metal

public final class InstantGSStorage {
    public let dev: InstantGSDevice
    public internal(set) var capacity: Int
    public var count: Int
    public var probeSlotsUsed: Int
    /// Iteration at which all Adam moments were last zeroed (the optimizer prune's bias correction).
    public var momentsZeroedStep = 0
    /// TrainingStorage::probes: probe statistics were set up (structure statistics and a probe split threshold).
    public internal(set) var probes: Bool

    var tensors: [MTLBuffer?]
    var scratch: [String: MTLBuffer] = [:]
    var gatherGroupCache: [DensityRetain: GatherGroups] = [:]
    var pool: [String: MTLBuffer] = [:]
    /// A work buffer that has to grow gets 25 % headroom; false (the app path's lean memory plan): exactly what is
    /// asked for.
    public var workBufferHeadroom = true
    /// Fresh gather scratch buffers of SH records are zeroed by a blit in queue order instead of on the CPU (the app
    /// path's lean memory plan, which takes fresh ones at every density event).
    public var zeroesScratchOnGPU = false
    var pending: MTLCommandBuffer?
    var lastCommitted: MTLCommandBuffer?
    var pendingKeepAlive: [MTLBuffer] = []
    lazy var placeholder: MTLBuffer = dev.device.makeBuffer(length: 16, options: .storageModeShared)!
    lazy var zeroWord: MTLBuffer = {
        let b = dev.device.makeBuffer(length: 16, options: .storageModeShared)!
        memset(b.contents(), 0, 16)
        return b
    }()

    static let shRestRows = 47
    static let shStateRows = 16
    static let shStateExponentRows = 2
    static let probeCells = 27
    static let exponentBlock = 32

    /// For the display (`InstantGSSplatStream`): called with every gather, before its commands are committed, with the
    /// indices the splats come from; and when the storage went back to a snapshot.
    var onGather: ((InstantGSStorage, _ indices: MTLBuffer, _ count: Int, ShRestSources) -> Void)?
    var onRestore: (() -> Void)?

    /// storageCapacity: rounded up to 128.
    public static func storageCapacity(_ n: Int) -> Int { (n + 127) & ~127 }
    static func wholeBlocks(_ n: Int) -> Int { (n + exponentBlock - 1) & ~(exponentBlock - 1) }
    /// exponentBytes: 8-byte exponent records of the whole 32-Gaussian blocks.
    static func exponentBytes(_ n: Int) -> Int { wholeBlocks(n) / exponentBlock * 8 }

    // MARK: tensors

    /// StorageTensor, in upstream's order.
    enum Tensor: Int, CaseIterable {
        case xyz, dc, shRest, opacity, scale, rotation
        case density, freqStats, probeCount, probeLossgrad, probeSlot
        case xyzMoments, xyzExponents, shState, shExponents, opacityMoments, opacityExponents
        case scaleMoments, scaleExponents, rotationMoments, rotationExponents

        var mainExponents: Bool { self == .xyzExponents || self == .opacityExponents || self == .scaleExponents || self == .rotationExponents }
        /// Bytes of one storage row (one Gaussian, or one byte of the main exponent records).
        var rowBytes: Int {
            switch self {
            case .xyz, .dc, .scale, .density, .freqStats: return 12
            case .shRest: return InstantGSStorage.shRestRows
            case .opacity, .probeSlot: return 4
            case .rotation: return 16
            case .probeCount, .probeLossgrad: return 4 * InstantGSStorage.probeCells
            case .xyzMoments, .scaleMoments: return 6
            case .opacityMoments: return 2
            case .rotationMoments: return 8
            case .shState: return 4 * InstantGSStorage.shStateRows
            case .shExponents: return InstantGSStorage.shStateExponentRows
            case .xyzExponents, .opacityExponents, .scaleExponents, .rotationExponents: return 1
            }
        }
        /// ScratchKey: the per-Gaussian shape and dtype, and the Adam state slot of moment tensors.
        var scratchKey: String {
            switch self {
            case .xyz, .scale: return "f32[3]"
            case .dc: return "f32[1,3]"
            case .shRest: return "i8[47]"
            case .opacity: return "f32[1]"
            case .rotation: return "f32[4]"
            case .density, .freqStats: return "i32[3]"
            case .probeCount: return "i32[27]"
            case .probeLossgrad: return "f32[27]"
            case .probeSlot: return "i32[]"
            default: return "state:\(rawValue)"
            }
        }
        /// Gathers write only the active coefficients of the SH records, so every buffer of them starts as zeros.
        var shRecords: Bool { self == .shRest || self == .shState || self == .shExponents }
        var probeSlotIndexed: Bool { self == .probeCount || self == .probeLossgrad }
        var statistic: Bool { (Tensor.density.rawValue...Tensor.probeSlot.rawValue).contains(rawValue) }
    }

    static let parameterTensors: [Tensor] = [.xyz, .dc, .shRest, .opacity, .scale, .rotation]
    static let statisticTensors: [Tensor] = [.density, .freqStats, .probeCount, .probeLossgrad, .probeSlot]
    static let momentTensorPairs: [(moments: Tensor, exponents: Tensor, group: MomentGroup)] = [
        (.xyzMoments, .xyzExponents, .xyz), (.shState, .shExponents, .sh), (.opacityMoments, .opacityExponents, .opacity),
        (.scaleMoments, .scaleExponents, .scale), (.rotationMoments, .rotationExponents, .rotation),
    ]

    /// storageRows: main exponent records hold exponentBytes rows, every other tensor one row per Gaussian.
    static func storageRows(_ t: Tensor, _ gaussians: Int) -> Int { t.mainExponents ? exponentBytes(gaussians) : gaussians }

    func defined(_ t: Tensor) -> Bool { tensors[t.rawValue] != nil }
    func buffer(_ t: Tensor) -> MTLBuffer { tensors[t.rawValue] ?? placeholder }
    func setBuffer(_ t: Tensor, _ b: MTLBuffer?) { tensors[t.rawValue] = b }
    /// Rows of a tensor's buffer.
    func rows(_ t: Tensor) -> Int { buffer(t).length / t.rowBytes }

    public var xyz: MTLBuffer { get { buffer(.xyz) } set { setBuffer(.xyz, newValue) } }
    public var dc: MTLBuffer { get { buffer(.dc) } set { setBuffer(.dc, newValue) } }
    public var shRest: MTLBuffer { get { buffer(.shRest) } set { setBuffer(.shRest, newValue) } }
    public var opacity: MTLBuffer { get { buffer(.opacity) } set { setBuffer(.opacity, newValue) } }
    public var scale: MTLBuffer { get { buffer(.scale) } set { setBuffer(.scale, newValue) } }
    public var rotation: MTLBuffer { get { buffer(.rotation) } set { setBuffer(.rotation, newValue) } }
    public var xyzMoments: MTLBuffer { get { buffer(.xyzMoments) } set { setBuffer(.xyzMoments, newValue) } }
    public var xyzExponents: MTLBuffer { get { buffer(.xyzExponents) } set { setBuffer(.xyzExponents, newValue) } }
    public var opacityMoments: MTLBuffer { get { buffer(.opacityMoments) } set { setBuffer(.opacityMoments, newValue) } }
    public var opacityExponents: MTLBuffer { get { buffer(.opacityExponents) } set { setBuffer(.opacityExponents, newValue) } }
    public var scaleMoments: MTLBuffer { get { buffer(.scaleMoments) } set { setBuffer(.scaleMoments, newValue) } }
    public var scaleExponents: MTLBuffer { get { buffer(.scaleExponents) } set { setBuffer(.scaleExponents, newValue) } }
    public var rotationMoments: MTLBuffer { get { buffer(.rotationMoments) } set { setBuffer(.rotationMoments, newValue) } }
    public var rotationExponents: MTLBuffer { get { buffer(.rotationExponents) } set { setBuffer(.rotationExponents, newValue) } }
    public var shState: MTLBuffer { get { buffer(.shState) } set { setBuffer(.shState, newValue) } }
    public var shExponents: MTLBuffer { get { buffer(.shExponents) } set { setBuffer(.shExponents, newValue) } }
    public var density: MTLBuffer { get { buffer(.density) } set { setBuffer(.density, newValue) } }
    public var freqStats: MTLBuffer { get { buffer(.freqStats) } set { setBuffer(.freqStats, newValue) } }
    public var probeCount: MTLBuffer { get { buffer(.probeCount) } set { setBuffer(.probeCount, newValue) } }
    public var probeLossgrad: MTLBuffer { get { buffer(.probeLossgrad) } set { setBuffer(.probeLossgrad, newValue) } }
    public var probeSlot: MTLBuffer { get { buffer(.probeSlot) } set { setBuffer(.probeSlot, newValue) } }
    /// Frequency statistics (and probe tensors, with probes) are allocated: the structure statistics are retained.
    public var hasFrequencyStatistics: Bool { defined(.freqStats) }
    public var hasDensificationStatistics: Bool { defined(.density) }

    /// The TrainingStorageLayout tensors (zeroed, probe slots 0..<count) and one scratch buffer per scratch key.
    public init(capacity requested: Int, count: Int, device: InstantGSDevice = .shared, structure: Bool = true,
                densification: Bool = true, probes: Bool = true) {
        dev = device
        let cap = Self.storageCapacity(Swift.max(requested, count))
        capacity = cap
        self.count = count
        probeSlotsUsed = count
        self.probes = structure && probes
        tensors = [MTLBuffer?](repeating: nil, count: Tensor.allCases.count)
        for t in Tensor.allCases {
            if t == .density && !densification { continue }
            if t == .freqStats && !structure { continue }
            if t.probeSlotIndexed || t == .probeSlot, !self.probes { continue }
            tensors[t.rawValue] = makeZeroed(Self.storageRows(t, cap) * t.rowBytes)
        }
        if self.probes {
            let slots = buffer(.probeSlot).pointer(Int32.self)
            for i in 0..<count { slots[i] = Int32(i) }
        }
        for t in Tensor.allCases where defined(t) && !t.probeSlotIndexed && scratch[t.scratchKey] == nil {
            scratch[t.scratchKey] = makeZeroed(buffer(t).length)
        }
    }

    func makeZeroed(_ bytes: Int) -> MTLBuffer {
        let b = dev.device.makeBuffer(length: Swift.max(16, bytes), options: .storageModeShared)!
        memset(b.contents(), 0, b.length)
        return b
    }

    public var sceneBuffers: InstantGSSceneBuffers {
        InstantGSSceneBuffers(xyz: xyz, scales: scale, rotations: rotation, opacities: opacity, dc: dc, shRest: shRest,
                              count: count, degree: 0)
    }

    /// Loads a storage dump of the CUDA reference (parity checks): parameters, Adam words and exponent records and,
    /// when present, the statistics (densification, frequency, probes) and probe_slots_used from dump.json.
    public static func load(dump folder: URL, capacity: Int, device: InstantGSDevice = .shared) throws -> InstantGSStorage {
        let npy = NPYFolder(folder)
        let xyz = try npy("xyz")
        let n = xyz.shape[0]
        let structure = npy.has("freq_stats")
        let s = InstantGSStorage(capacity: capacity, count: n, device: device, structure: structure,
                                 densification: npy.has("density"), probes: npy.has("probe_slot"))
        func copy(_ file: NPYFile, into buffer: MTLBuffer) {
            _ = file.data.withUnsafeBytes { memcpy(buffer.contents(), $0.baseAddress!, Swift.min($0.count, buffer.length)) }
        }
        copy(xyz, into: s.xyz)
        copy(try npy("dc"), into: s.dc)
        copy(try npy("opacity_raw"), into: s.opacity)
        copy(try npy("scaling_raw"), into: s.scale)
        copy(try npy("rotation_raw"), into: s.rotation)
        copy(try npy("sh_rest_records_int8"), into: s.shRest)
        copy(try npy("adam_xyz_words_int16"), into: s.xyzMoments)
        copy(try npy("adam_xyz_exponent_records_int8"), into: s.xyzExponents)
        copy(try npy("adam_opacity_words_int16"), into: s.opacityMoments)
        copy(try npy("adam_opacity_exponent_records_int8"), into: s.opacityExponents)
        copy(try npy("adam_scale_words_int16"), into: s.scaleMoments)
        copy(try npy("adam_scale_exponent_records_int8"), into: s.scaleExponents)
        copy(try npy("adam_rotation_words_int16"), into: s.rotationMoments)
        copy(try npy("adam_rotation_exponent_records_int8"), into: s.rotationExponents)
        copy(try npy("adam_sh_state_words_int32"), into: s.shState)
        copy(try npy("adam_sh_exponent_records_int8"), into: s.shExponents)
        if s.defined(.density), npy.has("density") { copy(try npy("density"), into: s.density) }
        if s.defined(.freqStats) { copy(try npy("freq_stats"), into: s.freqStats) }
        if s.probes {
            copy(try npy("probe_slot"), into: s.probeSlot)
            copy(try npy("probe_count"), into: s.probeCount)
            copy(try npy("probe_lossgrad"), into: s.probeLossgrad)
        }
        if let data = try? Data(contentsOf: folder.appendingPathComponent("dump.json")),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if let used = json["probe_slots_used"] as? Int { s.probeSlotsUsed = used }
        }
        return s
    }

    // MARK: host views (checks and export)

    func floats(_ buffer: MTLBuffer, _ components: Int) -> [Float] { buffer.array(Float.self, count: count * components) }

    /// Dequantized main-group moments [count, components] (moment1, sqrt v).
    func mainMoments(_ words: MTLBuffer, _ exponents: MTLBuffer, components: Int) -> (m1: [Float], root: [Float]) {
        let w = words.pointer(UInt16.self)
        let e = exponents.pointer(Int8.self)
        var m1 = [Float](repeating: 0, count: count * components)
        var root = [Float](repeating: 0, count: count * components)
        for g in 0..<count {
            let record = (g / 32) * 8
            for k in 0..<components {
                let word = w[g * components + k]
                m1[g * components + k] = Self.e4m3(UInt8(word & 0xff)) * Self.pow2(Swift.max(Int(e[record + k]), -126))
                root[g * components + k] = Self.e4m3(UInt8(word >> 8)) * Self.pow2(Swift.max(Int(e[record + 4 + k]), -126))
            }
        }
        return (m1, root)
    }

    /// Dequantized appearance moments: m1 [count, 16, 3] and shared sqrt v [count, 16].
    func shMoments() -> (m1: [Float], root: [Float]) {
        let w = shState.pointer(UInt32.self)
        let e = shExponents.pointer(Int8.self)
        var m1 = [Float](repeating: 0, count: count * 48)
        var root = [Float](repeating: 0, count: count * 16)
        for g in 0..<count {
            let block = g / 32, lane = g % 32
            for row in 0..<16 {
                let word = w[block * 16 * 32 + row * 32 + lane]
                let ex = block * 64 + row * 4
                for c in 0..<3 {
                    m1[(g * 16 + row) * 3 + c] = Self.e4m3(UInt8((word >> UInt32(8 * c)) & 0xff))
                        * Self.pow2(Swift.max(Int(e[ex + c]), -126))
                }
                root[g * 16 + row] = Self.e4m3(UInt8(word >> 24)) * Self.pow2(Swift.max(Int(e[ex + 3]), -126))
            }
        }
        return (m1, root)
    }

    /// Dequantized SH rest values [count, 15, 3].
    func shRestValues() -> [Float] {
        let r = shRest.pointer(Int8.self)
        var out = [Float](repeating: 0, count: count * 45)
        for g in 0..<count {
            let block = (g / 32) * Self.shRestRows * 32, lane = g % 32
            for c in 0..<15 {
                let wordBase = block + 45 * 32 + c * 4
                let rg = block + (3 * c) * 32 + 2 * lane
                let blue = block + (3 * c + 2) * 32 + lane
                let codes = [r[rg], r[rg + 1], r[blue]]
                for ch in 0..<3 {
                    out[(g * 15 + c) * 3 + ch] = Float(codes[ch]) * Self.pow2(Int(r[wordBase + ch]))
                }
            }
        }
        return out
    }

    static func pow2(_ e: Int) -> Float { Float(sign: .plus, exponent: e, significand: 1) }

    static func e4m3(_ byte: UInt8) -> Float {
        let sign: Float = byte & 0x80 != 0 ? -1 : 1
        let exponent = Int((byte >> 3) & 0xf)
        let mantissa = Float(byte & 7)
        if exponent == 15 && byte & 7 == 7 { return .nan }
        if exponent == 0 { return sign * mantissa * 0.001953125 }
        return sign * (1 + mantissa / 8) * pow2(exponent - 7)
    }
}

// MARK: - command stream

/// GPU-address field plans (upstream's FieldPlan structs of device pointers), passed with setBytes; every buffer
/// a plan points into is made resident on the encoder.
struct IGSPlan {
    private(set) var bytes: [UInt8] = []
    private(set) var resources: [MTLBuffer] = []

    mutating func align(_ a: Int) { while bytes.count % a != 0 { bytes.append(0) } }
    mutating func pad(to size: Int) { while bytes.count < size { bytes.append(0) } }
    private mutating func raw<T>(_ v: T) { withUnsafeBytes(of: v) { bytes.append(contentsOf: $0) } }
    mutating func pointer(_ b: MTLBuffer?, offset: Int = 0) {
        align(8)
        raw(b.map { $0.gpuAddress + UInt64(offset) } ?? 0)
        if let b { resources.append(b) }
    }
    mutating func i64(_ v: Int) { align(8); raw(Int64(v)) }
    mutating func u64(_ v: UInt64) { align(8); raw(v) }
    mutating func u32(_ v: Int) { align(4); raw(UInt32(truncatingIfNeeded: v)) }
    mutating func u32(_ v: UInt32) { align(4); raw(v) }
    mutating func i32(_ v: Int) { align(4); raw(Int32(truncatingIfNeeded: v)) }
    mutating func f32(_ v: Float) { align(4); raw(v) }

    func set(_ enc: MTLComputeCommandEncoder, index: Int) {
        bytes.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: Swift.max(16, $0.count), index: index) }
        for r in resources { enc.useResource(r, usage: [.read, .write]) }
    }
}

func igsBlocks(_ n: Int, _ threads: Int) -> Int { (n + threads - 1) / threads }

/// commonChunkBytes: the largest power of two up to 16 dividing every value.
func igsCommonChunk(_ values: [UInt64]) -> Int {
    var c: UInt64 = 16
    while c > 1 {
        if values.allSatisfy({ $0 % c == 0 }) { return Int(c) }
        c >>= 1
    }
    return 1
}

extension InstantGSStorage {
    /// The command buffer the storage's work is encoded into (upstream's current CUDA stream).
    func commandBuffer() -> MTLCommandBuffer {
        if let cb = pending { return cb }
        let cb = dev.makeCommandBuffer()!
        pending = cb
        return cb
    }

    /// Buffers a pending command buffer reaches only through GPU addresses stay alive until it completes.
    func keepAlive(_ buffers: [MTLBuffer]) { pendingKeepAlive.append(contentsOf: buffers) }

    /// Commits the pending work without waiting (later work on the same queue runs after it).
    @discardableResult
    public func flush() -> MTLCommandBuffer? {
        guard let cb = pending else { return nil }
        nonisolated(unsafe) let keep = pendingKeepAlive   // only held, never read
        cb.addCompletedHandler { _ in _ = keep }
        dev.commandErrors.watch(cb, "density event")
        cb.commit()
        pending = nil
        pendingKeepAlive = []
        lastCommitted = cb
        return cb
    }

    /// Commits the pending work and waits for everything committed so far.
    public func sync() throws {
        flush()
        try wait(lastCommitted)
    }

    func wait(_ cb: MTLCommandBuffer?) throws {
        guard let cb else { return }
        if let profiler = InstantGSProfiler.shared {
            profiler.timeWait("storage / density wait") { cb.waitUntilCompleted() }
        } else {
            cb.waitUntilCompleted()
        }
        try dev.commandErrors.check(cb)
    }

    func compute(_ body: (MTLComputeCommandEncoder) throws -> Void) rethrows {
        let enc = commandBuffer().igsEncoder("storage")
        try body(enc)
        enc.endEncoding()
    }

    func fill(_ buffer: MTLBuffer, offset: Int = 0, bytes: Int, value: UInt8 = 0) {
        guard bytes > 0 else { return }
        let blit = commandBuffer().makeBlitCommandEncoder()!
        blit.fill(buffer: buffer, range: offset..<(offset + bytes), value: value)
        blit.endEncoding()
    }

    /// Bytes held by the tensors, the gather scratch buffers and the work buffers (memory diagnostics).
    var allocatedBytes: (tensors: Int, scratch: Int, temps: Int) {
        (tensors.compactMap { $0?.length }.reduce(0, +), scratch.values.map(\.length).reduce(0, +),
         pool.values.map(\.length).reduce(0, +))
    }

    /// Drops the gather scratch buffers between density events (the app path's lean memory plan): the next gather
    /// takes fresh ones as it does after a growth (`storageScratch`, zeroed for SH records).
    public func releaseGatherScratch() {
        scratch.removeAll()
    }

    /// Drops the work buffers of the last density event once its commands have finished (the app path's lean memory
    /// plan). The next event takes fresh ones.
    func releaseFinishedEvent() {
        guard pending == nil, let last = lastCommitted, last.status == .completed else { return }
        lastCommitted = nil
        pool.removeAll()
    }

    /// The live rows of a tensor in bytes, what `growStorage` carries over: whole exponent blocks of the parameters and
    /// moments, the probe slots in use, one row per Gaussian of the other statistics.
    func liveBytes(_ t: Tensor) -> Int {
        let rows = t.probeSlotIndexed ? probeSlotsUsed : t.statistic ? count : Self.storageRows(t, Self.wholeBlocks(count))
        return Swift.min(rows * t.rowBytes, buffer(t).length)
    }

    /// Writes the live rows to `file` (the GPU idle, nothing pending), for `InstantGSRecovery`. The returned closure puts
    /// the storage back: the rows, zeros behind them, the counts and the layout; work buffers and gather scratch are
    /// dropped (the next event takes fresh ones, zeroed where it matters).
    func save(to file: InstantGSSnapshotFile) throws -> () throws -> Void {
        var saved: [(tensor: Tensor, length: Int, piece: InstantGSSnapshotFile.Piece)] = []
        for t in Tensor.allCases where defined(t) {
            saved.append((t, buffer(t).length, try file.write(buffer(t).contents(), bytes: liveBytes(t))))
        }
        let (capacity, count, probeSlotsUsed) = (capacity, count, probeSlotsUsed)
        let (momentsZeroedStep, probes) = (momentsZeroedStep, probes)
        return { [self] in
            pending = nil
            pendingKeepAlive = []
            lastCommitted = nil
            scratch.removeAll()
            pool.removeAll()
            gatherGroupCache.removeAll()
            for t in Tensor.allCases where !saved.contains(where: { $0.tensor == t }) { setBuffer(t, nil) }
            for s in saved {
                if !defined(s.tensor) || buffer(s.tensor).length != s.length {
                    setBuffer(s.tensor, nil)
                    setBuffer(s.tensor, dev.device.makeBuffer(length: s.length, options: .storageModeShared)!)
                }
                try file.read(s.piece, into: buffer(s.tensor).contents(), length: s.length)
            }
            (self.capacity, self.count, self.probeSlotsUsed) = (capacity, count, probeSlotsUsed)
            (self.momentsZeroedStep, self.probes) = (momentsZeroedStep, probes)
            onRestore?()
        }
    }

    /// Keeps only the parameter tensors (what `sceneBuffers` draws): moments, statistics, gather scratch and work
    /// buffers are dropped. For a storage that will only be rendered from (the app path, after training).
    public func keepParametersOnly() {
        let parameters = Set(Self.parameterTensors.map(\.rawValue))
        for t in Tensor.allCases where !parameters.contains(t.rawValue) { tensors[t.rawValue] = nil }
        scratch.removeAll()
        pool.removeAll()
        gatherGroupCache.removeAll()
    }

    /// A reusable work buffer (upstream's caching-allocator temporaries).
    func temp(_ name: String, bytes: Int) -> MTLBuffer {
        let need = Swift.max(16, bytes)
        if let b = pool[name], b.length >= need { return b }
        let b = dev.device.makeBuffer(length: workBufferHeadroom ? need + need / 4 : need, options: .storageModeShared)!
        pool[name] = b
        return b
    }
}

// MARK: - zero, copy, growth, probe compaction, opacity updates

extension InstantGSStorage {
    /// A word range of a buffer (a tensor view of whole rows).
    struct WordRange {
        var buffer: MTLBuffer
        var offset: Int = 0
        var words: Int
    }

    /// planZero: one field per range, each a run of blocks of 16-byte windows.
    func zeroPlan(_ ranges: [WordRange], threads: Int) -> (plan: IGSPlan, blocks: Int) {
        precondition(ranges.count <= 32, "zero plan: at most 32 fields")
        var plan = IGSPlan()
        var blocks = 0
        for (i, r) in ranges.enumerated() {
            let begin = r.buffer.gpuAddress + UInt64(r.offset)
            plan.pointer(r.buffer, offset: r.offset)
            plan.i64(r.words)
            plan.i64(blocks)
            plan.u32(Int(begin & 15))
            plan.pad(to: (i + 1) * 32)
            blocks += igsBlocks((r.words * 4 + Int(begin & 15) + 15) >> 4, threads)
        }
        plan.pad(to: 32 * 32)
        plan.i32(ranges.count)
        plan.pad(to: 1032)
        return (plan, blocks)
    }

    /// ZeroTensorsCUDA: one dispatch zeroes every range.
    func zeroTensors(_ ranges: [WordRange]) throws {
        let ranges = ranges.filter { $0.words > 0 }
        let (plan, blocks) = zeroPlan(ranges, threads: 256)
        guard blocks > 0 else { return }
        try compute { enc in
            plan.set(enc, index: 0)
            enc.dispatch(try dev.pipeline("igs_zero_tensors"), groups: blocks, threads: 256)
        }
    }

    /// CopyStorageRangeCUDA: the first `rows` rows of `source` into `destination`, the tail zeroed if asked.
    func copyStorageRange(_ source: MTLBuffer, _ destination: MTLBuffer, rowBytes: Int, rows: Int, zeroTail: Bool) throws {
        let copyBytes = rows * rowBytes
        let chunk = igsCommonChunk([source.gpuAddress, destination.gpuAddress, 16])
        let bytes = zeroTail ? destination.length : copyBytes
        let total = (bytes + chunk - 1) / chunk
        guard total > 0 else { return }
        var plan = IGSPlan()
        plan.pointer(source)
        plan.pointer(destination)
        plan.u64(UInt64(copyBytes))
        plan.u32(total)
        plan.u32(chunk)
        try compute { enc in
            plan.set(enc, index: 0)
            enc.dispatch(try dev.pipeline("igs_copy_storage_range"), groups: igsBlocks(total, 256), threads: 256)
        }
        keepAlive([source, destination])
    }

    /// growStorage: a larger capacity (max(1.5 x, need), rounded to 128); every tensor copied into a new buffer, the
    /// largest first, statistics and SH records with zeroed tails; scratch buffers released.
    @discardableResult
    func growStorage(need: Int) throws -> Int {
        let oldCapacity = capacity
        let newCapacity = Self.storageCapacity(Swift.max(oldCapacity + oldCapacity / 2, need))
        let wholeBlocks = Self.wholeBlocks(count)
        var plan: [(t: Tensor, rows: Int, bytes: Int, zeroTail: Bool)] = []
        func add(_ t: Tensor, _ gaussians: Int, statistic: Bool = false) {
            plan.append((t, Self.storageRows(t, gaussians), buffer(t).length, statistic || t.shRecords))
        }
        for t in Self.parameterTensors { add(t, wholeBlocks) }
        for t in Self.statisticTensors where defined(t) { add(t, t.probeSlotIndexed ? probeSlotsUsed : count, statistic: true) }
        for pair in Self.momentTensorPairs {
            add(pair.moments, wholeBlocks)
            add(pair.exponents, wholeBlocks)
        }
        // std::stable_sort by bytes, descending
        plan = plan.enumerated().sorted { $0.element.bytes != $1.element.bytes ? $0.element.bytes > $1.element.bytes : $0.offset < $1.offset }
            .map(\.element)
        scratch.removeAll()
        for entry in plan {
            let source = buffer(entry.t)
            let destination = dev.device.makeBuffer(length: Swift.max(16, Self.storageRows(entry.t, newCapacity) * entry.t.rowBytes), options: .storageModeShared)!
            setBuffer(entry.t, destination)
            try copyStorageRange(source, destination, rowBytes: entry.t.rowBytes, rows: entry.rows, zeroTail: entry.zeroTail)
        }
        capacity = newCapacity
        ProcessMemoryProbe.markToStandardError("InstantGS storage grown \(oldCapacity) -> \(newCapacity)")
        return newCapacity
    }

    /// growStorage for callers outside a density event (the initial bbox faces): the copies are committed at once.
    func grow(to need: Int) {
        do {
            try growStorage(need: need)
            flush()
        } catch {
            fatalError("InstantGS storage growth failed: \(error)")
        }
    }

    /// compactProbeTensors: probe rows move to their Gaussian's index (slot i = i), the tail of fresh buffers zeroed.
    func compactProbeTensors(_ gaussians: Int) throws {
        let gatherBlocks = igsBlocks(gaussians, 256)
        var plan = IGSPlan()
        var tailBlocks = 0
        var destinations: [(Tensor, MTLBuffer)] = []
        let fields: [Tensor] = [.probeCount, .probeLossgrad].filter { defined($0) }
        let tailSlots = rows(fields[0]) - gaussians
        for (i, t) in fields.enumerated() {
            let src = buffer(t)
            let dst = dev.device.makeBuffer(length: src.length, options: .storageModeShared)!
            destinations.append((t, dst))
            let elementBytes = t.rowBytes
            let chunk = igsCommonChunk([src.gpuAddress, dst.gpuAddress, UInt64(elementBytes)])
            let tail = dst.gpuAddress + UInt64(gaussians * elementBytes)
            let align = igsCommonChunk([tail])
            let tailBytes = tailSlots * elementBytes
            let windows = tailBytes > 0 ? (tailBytes + 16 - align + 15) >> 4 : 0
            plan.pointer(src)
            plan.pointer(dst)
            plan.u32(elementBytes)
            plan.u32(chunk)
            plan.u32(tailBlocks)
            plan.u32(windows)
            plan.u32(Int(tail & 15))
            plan.pad(to: (i + 1) * 40)
            tailBlocks += igsBlocks(windows, 256)
        }
        plan.pad(to: 8 * 40)
        plan.i32(fields.count)
        plan.pad(to: 328)
        var args = IGSPlan()
        args.u32(gaussians); args.u32(tailSlots); args.u32(gatherBlocks); args.u32(0)
        try compute { enc in
            plan.set(enc, index: 0)
            enc.setBuffer(probeSlot, offset: 0, index: 1)
            args.set(enc, index: 2)
            enc.dispatch(try dev.pipeline("igs_compact_probe_tensors"), groups: gatherBlocks + tailBlocks, threads: 256)
        }
        keepAlive(fields.map { buffer($0) })
        for (t, dst) in destinations { setBuffer(t, dst) }
    }

    /// AssignProbeSlotsCUDA: slot[first + i] = base + i for i < k.
    func assignProbeSlots(first: Int, base: Int, k: Int) throws {
        guard k > 0 else { return }
        try compute { enc in
            enc.setBuffer(probeSlot, offset: first * 4, index: 0)
            var a = SIMD2<Int32>(Int32(base), Int32(k))
            enc.setBytes(&a, length: 8, index: 1)
            enc.dispatch(try dev.pipeline("igs_assign_probe_slots"), groups: igsBlocks(k, 256), threads: 256)
        }
    }

    /// momentTensors: the moment words (not the exponents) of the whole blocks of `gaussians`.
    func momentTensors(_ gaussians: Int) -> [WordRange] {
        Self.momentTensorPairs.map { pair in
            WordRange(buffer: buffer(pair.moments), words: Self.wholeBlocks(gaussians) * pair.moments.rowBytes / 4)
        }
    }

    /// launchOpacityUpdateAndZeroMoments<CEILING>: opacity of the `count` live Gaussians and the zeroed moments in
    /// one dispatch.
    func updateOpacityAndZeroMoments(ceiling: Bool, value: Double, moments: [WordRange], resetSlots: Bool,
                                     pairOverflow: MTLBuffer?) throws {
        let n = count
        let valueBlocks = ceiling || value != 1.0 ? igsBlocks(n, 256) : 0
        let (plan, zeroBlocks) = zeroPlan(moments.filter { $0.words > 0 }, threads: 256)
        let blocks = valueBlocks + zeroBlocks
        guard blocks > 0 else { return }
        var args = IGSPlan()
        args.u32(valueBlocks); args.u32(n); args.f32(Float(value)); args.u32(ceiling ? 1 : 0)
        args.u32(resetSlots ? 1 : 0); args.u32(0)
        try compute { enc in
            plan.set(enc, index: 0)
            enc.setBuffer(opacity, offset: 0, index: 1)
            enc.setBuffer(resetSlots ? probeSlot : placeholder, offset: 0, index: 2)
            args.set(enc, index: 3)
            enc.setBuffer(pairOverflow ?? zeroWord, offset: 0, index: 4)
            enc.dispatch(try dev.pipeline("igs_update_opacity_and_zero_moments"), groups: blocks, threads: 256)
        }
    }

    /// releaseStructureStatistics: frequency statistics and probe tensors are dropped once the structure events end.
    func releaseStructureStatistics() {
        let densityKey = Tensor.density.scratchKey
        for t in [Tensor.probeSlot, .freqStats] where defined(t) && t.scratchKey != densityKey {
            scratch[t.scratchKey] = nil
        }
        for t in [Tensor.freqStats, .probeCount, .probeLossgrad, .probeSlot] { setBuffer(t, nil) }
    }
}

// MARK: - gathers

enum MomentGroup: Int { case xyz, sh, opacity, scale, rotation }
enum GatherMode: UInt32 { case copy = 0, zeroResetGaussians = 1, resetGradientWindow = 2, shRest = 3 }
enum GatherFieldKind {
    case mode(GatherMode)
    case adam(MomentGroup, moments: Bool)
}

/// RetainedStatistics of a density event (which statistics the gathers carry along).
struct DensityRetain: Hashable {
    var structure: Bool
    var densification: Bool
}

struct GatherGroup {
    var key: String
    var tensors: [(tensor: InstantGSStorage.Tensor, field: GatherFieldKind)]
}

struct GatherGroups {
    var groups: [GatherGroup] = []
    var waves = 0
}

struct GatherRequest {
    var groups: GatherGroups
    var skipMoments: Bool
    var adamCoefficients: Int
    var parameterCoefficients: Int
    var momentReset: Bool
    var momentResetMask: MTLBuffer? = nil
    var momentResetFrom = 0
    var roundingStep: UInt32
}

struct PreparedGather {
    struct Copy { var src: MTLBuffer; var dst: MTLBuffer; var mode: GatherMode; var rowBytes: Int }
    struct State {
        var group: MomentGroup
        var moments: (src: MTLBuffer, dst: MTLBuffer, components: Int)?
        var exponents: (src: MTLBuffer, dst: MTLBuffer)?
    }
    struct Wave { var copies: [Copy] = []; var states: [State] = [] }
    struct Rotation { var key: String; var first: MTLBuffer; var tensors: [(InstantGSStorage.Tensor, MTLBuffer)] }
    var waves: [Wave]
    var rotation: [Rotation]
    var shRestCoefficients: Int
    var adamCoefficients: Int
    var roundingStep: UInt32
    var momentReset: Bool
    var momentResetMask: MTLBuffer?
    var momentResetFrom: Int
}

/// ShRestSourceMap: appended Gaussians (clones, then split children) read the SH rest values of their source.
struct ShRestSources {
    var cloneSources: MTLBuffer?
    var splitParents: MTLBuffer?
    var appendStart = Int64.max
    var cloneCount: Int64 = 0

    static var none: ShRestSources { ShRestSources() }
    /// shRestSources(n, clone_sources, clone_count, split_parents, split_count)
    static func of(_ n: Int, cloneSources: MTLBuffer?, cloneCount: Int, splitParents: MTLBuffer? = nil,
                   splitCount: Int = 0) -> ShRestSources {
        if cloneCount + splitCount == 0 { return .none }
        return ShRestSources(cloneSources: cloneSources, splitParents: splitParents, appendStart: Int64(n),
                             cloneCount: Int64(cloneCount))
    }
}

extension InstantGSStorage {
    /// TrainingStorage::gather: the gather groups (tensors sharing a scratch key, in upstream's order) of the
    /// retained statistics; cached until the structure statistics are released.
    func gatherGroups(_ retain: DensityRetain) -> GatherGroups {
        if let cached = gatherGroupCache[retain] { return cached }
        var result = GatherGroups()
        var indices: [String: Int] = [:]
        func add(_ t: Tensor, _ field: GatherFieldKind) {
            let key = t.scratchKey
            let index: Int
            if let i = indices[key] { index = i } else {
                index = result.groups.count
                indices[key] = index
                result.groups.append(GatherGroup(key: key, tensors: []))
            }
            result.groups[index].tensors.append((t, field))
            result.waves = Swift.max(result.waves, result.groups[index].tensors.count)
        }
        for t in Self.parameterTensors { add(t, .mode(t == .shRest ? .shRest : .copy)) }
        for t in Self.statisticTensors {
            if !(t == .density ? retain.densification : retain.structure) || !defined(t) || t.probeSlotIndexed { continue }
            add(t, .mode(t == .freqStats ? .zeroResetGaussians : t == .density ? .resetGradientWindow : .copy))
        }
        for pair in Self.momentTensorPairs {
            add(pair.moments, .adam(pair.group, moments: true))
            add(pair.exponents, .adam(pair.group, moments: false))
        }
        gatherGroupCache[retain] = result
        return result
    }

    /// historyGatherRequest: every retained tensor in Copy mode, moments re-blocked.
    func historyGatherRequest(_ retain: DensityRetain, coefficients: Int, iteration: Int) -> GatherRequest {
        GatherRequest(groups: gatherGroups(retain), skipMoments: false, adamCoefficients: coefficients,
                      parameterCoefficients: coefficients, momentReset: false, roundingStep: UInt32(iteration))
    }

    /// storageScratch: the group's scratch buffer, or a fresh one (zeroed for SH records).
    func storageScratch(_ key: String, source: MTLBuffer, zero: Bool) -> MTLBuffer {
        if let b = scratch[key], b.length >= source.length { return b }
        let b = dev.device.makeBuffer(length: source.length, options: .storageModeShared)!
        if zero {
            if zeroesScratchOnGPU { fill(b, bytes: b.length) } else { memset(b.contents(), 0, b.length) }
        }
        return b
    }

    /// prepareGather: the copies and Adam pairs of each wave and the buffer rotation. With `reblockOnly` (an
    /// unchanged prune), plain copies are skipped; moment tensors rotate even when their gather is skipped.
    func prepareGather(_ request: GatherRequest, reblockOnly: Bool) -> PreparedGather {
        var waves = [PreparedGather.Wave](repeating: .init(), count: request.groups.waves)
        var rotation: [PreparedGather.Rotation] = []
        for group in request.groups.groups {
            var first: MTLBuffer?
            var rotated: [(Tensor, MTLBuffer)] = []
            var previous: MTLBuffer?
            for (waveIndex, entry) in group.tensors.enumerated() {
                if reblockOnly, case .mode(let m) = entry.field, m == .copy || m == .zeroResetGaussians { continue }
                let tensor = buffer(entry.tensor)
                if previous == nil {
                    first = storageScratch(group.key, source: tensor, zero: entry.tensor.shRecords)
                    previous = first
                }
                let destination = previous!
                switch entry.field {
                case .mode(let m):
                    let mode = request.momentReset || m == .shRest ? m : .copy
                    waves[waveIndex].copies.append(.init(src: tensor, dst: destination, mode: mode, rowBytes: entry.tensor.rowBytes))
                case .adam(let g, let isMoments):
                    if !request.skipMoments {
                        var states = waves[waveIndex].states
                        let index = states.firstIndex { $0.group == g } ?? {
                            states.append(.init(group: g))
                            return states.count - 1
                        }()
                        if isMoments {
                            states[index].moments = (tensor, destination, entry.tensor.rowBytes / 2)
                        } else {
                            states[index].exponents = (tensor, destination)
                        }
                        waves[waveIndex].states = states
                    }
                }
                rotated.append((entry.tensor, tensor))
                previous = tensor
            }
            if let first, !rotated.isEmpty { rotation.append(.init(key: group.key, first: first, tensors: rotated)) }
        }
        return PreparedGather(waves: waves, rotation: rotation, shRestCoefficients: request.parameterCoefficients,
                              adamCoefficients: request.adamCoefficients, roundingStep: request.roundingStep,
                              momentReset: request.momentReset, momentResetMask: request.momentResetMask,
                              momentResetFrom: request.momentResetFrom)
    }

    /// gatherGaussians: GatherGaussiansMappedCUDA over the first `m` entries of `indices` (int64), then the rotation.
    func gatherGaussians(_ gather: PreparedGather, indices: MTLBuffer, m: Int, sources: ShRestSources) throws {
        try gatherGaussiansMapped(gather, indices: indices, m: m, sources: sources)
        onGather?(self, indices, m, sources)
        for r in gather.rotation {
            var previous = r.first
            for (t, source) in r.tensors {
                setBuffer(t, previous)
                previous = source
            }
            scratch[r.key] = previous
        }
    }

    func gatherGaussiansMapped(_ gather: PreparedGather, indices: MTLBuffer, m: Int, sources: ShRestSources) throws {
        var gaussians = indices
        if gather.momentReset {
            gaussians = temp("gather_moment_reset_indices", bytes: m * 8)
            var a = SIMD2<UInt32>(UInt32(gather.momentResetFrom), UInt32(m))
            try compute { enc in
                enc.setBuffer(indices, offset: 0, index: 0)
                enc.setBuffer(gather.momentResetMask ?? placeholder, offset: 0, index: 1)
                enc.setBytes(&a, length: 8, index: 2)
                enc.setBuffer(gaussians, offset: 0, index: 3)
                enc.dispatch(try dev.pipeline("igs_encode_moment_reset_indices"), groups: igsBlocks(m, 256), threads: 256)
            }
        }
        for wave in gather.waves {
            let shAdam = wave.states.first { $0.group == .sh && $0.moments != nil }
            let adamPairs = wave.states.filter { $0.group != .sh }
            try gatherGaussiansWave(wave.copies, shAdam: shAdam, gather: gather, indices: gaussians, m: m, sources: sources)
            try gatherAdamStatesWave(adamPairs, gather: gather, indices: gaussians, m: m)
        }
    }

    /// gatherGaussiansWave<SH_ADAM>: up to 32 fields per dispatch (31 next to the appearance Adam pair).
    func gatherGaussiansWave(_ copies: [PreparedGather.Copy], shAdam: PreparedGather.State?, gather: PreparedGather,
                             indices: MTLBuffer, m: Int, sources: ShRestSources) throws {
        var begin = 0
        var withShAdam = shAdam != nil
        repeat {
            var plan = IGSPlan()
            var blocks = 0
            var fieldCount = 0
            let stop = Swift.min(copies.count, begin + 32 - (withShAdam ? 1 : 0))
            func field(src: MTLBuffer, dst: MTLBuffer, total: Int, elementBytes: Int, chunk: Int, mode: GatherMode, coefficients: Int) {
                plan.pointer(src)
                plan.pointer(dst)
                plan.u32(blocks); plan.u32(total); plan.u32(elementBytes); plan.u32(chunk)
                plan.u32(elementBytes / chunk); plan.u32(mode.rawValue); plan.u32(coefficients); plan.u32(0)
                fieldCount += 1
                plan.pad(to: fieldCount * 48)
                blocks += igsBlocks(total, 256)
            }
            for copy in copies[begin..<stop] {
                let chunk = igsCommonChunk([copy.src.gpuAddress, copy.dst.gpuAddress, UInt64(copy.rowBytes)])
                if copy.mode == .shRest {
                    field(src: copy.src, dst: copy.dst, total: Self.wholeBlocks(m), elementBytes: copy.rowBytes, chunk: chunk,
                          mode: .shRest, coefficients: gather.shRestCoefficients)
                } else {
                    field(src: copy.src, dst: copy.dst, total: m * (copy.rowBytes / chunk), elementBytes: copy.rowBytes,
                          chunk: chunk, mode: copy.mode, coefficients: 0)
                }
            }
            var shAdamField = -1
            if withShAdam, let state = shAdam, let moments = state.moments {
                shAdamField = fieldCount
                field(src: moments.src, dst: moments.dst, total: Self.wholeBlocks(m), elementBytes: 4, chunk: 4,
                      mode: gather.momentReset ? .zeroResetGaussians : .copy, coefficients: gather.adamCoefficients)
            }
            plan.pad(to: 32 * 48)
            if withShAdam, let exponents = shAdam?.exponents {
                plan.pointer(exponents.src)
                plan.pointer(exponents.dst)
            } else {
                plan.pointer(nil)
                plan.pointer(nil)
            }
            plan.i32(shAdamField)
            plan.i32(fieldCount)
            plan.pad(to: 1560)
            if blocks > 0 {
                var args = IGSPlan()
                args.i64(Int(sources.appendStart)); args.i64(Int(sources.cloneCount)); args.u32(m); args.u32(gather.roundingStep)
                try compute { enc in
                    plan.set(enc, index: 0)
                    enc.setBuffer(indices, offset: 0, index: 1)
                    args.set(enc, index: 2)
                    enc.setBuffer(sources.cloneSources ?? placeholder, offset: 0, index: 3)
                    enc.setBuffer(sources.splitParents ?? placeholder, offset: 0, index: 4)
                    enc.dispatch(try dev.pipeline("igs_gather_gaussians"), groups: blocks, threads: 256)
                }
            }
            begin = stop
            if withShAdam {
                withShAdam = false
                if begin >= copies.count { break }
                continue
            }
        } while begin < copies.count
    }

    /// gatherGaussianAdamStatesWave: the main groups' moments, one run of blocks per pair (rounding stream 336 + 4p).
    func gatherAdamStatesWave(_ pairs: [PreparedGather.State], gather: PreparedGather, indices: MTLBuffer, m: Int) throws {
        guard !pairs.isEmpty else { return }
        let warps = Self.wholeBlocks(m) / Self.exponentBlock
        let blocksPerPair = igsBlocks(warps, 8)
        var plan = IGSPlan()
        for (i, pair) in pairs.enumerated() {
            guard let moments = pair.moments, let exponents = pair.exponents else { continue }
            plan.pointer(moments.src)
            plan.pointer(exponents.src)
            plan.pointer(moments.dst)
            plan.pointer(exponents.dst)
            plan.i32(moments.components)
            plan.i32(gather.momentReset ? 1 : 0)
            plan.u32(i * blocksPerPair)
            plan.u32(0)
            plan.pad(to: (i + 1) * 48)
        }
        plan.pad(to: 8 * 48)
        plan.i32(pairs.count)
        plan.pad(to: 392)
        var args = IGSPlan()
        args.u32(m); args.u32(gather.roundingStep)
        try compute { enc in
            plan.set(enc, index: 0)
            enc.setBuffer(indices, offset: 0, index: 1)
            args.set(enc, index: 2)
            enc.dispatch(try dev.pipeline("igs_gather_adam_states"), groups: blocksPerPair * pairs.count, threads: 256)
        }
    }
}
