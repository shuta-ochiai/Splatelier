// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import Metal

/// The Metal side of the InstantGS port: one device, queue and library compiled at run time from the
/// `Resources/InstantGS/*.metal` sources (concatenated in `sourceOrder`), and a pipeline cache. The port keeps
/// its own `MTLBuffer`s, updated in place, instead of MLX arrays, as upstream keeps its storage in place.
public final class InstantGSDevice: @unchecked Sendable {
    public enum Error: Swift.Error, CustomStringConvertible {
        case noDevice
        case missingSource(String)
        case missingFunction(String)

        public var description: String {
            switch self {
            case .noDevice: return "no Metal device"
            case .missingSource(let name): return "InstantGS Metal source not found: \(name)"
            case .missingFunction(let name): return "InstantGS Metal function not found: \(name)"
            }
        }
    }

    /// Sources in the order they are concatenated (later files use earlier definitions).
    static let sourceOrder = [
        "igs_common", "igs_forward", "igs_binning", "igs_tile_lists", "igs_render", "igs_loss", "igs_backward", "igs_step",
        "igs_storage", "igs_statistics", "igs_structure_tensor", "igs_densification", "igs_knn", "igs_init",
        "igs_geometry", "igs_multiview", "igs_variant", "igs_geometry_view", "igs_haze", "igs_display",
    ]

    public let device: MTLDevice
    public let queue: MTLCommandQueue
    public let library: MTLLibrary
    /// How long the run-time compile of `library` took (seconds), for the training log.
    public let libraryCompileSeconds: Double
    private var pipelines: [String: MTLComputePipelineState] = [:]
    private let lock = NSLock()
    /// Errors of the command buffers that are committed without waiting for them.
    let commandErrors = InstantGSCommandErrors()

    public static let shared: InstantGSDevice = {
        do { return try InstantGSDevice() } catch { fatalError("InstantGS Metal setup failed: \(error)") }
    }()

    /// The kernels' source: the files of `sourceOrder` in the bundle, or in `folder`.
    static func source(_ folder: URL? = nil) throws -> String {
        var source = ""
        for name in sourceOrder {
            guard let url = folder?.appendingPathComponent(name + ".metal")
                ?? Bundle.module.url(forResource: name, withExtension: "metal", subdirectory: "InstantGS")
                ?? Bundle.module.url(forResource: name, withExtension: "metal")
            else { continue }
            source += try String(contentsOf: url, encoding: .utf8) + "\n"
        }
        guard !source.isEmpty else { throw Error.missingSource("igs_common.metal") }
        return source
    }

    static var compileOptions: MTLCompileOptions {
        let options = MTLCompileOptions()
        options.mathMode = .safe
        options.languageVersion = .version3_1
        return options
    }

    /// `sources`: a folder with other versions of the kernels, for the tests that compare two (default: the bundle's).
    init(sources folder: URL? = nil) throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw Error.noDevice }
        self.device = device
        guard let queue = device.makeCommandQueue() else { throw Error.noDevice }
        self.queue = queue
        let source = try Self.source(folder)
        let start = Date()
        library = try device.makeLibrary(source: source, options: Self.compileOptions)
        libraryCompileSeconds = Date().timeIntervalSince(start)
    }

    /// The pipeline for `name`, specialised with boolean function constants (index → value) and, for the app variant,
    /// float function constants (`floats`; empty: upstream's kernels). A function whose constants are all left
    /// undefined is specialised with no values, so its `is_function_constant_defined` defaults apply.
    public func pipeline(_ name: String, constants: [Int: Bool] = [:], floats: [Int: Float] = [:]) throws
        -> MTLComputePipelineState {
        let key = name + constants.sorted { $0.key < $1.key }.map { "|\($0.key)=\($0.value)" }.joined()
            + floats.sorted { $0.key < $1.key }.map { "|\($0.key)=f\($0.value.bitPattern)" }.joined()
        lock.lock()
        defer { lock.unlock() }
        if let p = pipelines[key] { return p }
        guard let plain = library.makeFunction(name: name) else { throw Error.missingFunction(name) }
        let function: MTLFunction
        if constants.isEmpty && floats.isEmpty && plain.functionConstantsDictionary.isEmpty {
            function = plain
        } else {
            let values = MTLFunctionConstantValues()
            for (index, value) in constants {
                var v = value
                values.setConstantValue(&v, type: .bool, index: index)
            }
            for (index, value) in floats {
                var v = value
                values.setConstantValue(&v, type: .float, index: index)
            }
            function = try library.makeFunction(name: name, constantValues: values)
        }
        let p = try device.makeComputePipelineState(function: function)
        pipelines[key] = p
        return p
    }

    /// A command buffer of the queue; with `InstantGSProfiler.logsLongest` one that tells on failure how far each of its
    /// encoders got.
    func makeCommandBuffer() -> MTLCommandBuffer? {
        guard InstantGSProfiler.logsLongest else { return queue.makeCommandBuffer() }
        let descriptor = MTLCommandBufferDescriptor()
        descriptor.errorOptions = .encoderExecutionStatus
        return queue.makeCommandBuffer(descriptor: descriptor)
    }

    /// A shared-storage buffer of `count` elements of `T` (at least one byte).
    public func buffer<T>(_ type: T.Type, count: Int) -> MTLBuffer {
        device.makeBuffer(length: Swift.max(1, count * MemoryLayout<T>.stride), options: .storageModeShared)!
    }

    public func buffer<T>(_ values: [T]) -> MTLBuffer {
        values.withUnsafeBytes { raw in
            device.makeBuffer(bytes: raw.baseAddress!, length: Swift.max(1, raw.count), options: .storageModeShared)!
        }
    }
}

/// Flat 4-byte parameter words for the Metal parameter structs (which hold only 4-byte scalars).
struct IGSParams {
    private(set) var words: [UInt32] = []
    mutating func u(_ v: UInt32) { words.append(v) }
    mutating func u(_ v: Int) { words.append(UInt32(truncatingIfNeeded: v)) }
    mutating func i(_ v: Int32) { words.append(UInt32(bitPattern: v)) }
    mutating func f(_ v: Float) { words.append(v.bitPattern) }
    mutating func pad(to count: Int) { while words.count < count { words.append(0) } }
}

extension MTLComputeCommandEncoder {
    func setParams(_ params: IGSParams, index: Int) {
        params.words.withUnsafeBytes { raw in
            setBytes(raw.baseAddress!, length: raw.count, index: index)
        }
    }

    func setU32(_ value: UInt32, index: Int) {
        var v = value
        setBytes(&v, length: 4, index: index)
    }

    /// `threadgroups` × `threadsPerGroup` (1-D).
    func dispatch(_ pipeline: MTLComputePipelineState, groups: Int, threads: Int) {
        guard groups > 0 else { return }
        setComputePipelineState(pipeline)
        dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }
}

extension MTLBuffer {
    func pointer<T>(_ type: T.Type) -> UnsafeMutablePointer<T> {
        contents().bindMemory(to: T.self, capacity: length / MemoryLayout<T>.stride)
    }

    /// A copy of a small shared buffer's bytes now; the returned closure writes them back.
    func saved() -> () -> Void {
        let copy = Data(bytes: contents(), count: length)
        return { [self] in copy.withUnsafeBytes { _ = memcpy(contents(), $0.baseAddress!, $0.count) } }
    }

    func array<T>(_ type: T.Type, count: Int) -> [T] {
        Array(UnsafeBufferPointer(start: pointer(T.self), count: count))
    }
}
