// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// The Gaussian model of the InstantGS port (scene/gaussian_model.py and interface/gaussian_model.cpp of InstantGS,
// Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won): the host-side parameters (GaussianParameters, used by
// the PLY I/O and rendering), create_from_pcd + setup_training (initial training storage and the learning-rate
// tables) and the initial-scale KNN (training/knn.cu, SimpleKNN::knn) on the GPU.

import Foundation
import Metal

/// GaussianParameters on the host: float32 xyz [N, 3], opacity logit [N], log-scale [N, 3], rotation [N, 4], DC
/// [N, 3] and the SH-rest int8 records of whole 32-Gaussian blocks ([blocks, 47, 32], see `InstantGSStorage`).
public struct InstantGSParameters {
    public var count: Int
    public var xyz: [Float]
    public var opacity: [Float]
    public var scaling: [Float]
    public var rotation: [Float]
    public var dc: [Float]
    public var shRest: [Int8]

    static let blockGaussians = 32
    static let shRestRows = 47
    static let shRestCoefficients = 15

    /// wholeExponentBlocks: `n` rounded up to whole 32-Gaussian blocks.
    public static func wholeExponentBlocks(_ n: Int) -> Int { (n + 31) & ~31 }

    public init(count: Int, xyz: [Float], opacity: [Float], scaling: [Float], rotation: [Float], dc: [Float],
                shRest: [Int8]) {
        self.count = count
        self.xyz = xyz; self.opacity = opacity; self.scaling = scaling; self.rotation = rotation; self.dc = dc
        self.shRest = shRest
    }

    /// The live Gaussians of a training storage.
    public init(storage s: InstantGSStorage) {
        let n = s.count
        count = n
        xyz = s.xyz.array(Float.self, count: n * 3)
        opacity = s.opacity.array(Float.self, count: n)
        scaling = s.scale.array(Float.self, count: n * 3)
        rotation = s.rotation.array(Float.self, count: n * 4)
        dc = s.dc.array(Float.self, count: n * 3)
        shRest = s.shRest.array(Int8.self, count: Self.wholeExponentBlocks(n) * Self.shRestRows)
    }

    /// Byte offset of coefficient `c`, channel `ch` (0 red, 1 green, 2 blue) of Gaussian `g` in the records.
    static func codeOffset(_ g: Int, coefficient c: Int, channel ch: Int) -> Int {
        let block = (g / blockGaussians) * shRestRows * blockGaussians, lane = g % blockGaussians
        return ch < 2 ? block + (3 * c) * blockGaussians + 2 * lane + ch : block + (3 * c + 2) * blockGaussians + lane
    }

    /// Byte offset of the exponent of coefficient `c`, channel `ch` of block `b`.
    static func exponentOffset(block b: Int, coefficient c: Int, channel ch: Int) -> Int {
        b * shRestRows * blockGaussians + 45 * blockGaussians + c * 4 + ch
    }

    /// Dequantized SH-rest values [N, 15, 3] (code × 2^exponent, ShRestReader).
    public func shRestValues() -> [Float] {
        var out = [Float](repeating: 0, count: count * 45)
        for g in 0..<count {
            for c in 0..<Self.shRestCoefficients {
                for ch in 0..<3 {
                    let code = shRest[Self.codeOffset(g, coefficient: c, channel: ch)]
                    let e = Int(shRest[Self.exponentOffset(block: g / 32, coefficient: c, channel: ch)])
                    out[(g * 15 + c) * 3 + ch] = Float(code) * Float(sign: .plus, exponent: e, significand: 1)
                }
            }
        }
        return out
    }

    /// GPU buffers for the renderer.
    public func sceneBuffers(degree: Int, device dev: InstantGSDevice = .shared) -> InstantGSSceneBuffers {
        InstantGSSceneBuffers(xyz: dev.buffer(xyz), scales: dev.buffer(scaling), rotations: dev.buffer(rotation),
                              opacities: dev.buffer(opacity), dc: dev.buffer(dc), shRest: dev.buffer(shRest),
                              count: count, degree: degree)
    }
}

/// GaussianModel for training: the training storage after setup_training, the spatial learning-rate scale and
/// the per-step learning-rate tables (setup_training's lr_steps), and which statistics the schedule needs.
public final class InstantGSModel {
    public let storage: InstantGSStorage
    public let spatialLRScale: Float
    public var activeSHDegree = 0
    /// lr_steps tables indexed by step 0...iterations.
    public let xyzLR: [Double]
    public let scalingLR: [Double]
    public let rotationLR: [Double]
    public let statistics: InstantGSStorage.RetainedStatistics

    init(storage: InstantGSStorage, spatialLRScale: Float, xyzLR: [Double], scalingLR: [Double], rotationLR: [Double],
         statistics: InstantGSStorage.RetainedStatistics) {
        self.storage = storage
        self.spatialLRScale = spatialLRScale
        self.xyzLR = xyzLR
        self.scalingLR = scalingLR
        self.rotationLR = rotationLR
        self.statistics = statistics
    }

    /// Scene(...) for training: create_from_pcd(point cloud, cameras_extent, pcd_init_opacity), then
    /// setup_training(args, schedule, points, initial_capacity): create_training_storage and add_initial_gaussians.
    /// `initialGather` is add_initial_gaussians' last step, GatherInitialGaussiansCUDA (Morton order of all live
    /// Gaussians and the storage gather, ported with the storage gathers); `nil` leaves the storage in point-cloud
    /// order followed by the bbox-face Gaussians (the parity check compares that state through the probe slots).
    public static func setupTraining(scene: InstantGSScene, options: InstantGSOptions,
                                     schedule: InstantGSSchedule? = nil, device: InstantGSDevice = .shared,
                                     initialGather: ((InstantGSStorage, _ shRestCoefficients: Int) throws -> Void)?)
        throws -> InstantGSModel {
        let schedule = schedule ?? InstantGSSchedule(options: options)
        let events = schedule.densityEvents.values
        let structure = events.contains { $0.structureDensify }
        let densification = structure || events.contains { $0.longAxisSplit }
        let statistics = InstantGSStorage.RetainedStatistics(
            structure: structure, densification: densification,
            probes: structure && options.probeSplitRatioThreshold > 0)
        let spatial = scene.radius
        let storage = try InstantGSStorage.createTrainingStorage(
            points: scene.points, colors: scene.colors, opacity: Float(options.pcdInitOpacity),
            initialCapacity: options.initialCapacity, statistics: statistics, device: device)
        let model = InstantGSModel(
            storage: storage, spatialLRScale: spatial,
            xyzLR: lrSteps(Float(options.positionLRInit) * spatial, Float(options.positionLRFinal) * spatial,
                           iterations: options.iterations),
            scalingLR: lrSteps(options.scalingLRInit, options.scalingLRFinal, iterations: options.iterations),
            rotationLR: lrSteps(options.rotationLRInit, options.rotationLRFinal, iterations: options.iterations),
            statistics: statistics)
        try storage.addInitialGaussians(degree: model.activeSHDegree, sampleBboxFaces: !options.noSampleBboxFaces,
                                        points: scene.points, statistics: statistics, initialGather: initialGather)
        return model
    }

    /// The training model around an existing storage (a reference snapshot or a resumed state): setup_training's
    /// learning-rate tables for `options`, without creating or filling a storage.
    public static func training(storage: InstantGSStorage, scene: InstantGSScene, options: InstantGSOptions)
        -> InstantGSModel {
        let spatial = scene.radius
        let statistics = InstantGSStorage.RetainedStatistics(
            structure: storage.hasFrequencyStatistics, densification: storage.hasDensificationStatistics,
            probes: storage.probes)
        return InstantGSModel(
            storage: storage, spatialLRScale: spatial,
            xyzLR: lrSteps(Float(options.positionLRInit) * spatial, Float(options.positionLRFinal) * spatial,
                           iterations: options.iterations),
            scalingLR: lrSteps(options.scalingLRInit, options.scalingLRFinal, iterations: options.iterations),
            rotationLR: lrSteps(options.rotationLRInit, options.rotationLRFinal, iterations: options.iterations),
            statistics: statistics)
    }

    /// lr_steps of get_expon_lr_func for Python-float rates (float64 throughout).
    static func lrSteps(_ initial: Double, _ final: Double, iterations: Int) -> [Double] {
        if initial == final { return [Double](repeating: initial, count: iterations + 1) }
        let li = Foundation.log(initial), lf = Foundation.log(final)
        return (0...iterations).map { step in
            let t = Double(step) / Double(iterations)
            return Foundation.exp(li * (1 - t) + lf * t)
        }
    }

    /// lr_steps for the position rates: lr × spatial_lr_scale is a NumPy float32 (the extent is float32), so the
    /// logarithms are float32 and the interpolation float64.
    static func lrSteps(_ initial: Float, _ final: Float, iterations: Int) -> [Double] {
        if initial == final { return [Double](repeating: Double(initial), count: iterations + 1) }
        let li = Double(Foundation.log(initial)), lf = Double(Foundation.log(final))
        return (0...iterations).map { step in
            let t = Double(step) / Double(iterations)
            return Foundation.exp(li * (1 - t) + lf * t)
        }
    }
}

/// SimpleKNN (training/knn.cu): the mean squared distance of each point to its three nearest neighbours.
public enum InstantGSKNN {
    static let hilbertBits = 10
    static let fanOut = 32
    static let boxSize = 32
    static let boxThreads = 1024
    static let boundsBlocks = 64
    static let hilbertThreads = 256

    public enum Error: Swift.Error, CustomStringConvertible {
        case tooFewPoints(Int)
        case threadgroupTooSmall(String, Int)
        public var description: String {
            switch self {
            case .tooFewPoints(let n): return "point count must be at least 4, got \(n)"
            case .threadgroupTooSmall(let k, let n): return "\(k) needs 1024-thread threadgroups, the GPU allows \(n)"
            }
        }
    }

    /// BoxTree of Scratch: leaf count, the levels above (32-ary) and their offsets in the box array.
    struct Tree {
        var top = 0
        var count = [UInt32](repeating: 0, count: 7)
        var offset = [UInt32](repeating: 0, count: 7)
        func levelEnd(_ level: Int) -> UInt32 { offset[level] + count[level] }
        var upperBegin: UInt32 { top >= 2 ? offset[2] : levelEnd(top) }

        init(points P: Int) {
            count[0] = UInt32((P + InstantGSKNN.boxSize - 1) / InstantGSKNN.boxSize)
            while count[top] > UInt32(InstantGSKNN.fanOut) {
                count[top + 1] = (count[top] + UInt32(InstantGSKNN.fanOut) - 1) / UInt32(InstantGSKNN.fanOut)
                offset[top + 1] = levelEnd(top)
                top += 1
            }
        }

        func append(to p: inout IGSParams) {
            p.i(Int32(top))
            for c in count { p.u(c) }
            for o in offset { p.u(o) }
        }
    }

    /// GPU buffers of one KNN run (Scratch).
    final class Scratch {
        let P: Int
        let tree: Tree
        let numBlocks: Int
        let numUpper: Int
        let numPartials: Int
        let partials, keys, spare, sorted, boxes, countBuffer, distances: MTLBuffer

        init(points P: Int, device dev: InstantGSDevice) {
            self.P = P
            tree = Tree(points: P)
            numBlocks = (Int(tree.count[0]) + InstantGSKNN.fanOut - 1) / InstantGSKNN.fanOut
            let numBoxes = Int(tree.levelEnd(tree.top))
            numUpper = numBoxes - Int(tree.upperBegin)
            numPartials = Swift.min(InstantGSKNN.boundsBlocks, (P + InstantGSKNN.boxThreads - 1) / InstantGSKNN.boxThreads)
            partials = dev.buffer(Float.self, count: 6 * InstantGSKNN.boundsBlocks)
            keys = dev.buffer(UInt64.self, count: P)
            spare = dev.buffer(UInt64.self, count: P)
            sorted = dev.buffer(SIMD4<Float>.self, count: Int(tree.count[0]) * InstantGSKNN.boxSize)
            boxes = dev.buffer(SIMD4<Float>.self, count: 2 * numBoxes)
            countBuffer = dev.buffer([UInt32(P)])
            distances = dev.buffer(Float.self, count: P)
        }
    }

    /// Encodes SimpleKNN::knn for the `count` points (float [count, 3]) of `points` into `cb`; the distances land
    /// in the returned scratch's `distances` (float [count], indexed like the points) when `cb` completes.
    static func encode(_ cb: MTLCommandBuffer, points: MTLBuffer, count P: Int, device dev: InstantGSDevice,
                       sorter: InstantGSRasterizer) throws -> Scratch {
        guard P >= 4 else { throw Error.tooFewPoints(P) }
        let s = Scratch(points: P, device: dev)

        let bounds = try dev.pipeline("igs_knn_point_bounds")
        let boxMinMax = try dev.pipeline("igs_knn_box_min_max")
        for (name, p) in [("pointBounds", bounds), ("boxMinMax", boxMinMax)] where p.maxTotalThreadsPerThreadgroup < boxThreads {
            throw Error.threadgroupTooSmall(name, p.maxTotalThreadsPerThreadgroup)
        }
        var enc = cb.makeComputeCommandEncoder()!
        enc.setBuffer(points, offset: 0, index: 0)
        enc.setU32(UInt32(P), index: 1)
        enc.setBuffer(s.partials, offset: 0, index: 2)
        enc.dispatch(bounds, groups: s.numPartials, threads: boxThreads)

        var hp = IGSParams()
        hp.u(P); hp.u(s.numPartials); hp.u(Int(s.tree.upperBegin)); hp.u(s.numUpper)
        enc.setBuffer(points, offset: 0, index: 0)
        enc.setBuffer(s.partials, offset: 0, index: 1)
        enc.setParams(hp, index: 2)
        enc.setBuffer(s.keys, offset: 0, index: 3)
        enc.setBuffer(s.boxes, offset: 0, index: 4)
        enc.dispatch(try dev.pipeline("igs_knn_hilbert"), groups: (P + hilbertThreads - 1) / hilbertThreads,
                     threads: hilbertThreads)
        enc.endEncoding()

        // cub::DeviceRadixSort::SortPairs(codes, indices) over 30 bits: a stable sort of (code << 32 | index).
        let sortedKeys = try sorter.encodeRadixSort(cb, keys: s.keys, spare: s.spare, cap: P, countBuffer: s.countBuffer,
                                                    beginBit: 32, endBit: 32 + 3 * hilbertBits)

        var bp = IGSParams()
        bp.u(P)
        s.tree.append(to: &bp)
        enc = cb.makeComputeCommandEncoder()!
        enc.setBuffer(points, offset: 0, index: 0)
        enc.setBuffer(sortedKeys, offset: 0, index: 1)
        enc.setParams(bp, index: 2)
        enc.setBuffer(s.sorted, offset: 0, index: 3)
        enc.setBuffer(s.boxes, offset: 0, index: 4)
        enc.dispatch(boxMinMax, groups: s.numBlocks, threads: boxThreads)
        enc.endEncoding()

        // boxMeanDist works per SIMD group; the threadgroup size only has to be a multiple of 32.
        let meanDist = try dev.pipeline("igs_knn_box_mean_dist")
        let threads = Swift.min(boxThreads, meanDist.maxTotalThreadsPerThreadgroup / 32 * 32)
        let leafThreads = Int(s.tree.count[0]) * boxSize
        enc = cb.makeComputeCommandEncoder()!
        enc.setBuffer(s.sorted, offset: 0, index: 0)
        enc.setBuffer(s.boxes, offset: 0, index: 1)
        enc.setParams(bp, index: 2)
        enc.setBuffer(s.distances, offset: 0, index: 3)
        enc.dispatch(meanDist, groups: (leafThreads + threads - 1) / threads, threads: threads)
        enc.endEncoding()
        return s
    }

    /// meanSquaredNeighborDistance: runs the KNN and waits.
    public static func meanSquaredNeighborDistance(points: MTLBuffer, count P: Int,
                                                   device dev: InstantGSDevice = .shared) throws -> [Float] {
        let cb = dev.queue.makeCommandBuffer()!
        let s = try encode(cb, points: points, count: P, device: dev, sorter: InstantGSRasterizer(device: dev))
        dev.commandErrors.watch(cb, "setup")
        cb.commit()
        cb.waitUntilCompleted()
        try dev.commandErrors.check(cb)
        return s.distances.array(Float.self, count: P)
    }
}
