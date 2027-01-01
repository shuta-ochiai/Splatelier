// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Multi-scale structure-tensor maps of the InstantGS port: training/densification/structure_tensor.cpp and
// structure_kernels.h of InstantGS (Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won). Once, before
// training (prepare_training_state), every image drawn on a frequency-statistics iteration gets an fp16 map of
// sqrt(λ_max) of its blended structure tensor at the resolution it is drawn at; the frequency statistics sample
// it as the local inverse wavelength.

import Foundation
import Metal

public final class InstantGSStructureTensor {
    public enum Error: Swift.Error, CustomStringConvertible {
        case imageTooLarge(height: Int, width: Int)
        case imageTooSmall(stage: String, height: Int, width: Int)
        case bandTaps(band: Int, taps: Int, height: Int, width: Int)
        case unsupportedRadius(stage: String, radius: Int)
        case threadgroupTooLarge(String, Int)

        public var description: String {
            switch self {
            case let .imageTooLarge(h, w):
                return "structure tensor image must be at most \(Int(Int32.max) / 3) px, got \(h)x\(w)"
            case let .imageTooSmall(stage, h, w): return "\(stage) image must be at least 8x8 px, got \(h)x\(w)"
            case let .bandTaps(band, taps, h, w):
                return "structure tensor band \(band) taps must be 9 or 11, got \(taps) for an image of \(h)x\(w) px"
            case let .unsupportedRadius(stage, r):
                return "\(stage) blur radius \(r) reads outside upstream's kernel variant (undefined upstream)"
            case let .threadgroupTooLarge(name, n): return "\(name) needs \(n) threads per threadgroup"
            }
        }
    }

    // structure_kernels.h
    static let levels = 4
    static let bands = levels - 1
    static let baseRadius = 4
    static let firstBandRadius = 4
    static let secondBandRadius = 5
    // structure_tensor.cpp
    static let scales: [Double] = [1.0, 1.5, 2.25, 3.375]
    static let supportSigma = 4.0
    static let chunkPixels = 5_000_000
    // structure_tensor_kernels.cu launch shapes
    static let baseTile = (w: 32, h: 16)
    static let downsampleTile = 16
    static let blurTileW = 32, blurStripThreads = 256
    static let bandTile = (w: 32, h: 48)
    static let multiscaleThreads = 256, traceThreads = 256

    struct Blur {
        var height: Int
        var width: Int
        var taps: Int
        var weights: MTLBuffer
        var radius: Int { taps / 2 }
    }

    struct Band {
        var upsampled: Bool
        var smooth: Blur
        var response: Blur
    }

    struct Plan {
        var base: Blur
        var integration: [Blur]
        var bands: [Band]
        var wavelengthSqInv: [Float]
    }

    /// One map: fp16 [height, width] at `offset` bytes of `buffer`.
    public struct Map {
        public var buffer: MTLBuffer
        public var offset: Int
        public var height: Int
        public var width: Int
    }

    /// StructureCameraGroups::ImageStack: the images of one image stack (resolution) drawn on frequency-statistics
    /// iterations, in image-index order, and the camera each map is attached to.
    public struct Group {
        public var stack: Int
        public var imageIndices: [Int]
        public var cameras: [Int]
    }

    let dev: InstantGSDevice
    private var weightCache: [String: MTLBuffer] = [:]
    /// Seconds of the last `compute` (train.py's "Structure tensor time").
    public private(set) var elapsedSeconds = 0.0
    /// The InstantGS app path's memory plan (not upstream): one set of chunk intermediates, sized for the largest
    /// group, serves every group in turn (the kernels overwrite them, as chunks of one group already do), instead
    /// of one set per group alive until the command buffer completes. Same kernels and results.
    public var sharesScratch = false

    public init(device: InstantGSDevice = .shared) {
        dev = device
    }

    // ---- structure_tensor.cpp host math -------------------------------------------------------------------

    /// GaussianWeightsCUDA: weights in double, rounded to float, then normalized in double by the double sum.
    static func gaussianWeights(size: Int, sigma: Double) -> [Float] {
        let radius = size / 2
        var weights = [Float](repeating: 0, count: size)
        var sum = 0.0
        for k in -radius...radius {
            let v = Foundation.exp(-Double(k * k) / (2.0 * sigma * sigma))
            weights[k + radius] = Float(v)
            sum += v
        }
        for i in 0..<size { weights[i] = Float(Double(weights[i]) / sum) }
        return weights
    }

    static func blurKernelSize(height: Int, width: Int, sigma: Double) -> Int {
        Swift.min(Int(2 * supportSigma * sigma + 1) | 1, (height - 1) * 2 - 1, (width - 1) * 2 - 1)
    }

    private func weights(size: Int, sigma: Double) -> MTLBuffer {
        let key = "\(size)|\(sigma.bitPattern)"
        if let w = weightCache[key] { return w }
        let w = dev.buffer(Self.gaussianWeights(size: size, sigma: sigma))
        weightCache[key] = w
        return w
    }

    /// structureBlurPlan
    func plan(height: Int, width: Int) throws -> Plan {
        guard height <= Int(Int32.max) / 3 / Swift.max(width, 1) else {
            throw Error.imageTooLarge(height: height, width: width)
        }
        func blur(_ h: Int, _ w: Int, _ sigma: Double) -> Blur {
            let size = Self.blurKernelSize(height: h, width: w, sigma: sigma)
            return Blur(height: h, width: w, taps: size, weights: weights(size: size, sigma: sigma))
        }
        func downsampled(_ sigma: Double, _ stage: String) throws -> Blur {
            let scale = Swift.min(Int(sigma), height / 4, width / 4)
            guard scale > 1 else { throw Error.imageTooSmall(stage: stage, height: height, width: width) }
            let h = height / scale, w = width / scale
            return blur(h, w, sigma / (Double(height) / Double(h)))
        }
        let baseSize = 2 * Self.baseRadius + 1
        let base = Blur(height: height, width: width, taps: baseSize, weights: weights(size: baseSize, sigma: 1.0))
        var integration: [Blur] = []
        for s in Self.scales { integration.append(try downsampled(s * 3.0, "downsampled integration blur")) }
        var bands: [Band] = []
        for i in 1..<Self.scales.count {
            let scale = Self.scales[i], prev = Self.scales[i - 1]
            let sigma = Swift.max(1e-6, scale * scale - prev * prev).squareRoot()
            let upsampled = i + 1 == Self.scales.count
            let smooth = upsampled ? try downsampled(sigma, "downsampled blur") : blur(height, width, sigma)
            let response = try downsampled(scale * 2.0, "fused band response")
            guard response.taps == 2 * Self.firstBandRadius + 1 || response.taps == 2 * Self.secondBandRadius + 1 else {
                throw Error.bandTaps(band: i, taps: response.taps, height: height, width: width)
            }
            bands.append(Band(upsampled: upsampled, smooth: smooth, response: response))
        }
        let wavelengthSqInv = Self.scales.map { Float(Foundation.pow(1.0 / $0, 2)) }
        return Plan(base: base, integration: integration, bands: bands, wavelengthSqInv: wavelengthSqInv)
    }

    // ---- groupStructureCameras / computeStructureTensors ------------------------------------------------------

    /// groupStructureCameras: for every draw on a frequency-statistics iteration, each camera's (image stack,
    /// image index); stacks in order of first appearance, images in index order, the first camera per image.
    public static func groupCameras(draws: [(iteration: Int, cameras: [Int])], collectFrequencyStats: (Int) -> Bool,
                                    imageStackIndex: (Int) -> (stack: Int, index: Int)) -> [Group] {
        var stackOrder: [Int] = []
        var images: [Int: [Int: Int]] = [:]
        for draw in draws where collectFrequencyStats(draw.iteration) {
            for camera in draw.cameras {
                let (stack, index) = imageStackIndex(camera)
                if images[stack] == nil {
                    images[stack] = [:]
                    stackOrder.append(stack)
                }
                if images[stack]![index] == nil { images[stack]![index] = camera }
            }
        }
        return stackOrder.map { stack in
            let sorted = images[stack]!.sorted { $0.key < $1.key }
            return Group(stack: stack, imageIndices: sorted.map(\.key), cameras: sorted.map(\.value))
        }
    }

    /// computeStructureTensors: one fp16 [images, H, W] output per group, computed in chunks of
    /// 5,000,000 / (H·W) images; returns each camera's map. Runs to completion (prepare time), like upstream's
    /// synchronized timing around it.
    public func compute(groups: [Group], stack: (Int) -> (images: MTLBuffer, height: Int, width: Int)) throws -> [Int: Map] {
        let start = Date()
        var plans: [String: Plan] = [:]
        var cache: [Int: Map] = [:]
        let cb = dev.queue.makeCommandBuffer()!
        let encoder = cb.igsEncoder("structure tensor")
        var keep: [MTLBuffer] = []
        var shared: Scratch?
        if sharesScratch {
            var sizes: [(plan: Plan, images: Int, height: Int, width: Int)] = []
            for group in groups {
                let (_, H, W) = stack(group.stack)
                let key = "\(H)x\(W)"
                if plans[key] == nil { plans[key] = try plan(height: H, width: W) }
                sizes.append((plans[key]!, Swift.min(Swift.max(1, Self.chunkPixels / (H * W)), group.imageIndices.count), H, W))
            }
            if !sizes.isEmpty { shared = Scratch(dev: dev, largestOf: sizes) }
        }
        for group in groups {
            let (images, H, W) = stack(group.stack)
            let key = "\(H)x\(W)"
            if plans[key] == nil { plans[key] = try plan(height: H, width: W) }
            let plan = plans[key]!
            let count = group.imageIndices.count
            let output = dev.buffer(Float16.self, count: count * H * W)
            let indices = dev.buffer(group.imageIndices.map { Int32($0) })
            let chunk = Swift.max(1, Self.chunkPixels / (H * W))
            let scratch = shared ?? Scratch(dev: dev, plan: plan, images: Swift.min(chunk, count), height: H, width: W)
            keep += [output, indices]
            var first = 0
            while first < count {
                let stop = Swift.min(first + chunk, count)
                try encodeMultiscale(encoder, images: images, indices: indices, indicesOffset: first * 4, count: stop - first,
                                     height: H, width: W, plan: plan, scratch: scratch, output: output,
                                     outputOffset: first * H * W * 2)
                first = stop
            }
            for (i, camera) in group.cameras.enumerated() {
                cache[camera] = Map(buffer: output, offset: i * H * W * 2, height: H, width: W)
            }
        }
        encoder.endEncoding()
        dev.commandErrors.watch(cb, "setup")
        cb.commit()
        cb.waitUntilCompleted()
        try dev.commandErrors.check(cb)
        _ = keep
        elapsedSeconds = Date().timeIntervalSince(start)
        return cache
    }

    // ---- MultiscaleCUDA ---------------------------------------------------------------------------------------

    /// The intermediate tensors of one chunk (upstream allocates them per call from the caching allocator).
    final class Scratch {
        let baseST, presmooth, maxTrace, partial: MTLBuffer
        let stLow: [MTLBuffer]
        let bandNext: [MTLBuffer]
        let bandLow: [MTLBuffer]

        convenience init(dev: InstantGSDevice, plan: Plan, images B: Int, height H: Int, width W: Int) {
            self.init(dev: dev, largestOf: [(plan, B, H, W)])
        }

        /// Intermediates large enough for each of `sizes` (each buffer the largest any of them needs); the
        /// buffers of one size alone when `sizes` has one entry.
        init(dev: InstantGSDevice, largestOf sizes: [(plan: Plan, images: Int, height: Int, width: Int)]) {
            func floats(_ count: (Plan, Int, Int, Int) -> Int) -> MTLBuffer {
                dev.buffer(Float.self, count: sizes.map { count($0.plan, $0.images, $0.height, $0.width) }.max()!)
            }
            let first = sizes[0]
            baseST = floats { _, B, H, W in B * 3 * H * W }
            presmooth = floats { _, B, H, W in B * 3 * H * W }
            maxTrace = floats { _, B, _, _ in B }
            partial = floats { _, B, H, W in B * InstantGSStructureTensor.structureBlocksPerImage(height: H, width: W) }
            stLow = first.plan.integration.indices.map { i in
                floats { plan, B, _, _ in B * 3 * plan.integration[i].height * plan.integration[i].width }
            }
            bandNext = first.plan.bands.indices.map { i in
                floats { plan, B, H, W in
                    plan.bands[i].upsampled ? B * 3 * plan.bands[i].smooth.height * plan.bands[i].smooth.width
                        : B * 3 * H * W
                }
            }
            bandLow = first.plan.bands.indices.map { i in
                floats { plan, B, _, _ in B * plan.bands[i].response.height * plan.bands[i].response.width }
            }
        }
    }

    static func structureBlocksPerImage(height: Int, width: Int) -> Int {
        ((width + baseTile.w - 1) / baseTile.w) * ((height + baseTile.h - 1) / baseTile.h)
    }

    /// bilinearScale
    static func bilinearScale(_ input: Int, _ output: Int) -> Float { Float(input) / Float(output) }

    private func pipeline(_ name: String, threads: Int) throws -> MTLComputePipelineState {
        let p = try dev.pipeline(name)
        guard p.maxTotalThreadsPerThreadgroup >= threads else { throw Error.threadgroupTooLarge(name, threads) }
        return p
    }

    /// Blends four levels of structure tensors, weighted by their band responses, into fp16 sqrt(λ_max) maps.
    func encodeMultiscale(_ e: MTLComputeCommandEncoder, images: MTLBuffer, indices: MTLBuffer, indicesOffset: Int,
                          count B: Int, height H: Int, width W: Int, plan: Plan, scratch s: Scratch,
                          output: MTLBuffer, outputOffset: Int) throws {
        // StructureTensorCUDA: fused base kernel, then the per-image max trace.
        var bp = IGSParams()
        bp.u(H); bp.u(W)
        e.setBuffer(images, offset: 0, index: 0)
        e.setBuffer(indices, offset: indicesOffset, index: 1)
        e.setBuffer(plan.base.weights, offset: 0, index: 2)
        e.setBuffer(s.baseST, offset: 0, index: 3)
        e.setBuffer(s.presmooth, offset: 0, index: 4)
        e.setBuffer(s.partial, offset: 0, index: 5)
        e.setParams(bp, index: 6)
        e.igsDispatch(try pipeline("igs_st_base", threads: Self.baseTile.w * Self.baseTile.h),
                      groups: ((W + Self.baseTile.w - 1) / Self.baseTile.w, (H + Self.baseTile.h - 1) / Self.baseTile.h, B),
                      threads: (Self.baseTile.w, Self.baseTile.h))
        e.setBuffer(s.partial, offset: 0, index: 0)
        e.setBuffer(s.maxTrace, offset: 0, index: 1)
        e.setU32(UInt32(Self.structureBlocksPerImage(height: H, width: W)), index: 2)
        e.igsDispatch(try pipeline("igs_st_reduce_max_trace", threads: Self.traceThreads), groups: (B, 1, 1),
                      threads: (Self.traceThreads, 1))

        // Integration blurs of the normalized base tensor at four scales.
        for (i, blur) in plan.integration.enumerated() {
            try encodeDownsampleBlur(e, image: s.baseST, planes: B * 3, inHeight: H, inWidth: W, blur: blur,
                                     maxTrace: s.maxTrace, out: s.stLow[i])
        }

        // Band responses: the difference of successive smoothings, resampled and blurred.
        var current = s.presmooth
        var currentH = H, currentW = W
        for (i, band) in plan.bands.enumerated() {
            let next = s.bandNext[i]
            if band.upsampled {
                try encodeDownsampleBlur(e, image: current, planes: B * 3, inHeight: currentH, inWidth: currentW,
                                         blur: band.smooth, maxTrace: nil, out: next)
            } else {
                try encodeGaussianBlur(e, image: current, planes: B * 3, height: currentH, width: currentW,
                                       blur: band.smooth, out: next)
            }
            let nextH = band.upsampled ? band.smooth.height : currentH
            let nextW = band.upsampled ? band.smooth.width : currentW
            var p = IGSParams()
            p.i(3); p.i(Int32(currentH)); p.i(Int32(currentW))
            p.i(Int32(band.response.height)); p.i(Int32(band.response.width))
            p.f(Self.bilinearScale(currentH, band.response.height)); p.f(Self.bilinearScale(currentW, band.response.width))
            if band.upsampled {
                p.i(Int32(nextH)); p.i(Int32(nextW))
                p.f(Self.bilinearScale(nextH, currentH)); p.f(Self.bilinearScale(nextW, currentW))
            } else {
                p.i(0); p.i(0); p.f(0); p.f(0)
            }
            let radius = band.response.radius
            let name = (radius == Self.firstBandRadius ? "igs_st_band_blur_r4" : "igs_st_band_blur_r5")
                + (band.upsampled ? "_up" : "")
            e.setBuffer(current, offset: 0, index: 0)
            e.setBuffer(next, offset: 0, index: 1)
            e.setBuffer(band.response.weights, offset: 0, index: 2)
            e.setBuffer(s.bandLow[i], offset: 0, index: 3)
            e.setParams(p, index: 4)
            e.igsDispatch(try pipeline(name, threads: Self.blurStripThreads),
                          groups: ((band.response.width + Self.bandTile.w - 1) / Self.bandTile.w,
                                   (band.response.height + Self.bandTile.h - 1) / Self.bandTile.h, B),
                          threads: (Self.bandTile.w, Self.blurStripThreads / Self.bandTile.w))
            current = next
            currentH = nextH
            currentW = nextW
        }

        // multiscaleAccumulateCUDA
        var mp = IGSParams()
        mp.i(Int32(B)); mp.i(Int32(W)); mp.i(Int32(H * W))
        for blur in plan.integration {
            mp.i(Int32(blur.height)); mp.i(Int32(blur.width))
            mp.f(Self.bilinearScale(blur.height, H)); mp.f(Self.bilinearScale(blur.width, W))
        }
        for band in plan.bands {
            mp.i(Int32(band.response.height)); mp.i(Int32(band.response.width))
            mp.f(Self.bilinearScale(band.response.height, H)); mp.f(Self.bilinearScale(band.response.width, W))
        }
        for w in plan.wavelengthSqInv { mp.f(w) }
        e.setBuffer(images, offset: 0, index: 0)
        e.setBuffer(indices, offset: indicesOffset, index: 1)
        e.setBuffer(s.presmooth, offset: 0, index: 2)
        e.setBuffer(output, offset: outputOffset, index: 3)
        for i in 0..<4 { e.setBuffer(s.stLow[i], offset: 0, index: 4 + i) }
        for i in 0..<3 { e.setBuffer(s.bandLow[i], offset: 0, index: 8 + i) }
        e.setParams(mp, index: 11)
        let total = B * H * W
        e.igsDispatch(try pipeline("igs_st_multiscale", threads: Self.multiscaleThreads),
                      groups: ((total + Self.multiscaleThreads - 1) / Self.multiscaleThreads, 1, 1),
                      threads: (Self.multiscaleThreads, 1))
    }

    /// DownsampleBlurCUDA / launchDownsampleBlur: the normalized variants by radius (2, 3, 4, else 5), the
    /// unnormalized one always radius 5. A variant whose radius exceeds the plan's taps would read past the
    /// weights and the shared staging upstream (undefined there), so it is refused.
    func encodeDownsampleBlur(_ e: MTLComputeCommandEncoder, image: MTLBuffer, planes: Int, inHeight: Int, inWidth: Int,
                              blur: Blur, maxTrace: MTLBuffer?, out: MTLBuffer) throws {
        let radius = blur.radius
        let variant: Int
        let name: String
        if maxTrace == nil {
            variant = 5
            name = "igs_st_downsample_blur_raw5"
        } else {
            variant = (2...4).contains(radius) ? radius : 5
            name = "igs_st_downsample_blur_norm\(variant)"
        }
        guard radius >= variant else { throw Error.unsupportedRadius(stage: "downsample", radius: radius) }
        var p = IGSParams()
        p.i(Int32(inHeight)); p.i(Int32(inWidth)); p.i(Int32(blur.height)); p.i(Int32(blur.width))
        p.f(Self.bilinearScale(inHeight, blur.height)); p.f(Self.bilinearScale(inWidth, blur.width))
        e.setBuffer(image, offset: 0, index: 0)
        e.setBuffer(blur.weights, offset: 0, index: 1)
        e.setBuffer(out, offset: 0, index: 2)
        e.setBuffer(maxTrace ?? blur.weights, offset: 0, index: 3)
        e.setParams(p, index: 4)
        let t = Self.downsampleTile
        e.igsDispatch(try pipeline(name, threads: t * t),
                      groups: ((blur.width + t - 1) / t, (blur.height + t - 1) / t, planes), threads: (t, t))
    }

    /// GaussianBlurCUDA / visitBlurStripVariant: radius 4 with 48-row strips, otherwise radius 7 with 64-row strips.
    func encodeGaussianBlur(_ e: MTLComputeCommandEncoder, image: MTLBuffer, planes: Int, height: Int, width: Int,
                            blur: Blur, out: MTLBuffer) throws {
        let radius = blur.radius
        let (variant, strip) = radius == 4 ? (4, 48) : (7, 64)
        guard radius >= variant else { throw Error.unsupportedRadius(stage: "gaussian", radius: radius) }
        var p = IGSParams()
        p.i(Int32(height)); p.i(Int32(width))
        e.setBuffer(image, offset: 0, index: 0)
        e.setBuffer(blur.weights, offset: 0, index: 1)
        e.setBuffer(out, offset: 0, index: 2)
        e.setParams(p, index: 3)
        e.igsDispatch(try pipeline("igs_st_gaussian_blur_r\(variant)", threads: Self.blurStripThreads),
                      groups: ((width + Self.blurTileW - 1) / Self.blurTileW, (height + strip - 1) / strip, planes),
                      threads: (Self.blurTileW, Self.blurStripThreads / Self.blurTileW))
    }
}

extension MTLComputeCommandEncoder {
    /// 3-D grid of threadgroups of `threads.x` × `threads.y` threads.
    func igsDispatch(_ pipeline: MTLComputePipelineState, groups: (Int, Int, Int), threads: (Int, Int)) {
        guard groups.0 > 0, groups.1 > 0, groups.2 > 0 else { return }
        setComputePipelineState(pipeline)
        dispatchThreadgroups(MTLSize(width: groups.0, height: groups.1, depth: groups.2),
                             threadsPerThreadgroup: MTLSize(width: threads.0, height: threads.1, depth: 1))
    }
}
