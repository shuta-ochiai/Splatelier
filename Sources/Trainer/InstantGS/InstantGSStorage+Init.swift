// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Creation of the InstantGS port's training storage (interface/gaussian_model.cpp pointCloudParameters,
// training/storage/storage.cpp createTrainingStorage / addInitialGaussians / appendBoxGaussians and
// training/storage/gather.cpp CreateFromPcdCUDA / AppendBboxFacesCUDA of InstantGS, Apache-2.0, Copyright 2026
// Jongyoon Kim and Jungdam Won). One command buffer holds the KNN and createFromPcd, which writes straight into
// the storage (upstream fills a point-cloud model and copies it in; same values); a second one the bbox-face
// Gaussians, the zeroed moments and statistics and the probe slots.

import Foundation
import Metal

extension InstantGSStorage {
    /// RetainedStatistics plus the probe switch (structure statistics and probe_split_ratio_threshold > 0).
    public struct RetainedStatistics: Sendable {
        public var structure: Bool
        public var densification: Bool
        public var probes: Bool
        public init(structure: Bool, densification: Bool, probes: Bool) {
            self.structure = structure
            self.densification = densification
            self.probes = probes
        }
    }

    public enum InitError: Swift.Error, CustomStringConvertible {
        case badPointCloud(String)
        public var description: String {
            switch self {
            case .badPointCloud(let s): return "point cloud: \(s)"
            }
        }
    }

    static let minDist2: Float = 1e-7
    /// 0.5 / sqrt(pi) (create_from_pcd's sh_c0), passed as 1 / float(sh_c0).
    static let invShC0: Float = 1.0 / Float(0.5 / Double.pi.squareRoot())
    static let boxGrid = 16
    static let boxOpacity: Float = 0.05
    static let boxFaces = 6

    /// point_cloud_parameters + create_training_storage: the KNN mean squared distances of the points, then the
    /// point-cloud parameters (DC from the colours, log-scale from the distance, identity rotation, logit of
    /// `opacity`, SH-rest records zero with exponent -126) in a storage of capacity
    /// storageCapacity(max(initial_capacity, ceil(1.5 N))); moments and statistics zero, probe slots 0..<N.
    public static func createTrainingStorage(points: [Float], colors: [Float], opacity: Float, initialCapacity: Int,
                                             statistics: RetainedStatistics, device dev: InstantGSDevice = .shared)
        throws -> InstantGSStorage {
        let n = points.count / 3
        guard n >= 4 else { throw InitError.badPointCloud("point count must be at least 4, got \(n)") }
        guard colors.count == points.count else { throw InitError.badPointCloud("colours do not match the points") }
        let capacity = storageCapacity(Swift.max(initialCapacity, Int((1.5 * Double(n)).rounded(.up))))
        let s = InstantGSStorage(capacity: capacity, count: n, device: dev)
        // fused_point_cloud = host_points.cuda(): the points go straight into the storage's xyz.
        _ = points.withUnsafeBytes { memcpy(s.xyz.contents(), $0.baseAddress!, $0.count) }
        let colorBuffer = dev.buffer(colors)

        let cb = dev.queue.makeCommandBuffer()!
        let knn = try InstantGSKNN.encode(cb, points: s.xyz, count: n, device: dev, sorter: InstantGSRasterizer(device: dev))
        var p = IGSParams()
        p.u(n); p.u(InstantGSParameters.wholeExponentBlocks(n)); p.f(minDist2); p.f(opacity); p.f(invShC0)
        let enc = cb.makeComputeCommandEncoder()!
        enc.setBuffer(colorBuffer, offset: 0, index: 0)
        enc.setBuffer(knn.distances, offset: 0, index: 1)
        enc.setParams(p, index: 2)
        enc.setBuffer(s.dc, offset: 0, index: 3)
        enc.setBuffer(s.shRest, offset: 0, index: 4)
        enc.setBuffer(s.scale, offset: 0, index: 5)
        enc.setBuffer(s.rotation, offset: 0, index: 6)
        enc.setBuffer(s.opacity, offset: 0, index: 7)
        enc.dispatch(try dev.pipeline("igs_init_create_from_pcd"),
                     groups: (InstantGSParameters.wholeExponentBlocks(n) + 255) / 256, threads: 256)
        enc.endEncoding()
        dev.commandErrors.watch(cb, "setup")
        cb.commit()
        cb.waitUntilCompleted()
        try dev.commandErrors.check(cb)
        return s
    }

    /// add_initial_gaussians: the bbox-face Gaussians (unless `sampleBboxFaces` is off), then
    /// GatherInitialGaussiansCUDA (`initialGather`, with the SH-rest coefficient count of `degree`).
    public func addInitialGaussians(degree: Int, sampleBboxFaces: Bool, points: [Float], statistics: RetainedStatistics,
                                    initialGather: ((InstantGSStorage, Int) throws -> Void)?) throws {
        if sampleBboxFaces { try appendBoxGaussians(points: points, statistics: statistics) }
        try initialGather?(self, (degree + 1) * (degree + 1) - 1)
    }

    /// exactBounds: per-axis min / max of the host points, or nil if a coordinate is NaN or an extreme is a zero
    /// whose sign differs between points.
    static func exactBounds(_ points: [Float]) -> (low: [Float], high: [Float])? {
        let n = points.count / 3
        var low = [Float](repeating: 0, count: 3), high = [Float](repeating: 0, count: 3)
        for axis in 0..<3 {
            var lo = points[axis], hi = lo
            var negativeZero = false, positiveZero = false
            for i in 0..<n {
                let v = points[i * 3 + axis]
                if v.isNaN { return nil }
                lo = Swift.min(lo, v)
                hi = Swift.max(hi, v)
                if v == 0 {
                    negativeZero = negativeZero || v.sign == .minus
                    positiveZero = positiveZero || v.sign == .plus
                }
            }
            if (lo == 0 || hi == 0) && negativeZero && positiveZero { return nil }
            low[axis] = lo
            high[axis] = hi
        }
        return (low, high)
    }

    /// initialBounds: exactBounds of the points, else the min / max of the live xyz (torch min / max: NaN wins).
    func initialBounds(points: [Float]) -> (low: [Float], high: [Float]) {
        if let b = Self.exactBounds(points) { return b }
        let xyz = floats(xyz, 3)
        var low = [Float](repeating: .infinity, count: 3), high = [Float](repeating: -.infinity, count: 3)
        for i in 0..<count {
            for k in 0..<3 {
                let v = xyz[i * 3 + k]
                if v.isNaN || low[k].isNaN { low[k] = .nan } else { low[k] = Swift.min(low[k], v) }
                if v.isNaN || high[k].isNaN { high[k] = .nan } else { high[k] = Swift.max(high[k], v) }
            }
        }
        return (low, high)
    }

    /// appendBoxGaussians: 6 × 16 × 16 Gaussians on the faces of the initial bounds (opacity 0.05), the moments
    /// of the live blocks and the new Gaussians' statistics zeroed, their probe slots appended.
    func appendBoxGaussians(points: [Float], statistics: RetainedStatistics) throws {
        let (low, high) = initialBounds(points: points)
        let added = Self.boxFaces * Self.boxGrid * Self.boxGrid
        let start = count
        let live = start + added
        if live > capacity { grow(to: live) }
        let end = InstantGSParameters.wholeExponentBlocks(start + added)

        let cb = dev.queue.makeCommandBuffer()!
        var p = IGSParams()
        p.u(start); p.u(end); p.u(InstantGSParameters.wholeExponentBlocks(start)); p.i(Int32(Self.boxGrid))
        for v in low { p.f(v) }
        for v in high { p.f(v) }
        p.f(Self.boxOpacity)
        let enc = cb.makeComputeCommandEncoder()!
        enc.setParams(p, index: 0)
        enc.setBuffer(xyz, offset: 0, index: 1)
        enc.setBuffer(dc, offset: 0, index: 2)
        enc.setBuffer(shRest, offset: 0, index: 3)
        enc.setBuffer(scale, offset: 0, index: 4)
        enc.setBuffer(rotation, offset: 0, index: 5)
        enc.setBuffer(opacity, offset: 0, index: 6)
        enc.dispatch(try dev.pipeline("igs_init_append_bbox_faces"), groups: (end - start + 255) / 256, threads: 256)
        enc.endEncoding()

        // ZeroTensorsCUDA(momentTensors(live) + freq_stats / density of the new Gaussians).
        let blit = cb.makeBlitCommandEncoder()!
        let blocks = InstantGSParameters.wholeExponentBlocks(live)
        for (buffer, rowBytes) in [(xyzMoments, 6), (shState, Self.shStateRows * 4), (opacityMoments, 2),
                                   (scaleMoments, 6), (rotationMoments, 8)] {
            blit.fill(buffer: buffer, range: 0..<(blocks * rowBytes), value: 0)
        }
        if statistics.structure { blit.fill(buffer: freqStats, range: (start * 12)..<(live * 12), value: 0) }
        if statistics.densification { blit.fill(buffer: density, range: (start * 12)..<(live * 12), value: 0) }
        blit.endEncoding()

        if statistics.probes {
            let enc2 = cb.makeComputeCommandEncoder()!
            enc2.setBuffer(probeSlot, offset: start * 4, index: 0)
            var base = Int32(probeSlotsUsed)
            enc2.setBytes(&base, length: 4, index: 1)
            enc2.setU32(UInt32(added), index: 2)
            enc2.dispatch(try dev.pipeline("igs_init_assign_probe_slots"), groups: (added + 255) / 256, threads: 256)
            enc2.endEncoding()
            probeSlotsUsed += added
        }
        dev.commandErrors.watch(cb, "setup")
        cb.commit()
        cb.waitUntilCompleted()
        try dev.commandErrors.check(cb)
        count = live
    }
}
