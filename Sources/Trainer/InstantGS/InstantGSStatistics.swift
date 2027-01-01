// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Frequency statistics and probes of the InstantGS port: training/densification/statistics.cpp, statistics.h
// and statistics_kernels.h of InstantGS (Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won). On a
// frequency-statistics iteration, after the backward and the Adam step, every view's forward covariance /
// depth / max-T hit, its projected mean gradients, its pixel loss gradient and its structure-tensor map update
// the per-Gaussian FreqStats and, with probes, the probe cells. Encoded into the step's command buffer with no
// CPU readback, as upstream launches it on the training stream.

import Foundation
import Metal

/// FreqSettings: thresholds of the frequency statistics (interface/training.cpp: freq_grad_threshold is
/// 0.1 × the structure gradient threshold).
public struct InstantGSFreqSettings {
    public var freqOpacityThreshold: Double
    public var freqGradThreshold: Double
    public var etaHighThreshold: Double
    public var etaLowThreshold: Double
    public var probeRadius: Double
    /// The app variant's near plane for the probe cells (InstantGSVariant.nearPlane); nil: upstream's 0.2.
    public var nearPlane: Float? = nil

    public init(freqOpacityThreshold: Double, freqGradThreshold: Double, etaHighThreshold: Double,
                etaLowThreshold: Double, probeRadius: Double) {
        self.freqOpacityThreshold = freqOpacityThreshold
        self.freqGradThreshold = freqGradThreshold
        self.etaHighThreshold = etaHighThreshold
        self.etaLowThreshold = etaLowThreshold
        self.probeRadius = probeRadius
    }

    public init(options o: InstantGSOptions) {
        self.init(freqOpacityThreshold: o.freqOpacityThreshold, freqGradThreshold: 0.1 * o.structureGradThreshold,
                  etaHighThreshold: o.etaHighThreshold, etaLowThreshold: o.etaLowThreshold, probeRadius: o.probeRadius)
    }
}

/// One view of a frequency-statistics draw (FreqCameras entry + its tan fov).
public struct InstantGSFreqCamera {
    public var map: InstantGSStructureTensor.Map
    public var viewRotation: [Float]
    public var seedHash: (UInt32, UInt32)
    public var tanFovX: Float
    public var tanFovY: Float

    public init(map: InstantGSStructureTensor.Map, viewRotation: [Float], seedHash: (UInt32, UInt32), tanFovX: Float,
                tanFovY: Float) {
        self.map = map
        self.viewRotation = viewRotation
        self.seedHash = seedHash
        self.tanFovX = tanFovX
        self.tanFovY = tanFovY
    }
}

/// The buffers UpdateFreqStatsCUDA reads and updates: the forward statistics (cov2D_depth [B, P, 5], visibility
/// words [B, ⌈P/32⌉], Mean2DConicOpacity [B, P]), the raw parameters after the step, the projected gradient
/// records [B, P, 8], the pixel loss gradient (fp16 row pairs [B, 3, ⌈H/2⌉, W]) and the statistics.
public struct InstantGSFreqBuffers {
    public var visibility: MTLBuffer
    public var cov2DDepth: MTLBuffer
    public var means2DConicOpacity: MTLBuffer
    public var opacityRaw: MTLBuffer
    public var scalingRaw: MTLBuffer
    public var rotationRaw: MTLBuffer
    public var projectedGrads: MTLBuffer
    public var pixelGradient: MTLBuffer
    public var freqStats: MTLBuffer
    public var probeCount: MTLBuffer
    public var probeLossgradSum: MTLBuffer
    public var probeSlot: MTLBuffer
    /// The pair-overflow flag (one uint32; nonzero skips the update as upstream's overflowed() check); nil binds a
    /// zero word.
    public var pairOverflow: MTLBuffer?

    public init(visibility: MTLBuffer, cov2DDepth: MTLBuffer, means2DConicOpacity: MTLBuffer, opacityRaw: MTLBuffer,
                scalingRaw: MTLBuffer, rotationRaw: MTLBuffer, projectedGrads: MTLBuffer, pixelGradient: MTLBuffer,
                freqStats: MTLBuffer, probeCount: MTLBuffer, probeLossgradSum: MTLBuffer, probeSlot: MTLBuffer,
                pairOverflow: MTLBuffer? = nil) {
        self.visibility = visibility
        self.cov2DDepth = cov2DDepth
        self.means2DConicOpacity = means2DConicOpacity
        self.opacityRaw = opacityRaw
        self.scalingRaw = scalingRaw
        self.rotationRaw = rotationRaw
        self.projectedGrads = projectedGrads
        self.pixelGradient = pixelGradient
        self.freqStats = freqStats
        self.probeCount = probeCount
        self.probeLossgradSum = probeLossgradSum
        self.probeSlot = probeSlot
        self.pairOverflow = pairOverflow
    }
}

public enum InstantGSStatistics {
    // statistics_kernels.h
    static let freqMaxViews = 4
    static let probeCells = 27
    static let threads = 128
    static let maxBatchViews = 8

    /// pcgHash (common/cuda.h).
    static func pcgHash(_ input: UInt32) -> UInt32 {
        let state = input &* 747796405 &+ 2891336453
        let word = ((state >> ((state >> 28) &+ 4)) ^ state) &* 277803737
        return (word >> 22) ^ word
    }

    /// freqSeedHash
    public static func freqSeedHash(_ seed: UInt64) -> (UInt32, UInt32) {
        let low = UInt32(truncatingIfNeeded: seed), high = UInt32(truncatingIfNeeded: seed >> 32)
        return (pcgHash(low), pcgHash(low ^ 0x9e37_79b9 ^ pcgHash(high)))
    }

    /// makeCameraBatch: the seed hash of the `view`-th view of `iteration`'s draw.
    public static func seedHash(seed: UInt64, iteration: Int, view: Int) -> (UInt32, UInt32) {
        freqSeedHash(seed ^ (UInt64(iteration) * UInt64(maxBatchViews) + UInt64(view)))
    }


    /// UpdateFreqStatsCUDA: one dispatch per chunk of up to four views (updateFreqStatsCUDA<B, PROBE>), the
    /// FreqCameraTerms computed on the host as upstream's freqCameraTerms.
    public static func encodeUpdate(_ e: MTLComputeCommandEncoder, device dev: InstantGSDevice, views B: Int, points P: Int,
                                    imageHeight: Int, imageWidth: Int, cameras: [InstantGSFreqCamera],
                                    settings: InstantGSFreqSettings, buffers: InstantGSFreqBuffers, probes: Bool,
                                    serialProbes: Bool = false) throws {
        precondition(cameras.count == B && B >= 1 && B <= maxBatchViews)
        let words = (P + 31) / 32
        // grad_stride = pixel_gradient.numel() / (2B) fp16x2 words per view
        let gradStrideBytes = 3 * ((imageHeight + 1) / 2) * imageWidth * 4
        var first = 0
        while first < B {
            let n = Swift.min(B - first, freqMaxViews)
            let chunk = Array(cameras[first..<(first + n)])
            var p = IGSParams()
            p.i(Int32(P))
            p.f(Float(settings.freqOpacityThreshold))
            let g = Float(settings.freqGradThreshold)
            p.f(g * g)
            p.f(Float(settings.probeRadius))
            p.f(Float(settings.etaHighThreshold))
            p.f(Float(settings.etaLowThreshold))
            func each(_ value: (InstantGSFreqCamera) -> UInt32) {
                for k in 0..<freqMaxViews { p.u(k < n ? value(chunk[k]) : 0) }
            }
            func eachF(_ value: (InstantGSFreqCamera) -> Float) {
                for k in 0..<freqMaxViews { p.f(k < n ? value(chunk[k]) : 0) }
            }
            each { $0.seedHash.0 }
            each { $0.seedHash.1 }
            each { UInt32($0.map.height) }
            each { UInt32($0.map.width) }
            for k in 0..<freqMaxViews {
                for j in 0..<9 { p.f(k < n ? chunk[k].viewRotation[j] : 0) }
            }
            // freqCameraTerms (float arithmetic as upstream's host code)
            eachF { (Float($0.map.width) - 1.0) * 0.5 }
            eachF { (Float($0.map.height) - 1.0) * 0.5 }
            eachF { 1.3 * $0.tanFovX }
            eachF { 1.3 * $0.tanFovY }
            eachF { Float($0.map.width) / (2.0 * $0.tanFovX) }
            eachF { Float($0.map.height) / (2.0 * $0.tanFovY) }
            eachF { 1.0 / (Float($0.map.width) / (2.0 * $0.tanFovX)) }
            eachF { 1.0 / (Float($0.map.height) / (2.0 * $0.tanFovY)) }
            eachF { c in
                let pixels = c.map.height * c.map.width
                return Float(pixels) / 3.0 / InstantGSRasterizer.pixelGradientScale(pixels)
            }

            e.setBuffer(buffers.visibility, offset: first * words * 4, index: 0)
            e.setBuffer(buffers.cov2DDepth, offset: first * P * 20, index: 1)
            e.setBuffer(buffers.means2DConicOpacity, offset: first * P * 16, index: 2)
            e.setBuffer(buffers.opacityRaw, offset: 0, index: 3)
            e.setBuffer(buffers.scalingRaw, offset: 0, index: 4)
            e.setBuffer(buffers.rotationRaw, offset: 0, index: 5)
            e.setBuffer(buffers.projectedGrads, offset: first * P * 32, index: 6)
            for k in 0..<freqMaxViews {
                let c = chunk[Swift.min(k, n - 1)]
                e.setBuffer(c.map.buffer, offset: c.map.offset, index: 7 + k)
                e.setBuffer(buffers.pixelGradient, offset: (first + Swift.min(k, n - 1)) * gradStrideBytes, index: 11 + k)
            }
            e.setBuffer(buffers.freqStats, offset: 0, index: 15)
            e.setBuffer(buffers.probeCount, offset: 0, index: 16)
            e.setBuffer(buffers.probeLossgradSum, offset: 0, index: 17)
            e.setBuffer(buffers.probeSlot, offset: 0, index: 18)
            if let flag = buffers.pairOverflow {
                e.setBuffer(flag, offset: 0, index: 19)
            } else {
                var zero: UInt32 = 0
                e.setBytes(&zero, length: 4, index: 19)
            }
            e.setParams(p, index: 20)
            // serialProbes (parity test): one thread walks its Gaussian's 27 cells (4-view chunks only).
            let name = "igs_update_freq_stats_b\(n)" + (probes ? "_probe" : "") + (serialProbes && probes && n == 4 ? "_serial" : "")
            e.dispatch(try dev.pipeline(name, floats: InstantGSRasterizer.nearPlaneConstants(settings.nearPlane)),
                       groups: (P + threads - 1) / threads, threads: threads)
            first += n
        }
    }
}
