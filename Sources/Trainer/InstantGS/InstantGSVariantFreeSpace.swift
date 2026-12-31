// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The InstantGS app variant's free-space term (not upstream, and not a Splatelier method either): on the training
// draws' views with MVS depth, the alpha composited from splats in front of the measured surface is pushed down. It is
// the training-time form of floater-eval's floating alpha: per pixel with a test depth D (the view's MVS map eroded as
// floater-eval erodes it: the nearest depth in its 5 × 5 neighbourhood where at least half of it is measured),
// F = Σ_j T_j α_j over the splats whose depth along the pixel's ray lies more than max(2 cm, 3 % of D) in front of D;
// the loss is weight · the mean over the views it runs on of the mean over the view's pixels of F, on every 2nd
// iteration from 30 % and the draw's first view (`InstantGSFreeSpaceConfig.every` / `views`). Its gradient
// runs in the float alpha pass (igs_variant_alpha_backward) after the bucket backward, into the projected-gradient
// records; the densification statistics do not see it.
import Foundation
import Metal

/// The free-space term's settings.
public struct InstantGSFreeSpaceConfig: Sendable, Equatable {
    /// Weight of the term (InstantGS loss units: the photometric loss is a mean over pixels).
    public var weight: Float = 1.0
    /// The margin in front of the test depth: max(marginAbs, marginRel · D) (floater-eval's).
    public var marginAbs: Float = 0.02
    public var marginRel: Float = 0.03
    /// The term starts at this fraction of the iterations (the geometry regulariser's 30 % by default).
    public var startFraction: Float = 0.3
    /// It runs on every `every`-th iteration from the start, on the first `views` views of the draw (the float pass
    /// costs about as much as a float forward and backward per view: on all views of every draw it added 65 % to a
    /// run). The loss is the mean over the views it runs on.
    public var every = 2
    public var views = 1
    public init() {}
}

/// The free-space term: per draw the eroded MVS maps and the splat data for the float alpha pass.
public final class InstantGSFreeSpace: InstantGSTrainingPart {
    public let config: InstantGSFreeSpaceConfig
    let device: InstantGSDevice
    let start: Int
    let iterations: Int
    /// The views' MVS maps as MVS gave them; a draw erodes those of the views it runs on (`igs_variant_fs_erode`).
    let maps: [Int: InstantGSDepthMap]
    /// Σ F per tenth of the run and camera slot (10 × 8 floats), and the pixels behind it (host side), for the log.
    let sums: MTLBuffer
    private var pixels = [Double](repeating: 0, count: 10)
    var buffers: [String: MTLBuffer] = [:]
    public var report: ((String) -> Void)?

    init(config: InstantGSFreeSpaceConfig, iterations: Int, depthMaps: [Int: InstantGSDepthMap],
         device: InstantGSDevice = .shared) {
        self.config = config
        self.device = device
        self.iterations = iterations
        start = Int((Float(iterations) * config.startFraction).rounded(.down))
        maps = depthMaps
        sums = device.buffer(Float.self, count: 80)
        memset(sums.contents(), 0, sums.length)
    }

    /// The bytes of the per-draw buffers (memory diagnostics).
    var allocatedBytes: Int { buffers.values.map(\.length).reduce(0, +) }

    private func buffer(_ name: String, bytes: Int) -> MTLBuffer {
        if let b = buffers[name], b.length >= bytes { return b }
        let b = device.device.makeBuffer(length: Swift.max(16, bytes), options: .storageModeShared)!
        buffers[name] = b
        return b
    }

    var stateBuffers: [MTLBuffer] { [sums] }
    var workBuffers: [String: MTLBuffer] { buffers }

    func save() -> () -> Void {
        let sums = sums.saved(), pixels = pixels
        return { [self] in
            sums()
            self.pixels = pixels
            buffers.removeAll()
        }
    }

    /// What the float alpha pass needs of the term for a draw.
    public struct Inputs {
        var splats: MTLBuffer        // the records of the views the term runs on
        var depth: MTLBuffer
        var views: [UInt32]          // FreeSpaceView × B (8 words each; valid only on the views the term runs on)
        var activeViews: Int         // the first views of the draw, which it runs on
        var cotangent: Float         // weight · pgs / (active views · W · H)
        var marginAbs, marginRel: Float
        var fx, fy: Float
        var sums: MTLBuffer
        var sumsOffset: Int
    }

    /// Whether the term runs on the iteration.
    public func isActive(_ iteration: Int) -> Bool {
        config.weight > 0 && iteration >= start && (iteration - start) % Swift.max(1, config.every) == 0
    }

    /// Encodes the per-splat data of the cameras the term runs on; nil before the term starts or when none of those
    /// views has a map.
    public func encodePrepare(_ cb: MTLCommandBuffer, _ c: InstantGSDrawContext) throws -> Inputs? {
        guard isActive(c.iteration), c.views <= 8 else { return nil }
        let active = Swift.min(c.views, Swift.max(1, config.views))
        let views = c.viewIndices.enumerated().map { $0.offset < active ? maps[$0.element] : nil }
        guard views.contains(where: { $0 != nil }) else { return nil }
        let P = c.points, B = active, W = c.width, H = c.height
        let splats = buffer("fs_splats", bytes: active * P * 48)
        var worldViews: [Float] = []
        for cam in c.cameras[..<active] { worldViews += cam.worldView }
        var counts: [UInt32] = [UInt32(P), UInt32(active)]
        let enc = cb.igsEncoder("variant free-space prepare")
        enc.setBuffer(c.storage.xyz, offset: 0, index: 0)
        enc.setBuffer(c.storage.scale, offset: 0, index: 1)
        enc.setBuffer(c.storage.rotation, offset: 0, index: 2)
        worldViews.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 3) }
        enc.setBytes(&counts, length: 8, index: 4)
        enc.setBuffer(splats, offset: 0, index: 5)
        enc.setComputePipelineState(try device.pipeline("igs_variant_fs_prepare"))
        enc.dispatchThreads(MTLSize(width: P, height: active, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
        let mapped = views.compactMap { $0 }
        let depth = buffer("fs_depth", bytes: mapped.map { $0.width * $0.height * 4 }.reduce(0, +))
        var words: [UInt32] = []
        var offset = 0
        for v in views {
            if let v {
                try encodeErosion(cb, of: v, into: depth, offset: offset)
                defer { offset += v.width * v.height }
                words += [UInt32(offset), UInt32(v.width), UInt32(v.height), 1, v.intrinsics.fx.bitPattern,
                          v.intrinsics.fy.bitPattern, v.intrinsics.cx.bitPattern, v.intrinsics.cy.bitPattern]
            } else {
                words += [UInt32](repeating: 0, count: 8)
            }
        }
        let pgs = InstantGSRasterizer.pixelGradientScale(H * W)
        let tenth = Swift.min(9, c.iteration * 10 / Swift.max(1, iterations))
        pixels[tenth] += Double(W * H * views.filter { $0 != nil }.count)
        let cam = c.cameras[0]
        return Inputs(splats: splats, depth: depth, views: words, activeViews: active,
                      cotangent: config.weight * pgs / Float(B * W * H),
                      marginAbs: config.marginAbs, marginRel: config.marginRel,
                      fx: Float(W) / (2 * cam.tanFovX), fy: Float(H) / (2 * cam.tanFovY), sums: sums,
                      sumsOffset: tenth * 8 * 4)
    }

    /// floater-eval's erosion of a view's map: a measured pixel keeps the nearest depth of its 5 × 5 neighbourhood if at
    /// least half of the neighbourhood (inside the map) is measured, else none (0). `offset`: in floats.
    func encodeErosion(_ cb: MTLCommandBuffer, of map: InstantGSDepthMap, into depth: MTLBuffer, offset: Int) throws {
        let enc = cb.igsEncoder("variant free-space erosion")
        enc.setBuffer(map.buffer, offset: 0, index: 0)
        enc.setBuffer(depth, offset: offset * 4, index: 1)
        var size = SIMD2<UInt32>(UInt32(map.width), UInt32(map.height))
        enc.setBytes(&size, length: 8, index: 2)
        enc.setComputePipelineState(try device.pipeline("igs_variant_fs_erode"))
        enc.dispatchThreads(MTLSize(width: map.width, height: map.height, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 16, height: 8, depth: 1))
        enc.endEncoding()
    }

    /// The mean floating alpha per pixel of the views with a map, per tenth of the run (after the trainer synchronized).
    public func summary() -> String {
        let s = sums.array(Float.self, count: 80)
        var parts: [String] = []
        for t in 0..<10 where pixels[t] > 0 {
            let total = (0..<8).reduce(0.0) { $0 + Double(s[t * 8 + $1]) }
            parts.append(String(format: "%d%% %.4f", t * 10, total / pixels[t]))
        }
        return "[InstantGS] free-space term: mean floating alpha on views with MVS depth by tenth of the run: "
            + parts.joined(separator: ", ")
    }
}

/// The float alpha pass (igs_variant_alpha_backward) over a draw: the free-space term's gradient, added into the
/// projected-gradient records after the bucket backward.
enum InstantGSVariantAlphaPass {
    /// `groups`: the threadgroups, one per tile, from the first tile of the draw's first camera on.
    static func encode(device: InstantGSDevice, _ cb: MTLCommandBuffer, _ c: InstantGSDrawContext,
                       forward f: InstantGSForwardBuffers, freeSpace fs: InstantGSFreeSpace.Inputs,
                       projected: MTLBuffer, opacityGrads: MTLBuffer, groups: Int) throws {
        let W = c.width, H = c.height, B = c.views
        var p = IGSParams()
        p.u(W); p.u(H); p.u(f.horizontalBlocks); p.u(f.tilesPerImage); p.u(c.points)
        p.f(1 / InstantGSRasterizer.pixelGradientScale(H * W))
        p.f(fs.cotangent)
        p.f(fs.marginAbs); p.f(fs.marginRel)
        p.f(fs.fx); p.f(fs.fy)
        let enc = cb.igsEncoder("variant alpha backward")
        enc.setBuffer(f.ranges, offset: 0, index: 0)
        enc.setBuffer(f.pointList, offset: 0, index: 1)
        enc.setBuffer(f.maxContrib, offset: 0, index: 2)
        enc.setBuffer(c.nContrib, offset: 0, index: 3)
        enc.setBuffer(f.means2DConicOpacity, offset: 0, index: 4)
        enc.setBuffer(f.rgbOpacity, offset: 0, index: 5)
        enc.setBuffer(projected, offset: 0, index: 6)
        enc.setBuffer(opacityGrads, offset: 0, index: 7)
        enc.setParams(p, index: 8)
        enc.setBuffer(c.pairOverflow, offset: 0, index: 9)
        enc.setBuffer(fs.splats, offset: 0, index: 10)
        enc.setBuffer(fs.depth, offset: 0, index: 11)
        var views = fs.views
        while views.count < 8 * B { views.append(0) }
        views.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 12) }
        enc.setBuffer(fs.sums, offset: fs.sumsOffset, index: 13)
        enc.dispatch(try device.pipeline("igs_variant_alpha_backward"),
                     groups: Swift.max(1, groups), threads: 128)
        enc.endEncoding()
    }
}
