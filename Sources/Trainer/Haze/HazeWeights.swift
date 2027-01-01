// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// What `HazeSplats` measures on the GPU: how much of every splat the captured frames show, and where that lies against
// the measured depth (igs_haze.metal, over the sorted tile lists of InstantGS's rasterizer).

import Foundation
import Metal

final class HazeWeights {
    /// A splat's rendered weight over all frames: on the measured depth, in front of it, and all of it.
    struct Sums {
        var on: [Float]
        var front: [Float]
        var all: [Float]
        /// Frames in which the weight on the depth passes half a pixel.
        var onViews: [Int32]
    }

    private let device: InstantGSDevice
    private let raster: InstantGSRasterizer
    private let storage: InstantGSStorage
    private let planes: MTLBuffer
    private let weights: MTLBuffer
    private let count: Int
    static let viewsPerDraw = 4

    init(_ splats: HazeSplats.Splats, device: InstantGSDevice = .shared) {
        self.device = device
        count = splats.count
        raster = InstantGSRasterizer(device: device)
        storage = InstantGSStorage(capacity: count, count: count, device: device, structure: false, densification: false,
                                   probes: false)
        for (buffer, values) in [(storage.xyz, splats.positions), (storage.opacity, splats.logitOpacities),
                                 (storage.scale, splats.logScales), (storage.rotation, splats.quats)] {
            values.withUnsafeBytes { buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        }
        planes = device.buffer(Float.self, count: Self.viewsPerDraw * count * 3)
        weights = device.buffer(Float.self, count: Self.viewsPerDraw * count * 3)
    }

    /// Every splat's weights over `views`, drawn at `size` of the frame each.
    func sums(_ views: [HazeSplats.View], scale: Float, depthIsEroded: Bool) throws -> Sums {
        let (sums, counts) = try accumulate(cameras: views.map { $0.camera(scale: scale) }, stop: 0.004, threads: 128) {
            i, camera, target in
            guard let map = try views[i].depth?() else { return false }
            map.fill(target, camera: views[i], width: camera.width, height: camera.height)
            return true
        } erode: { !depthIsEroded }
        let s = sums.pointer(Float.self), c = counts.pointer(UInt32.self)
        return Sums(on: (0..<count).map { s[3 * $0] }, front: (0..<count).map { s[3 * $0 + 1] },
                    all: (0..<count).map { s[3 * $0 + 2] }, onViews: (0..<count).map { Int32(c[2 * $0]) })
    }

    /// In how many of `views` every splat's weight passes half a pixel: at the frames' size, on every fourth pixel. The
    /// principal point is the image centre, as in training.
    func viewCounts(_ views: [HazeSplats.View]) throws -> [Int32] {
        let (_, counts) = try accumulate(cameras: views.map { $0.camera(scale: 1, centred: true) }, stop: 1 / 8192, threads: 32)
        let c = counts.pointer(UInt32.self)
        return (0..<count).map { Int32(c[2 * $0 + 1]) }
    }

    struct Holes {
        /// Pixels by view.
        var pixels: [Int]
        /// Every splat's weight in the holes, and everywhere (both over the views looked at).
        var weight: [Float]
        var all: [Float]
    }

    /// The holes that `removed` leaves in the pictures of `cameras`.
    func holes(_ cameras: [InstantGSCamera], removed: [Bool]) throws -> Holes {
        let mask = device.buffer(removed.map { $0 ? UInt8(1) : 0 })
        let sums = device.buffer(Float.self, count: 2 * count), pixels = device.buffer(UInt32.self, count: cameras.count)
        memset(sums.contents(), 0, sums.length)
        memset(pixels.contents(), 0, pixels.length)
        var found = [Int](repeating: 0, count: cameras.count), first = 0
        for draw in Self.draws(cameras) {
            try autoreleasepool {
                // The pass after the lists adds to the sums, so it waits for a draw whose pairs did not overflow.
                try lists(draw.map { cameras[$0] })
                let s = raster.state, cb = device.queue.makeCommandBuffer()!
                var p = IGSParams()
                p.u(s.W); p.u(s.H); p.u((s.W + 15) / 16); p.u(s.totalTiles / s.B); p.u(count)
                p.f(0.004); p.f(0.9); p.f(0.5)
                let e = cb.igsEncoder("haze holes")
                setLists(e)
                e.setBuffer(mask, offset: 0, index: 4)
                e.setBuffer(sums, offset: 0, index: 5)
                e.setBuffer(pixels, offset: first * 4, index: 6)
                e.setParams(p, index: 7)
                e.dispatch(try device.pipeline("igs_haze_holes"), groups: s.totalTiles, threads: 128)
                e.endEncoding()
                try finish(cb)
                for (b, i) in draw.enumerated() { found[i] = Int(pixels.pointer(UInt32.self)[first + b]) }
                first += draw.count
            }
        }
        let w = sums.pointer(Float.self)
        return Holes(pixels: found, weight: (0..<count).map { w[2 * $0 + 1] }, all: (0..<count).map { w[2 * $0] })
    }

    // MARK: Draws

    /// Views from all over the capture in one draw (neighbours that all look at the densest part would need larger pair
    /// buffers), of one size each.
    private static func draws(_ cameras: [InstantGSCamera]) -> [[Int]] {
        let spread = Swift.max(1, (cameras.count + viewsPerDraw - 1) / viewsPerDraw)
        var draws: [[Int]] = []
        for i in (0..<spread).flatMap({ Array(stride(from: $0, to: cameras.count, by: spread)) }) {
            if let last = draws.last, last.count < viewsPerDraw, cameras[last[0]].width == cameras[i].width,
               cameras[last[0]].height == cameras[i].height {
                draws[draws.count - 1].append(i)
            } else {
                draws.append([i])
            }
        }
        return draws
    }

    /// `depth` fills a view's depth map and says whether it has one.
    private func accumulate(
        cameras: [InstantGSCamera], stop: Float, threads: Int,
        depth: ((Int, InstantGSCamera, UnsafeMutablePointer<Float>) throws -> Bool)? = nil, erode: () -> Bool = { false }
    ) throws -> (sums: MTLBuffer, counts: MTLBuffer) {
        let sums = device.buffer(Float.self, count: 3 * count), counts = device.buffer(UInt32.self, count: 2 * count)
        memset(sums.contents(), 0, sums.length)
        memset(counts.contents(), 0, counts.length)
        memset(weights.contents(), 0, weights.length)
        let pixels = cameras.map { $0.width * $0.height }.max() ?? 0
        let maps = device.buffer(Float.self, count: depth == nil ? 1 : Self.viewsPerDraw * pixels)
        for draw in Self.draws(cameras) {
            try autoreleasepool {
                let views = draw.map { cameras[$0] }, area = views[0].width * views[0].height
                var measured = [Bool](repeating: false, count: draw.count)
                if let depth {
                    for (b, i) in draw.enumerated() {
                        measured[b] = try depth(i, cameras[i], maps.pointer(Float.self) + b * area)
                    }
                }
                func weigh() throws -> MTLCommandBuffer {
                    let cb = try openLists(views)
                    if measured.contains(true) { try encodePlanes(cb, views: views) }
                    let s = raster.state
                    var p = IGSParams()
                    p.u(s.W); p.u(s.H); p.u((s.W + 15) / 16); p.u(s.totalTiles / s.B)
                    p.f(stop); p.f(HazeSplats.marginAbs); p.f(HazeSplats.marginRel); p.u(erode() ? 1 : 0)
                    measured.forEach { p.u($0 ? 1 : 0) }
                    p.pad(to: 16)
                    let e = cb.igsEncoder("haze weights")
                    setLists(e)
                    e.setBuffer(planes, offset: 0, index: 4)
                    e.setBuffer(maps, offset: 0, index: 5)
                    e.setBuffer(weights, offset: 0, index: 6)
                    e.setParams(p, index: 7)
                    e.dispatch(try device.pipeline("igs_haze_weights"), groups: s.totalTiles, threads: threads)
                    e.endEncoding()
                    return cb
                }
                try finish(try weigh())
                if overflowed(views.count) {
                    memset(weights.contents(), 0, weights.length)
                    try finish(try weigh())
                }
                let cb = device.queue.makeCommandBuffer()!
                var f = IGSParams()
                f.u(count); f.u(views.count); f.f(0.5)
                let c = cb.igsEncoder("haze fold")
                c.setBuffer(weights, offset: 0, index: 0)
                c.setBuffer(sums, offset: 0, index: 1)
                c.setBuffer(counts, offset: 0, index: 2)
                c.setParams(f, index: 3)
                c.dispatch(try device.pipeline("igs_haze_fold"), groups: (count + 255) / 256, threads: 256)
                c.endEncoding()
                try finish(cb)
            }
        }
        return (sums, counts)
    }

    /// A command buffer that makes the sorted tile lists of `cameras`.
    private func openLists(_ cameras: [InstantGSCamera]) throws -> MTLCommandBuffer {
        var scene = storage.sceneBuffers
        scene.degree = 0   // the colours are not looked at
        var settings = InstantGSRasterizer.DrawSettings(depthScale: 1)
        settings.nearPlane = 0.01
        settings.listsOnly = true
        return try raster.forward(scene: scene, cameras: cameras, settings: settings, keepOpen: true)!
    }

    /// Whether the pairs of the finished draw overflowed; the next one has the grown capacity.
    private func overflowed(_ views: Int) -> Bool {
        raster.state.pairSlot >= 0 && raster.replay.tracker(views: views).consumeRender(raster.state.pairSlot)
    }

    private func lists(_ cameras: [InstantGSCamera]) throws {
        try finish(try openLists(cameras))
        if overflowed(cameras.count) { try finish(try openLists(cameras)) }
    }

    private func setLists(_ e: MTLComputeCommandEncoder) {
        let s = raster.state
        e.setBuffer(s.buffer("ranges", bytes: s.totalTiles * 8), offset: 0, index: 0)
        e.setBuffer(s.buffer("point_list", bytes: Swift.max(s.pairCount, 1) * 4), offset: 0, index: 1)
        e.setBuffer(s.buffer("means2D_conic_opacity", bytes: s.B * count * 16), offset: 0, index: 2)
        e.setBuffer(s.buffer("rgb_opacity", bytes: s.B * count * 8), offset: 0, index: 3)
    }

    private func encodePlanes(_ cb: MTLCommandBuffer, views: [InstantGSCamera]) throws {
        var p = IGSParams()
        p.u(views.count); p.u(count)
        views.forEach { p.f(Float($0.width) / (2 * $0.tanFovX)) }
        p.pad(to: 10)
        views.forEach { p.f(Float($0.height) / (2 * $0.tanFovY)) }
        p.pad(to: 18)
        let e = cb.igsEncoder("haze depth planes")
        e.setBuffer(storage.xyz, offset: 0, index: 0)
        e.setBuffer(storage.scale, offset: 0, index: 1)
        e.setBuffer(storage.rotation, offset: 0, index: 2)
        e.setBuffer(device.buffer(views.flatMap(\.worldView)), offset: 0, index: 3)
        e.setParams(p, index: 4)
        e.setBuffer(planes, offset: 0, index: 5)
        e.dispatch(try device.pipeline("igs_haze_depth_plane"), groups: (views.count * count + 255) / 256, threads: 256)
        e.endEncoding()
    }

    private func finish(_ cb: MTLCommandBuffer) throws {
        device.commandErrors.watch(cb, "haze splats")
        cb.commit()
        cb.waitUntilCompleted()
        try device.commandErrors.check(cb)
    }
}
