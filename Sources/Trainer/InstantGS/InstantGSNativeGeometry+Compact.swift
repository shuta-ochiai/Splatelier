// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The native regularizer's views on compact data (igs_geometry_view.metal says what that is and why the result is the
// same): the same losses and gradients as `InstantGSNativeGeometry.encode`'s other form with fewer passes over less
// memory. One host wait per regularized view, for the pair counts of the view and of its multi-view neighbour.

import Foundation
import Metal

extension InstantGSNativeGeometry {
    func compileCompact() throws {
        for name in ["igs_gv_visible", "igs_gv_keys", "igs_gv_histogram", "igs_gv_scatter", "igs_gv_gradients",
                     "igs_gv_emit_32", "igs_gv_ranges_32", "igs_gv_backward_32", "igs_radix_histogram", "igs_radix_scatter",
                     "igs_mv_gray", "igs_geo_mvs_samples", "igs_geo_loss_depth", "igs_scan_blocks", "igs_scan_totals",
                     "igs_scan_add"] {
            _ = try dev.pipeline(name)
        }
        for composite in [true, false] {
            _ = try dev.pipeline("igs_gv_pack", constants: [20: composite])
            _ = try dev.pipeline("igs_gv_forward_32", constants: [20: composite, 22: !composite])
        }
        for name in ["igs_geo_loss_masks", "igs_geo_loss_centers", "igs_mv_marks", "igs_mv_pair", "igs_mv_apply"] {
            _ = try dev.pipeline(name, constants: [21: true])
        }
    }

    /// The buffers of the Gaussians of one view in order of depth (a view and its neighbour have one set each).
    private struct Ranked {
        var total, index, draws, nearest, frames, boxes, counts, starts: MTLBuffer
        /// The camera normals (nil: a neighbour).
        var normals: MTLBuffer?
    }

    private func ranked(_ n: Int, neighbour: Bool) -> Ranked {
        let set = neighbour ? "nb_" : ""
        func each(_ name: String, _ bytes: Int) -> MTLBuffer { perGaussian(set + name, n, bytes) }
        return Ranked(total: buffer(set + "total", bytes: 16), index: each("index", 4), draws: each("draws", 24),
                      nearest: each("nearest", 4), frames: each("frames", 48), boxes: each("boxes", 12),
                      counts: each("counts", 4), starts: each("starts", 4), normals: neighbour ? nil : each("normals", 6))
    }

    /// igs_geometry_view.metal's GVView. `rankBits`: known once the Gaussians in view are counted.
    private func parameters(_ v: View, n: Int, stride: Int, rankBits: Int = 0, entries: Int = 0) -> IGSParams {
        let tx = (v.width + tileSize - 1) / tileSize, ty = (v.height + tileSize - 1) / tileSize
        let layout = TileBinning.sortKeyLayout(numTiles: tx * ty)
        var p = IGSParams()
        p.u(n); p.u(v.width); p.u(v.height); p.u(tileSize)
        p.u(tx); p.u(ty); p.u(stride); p.u(stride / 2)
        p.u(v.width / stride); p.u(v.height / stride); p.u(layout.depthShift); p.u((1 << layout.depthBits) - 1)
        p.u(TileBinning.nearPlane.bitPattern); p.u(TileBinning.farPlane.bitPattern)
        p.u(rankBits); p.u((regularization.depth.bisectionIterations + 2) / 3)
        p.u(Int(regularization.depth.profile.rawValue)); p.u(entries)
        p.f(regularization.depth.nearPlane)
        for x in v.intrinsics { p.f(x) }
        for x in v.viewmat.prefix(12) { p.f(x) }
        return p
    }

    /// The command buffer being encoded, cut into one per kernel or stage under the profile (`split`).
    private final class Stages {
        let owner: InstantGSNativeGeometry
        let width: Int, counting: Bool
        var cb: MTLCommandBuffer, e: MTLComputeCommandEncoder
        init(_ owner: InstantGSNativeGeometry, _ label: String, width: Int, counting: Bool) {
            self.owner = owner
            self.width = width
            self.counting = counting
            cb = owner.dev.makeCommandBuffer()!
            cb.label = label
            e = owner.encoder(cb, label)
        }
        /// Between encoders (blits, the scan's and the sort's own ones).
        func apart(_ label: String, _ body: (MTLCommandBuffer) throws -> Void) rethrows {
            e.endEncoding()
            try body(cb)
            e = owner.encoder(cb, label)
        }
        /// Ends a kernel of `stage`; profile level 1 times the stages (at their last kernel: `last`), 2 the kernels.
        func split(_ stage: String, _ kernel: String, last: Bool = false) {
            guard owner.profileLevel >= 2 || (owner.profileLevel == 1 && last) else { return }
            finish(owner.profileLevel >= 2 ? kernel : stage)
            cb = owner.dev.makeCommandBuffer()!
            e = owner.encoder(cb, kernel)
        }
        func finish(_ stage: String? = nil) {
            e.endEncoding()
            owner.timeGPU(cb, rest: !counting, stage: stage, width: width)
            cb.commit()
        }
    }

    /// `encode` on compact data: one command buffer that orders and packs the Gaussians in view (of the view and of its
    /// neighbour), the wait for their counts, and one with the rest.
    func encodeCompact(storage: InstantGSStorage, views: [View], out: MTLBuffer) throws {
        let n = storage.count
        reserve(gaussians: n)
        while stats.count < views.count { stats.append(dev.device.makeBuffer(length: 32, options: .storageModeShared)!) }
        let weight = Float(regularization.every) / Float(views.count)
        for (k, v) in views.enumerated() {
            let neighbour = v.pair.map {
                View(viewmat: $0.viewmat, intrinsics: $0.intrinsics, width: $0.width, height: $0.height, mvs: nil, pair: $0)
            }
            let own = ranked(n, neighbour: false), other = neighbour.map { _ in ranked(n, neighbour: true) }
            let s = Stages(self, "geo order", width: v.width, counting: true)
            if k == 0 { s.apart("geo order") { zero($0, [(out, n * 48)]) } }
            if let neighbour, let other { try encodeOrder(s, storage, neighbour, other) }
            try encodeOrder(s, storage, v, own)
            s.finish(profileLevel == 1 ? "order" : profileLevel >= 2 ? "rest" : nil)
            let waitStart = ProcessInfo.processInfo.systemUptime
            s.cb.waitUntilCompleted()
            let waitEnd = ProcessInfo.processInfo.systemUptime
            try dev.commandErrors.check(s.cb)
            let countEnd = s.cb.gpuEndTime
            func counted(_ r: Ranked) -> (listed: Int, pairs: Int) {
                let t = r.total.pointer(UInt32.self)
                return (Int(t[0]), Int(t[1]))
            }
            let (listed, pairs) = counted(own)
            maxPairs = Swift.max(maxPairs, pairs)
            listedGaussians += listed
            allGaussians += n
            guard pairs > 0 else { continue }

            let r = Stages(self, "geo view", width: v.width, counting: false)
            r.cb.addCompletedHandler { [weak self] cb in
                guard let self else { return }
                self.gpuLock.lock()
                self.countWait.gpuIdle += Swift.max(0, cb.gpuStartTime - countEnd)
                self.gpuLock.unlock()
            }
            let stride = sampleStride(v.width, v.pair), samples = (v.width / stride) * (v.height / stride)
            let f = tileLists(v, listed: listed, pairs: pairs)
            var pair: (view: View, pair: Pair, ranked: Ranked, lists: TileLists, stride: Int, samples: Int)?
            if let p = v.pair, let neighbour, let other {
                let c = counted(other)
                if c.pairs > 0 {
                    let s = sampleStride(neighbour.width, p)
                    pair = (neighbour, p, other, tileLists(neighbour, listed: c.listed, pairs: c.pairs), s,
                            (neighbour.width / s) * (neighbour.height / s))
                }
            }
            sampleCapacity = Swift.max(sampleCapacity, samples, pair?.samples ?? 0)
            // Room for the pairs of the view and of its neighbour, one after the other.
            let needed = Swift.max(f.keyBytes, pair?.lists.keyBytes ?? 0)
            if needed > pairBytes { pairBytes = Swift.max(needed, pairBytes * 5 / 4) }
            let bytes = sampleCapacity * 4
            let maps = SampleMaps(depth: buffer("depth", bytes: bytes), normal: buffer("render_color", bytes: 3 * bytes),
                                  alpha: buffer("render_alpha", bytes: bytes), vDepth: buffer("v_depth", bytes: bytes),
                                  vNormal: buffer("v_render_color", bytes: 3 * bytes),
                                  vAlpha: buffer("v_render_alpha", bytes: bytes), perSample: true)
            let composite = Composite(maps: maps, slope: buffer("slope", bytes: bytes),
                                      lists: buffer("lists", bytes: 2 * bytes),
                                      entries: buffer("entries", bytes: Self.entriesPerSample * bytes))
            let keys = buffer("pairs", bytes: pairBytes), spare = buffer("pairs_spare", bytes: pairBytes)
            let sorted = try encodeTileLists(r, v, own, f, n: n, keys: keys, spare: spare, offsets: "tile_offsets")
            try encodeForward(r, v, own, f, n: n, sorted: sorted, offsets: "tile_offsets", stride: stride, depth: maps.depth,
                              composite: composite, marks: nil, stage: "forward")
            r.apart("geo losses") { zero($0, [(stats[k], 32)]) }
            try encodeLosses(r.e, v, maps, stats: stats[k], stride: stride, weight: weight)
            r.split("losses", "losses", last: true)
            if let q = pair {
                // The neighbour's surface where the terms can read it. Its tile lists may take the buffer that the
                // view's sort left free.
                let grays = try encodeGrays(r.e, v, q.pair), marks = buffer("nb_marks", bytes: bytes)
                r.apart("geo marks") { zero($0, [(marks, q.samples * 4)]) }
                r.e.setParams(Self.pairParams(v, q.pair, stride: stride, neighbourStride: q.stride, weight: weight), index: 0)
                for (i, b) in [maps.depth, maps.normal, grays.own, marks].enumerated() { r.e.setBuffer(b, offset: 0, index: 1 + i) }
                dispatch(r.e, try dev.pipeline("igs_mv_marks", constants: maps.constants),
                         (v.width / stride, v.height / stride), (8, 8))
                r.split("multi-view terms", "marks")
                let others = try encodeTileLists(r, q.view, q.ranked, q.lists, n: n, keys: sorted === keys ? spare : keys,
                                                 spare: buffer("nb_pairs", bytes: pairBytes), offsets: "nb_tile_offsets")
                try encodeForward(r, q.view, q.ranked, q.lists, n: n, sorted: others, offsets: "nb_tile_offsets",
                                  stride: q.stride, depth: buffer("nb_depth", bytes: bytes), composite: nil, marks: marks,
                                  stage: "neighbour depth")
                try encodeMultiView(r.e, v, q.pair, maps, grays: grays, stride: stride, weight: weight)
                r.split("multi-view terms", "multi-view terms", last: true)
            }
            try encodeBackward(r, storage, v, own, f, composite, sorted: sorted, offsets: "tile_offsets", stride: stride,
                               out: out)
            r.finish(profileLevel > 0 ? "rest" : nil)
            let committed = ProcessInfo.processInfo.systemUptime
            gpuLock.lock()
            countWait.blocked += waitEnd - waitStart
            countWait.wakeUp += Swift.max(0, waitEnd - countEnd)
            countWait.encode += committed - waitEnd
            countedViews += 1
            if profileLevel > 0 { profiledViews[v.width, default: 0] += 1 }
            gpuLock.unlock()
            lastCommand = r.cb
            lastGrid = (v.height / stride, v.width / stride, stride, stride / 2, v.width)
            if k == 0 {
                lastStats = stats[k]
                lastSamples = (v.height / stride) * (v.width / stride)
            }
        }
    }

    /// The Gaussians in view in order of depth, packed, with their number and the sum of their tile counts in `total`.
    private func encodeOrder(_ s: Stages, _ storage: InstantGSStorage, _ v: View, _ r: Ranked) throws {
        let n = storage.count, groups = (n + 255) / 256, words = (n + 31) / 32
        let p = parameters(v, n: n, stride: 1)
        let inView = buffer("in_view", bytes: (capacity + 31) / 32 * 4), inViewCounts = buffer("in_view_counts", bytes: (capacity + 31) / 32 * 4)
        let inViewStarts = buffer("in_view_starts", bytes: (capacity + 31) / 32 * 4)
        let depths = perGaussian("depth_keys", n, 4)
        let keys = perGaussian("order_keys", n, 8), spare = perGaussian("order_keys_spare", n, 8)
        let parameters = [storage.xyz, storage.rotation, storage.scale, storage.opacity]
        for (i, b) in parameters.enumerated() { s.e.setBuffer(b, offset: 0, index: i) }
        s.e.setParams(p, index: 4)
        for (i, b) in [inView, inViewCounts, depths].enumerated() { s.e.setBuffer(b, offset: 0, index: 5 + i) }
        s.e.dispatch(try dev.pipeline("igs_gv_visible"), groups: groups, threads: 256)
        s.split("order", "visible")
        try s.apart("geo keys") { try encodeScan($0, input: inViewCounts, output: inViewStarts, n: words) }
        for (i, b) in [inView, inViewStarts, depths].enumerated() { s.e.setBuffer(b, offset: 0, index: i) }
        s.e.setParams(p, index: 3)
        s.e.setBuffer(keys, offset: 0, index: 4)
        s.e.setBuffer(r.total, offset: 0, index: 5)
        s.e.dispatch(try dev.pipeline("igs_gv_keys"), groups: groups, threads: 256)
        var sorted = keys
        let tiles = ((v.width + tileSize - 1) / tileSize) * ((v.height + tileSize - 1) / tileSize)
        let bits = TileBinning.sortKeyLayout(numTiles: tiles).depthBits
        try s.apart("geo pack") {
            sorted = try encodeSort($0, keys: keys, spare: spare, cap: n, count: r.total, begin: 32, end: 32 + bits)
        }
        s.split("order", "depth order")
        s.e.setBuffer(sorted, offset: 0, index: 0)
        s.e.setBuffer(r.total, offset: 0, index: 1)
        s.e.setParams(p, index: 2)
        for (i, b) in parameters.enumerated() { s.e.setBuffer(b, offset: 0, index: 3 + i) }
        for (i, b) in [r.index, r.draws, r.nearest, r.frames, r.boxes, r.counts].enumerated() {
            s.e.setBuffer(b, offset: 0, index: 7 + i)
        }
        if let normals = r.normals { s.e.setBuffer(normals, offset: 0, index: 13) }
        s.e.dispatch(try dev.pipeline("igs_gv_pack", constants: [20: r.normals != nil]), groups: groups, threads: 256)
        s.split("order", "pack")
    }

    /// Entries of the samples' lists for the backward, on average per sample, that there is room for (a sample past it
    /// goes over its tile list again).
    private static let entriesPerSample = 64

    /// A view's outputs of the forward besides the depth.
    private struct Composite {
        var maps: SampleMaps
        var slope, lists, entries: MTLBuffer
    }

    /// The tile lists of a view's Gaussians in order: pairs of tile and rank, the tile above.
    private struct TileLists {
        var listed, pairs, tiles: Int
        var rankBits, tileBits: Int
        var wide: Bool
        var keyBytes: Int { pairs * (wide ? 8 : 4) }
        var suffix: String { wide ? "_64" : "_32" }
    }

    private func tileLists(_ v: View, listed: Int, pairs: Int) -> TileLists {
        func bits(_ values: Int) -> Int { values <= 1 ? 1 : Int.bitWidth - (values - 1).leadingZeroBitCount }
        let tiles = ((v.width + tileSize - 1) / tileSize) * ((v.height + tileSize - 1) / tileSize)
        // Tiles 0 ..< tiles and one past them.
        let rankBits = bits(listed), tileBits = bits(tiles + 1)
        return TileLists(listed: listed, pairs: pairs, tiles: tiles, rankBits: rankBits, tileBits: tileBits,
                         wide: wideKeys || rankBits + tileBits > 32)
    }

    /// Emits and sorts the pairs and finds the tiles' ranges (into the buffer called `offsets`); returns the one of
    /// `keys` and `spare` that has the sorted pairs.
    private func encodeTileLists(_ s: Stages, _ v: View, _ r: Ranked, _ l: TileLists, n: Int, keys: MTLBuffer,
                                 spare: MTLBuffer, offsets: String) throws -> MTLBuffer {
        let p = parameters(v, n: n, stride: 1, rankBits: l.rankBits)
        try s.apart("geo emit") { try encodeScan($0, input: r.counts, output: r.starts, n: l.listed) }
        for (i, b) in [r.draws, r.boxes, r.counts, r.starts].enumerated() { s.e.setBuffer(b, offset: 0, index: i) }
        s.e.setParams(p, index: 4)
        s.e.setU32(UInt32(l.listed), index: 5)
        s.e.setBuffer(keys, offset: 0, index: 6)
        s.e.dispatch(try dev.pipeline("igs_gv_emit" + l.suffix), groups: (l.listed + 255) / 256, threads: 256)
        s.split("tile lists", "emit pairs")
        var sorted = keys
        try s.apart("geo ranges") {
            sorted = l.wide
                ? try encodeSort($0, keys: keys, spare: spare, cap: l.pairs, count: r.total, countOffset: 4, begin: l.rankBits,
                                 end: l.rankBits + l.tileBits)
                : try encodeSort32($0, keys: keys, spare: spare, count: l.pairs, begin: l.rankBits,
                                   end: l.rankBits + l.tileBits)
        }
        s.split("tile lists", "sort pairs")
        s.e.setBuffer(sorted, offset: 0, index: 0)
        s.e.setParams(p, index: 1)
        s.e.setU32(UInt32(l.pairs), index: 2)
        s.e.setBuffer(buffer(offsets, bytes: (l.tiles + 1) * 4), offset: 0, index: 3)
        s.e.dispatch(try dev.pipeline("igs_gv_ranges" + l.suffix), groups: (l.tiles + 128) / 128, threads: 128)
        s.split("tile lists", "tile ranges", last: true)
        return sorted
    }

    /// The walk over a view's tile lists: its surface depth at the samples (those with a mark, given `marks`) and, with
    /// `composite`, the rest.
    private func encodeForward(_ s: Stages, _ v: View, _ r: Ranked, _ l: TileLists, n: Int, sorted: MTLBuffer,
                               offsets: String, stride: Int, depth: MTLBuffer, composite: Composite?, marks: MTLBuffer?,
                               stage: String) throws {
        let samples = (v.width / stride) * (v.height / stride)
        s.e.setParams(parameters(v, n: n, stride: stride, rankBits: l.rankBits, entries: samples * Self.entriesPerSample),
                      index: 0)
        for (i, b) in [sorted, buffer(offsets, bytes: 4), r.draws, r.nearest, r.frames, depth].enumerated() {
            s.e.setBuffer(b, offset: 0, index: 1 + i)
        }
        s.e.setBuffer(sampleCounters, offset: (countedViews % Self.countedSteps) * 16, index: 7)
        if let c = composite, let normals = r.normals {
            for (i, b) in [normals, c.slope, c.maps.normal, c.maps.alpha, c.lists, c.entries].enumerated() {
                s.e.setBuffer(b, offset: 0, index: 8 + i)
            }
        }
        if let marks { s.e.setBuffer(marks, offset: 0, index: 14) }
        s.e.dispatch(try dev.pipeline("igs_gv_forward" + l.suffix, constants: [20: composite != nil, 22: marks != nil]),
                     groups: samples, threads: 32)
        searchedSamples += samples
        s.split(stage, stage, last: true)
    }

    private func encodeBackward(_ s: Stages, _ storage: InstantGSStorage, _ v: View, _ r: Ranked, _ l: TileLists,
                                _ c: Composite, sorted: MTLBuffer, offsets: String, stride: Int, out: MTLBuffer) throws {
        let sums = perGaussian("sums", storage.count, 88), samples = (v.width / stride) * (v.height / stride)
        let p = parameters(v, n: storage.count, stride: stride, rankBits: l.rankBits, entries: samples * Self.entriesPerSample)
        s.apart("geo backward") { zero($0, [(sums, l.listed * 88)]) }
        s.e.setParams(p, index: 0)
        let m = c.maps
        for (i, b) in [sorted, buffer(offsets, bytes: 4), r.draws, r.nearest, r.frames, m.depth, c.slope, r.normals!, m.normal,
                       m.alpha, c.lists, c.entries, m.vDepth, m.vNormal, m.vAlpha, sums].enumerated() {
            s.e.setBuffer(b, offset: 0, index: 1 + i)
        }
        s.e.dispatch(try dev.pipeline("igs_gv_backward" + l.suffix), groups: samples, threads: 32)
        s.split("backward", "sample backward")
        s.e.setBuffer(sums, offset: 0, index: 0)
        s.e.setBuffer(r.index, offset: 0, index: 1)
        s.e.setParams(p, index: 2)
        s.e.setU32(UInt32(l.listed), index: 3)
        for (i, b) in [storage.xyz, storage.rotation, storage.scale, storage.opacity, out].enumerated() {
            s.e.setBuffer(b, offset: 0, index: 4 + i)
        }
        s.e.dispatch(try dev.pipeline("igs_gv_gradients"), groups: (l.listed + 255) / 256, threads: 256)
        s.split("backward", "Gaussian backward", last: true)
    }

    /// `encodeSort` on 32-bit keys whose number the host knows, in digits of about the same size.
    private func encodeSort32(_ cb: MTLCommandBuffer, keys: MTLBuffer, spare: MTLBuffer, count: Int, begin: Int,
                              end: Int) throws -> MTLBuffer {
        let blocks = (count + 4095) / 4096, passes = (end - begin + 7) / 8
        let hist = buffer("radix_hist", bytes: blocks * 256 * 4), offsets = buffer("radix_offsets", bytes: blocks * 256 * 4)
        var src = keys, dst = spare, shift = begin
        for pass in 0..<passes {
            let bits = (end - shift + passes - pass - 1) / (passes - pass)
            var p = IGSParams()
            p.u(count); p.u(shift); p.u(bits); p.u(blocks)
            let e = encoder(cb, "geo sort.histogram")
            e.setBuffer(src, offset: 0, index: 0)
            e.setParams(p, index: 1)
            e.setBuffer(hist, offset: 0, index: 2)
            e.dispatch(try dev.pipeline("igs_gv_histogram"), groups: blocks, threads: 256)
            e.endEncoding()
            try encodeScan(cb, input: hist, output: offsets, n: blocks << bits)
            let e2 = encoder(cb, "geo sort.scatter")
            e2.setBuffer(src, offset: 0, index: 0)
            e2.setParams(p, index: 1)
            e2.setBuffer(offsets, offset: 0, index: 2)
            e2.setBuffer(dst, offset: 0, index: 3)
            e2.dispatch(try dev.pipeline("igs_gv_scatter"), groups: blocks, threads: 256)
            e2.endEncoding()
            swap(&src, &dst)
            shift += bits
        }
        return src
    }
}
