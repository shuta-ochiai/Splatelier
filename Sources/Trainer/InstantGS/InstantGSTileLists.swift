// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Host side of igs_tile_lists.metal: the tiles' splat lists made by counting the pairs of each tile and sorting every
// tile's own list, in place of the radix sort of all pairs. The lists are the same.

import Foundation
import Metal

extension InstantGSRasterizer {
    /// Off: the radix sort of all pairs and the tie ranking of upstream's binning (igs_binning.metal), which draws of
    /// fewer than 512 tiles always use. train-capture: `IGS_TILE_LISTS=0`; the tests compare the two.
    nonisolated(unsafe) static var tileLists = ProcessInfo.processInfo.environment["IGS_TILE_LISTS"] != "0"

    /// kTileSortItems, kTileSortThreads, kTileShortThreads, kTileMergeThreads, kTilePlanThreads
    static let tileSortItems = 1024, tileSortThreads = 128, tileShortThreads = 32, tileMergeThreads = 256
    static let tilePlanThreads = 1024

    /// The tile sort's keys hold the depth key beside a place of ten bits, and every pass needs its whole threadgroup: a GPU
    /// that allows a pipeline fewer threads keeps the radix sort.
    func usesTileLists(packedBegin: Int) throws -> Bool {
        guard Self.tileLists, packedBegin >= 10 else { return false }
        return try Self.tileListThreads.allSatisfy { try dev.pipeline($0).maxTotalThreadsPerThreadgroup >= $1 }
    }

    private static let tileListThreads: KeyValuePairs = [
        "igs_tile_list_plan": tilePlanThreads, "igs_tile_list_merge": tileMergeThreads,
        "igs_tile_list_emit": tileSortThreads, "igs_tile_list_emit_large": tileSortThreads,
        "igs_tile_list_sort": tileSortThreads, "igs_tile_list_sort_chunk": tileSortThreads,
        "igs_tile_list_count_large": Int(largeSplatThreads), "igs_tile_list_sort_short": tileShortThreads,
    ]

    /// What the passes of a draw's tile lists share.
    struct TileListDraw {
        var points: Int, splats: Int, totalTiles: Int, gridX: Int, gridY: Int
        var compactBoxMult: Float
        var lastPixel: SIMD2<Float>
        var geometry: MTLBuffer, counter: MTLBuffer, splatList: MTLBuffer, tileCounts: MTLBuffer, ranges: MTLBuffer
        var arguments: MTLBuffer
        func params(capacity: Int, chunkCapacity: Int, largeBlocks: Int) -> IGSParams {
            var p = IGSParams()
            p.u(capacity); p.u(totalTiles); p.u(points); p.u(splats)
            p.f(compactBoxMult)
            p.u(gridX); p.u(gridY)
            p.f(lastPixel.x); p.f(lastPixel.y)
            p.u(largeBlocks); p.u(chunkCapacity)
            return p
        }
    }

    /// Behind the preprocess, which leaves the large splats to a walk of their own: their tiles are counted too.
    func encodeLargeSplatCounts(_ cb: MTLCommandBuffer, _ draw: TileListDraw) throws {
        let walk = cb.igsEncoder("large splat walk")
        walk.setBuffer(draw.splatList, offset: 0, index: 0)
        walk.setBuffer(draw.counter, offset: 0, index: 1)
        walk.setBuffer(draw.geometry, offset: 0, index: 2)
        walk.setParams(draw.params(capacity: 0, chunkCapacity: 0, largeBlocks: policy.largeSplatGridBlocks), index: 3)
        walk.setBuffer(draw.tileCounts, offset: 0, index: 4)
        walk.dispatch(try dev.pipeline("igs_tile_list_count_large"),
                      groups: Swift.max(1, Swift.min(policy.largeSplatGridBlocks, draw.splats)),
                      threads: Int(Self.largeSplatThreads))
        walk.endEncoding()
    }

    /// From the tiles' counts to `pointList`, the splat ids of every tile in its range: gives every tile its place, puts
    /// every pair there and sorts each tile's. `capacity`: the pairs the buffers hold; a draw with more gets empty lists,
    /// and `igs_publish_pair_count` sets the overflow flag.
    func encodeTileLists(_ cb: MTLCommandBuffer, _ draw: TileListDraw, capacity: Int, pairs: MTLBuffer, spare: MTLBuffer,
                         pointList: MTLBuffer) throws {
        // Only lists longer than a chunk are listed, and each of their chunks: at most two for every chunk's worth of
        // pairs, and a list for two chunks.
        let chunkCapacity = 3 * (capacity / Self.tileSortItems + 1)
        let chunks = state.buffer("tile_chunks", bytes: chunkCapacity * 8)
        let params = draw.params(capacity: capacity, chunkCapacity: chunkCapacity, largeBlocks: policy.largeSplatGridBlocks)
        let plan = cb.igsEncoder("tile list plan")
        plan.setBuffer(draw.tileCounts, offset: 0, index: 0)
        plan.setParams(params, index: 1)
        plan.setBuffer(draw.counter, offset: 0, index: 2)
        plan.setBuffer(draw.ranges, offset: 0, index: 3)
        plan.setBuffer(draw.arguments, offset: 0, index: 4)
        plan.setBuffer(chunks, offset: 0, index: 5)
        plan.dispatch(try dev.pipeline("igs_tile_list_plan"), groups: 1, threads: Self.tilePlanThreads)
        plan.endEncoding()
        let small = MTLSize(width: Self.tileSortThreads, height: 1, depth: 1)
        let emit = cb.igsEncoder("tile list emit")
        emit.setBuffer(draw.splatList, offset: 0, index: 0)
        emit.setBuffer(draw.counter, offset: 0, index: 1)
        emit.setBuffer(draw.geometry, offset: 0, index: 2)
        emit.setParams(params, index: 3)
        emit.setBuffer(draw.ranges, offset: 0, index: 4)
        emit.setBuffer(draw.tileCounts, offset: 0, index: 5)
        emit.setBuffer(pairs, offset: 0, index: 6)
        emit.setComputePipelineState(try dev.pipeline("igs_tile_list_emit"))
        emit.dispatchThreadgroups(indirectBuffer: draw.arguments, indirectBufferOffset: 0, threadsPerThreadgroup: small)
        emit.setComputePipelineState(try dev.pipeline("igs_tile_list_emit_large"))
        emit.dispatchThreadgroups(indirectBuffer: draw.arguments, indirectBufferOffset: 12, threadsPerThreadgroup: small)
        emit.endEncoding()
        let sort = cb.igsEncoder("tile list sort")
        sort.setBuffer(draw.ranges, offset: 0, index: 0)
        sort.setBuffer(pairs, offset: 0, index: 1)
        sort.setBuffer(pointList, offset: 0, index: 2)
        sort.dispatch(try dev.pipeline("igs_tile_list_sort_short"), groups: draw.totalTiles, threads: Self.tileShortThreads)
        sort.dispatch(try dev.pipeline("igs_tile_list_sort"), groups: draw.totalTiles, threads: Self.tileSortThreads)
        sort.setBuffer(chunks, offset: 0, index: 0)
        sort.setComputePipelineState(try dev.pipeline("igs_tile_list_sort_chunk"))
        sort.dispatchThreadgroups(indirectBuffer: draw.arguments, indirectBufferOffset: 24, threadsPerThreadgroup: small)
        sort.endEncoding()
        let merge = cb.igsEncoder("tile list merge")
        merge.setBuffer(chunks, offset: 0, index: 0)
        merge.setParams(params, index: 1)
        merge.setBuffer(pairs, offset: 0, index: 2)
        merge.setBuffer(spare, offset: 0, index: 3)
        merge.setBuffer(pointList, offset: 0, index: 4)
        merge.setComputePipelineState(try dev.pipeline("igs_tile_list_merge"))
        merge.dispatchThreadgroups(indirectBuffer: draw.arguments, indirectBufferOffset: 36,
                                   threadsPerThreadgroup: MTLSize(width: Self.tileMergeThreads, height: 1, depth: 1))
        merge.endEncoding()
    }
}
