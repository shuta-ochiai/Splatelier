// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// TSDF fusion of MVS depth maps (Curless & Levoy 1996). The mesh is extracted with
// `MarchingCubes.extract`. Voxels are allocated only in 8³ blocks near the surface: a two-level
// layout where a coarse dense grid (in blocks) holds pool indices, giving constant-time lookup from
// both GPU and CPU without hashing. Allocation runs on the CPU (blocks within ± truncation distance
// of depth pixels); fusion runs on the GPU (`tsdf_integrate`, 1 thread = 1 voxel scanning all
// frames).

import Foundation
import MLX
import MLXFast
import simd

public enum TSDFFusion {

    private static let integrateKernel = SlangCompiledKernel.required("tsdf_integrate")

    public struct Parameters: Sendable {
        /// Voxel edge length (m).
        public var voxelSize: Float
        /// Truncation distance (in voxels). Signed distance is stored only within this range in
        /// front of and behind the surface.
        public var truncationVoxels: Float
        /// Blocks are allocated within this many voxels of the depth pixels; nil: `truncationVoxels`.
        /// Below it, the observations keep the truncation's reach in the voxels there are, without the
        /// voxels a wide truncation would add far from any surface.
        public var allocationVoxels: Float?
        /// Cap on allocated voxels. If exceeded, voxelSize is enlarged and allocation redone
        /// (memory ≈ 12 B/voxel × 2).
        public var maxVoxels: Int
        /// Cap on coarse-grid (block) cells. voxelSize is also enlarged when the extent is too
        /// wide.
        public var maxBlockCells: Int
        /// Fraction trimmed from both ends of each axis when estimating the extent (keeps far
        /// outlier depths from bloating the grid).
        public var boundsQuantile: Float
        /// The box `boundsQuantile` leaves also cuts off real surface at the extremes of an axis: in a room
        /// its corners and edges, where the mesh then has a slit however well the views see them. When
        /// set, the blocks beyond that box which lie near the depth of at least this many views are
        /// allocated too (stray depths rarely agree, so they still get none). nil: none.
        public var minViewsBeyondBounds: Int?
        /// Voxels per dispatch (avoids long-running kernels).
        public var voxelsPerDispatch: Int
        /// Depth pixels farther than this (camera z, m) are not used to place the grid (far
        /// background would otherwise widen it and coarsen the voxels); they still take part in
        /// fusion where the grid reaches them.
        public var allocationMaxDepth: Float
        /// Behind the surface, an observation's weight falls linearly to 0 at -truncation, so the
        /// views that see a voxel deep behind their surface (the far side of a thin part) do not
        /// outvote those that see it just in front of theirs.
        public var behindFalloff: Bool
        /// Weight each observation by |cos| of the angle between its pixel ray and the depth
        /// map's normal there, at least `minViewCosine`: grazing views measure a stretched
        /// projective distance and have the noisiest depth.
        public var viewAngleWeight: Bool
        public var minViewCosine: Float
        /// Interpolate the depth bilinearly between the 4 nearest pixels unless they differ by more
        /// than `depthEdgeVoxels · voxelSize + depthEdgeRelative · depth` (a depth edge, where the
        /// nearest pixel is used). Also the edge test of `viewAngleWeight`'s normals.
        public var bilinearDepth: Bool
        public var depthEdgeVoxels: Float
        public var depthEdgeRelative: Float

        public init(voxelSize: Float = 0.005, truncationVoxels: Float = 4, allocationVoxels: Float? = nil,
                    maxVoxels: Int = 32_000_000, maxBlockCells: Int = 16_000_000,
                    boundsQuantile: Float = 0.005, minViewsBeyondBounds: Int? = nil,
                    voxelsPerDispatch: Int = 2_000_000,
                    allocationMaxDepth: Float = .infinity,
                    behindFalloff: Bool = false, viewAngleWeight: Bool = false, minViewCosine: Float = 0.1,
                    bilinearDepth: Bool = false, depthEdgeVoxels: Float = 2, depthEdgeRelative: Float = 0.01) {
            precondition(voxelSize > 0 && truncationVoxels > 0 && maxVoxels > 0 && maxBlockCells > 0)
            precondition((allocationVoxels ?? 1) > 0)
            precondition(boundsQuantile >= 0 && boundsQuantile < 0.5 && voxelsPerDispatch > 0)
            precondition((minViewsBeyondBounds ?? 1) > 0 && (minViewsBeyondBounds ?? 1) <= 255)
            precondition(allocationMaxDepth > 0)
            precondition(minViewCosine > 0 && minViewCosine <= 1 && depthEdgeVoxels >= 0 && depthEdgeRelative >= 0)
            self.behindFalloff = behindFalloff
            self.viewAngleWeight = viewAngleWeight
            self.minViewCosine = minViewCosine
            self.bilinearDepth = bilinearDepth
            self.depthEdgeVoxels = depthEdgeVoxels
            self.depthEdgeRelative = depthEdgeRelative
            self.voxelSize = voxelSize
            self.truncationVoxels = truncationVoxels
            self.allocationVoxels = allocationVoxels
            self.maxVoxels = maxVoxels
            self.maxBlockCells = maxBlockCells
            self.boundsQuantile = boundsQuantile
            self.minViewsBeyondBounds = minViewsBeyondBounds
            self.voxelsPerDispatch = voxelsPerDispatch
            self.allocationMaxDepth = allocationMaxDepth
        }
    }

    /// Fusion result. The center of voxel (i, j, k) is `origin + (i + 0.5, j + 0.5, k + 0.5) ·
    /// voxelSize`.
    public struct Volume: Sendable {
        public static let blockSide = 8
        public static let voxelsPerBlock = 512

        public let voxelSize: Float
        public let truncation: Float
        /// World coordinates of the corner of voxel (0, 0, 0).
        public let origin: SIMD3<Float>
        /// Coarse-grid block counts (x, y, z).
        public let blockDims: SIMD3<Int32>
        /// [bx*by*bz] (x fastest) → pool index; -1 if unallocated.
        public let blockIndex: [Int32]
        /// Pool index → block coordinates.
        public let blockCoords: [SIMD3<Int32>]
        /// [pool*512] normalized TSDF (-1..1). Positive = free space on the camera side, negative =
        /// behind the surface.
        public let tsdf: [Float]
        /// [pool*512] observation count (0 = unobserved).
        public let weight: [Float]
        /// [pool*512] r | g<<8 | b<<16.
        public let color: [UInt32]

        public var voxelCount: Int { tsdf.count }

        /// Storage location of a voxel coordinate. nil if unallocated.
        @inline(__always)
        public func slot(_ x: Int32, _ y: Int32, _ z: Int32) -> Int? {
            if x < 0 || y < 0 || z < 0 { return nil }
            let bx = x >> 3, by = y >> 3, bz = z >> 3
            if bx >= blockDims.x || by >= blockDims.y || bz >= blockDims.z { return nil }
            let cell = (Int(bz) * Int(blockDims.y) + Int(by)) * Int(blockDims.x) + Int(bx)
            let b = blockIndex[cell]
            if b < 0 { return nil }
            return Int(b) * 512 + Int(((z & 7) << 6) | ((y & 7) << 3) | (x & 7))
        }
    }

    /// Fuses a set of depth maps. nil if there are no valid pixels.
    public static func integrate(
        views: [CostVolumeMVS.DepthView],
        parameters: Parameters = Parameters(),
        log: (String) -> Void = { print($0) }
    ) -> Volume? {
        var views = views
        return integrate(releasing: &views, parameters: parameters, log: log)
    }

    /// `integrate` that empties `views` once they are on the GPU, so the CPU copy of the depth
    /// maps is freed during fusion when the caller holds no other.
    public static func integrate(
        releasing views: inout [CostVolumeMVS.DepthView],
        parameters: Parameters = Parameters(),
        log: (String) -> Void = { print($0) }
    ) -> Volume? {
        guard let allocation = allocate(views: views, parameters: parameters, log: log) else { return nil }
        let voxelSize = allocation.voxelSize
        let trunc = parameters.truncationVoxels * voxelSize
        let blockCount = allocation.blockCoords.count
        let voxelCount = blockCount * Volume.voxelsPerBlock
        log(String(format: "[TSDF] voxel %.4f m trunc %.4f m, grid %dx%dx%d blocks, %d blocks allocated (%d voxels, %.0f MB)",
                   voxelSize, trunc, allocation.dims.x, allocation.dims.y, allocation.dims.z,
                   blockCount, voxelCount, Double(voxelCount * 12) / (1024 * 1024)))
        guard blockCount > 0 else { return nil }

        let viewCount = views.count
        let frames = FrameBuffers(views: views)
        views = []
        let (tsdf, weight, color) = fuse(
            frames: frames, allocation: allocation, truncation: trunc, parameters: parameters)
        let observed = weight.lazy.filter { $0 > 0 }.count
        log(String(format: "[TSDF] integrated %d views, observed voxels %d/%d (%.1f%%)",
                   viewCount, observed, voxelCount, 100 * Double(observed) / Double(voxelCount)))
        return Volume(
            voxelSize: voxelSize, truncation: trunc, origin: allocation.origin,
            blockDims: allocation.dims, blockIndex: allocation.blockIndex,
            blockCoords: allocation.blockCoords, tsdf: tsdf, weight: weight, color: color)
    }

    /// Fuses the depth maps one slab of the grid at a time, so only a slab's voxels are held at
    /// once: the grid's block layers along z are grouped into slabs of at most `slabVoxels`
    /// voxels (at least one layer each), and `body` gets each slab's volume with the next block
    /// layer fused as well (marching cubes reads one voxel past a cube), the slab's offset in voxel
    /// z, and the slab voxel z at which its own cubes end. A slab volume's voxel coordinates start
    /// at its first layer (z offset by `voxelZOffset`) but its `origin` is the whole grid's, and
    /// fusion places the voxels by their global coordinates, so the slabs give exactly the TSDF of
    /// `integrate`. Returns the voxel size and the voxels allocated over all slabs; nil if there
    /// are no valid pixels.
    public static func integrateInSlabs(
        views: [CostVolumeMVS.DepthView],
        parameters: Parameters = Parameters(),
        slabVoxels: Int,
        log: (String) -> Void = { print($0) },
        body: (_ slab: Volume, _ voxelZOffset: Int32, _ ownedVoxelZ: Int32) -> Void
    ) -> (voxelSize: Float, voxels: Int)? {
        var views = views
        return integrateInSlabs(releasing: &views, parameters: parameters, slabVoxels: slabVoxels, log: log, body: body)
    }

    /// `integrateInSlabs` that empties `views` once they are on the GPU (see `integrate(releasing:)`).
    public static func integrateInSlabs(
        releasing views: inout [CostVolumeMVS.DepthView],
        parameters: Parameters = Parameters(),
        slabVoxels: Int,
        log: (String) -> Void = { print($0) },
        body: (_ slab: Volume, _ voxelZOffset: Int32, _ ownedVoxelZ: Int32) -> Void
    ) -> (voxelSize: Float, voxels: Int)? {
        precondition(slabVoxels > 0)
        guard let allocation = allocate(views: views, parameters: parameters, log: log) else { return nil }
        let voxelSize = allocation.voxelSize
        let trunc = parameters.truncationVoxels * voxelSize
        let blockCount = allocation.blockCoords.count
        guard blockCount > 0 else { return nil }
        // Blocks per z layer (blockCoords are ordered with z slowest).
        let layers = Int(allocation.dims.z)
        var layerStart = [Int](repeating: blockCount, count: layers + 1)
        for (i, c) in allocation.blockCoords.enumerated().reversed() { layerStart[Int(c.z)] = i }
        for z in stride(from: layers - 1, through: 0, by: -1) where layerStart[z] > layerStart[z + 1] {
            layerStart[z] = layerStart[z + 1]
        }
        let viewCount = views.count
        let frames = FrameBuffers(views: views)
        views = []
        let blocksPerSlab = Swift.max(1, slabVoxels / Volume.voxelsPerBlock)
        var z0 = 0
        var slabs = 0
        var observed = 0
        while z0 < layers {
            var z1 = z0 + 1
            while z1 < layers && layerStart[z1 + 1] - layerStart[z0] <= blocksPerSlab { z1 += 1 }
            let haloEnd = Swift.min(layers, z1 + 1)
            let blocks = Array(allocation.blockCoords[layerStart[z0] ..< layerStart[haloEnd]])
            defer { z0 = z1 }
            if layerStart[z1] == layerStart[z0] { continue }
            let dims = SIMD3<Int32>(allocation.dims.x, allocation.dims.y, Int32(haloEnd - z0))
            var blockIndex = [Int32](repeating: -1, count: Int(dims.x) * Int(dims.y) * Int(dims.z))
            let local = blocks.enumerated().map { i, c -> SIMD3<Int32> in
                let l = SIMD3<Int32>(c.x, c.y, c.z - Int32(z0))
                blockIndex[(Int(l.z) * Int(dims.y) + Int(l.y)) * Int(dims.x) + Int(l.x)] = Int32(i)
                return l
            }
            // Fused at the global block coordinates (the kernel only reads blockCoords).
            let sub = Allocation(voxelSize: voxelSize, origin: allocation.origin, dims: allocation.dims,
                                 blockIndex: [], blockCoords: blocks)
            let (tsdf, weight, color) = fuse(frames: frames, allocation: sub, truncation: trunc, parameters: parameters)
            observed += weight.prefix((layerStart[z1] - layerStart[z0]) * Volume.voxelsPerBlock).lazy.filter { $0 > 0 }.count
            body(Volume(voxelSize: voxelSize, truncation: trunc, origin: allocation.origin, blockDims: dims,
                        blockIndex: blockIndex, blockCoords: local, tsdf: tsdf, weight: weight, color: color),
                 Int32(z0 * Volume.blockSide), Int32((z1 - z0) * Volume.blockSide))
            slabs += 1
        }
        let voxelCount = blockCount * Volume.voxelsPerBlock
        log(String(format: "[TSDF] voxel %.4f m trunc %.4f m, grid %dx%dx%d blocks, %d blocks (%d voxels) in %d slabs "
                   + "of <= %d voxels; integrated %d views, observed %.1f%%",
                   voxelSize, trunc, allocation.dims.x, allocation.dims.y, allocation.dims.z, blockCount, voxelCount,
                   slabs, blocksPerSlab * Volume.voxelsPerBlock, viewCount,
                   100 * Double(observed) / Double(voxelCount)))
        return (voxelSize, voxelCount)
    }

    /// Runs `tsdf_integrate` over every voxel of `allocation`.
    static func fuse(
        frames: FrameBuffers, allocation: Allocation, truncation trunc: Float, parameters: Parameters
    ) -> (tsdf: [Float], weight: [Float], color: [UInt32]) {
        let voxelCount = allocation.blockCoords.count * Volume.voxelsPerBlock
        let coordsArr = allocation.blockCoordsArray()
        let paramsF = MLXArray(
            [allocation.voxelSize, trunc, allocation.origin.x, allocation.origin.y, allocation.origin.z,
             parameters.minViewCosine, parameters.depthEdgeVoxels * allocation.voxelSize, parameters.depthEdgeRelative],
            [8])
        let flags = Int32((parameters.behindFalloff ? 1 : 0) | (parameters.viewAngleWeight ? 2 : 0)
                          | (parameters.bilinearDepth ? 4 : 0))
        var tsdf: [Float] = []
        var weight: [Float] = []
        var color: [UInt32] = []
        tsdf.reserveCapacity(voxelCount)
        weight.reserveCapacity(voxelCount)
        color.reserveCapacity(voxelCount)
        var start = 0
        while start < voxelCount {
            let count = Swift.min(parameters.voxelsPerDispatch, voxelCount - start)
            let paramsI = MLXArray([Int32(start), Int32(count), Int32(frames.count), flags], [4])
            let out = integrateKernel(
                [coordsArr, frames.depth, frames.rgb, frames.viewmats, frames.intrinsics, frames.meta,
                 paramsF, paramsI],
                grid: (count, 1, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [[count], [count], [count]],
                outputDTypes: [.float32, .float32, .uint32]
            )
            eval(out[0], out[1], out[2])
            tsdf += out[0].hostValues(Float.self)
            weight += out[1].hostValues(Float.self)
            color += out[2].hostValues(UInt32.self)
            start += count
        }
        MLX.Memory.clearCache()
        return (tsdf, weight, color)
    }

    // MARK: - Allocation

    struct Allocation {
        let voxelSize: Float
        let origin: SIMD3<Float>
        let dims: SIMD3<Int32>
        let blockIndex: [Int32]
        let blockCoords: [SIMD3<Int32>]

        /// Block coordinates flattened for `tsdf_integrate` ([nBlocks*3]).
        func blockCoordsArray() -> MLXArray {
            var flat: [Int32] = []
            flat.reserveCapacity(blockCoords.count * 3)
            for c in blockCoords { flat += [c.x, c.y, c.z] }
            return MLXArray(flat, [flat.count])
        }
    }

    /// Allocates the 8³ blocks within ±`allocationVoxels` (`truncationVoxels` when nil) of the depth pixels,
    /// inside the box `boundsQuantile` leaves (and beyond it per `minViewsBeyondBounds`). If the grid or the
    /// voxel count exceeds its cap, voxels are enlarged and allocation redone (by the cube root for
    /// the grid, a volume; by a fitted power for the voxels, a band around the surface). nil if there
    /// are no valid depth pixels.
    static func allocate(
        views: [CostVolumeMVS.DepthView], parameters: Parameters, log: (String) -> Void
    ) -> Allocation? {
        let maxDepth = parameters.allocationMaxDepth
        guard let (lo, hi, outerLo, outerHi) = robustBounds(
            views: views, quantile: parameters.boundsQuantile, maxDepth: maxDepth) else {
            log("[TSDF] no valid depth pixels")
            return nil
        }
        var voxelSize = parameters.voxelSize
        // The voxel size is searched on every `step`-th pixel along both axes (~2M points: depth
        // pixels are far denser than 8³ blocks, so they mark nearly the same blocks), and the final
        // allocation redone at that size with every pixel.
        let pixels = views.reduce(0) { $0 + $1.width * $1.height }
        var step = Swift.max(1, Int((Double(pixels) / 2_000_000).squareRoot()))
        // Allocated voxels fall as a power of the voxel size (≈ s⁻² for a surface band, more where
        // sparse points each hold their own blocks); the exponent is refitted from the last two
        // passes at the same sampling.
        var exponent = 2.0
        var last: (size: Float, voxels: Int)?
        while true {
            let band = (parameters.allocationVoxels ?? parameters.truncationVoxels) * voxelSize
            let margin = band + 2 * voxelSize
            let origin = lo - SIMD3<Float>(repeating: margin)
            let blockWorld = voxelSize * Float(Volume.blockSide)
            let ext = (hi + SIMD3<Float>(repeating: margin)) - origin
            // Blocks per axis (capped at 2^20 to fit Int32; the cell-count cap is checked in
            // Double).
            let n = [ext.x, ext.y, ext.z].map { Swift.min(Swift.max(1, ($0 / blockWorld).rounded(.up)), Float(1 << 20)) }
            let cells = Double(n[0]) * Double(n[1]) * Double(n[2])
            if cells > Double(parameters.maxBlockCells) {
                let grow = Float(pow(cells / Double(parameters.maxBlockCells), 1.0 / 3.0)) * 1.01
                log(String(format: "[TSDF] grid %.0fx%.0fx%.0f blocks exceeds cap; voxel %.4f → %.4f m",
                           n[0], n[1], n[2], voxelSize, voxelSize * grow))
                voxelSize *= grow
                continue
            }
            // With `minViewsBeyondBounds`, whole blocks around that box out to the extremes of the depth
            // points, or as far as the cell cap allows: far strays must not widen the voxels.
            let inner = SIMD3<Float>(n[0], n[1], n[2])
            var before = SIMD3<Float>.zero, after = SIMD3<Float>.zero
            if parameters.minViewsBeyondBounds != nil {
                before = simd_max(((origin - outerLo + margin) / blockWorld).rounded(.up), .zero)
                after = simd_max(((outerHi + margin - origin) / blockWorld).rounded(.up) - inner, .zero)
                func cells(_ d: SIMD3<Float>) -> Double { Double(d.x) * Double(d.y) * Double(d.z) }
                while cells(before + inner + after) > Double(parameters.maxBlockCells) {
                    before = (before / 2).rounded(.down)
                    after = (after / 2).rounded(.down)
                }
            }
            let grid = BlockGrid(
                origin: origin - before * blockWorld, voxelSize: voxelSize, band: band,
                dims: SIMD3<Int32>(before + inner + after))
            let mark = markedCells(
                views: views, grid: grid, inner: (SIMD3<Int32>(before), SIMD3<Int32>(before + inner)),
                minViewsBeyond: parameters.minViewsBeyondBounds, maxDepth: maxDepth, step: step)
            let voxels = mark.lazy.filter { $0 }.count * Volume.voxelsPerBlock
            if voxels > parameters.maxVoxels {
                if let last, last.voxels > voxels, voxelSize > last.size {
                    exponent = Swift.min(3, Swift.max(1, Foundation.log(Double(last.voxels) / Double(voxels))
                                                        / Foundation.log(Double(voxelSize / last.size))))
                }
                last = (voxelSize, voxels)
                let grow = Float(pow(Double(voxels) / Double(parameters.maxVoxels), 1 / exponent)) * 1.01
                log(String(format: "[TSDF] %d voxels exceeds cap %d (every %d px); voxel %.4f → %.4f m",
                           voxels, parameters.maxVoxels, step, voxelSize, voxelSize * grow))
                voxelSize *= grow
                continue
            }
            if step > 1 {
                step = 1
                last = nil
                continue
            }
            return grid.allocation(mark: mark)
        }
    }

    /// The cells of `grid` near the `step`-th depth pixels of `views`: of any view within the `inner`
    /// cell range, of at least `minViewsBeyond` views outside it (nil: `inner` is the whole grid).
    static func markedCells(
        views: [CostVolumeMVS.DepthView], grid: BlockGrid, inner: (lo: SIMD3<Int32>, hi: SIMD3<Int32>),
        minViewsBeyond: Int?, maxDepth: Float, step: Int
    ) -> [Bool] {
        guard let minViewsBeyond else {
            var mark = [Bool](repeating: false, count: grid.cellCount)
            forEachWorldPoint(views: views, maxDepth: maxDepth, step: step) { p in
                grid.forEachCell(around: p) { mark[$0] = true }
            }
            return mark
        }
        // Per cell the views it still needs, and the last view counted (its index + 1).
        precondition(views.count < Int(UInt16.max))
        var needed = [UInt8](repeating: UInt8(minViewsBeyond), count: grid.cellCount)
        for z in inner.lo.z..<inner.hi.z {
            for y in inner.lo.y..<inner.hi.y {
                let row = (Int(z) * Int(grid.dims.y) + Int(y)) * Int(grid.dims.x)
                for x in inner.lo.x..<inner.hi.x { needed[row + Int(x)] = 1 }
            }
        }
        var last = [UInt16](repeating: 0, count: grid.cellCount)
        for (i, view) in views.enumerated() {
            let id = UInt16(i + 1)
            forEachWorldPoint(views: [view], maxDepth: maxDepth, step: step) { p in
                grid.forEachCell(around: p) { cell in
                    if needed[cell] == 0 || last[cell] == id { return }
                    last[cell] = id
                    needed[cell] -= 1
                }
            }
        }
        return needed.map { $0 == 0 }
    }

    /// Coarse grid of 8³ blocks and the blocks within ±`band` of a world point.
    struct BlockGrid {
        let origin: SIMD3<Float>
        let voxelSize: Float
        let band: Float
        let dims: SIMD3<Int32>

        var cellCount: Int { Int(dims.x) * Int(dims.y) * Int(dims.z) }
        private var invBlock: Float { 1 / (voxelSize * Float(Volume.blockSide)) }

        /// Calls `body` with each cell touched by a box of ±`band` around `p` (none if the box
        /// misses the grid on some axis: an outlier depth).
        func forEachCell(around p: SIMD3<Float>, _ body: (Int) -> Void) {
            let inv = invBlock
            func range(_ v: Float, _ o: Float, _ n: Int32) -> ClosedRange<Int>? {
                let lo = Int(((v - o - band) * inv).rounded(.down))
                let hi = Int(((v - o + band) * inv).rounded(.down))
                if hi < 0 || lo >= Int(n) { return nil }
                return Swift.max(lo, 0)...Swift.min(hi, Int(n) - 1)
            }
            guard let rx = range(p.x, origin.x, dims.x), let ry = range(p.y, origin.y, dims.y),
                  let rz = range(p.z, origin.z, dims.z) else { return }
            let (nx, ny) = (Int(dims.x), Int(dims.y))
            for z in rz {
                for y in ry {
                    let row = (z * ny + y) * nx
                    for x in rx { body(row + x) }
                }
            }
        }

        /// Pool indices of the marked cells (x fastest).
        func allocation(mark: [Bool]) -> Allocation {
            var blockIndex = [Int32](repeating: -1, count: cellCount)
            var coords: [SIMD3<Int32>] = []
            var cell = 0
            for z in 0..<dims.z {
                for y in 0..<dims.y {
                    for x in 0..<dims.x {
                        if mark[cell] {
                            blockIndex[cell] = Int32(coords.count)
                            coords.append(SIMD3<Int32>(x, y, z))
                        }
                        cell += 1
                    }
                }
            }
            return Allocation(
                voxelSize: voxelSize, origin: origin, dims: dims, blockIndex: blockIndex, blockCoords: coords)
        }
    }

    /// Depth / color / camera of all frames concatenated for `tsdf_integrate`.
    struct FrameBuffers {
        let depth: MLXArray        // [Σ H*W]
        let rgb: MLXArray          // [Σ H*W] r | g<<8 | b<<16
        let viewmats: MLXArray     // [F*16]
        let intrinsics: MLXArray   // [F*4]
        let meta: MLXArray         // [F*3] (W, H, pixel offset)
        let count: Int

        init(views: [CostVolumeMVS.DepthView]) {
            var viewmatFlat: [Float] = []
            var intrFlat: [Float] = []
            var meta: [Int32] = []
            let pixelTotal = views.reduce(0) { $0 + $1.width * $1.height }
            precondition(pixelTotal < Int(Int32.max), "depth maps too large for int32 offsets")
            var offset = 0
            for v in views {
                meta += [Int32(v.width), Int32(v.height), Int32(offset)]
                offset += v.width * v.height
                viewmatFlat += v.viewmat
                intrFlat += [v.intrinsics.fx, v.intrinsics.fy, v.intrinsics.cx, v.intrinsics.cy]
            }
            // Built on the GPU from per-view pieces, without a flat CPU copy of all frames: freed CPU
            // memory of that size would stay in the process's footprint (the allocator keeps it),
            // while the GPU's temporaries are returned once the cache is cleared.
            self.depth = FrameBuffers.concatenated(views.map { MLXArray($0.depth, [$0.depth.count]) })
            var packed: [UInt32] = []
            self.rgb = FrameBuffers.concatenated(views.map { v in
                let n = v.width * v.height
                packed.removeAll(keepingCapacity: true)
                packed.reserveCapacity(n)
                v.rgb.withUnsafeBufferPointer { p in
                    for i in 0..<n {
                        packed.append(UInt32(p[i * 3]) | (UInt32(p[i * 3 + 1]) << 8) | (UInt32(p[i * 3 + 2]) << 16))
                    }
                }
                return MLXArray(packed, [n])
            })
            self.viewmats = MLXArray(viewmatFlat, [viewmatFlat.count])
            self.intrinsics = MLXArray(intrFlat, [intrFlat.count])
            self.meta = MLXArray(meta, [meta.count])
            self.count = views.count
        }

        /// One array of `parts`, evaluated, with the parts' GPU memory returned.
        static func concatenated(_ parts: [MLXArray]) -> MLXArray {
            let whole = parts.count == 1 ? parts[0] : MLX.concatenated(parts)
            eval(whole)
            MLX.Memory.clearCache()
            return whole
        }
    }

    /// Per-axis quantile range of the world coordinates of valid depth pixels, and their whole range.
    /// Estimated on at most ~1M points (every `step`-th pixel along both axes).
    static func robustBounds(
        views: [CostVolumeMVS.DepthView], quantile: Float, maxDepth: Float = .infinity
    ) -> (lo: SIMD3<Float>, hi: SIMD3<Float>, outerLo: SIMD3<Float>, outerHi: SIMD3<Float>)? {
        let valid = views.reduce(0) { acc, v in acc + v.depth.lazy.filter { $0 > 0 && $0 <= maxDepth }.count }
        guard valid > 0 else { return nil }
        let step = Swift.max(1, Int((Double(valid) / 1_000_000).squareRoot().rounded(.up)))
        var xs: [Float] = [], ys: [Float] = [], zs: [Float] = []
        let cap = valid / (step * step) + views.count * 64
        xs.reserveCapacity(cap); ys.reserveCapacity(cap); zs.reserveCapacity(cap)
        forEachWorldPoint(views: views, maxDepth: maxDepth, step: step) { p in
            xs.append(p.x); ys.append(p.y); zs.append(p.z)
        }
        func range(_ a: inout [Float]) -> (Float, Float) {
            a.sort()
            let i = Int(Float(a.count - 1) * quantile)
            return (a[i], a[a.count - 1 - i])
        }
        let (x0, x1) = range(&xs), (y0, y1) = range(&ys), (z0, z1) = range(&zs)
        return (SIMD3(x0, y0, z0), SIMD3(x1, y1, z1), SIMD3(xs[0], ys[0], zs[0]),
                SIMD3(xs[xs.count - 1], ys[ys.count - 1], zs[zs.count - 1]))
    }

    /// Enumerates valid depth pixels (0 < z <= maxDepth) of all views in world coordinates (pixel
    /// center x + 0.5, P_w = Rᵀ (P_c - t)), every `step`-th pixel along both axes.
    static func forEachWorldPoint(
        views: [CostVolumeMVS.DepthView], maxDepth: Float = .infinity, step: Int = 1,
        _ body: (SIMD3<Float>) -> Void
    ) {
        for v in views {
            let vm = v.viewmat
            let intr = v.intrinsics
            v.depth.withUnsafeBufferPointer { d in
                for y in Swift.stride(from: step / 2, to: v.height, by: step) {
                    let ny = (Float(y) + 0.5 - intr.cy) / intr.fy
                    for x in Swift.stride(from: step / 2, to: v.width, by: step) {
                        let z = d[y * v.width + x]
                        if z <= 0 || z > maxDepth { continue }
                        let dx = (Float(x) + 0.5 - intr.cx) / intr.fx * z - vm[3]
                        let dy = ny * z - vm[7]
                        let dz = z - vm[11]
                        body(SIMD3(vm[0] * dx + vm[4] * dy + vm[8] * dz,
                                   vm[1] * dx + vm[5] * dy + vm[9] * dz,
                                   vm[2] * dx + vm[6] * dy + vm[10] * dz))
                    }
                }
            }
        }
    }
}
