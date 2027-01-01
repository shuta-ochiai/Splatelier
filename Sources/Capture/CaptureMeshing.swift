// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Builds a vertex-colored mesh via depth maps → TSDF fusion → Marching Cubes, from either the trained
// Gaussians (their surface depth; flat where training used the geometric regularization) or a
// capture's geometry (`CaptureGeometry`: intake → BA → MVS, shared with training: the same depth as
// the MVS point cloud that seeds training).

import Foundation
import MLX
import Trainer

public enum CaptureMeshing {

    public struct Parameters: Sendable {
        public var tsdf: TSDFFusion.Parameters
        /// Observations required to emit a surface (all 8 cube corners). Too few produces spurious
        /// surfaces where observations are thin.
        public var minWeight: Float
        /// `minWeight` is the threshold with the depth of every camera; with that of a share of them it
        /// falls by the same share (`minWeight(views:of:)`), so rendering fewer views does not drop
        /// the surfaces only a few of them see.
        public var minWeightFollowsViews: Bool
        /// Drop connected components (floating fragments) with fewer triangles than this. 0
        /// disables.
        public var minComponentTriangles: Int
        /// nil: the voxel is `tsdf.voxelSize`. Otherwise it follows the depth maps' resolution at the
        /// capture's distance (`AdaptiveVoxel`), and `tsdf.voxelSize` is ignored.
        public var adaptiveVoxel: AdaptiveVoxel?
        /// When set, `minComponentTriangles` is the count at this voxel size and scales with the
        /// actual voxel's area, so the fragments dropped keep the same size in the world as the
        /// voxels shrink (a piece of a given area has (reference / voxel)² times the triangles).
        public var componentReferenceVoxel: Float?
        /// 0: the whole grid is fused, then meshed (`tsdf.maxVoxels` bounds the memory it holds).
        /// Otherwise the grid is fused and meshed slab by slab (`TSDFFusion.integrateInSlabs`), so
        /// at most this many voxels are held at once, and `tsdf.maxVoxels` only bounds the total
        /// work (fusion and marching cubes time, and the mesh's size).
        public var slabVoxels: Int
        /// nil: the marching-cubes mesh as is. Otherwise it is simplified by quadric edge collapse
        /// (`TriangleMesh.decimate`) within `decimationVoxels` × the voxel size of the surface,
        /// keeping edges whose ends differ in color by more than `decimationColorDifference`.
        public var decimationVoxels: Float?
        public var decimationColorDifference: Float
        /// nil: no denoising. Otherwise the mesh is denoised by bilateral normal filtering
        /// (`TriangleMesh.smoothed`, spatial range one voxel) before decimation, moving no vertex
        /// farther than `smoothingVoxels` × the voxel size.
        public var smoothingVoxels: Float?
        /// The normal range of that filter (see `TriangleMesh.SmoothingParameters.rangeSigma`).
        public var smoothingRange: Float
        /// nil: the denoising is measured in voxels, as above. Otherwise in the footprint of this many
        /// depth pixels at the median depth (within `adaptiveVoxel`'s range, never below the voxel; needs
        /// `adaptiveVoxel`), so a finer voxel, or one the voxel cap widened, leaves its reach in the world
        /// where it was: the spatial range is that length, no vertex moves farther than `smoothingVoxels`
        /// × that length, and the passes multiply by (length / voxel)^`smoothingPassPower`.
        public var smoothingPixels: Float?
        /// How the denoising's passes grow with `smoothingPixels`' length in voxels. A pass reaches one
        /// ring of faces, about a voxel wide, and repeated passes spread like a diffusion, so 2 keeps the
        /// reach; 0 keeps the number of passes.
        public var smoothingPassPower: Float
        /// nil: the simplification is measured in voxels. Otherwise in the footprint of this many depth
        /// pixels, as `smoothingPixels`: within `decimationVoxels` × that length.
        public var decimationPixels: Float?
        /// The mesh is also simplified before the denoising (same bound), not only after it: with a voxel
        /// finer than `decimationPixels`' length that leaves the denoising about as many triangles as a
        /// voxel of that length gives it, so its passes reach as far without multiplying
        /// (`smoothingPassPower` 0) and cost as little.
        public var decimationBeforeSmoothing: Bool

        public init(
            tsdf: TSDFFusion.Parameters = TSDFFusion.Parameters(),
            minWeight: Float = 3,
            minWeightFollowsViews: Bool = false,
            minComponentTriangles: Int = 200,
            adaptiveVoxel: AdaptiveVoxel? = nil,
            componentReferenceVoxel: Float? = nil,
            slabVoxels: Int = 0,
            decimationVoxels: Float? = nil,
            decimationColorDifference: Float = 0.06,
            smoothingVoxels: Float? = nil,
            smoothingRange: Float = 0.35,
            smoothingPixels: Float? = nil,
            smoothingPassPower: Float = 2,
            decimationPixels: Float? = nil,
            decimationBeforeSmoothing: Bool = false
        ) {
            precondition(minWeight > 0 && minComponentTriangles >= 0 && slabVoxels >= 0)
            precondition(componentReferenceVoxel.map { $0 > 0 } ?? true)
            precondition((smoothingPixels ?? 1) > 0 && smoothingPassPower >= 0 && (decimationPixels ?? 1) > 0)
            self.tsdf = tsdf
            self.minWeight = minWeight
            self.minWeightFollowsViews = minWeightFollowsViews
            self.minComponentTriangles = minComponentTriangles
            self.adaptiveVoxel = adaptiveVoxel
            self.componentReferenceVoxel = componentReferenceVoxel
            self.slabVoxels = slabVoxels
            self.decimationVoxels = decimationVoxels
            self.decimationColorDifference = decimationColorDifference
            self.smoothingVoxels = smoothingVoxels
            self.smoothingRange = smoothingRange
            self.smoothingPixels = smoothingPixels
            self.smoothingPassPower = smoothingPassPower
            self.decimationPixels = decimationPixels
            self.decimationBeforeSmoothing = decimationBeforeSmoothing
        }

        /// The observation threshold with depth from `views` of `cameras` cameras: rounded, since
        /// observations are counted, and at least 2, since one view alone confirms nothing.
        public func minWeight(views: Int, of cameras: Int) -> Float {
            guard minWeightFollowsViews, views < cameras else { return minWeight }
            return Swift.max(Swift.min(2, minWeight), (minWeight * Float(views) / Float(cameras)).rounded())
        }

        /// The fragment threshold at `voxelSize`.
        func minComponentTriangles(voxelSize: Float) -> Int {
            guard let ref = componentReferenceVoxel else { return minComponentTriangles }
            let scale = Double(ref / voxelSize)
            return Int((Double(minComponentTriangles) * scale * scale).rounded())
        }
    }

    /// A voxel edge set from the depth maps: `pixels` × the median pixel footprint (depth / focal
    /// length, the surface a depth pixel covers at its distance), clamped to `minSize`...`maxSize`.
    /// A close-up capture of a small object then gets voxels as fine as its depth resolution, where
    /// a fixed size wastes most of it; a room keeps `maxSize`. The voxel cap
    /// (`TSDFFusion.Parameters.maxVoxels`) still widens it when the grid would not fit.
    public struct AdaptiveVoxel: Sendable {
        public var pixels: Float
        public var minSize: Float
        public var maxSize: Float

        public init(pixels: Float = 2, minSize: Float = 0.001, maxSize: Float = 0.005) {
            precondition(pixels > 0 && minSize > 0 && maxSize >= minSize)
            self.pixels = pixels
            self.minSize = minSize
            self.maxSize = maxSize
        }

        public func voxelSize(pixelFootprint: Float) -> Float {
            Swift.min(maxSize, Swift.max(minSize, pixels * pixelFootprint))
        }
    }

    /// Median over the valid depth pixels (at most ~1M sampled) of depth / focal length: the size of
    /// a pixel on the surface it sees. Pixels farther than `maxDepth` are left out.
    public static func medianPixelFootprint(
        _ views: [CostVolumeMVS.DepthView], maxDepth: Float = .infinity
    ) -> Float? {
        let total = views.reduce(0) { $0 + $1.depth.count }
        let stride = Swift.max(1, total / 1_000_000)
        var samples: [Float] = []
        samples.reserveCapacity(total / stride + 1)
        var k = 0
        for v in views {
            let invF = 2 / (v.intrinsics.fx + v.intrinsics.fy)
            for d in v.depth {
                if k % stride == 0 && d > 0 && d <= maxDepth { samples.append(d * invF) }
                k += 1
            }
        }
        guard !samples.isEmpty else { return nil }
        samples.sort()
        return samples[samples.count / 2]
    }

    /// Builds a mesh from trained Gaussians: each camera's surface depth (where the Gaussians'
    /// transmittance reaches 0.5, `GaussianOpacityField.surfaceDepthViews`, by default the
    /// stochastic solid the geometric regularization trains) fused as a TSDF. The grid is placed
    /// from depths within `depthClipFactor` × the median depth (far background would coarsen the
    /// voxels; 0 = no limit). nil if no surface remains. `finish` goes on the colours of the finished mesh: before it,
    /// the added contrast would keep more edges from the simplification (`decimationColorDifference`).
    public static func reconstruct(
        model: GaussianModel, cameras: [Camera], shDegree: Int, finish: ToneFinish? = nil,
        parameters: Parameters = Parameters(),
        depth: GaussianOpacityField.DepthParameters = .init(profile: .stochasticSolid),
        depthClipFactor: Float = 2.5,
        progress: MeshingReporter? = nil,
        log: (String) -> Void = { print($0) }
    ) throws -> TriangleMesh? {
        try GPUStage.run("mesh", log: log) {
            progress?.started()
            var views = try GaussianOpacityField.surfaceDepthViews(
                model: model, cameras: cameras, shDegree: shDegree, parameters: depth, onView: progress.map { p in { p.measured($0) } }, log: log)
            var parameters = parameters
            parameters.minWeight = parameters.minWeight(views: views.count, of: cameras.count)
            var built = try mesh(releasingSurfaceDepth: &views, parameters: parameters, depthClipFactor: depthClipFactor, progress: progress, log: log)
            if let finish { built?.apply(finish) }
            if let progress, let built { progress.finished(built) }
            return built
        }
    }

    /// The mesh of `reconstruct(model:…)` from surface depth maps rendered already.
    public static func mesh(
        fromSurfaceDepth views: [CostVolumeMVS.DepthView],
        parameters: Parameters = Parameters(),
        depthClipFactor: Float = 2.5,
        log: (String) -> Void = { print($0) }
    ) throws -> TriangleMesh? {
        var views = views
        return try mesh(releasingSurfaceDepth: &views, parameters: parameters, depthClipFactor: depthClipFactor, log: log)
    }

    /// `mesh(fromSurfaceDepth:…)` that empties `views` once fusion has them on the GPU, so the
    /// CPU copy of the depth maps (the mesh step's largest data) is freed during fusion when the
    /// caller holds no other.
    public static func mesh(
        releasingSurfaceDepth views: inout [CostVolumeMVS.DepthView],
        parameters: Parameters = Parameters(),
        depthClipFactor: Float = 2.5,
        progress: MeshingReporter? = nil,
        log: (String) -> Void = { print($0) }
    ) throws -> TriangleMesh? {
        var parameters = parameters
        if depthClipFactor > 0, let median = GaussianOpacityField.medianDepth(views) {
            parameters.tsdf.allocationMaxDepth = depthClipFactor * median
        }
        return try mesh(releasingDepthViews: &views, parameters: parameters, progress: progress, log: log)
    }

    /// Builds a mesh from a capture's geometry. nil if MVS produced no depth / no surface remains.
    public static func reconstruct(
        geometry: CaptureGeometry,
        parameters: Parameters = Parameters(),
        log: (String) -> Void = { print($0) }
    ) throws -> TriangleMesh? {
        try GPUStage.run("mesh", log: log) {
            var views: [CostVolumeMVS.DepthView]
            do {
                views = try geometry.depthViews()
            } catch {
                log("[mesh] could not read the MVS depth maps: \(error)")
                return nil
            }
            return try mesh(releasingDepthViews: &views, parameters: parameters, log: log)
        }
    }

    /// Builds a mesh from depth maps (TSDF fusion → Marching Cubes → fragment removal).
    public static func mesh(
        fromDepthViews views: [CostVolumeMVS.DepthView],
        parameters: Parameters = Parameters(),
        log: (String) -> Void = { print($0) }
    ) throws -> TriangleMesh? {
        var views = views
        return try mesh(releasingDepthViews: &views, parameters: parameters, log: log)
    }

    /// `mesh(fromDepthViews:…)` that empties `views` once fusion has them on the GPU, and frees
    /// the TSDF volume after marching cubes, before the mesh is cleaned up.
    static func mesh(
        releasingDepthViews views: inout [CostVolumeMVS.DepthView],
        parameters: Parameters,
        progress: MeshingReporter? = nil,
        log: (String) -> Void
    ) throws -> TriangleMesh? {
        guard !views.isEmpty else {
            log("[mesh] no depth maps")
            return nil
        }
        let t0 = Date()
        let (tsdf, pixelFootprint) = fusionParameters(for: views, parameters: parameters, log: log)
        var mesh: TriangleMesh
        let voxelSize: Float
        let t1: Date
        if parameters.slabVoxels > 0 {
            // Fusion and marching cubes alternate per slab; the TSDF time below includes both.
            var builder = MarchingCubes.SlabMeshBuilder()
            guard let fused = TSDFFusion.integrateInSlabs(
                releasing: &views, parameters: tsdf, slabVoxels: parameters.slabVoxels, log: log,
                body: { slab, offset, owned in
                    builder.add(volume: slab, minWeight: parameters.minWeight, voxelZOffset: offset, ownedVoxelZ: owned)
                    progress?.built(builder, end: slab.origin.z + Float(offset + owned) * slab.voxelSize)
                }) else { return nil }
            progress?.built(builder, end: .greatestFiniteMagnitude)
            t1 = Date()
            mesh = builder.finish()
            voxelSize = fused.voxelSize
        } else {
            guard let volume = TSDFFusion.integrate(releasing: &views, parameters: tsdf, log: log) else {
                return nil
            }
            t1 = Date()
            mesh = MarchingCubes.extract(volume: volume, minWeight: parameters.minWeight)
            voxelSize = volume.voxelSize
        }
        try GPUStage.check()
        let rawTriangles = mesh.triangleCount
        let minComponent = parameters.minComponentTriangles(voxelSize: voxelSize)
        mesh = mesh.removingSmallComponents(minTriangles: minComponent)
        log(String(format:
            "[mesh] %d vertices, %d triangles (marching cubes %d, dropped %d in components < %d tris; "
            + "at least %.0f observations); TSDF %.2fs, extract %.2fs",
            mesh.vertexCount, mesh.triangleCount, rawTriangles,
            rawTriangles - mesh.triangleCount, minComponent, parameters.minWeight.rounded(.up),
            t1.timeIntervalSince(t0), Date().timeIntervalSince(t1)))
        denoiseAndDecimate(&mesh, voxelSize: voxelSize, pixelFootprint: pixelFootprint, parameters: parameters, log: log)
        return mesh.triangleCount > 0 ? mesh : nil
    }

    /// `parameters.tsdf` with the voxel size of `adaptiveVoxel`, when set, taken from the depth maps, and
    /// the depth pixel footprint it was taken from.
    private static func fusionParameters(
        for views: [CostVolumeMVS.DepthView], parameters: Parameters, log: (String) -> Void
    ) -> (tsdf: TSDFFusion.Parameters, pixelFootprint: Float?) {
        var tsdf = parameters.tsdf
        var pixelFootprint: Float?
        if let adaptive = parameters.adaptiveVoxel,
           let footprint = medianPixelFootprint(views, maxDepth: tsdf.allocationMaxDepth) {
            tsdf.voxelSize = adaptive.voxelSize(pixelFootprint: footprint)
            pixelFootprint = footprint
            log(String(format: "[mesh] depth pixel footprint %.2f mm at the median → voxel %.2f mm (%.1f px, %.1f-%.1f mm)",
                       footprint * 1000, tsdf.voxelSize * 1000, adaptive.pixels,
                       adaptive.minSize * 1000, adaptive.maxSize * 1000))
        }
        return (tsdf, pixelFootprint)
    }

    /// The length `pixels` depth pixels cover (`Parameters.smoothingPixels`, `decimationPixels`), the voxel
    /// without them.
    static func postProcessingLength(
        pixels: Float?, voxelSize: Float, pixelFootprint: Float?, adaptive: AdaptiveVoxel?
    ) -> Float {
        guard let pixels, let pixelFootprint, let adaptive else { return voxelSize }
        return Swift.max(voxelSize, AdaptiveVoxel(pixels: pixels, minSize: adaptive.minSize, maxSize: adaptive.maxSize)
            .voxelSize(pixelFootprint: pixelFootprint))
    }

    /// The optional passes over the extracted mesh: denoising (`smoothingVoxels`), then
    /// simplification (`decimationVoxels`; also before the denoising with
    /// `decimationBeforeSmoothing`). `pixelFootprint` is the depth pixel the voxel was sized from.
    static func denoiseAndDecimate(
        _ mesh: inout TriangleMesh, voxelSize: Float, pixelFootprint: Float?, parameters: Parameters,
        log: (String) -> Void
    ) {
        func decimate() {
            guard let voxels = parameters.decimationVoxels, mesh.triangleCount > 0 else { return }
            let t2 = Date()
            let before = mesh.triangleCount
            let length = postProcessingLength(pixels: parameters.decimationPixels, voxelSize: voxelSize,
                                              pixelFootprint: pixelFootprint, adaptive: parameters.adaptiveVoxel)
            TriangleMesh.decimate(&mesh, .init(maxError: voxels * length,
                                               maxColorDifference: parameters.decimationColorDifference))
            log(String(format: "[mesh] decimated to %d vertices, %d triangles (%.0f%%; within %.2f voxels, color %.3f) in %.2fs",
                       mesh.vertexCount, mesh.triangleCount, 100 * Double(mesh.triangleCount) / Double(before),
                       voxels * length / voxelSize, parameters.decimationColorDifference, Date().timeIntervalSince(t2)))
        }
        if parameters.decimationBeforeSmoothing { decimate() }
        if let voxels = parameters.smoothingVoxels, mesh.triangleCount > 0 {
            let t2 = Date()
            let length = postProcessingLength(pixels: parameters.smoothingPixels, voxelSize: voxelSize,
                                              pixelFootprint: pixelFootprint, adaptive: parameters.adaptiveVoxel)
            var smoothing = TriangleMesh.SmoothingParameters(
                spatialSigma: length, rangeSigma: parameters.smoothingRange, maxDisplacement: voxels * length)
            let passes = pow(length / voxelSize, parameters.smoothingPassPower)
            smoothing.normalIterations = Int((Float(smoothing.normalIterations) * passes).rounded())
            smoothing.vertexIterations = Int((Float(smoothing.vertexIterations) * passes).rounded())
            mesh = mesh.smoothed(smoothing)
            log(String(format: "[mesh] denoised (within %.2f voxels, range %.2f%@) in %.2fs",
                       voxels * length / voxelSize, parameters.smoothingRange,
                       length > voxelSize
                           ? String(format: "; spatial range %.2f voxels, %d + %d passes", length / voxelSize,
                                    smoothing.normalIterations, smoothing.vertexIterations)
                           : "",
                       Date().timeIntervalSince(t2)))
        }
        decimate()
    }
}
