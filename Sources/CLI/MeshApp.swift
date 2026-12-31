// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// `mesh-app <cameras.json> <trained.ply> <out.obj>`: the app's mesh after training
// (`CaptureMeshing.reconstruct`) from a trained PLY and the app's training cameras, without redoing
// intake / BA / MVS. The cameras come from `gs-mesh` with MESH_CAMERAS_OUT=<cameras.json>. Logs the
// mesh step's time and peak memory (physical footprint and MLX).
//
// env (on top of the app's `CaptureTraining.AppPreset.finestMeshParameters` and its number of views, or of the
// preset MESH_PRESET=fixed|fine|finest names):
//   MESH_VOXEL=<m>             voxel edge length of the fixed sizing
//   MESH_TRUNC=<voxels>        truncation distance (in voxels)
//   MESH_BEYOND=<views>        also allocate the blocks beyond the trimmed grid box near the depth of at least that
//                              many views (0: none)
//   MESH_MAX_VOXELS=<n>        cap on allocated voxels (voxels grow above it)
//   MESH_MIN_WEIGHT=<n>        observations needed to emit a surface
//   MESH_MIN_COMPONENT=<n>     drop floating pieces with fewer triangles than this
//   GS_DEPTH_CLIP=<f>          grid placed from depths <= f × the median depth (default 2.5)
//   GOF_RES=<s>                depth rendering resolution relative to the cameras (default 0.5)
//   GOF_VIEWS=<n>              depth rendered for at most n cameras, evenly spaced (default all)
//   GOF_NEAR=<m>               near plane of the depth rendering (default 0.01)
//   MESH_ADAPTIVE=<px>[,<min m>,<max m>]  voxel = px × the median depth-pixel footprint, clamped
//                              (default range 0.001-0.005 m); MESH_ADAPTIVE=0 keeps the fixed voxel
//   MESH_DECIMATE=<voxels>[,<color>]  quadric decimation within that many voxels (color: largest
//                              RGB difference kept, default 0.06)
//   MESH_SMOOTH=<voxels>[,<range>]  bilateral normal denoising, vertices moving at most that many
//                              voxels (range: normal difference, default 0.35)
//   MESH_SLAB=<n>              fuse and mesh in slabs of at most n voxels (0 = whole grid)
//   MESH_COMPONENT_REF=<m>     MESH_MIN_COMPONENT is the count at this voxel; scaled by area
//   MESH_BEHIND=1              behind-surface weight falloff
//   MESH_ANGLE=<min cos>       view-angle weight (floor), e.g. 0.1
//   MESH_BILINEAR=1            bilinear depth lookup (edges: MESH_EDGE=<voxels>,<relative>)
//   MESH_DEPTH_CACHE=<file>    reuse the rendered surface depth from this file (written if missing)

import Foundation
import MLX
import Trainer
import Capture

/// The preset MESH_PRESET names, the app's without it.
func meshPresetFromEnvironment() -> CaptureTraining.AppPreset.MeshPreset {
    guard let name = ProcessInfo.processInfo.environment["MESH_PRESET"] else { return .finest }
    guard let preset = CaptureTraining.AppPreset.MeshPreset(rawValue: name) else {
        FileHandle.standardError.write(Data("MESH_PRESET=\(name): not one of fixed, fine, finest\n".utf8))
        exit(2)
    }
    return preset
}

/// The app's mesh parameters with the MESH_* env knobs applied.
func appMeshParametersFromEnvironment() -> CaptureMeshing.Parameters {
    let env = ProcessInfo.processInfo.environment
    var parameters = meshPresetFromEnvironment().parameters
    if let v = env["MESH_VOXEL"].flatMap({ Float($0) }) { parameters.tsdf.voxelSize = v }
    if let v = env["MESH_TRUNC"].flatMap({ Float($0) }) { parameters.tsdf.truncationVoxels = v }
    if let v = env["MESH_BEYOND"].flatMap({ Int($0) }) { parameters.tsdf.minViewsBeyondBounds = v > 0 ? v : nil }
    if let v = env["MESH_MAX_VOXELS"].flatMap({ Int($0) }) { parameters.tsdf.maxVoxels = v }
    if let v = env["MESH_MIN_WEIGHT"].flatMap({ Float($0) }) { parameters.minWeight = v }
    if let v = env["MESH_MIN_COMPONENT"].flatMap({ Int($0) }) { parameters.minComponentTriangles = v }
    if let v = env["MESH_ADAPTIVE"] {
        let f = v.split(separator: ",").compactMap { Float($0) }
        if let px = f.first, px > 0 {
            parameters.adaptiveVoxel = CaptureMeshing.AdaptiveVoxel(
                pixels: px, minSize: f.count > 1 ? f[1] : 0.001, maxSize: f.count > 2 ? f[2] : 0.005)
        } else {
            parameters.adaptiveVoxel = nil
        }
    }
    if let v = env["MESH_DECIMATE"] {
        let f = v.split(separator: ",").compactMap { Float($0) }
        parameters.decimationVoxels = (f.first ?? 0) > 0 ? f[0] : nil
        if f.count > 1 { parameters.decimationColorDifference = f[1] }
    }
    if let v = env["MESH_SMOOTH"] {
        let f = v.split(separator: ",").compactMap { Float($0) }
        parameters.smoothingVoxels = (f.first ?? 0) > 0 ? f[0] : nil
        if f.count > 1 { parameters.smoothingRange = f[1] }
    }
    if let v = env["MESH_SLAB"].flatMap({ Int($0) }) { parameters.slabVoxels = v }
    if let v = env["MESH_COMPONENT_REF"].flatMap({ Float($0) }) { parameters.componentReferenceVoxel = v > 0 ? v : nil }
    if let v = env["MESH_BEHIND"] { parameters.tsdf.behindFalloff = v == "1" }
    if let v = env["MESH_ANGLE"].flatMap({ Float($0) }) {
        parameters.tsdf.viewAngleWeight = v > 0
        if v > 0 { parameters.tsdf.minViewCosine = v }
    }
    if let v = env["MESH_BILINEAR"] { parameters.tsdf.bilinearDepth = v == "1" }
    if let f = env["MESH_EDGE"]?.split(separator: ",").compactMap({ Float($0) }), f.count == 2 {
        parameters.tsdf.depthEdgeVoxels = f[0]
        parameters.tsdf.depthEdgeRelative = f[1]
    }
    return parameters
}

/// Surface depth maps in a flat binary file (count, then per view: width, height, viewmat,
/// intrinsics, depth, rgb), so fusion settings can be compared without rendering again.
enum DepthViewCache {
    static func write(_ views: [CostVolumeMVS.DepthView], to url: URL) throws {
        var data = Data()
        func append<T>(_ values: [T]) { values.withUnsafeBytes { data.append(contentsOf: $0) } }
        append([Int32(views.count)])
        for v in views {
            append([Int32(v.width), Int32(v.height)])
            append(v.viewmat)
            append([v.intrinsics.fx, v.intrinsics.fy, v.intrinsics.cx, v.intrinsics.cy])
            append(v.depth)
            append(v.rgb)
        }
        try data.write(to: url)
    }

    static func read(_ url: URL) throws -> [CostVolumeMVS.DepthView] {
        let data = try Data(contentsOf: url)
        var offset = 0
        func take<T>(_ n: Int, as: T.Type) -> [T] {
            let bytes = n * MemoryLayout<T>.stride
            defer { offset += bytes }
            return data.withUnsafeBytes { raw in
                (0..<n).map { raw.loadUnaligned(fromByteOffset: offset + $0 * MemoryLayout<T>.stride, as: T.self) }
            }
        }
        let count = Int(take(1, as: Int32.self)[0])
        return (0..<count).map { _ in
            let wh = take(2, as: Int32.self)
            let (w, h) = (Int(wh[0]), Int(wh[1]))
            let viewmat = take(16, as: Float.self)
            let k = take(4, as: Float.self)
            let depth = take(w * h, as: Float.self)
            let rgb = take(w * h * 3, as: UInt8.self)
            return CostVolumeMVS.DepthView(width: w, height: h, depth: depth, rgb: rgb, viewmat: viewmat,
                                           intrinsics: (fx: k[0], fy: k[1], cx: k[2], cy: k[3]))
        }
    }
}

/// The app's surface-depth parameters with the GOF_* env knobs applied.
func appMeshDepthParametersFromEnvironment() -> GaussianOpacityField.DepthParameters {
    let env = ProcessInfo.processInfo.environment
    var depth = GaussianOpacityField.DepthParameters(profile: .stochasticSolid)
    depth.maxViews = meshPresetFromEnvironment().maxDepthViews
    if let v = env["GOF_RES"].flatMap({ Float($0) }) { depth.resolutionScale = v }
    if let v = env["GOF_VIEWS"].flatMap({ Int($0) }), v >= 0 { depth.maxViews = v }
    if let v = env["GOF_NEAR"].flatMap({ Float($0) }) { depth.nearPlane = v }
    if let v = env["GOF_DEPTH_ITERS"].flatMap({ Int($0) }) { depth.bisectionIterations = v }
    return depth
}

/// A trained PLY before its tone finish, with the background splats of its `<base>.background.json` marked as environment.
func readTrainedModel(_ plyURL: URL) throws -> GaussianModel {
    let model = try PLYReader.readTrainedGaussianPLY(url: plyURL)
    if let count = try PLYWriter.readBackgroundSidecar(siblingOf: plyURL) {
        model.environmentCount = Swift.min(count, model.count)
    }
    return model
}

func runMeshAppCommand(camerasURL: URL, plyURL: URL, outputOBJ: URL, log: @escaping (String) -> Void) throws {
    let env = ProcessInfo.processInfo.environment
    let model = try readTrainedModel(plyURL)
    let cameras = try JSONDecoder().decode([MeshCamera].self, from: Data(contentsOf: camerasURL)).map(\.camera)
    log("mesh-app: \(model.count) Gaussians (\(model.environmentCount) background), \(cameras.count) cameras")
    var parameters = appMeshParametersFromEnvironment()
    let depth = appMeshDepthParametersFromEnvironment()
    let clip = env["GS_DEPTH_CLIP"].flatMap { Float($0) } ?? 2.5
    MLX.Memory.clearCache()
    let cacheURL = env["MESH_DEPTH_CACHE"].map { URL(fileURLWithPath: $0) }
    var cached: [CostVolumeMVS.DepthView]?
    if let cacheURL, FileManager.default.fileExists(atPath: cacheURL.path) {
        cached = try DepthViewCache.read(cacheURL)
        log("mesh-app: \(cached?.count ?? 0) surface depth maps from \(cacheURL.lastPathComponent)")
    }
    let sampler = MemoryFootprintSampler()
    let t0 = Date()
    var views = try cached ?? GaussianOpacityField.surfaceDepthViews(
        model: model, cameras: cameras, shDegree: GaussianModel.maxShDegree, parameters: depth, log: log)
    cached = nil
    if let cacheURL, !FileManager.default.fileExists(atPath: cacheURL.path) {
        try DepthViewCache.write(views, to: cacheURL)
    }
    // As the app (`reconstruct`): the threshold follows the views, and the depth maps are freed once fused.
    parameters.minWeight = parameters.minWeight(views: views.count, of: cameras.count)
    guard var mesh = try CaptureMeshing.mesh(
        releasingSurfaceDepth: &views, parameters: parameters, depthClipFactor: clip, log: log) else {
        log("mesh-app: no surface reconstructed")
        return
    }
    if let finish = PLYReader.toneFinish(url: plyURL) { mesh.apply(finish) }
    let tMesh = Date().timeIntervalSince(t0)
    try MeshOBJWriter.write(mesh, to: outputOBJ,
                            comment: "source: \(plyURL.lastPathComponent) (app mesh over \(cameras.count) views)")
    let total = Date().timeIntervalSince(t0)
    let mem = sampler.stop()
    let bytes = (try? FileManager.default.attributesOfItem(atPath: outputOBJ.path)[.size] as? Int) ?? 0
    log(String(format: "[mesh-app] %d vertices, %d triangles, OBJ %.1f MB; mesh %.2fs, with OBJ write %.2fs; "
               + "peak footprint %@ (+%@ over the start), MLX peak %@",
               mesh.vertexCount, mesh.triangleCount, Double(bytes) / 1e6, tMesh, total,
               MemoryFootprintSampler.megabytes(mem.peak), MemoryFootprintSampler.megabytes(mem.delta),
               MemoryFootprintSampler.megabytes(UInt64(mem.mlxPeak))))
}
