// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Splatelier contributors
//
// The mesh of `train-capture` with MESH_OBJ, as the app's automatic mesh (OBJ, vertex colors): after
// training with the geometric regularization, the trained Gaussians' surface depth → TSDF fusion →
// Marching Cubes; otherwise (GEO_REG=0, or `gs-mesh`) training's MVS depth.
//
// env:
//   MESH_VOXEL=<m>            voxel edge length (default 0.005)
//   MESH_TRUNC=<voxels>       truncation distance (in voxels, default 4)
//   MESH_MIN_WEIGHT=<n>       observations needed to emit a surface (default 3)
//   MESH_MIN_COMPONENT=<n>    drop floating pieces with fewer triangles than this (default 200, 0
//                             disables)
//   MESH_MAX_VOXELS=<n>       cap on allocated voxels; above it the voxel size grows automatically
//                             (default 12M as in the app)

import Foundation
import MLX
import Trainer
import Capture

/// Builds the mesh with the MESH_* env knobs and writes it as OBJ: from `session`'s Gaussians when
/// it trained with the geometric regularization (as the app), else from `geometry`'s MVS depth maps
/// without those of the frames in `excluding` (view matrices; the views held out for evaluation).
/// false if no surface remains.
func writeCaptureMesh(
    geometry: CaptureGeometry, session: TrainingDriver.ResumableTrainingSession? = nil, sourceName: String,
    to outputOBJ: URL, excluding: Set<[Float]> = [], log: (String) -> Void
) throws -> Bool {
    let parameters = appMeshParametersFromEnvironment()

    let t0 = Date()
    let source: String
    let built: TriangleMesh?
    if let session, session.geometryRegularization != nil {
        source = "Gaussian surface depth"
        built = try CaptureMeshing.reconstruct(
            model: session.trainer.model, cameras: session.views.map(\.camera), shDegree: session.maxShDegree,
            parameters: parameters, log: log)
    } else {
        source = "MVS depth"
        let views = try geometry.depthViews().filter { !excluding.contains($0.viewmat) }
        built = try CaptureMeshing.mesh(fromDepthViews: views, parameters: parameters, log: log)
    }
    guard let mesh = built else { return false }
    try MeshOBJWriter.write(
        mesh, to: outputOBJ,
        comment: "source: \(sourceName) (\(source) → TSDF → marching cubes)\n"
            + "voxel \(parameters.tsdf.voxelSize) m, trunc \(parameters.tsdf.truncationVoxels) voxels, "
            + "minWeight \(parameters.minWeight), minComponent \(parameters.minComponentTriangles)")
    log(String(format: "[timing] mesh (TSDF+extract+OBJ write) = %.2fs", Date().timeIntervalSince(t0)))
    print("mesh: wrote \(mesh.vertexCount) vertices, \(mesh.triangleCount) triangles to \(outputOBJ.path)")
    return true
}

/// `gs-mesh <dataset.valset> <trained.ply>`: the meshes of MESH_OBJ (training's MVS depth) and MESH_APP (the app's mesh)
/// and the cameras of MESH_CAMERAS_OUT for Gaussians trained earlier (train-capture's output), without training.
/// Intake, BA and MVS are redone from the valset (deterministic up to float rounding, so the poses match the
/// training's). Background splats listed in `<base>.background.json` are left out.
func runGaussianMeshCommand(valsetURL: URL, plyURL: URL, log: (String) -> Void) throws {
    let env = ProcessInfo.processInfo.environment
    let model = try readTrainedModel(plyURL)
    log("gs-mesh: \(model.count) Gaussians (\(model.environmentCount) background) from \(plyURL.lastPathComponent)")
    let scene = try CaptureDatasetStore.load(from: valsetURL)
    let geometry = try prepareTrainingGeometry(scene: scene, log: log)
    // With EVAL_SPLIT (or EVAL_HOLDOUT), that run's held-out views stay unseen, as in train-capture's mesh.
    let split = try EvaluationSplit.frames(geometry: geometry, defaultEvery: 0)
    let excluded = Set((split?.heldOut ?? []).map(\.viewmat))
    if let meshOBJ = env["MESH_OBJ"].map({ URL(fileURLWithPath: $0) }),
       !(try writeCaptureMesh(geometry: geometry, sourceName: valsetURL.lastPathComponent, to: meshOBJ,
                              excluding: excluded, log: log)) {
        log("mesh: no surface reconstructed")
    }
    // MESH_APP=<path.obj>: the app's mesh after training: CaptureMeshing.reconstruct with the app's
    // parameters over the training views the app selects (coverage selection, no views held out).
    // MESH_CAMERAS_OUT=<cameras.json>: those training views' cameras, for `mesh-app`.
    if let url = env["MESH_CAMERAS_OUT"].map({ URL(fileURLWithPath: $0) }) {
        try writeMeshCameras(CaptureTraining.evaluationSplit(geometry: geometry, holdoutEvery: 0).training, to: url)
    }
    if let appOBJ = env["MESH_APP"].map({ URL(fileURLWithPath: $0) }) {
        let cameras = CaptureTraining.evaluationSplit(geometry: geometry, holdoutEvery: 0).training.map { $0.camera() }
        let parameters = CaptureTraining.AppPreset.meshParameters
        if let mesh = try CaptureMeshing.reconstruct(
            model: model, cameras: cameras, shDegree: GaussianModel.maxShDegree,
            parameters: parameters, log: log) {
            try MeshOBJWriter.write(mesh, to: appOBJ,
                                    comment: "source: \(valsetURL.lastPathComponent) + \(plyURL.lastPathComponent) "
                                        + "(app mesh: Gaussian surface depth over \(cameras.count) views)")
            print("mesh: wrote \(mesh.vertexCount) vertices, \(mesh.triangleCount) triangles to \(appOBJ.path)")
        } else {
            log("app mesh: no surface reconstructed")
        }
    }
}

/// The cameras of `frames` as `mesh-app` reads them (gs-mesh's MESH_CAMERAS_OUT format).
struct MeshCamera: Codable {
    let viewmat: [Float]
    let intrinsics: [Float]
    let width: Int
    let height: Int
    /// The frame's capture timestamp (absent in older files): floater-eval matches its held-out views by it.
    var timestamp: TimeInterval? = nil

    var camera: Camera {
        Camera(viewmat: MLXArray(viewmat, [16]), intrinsics: MLXArray(intrinsics, [4]),
               width: width, height: height, background: MLXArray.zeros([3]))
    }
}

func writeMeshCameras(_ frames: [CapturedFrame], to url: URL) throws {
    let cameras = frames.map { f in
        MeshCamera(viewmat: f.viewmat, intrinsics: [f.intrinsics.fx, f.intrinsics.fy, f.intrinsics.cx, f.intrinsics.cy],
                   width: f.width, height: f.height, timestamp: f.timestamp)
    }
    try JSONEncoder().encode(cameras).write(to: url)
}
