// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// `splatelier train-capture <dataset.valset> <output.ply>`: the command and the switches (environment variables)
// it reads.

import Foundation
import MLX
import Trainer
import Capture

/// Runs `train-capture`; `args` is the whole command line. Exits on a usage or training error.
@MainActor
func runTrainCaptureCommand(args: [String]) {
    // Re-train an iOS validation dataset (.valset) on the Mac as the app does (CaptureTraining.AppPreset).
    // The env variables are knobs for A/B.
    guard args.count >= 4 else {
        print("usage: splatelier train-capture <dataset.valset> <output.ply>")
        exit(1)
    }
    guard args.count == 4 else {
        print("train-capture: '\(args[4...].joined(separator: " "))': the arguments after <output.ply> (iterations, "
              + "densification, lambdaSSIM) were those of the trainer that InstantGS replaced; "
              + "IGS_VARIANT_ITERS=n<count> sets the iterations")
        exit(2)
    }
    let valsetURL = URL(fileURLWithPath: args[2])
    let outputPLY = URL(fileURLWithPath: args[3])
    let env = EnvironmentSwitches()
    let (options, variant) = trainCaptureTrainer(env)
    warnAboutRemovedSwitches(env)
    // EVAL_SPLIT=<split.json> with EVAL_HOLDOUT: train on that run's views and hold out the same ones.
    EvaluationSplit.fixFromEnvironment()
    let capMax = env.int("CAP_MAX") ?? CaptureTraining.AppPreset.defaultGaussianCap
    MLX.Memory.peakMemory = 0
    // MEM_PROBE=1: memory lines at the pipeline's stage boundaries (ProcessMemoryProbe).
    if env["MEM_PROBE"] == "1" { ProcessMemoryProbe.start() }
    #if os(macOS)
    // GPU energy is system-wide. If other processes are using the GPU the A/B gets mixed, so check
    // first.
    if let idle = gpuEnergyMeter?.idleWatts() {
        FileHandle.standardError.write(Data(String(format: "[energy] GPU power before training %.2fW%@\n", idle,
            (idle > 1.0 ? " ⚠️ another process is using the GPU; it will be mixed into the energy values" : "") as NSString).utf8))
    }
    #endif
    do {
        FileHandle.standardError.write(Data("loading \(valsetURL.lastPathComponent)…\n".utf8))
        var scene = try CaptureDatasetStore.load(from: valsetURL)
        FileHandle.standardError.write(Data(
            "loaded \(scene.frames.count) frames, \(scene.sparsePoints.count) sparse points\n".utf8))
        ProcessMemoryProbe.markToStandardError("valset loaded")
        // POSE_SOURCE=capture: start from ARKit's streamed poses at capture time instead of the
        // anchors' final poses (frames saved without them keep the anchor pose).
        if env["POSE_SOURCE"] == "capture" {
            let withCapture = scene.frames.filter { $0.captureViewmat != nil }.count
            scene = scene.withFrames(scene.frames.map { f in f.captureViewmat.map(f.withViewmat) ?? f })
            FileHandle.standardError.write(Data(
                "POSE_SOURCE=capture: \(withCapture)/\(scene.frames.count) frames use the streamed capture-time pose\n".utf8))
        }
        let logErr: (String) -> Void = { FileHandle.standardError.write(Data(($0 + "\n").utf8)) }
        let geometry = try CaptureTraining.prepareGeometry(
            scene: scene,
            // UNDISTORT_MIN_TRACK=2 also uses points seen in only 2 views for distortion estimation
            // (default 3; for checking when it is rejected for lack of edge observations).
            lensDistortion: .init(minTrackLength: env.int("UNDISTORT_MIN_TRACK") ?? 3),
            // WIDE_LOOP_MODELS=<folder> turns on the wide-angle loop closure
            wideLoopModels: env["WIDE_LOOP_MODELS"].map { URL(fileURLWithPath: $0) },
            // BA_GUIDED_TRACKS=1 or 0 sets the tracks BA measures itself (default: with WIDE_LOOP_MODELS only)
            guidedTracks: guidedTracksSetting(),
            // BA_PRINCIPAL_POINT=0 keeps ARKit's principal points (solved in a last BA by default)
            principalPointSigma: principalPointSigmaSetting(),
            // BA_FOCAL=0 keeps ARKit's focal lengths (solved with the distortion in that BA by default)
            focalSigma: focalSigmaSetting(),
            // BA_SPARSE=0 solves captures with few corners like all others
            sparseFeatures: sparseFeaturesSetting(),
            // MOTION_BLUR_MAX=<px> overrides the motion blur gate (0 = image-based gates only);
            // FQ_LOG_ALL=1 lists every dropped frame.
            frameQualityFilter: {
                var p = CaptureFrameQualityFilter.Parameters()
                if let v = env.float("MOTION_BLUR_MAX") { p.maxMotionBlurPixels = v }
                if env["FQ_LOG_ALL"] == "1" { p.logDropLimit = Int.max }
                return p
            }(),
            mvsParameters: trainCaptureMVSParameters(env),
            // MVS_DOWNSCALE=<s>: downscale MVS input to 1/s. Unset = auto (long side ~640px), 1 =
            // full size.
            mvsDownscale: env.int("MVS_DOWNSCALE"),
            // POSE_DUMP=<path.json> writes poses before and after BA (for evaluating pose
            // accuracy).
            poseDumpURL: env["POSE_DUMP"].map { URL(fileURLWithPath: $0) },
            // POSE_SOURCE=arkit: MVS and training use the ARKit poses instead of the BA poses
            // (BA still runs, for the frame set and lens undistortion).
            revertToARKitPoses: env["POSE_SOURCE"]?.lowercased() == "arkit",
            log: logErr)
        let result = try CaptureTraining.train(
            geometry: geometry,
            options: options,
            variant: variant,
            // TONE=0: the model as trained, without the app's tone finish.
            toneFinish: ToneFinish.isOn(setting: env["TONE"]),
            removeHaze: HazeSplats.isOn(setting: env["HAZE"]),
            // TILE_SIZE=<px>: tile size of the views and of Splatelier's renderer (the app's by default).
            tileSize: env.int("TILE_SIZE") ?? CaptureTraining.AppPreset.tileSize,
            // EVAL_HOLDOUT=N: holds out 1 in N images from training and logs held-out PSNR.
            evalHoldoutEvery: env.int("EVAL_HOLDOUT") ?? 0,
            // EVAL_HOLDOUT_ALL=1: take the held-out views from all frames before thinning to
            // VIEW_CAP, so the held-out set is the same for every VIEW_CAP.
            evalHoldoutBeforeViewSelection: env.flag("EVAL_HOLDOUT_ALL"),
            // INIT_CAP=<n>: initial Gaussian count cap (default 5/6 of CAP_MAX, as in the app).
            // VIEW_CAP=<n>: cap on training views (0 = all frames). Default: the app's 0.4 view/frame,
            // at least 120.
            trainingViewCap: env.int("VIEW_CAP"),
            maxInitGaussians: env.int("INIT_CAP")
                ?? CaptureTraining.AppPreset.initialGaussianCap(cap: capMax),
            outputPLY: outputPLY,
            // THUMBNAIL_PNG=<path>: writes the thumbnail (and its .preview.json) as the app does.
            thumbnailPNG: env["THUMBNAIL_PNG"].map { URL(fileURLWithPath: $0) },
            // SEED_PLY=<path>: writes the pre-training seed point cloud + cameras.
            seedInspectionPLY: env["SEED_PLY"].map { URL(fileURLWithPath: $0) },
            // PREVIEW_DIR=<folder>: the app's live pictures of the model during training, as PNGs.
            onPreview: env["PREVIEW_DIR"].map { trainingPreviewWriter(folder: URL(fileURLWithPath: $0)) },
            log: logErr
        )
        ProcessMemoryProbe.mark("train returned", log: logErr)
        let heldOutViews = try trainCaptureHeldOutViews(env: env, geometry: geometry, outputPLY: outputPLY)
        try trainCaptureExports(
            env: env, result: result, geometry: geometry, valsetURL: valsetURL, heldOutViews: heldOutViews,
            logErr: logErr)
        ProcessMemoryProbe.mark("mesh + rest", log: logErr)
        let mem = MLX.Memory.snapshot()
        let mb = { (b: Int) in String(format: "%.1f", Double(b) / (1024 * 1024)) }
        print("done: \(result.gaussianCount) gaussians, \(result.viewCount) views")
        print("wrote \(outputPLY.path)")
        print("GPU mem: peak=\(mb(mem.peakMemory))M  active=\(mb(mem.activeMemory))M")
        ProcessMemoryProbe.mark("end", log: logErr)
    } catch {
        print("train-capture failed: \(error)")
        exit(1)
    }
}

// MARK: - Trainer choice

/// TRAINER (with IGS_ARGS, the IGS_VARIANT_* switches, IGS_LEAN and IGS_RECOVERY): the InstantGS options and the app variant of
/// the run (nil: InstantGS as upstream has it). Exits on an unknown trainer or argument.
func trainCaptureTrainer(_ env: EnvironmentSwitches) -> (options: InstantGSOptions, variant: InstantGSVariant?) {
    let trainer = env["TRAINER"]?.lowercased() ?? "instantgs-app"
    let variant: InstantGSVariant?
    switch trainer {
    // The app's trainer (default): the InstantGS app variant (InstantGSVariant.app with the app's geometric
    // regularization; IGS_VARIANT_GEO=0 / IGS_VARIANT_NEAR=<m> for ablations).
    case "instantgs-app": variant = InstantGSVariant.fromEnvironment(env)
    // InstantGS as upstream has it (its defaults; IGS_ARGS changes them).
    case "instantgs": variant = nil
    case "splatelier":
        print("train-capture: TRAINER=splatelier, the trainer the app used before InstantGS, was removed; "
              + "leave TRAINER out to train as the app does")
        exit(2)
    default:
        print("train-capture: TRAINER must be instantgs-app or instantgs, got \(trainer)")
        exit(1)
    }
    let options: InstantGSOptions
    do {
        options = try InstantGSOptions.parse(env["IGS_ARGS"]?.split(separator: " ").map(String.init) ?? [])
    } catch {
        print("train-capture: IGS_ARGS: \(error)")
        exit(1)
    }
    // IGS_LEAN=0: the InstantGS app path keeps upstream's memory defaults (2M-Gaussian capacity etc.) for A/B.
    if env.isOff("IGS_LEAN") {
        TrainingDriver.instantGSMemoryPlan = .upstream
    }
    // IGS_RECOVERY=0: no snapshots; a GPU command buffer that the system aborts ends the training.
    if env.isOff("IGS_RECOVERY") {
        TrainingDriver.instantGSRecovery = false
    }
    // InstantGS's models carry SH degree 3, so the model handed back and its evaluation do too (set before any
    // model is made).
    if env["SPLATELIER_SH_DEGREE"] == nil {
        GaussianModel.configuredShDegree = 3
    }
    return (options, variant)
}

/// The switches that only the trainer before InstantGS read. Scripts from then still set them.
let removedTrainCaptureSwitches = [
    "BENCH_STAGES", "BG_SH", "C2F", "C2F_FACTOR", "DENSIFY", "EVAL_RAW", "FINAL_FRAC", "FINAL_RES",
    "FINE_RES", "GEO_DEPTH_ITERS", "GEO_EVERY", "GEO_MVS_TRUNC", "GEO_PROFILE", "GEO_PROFILE_STAGES", "GEO_REG",
    "GEO_SAMPLE_WIDTH", "GEO_START", "GEO_WMVS", "GEO_WN", "LAMBDA_SSIM", "LIDAR_COLOR", "LIDAR_SURFACE",
    "MCMC_SCALE_LR", "MVS_SURFACE", "PHOTO_GAIN", "PHOTO_GAIN_MAX", "PHOTO_GAIN_RATE", "PHOTO_GAIN_START", "REG",
    "SEED_ALLOC", "SEED_CELL_PX", "SEED_LIDAR_WEIGHT", "SH_LR", "SPARSE_SEED", "SPARSE_SURFACE", "STAGE_TIMING",
    "SURFACE_ALPHA", "SURFACE_MASK",
]

/// Says which of the set switches no longer do anything.
func warnAboutRemovedSwitches(_ env: EnvironmentSwitches) {
    let set = removedTrainCaptureSwitches.filter { env[$0] != nil }
    guard !set.isEmpty else { return }
    FileHandle.standardError.write(Data(
        ("train-capture: ignored, they belonged to the trainer that InstantGS replaced: "
         + set.joined(separator: ", ") + "\n").utf8))
}

// MARK: - MVS options

/// The app's MVS parameters (`CaptureTraining.MVSMode`) with the MVS_* switches applied.
func trainCaptureMVSParameters(_ env: EnvironmentSwitches) -> CostVolumeMVS.Parameters {
    var p = CaptureTraining.MVSMode.mvsParameters
    // MVS_FVMIN / MVS_M override the number of agreeing views / views in the multi-view
    // cost, MVS_DEDUP the voxel, MVS_CONF the confidence threshold and MVS_COVIS the lower
    // bound on reference covisibility (off disables).
    if env["MVS_FVMIN"] != nil || env["MVS_M"] != nil {
        p = CostVolumeMVS.Parameters.mobile3DRecon(
            m: env.int("MVS_M") ?? 5,
            voxelDedupSize: p.voxelDedupSize,
            fusionConsistency: CostVolumeMVS.FusionConsistency(
                vMin: env.int("MVS_FVMIN") ?? 3),
            refSelection: p.refSelection)
    }
    if let d = env.float("MVS_DEDUP") { p.voxelDedupSize = d }
    if let c = env.float("MVS_CONF") { p.confidenceThreshold = c }
    if let c = env["MVS_COVIS"] { p.refSelection.minCovisibility = mvsCovisibility(c) }
    // MVS_BAND=<factor>:<hypotheses>:<halfWidth> (the app: 4:8:0.06): coarse-to-fine MVS,
    // the whole range at 1/factor of MVS_DOWNSCALE's resolution, then a narrow band;
    // MVS_BAND=0 one pass over the whole range.
    if env.isOff("MVS_BAND") {
        p.bandRefinement = nil
    } else if let v = env["MVS_BAND"] {
        let f = v.split(separator: ":").map(String.init)
        p.bandRefinement = CostVolumeMVS.BandRefinement(
            factor: f.count > 0 ? Int(f[0]) ?? 2 : 2,
            hypotheses: f.count > 1 ? Int(f[1]) ?? 16 : 16,
            halfWidth: f.count > 2 ? Float(f[2]) ?? 0.04 : 0.04)
    }
    // MVS_POINT_STRIDE=<n>: the seed cloud takes every n-th MVS pixel in each direction
    // (default MVS_BAND's factor, 1 in one pass), so another search keeps the app's seed density.
    if let n = env.int("MVS_POINT_STRIDE", in: 1...) { p.pointStride = n }
    return p
}

// MARK: - Evaluation split

/// With EVAL_HOLDOUT the meshes leave out the MVS depth of the held-out views too, so
/// `mesh-eval` compares them on views none of them saw.
/// The split is also written to <output>.split.json for mesh-eval / gs-mesh (EVAL_SPLIT).
/// Returns the view matrices of the held-out views (none without EVAL_HOLDOUT).
func trainCaptureHeldOutViews(
    env: EnvironmentSwitches, geometry: CaptureGeometry, outputPLY: URL
) throws -> Set<[Float]> {
    let holdoutEvery = env.int("EVAL_HOLDOUT") ?? 0
    var heldOutViews: Set<[Float]> = []
    if holdoutEvery > 1 {
        let split = CaptureTraining.evaluationSplit(
            geometry: geometry, holdoutEvery: holdoutEvery,
            trainingViewCap: env.int("VIEW_CAP"),
            holdoutBeforeSelection: env.flag("EVAL_HOLDOUT_ALL"))
        heldOutViews = Set(split.heldOut.map(\.viewmat))
        try EvaluationSplit.write(
            training: split.training, heldOut: split.heldOut,
            to: outputPLY.deletingPathExtension().appendingPathExtension("split.json"))
    }
    return heldOutViews
}

// MARK: - Exports

/// What the run writes after training besides the model: the mesh and the mesh cameras.
func trainCaptureExports(
    env: EnvironmentSwitches, result: TrainingDriver.Result, geometry: CaptureGeometry, valsetURL: URL,
    heldOutViews: Set<[Float]>, logErr: (String) -> Void
) throws {
    // MESH_OBJ=<path.obj>: after training, build the mesh as the app does
    // (MESH_* knobs in MeshCapture.swift).
    if let meshOBJ = env["MESH_OBJ"].map({ URL(fileURLWithPath: $0) }),
       !(try writeCaptureMesh(geometry: geometry, meshSource: result.meshSource,
                              sourceName: valsetURL.lastPathComponent, to: meshOBJ, excluding: heldOutViews, log: logErr)) {
        logErr("mesh: no surface reconstructed")
    }
    // MESH_CAMERAS_OUT=<cameras.json>: the app's mesh cameras (its training views, none held out) from this
    // run's poses, in gs-mesh's format, so `mesh-app` meshes the model with the poses it was trained on.
    if let url = env["MESH_CAMERAS_OUT"].map({ URL(fileURLWithPath: $0) }) {
        let frames = CaptureTraining.evaluationSplit(geometry: geometry, holdoutEvery: 0).training
        try writeMeshCameras(frames, to: url)
    }
}
