// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Splatelier contributors

import Foundation
import MLX
import Trainer
import Capture

func usage() {
    print("splatelier v\(Splatelier.version)")
    print("")
    print("usage:")
    print("  splatelier train <colmap_scene_dir> <output.ply> [iterations] [maxDim] [maxPoints] [capMax] [opacityReg] [scaleReg] [init] [replayCache] [geometryPrior] [densification]")
    print("")
    print("  Trains with MCMC densification (relocate dead gaussians, grow toward")
    print("  capMax, perturb). maxPoints is the initial sub-sample; capMax (default")
    print("  1,000,000) is the population ceiling.")
    print("")
    print("  [init] is the point-cloud initialiser (default `iso`):")
    print("    iso  — gsplat-style isotropic 3-NN RMS scale + random quat")
    print("    disc — PocketGS Operator I: K_n=16 PCA normal + K_s=3 tangential")
    print("           scale + disc-like anisotropic seed (ref/pocketGS.pdf Sec. III-B)")
    print("  [replayCache] enables PocketGS Operator T (default `false`):")
    print("    false / off / no  — existing T-reconstruction backward")
    print("    true  / on  / yes — forward replay cache S = {id, C_in, α} + paper")
    print("                        eq. 8 backward (ref/pocketGS.pdf Sec. III-C)")
    print("  [geometryPrior] selects the input point cloud (default `colmap`):")
    print("    colmap   — COLMAP sparse cloud (only option)")
    print("  [densification] picks the growth strategy (default `mcmc`):")
    print("    mcmc     — existing gsplat-style MCMC: relocate + sampleAdd + noise")
    print("               (aggressive growth toward capMax)")
    print("    mcmc-fixed — no relocate/growth; prune dead Gaussians in-place")
    print("                 (useful with PocketGS-style dense init)")
    print("    igsplus  — ImprovedGS+ style Long-Axis-Split (LAS) growth")
    print("               (deterministic split of large visible Gaussians)")
    print("    none     — no MCMC strategy at all (raw gradient descent)")
    print("")
    print("  splatelier instantgs-train <colmap_scene_dir> <output.ply> [--<argument> value ...]")
    print("    Trains a COLMAP scene with the port of InstantGS and writes its PLY. The arguments are upstream's")
    print("    (--iterations 1000, --images <folder>, --eval, --resolution <n>, --preset quality, ...); --renders <dir>")
    print("    also writes the views of <scene>/heldout as PNGs.")
    print("")
    print("  splatelier train-capture <dataset.valset> <output.ply> [iterations] [densification] [lambdaSSIM]")
    print("    Loads an iOS app \"Validation datasets\" entry (.valset directory = captured frames + poses + points)")
    print("    and retrains it on the Mac with the app's configuration. Pass the directory extracted from an")
    print("    AirDropped .valset.zip. iterations defaults to the app's recommendation for the frame count;")
    print("    densification defaults to the app's Hybrid (or one of train's: mcmc | mcmc-fixed | igsplus |")
    print("    hybrid | none).")
    print("    env: UNDISTORT_MIN_TRACK=<n> (min observations for points used in distortion estimation, default 3)")
    print("         EVAL_RAW=1 (with EVAL_HOLDOUT: also evaluates held-out views on the raw captured images)")
    print("         EVAL_HOLDOUT_ALL=1 (with EVAL_HOLDOUT: holds out from all frames before VIEW_CAP thinning)")
    print("         VIEW_CAP=<n> (training view cap; default 0.4 view/frame, at least 120, as in the app;")
    print("           0 = all frames)")
    print("         THERMAL_SIM=nominal|fair|serious fixes the thermal guard's thermalState (reproduces the serious slow-down)")
    print("         GEO_REG=0 turns off the geometric regularization (on as in the app); GEO_WMVS=<w> the MVS depth")
    print("           loss weight (app 0.5), GEO_MVS_TRUNC=<r> leaves samples more than r off the MVS depth out")
    print("           (app 0.08, 0 = keep all)")
    print("         MVS_BAND=<factor>:<hypotheses>:<halfWidth> coarse-to-fine MVS (app 4:8:0.06); MVS_BAND=0 with")
    print("           MVS_DOWNSCALE=4 is the former one-pass MVS")
    print("         EVAL_SPLIT=<run.split.json> with EVAL_HOLDOUT trains and holds out the views of that run")
    print("         POSE_SOURCE=arkit trains on the ARKit poses instead of the BA poses (BA still runs);")
    print("           POSE_SOURCE=capture starts BA from ARKit's streamed capture-time poses instead of the anchors'")
    print("           final ones (datasets saved since they were recorded)")
    print("         WIDE_LOOP_MODELS=<folder> turns on the wide-angle loop closure (FlexGlue models")
    print("           made by scripts/flexglue/export_models.py), as the app does when it bundles them")
    print("         BA_GUIDED_TRACKS=1 or 0 measures tracks across wide view angles from a first BA and solves again with")
    print("           them, or leaves them out (default: only with WIDE_LOOP_MODELS); the commands that redo the BA for a")
    print("           trained model read both")
    print("         BA_SPARSE=0 solves the poses of captures with few corners like those of all others; by default, as in the")
    print("           app, more carefully (all: every capture that way); read by the same commands")
    print("         BA_PRINCIPAL_POINT=0 keeps ARKit's principal points; by default, as in the app, a last BA solves each")
    print("           frame's, held near ARKit's (<sigma> of that prior as a fraction of the longer side, default 0.002).")
    print("           With EVAL_SPLIT the held-out frames follow the others' mean; with EVAL_HOLDOUT alone they are")
    print("           solved like the others. The commands that redo the BA for a trained model (mesh-eval, gs-mesh,")
    print("           ...) read it too: give them the value it was trained with")
    print("         BA_FOCAL=0 keeps ARKit's focal lengths; by default, as in the app, that BA also solves one scale of them")
    print("           (<sigma> of its prior, default 0.01) and the lens distortion, together with the poses; read by the")
    print("           same commands")
    print("         LIDAR_COLOR=0 leaves the LiDAR seed points mid-grey instead of colored from the images")
    print("         LIDAR_SURFACE=0 lets pixels where LiDAR measured a surface count as background again")
    print("         MESH_CAMERAS_OUT=<cameras.json> writes the app's mesh cameras from this run's poses (as gs-mesh")
    print("           does from its own run's), for mesh-app")
    print("         MESH_OBJ=<path.obj> after training, builds the mesh as the app does after training: from the trained")
    print("           Gaussians' surface depth (from training's MVS depth with GEO_REG=0), with the app's")
    print("           finest preset (MESH_PRESET=finest, fine or fixed); MESH_VOXEL=<m>, MESH_TRUNC=<voxels>, MESH_MIN_WEIGHT,")
    print("           MESH_MIN_COMPONENT=<tris> and MESH_MAX_VOXELS change single values of the preset")
    print("         TILE_SIZE=<px> rasterizer tiles (the app's 8 by default; 8-px lists are split from sorted 16-px ones)")
    print("         FINAL_RES=<num>/<den>|full|off FINAL_FRAC=<fraction> the last fraction of the iterations at that")
    print("           resolution (off in the app; FINAL_FRAC defaults to 0.25)")
    print("         LAMBDA_SSIM=<λ> the D-SSIM weight, keeping the app's densification")
    print("         BENCH_STAGES=1 after training, the time and GPU energy of the parts of a step at 2/3 and full")
    print("           resolution, the rasterizer and the whole step with 16-px and 8-px tiles")
    print("         STAGE_TIMING=1 waits for the GPU after each stage and logs the stage times")
    print("         gpu energy= in the training log is the IOReport GPU energy (system-wide value)")
    print("")
    print("  splatelier gs-mesh <dataset.valset> <trained.ply>")
    print("    The MESH_OBJ (MVS depth) / MESH_APP (the app's mesh) meshes from a PLY that train-capture wrote, without")
    print("    training (BA/MVS are redone from the valset).")
    print("")
    print("  splatelier mesh-eval <dataset.valset> <mesh.obj>...")
    print("    Compares meshes on the views train-capture held out (EVAL_HOLDOUT, default 8): coverage, PSNR of")
    print("    the vertex colors, agreement with the views' MVS depth, roughness; then plane RMS / robust σ,")
    print("    normal RMS and corner error against the large planes found on the first mesh. EVAL_SCALE,")
    print("    EVAL_IMAGES=<dir> (also the planes and their signed distance, ±8 mm).")
    print("")
    print("  splatelier holdout-views <dataset.valset> <outDir> <a.ply> <b.ply>")
    print("    Per held-out view PSNR of two trained PLYs, and the views where b loses most (EVAL_SPLIT).")
    print("")
    print("  splatelier compare-views <dataset.valset> <outDir> <before.ply> <after.ply> <before.obj> <after.obj>")
    print("    Photo, splat renders and shaded meshes at 3 held-out views, with turns.json to stand them up.")
    print("")
    print("  splatelier dump-sparse <dataset.valset> <output.ply>")
    print("    Writes the .valset sparse points (ORB+BA refined) as a gaussian PLY for inspection in a viewer.")
    print("")
    print("  splatelier export-colmap <dataset.valset> <outDir>")
    print("    Writes the views train-capture trains on as a COLMAP scene (PINHOLE, principal point centred by")
    print("    cropping, usual 3DGS axes) with its seed points, for training with another 3DGS trainer; the views")
    print("    it holds out go to <outDir>/heldout and the split to <outDir>/split.json (EVAL_HOLDOUT, default 8,")
    print("    EVAL_SPLIT, VIEW_CAP, EVAL_HOLDOUT_ALL as in train-capture).")
    print("")
    print("  splatelier eval-holdout <exportDir> <model.ply | renders dir>...")
    print("    Scores models trained on an export-colmap scene on its held-out views (the export's photos,")
    print("    poses and intrinsics) with train-capture's held-out metrics. A renders dir holds PNGs of")
    print("    <exportDir>/heldout/images (00000.png... in name order). EVAL_SET=training scores the training")
    print("    views; EVAL_PNG=<dir> writes the first views.")
    print("")
    print("  splatelier render-poses <trained.ply> <pose_dump.json> <outDir> <frame>...")
    print("    Renders a trained PLY from the poses of a train-capture POSE_DUMP at the given frames (0-based,")
    print("    time order) to <outDir>/<frame>_render.png, to compare with the frames' photos.")
    print("")
    print("  splatelier view <ply>")
    print("    Open a window and render a .ply (or .splat/.spz) with MetalSplatter.")
    print("    Drag to orbit, scroll to zoom; close the window to quit.")
    print("    env: VIEWER_TRANSPARENCY=sorted|stochastic|movement (default movement = stochastic alpha only while interacting)")
    print("")
    print("  splatelier view-cad <model.{step,stp}> [splats.ply]")
    print("    Open the app's viewer in a window with a CAD model (STEP), optionally over splats; click it to place it.")
    print("    STEP import needs StepMesh.xcframework (scripts/build-stepmesh.sh).")
    print("")
    print("  splatelier convert <in.ply> <out.{ply,compressed.ply,spz,splat,glb,sog,usda}> [shDegree]")
    print("    Convert a trained PLY to another splat format, picked by the output extension.")
    print("    Keeps every SH band the PLY has unless [shDegree] (0-3) lowers it. SOG and GLB need")
    print("    no viewer support here; the <base>.background.json sidecar is read and, for")
    print("    PLY/SPZ/.splat, written. env: SOG_ITERATIONS=<n> (SH k-means, default 10)")
    print("")
    print("  splatelier train-view <colmap_scene_dir> [iterations] [maxDim] [maxPoints] [output.ply] [capMax] [init] [replayCache]")
    print("    Train with MCMC densification in a live window that updates as it")
    print("    optimizes. Same training as `train`; pass output.ply to also save the")
    print("    final model when training finishes. Accepts the same [init] and")
    print("    [replayCache] values as `train`.")
    print("")
    print("note: training uses the GPU via MLX, which needs the Metal library that")
    print("only an Xcode build produces. `swift run` will fail to find it; build the")
    print("executable with xcodebuild (or run the env-gated training test).")
}

let args = CommandLine.arguments
guard args.count >= 2 else { usage(); exit(0) }

// Positional-argument parser. Unknown tokens print an error and exit(2) so a typo doesn't silently
// fall through to the default path. Don't change the positional order (compatibility).
func parseInitKind(_ token: String) -> TrainingDriver.InitKind {
    switch token.lowercased() {
    case "iso", "isotropic", "gsplat": return .gsplatIsotropic
    case "disc", "pocketgs", "pocketgs-disc": return .pocketGSDisc()
    default:
        FileHandle.standardError.write(Data(
            "error: unknown [init] value '\(token)' (expected: iso | disc)\n".utf8))
        exit(2)
    }
}

func parseReplayCache(_ token: String) -> Bool {
    switch token.lowercased() {
    case "true", "on", "yes", "1", "replay", "pocketgs-t": return true
    case "false", "off", "no", "0": return false
    default:
        FileHandle.standardError.write(Data(
            "error: unknown [replayCache] value '\(token)' (expected: true | false)\n".utf8))
        exit(2)
    }
}

/// The prior σ of the frames' principal points in BA that `BA_PRINCIPAL_POINT` asks for: the app's when
/// unset, nil (ARKit's principal points) for 0.
func principalPointSigmaSetting() -> Float? {
    CaptureBA.principalPointSigma(setting: ProcessInfo.processInfo.environment["BA_PRINCIPAL_POINT"])
}

/// What `BA_SPARSE` asks for at captures with few corners: the app's pose stage for them when unset, nil (the usual one) for 0.
func sparseFeaturesSetting() -> CaptureBA.SparseFeatureParameters? {
    CaptureBA.sparseFeatures(setting: ProcessInfo.processInfo.environment["BA_SPARSE"])
}

/// The prior σ of the focal lengths' scale in BA that `BA_FOCAL` asks for: the app's when unset, nil
/// (ARKit's focal lengths) for 0.
func focalSigmaSetting() -> Float? {
    CaptureBA.focalSigma(setting: ProcessInfo.processInfo.environment["BA_FOCAL"])
}

/// Whether BA measures guided tracks and solves again with them (`BA_GUIDED_TRACKS`: 1 on, 0 off); nil when unset, which
/// means with the wide-angle loop closure only.
func guidedTracksSetting() -> Bool? { ProcessInfo.processInfo.environment["BA_GUIDED_TRACKS"].map { $0 != "0" } }

/// Value of `MVS_COVIS`: "off" etc. gives nil (pick references by camera position only); a number
/// is the lower bound on covisibility (0...1).
func mvsCovisibility(_ token: String) -> Float? {
    if ["0", "off", "no", "false"].contains(token.lowercased()) { return nil }
    guard let v = Float(token), v > 0, v <= 1 else {
        FileHandle.standardError.write(Data(
            "error: unknown MVS_COVIS value '\(token)' (expected: 0<v<=1 | off)\n".utf8))
        exit(2)
    }
    return v
}

/// `[geometryPrior]`. The input point cloud is COLMAP only, but the argument stays to keep the
/// order of later positional arguments.
func validateGeometryPrior(_ token: String) {
    guard token.lowercased() == "colmap" else {
        FileHandle.standardError.write(Data(
            "error: unknown [geometryPrior] value '\(token)' (expected: colmap)\n".utf8))
        exit(2)
    }
}

/// Resolves `[densification]` to a strategy. `capMax` is used only by the paths that densify.
func parseDensificationKind(
    _ token: String,
    capMax: Int,
    iterations: Int
) -> (any DensificationStrategy)? {
    switch token.lowercased() {
    case "mcmc": return MCMCStrategy.scaled(iterations: iterations, capMax: capMax)
    case "mcmc-fixed", "fixed", "fixed-count", "nogrowth", "no-growth", "pocketgs":
        return MCMCStrategy.fixedCount()
    case "igsplus", "igs+", "improvedgs+":
        return IGSPlusStrategy.scaled(iterations: iterations, capMax: capMax)
    case "hybrid":
        // Same as the app's Hybrid (IGS+ LAS growth + MCMC dead prune + cleanup of bloated blobs).
        var s = IGSPlusStrategy.scaled(iterations: iterations, capMax: capMax)
        s.pruneDeadGaussians = true
        s.bloatScaleMultiple = 100
        return s
    case "none", "off", "no", "0": return nil
    default:
        FileHandle.standardError.write(Data(
            "error: unknown [densification] value '\(token)' (expected: mcmc | mcmc-fixed | igsplus | none)\n".utf8))
        exit(2)
    }
}

// GPU energy meter (IOReport). The training profiler reports GPU energy per iter for each window.
#if os(macOS)
let gpuEnergyMeter = GPUEnergyMeter()
if let meter = gpuEnergyMeter {
    TrainingDriver.gpuEnergyReader = { meter.joules() }
}
#endif

// STAGE_TIMING=1: wait for the GPU after each render stage so the profile reports per-stage times
// (adds idle time between stages).
GaussianRenderer.stageTiming = ProcessInfo.processInfo.environment["STAGE_TIMING"] == "1"

// SPLATELIER_SH_DEGREE=1|2|3: foreground SH degree the models carry (experiment; default 2). Set
// before any model is made, since it fixes the shape of shN.
if let degree = ProcessInfo.processInfo.environment["SPLATELIER_SH_DEGREE"].flatMap({ Int($0) }) {
    GaussianModel.configuredShDegree = degree
    print("foreground SH degree: \(GaussianModel.maxShDegree) (\(GaussianModel.shRestBands) rest bands)")
}


// THERMAL_SIM=nominal|fair|serious: pins the thermalState seen by the thermal guard and reproduces
// on the Mac iOS's slowdown at serious (sleep between steps).
if let token = ProcessInfo.processInfo.environment["THERMAL_SIM"]?.lowercased() {
    switch token {
    case "nominal": TrainingDriver.simulatedThermalState = .nominal
    case "fair": TrainingDriver.simulatedThermalState = .fair
    case "serious": TrainingDriver.simulatedThermalState = .serious
    default:
        FileHandle.standardError.write(Data(
            "error: unknown THERMAL_SIM value '\(token)' (expected: nominal | fair | serious)\n".utf8))
        exit(2)
    }
}

switch args[1] {
case "train":
    guard args.count >= 4 else { usage(); exit(1) }
    let dir = URL(fileURLWithPath: args[2])
    let outputPLY = URL(fileURLWithPath: args[3])
    let iterations = args.count > 4 ? (Int(args[4]) ?? 500) : 500
    let maxDim = args.count > 5 ? (Int(args[5]) ?? 512) : 512
    let maxPoints = args.count > 6 ? (Int(args[6]) ?? 30_000) : 30_000
    let capMax = args.count > 7 ? (Int(args[7]) ?? 1_000_000) : 1_000_000
    let opacityRegArg: Float = args.count > 8 ? (Float(args[8]) ?? 0.01) : 0.01
    let scaleRegArg: Float = args.count > 9 ? (Float(args[9]) ?? 0.01) : 0.01
    let initKind = args.count > 10 ? parseInitKind(args[10]) : .gsplatIsotropic
    let useReplayCache = args.count > 11 ? parseReplayCache(args[11]) : false
    if args.count > 12 { validateGeometryPrior(args[12]) }
    // MCMCStrategy's raw defaults (start 500 / stop 25000) never fire within 500 iters, so
    // scale them so refinement runs over 10–80% of the horizon.
    let densificationStrategy: (any DensificationStrategy)? = args.count > 13
        ? parseDensificationKind(args[13], capMax: capMax, iterations: iterations)
        : MCMCStrategy.scaled(iterations: iterations, capMax: capMax)
    let initLabel: String = {
        switch initKind {
        case .gsplatIsotropic: return "iso"
        case .pocketGSDisc: return "disc"
        }
    }()
    let densLabel: String = {
        if densificationStrategy == nil { return "none" }
        if densificationStrategy is IGSPlusStrategy { return "igsplus" }
        // fixedCount is identified by growthFactor=1.0.
        if let m = densificationStrategy as? MCMCStrategy, m.growthFactor == 1.0 {
            return "mcmc-fixed"
        }
        return "mcmc"
    }()
    FileHandle.standardError.write(Data(
        ("config: init=\(initLabel) replayCache=\(useReplayCache) "
         + "densification=\(densLabel)\n").utf8))
    MLX.Memory.peakMemory = 0
    let memStart = MLX.Memory.snapshot()
    do {
        let result = try TrainingDriver.trainColmap(
            sceneDirectory: dir,
            iterations: iterations,
            maxImageDimension: maxDim,
            maxPoints: maxPoints,
            strategy: densificationStrategy,
            opacityReg: opacityRegArg,
            scaleReg: scaleRegArg,
            initKind: initKind,
            useReplayCache: useReplayCache,
            outputPLY: outputPLY
        )
        let finalLoss = result.lossHistory.last ?? -1
        let memEnd = MLX.Memory.snapshot()
        let mb = { (b: Int) in String(format: "%.1f", Double(b) / (1024 * 1024)) }
        print("done: \(result.gaussianCount) gaussians, \(result.viewCount) views, "
            + "final loss \(finalLoss)")
        print("GPU mem: peak=\(mb(memEnd.peakMemory))M  active=\(mb(memEnd.activeMemory))M  "
            + "cache=\(mb(memEnd.cacheMemory))M  (start active=\(mb(memStart.activeMemory))M)")
    } catch {
        print("training failed: \(error)")
        exit(1)
    }

case "instantgs-parity":
    // Component checks of the InstantGS Metal port against CUDA reference dumps (InstantGSParity.swift).
    guard args.count >= 3 else {
        print("usage: splatelier instantgs-parity <dump folder> [step|init|structure|stats|densify|train] [options...]")
        exit(1)
    }
    do {
        try InstantGSParity.run(dump: URL(fileURLWithPath: args[2]), component: args.count > 3 ? args[3] : nil,
                                options: Array(args.dropFirst(4)),
                                log: { FileHandle.standardError.write(Data(($0 + "\n").utf8)) })
    } catch {
        print("instantgs-parity failed: \(error)")
        exit(1)
    }

case "instantgs-train":
    // Trains a COLMAP scene with InstantGS and writes its float PLY (InstantGSTrain.swift).
    guard args.count >= 4 else {
        print("usage: splatelier instantgs-train <colmap_scene_dir> <output.ply> [--<upstream_argument> value ...] "
              + "[--preset quality] [--renders <dir>]")
        exit(1)
    }
    do {
        try runInstantGSTrain(Array(args.dropFirst(2)))
    } catch {
        print("instantgs-train failed: \(error)")
        exit(1)
    }

case "train-capture":
    // Re-train an iOS validation dataset (.valset) on the Mac with the app's configuration
    // (CaptureTraining.AppPreset, train's defaults). The env variables are knobs for A/B.
    guard args.count >= 4 else {
        print("usage: splatelier train-capture <dataset.valset> <output.ply> "
              + "[iterations=app recommendation] [densification=hybrid] [lambdaSSIM=0.5]")
        exit(1)
    }
    let valsetURL = URL(fileURLWithPath: args[2])
    let outputPLY = URL(fileURLWithPath: args[3])
    // EVAL_SPLIT=<split.json> with EVAL_HOLDOUT: train on that run's views and hold out the same ones.
    if let path = ProcessInfo.processInfo.environment["EVAL_SPLIT"],
       let data = try? Data(contentsOf: URL(fileURLWithPath: path)),
       let split = try? JSONDecoder().decode(EvaluationSplit.self, from: data) {
        CaptureTraining.fixedEvaluationSplit = (Set(split.training), Set(split.heldOut))
    }
    let env = ProcessInfo.processInfo.environment
    let capMax = env["CAP_MAX"].flatMap { Int($0) } ?? CaptureTraining.AppPreset.defaultGaussianCap
    // MEM_PROBE=1: memory lines at the pipeline's stage boundaries (ProcessMemoryProbe).
    if env["MEM_PROBE"] == "1" { ProcessMemoryProbe.start() }
    // <start>[,<end>] for MCMC_SCALE_LR (a single value means constant).
    func scaleLRPair(_ key: String) -> (start: Float, end: Float)? {
        guard let lr = env[key]?.split(separator: ",").compactMap({ Float($0) }),
              let start = lr.first else { return nil }
        return (start, lr.count > 1 ? lr[1] : start)
    }
    // [lambdaSSIM] or LAMBDA_SSIM=<λ> (the env keeps the app's densification).
    let lambdaSSIM: Float = args.count > 6
        ? (Float(args[6]) ?? CaptureTraining.AppPreset.lambdaSSIM)
        : (env["LAMBDA_SSIM"].flatMap { Float($0) } ?? CaptureTraining.AppPreset.lambdaSSIM)
    MLX.Memory.peakMemory = 0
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
        // POSE_SOURCE=capture: start from ARKit's streamed poses at capture time instead of the
        // anchors' final poses (frames saved without them keep the anchor pose).
        if env["POSE_SOURCE"] == "capture" {
            let withCapture = scene.frames.filter { $0.captureViewmat != nil }.count
            scene = scene.withFrames(scene.frames.map { f in f.captureViewmat.map(f.withViewmat) ?? f })
            FileHandle.standardError.write(Data(
                "POSE_SOURCE=capture: \(withCapture)/\(scene.frames.count) frames use the streamed capture-time pose\n".utf8))
        }
        // Default: the app's recommendation for the capture's frame count.
        let iterations = (args.count > 4 ? Int(args[4]) : nil)
            ?? CaptureTraining.recommendedIterations(frameCount: scene.frames.count, mvs: true)
        // [densification] (args[5]) picks one of the `train` strategies. Otherwise
        // DENSIFY=hybrid (the app's, default) | igsplus (the app's schedule without the dead prune) |
        // growth | relocate | prune (MCMC, for comparison).
        let densificationStrategy: (any DensificationStrategy)? = {
            if args.count > 5 {
                return parseDensificationKind(args[5], capMax: capMax, iterations: iterations)
            }
            let horizon = max(1, iterations)
            let mode = env["DENSIFY"]?.lowercased() ?? "hybrid"
            switch mode {
            case "igsplus", "igs+", "hybrid":
                var s = CaptureTraining.AppPreset.strategy(iterations: iterations, cap: capMax)
                if mode != "hybrid" {
                    s.pruneDeadGaussians = false
                    s.bloatScaleMultiple = 0
                }
                return s
            case "relocate", "prune":
                // Fixed count: no growth, dead Gaussians relocated or pruned.
                let start = max(50, horizon / 60)
                var s = MCMCStrategy.fixedCount(
                    refineStartIter: start,
                    refineStopIter: max(start + 1, (horizon * 4) / 5),
                    refineEvery: max(50, horizon / 60),
                    minOpacity: 0.005,
                    relocateDeadGaussians: mode == "relocate",
                    pruneDeadGaussians: mode == "prune",
                    seed: 0)
                // MCMC_SCALE_LR=<start>[,<end>]: give MCMC a decaying scale LR (for experiments).
                s.scaleLRSchedule = scaleLRPair("MCMC_SCALE_LR")
                return s
            default:
                // MCMC growth toward capMax.
                var s = MCMCStrategy(
                    capMax: capMax,
                    refineStartIter: max(50, horizon / 20),
                    refineStopIter: max(100, (horizon * 9) / 10),
                    refineEvery: max(10, horizon / 60),
                    minOpacity: 0.005)
                s.scaleLRSchedule = scaleLRPair("MCMC_SCALE_LR")
                return s
            }
        }()
        let logErr: (String) -> Void = { FileHandle.standardError.write(Data(($0 + "\n").utf8)) }
        let geometry = try CaptureTraining.prepareGeometry(
            scene: scene,
            // UNDISTORT_MIN_TRACK=2 also uses points seen in only 2 views for distortion estimation
            // (default 3; for checking when it is rejected for lack of edge observations).
            lensDistortion: .init(minTrackLength: env["UNDISTORT_MIN_TRACK"].flatMap { Int($0) } ?? 3),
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
                if let v = env["MOTION_BLUR_MAX"].flatMap({ Float($0) }) { p.maxMotionBlurPixels = v }
                if env["FQ_LOG_ALL"] == "1" { p.logDropLimit = Int.max }
                return p
            }(),
            mvsParameters: {
                var p = CaptureTraining.MVSMode.mvsParameters
                // MVS_FVMIN / MVS_M override the number of agreeing views / views in the multi-view
                // cost, MVS_DEDUP the voxel, MVS_CONF the confidence threshold and MVS_COVIS the lower
                // bound on reference covisibility (off disables).
                if env["MVS_FVMIN"] != nil || env["MVS_M"] != nil {
                    p = CostVolumeMVS.Parameters.mobile3DRecon(
                        m: env["MVS_M"].flatMap { Int($0) } ?? 5,
                        voxelDedupSize: p.voxelDedupSize,
                        fusionConsistency: CostVolumeMVS.FusionConsistency(
                            vMin: env["MVS_FVMIN"].flatMap { Int($0) } ?? 3),
                        refSelection: p.refSelection)
                }
                if let d = env["MVS_DEDUP"].flatMap({ Float($0) }) { p.voxelDedupSize = d }
                if let c = env["MVS_CONF"].flatMap({ Float($0) }) { p.confidenceThreshold = c }
                if let c = env["MVS_COVIS"] { p.refSelection.minCovisibility = mvsCovisibility(c) }
                // MVS_BAND=<factor>:<hypotheses>:<halfWidth> (the app: 4:8:0.06): coarse-to-fine MVS,
                // the whole range at 1/factor of MVS_DOWNSCALE's resolution, then a narrow band;
                // MVS_BAND=0 one pass (use MVS_DOWNSCALE=4 for the former default).
                if let v = env["MVS_BAND"], ["0", "off", "no", "false"].contains(v.lowercased()) {
                    p.bandRefinement = nil
                } else if let v = env["MVS_BAND"] {
                    let f = v.split(separator: ":").map(String.init)
                    p.bandRefinement = CostVolumeMVS.BandRefinement(
                        factor: f.count > 0 ? Int(f[0]) ?? 2 : 2,
                        hypotheses: f.count > 1 ? Int(f[1]) ?? 16 : 16,
                        halfWidth: f.count > 2 ? Float(f[2]) ?? 0.04 : 0.04)
                }
                return p
            }(),
            // MVS_DOWNSCALE=<s>: downscale MVS input to 1/s. Unset = auto (long side ~640px), 1 =
            // full size.
            mvsDownscale: env["MVS_DOWNSCALE"].flatMap { Int($0) },
            // POSE_DUMP=<path.json> writes poses before and after BA (for evaluating pose
            // accuracy).
            poseDumpURL: env["POSE_DUMP"].map { URL(fileURLWithPath: $0) },
            // POSE_SOURCE=arkit: MVS and training use the ARKit poses instead of the BA poses
            // (BA still runs, for the frame set and lens undistortion).
            revertToARKitPoses: env["POSE_SOURCE"]?.lowercased() == "arkit",
            log: logErr)
        let result = try CaptureTraining.train(
            geometry: geometry,
            iterations: iterations,
            // TILE_SIZE=<px>: rasterizer tile size (the app's by default).
            tileSize: env["TILE_SIZE"].flatMap { Int($0) } ?? CaptureTraining.AppPreset.tileSize,
            strategy: densificationStrategy,
            // REG=<w>: overrides the opacity / scale regularization weight.
            opacityReg: env["REG"].flatMap { Float($0) } ?? CaptureTraining.AppPreset.regularization,
            scaleReg: env["REG"].flatMap { Float($0) } ?? CaptureTraining.AppPreset.regularization,
            lambdaSSIM: lambdaSSIM,
            // SH_LR=<lr>: overrides the view-dependent SH learning rate.
            shNLR: env["SH_LR"].flatMap { Float($0) } ?? CaptureTraining.AppPreset.shNLearningRate,
            // EVAL_HOLDOUT=N: holds out 1 in N images from training and logs held-out PSNR.
            evalHoldoutEvery: env["EVAL_HOLDOUT"].flatMap { Int($0) } ?? 0,
            // EVAL_HOLDOUT_ALL=1: take the held-out views from all frames before thinning to
            // VIEW_CAP, so the held-out set is the same for every VIEW_CAP.
            evalHoldoutBeforeViewSelection: ["1", "on", "yes", "true"].contains(
                env["EVAL_HOLDOUT_ALL"]?.lowercased() ?? ""),
            // EVAL_RAW=1: also evaluates held-out on the images as captured (compares with/without
            // undistortion against the same ground truth).
            evalAgainstCapturedImages: ["1", "on", "yes", "true"].contains(env["EVAL_RAW"]?.lowercased() ?? ""),
            replayKMax: CaptureTraining.AppPreset.replayKMax,
            // INIT_CAP=<n>: initial Gaussian count cap (default 5/6 of CAP_MAX, as in the app).
            // VIEW_CAP=<n>: cap on training views (0 = all frames). Default: the app's 0.4 view/frame,
            // at least 120.
            trainingViewCap: env["VIEW_CAP"].flatMap { Int($0) },
            maxInitGaussians: env["INIT_CAP"].flatMap { Int($0) }
                ?? CaptureTraining.AppPreset.initialGaussianCap(cap: capMax),
            // LIDAR_COLOR=0: leave the LiDAR seed points mid-grey (colored from the images as in the
            // app).
            lidarColors: env["LIDAR_COLOR"] != "0",
            // SURFACE_MASK=0: pixels where LiDAR or MVS measured a surface may be background again
            // (as in the app they are kept out of the background mask and their alpha is pulled to
            // 1). MVS_SURFACE=0 / LIDAR_SURFACE=0: LiDAR / MVS alone marks them. SURFACE_ALPHA=<w>:
            // weight of the pull to 1 (0 disables it).
            surfaceMask: env["SURFACE_MASK"] != "0",
            mvsSurfaceMask: env["MVS_SURFACE"] != "0",
            lidarSurfaceMask: env["LIDAR_SURFACE"] != "0",
            // SPARSE_SURFACE=0: the sparse points do not mark measured surface.
            sparseSurfaceMask: env["SPARSE_SURFACE"] != "0",
            // SPARSE_SEED=0: no BA points fill the seed's MVS / LiDAR gaps.
            sparseSeed: env["SPARSE_SEED"] != "0",
            surfaceAlphaWeight: env["SURFACE_ALPHA"].flatMap { Float($0) } ?? 0.15,
            // C2F=<fraction>: share of iterations at 1/C2F_FACTOR of the captured resolution.
            // FINE_RES=<num>/<den> | full: resolution of the rest. The defaults are the app's (0.5,
            // 1/3 and 2/3: the coarse phase is half the fine resolution); with FINE_RES the coarse
            // factor is 2.
            coarseToFineFactor: env["C2F_FACTOR"].flatMap { Int($0) }
                ?? (env["FINE_RES"] == nil ? CaptureTraining.AppPreset.coarseToFineFactor : 2),
            coarseToFineFraction: env["C2F"].flatMap { Float($0) } ?? CaptureTraining.AppPreset.coarseToFineFraction,
            fineResample: {
                if let v = env["FINE_RES"] {
                    if v.lowercased() == "full" { return (1, 1) }
                    let p = v.split(separator: "/").compactMap { Int($0) }
                    if p.count == 2, p[0] > 0, p[1] >= p[0] { return (p[0], p[1]) }
                }
                return CaptureTraining.AppPreset.fineResample
            }(),
            // FINAL_RES=<num>/<den> | full | off with FINAL_FRAC=<fraction>: the last fraction of
            // the iterations at that resolution (the app's by default).
            finalResample: {
                let preset = CaptureTraining.AppPreset.finalResample
                guard let v = env["FINAL_RES"] else {
                    guard let f = env["FINAL_FRAC"].flatMap({ Float($0) }) else { return preset }
                    return preset.map { (f, $0.num, $0.den) }
                }
                if v.lowercased() == "off" { return nil }
                let frac = env["FINAL_FRAC"].flatMap { Float($0) } ?? preset?.fraction ?? 0.25
                if v.lowercased() == "full" { return (frac, 1, 1) }
                let p = v.split(separator: "/").compactMap { Int($0) }
                return p.count == 2 && p[0] > 0 && p[1] >= p[0] ? (frac, p[0], p[1]) : nil
            }(),
            outputPLY: outputPLY,
            // SEED_PLY=<path>: writes the pre-training seed point cloud + cameras.
            seedInspectionPLY: env["SEED_PLY"].map { URL(fileURLWithPath: $0) },
            // Geometric regularization (G³S surface depth with normal consistency and the MVS
            // depth), on as in the app; GEO_REG=0 turns it off. GEO_WN / GEO_WMVS weights,
            // GEO_START fraction, GEO_EVERY, GEO_PROFILE gof|solid, GEO_DEPTH_ITERS,
            // GEO_SAMPLE_WIDTH, GEO_PROFILE_STAGES=1.
            geometryRegularization: {
                if ["0", "off", "no", "false"].contains(env["GEO_REG"]?.lowercased() ?? "") { return nil }
                guard var g = CaptureTraining.AppPreset.geometryRegularization else { return nil }
                if let v = env["GEO_WN"].flatMap({ Float($0) }) { g.normalWeight = v }
                if let v = env["GEO_WMVS"].flatMap({ Float($0) }) { g.mvsDepthWeight = v }
                // GEO_MVS_TRUNC=<r>: leave samples more than r (relative) off the MVS depth out of its loss.
                if let v = env["GEO_MVS_TRUNC"].flatMap({ Float($0) }) { g.mvsTruncation = v > 0 ? v : nil }
                if let v = env["GEO_START"].flatMap({ Float($0) }) { g.startFraction = v }
                if let v = env["GEO_EVERY"].flatMap({ Int($0) }) { g.every = max(1, v) }
                if env["GEO_PROFILE"] == "gof" { g.depth.profile = .opacityField }
                if let v = env["GEO_DEPTH_ITERS"].flatMap({ Int($0) }) { g.depth.bisectionIterations = v }
                if let v = env["GEO_SAMPLE_WIDTH"].flatMap({ Int($0) }) { g.sampleWidth = v }
                GeometryRegularization.profileStages = env["GEO_PROFILE_STAGES"] == "1"
                return g
            }(),
            // Per-frame exposure / white balance gains (on as in the app; PHOTO_GAIN=0 turns them off).
            // PHOTO_GAIN_START fraction of iterations before they are fitted, PHOTO_GAIN_RATE, and
            // PHOTO_GAIN_MAX (stops) the bound.
            photometricGains: {
                if ["0", "off", "no", "false"].contains(env["PHOTO_GAIN"]?.lowercased() ?? "") { return nil }
                var g = CaptureTraining.AppPreset.photometricGains ?? PhotometricGainConfig()
                if let v = env["PHOTO_GAIN_START"].flatMap({ Float($0) }) { g.startFraction = v }
                if let v = env["PHOTO_GAIN_RATE"].flatMap({ Float($0) }) { g.rate = v }
                if let v = env["PHOTO_GAIN_MAX"].flatMap({ Float($0) }) { g.maxLogGain = v * Float(log(2.0)) }
                return g
            }(),
            log: logErr
        )
        // With EVAL_HOLDOUT the meshes leave out the MVS depth of the held-out views too, so
        // `mesh-eval` compares them on views none of them saw.
        // The split is also written to <output>.split.json for mesh-eval / gs-mesh (EVAL_SPLIT).
        let holdoutEvery = env["EVAL_HOLDOUT"].flatMap { Int($0) } ?? 0
        var heldOutViews: Set<[Float]> = []
        if holdoutEvery > 1 {
            let split = CaptureTraining.evaluationSplit(
                geometry: geometry, holdoutEvery: holdoutEvery,
                trainingViewCap: env["VIEW_CAP"].flatMap { Int($0) },
                holdoutBeforeSelection: ["1", "on", "yes", "true"].contains(env["EVAL_HOLDOUT_ALL"]?.lowercased() ?? ""))
            heldOutViews = Set(split.heldOut.map(\.viewmat))
            try EvaluationSplit.write(
                training: split.training, heldOut: split.heldOut,
                to: outputPLY.deletingPathExtension().appendingPathExtension("split.json"))
        }
        // MESH_OBJ=<path.obj>: after training, build the mesh as the app does
        // (MESH_* knobs in MeshCapture.swift).
        if let meshOBJ = env["MESH_OBJ"].map({ URL(fileURLWithPath: $0) }),
           !(try writeCaptureMesh(geometry: geometry, session: result.session,
                                  sourceName: valsetURL.lastPathComponent,
                                  to: meshOBJ, excluding: heldOutViews, log: logErr)) {
            logErr("mesh: no surface reconstructed")
        }
        // BENCH_STAGES=1: GPU energy of the parts of a step on the trained model (StepBenchmark.swift).
        if env["BENCH_STAGES"] == "1", let session = result.session {
            TrainingDriver.benchmarkStepStages(session: session, log: logErr)
        }
        // MESH_CAMERAS_OUT=<cameras.json>: the app's mesh cameras (its training views, none held out) from this
        // run's poses, in gs-mesh's format, so `mesh-app` meshes the model with the poses it was trained on.
        if let url = env["MESH_CAMERAS_OUT"].map({ URL(fileURLWithPath: $0) }) {
            try writeMeshCameras(CaptureTraining.evaluationSplit(geometry: geometry, holdoutEvery: 0).training, to: url)
        }
        let finalLoss = result.lossHistory.last ?? -1
        let mem = MLX.Memory.snapshot()
        let mb = { (b: Int) in String(format: "%.1f", Double(b) / (1024 * 1024)) }
        print("done: \(result.gaussianCount) gaussians, \(result.viewCount) views, "
            + "final loss \(finalLoss)")
        print("wrote \(outputPLY.path)")
        print("GPU mem: peak=\(mb(mem.peakMemory))M  active=\(mb(mem.activeMemory))M")
    } catch {
        print("train-capture failed: \(error)")
        exit(1)
    }

case "mesh-eval":
    // Meshes compared on the views train-capture held out (MeshEvaluation.swift).
    guard args.count >= 4 else {
        print("usage: splatelier mesh-eval <dataset.valset> <mesh.obj>...  (EVAL_HOLDOUT / EVAL_SCALE / EVAL_IMAGES)")
        exit(1)
    }
    do {
        try runMeshEvaluation(
            valsetURL: URL(fileURLWithPath: args[2]), meshURLs: args[3...].map { URL(fileURLWithPath: $0) },
            log: { FileHandle.standardError.write(Data(($0 + "\n").utf8)) })
    } catch {
        print("mesh-eval failed: \(error)")
        exit(1)
    }

case "compare-views":
    // Photo, splat renders and meshes side by side at 3 held-out views (CompareViews.swift).
    guard args.count >= 8 else {
        print("usage: splatelier compare-views <dataset.valset> <outDir> <before.ply> <after.ply> <before.obj> <after.obj>  (EVAL_SPLIT)")
        exit(1)
    }
    do {
        try runCompareViews(valsetURL: URL(fileURLWithPath: args[2]), outDir: URL(fileURLWithPath: args[3]),
                            plyURLs: args[4...5].map { URL(fileURLWithPath: $0) },
                            objURLs: args[6...7].map { URL(fileURLWithPath: $0) },
                            log: { FileHandle.standardError.write(Data(($0 + "\n").utf8)) })
    } catch {
        print("compare-views failed: \(error)")
        exit(1)
    }

case "holdout-views":
    // Two trained PLYs compared view by view on the held-out views (SplatHoldoutViews.swift).
    guard args.count >= 6 else {
        print("usage: splatelier holdout-views <dataset.valset> <outDir> <a.ply> <b.ply>  (EVAL_SPLIT / EVAL_HOLDOUT)")
        exit(1)
    }
    do {
        try runHoldoutViews(valsetURL: URL(fileURLWithPath: args[2]), outDir: URL(fileURLWithPath: args[3]),
                            plyURLs: args[4...5].map { URL(fileURLWithPath: $0) },
                            log: { FileHandle.standardError.write(Data(($0 + "\n").utf8)) })
    } catch {
        print("holdout-views failed: \(error)")
        exit(1)
    }

case "gs-mesh":
    // Meshes from an already trained PLY, without training (MeshCapture.swift).
    guard args.count >= 4 else {
        print("usage: splatelier gs-mesh <dataset.valset> <trained.ply>  (MESH_OBJ / MESH_APP / MESH_CAMERAS_OUT)")
        exit(1)
    }
    do {
        try runGaussianMeshCommand(
            valsetURL: URL(fileURLWithPath: args[2]), plyURL: URL(fileURLWithPath: args[3]),
            log: { FileHandle.standardError.write(Data(($0 + "\n").utf8)) })
    } catch {
        print("gs-mesh failed: \(error)")
        exit(1)
    }

case "mesh-app":
    // The app's mesh from a trained PLY and gs-mesh's MESH_CAMERAS_OUT, without intake / BA / MVS (MeshApp.swift).
    guard args.count >= 5 else {
        print("usage: splatelier mesh-app <cameras.json> <trained.ply> <out.obj>  (MESH_* / GOF_* knobs)")
        exit(1)
    }
    do {
        try runMeshAppCommand(
            camerasURL: URL(fileURLWithPath: args[2]), plyURL: URL(fileURLWithPath: args[3]),
            outputOBJ: URL(fileURLWithPath: args[4]),
            log: { FileHandle.standardError.write(Data(($0 + "\n").utf8)) })
    } catch {
        print("mesh-app failed: \(error)")
        exit(1)
    }

case "dump-sparse":
    // Turns the .valset's sparse points (ORB + BA refined) into a gaussian PLY.
    guard args.count >= 4 else {
        print("usage: splatelier dump-sparse <dataset.valset> <output.ply>")
        exit(1)
    }
    let valsetURL = URL(fileURLWithPath: args[2])
    let outputPLY = URL(fileURLWithPath: args[3])
    do {
        let logErr: (String) -> Void = { FileHandle.standardError.write(Data(($0 + "\n").utf8)) }
        let scene = try CaptureDatasetStore.load(from: valsetURL)
        logErr("loaded \(scene.frames.count) frames, \(scene.sparsePoints.count) raw sparse points")
        // Same BA as training.
        let refined = try CaptureBA.refine(scene: scene, log: logErr)
        let pts: [SIMD3<Float>] = (refined.baRefinedPoints?.isEmpty == false)
            ? refined.baRefinedPoints! : scene.sparsePoints
        guard !pts.isEmpty else { print("dump-sparse: no sparse points"); exit(1) }
        var flat = [Float](); flat.reserveCapacity(pts.count * 3)
        for p in pts { flat.append(p.x); flat.append(p.y); flat.append(p.z) }
        let positions = MLXArray(flat, [pts.count, 3])
        // No color information, so uniform gray.
        let colors = MLXArray([Float](repeating: 0.7, count: pts.count * 3), [pts.count, 3])
        let model = GaussianModel.fromPointCloud(positions: positions, colors: colors)
        // The capture's world is Y-up; written turned to the usual 3DGS axes like a trained PLY.
        let stats = try PLYWriter.writeGaussianPLY(model: model, to: outputPLY, yUpWorld: true)
        print("dump-sparse: wrote \(stats.kept) sparse points (BA-refined "
            + "\(refined.baRefinedPoints?.count ?? 0), raw \(scene.sparsePoints.count)) to \(outputPLY.path)")
    } catch {
        print("dump-sparse failed: \(error)")
        exit(1)
    }

case "export-colmap":
    // The views train-capture trains on as a COLMAP scene for another trainer (ColmapExport.swift).
    guard args.count >= 4 else {
        print("usage: splatelier export-colmap <dataset.valset> <outDir>  (EVAL_HOLDOUT / EVAL_SPLIT / VIEW_CAP)")
        exit(1)
    }
    do {
        try runColmapExport(valsetURL: URL(fileURLWithPath: args[2]), outDir: URL(fileURLWithPath: args[3]),
                            log: { FileHandle.standardError.write(Data(($0 + "\n").utf8)) })
    } catch {
        print("export-colmap failed: \(error)")
        exit(1)
    }

case "eval-holdout":
    // Models trained on an export-colmap scene, scored on its held-out views (ColmapExport.swift).
    guard args.count >= 4 else {
        print("usage: splatelier eval-holdout <exportDir> <model.ply | renders dir>...  (EVAL_SET / EVAL_PNG)")
        exit(1)
    }
    do {
        try runHoldoutEvaluation(exportDir: URL(fileURLWithPath: args[2]),
                                 modelURLs: args[3...].map { URL(fileURLWithPath: $0) },
                                 log: { FileHandle.standardError.write(Data(($0 + "\n").utf8)) })
    } catch {
        print("eval-holdout failed: \(error)")
        exit(1)
    }

case "live-mvs-replay":
    // splatelier live-mvs-replay <dataset.valset> <outDir>
    // Feasibility check for in-capture MVS (capture guide): feeds keyframes in capture order and
    // measures incremental MVS time and point cloud.
    guard args.count >= 4 else {
        print("usage: splatelier live-mvs-replay <dataset.valset> <outDir>")
        exit(1)
    }
    do {
        try runLiveMVSReplay(valsetURL: URL(fileURLWithPath: args[2]),
                             outDir: URL(fileURLWithPath: args[3]))
    } catch {
        print("live-mvs-replay failed: \(error)")
        exit(1)
    }

case "eval":
    guard args.count >= 4 else {
        print("usage: splatelier eval <ply> <colmap_scene_dir> [maxDim=256]")
        exit(1)
    }
    let plyURL = URL(fileURLWithPath: args[2])
    let dir = URL(fileURLWithPath: args[3])
    let maxDim = args.count > 4 ? (Int(args[4]) ?? 256) : 256
    MLX.Memory.peakMemory = 0
    do {
        let r = try TrainingDriver.evaluate(
            plyURL: plyURL, sceneDirectory: dir, maxImageDimension: maxDim
        )
        let psnrs = r.perViewPSNR.sorted()
        let ssims = r.perViewSSIM.sorted()
        let psnrsCC = r.perViewPSNRCC.sorted()
        let ssimsCC = r.perViewSSIMCC.sorted()
        let med = { (xs: [Float]) -> Float in xs.isEmpty ? 0 : xs[xs.count / 2] }
        print(String(format: "PSNR      mean=%.3f dB  median=%.3f dB  min=%.3f dB  max=%.3f dB",
                     r.meanPSNR, med(psnrs), psnrs.first ?? 0, psnrs.last ?? 0))
        print(String(format: "SSIM      mean=%.4f  median=%.4f  min=%.4f  max=%.4f",
                     r.meanSSIM, med(ssims), ssims.first ?? 0, ssims.last ?? 0))
        print(String(format: "PSNR (cc) mean=%.3f dB  median=%.3f dB  min=%.3f dB  max=%.3f dB",
                     r.meanPSNRCC, med(psnrsCC), psnrsCC.first ?? 0, psnrsCC.last ?? 0))
        print(String(format: "SSIM (cc) mean=%.4f  median=%.4f  min=%.4f  max=%.4f",
                     r.meanSSIMCC, med(ssimsCC), ssimsCC.first ?? 0, ssimsCC.last ?? 0))
        print(String(format: "Δ from color correction: PSNR +%.3f dB, SSIM +%.4f  (larger means color shifts such as AE/AWB drift dominate)",
                     r.meanPSNRCC - r.meanPSNR, r.meanSSIMCC - r.meanSSIM))
        let mem = MLX.Memory.snapshot()
        let mb = { (b: Int) in String(format: "%.1f", Double(b) / (1024 * 1024)) }
        print("GPU mem: peak=\(mb(mem.peakMemory))M  active=\(mb(mem.activeMemory))M  "
            + "cache=\(mb(mem.cacheMemory))M")
    } catch {
        print("eval failed: \(error)")
        exit(1)
    }

case "compare":
    // Renders 2 PLYs from the same views and measures divergence (worst-case) (for validating
    // fp16).
    guard args.count >= 5 else {
        print("usage: splatelier compare <plyA> <plyB> <colmap_scene_dir> [maxDim=256]")
        exit(1)
    }
    let plyA = URL(fileURLWithPath: args[2])
    let plyB = URL(fileURLWithPath: args[3])
    let dir = URL(fileURLWithPath: args[4])
    let maxDim = args.count > 5 ? (Int(args[5]) ?? 256) : 256
    MLX.Memory.peakMemory = 0
    do {
        let c = try TrainingDriver.compareModels(
            plyA: plyA, plyB: plyB, sceneDirectory: dir, maxImageDimension: maxDim
        )
        let psnrs = c.perViewPSNR.sorted()
        let med = { (xs: [Float]) -> Float in xs.isEmpty ? 0 : xs[xs.count / 2] }
        print(String(format: "render divergence (A vs B): minPSNR=%.2f dB  median=%.2f dB  worstMaxPixelErr=%.4f @ %@",
                     c.minPSNR, med(psnrs), c.worstMaxErr, c.worstViewName))
        if c.nonFiniteViews.isEmpty {
            print("NaN/Inf canary: clean (all views finite)")
        } else {
            print("⚠️ NaN/Inf in \(c.nonFiniteViews.count) view(s): \(c.nonFiniteViews.prefix(5).joined(separator: ", "))")
        }
    } catch {
        print("compare failed: \(error)")
        exit(1)
    }

case "view":
    guard args.count >= 3 else { usage(); exit(1) }
    let plyURL = URL(fileURLWithPath: args[2])
    #if os(macOS)
    MainActor.assumeIsolated {
        SplatViewerApp.run(url: plyURL, title: "splatelier — \(plyURL.lastPathComponent)")
    }
    #else
    print("view is only supported on macOS")
    exit(1)
    #endif

case "view-cad":
    guard args.count >= 3 else { usage(); exit(1) }
    let cadURL = URL(fileURLWithPath: args[2])
    let splatURL = args.count > 3 ? URL(fileURLWithPath: args[3]) : nil
    #if os(macOS)
    MainActor.assumeIsolated {
        CADViewerApp.run(cadURL: cadURL, splatURL: splatURL)
    }
    #else
    print("view-cad is only supported on macOS")
    exit(1)
    #endif

case "train-view":
    guard args.count >= 3 else { usage(); exit(1) }
    let dir = URL(fileURLWithPath: args[2])
    let iterations = args.count > 3 ? (Int(args[3]) ?? 500) : 500
    let maxDim = args.count > 4 ? (Int(args[4]) ?? 512) : 512
    let maxPoints = args.count > 5 ? (Int(args[5]) ?? 30_000) : 30_000
    let outputPLY: URL? = args.count > 6 ? URL(fileURLWithPath: args[6]) : nil
    let capMax = args.count > 7 ? (Int(args[7]) ?? 1_000_000) : 1_000_000
    // args[8]=[init], args[9]=[replayCache]
    let initKind = args.count > 8 ? parseInitKind(args[8]) : .gsplatIsotropic
    let useReplayCache = args.count > 9 ? parseReplayCache(args[9]) : false
    let snapshotEvery = max(1, iterations / 60)
    #if os(macOS)
    MainActor.assumeIsolated {
        SplatViewerApp.runLive(title: "splatelier — \(dir.lastPathComponent)") { box in
            // Scale to the horizon, as in train.
            let strategy = MCMCStrategy.scaled(iterations: iterations, capMax: capMax)
            do {
                _ = try TrainingDriver.trainColmap(
                    sceneDirectory: dir,
                    iterations: iterations,
                    maxImageDimension: maxDim,
                    maxPoints: maxPoints,
                    strategy: strategy,
                    opacityReg: 0.01,
                    scaleReg: 0.01,
                    initKind: initKind,
                    useReplayCache: useReplayCache,
                    outputPLY: outputPLY,
                    onSnapshot: { model, it in
                        if it % snapshotEvery == 0 || it == iterations - 1 {
                            box.publish(modelToSplatPoints(model))
                        }
                    },
                    log: { msg in FileHandle.standardError.write(Data((msg + "\n").utf8)) }
                )
                print("train-view: training complete")
            } catch {
                print("train-view: training failed: \(error)")
            }
        }
    }
    #else
    print("train-view is only supported on macOS")
    exit(1)
    #endif

case "capture":
    guard args.count >= 4 else { usage(); exit(1) }
    let plyURL = URL(fileURLWithPath: args[2])
    let pngURL = URL(fileURLWithPath: args[3])
    let w = args.count > 4 ? (Int(args[4]) ?? 1024) : 1024
    let h = args.count > 5 ? (Int(args[5]) ?? 768) : 768
    #if os(macOS)
    captureSplatPNG(url: plyURL, outURL: pngURL, width: w, height: h)
    #else
    print("capture is only supported on macOS")
    exit(1)
    #endif

case "render":
    // Renders COLMAP training views with the training renderer and outputs render / target PNGs and
    // coverage (for comparison with external viewers).
    guard args.count >= 5 else { usage(); exit(1) }
    let plyURL = URL(fileURLWithPath: args[2])
    let dir = URL(fileURLWithPath: args[3])
    let outPrefix = args[4]
    let viewIdx = args.count > 5 ? (Int(args[5]) ?? 0) : 0
    let maxDim = args.count > 6 ? (Int(args[6]) ?? 512) : 512
    do {
        let model = try PLYReader.readGaussianPLY(url: plyURL)
        let scene = try ColmapLoader.load(directory: dir)
        let bg = MLXArray([Float(0), 0, 0], [3])
        let views = ColmapTraining.makeViews(
            scene: scene, imagesDirectory: dir.appendingPathComponent("images"),
            maxDimension: maxDim, background: bg
        )
        guard viewIdx >= 0, viewIdx < views.count else {
            print("viewIdx out of range (have \(views.count) views)"); exit(1)
        }
        let v = views[viewIdx]
        let renderer = try GaussianRenderer()
        let (render, alpha, _) = renderer.forward(model: model, camera: v.camera)
        eval(render, alpha)
        let cov = alpha.mean().item(Float.self)
        let rmean = render.mean().item(Float.self)
        let rmax = render.max().item(Float.self)
        print("rendered view \(viewIdx) (\(v.name)) with our renderer:")
        print("  coverage (mean render_alpha) = \(cov)")
        print("  render mean = \(rmean), max = \(rmax)")
        #if os(macOS)
        saveImagePNG(render, to: URL(fileURLWithPath: outPrefix + "_render.png"))
        saveImagePNG(v.image, to: URL(fileURLWithPath: outPrefix + "_target.png"))
        #endif
    } catch {
        print("render failed: \(error)"); exit(1)
    }

case "render-poses":
    // Renders a trained PLY from the poses of a POSE_DUMP json (the BA poses training used) at the
    // given frames of the dump (0-based, time order), to compare with the frames' photos.
    guard args.count >= 6 else { print("usage: splatelier render-poses <ply> <pose_dump.json> <outDir> <frame>..."); exit(1) }
    do {
        let model = try PLYReader.readGaussianPLY(url: URL(fileURLWithPath: args[2]))
        struct Dump: Decodable {
            struct F: Decodable { let timestamp: Double; let viewmat: [Float]; let intrinsics: [Float]; let width: Int; let height: Int }
            let frames: [F]
        }
        let dump = try JSONDecoder().decode(Dump.self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
        let frames = dump.frames.sorted { $0.timestamp < $1.timestamp }
        let outDir = URL(fileURLWithPath: args[4])
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let renderer = try GaussianRenderer()
        for a in args[5...] {
            guard let i = Int(a), i >= 0, i < frames.count else { continue }
            let f = frames[i]
            let cam = Camera(viewmat: MLXArray(f.viewmat, [16]), intrinsics: MLXArray(f.intrinsics, [4]),
                             width: f.width, height: f.height, background: MLXArray([Float(0), 0, 0], [3]))
            let (render, _, _) = renderer.forward(model: model, camera: cam)
            eval(render)
            #if os(macOS)
            saveImagePNG(render, to: outDir.appendingPathComponent(String(format: "%04d_render.png", i)))
            #endif
        }
    } catch {
        print("render-poses failed: \(error)"); exit(1)
    }

case "stats":
    // Prints per-gaussian opacity / color / scale distributions of a PLY.
    guard args.count >= 3 else { usage(); exit(1) }
    let plyURL = URL(fileURLWithPath: args[2])
    do {
        let model = try PLYReader.readGaussianPLY(url: plyURL)
        let op = model.opacities()
        let scales = model.scales()
        // DC color (before clamp) = C0·sh0 + 0.5. frac>1 detects color clipping.
        let rgb = GaussianModel.shC0 * model.sh0 + 0.5
        eval(op, rgb, scales)
        let opH = op.asArray(Float.self)
        let colH = rgb.asArray(Float.self)
        let scH = scales.asArray(Float.self)
        func median(_ a: [Float]) -> Float { let s = a.sorted(); return s.isEmpty ? 0 : s[s.count / 2] }
        func mean(_ a: [Float]) -> Float { a.isEmpty ? 0 : a.reduce(0, +) / Float(a.count) }
        func frac(_ a: [Float], _ pred: (Float) -> Bool) -> Float {
            a.isEmpty ? 0 : Float(a.filter(pred).count) / Float(a.count)
        }
        print("gaussians: \(model.count)")
        print("opacity:  median \(median(opH))  mean \(mean(opH))  frac<0.05 \(frac(opH) { $0 < 0.05 })")
        print("color:    median \(median(colH))  mean \(mean(colH))  max \(colH.max() ?? 0)  frac>1 \(frac(colH) { $0 > 1 })  frac<0 \(frac(colH) { $0 < 0 })")
        print("scale:    median \(median(scH))  mean \(mean(scH))  max \(scH.max() ?? 0)")
    } catch {
        print("stats failed: \(error)"); exit(1)
    }

case "convert":
    guard args.count >= 4 else {
        print("usage: splatelier convert <in.ply> <out.{ply,compressed.ply,spz,splat,glb,sog,usda}> [shDegree]")
        exit(1)
    }
    let inURL = URL(fileURLWithPath: args[2])
    let outURL = URL(fileURLWithPath: args[3])
    guard let format = SplatExportFormat(url: outURL) else {
        print("convert: unknown output extension \(outURL.lastPathComponent)"); exit(1)
    }
    do {
        let start = Date()
        let joulesStart = gpuEnergyMeter?.joules()
        var table = try SplatTable.readPLYInUsualAxes(url: inURL)
        if args.count > 4, let degree = Int(args[4]), (0...3).contains(degree) {
            table = table.reducingSH(to: degree)
        }
        let iterations = ProcessInfo.processInfo.environment["SOG_ITERATIONS"].flatMap(Int.init) ?? 10
        try SplatExporter.write(table, format: format, to: outURL,
                                options: .init(shIterations: iterations, log: { print("  " + $0) }))
        let bytes = (try? FileManager.default.attributesOfItem(atPath: outURL.path)[.size] as? Int) ?? 0
        print(String(format: "convert: %d splats (SH degree %d, background %d) → %@ %.1f MB in %.2fs",
                     table.count, table.shDegree, table.backgroundCount, format.displayName,
                     Double(bytes) / 1e6, Date().timeIntervalSince(start)))
        if let j0 = joulesStart, let j1 = gpuEnergyMeter?.joules() {
            print(String(format: "  GPU energy: %.1f J", j1 - j0))
        }
        print("wrote \(outURL.path)")
    } catch {
        print("convert failed: \(error)"); exit(1)
    }

case "cull":
    // Removes off-position, transparent, and huge splats from an existing PLY (like the cull in
    // gsplat exporter.py). Keeps auto-fit in SuperSplat etc. from being thrown off by outliers.
    guard args.count >= 4 else {
        print("usage: splatelier cull <in.ply> <out.ply> "
              + "[minOpacity=0.00392] [maxScale=3.0] [maxAbsCoord=50.0]")
        exit(1)
    }
    let inURL = URL(fileURLWithPath: args[2])
    let outURL = URL(fileURLWithPath: args[3])
    let minOpacity = args.count > 4 ? (Float(args[4]) ?? 1.0 / 255.0) : 1.0 / 255.0
    let maxScale = args.count > 5 ? (Float(args[5]) ?? 3.0) : 3.0
    let maxAbsCoord = args.count > 6 ? (Float(args[6]) ?? 50.0) : 50.0
    do {
        let model = try PLYReader.readGaussianPLY(url: inURL)
        // A turned PLY is read back into its Y-up world, so it is written turned again.
        let turned = PLYAxes.header(of: inURL).map(PLYAxes.isTurned) ?? false
        let stats = try PLYWriter.writeGaussianPLY(
            model: model, to: outURL,
            cull: .init(minOpacity: minOpacity, maxScale: maxScale, maxAbsCoord: maxAbsCoord),
            yUpWorld: turned
        )
        print("cull: \(stats.total) → \(stats.kept) (dropped \(stats.total - stats.kept))")
        print(String(format: "  NaN/Inf:        %d", stats.droppedNonFinite))
        print(String(format: "  opacity ≤ %.4f: %d", minOpacity, stats.droppedLowOpacity))
        print(String(format: "  scale ≥ %.2f:   %d", maxScale, stats.droppedGiantScale))
        print(String(format: "  |coord| ≥ %.2f: %d", maxAbsCoord, stats.droppedOutlierPosition))
        print("wrote \(outURL.path)")
    } catch {
        print("cull failed: \(error)"); exit(1)
    }

default:
    usage()
}
