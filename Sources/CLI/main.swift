// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import MLX
import Trainer
import Capture

func usage() {
    print("splatelier v\(Splatelier.version)")
    print("")
    print("usage:")
    print("  splatelier train <colmap_scene_dir> <output.ply> [--<argument> value ...]")
    print("    Trains a COLMAP scene with InstantGS and writes its PLY. The arguments are upstream's (--iterations 1000,")
    print("    --images <folder>, --eval, --resolution <n>, --preset quality, ...); --renders <dir> also writes the")
    print("    views of <scene>/heldout as PNGs. instantgs-train is the same command.")
    print("")
    print("  splatelier train-capture <dataset.valset> <output.ply>")
    print("    Loads an iOS app \"Validation datasets\" entry (.valset directory = captured frames + poses + points)")
    print("    and retrains it on the Mac. Pass the directory extracted from an AirDropped .valset.zip.")
    print("    It trains as the app does (TRAINER=instantgs-app, the default): the InstantGS app variant, with")
    print("    Splatelier's geometric regularization on the MVS depth and Splatelier's near plane 0.01; MESH_OBJ meshes its")
    print("    Gaussian surface depth.")
    print("    env: UNDISTORT_MIN_TRACK=<n> (min observations for points used in distortion estimation, default 3)")
    print("         EVAL_HOLDOUT=<n> holds 1 view in n out of the training and scores them after it")
    print("         EVAL_HOLDOUT_ALL=1 (with EVAL_HOLDOUT: holds out from all frames before VIEW_CAP thinning)")
    print("         VIEW_CAP=<n> (training view cap; default 0.4 view/frame, at least 120, as in the app;")
    print("           0 = all frames)")
    print("         THERMAL_SIM=nominal|fair|serious fixes the thermal guard's thermalState (reproduces the serious slow-down)")
    print("         MVS_BAND=<factor>:<hypotheses>:<halfWidth> coarse-to-fine MVS (app 4:8:0.06); MVS_BAND=0 one")
    print("           pass at 1/MVS_DOWNSCALE of the frame; MVS_POINT_STRIDE=<n> the seed takes every n-th MVS")
    print("           pixel (default the band's factor, 1 in one pass)")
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
    print("           floater-eval, ...) read it too: give them the value it was trained with")
    print("         BA_FOCAL=0 keeps ARKit's focal lengths; by default, as in the app, that BA also solves one scale of them")
    print("           (<sigma> of its prior, default 0.01) and the lens distortion, together with the poses; read by the")
    print("           same commands")
    print("         SPLATELIER_SH_DEGREE=<n> the SH degree of the model and its evaluation (default 3)")
    print("         IGS_ARGS='--<upstream_argument> value ...' changes InstantGS's options")
    print("         TRAINER=instantgs trains with InstantGS as upstream has it, without the app variant; with EVAL_HOLDOUT")
    print("           both score the held-out views with Splatelier's renderer and with InstantGS's")
    print("         The app variant's switches: IGS_VARIANT_GEO=0 leaves the regularization out,")
    print("           IGS_VARIANT_NEAR=<m> sets the near plane, e.g. upstream's 0.2, IGS_VARIANT_EVERY=<n> the interval")
    print("           of the regularized iterations, IGS_VARIANT_VIEWS=<k> the views per regularized iteration,")
    print("           IGS_VARIANT_START / _END=<fraction> its window, IGS_VARIANT_NORMAL / _MVS=<w> the normal /")
    print("           MVS depth weights, IGS_VARIANT_TRUNC=<t> the MVS truncation, IGS_VARIANT_SAMPLES=<n> the")
    print("           samples across, IGS_VARIANT_NATIVE=0 Splatelier's MLX path instead of the native kernels,")
    print("           IGS_VARIANT_CHECK=1-4 compares the two paths on the same parameters, IGS_VARIANT_GAINS=1 / 0")
    print("           Splatelier's per-view photometric gains on / off (default on),")
    print("           IGS_VARIANT_CAP=<n> the soft cap on the Gaussian count (no growth once an event starts at n;")
    print("           default 300000, 0 none), IGS_VARIANT_FS=<w> the free-space term on the views with MVS depth")
    print("           (default 4, 0 off; IGS_VARIANT_FS_START=<fraction>, _EVERY=<n>, _VIEWS=<k>, _MARGIN=<m>,<fraction>),")
    print("           IGS_VARIANT_TERM_VIEWS=first|least|leastfs the draw's view the geometry and free-space terms take")
    print("           (first; leastfs: the least visited for the free-space term alone),")
    print("           IGS_VARIANT_ITERS=<per view>[,<min>[,<max>]]|n<count> iterations from the training views or fixed,")
    print("           upstream's schedule scaled to them)")
    print("         MESH_CAMERAS_OUT=<cameras.json> writes the app's mesh cameras from this run's poses (as gs-mesh")
    print("           does from its own run's), for mesh-app")
    print("         THUMBNAIL_PNG=<path> writes the thumbnail and its .preview.json as the app does")
    print("         PREVIEW_DIR=<folder> writes the pictures the app shows during training, one every 3 s")
    print("         MESH_OBJ=<path.obj> after training, builds the mesh as the app does after training: from the trained")
    print("           Gaussians' surface depth (from training's MVS depth with IGS_VARIANT_GEO=0), with the app's")
    print("           finest preset (MESH_PRESET=finest, fine or fixed); MESH_VOXEL=<m>, MESH_TRUNC=<voxels>, MESH_MIN_WEIGHT,")
    print("           MESH_MIN_COMPONENT=<tris> and MESH_MAX_VOXELS change single values of the preset")
    print("         TILE_SIZE=<px> rasterizer tiles (the app's 8 by default; 8-px lists are split from sorted 16-px ones)")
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
    print("  splatelier floater-eval <dataset.valset> <outDir> [label=]<model.ply>...")
    print("    How much of each model floats in front of the held-out views' MVS depth (EVAL_SPLIT / EVAL_HOLDOUT),")
    print("    with Splatelier's, InstantGS's and the viewer's compositing; free-space Gaussians; image sheets")
    print("    (FloaterEvaluation.swift: FLOATER_MARGIN, FLOATER_BAND, FLOATER_SCALE, FLOATER_SHEETS, FLOATER_SHEET_SCALE).")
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
    print("  splatelier instantgs-capture-scene <dataset.valset> [scratchDir] [exportDir]")
    print("    Checks the app's in-memory InstantGS scene against export-colmap + InstantGSScene.load of the same")
    print("    run (views, cameras, image bytes, seed points, radius; EVAL_HOLDOUT / EVAL_SPLIT as in")
    print("    export-colmap); with exportDir, also how far an earlier export of the capture is (BA differs per run).")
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
    print("  splatelier render-path <cameras.json> <outDir> [splats=<trained.ply>] [mesh=<mesh.obj>] [shaded=<mesh.obj>]")
    print("    Draws the splats, the mesh in its colors and the mesh in gray as the app's viewer does, from every camera")
    print("    of a <model>.cams.json, to <outDir>/<layer>/<camera>.png.")
    print("    env: PATH_SUPERSAMPLE=<n> (antialiasing of the mesh, default 2), PATH_BACKGROUND=<rrggbb>")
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
    print("note: training uses the GPU via MLX, which needs the Metal library that")
    print("only an Xcode build produces. `swift run` will fail to find it; build the")
    print("executable with xcodebuild (or run the env-gated training test).")
}

let args = CommandLine.arguments
guard args.count >= 2 else { usage(); exit(0) }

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

// GPU energy meter (IOReport): train-capture checks for other GPU work before it trains, convert reports its energy.
#if os(macOS)
let gpuEnergyMeter = GPUEnergyMeter()
#endif

// SPLATELIER_SH_DEGREE=1|2|3: SH degree of the models made or read here (`GaussianModel.configuredShDegree`;
// default 2, 3 where a command evaluates what it trained). Set before any model is made, since it fixes the shape
// of shN.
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
case "train-capture":
    runTrainCaptureCommand(args: args)

case "processing-film":   // the same for the training and the mesh after it (ProcessingFilm.swift)
    runProcessingFilmCommand(args: args)
case "preparation-video":   // what the app shows while it prepares a capture for training (PreparationVideo.swift)
    runPreparationVideoCommand(args: args)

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

case "train", "instantgs-train":
    // Trains a COLMAP scene with InstantGS and writes its float PLY (InstantGSTrain.swift).
    guard args.count >= 4 else {
        print("usage: splatelier \(args[1]) <colmap_scene_dir> <output.ply> [--<upstream_argument> value ...] "
              + "[--preset quality] [--renders <dir>]")
        exit(1)
    }
    if args.count > 4, !args[4].hasPrefix("-") {
        print("\(args[1]): '\(args[4])' is an argument of the trainer that InstantGS replaced; give InstantGS's by name, "
              + "e.g. --iterations \(args[4])")
        exit(2)
    }
    do {
        try runInstantGSTrain(Array(args.dropFirst(2)))
    } catch {
        print("\(args[1]) failed: \(error)")
        exit(1)
    }

case "instantgs-capture-scene":
    // The app's in-memory InstantGS scene against export-colmap + InstantGSScene.load (InstantGSCaptureScene.swift).
    guard args.count >= 3 else {
        print("usage: splatelier instantgs-capture-scene <dataset.valset> [scratchDir] [exportDir]")
        exit(1)
    }
    do {
        try runInstantGSCaptureSceneCheck(
            valsetURL: URL(fileURLWithPath: args[2]),
            scratchDir: args.count > 3 ? URL(fileURLWithPath: args[3]) : nil,
            exportDir: args.count > 4 ? URL(fileURLWithPath: args[4]) : nil,
            log: { FileHandle.standardError.write(Data(($0 + "\n").utf8)) })
    } catch {
        print("instantgs-capture-scene failed: \(error)")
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

case "floater-eval":
    // Floating alpha in front of the held-out views' MVS depth (FloaterEvaluation.swift).
    guard args.count >= 5 else {
        print("usage: splatelier floater-eval <dataset.valset> <outDir> [label=]<model.ply>...  (EVAL_SPLIT / EVAL_HOLDOUT)")
        exit(1)
    }
    do {
        try runFloaterEvaluation(valsetURL: URL(fileURLWithPath: args[2]), outDir: URL(fileURLWithPath: args[3]),
                                 modelSpecs: Array(args[4...]),
                                 log: { FileHandle.standardError.write(Data(($0 + "\n").utf8)) })
    } catch {
        print("floater-eval failed: \(error)")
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
        // Training's BA, without its lens distortion.
        let refined = try CaptureBA.refine(
            scene: scene, guidedTracks: guidedTracksSetting() == true ? .init() : nil,
            principalPointSigma: principalPointSigmaSetting(), sparseFeatures: sparseFeaturesSetting(), log: logErr)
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
    print("train-view is gone with the trainer it showed: train with `splatelier train <colmap_scene_dir> <output.ply>`, "
          + "then open the result with `splatelier view <output.ply>`")
    exit(2)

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

case "haze-splats":   // which splats of a trained PLY are haze (HazeSplats)
    HazeCommand.run(Array(args.dropFirst(2)))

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

case "render-path":
    // A trained model and its mesh along a camera path, as the app's viewer draws them (RenderPath.swift).
    guard args.count >= 5 else {
        print("usage: splatelier render-path <cameras.json> <outDir> [splats=<ply>] [mesh=<obj>] [shaded=<obj>]")
        exit(1)
    }
    #if os(macOS)
    Task { @MainActor in
        do {
            try await runRenderPath(
                camerasURL: URL(fileURLWithPath: args[2]), outDir: URL(fileURLWithPath: args[3]),
                layers: Array(args[4...]),
                log: { FileHandle.standardError.write(Data(($0 + "\n").utf8)) })
            exit(0)
        } catch {
            print("render-path failed: \(error)")
            exit(1)
        }
    }
    RunLoop.main.run()
    #else
    print("render-path is only supported on macOS")
    exit(1)
    #endif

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
