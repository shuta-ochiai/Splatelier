// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// ViewModel that runs `CaptureTraining.train` on a background queue and streams logs and progress
// to `@Published`. MLXArray / CapturedScene are non-Sendable, so it runs on a DispatchQueue rather
// than a Task and hops back with DispatchQueue.main.async (assumes the App's
// SWIFT_STRICT_CONCURRENCY=minimal).

import Foundation
import Metal
import UIKit
import MLX
import SplatViewerKit
@preconcurrency import Trainer
@preconcurrency import Capture

/// Snapshot of the settings at training start (`<base>.settings.json`). Shown in Library's settings
/// sheet. The app trains with InstantGS; the fields that only the earlier trainer had (the
/// strategy and the "Advanced" section) stay for the captures earlier versions trained with it, and
/// are nil in new records.
struct TrainingSettingsRecord: Codable {
    let version: Int
    let frameCount: Int
    let iterations: Int
    let gaussianCap: Int
    let lambdaSSIM: Float
    var strategy: String? = nil
    let background: String
    var mcmcDensification: Bool? = nil
    var fixedCountDeadMode: String? = nil
    var coarseToFinePercent: Int? = nil
    var fineResPercent: Int? = nil
    let excludeARKitRaw: Bool
    let includeSparse: Bool
    let frameQualityFilter: Bool
    /// Present only in records from before the automatic switch (replayCacheMode) was introduced.
    var useReplayCache: Bool? = nil
    /// "on", "off" or "thermal". nil in records from before it was introduced.
    var replayCacheMode: String? = nil
    var replayKMax: Int? = nil
    var useMCMCReg: Bool? = nil
    var useEarlySH: Bool? = nil
    var useHighPrune: Bool? = nil
    var enableAnchorReg: Bool? = nil
    let enableMVS: Bool?
    /// Only the earlier trainer weighted its frames.
    var opticalFlowWeighting: Bool? = nil
    /// Wide-angle loop closure with FlexGlue. nil in records from before it was added.
    let wideLoopClosure: Bool?
    let maxShDegree: Int?
    /// App version that trained it, e.g. "0.1.0" ("0.1.0 (1)" in older records, with the build
    /// number). nil in records from before it was added.
    let appVersion: String?
    /// The trainer: "InstantGS (app variant)"; in older records "Splatelier", "InstantGS (experimental)"
    /// or "InstantGS app variant (experimental)", or nil from before there was a choice (Splatelier's
    /// trainer).
    let trainer: String?

    private func replayCacheText(kMax: Int) -> String {
        // "thermal" (switching by thermal state) is no longer a mode, but older records may have it.
        if replayCacheMode == "thermal" { return "Auto (thermal, K=\(kMax))" }
        switch replayCacheMode {
        case "on": return "ON (K=\(kMax))"
        case "off": return "OFF"
        default: return useReplayCache == false ? "OFF" : "ON (K=\(kMax))"
        }
    }

    /// List of (section heading, [(item, value)]) for display. Settings the record does not have (see
    /// the type) are left out, and with them an empty section.
    var displaySections: [(title: String, rows: [(label: String, value: String)])] {
        func onOff(_ b: Bool) -> String { b ? "ON" : "OFF" }
        func rows(_ all: [(String, String?)]) -> [(label: String, value: String)] {
            all.compactMap { label, value in value.map { (label, $0) } }
        }
        return [
            ("Basics", rows([
                ("App version", appVersion ?? "-"),
                ("Trainer", trainer ?? "Splatelier"),
                ("Frames", "\(frameCount)"),
                ("Iterations", "\(iterations)"),
                ("Gaussian cap", gaussianCap >= 1000 ? "\(gaussianCap / 1000)k" : "\(gaussianCap)"),
                ("SSIM", String(format: "%.2f", lambdaSSIM)),
                ("Strategy", strategy),
                ("Background", background),
                ("SH degree", maxShDegree.map { "\($0)" } ?? "-"),
            ])),
            ("Seed", rows([
                ("MVS mode", onOff(enableMVS ?? false)),
                ("Exclude ARKit raw", onOff(excludeARKitRaw)),
                ("Exclude sparse", onOff(!includeSparse)),
                ("Frame quality filter", onOff(frameQualityFilter)),
                ("Optical flow weighting", opticalFlowWeighting.map(onOff)),
                ("Wide-angle loop closure", wideLoopClosure.map(onOff) ?? "-"),
            ])),
            ("Advanced", rows([
                ("MCMC densification", mcmcDensification.map(onOff)),
                ("MCMC dead handling", fixedCountDeadMode),
                ("Coarse-to-fine", coarseToFinePercent.map { "\($0)%" }),
                ("Fine resolution", fineResPercent.map { "\($0)%" }),
                ("Replay cache", replayKMax.map(replayCacheText)),
                ("MCMC regularization", useMCMCReg.map(onOff)),
                ("Early SH", useEarlySH.map(onOff)),
                ("Higher prune threshold", useHighPrune.map(onOff)),
                ("Anchor regularization", enableAnchorReg.map(onOff)),
            ])),
        ].filter { !$0.rows.isEmpty }
    }
}

enum TrainingSettingsStore {
    static func sidecarURL(for fileURL: URL) -> URL {
        fileURL.deletingPathExtension().appendingPathExtension("settings.json")
    }

    static func save(_ record: TrainingSettingsRecord, for fileURL: URL) {
        // Only "View training settings" reads it, and the App Store build leaves that out.
        guard AppFeatures.developerInfo else { return }
        if let data = try? JSONEncoder().encode(record) {
            try? data.write(to: sidecarURL(for: fileURL), options: .atomic)
        }
    }

    static func load(for fileURL: URL) -> TrainingSettingsRecord? {
        guard let data = try? Data(contentsOf: sidecarURL(for: fileURL)),
              let record = try? JSONDecoder().decode(TrainingSettingsRecord.self, from: data),
              record.version == 1
        else { return nil }
        return record
    }
}

/// What the viewer opens after training (Hashable so a navigation destination can key on it).
struct ViewerTarget: Identifiable, Hashable {
    let plyURL: URL
    let logURL: URL?
    var id: URL { plyURL }
}

@MainActor
final class TrainingViewModel: ObservableObject {

    enum Phase {
        case idle
        case running(iter: Int)
        case completed(plyURL: URL, logURL: URL?, gaussianCount: Int)
        case failed(String)
    }

    /// Mesh generation state (independent of the training phase; runs automatically after
    /// training).
    enum MeshPhase {
        case idle
        case running
        case completed(objURL: URL, vertexCount: Int, triangleCount: Int)
        case failed(String)
    }

    @Published private(set) var phase: Phase = .idle
    @Published private(set) var meshPhase: MeshPhase = .idle
    /// Log of the last mesh generation (shared with the training log).
    @Published private(set) var meshLogURL: URL?
    @Published private(set) var elapsedSec: Double = 0
    @Published private(set) var peakMemoryBytes: Int = 0
    @Published private(set) var activeMemoryBytes: Int = 0
    /// While running, Elapsed and GPU memory are updated every second. If they only updated when a
    /// log line is emitted, the numbers would freeze during long steps that log nothing (BA, MVS,
    /// seed fusion, etc.) and the app would look hung.
    private var metricsTimer: Timer?
    /// Whether optimization is paused at thermalState=.critical. Resumes automatically once cooled.
    @Published private(set) var thermalPaused: Bool = false
    /// Whether it is running slowed down with a lower duty cycle at thermalState=.serious.
    @Published private(set) var thermalThrottled: Bool = false
    /// What the app trains with: InstantGS's app variant (`AppPreset.instantGS`), with its own fixed
    /// iteration count and `gaussianCap`. Unattended runs can set
    /// `SPLATELIER_INSTANTGS_ITERS=<count>` (that many iterations, upstream's schedule scaled to it) and the
    /// switches of `applyProfilingSwitches`.
    private var instantGS: (options: InstantGSOptions, variant: InstantGSVariant) {
        let (options, preset) = CaptureTraining.AppPreset.instantGS(gaussianCap: gaussianCap)
        var variant = preset
        Self.applyProfilingSwitches(AppFeatures.developerEnvironment)
        variant.iterations = Self.developerIterations
        return (options, variant)
    }
    /// What unattended runs log about the training's GPU time on a device:
    /// `SPLATELIER_INSTANTGS_GEO_PROFILE=<1|2|3>` the geometric regularization's per draw size and stage (2: per
    /// kernel; 3: also compared with the MLX path's kernels; `InstantGSGeometryRegularizer.profileLevel`),
    /// `SPLATELIER_INSTANTGS_GPU_TIMES=1` the longest command buffers and encoders (`InstantGSProfiler.logsLongest`),
    /// `SPLATELIER_INSTANTGS_PROFILE=1` the time per kernel and the GPU's idle time (`InstantGSProfiler.logsKernels`).
    private static func applyProfilingSwitches(_ env: [String: String]) {
        if let level = env["SPLATELIER_INSTANTGS_GEO_PROFILE"].flatMap({ Int($0) }) {
            InstantGSGeometryRegularizer.profileLevel = level
        }
        if env["SPLATELIER_INSTANTGS_GPU_TIMES"] == "1" { InstantGSProfiler.logsLongest = true }
        if env["SPLATELIER_INSTANTGS_PROFILE"] == "1" { InstantGSProfiler.logsKernels = true }
    }
    private static let developerIterations = AppFeatures.developerEnvironment["SPLATELIER_INSTANTGS_ITERS"]
        .flatMap { Int($0) }.flatMap { $0 >= 100 ? $0 : nil }
    /// Iteration count of a training (denominator of the progress bar).
    static let trainingIterations = developerIterations ?? CaptureTraining.AppPreset.instantGS().options.iterations

    /// The trained model for the Gaussian-surface mesh. Discarded by a new start().
    private var meshSource: TrainingDriver.GaussianMeshSource?
    /// The trained PLY and its log, for the viewer that opens when the mesh is done.
    private var lastOutputPLY: URL?
    private var lastLogURL: URL?

    private let scene: CapturedScene
    /// Intake, BA and MVS of the capture: training builds it and mesh generation (only after
    /// training) reuses it instead of redoing them.
    private let geometryCache = GeometryCache()
    /// Preserved dataset already on disk. If non-nil, start() skips re-saving it and deletes it on
    /// successful completion (so the next launch does not offer to resume).
    private let resumeDatasetURL: URL?
    /// Whether training from a validation dataset. If true, the dataset is kept even on successful
    /// completion.
    private let preserveDataset: Bool
    private let trainQueue = DispatchQueue(label: "io.github.shuta-ochiai.splatelier.train",
                                            qos: .userInitiated)
    /// Cap on the Gaussian count. Densification stops once it is reached (a soft cap: the step that reaches
    /// it can end somewhat above); the initialization uses at most 5/6 of it (`AppPreset.initialGaussianCap`).
    private let gaussianCap = CaptureTraining.AppPreset.defaultGaussianCap
    /// Display name (optional). From a validation dataset it inherits that name; finalized in the
    /// naming popup on completion (and with the viewer's rename button).
    @Published var captureName: String = ""
    /// Naming popup, shown when the training's mesh is done.
    @Published var showNamePrompt = false
    /// Training finished and has not asked for a name yet.
    private var needsNamePrompt = false
    /// Set when training and its automatic mesh have finished and the naming popup (if any) is
    /// closed; the screen pushes the viewer for it. Cleared when the viewer is dismissed.
    @Published var viewerTarget: ViewerTarget?
    /// The viewer to open once the naming popup is closed.
    private var pendingViewer: ViewerTarget?
    /// PLY URL of the completed capture (where the name sidecar is written).
    private var completedPlyURL: URL?
    /// Output folder capture_<T>/ and <T>. Created at the training start; mesh generation writes
    /// into it too.
    private var captureFolder: (dir: URL, timestamp: String)?

    init(scene: CapturedScene, resumeDatasetURL: URL? = nil, preserveDataset: Bool = false,
         initialName: String = "") {
        self.scene = scene
        self.resumeDatasetURL = resumeDatasetURL
        self.preserveDataset = preserveDataset
        self.captureName = initialName
    }

    func saveCaptureName() {
        guard let url = completedPlyURL else { return }
        CaptureMetadataName.save(captureName, for: url)
    }

    /// The FlexGlue models bundled with the app (built in only when they were there at build time).
    static var bundledWideLoopModels: URL? {
        guard AppFeatures.wideLoopClosure,
              let dir = Bundle.main.resourceURL?.appendingPathComponent("FlexGlue"),
              FlexGlueMatcher.modelsPresent(in: dir) else { return nil }
        return dir
    }
    /// The models for the wide-angle loop closure, nil when they are not in the build.
    /// `SPLATELIER_WIDE_LOOP=0` leaves it out of an unattended run.
    static var wideLoopModels: URL? {
        AppFeatures.developerEnvironment["SPLATELIER_WIDE_LOOP"] == "0" ? nil : bundledWideLoopModels
    }

    /// How the mesh is made: the app's (`AppPreset.meshPreset`, by the memory free now), or in an unattended A/B run
    /// (developer builds) with `SPLATELIER_FINE_MESH=1|2` the `fine` or `finest` preset, whatever memory is free.
    /// `displayed`: bytes the picture of the training holds, which it frees for the mesh.
    private static func meshSettings(displayed: Int) -> (parameters: CaptureMeshing.Parameters, depth: GaussianOpacityField.DepthParameters,
                                   note: String) {
        let free = os_proc_available_memory() + displayed
        let preset: CaptureTraining.AppPreset.MeshPreset = switch AppFeatures.developerEnvironment["SPLATELIER_FINE_MESH"] {
        case "1": .fine
        case "2": .finest
        default: CaptureTraining.AppPreset.meshPreset(freeMemory: free)
        }
        var depth = GaussianOpacityField.DepthParameters(profile: .stochasticSolid)
        depth.maxViews = preset.maxDepthViews
        return (preset.parameters, depth, "\(preset.rawValue), \(free >> 20) MB free")
    }

    /// Launched for an unattended run (`SPLATELIER_AUTOTRAIN`): no naming popup; the capture is
    /// named after its settings instead.
    private let unattended = AppFeatures.developerEnvironment["SPLATELIER_AUTOTRAIN"] != nil

    /// Starts training: the first attempt, or another one after a failure (Retry).
    func start() {
        guard !isGeneratingMesh else { return }
        switch phase {
        case .idle, .failed: break
        case .running, .completed: return
        }
        if unattended && captureName.isEmpty {
            captureName = "auto InstantGS \(gaussianCap / 1000)k \(Self.trainingIterations) iter"
        }
        phase = .running(iter: 0)
        elapsedSec = 0
        peakMemoryBytes = 0
        activeMemoryBytes = 0
        let instantGS = self.instantGS
        meshSource = nil
        beginProgress()
        previewImage = nil
        drawsTraining = false
        // Already there when the card was shown before training; not after a failure during training.
        if picture == nil { makePicture() }
        // Weak: the closures must not keep the picture's data once it is taken away.
        let progress = picture.map { p -> @Sendable (PreparationEvent) -> Void in { [weak p] in p?.preparation.receive($0) } }

        // GPU training stops if the app is suspended by screen lock, so disable auto-lock during
        // training. Always set it back to false on completion/failure.
        UIApplication.shared.isIdleTimerDisabled = true

        let startTime = Date()
        startMetricsTimer(since: startTime)

        let captured = scene
        let wideLoopModels = Self.wideLoopModels
        let cap = gaussianCap
        let captureNameSnapshot = captureName

        let (captureDir, timestamp) = ensureCaptureFolder(date: startTime)
        let plyURL = captureDir.appendingPathComponent("capture_\(timestamp).ply")
        // Write it before the PLY is finished so a resume after a crash can still pick up the name.
        CaptureMetadataName.save(captureNameSnapshot, for: plyURL)
        if let geo = captured.geoTag {
            try? CaptureGeoSidecar.write(
                geo, files: [plyURL.lastPathComponent], to: CaptureGeoSidecar.url(for: plyURL))
        }
        TrainingSettingsStore.save(
            TrainingSettingsRecord(
                version: 1,
                frameCount: scene.frames.count,
                iterations: Self.trainingIterations,
                gaussianCap: cap,
                lambdaSSIM: Float(instantGS.options.lambdaDSSIM),
                background: "Black",
                excludeARKitRaw: true,
                includeSparse: false,
                frameQualityFilter: true,
                enableMVS: true,
                wideLoopClosure: wideLoopModels != nil,
                maxShDegree: instantGS.options.shDegreeIterations.count,
                appVersion: Splatelier.versionDescription,
                trainer: "InstantGS (app variant)"
            ),
            for: plyURL
        )
        // The App Store build can't share the log, so it writes none.
        let logURL: URL? = AppFeatures.developerInfo
            ? captureDir.appendingPathComponent("capture_\(timestamp).log") : nil
        let thumbURL = captureDir.appendingPathComponent("capture_\(timestamp).png")
        // Use a "_seed" suffix as a separate base so it does not collide with Library's base
        // parsing (up to the first ".").
        let seedURL = captureDir.appendingPathComponent("capture_\(timestamp)_seed.ply")
        // Preserve the capture data for recovery from a thermal crash / OOM; delete it on
        // successful completion.
        let datasetURL = resumeDatasetURL
            ?? captureDir.appendingPathComponent("capture_\(timestamp).dataset")
        let alreadyPersisted = (resumeDatasetURL != nil)
        // Local copy so the [weak self] closure can reference it without going through self.
        let preserveDataset = preserveDataset
        // A retry writes into the same capture folder: its log goes below the failed attempt's.
        if let logURL, !FileManager.default.fileExists(atPath: logURL.path) {
            FileManager.default.createFile(atPath: logURL.path, contents: nil)
        }
        let logHandle = logURL.flatMap { try? FileHandle(forWritingTo: $0) }
        if let h = logHandle {
            _ = try? h.seekToEnd()
            let header = "=== splatelier v\(Splatelier.versionDescription) log @\(timestamp), \(Self.trainingIterations) iter ===\n"
            if let d = header.data(using: .utf8) { h.write(d) }
        }

        let logHandler: (String) -> Void = { [weak self] msg in
            // jetsam (OOM kill) is SIGKILL with no chance to flush, so fsync every line to keep the
            // lines right before the crash.
            if let h = logHandle, let d = (msg + "\n").data(using: .utf8) {
                h.write(d)
                try? h.synchronize()
            }
            DispatchQueue.main.async {
                guard let self else { return }
                self.parseProgress(msg)
                self.sampleGPUMemory()
                self.elapsedSec = Date().timeIntervalSince(startTime)
            }
        }

        let thermalHandler = makeThermalHandler()
        let previewHandler = makePreviewHandler()
        let geometryCache = geometryCache

        trainQueue.async { [weak self, weak picture] in
            // A failed attempt's geometry must not take memory next to the new one.
            geometryCache.geometry = nil
            do {
                // The frames reload their images from it once training releases them.
                var savedDataset: CaptureDatasetFiles?
                // Preservation is best-effort. Training continues even if it fails.
                if alreadyPersisted {
                    savedDataset = captured.savedDataset
                    let kind = preserveDataset ? "validation dataset" : "persisted dataset"
                    logHandler("[dataset] training from \(kind) → \(datasetURL.lastPathComponent)")
                } else {
                    do {
                        let tSave = Date()
                        savedDataset = try CaptureDatasetStore.save(captured, to: datasetURL)
                        // Hundreds of MB that training deletes once it succeeds: keep it out of
                        // iCloud backups (App Store Review Guideline 2.23).
                        var excluded = URLResourceValues()
                        excluded.isExcludedFromBackup = true
                        var datasetDir = datasetURL
                        try? datasetDir.setResourceValues(excluded)
                        logHandler(String(format: "[dataset] saved %d frames for crash recovery → %@ [timing] datasetSave = %.2fs",
                                          captured.frames.count, datasetURL.lastPathComponent,
                                          Date().timeIntervalSince(tSave)))
                    } catch {
                        logHandler("[dataset] warning: could not persist dataset for recovery: \(error)")
                    }
                }
                let initCap = CaptureTraining.AppPreset.initialGaussianCap(cap: cap)
                logHandler("[settings] InstantGS (app variant): \(Self.trainingIterations) iterations, "
                    + "cap=\(cap) initCap=\(initCap) frameQuality=on; \(instantGS.variant.summary)")
                logHandler("[MVS mode] MVS dense seed (cost mode m=5, 3-view consistency "
                    + "+ depth averaging, voxel 3mm, window 1)")
                if wideLoopModels != nil { logHandler("[wide-angle loop closure] FlexGlue: on") }
                logHandler("[thermal] at the start: \(ProcessInfo.processInfo.thermalState.rawValue) (0 nominal … 3 critical)")
                let geometry = try CaptureTraining.prepareGeometry(
                    scene: captured, progress: progress, wideLoopModels: wideLoopModels, log: logHandler)
                geometryCache.geometry = geometry
                // The training views' cameras beside the PLY (`<capture>.cams.json`, the format of the CLI's
                // MESH_CAMERAS_OUT). The viewer finds what the capture looked at from them, to turn about it
                // (`SplatViewerSubject`), and a model trained on a device can be evaluated on a Mac from the
                // poses it was trained with.
                let cameras = CaptureTraining.evaluationSplit(geometry: geometry, holdoutEvery: 0).training.map { f in
                    ExportedCamera(
                        viewmat: f.viewmat,
                        intrinsics: [f.intrinsics.fx, f.intrinsics.fy, f.intrinsics.cx, f.intrinsics.cy],
                        width: f.width, height: f.height, timestamp: f.timestamp)
                }
                try? JSONEncoder().encode(cameras).write(
                    to: plyURL.deletingPathExtension().appendingPathExtension("cams.json"))
                if let picture { logHandler(picture.summary(.preparation)) }
                // The splats in the moving picture, or stills where it can't be drawn.
                let splats = Self.movingTraining && picture?.canDraw == true
                    ? InstantGSSplatStream { [weak picture] in picture?.receive($0) } : nil
                if splats != nil { DispatchQueue.main.async { self?.drawsTraining = true } }
                let result = try CaptureTraining.train(
                    geometry: geometry,
                    options: instantGS.options,
                    variant: instantGS.variant,
                    // SPLATELIER_TONE=0 (unattended A/B runs): the model as trained, without the tone finish.
                    toneFinish: ToneFinish.isOn(setting: AppFeatures.developerEnvironment["SPLATELIER_TONE"]),
                    // SPLATELIER_HAZE=0: the model with its haze splats.
                    removeHaze: HazeSplats.isOn(setting: AppFeatures.developerEnvironment["SPLATELIER_HAZE"]),
                    tileSize: CaptureTraining.AppPreset.tileSize,
                    // Start from 5/6 of the cap (actual init = min(seed point count, that));
                    // densification grows it to the cap.
                    maxInitGaussians: initCap,
                    outputPLY: plyURL,
                    thumbnailPNG: thumbURL,
                    // Always save the pre-training seed point cloud + camera poses to a PLY for
                    // inspection (the viewer's Seed / camera display).
                    // The seed points and capture cameras (about 60 MB) are only for the
                    // viewer's development layers, which the App Store build leaves out.
                    seedInspectionPLY: AppFeatures.developerInfo ? seedURL : nil,
                    onThermalThrottle: thermalHandler,
                    onPreview: splats == nil ? previewHandler : nil,
                    splats: splats,
                    log: logHandler
                )
                logHandler(splats == nil ? "[display] training: stills" : picture?.summary(.training) ?? "[display] training: gone")
                logHandler("[thermal] after training: \(ProcessInfo.processInfo.thermalState.rawValue)")
                logHandler(String(format: "[InstantGS] Metal library compiled at run time in %.2f s",
                                  InstantGSDevice.shared.libraryCompileSeconds))
                try? logHandle?.close()
                // Completed successfully, so delete the preserved data (validation datasets are
                // kept). The frames may still read their images from it (meshing, training
                // again), so it goes once they are released.
                if !preserveDataset {
                    if let savedDataset {
                        savedDataset.retire()
                    } else {
                        try? FileManager.default.removeItem(at: datasetURL)
                    }
                }
                let resultMeshSource = result.meshSource
                DispatchQueue.main.async {
                    UIApplication.shared.isIdleTimerDisabled = false
                    guard let self else { return }
                    self.stopMetricsTimer()
                    self.thermalPaused = false
                    self.thermalThrottled = false
                    self.sampleGPUMemory()
                    self.elapsedSec = Date().timeIntervalSince(startTime)
                    self.meshSource = resultMeshSource
                    self.lastOutputPLY = plyURL
                    self.lastLogURL = logURL
                    self.phase = .completed(
                        plyURL: plyURL,
                        logURL: logURL,
                        gaussianCount: result.gaussianCount
                    )
                    self.completedPlyURL = plyURL
                    self.needsNamePrompt = !self.unattended
                    self.finishTraining()
                }
            } catch {
                logHandler("[training failed] \(error)")
                logHandler("[training failed] thermal \(ProcessInfo.processInfo.thermalState.rawValue), "
                    + "\(os_proc_available_memory() >> 20) MB free")
                try? logHandle?.close()
                DispatchQueue.main.async {
                    UIApplication.shared.isIdleTimerDisabled = false
                    guard let self else { return }
                    self.stopMetricsTimer()
                    self.thermalPaused = false
                    self.thermalThrottled = false
                    self.phase = .failed("\(error)")
                    self.endProgress(finished: false)
                    // Retry makes a new one; before the training the capture's own stays.
                    if self.trainingStarted { self.picture = nil }
                }
            }
        }
    }

    /// Show the elapsed time since `startTime` (+ `base`) and GPU memory every second.
    /// `stopMetricsTimer()` on completion/failure.
    private func startMetricsTimer(since startTime: Date, base: Double = 0) {
        metricsTimer?.invalidate()
        let timer = Timer(timeInterval: 1, repeats: true) { [weak self] timer in
            guard let self else { timer.invalidate(); return }
            MainActor.assumeIsolated {
                self.elapsedSec = base + Date().timeIntervalSince(startTime)
                self.sampleGPUMemory()
            }
        }
        // .common: keep running while the log is being scrolled.
        RunLoop.main.add(timer, forMode: .common)
        metricsTimer = timer
    }

    private func stopMetricsTimer() {
        metricsTimer?.invalidate()
        metricsTimer = nil
    }

    /// The app's GPU memory: every Metal buffer of the process, InstantGS's and MLX's (MLX's own
    /// figures leave InstantGS's out). The peak is the highest of the samples, taken every second and
    /// with every log line.
    private func sampleGPUMemory() {
        activeMemoryBytes = Self.metalDevice?.currentAllocatedSize ?? 0
        peakMemoryBytes = Swift.max(peakMemoryBytes, activeMemoryBytes)
    }
    private static let metalDevice = MTLCreateSystemDefaultDevice()

    /// Handler that reflects thermal state notifications from the training thread into the banner
    /// flags on main.
    private func makeThermalHandler() -> (ThermalThrottleState) -> Void {
        { [weak self] state in
            DispatchQueue.main.async {
                guard let self else { return }
                self.thermalPaused = (state == .paused)
                self.thermalThrottled = (state == .throttled)
            }
        }
    }

    // MARK: - Mesh generation

    var isGeneratingMesh: Bool {
        if case .running = meshPhase { return true }
        return false
    }

    /// Training or mesh generation is running. The work cannot be cancelled,
    /// so the screen hides its back button meanwhile: leaving would free this view model while the
    /// work keeps running, and a second training could then be started next to it.
    var isBusy: Bool {
        if case .running = phase { return true }
        return isGeneratingMesh
    }

    /// Only after training: the mesh comes from the trained splats (their surface depth, flattened
    /// by the geometric regularization), or from training's MVS depth maps when that fails.
    private var canGenerateMesh: Bool {
        if isGeneratingMesh { return false }
        if case .completed = phase { return true }
        return false
    }

    /// Build a vertex-colored mesh via depth → TSDF fusion → Marching Cubes and save it as
    /// capture_<T>_mesh.obj in the capture folder. The depth is the trained splats' surface (holes in
    /// MVS filled, walls flat), or training's MVS depth when that fails. Runs on the same queue as
    /// training so they do not compete for the GPU. Called on every training completion, so there is
    /// no button for it.
    private func generateMesh() {
        guard canGenerateMesh else { return }
        meshPhase = .running
        meshStartDate = Date()
        refreshProgress()
        UIApplication.shared.isIdleTimerDisabled = true
        let startTime = Date()
        // The training's timer stopped when it finished; keep Elapsed (a total, continuing from the
        // training) and the GPU memory moving through the mesh as well.
        let elapsedBase = elapsedSec
        startMetricsTimer(since: startTime, base: elapsedBase)
        let (dir, timestamp) = ensureCaptureFolder(date: startTime)
        // Library treats any .ply other than "_seed" as the main one, so put the mesh in a .obj
        // (separate base).
        let objURL = dir.appendingPathComponent("capture_\(timestamp)_mesh.obj")
        let logURL = dir.appendingPathComponent("capture_\(timestamp)_mesh.log")
        FileManager.default.createFile(atPath: logURL.path, contents: nil)
        let logHandle = try? FileHandle(forWritingTo: logURL)
        let logHandler: (String) -> Void = { msg in
            if let h = logHandle, let d = (msg + "\n").data(using: .utf8) {
                h.write(d)
                try? h.synchronize()
            }
        }
        meshLogURL = logURL
        let geometryCache = geometryCache
        let source = meshSource
        let sourceNote = source != nil
            ? "[mesh] source: the trained Gaussians' surface depth"
            : "[mesh] source: MVS depth (no trained Gaussians kept in memory)"
        // What came while the card was hidden counts for the subject.
        let picture = drawsTraining ? self.picture : nil
        picture?.preparation.advance(by: 0)
        let shown = picture.map { (subject: $0.preparation.subject, range: $0.preparation.range) }
        let (parameters, depthParameters, presetNote) = Self.meshSettings(displayed: picture?.bytes ?? 0)
        trainQueue.async { [weak self] in
            logHandler(sourceNote)
            logHandler("[thermal] before the mesh: \(ProcessInfo.processInfo.thermalState.rawValue)")
            logHandler("[mesh] preset: \(presetNote)")
            // The mesh step's peak physical footprint, for the mesh log.
            let footprint = MemoryFootprintSampler(interval: 0.02, resetMLXPeak: false)
            var built: (mesh: TriangleMesh, source: String)?
            let progress = shown.map { shown in
                MeshingReporter(subject: shown.subject, range: shown.range) { event in
                    picture?.receive(event)
                    if case .built(_, .greatestFiniteMagnitude, _) = event {
                        DispatchQueue.main.async { self?.meshIsWhole = true }
                    }
                }
            }
            if let source {
                do {
                    if let mesh = try CaptureMeshing.reconstruct(
                        model: source.model, cameras: source.cameras,
                        shDegree: source.shDegree, finish: source.finish, parameters: parameters, depth: depthParameters,
                        progress: progress, log: logHandler) {
                        built = (mesh, "Gaussian surface depth")
                    }
                } catch {
                    logHandler("[mesh] Gaussian surface depth failed: \(error)")
                }
                MLX.Memory.clearCache()
                if built == nil { logHandler("[mesh] falling back to the MVS depth") }
            }
            if built == nil, let geometry = geometryCache.geometry {
                do {
                    built = try CaptureMeshing.reconstruct(geometry: geometry, parameters: parameters, log: logHandler)
                        .map { ($0, "MVS depth") }
                    if let built, let picture {
                        picture.receive(.started)
                        picture.receive(.finished(built.mesh))
                    }
                } catch {
                    logHandler("[mesh] MVS depth failed: \(error)")
                }
            }
            let outcome: MeshPhase
            if let (mesh, source) = built {
                do {
                    try MeshOBJWriter.write(
                        mesh, to: objURL,
                        comment: "\(source) → TSDF (voxel "
                            + (parameters.adaptiveVoxel != nil ? "from the depth pixels" : "\(parameters.tsdf.voxelSize) m")
                            + ") → marching cubes")
                    outcome = .completed(
                        objURL: objURL, vertexCount: mesh.vertexCount, triangleCount: mesh.triangleCount)
                } catch {
                    outcome = .failed(String(localized: "Couldn't write the OBJ: \(String(describing: error))"))
                }
            } else {
                outcome = .failed(String(localized: "Couldn't reconstruct a surface"))
            }
            let memory = footprint.stop()
            logHandler("[memory] mesh(app) peak footprint \(MemoryFootprintSampler.megabytes(memory.peak)) "
                       + "(+\(MemoryFootprintSampler.megabytes(memory.delta)) over its start), thermal state "
                       + "\(ProcessInfo.processInfo.thermalState.rawValue)")
            logHandler(String(format: "[timing] mesh(app) = %.2fs", Date().timeIntervalSince(startTime)))
            let hold = picture?.secondsToFinish ?? 0
            if let picture {
                logHandler(picture.summary(.mesh))
                logHandler(String(format: "[display] waits %.2f s more on the finished mesh", hold))
            }
            try? logHandle?.close()
            MLX.Memory.clearCache()
            DispatchQueue.main.async {
                guard let self else {
                    UIApplication.shared.isIdleTimerDisabled = false
                    return
                }
                self.stopMetricsTimer()
                self.sampleGPUMemory()
                self.elapsedSec = elapsedBase + Date().timeIntervalSince(startTime)
                // The picture's change to the finished mesh is seen to its end.
                DispatchQueue.main.asyncAfter(deadline: .now() + hold) { [weak self] in
                    UIApplication.shared.isIdleTimerDisabled = false
                    guard let self else { return }
                    self.meshPhase = outcome
                    // A failed mesh still opens the viewer, without the mesh.
                    self.finishRun()
                }
            }
        }
    }

    /// After training: the mesh where this build makes one (it finishes the run
    /// when done), else the run is finished now.
    private func finishTraining() {
        if AppFeatures.meshGeneration {
            generateMesh()
        } else {
            finishRun()
        }
    }

    /// Training is only done once its mesh is (if any): ask for a name (not in unattended runs), then open
    /// the viewer with all layers.
    private func finishRun() {
        endProgress(finished: true)
        guard let plyURL = lastOutputPLY else { return }
        pendingViewer = ViewerTarget(plyURL: plyURL, logURL: lastLogURL)
        if needsNamePrompt {
            needsNamePrompt = false
            showNamePrompt = true
        } else {
            openViewerIfReady()
        }
    }

    /// Opens the viewer once the naming popup is closed (also called directly when there is none).
    func openViewerIfReady() {
        guard !showNamePrompt, let target = pendingViewer else { return }
        pendingViewer = nil
        // Everything the picture holds is freed before the viewer loads.
        picture = nil
        DispatchQueue.main.async { self.viewerTarget = target }
    }

    /// The seed point cloud + camera marker PLY written by training (if any). Overlaid with GS and
    /// mesh in the viewer.
    var seedPLYURL: URL? {
        guard let folder = captureFolder else { return nil }
        let url = folder.dir.appendingPathComponent("capture_\(folder.timestamp)_seed.ply")
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    /// OBJ of the generated mesh.
    var meshOBJURL: URL? {
        if case .completed(let url, _, _) = meshPhase { return url }
        return nil
    }

    /// Create the output folder capture_<T>/ (reuse it if it exists). File names inside stay
    /// capture_<T>.* (sidecars are resolved by base match).
    private func ensureCaptureFolder(date: Date) -> (dir: URL, timestamp: String) {
        if let folder = captureFolder { return folder }
        let timestamp = Self.captureTimestampString(for: date)
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let dir = docs.appendingPathComponent("capture_\(timestamp)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        captureFolder = (dir, timestamp)
        return (dir, timestamp)
    }

    // MARK: - Preview of the model while it trains

    /// What the model looks like now, from one fixed view; updated every few seconds while training.
    /// Kept after training so it stays on screen through the mesh generation.
    @Published private(set) var previewImage: UIImage?
    /// Counts the pictures (changes with each new one, so the screen can animate the swap).
    @Published private(set) var previewCount = 0

    /// The moving picture of the work in the preview card, from the capture's cameras and points to the finished
    /// mesh; nil when the viewer opens, or when the training starts where that has stills (`drawsTraining`).
    @Published private(set) var picture: ProcessingScene?
    /// The card shows `picture`: until there is a still, also when `picture` is gone already (its last one stays).
    @Published private(set) var showsPreparation = false
    /// The training and the mesh are in `picture`; else the card has stills of the model.
    @Published private(set) var drawsTraining = false
    /// All triangles are there; they are cleaned and simplified.
    private var meshIsWhole = false

    /// `SPLATELIER_TRAINVIEW=0`: stills during the training and the mesh, to measure what the moving picture costs.
    private static let movingTraining = AppFeatures.developerEnvironment["SPLATELIER_TRAINVIEW"] != "0"

    /// `SPLATELIER_PREPVIEW=0` leaves the picture and its reports out of an unattended run, to measure
    /// what they cost.
    private func makePicture() {
        guard AppFeatures.developerEnvironment["SPLATELIER_PREPVIEW"] != "0", let device = Self.metalDevice else { return }
        picture = ProcessingScene(preparation: PreparationScene(capture: scene), device: device) { os_proc_available_memory() > 300 << 20 }
        showsPreparation = true
    }

    /// The picture's last one, once it is taken away.
    func keepLastPicture(_ image: UIImage) {
        guard picture == nil, previewImage == nil else { return }
        previewImage = image
        previewCount += 1
        showsPreparation = false
    }

    /// Before training: the capture's cameras and points in the preview card, where the model's
    /// picture will appear.
    func showCapture() {
        guard case .idle = phase, picture == nil, previewImage == nil else { return }
        makePicture()
    }

    // MARK: - Frame quality before training

    /// How many frames pass the quality check training applies (CaptureFrameQualityFilter with its
    /// default parameters, as CaptureGeometry uses), and why the others don't.
    struct FrameQualitySummary: Equatable {
        let total: Int
        let kept: Int
        /// Dropped for motion blur or a blurred patch.
        let blurred: Int
        /// Dropped for being too dark or too bright.
        let badlyExposed: Int
        /// False when the capture is too short for the check, which then keeps every frame.
        let checked: Bool

        init(reviews: [CaptureFrameQualityFilter.FrameReview], checked: Bool) {
            let dropped = reviews.filter { !$0.kept }
            total = reviews.count
            kept = reviews.count - dropped.count
            blurred = dropped.filter { $0.reasons.contains("blur") || $0.reasons.contains("localblur") }.count
            badlyExposed = dropped.filter { $0.reasons.contains("exposure") }.count
            self.checked = checked
        }
    }

    /// Set once the check has run on the capture (see `reviewFrameQuality`).
    @Published private(set) var frameQuality: FrameQualitySummary?

    /// Runs the quality check once before training, for the capture card's line. Like Review
    /// frames it runs on the main actor (CapturedFrame is not Sendable), so the caller lets the
    /// screen appear first.
    func reviewFrameQuality() {
        guard frameQuality == nil, case .idle = phase else { return }
        let parameters = CaptureFrameQualityFilter.Parameters()
        let checked = parameters.enabled && scene.frames.count >= parameters.minFrameCountForFiltering
        frameQuality = FrameQualitySummary(
            reviews: CaptureFrameQualityFilter.review(scene: scene, parameters: parameters),
            checked: checked)
    }

    /// Handler for the pictures the training loop produces (on the training thread). The pictures
    /// are in sensor orientation, so the image is marked turned upright by its view's pose (a
    /// portrait capture lies on its side, a landscape one does not).
    private func makePreviewHandler() -> (TrainingPreviewFrame) -> Void {
        { [weak self] frame in
            guard let provider = CGDataProvider(data: Data(frame.rgba) as CFData),
                  let cg = CGImage(
                    width: frame.width, height: frame.height, bitsPerComponent: 8, bitsPerPixel: 32,
                    bytesPerRow: frame.width * 4, space: CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                    provider: provider, decode: nil, shouldInterpolate: true,
                    intent: .defaultIntent)
            else { return }
            let turns = SplatViewerThumbnailOrientation.clockwiseQuarterTurns(viewmat: frame.viewmat) ?? 1
            let image = UIImage(cgImage: cg, scale: 1, orientation: .clockwise(quarterTurns: turns))
            DispatchQueue.main.async {
                guard let self else { return }
                self.previewImage = image
                self.previewCount += 1
                self.showsPreparation = false
            }
        }
    }

    // MARK: - Overall progress

    /// One bar for everything after Start training: preparing the frames, training, and the mesh, each
    /// with the share of the time it takes (`TrainingProgressPlan`). Training is exact (iteration /
    /// total); the other two follow the stages the log reports and creep toward the next one in between.
    @Published private(set) var overallProgress: Double = 0
    /// What is being done now ("Training", "Generating mesh", ...).
    @Published private(set) var progressLabel = ""
    /// Detail next to the bar ("iter 400 / 1000" while training).
    @Published private(set) var progressDetail = ""

    private var progressPlan = TrainingProgressPlan(
        frameCount: 600, iterations: 1000, wideLoopClosure: false, mesh: true)
    private var trainingStarted = false
    /// How many preprocessing markers (see `preStages`) the log has reported.
    private var preMarkersSeen = 0
    private var preMarkerDate = Date()
    private var meshStartDate: Date?
    private var progressTimer: Timer?

    /// Preprocessing stages, in the order the log reports them. `marker` is the start of the log line
    /// that ends the stage, `label` the stage that follows.
    private static let preStages: [(marker: String, label: String)] = [
        ("[timing] intake(", String(localized: "Estimating camera poses")),
        ("[timing] BA+geomrefine", String(localized: "Building depth maps")),
        ("[timing] MVS(total)", String(localized: "Preparing to train")),
        ("[timing] === pre-training total", String(localized: "Training")),
    ]

    private func beginProgress() {
        progressPlan = TrainingProgressPlan(
            frameCount: scene.frames.count, iterations: Self.trainingIterations,
            wideLoopClosure: Self.wideLoopModels != nil, mesh: AppFeatures.meshGeneration)
        trainingStarted = false
        preMarkersSeen = 0
        preMarkerDate = Date()
        meshStartDate = nil
        meshIsWhole = false
        refreshProgress()
        progressTimer?.invalidate()
        let timer = Timer(timeInterval: 0.5, repeats: true) { [weak self] timer in
            guard let self else { timer.invalidate(); return }
            MainActor.assumeIsolated { self.refreshProgress() }
        }
        RunLoop.main.add(timer, forMode: .common)
        progressTimer = timer
    }

    private func endProgress(finished: Bool) {
        progressTimer?.invalidate()
        progressTimer = nil
        if finished {
            overallProgress = 1
            progressLabel = ""
            progressDetail = ""
        }
    }

    /// Notes the log lines that mark a preprocessing stage as done.
    private func noteStage(_ msg: String) {
        guard !trainingStarted else { return }
        for (i, stage) in Self.preStages.enumerated() where msg.hasPrefix(stage.marker) {
            preMarkersSeen = Swift.max(preMarkersSeen, i + 1)
            preMarkerDate = Date()
            if i == Self.preStages.count - 1 { trainingStarted = true }
        }
        if msg.hasPrefix("iter ") { trainingStarted = true }
        if trainingStarted, !drawsTraining { picture = nil }
        refreshProgress()
    }

    private func refreshProgress() {
        if let start = meshStartDate, case .running = meshPhase {
            overallProgress = progressPlan.meshing(elapsed: Date().timeIntervalSince(start))
            progressLabel = meshIsWhole ? String(localized: "Cleaning up the mesh") : String(localized: "Generating mesh")
            progressDetail = ""
        } else if case .running(let iter) = phase {
            if trainingStarted {
                overallProgress = progressPlan.training(iteration: iter, of: Self.trainingIterations)
                progressLabel = String(localized: "Training")
                // The App Store build shows the percentage alone; the iteration count is for development.
                progressDetail = AppFeatures.developerInfo ? "iter \(iter) / \(Self.trainingIterations)" : ""
            } else {
                // Preprocessing: from the last finished stage toward the next one.
                overallProgress = progressPlan.preparing(
                    finished: preMarkersSeen, elapsed: Date().timeIntervalSince(preMarkerDate))
                progressLabel = preMarkersSeen == 0
                    ? String(localized: "Reading the frames") : Self.preStages[preMarkersSeen - 1].label
                progressDetail = ""
            }
        }
    }

    // MARK: - log handling (the log itself is the file; only the progress is read from it)

    /// Pick up progress from the "iter <N>: <count> gaussians (InstantGS)" lines of the training loop.
    private func parseProgress(_ msg: String) {
        noteStage(msg)
        guard msg.hasPrefix("iter "), msg.hasSuffix("(InstantGS)"), case .running = phase else { return }
        let parts = msg.split(separator: " ")
        guard parts.count >= 4,
              let iter = Int(parts[1].dropLast())         // Drop the ":"
        else { return }
        phase = .running(iter: iter)
    }

    private static func captureTimestampString(for date: Date) -> String {
        let formatter = DateFormatter()
        formatter.calendar = Calendar(identifier: .gregorian)
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = .current
        formatter.dateFormat = "yyyyMMddHHmmss"
        return formatter.string(from: date)
    }

}

/// Holder of a capture's `CaptureGeometry`, read and written only on the training queue.
private final class GeometryCache: @unchecked Sendable {
    var geometry: CaptureGeometry?
}

/// One training view's camera as the CLI's `mesh-app` and `floater-eval` read it (MESH_CAMERAS_OUT's format).
private struct ExportedCamera: Encodable {
    let viewmat: [Float]
    let intrinsics: [Float]
    let width: Int
    let height: Int
    let timestamp: TimeInterval
}
