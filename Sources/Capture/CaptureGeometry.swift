// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// What training and meshing share up to MVS: the frames after intake and BA, and the MVS result
// (the seed point cloud for training, the depth maps for meshing). Training builds it
// (`CaptureTraining.prepareGeometry`) and meshing after training reuses it instead of redoing
// intake, BA and MVS, so the mesh and the splats also share the same poses.

import Foundation
import MLX
import Trainer

public final class CaptureGeometry: @unchecked Sendable {
    /// Frames of the capture it was built from, including those intake dropped.
    let capturedFrameCount: Int
    /// Frames after pose-outlier and quality filtering and BA (undistorted if the lens distortion
    /// is significant).
    public let scene: CapturedScene
    let sceneScale: Float
    /// Voxel the MVS points were deduplicated at (the seed fusion matches it).
    let mvsVoxelSize: Float?
    /// MVS depth maps behind the point cloud, for meshing (nil if they could not be written).
    private let depthMaps: DepthMapFile?

    private let lock = NSLock()
    private var seedCloud: CaptureTraining.SeedCloud?
    private var keepsSeedCloud = false

    init(capturedFrameCount: Int, scene: CapturedScene,
         sceneScale: Float, mvsVoxelSize: Float?, seedCloud: CaptureTraining.SeedCloud?,
         depthMaps: DepthMapFile?) {
        self.capturedFrameCount = capturedFrameCount
        self.scene = scene
        self.sceneScale = sceneScale
        self.mvsVoxelSize = mvsVoxelSize
        self.seedCloud = seedCloud
        self.depthMaps = depthMaps
    }

    /// The MVS depth maps (read back from disk on each call).
    public func depthViews() throws -> [CostVolumeMVS.DepthView] {
        guard let depthMaps else { throw DepthMapFile.FileError.unavailable }
        return try depthMaps.read()
    }

    /// Reads single MVS depth maps from the file; nil without one.
    func depthMapReader() throws -> DepthMapFile.Reader? { try depthMaps.map { try DepthMapFile.Reader($0) } }

    /// The MVS seed point cloud, handed over once: training only needs it for initialization, so
    /// it is not kept (millions of points) once taken.
    func takeSeedCloud() -> CaptureTraining.SeedCloud? {
        lock.lock()
        defer { lock.unlock() }
        let cloud = seedCloud
        if !keepsSeedCloud { seedCloud = nil }
        return cloud
    }

    /// Training can start from this geometry more than once (comparisons): the seed point cloud stays.
    public func keepSeedCloud() { lock.withLock { keepsSeedCloud = true } }
}

/// MVS depth maps written to a temporary file as MVS produces them (7 bytes per MVS pixel, about
/// 205MB for 600 frames), so they are never all resident, and read back when meshing. The file
/// goes with this object.
final class DepthMapFile: @unchecked Sendable {
    enum FileError: Error { case unavailable, truncated }

    let url: URL
    private var handle: FileHandle?
    private(set) var count = 0
    private(set) var byteCount = 0
    private var writeError: Error?

    init() throws {
        let directory = CaptureScratch.directory("mvs-depth")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        url = directory.appendingPathComponent(UUID().uuidString + ".bin")
        guard FileManager.default.createFile(atPath: url.path, contents: nil) else {
            throw CocoaError(.fileWriteUnknown)
        }
        handle = try FileHandle(forWritingTo: url)
    }

    deinit {
        try? handle?.close()
        try? FileManager.default.removeItem(at: url)
    }

    /// Per view: width, height (Int32), viewmat (16) and fx, fy, cx, cy (Float32), depth (w·h
    /// Float32), rgb (w·h·3 bytes).
    func append(_ v: CostVolumeMVS.DepthView) {
        guard writeError == nil, let handle else { return }
        var data = Data(capacity: Self.headerBytes + v.depth.count * 4 + v.rgb.count)
        withUnsafeBytes(of: Int32(v.width)) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: Int32(v.height)) { data.append(contentsOf: $0) }
        let camera = v.viewmat + [v.intrinsics.fx, v.intrinsics.fy, v.intrinsics.cx, v.intrinsics.cy]
        camera.withUnsafeBytes { data.append(contentsOf: $0) }
        v.depth.withUnsafeBytes { data.append(contentsOf: $0) }
        data.append(contentsOf: v.rgb)
        do {
            try handle.write(contentsOf: data)
            count += 1
            byteCount += data.count
        } catch {
            writeError = error
        }
    }

    /// Closes the file; throws the first write error.
    func finishWriting() throws {
        try handle?.close()
        handle = nil
        if let writeError { throw writeError }
    }

    private static let headerBytes = 8 + 20 * 4

    /// The depth maps one at a time, by the pose of their frame.
    final class Reader {
        private struct Entry { var width: Int, height: Int, offset: UInt64, intrinsics: [Float] }
        private let file: DepthMapFile   // the file goes with it
        private let handle: FileHandle
        private var entries: [[Float]: Entry] = [:]

        init(_ file: DepthMapFile) throws {
            self.file = file
            handle = try FileHandle(forReadingFrom: file.url)
            var offset: UInt64 = 0
            for _ in 0..<file.count {
                let header = try read(DepthMapFile.headerBytes, at: offset)
                let size = header.withUnsafeBytes {
                    ($0.loadUnaligned(fromByteOffset: 0, as: Int32.self), $0.loadUnaligned(fromByteOffset: 4, as: Int32.self))
                }
                let camera = header.withUnsafeBytes { raw in
                    (0..<20).map { raw.loadUnaligned(fromByteOffset: 8 + 4 * $0, as: Float.self) }
                }
                offset += UInt64(DepthMapFile.headerBytes)
                entries[Array(camera[0..<16])] = Entry(width: Int(size.0), height: Int(size.1), offset: offset,
                                                       intrinsics: Array(camera[16...]))
                offset += UInt64(size.0) * UInt64(size.1) * 7
            }
        }

        deinit { try? handle.close() }

        private func read(_ n: Int, at offset: UInt64) throws -> Data {
            try handle.seek(toOffset: offset)
            guard let data = try handle.read(upToCount: n), data.count == n else { throw FileError.truncated }
            return data
        }

        /// Reads the map of the frame with this pose; nil when it has none.
        func depth(viewmat: [Float]) -> (() throws -> HazeSplats.Depth?)? {
            guard let e = entries[viewmat] else { return nil }
            return { [self] in
                try autoreleasepool {
                    let data = try read(e.width * e.height * 4, at: e.offset)
                    let values = [Float](unsafeUninitializedCapacity: e.width * e.height) { buffer, n in
                        n = data.copyBytes(to: buffer) / 4
                    }
                    let k = e.intrinsics
                    return HazeSplats.Depth(width: e.width, height: e.height, values: values,
                                            intrinsics: (fx: k[0], fy: k[1], cx: k[2], cy: k[3]))
                }
            }
        }
    }

    func read() throws -> [CostVolumeMVS.DepthView] {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        func read(_ n: Int) throws -> Data {
            guard let data = try handle.read(upToCount: n), data.count == n else {
                throw FileError.truncated
            }
            return data
        }
        func floats(_ data: Data, at offset: Int, count: Int) -> [Float] {
            [Float](unsafeUninitializedCapacity: count) { buffer, initialized in
                data.withUnsafeBytes { raw in
                    UnsafeMutableRawBufferPointer(buffer).copyMemory(
                        from: UnsafeRawBufferPointer(rebasing: raw[offset ..< offset + count * 4]))
                }
                initialized = count
            }
        }
        var views: [CostVolumeMVS.DepthView] = []
        views.reserveCapacity(count)
        for _ in 0..<count {
            // FileHandle hands back autoreleased buffers; without a pool per view they all (205MB
            // for 600 frames) stayed alive into training on the same thread.
            try autoreleasepool {
                let header = try read(Self.headerBytes)
                let w = Int(header.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 0, as: Int32.self) })
                let h = Int(header.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 4, as: Int32.self) })
                let camera = floats(header, at: 8, count: 20)
                let depth = floats(try read(w * h * 4), at: 0, count: w * h)
                let rgb = [UInt8](try read(w * h * 3))
                views.append(CostVolumeMVS.DepthView(
                    width: w, height: h, depth: depth, rgb: rgb, viewmat: Array(camera[0..<16]),
                    intrinsics: (fx: camera[16], fy: camera[17], cx: camera[18], cy: camera[19])))
            }
        }
        return views
    }
}

extension CaptureTraining {

    /// Intake (pose outliers, quality filter) → BA → MVS. The defaults are
    /// the app's configuration (`MVSMode`).
    public static func prepareGeometry(
        scene: CapturedScene,
        // Receives the capture's cameras and points step by step, for a display (PreparationScene). Called on the
        // threads of the stages; it must return at once. nil: nothing is computed for it.
        progress: (@Sendable (PreparationEvent) -> Void)? = nil,
        // ORB feature cap and FAST threshold. More gives more BA points and a denser seed.
        orbMaxKeypointsPerFrame: Int = 1500,
        orbFastThreshold: Float = 0.05,
        // Estimate radial lens distortion (k1, k2) in BA; if significant, run MVS and training on
        // undistorted images.
        lensDistortion: LensDistortionEstimation.Parameters = .init(),
        // Wide-angle loop closure with FlexGlue (CaptureBA+FlexGlueLoop): the folder
        // holding its models (FlexGlueMatcher), nil = off.
        wideLoopModels: URL? = nil,
        // Tracks across wide view angles, measured where a first BA says they are, and a second BA with them
        // (CaptureBA+GuidedTracks). nil = with the wide-angle loop closure only: on their own they cost some captures
        // accuracy, together with its matches none.
        guidedTracks: Bool? = nil,
        // A last BA also solves each frame's principal point, with a Gaussian prior around ARKit's
        // of this σ (fraction of the longer side); nil = ARKit's. Not with revertToARKitPoses (a
        // principal point fits only the pose solved with it).
        principalPointSigma: Float? = CaptureBA.defaultPrincipalPointSigma,
        // That BA also solves one scale of ARKit's focal lengths, with a Gaussian prior of this σ around 1, and the
        // radial distortion together with the poses; nil = ARKit's focal lengths.
        focalSigma: Float? = CaptureBA.defaultFocalSigma,
        // Another way through the pose stage for captures whose photos hold few corners
        // (CaptureBA+SparseFeatures); the others do not change. nil = off.
        sparseFeatures: CaptureBA.SparseFeatureParameters? = .init(),
        frameQualityFilter: CaptureFrameQualityFilter.Parameters = .init(),
        // MVS dense seed (PocketGS Operator G). See MVSMode.
        mvsParameters: CostVolumeMVS.Parameters = MVSMode.mvsParameters,
        // Downscale factor of the MVS input (box average, intrinsics also 1/s). nil = the smallest
        // integer factor making the long side ≤ mvsTargetLongSide px, 1 = full size. At full size
        // Census 5x5 cannot absorb the ARKit pose epipolar error (1-4px) and it breaks down.
        mvsDownscale: Int? = nil,
        // Far clip for the dense seed: drop points beyond factor × sceneScale from the camera
        // centroid (guards against far floaters from depth outliers). 0 disables. The depth maps
        // for meshing are not clipped.
        seedFarClipFactor: Float = 6.0,
        // For pose accuracy evaluation: write post-BA (and pre-BA) viewmats / intrinsics /
        // timestamps as JSON.
        poseDumpURL: URL? = nil,
        // For pose accuracy evaluation: after BA, put every frame back on its ARKit pose. The
        // frame set and lens undistortion stay as BA left them, so only the poses differ.
        revertToARKitPoses: Bool = false,
        log: (String) -> Void = { print($0) }
    ) throws -> CaptureGeometry {
        precondition(!scene.frames.isEmpty, "CapturedScene has no frames")
        logIntake(scene: scene, log: log)
        let reporter = progress.map { PreparationReporter(scene: scene, send: $0) }
        reporter?.started(scene)
        // The quality filter, the pose stage and MVS take the frames one after another, and training reads only
        // its views. Release the captured images a saved dataset backs (a .valset; the app saves one before
        // training), so that the full-size frames of a whole capture are never resident together; every reader
        // reloads its frame from disk.
        let released = scene.releaseSavedImages()
        if released > 0 {
            MLX.Memory.clearCache()   // where the released buffers went
            log("released \(released) captured image(s) from memory to the saved dataset")
        }

        let memory = MemoryFootprintSampler(interval: 0.02, resetMLXPeak: false)
        // [timing] Diagnostic log of per-phase preprocessing wall-clock.
        let t0 = Date()
        var tMark = t0
        func phaseMs(_ name: String) {
            let now = Date()
            log(String(format: "[timing] %@ = %.2fs", name, now.timeIntervalSince(tMark)))
            tMark = now
        }

        let intake = try GPUStage.run("intake", log: log) {
            try filterFrames(scene: scene, frameQualityFilter: frameQualityFilter, reporter: reporter, log: log)
        }
        phaseMs("intake(outlier+quality)")
        ProcessMemoryProbe.mark("intake", log: log)

        var workingScene = try GPUStage.run("poses", log: log) {
            try refinePoses(
                intake.scene, preBaScale: intake.preBaScale,
                orbFastThreshold: orbFastThreshold, orbMaxKeypointsPerFrame: orbMaxKeypointsPerFrame,
                // Add multi-view tracks from ARKit feature-point IDs to the BA observations
                // (CaptureBA.buildARKitTracks).
                useARKitTracks: true, lensDistortion: lensDistortion, wideLoopModels: wideLoopModels,
                guidedTracks: guidedTracks ?? (wideLoopModels != nil),
                principalPointSigma: revertToARKitPoses ? nil : principalPointSigma, focalSigma: focalSigma,
                sparseFeatures: sparseFeatures, reporter: reporter, log: log)
        }
        phaseMs("BA+geomrefine(ORB/match/loop/triangulate/BA/undistort)")
        log(memory.stageLine("poses"))
        ProcessMemoryProbe.mark("BA", log: log)
        if let poseDumpURL {
            writePoseDump(before: intake.scene, after: workingScene, to: poseDumpURL, log: log)
        }
        if revertToARKitPoses {
            var arkitByTimestamp: [TimeInterval: [Float]] = [:]
            for f in intake.scene.frames { arkitByTimestamp[f.timestamp] = f.viewmat }
            workingScene = workingScene.withFrames(workingScene.frames.map { f in
                f.withViewmat(arkitByTimestamp[f.timestamp] ?? f.viewmat)
            })
            log("pose source: ARKit (BA poses discarded; frame set and undistortion kept)")
        }

        if let reporter {
            var cameras: [Int: [Float]] = [:]
            for f in workingScene.frames { cameras[reporter.index(f)] = f.viewmat }
            reporter.send(.posesFinished(cameras: cameras))
        }

        let sceneScale = sceneScale(workingScene.frames)
        let farClip = SeedFarClip(frames: workingScene.frames, sceneScale: sceneScale, factor: seedFarClipFactor)
        // The depth maps go to disk as MVS produces them (for meshing after training).
        var depthMaps: DepthMapFile?
        let cloud = try GPUStage.run("MVS", log: log) {
            do {
                depthMaps = try DepthMapFile()   // a new one for each attempt
            } catch {
                log("[warn] could not create a file for the MVS depth maps (\(error)); meshing is unavailable")
            }
            return try mvsSeedCloud(
                scene: workingScene, parameters: mvsParameters, downscale: mvsDownscale, farClip: farClip,
                depthMaps: depthMaps.map { file in { file.append($0) } }, reporter: reporter, log: log)
        }
        if let reporter, let cloud { reporter.seed(cloud) }
        if let file = depthMaps {
            do {
                try file.finishWriting()
                log(String(format: "MVS depth maps (%d views, %.0f MB) kept on disk for meshing",
                           file.count, Double(file.byteCount) / 1_048_576))
            } catch {
                log("[warn] could not write the MVS depth maps (\(error)); meshing is unavailable")
                depthMaps = nil
            }
        }
        log(String(format: "[timing] === geometry total (intake+BA+MVS) = %.2fs ===",
                   Date().timeIntervalSince(t0)))
        ProcessMemoryProbe.mark("MVS", log: log)
        return CaptureGeometry(
            capturedFrameCount: scene.frames.count, scene: workingScene,
            sceneScale: sceneScale, mvsVoxelSize: mvsParameters.voxelDedupSize, seedCloud: cloud,
            depthMaps: depthMaps)
    }
}
