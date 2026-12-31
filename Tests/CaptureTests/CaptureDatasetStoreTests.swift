// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import MLX
import Trainer
import simd
import Testing
@testable import Capture

/// A frame whose bytes, pose and time differ from the other indices'; the optional fields are left out unless given.
private func datasetFrame(
    index: Int, width: Int = 4, height: Int = 4, featureObservations: [ARKitFeatureObservation] = [],
    lidarSamples: [LiDARSample] = [], cameraSettings: CameraSettings? = nil, cameraMotion: CameraMotion? = nil,
    captureViewmat: [Float]? = nil
) -> CapturedFrame {
    let pixels = (0..<(width * height * 3)).map { UInt8(($0 * 37 + index * 11) % 251) }
    return CapturedFrame(
        image: MLXArray(pixels, [height, width, 3]),
        viewmat: [1, 0, 0, -Float(index) * 0.05, 0, 1, 0, 0.1, 0, 0, 1, 0.2, 0, 0, 0, 1],
        intrinsics: (fx: 123.5, fy: 124.5, cx: Float(width) / 2, cy: Float(height) / 2),
        width: width, height: height, timestamp: TimeInterval(index) + 0.25, anchorIdentifier: UUID(),
        featureObservations: featureObservations, lidarSamples: lidarSamples, cameraSettings: cameraSettings,
        cameraMotion: cameraMotion, captureViewmat: captureViewmat)
}

/// Runs `body` with a place for a dataset, alone in its folder, and deletes the folder afterwards.
private func withDatasetURL(_ body: (URL) throws -> Void) throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("dataset_\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: root) }
    try body(root.appendingPathComponent("capture_test.dataset"))
}

/// Pose, intrinsics, size, points and image bytes come back exactly. Saving over a dataset replaces it, and leaves
/// nothing else behind.
@Test
func datasetStoreRoundTrips() throws {
    let scene = CapturedScene(
        frames: (0..<3).map { datasetFrame(index: $0, width: 6, height: 4) },
        sparsePoints: [SIMD3(0.1, 0.2, 0.3), SIMD3(-1, 2, -3)], baRefinedPoints: [SIMD3(0.5, 0.5, 0.5)],
        lidarPoints: [], diagnostics: nil)
    try withDatasetURL { dir in
        try CaptureDatasetStore.save(scene.withFrames([scene.frames[2]]), to: dir)
        try CaptureDatasetStore.save(scene, to: dir)
        let fm = FileManager.default
        #expect(try fm.contentsOfDirectory(atPath: dir.deletingLastPathComponent().path) == ["capture_test.dataset"])
        #expect(fm.fileExists(atPath: dir.appendingPathComponent("manifest.json").path))
        #expect(fm.fileExists(atPath: dir.appendingPathComponent("frames/00000.rgb").path))

        let loaded = try CaptureDatasetStore.load(from: dir)
        #expect(loaded.sparsePoints == scene.sparsePoints && loaded.baRefinedPoints == scene.baRefinedPoints)
        #expect(loaded.lidarPoints.isEmpty)
        try #require(loaded.frames.count == 3)
        for (a, b) in zip(loaded.frames, scene.frames) {
            #expect(a.width == 6 && a.height == 4 && a.viewmat == b.viewmat && a.intrinsics == b.intrinsics)
            #expect(abs(a.timestamp - b.timestamp) < 1e-6 && a.anchorIdentifier == b.anchorIdentifier)
            #expect(a.image.asArray(UInt8.self) == b.image.asArray(UInt8.self))
        }
    }
}

/// What only some frames carry comes back and survives a pose change, and a frame without it (as in a dataset from
/// before the field existed) loads without it: feature observations (with IDs beyond JSON's number precision), LiDAR
/// samples, the camera's exposure and white balance, its motion, and the pose streamed at capture time.
@Test
func datasetStoreRoundTripsTheOptionalFieldsOfAFrame() throws {
    var stream = datasetFrame(index: 0).viewmat
    stream[3] += 0.1   // the anchor moved 10 cm after the frame was taken
    let full = datasetFrame(
        index: 0,
        featureObservations: [
            ARKitFeatureObservation(trackID: UInt64.max - 3, cameraPoint: SIMD3(0.1, -0.2, 1.5)),
            ARKitFeatureObservation(trackID: 42, cameraPoint: SIMD3(-0.3, 0.4, 2.25)),
        ],
        lidarSamples: [
            LiDARSample(cameraPoint: SIMD3(0.1, -0.2, 1.5), confidenceLevel: 2, depthSpread: 0.01),
            LiDARSample(cameraPoint: SIMD3(-0.3, 0.4, 2.25), confidenceLevel: 1, depthSpread: 0),
        ],
        cameraSettings: CameraSettings(exposureDuration: 0.004, exposureOffset: -0.25, iso: 320,
                                       whiteBalanceGains: [1.95, 1, 2.125], exposureLocked: true,
                                       whiteBalanceLocked: false),
        cameraMotion: CameraMotion(angularVelocity: [0, 1.25, 0.5], linearVelocity: [0.25, 0, -0.5], interval: 1.0 / 60),
        captureViewmat: stream)
    let bare = datasetFrame(index: 1)
    try withDatasetURL { dir in
        try CaptureDatasetStore.save(CapturedScene(frames: [full, bare], sparsePoints: []), to: dir)
        let frames = try CaptureDatasetStore.load(from: dir).frames
        for frame in [frames[0], frames[0].withViewmat(stream)] {
            #expect(frame.featureObservations == full.featureObservations && frame.lidarSamples == full.lidarSamples)
            #expect(frame.cameraSettings == full.cameraSettings && frame.cameraMotion == full.cameraMotion)
            #expect(frame.captureViewmat == stream)
        }
        #expect(frames[0].viewmat == full.viewmat)
        #expect(frames[1].featureObservations.isEmpty && frames[1].lidarSamples.isEmpty)
        #expect(frames[1].cameraSettings == nil && frames[1].cameraMotion == nil && frames[1].captureViewmat == nil)

        // The intake summaries cover only the frames that have the values.
        let settings = try #require(CameraSettings.summary(of: frames))
        #expect(settings.hasPrefix("[camera] 1/2 frames"), "\(settings)")
        #expect(settings.contains("ISO 320–320") && settings.contains("exposure locked 1/1")
                && settings.contains("WB locked 0/1"), "\(settings)")
        // 1.25 rad/s × 4 ms × fx 123.5 = 0.62 px.
        let motion = try #require(CameraMotion.summary(of: frames))
        #expect(motion.hasPrefix("[motion] 1/2 frames"), "\(motion)")
        #expect(motion.contains("rotational blur median 0.62"), "\(motion)")
        #expect(CameraSettings.summary(of: [bare]) == nil && CameraMotion.summary(of: [bare]) == nil)
    }
}

/// A yaw of 0.02 rad and a 1 cm step to the right over 1/60 s give the expected velocities in the
/// camera's axes, and the blur in pixels follows from them.
@Test
func cameraMotionFromTwoPoses() throws {
    let dt = 1.0 / 60
    let yaw: Float = 0.02
    // A camera rotated 90° about world z, so world and camera axes differ.
    let base = simd_float4x4(simd_quatf(angle: .pi / 2, axis: SIMD3(0, 0, 1)))
    var next = base * simd_float4x4(simd_quatf(angle: yaw, axis: SIMD3(0, 1, 0)))
    let right = base * SIMD4<Float>(0.01, 0, 0, 0)     // 1 cm along the camera's x, in world
    next.columns.3 = base.columns.3 + right
    let m = try #require(CameraMotion(from: base, at: 10, to: next, at: 10 + dt))
    #expect(abs(m.angularVelocity[1] - yaw / Float(dt)) < 1e-3, "\(m.angularVelocity)")
    #expect(abs(m.angularVelocity[0]) < 1e-4 && abs(m.angularVelocity[2]) < 1e-4)
    // The translation is read in the second camera's axes, turned by the yaw.
    #expect(abs(m.linearVelocity[0] - 0.01 * cos(yaw) / Float(dt)) < 1e-3, "\(m.linearVelocity)")
    #expect(abs(m.interval - dt) < 1e-9)
    // 1.2 rad/s for 4 ms at 800 px is 3.84 px; 0.6 m/s at 1 m depth is 1.92 px.
    #expect(abs(m.rotationalBlurPixels(exposure: 0.004, focal: 800) - 3.84) < 0.01)
    #expect(abs(m.translationalBlurPixels(exposure: 0.004, focal: 800, depth: 1) - 1.92) < 0.01)
    #expect(CameraMotion(from: base, at: 10, to: next, at: 10) == nil)
}

/// The LiDAR points move with each frame's current pose, so a pose change (BA) moves them too.
@Test
func lidarPointsMoveWithThePose() {
    // 90° about +Y, then translation: world = Rᵀ (p − t) inverts p = R·world + t.
    let world = SIMD3<Float>(0.5, -0.25, 2)
    let vm: [Float] = [0, 0, -1, 0.1, 0, 1, 0, 0.2, 1, 0, 0, 0.3, 0, 0, 0, 1]
    let sample = LiDARSample(cameraPoint: toCamera(world, vm), confidenceLevel: 2, depthSpread: 0)
    let frame = datasetFrame(index: 0, lidarSamples: [sample])
    let moved = CapturedScene(frames: [frame], sparsePoints: []).withFrames([frame.withViewmat(vm)])
    #expect(simd_distance(moved.lidarWorldPoints[0], world) < 1e-5)

    // Old datasets without per-frame samples fall back to the scene's world points.
    let old = CapturedScene(frames: [datasetFrame(index: 0)], sparsePoints: [], lidarPoints: [world])
    #expect(old.lidarWorldPoints == [world])
}

/// After save, frames drop their in-memory images and read them back from the dataset; every copy of a frame shares
/// that. Undistorted frames (saved image differs from the captured one) and unsaved frames stay in memory.
@Test
func savedImagesReleaseAndReloadExactly() throws {
    let frames = (0..<3).map { datasetFrame(index: $0, width: 6, height: 4) }
    let originals = frames.map { $0.image.asArray(UInt8.self) }
    let undistorted = datasetFrame(index: 3, width: 6, height: 4)
        .undistorted(target: frames[0].intrinsics, distortion: RadialDistortion(k1: 0.01, k2: 0))
    let scene = CapturedScene(frames: frames + [undistorted], sparsePoints: [])
    let copy = scene.withFrames(scene.frames.map { $0.withViewmat($0.viewmat) })
    try withDatasetURL { dir in
        #expect(scene.releaseSavedImages() == 0, "nothing is saved yet")
        try CaptureDatasetStore.save(scene, to: dir)
        #expect(scene.savedDataset != nil)
        #expect(copy.releaseSavedImages() == 3)
        #expect(scene.releaseSavedImages() == 0, "copies share the released storage")
        for i in 0..<3 {
            #expect(scene.frames[i].image.asArray(UInt8.self) == originals[i])
            #expect(copy.frames[i].originalImage.asArray(UInt8.self) == originals[i])
        }

        // Another attempt after a failed training saves the released frames to the same place, from which they are read.
        try CaptureDatasetStore.save(scene, to: dir)
        #expect(scene.releaseSavedImages() == 0)
        for i in 0..<3 { #expect(copy.frames[i].image.asArray(UInt8.self) == originals[i]) }

        let loaded = try CaptureDatasetStore.load(from: dir)
        #expect(loaded.releaseSavedImages() == 4)
        #expect(loaded.frames[1].image.asArray(UInt8.self) == originals[1])
    }
}

@Test
func retiredDatasetStaysReadableUntilFramesAreReleased() throws {
    let fm = FileManager.default
    func retired() -> Set<String> {
        Set((try? fm.contentsOfDirectory(atPath: CaptureDatasetFiles.retiredRoot.path)) ?? [])
    }
    try withDatasetURL { dir in
        let before = retired()
        var scene: CapturedScene? = CapturedScene(frames: [datasetFrame(index: 0)], sparsePoints: [])
        let original = scene!.frames[0].image.asArray(UInt8.self)
        try CaptureDatasetStore.save(scene!, to: dir).retire()
        scene!.releaseSavedImages()

        // Out of its original place at once, still readable from where it moved.
        #expect(!fm.fileExists(atPath: dir.path))
        let moved = retired().subtracting(before)
        #expect(moved.count == 1)
        #expect(scene!.frames[0].image.asArray(UInt8.self) == original)

        // Deleted with the last frame that reads from it.
        scene = nil
        #expect(retired().isDisjoint(with: moved))
    }
}
