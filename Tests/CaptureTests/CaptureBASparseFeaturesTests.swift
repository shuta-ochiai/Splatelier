// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The decisions of the pose stage for captures with few corners (CaptureBA+SparseFeatures).

import Foundation
import MLX
import simd
import Testing
@testable import Capture
@testable import Trainer

private let sparse = CaptureBA.SparseFeatureParameters()

/// The median photo decides: a few empty photos do not switch a capture over, nor do a few rich ones keep it out.
@Test
func sparseFeaturesApplyByTheMedianPhoto() {
    #expect(sparse.applies(keypointCounts: [90, 100, 120, 2000, 2000]))
    #expect(!sparse.applies(keypointCounts: [0, 0, 900, 1000, 1100]))
    #expect(!sparse.applies(keypointCounts: []))
}

/// The threshold is halved until enough corners are found, and never goes below the lowest one.
@Test
func fastThresholdIsLoweredOnlyAsFarAsNeeded() {
    #expect(sparse.loweredFASTThreshold(from: 0.05) { $0 < 0.03 ? 1200 : 100 } == 0.025)
    #expect(sparse.loweredFASTThreshold(from: 0.05) { _ in 100 } == 0.0125)
}

/// The photos with the fewest observations go first, at most a fifth of all, and never one that has to stay.
@Test
func weakFramesAreLimitedAndSpareKeptOnes() {
    var counts = [Int](repeating: 500, count: 10)
    counts[2] = 20; counts[4] = 5; counts[6] = 10; counts[8] = 0
    #expect(sparse.weakFrames(observationCounts: counts) == [4, 8])
    #expect(sparse.weakFrames(observationCounts: counts, kept: [8]) == [4, 6])
    #expect(sparse.weakFrames(observationCounts: [500, 30, 31, 400, 300]).isEmpty)
}

/// Matches 0-1 and 1-2 through the same keypoint become one track over three photos. Two keypoints of photo 0 that
/// lead to the same one in photo 1 contradict each other, and a lone match has nothing to join: both stay matches.
@Test
func matchesSharingAKeypointBecomeTracks() {
    func at(_ frame: Int, _ x: Float) -> CaptureBA.TrackObservation { .init(frame: frame, pixel: SIMD2(x, 7)) }
    let merged = CaptureBA.mergedTracks(matches: [
        (a: at(0, 10), b: at(1, 11)),
        (a: at(0, 50), b: at(1, 60)),
        (a: at(1, 11), b: at(2, 12)),
        (a: at(0, 55), b: at(1, 60)),
        (a: at(0, 90), b: at(1, 91)),
    ])
    #expect(merged.tracks == [[at(0, 10), at(1, 11), at(2, 12)]])
    #expect(merged.unmerged == [1, 3, 4])
}

/// On unless a developer switch says off, for captures with few corners only unless it says all.
@Test
func sparseFeaturesSwitchValues() {
    for value in [nil, "", "1", "on"] { #expect(CaptureBA.sparseFeatures(setting: value)?.maxMedianKeypoints == 300) }
    for value in ["0", "off", "No", "false"] { #expect(CaptureBA.sparseFeatures(setting: value) == nil) }
    #expect(CaptureBA.sparseFeatures(setting: "all")?.maxMedianKeypoints == .max)
}

/// The plane's geometry with the photos at `blank` plain grey and the pose stage for few corners as given.
private func planeGeometry(blank: Set<Int>, sparse: CaptureBA.SparseFeatureParameters?) throws -> (geometry: CaptureGeometry, log: [String]) {
    let scene = planeScene()
    let frames = scene.frames.enumerated().map { i, f in
        !blank.contains(i) ? f : CapturedFrame(
            image: MLXArray.full([f.height, f.width, 3], values: MLXArray(UInt8(128))), viewmat: f.viewmat, intrinsics: f.intrinsics,
            width: f.width, height: f.height, timestamp: f.timestamp)
    }
    var quality = CaptureFrameQualityFilter.Parameters(), log: [String] = []
    quality.enabled = false
    let geometry = try CaptureTraining.prepareGeometry(
        scene: CapturedScene(frames: frames, sparsePoints: scene.sparsePoints), sparseFeatures: sparse, frameQualityFilter: quality,
        mvsDownscale: 1) { log.append($0) }
    return (geometry, log)
}

private let everyCapture = CaptureBA.sparseFeatures(setting: "all")

/// A photo nothing holds is in neither the training views nor the held-out ones nor the depth maps the mesh is made from.
@Test
func photoLeftOutIsLeftOutEverywhere() throws {
    let (geometry, _) = try planeGeometry(blank: [6], sparse: everyCapture)
    let split = CaptureTraining.evaluationSplit(geometry: geometry, holdoutEvery: 4)
    let kept = Set(planeScene().frames.map(\.timestamp)).subtracting([6])
    #expect(Set(geometry.scene.frames.map(\.timestamp)) == kept)
    #expect(Set((split.training + split.heldOut).map(\.timestamp)) == kept)
    let poses = Set(geometry.scene.frames.map(\.viewmat)), depths = try geometry.depthViews()
    #expect(depths.count == kept.count && depths.allSatisfy { poses.contains($0.viewmat) })
}

/// With most photos held by nothing, the capture is solved as without the special stage, and keeps all its photos.
@Test
func tooFewHeldPhotosFallBackToTheUsualWay() throws {
    let blank: Set<Int> = [0, 1, 2, 3, 10, 11, 12, 13]
    let (geometry, log) = try planeGeometry(blank: blank, sparse: everyCapture)
    let usual = try planeGeometry(blank: blank, sparse: nil).geometry
    #expect(log.contains { $0.contains("solving the usual way") })
    #expect(geometry.scene.frames.count == 14 && usual.scene.frames.count == 14)
    for (a, b) in zip(geometry.scene.frames, usual.scene.frames) {
        #expect(simd_distance(FrameSubsampler.cameraCenter(viewmat: a.viewmat), FrameSubsampler.cameraCenter(viewmat: b.viewmat)) < 0.005)
    }
    #expect(sparse.holdsEnough(observationCounts: [500, 30, 0, 0]) && !sparse.holdsEnough(observationCounts: [500, 29, 0, 0]))
}

/// A long capture (370 photos, all of them close together and seeing the same) stays bounded: a fixed number of loop
/// pairs per photo, and joining the matches of 1000 corners in every photo takes seconds at most.
@Test
func longCaptureStaysBounded() {
    let n = 370
    let viewmats = (0..<n).map { i -> [Float] in [1, 0, 0, 0.001 * Float(i % 40), 0, 1, 0, 0.001 * Float(i / 40), 0, 0, 1, 0, 0, 0, 0, 1] }
    #expect(CaptureBA.loopClosureCandidates(viewmats: viewmats, maxPerFrame: 3 * sparse.loopCandidateFactor).count <= 6 * n)
    let covisible = CaptureBA.covisibleLoopClosureCandidates(
        viewmats: viewmats, visible: Array(repeating: [.max, .max], count: n), minGap: 30 / sparse.loopCandidateFactor,
        maxPerFrame: 6 * sparse.loopCandidateFactor)
    #expect(!covisible.isEmpty && covisible.count <= 12 * n)
    func at(_ frame: Int, _ x: Int) -> CaptureBA.TrackObservation { .init(frame: frame, pixel: SIMD2(Float(x), 7)) }
    let matches = (0..<(n - 1)).flatMap { f in (0..<1000).map { (a: at(f, $0), b: at(f + 1, $0)) } }
    var merged: (tracks: [[CaptureBA.TrackObservation]], unmerged: [Int]) = ([], [])
    let time = ContinuousClock().measure { merged = CaptureBA.mergedTracks(matches: matches) }
    #expect(merged.tracks.count == 1000 && merged.tracks.allSatisfy { $0.count == n } && merged.unmerged.isEmpty)
    #expect(time < .seconds(20), "\(time)")
}
