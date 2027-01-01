// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import MLX
import Testing
@testable import Capture

/// What a 16×16 test frame shows.
private enum Look {
    /// A checkerboard of 0.5 ± amplitude: sharp edges, and a sharpness score proportional to it.
    case checker(Float)
    case flat(Float)

    var pixels: [Float] {
        (0..<256).flatMap { i -> [Float] in
            switch self {
            case .checker(let amplitude): [Float](repeating: 0.5 + ((i / 16 + i % 16) % 2 == 0 ? amplitude : -amplitude), count: 3)
            case .flat(let value): [Float](repeating: value, count: 3)
            }
        }
    }
}

/// Runs the filter on twelve sharp frames, some of them looking different, and returns the dropped
/// ones with the reasons `review` gives (for the UI), which must keep the same frames as `filter`
/// (for training). With `yaw` (rad/s of each frame) the frames carry their motion.
private func dropped(
    _ others: [Int: Look], yaw: [Float]? = nil,
    adjust: (inout CaptureFrameQualityFilter.Parameters) -> Void = { _ in }
) -> [Int: [String]] {
    let frames = (0..<12).map { i in
        CapturedFrame(
            image: MLXArray((others[i] ?? .checker(0.25)).pixels, [16, 16, 3]),
            viewmat: viewmat(center: SIMD3(Float(i) * 0.05, 0, 0)), intrinsics: (fx: 100, fy: 100, cx: 8, cy: 8),
            width: 16, height: 16, timestamp: Double(i),
            cameraSettings: yaw.map { _ in CameraSettings(exposureDuration: 0.004, exposureOffset: 0) },
            cameraMotion: yaw.map {
                CameraMotion(angularVelocity: [0, $0[i], 0], linearVelocity: [0, 0, 0], interval: 1.0 / 60)
            })
    }
    var parameters = CaptureFrameQualityFilter.Parameters(
        minFrameCountForFiltering: 4, minKeptFrames: 4, minKeepFraction: 0.5,
        sharpnessStride: 1, exposureSampleStride: 1, minSharpnessMedianRatio: 0.35)
    adjust(&parameters)
    let scene = CapturedScene(frames: frames, sparsePoints: [])
    let review = CaptureFrameQualityFilter.review(scene: scene, parameters: parameters)
    let filtered = CaptureFrameQualityFilter.filter(scene: scene, parameters: parameters) { _ in }
    #expect(review.map(\.index) == Array(0..<12))
    #expect(filtered.frames.map { Int($0.timestamp) } == review.filter(\.kept).map(\.index))
    return Dictionary(uniqueKeysWithValues: review.filter { !$0.kept }.map { ($0.index, $0.reasons) })
}

@Test
func frameQualityDropsBlurAndBadExposure() {
    #expect(dropped([:]) == [:])
    #expect(dropped([5: .flat(0.5)])[5]?.contains("blur") == true)
    #expect(dropped([3: .flat(1)]) { $0.maxClippedLumaFraction = 0.8 }[3]?.contains("exposure") == true)
    // Too few frames for a comparison: nothing is dropped.
    #expect(dropped([5: .flat(0.5)]) { $0.minFrameCountForFiltering = 13 } == [:])
}

/// Frames that carry their motion are judged by the motion blur, not the image: a plain frame shot
/// while still stays (the image gates would drop it), a sharp-looking frame shot while turning
/// fast goes. 0.5 rad/s gives 0.2 px at 4 ms and fx 100; 10 rad/s gives 4 px.
@Test
func frameQualityMotionBlurGateJudgesByMotion() {
    var yaw = [Float](repeating: 0.5, count: 12)
    yaw[7] = 10
    #expect(dropped([3: .flat(0.5)], yaw: yaw) { $0.maxMotionBlurPixels = 3 } == [7: ["motionblur"]])
}

/// Absolute blur gate (normalized sharpness floor): with the floor above the checker's score (~2.0)
/// uniform blur, which slips past the relative checks, is dropped down to the frames to keep.
@Test
func frameQualityAbsoluteGateDropsLowNormalizedSharpness() {
    #expect(dropped([:]) { $0.minNormalizedSharpness = 100 }.count == 6)
}

/// A frame with half the sharpness of its neighbors passes the global ratio (0.35) but not the one
/// to its neighborhood (0.6). It has sharp edges though, only low contrast, so by default its edge
/// width rescues it.
@Test
func frameQualityLocalGateAndRescue() {
    func dropped(local: Bool, rescue: Bool) -> [Int: [String]] {
        CaptureTests.dropped([6: .checker(0.125)]) {
            ($0.localBlurEnabled, $0.localBlurWindow, $0.localBlurRatio) = (local, 3, 0.6)
            if !rescue { ($0.maxBlurScore, $0.blurScoreSharpCeiling) = (0, 0) }
        }
    }
    #expect(dropped(local: true, rescue: false) == [6: ["localblur"]])
    #expect(dropped(local: true, rescue: true) == [:])
    #expect(dropped(local: false, rescue: false) == [:])
}

/// The edge width alone drops a frame without high frequencies, with the relative gates off.
@Test
func frameQualityAbsoluteBlurGateDropsBlurryFrame() {
    let drops = dropped([4: .flat(0.5)]) {
        ($0.minSharpnessMedianRatio, $0.localBlurEnabled, $0.maxBlurScore) = (0, false, 0.62)
    }
    #expect(drops.keys.sorted() == [4])
}

/// The edge-width blurScore clearly separates sharp images (a checkerboard, a step from one pixel to
/// the next) from flat ones and a step blurred over 16 pixels (the core of motion blur detection).
@Test
func edgeWidthBlurScoreSeparatesSharpFromBlurry() {
    func score(_ value: (Int, Int) -> Float) -> Float {
        let pixels = (0..<(48 * 48)).flatMap { [Float](repeating: value($0 % 48, $0 / 48), count: 3) }
        return CaptureFrameQualityFilter.edgeWidthBlurScore(rgb: MLXArray(pixels, [48, 48, 3]), lineStride: 1)
    }
    let checker = score { x, y in (x + y) % 2 == 0 ? 0.75 : 0.25 }
    let sharpStep = score { x, _ in x < 24 ? 0.2 : 0.8 }
    let flat = score { _, _ in 0.5 }
    let wideStep = score { x, _ in 0.2 + 0.6 * min(max(Float(x - 16) / 16, 0), 1) }
    #expect(checker < 0.4 && sharpStep < 0.4, "sharp: \(checker), \(sharpStep)")
    #expect(flat > 0.9 && wideStep > 0.62, "blurred: \(flat), \(wideStep)")
}
