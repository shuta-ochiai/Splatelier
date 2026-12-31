// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// CaptureTraining.filterPoseOutliers: guards against a single frame's anchor.transform turning into
// garbage on the order of 1e7 and blowing up the scene scale.

import simd
import Testing
@testable import Capture

@Test
func poseFilterDropsFramesFarFromTheOthers() {
    /// The positions of the frames that stay.
    func filtered(_ centers: [SIMD3<Float>]) -> [SIMD3<Float>] {
        let scene = CapturedScene(frames: centers.map { poseOnlyFrame(viewmat: viewmat(center: $0)) }, sparsePoints: [])
        return CaptureTraining.cameraCenters(CaptureTraining.filterPoseOutliers(scene: scene) { _ in }.frames)
    }
    let room = [SIMD3<Float>(0, 0, 0), SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(2, 0.5, 1), SIMD3(0.5, -0.5, 1.5)]
    #expect(filtered(room) == room)
    #expect(filtered([SIMD3(2.4e7, 0, 0)] + room) == room)
    #expect(filtered(room + [SIMD3(0, 0, 1e6), SIMD3(-1e7, 0, 0)]) == room)
    // Up to 50 m from the median is a large place, however close together the others are.
    #expect(filtered(room + [SIMD3(45, 0, 0)]) == room + [SIMD3(45, 0, 0)])
    #expect(filtered(room + [SIMD3(55, 0, 0)]) == room)
    // Below 3 frames there is no median to compare with.
    let two = [SIMD3<Float>(0, 0, 0), SIMD3(1e7, 0, 0)]
    #expect(filtered(two) == two)
    #expect(filtered([]) == [])
}
