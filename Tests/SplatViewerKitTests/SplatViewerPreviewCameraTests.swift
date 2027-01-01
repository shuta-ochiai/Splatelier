// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The viewer's initial camera reproduces the training view saved next to the PLY.

import Foundation
import Testing
import simd
@testable import SplatViewerKit

/// The orbit camera starts at the source view's eye and looks along its optical axis, even when the scene's center is
/// far off that axis or behind it, and turns at the distance it is given.
@Test
func previewCameraStartsOnTheSourceView() throws {
    try withTemporaryDirectory { dir in
        let ply = dir.appendingPathComponent("scene.ply")
        try PreviewPhoto.writeMetadata(beside: ply)
        let offAxis = SIMD3<Float>(0.25, -0.4, -2.55), behind = PreviewPhoto.eye - PreviewPhoto.forward * 4
        let ahead = simd_dot(offAxis - PreviewPhoto.eye, PreviewPhoto.forward)
        for (center, pivot, distance) in [(offAxis, nil, ahead), (behind, nil, 50), (behind, 0.8, 0.8)] as [(SIMD3<Float>, Float?, Float)] {
            let preview = try #require(SplatViewerPreviewCamera.load(
                siblingOf: ply, center: center, defaultDistance: 50, pivotDistance: pivot))
            let camera = SplatViewerCamera(
                azimuth: preview.azimuth, elevation: preview.elevation, distance: preview.distance,
                center: preview.center, fovyRadians: preview.fovyRadians, aspect: 4.0 / 3.0)
            #expect(abs(preview.distance - distance) < 1e-5)
            #expect(simd_distance(camera.eye, PreviewPhoto.eye) < 1e-4)
            #expect(simd_distance(camera.forward, PreviewPhoto.forward) < 1e-4)
        }
    }
}
