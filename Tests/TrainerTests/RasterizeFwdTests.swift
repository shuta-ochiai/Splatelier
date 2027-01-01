// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import MLX
import Testing
@testable import Trainer

@Test
func rasterizeFwdMatchesReference() throws {
    // 2x2 tiles with 3 splats overlapping at different depths, so front-to-back compositing matters.
    let scene = RasterScene(
        width: 32, height: 32,
        means2d: [8, 8, 24, 24, 16, 16],
        conics: [0.01, 0, 0.01, 0.01, 0, 0.01, 0.005, 0, 0.005],
        colors: [1, 0, 0, 0, 1, 0, 0, 0, 1], opacities: [0.8, 0.8, 0.5],
        radii: [15, 15, 15, 15, 20, 20], depths: [2, 3, 1])
    let got = try scene.forward()
    let expected = scene.reference()

    #expect(maxAbsDiff(got.color, MLXArray(expected.renderColor)) < 1e-5)
    #expect(maxAbsDiff(got.alpha, MLXArray(expected.renderAlpha)) < 1e-5)
    #expect(got.lastIds.asArray(Int32.self) == expected.lastIds)
    #expect(expected.renderColor.contains { $0 > 0.01 }, "the test scene is only background")
}

/// The only splat is behind the camera and dropped by the binning: background color, alpha 0.
@Test
func rasterizeFwdHandlesNoIntersectionsTile() throws {
    let scene = RasterScene(
        means2d: [8, 8], conics: [0.01, 0, 0.01], colors: [1, 0, 0], opacities: [0.8],
        radii: [5, 5], depths: [-1], background: [0.5, 0.5, 0.5])
    #expect(scene.bin.nIsects == 0)
    let got = try scene.forward()
    #expect(got.color.asArray(Float.self).allSatisfy { abs($0 - 0.5) < 1e-6 })
    #expect(got.alpha.asArray(Float.self).allSatisfy { $0 == 0 })
}
