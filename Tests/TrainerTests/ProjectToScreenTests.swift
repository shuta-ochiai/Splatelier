// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import MLX
import MLXRandom
import Testing
@testable import Trainer

/// Random splats around the origin seen by a camera about 4 in front of them, all above the
/// opacity cutoff.
private struct ProjectScene {
    let means, quats, scales, opacities: MLXArray
    let view: (mlx: MLXArray, host: [Float])
    var n: Int { means.shape[0] }

    /// In about 1 of 40 random scenes a radius sits so close to a whole pixel that the kernel and
    /// the reference round it apart, so the seeds are fixed.
    init(seed: UInt64, n: Int) {
        (means, quats, scales, view) = seeded(seed) {
            (MLXRandom.normal([n, 3]) * 0.5, MLXRandom.normal([n, 4]) * 0.8 + 0.3,
             MLX.exp(MLXRandom.normal([n, 3]) * 0.2), makeViewMatrix())
        }
        opacities = MLXArray([Float](repeating: 0.5, count: n))
    }

    func reference(means: MLXArray? = nil, quats: MLXArray? = nil, scales: MLXArray? = nil)
        -> (means2d: MLXArray, conics: MLXArray, depths: MLXArray, radii: MLXArray) {
        referenceProjectToScreen(
            means3dWorld: means ?? self.means, quats: quats ?? self.quats, scales: scales ?? self.scales,
            viewmat: view.host, fx: 500, fy: 500, cx: 256, cy: 256,
            imageWidth: 512, imageHeight: 512, opacities: opacities)
    }
}

private var intrinsics: MLXArray { MLXArray([Float(500), 500, 256, 256]) }
private var imageDims: MLXArray { MLXArray([Float(512), 512]) }

/// means2d, conics, depths and radii.
private func projectToScreen(
    means: MLXArray, quats: MLXArray, scales: MLXArray, viewmat: MLXArray, opacities: MLXArray
) throws -> [MLXArray] {
    let n = means.shape[0]
    return try runSlang(
        "project_to_screen_fwd",
        [means, quats, scales, viewmat, intrinsics, imageDims, opacities, MLXArray([Int32(n)])],
        items: n, group: 64, widths: [2, 3, 1, 2], dtypes: [.float32, .float32, .float32, .int32])
}

@Test
func projectToScreenForwardMatchesChainedReference() throws {
    let scene = ProjectScene(seed: 0, n: 6)
    let out = try projectToScreen(means: scene.means, quats: scene.quats, scales: scene.scales,
                                  viewmat: scene.view.mlx, opacities: scene.opacities)
    let expected = scene.reference()
    #expect(maxAbsDiff(out[0], expected.means2d) < 1e-3)
    #expect(maxRelDiff(out[1], expected.conics) < 1e-4)
    #expect(maxAbsDiff(out[2], expected.depths) < 1e-5)
    #expect(maxAbsDiff(out[3], expected.radii) == 0)
}

@Test
func projectToScreenCullsDegenerateNearCameraGaussian() throws {
    // Two on the optical axis: #0 at cam z ≈ 0.02 (near the near plane), #1 at z ≈ 5.02. #0's
    // radius balloons to ~80k px through the EWA Jacobian (j00=fx/z), so it must be culled (radii
    // 0) to avoid full-screen cost. #1 must survive.
    let out = try projectToScreen(
        means: MLXArray([Float(0), 0, 0, 0, 0, 5], [2, 3]),
        quats: MLXArray([Float(1), 0, 0, 0, 1, 0, 0, 0], [2, 4]),
        scales: MLXArray.ones([2, 3]),
        viewmat: MLXArray([Float(1), 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0.02, 0, 0, 0, 1]),
        opacities: MLXArray([Float(0.5), 0.5]))
    let depths = out[2].asArray(Float.self), radii = out[3].asArray(Int32.self)

    #expect(depths[0] > 0, "the near splat is in front of the camera, so only its radius can cull it")
    #expect(radii[0] == 0 && radii[1] == 0)
    #expect((1...(4 * 512)).contains(radii[2]) && (1...(4 * 512)).contains(radii[3]))
}

@Test
func projectToScreenBackwardMatchesFiniteDifferences() throws {
    let scene = ProjectScene(seed: 1, n: 3), n = scene.n
    // The means are in pixels, the conics around 1e-4 (1 / pixels²).
    let (cotMeans2d, cotConics) = seeded(31) {
        (MLXRandom.normal([n, 2]) * 0.01, MLXRandom.normal([n, 3]) * 1000)
    }
    let gradients = try runSlang(
        "project_to_screen_bwd",
        [scene.means, scene.quats, scene.scales, scene.view.mlx, intrinsics, imageDims,
         MLXArray([Int32(n)]), cotMeans2d, cotConics],
        items: n, group: 64, widths: [3, 4, 3])

    func loss(means: MLXArray? = nil, quats: MLXArray? = nil, scales: MLXArray? = nil) -> Float {
        let out = scene.reference(means: means, quats: quats, scales: scales)
        return dot(cotMeans2d, out.means2d) + dot(cotConics, out.conics)
    }
    expectGradient("means", gradients[0], at: scene.means) { loss(means: $0) }
    expectGradient("quats", gradients[1], at: scene.quats) { loss(quats: $0) }
    expectGradient("scales", gradients[2], at: scene.scales) { loss(scales: $0) }
}
