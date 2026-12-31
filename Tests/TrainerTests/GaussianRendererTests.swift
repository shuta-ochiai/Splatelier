// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import MLX
import MLXRandom
import Testing
@testable import Trainer

/// The composite of per-Gaussian features and the alpha of a small scene, and their backward for random cotangents.
private struct FeatureScene {
    let model: GaussianModel
    let camera: Camera
    let renderer: GaussianRenderer
    let features: MLXArray
    private let cotColor, cotAlpha: MLXArray
    let dMeans, dQuats, dLogScales, dLogitOpacities, vFeatures: MLXArray

    /// The camera looks along +z from the origin. The whole image is one tile: with several, the
    /// moves of the finite differences change tile membership and cause discontinuities absent from
    /// the analytic gradient.
    init(means: [Float], features: [Float], scale: [Float], size: Int) throws {
        let n = means.count / 3
        model = GaussianModel(
            means: MLXArray(means, [n, 3]),
            quats: MLXArray((0..<n).flatMap { [Float(1), 0.1, 0.2, 0.3 * Float($0)] }, [n, 4]),
            logScales: MLX.log(MLXArray.ones([n, 3]) * MLXArray(scale)),
            logitOpacities: MLXArray.ones([n]) * logit(0.7),
            sh0: MLXArray.zeros([n, 3]),
            shN: MLXArray.zeros([n, GaussianModel.shRestBands, 3]))
        camera = Camera(
            viewmat: MLXArray([Float(1), 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
            intrinsics: MLXArray([Float(80), 80, Float(size / 2), Float(size / 2)]),
            width: size, height: size, tileSize: size, background: MLXArray.zeros([3]))
        renderer = try GaussianRenderer()
        let values = MLXArray(features, [n, 3])
        self.features = values
        let forward = try #require(renderer.geometryForward(model: model, camera: camera, features: { _ in values }))
        (cotColor, cotAlpha) = seeded(7) {
            (MLXRandom.normal([size * size * 3]) * 0.01, MLXRandom.normal([size * size]) * 0.01)
        }
        (dMeans, dQuats, dLogScales, dLogitOpacities, vFeatures) = renderer.backwardFeatures(
            model: model, camera: camera, cache: forward.cache, features: values, rendered: forward.rendered,
            vRendered: cotColor, vRenderAlpha: cotAlpha)
    }

    /// Wide splats, so the 4/255 alpha cull does not kick in inside the image (it makes the finite
    /// differences pick up discontinuities absent from the analytic gradient), longer along one axis
    /// than another, so the rotations have a gradient.
    static func fourSplats() throws -> FeatureScene {
        try FeatureScene(
            means: [0, 0, 4, 0.3, 0.1, 4.2, -0.2, 0.2, 4.5, 0.1, -0.3, 3.8],
            features: [0.8, 0.2, 0.2, 0.2, 0.8, 0.2, 0.2, 0.2, 0.8, 0.6, 0.6, 0.6], scale: [1, 0.6, 0.8], size: 32)
    }

    /// Σ cotangent · render of a moved model or other features.
    private func loss(_ model: GaussianModel, _ features: MLXArray) -> Float {
        guard let out = renderer.geometryForward(model: model, camera: camera, features: { _ in features }) else { return 0 }
        return dot(cotColor, out.rendered) + dot(cotAlpha, out.cache.renderAlpha)
    }

    /// Compares one parameter's gradient with the central differences of Σ cotangent · render.
    func expectGradientMatches(
        _ parameter: ReferenceWritableKeyPath<GaussianModel, MLXArray>, _ gradient: MLXArray,
        eps: Float = 1e-3, tol: Float = 1e-2, sourceLocation: SourceLocation = #_sourceLocation
    ) {
        expectGradient("\(parameter)", gradient, at: model[keyPath: parameter],
                       eps: eps, tol: tol, sourceLocation: sourceLocation) {
            let moved = model.shallowCopy()
            moved[keyPath: parameter] = $0
            return loss(moved, features)
        }
    }

    /// The same for the features. The composite is linear in them, and the rasterizer reads them in fp16: a wide
    /// step keeps the rounding out of the central difference.
    func expectFeatureGradientMatches() {
        expectGradient("features", vFeatures, at: features, eps: 0.1, tol: 1e-2) { loss(model, $0) }
    }
}

@Test
func gaussianRendererForwardProducesPlausibleImage() throws {
    let scene = try FeatureScene.fourSplats()
    let (color, alpha, cache) = scene.renderer.forward(model: scene.model, camera: scene.camera)
    #expect(color.shape == [32, 32, 3])
    #expect(alpha.shape == [32, 32])
    #expect(alpha.max().item(Float.self) > 0.01, "render produced no visible contribution")
    #expect(cache.depths.min().item(Float.self) > 0)
}

@Test
func featureBackwardMatchesFiniteDifferences() throws {
    let scene = try FeatureScene.fourSplats()
    scene.expectFeatureGradientMatches()
    scene.expectGradientMatches(\.logitOpacities, scene.dLogitOpacities)
    scene.expectGradientMatches(\.quats, scene.dQuats, eps: 1e-2)
    scene.expectGradientMatches(\.logScales, scene.dLogScales)
    scene.expectGradientMatches(\.means, scene.dMeans)

    let single = try FeatureScene(means: [0.2, 0.1, 4], features: [0.8, 0.3, 0.6], scale: [0.15, 0.15, 0.15], size: 16)
    single.expectGradientMatches(\.means, single.dMeans)
}
