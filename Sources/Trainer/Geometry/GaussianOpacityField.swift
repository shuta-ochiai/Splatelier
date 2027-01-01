// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The surface of trained Gaussians as depth maps, for `TSDFFusion`: along each pixel ray, the depth at which the opacity
// reaches 0.5 (the exact 0.5 depth from SOF, Radl et al., SIGGRAPH Asia 2025; the opacity along a ray is the field of
// GOF, Yu et al., "Gaussian Opacity Fields", TOG 2024, or a stochastic solid's). Implemented from the papers.

import Foundation
import MLX

public enum GaussianOpacityField {

    // MARK: - Surface depth

    /// How one Gaussian attenuates a ray, the factor of the order-free ray transmittance whose 0.5
    /// crossing is the surface depth (`gof_depth.slang`). Both end at the rasterizer's 1 - alpha.
    public enum TransmittanceProfile: Int, Sendable {
        /// 1 - α G(min(t, t*)): all of the attenuation before the peak (GOF).
        case opacityField = 0
        /// The stochastic-solid vacancy √(1 - α G(t)) before the peak, v(t*)² / v(t) after it, smooth
        /// in t (Geometry-Grounded Gaussian Splatting, Zhang et al., arXiv 2601.17835, eq. 12).
        case stochasticSolid = 1
    }

    public struct DepthParameters: Sendable {
        /// Bisection steps for the 0.5 crossing along each pixel ray (precision = range / 2^n). Runs
        /// as ⌈n / 3⌉ passes over the Gaussians, each splitting the interval into 8. 12 matches 15
        /// (0.003% of pixels differ by > 0.1%); with 9, 7% of pixels moved by > 0.1% and the TSDF
        /// mesh got rougher.
        public var bisectionIterations: Int
        /// Camera-space depth below which Gaussians are ignored (as the projection's near plane).
        public var nearPlane: Float
        /// Rendering resolution relative to each camera (1 = the training resolution). With 1080×810
        /// training views, 1/2 matched full resolution in the TSDF mesh (voxels ≈ 1 cm, pixels a
        /// few mm) at a third of the time; 1/3 lost 0.2 dB of mesh color.
        public var resolutionScale: Float
        /// Use at most this many views, evenly spaced (0 = all).
        public var maxViews: Int
        public var profile: TransmittanceProfile

        public init(bisectionIterations: Int = 12, nearPlane: Float = 0.01,
                    resolutionScale: Float = 0.5, maxViews: Int = 0,
                    profile: TransmittanceProfile = .opacityField) {
            precondition(bisectionIterations >= 0 && nearPlane > 0 && resolutionScale > 0 && maxViews >= 0)
            self.bisectionIterations = bisectionIterations
            self.nearPlane = nearPlane
            self.resolutionScale = resolutionScale
            self.maxViews = maxViews
            self.profile = profile
        }
    }

    /// For each camera, the camera-space depth at which the opacity field along each pixel ray
    /// reaches 0.5 (<= 0 where it never does), with the rendered color: regular depth maps, usable by `TSDFFusion`.
    public static func surfaceDepthViews(
        model: GaussianModel, cameras: [Camera], shDegree: Int,
        parameters: DepthParameters = DepthParameters(),
        onView: ((CostVolumeMVS.DepthView) -> Void)? = nil,
        log: (String) -> Void = { print($0) }
    ) throws -> [CostVolumeMVS.DepthView] {
        let t0 = Date()
        let foreground = withoutEnvironment(model)
        let renderer = try GaussianRenderer()
        let selected = evenlySpaced(cameras, maxCount: parameters.maxViews)
        var views: [CostVolumeMVS.DepthView] = []
        views.reserveCapacity(selected.count)
        var validPixels = 0
        var totalPixels = 0
        for camera in selected {
            let cam = rescaled(camera, by: parameters.resolutionScale)
            let view = renderDepth(model: foreground, camera: cam, shDegree: shDegree,
                                   renderer: renderer, parameters: parameters)
            try GPUStage.check()
            validPixels += view.depth.lazy.filter { $0 > 0 }.count
            totalPixels += view.depth.count
            views.append(view)
            onView?(view)
            MLX.Memory.clearCache()
        }
        log(String(format: "[GOF] surface depth: %d views at %dx%d, %.1f%% of pixels reach opacity 0.5 (%.2fs)",
                   views.count, views.first?.width ?? 0, views.first?.height ?? 0,
                   100 * Double(validPixels) / Double(Swift.max(1, totalPixels)),
                   Date().timeIntervalSince(t0)))
        return views
    }

    static func renderDepth(
        model: GaussianModel, camera: Camera, shDegree: Int,
        renderer: GaussianRenderer, parameters: DepthParameters
    ) -> CostVolumeMVS.DepthView {
        let (color, _, cache) = renderer.forward(model: model, camera: camera, shDegree: shDegree)
        let pixels = camera.width * camera.height
        let depth = GaussianSurfaceDepth.render(
            model: model, camera: camera, cache: cache,
            parameters: .init(profile: parameters.profile, bisectionIterations: parameters.bisectionIterations,
                              nearPlane: parameters.nearPlane)
        )?.depth.reshaped([pixels]).hostValues(Float.self) ?? [Float](repeating: -1, count: pixels)
        let rgb = (MLX.clip(color, min: 0, max: 1) * 255 + 0.5).asType(.uint8)
            .reshaped([pixels * 3]).hostValues(UInt8.self)
        let intr = camera.intrinsics.asArray(Float.self)
        return CostVolumeMVS.DepthView(
            width: camera.width, height: camera.height, depth: depth, rgb: rgb,
            viewmat: camera.viewmat.asArray(Float.self),
            intrinsics: (fx: intr[0], fy: intr[1], cx: intr[2], cy: intr[3]))
    }

    /// Median of the valid depths, estimated on at most ~1M pixels.
    public static func medianDepth(_ views: [CostVolumeMVS.DepthView]) -> Float? {
        let total = views.reduce(0) { $0 + $1.depth.count }
        let stride = Swift.max(1, total / 1_000_000)
        var samples: [Float] = []
        var k = 0
        for v in views {
            for d in v.depth {
                if k % stride == 0 && d > 0 { samples.append(d) }
                k += 1
            }
        }
        guard !samples.isEmpty else { return nil }
        samples.sort()
        return samples[samples.count / 2]
    }

    // MARK: - Helpers

    /// The model without the baked environment sphere (far background shell), which is not part of
    /// the scene's surfaces.
    static func withoutEnvironment(_ model: GaussianModel) -> GaussianModel {
        guard model.environmentCount > 0 else { return model }
        let n = model.count - model.environmentCount
        return GaussianModel(
            means: model.means[0..<n], quats: model.quats[0..<n], logScales: model.logScales[0..<n],
            logitOpacities: model.logitOpacities[0..<n], sh0: model.sh0[0..<n], shN: model.shN[0..<n])
    }

    /// `maxCount` items spaced evenly through `items` (all of them if 0 or more than available).
    static func evenlySpaced<T>(_ items: [T], maxCount: Int) -> [T] {
        guard maxCount > 0, items.count > maxCount else { return items }
        return (0..<maxCount).map { items[$0 * items.count / maxCount] }
    }

    /// `camera` rendered at `scale` × its resolution (intrinsics scaled per axis to the rounded size).
    public static func rescaled(_ camera: Camera, by scale: Float) -> Camera {
        guard scale != 1 else { return camera }
        let w = Swift.max(1, Int((Float(camera.width) * scale).rounded()))
        let h = Swift.max(1, Int((Float(camera.height) * scale).rounded()))
        let sx = Float(w) / Float(camera.width), sy = Float(h) / Float(camera.height)
        let intr = camera.intrinsics.asArray(Float.self)
        return Camera(
            viewmat: camera.viewmat,
            intrinsics: MLXArray([intr[0] * sx, intr[1] * sy, intr[2] * sx, intr[3] * sy], [4]),
            width: w, height: h, tileSize: camera.tileSize, background: camera.background)
    }
}
