// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// One picture from the preparation through the training to the mesh: the preparation's scene and its orbit go on, and the
// training's splats (SplatScene) and the mesh as it is made (MeshScene) appear in the same place.

#if canImport(Metal)

import Foundation
import Metal
import simd
import Trainer

public final class ProcessingRenderer {
    public let preparation: PreparationScene, splats: SplatScene
    public private(set) var mesh: MeshScene?
    private let renderer: PreparationRenderer
    private let device: MTLDevice
    private var before: Float = 0
    /// How far the splats still show while the surface is measured.
    private static let ghost: Float = 0.22

    /// Compiles the shaders: not on the main thread.
    public init(preparation: PreparationScene, device: MTLDevice) throws {
        (self.preparation, self.device) = (preparation, device)
        renderer = try PreparationRenderer(scene: preparation, device: device)
        splats = try SplatScene(device: device)
    }

    /// GPU time spent in `image` (s).
    public var gpuSeconds: Double { renderer.gpuSeconds }

    /// The next copy of the training's splats, shown from now on; `seconds`: the time until the one after it is expected.
    public func show(_ snapshot: InstantGSSplatSnapshot, within seconds: Float) {
        if splats.count == 0 { preparation.fadeSeed() }
        splats.show(snapshot, at: preparation.time, within: seconds, subject: preparation.subject)
    }

    public func receive(_ event: MeshingEvent) throws {
        if mesh == nil { mesh = try MeshScene(device: device, subject: preparation.subject, ground: preparation.ground) }
        if case .measured(let viewmat, let points) = event { preparation.flash(viewmat: viewmat, points: points) }
        mesh?.receive(event)
    }

    /// Brings everything to `time` (seconds, growing), on the thread that draws.
    public func advance(to time: Double) {
        preparation.advance(to: time)
        guard let mesh else { return }
        mesh.advance(to: Float(time))
        let dt = max(0, min(0.2, Float(time) - before))
        splats.opacity += ((mesh.hasSurface ? 0 : Self.ghost) - splats.opacity) * min(1, dt * 1.6)
        if mesh.hasSurface, splats.opacity < 0.01, splats.count > 0 { splats.clear() }   // the mesh making needs the memory
        before = Float(time)
    }

    /// The view of the orbit, or another one; there nothing fades for being close.
    private func view(_ viewport: SIMD2<Float>, _ other: simd_float4x4?) -> (viewProjection: simd_float4x4, distance: Float) {
        if let other { return (other, 0.05) }
        return (preparation.viewProjection(viewport: viewport, top: 0, bottom: 0), preparation.orbitDistance)
    }

    /// The splats' own pass, before the display's (`draw`).
    public func render(_ commands: MTLCommandBuffer, viewport: SIMD2<Float>, viewProjection: simd_float4x4? = nil) {
        let (view, distance) = view(viewport, viewProjection)
        splats.render(commands, time: preparation.time, viewProjection: view, viewport: viewport, subject: preparation.subject, ground: preparation.ground, distance: distance)
    }

    public func draw(in encoder: MTLRenderCommandEncoder, viewport: SIMD2<Float>, scale: Float, viewProjection: simd_float4x4? = nil) {
        let (view, distance) = view(viewport, viewProjection)
        splats.draw(in: encoder)
        mesh?.draw(in: encoder, viewProjection: view, viewport: viewport, eye: preparation.viewDirection, distance: distance, scale: scale)
        renderer.draw(in: encoder, viewport: viewport, scale: scale, viewProjection: view)
    }

    /// The picture as BGRA bytes, `width * 4` a row (for videos and tests); waits for the GPU.
    public func image(width: Int, height: Int, scale: Float, viewProjection: simd_float4x4? = nil) -> [UInt8]? {
        let viewport = SIMD2<Float>(Float(width), Float(height))
        return renderer.image(width: width, height: height, before: { render($0, viewport: viewport, viewProjection: viewProjection) }) {
            draw(in: $0, viewport: viewport, scale: scale, viewProjection: viewProjection)
        }
    }
}

#endif
