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
    public let scene: ProcessingScene, splats: SplatScene
    public private(set) var mesh: MeshScene?
    private let renderer: PreparationRenderer, meshShaders: MeshScene.Shaders
    private var preparation: PreparationScene { scene.preparation }
    private var before: Float = 0
    /// How far the splats still show while the surface is measured.
    private static let ghost: Float = 0.22

    /// Compiles the shaders: not on the main thread.
    public init(scene: ProcessingScene) throws {
        self.scene = scene
        renderer = try PreparationRenderer(scene: scene.preparation, device: scene.device)
        splats = try SplatScene(device: scene.device)
        meshShaders = try MeshScene.Shaders(device: scene.device)
        scene.canDraw = true
    }

    public var stage: ProcessingScene.Stage { mesh != nil ? .mesh : splats.count > 0 ? .training : .preparation }
    /// Bytes held for the splats and the mesh.
    public var bytes: Int { splats.bytes + (mesh?.bytes ?? 0) }

    /// GPU time spent in `image` (s).
    public var gpuSeconds: Double { renderer.gpuSeconds }

    /// The next copy of the training's splats, shown from now on; `seconds`: the time until the one after it is expected.
    public func show(_ snapshot: InstantGSSplatSnapshot, within seconds: Float) {
        if splats.count == 0 { preparation.fadeSeed() }
        splats.show(snapshot, at: preparation.time, within: seconds, subject: preparation.subject, range: preparation.range)
    }

    public func receive(_ event: MeshingEvent) { receive(MeshScene.Update(event, device: scene.device)) }

    private func receive(_ update: MeshScene.Update) {
        let mesh = self.mesh ?? MeshScene(device: scene.device, shaders: meshShaders, subject: preparation.subject, range: preparation.range,
                                          ground: preparation.ground, time: preparation.time)
        self.mesh = mesh
        if case .measured(let viewmat, let points) = update { preparation.flash(viewmat: viewmat, points: points) }
        mesh.receive(update)
        scene.finish(at: mesh.finishing ? Date() : nil)
    }

    /// `advance(to:)`, `seconds` after the last time.
    public func advance(by seconds: Double) { advance(to: Double(preparation.time) + seconds) }

    /// Takes what has come and brings everything to `time` (seconds, growing), on the thread that draws.
    public func advance(to time: Double) {
        let new = scene.take()
        if let s = new.splats { show(s.snapshot, within: s.seconds) }
        for update in new.meshing { receive(update) }
        preparation.advance(to: time)
        guard let mesh else { return }
        mesh.advance(to: Float(time))
        let dt = max(0, min(0.2, Float(time) - before))
        splats.opacity += ((mesh.hasSurface ? 0 : Self.ghost) - splats.opacity) * min(1, dt * 1.6)
        if mesh.hasSurface, splats.opacity < 0.01, splats.count > 0 { splats.clear() }   // the mesh making needs the memory
        before = Float(time)
    }

    /// What the picture is drawn for. `viewport` in pixels, `scale` pixels a point, `top` and `bottom` points at the edges
    /// to leave to texts, `viewProjection` another view than the orbit's.
    public struct Target {
        public var viewport: SIMD2<Float>, scale: Float, top: Float, bottom: Float, viewProjection: simd_float4x4?
        public init(viewport: SIMD2<Float>, scale: Float, top: Float = 0, bottom: Float = 0, viewProjection: simd_float4x4? = nil) {
            (self.viewport, self.scale, self.top, self.bottom, self.viewProjection) = (viewport, scale, top, bottom, viewProjection)
        }
    }

    /// The view, and the distance that the fades for what stands before the subject go by (the same share of the eye's in a
    /// picture of any shape); in another view than the orbit's nothing fades for being close.
    private func view(_ t: Target) -> (viewProjection: simd_float4x4, distance: Float) {
        if let other = t.viewProjection { return (other, 0.05) }
        return (preparation.viewProjection(viewport: t.viewport, top: t.top * t.scale, bottom: t.bottom * t.scale),
                preparation.eyeDistance(aspect: t.viewport.x / t.viewport.y) / 1.225)
    }

    /// The splats' own pass, before the display's (`draw`).
    public func render(_ commands: MTLCommandBuffer, for target: Target) {
        let (view, distance) = view(target)
        splats.render(commands, time: preparation.time, viewProjection: view, viewport: target.viewport, subject: preparation.subject,
                      range: preparation.range, ground: preparation.ground, distance: distance)
    }

    public func draw(in encoder: MTLRenderCommandEncoder, for target: Target) {
        let (view, distance) = view(target)
        splats.draw(in: encoder)
        mesh?.draw(in: encoder, viewProjection: view, viewport: target.viewport, eye: preparation.viewDirection, distance: distance, scale: target.scale)
        renderer.draw(in: encoder, viewport: target.viewport, scale: target.scale, viewProjection: view)
    }

    /// The picture as BGRA bytes, `viewport.x * 4` a row; waits for the GPU.
    public func image(for target: Target) -> [UInt8]? {
        renderer.image(width: Int(target.viewport.x), height: Int(target.viewport.y), before: { render($0, for: target) }) { draw(in: $0, for: target) }
    }
}

#endif
