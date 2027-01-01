// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The preview card before the first picture of the model: the capture's own cameras and points in a slowly turning 3D
// view, changing as the preparation works on them (PreparationScene, PreparationRenderer). It only shows: the
// preparation runs the same without it. It draws nothing while the app is not in front (iOS does not allow it) or the
// view is hidden, and lets go of everything it holds when the training starts.

import Capture
import MetalKit
import SwiftUI

struct PreparationView: View {
    /// nil once the training has started: the last picture stays.
    let scene: PreparationScene?
    /// The card has its "Keep the app open" chip at the bottom, which needs room.
    let showsKeepOpen: Bool
    /// Set when the renderer can't be made.
    @Binding var failed: Bool

    @State private var correction: PreparationScene.Correction?
    @State private var waitsForModels = false
    @State private var isOnScreen = false
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    /// Heights of the texts at the top (two lines) and of the chip at the bottom, with their distance to the edge.
    @ScaledMetric(relativeTo: .caption) private var topRoom: CGFloat = 58
    @ScaledMetric(relativeTo: .caption) private var bottomText: CGFloat = 44

    var body: some View {
        PreparationMetalView(
            scene: scene, isPlaying: isOnScreen && scenePhase == .active, calm: reduceMotion,
            top: showsKeepOpen ? topRoom : 0, bottom: showsKeepOpen ? bottomText : 0,
            correction: $correction, waitsForModels: $waitsForModels, failed: $failed)
            .accessibilityHidden(true)
            .overlay(alignment: .top) {
                if let correction, scene != nil {
                    correctionText(correction)
                } else if waitsForModels, scene != nil {
                    topText { Text("Getting ready to match photos") } detail: {}
                }
            }
            .animation(.easeInOut(duration: 0.25), value: correction)
            .animation(.easeInOut(duration: 0.25), value: waitsForModels)
            .onAppear { isOnScreen = true }
            .onDisappear { isOnScreen = false }
    }

    /// How far the cameras were moved, and that the picture is not to scale while it is not.
    private func correctionText(_ correction: PreparationScene.Correction) -> some View {
        let distance = correction.distance.formatted(.measurement(width: .abbreviated, usage: .asProvided))
        return topText { Text("Moved by up to \(distance)") } detail: { if correction.enlarged { Text("motion enlarged") } }
    }

    private func topText(@ViewBuilder _ title: () -> some View, @ViewBuilder detail: () -> some View) -> some View {
        VStack(spacing: 2) {
            title().font(.caption.weight(.semibold).monospacedDigit())
            detail().font(.caption2).foregroundStyle(.secondary)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        .padding(.top, 10)
        .accessibilityElement(children: .combine)
        .transition(.opacity)
    }
}

private struct PreparationMetalView: UIViewRepresentable {
    let scene: PreparationScene?
    let isPlaying: Bool
    let calm: Bool
    let top: CGFloat, bottom: CGFloat
    @Binding var correction: PreparationScene.Correction?
    @Binding var waitsForModels: Bool
    @Binding var failed: Bool

    func makeCoordinator() -> PreparationDrawing { PreparationDrawing() }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView()
        view.isPaused = true
        view.device = MTLCreateSystemDefaultDevice()
        view.colorPixelFormat = PreparationRenderer.colorFormat
        view.clearColor = PreparationRenderer.clearColor
        // Two pixels a point are enough for round dots, also on a 3x screen.
        view.contentScaleFactor = min(2, view.traitCollection.displayScale)
        view.isUserInteractionEnabled = false
        view.alpha = 0   // until there is a picture
        view.delegate = context.coordinator
        return view
    }

    func updateUIView(_ view: MTKView, context: Context) {
        let drawing = context.coordinator
        let (correction, waitsForModels, failed) = ($correction, $waitsForModels, $failed)
        drawing.onCorrection = { correction.wrappedValue = $0 }
        drawing.onWait = { waitsForModels.wrappedValue = $0 }
        drawing.onFailure = { failed.wrappedValue = true }
        (drawing.calm, drawing.top, drawing.bottom, drawing.isPlaying) = (calm, Float(top), Float(bottom), isPlaying)
        drawing.show(scene, in: view)
    }

    static func dismantleUIView(_ view: MTKView, coordinator: PreparationDrawing) {
        coordinator.show(nil, in: view)
        view.delegate = nil
    }
}

/// Draws the scene into the view; everything on the main thread but the renderer's making.
@MainActor
private final class PreparationDrawing: NSObject, MTKViewDelegate {
    var calm = false, isPlaying = false
    /// Room for the texts (points).
    var top: Float = 0, bottom: Float = 0
    var onCorrection: ((PreparationScene.Correction?) -> Void)?, onWait: ((Bool) -> Void)?, onFailure: (() -> Void)?

    private var scene: PreparationScene?
    private var renderer: PreparationRenderer?
    private var queue: MTLCommandQueue?
    private var color: MTLTexture?, depth: MTLTexture?
    private var told: PreparationScene.Correction?, toldWait = false
    private var lastTime: CFTimeInterval = 0
    /// `top` and `bottom` as drawn, which follow softly.
    private var drawnRoom: SIMD2<Float>?
    /// The renderer keeps three copies of its buffers: two on their way and the one being written.
    private var framesOnTheirWay = 0

    func show(_ next: PreparationScene?, in view: MTKView) {
        if next !== scene {
            scene = next
            (renderer, queue, color, depth) = (nil, nil, nil, nil)
            if let next { makeRenderer(for: next, in: view) }
        }
        let paused = !isPlaying || renderer == nil
        if view.isPaused != paused {
            lastTime = 0
            view.isPaused = paused
        }
    }

    /// Compiles the shader, so not on the main thread.
    private func makeRenderer(for next: PreparationScene, in view: MTKView) {
        guard let device = view.device else { return fail() }
        DispatchQueue.global(qos: .userInitiated).async { [weak self, weak view] in
            let made = try? PreparationRenderer(scene: next, device: device)
            let queue = device.makeCommandQueue()
            DispatchQueue.main.async {
                guard let self, let view, self.scene === next else { return }
                guard let made, let queue else { return self.fail() }
                (self.renderer, self.queue) = (made, queue)
                self.show(next, in: view)
            }
        }
    }

    /// Later, as SwiftUI's state may not change while the view is updated.
    private func fail() {
        DispatchQueue.main.async { [weak self] in self?.onFailure?() }
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        // The view is paused a moment after the app has left the front; no GPU work in between.
        guard isPlaying, UIApplication.shared.applicationState == .active, let scene, let renderer, let queue,
              framesOnTheirWay < 2 else { return }
        let hot = ProcessInfo.processInfo.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue
        let rate = hot ? 15 : 30
        if view.preferredFramesPerSecond != rate { view.preferredFramesPerSecond = rate }

        let now = CACurrentMediaTime(), dt = lastTime > 0 ? min(0.1, now - lastTime) : 0
        lastTime = now
        scene.calm = calm
        scene.advance(by: dt)
        if scene.correction != told {
            told = scene.correction
            onCorrection?(told)
        }
        if scene.waitsForModels != toldWait {
            toldWait.toggle()
            onWait?(toldWait)
        }
        let room = SIMD2<Float>(top, bottom), before = drawnRoom ?? room
        let drawn = calm ? room : before + (room - before) * Float(min(1, dt * 3))
        drawnRoom = drawn

        guard let drawable = view.currentDrawable, let commands = queue.makeCommandBuffer(),
              let pass = pass(into: drawable.texture, device: queue.device),
              let encoder = commands.makeRenderCommandEncoder(descriptor: pass) else { return }
        let size = SIMD2<Float>(Float(drawable.texture.width), Float(drawable.texture.height))
        renderer.draw(in: encoder, viewport: size, scale: Float(view.contentScaleFactor), top: drawn.x, bottom: drawn.y)
        encoder.endEncoding()
        framesOnTheirWay += 1
        commands.addCompletedHandler { [weak self] _ in
            DispatchQueue.main.async { self?.framesOnTheirWay -= 1 }
        }
        commands.present(drawable)
        commands.commit()
        if view.alpha == 0 { UIView.animate(withDuration: 0.4) { view.alpha = 1 } }
    }

    /// The samples and the depth live in the GPU's tile memory only.
    private func pass(into target: MTLTexture, device: MTLDevice) -> MTLRenderPassDescriptor? {
        if color?.width != target.width || color?.height != target.height {
            func texture(_ format: MTLPixelFormat) -> MTLTexture? {
                let d = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: format, width: target.width, height: target.height, mipmapped: false)
                (d.textureType, d.sampleCount) = (.type2DMultisample, PreparationRenderer.samples)
                (d.usage, d.storageMode) = (.renderTarget, .memoryless)
                return device.makeTexture(descriptor: d)
            }
            (color, depth) = (texture(PreparationRenderer.colorFormat), texture(PreparationRenderer.depthFormat))
        }
        guard let color, let depth else { return nil }
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = color
        pass.colorAttachments[0].resolveTexture = target
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .multisampleResolve
        pass.colorAttachments[0].clearColor = PreparationRenderer.clearColor
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .dontCare
        return pass
    }
}
