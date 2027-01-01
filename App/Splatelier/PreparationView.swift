// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The preview card: the capture's own cameras and points in a slowly turning 3D view, changing as the preparation works
// on them, then in the same view the splats as they train and the mesh as it is made (ProcessingScene,
// ProcessingRenderer). It only shows: the work runs the same without it. It draws nothing while the app is not in front
// (iOS does not allow it) or the view is hidden, and lets go of everything it holds when its scene is taken away.

import Capture
import MetalKit
import SwiftUI

struct PreparationView: View {
    /// nil once there is nothing more to show: the last picture stays.
    let scene: ProcessingScene?
    /// The work waits for the device to cool down, and the picture with it.
    let isResting: Bool
    /// The card has its "Keep the app open" chip at the bottom, which needs room.
    let showsKeepOpen: Bool
    /// Set when the renderer can't be made.
    @Binding var failed: Bool
    /// Gets the last picture when the scene is taken away.
    let onLast: ((UIImage) -> Void)?

    @State private var waitsForModels = false
    @State private var isOnScreen = false
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    /// Heights of the text at the top and of the chip at the bottom, with their distance to the edge.
    @ScaledMetric(relativeTo: .caption) private var topRoom: CGFloat = 44
    @ScaledMetric(relativeTo: .caption) private var bottomText: CGFloat = 44

    var body: some View {
        PreparationMetalView(
            scene: scene, isPlaying: isOnScreen && scenePhase == .active && !isResting, calm: reduceMotion,
            top: showsKeepOpen ? topRoom : 0, bottom: showsKeepOpen ? bottomText : 0,
            waitsForModels: $waitsForModels, failed: $failed, onLast: onLast)
            .accessibilityHidden(true)
            .overlay(alignment: .top) {
                if waitsForModels, scene != nil { waitingText }
            }
            .animation(.easeInOut(duration: 0.25), value: waitsForModels)
            .onAppear { isOnScreen = true }
            .onDisappear { isOnScreen = false }
    }

    private var waitingText: some View {
        Text("Getting ready to match photos")
            .font(.caption.weight(.semibold))
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            .padding(.top, 10)
            .transition(.opacity)
    }
}

private struct PreparationMetalView: UIViewRepresentable {
    let scene: ProcessingScene?
    let isPlaying: Bool
    let calm: Bool
    let top: CGFloat, bottom: CGFloat
    @Binding var waitsForModels: Bool
    @Binding var failed: Bool
    let onLast: ((UIImage) -> Void)?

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
        let (waitsForModels, failed) = ($waitsForModels, $failed)
        drawing.onWait = { waitsForModels.wrappedValue = $0 }
        drawing.onFailure = { failed.wrappedValue = true }
        (drawing.calm, drawing.top, drawing.bottom, drawing.isPlaying) = (calm, Float(top), Float(bottom), isPlaying)
        if scene == nil, let onLast, let last = drawing.lastPicture(in: view) { DispatchQueue.main.async { onLast(last) } }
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
    var onWait: ((Bool) -> Void)?, onFailure: (() -> Void)?

    private var scene: ProcessingScene?
    private var renderer: ProcessingRenderer?
    private var queue: MTLCommandQueue?
    private var color: MTLTexture?, depth: MTLTexture?
    private var toldWait = false
    private var lastTime: CFTimeInterval = 0
    /// `top` and `bottom` as drawn, which follow softly.
    private var drawnRoom: SIMD2<Float>?
    /// The renderer keeps three copies of its buffers: two on their way and the one being written.
    private var framesOnTheirWay = 0

    func show(_ next: ProcessingScene?, in view: MTKView) {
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

    /// Compiles the shaders, so not on the main thread.
    private func makeRenderer(for next: ProcessingScene, in view: MTKView) {
        guard let device = view.device else { return fail() }
        DispatchQueue.global(qos: .userInitiated).async { [weak self, weak view] in
            let made = try? ProcessingRenderer(scene: next)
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

    /// What the view shows now, as an image that needs nothing of the scene.
    func lastPicture(in view: MTKView) -> UIImage? {
        guard let renderer, drawnRoom != nil, UIApplication.shared.applicationState == .active,
              let bytes = renderer.image(for: target(view.drawableSize, in: view)),
              let provider = CGDataProvider(data: Data(bytes) as CFData) else { return nil }
        let (width, height) = (Int(view.drawableSize.width), Int(view.drawableSize.height))
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent).map { UIImage(cgImage: $0) }
    }

    private func target(_ size: CGSize, in view: MTKView) -> ProcessingRenderer.Target {
        let room = drawnRoom ?? SIMD2<Float>(top, bottom)
        return ProcessingRenderer.Target(viewport: SIMD2<Float>(Float(size.width), Float(size.height)), scale: Float(view.contentScaleFactor),
                                         top: room.x, bottom: room.y)
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        // The view is paused a moment after the app has left the front; no GPU work in between.
        guard isPlaying, UIApplication.shared.applicationState == .active, let scene, let renderer, let queue,
              framesOnTheirWay < 2 else { return }
        let hot = ProcessInfo.processInfo.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue
        // The training keeps the GPU busy: each picture takes time from it.
        let rate = hot || renderer.stage == .training ? 15 : renderer.stage == .preparation ? 30 : 20
        if view.preferredFramesPerSecond != rate { view.preferredFramesPerSecond = rate }

        let now = CACurrentMediaTime(), dt = lastTime > 0 ? min(0.1, now - lastTime) : 0
        lastTime = now
        scene.preparation.calm = calm
        renderer.advance(by: dt)
        if scene.preparation.waitsForModels != toldWait {
            toldWait.toggle()
            onWait?(toldWait)
        }
        let room = SIMD2<Float>(top, bottom), before = drawnRoom ?? room
        drawnRoom = calm ? room : before + (room - before) * Float(min(1, dt * 3))

        guard let drawable = view.currentDrawable, let commands = queue.makeCommandBuffer(),
              let pass = pass(into: drawable.texture, device: queue.device) else { return }
        let target = target(CGSize(width: drawable.texture.width, height: drawable.texture.height), in: view)
        renderer.render(commands, for: target)
        guard let encoder = commands.makeRenderCommandEncoder(descriptor: pass) else { return }
        renderer.draw(in: encoder, for: target)
        encoder.endEncoding()
        framesOnTheirWay += 1
        let (stage, bytes) = (renderer.stage, renderer.bytes)
        commands.addCompletedHandler { [weak self, weak scene] c in
            scene?.drew(stage, gpuSeconds: c.gpuEndTime - c.gpuStartTime, bytes: bytes)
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
