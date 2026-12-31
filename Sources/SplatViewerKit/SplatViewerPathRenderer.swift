// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Pictures of a model along a camera path, without a window: the splats, or the mesh, drawn as the
// viewer draws them once it stands still (`SplatViewerRenderer.draw`: the same splat renderer, file
// filter and mesh layer, exact sorted compositing).

#if os(macOS)

import Foundation
import Metal
import MetalSplatter
import SplatIO
import simd

/// One camera of a path: an entry of `<base>.cams.json` (row-major OpenCV world→camera in the
/// capture's Y-up world; fx, fy, cx, cy in pixels of `width`×`height`).
public struct SplatViewerPathCamera: Decodable, Sendable {
    public var viewmat: [Float]
    public var intrinsics: [Float]
    public var width: Int
    public var height: Int

    public init(viewmat: [Float], intrinsics: [Float], width: Int, height: Int) {
        self.viewmat = viewmat
        self.intrinsics = intrinsics
        self.width = width
        self.height = height
    }

    var isUsable: Bool {
        viewmat.count == 16 && intrinsics.count == 4 && (viewmat + intrinsics).allSatisfy(\.isFinite)
            && intrinsics[0] > 0 && intrinsics[1] > 0 && width > 0 && height > 0
    }

    /// World→camera for Metal (Y up, looking down -Z), of a scene turned from the capture's world by
    /// `sceneFromWorld`.
    func viewMatrix(sceneFromWorld: simd_quatf) -> simd_float4x4 {
        let m = viewmat
        let openCV = simd_float4x4(rows: (0..<4).map { SIMD4(m[$0 * 4], m[$0 * 4 + 1], m[$0 * 4 + 2], m[$0 * 4 + 3]) })
        let flip = simd_float4x4(diagonal: SIMD4(1, -1, -1, 1))
        return flip * openCV * simd_float4x4(sceneFromWorld.inverse)
    }

    /// The projection these intrinsics give, depth in 0...1 (near to far).
    func projectionMatrix(near: Float, far: Float) -> simd_float4x4 {
        let w = Float(width), h = Float(height)
        return simd_float4x4(rows: [
            SIMD4(2 * intrinsics[0] / w, 0, 1 - 2 * intrinsics[2] / w, 0),
            SIMD4(0, 2 * intrinsics[1] / h, 2 * intrinsics[3] / h - 1, 0),
            SIMD4(0, 0, far / (near - far), far * near / (near - far)),
            SIMD4(0, 0, -1, 0),
        ])
    }
}

@MainActor
public final class SplatViewerPathRenderer {
    /// What a picture shows.
    public enum Layer: String, Sendable, CaseIterable {
        case splats
        /// The mesh in its vertex colors, and gray lit from the camera (the viewer's shaded display).
        case mesh
        case shaded
    }

    public enum PathError: Error, CustomStringConvertible {
        case noMetal
        case noSplats(URL)
        case notLoaded(Layer)
        case badCamera
        case notDrawn

        public var description: String {
            switch self {
            case .noMetal: "no Metal device, or out of memory for the picture"
            case .noSplats(let url): "no usable splats in \(url.path)"
            case .notLoaded(let layer): "nothing loaded to draw as \(layer.rawValue)"
            case .badCamera: "a camera without a finite 4x4 viewmat, four intrinsics and a size"
            case .notDrawn: "the splats were not drawn"
            }
        }
    }

    // As the viewer: a non-sRGB target, so raw sRGB values are composited as in training.
    private static let colorFormat = MTLPixelFormat.bgra8Unorm
    private static let near: Float = 0.05, far: Float = 1000

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private var splats: SplatRenderer?
    private var splatsFromWorld = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    private var mesh: SplatViewerMeshLayer?

    public init() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw PathError.noMetal
        }
        self.device = device
        self.queue = queue
    }

    /// Loads the splats of a capture. A PLY Splatelier turned from its Y-up world is met by turning the
    /// cameras the same way (`SplatViewerFileAxes`).
    public func loadSplats(_ url: URL) async throws {
        let points = try await AutodetectSceneReader(url).readAll().filter {
            $0.position.x.isFinite && $0.position.y.isFinite && $0.position.z.isFinite
        }
        guard !points.isEmpty else { throw PathError.noSplats(url) }
        let renderer = try SplatRenderer(
            device: device, colorFormat: Self.colorFormat, depthFormat: .depth32Float, sampleCount: 1,
            maxViewCount: 1, maxSimultaneousRenders: 1,
            clearColor: MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1))
        renderer.transparencyMode = .sorted
        var chunk = try SplatChunk(device: device, from: points)
        chunk.filter = SplatViewerFileFilter.filter(forSplatsAt: url)
        renderer.sortsByViewDepth = chunk.filter != .standard
        _ = await renderer.addChunk(chunk)
        splats = renderer
        let isTurned = SplatViewerFileAxes.header(of: url).map(SplatViewerFileAxes.isTurned) ?? false
        splatsFromWorld = isTurned ? SplatViewerFileAxes.halfTurnZ : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    }

    /// Loads the capture's mesh (OBJ, in the capture's world).
    public func loadMesh(_ url: URL) throws {
        mesh = try SplatViewerMeshLayer(
            device: device, mesh: OBJMeshLoader.load(url), colorFormat: Self.colorFormat, depthFormat: .depth32Float)
    }

    /// The picture as RGBA bytes, row by row. `supersample` draws it that many times larger and averages
    /// (the mesh has no antialiasing of its own). `background` shows where there is no mesh.
    public func render(
        _ layer: Layer, camera: SplatViewerPathCamera, supersample: Int = 1,
        background: SIMD3<Double> = SIMD3(0, 0, 0)
    ) async throws -> [UInt8] {
        guard camera.isUsable, supersample >= 1 else { throw PathError.badCamera }
        let width = camera.width * supersample, height = camera.height * supersample
        let color = try texture(Self.colorFormat, width, height, usage: [.renderTarget, .shaderRead], storage: .shared)
        let depth = try texture(.depth32Float, width, height, usage: [.renderTarget, .shaderRead], storage: .private)
        let projection = camera.projectionMatrix(near: Self.near, far: Self.far)
        switch layer {
        case .splats:
            guard let splats else { throw PathError.notLoaded(layer) }
            let viewport = SplatRenderer.ViewportDescriptor(
                viewport: MTLViewport(originX: 0, originY: 0, width: Double(width), height: Double(height), znear: 0, zfar: 1),
                projectionMatrix: projection, viewMatrix: camera.viewMatrix(sceneFromWorld: splatsFromWorld),
                screenSize: SIMD2(width, height))
            // The depth sort runs beside the drawing: draw until it was made for this very camera.
            var isFinal = false
            let deadline = Date().addingTimeInterval(30)
            while !isFinal {
                guard Date() < deadline else { throw PathError.notDrawn }
                guard let buffer = queue.makeCommandBuffer() else { throw PathError.noMetal }
                let drawn = splats.isReadyToRender ? try splats.render(
                    viewports: [viewport], colorTexture: color, colorStoreAction: .store, depthTexture: depth,
                    rasterizationRateMap: nil, renderTargetArrayLength: 0, to: buffer) : false
                await Self.finish(buffer)
                isFinal = drawn && splats.lastRenderWasFinal
                if !isFinal { try await Task.sleep(for: .milliseconds(2)) }
            }
        case .mesh, .shaded:
            guard let mesh else { throw PathError.notLoaded(layer) }
            guard let buffer = queue.makeCommandBuffer() else { throw PathError.noMetal }
            let view = camera.viewMatrix(sceneFromWorld: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1))
            mesh.encode(
                into: buffer, color: color, depth: depth,
                clearColor: MTLClearColor(red: background.x, green: background.y, blue: background.z, alpha: 1),
                viewProjection: projection * view,
                viewDirection: -SIMD3(view.columns.0.z, view.columns.1.z, view.columns.2.z),
                appearance: layer == .shaded ? .shaded : .colors)
            await Self.finish(buffer)
        }
        var bgra = [UInt8](repeating: 0, count: width * height * 4)
        color.getBytes(&bgra, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        return Self.averaged(bgra: bgra, width: width, height: height, factor: supersample)
    }

    /// Commits the buffer and waits for it, leaving the main actor free.
    private static func finish(_ buffer: MTLCommandBuffer) async {
        await withCheckedContinuation { done in
            buffer.addCompletedHandler { @Sendable _ in done.resume() }
            buffer.commit()
        }
    }

    private func texture(
        _ format: MTLPixelFormat, _ width: Int, _ height: Int, usage: MTLTextureUsage, storage: MTLStorageMode
    ) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format, width: width, height: height, mipmapped: false)
        descriptor.usage = usage
        descriptor.storageMode = storage
        guard let texture = device.makeTexture(descriptor: descriptor) else { throw PathError.noMetal }
        return texture
    }

    /// RGBA of `factor`×`factor` block averages of a BGRA picture.
    nonisolated static func averaged(bgra: [UInt8], width: Int, height: Int, factor: Int) -> [UInt8] {
        let w = width / factor, h = height / factor, n = factor * factor
        var rgba = [UInt8](repeating: 255, count: w * h * 4)
        bgra.withUnsafeBufferPointer { source in
            for y in 0..<h {
                for x in 0..<w {
                    var sum = SIMD3<Int>(0, 0, 0)
                    for v in 0..<factor {
                        var i = ((y * factor + v) * width + x * factor) * 4
                        for _ in 0..<factor {
                            sum.x += Int(source[i + 2]); sum.y += Int(source[i + 1]); sum.z += Int(source[i])
                            i += 4
                        }
                    }
                    let o = (y * w + x) * 4
                    for c in 0..<3 { rgba[o + c] = UInt8((sum[c] + n / 2) / n) }
                }
            }
        }
        return rgba
    }
}

#endif // os(macOS)
