// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Draws a PreparationScene with Metal: round points and lines on a dark ground, into any pass (an MTKView's, or a
// texture's, `image`). The shader is compiled from source like CaptureSurfelRenderer's.

#if canImport(Metal)

import Foundation
import Metal
import simd

public final class PreparationRenderer {
    public static let colorFormat: MTLPixelFormat = .bgra8Unorm, depthFormat: MTLPixelFormat = .depth32Float, samples = 4
    public static var clearColor: MTLClearColor {
        let c = PreparationScene.background
        return MTLClearColor(red: Double(c.x), green: Double(c.y), blue: Double(c.z), alpha: 1)
    }

    private struct Uniforms {
        var viewProjection: simd_float4x4
        var background: SIMD4<Float>
        var viewport: SIMD2<Float>
        var time: Float
        var opacity: Float
        /// The parts of a step (PreparationCorrection): swap, hold, glide.
        var step: SIMD4<Float>
        /// What the capture is about: center and radius.
        var subject: SIMD4<Float>
        var size: Float
        var distance: Float
    }

    /// Three copies in turn, so that one still being drawn is not written to.
    private struct Ring {
        var buffers: [MTLBuffer?] = [nil, nil, nil]
        var next = 0, version = -1, count = 0
        var current: MTLBuffer? { buffers[(next + 2) % 3] }

        mutating func write<T>(_ values: [T], device: MTLDevice) {
            count = values.count
            guard count > 0 else { return }
            let bytes = values.count * MemoryLayout<T>.stride
            if (buffers[next]?.length ?? 0) < bytes {
                buffers[next] = device.makeBuffer(length: bytes + bytes / 4, options: .storageModeShared)
            }
            guard let buffer = buffers[next] else { count = 0; return }
            values.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in buffer.contents().copyMemory(from: raw.baseAddress!, byteCount: bytes) }
            next = (next + 1) % 3
        }
    }

    public let scene: PreparationScene
    private let device: MTLDevice
    private let pointPipeline: MTLRenderPipelineState, linePipeline: MTLRenderPipelineState
    private let tested: MTLDepthStencilState, untested: MTLDepthStencilState, written: MTLDepthStencilState
    private var points: [Ring], lines = Ring()

    /// Compiles the shader (some tens of milliseconds the first time): not on the main thread.
    public init(scene: PreparationScene, device: MTLDevice) throws {
        self.scene = scene
        self.device = device
        points = scene.layers.map { (_: PreparationScene.Layer) -> Ring in Ring() }
        let library = try device.makeLibrary(source: Self.shaderSource, options: nil)
        func pipeline(_ vertex: String, _ fragment: String) throws -> MTLRenderPipelineState {
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = library.makeFunction(name: vertex)
            d.fragmentFunction = library.makeFunction(name: fragment)
            d.depthAttachmentPixelFormat = Self.depthFormat
            d.rasterSampleCount = Self.samples
            if let c = d.colorAttachments[0] {
                c.pixelFormat = Self.colorFormat
                c.isBlendingEnabled = true
                (c.sourceRGBBlendFactor, c.sourceAlphaBlendFactor) = (.one, .one)
                (c.destinationRGBBlendFactor, c.destinationAlphaBlendFactor) = (.oneMinusSourceAlpha, .oneMinusSourceAlpha)
            }
            return try device.makeRenderPipelineState(descriptor: d)
        }
        pointPipeline = try pipeline("preparation_point_vertex", "preparation_point_fragment")
        linePipeline = try pipeline("preparation_line_vertex", "preparation_line_fragment")
        func depth(_ compare: MTLCompareFunction, write: Bool) throws -> MTLDepthStencilState {
            let d = MTLDepthStencilDescriptor()
            (d.depthCompareFunction, d.isDepthWriteEnabled) = (compare, write)
            guard let s = device.makeDepthStencilState(descriptor: d) else { throw CocoaError(.featureUnsupported) }
            return s
        }
        (tested, untested, written) = (try depth(.lessEqual, write: false), try depth(.always, write: false), try depth(.lessEqual, write: true))
    }

    /// Draws the scene as it is (`PreparationScene.advance` first, on the same thread). `viewport` in pixels, `scale`
    /// pixels per point. `top`, `bottom`: points at the picture's edges to leave to texts. `viewProjection`: another view
    /// than the scene's orbit.
    public func draw(in encoder: MTLRenderCommandEncoder, viewport: SIMD2<Float>, scale: Float, top: Float = 0, bottom: Float = 0,
                     viewProjection: simd_float4x4? = nil) {
        var u = Uniforms(viewProjection: viewProjection ?? scene.viewProjection(viewport: viewport, top: top * scale, bottom: bottom * scale),
                         background: SIMD4<Float>(PreparationScene.background, 1), viewport: viewport, time: scene.time, opacity: 1,
                         step: SIMD4<Float>(PreparationCorrection.swap, PreparationCorrection.hold, PreparationCorrection.glide, 0),
                         subject: scene.subject, size: scale, distance: scene.orbitDistance)
        encoder.setRenderPipelineState(pointPipeline)
        for (i, layer) in scene.layers.enumerated() {
            // ARKit's points lie where the colored ones come and must not hide them.
            encoder.setDepthStencilState(i == PreparationScene.LayerKind.captured.rawValue ? tested : written)
            if points[i].version != layer.version {
                points[i].write(layer.vertices, device: device)
                points[i].version = layer.version
            }
            guard layer.opacity > 0.01, points[i].count > 0, let buffer = points[i].current else { continue }
            u.opacity = layer.opacity
            u.size = layer.size * scale
            encoder.setVertexBuffer(buffer, offset: 0, index: 0)
            encoder.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
            encoder.drawPrimitives(type: .point, vertexStart: 0, vertexCount: points[i].count)
        }
        let (segments, behind) = scene.segments()
        lines.write(segments, device: device)
        guard lines.count > 0, let buffer = lines.current else { return }
        u.size = scale
        encoder.setRenderPipelineState(linePipeline)
        encoder.setVertexBuffer(buffer, offset: 0, index: 0)
        encoder.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
        for (state, first, count) in [(tested, 0, behind), (untested, behind, segments.count - behind)] where count > 0 {
            encoder.setDepthStencilState(state)
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: count, baseInstance: first)
        }
    }

    /// The scene as BGRA bytes, `width * 4` a row (for videos and tests); waits for the GPU.
    public func image(width: Int, height: Int, scale: Float, viewProjection: simd_float4x4? = nil) -> [UInt8]? {
        image(width: width, height: height) {
            draw(in: $0, viewport: SIMD2<Float>(Float(width), Float(height)), scale: scale, viewProjection: viewProjection)
        }
    }

    /// What `drawing` puts into a pass like the display's, after the passes `before` adds.
    func image(width: Int, height: Int, before: (MTLCommandBuffer) -> Void = { _ in }, drawing: (MTLRenderCommandEncoder) -> Void) -> [UInt8]? {
        func texture(_ format: MTLPixelFormat, samples: Int) -> MTLTexture? {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
            d.usage = .renderTarget
            d.storageMode = samples > 1 ? .private : .shared
            if samples > 1 { (d.textureType, d.sampleCount) = (.type2DMultisample, samples) }
            return device.makeTexture(descriptor: d)
        }
        guard let color = texture(Self.colorFormat, samples: Self.samples), let resolved = texture(Self.colorFormat, samples: 1),
              let depth = texture(Self.depthFormat, samples: Self.samples),
              let commands = (queue ?? device.makeCommandQueue())?.makeCommandBuffer() else { return nil }
        queue = commands.commandQueue
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = color
        pass.colorAttachments[0].resolveTexture = resolved
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .multisampleResolve
        pass.colorAttachments[0].clearColor = Self.clearColor
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .dontCare
        before(commands)
        guard let encoder = commands.makeRenderCommandEncoder(descriptor: pass) else { return nil }
        drawing(encoder)
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        gpuSeconds += commands.gpuEndTime - commands.gpuStartTime
        var out = [UInt8](repeating: 0, count: width * height * 4)
        resolved.getBytes(&out, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        return out
    }
    private var queue: MTLCommandQueue?
    /// GPU time spent in `image`.
    public private(set) var gpuSeconds: Double = 0

    private static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct Point {
        packed_float3 from; float birth;
        packed_float3 to; float move;
        uint color; float death; float flash; float heatFrom;
        float heatTo; packed_float3 old;
    };
    struct Segment { packed_float3 a; float width; packed_float3 b; float pad; uint colorA; uint colorB; uint pad1; uint pad2; };
    struct Uniforms {
        float4x4 viewProjection; float4 background; float2 viewport;
        float time; float opacity; float4 step; float4 subject; float size; float distance;
    };
    struct PointOut { float4 position [[position]]; float size [[point_size]]; float4 color; };
    struct LineOut { float4 position [[position]]; float4 color; float across; float halfWidth; };

    vertex PointOut preparation_point_vertex(uint i [[vertex_id]], const device Point* points [[buffer(0)]],
                                             constant Uniforms& u [[buffer(1)]]) {
        Point p = points[i];
        // As PreparationCorrection.left and .shown
        float since = u.time - p.move, s = smoothstep(0.0, 1.0, (since - u.step.x - u.step.y) / u.step.z);
        float3 from = p.from, to = p.to, old = p.old;
        float3 at = since < 0.5 * u.step.x ? old : mix(from, to, s);
        PointOut o;
        o.position = u.viewProjection * float4(at, 1);
        float age = u.time - p.birth, flash = saturate(1 - (u.time - p.flash) / 0.9) * step(p.flash, u.time);
        float life = saturate(age / 0.35) * (1 - saturate((u.time - p.death) / 0.8));
        float jump = saturate(distance(from, old) / (0.01 * u.distance));
        life *= 1 - 0.8 * jump * (1 - saturate(abs(2 * since / u.step.x - 1)));
        life *= 1 - 0.7 * smoothstep(1.0, 2.0, distance(at, u.subject.xyz) / u.subject.w);
        float heat = mix(p.heatFrom, p.heatTo, s);
        // Lifted a little: the photos' dark tones would vanish on the dark ground
        float3 color = mix(unpack_unorm4x8_to_float(p.color).rgb, float3(1), 0.12);
        color = mix(color, float3(1, 0.62, 0.2), 0.75 * heat);
        color = mix(color, float3(1), 0.25 * flash);
        color = mix(color, float3(1, 0.62, 0.2), 0.4 * step(p.death, u.time));
        float depth = max(o.position.w, 1e-4);
        color = mix(color, u.background.rgb, 0.55 * saturate((depth / u.distance - 1.0) * 0.8));
        o.color = float4(color, 1) * (life * u.opacity);
        o.size = clamp(u.size * u.distance / depth, 0.7 * u.size, 1.5 * u.size) * (1 + 0.35 * flash) + 0.5;
        if (life <= 0 || o.position.w <= 0) { o.position = float4(0, 0, -2, 1); o.size = 0; }
        return o;
    }
    fragment float4 preparation_point_fragment(PointOut in [[stage_in]], float2 at [[point_coord]]) {
        if (length(at - 0.5) > 0.5) discard_fragment();
        return in.color;
    }

    vertex LineOut preparation_line_vertex(uint v [[vertex_id]], uint i [[instance_id]], const device Segment* segments [[buffer(0)]],
                                           constant Uniforms& u [[buffer(1)]]) {
        Segment s = segments[i];
        float4 a = u.viewProjection * float4(float3(s.a), 1), b = u.viewProjection * float4(float3(s.b), 1);
        LineOut o;
        const float near = 1e-3 * u.distance;
        if (a.w < near && b.w < near) { o.position = float4(0, 0, -2, 1); o.color = 0; o.across = 0; o.halfWidth = 1; return o; }
        if (a.w < near) a = mix(b, a, (b.w - near) / (b.w - a.w));
        if (b.w < near) b = mix(a, b, (a.w - near) / (a.w - b.w));
        float2 pa = a.xy / a.w * u.viewport, pb = b.xy / b.w * u.viewport;
        float2 d = pb - pa;
        float len = length(d);
        float2 side = len > 1e-4 ? float2(-d.y, d.x) / len : float2(0, 1);
        bool end = v >= 2;
        float sign = (v & 1) ? 1.0 : -1.0, half_width = 0.5 * s.width * u.size + 0.5;
        o.position = end ? b : a;
        o.position.xy += side * sign * half_width * 2 / u.viewport * o.position.w;
        float4 c = unpack_unorm4x8_to_float(end ? s.colorB : s.colorA);
        o.color = float4(c.rgb * c.a, c.a);
        o.across = sign * half_width;
        o.halfWidth = half_width;
        return o;
    }
    fragment float4 preparation_line_fragment(LineOut in [[stage_in]]) {
        return in.color * saturate(in.halfWidth - abs(in.across) + 0.25);
    }
    """
}

#endif
