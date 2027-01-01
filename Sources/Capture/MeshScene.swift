// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The mesh making as a moving picture, from its MeshingEvents: the points of the surface as they are measured from the
// views, the triangles as the slabs are done (a front runs along with them), and the finished mesh, which takes the coarse
// copy's place from the middle outwards.

#if canImport(Metal)

import Foundation
import Metal
import simd
import Trainer

public final class MeshScene {
    private struct Vertex {
        var x: Float, y: Float, z: Float
        /// 8 bits a channel; the normal's x, y, z signed.
        var color: UInt32, normal: UInt32
    }
    struct Part { var vertices: MTLBuffer, indices: MTLBuffer, count: Int }
    /// An event with its triangles in buffers: made before it reaches the drawing thread, as the finished mesh has many.
    enum Update {
        case started
        case measured(viewmat: [Float], points: [PreparationPoint])
        case built(Part?, end: Float, triangles: Int)
        case finished(Part?, triangles: Int)

        init(_ event: MeshingEvent, device: MTLDevice) {
            switch event {
            case .started: self = .started
            case .measured(let viewmat, let points): self = .measured(viewmat: viewmat, points: points)
            case .built(let piece, let end, let n): self = .built(MeshScene.part(piece, device), end: end, triangles: n)
            case .finished(let mesh): self = .finished(MeshScene.part(mesh, device), triangles: mesh.triangleCount)
            }
        }
    }
    /// Compiled ahead of the first event, off the drawing thread.
    struct Shaders {
        let mesh: MTLRenderPipelineState, points: MTLRenderPipelineState, written: MTLDepthStencilState

        init(device: MTLDevice) throws {
            let library = try device.makeLibrary(source: MeshScene.shaderSource, options: nil)
            func pipeline(_ vertex: String, _ fragment: String) throws -> MTLRenderPipelineState {
                let d = MTLRenderPipelineDescriptor()
                d.vertexFunction = library.makeFunction(name: vertex)
                d.fragmentFunction = library.makeFunction(name: fragment)
                d.colorAttachments[0]?.pixelFormat = PreparationRenderer.colorFormat
                d.depthAttachmentPixelFormat = PreparationRenderer.depthFormat
                d.rasterSampleCount = PreparationRenderer.samples
                d.isAlphaToCoverageEnabled = true
                return try device.makeRenderPipelineState(descriptor: d)
            }
            mesh = try pipeline("mesh_scene_vertex", "mesh_scene_fragment")
            points = try pipeline("mesh_scene_point_vertex", "mesh_scene_point_fragment")
            let depth = MTLDepthStencilDescriptor()
            (depth.depthCompareFunction, depth.isDepthWriteEnabled) = (.lessEqual, true)
            guard let state = device.makeDepthStencilState(descriptor: depth) else { throw CocoaError(.featureUnsupported) }
            written = state
        }
    }
    private struct PointVertex { var x: Float, y: Float, z: Float, color: UInt32, birth: Float }
    private struct Uniforms {
        var viewProjection: simd_float4x4
        var subject: SIMD4<Float>
        /// Towards the eye.
        var eye: SIMD4<Float>
        var viewport: SIMD2<Float>
        var time: Float
        /// The surface is shown up to here along z, and the finished mesh out to this distance from the subject.
        var front: Float
        var rise: Float
        var finished: UInt32
        var size: Float
        var distance: Float
        var fades: SIMD2<Float>
        var ground: Float
        var background = SIMD4<Float>(PreparationScene.background, 1)
    }

    /// Everything fades between these distances from the subject (× its radius and the
    /// scene's `range`), like the splats.
    static let near: Float = 0.62, far: Float = 1

    private let device: MTLDevice
    private let shaders: Shaders
    private var pieces: [Part] = [], final: Part?
    private var points: [PointVertex] = [], pointBuffer: MTLBuffer?, uploaded = 0
    private var now: Float = 0
    private let subject: SIMD4<Float>, range: Float
    private var reach: Float { Self.far * range * subject.w }
    private var front: Float = 0, frontGoal: Float = 0, frontSpeed: Float = 0
    private var riseStart: Float?
    private let ground: Float
    public private(set) var triangles = 0
    /// Length of the change to the finished mesh (s).
    public static let riseSeconds: Float = 2.2
    public var finishing: Bool { riseStart != nil }
    public var hasSurface: Bool { !pieces.isEmpty || final != nil }

    public var bytes: Int {
        (pieces + [final].compactMap { $0 }).reduce(0) { $0 + $1.vertices.length + $1.indices.length }
            + (pointBuffer?.length ?? 0) + points.capacity * MemoryLayout<PointVertex>.stride
    }

    /// `subject`: center and radius of what is shown, `range`: how far around it, `ground`: its height (`PreparationScene`), `time`: that of its first picture.
    init(device: MTLDevice, shaders: Shaders, subject: SIMD4<Float>, range: Float, ground: Float, time: Float) {
        (self.device, self.shaders, self.subject, self.range, self.ground, now) = (device, shaders, subject, range, ground, time)
        start()
    }

    /// From the beginning, also when the mesh making had to begin again.
    private func start() {
        (pieces, final, points, pointBuffer, uploaded) = ([], nil, [], nil, 0)
        (riseStart, triangles, frontSpeed) = (nil, 0, 0)
        front = subject.z - reach
        frontGoal = front
    }

    func receive(_ update: Update) {
        switch update {
        case .started: start()
        case .measured(_, let new):
            points += new.map { PointVertex(x: $0.x, y: $0.y, z: $0.z, color: $0.color, birth: now) }
        case .built(let piece, let end, let count):
            triangles = count
            if let piece { pieces.append(piece) }
            frontGoal = max(frontGoal, min(end, subject.z + reach))
        case .finished(let mesh, let count):
            (final, triangles) = (mesh, count)
            frontGoal = subject.z + reach
            riseStart = now
        }
    }

    private static func part(_ mesh: TriangleMesh, _ device: MTLDevice) -> Part? {
        guard mesh.triangleCount > 0 else { return nil }
        func byte(_ v: Float) -> UInt32 { UInt32(max(0, min(1, v)) * 255) }
        func signed(_ v: Float) -> UInt32 { UInt32(UInt8(bitPattern: Int8(max(-1, min(1, v)) * 127))) }
        guard let vertices = device.makeBuffer(length: mesh.vertexCount * MemoryLayout<Vertex>.stride, options: .storageModeShared),
              let indices = mesh.indices.withUnsafeBytes({ (raw: UnsafeRawBufferPointer) in
                  device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared) }) else { return nil }
        let to = vertices.contents().assumingMemoryBound(to: Vertex.self)
        for i in 0..<mesh.vertexCount {
            let p = mesh.positions[i], c = mesh.colors[i], n = mesh.normals[i]
            to[i] = Vertex(x: p.x, y: p.y, z: p.z, color: byte(c.x) | byte(c.y) << 8 | byte(c.z) << 16,
                           normal: signed(n.x) | signed(n.y) << 8 | signed(n.z) << 16)
        }
        return Part(vertices: vertices, indices: indices, count: mesh.indices.count)
    }

    /// Brings the picture to `time` (the time of the PreparationScene whose view it is drawn with).
    public func advance(to time: Float) {
        let dt = max(0, min(0.2, time - now))
        now = time
        // Critically damped: the front runs on evenly while the slabs come one by one.
        let quick: Float = 2.6
        frontSpeed += (quick * quick * (frontGoal - front) - 2 * quick * frontSpeed) * dt
        front += frontSpeed * dt
        // Nothing of the coarse copy is left in the picture.
        if let riseStart, now - riseStart > Self.riseSeconds, !points.isEmpty || !pieces.isEmpty {
            (pieces, points, pointBuffer, uploaded) = ([], [], nil, 0)
        }
    }

    /// Draws what there is at the time of `advance`. Before the splats, which are partly hidden by it. `scale`: pixels a point.
    public func draw(in encoder: MTLRenderCommandEncoder, viewProjection: simd_float4x4, viewport: SIMD2<Float>, eye: SIMD3<Float>,
                     distance: Float, scale: Float) {
        let risen = riseStart.map { (now - $0) / Self.riseSeconds } ?? 0
        var u = Uniforms(viewProjection: viewProjection, subject: subject, eye: SIMD4<Float>(eye, 0), viewport: viewport, time: now, front: front,
                         rise: riseStart == nil ? -.greatestFiniteMagnitude : risen >= 1 ? .greatestFiniteMagnitude : reach * risen,
                         finished: 0, size: 2.2 * scale, distance: distance,
                         fades: SIMD2<Float>(Self.near, Self.far) * range, ground: ground)
        encoder.setDepthStencilState(shaders.written)
        if uploaded != points.count, !points.isEmpty {
            pointBuffer = points.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared) }
            uploaded = points.count
        }
        if let pointBuffer, front < subject.z + 0.98 * reach {
            encoder.setRenderPipelineState(shaders.points)
            encoder.setVertexBuffer(pointBuffer, offset: 0, index: 0)
            encoder.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 2)
            encoder.drawPrimitives(type: .point, vertexStart: 0, vertexCount: uploaded)
        }
        encoder.setRenderPipelineState(shaders.mesh)
        func draw(_ p: Part) {
            encoder.setVertexBuffer(p.vertices, offset: 0, index: 0)
            encoder.setVertexBuffer(p.indices, offset: 0, index: 1)
            encoder.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 2)
            encoder.setFragmentBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 2)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: p.count)
        }
        if risen < 1 { for p in pieces { draw(p) } }
        u.finished = 1
        if let final { draw(final) }
    }

    static let shownSource = """
    // What is far from the subject (center, radius) fades, and what stands above the ground between it and the eye: a tree
    // or a wall there would hide it (x and y). `depth`: from the eye, × the distance of the subject.
    static float2 shown(float3 p, float depth, float4 subject, float ground, float2 fades) {
        const float from = distance(p, subject.xyz) / subject.w;
        const float hides = (1 - smoothstep(0.86, 1.0, depth)) * smoothstep(0.35, 0.5, from) * smoothstep(0.05, 0.13, (p.y - ground) / subject.w);
        return float2(1 - smoothstep(fades.x, fades.y, from), (1 - hides) * smoothstep(0.55, 0.7, depth));
    }
    """

    private static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct Vertex { packed_float3 position; uint color; uint normal; };
    struct Point { packed_float3 position; uint color; float birth; };
    struct Uniforms {
        float4x4 viewProjection; float4 subject; float4 eye; float2 viewport;
        float time; float front; float rise; uint finished; float size; float distance; float2 fades; float ground; float4 background;
    };
    struct MeshOut { float4 position [[position]]; float3 world; float3 color; float3 normal; float3 corner; };
    struct PointOut { float4 position [[position]]; float size [[point_size]]; float4 color [[flat]]; };

    // What is new: a soft yellow, the complement of the ground's navy.
    constant float3 fresh = float3(1.0, 0.91, 0.47);

    \(shownSource)
    static float2 seen(float3 p, float w, constant Uniforms& u) { return shown(p, w / u.distance, u.subject, u.ground, u.fades); }

    vertex MeshOut mesh_scene_vertex(uint i [[vertex_id]], const device Vertex* vertices [[buffer(0)]],
                                     const device uint* indices [[buffer(1)]], constant Uniforms& u [[buffer(2)]]) {
        const device Vertex& v = vertices[indices[i]];
        MeshOut o;
        o.world = v.position;
        o.position = u.viewProjection * float4(o.world, 1);
        o.color = unpack_unorm4x8_to_float(v.color).rgb;
        o.normal = unpack_snorm4x8_to_float(v.normal).xyz;
        o.corner = float3(i % 3 == 0, i % 3 == 1, i % 3 == 2);
        return o;
    }
    fragment float4 mesh_scene_fragment(MeshOut in [[stage_in]], constant Uniforms& u [[buffer(2)]]) {
        const float r = u.subject.w, over = distance(in.world, u.subject.xyz) - u.rise, ahead = u.front - in.world.z;
        // Into the ground's color at the rim (nothing is behind it), and transparent where it would hide the subject
        const float2 fade = seen(in.world, in.position.w > 0 ? 1 / in.position.w : 0, u);
        const float alpha = fade.y;
        if (min(fade.x, fade.y) < 0.02) discard_fragment();
        // Lit from the eye and from above; the surface may show either side.
        const float3 n = normalize(in.normal);
        const float light = 0.55 + 0.3 * abs(dot(n, u.eye.xyz)) + 0.15 * (0.5 + 0.5 * n.y);
        if (u.finished != 0) {
            if (over > 0) discard_fragment();
            float3 c = in.color * mix(1.0, light / 0.9, 0.55);
            c = mix(c, fresh, 0.8 * exp(over / (0.02 * r)));
            return float4(mix(u.background.rgb, c, fade.x), alpha);
        }
        if (ahead < 0 || over < 0) discard_fragment();
        const float3 edge = in.corner / max(fwidth(in.corner), 1e-6);
        const float line = 1 - smoothstep(0.35, 1.35, min(edge.x, min(edge.y, edge.z)));
        const float glow = exp(-ahead / (0.07 * r));
        float3 c = mix(float3(0.92, 0.9, 0.865), in.color, 0.12) * light;
        c = mix(c, c * 0.7, line * (1 - glow));
        c = mix(c, fresh * (0.72 + 0.28 * line), 0.9 * glow);
        return float4(mix(u.background.rgb, c, fade.x), alpha);
    }

    vertex PointOut mesh_scene_point_vertex(uint i [[vertex_id]], const device Point* points [[buffer(0)]], constant Uniforms& u [[buffer(2)]]) {
        const Point p = points[i];
        PointOut o;
        o.position = u.viewProjection * float4(float3(p.position), 1);
        const float flash = saturate(1 - (u.time - p.birth) / 0.8);
        const float2 fade = seen(p.position, o.position.w, u);
        const float alpha = fade.x * fade.y * smoothstep(0.0, 0.03 * u.subject.w, p.position[2] - u.front);
        float3 c = mix(unpack_unorm4x8_to_float(p.color).rgb, float3(1), 0.12);
        o.color = float4(mix(c, fresh, flash), alpha);
        o.size = u.size * clamp(u.distance / max(o.position.w, 1e-4), 0.7, 1.5) * (1 + 0.5 * flash) + 0.5;
        if (alpha < 0.05) { o.position = float4(0, 0, -2, 1); o.size = 0; }
        return o;
    }
    fragment float4 mesh_scene_point_fragment(PointOut in [[stage_in]], float2 at [[point_coord]]) {
        if (length(at - 0.5) > 0.5) discard_fragment();
        return in.color;
    }
    """
}

#endif
