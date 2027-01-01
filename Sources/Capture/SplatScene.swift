// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The splats of a running training as a moving picture: takes the copies of InstantGSSplatStream and draws them as splats
// from any view, at the display's own rate. Between two copies every splat goes from what it was to what it became; one
// that was split starts where its parent was, one that was removed fades. Nothing is drawn that training did not have.

#if canImport(Metal)

import Foundation
import Metal
import simd
import Trainer

public final class SplatScene {
    private typealias Splat = InstantGSSplatSnapshot.Splat

    /// Two copies and what is between them.
    private struct Step {
        var snapshot: InstantGSSplatSnapshot
        var before: MTLBuffer?
        /// Ancestor in `before` | how many splats came from it << 24; nil: the same index.
        var ancestors: MTLBuffer?
        /// What can be seen: indices of the new splats, or with `goneBit` of removed ones in `before`.
        var shown: [UInt32]
        var positions: [SIMD3<Float>]
        var start: Float, seconds: Float
    }
    private static let goneBit: UInt32 = 1 << 31, ancestorBits = 24
    /// Splats fade between these distances from the subject (× its radius and the scene's `range`), and between these sizes (standard deviation,
    /// × its radius): what is around the subject would hide it. Fainter ones than `faintest` are not drawn.
    private static let near = MeshScene.near, far = MeshScene.far, small: Float = 0.08, large: Float = 0.2, faintest: Float = 0.016
    /// A new order from back to front every so many pictures.
    private static let sortEvery = 3

    private struct Uniforms {
        var viewProjection: simd_float4x4
        var subject: SIMD4<Float>
        var viewport: SIMD2<Float>
        var mix: Float
        var opacity: Float
        var distance: Float
        var hasBefore: UInt32
        var hasAncestors: UInt32
        var pad: UInt32 = 0
        /// near, far, small, large
        var fades: SIMD4<Float>
        var ground: Float
    }

    private let device: MTLDevice
    private let pipeline: MTLRenderPipelineState, composite: MTLRenderPipelineState
    private let always: MTLDepthStencilState
    /// The splats alone, one sample a pixel: with the display's four they would cost several times as much.
    private var target: MTLTexture?, isDrawn = false
    private var step: Step?
    /// When the first copy came; the splats appear within `appears` seconds, however soon the next one is there.
    private var firstAt: Float?
    private static let appears: Float = 0.9
    private var orders: [MTLBuffer?] = [nil, nil, nil], nextOrder = 0, current: MTLBuffer?, age = 0
    private var keys: [UInt32] = [], sorted: [UInt32] = [], other: [UInt32] = []

    /// The splats' picture against the display's, in pixels a side, and the most splats drawn (those that cover most; × the
    /// range, as a wall twice as wide has gaps with as many):
    /// the training needs the GPU, and in a small moving picture neither shows.
    public var detail: Float = 0.5, budget = 80_000

    /// 1: as trained.
    public var opacity: Float = 1
    public var iteration: Int { step?.snapshot.iteration ?? 0 }
    public var count: Int { step?.snapshot.count ?? 0 }
    /// Splats drawn, and what preparing the copies and sorting took (s, all together).
    public var drawn: Int { step?.shown.count ?? 0 }
    public private(set) var prepareSeconds = 0.0, sortSeconds = 0.0
    /// Bytes held: both copies, the ancestors and the lists.
    public var bytes: Int {
        guard let s = step else { return 0 }
        let lists = s.shown.capacity * 4 + s.positions.capacity * 16 + (keys.capacity + sorted.capacity + other.capacity) * 4
        let buffers: [MTLBuffer?] = [s.snapshot.splats, s.before, s.ancestors] + orders
        return lists + buffers.reduce(0) { $0 + ($1?.length ?? 0) } + (target?.allocatedSize ?? 0)
    }

    public init(device: MTLDevice) throws {
        self.device = device
        let library = try device.makeLibrary(source: Self.shaderSource, options: nil)
        func pipeline(_ vertex: String, _ fragment: String, display: Bool) throws -> MTLRenderPipelineState {
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = library.makeFunction(name: vertex)
            d.fragmentFunction = library.makeFunction(name: fragment)
            if display { (d.depthAttachmentPixelFormat, d.rasterSampleCount) = (PreparationRenderer.depthFormat, PreparationRenderer.samples) }
            if let c = d.colorAttachments[0] {
                c.pixelFormat = PreparationRenderer.colorFormat
                c.isBlendingEnabled = true
                (c.sourceRGBBlendFactor, c.sourceAlphaBlendFactor) = (.one, .one)
                (c.destinationRGBBlendFactor, c.destinationAlphaBlendFactor) = (.oneMinusSourceAlpha, .oneMinusSourceAlpha)
            }
            return try device.makeRenderPipelineState(descriptor: d)
        }
        self.pipeline = try pipeline("splat_scene_vertex", "splat_scene_fragment", display: false)
        composite = try pipeline("splat_scene_composite_vertex", "splat_scene_composite_fragment", display: true)
        guard let state = device.makeDepthStencilState(descriptor: MTLDepthStencilDescriptor()) else { throw CocoaError(.featureUnsupported) }
        always = state
    }

    /// Frees the copies; nothing is drawn until the next one.
    public func clear() {
        (step, current, target, isDrawn, orders) = (nil, nil, nil, false, [nil, nil, nil])
        (keys, sorted, other) = ([], [], [])
        firstAt = nil
    }

    /// Goes on to `snapshot` from `time` on, within `seconds`. `subject`: center and radius of what is shown, `range`: how far
    /// around it.
    public func show(_ snapshot: InstantGSSplatSnapshot, at time: Float, within seconds: Float, subject: SIMD4<Float>, range: Float) {
        let begin = Date()
        defer { prepareSeconds += Date().timeIntervalSince(begin) }
        let n = snapshot.count, center = SIMD3<Float>(subject.x, subject.y, subject.z), far = pow(subject.w * Self.far * range, 2)
        let now = UnsafeBufferPointer(start: snapshot.splats.contents().assumingMemoryBound(to: Splat.self), count: n)
        let largest = Float16(log(subject.w * Self.large))
        var shown: [UInt32] = [], positions: [SIMD3<Float>] = []
        shown.reserveCapacity(n)
        positions.reserveCapacity(n)
        func add(_ s: Splat, _ index: UInt32) {
            guard s.opacity > Self.faintest, simd_distance_squared(s.position, center) < far,
                  max(s.logScale.0, s.logScale.1, s.logScale.2) < largest else { return }
            shown.append(index)
            positions.append(s.position)
        }
        for i in 0..<n { add(now[i], UInt32(i)) }
        let old = snapshot.continues ? step : nil
        var ancestors: MTLBuffer?
        if let old, let from = snapshot.ancestors {
            let a = UnsafeMutableBufferPointer(start: from.contents().assumingMemoryBound(to: UInt32.self), count: n)
            var children = [UInt8](repeating: 0, count: old.snapshot.count)
            for i in 0..<n { children[Int(a[i])] = min(children[Int(a[i])], 254) + 1 }
            for i in 0..<n { a[i] |= UInt32(children[Int(a[i])]) << Self.ancestorBits }
            let was = UnsafeBufferPointer(start: old.snapshot.splats.contents().assumingMemoryBound(to: Splat.self), count: children.count)
            for j in children.indices where children[j] == 0 { add(was[j], UInt32(j) | Self.goneBit) }
            ancestors = from
        }
        let budget = Int(Float(budget) * range)
        if shown.count > budget {
            func cover(_ i: UInt32) -> Float {
                let s = i & Self.goneBit == 0 ? now[Int(i)] : old!.snapshot.splats.contents().assumingMemoryBound(to: Splat.self)[Int(i & ~Self.goneBit)]
                let (x, y, z) = (Float(s.logScale.0), Float(s.logScale.1), Float(s.logScale.2))
                return log(s.opacity) + x + y + z - min(x, y, z)
            }
            let covers = shown.map(cover), least = covers.sorted(by: >)[budget]
            let kept = covers.indices.filter { covers[$0] > least }
            (shown, positions) = (kept.map { shown[$0] }, kept.map { positions[$0] })
        }
        step = Step(snapshot: snapshot, before: old?.snapshot.splats, ancestors: ancestors, shown: shown, positions: positions,
                    start: time, seconds: max(seconds, 1e-3))
        current = nil
        firstAt = firstAt ?? time
    }

    /// The splats from back to front as `viewProjection` sees them.
    private func order(_ s: Step, _ viewProjection: simd_float4x4) -> MTLBuffer? {
        let begin = Date()
        defer { sortSeconds += Date().timeIntervalSince(begin) }
        let n = s.shown.count, m = viewProjection.transpose.columns.3, axis = SIMD3<Float>(m.x, m.y, m.z)
        if keys.count < n { (keys, sorted, other) = ([UInt32](repeating: 0, count: n), [UInt32](repeating: 0, count: n), [UInt32](repeating: 0, count: n)) }
        var low = Float.greatestFiniteMagnitude, high = -low
        for p in s.positions {
            let d = simd_dot(p, axis)
            (low, high) = (min(low, d), max(high, d))
        }
        // 12 + 12 bits of the depth, the farthest first
        let scale = Float((1 << 24) - 1) / max(high - low, 1e-6)
        s.positions.withUnsafeBufferPointer { p in for i in 0..<n { keys[i] = UInt32((high - simd_dot(p[i], axis)) * scale) } }
        for i in 0..<n { sorted[i] = UInt32(i) }
        for shift: UInt32 in [0, 12] {
            var starts = [Int](repeating: 0, count: 4097)
            for i in 0..<n { starts[Int((keys[i] >> shift) & 4095) + 1] += 1 }
            for b in 1...4096 { starts[b] += starts[b - 1] }
            for i in 0..<n {
                let k = sorted[i], b = Int((keys[Int(k)] >> shift) & 4095)
                other[starts[b]] = k
                starts[b] += 1
            }
            swap(&sorted, &other)
        }
        if (orders[nextOrder]?.length ?? 0) < n * 4 {
            orders[nextOrder] = device.makeBuffer(length: max(4, n * 4 + n), options: .storageModeShared)
        }
        guard let out = orders[nextOrder] else { return nil }
        nextOrder = (nextOrder + 1) % orders.count
        let to = out.contents().assumingMemoryBound(to: UInt32.self)
        for i in 0..<n { to[i] = s.shown[Int(sorted[i])] }
        return out
    }

    /// Draws the splats of `time` into their own picture, in a pass of its own. `distance`: from the eye to the subject.
    public func render(_ commands: MTLCommandBuffer, time: Float, viewProjection: simd_float4x4, viewport: SIMD2<Float>,
                       subject: SIMD4<Float>, range: Float, ground: Float, distance: Float) {
        isDrawn = false
        guard opacity > 0.01, let s = step, !s.shown.isEmpty else { return }
        if current == nil || age >= Self.sortEvery { (current, age) = (order(s, viewProjection), 0) }
        age += 1
        let viewport = (viewport * detail).rounded(.up), width = max(1, Int(viewport.x)), height = max(1, Int(viewport.y))
        if target?.width != width || target?.height != height {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: PreparationRenderer.colorFormat, width: width, height: height, mipmapped: false)
            (d.usage, d.storageMode) = ([.renderTarget, .shaderRead], .private)
            target = device.makeTexture(descriptor: d)
        }
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        guard let order = current, target != nil, let encoder = commands.makeRenderCommandEncoder(descriptor: pass) else { return }
        var u = Uniforms(viewProjection: viewProjection, subject: subject, viewport: viewport,
                         mix: min(1, max(0, (time - s.start) / s.seconds)), opacity: opacity * min(1, max(0, (time - (firstAt ?? time)) / Self.appears)), distance: distance,
                         hasBefore: s.before == nil ? 0 : 1, hasAncestors: s.ancestors == nil ? 0 : 1,
                         fades: SIMD4<Float>(Self.near * range, Self.far * range, Self.small, Self.large), ground: ground)
        encoder.setRenderPipelineState(pipeline)
        encoder.setVertexBuffer(order, offset: 0, index: 0)
        encoder.setVertexBuffer(s.snapshot.splats, offset: 0, index: 1)
        encoder.setVertexBuffer(s.before ?? s.snapshot.splats, offset: 0, index: 2)
        encoder.setVertexBuffer(s.ancestors ?? order, offset: 0, index: 3)
        encoder.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 4)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: s.shown.count)
        encoder.endEncoding()
        isDrawn = true
    }

    /// Puts the picture of `render` over what the display's pass has.
    public func draw(in encoder: MTLRenderCommandEncoder) {
        guard isDrawn, let target else { return }
        encoder.setRenderPipelineState(composite)
        encoder.setDepthStencilState(always)
        encoder.setFragmentTexture(target, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    }

    private static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct Splat { packed_float3 position; uint color; packed_half3 logScale; half unused; packed_short4 rotation; };
    struct Uniforms {
        float4x4 viewProjection; float4 subject; float2 viewport; float mix; float opacity; float distance;
        uint hasBefore; uint hasAncestors; uint pad; float4 fades; float ground;
    };
    \(MeshScene.shownSource)
    struct SplatOut { float4 position [[position]]; float2 at; half4 color [[flat]]; };

    vertex SplatOut splat_scene_vertex(uint v [[vertex_id]], uint instance [[instance_id]], const device uint* order [[buffer(0)]],
                                       const device Splat* now [[buffer(1)]], const device Splat* before [[buffer(2)]],
                                       const device uint* ancestors [[buffer(3)]], constant Uniforms& u [[buffer(4)]]) {
        SplatOut o;
        o.position = float4(0, 0, -2, 1); o.at = 0; o.color = 0;
        const uint id = order[instance], i = id & 0x7fffffffu;
        const bool gone = (id >> 31) != 0;
        const device Splat& b = gone ? before[i] : now[i];
        float3 p = b.position, s = float3(half3(b.logScale));
        float4 q = float4(short4(b.rotation)) / 32767, color = unpack_unorm4x8_to_float(b.color);
        if (gone) {
            color.a *= 1 - u.mix;
        } else if (u.hasBefore != 0 && u.mix < 1) {
            const uint from = u.hasAncestors != 0 ? ancestors[i] : (i | (1u << 24));
            const device Splat& a = before[from & 0xffffffu];
            float4 qa = float4(short4(a.rotation)) / 32767, ca = unpack_unorm4x8_to_float(a.color);
            // The parts of a split splat are together as opaque as it was.
            ca.a = 1 - pow(1 - min(ca.a, 0.999), 1 / float(max(from >> 24, 1u)));
            p = mix(float3(a.position), p, u.mix);
            s = mix(float3(half3(a.logScale)), s, u.mix);
            q = mix(dot(qa, q) < 0 ? -qa : qa, q, u.mix);
            color = mix(ca, color, u.mix);
        }
        const float4 clip = u.viewProjection * float4(p, 1);
        if (clip.w < 0.05 * u.distance) return o;
        // Very large ones fade too: early on they are a fog around everything.
        const float2 rim = shown(p, clip.w / u.distance, u.subject, u.ground, u.fades.xy);
        float fade = rim.x * rim.y;
        fade *= 1 - smoothstep(u.fades.z, u.fades.w, exp(max(s.x, max(s.y, s.z))) / u.subject.w);
        color.a *= fade * u.opacity;
        if (color.a < 0.004) return o;
        q = normalize(q);
        const float w = q.x, x = q.y, y = q.z, z = q.w;
        const float3x3 r = float3x3(float3(1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)),
                                    float3(2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)),
                                    float3(2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)));
        s = exp(s);
        const float2 ndc = clip.xy / clip.w;
        const float4x4 t = transpose(u.viewProjection);
        const float3 jx = (t[0].xyz - ndc.x * t[3].xyz) * (0.5 * u.viewport.x / clip.w);
        const float3 jy = (t[1].xyz - ndc.y * t[3].xyz) * (0.5 * u.viewport.y / clip.w);
        const float3 ax = float3(dot(jx, r[0]), dot(jx, r[1]), dot(jx, r[2])) * s;
        const float3 ay = float3(dot(jy, r[0]), dot(jy, r[1]), dot(jy, r[2])) * s;
        // Covariance on the screen (pixels), a little wider for what is smaller than a pixel
        const float xx = dot(ax, ax) + 0.2, xy = dot(ax, ay), yy = dot(ay, ay) + 0.2;
        const float middle = 0.5 * (xx + yy), radius = length(float2(0.5 * (xx - yy), xy));
        const float big = middle + radius, small = max(middle - radius, 0.05);
        const float2 along = abs(xy) > 1e-6 ? normalize(float2(xy, big - xx)) : (xx >= yy ? float2(1, 0) : float2(0, 1));
        // Out to where it adds less than a step of the display's 8 bits
        const float reach = min(3.0, sqrt(2 * log(max(color.a * 255, 1.2))));
        const float2 at = (float2(v & 1, v >> 1) * 2 - 1) * reach;
        const float2 offset = at.x * min(sqrt(big), 400.0) * along + at.y * min(sqrt(small), 400.0) * float2(-along.y, along.x);
        o.position = clip;
        o.position.xy += offset * 2 / u.viewport * clip.w;
        o.at = at;
        o.color = half4(color);
        return o;
    }
    fragment half4 splat_scene_fragment(SplatOut in [[stage_in]]) {
        const half a = in.color.a * half(exp(-0.5 * dot(in.at, in.at)));
        return half4(in.color.rgb * a, a);
    }

    struct CompositeOut { float4 position [[position]]; float2 at; };
    vertex CompositeOut splat_scene_composite_vertex(uint v [[vertex_id]]) {
        const float2 at = float2(v == 1 ? 2 : 0, v == 2 ? 2 : 0);
        return { float4(at.x * 2 - 1, 1 - at.y * 2, 0, 1), at };
    }
    fragment half4 splat_scene_composite_fragment(CompositeOut in [[stage_in]], texture2d<half> picture [[texture(0)]]) {
        constexpr sampler s(filter::linear);
        return picture.sample(s, in.at);
    }
    """
}

#endif
