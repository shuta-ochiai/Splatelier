// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The native regularizer's compact form (igs_geometry_view.metal) against the kernels it stands in for: the surface
// depth, the composite and the gradients of all the losses with respect to every parameter, on a scene of surfaces with
// Gaussians of all sizes and opacities in front of and behind them.

import Foundation
import Metal
import Testing
import simd
@testable import Trainer

/// Gaussians and cameras with textured photos and MVS depth maps made from the scene's own surface depth.
private final class GeometryScene {
    struct View { var viewmat: [Float]; var intrinsics: [Float]; var width: Int; var height: Int }

    let dev = InstantGSDevice.shared
    let storage: InstantGSStorage
    let tileSize = 8
    /// Samples across a draw, as the regularization has them.
    var sampleWidth = 180

    init(xyz: [Float], logScale: [Float], rotation: [Float], logit: [Float]) {
        storage = InstantGSStorage(capacity: logit.count, count: logit.count, structure: false, densification: false, probes: false)
        for (b, v) in [(storage.xyz, xyz), (storage.scale, logScale), (storage.rotation, rotation), (storage.opacity, logit)] {
            v.withUnsafeBytes { b.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        }
    }

    /// Two tilted sheets, one in front of a part of the other, with thin discs on them, and Gaussians of any size, shape
    /// and opacity in the whole volume, some of them behind the cameras and some very large.
    convenience init(count: Int, seed: UInt64 = 7) {
        var g = SplitMix(state: seed)
        func u() -> Float { Float(g.next() >> 40) / Float(1 << 24) }
        var xyz: [Float] = [], scale: [Float] = [], rotation: [Float] = [], logit: [Float] = []
        for i in 0..<count {
            let kind = i % 10
            let x = 3 * u() - 1.5, y = 2.4 * u() - 1.2
            if kind < 8 {
                let near = kind < 2
                let p = near ? SIMD3<Float>(0.4 * x + 0.2, 0.4 * y, 1.6 + 0.1 * x) : SIMD3(x, y, 3 + 0.3 * x - 0.2 * y + 0.01 * (u() - 0.5))
                let n = simd_normalize(near ? SIMD3<Float>(-0.1, 0, 1) : SIMD3(-0.3, 0.2, 1))
                let q = simd_quatf(from: SIMD3(0, 0, 1), to: simd_normalize(n + 0.1 * SIMD3(u() - 0.5, u() - 0.5, 0))) * simd_quatf(angle: 6 * u(), axis: SIMD3(0, 0, 1))
                let size = 0.012 + 0.03 * u()
                xyz += [p.x, p.y, p.z]
                scale += [log(size), log(size * (0.4 + 0.6 * u())), log(0.001 + 0.004 * u())]
                rotation += [2 * q.real, 2 * q.imag.x, 2 * q.imag.y, 2 * q.imag.z]
                logit.append(6 * u() - 2)
            } else {
                xyz += [2 * x, 2 * y, 5 * u() - 0.5]
                let size = kind == 9 && i % 200 == 9 ? 0.6 * u() + 0.1 : 0.02 + 0.05 * u()
                scale += (0..<3).map { _ in log(size * (0.1 + 0.9 * u())) }
                let q = simd_normalize(SIMD4<Float>(u() - 0.5, u() - 0.5, u() - 0.5, u() - 0.5) + 1e-3)
                rotation += [q.w, q.x, q.y, q.z]
                logit.append(5 * u() - 5)
            }
        }
        self.init(xyz: xyz, logScale: scale, rotation: rotation, logit: logit)
    }

    static func camera(degrees: Float, width: Int, height: Int) -> View {
        let a = degrees * .pi / 180, c = cos(a), s = sin(a)
        let position = SIMD3<Float>(2.5 * s, 0.1, 2.5 - 2.5 * c)
        var m: [Float] = []
        for r in [SIMD3<Float>(c, 0, s), SIMD3(0, 1, 0), SIMD3(-s, 0, c)] { m += [r.x, r.y, r.z, -simd_dot(r, position)] }
        let f = 0.8 * Float(width)
        return View(viewmat: m + [0, 0, 0, 1], intrinsics: [f, f, Float(width) / 2, Float(height) / 2], width: width, height: height)
    }

    func geometry(kernels: Int, profile: Int = 0, sampleWidth: Int? = nil, normals: Float = 4,
                  maps: [Int: InstantGSDepthMap] = [:]) throws -> InstantGSNativeGeometry {
        var r = GeometryRegularization()
        r.normalWeight *= normals
        r.mvsDepthWeight = 4
        r.mvsTruncation = 0.08
        r.sampleWidth = sampleWidth ?? self.sampleWidth
        r.every = 1
        return try InstantGSNativeGeometry(regularization: r, depthMaps: maps, tileSize: tileSize, kernels: kernels, profileLevel: profile)
    }

    /// A view's surface depth at every pixel, from the replaced kernels.
    private func surface(_ v: View) throws -> [Float] {
        let g = try geometry(kernels: 1, sampleWidth: v.width), out = dev.buffer([Float](repeating: 0, count: 12 * storage.count))
        try g.encode(storage: storage, views: [.init(viewmat: v.viewmat, intrinsics: v.intrinsics, width: v.width, height: v.height)], out: out)
        g.lastCommand?.waitUntilCompleted()
        return g.lastDepth!.array(Float.self, count: v.width * v.height)
    }

    /// The pair of views as the regularizer gets it: an MVS map 1 % off the surface (with holes where `keeps` says no),
    /// and photos of a texture on it.
    func regularized(_ a: View, _ b: View?, keeps: (_ x: Int, _ y: Int) -> Bool = { _, _ in true }) throws
        -> (view: InstantGSNativeGeometry.View, stats: MTLBuffer) {
        let da = try surface(a), stats = dev.buffer([UInt32](repeating: 0, count: 8))
        var map: [Float] = []
        let w = a.width / 2, h = a.height / 2
        for y in 0..<h { for x in 0..<w {
            let d = da[2 * y * a.width + 2 * x]
            map.append(d > 0 && (x / 7 + y / 5) % 6 != 0 && keeps(x, y) ? d * (1 + 0.01 * sin(Float(x) * 0.7)) : 0)
        } }
        let s = Float(w) / Float(a.width)
        var view = InstantGSNativeGeometry.View(viewmat: a.viewmat, intrinsics: a.intrinsics, width: a.width, height: a.height)
        view.mvs = InstantGSDepthMap(DepthTarget(width: w, height: h, depth: map, intrinsics: Intrinsics(
            fx: a.intrinsics[0] * s, fy: a.intrinsics[1] * s, cx: a.intrinsics[2] * s, cy: a.intrinsics[3] * s)))
        if let b {
            var config = InstantGSMultiViewConfig()
            config.photoWeight = 0.15
            config.cycleWeight = 0.005
            view.pair = .init(viewmat: b.viewmat, intrinsics: b.intrinsics, width: b.width, height: b.height,
                              photo: (photo(a, da), 0), neighbourPhoto: (photo(b, try surface(b)), 0), stats: (stats, 0), config: config)
        }
        return (view, stats)
    }

    private func photo(_ v: View, _ depth: [Float]) -> MTLBuffer {
        let m = v.viewmat, k = v.intrinsics
        var bytes = [UInt8](repeating: 0, count: 3 * depth.count)
        for y in 0..<v.height { for x in 0..<v.width {
            let t = depth[y * v.width + x]
            guard t > 0 else { continue }
            let c = SIMD3<Float>((Float(x) + 0.5 - k[2]) / k[0], (Float(y) + 0.5 - k[3]) / k[1], 1) * t - SIMD3(m[3], m[7], m[11])
            let p = SIMD3<Float>(m[0], m[1], m[2]) * c.x + SIMD3(m[4], m[5], m[6]) * c.y + SIMD3(m[8], m[9], m[10]) * c.z
            let value = 0.5 + 0.2 * sin(60 * p.x + 20 * p.y) + 0.15 * sin(45 * p.y - 30 * p.z) + 0.1 * sin(130 * p.x + 90 * p.z)
            for ch in 0..<3 { bytes[ch * depth.count + y * v.width + x] = UInt8(max(0, min(255, 255 * value))) }
        } }
        return dev.buffer(bytes)
    }

    struct Result { var gradients: MTLBuffer; var depth: [Float]; var pair: [UInt32]; var losses: GeometryRegularization.Losses }

    func run(_ g: InstantGSNativeGeometry, _ v: (view: InstantGSNativeGeometry.View, stats: MTLBuffer)) throws -> Result {
        let out = dev.buffer([Float](repeating: .nan, count: 12 * storage.count))
        memset(v.stats.contents(), 0, 32)
        try g.encode(storage: storage, views: [v.view], out: out)
        g.lastCommand?.waitUntilCompleted()
        return Result(gradients: out, depth: g.lastDepth!.array(Float.self, count: g.lastGrid.hs * g.lastGrid.ws),
                      pair: v.stats.array(UInt32.self, count: 8), losses: g.lastLosses()!)
    }
}

private struct SplitMix {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
}

/// Relative L2 differences of two gradient buffers: xyz, log scale, rotation, logit opacity.
private func difference(_ a: MTLBuffer, _ b: MTLBuffer, _ n: Int) -> [Double] {
    let x = a.pointer(Float.self), y = b.pointer(Float.self)
    return [0..<3, 3..<6, 6..<10, 10..<11].map { range in
        var d = 0.0, s = 0.0
        for i in 0..<n { for c in range {
            let p = Double(x[12 * i + c]), q = Double(y[12 * i + c])
            d += (p - q) * (p - q); s += q * q
        } }
        return (d / max(s, 1e-300)).squareRoot()
    }
}

private func depthDifference(_ a: [Float], _ b: [Float]) -> (relative: Double, holes: Int, worst: Float) {
    var d = 0.0, s = 0.0, holes = 0, worst: Float = 0
    for (x, y) in zip(a, b) {
        if (x > 0) != (y > 0) { holes += 1; continue }
        guard y > 0 else { continue }
        d += Double((x - y) * (x - y)); s += Double(y * y)
        worst = max(worst, abs(x - y) / y)
    }
    return ((d / max(s, 1e-300)).squareRoot(), holes, worst)
}

@Suite(.serialized)
struct InstantGSCompactGeometryTests {
    /// The same depths, bit for bit, as the kernels replaced, and the same terms in the sums of the losses and gradients: with
    /// and without a multi-view neighbour, with 32- and 64-bit tile pairs, and with tile lists too long for the bits and
    /// the room that the compact form has for a sample.
    @Test(arguments: [(540, 24_000, false, false), (540, 24_000, true, false), (540, 24_000, true, true), (360, 220_000, true, false)])
    func matchesTheKernelsItReplaces(width: Int, count: Int, pair: Bool, wide: Bool) throws {
        let scene = GeometryScene(count: count), n = scene.storage.count, height = width * 3 / 4
        let a = GeometryScene.camera(degrees: 4, width: width, height: height)
        let v = try scene.regularized(a, pair ? GeometryScene.camera(degrees: -6, width: width, height: height) : nil)
        let reference = try scene.geometry(kernels: 1), compact = try scene.geometry(kernels: 2)
        compact.wideKeys = wide
        let r = try scene.run(reference, v), c = try scene.run(compact, v)
        #expect(r.depth.filter { $0 > 0 }.count > r.depth.count / 2)
        #expect(c.depth == r.depth)
        #expect(abs(c.losses.normal - r.losses.normal) <= 1e-6 * abs(r.losses.normal))
        #expect(abs(c.losses.mvsDepth - r.losses.mvsDepth) <= 1e-6 * r.losses.mvsDepth)
        if pair {
            #expect(r.pair[0] > r.pair[1] / 5)
            #expect(c.pair[0] == r.pair[0] && c.pair[1] == r.pair[1])
        }
        // The atomic sums add their terms in any order: ten times the difference between runs of the replaced kernels, but
        // no less than 5e-6. The replaced kernels add in nearly the same order each time, so that their difference can be
        // far below what the compact form's order gives: where one large Gaussian close to the camera has a term from every
        // sample and most of the gradient's norm, up to sqrt(samples) roundings, 9e-6 of the sum for the 24,300 samples here.
        var floor = [Double](repeating: 1.2e-7, count: 4)
        for _ in 0..<3 {
            for (i, x) in difference(try scene.run(reference, v).gradients, r.gradients, n).enumerated() { floor[i] = max(floor[i], x) }
        }
        let d = difference(c.gradients, r.gradients, n)
        for (i, name) in ["xyz", "scale", "rotation", "opacity"].enumerated() {
            #expect(d[i] <= min(max(10 * floor[i], 5e-6), 1e-4), "\(name): \(d[i]) (between runs of the replaced kernels: \(floor[i]))")
        }
        print("compact against replaced, \(width) px, \(n) Gaussians, pair \(pair) \(c.pair) \(r.pair), wide \(wide): gradients \(d), floor \(floor)")
        print(compact.timingSummary().filter { $0.contains("samples:") }.joined(separator: "\n"))
    }

    /// A disc 0.1 mm thick seen from 0.65 m, as trained surfaces are made of: (distance / thickness)² is 4·10⁷, and a squared
    /// ray distance taken as a difference of two such numbers is off by several units. The depth of every sample against the
    /// 0.5 crossing in double precision, and the gradients of the depth loss against the replaced kernels' and against
    /// central differences in double precision, there as closely as the replaced kernels' own test asks: a float holds the
    /// depth to 1/1000 of the thickness, and both kernels take the slope from the search's last interval. The normal loss is
    /// left out: both kernels take the thin scale's part of its gradient as a difference that is mostly rounding for such a
    /// disc, and so differ from each other by more than the depth's gradients do.
    @Test(arguments: [(SIMD4<Float>(0.95, 0.25, 0.1, 0.05), Float(0.93)), (SIMD4(0.9, -0.1, 0.4, 0.2), 0.7)])
    func aThinGaussianKeepsItsDigits(quat: SIMD4<Float>, opacity: Float) throws {
        let mean: [Float] = [0.003, -0.002, 0.65], logScale = [log(Float(0.12)), log(Float(0.09)), log(Float(1e-4))]
        let logit = log(opacity / (1 - opacity)), rotation = [quat.x, quat.y, quat.z, quat.w]
        let scene = GeometryScene(xyz: mean, logScale: logScale, rotation: rotation, logit: [logit])
        let camera = GeometryScene.View(viewmat: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], intrinsics: [288, 288, 180, 135],
                                        width: 360, height: 270)
        let parameters = (mean + logScale + rotation + [logit]).map(Double.init)
        func crossing(_ p: [Double], _ x: Int, _ y: Int) -> (depth: Double, peak: Double) {
            Self.crossing(p, ray: SIMD3((2 * Double(x) + 1.5 - 180) / 288, (2 * Double(y) + 1.5 - 135) / 288, 1))
        }
        // Next to the contours where the crossing appears (0.5) or changes sides (0.75) it moves without bound with the
        // peak, and the depth's own rounding decides the gradient. No loss there.
        func steady(_ peak: Double) -> Bool { abs(peak - 0.5) > 0.01 && abs(peak - 0.75) > 0.01 }
        let view = try scene.regularized(camera, nil, keeps: { steady(crossing(parameters, $0, $1).peak) })
        let compact = try scene.geometry(kernels: 2, normals: 0)
        #expect(compact.regularization.depth.profile.rawValue == 1)
        let result = try scene.run(compact, view), replaced = try scene.run(try scene.geometry(kernels: 1, normals: 0), view)
        let depth = result.depth, grid = compact.lastGrid
        #expect(grid.stride == 2 && grid.offset == 1 && grid.ws == 180)
        #expect(depth == replaced.depth)
        #expect(result.losses.mvsDepth > 0)

        let weights = compact.debugBuffer("v_depth")!.array(Float.self, count: depth.count)
        var expected = [Double](repeating: 0, count: 11), checked = 0, seen = 0, weighted = 0, worst = 0.0
        for y in 0..<grid.hs { for x in 0..<grid.ws {
            let i = y * grid.ws + x, e = crossing(parameters, x, y)
            guard steady(e.peak) else {
                #expect(weights[i] == 0)
                continue
            }
            checked += 1
            guard e.peak > 0.5 else {
                #expect(!(depth[i] > 0))
                continue
            }
            seen += 1
            worst = max(worst, depth[i] > 0 ? abs(Double(depth[i]) - e.depth) : .infinity)
            guard weights[i] != 0 else { continue }
            weighted += 1
            for k in 0..<11 {
                var (a, b) = (parameters, parameters)
                a[k] += 1e-6
                b[k] -= 1e-6
                expected[k] += Double(weights[i]) * (crossing(a, x, y).depth - crossing(b, x, y).depth) / 2e-6
            }
        } }
        #expect(checked > 10_000 && seen > 500 && weighted > 400)
        #expect(worst < 5e-6)
        let between = difference(result.gradients, replaced.gradients, 1)
        #expect(between.allSatisfy { $0 < 1e-4 }, "\(between)")
        for (name, buffer) in [("compact", result.gradients), ("replaced", replaced.gradients)] {
            let got = buffer.array(Float.self, count: 12)
            let errors = [0..<3, 3..<6, 6..<10, 10..<11].map { (range: Range<Int>) -> Double in
                var off = 0.0, size = 0.0
                for k in range {
                    let d = Double(got[k]) - expected[k]
                    off += d * d
                    size += expected[k] * expected[k]
                }
                return (off / size).squareRoot()
            }
            print("thin Gaussian, \(name): \(weighted) samples with a loss, largest depth error \(worst) m, gradients against double \(errors), between the kernels \(between)")
            #expect(errors.allSatisfy { $0 < 0.01 }, "\(name): \(errors)")
        }
    }

    /// The 0.5 crossing of one Gaussian on a ray from the origin in closed form and its peak alpha, from [mean 3, log scale 3,
    /// quaternion 4, logit opacity]; not a number where it is never reached.
    private static func crossing(_ p: [Double], ray: SIMD3<Double>) -> (depth: Double, peak: Double) {
        typealias V = SIMD3<Double>
        let axes = simd_double3x3(simd_quatd(ix: p[7], iy: p[8], iz: p[9], r: p[6]).normalized), scale = V(exp(p[3]), exp(p[4]), exp(p[5]))
        let dg = (axes.transpose * ray) / scale, m = (axes.transpose * V(p[0], p[1], p[2])) / scale
        let a = simd_dot(dg, dg), at = simd_dot(m, dg) / a, miss = m - at * dg
        let peak = exp(-0.5 * simd_dot(miss, miss)) / (1 + exp(-p[10]))
        let level = peak >= 0.75 ? 0.75 : 1 - 4 * (1 - peak) * (1 - peak), u = (2 * log(peak / level) / a).squareRoot()
        return (peak >= 0.75 ? at - u : at + u, peak)
    }

    /// The kernels run in whole thread groups: they leave alone what lies behind the last Gaussian, which is another
    /// buffer's memory where a buffer ends there.
    @Test func writesNothingBehindTheLastGaussian() throws {
        let scene = GeometryScene(count: 24_010), n = scene.storage.count, spare = 256
        let v = try scene.regularized(GeometryScene.camera(degrees: 4, width: 540, height: 405),
                                      GeometryScene.camera(degrees: -6, width: 540, height: 405))
        let g = try scene.geometry(kernels: 2)
        g.reserve(gaussians: n + spare)
        _ = try scene.run(g, v)
        let set = ["index": 4, "draws": 24, "nearest": 4, "frames": 48, "boxes": 12, "counts": 4]
        let sizes = set.merging(set.map { ("nb_" + $0, $1) }) { a, _ in a }.merging(["normals": 6, "depth_keys": 4, "sums": 88]) { a, _ in a }
        for (name, bytes) in sizes {
            let b = try #require(g.debugBuffer(name))
            #expect(b.length == (n + spare) * bytes)
            memset(b.contents() + n * bytes, 0xAB, spare * bytes)
        }
        _ = try scene.run(g, v)
        for (name, bytes) in sizes {
            let tail = UnsafeRawBufferPointer(start: g.debugBuffer(name)!.contents() + n * bytes, count: spare * bytes)
            #expect(tail.allSatisfy { $0 == 0xAB }, "\(name)")
        }
    }

    /// The draws of a training grow, so its views change from one form to the other: the second form gives what it gives
    /// on its own and does not keep the first one's work buffers.
    @Test func theFormsShareNoWorkBuffers() throws {
        let scene = GeometryScene(count: 24_000)
        let small = try scene.regularized(GeometryScene.camera(degrees: 4, width: 180, height: 135), nil)
        let large = try scene.regularized(GeometryScene.camera(degrees: 4, width: 540, height: 405), nil)
        let both = try scene.geometry(kernels: 2), alone = try scene.geometry(kernels: 2)
        _ = try scene.run(both, small)
        let first = Set(both.allocatedBytes.work.map(\.name))
        let r = try scene.run(both, large), own = try scene.run(alone, large)
        #expect(r.depth == own.depth)
        #expect(abs(r.losses.normal - own.losses.normal) <= 1e-6 * abs(own.losses.normal))
        #expect(first.contains("v_conics"))
        #expect(Set(both.allocatedBytes.work.map(\.name)) == Set(alone.allocatedBytes.work.map(\.name)))
        // And back.
        let back = try scene.run(both, small)
        #expect(back.depth == (try scene.run(try scene.geometry(kernels: 1), small)).depth)
    }
}

/// GPU times and differences on a trained model: GEO_BENCH=<file of bench.py>[,<views>[,<kernel level>...]].
@Suite(.serialized)
struct InstantGSCompactGeometryBench {
    @Test(.enabled(if: ProcessInfo.processInfo.environment["GEO_BENCH"] != nil))
    func onATrainedModel() throws {
        let arguments = ProcessInfo.processInfo.environment["GEO_BENCH"]!.split(separator: ",").map(String.init)
        let data = try Data(contentsOf: URL(fileURLWithPath: arguments[0]))
        let views = arguments.count > 1 ? Int(arguments[1])! : 4
        var at = 0
        func floats(_ count: Int) -> [Float] {
            defer { at += 4 * count }
            return data.withUnsafeBytes { raw in (0..<count).map { raw.loadUnaligned(fromByteOffset: at + 4 * $0, as: Float.self) } }
        }
        let head = floats(2).map { Int($0.bitPattern) }, n = head[0]
        let scene = GeometryScene(xyz: floats(3 * n), logScale: floats(3 * n), rotation: floats(4 * n), logit: floats(n))
        let cameras = (0..<head[1]).map { _ in floats(22) }
        let level = arguments.count > 2 ? Int(arguments[2])! : 2
        for width in [1054, 527] {
            func view(_ c: [Float]) -> GeometryScene.View {
                let s = Float(width) / c[20], h = Int((c[21] * s).rounded())
                return .init(viewmat: Array(c[0..<16]), intrinsics: [c[16] * s, c[17] * s, Float(width) / 2, Float(h) / 2], width: width, height: h)
            }
            let every = max(1, cameras.count / views)
            let cases = try (0..<views).map { i in
                let k = min(i * every, cameras.count - 9)
                return try scene.regularized(view(cameras[k]), width > 1000 ? view(cameras[k + 8]) : nil)
            }
            let old = try scene.geometry(kernels: 1), new = try scene.geometry(kernels: level)
            let oldStages = try scene.geometry(kernels: 1, profile: 2), newStages = try scene.geometry(kernels: level, profile: 2)
            var worst = [Double](repeating: 0, count: 4), floor = worst, depth = (0.0, 0, Float(0)), used = 0, valid = 0
            for v in cases {
                let r = try scene.run(old, v), b = try scene.run(old, v), c = try scene.run(new, v)
                let d = difference(c.gradients, r.gradients, n), f = difference(b.gradients, r.gradients, n), e = depthDifference(c.depth, r.depth)
                for i in 0..<4 { worst[i] = max(worst[i], d[i]); floor[i] = max(floor[i], f[i]) }
                depth = (max(depth.0, e.relative), depth.1 + e.holes, max(depth.2, e.worst))
                used += Int(c.pair[0]); valid += Int(c.pair[1])
                print("  pair samples used \(r.pair[0]) \(c.pair[0]) of \(r.pair[1]) \(c.pair[1]); normal \(r.losses.normal) \(c.losses.normal) MVS \(r.losses.mvsDepth) \(c.losses.mvsDepth)")
            }
            let (t0, t1) = (old.gpuSeconds, new.gpuSeconds)
            var times: [(Double, Double)] = []
            for _ in 0..<6 { for v in cases {
                var t: [Double] = []
                for g in [old, new] {
                    let before = g.gpuSeconds
                    _ = try scene.run(g, v)
                    let after = g.gpuSeconds
                    t.append(after.count + after.rest - before.count - before.rest)
                }
                times.append((t[0], t[1]))
                _ = try scene.run(oldStages, v)
                _ = try scene.run(newStages, v)
            } }
            _ = (t0, t1)
            func median(_ x: [Double]) -> Double { x.sorted()[x.count / 2] }
            print(String(format: "BENCH %d px: GPU ms per view old %.3f new %.3f (medians of %d); gradients rel %@ (floor %@), depth rel %.1e, holes %d, worst %.1e",
                         width, 1000 * median(times.map(\.0)), 1000 * median(times.map(\.1)), times.count,
                         worst.map { String(format: "%.1e", $0) }.joined(separator: " "),
                         floor.map { String(format: "%.1e", $0) }.joined(separator: " "), depth.0, depth.1, depth.2))
            print(oldStages.timingSummary().filter { $0.contains("stages") }.joined(separator: "\n"))
            print(newStages.timingSummary().filter { $0.contains("stages") || $0.contains("samples:") }.joined(separator: "\n"))
        }
    }
}
