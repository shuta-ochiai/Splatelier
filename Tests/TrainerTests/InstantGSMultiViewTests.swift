// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The multi-view photo and cycle terms (igs_multiview.metal, InstantGSMultiView.swift) on a textured plane whose depth
// is known in closed form: the kernel's gradients against finite differences, its minimum at the true surface, the
// occlusion test, the choice of neighbours, and the whole native path moving a displaced sheet of Gaussians back.

import Foundation
import Metal
import Testing
import simd
@testable import Trainer

/// A tilted plane through (0, 0, 3) with a smooth texture, seen by a camera at the origin and one 10° to its side.
private struct PlaneScene {
    let width: Int, height: Int, focal: Float
    let normal = simd_normalize(SIMD3<Float>(0.2, -0.15, -1))
    let centre = SIMD3<Float>(0, 0, 3)
    var intrinsics: [Float] { [focal, focal, Float(width) / 2, Float(height) / 2] }

    /// Row-major world-to-camera of a camera on the circle of radius 3 around `centre`, looking at it.
    static func viewmat(degrees: Float) -> [Float] {
        let a = degrees * .pi / 180, c = cos(a), s = sin(a)
        // The camera's axes in the world: x (c, 0, s), z (-s, 0, c); its centre = (0, 0, 3) - 3 z.
        let position = SIMD3<Float>(3 * s, 0, 3 - 3 * c)
        let rows: [SIMD3<Float>] = [SIMD3(c, 0, s), SIMD3(0, 1, 0), SIMD3(-s, 0, c)]
        var m: [Float] = []
        for r in rows { m += [r.x, r.y, r.z, -simd_dot(r, position)] }
        return m + [0, 0, 0, 1]
    }

    func texture(_ p: SIMD3<Float>) -> Float {
        0.5 + 0.16 * sin(27 * p.x + 9 * p.y) + 0.14 * sin(23 * p.y - 12 * p.x + 1) + 0.1 * sin(17 * p.x + 19 * p.y + 2)
    }

    /// The depth of the plane, moved by `offset` along its normal, at a pixel's continuous coordinates in a view; and
    /// the world point there.
    func surface(_ m: [Float], x: Float, y: Float, offset: Float = 0) -> (depth: Float, point: SIMD3<Float>) {
        let d = SIMD3<Float>((x - Float(width) / 2) / focal, (y - Float(height) / 2) / focal, 1)
        let rows = (0..<3).map { SIMD3<Float>(m[4 * $0], m[4 * $0 + 1], m[4 * $0 + 2]) }
        let t = SIMD3<Float>(m[3], m[7], m[11])
        let ray = rows[0] * d.x + rows[1] * d.y + rows[2] * d.z
        let position = -(rows[0] * t.x + rows[1] * t.y + rows[2] * t.z)
        let depth = simd_dot(normal, centre + normal * offset - position) / simd_dot(normal, ray)
        return (depth, position + ray * depth)
    }

    func image(_ m: [Float]) -> [Float] {
        (0..<height).flatMap { y in (0..<width).map { x in
            texture(surface(m, x: Float(x) + 0.5, y: Float(y) + 0.5).point) } }
    }

    func depths(_ m: [Float], stride s: Int, scale: Float = 1) -> [Float] {
        (0..<height / s).flatMap { i in (0..<width / s).map { j in
            scale * surface(m, x: Float(j * s + s / 2) + 0.5, y: Float(i * s + s / 2) + 0.5).depth } }
    }

    /// The plane's normal in a view's axes.
    func cameraNormal(_ m: [Float]) -> SIMD3<Float> {
        SIMD3((0..<3).map { m[4 * $0] * normal.x + m[4 * $0 + 1] * normal.y + m[4 * $0 + 2] * normal.z })
    }
}

/// igs_mv_pair on given depths and normals.
private final class PairRun {
    let dev = InstantGSDevice.shared
    let scene = PlaneScene(width: 160, height: 120, focal: 150)
    let stride = 4
    let ref = PlaneScene.viewmat(degrees: 0), nb = PlaneScene.viewmat(degrees: 10)
    let gray: MTLBuffer, nbGray: MTLBuffer
    var neighbourScale: Float = 1
    var config = InstantGSMultiViewConfig()

    init() {
        gray = dev.buffer(scene.image(ref).map { Float16($0) })
        nbGray = dev.buffer(scene.image(nb).map { Float16($0) })
        config.patchRadius = 4
        config.patchStep = 2
    }

    struct Result {
        var grads: [Float]
        var used: Int, valid: Int
        var photo: Float, cycle: Float, plainPhoto: Float
    }

    func callAsFunction(depth: [Float], normals: [SIMD3<Float>]) throws -> Result {
        let W = scene.width, H = scene.height, s = stride, ws = W / s
        var map = [Float](repeating: 0, count: 3 * W * H)
        for i in 0..<H / s { for j in 0..<ws {
            let p = (i * s + s / 2) * W + j * s + s / 2
            for c in 0..<3 { map[3 * p + c] = normals[i * ws + j][c] }
        } }
        let view = InstantGSNativeGeometry.View(viewmat: ref, intrinsics: scene.intrinsics, width: W, height: H, mvs: nil)
        let stats = dev.buffer([UInt32](repeating: 0, count: 8))
        let pair = InstantGSNativeGeometry.Pair(viewmat: nb, intrinsics: scene.intrinsics, width: W, height: H,
                                                photo: (gray, 0), neighbourPhoto: (nbGray, 0), stats: (stats, 0),
                                                config: config)
        let grads = dev.buffer([Float](repeating: 0, count: 8 * depth.count))
        let cb = dev.queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
        e.setParams(InstantGSNativeGeometry.pairParams(view, pair, stride: s, neighbourStride: s, weight: 1), index: 0)
        for (i, b) in [dev.buffer(depth), dev.buffer(map), dev.buffer(scene.depths(nb, stride: s, scale: neighbourScale)),
                       gray, nbGray, grads, stats].enumerated() {
            e.setBuffer(b, offset: 0, index: 1 + i)
        }
        e.setComputePipelineState(try dev.pipeline("igs_mv_pair"))
        e.dispatchThreads(MTLSize(width: ws, height: H / s, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        e.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        let u = stats.contents().assumingMemoryBound(to: UInt32.self), f = stats.contents().assumingMemoryBound(to: Float.self)
        return Result(grads: Array(UnsafeBufferPointer(start: grads.contents().assumingMemoryBound(to: Float.self),
                                                       count: 8 * depth.count)),
                      used: Int(u[0]), valid: Int(u[1]), photo: f[2], cycle: f[3], plainPhoto: f[4])
    }
}

/// One at a time: they share the GPU device.
@Suite(.serialized, .instantGSDevice)
struct InstantGSMultiViewTests {
    @Test
    func theTrueSurfaceIsTheMinimum() throws {
        let run = PairRun(), n = run.scene.cameraNormal(run.ref)
        let truth = run.scene.depths(run.ref, stride: run.stride)
        let normals = [SIMD3<Float>](repeating: n, count: truth.count)
        let at = try run(depth: truth, normals: normals)
        #expect(at.valid == truth.count)
        #expect(Double(at.used) > 0.5 * Double(truth.count))
        #expect(at.plainPhoto / Float(at.used) < 0.004)
        #expect(at.cycle / Float(at.used) < 0.01)
        // Too deep: the photo term's gradient is positive (descent brings the depth back); too near: negative.
        for (scale, sign) in [(Float(1.01), Float(1)), (0.99, -1)] {
            let off = try run(depth: truth.map { $0 * scale }, normals: normals)
            let used = (0..<truth.count).filter { off.grads[8 * $0] > 0 }
            #expect(used.count > truth.count / 2)
            #expect(off.plainPhoto / Float(off.used) > 3 * at.plainPhoto / Float(at.used))
            for column in [1, 5] {
                let right = used.filter { off.grads[8 * $0 + column] * sign > 0 }.count
                #expect(Double(right) > 0.95 * Double(used.count), "column \(column), scale \(scale)")
            }
        }
    }

    @Test
    func gradientsMatchFiniteDifferences() throws {
        let run = PairRun()
        let truth = run.scene.depths(run.ref, stride: run.stride)
        // A depth 0.8 % off and a normal 10° off the plane's.
        let n = simd_normalize(run.scene.cameraNormal(run.ref) + SIMD3<Float>(0.13, 0.11, 0))
        let normals = [SIMD3<Float>](repeating: n, count: truth.count)
        let ws = run.scene.width / run.stride
        func single(_ i: Int, _ t: Float, _ n: SIMD3<Float>) throws -> (photo: Float, error: Float, grads: [Float]) {
            // The other samples have no depth, so the sums are this sample's.
            var depth = [Float](repeating: 0, count: truth.count), normal = normals
            depth[i] = t
            normal[i] = n
            let r = try run(depth: depth, normals: normal)
            #expect(r.used == 1)
            let g = Array(r.grads[8 * i ..< 8 * i + 8])
            return (r.plainPhoto, -log(g[0]), g)
        }
        var worst: (t: Float, n: Float, cycle: Float) = (0, 0, 0)
        for (row, column) in [(8, 12), (9, 20), (12, 15), (14, 25), (16, 18), (18, 22), (20, 14), (15, 20)] {
            let i = row * ws + column, t = truth[i] * 1.008
            let at = try single(i, t, n), w = at.grads[0]
            let h: Float = 2e-3
            let up = try single(i, t + h, n), down = try single(i, t - h, n)
            let dt = (up.photo - down.photo) / (2 * h), dc = (up.error - down.error) / (2 * h)
            worst.t = max(worst.t, abs(at.grads[1] / w - dt) / abs(dt))
            worst.cycle = max(worst.cycle, abs(at.grads[5] / w - dc) / abs(dc))
            var difference = SIMD3<Float>(), analytic = SIMD3<Float>()
            for c in 0..<3 {
                var e = SIMD3<Float>()
                e[c] = 0.02
                difference[c] = (try single(i, t, n + e).photo - single(i, t, n - e).photo) / 0.04
                analytic[c] = at.grads[2 + c] / w
            }
            worst.n = max(worst.n, simd_length(analytic - difference) / simd_length(difference))
        }
        #expect(worst.t < 0.03, "photo by depth: \(worst.t)")
        #expect(worst.n < 0.04, "photo by normal: \(worst.n)")
        #expect(worst.cycle < 0.02, "cycle by depth: \(worst.cycle)")
    }

    @Test
    func hiddenSamplesAreLeftOut() throws {
        let run = PairRun()
        // The neighbour sees something 20 % nearer.
        run.neighbourScale = 0.8
        let truth = run.scene.depths(run.ref, stride: run.stride)
        let n = run.scene.cameraNormal(run.ref)
        let r = try run(depth: truth, normals: [SIMD3<Float>](repeating: n, count: truth.count))
        #expect(r.valid == truth.count)
        #expect(r.used == 0)
        #expect(r.grads.allSatisfy { $0 == 0 })
    }

    @Test
    func neighboursHaveABaselineAndTheSameView() {
        func camera(_ degrees: Float) -> InstantGSCamera {
            let m = PlaneScene.viewmat(degrees: degrees)
            var world = [Float](repeating: 0, count: 16)
            for r in 0..<4 { for c in 0..<4 { world[4 * c + r] = m[4 * r + c] } }
            let a = degrees * .pi / 180
            return InstantGSCamera(worldView: world, center: SIMD3(3 * sin(a), 0, 3 - 3 * cos(a)),
                                   viewRotation: [Float](repeating: 0, count: 9), tanFovX: 0.5, tanFovY: 0.4, width: 100,
                                   height: 80)
        }
        var points: [Float] = []
        for y in 0..<20 { for x in 0..<20 { points += [0.05 * Float(x) - 0.5, 0.05 * Float(y) - 0.5, 3] } }
        let lists = InstantGSMultiView.neighbourList(cameras: [0, 1, 4, 10, 20, 70].map(camera), points: points, count: 3)
        // 1° has no baseline and 70° another side; of the rest the one at about 10° is best.
        #expect(lists[0].first == 3)
        #expect(Set(lists[0]) == [2, 3, 4])
        #expect(lists[5].isEmpty)
    }

    /// A sheet of Gaussians along the textured plane, moved by `offset` along its normal, seen by two cameras.
    private final class Sheet {
        let scene = PlaneScene(width: 240, height: 176, focal: 225), dev = InstantGSDevice.shared
        let side: SIMD3<Float>, up: SIMD3<Float>
        let positions: [SIMD3<Float>]
        let storage: InstantGSStorage
        let native: InstantGSNativeGeometry
        let views = [Float(0), 10].map { PlaneScene.viewmat(degrees: $0) }
        let photos: [MTLBuffer]
        let out: MTLBuffer

        /// The samples are `stride` pixels apart.
        let stride: Int

        /// `tilt`: every Gaussian turned about `side` by this angle (rad), in place.
        init(offset: Float, tilt: Float = 0, stride: Int = 4) throws {
            self.stride = stride
            side = simd_normalize(simd_cross(SIMD3<Float>(0, 1, 0), scene.normal))
            up = simd_cross(scene.normal, side)
            let spacing: Float = 0.05
            var p: [SIMD3<Float>] = []
            for y in -28...28 { for x in -36...36 {
                p.append(scene.centre + side * (Float(x) * spacing) + up * (Float(y) * spacing) + scene.normal * offset)
            } }
            positions = p
            storage = InstantGSStorage(capacity: p.count, count: p.count, structure: false, densification: false, probes: false)
            let q = simd_quatf(angle: tilt, axis: side) * simd_quatf(simd_float3x3(columns: (side, up, simd_cross(side, up))))
            for i in p.indices {
                for c in 0..<3 {
                    storage.xyz.pointer(Float.self)[3 * i + c] = p[i][c]
                    storage.scale.pointer(Float.self)[3 * i + c] = log([Float(0.04), 0.04, 0.004][c])
                }
                for (c, v) in [q.real, q.imag.x, q.imag.y, q.imag.z].enumerated() {
                    storage.rotation.pointer(Float.self)[4 * i + c] = v
                }
                storage.opacity.pointer(Float.self)[i] = 4
            }
            var regularization = GeometryRegularization()
            regularization.normalWeight = 0
            regularization.mvsDepthWeight = 0
            regularization.sampleWidth = scene.width / stride
            regularization.every = 1
            native = try InstantGSNativeGeometry(regularization: regularization, depthMaps: [:], tileSize: 16)
            let scene = scene, dev = dev
            photos = views.map { m in
                let bytes = scene.image(m).map { UInt8(max(0, min(255, (255 * $0).rounded()))) }
                return dev.buffer(bytes + bytes + bytes)
            }
            out = dev.buffer([Float](repeating: 0, count: 12 * p.count))
        }

        /// The terms and their gradients (`out`) of view `a` against the other one; igs_mv_pair's sums.
        func encode(_ a: Int, _ config: InstantGSMultiViewConfig = .init()) throws -> (used: UInt32, photo: Float) {
            let stats = dev.buffer([UInt32](repeating: 0, count: 8)), b = 1 - a
            var view = InstantGSNativeGeometry.View(viewmat: views[a], intrinsics: scene.intrinsics, width: scene.width,
                                                    height: scene.height, mvs: nil)
            view.pair = InstantGSNativeGeometry.Pair(
                viewmat: views[b], intrinsics: scene.intrinsics, width: scene.width, height: scene.height,
                photo: (photos[a], 0), neighbourPhoto: (photos[b], 0), stats: (stats, 0), config: config)
            try native.encode(storage: storage, views: [view], out: out)
            native.lastCommand?.waitUntilCompleted()
            let used = stats.pointer(UInt32.self)[0]
            return (used, stats.pointer(Float.self)[4] / Float(max(used, 1)))
        }
        var samples: Int { (scene.width / stride) * (scene.height / stride) }
        func pairSamples() -> [Float] {
            Array(UnsafeBufferPointer(start: native.lastPairSamples!.pointer(Float.self), count: 8 * samples))
        }
    }

    /// The photo term's gradient with respect to the Gaussians' parameters, through the surface depth and the composited
    /// normal, against differences of the term with the samples' weights held: from either camera, with the samples
    /// apart and at every pixel (other kernels). The discs lie almost flat in the sheet: at 6° they overlap like shingles,
    /// the surface depth jumps between them as they move, and no gradient at a point has those jumps.
    @Test(arguments: [(0, 4), (1, 4), (0, 1), (1, 1)])
    func theWholeChainMatchesFiniteDifferences(reference: Int, stride: Int) throws {
        // 0.3 % behind the plane, every disc turned by 1°.
        let sheet = try Sheet(offset: -0.009, tilt: 0.02, stride: stride), n = sheet.positions.count, storage = sheet.storage
        var config = InstantGSMultiViewConfig()
        config.photoWeight = 1
        config.cycleWeight = 0
        // Wider than the default patch, which hardly feels a turned normal: there the term changes by 1e-4 per radian,
        // and the differences scatter by a third of that with their step.
        config.patchRadius = 4
        config.patchStep = 2
        let used = try sheet.encode(reference, config).used
        #expect(Int(used) > sheet.samples / 4)
        let at = sheet.pairSamples(), g = Array(UnsafeBufferPointer(start: sheet.out.pointer(Float.self), count: 12 * n))
        /// Differences along a direction of the parameters, the same for every Gaussian: a buffer, its values per
        /// Gaussian and `g`'s first column.
        func compare(_ what: String, _ buffer: MTLBuffer, _ width: Int, _ column: Int, _ direction: [Float], h: Float) throws {
            let start = Array(UnsafeBufferPointer(start: buffer.pointer(Float.self), count: width * n))
            var terms: [[Float]] = [], analytic: Float = 0, difference: Float = 0, lost = 0
            for i in 0..<n { for (c, d) in direction.enumerated() { analytic += g[12 * i + column + c] * d } }
            for sign in [Float(1), -1] {
                for i in 0..<n { for (c, d) in direction.enumerated() {
                    buffer.pointer(Float.self)[width * i + c] = start[width * i + c] + sign * h * d
                } }
                _ = try sheet.encode(reference, config)
                terms.append(sheet.pairSamples())
            }
            for i in start.indices { buffer.pointer(Float.self)[i] = start[i] }
            for i in 0..<sheet.samples where at[8 * i] > 0 {
                guard terms[0][8 * i] > 0, terms[1][8 * i] > 0 else { lost += 1; continue }
                difference += at[8 * i] * (terms[0][8 * i + 6] - terms[1][8 * i + 6]) / (2 * h) / Float(used)
            }
            #expect(lost < Int(used) / 50)
            #expect(abs(analytic - difference) < 0.05 * abs(difference), "\(what): \(analytic) against \(difference)")
        }
        let normal = sheet.scene.normal, r = storage.rotation.pointer(Float.self)
        try compare("moved along the normal", storage.xyz, 3, 0, [normal.x, normal.y, normal.z], h: 5e-4)
        try compare("thickened", storage.scale, 3, 3, [0, 0, 1], h: 2e-2)
        // Every Gaussian about `side`, in place: the composited normal turns.
        let turned = (simd_quatf(real: 0, imag: sheet.side * 0.5) * simd_quatf(ix: r[1], iy: r[2], iz: r[3], r: r[0])).vector
        try compare("turned", storage.rotation, 4, 6, [turned.w, turned.x, turned.y, turned.z], h: 5e-3)
    }

    /// A sheet of Gaussians 2 % behind the textured plane, with no other loss than the multi-view terms: descent on the
    /// positions through the surface depth's and the composite's backward brings it back to the plane. The cycle term
    /// holds the neighbour's depth, so near the plane it resists every move of the sheet, and the sheet stops earlier.
    /// With the app's weight (0.005) it may stop up to 5 mm away.
    @Test(arguments: [(Float(0), Float(0.001)), (0.005, 0.005)])
    func aDisplacedSheetMovesBackToThePlane(cycleWeight: Float, reach: Float) throws {
        let sheet = try Sheet(offset: -0.06)
        var config = InstantGSMultiViewConfig()
        config.cycleWeight = cycleWeight
        let scene = sheet.scene, positions = sheet.positions, storage = sheet.storage, native = sheet.native
        /// The mean distance to the plane of the Gaussians both cameras see well.
        func distance() -> Float {
            var sum: Float = 0, count: Float = 0
            for (i, p0) in positions.enumerated() where simd_length(p0 - scene.centre) < 0.8 {
                let x = storage.xyz.pointer(Float.self)
                sum += simd_dot(SIMD3(x[3 * i], x[3 * i + 1], x[3 * i + 2]) - scene.centre, scene.normal)
                count += 1
            }
            return sum / count
        }
        #expect(abs(distance() + 0.06) < 1e-3)
        /// The rendered surface of a view against the plane: the median depth error (m) of the samples in the middle.
        /// The surface lies in front of the Gaussians' centres (where the transmittance reaches one half), so the
        /// centres stay behind the plane when it is right.
        func depthError(_ m: [Float]) -> Float {
            let s = scene.width / 60, ws = scene.width / s, hs = scene.height / s
            let depth = native.lastDepth!.pointer(Float.self), truth = scene.depths(m, stride: s)
            var errors: [Float] = []
            for i in hs / 4 ..< 3 * hs / 4 { for j in ws / 4 ..< 3 * ws / 4 where depth[i * ws + j] > 0 {
                errors.append(depth[i * ws + j] - truth[i * ws + j])
            } }
            #expect(errors.count > hs * ws / 5)
            return errors.sorted()[errors.count / 2]
        }
        var first: Float = 0, last: Float = 0, before: Float = 0, after: Float = 0
        for step in 0..<120 {
            let a = step % 2
            let (used, loss) = try sheet.encode(a, config)
            #expect(used > 500)
            if step == 0 { first = loss; before = depthError(sheet.views[a]) }
            last = loss
            after = depthError(sheet.views[a])
            // Steps of a fixed length along the sheet's mean gradient, as the sheet moves as one.
            var mean = SIMD3<Float>()
            let g = sheet.out.pointer(Float.self)
            for i in positions.indices { mean += SIMD3(g[12 * i], g[12 * i + 1], g[12 * i + 2]) }
            let along = simd_dot(mean, scene.normal)
            let move = scene.normal * (-along.signum() * 0.002 * (step < 60 ? 1 : 0.25))
            let x = storage.xyz.pointer(Float.self)
            for i in positions.indices { for c in 0..<3 { x[3 * i + c] += move[c] } }
        }
        #expect(last < 0.2 * first, "1 - NCC \(first) -> \(last)")
        #expect(before > 0.04, "the surface starts \(before) m behind the plane")
        #expect(abs(after) < reach, "the surface ends \(after) m from the plane, the centres \(distance()) m")
    }
}

private extension Float {
    func signum() -> Float { self > 0 ? 1 : self < 0 ? -1 : 0 }
}
