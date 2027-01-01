// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Checks of the InstantGS app variant's kernels, run on request during a training (diagnostics, not upstream).
import Foundation
import Metal
import MLX

// MARK: check of the free-space term's float gradient

/// The check of the float alpha pass (igs_variant_alpha_backward, `InstantGSVariantAlphaPass`) on the draws of one
/// training.
public final class InstantGSVariantAlphaCheck {
    let device: InstantGSDevice
    /// IGS_VARIANT_ALPHA_CHECK=<iteration>[,<iteration>...]: the term's float gradient against central differences of
    /// a host re-evaluation of its loss on the draw's first view (reported on the next draw).
    let alphaCheckIterations: Set<Int> = Set((ProcessInfo.processInfo.environment["IGS_VARIANT_ALPHA_CHECK"] ?? "")
        .split(separator: ",").compactMap { Int($0) })
    var pendingAlphaCheck: AlphaCheck?
    /// The check's own pass sums the free-space term into this scratch buffer, so the run's log stays the run's.
    private lazy var checkSums = device.device.makeBuffer(length: 64, options: .storageModeShared)!

    public init(device: InstantGSDevice = .shared) { self.device = device }

    /// The report line of the check an earlier draw left, once; nil: none waits.
    func pendingLine() -> String? {
        guard let check = pendingAlphaCheck else { return nil }
        pendingAlphaCheck = nil
        return runAlphaCheck(check)
    }

    /// After a draw's float alpha pass (of `freeSpace`), on the iterations asked for.
    func encode(_ cb: MTLCommandBuffer, _ c: InstantGSDrawContext, forward f: InstantGSForwardBuffers,
                freeSpace: InstantGSFreeSpace.Inputs) throws {
        guard alphaCheckIterations.contains(c.iteration) else { return }
        // The check's own pass over the first view's tiles, into zeroed copies of the gradient buffers.
        let P = c.points
        let check = AlphaCheck(iteration: c.iteration)
        let rec = device.device.makeBuffer(length: P * 32, options: .storageModeShared)!
        let opac = device.device.makeBuffer(length: P * 4, options: .storageModeShared)!
        memset(rec.contents(), 0, rec.length)
        memset(opac.contents(), 0, opac.length)
        // Its sums into a scratch buffer, so the run's log stays the run's.
        var checkSpace = freeSpace
        checkSpace.sums = checkSums; checkSpace.sumsOffset = 0
        try InstantGSVariantAlphaPass.encode(device: device, cb, c, forward: f, freeSpace: checkSpace, projected: rec,
                                             opacityGrads: opac, groups: f.tilesPerImage)
        check.buffers["record"] = rec
        check.buffers["opacity"] = opac
        encodeAlphaCheckCopies(cb, c, forward: f, check: check, freeSpace: freeSpace)
        pendingAlphaCheck = check
    }

    /// What the alpha check copies out of a draw (`IGS_VARIANT_ALPHA_CHECK=<iteration>`): the first view's forward
    /// state (tile ranges, contributor counts and words, pair list, splat records), and the gradients of the check's
    /// own pass over its tiles.
    final class AlphaCheck {
        let iteration: Int
        var commandBuffer: MTLCommandBuffer?
        var buffers: [String: MTLBuffer] = [:]
        var W = 0, H = 0, P = 0, tilesPerImage = 0, horizontalBlocks = 0
        /// The free-space term's first view: its map (words of FreeSpaceView), cotangent, margins and pinhole.
        var freeSpace: (view: [UInt32], cotangent: Float, marginAbs: Float, marginRel: Float, fx: Float, fy: Float)?
        init(iteration: Int) { self.iteration = iteration }
    }

    func encodeAlphaCheckCopies(_ cb: MTLCommandBuffer, _ c: InstantGSDrawContext, forward f: InstantGSForwardBuffers,
                                check: AlphaCheck, freeSpace fs: InstantGSFreeSpace.Inputs) {
        let W = c.width, H = c.height, P = c.points
        func copy(_ name: String, _ src: MTLBuffer, bytes: Int) {
            let n = Swift.min(bytes, src.length)
            let dst = device.device.makeBuffer(length: Swift.max(16, n), options: .storageModeShared)!
            let blit = cb.makeBlitCommandEncoder()!
            blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: n)
            blit.endEncoding()
            check.buffers[name] = dst
        }
        copy("ranges", f.ranges, bytes: f.tilesPerImage * 8)
        copy("max_contrib", f.maxContrib, bytes: f.tilesPerImage * 4)
        copy("point_list", f.pointList, bytes: f.pointList.length)
        copy("n_contrib", c.nContrib, bytes: 2 * W * ((H + 1) / 2) * 4)
        copy("mco", f.means2DConicOpacity, bytes: P * 16)
        copy("rgbo", f.rgbOpacity, bytes: P * 8)
        copy("fs_splats", fs.splats, bytes: P * 48)
        copy("fs_depth", fs.depth, bytes: fs.depth.length)
        check.freeSpace = (Array(fs.views.prefix(8)), fs.cotangent, fs.marginAbs, fs.marginRel, fs.fx, fs.fy)
        check.W = W; check.H = H; check.P = P
        check.tilesPerImage = f.tilesPerImage; check.horizontalBlocks = f.horizontalBlocks
        check.commandBuffer = cb
    }

    /// The check: for a few splats of the first view (the largest opacity gradients and some at lower ranks), the float
    /// pass's dL/d(log2 opacity, mean x, mean y, conic a, b, c) against central differences of the term's loss
    /// u · Σ_px F over the tiles the splat is in, re-evaluated in Double from the same packed records and the same
    /// splat lists (each pixel's splats up to its last contributor, power ≥ −8 at the unperturbed parameters; the
    /// floating test on the kernel's per-splat data).
    func runAlphaCheck(_ check: AlphaCheck) -> String {
        check.commandBuffer?.waitUntilCompleted()
        let W = check.W, H = check.H, P = check.P, tiles = check.tilesPerImage, tx = check.horizontalBlocks
        let ranges = check.buffers["ranges"]!.array(UInt32.self, count: 2 * tiles)
        let maxContrib = check.buffers["max_contrib"]!.array(UInt32.self, count: tiles)
        let pointCount = check.buffers["point_list"]!.length / 4
        let points = check.buffers["point_list"]!.array(UInt32.self, count: pointCount)
        let px2 = W * ((H + 1) / 2)
        let words = check.buffers["n_contrib"]!.array(UInt32.self, count: 2 * px2)
        let mco = check.buffers["mco"]!.contents()
        let rgbo = check.buffers["rgbo"]!.contents()
        let pgs = Double(InstantGSRasterizer.pixelGradientScale(H * W))
        // Each pixel's test depth and margin, the splats' (A, b, z range), u = dL/dF per pixel.
        var testDepth = [Float](repeating: 0, count: W * H)
        var fsSplats: [SIMD4<Float>] = []
        var fsU = 0.0, fsMarginAbs: Float = 0, fsMarginRel: Float = 0, fsFx: Float = 1, fsFy: Float = 1
        if let fs = check.freeSpace, fs.view[3] != 0 {
            let depth = check.buffers["fs_depth"]!.array(Float.self, count: check.buffers["fs_depth"]!.length / 4)
            let off = Int(fs.view[0]), mw = Int(fs.view[1]), mh = Int(fs.view[2])
            let mfx = Float(bitPattern: fs.view[4]), mfy = Float(bitPattern: fs.view[5])
            let mcx = Float(bitPattern: fs.view[6]), mcy = Float(bitPattern: fs.view[7])
            for y in 0..<H {
                for x in 0..<W {
                    let ru = (Float(x) + 0.5 - 0.5 * Float(W)) / fs.fx, rv = (Float(y) + 0.5 - 0.5 * Float(H)) / fs.fy
                    let mu = (ru * mfx + mcx).rounded(.down), mv = (rv * mfy + mcy).rounded(.down)
                    if mu >= 0, mv >= 0, mu < Float(mw), mv < Float(mh) {
                        testDepth[y * W + x] = Swift.max(depth[off + Int(mv) * mw + Int(mu)], 0)
                    }
                }
            }
            fsSplats = check.buffers["fs_splats"]!.array(SIMD4<Float>.self, count: 3 * P)
            fsU = Double(fs.cotangent) / pgs
            fsMarginAbs = fs.marginAbs; fsMarginRel = fs.marginRel; fsFx = fs.fx; fsFy = fs.fy
        }
        func floating(_ g: Int, x: Int, y: Int) -> Bool {
            let D = testDepth[y * W + x]
            guard D > 0, !fsSplats.isEmpty else { return false }
            let c = fsSplats[3 * g], d = fsSplats[3 * g + 1], e = fsSplats[3 * g + 2]
            let ru = (Float(x) + 0.5 - 0.5 * Float(W)) / fsFx, rv = (Float(y) + 0.5 - 0.5 * Float(H)) / fsFy
            let rar = ru * (c.x * ru + 2 * (c.y * rv + c.z)) + rv * (c.w * rv + 2 * d.x) + d.y
            let rb = ru * d.z + rv * d.w + e.x
            let t = rar > 0 ? Swift.min(Swift.max(rb / rar, e.y), e.z) : e.y
            return D - t >= Swift.max(fsMarginAbs, fsMarginRel * D)
        }
        let record = check.buffers["record"]!.array(Float.self, count: P * 8)
        let opacityGrad = check.buffers["opacity"]!.array(Float.self, count: P)
        // Splat g's parameters: mean x, y, prepared conic (c_x, c_y, c_z), log2 opacity.
        func params(_ g: Int) -> [Double] {
            let base = mco.advanced(by: 16 * g)
            let x = base.load(as: Float.self), y = base.load(fromByteOffset: 4, as: Float.self)
            let cx = Double(Float(base.load(fromByteOffset: 8, as: Float16.self)))
            let cy = Double(Float(base.load(fromByteOffset: 10, as: Float16.self)))
            let cz = Double(Float(base.load(fromByteOffset: 12, as: Float16.self)))
            let oe = Double(Float(rgbo.advanced(by: 8 * g).load(fromByteOffset: 6, as: Float16.self)))
            // conicCholesky: w = −c_y / √max(−c_x, 2^−24); the backward clamps c_z to −w².
            let a = Swift.max(-cx, 5.9604644775390625e-08), w = -cy / a.squareRoot()
            return [Double(x), Double(y), cx, cy, Swift.min(cz, -(w * w)), oe]
        }
        // Samples: the largest |dL/dopacity| and a few lower ranks.
        let ranked = (0..<P).filter { opacityGrad[$0] != 0 }.sorted { abs(opacityGrad[$0]) > abs(opacityGrad[$1]) }
        guard !ranked.isEmpty else { return "[InstantGS] alpha gradient check (iteration \(check.iteration)): no gradients" }
        var samples = Array(ranked.prefix(6))
        for r in [50, 200, 1000, 5000] where r < ranked.count { samples.append(ranked[r]) }
        let sampleSet = Set(samples)
        var tilesOf: [Int: [Int]] = [:]
        for t in 0..<tiles {
            let r0 = Int(ranges[2 * t]), r1 = Int(ranges[2 * t + 1])
            let n = Swift.min(r1 - r0, Int(maxContrib[t]))
            guard n > 0 else { continue }
            for j in 0..<n where sampleSet.contains(Int(points[r0 + j])) { tilesOf[Int(points[r0 + j]), default: []].append(t) }
        }
        func loss(_ g: Int, _ k: Int, _ delta: Double) -> Double {
            var total = 0.0
            for t in tilesOf[g] ?? [] {
                let r0 = Int(ranges[2 * t]), r1 = Int(ranges[2 * t + 1])
                let n = Swift.min(r1 - r0, Int(maxContrib[t]))
                // Each splat's parameters and its unperturbed ones: the alpha cut (power ≥ −8) is decided on the
                // latter, so the differences see the smooth part the kernels differentiate, not the cut's steps.
                let list = (0..<n).map { j -> ([Double], [Double], Int) in
                    let gid = Int(points[r0 + j])
                    let p0 = params(gid)
                    var p = p0
                    if gid == g { p[k] += delta }
                    return (p, p0, gid)
                }
                let ty = t / tx, tcol = t - ty * tx
                for r in 0..<8 {
                    for c in 0..<16 {
                        let x = tcol * 16 + c, y = ty * 8 + r
                        guard x < W, y < H else { continue }
                        guard testDepth[y * W + x] > 0 else { continue }
                        let last = Int(words[2 * ((y >> 1) * W + x) + (y & 1)] & ((1 << 17) - 1))
                        var T = 1.0, F = 0.0
                        func power(_ p: [Double]) -> Double {
                            let dx = p[0] - Double(x), dy = p[1] - Double(y)
                            return p[2] * dx * dx + 2 * p[3] * dx * dy + p[4] * dy * dy + p[5]
                        }
                        for j in 0..<Swift.min(n, last) where power(list[j].1) >= -8 {
                            let alpha = Foundation.pow(2, power(list[j].0))
                            if floating(list[j].2, x: x, y: y) { F += T * alpha }
                            T *= 1 - alpha
                        }
                        total += fsU * F
                    }
                }
            }
            return total
        }
        let ln2 = Foundation.log(2.0)
        var num = 0.0, den = 0.0
        var perParam = [Double](repeating: 0, count: 6), perDen = [Double](repeating: 0, count: 6)
        var lines: [(Double, String)] = []
        for g in samples {
            let p = params(g)
            let o = Foundation.pow(2, p[5])
            let analytic = [Double(record[8 * g]) * 2 / Double(W), Double(record[8 * g + 1]) * 2 / Double(H),
                            -2 * ln2 * Double(record[8 * g + 2]), -4 * ln2 * Double(record[8 * g + 3]),
                            -2 * ln2 * Double(record[8 * g + 4]), Double(opacityGrad[g]) * o * ln2]
            var fdLine: [String] = []
            var splatNum = 0.0, splatDen = 0.0
            for k in 0..<6 {
                let eps = k < 2 ? 1e-3 : k < 5 ? 1e-3 * Swift.max(abs(p[k]), 1e-9) : 1e-3
                let fd = (loss(g, k, eps) - loss(g, k, -eps)) / (2 * eps)
                num += (fd - analytic[k]) * (fd - analytic[k]); den += fd * fd
                perParam[k] += (fd - analytic[k]) * (fd - analytic[k]); perDen[k] += fd * fd
                splatNum += (fd - analytic[k]) * (fd - analytic[k]); splatDen += fd * fd
                fdLine.append(String(format: "%.3e/%.3e", analytic[k], fd))
            }
            let o4 = String(format: "%.3f", o)
            lines.append((splatNum / Swift.max(splatDen, 1e-300), "splat \(g) (opacity \(o4), conic \(p[2...4].map { String(format: "%.3g", $0) }.joined(separator: " "))): "
                          + fdLine.joined(separator: " ")))
        }
        // The worst three splats.
        let worst = lines.sorted { $0.0 > $1.0 }.prefix(3).map(\.1)
        let names = ["mean x", "mean y", "conic a", "conic b", "conic c", "log2 opacity"]
        let per = (0..<6).map { String(format: "%@ %.1e", names[$0], (perParam[$0] / Swift.max(perDen[$0], 1e-300)).squareRoot()) }
        return String(format: "[InstantGS] alpha gradient check (iteration %d, %dx%d, %d splats): rel L2 %.2e (%@); "
                      + "worst kernel/FD %@", check.iteration, W, H, samples.count, (num / Swift.max(den, 1e-300)).squareRoot(),
                      per.joined(separator: ", "), worst.joined(separator: "; "))
    }
}

// MARK: checks of the native geometry kernels (IGS_VARIANT_CHECK)

extension InstantGSGeometryRegularizer {
    /// One line comparing two gradient buffers per parameter group (relative L2 difference, cosine).
    static func compare(_ a: MTLBuffer, _ b: MTLBuffer, n: Int) -> String {
        let pa = a.contents().assumingMemoryBound(to: Float.self), pb = b.contents().assumingMemoryBound(to: Float.self)
        var out: [String] = []
        for (name, range) in [("xyz", 0 ..< 3), ("scale", 3 ..< 6), ("rot", 6 ..< 10), ("opacity", 10 ..< 11)] {
            var dd = 0.0, bb = 0.0, aa = 0.0, ab = 0.0, maxd = 0.0, maxb = 0.0
            for i in 0 ..< n { for c in range {
                let x = Double(pa[12 * i + c]), y = Double(pb[12 * i + c])
                dd += (x - y) * (x - y); bb += y * y; aa += x * x; ab += x * y
                maxd = Swift.max(maxd, abs(x - y)); maxb = Swift.max(maxb, abs(y))
            } }
            // Without the Gaussians with the 0.1 % largest values (where the surface depth's slope is near zero, so its
            // gradient is ill-conditioned and float differences of the order of 1e-7 in the inputs move it).
            var mags = [Double]()
            mags.reserveCapacity(n)
            for i in 0 ..< n { mags.append(range.map { abs(Double(pb[12 * i + $0])) + abs(Double(pa[12 * i + $0])) }.max()!) }
            let cut = mags.sorted()[Swift.max(0, n - 1 - n / 1000)]
            var dd2 = 0.0, bb2 = 0.0
            for i in 0 ..< n where mags[i] <= cut { for c in range {
                let x = Double(pa[12 * i + c]), y = Double(pb[12 * i + c])
                dd2 += (x - y) * (x - y); bb2 += y * y
            } }
            out.append(String(format: "%@ rel %.2e (%.2e w/o top 0.1%%) cos %.6f max %.1e/%.1e", name,
                              (dd / Swift.max(bb, 1e-300)).squareRoot(), (dd2 / Swift.max(bb2, 1e-300)).squareRoot(),
                              ab / Swift.max((aa * bb).squareRoot(), 1e-300), maxd, maxb))
        }
        return out.joined(separator: " | ")
    }

    /// Check mode 4: the native path's surface depth, normal composite and alpha at the samples against the MLX
    /// path's on the same tile lists (one line: max abs / max value, and the share of samples that differ by > 1e-4).
    func checkIntermediates(_ c: InstantGSParameterGradientContext, native: InstantGSNativeGeometry,
                                    binning: TileBinningResult) {
        autoreleasepool {
            let model = Self.model(c.storage)
            let camera = Self.camera(c.cameras[0], tileSize: tileSize)
            guard let forward = renderer.geometryForward(model: model, camera: camera, features: { scales in
                GeometryRegularization.cameraNormals(means: model.means, quats: model.quats, scales: scales, camera: camera)
            }, binning: binning) else { return }
            let g = native.lastGrid
            var depth = regularization.depth
            depth.stride = g.stride
            guard let surface = GaussianSurfaceDepth.render(model: model, camera: camera, cache: forward.cache,
                                                            parameters: depth) else { return }
            let t = surface.depth.asArray(Float.self)
            let alpha = forward.cache.renderAlpha.asArray(Float.self)
            let nmap = forward.rendered.asArray(Float.self)
            func stats(_ name: String, _ a: [Float], _ nativeName: String, pixel: (Int) -> Int, channels: Int) -> String {
                guard let b = native.debugBuffer(nativeName) else { return name + " -" }
                let p = b.contents().assumingMemoryBound(to: Float.self)
                var maxd: Float = 0, maxv: Float = 0, off = 0
                for s in 0 ..< g.hs * g.ws { for ch in 0 ..< channels {
                    let x = a[pixel(s) * channels + ch], y = p[pixel(s) * channels + ch]
                    let d = abs(x - y)
                    maxd = Swift.max(maxd, d); maxv = Swift.max(maxv, abs(x))
                    if d > 1e-4 * Swift.max(1, abs(x)) { off += 1 }
                } }
                return String(format: "%@ max %.2e/%.2e off %d/%d", name, maxd, maxv, off, g.hs * g.ws * channels)
            }
            let full = { (s: Int) in (s / g.ws * g.stride + g.offset) * g.width + (s % g.ws * g.stride + g.offset) }
            let line = [stats("depth", t, "depth", pixel: { $0 }, channels: 1),
                        stats("alpha", alpha, "render_alpha", pixel: full, channels: 1),
                        stats("normals", nmap, "render_color", pixel: full, channels: 3)].joined(separator: " | ")
            // The backward stages on the native cotangents, and the loss's cotangents.
            let n = c.storage.count
            func buf(_ name: String, _ count: Int) -> MLXArray? {
                native.debugBuffer(name).map { b in
                    MLXArray(UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: Float.self), count: count))
                }
            }
            func rel(_ a: MLXArray, _ b: MLXArray) -> String {
                let d = MLX.sqrt(MLX.sum((a - b) * (a - b))).item(Float.self), r = MLX.sqrt(MLX.sum(b * b)).item(Float.self)
                return String(format: "%.1e", d / Swift.max(r, 1e-30))
            }
            var parts: [String] = []
            let W = c.cameras[0].width, H = c.cameras[0].height
            let samplePixel = MLXArray((0 ..< g.hs * g.ws).map { Int32(full($0)) })
            if let vDepth = buf("v_depth", g.hs * g.ws), let vc = buf("v_render_color", W * H * 3),
               let va = buf("v_render_alpha", W * H), let vColors = buf("v_colors", n * 3),
               let dmg = buf("dmg", n * 3), let dsg = buf("dsg", n * 3), let dqg = buf("dqg", n * 4),
               let dmn = buf("dmn", n * 3), let dsn = buf("dsn", n * 3), let dqn = buf("dqn", n * 4),
               let dmf = buf("dmf", n * 3), let dsf = buf("dsf", n * 3), let dqf = buf("dqf", n * 4) {
                let gd = GaussianSurfaceDepth.backward(surface, model: model, camera: camera, cache: forward.cache,
                                                       vDepth: vDepth.reshaped([g.hs, g.ws]))
                parts.append("depth bwd m \(rel(dmg, gd.dMeans.reshaped([-1]))) q \(rel(dqg, gd.dQuats.reshaped([-1]))) s \(rel(dsg * forward.cache.scales.reshaped([-1]), gd.dLogScales.reshaped([-1])))")
                // Full-resolution cotangents: the native ones at the samples, zero elsewhere.
                let vcFull = MLX.zeros([W * H, 3]).at[samplePixel].add(vc.reshaped([W * H, 3]).take(samplePixel, axis: 0))
                let vaFull = MLX.zeros([W * H]).at[samplePixel].add(va.take(samplePixel))
                let gn = renderer.backwardFeatures(model: model, camera: camera, cache: forward.cache,
                                                   features: forward.features, rendered: forward.rendered,
                                                   vRendered: vcFull.reshaped([H, W, 3]), vRenderAlpha: vaFull.reshaped([H, W]))
                parts.append("composite bwd v \(rel(vColors, gn.vFeatures.reshaped([-1]))) m \(rel(dmn, gn.dMeans.reshaped([-1]))) q \(rel(dqn, gn.dQuats.reshaped([-1]))) s \(rel(dsn * forward.cache.scales.reshaped([-1]), gn.dLogScales.reshaped([-1])))")
                let gf = GeometryRegularization.cameraNormalsBackward(means: model.means, quats: model.quats,
                                                                      scales: forward.cache.scales, camera: camera,
                                                                      vNormals: vColors.reshaped([n, 3]))
                parts.append("normals bwd m \(rel(dmf, gf.dMeans.reshaped([-1]))) q \(rel(dqf, gf.dQuats.reshaped([-1]))) s \(rel(dsf, gf.dScales.reshaped([-1])))")
            }
            // The loss's cotangents as GeometryRegularization.gradients takes them from vjp.
            if let vDepth = buf("v_depth", g.hs * g.ws), let vc = buf("v_render_color", W * H * 3),
               let va = buf("v_render_alpha", W * H) {
                let intr = camera.intrinsics.asArray(Float.self)
                let (hs, ws) = (g.hs, g.ws)
                let xs = (0 ..< ws).map { (Float($0 * g.stride + g.offset) + 0.5 - intr[2]) / intr[0] }
                let ys = (0 ..< hs).map { (Float($0 * g.stride + g.offset) + 0.5 - intr[3]) / intr[1] }
                let valid = (surface.depth .> 0).asType(.float32)
                let mvsT = c.viewIndices.first.flatMap { depthTargets[$0] }.map {
                    GeometryRegularization.mvsSamples($0, xs: xs, ys: ys) }
                let wn = regularization.normalWeight * Float(regularization.every)
                let wm = regularization.mvsDepthWeight * Float(regularization.every)
                let tau = regularization.mvsTruncation
                let lossFn: ([MLXArray]) -> [MLXArray] = { x in
                    let nMap = x[1].reshaped([H * W, 3]).take(samplePixel, axis: 0).reshaped([hs, ws, 3])
                    let alpha = x[2].reshaped([H * W]).take(samplePixel).reshaped([hs, ws])
                    let (nn, nMask) = GeometryRegularization.depthNormals(x[0], valid: valid, xs: xs, ys: ys)
                    let inner = { (a: MLXArray) in a[1 ..< (hs - 1), 1 ..< (ws - 1)] }
                    let nCount = MLX.maximum(nMask.sum(), MLXArray(Float(1)))
                    var total = wn * (nMask * (inner(alpha) - (inner(nMap) * nn).sum(axis: 2))).sum() / nCount
                    if let mvsT {
                        var m = mvsT.mask * valid
                        let r = MLX.abs(x[0] - mvsT.target) / mvsT.target
                        if let tau { m = m * stopGradient((r .< tau).asType(.float32)) }
                        total = total + wm * (m * r).sum() / MLX.maximum(m.sum(), MLXArray(Float(1)))
                    }
                    return [total]
                }
                let (_, cot) = vjp(lossFn, primals: [surface.depth, forward.rendered, forward.cache.renderAlpha],
                                   cotangents: [MLXArray(Float(1))])
                let vd = cot[0] * valid
                // Sensitivity of Splatelier's own depth backward: its result on this cotangent against the same with
                // the cotangent times (1 + 1e-6 u), u uniform in [-1, 1].
                let gdE = GaussianSurfaceDepth.backward(surface, model: model, camera: camera, cache: forward.cache, vDepth: vd)
                let noise = 1 + 1e-6 * MLXRandom.uniform(low: -1, high: 1, vd.shape)
                let gdP = GaussianSurfaceDepth.backward(surface, model: model, camera: camera, cache: forward.cache,
                                                        vDepth: vd * noise)
                parts.append("MLX depth backward under a 1e-6 cotangent perturbation: m \(rel(gdP.dMeans.reshaped([-1]), gdE.dMeans.reshaped([-1]))) s \(rel(gdP.dLogScales.reshaped([-1]), gdE.dLogScales.reshaped([-1]))) q \(rel(gdP.dQuats.reshaped([-1]), gdE.dQuats.reshaped([-1])))")
                do {
                    let a = vDepth.asArray(Float.self), b = vd.reshaped([-1]).asArray(Float.self)
                    var worst: Float = 0, bad = 0, nz = 0, worstAt = 0
                    for p in 0 ..< a.count where a[p] != 0 || b[p] != 0 {
                        nz += 1
                        let r = abs(a[p] - b[p]) / (abs(a[p]) + abs(b[p]))
                        if r > 1e-3 { bad += 1 }
                        if r > worst { worst = r; worstAt = p }
                    }
                    parts.append(String(format: "vDepth per sample: worst %.2e at %d (%.3e vs %.3e, t %.4f), %d/%d > 1e-3", worst,
                                        worstAt, a[worstAt], b[worstAt], t[worstAt], bad, nz))
                }
                parts.append("loss vDepth \(rel(vDepth, vd.reshaped([-1]))) vNormal \(rel(vc.reshaped([W * H, 3]).take(samplePixel, axis: 0).reshaped([-1]), cot[1].reshaped([H * W, 3]).take(samplePixel, axis: 0).reshaped([-1]))) vAlpha \(rel(va.take(samplePixel), cot[2].reshaped([H * W]).take(samplePixel)))")
            }
            FileHandle.standardError.write(Data("[geo check] stages: \(parts.joined(separator: " | "))\n".utf8))
            let mp = surface.depthParams.asArray(Float.self)
            let np = native.debugBuffer("depth_params_0").map { b in (0 ..< 3).map { b.contents().load(fromByteOffset: 4 * $0, as: Float.self) } } ?? []
            FileHandle.standardError.write(Data("[geo check] intermediates: \(line) | params MLX \(mp) native \(np)\n".utf8))
        }
    }
}
