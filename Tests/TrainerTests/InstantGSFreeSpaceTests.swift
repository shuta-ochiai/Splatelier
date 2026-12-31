// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The free-space term's erosion of an MVS map on the GPU against floater-eval's definition on the CPU, bit for bit,
// and its gradient pass against the derivatives summed over the whole tile lists on the CPU.

import Foundation
import Metal
import Testing
@testable import Trainer

/// A measured pixel keeps the nearest depth of its 5 × 5 neighbourhood if at least half of the neighbourhood (inside
/// the map) is measured, else none (0).
private func erode(_ d: [Float], width w: Int, height h: Int) -> [Float] {
    var out = [Float](repeating: 0, count: w * h)
    for y in 0..<h {
        for x in 0..<w where d[y * w + x] > 0 {
            var best = Float.infinity, valid = 0, total = 0
            for yy in Swift.max(0, y - 2)...Swift.min(h - 1, y + 2) {
                for xx in Swift.max(0, x - 2)...Swift.min(w - 1, x + 2) {
                    total += 1
                    let v = d[yy * w + xx]
                    if v > 0 { valid += 1; best = Swift.min(best, v) }
                }
            }
            if 2 * valid >= total { out[y * w + x] = best }
        }
    }
    return out
}

@Test(.instantGSDevice, arguments: [0.1, 0.5, 0.9])
func instantGSFreeSpaceErosionMatchesTheDefinition(holes: Double) throws {
    let (w, h) = (67, 41)
    var state: UInt64 = 21
    func random() -> Double {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return Double(state >> 40) / Double(1 << 24)
    }
    let depths = (0..<2).map { _ in (0..<w * h).map { _ in random() < holes ? Float(random() < 0.5 ? 0 : -1) : Float(0.5 + 3 * random()) } }
    let dev = InstantGSDevice.shared
    let maps = depths.map {
        InstantGSDepthMap(DepthTarget(width: w, height: h, depth: $0, intrinsics: Intrinsics(fx: 50, fy: 50, cx: 33, cy: 20)))
    }
    let term = InstantGSFreeSpace(config: InstantGSFreeSpaceConfig(), iterations: 100, depthMaps: [0: maps[0], 1: maps[1]])
    let out = dev.buffer(Float.self, count: 2 * w * h)
    let cb = dev.queue.makeCommandBuffer()!
    for (i, map) in maps.enumerated() { try term.encodeErosion(cb, of: map, into: out, offset: i * w * h) }
    cb.commit()
    cb.waitUntilCompleted()
    let expected = depths.flatMap { erode($0, width: w, height: h) }
    #expect(out.array(Float.self, count: 2 * w * h).map(\.bitPattern) == expected.map(\.bitPattern))
    #expect(expected.contains { $0 > 0 } == (holes < 0.9))
}

/// The term's gradient pass against its definition on the CPU, over every splat of the tile lists (the pass ends its walk
/// at the last one that can float).
@Test func instantGSFreeSpaceGradientMatchesTheDefinition() throws {
    let dev = InstantGSDevice.shared
    let (W, H, tilesX, tilesY, P) = (48, 16, 3, 2, 500)
    let focal: Float = 60, marginAbs: Float = 0.02, marginRel: Float = 0.03
    var state: UInt64 = 5
    func random() -> Float {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return Float(Double(state >> 40) / Double(1 << 24))
    }
    // Splats around a surface at 2 m, a tenth of them well in front of it, in no order of depth in memory.
    struct Splat { var x, y, z, size: Float; var conic: SIMD3<Float>; var log2Opacity: Float; var a, b, range: SIMD3<Float> }
    let means = dev.buffer(UInt8.self, count: 16 * P), colors = dev.buffer(UInt8.self, count: 8 * P)
    let records = dev.buffer(SIMD4<Float>.self, count: 3 * P)
    let r = records.contents().bindMemory(to: SIMD4<Float>.self, capacity: 3 * P)
    let splats = (0..<P).map { i -> Splat in
        let (x, y, size) = (random() * Float(W), random() * Float(H), 0.004 + 0.03 * random())
        let z = random() < 0.1 ? 0.8 + random() : 1.95 + 0.1 * random(), sigma = size * focal / z
        let c = -0.5 * log2(Float(M_E)) / (sigma * sigma + 0.1)
        let conic = [Float16(c), Float16(c * (0.6 * random() - 0.3)), Float16(c)], o = Float16(log2(0.05 + 0.9 * random()))
        let m = means.contents() + 16 * i, a = colors.contents() + 8 * i
        m.storeBytes(of: x, as: Float.self)
        m.storeBytes(of: y, toByteOffset: 4, as: Float.self)
        for k in 0..<3 { m.storeBytes(of: conic[k], toByteOffset: 8 + 2 * k, as: Float16.self) }
        m.storeBytes(of: 0, toByteOffset: 14, as: Float16.self)
        for k in 0..<3 { a.storeBytes(of: 0.5, toByteOffset: 2 * k, as: Float16.self) }
        a.storeBytes(of: o, toByteOffset: 6, as: Float16.self)
        let inverse = 1 / (size * size)
        let b = SIMD3((x + 0.5 - 24) / focal * z, (y + 0.5 - 8) / focal * z, z) * inverse
        r[3 * i] = SIMD4(inverse, 0, 0, inverse)
        r[3 * i + 1] = SIMD4(0, inverse, b.x, b.y)
        r[3 * i + 2] = SIMD4(b.z, z - 3 * size, z + 3 * size, 0)
        return Splat(x: x, y: y, z: z, size: size, conic: SIMD3(Float(conic[0]), Float(conic[1]), Float(conic[2])),
                     log2Opacity: Float(o), a: SIMD3(repeating: inverse), b: b, range: SIMD3(z - 3 * size, z + 3 * size, 0))
    }
    // Every tile lists all the splats by depth. The depth map has holes, and nothing lies in front of it in the last tile.
    let order = (0..<P).sorted { splats[$0].z < splats[$1].z }
    let list = dev.buffer(order.map(UInt32.init))
    let tiles = tilesX * tilesY
    let ranges = dev.buffer((0..<tiles).flatMap { _ in [UInt32(0), UInt32(P)] })
    let most = dev.buffer([UInt32](repeating: UInt32(P), count: tiles)), none = dev.buffer([UInt32(0)])
    let lasts = (0..<W * H).map { _ in UInt32(P / 2) + UInt32(random() * Float(P / 2)) }
    let depths = (0..<W * H).map { i -> Float in
        i % W >= 32 && i / W >= 8 ? 0.7 : random() < 0.1 ? 0 : 1.9 + 0.1 * random()
    }
    // Pairs of rows are interleaved per pixel in the contributor counts.
    var packed = [UInt32](repeating: 0, count: W * H)
    for y in 0..<H { for x in 0..<W { packed[2 * ((y >> 1) * W + x) + (y & 1)] = lasts[y * W + x] } }
    let last = dev.buffer(packed), depth = dev.buffer(depths)
    let record = dev.buffer([Float](repeating: 0, count: 8 * P)), opacity = dev.buffer([Float](repeating: 0, count: P))
    let sums = dev.buffer([Float](repeating: 0, count: 8))
    let scale = InstantGSRasterizer.pixelGradientScale(H * W), cotangent = 4 * scale / Float(W * H)
    var p = IGSParams()
    p.u(W); p.u(H); p.u(tilesX); p.u(tiles); p.u(P)
    p.f(1 / scale); p.f(cotangent); p.f(marginAbs); p.f(marginRel); p.f(focal); p.f(focal); p.u(0); p.u(0)
    let view: [UInt32] = [0, UInt32(W), UInt32(H), 1, focal.bitPattern, focal.bitPattern, Float(24).bitPattern, Float(8).bitPattern]
    let cb = dev.queue.makeCommandBuffer()!, enc = cb.igsEncoder("free-space gradient")
    for (i, b) in [ranges, list, most, last, means, colors, record, opacity].enumerated() { enc.setBuffer(b, offset: 0, index: i) }
    enc.setParams(p, index: 8)
    for (i, b) in [none, records, depth].enumerated() { enc.setBuffer(b, offset: 0, index: 9 + i) }
    view.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 12) }
    enc.setBuffer(sums, offset: 0, index: 13)
    enc.dispatch(try dev.pipeline("igs_variant_alpha_backward"), groups: tiles, threads: 128)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()

    // F = Σ m_j α_j Π (1 - α_i) and its derivatives by each splat's mean, conic and opacity.
    var total = 0.0, expected = [[Double]](repeating: [Double](repeating: 0, count: 6), count: P)
    let u = Double(cotangent) / Double(scale), ln2 = Foundation.log(2.0)
    for y in 0..<H {
        for x in 0..<W {
            let D = Double(depths[y * W + x]), n = Int(lasts[y * W + x])
            guard D > 0 else { continue }
            let ray = SIMD3(Double(Float(x) + 0.5 - 24) / Double(focal), Double(Float(y) + 0.5 - 8) / Double(focal), 1)
            var T = 1.0, F = 0.0, seen: [(Int, Double, Double, Double, Double)] = []    // splat, dx, dy, α, m T
            for g in order.prefix(n) {
                let s = splats[g], dx = Double(s.x) - Double(x), dy = Double(s.y) - Double(y)
                let power = Double(s.conic.x) * dx * dx + 2 * Double(s.conic.y) * dx * dy + Double(s.conic.z) * dy * dy
                    + Double(s.log2Opacity)
                guard power >= -8 else { continue }
                let b = SIMD3(Double(s.b.x), Double(s.b.y), Double(s.b.z)), a = Double(s.a.x)
                let t = min(max((ray * b).sum() / (a * (ray * ray).sum()), Double(s.range.x)), Double(s.range.y))
                let floats = D - t >= max(Double(marginAbs), Double(marginRel) * D), alpha = pow(2, power)
                seen.append((g, dx, dy, alpha, floats ? T : 0))
                if floats { F += T * alpha }
                T *= 1 - alpha
            }
            total += F
            var behind = F
            for (g, dx, dy, alpha, own) in seen {
                behind -= own * alpha
                let w = u * ln2 * alpha * (own - behind / (1 - alpha)), c = splats[g].conic    // dL/d(power)
                for (k, d) in [2 * (Double(c.x) * dx + Double(c.y) * dy), 2 * (Double(c.y) * dx + Double(c.z) * dy), dx * dx,
                               2 * dx * dy, dy * dy, 1].enumerated() { expected[g][k] += w * d }
            }
        }
    }
    #expect(abs(Double(sums.pointer(Float.self)[0]) - total) < 1e-4 * total)
    // The records' units: dL/dmean in clip space halves, the conic in the packed one's (InstantGSVariantAlphaCheck).
    let f = record.pointer(Float.self), o = opacity.pointer(Float.self)
    for k in 0..<6 {
        var difference = 0.0, norm = 0.0
        for g in 0..<P {
            let v = k < 5 ? Double(f[8 * g + k]) : Double(o[g])
            let units = [2 / Double(W), 2 / Double(H), -2 * ln2, -4 * ln2, -2 * ln2, pow(2, Double(splats[g].log2Opacity)) * ln2][k]
            difference += (v * units - expected[g][k]) * (v * units - expected[g][k])
            norm += expected[g][k] * expected[g][k]
        }
        #expect(norm > 0 && difference < 1e-6 * norm, "field \(k): \((difference / max(norm, 1e-300)).squareRoot())")
    }
}
