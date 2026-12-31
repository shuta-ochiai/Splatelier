// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import Metal

extension InstantGSParity {
    /// Checks the KNN initial scales against D1's input, create_from_pcd + create_training_storage +
    /// add_initial_gaussians against D1, and the PLY I/O against D5 (`instantgs-parity <dump> init`).
    ///
    /// D1 is stored after the initial Morton gather (GatherInitialGaussiansCUDA, part of the storage gathers), so
    /// the port's state before that gather is compared through D1's probe slots, which the gather carries along:
    /// D1 row i is the port's row probe_slot[i].
    static func checkInitialization(dump: URL, options: [String], log: (String) -> Void) throws {
        let dev = InstantGSDevice.shared
        func npy(_ folder: String, _ name: String) throws -> NPYFile {
            try NPYFile(in: dump.appendingPathComponent(folder), name)
        }
        func ints<T: BinaryInteger>(_ a: [T]) -> [Float] { a.map { Float($0) } }

        // input point cloud
        let scene = try InstantGSScene.load(directory: dump.appendingPathComponent("d0/export"))
        let n = scene.points.count / 3
        log("points vs D1 input: \(compare(scene.points, try npy("d1_input", "points").floats()))")
        log("colors vs D1 input: \(compare(scene.colors, try npy("d1_input", "colors").floats()))")
        let binary = try InstantGSScene.readPointsBinary(dump.appendingPathComponent("d0/export/sparse/0/points3D.bin"))
        log("points3D.bin without the ply cache: points \(compare(binary.0, scene.points)), colors \(compare(binary.1, scene.colors))")

        // KNN mean squared distance
        let pointBuffer = dev.buffer(scene.points)
        var dist2: [Float] = []
        var times: [Double] = []
        for _ in 0..<3 {
            let t0 = Date()
            dist2 = try InstantGSKNN.meanSquaredNeighborDistance(points: pointBuffer, count: n, device: dev)
            times.append(Date().timeIntervalSince(t0) * 1000)
        }
        log("knn dist2 vs CUDA: \(compare(dist2, try npy("d1_input", "knn_dist2").floats()))  ("
            + times.map { String(format: "%.1f", $0) }.joined(separator: " / ") + " ms)")
        try checkKNNSynthetic(log: log)

        // setup_training without the initial gather
        let t0 = Date()
        let model = try InstantGSModel.setupTraining(scene: scene, options: InstantGSOptions(), device: dev,
                                                     initialGather: nil)
        let s = model.storage
        log(String(format: "setup_training (KNN, create_from_pcd, storage, bbox faces): %.1f ms", Date().timeIntervalSince(t0) * 1000))
        let d1 = try npy("d1", "xyz")
        let count = d1.shape[0]
        log("count \(s.count) (CUDA \(count)), capacity \(s.capacity) (CUDA 2000000), probe slots used \(s.probeSlotsUsed)"
            + String(format: ", spatial lr scale %.9g, xyz lr[1] %.9g", model.spatialLRScale, model.xyzLR[1]))
        guard s.count == count else { log("count differs: the per-Gaussian checks are skipped"); return }

        let refSlot = try npy("d1", "probe_slot").array(Int32.self)
        let perm = refSlot.map { Int($0) }   // D1 row i = port row perm[i]
        guard Set(perm).count == count, perm.allSatisfy({ $0 >= 0 && $0 < count }) else {
            log("D1 probe slots are not a permutation of 0..<\(count)"); return
        }
        func permuted<T>(_ a: [T], _ width: Int) -> [T] {
            var out = a
            for i in 0..<count { for k in 0..<width { out[i * width + k] = a[perm[i] * width + k] } }
            return out
        }
        func check(_ label: String, _ mine: [Float], _ width: Int, _ ref: [Float]) {
            log("\(label) vs CUDA: \(compare(permuted(mine, width), ref))")
        }
        check("xyz", s.floats(s.xyz, 3), 3, d1.floats())
        check("scaling_raw", s.floats(s.scale, 3), 3, try npy("d1", "scaling_raw").floats())
        check("rotation_raw", s.floats(s.rotation, 4), 4, try npy("d1", "rotation_raw").floats())
        check("opacity_raw", s.floats(s.opacity, 1), 1, try npy("d1", "opacity_raw").floats())
        check("dc", s.floats(s.dc, 3), 3, try npy("d1", "dc").floats())
        let params = InstantGSParameters(storage: s)
        var codes = [Int8](repeating: 0, count: count * 45)   // [N, 15, 3]
        for g in 0..<count {
            for c in 0..<15 {
                for ch in 0..<3 { codes[(g * 15 + c) * 3 + ch] = params.shRest[InstantGSParameters.codeOffset(g, coefficient: c, channel: ch)] }
            }
        }
        check("sh_rest codes", ints(codes), 45, ints(try npy("d1", "sh_rest_codes_int8").array(Int8.self)))
        // The init writes the same exponent bytes into every block, so blocks compare position by position.
        let blocks = InstantGSParameters.wholeExponentBlocks(count) / 32
        let refRecords = try npy("d1", "sh_rest_records_int8").array(Int8.self)
        var mineExp: [Float] = [], refExp: [Float] = []
        for b in 0..<blocks {
            for k in (45 * 32)..<(47 * 32) {
                mineExp.append(Float(params.shRest[b * 47 * 32 + k]))
                refExp.append(Float(refRecords[b * 47 * 32 + k]))
            }
        }
        log("sh_rest exponent rows (\(blocks) blocks) vs CUDA: \(compare(mineExp, refExp))")
        var padding = 0
        for g in count..<(blocks * 32) {
            for c in 0..<15 {
                for ch in 0..<3 where params.shRest[InstantGSParameters.codeOffset(g, coefficient: c, channel: ch)] != 0 { padding += 1 }
            }
        }
        log("sh_rest codes of the \(blocks * 32 - count) padding lanes: \(padding) non-zero")

        for (label, buffer, width, file) in [("adam xyz words", s.xyzMoments, 3, "adam_xyz_words_int16"),
                                             ("adam opacity words", s.opacityMoments, 1, "adam_opacity_words_int16"),
                                             ("adam scale words", s.scaleMoments, 3, "adam_scale_words_int16"),
                                             ("adam rotation words", s.rotationMoments, 4, "adam_rotation_words_int16")] {
            check(label, ints(buffer.array(Int16.self, count: count * width)), width, ints(try npy("d1", file).array(Int16.self)))
        }
        let stateRecords = s.shState.array(Int32.self, count: blocks * 16 * 32)
        let refStateRecords = try npy("d1", "adam_sh_state_words_int32").array(Int32.self)
        var shState = [Int32](repeating: 0, count: count * 16), refState = shState   // [N, 16] from [blocks, 16, 32]
        for g in 0..<count {
            for row in 0..<16 {
                shState[g * 16 + row] = stateRecords[(g / 32) * 512 + row * 32 + g % 32]
                refState[g * 16 + row] = refStateRecords[(g / 32) * 512 + row * 32 + g % 32]
            }
        }
        check("adam sh state words", ints(shState), 16, ints(refState))
        for (label, buffer, file, bytes) in [("xyz", s.xyzExponents, "adam_xyz_exponent_records_int8", 8),
                                             ("opacity", s.opacityExponents, "adam_opacity_exponent_records_int8", 8),
                                             ("scale", s.scaleExponents, "adam_scale_exponent_records_int8", 8),
                                             ("rotation", s.rotationExponents, "adam_rotation_exponent_records_int8", 8),
                                             ("sh", s.shExponents, "adam_sh_exponent_records_int8", 64)] {
            let mine = buffer.array(Int8.self, count: blocks * bytes)
            let ref = try npy("d1", file).array(Int8.self)
            log("adam \(label) exponent records: port \(mine.allSatisfy { $0 == 0 } ? "all 0" : "NOT all 0") before the gather; "
                + "CUDA values \(Set(ref).sorted()) (the initial gather re-blocks the zero moments: -126 on used bytes)")
        }
        check("density", ints(s.density.array(Int32.self, count: count * 3)), 3, ints(try npy("d1", "density").array(Int32.self)))
        check("freq_stats", ints(s.freqStats.array(Int32.self, count: count * 3)), 3, ints(try npy("d1", "freq_stats").array(Int32.self)))
        check("probe_count", ints(s.probeCount.array(Int32.self, count: count * 27)), 27, ints(try npy("d1", "probe_count").array(Int32.self)))
        check("probe_lossgrad", s.probeLossgrad.array(Float.self, count: count * 27), 27, try npy("d1", "probe_lossgrad").floats())
        check("probe_slot", ints(s.probeSlot.array(Int32.self, count: count)), 1, ints(refSlot))

        // add_initial_gaussians with its last step, the Morton gather: D1 row for row.
        let gathered = try InstantGSModel.setupTraining(scene: scene, options: InstantGSOptions(), device: dev) {
            storage, coefficients in
            try InstantGSDensifier.gatherInitialGaussians(storage, shRestCoefficients: coefficients)
        }.storage
        try gathered.sync()
        try compareRows(gathered, dump.appendingPathComponent("d1"), label: "after the initial gather", log: log)

        try checkPLY(dump: dump, log: log)
    }

    /// Every storage tensor byte for byte against a D1/D3 folder, in row order: differing elements per tensor.
    static func compareRows(_ s: InstantGSStorage, _ folder: URL, label: String, log: (String) -> Void) throws {
        let tensors: [(String, MTLBuffer, Int)] = [
            ("xyz", s.xyz, 4), ("scaling_raw", s.scale, 4), ("rotation_raw", s.rotation, 4), ("opacity_raw", s.opacity, 4),
            ("dc", s.dc, 4), ("sh_rest_records_int8", s.shRest, 1),
            ("adam_xyz_words_int16", s.xyzMoments, 2), ("adam_xyz_exponent_records_int8", s.xyzExponents, 1),
            ("adam_opacity_words_int16", s.opacityMoments, 2), ("adam_opacity_exponent_records_int8", s.opacityExponents, 1),
            ("adam_scale_words_int16", s.scaleMoments, 2), ("adam_scale_exponent_records_int8", s.scaleExponents, 1),
            ("adam_rotation_words_int16", s.rotationMoments, 2), ("adam_rotation_exponent_records_int8", s.rotationExponents, 1),
            ("adam_sh_state_words_int32", s.shState, 4), ("adam_sh_exponent_records_int8", s.shExponents, 1),
            ("density", s.density, 4), ("freq_stats", s.freqStats, 4), ("probe_count", s.probeCount, 4),
            ("probe_lossgrad", s.probeLossgrad, 4), ("probe_slot", s.probeSlot, 4),
        ]
        var lines: [String] = []
        for (name, buffer, size) in tensors {
            let url = folder.appendingPathComponent(name + ".npy")
            guard FileManager.default.fileExists(atPath: url.path) else { continue }
            let ref = try NPYFile(url: url).data
            guard buffer.length >= ref.count else { lines.append("\(name) short"); continue }
            var differ = 0
            ref.withUnsafeBytes { r in
                let mine = buffer.contents().assumingMemoryBound(to: UInt8.self)
                for e in 0..<(r.count / size) where memcmp(mine + e * size, r.baseAddress! + e * size, size) != 0 { differ += 1 }
            }
            lines.append("\(name) \(differ)/\(ref.count / size)")
        }
        log("\(label), elements differing from \(folder.lastPathComponent): " + lines.joined(separator: ", "))
        // Rows as a multiset (a locally different Morton order moves rows, not values).
        let n = s.count
        func rows(_ xyz: [UInt32], _ scale: [UInt32], _ dc: [UInt32], _ slot: [UInt32]) -> [[UInt32]] {
            (0..<n).map { g in Array(xyz[3 * g..<3 * g + 3]) + Array(scale[3 * g..<3 * g + 3]) + Array(dc[3 * g..<3 * g + 3]) + [slot[g]] }
        }
        func npy(_ name: String) throws -> [UInt32] { try NPYFile(in: folder, name).array(UInt32.self) }
        let mine = rows(s.xyz.array(UInt32.self, count: 3 * n), s.scale.array(UInt32.self, count: 3 * n),
                        s.dc.array(UInt32.self, count: 3 * n), s.probeSlot.array(UInt32.self, count: n))
        let ref = rows(try npy("xyz"), try npy("scaling_raw"), try npy("dc"), try npy("probe_slot"))
        let refSet = Set(ref)
        let paired = mine.filter { refSet.contains($0) }.count
        var displaced = 0
        for g in 0..<n where mine[g] != ref[g] { displaced += 1 }
        log("  rows (xyz, scaling, dc, probe slot): \(paired) of \(n) pair up as a multiset, \(displaced) out of place")
    }

    /// The KNN against a brute-force CPU reference with the same float arithmetic, on point sets that exercise the
    /// walk budget (dense clusters with far outliers), duplicate points and a zero-extent axis (NaN Hilbert input).
    static func checkKNNSynthetic(log: (String) -> Void) throws {
        var state: UInt64 = 0x9e3779b97f4a7c15
        func uniform() -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Float(state >> 40) / Float(1 << 24)
        }
        func bruteForce(_ p: [Float]) -> [Float] {
            let n = p.count / 3
            var out = [Float](repeating: 0, count: n)
            for i in 0..<n {
                var best: (Float, Float, Float) = (.greatestFiniteMagnitude, .greatestFiniteMagnitude, .greatestFiniteMagnitude)
                for j in 0..<n where j != i {
                    let dx = p[j * 3] - p[i * 3], dy = p[j * 3 + 1] - p[i * 3 + 1], dz = p[j * 3 + 2] - p[i * 3 + 2]
                    let d = (dy * dy).addingProduct(dx, dx).addingProduct(dz, dz)
                    if d < best.2 {
                        if d < best.0 { best = (d, best.0, best.1) } else if d < best.1 { best = (best.0, d, best.1) } else { best.2 = d }
                    }
                }
                out[i] = ((best.0 + best.1) + best.2) / 3
            }
            return out
        }
        var sets: [(String, [Float])] = []
        var clustered: [Float] = []
        for _ in 0..<12000 {
            let c = Float(Int(uniform() * 8))
            clustered += [c * 3 + uniform() * 0.05, c * 0.5 + uniform() * 0.05, uniform() * 0.05]
        }
        for _ in 0..<64 { clustered += [uniform() * 40 - 20, uniform() * 40 - 20, uniform() * 40 - 20] }
        for k in 0..<500 { clustered += Array(clustered[(k * 7 * 3)..<(k * 7 * 3 + 3)]) }
        sets.append(("clusters + outliers + duplicates", clustered))
        var flat: [Float] = []
        for _ in 0..<9000 { flat += [uniform() * 2, 0.25, uniform()] }
        sets.append(("flat (y extent 0)", flat))
        for (name, points) in sets {
            let n = points.count / 3
            let gpu = try InstantGSKNN.meanSquaredNeighborDistance(points: InstantGSDevice.shared.buffer(points), count: n)
            log("knn dist2 vs brute force, \(name): \(compare(gpu, bruteForce(points)))")
        }
    }

    /// Reads D5's int8 model, writes the float PLY and compares it with the reference's converter output; also the
    /// int8 round trip and the float PLY read back (quantized per block).
    static func checkPLY(dump: URL, log: (String) -> Void) throws {
        let d5 = dump.appendingPathComponent("d5")
        let int8URL = d5.appendingPathComponent("point_cloud.ply")
        let floatURL = d5.appendingPathComponent("point_cloud_float_turned.ply")
        let tmp = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("igs-ply-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmp) }
        func byteDiff(_ a: URL, _ b: URL) throws -> String {
            let x = try Data(contentsOf: a), y = try Data(contentsOf: b)
            if x == y { return "byte-identical (\(x.count) bytes)" }
            var differing = 0
            x.withUnsafeBytes { xa in
                y.withUnsafeBytes { ya in
                    for i in 0..<Swift.min(xa.count, ya.count) where xa[i] != ya[i] { differing += 1 }
                }
            }
            return "\(differing) bytes differ, sizes \(x.count) / \(y.count)"
        }
        var t = Date()
        let model = try InstantGSPLY.read(int8URL)
        let readMs = Date().timeIntervalSince(t) * 1000
        t = Date()
        let floatOut = tmp.appendingPathComponent("float_turned.ply")
        try InstantGSPLY.writeFloat(model, to: floatOut, turned: true)
        let writeMs = Date().timeIntervalSince(t) * 1000
        log(String(format: "D5 int8 PLY read (%d Gaussians, %.0f ms) -> float PLY (%.0f ms) vs CUDA float PLY: ",
                   model.count, readMs, writeMs) + (try byteDiff(floatOut, floatURL)))
        let int8Out = tmp.appendingPathComponent("int8.ply")
        try InstantGSPLY.writeUpstream(model, to: int8Out)
        log("D5 int8 PLY round trip (load_ply, save_ply): " + (try byteDiff(int8Out, int8URL)))
        let fromFloat = try InstantGSPLY.read(floatURL)
        func same(_ a: [Float], _ b: [Float]) -> String { compare(a, b).equal == b.count && a.count == b.count ? "exact" : "differs" }
        log("D5 float PLY read (quantized per block) vs int8 PLY: sh_rest values \(compare(fromFloat.shRestValues(), model.shRestValues())); "
            + "xyz \(same(fromFloat.xyz, model.xyz)), dc \(same(fromFloat.dc, model.dc)), opacity \(same(fromFloat.opacity, model.opacity)), "
            + "scaling \(same(fromFloat.scaling, model.scaling)), rotation \(same(fromFloat.rotation, model.rotation))")
    }
}
