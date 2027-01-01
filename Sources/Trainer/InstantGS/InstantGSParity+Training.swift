// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Parity check of the InstantGS training loop (train.py and training/train_step.cpp of InstantGS, Apache-2.0,
// Copyright 2026 Jongyoon Kim and Jungdam Won) against the CUDA reference's D3 snapshots.

import Foundation
import Metal

extension InstantGSParity {
    /// `instantgs-parity <dump> train [steps] [trajectory] [port-init] [entropy] [ema]`:
    /// - `steps` (default): from D1 (or the port's own init with `port-init`), train_step(1...10) replaying the
    ///   reference plan, compared with D2 (after 1) and the D3 snapshots after 2 and 10 tensor by tensor; then single
    ///   steps from each D3 snapshot whose next iteration has a snapshot too (79→80, 199→200, ..., 749→750).
    /// - `trajectory`: the whole run (999 steps, density events, finalize) from D1 / the port's init, compared at every
    ///   D3 snapshot by Gaussian count and value distributions (two CUDA runs already differ in count at 160).
    static func checkTraining(dump: URL, options: [String], log: (String) -> Void) throws {
        let dev = InstantGSDevice.shared
        let scene = try InstantGSScene.load(directory: dump.appendingPathComponent("d0/export"))
        let o = InstantGSOptions()
        let d3 = dump.appendingPathComponent("d3")
        let portInit = options.contains("port-init")
        func start() throws -> InstantGSTrainer {
            portInit ? try InstantGSTrainer(scene: scene, options: o, device: dev)
                : try InstantGSTrainer(scene: scene, options: o, device: dev,
                                       storage: InstantGSStorage.load(dump: dump.appendingPathComponent("d1"),
                                                                      capacity: o.initialCapacity, device: dev))
        }
        if options.contains("trajectory") {
            try trajectory(dump: dump, trainer: try start(), log: log)
            return
        }
        if options.contains("entropy") {
            try checkEntropyWindows(dump: dump, scene: scene, log: log)
            return
        }
        if options.contains("replay") {
            // Pair-overflow replay: iterations from+1...to (default 1...79, no density event in between) three times
            // from D1 (from=0) or the D3 snapshot after the density event at `from` (the EMA started from 750 on), the
            // second with every third training call's first draw at half capacity (overflow, detected two calls later
            // and replayed). The replayed run must differ from the first no more than the third (plain) run does.
            func value(_ key: String, _ fallback: Int) -> Int {
                options.first { $0.hasPrefix(key + "=") }.flatMap { Int($0.dropFirst(key.count + 1)) } ?? fallback
            }
            let from = value("from", 0), to = value("to", 79)
            func run(_ period: Int) throws -> (InstantGSParameters, Int, Int) {
                let t = from == 0 ? try start() : try InstantGSTrainer(
                    scene: scene, options: o, device: dev,
                    storage: InstantGSStorage.load(dump: d3.appendingPathComponent(String(format: "iter_%04d_after_densify", from)),
                                                   capacity: o.initialCapacity, device: dev))
                if from >= 750 { t.startEMA() }
                t.stepper.raster.testOverflowPeriod = period
                for i in (from + 1)...to { try t.trainStep(i) }
                try t.synchronize()
                return (try t.parameters(), t.overflowReplays, t.replayedCalls)
            }
            let (a, _, _) = try run(0)
            let (b, overflows, calls) = try run(3)
            let (c, _, _) = try run(0)
            log("replay run \(from + 1)...\(to): \(overflows) overflows, \(calls) calls encoded again")
            for (name, x, y, z) in [("xyz", a.xyz, b.xyz, c.xyz), ("opacity", a.opacity, b.opacity, c.opacity),
                                    ("scaling", a.scaling, b.scaling, c.scaling), ("dc", a.dc, b.dc, c.dc)] {
                log("\(name): replayed vs plain \(compare(x, y))")
                log("\(name): plain vs plain    \(compare(x, z))")
            }
            return
        }
        if options.contains("ema") {
            try checkTail(dump: dump, scene: scene, log: log)
            return
        }
        // Consecutive steps from the start.
        let trainer = try start()
        log("start: \(portInit ? "the port's init" : "D1"), \(trainer.storage.count) Gaussians")
        for i in 1...10 {
            let t0 = Date()
            try trainer.trainStep(i)
            try trainer.synchronize()
            let ms = Date().timeIntervalSince(t0) * 1000
            let ref: URL? = i == 1 ? dump.appendingPathComponent("d2/storage")
                : [2, 10].contains(i) ? d3.appendingPathComponent(String(format: "iter_%04d_after_step", i)) : nil
            if let ref {
                log(String(format: "after train_step(%d) (%.1f ms):", i, ms))
                try compareStorage(trainer.storage, ref, log: log)
            }
        }
        if trainer.overflowReplays > 0 {
            log("pair overflows replayed: \(trainer.overflowReplays) (\(trainer.replayedCalls) calls encoded again)")
        }
        // Single steps from the snapshots.
        let second = Set(["freq_iter_0180", "iter_0179_after_step"])
        let folders = try FileManager.default.contentsOfDirectory(atPath: d3.path).filter { !second.contains($0) }
        for folder in folders.sorted() where folder.hasSuffix("_after_step") {
            guard let i = Int(folder.dropFirst(5).prefix(4)) else { continue }
            let next = String(format: "iter_%04d_after_step", i + 1)
            guard folders.contains(next), i > 2 else { continue }
            let storage = try InstantGSStorage.load(dump: d3.appendingPathComponent(folder), capacity: o.initialCapacity,
                                                    device: dev)
            let t = try InstantGSTrainer(scene: scene, options: o, device: dev, storage: storage)
            try t.trainStep(i + 1)
            try t.synchronize()
            log("train_step(\(i + 1)) from the snapshot after \(i):")
            try compareStorage(t.storage, d3.appendingPathComponent(next), log: log)
        }
    }

    /// One line per tensor: the port's storage against a snapshot folder (rows in the same order).
    static func compareStorage(_ s: InstantGSStorage, _ ref: URL, log: (String) -> Void) throws {
        let npy = NPYFolder(ref)
        let n = try npy("xyz").shape[0]
        guard n == s.count else {
            log("  Gaussian count: port \(s.count), reference \(n)")
            return
        }
        log("  xyz \(compare(s.floats(s.xyz, 3), try npy("xyz").floats()))")
        log("  dc \(compare(s.floats(s.dc, 3), try npy("dc").floats()))")
        log("  opacity \(compare(s.floats(s.opacity, 1), try npy("opacity_raw").floats()))")
        log("  scaling \(compare(s.floats(s.scale, 3), try npy("scaling_raw").floats()))")
        log("  rotation \(compare(s.floats(s.rotation, 4), try npy("rotation_raw").floats()))")
        let rest = s.shRestValues(), refRest = try npy("sh_rest_float32_coef_channel").floats()
        log("  sh rest \(compare(rest, refRest))")
        for (name, words, exponents, components) in [
            ("xyz", s.xyzMoments, s.xyzExponents, 3), ("opacity", s.opacityMoments, s.opacityExponents, 1),
            ("scale", s.scaleMoments, s.scaleExponents, 3), ("rotation", s.rotationMoments, s.rotationExponents, 4),
        ] {
            let m = s.mainMoments(words, exponents, components: components)
            log("  adam \(name) m1 \(compare(m.m1, try npy("adam_\(name)_m1").floats()))  sqrt(v) "
                + "\(compare(m.root, try npy("adam_\(name)_sqrt_v").floats()))")
        }
        let sh = s.shMoments()
        log("  adam sh m1 \(compare(sh.m1, try npy("adam_sh_m1_row_channel").floats()))  sqrt(v) "
            + "\(compare(sh.root, try npy("adam_sh_sqrt_v_row").floats()))")
        if s.hasDensificationStatistics, npy.has("density") {
            let density = s.density.array(Float.self, count: n * 3)
            log("  densification accum \(compare(density, try npy("density_as_float32").floats()) { $0 % 3 != 2 })")
            let dw = s.density.array(UInt32.self, count: n * 3)
            let rw = try npy("density").array(UInt32.self)
            var differ = 0
            for g in 0..<n where dw[3 * g + 2] != rw[3 * g + 2] { differ += 1 }
            log("  densification count words: \(differ) of \(n) differ")
        }
        if s.hasFrequencyStatistics, npy.has("freq_stats") {
            let f = try npy("freq_stats")
            let count = f.shape.reduce(1, *)
            log("  freq_stats words: \(wordDifferences(s.freqStats, f, count: count)) of \(count) differ")
        }
    }

    static func wordDifferences(_ buffer: MTLBuffer, _ ref: NPYFile, count: Int) -> Int {
        let ours = buffer.array(UInt32.self, count: count)
        let theirs = ref.array(UInt32.self)
        var differ = 0
        for k in 0..<Swift.min(count, theirs.count) where ours[k] != theirs[k] { differ += 1 }
        return differ
    }

    /// The whole run, compared at every D3 snapshot of the reference run by count and distributions.
    static func trajectory(dump: URL, trainer: InstantGSTrainer, log: (String) -> Void) throws {
        let d3 = dump.appendingPathComponent("d3")
        func summary(opacity: [Float], scaling: [Float], dc: [Float]) -> String {
            func q(_ v: [Float]) -> String {
                let s = v.sorted()
                guard !s.isEmpty else { return "-" }
                return String(format: "%.4g/%.4g/%.4g", s[s.count / 10], s[s.count / 2], s[s.count * 9 / 10])
            }
            let alpha = opacity.map { 1 / (1 + Foundation.exp(-$0)) }
            let maxScale = stride(from: 0, to: scaling.count, by: 3).map { Swift.max(scaling[$0], scaling[$0 + 1], scaling[$0 + 2]) }
            let dcMean = dc.reduce(0, +) / Float(Swift.max(1, dc.count))
            return "α \(q(alpha)) log-scale max \(q(maxScale)) dc mean \(String(format: "%.4f", dcMean))"
        }
        func snapshot(_ name: String) throws -> String? {
            let folder = d3.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: folder.path) else { return nil }
            func f(_ n: String) throws -> [Float] { try NPYFile(in: folder, n).floats() }
            return "N \(try f("opacity_raw").count)  " + summary(opacity: try f("opacity_raw"), scaling: try f("scaling_raw"),
                                                                 dc: try f("dc"))
        }
        func ours() -> String {
            let s = trainer.storage
            return "N \(s.count)  " + summary(opacity: s.floats(s.opacity, 1), scaling: s.floats(s.scale, 3), dc: s.floats(s.dc, 3))
        }
        let second = Set(["iter_0179_after_step"])
        let start = Date()
        for i in 1..<trainer.options.iterations {
            try trainer.trainStep(i)
            let afterStep = String(format: "iter_%04d_after_step", i)
            if !second.contains(afterStep), let ref = try snapshot(afterStep) {
                try trainer.synchronize()
                log("after step \(i):    port \(ours())")
                log("                    CUDA \(ref)")
            }
            if trainer.schedule.densityEvents[i] != nil {
                try trainer.densifyAndPrune(i)
                if let ref = try snapshot(String(format: "iter_%04d_after_densify", i)) {
                    try trainer.synchronize()
                    log("after densify \(i): port \(ours())")
                    log("                    CUDA \(ref)")
                }
            }
        }
        try trainer.finalizeTraining()
        log(String(format: "after finalize (%.1f s with snapshots): port %@", Date().timeIntervalSince(start), ours()))
        log("                    CUDA \(try snapshot("after_finalize") ?? "-")")
    }

    /// `train ema`: the EMA tail from the snapshot after the last density event (750, where the EMA starts) to
    /// finalize. No Gaussians move after 750, so rows stay comparable: the port's and the reference's final values,
    /// and the size of finalize's EMA commit (the change from after step 998 to after finalize) on both sides.
    static func checkTail(dump: URL, scene: InstantGSScene, log: (String) -> Void) throws {
        let dev = InstantGSDevice.shared
        let o = InstantGSOptions()
        let d3 = dump.appendingPathComponent("d3")
        let storage = try InstantGSStorage.load(dump: d3.appendingPathComponent("iter_0750_after_densify"),
                                                capacity: o.initialCapacity, device: dev)
        let t = try InstantGSTrainer(scene: scene, options: o, device: dev, storage: storage)
        t.startEMA()
        for i in 751..<o.iterations - 1 { try t.trainStep(i) }
        try t.synchronize()
        let s = t.storage
        let opacity998 = s.floats(s.opacity, 1), scale998 = s.floats(s.scale, 3)
        try t.trainStep(o.iterations - 1)
        try t.finalizeTraining()
        func npy(_ folder: String, _ name: String) throws -> [Float] {
            try NPYFile(in: d3.appendingPathComponent(folder), name).floats()
        }
        func meanAbs(_ a: [Float], _ b: [Float]) -> String {
            String(format: "%.3g", zip(a, b).reduce(0.0) { $0 + Double(abs($1.0 - $1.1)) } / Double(Swift.max(1, a.count)))
        }
        let refOpacity998 = try npy("iter_0998_after_step", "opacity_raw"), refScale998 = try npy("iter_0998_after_step", "scaling_raw")
        let refOpacity = try npy("after_finalize", "opacity_raw"), refScale = try npy("after_finalize", "scaling_raw")
        let opacity = s.floats(s.opacity, 1), scale = s.floats(s.scale, 3)
        log("step 999 + EMA commit, mean |Δ| from after step 998: opacity port \(meanAbs(opacity, opacity998)) CUDA "
            + "\(meanAbs(refOpacity, refOpacity998)); log-scale port \(meanAbs(scale, scale998)) CUDA \(meanAbs(refScale, refScale998))")
        log("after finalize vs CUDA (249 steps from the same snapshot): opacity \(compare(opacity, refOpacity))")
        log("  log-scale \(compare(scale, refScale))")
        log("  xyz \(compare(s.floats(s.xyz, 3), try npy("after_finalize", "xyz")))")
        log("after step 998 vs CUDA: opacity \(compare(opacity998, refOpacity998))")
    }

    /// `train entropy`: the opacity-entropy steps (odd iterations after a structure event) are covered by no
    /// consecutive snapshot pair, but 201...240, 401...440 and 601...640 move no Gaussians, so from the snapshot
    /// after each structure event the rows stay comparable with the snapshot after step 240 / 440 / 640. Each window
    /// runs with upstream's entropy weights and, as a control, without them.
    static func checkEntropyWindows(dump: URL, scene: InstantGSScene, log: (String) -> Void) throws {
        let dev = InstantGSDevice.shared
        let o = InstantGSOptions()
        let d3 = dump.appendingPathComponent("d3")
        // 81...120 has no entropy steps: the 40-step divergence of ordinary steps, for scale.
        for event in [80, 200, 400, 600] {
            let end = event + 40
            let ref = d3.appendingPathComponent(String(format: "iter_%04d_after_step", end))
            let refOpacity = try NPYFile(in: ref, "opacity_raw").floats()
            for entropy in event == 80 ? [true] : [true, false] {
                let storage = try InstantGSStorage.load(dump: d3.appendingPathComponent(String(format: "iter_%04d_after_densify", event)),
                                                        capacity: o.initialCapacity, device: dev)
                let t = try InstantGSTrainer(scene: scene, options: o, device: dev, storage: storage)
                var steps = 0
                for i in (event + 1)...end {
                    if !entropy { t.batches[i]?.settings.entropyWeight = 0 }
                    if (t.batches[i]?.settings.entropyWeight ?? 0) != 0 { steps += 1 }
                    try t.trainStep(i)
                }
                try t.synchronize()
                let s = t.storage
                guard s.count == refOpacity.count else { log("  count differs"); continue }
                log("steps \(event + 1)...\(end) \(entropy ? "with" : "without") entropy (\(steps) entropy steps): opacity vs CUDA "
                    + "\(compare(s.floats(s.opacity, 1), refOpacity))")
            }
        }
        // A tight single entropy step: after_densify(200) and after_step(201) of one and the same (third) CUDA run.
        let third = dump.appendingPathComponent("d3_third_run")
        let before = third.appendingPathComponent("iter_0200_after_densify"), after = third.appendingPathComponent("iter_0201_after_step")
        guard FileManager.default.fileExists(atPath: after.path) else { return }
        for entropy in [true, false] {
            let storage = try InstantGSStorage.load(dump: before, capacity: o.initialCapacity, device: dev)
            let t = try InstantGSTrainer(scene: scene, options: o, device: dev, storage: storage)
            if !entropy { t.batches[201]?.settings.entropyWeight = 0 }
            try t.trainStep(201)
            try t.synchronize()
            log("train_step(201) \(entropy ? "with" : "WITHOUT") entropy from the third run's snapshot after densify(200):")
            if entropy {
                try compareStorage(t.storage, after, log: log)
            } else {
                let s = t.storage
                let ref = try NPYFile(in: after, "opacity_raw").floats()
                log("  opacity vs CUDA: \(compare(s.floats(s.opacity, 1), ref))")
            }
        }
    }
}
