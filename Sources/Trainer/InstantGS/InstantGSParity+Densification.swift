// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import Metal

extension InstantGSParity {
    /// Checks densify_and_prune (with storage gathers and Morton order) against the D3 before/after pairs: for each
    /// density iteration (all of d0/batch_plan.json's, or those given), the storage after train_step(i) is loaded,
    /// the port's densify_and_prune(i) runs, and every tensor is compared with the dump after densify_and_prune(i).
    static func checkDensification(dump: URL, options: [String], log: (String) -> Void) throws {
        let dev = InstantGSDevice.shared
        let d3 = dump.appendingPathComponent("d3")
        let plan = try JSONSerialization.jsonObject(with: Data(contentsOf: dump.appendingPathComponent("d0/batch_plan.json")))
            as? [String: Any] ?? [:]
        let all = ((plan["density_iterations"] as? [String: Any]) ?? [:]).keys.compactMap(Int.init).sorted()
        let requested = options.compactMap(Int.init)
        // "tight" loads each snapshot with the smallest capacity that holds it, "capacity=N" with N, so the events take
        // the growth and probe-compaction branches (probe slots then legitimately differ from the reference run).
        let tight = options.contains("tight")
        let fixedCapacity = options.first { $0.hasPrefix("capacity=") }.flatMap { Int($0.dropFirst("capacity=".count)) }
        // "cap=N" runs each event under the app variant's Gaussian cap N (not upstream).
        let cap = options.first { $0.hasPrefix("cap=") }.flatMap { Int($0.dropFirst("cap=".count)) }
        let iterations = requested.isEmpty ? all : requested
        let d1 = try JSONSerialization.jsonObject(with: Data(contentsOf: dump.appendingPathComponent("d1/dump.json")))
            as? [String: Any] ?? [:]
        let extent = (d1["cameras_extent"] as? Double) ?? 1
        let o = InstantGSOptions()
        let schedule = InstantGSSchedule(options: o)
        log(String(format: "densify parity on %@: %d events, extent %.9g", dev.device.name, iterations.count, extent))
        for it in iterations {
            let before = d3.appendingPathComponent(String(format: "iter_%04d_after_step", it))
            let after = d3.appendingPathComponent(String(format: "iter_%04d_after_densify", it))
            guard FileManager.default.fileExists(atPath: after.path) else { log("densify \(it): no dump"); continue }
            let info = try JSONSerialization.jsonObject(with: Data(contentsOf: before.appendingPathComponent("dump.json")))
                as? [String: Any] ?? [:]
            let refInfo = try JSONSerialization.jsonObject(with: Data(contentsOf: after.appendingPathComponent("dump.json")))
                as? [String: Any] ?? [:]
            let used = Swift.max((info["gaussian_count"] as? Int) ?? 0, (info["probe_slots_used"] as? Int) ?? 0)
            let capacity = fixedCapacity ?? (tight ? InstantGSStorage.storageCapacity(used) : (info["capacity"] as? Int) ?? 2_000_000)
            let storage = try InstantGSStorage.load(dump: before, capacity: capacity, device: dev)
            storage.momentsZeroedStep = momentsZeroedStep(schedule, before: it)
            let densifier = InstantGSDensifier(storage: storage, schedule: schedule, options: o, extent: extent)
            densifier.growthLimit = cap
            let n0 = storage.count
            let t0 = Date()
            let event = try densifier.densifyAndPrune(iteration: it)
            try storage.sync()
            let ms = Date().timeIntervalSince(t0) * 1000
            guard let event else { log("densify \(it): no event scheduled"); continue }
            let refCount = (refInfo["gaussian_count"] as? Int) ?? -1
            let refSlots = (refInfo["probe_slots_used"] as? Int) ?? -1
            let counts = densifier.lastCounts.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: ", ")
            let kind = "\(event.plan.kind)\(event.plan.opacityPrune ? "+prune" : "")\(event.plan.opacityDecayPlacement != .none ? "+decay" : "")"
            log(String(format: "densify %d (%@): N %d -> %d (ref %d)%@, probe slots %d (ref %d), capacity %d -> %d, %@; %.1f ms",
                       it, kind, n0, storage.count, refCount, storage.count == refCount ? "" : " COUNT MISMATCH",
                       storage.probeSlotsUsed, refSlots, capacity, storage.capacity, counts, ms))
            if cap == nil, storage.count != refCount {
                try reportSelectionDifference(before: before, after: after, storage: storage, settings: densifier.settings, log: log)
            }
            try compareStorage(storage, ref: after, event: event, log: log)
        }
    }

    /// moments_zeroed_step before the event of `iteration`: the last structure event or decay that cleared moments.
    static func momentsZeroedStep(_ schedule: InstantGSSchedule, before iteration: Int) -> Int {
        var step = 0
        for i in 0..<Swift.min(iteration, schedule.steps.count) {
            let s = schedule.steps[i]
            if s.kind == .structure || s.kind == .structureWithOptimizerPrune { step = i }
            if s.opacityDecayPlacement == .standalone || s.opacityDecayPlacement == .duringLongAxisRebind { step = i }
        }
        return step
    }

    /// Share of bit-identical elements of `elementBytes` over the first `count` elements (those `live` accepts).
    static func exactLine(_ ours: MTLBuffer, _ ref: NPYFile, elementBytes: Int, count: Int, live: ((Int) -> Bool)? = nil) -> String {
        let n = Swift.min(count, ref.data.count / elementBytes, ours.length / elementBytes)
        var equal = 0, compared = 0, first = -1
        ref.data.withUnsafeBytes { raw in
            let a = ours.contents(), b = raw.baseAddress!
            for i in 0..<n where live?(i) ?? true {
                compared += 1
                if memcmp(a + i * elementBytes, b + i * elementBytes, elementBytes) == 0 { equal += 1 } else if first < 0 { first = i }
            }
        }
        return String(format: "exact %.4f%% (n=%d%@)", compared > 0 ? 100 * Double(equal) / Double(compared) : 100, compared,
                      first >= 0 ? ", first diff #\(first)" : "")
    }

    /// Rows of 32-bit words compared as multisets (order ignored): the share of rows that pair up bit-identically.
    static func multisetLine(_ ours: [[UInt32]], _ ref: [[UInt32]]) -> String {
        let a = ours.sorted { $0.lexicographicallyPrecedes($1) }, b = ref.sorted { $0.lexicographicallyPrecedes($1) }
        var i = 0, j = 0, matched = 0
        while i < a.count && j < b.count {
            if a[i] == b[j] { matched += 1; i += 1; j += 1 } else if a[i].lexicographicallyPrecedes(b[j]) { i += 1 } else { j += 1 }
        }
        return String(format: "as a multiset %.4f%% of rows pair up", 100 * Double(matched) / Double(Swift.max(1, b.count)))
    }

    static func compareStorage(_ s: InstantGSStorage, ref: URL, event: InstantGSDensityEvent, log: (String) -> Void) throws {
        let npy = NPYFolder(ref)
        let n = s.count
        let blocks = InstantGSStorage.wholeBlocks(n) / 32
        for (name, buffer, k) in [("xyz", s.xyz, 3), ("dc", s.dc, 3), ("opacity_raw", s.opacity, 1), ("scaling_raw", s.scale, 3),
                                  ("rotation_raw", s.rotation, 4)] {
            let r = try npy(name)
            log("  \(name): \(compare(s.floats(buffer, k), r.floats())) | \(exactLine(buffer, r, elementBytes: 4 * k, count: n)) rows")
        }
        // record bytes of live lanes (a gather leaves the dead lanes of the last block untouched on both sides)
        let shLive: (Int) -> Bool = { i in
            let block = i / (47 * 32), offset = i % (47 * 32), row = offset / 32
            let lane = row >= 45 ? 0 : (row % 3 == 2 ? offset % 32 : (offset % 32) / 2 + (row % 3) * 16)
            return block * 32 + lane < n
        }
        let rowKeys: (MTLBuffer, MTLBuffer) -> [[UInt32]] = { dc, rot in
            let d = dc.array(UInt32.self, count: n * 3), r = rot.array(UInt32.self, count: n * 4)
            return (0..<n).map { [d[3 * $0], d[3 * $0 + 1], d[3 * $0 + 2], r[4 * $0], r[4 * $0 + 1], r[4 * $0 + 2], r[4 * $0 + 3]] }
        }
        let refDc = try npy("dc"), refRot = try npy("rotation_raw")
        let refKeys: [[UInt32]] = {
            let d = refDc.array(UInt32.self), r = refRot.array(UInt32.self)
            return (0..<Swift.min(n, d.count / 3)).map { [d[3 * $0], d[3 * $0 + 1], d[3 * $0 + 2], r[4 * $0], r[4 * $0 + 1], r[4 * $0 + 2], r[4 * $0 + 3]] }
        }()
        log("  row order: (dc, rotation) rows \(exactLine(s.dc, refDc, elementBytes: 12, count: n)) in place, "
            + multisetLine(rowKeys(s.dc, s.rotation), refKeys))
        log("  sh_rest records: \(exactLine(s.shRest, try npy("sh_rest_records_int8"), elementBytes: 1, count: blocks * 47 * 32, live: shLive)) live bytes"
            + " | values \(compare(s.shRestValues(), try npy("sh_rest_float32_coef_channel").floats()))")
        let skipped = event.plan.kind == .structure || event.plan.kind == .structureWithOptimizerPrune
            || event.plan.opacityDecayPlacement == .duringLongAxisRebind
        let staleNote = skipped ? " (moments zeroed; upstream rotates stale scratch exponents in)" : ""
        for (group, words, exps, k) in [("xyz", s.xyzMoments, s.xyzExponents, 3), ("opacity", s.opacityMoments, s.opacityExponents, 1),
                                        ("scale", s.scaleMoments, s.scaleExponents, 3), ("rotation", s.rotationMoments, s.rotationExponents, 4)] {
            let (m1, root) = s.mainMoments(words, exps, components: k)
            log("  adam \(group): words \(exactLine(words, try npy("adam_\(group)_words_int16"), elementBytes: 2 * k, count: n)),"
                + " exponents \(exactLine(exps, try npy("adam_\(group)_exponent_records_int8"), elementBytes: 8, count: blocks))\(staleNote)"
                + " | m1 \(compare(m1, try npy("adam_\(group)_m1").floats())) | sqrt_v \(compare(root, try npy("adam_\(group)_sqrt_v").floats()))")
        }
        let (shM1, shRoot) = s.shMoments()
        log("  adam sh: words \(exactLine(s.shState, try npy("adam_sh_state_words_int32"), elementBytes: 4, count: blocks * 16 * 32, live: { ($0 / 512) * 32 + $0 % 32 < n })),"
            + " exponents \(exactLine(s.shExponents, try npy("adam_sh_exponent_records_int8"), elementBytes: 4, count: blocks * 16))\(staleNote)"
            + " | m1 \(compare(shM1, try npy("adam_sh_m1_row_channel").floats())) | sqrt_v \(compare(shRoot, try npy("adam_sh_sqrt_v_row").floats()))")
        if npy.has("density") {
            if event.retainDensification && s.hasDensificationStatistics {
                let r = try npy("density")
                log("  density: \(exactLine(s.density, r, elementBytes: 12, count: n)) rows")
            } else {
                log("  density: not compared (not retained after the last densification event: upstream leaves it stale)")
            }
        }
        if npy.has("freq_stats") {
            log("  freq_stats: \(s.hasFrequencyStatistics ? exactLine(s.freqStats, try npy("freq_stats"), elementBytes: 12, count: n) : "MISSING") rows")
        } else if s.hasFrequencyStatistics {
            log("  freq_stats: port kept them, reference released them")
        }
        if npy.has("probe_slot") {
            let used = s.probeSlotsUsed
            log("  probe_slot: \(exactLine(s.probeSlot, try npy("probe_slot"), elementBytes: 4, count: n))")
            log("  probe_count: \(exactLine(s.probeCount, try npy("probe_count"), elementBytes: 4 * 27, count: used)) rows")
            let lg = try npy("probe_lossgrad")
            log("  probe_lossgrad: \(compare(s.probeLossgrad.array(Float.self, count: used * 27), lg.floats())) | "
                + "\(exactLine(s.probeLossgrad, lg, elementBytes: 4 * 27, count: used)) rows")
        }
    }

    /// Count mismatch: the Gaussians of the snapshot before the event that survive unchanged (bit-identical xyz)
    /// in only one of the port's and the reference's results, with their selection quantities.
    static func reportSelectionDifference(before: URL, after: URL, storage s: InstantGSStorage,
                                          settings: InstantGSDensitySettings, log: (String) -> Void) throws {
        let xyz0 = try NPYFile(in: before, "xyz").array(UInt32.self)
        let ref = try NPYFile(in: after, "xyz").array(UInt32.self)
        let ours = s.xyz.array(UInt32.self, count: s.count * 3)
        struct Key: Hashable { var x, y, z: UInt32 }
        func keys(_ a: [UInt32]) -> Set<Key> { Set(stride(from: 0, to: a.count - 2, by: 3).map { Key(x: a[$0], y: a[$0 + 1], z: a[$0 + 2]) }) }
        let refKeys = keys(ref), ourKeys = keys(ours)
        let opacity = try NPYFile(in: before, "opacity_raw").floats()
        let density = try NPYFile(in: before, "density").array(UInt32.self)
        var onlyOurs: [Int] = [], onlyRef: [Int] = []
        for i in 0..<(xyz0.count / 3) {
            let k = Key(x: xyz0[3 * i], y: xyz0[3 * i + 1], z: xyz0[3 * i + 2])
            let inRef = refKeys.contains(k), inOurs = ourKeys.contains(k)
            if inOurs && !inRef { onlyOurs.append(i) }
            if inRef && !inOurs { onlyRef.append(i) }
        }
        log("  selection: \(onlyOurs.count) Gaussians kept unchanged only by the port, \(onlyRef.count) only by the reference")
        func describe(_ i: Int) -> String {
            let o = 1 / (1 + exp(-opacity[i]))
            let denom = Float(density[3 * i + 2] & 0xffff)
            let g = denom > 0 ? Float(bitPattern: density[3 * i]) / denom : 0
            let ga = denom > 0 ? Float(bitPattern: density[3 * i + 1]) / denom : 0
            let r = Swift.min(1, Swift.max(0, (g + 1e-8) / (ga + 1e-8)))
            let x = 1 - r
            let score = abs(ga) * (0.8 + 25 * pow(x, 11))
            return String(format: "#%d opacity %.6g (min %.3g), long-axis score %.6g (threshold %.6g)", i, o,
                          settings.pruneMinOpacity, score, settings.densifySplitThreshold)
        }
        for i in onlyOurs.prefix(5) { log("    port only: \(describe(i))") }
        for i in onlyRef.prefix(5) { log("    reference only: \(describe(i))") }
    }
}
