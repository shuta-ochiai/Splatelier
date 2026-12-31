// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Parity check of the frequency statistics and probes (training/densification/statistics.cpp of InstantGS,
// Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won) against the CUDA reference's frequency-statistics
// iterations 20 (first run) and 180 (second run, with the storage after step 179 of the same run).

import Foundation
import Metal

extension InstantGSParity {
    /// The statistics a frequency-statistics update reads and writes, from a storage snapshot.
    struct FreqStatsState {
        var freq: [Int32]
        var count: [Int32]
        var loss: [Float]
        var slot: [Int32]

        init(_ folder: URL) throws {
            let npy = NPYFolder(folder)
            freq = try npy("freq_stats").array(Int32.self)
            count = try npy("probe_count").array(Int32.self)
            loss = try npy("probe_lossgrad").floats()
            slot = try npy("probe_slot").array(Int32.self)
        }
    }

    /// One draw's frequency-statistics inputs: the batch of the plan, its cameras and the port's maps.
    struct FreqDraw {
        let iteration: Int, B: Int, H: Int, W: Int
        let names: [String]
        let stack: MTLBuffer
        let cameras: [InstantGSCamera]
        let freqCameras: [InstantGSFreqCamera]
    }

    static func freqDraw(dump: URL, scene: InstantGSScene, iteration: Int, options: [String], dev: InstantGSDevice) throws -> FreqDraw {
        let plan = try JSONSerialization.jsonObject(with: Data(contentsOf: dump.appendingPathComponent("d0/batch_plan.json")))
            as! [String: Any]
        let batch = (plan["batches"] as! [[String: Any]])[iteration - 1]
        let names = batch["images"] as! [String]
        let H = batch["height"] as! Int, W = batch["width"] as! Int, B = names.count
        let byName = Dictionary(uniqueKeysWithValues: scene.views.map { ($0.name, $0) })
        let stack = try imageStack(names, scene: scene, width: W, height: H, dev: dev, torchOrder:
            !options.contains("unfused-downscale"))
        let maps = try InstantGSStructureTensor(device: dev).compute(
            groups: [.init(stack: 0, imageIndices: Array(0..<B), cameras: Array(0..<B))]) { _ in (stack, H, W) }
        let cameras = names.map { byName[$0]!.camera.resized(width: W, height: H) }
        let freqCameras = cameras.enumerated().map { k, c in
            InstantGSFreqCamera(map: maps[k]!, viewRotation: c.viewRotation,
                                seedHash: InstantGSStatistics.seedHash(seed: 0, iteration: iteration, view: k),
                                tanFovX: c.tanFovX, tanFovY: c.tanFovY)
        }
        return FreqDraw(iteration: iteration, B: B, H: H, W: W, names: names, stack: stack, cameras: cameras,
                        freqCameras: freqCameras)
    }

    /// FreqStats fields, probe counts and loss-gradient sums of the port against a reference, one line each.
    static func compareFreqStats(_ label: String, P: Int, mine: (freq: [Int32], count: [Int32], loss: [Float]),
                                 ref: (freq: [Int32], count: [Int32], loss: [Float]), log: (String) -> Void) {
        let fields = ["accum_view_count", "eta_high_count", "eta_low_count", "split_k0", "split_k1", "split_k2"]
        func field(_ words: [Int32], _ i: Int, _ f: Int) -> Int {
            Int(UInt32(bitPattern: words[3 * i + f / 2]) >> (16 * UInt32(f % 2)) & 0xffff)
        }
        var rows = 0, rowDiff = 0
        for i in 0..<P where (0..<3).contains(where: { ref.freq[3 * i + $0] != 0 || mine.freq[3 * i + $0] != 0 }) {
            rows += 1
            if (0..<3).contains(where: { ref.freq[3 * i + $0] != mine.freq[3 * i + $0] }) { rowDiff += 1 }
        }
        log("\(label) freq_stats: \(rows) nonzero Gaussians, \(rowDiff) differ in any field")
        var parts: [String] = []
        for f in 0..<fields.count {
            var diff = 0, maxDiff = 0, sumRef = 0
            for i in 0..<P {
                let a = field(mine.freq, i, f), b = field(ref.freq, i, f)
                if a != b { diff += 1; maxDiff = Swift.max(maxDiff, abs(a - b)) }
                sumRef += b
            }
            parts.append("\(fields[f]) \(diff) (max |Δ| \(maxDiff), Σ \(sumRef))")
        }
        log("\(label) freq_stats fields differing: " + parts.joined(separator: ", "))
        let cells = Swift.min(mine.count.count, ref.count.count)
        var countParts: [String] = []
        for (f, name) in ["seen", "high"].enumerated() {
            var diff = 0, nonzero = 0, sumRef = 0, sumMine = 0
            for i in 0..<cells {
                let a = Int(UInt32(bitPattern: mine.count[i]) >> (16 * UInt32(f)) & 0xffff)
                let b = Int(UInt32(bitPattern: ref.count[i]) >> (16 * UInt32(f)) & 0xffff)
                if a != b { diff += 1 }
                if b != 0 { nonzero += 1 }
                sumRef += b
                sumMine += a
            }
            countParts.append("\(name) \(diff) differ (CUDA nonzero \(nonzero), Σ CUDA \(sumRef) / port \(sumMine))")
        }
        log("\(label) probe_count of \(cells) cells: " + countParts.joined(separator: ", "))
        log("\(label) probe_lossgrad_sum: \(compare(mine.loss, ref.loss)) \(topRelative(mine.loss, ref.loss, fraction: 0.01))")
    }

    /// Checks the frequency statistics and probes: (1) isolated at iterations 20 and 180 (CUDA raster buffers of the
    /// step, its storage after the Adam step and the statistics before it, with the port's structure-tensor maps);
    /// (2) the port's whole train_step(180) from the storage after step 179 with the frequency hook, against the
    /// CUDA raster buffers, statistics and storage after step 180 of the same run.
    static func checkFrequencyStatistics(dump: URL, options: [String], log: (String) -> Void) throws {
        let dev = InstantGSDevice.shared
        let scene = try InstantGSScene.load(directory: dump.appendingPathComponent("d0/export"))
        let d3 = dump.appendingPathComponent("d3")
        if options.contains("sh-rest") {
            try isolatedSHRestStep(dump: dump, scene: scene, options: options, dev: dev, log: log)
            return
        }
        try isolatedFrequencyStatistics(dump: dump, scene: scene, iteration: 20,
                                        start: d3.appendingPathComponent("iter_0010_after_step"), options: options, log: log)
        try isolatedFrequencyStatistics(dump: dump, scene: scene, iteration: 180,
                                        start: d3.appendingPathComponent("iter_0179_after_step"), options: options, log: log)
        try wholeStepFrequencyStatistics(dump: dump, scene: scene, options: options, dev: dev, log: log)
    }

    static func isolatedFrequencyStatistics(dump: URL, scene: InstantGSScene, iteration: Int, start: URL, options: [String],
                                            log: (String) -> Void) throws {
        let dev = InstantGSDevice.shared
        let folder = dump.appendingPathComponent(String(format: "d3/freq_iter_%04d", iteration))
        let raster = folder.appendingPathComponent("raster"), storage = folder.appendingPathComponent("storage")
        let info = try JSONSerialization.jsonObject(with: Data(contentsOf: raster.appendingPathComponent("dump.json"))) as! [String: Any]
        let B = info["batch"] as! Int, P = info["P"] as! Int
        let draw = try freqDraw(dump: dump, scene: scene, iteration: iteration, options: options, dev: dev)
        precondition(draw.B == B && draw.H == info["height"] as! Int && draw.W == info["width"] as! Int)
        let label = "iteration \(iteration)"

        // Raster buffers of the CUDA step.
        let means = try NPYFile(in: raster, "means2D_xy").floats()
        let conic = try NPYFile(in: raster, "conic_ab_c_opacity_fp16").floats()
        var packed = [UInt8](repeating: 0, count: B * P * 16)
        packed.withUnsafeMutableBytes { raw in
            for i in 0..<(B * P) {
                raw.storeBytes(of: means[2 * i], toByteOffset: 16 * i, as: Float.self)
                raw.storeBytes(of: means[2 * i + 1], toByteOffset: 16 * i + 4, as: Float.self)
                for k in 0..<4 { raw.storeBytes(of: Float16(conic[4 * i + k]).bitPattern, toByteOffset: 16 * i + 8 + 2 * k, as: UInt16.self) }
            }
        }
        let dMean = try NPYFile(in: raster, "dL_dmean2D").floats(), dConic = try NPYFile(in: raster, "dL_dconic2D_abc").floats()
        let dColor = try NPYFile(in: raster, "dL_dcolors").floats()
        var records = [Float](repeating: 0, count: B * P * 8)
        for i in 0..<(B * P) {
            records[8 * i] = dMean[2 * i]; records[8 * i + 1] = dMean[2 * i + 1]
            for k in 0..<3 { records[8 * i + 2 + k] = dConic[3 * i + k]; records[8 * i + 5 + k] = dColor[3 * i + k] }
        }
        let initial = try FreqStatsState(start)
        precondition(initial.freq.count == P * 3)
        log(String(format: "%@ start (%@): freq_stats nonzero %d, probe_count nonzero %d", label, start.lastPathComponent,
                   initial.freq.filter { $0 != 0 }.count, initial.count.filter { $0 != 0 }.count))
        let freqStats = dev.buffer(initial.freq), probeCount = dev.buffer(initial.count), probeLoss = dev.buffer(initial.loss)
        let cov = try NPYFile(in: raster, "cov2D_depth_xx_xy_yy_depth_maxThit").floats()
        let opacity = try NPYFile(in: storage, "opacity_raw").floats()
        let buffers = InstantGSFreqBuffers(
            visibility: dev.buffer(try NPYFile(in: raster, "visibility_filter_bits").array(Int32.self)),
            cov2DDepth: dev.buffer(cov), means2DConicOpacity: dev.buffer(packed), opacityRaw: dev.buffer(opacity),
            scalingRaw: dev.buffer(try NPYFile(in: storage, "scaling_raw").floats()),
            rotationRaw: dev.buffer(try NPYFile(in: storage, "rotation_raw").floats()),
            projectedGrads: dev.buffer(records),
            pixelGradient: dev.buffer(try NPYFile(in: raster, "gradient_px2_raw_fp16").array(Float16.self)),
            freqStats: freqStats, probeCount: probeCount, probeLossgradSum: probeLoss,
            probeSlot: dev.buffer(try NPYFile(in: raster, "stat_probe_slot").array(Int32.self)))
        var times: [Double] = []
        func run(_ settings: InstantGSFreqSettings, serial: Bool) throws -> (freq: [Int32], count: [Int32], loss: [Float]) {
            memcpy(freqStats.contents(), initial.freq, initial.freq.count * 4)
            memcpy(probeCount.contents(), initial.count, initial.count.count * 4)
            memcpy(probeLoss.contents(), initial.loss, initial.loss.count * 4)
            let cb = dev.queue.makeCommandBuffer()!
            let e = cb.makeComputeCommandEncoder()!
            try InstantGSStatistics.encodeUpdate(e, device: dev, views: B, points: P, imageHeight: draw.H, imageWidth: draw.W,
                                                 cameras: draw.freqCameras, settings: settings, buffers: buffers, probes: true,
                                                 serialProbes: serial)
            e.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let error = cb.error { throw error }
            times.append((cb.gpuEndTime - cb.gpuStartTime) * 1000)
            return (freqStats.array(Int32.self, count: initial.freq.count), probeCount.array(Int32.self, count: initial.count.count),
                    probeLoss.array(Float.self, count: initial.loss.count))
        }

        let settings = InstantGSFreqSettings(options: InstantGSOptions())
        let hits = stride(from: 4, to: cov.count, by: 5).filter { cov[$0] != 0 }.count
        let gate = opacity.filter { 1 / (1 + Foundation.exp(-$0)) > Float(settings.freqOpacityThreshold) }.count
        log("\(label): \(hits) max-T hits over \(B) views, \(gate) Gaussians above the opacity threshold")

        // The 8-lane probe groups against one thread per Gaussian (bit-equal expected); at iteration 20 with the
        // opacity and gradient gates open, as nothing passes them there.
        var selfSettings = settings
        if iteration == 20 {
            selfSettings.freqOpacityThreshold = 0
            selfSettings.freqGradThreshold = 0
        }
        let grouped = try run(selfSettings, serial: false), serial = try run(selfSettings, serial: true)
        let active = zip(grouped.freq, initial.freq).enumerated().filter { $0.offset % 3 == 0 && $0.element.0 != $0.element.1 }.count
        let lossEqual = zip(grouped.loss, serial.loss).filter { $0.0.bitPattern == $0.1.bitPattern }.count
        log(String(format: "%@ probe groups vs one thread per Gaussian (%@%d Gaussians updated): freq_stats %@, probe_count %@, probe_lossgrad %d of %d bit-equal",
                   label, iteration == 20 ? "gates open, " : "", active, grouped.freq == serial.freq ? "equal" : "DIFFER",
                   grouped.count == serial.count ? "equal" : "DIFFER", lossEqual, grouped.loss.count))

        times = []
        var mine = try run(settings, serial: false)
        for _ in 0..<2 { mine = try run(settings, serial: false) }
        let ref = (freq: try NPYFile(in: raster, "stat_freq_stats").array(Int32.self),
                   count: try NPYFile(in: raster, "stat_probe_count").array(Int32.self),
                   loss: try NPYFile(in: raster, "stat_probe_lossgrad_sum").floats())
        compareFreqStats("\(label) isolated", P: P, mine: mine, ref: ref, log: log)
        log(String(format: "%@ update time %@ ms (GPU, %d views, probes)", label,
                   times.map { String(format: "%.2f", $0) }.joined(separator: "/"), B))
    }

    /// The port's train_step(180) from the CUDA storage after step 179, with the frequency-statistics hook.
    /// `stats sh-rest`: step 180 from `iter_0179_after_step` with CUDA's projected gradients, abs gradients, opacity
    /// gradients and visibility (freq_iter_0180/raster, the same CUDA run) substituted before the fused preprocess
    /// backward + Adam, so only the SH backward and the SH-rest / SH Adam update run on the port's side; the SH-rest
    /// records, block exponents and SH Adam words are compared with freq_iter_0180/storage.
    static func isolatedSHRestStep(dump: URL, scene: InstantGSScene, options: [String], dev: InstantGSDevice,
                                   log: (String) -> Void) throws {
        let iteration = 180
        let d3 = dump.appendingPathComponent("d3")
        let start = d3.appendingPathComponent("iter_0179_after_step")
        let raster = d3.appendingPathComponent("freq_iter_0180/raster"), after = d3.appendingPathComponent("freq_iter_0180/storage")
        let draw = try freqDraw(dump: dump, scene: scene, iteration: iteration, options: options, dev: dev)
        let B = draw.B
        let storage = try InstantGSStorage.load(dump: start, capacity: 2_000_000, device: dev)
        let P = storage.count
        let schedule = InstantGSSchedule(options: InstantGSOptions())
        let it = schedule.settings[iteration]
        let extent = scene.radius
        let xyzInit = Double(Float(0.00016) * extent), xyzFinal = Double(Float(5e-6) * extent)
        let lrs = (xyz: exponLR(xyzInit, xyzFinal, step: iteration, steps: 1000, float32: true), dc: 0.0025, opacity: 0.05,
                   scale: exponLR(0.04, 0.01, step: iteration, steps: 1000, float32: false),
                   rotation: exponLR(0.004, 0.002, step: iteration, steps: 1000, float32: false), sh: 0.00065)
        var settings = InstantGSStepSettings(
            degree: it.shDegree, collectDensificationStats: it.collectDensificationStats,
            collectFrequencyStats: false, entropyWeight: Float(it.entropyWeight), sparse: it.useSparseAdam,
            scaleReg: Float(it.scaleReg), rates: .at(step: iteration, lrs: lrs, beta1: 0.6, beta2: 0.9985), beta1: Float(0.6),
            beta2: Float(0.9985), eps: Float(1e-8), adamStep: iteration, lambdaDSSIM: 0.2, lambdaL2: 6.0)
        settings.densificationStatsBound = storage.hasDensificationStatistics
        let dMean = try NPYFile(in: raster, "dL_dmean2D").floats(), dConic = try NPYFile(in: raster, "dL_dconic2D_abc").floats()
        let dColor = try NPYFile(in: raster, "dL_dcolors").floats()
        var records = [Float](repeating: 0, count: B * P * 8)
        for i in 0..<(B * P) {
            records[8 * i] = dMean[2 * i]; records[8 * i + 1] = dMean[2 * i + 1]
            for k in 0..<3 { records[8 * i + 2 + k] = dConic[3 * i + k]; records[8 * i + 5 + k] = dColor[3 * i + k] }
        }
        let refRecords = dev.buffer(records)
        let refAbs = dev.buffer(try NPYFile(in: raster, "dL_dmean2D_abs").floats())
        let refOpacity = dev.buffer(try NPYFile(in: raster, "dL_dopacity_summed_over_views").floats())
        let refVisibility = dev.buffer(try NPYFile(in: raster, "visibility_filter_bits").array(Int32.self))
        var hooks = InstantGSTrainingHooks()
        hooks.beforeOptimizer = { cb, context in
            let blit = cb.makeBlitCommandEncoder()!
            blit.copy(from: refRecords, sourceOffset: 0, to: context.projectedGrads!, destinationOffset: 0, size: B * P * 32)
            blit.copy(from: refAbs, sourceOffset: 0, to: context.absGrads!, destinationOffset: 0, size: B * P * 8)
            blit.copy(from: refOpacity, sourceOffset: 0, to: context.opacityGrads!, destinationOffset: 0, size: P * 4)
            blit.copy(from: refVisibility, sourceOffset: 0, to: context.visibility, destinationOffset: 0,
                      size: refVisibility.length)
            blit.endEncoding()
        }
        let stepper = InstantGSStepper(device: dev, extent: extent)
        let cb = try stepper.encodeStep(
            storage: storage, cameras: draw.cameras,
            targets: InstantGSStepTargets(buffer: draw.stack, offsets: (0..<B).map { $0 * 3 * draw.cameras[0].width * draw.cameras[0].height }),
            settings: settings, entropy: InstantGSEntropyCounters(device: dev), ema: nil, frequency: nil,
            iteration: iteration, hooks: hooks)
        cb.waitUntilCompleted()
        if let error = cb.error { throw error }
        log("sh-rest step \(iteration) (degree \(it.shDegree), CUDA projected gradients and visibility substituted), P \(P)")
        for (name, buffer, n) in [("xyz", storage.xyz, 3), ("dc", storage.dc, 3), ("opacity_raw", storage.opacity, 1),
                                  ("scaling_raw", storage.scale, 3), ("rotation_raw", storage.rotation, 4)] {
            log("  \(name) after step: \(compare(buffer.array(Float.self, count: P * n), try NPYFile(in: after, name).floats()))")
        }
        // SH-rest records [blocks, 47, 32]: rows 0..44 codes (3 rows per coefficient), rows 45-46 the exponent bytes.
        let rest = try NPYFile(in: after, "sh_rest_records_int8").array(Int8.self)
        let mineRest = storage.shRest.array(Int8.self, count: rest.count)
        log("  \(describeSHRest(mineRest, rest))")
        let adamWords = try NPYFile(in: after, "adam_sh_state_words_int32").array(Int32.self)
        let mineWords = storage.shState.array(Int32.self, count: adamWords.count)
        let adamExp = try NPYFile(in: after, "adam_sh_exponent_records_int8").array(Int8.self)
        let mineExp = storage.shExponents.array(Int8.self, count: adamExp.count)
        log("  sh adam words: \(zip(mineWords, adamWords).filter { $0.0 != $0.1 }.count) of \(adamWords.count) differ; "
            + "exponent bytes: \(zip(mineExp, adamExp).filter { $0.0 != $0.1 }.count) of \(adamExp.count) differ")
    }

    /// SH-rest record bytes compared: codes (rows 0..44: rows 3c, 3c+1 the (red, green) pairs, row 3c+2 blue) and the
    /// exponent bytes (rows 45-46, one (r, g, b, unused) word per coefficient), with the code differences that sit in
    /// a (block, coefficient, channel) whose exponent differs counted apart.
    static func describeSHRest(_ mine: [Int8], _ ref: [Int8]) -> String {
        let blocks = ref.count / (47 * 32)
        var codeDiff = 0, exponentDiff = 0, byOne = 0, maxCode = 0, inShifted = 0, maxOutside = 0
        var shifted = Set<Int>()
        for b in 0..<blocks {
            let expBase = (b * 47 + 45) * 32
            for c in 0..<15 {
                for ch in 0..<3 where mine[expBase + 4 * c + ch] != ref[expBase + 4 * c + ch] {
                    exponentDiff += 1
                    shifted.insert((b * 15 + c) * 3 + ch)
                }
            }
            for row in 0..<45 {
                let c = row / 3
                for lane in 0..<32 {
                    let k = (b * 47 + row) * 32 + lane
                    guard mine[k] != ref[k] else { continue }
                    codeDiff += 1
                    let d = abs(Int(mine[k]) - Int(ref[k]))
                    maxCode = Swift.max(maxCode, d)
                    if d == 1 { byOne += 1 }
                    let ch = row % 3 == 2 ? 2 : (lane % 2)
                    if shifted.contains((b * 15 + c) * 3 + ch) { inShifted += 1 } else { maxOutside = Swift.max(maxOutside, d) }
                }
            }
        }
        return "sh rest codes: \(codeDiff) of \(blocks * 45 * 32) bytes differ (\(byOne) by 1, max |Δ| \(maxCode)); "
            + "\(inShifted) of them in a (block, coefficient, channel) whose exponent differs (max |Δ| elsewhere \(maxOutside)); "
            + "exponent bytes differ: \(exponentDiff) of \(blocks * 45)"
    }

    static func wholeStepFrequencyStatistics(dump: URL, scene: InstantGSScene, options: [String], dev: InstantGSDevice,
                                             log: (String) -> Void) throws {
        let iteration = 180
        let d3 = dump.appendingPathComponent("d3")
        let start = d3.appendingPathComponent("iter_0179_after_step")
        let raster = d3.appendingPathComponent("freq_iter_0180/raster"), after = d3.appendingPathComponent("freq_iter_0180/storage")
        func ref(_ folder: URL, _ name: String) throws -> [Float] { try NPYFile(in: folder, name).floats() }
        let draw = try freqDraw(dump: dump, scene: scene, iteration: iteration, options: options, dev: dev)
        let B = draw.B
        let storage = try InstantGSStorage.load(dump: start, capacity: 2_000_000, device: dev)
        let P = storage.count
        let initial = try FreqStatsState(start)
        let freqStats = dev.buffer(initial.freq), probeCount = dev.buffer(initial.count), probeLoss = dev.buffer(initial.loss)
        let schedule = InstantGSSchedule(options: InstantGSOptions())
        let it = schedule.settings[iteration]
        let extent = scene.radius
        let xyzInit = Double(Float(0.00016) * extent), xyzFinal = Double(Float(5e-6) * extent)
        let lrs = (xyz: exponLR(xyzInit, xyzFinal, step: iteration, steps: 1000, float32: true), dc: 0.0025, opacity: 0.05,
                   scale: exponLR(0.04, 0.01, step: iteration, steps: 1000, float32: false),
                   rotation: exponLR(0.004, 0.002, step: iteration, steps: 1000, float32: false), sh: 0.00065)
        let settings = InstantGSStepSettings(
            degree: it.shDegree, collectDensificationStats: it.collectDensificationStats,
            collectFrequencyStats: it.collectFrequencyStats, entropyWeight: Float(it.entropyWeight), sparse: it.useSparseAdam,
            scaleReg: Float(it.scaleReg), rates: .at(step: iteration, lrs: lrs, beta1: 0.6, beta2: 0.9985), beta1: Float(0.6),
            beta2: Float(0.9985), eps: Float(1e-8), adamStep: iteration, lambdaDSSIM: 0.2, lambdaL2: 6.0)
        let frequency = InstantGSStepFrequencyStatistics(
            cameras: draw.freqCameras, settings: InstantGSFreqSettings(options: InstantGSOptions()), freqStats: freqStats,
            probeCount: probeCount, probeLossgradSum: probeLoss, probeSlot: dev.buffer(initial.slot), probes: true)
        let stepper = InstantGSStepper(device: dev, extent: extent)
        let t0 = Date()
        try stepper.step(storage: storage, cameras: draw.cameras, targets: draw.stack, settings: settings, frequency: frequency)
        log(String(format: "whole step %d (degree %d, densification stats %@, entropy %g, sparse %@): %.1f ms, P %d",
                   iteration, it.shDegree, it.collectDensificationStats ? "on" : "off", it.entropyWeight,
                   it.useSparseAdam ? "on" : "off", Date().timeIntervalSince(t0) * 1000, P))

        // Forward statistics: cov2D_depth (visible splats) and the max-T hits of the backward.
        let state = stepper.raster.state
        let words = (P + 31) / 32
        let vis = state.buffer("visibility", bytes: B * words * 4).array(UInt32.self, count: B * words)
        let refVis = try NPYFile(in: raster, "visibility_filter_bits").array(Int32.self)
        let visDiff = zip(vis, refVis).map { ($0.0 ^ UInt32(bitPattern: $0.1)).nonzeroBitCount }.reduce(0, +)
        func visible(_ splat: Int) -> Bool {
            let idx = splat % P
            return (vis[(splat / P) * words + idx / 32] >> UInt32(idx % 32)) & 1 != 0
        }
        let cov = state.buffer("cov2D_depth", bytes: B * P * 20).array(Float.self, count: B * P * 5)
        let refCov = try ref(raster, "cov2D_depth_xx_xy_yy_depth_maxThit")
        log("whole step visibility: \(visDiff) of \(B * P) splat bits differ")
        for (k, name) in ["cov xx", "cov xy", "cov yy", "depth"].enumerated() {
            let a = stride(from: k, to: cov.count, by: 5).map { cov[$0] }, b = stride(from: k, to: refCov.count, by: 5).map { refCov[$0] }
            log("whole step \(name) (visible): \(compare(a, b) { visible($0) })")
        }
        var hitsMine = 0, hitsRef = 0, hitsBoth = 0
        var hitFlip = Set<Int>()
        for i in 0..<(B * P) where visible(i) {
            let a = cov[5 * i + 4] != 0, b = refCov[5 * i + 4] != 0
            if a { hitsMine += 1 }
            if b { hitsRef += 1 }
            if a && b { hitsBoth += 1 }
            if a != b { hitFlip.insert(i % P) }
        }
        log("whole step max-T hits: port \(hitsMine), CUDA \(hitsRef), both \(hitsBoth)")
        let records = stepper.projected.array(Float.self, count: B * P * 8)
        let mean2DGrad = (0..<(B * P * 2)).map { (k: Int) -> Float in records[(k / 2) * 8 + k % 2] }
        let refMean2DGrad = try ref(raster, "dL_dmean2D")
        log("whole step dL_dmean2D (visible): \(topRelative(mean2DGrad, refMean2DGrad, fraction: 0.01) { visible($0 / 2) })")

        // Statistics after the step.
        let refStats = (freq: try NPYFile(in: raster, "stat_freq_stats").array(Int32.self),
                        count: try NPYFile(in: raster, "stat_probe_count").array(Int32.self),
                        loss: try ref(raster, "stat_probe_lossgrad_sum"))
        let mineFreq = freqStats.array(Int32.self, count: initial.freq.count)
        compareFreqStats("whole step", P: P, mine: (mineFreq, probeCount.array(Int32.self, count: initial.count.count),
                                                    probeLoss.array(Float.self, count: initial.loss.count)),
                         ref: refStats, log: log)
        let differing = (0..<P).filter { (i: Int) -> Bool in
            (3 * i..<3 * i + 3).contains { (k: Int) -> Bool in mineFreq[k] != refStats.freq[k] }
        }
        let flipped = differing.filter { hitFlip.contains($0) }.count
        log("whole step freq_stats: \(flipped) of the \(differing.count) differing Gaussians have a max-T hit that flipped in some view")

        // Storage after the step.
        for (name, buffer, n) in [("xyz", storage.xyz, 3), ("dc", storage.dc, 3), ("opacity_raw", storage.opacity, 1),
                                  ("scaling_raw", storage.scale, 3), ("rotation_raw", storage.rotation, 4)] {
            log("whole step \(name) after step: \(compare(buffer.array(Float.self, count: P * n), try ref(after, name)))")
        }
        let density = storage.density.array(UInt32.self, count: P * 3)
        let refDensity = try NPYFile(in: raster, "stat_densification_statistics").array(Int32.self)
        let accum = (0..<(P * 2)).map { (k: Int) -> Float in Float(bitPattern: density[(k / 2) * 3 + k % 2]) }
        let refAccum = (0..<(P * 2)).map { (k: Int) -> Float in
            let word = refDensity[(k / 2) * 3 + k % 2]
            return Float(bitPattern: UInt32(bitPattern: word))
        }
        let wordDiff = (0..<P).filter { (i: Int) -> Bool in
            let k = 3 * i + 2
            return density[k] != UInt32(bitPattern: refDensity[k])
        }.count
        log("whole step densification accum: \(compare(accum, refAccum)); count words: \(wordDiff) of \(P) differ")
        let rest = try NPYFile(in: after, "sh_rest_records_int8").array(Int8.self)
        let mineRest = storage.shRest.array(Int8.self, count: rest.count)
        let restDiff = zip(mineRest, rest).filter { $0.0 != $0.1 }
        log("whole step sh rest records: \(restDiff.count) of \(rest.count) bytes differ, max |Δ| \(restDiff.map { abs(Int($0.0) - Int($0.1)) }.max() ?? 0), \(restDiff.filter { abs(Int($0.0) - Int($0.1)) == 1 }.count) by 1")
        log("whole step \(describeSHRest(mineRest, rest))")
    }
}
