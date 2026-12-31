// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import Metal

/// Component checks of the InstantGS port against tensors dumped from the CUDA reference (CLI
/// `instantgs-parity <dump folder>`). Each check prints max / mean absolute differences and the share of
/// exactly equal elements.
public enum InstantGSParity {
    struct Stats: CustomStringConvertible {
        var maxAbs: Float = 0
        var sumAbs: Double = 0
        var equal = 0
        var count = 0
        var worst = -1
        var sumRef: Double = 0
        var signFlips = 0
        mutating func add(_ a: Float, _ b: Float, index: Int) {
            let d = abs(a - b)
            sumRef += Double(abs(b).isFinite ? abs(b) : 0)
            if (a > 0 && b < 0) || (a < 0 && b > 0) { signFlips += 1 }
            if d.isNaN || d > maxAbs { maxAbs = d.isNaN ? .infinity : d; worst = index }
            sumAbs += Double(d.isFinite ? d : 0)
            if a == b || (a.isNaN && b.isNaN) { equal += 1 }
            count += 1
        }
        var description: String {
            String(format: "max %.3g mean %.3g rel %.2e exact %.2f%% signflip %.3f%% (n=%d, worst #%d)", maxAbs,
                   count > 0 ? sumAbs / Double(count) : 0, sumRef > 0 ? sumAbs / sumRef : 0,
                   count > 0 ? 100 * Double(equal) / Double(count) : 0,
                   count > 0 ? 100 * Double(signFlips) / Double(count) : 0, count, worst)
        }
    }

    /// Relative error over the entries whose reference magnitude is in the top `fraction`.
    static func topRelative(_ a: [Float], _ b: [Float], fraction: Double, mask: ((Int) -> Bool)? = nil) -> String {
        var idx: [Int] = []
        for i in 0..<Swift.min(a.count, b.count) where mask?(i) ?? true { idx.append(i) }
        idx.sort { abs(b[$0]) > abs(b[$1]) }
        let k = Swift.max(1, Int(Double(idx.count) * fraction))
        var num = 0.0, den = 0.0, flips = 0
        for i in idx.prefix(k) {
            num += Double(abs(a[i] - b[i])); den += Double(abs(b[i]))
            if (a[i] > 0) != (b[i] > 0) { flips += 1 }
        }
        return String(format: "top %.1f%%: rel %.2e signflip %d/%d", fraction * 100, den > 0 ? num / den : 0, flips, k)
    }

    static func compare(_ a: [Float], _ b: [Float], mask: ((Int) -> Bool)? = nil) -> Stats {
        var s = Stats()
        for i in 0..<Swift.min(a.count, b.count) where mask?(i) ?? true { s.add(a[i], b[i], index: i) }
        return s
    }

    /// Loads a storage dump (xyz, dc, raw opacity / scale / rotation, sh-rest records) into scene buffers.
    static func loadScene(_ folder: URL, dev: InstantGSDevice, degree: Int) throws -> InstantGSSceneBuffers {
        let npy = NPYFolder(folder)
        let xyz = try npy("xyz"), dc = try npy("dc"), opacity = try npy("opacity_raw")
        let scale = try npy("scaling_raw"), rotation = try npy("rotation_raw")
        let rest = try npy("sh_rest_records_int8")
        let n = xyz.shape[0]
        return InstantGSSceneBuffers(
            xyz: dev.buffer(xyz.array(Float.self)), scales: dev.buffer(scale.array(Float.self)),
            rotations: dev.buffer(rotation.array(Float.self)), opacities: dev.buffer(opacity.array(Float.self)),
            dc: dev.buffer(dc.array(Float.self)), shRest: dev.buffer(rest.array(Int8.self)), count: n, degree: degree)
    }

    struct UnknownComponent: Error, CustomStringConvertible {
        let name: String
        var description: String { "unknown instantgs-parity component \(name)" }
    }

    /// Runs one component check (`nil` or `step`: forward, loss, backward and Adam at step 1). Each component's
    /// check lives in its own `InstantGSParity+<Component>.swift`; `options` are the extra CLI arguments.
    public static func run(dump: URL, component: String?, options: [String], log: (String) -> Void) throws {
        switch component {
        case nil, "step": try run(dump: dump, fusedDownscale: !options.contains("unfused-downscale"), log: log)
        case "init": try checkInitialization(dump: dump, options: options, log: log)
        case "structure": try checkStructureTensor(dump: dump, options: options, log: log)
        case "stats": try checkFrequencyStatistics(dump: dump, options: options, log: log)
        case "densify": try checkDensification(dump: dump, options: options, log: log)
        case "train": try checkTraining(dump: dump, options: options, log: log)
        case "resize": try checkResize(options: options, log: log)
        case let other?: throw UnknownComponent(name: other)
        }
    }

    /// `instantgs-parity <dump> resize <image> <resolution> <reference.raw> ...`: the image decoded at `--resolution`
    /// (image_shape + Pillow's bicubic resize) against a CHW uint8 reference written by Pillow
    /// (`Image.open(p).convert("RGB").resize((w, h))`, upstream's decode fallback); triples repeat.
    static func checkResize(options: [String], log: (String) -> Void) throws {
        var i = 0
        while i + 2 < options.count {
            let url = URL(fileURLWithPath: options[i])
            guard let resolution = Int(options[i + 1]) else { break }
            let reference = [UInt8](try Data(contentsOf: URL(fileURLWithPath: options[i + 2])))
            let t0 = Date()
            let image = try InstantGSScene.loadImageCHW(url, resolution: resolution)
            let ms = Date().timeIntervalSince(t0) * 1000
            var differ = 0, maxDiff = 0
            if reference.count == image.bytes.count {
                for k in 0..<reference.count where reference[k] != image.bytes[k] {
                    differ += 1
                    maxDiff = Swift.max(maxDiff, abs(Int(reference[k]) - Int(image.bytes[k])))
                }
            }
            log("resize \(url.lastPathComponent) -r \(resolution): \(image.width)x\(image.height), "
                + (reference.count == image.bytes.count ? "\(differ) of \(reference.count) bytes differ (max \(maxDiff))"
                   : "reference has \(reference.count) bytes") + String(format: ", %.0f ms", ms))
            i += 3
        }
    }

    /// The step-1 check (option `unfused-downscale`: the 1/4 targets without the torch-CUDA FMA accumulation).
    public static func run(dump: URL, fusedDownscale: Bool = true, log: (String) -> Void) throws {
        let dev = InstantGSDevice.shared
        log("InstantGS parity on \(dev.device.name), dump \(dump.path)")
        let scene = try InstantGSScene.load(directory: dump.appendingPathComponent("d0/export"))
        log(String(format: "scene: %d views, %d points, radius %.7f", scene.views.count, scene.points.count / 3,
                   scene.radius))
        let plan = try JSONSerialization.jsonObject(with: Data(contentsOf: dump.appendingPathComponent("d0/batch_plan.json")))
            as! [String: Any]
        let batches = plan["batches"] as! [[String: Any]]
        let first = batches[0]
        let names = first["images"] as! [String]
        let W = first["width"] as! Int, H = first["height"] as! Int
        let byName = Dictionary(uniqueKeysWithValues: scene.views.map { ($0.name, $0) })
        let cameras = names.map { byName[$0]!.camera.resized(width: W, height: H) }

        // Camera batches from the replicated Python random, against the plan of the reference run.
        let schedule = InstantGSSchedule(options: InstantGSOptions())
        let sampled = InstantGSCameraBatches.sample(viewCount: scene.views.count, schedule: schedule, iterations: 1000)
        var batchMismatch = 0
        for (k, b) in batches.enumerated() {
            let names = (b["images"] as! [String])
            if sampled[k].map({ scene.views[$0].name }) != names { batchMismatch += 1 }
            let res = b["resolution_index"] as! Int
            if schedule.settings[k + 1].resolutionIndex != res || schedule.settings[k + 1].batchSize != names.count { batchMismatch += 1 }
        }
        log("camera batches (Python random replica + schedule) vs plan: \(batchMismatch) of \(batches.count) iterations differ")
        let planEvents = plan["density_iterations"] as! [String: [String: Bool]]
        var eventMismatch = abs(planEvents.count - schedule.densityEvents.count)
        for (key, e) in planEvents {
            let mine = schedule.densityEvents[Int(key)!] ?? InstantGSSchedule.DensityEvent()
            if mine != InstantGSSchedule.DensityEvent(structureDensify: e["structure_densify"]!, longAxisSplit: e["long_axis_split"]!,
                                                      reset: e["reset"]!, prune: e["prune"]!) { eventMismatch += 1 }
        }
        var shMismatch = 0
        let planSH = (plan["sh_degrees"] as! [String: Int]).reduce(into: [Int: Int]()) { $0[Int($1.key)!] = $1.value }
        var degree = 0
        for i in 1...1000 {
            degree = planSH[i] ?? degree
            if schedule.settings[i].shDegree != degree { shMismatch += 1 }
        }
        log("density events vs plan: \(eventMismatch) of \(planEvents.count) differ; SH degree vs plan: \(shMismatch) of 1000 iterations differ")

        let sceneBuffers = try loadScene(dump.appendingPathComponent("d1"), dev: dev, degree: 0)
        let raster = InstantGSRasterizer(device: dev)
        var settings = InstantGSRasterizer.DrawSettings(depthScale: scene.radius)
        settings.training = true
        let t0 = Date()
        try raster.forward(scene: sceneBuffers, cameras: cameras, settings: settings)
        log(String(format: "forward: %d pairs, %d tiles, split cap %d, %.1f ms", raster.state.pairCount,
                   raster.state.totalTiles, raster.state.splitCap, Date().timeIntervalSince(t0) * 1000))
        do {
            // The backward's bucket work order (bucketWorkOrderCUDA) vs a host replica: the window's buckets as a
            // stable partition into full / half-full or more / short by predicted fill; `IGS_BUCKET_STATS=1` adds
            // the bucket fill of the draw.
            let st = raster.state
            let tiles = st.totalTiles
            let ranges = st.buffer("ranges", bytes: tiles * 8).array(SIMD2<UInt32>.self, count: tiles)
            let offsets = st.buffer("bucket_offsets", bytes: tiles * 4).array(UInt32.self, count: tiles)
            let plan = st.buffer("image_plan", bytes: 8).array(UInt32.self, count: 2)
            let span = 1 << Int(plan[1])
            let total = Int(Swift.min(offsets[tiles - 1], UInt32(st.bucketCapacity)))
            let window = Swift.min(InstantGSRasterizer.workOrderWindow, total)
            let base = total - window
            var classes: [[UInt32]] = [[], [], []]
            var tile = 0
            for b in base..<total {
                while Int(offsets[tile]) <= b { tile += 1 }
                var predicted = span
                if b + 1 == Int(offsets[tile]) {
                    predicted = Int((ranges[tile].y &- ranges[tile].x &- 1) & UInt32(span - 1)) + 1
                }
                classes[predicted >= span ? 0 : predicted >= span / 2 ? 1 : 2].append(UInt32(b))
            }
            let expected = classes.flatMap { $0 }
            let queue = st.buffer("bucket_queue", bytes: 8).array(UInt32.self, count: 2)
            let order = st.buffer("work_order", bytes: Swift.max(1, Swift.min(st.bucketCapacity,
                InstantGSRasterizer.workOrderWindow)) * 4).array(UInt32.self, count: window)
            let differ = zip(order, expected).filter { $0 != $1 }.count
            log("bucket work order vs host replica: \(total) buckets, window \(window) from \(queue[1]) (host \(base)), "
                + "full \(classes[0].count) / half \(classes[1].count) / short \(classes[2].count), \(differ) differ")
            if ProcessInfo.processInfo.environment["IGS_BUCKET_STATS"] == "1" {
                let maxContrib = st.buffer("max_contrib", bytes: tiles * 4).array(UInt32.self, count: tiles)
                var counts: [Int] = []
                for t in 0..<tiles {
                    let first = t == 0 ? 0 : Int(offsets[t - 1])
                    let n = Int(offsets[t]) - first
                    let len = Int(ranges[t].y - ranges[t].x)
                    for k in 0..<n {
                        let begin = k * span
                        counts.append(Swift.max(0, Swift.min(Swift.min(begin + span, len), Int(maxContrib[t])) - begin))
                    }
                }
                let full = counts.filter { $0 == span }.count, empty = counts.filter { $0 == 0 }.count
                let work = counts.reduce(0, +)
                log("buckets: \(counts.count) (span \(span)), full \(full), empty \(empty), mean fill "
                    + String(format: "%.1f", Double(work) / Double(Swift.max(1, counts.count))))
            }
        }
        let r2 = dump.appendingPathComponent("d2/raster")
        let refColor = try NPYFile(in: r2, "color_float32_B3HW").floats()
        let color = raster.trainingColor()
        log("forward colour vs CUDA: \(compare(color, refColor))")

        let P = sceneBuffers.count
        let B = cameras.count
        let refMeans = try NPYFile(in: r2, "means2D_xy").floats()
        let geo = raster.state.buffer("means2D_conic_opacity", bytes: B * P * 16)
        let words = (P + 31) / 32
        let vis = raster.state.buffer("visibility", bytes: B * words * 4).pointer(UInt32.self)
        let gp = geo.contents()
        var means: [Float] = []
        var conics: [Float] = []
        means.reserveCapacity(B * P * 2)
        for i in 0..<(B * P) {
            let p = gp + i * 16
            means.append(p.load(as: Float.self))
            means.append(p.load(fromByteOffset: 4, as: Float.self))
            for k in 0..<4 { conics.append(Float(p.load(fromByteOffset: 8 + 2 * k, as: Float16.self))) }
        }
        func visible(_ splat: Int) -> Bool {
            let cam = splat / P, idx = splat % P
            return (vis[cam * words + idx / 32] >> UInt32(idx % 32)) & 1 != 0
        }
        log("means2D (visible) vs CUDA: \(compare(means, refMeans) { visible($0 / 2) })")
        let refConic = try NPYFile(in: r2, "conic_ab_c_opacity_fp16").floats()
        log("conic/opacity fp16 (visible) vs CUDA: \(compare(conics, refConic) { visible($0 / 4) })")

        // Targets: the antialiased 1/4 downscale of the images.
        var targetBytes: [UInt8] = []
        for name in names {
            let image = try InstantGSScene.loadImageCHW(byName[name]!.imagePath)
            targetBytes += InstantGSScene.downscale(image.bytes, width: image.width, height: image.height,
                                                    toWidth: W, toHeight: H, fused: fusedDownscale)
        }
        let targets = dev.buffer(targetBytes)
        // Loss on the CUDA colour (so the comparison isolates the loss kernel and the targets).
        let plane = W * 2 * ((H + 1) / 2)
        let refPx2 = try NPYFile(in: r2, "color_px2_raw_fp16").array(Float16.self)
        let colorBuffer = raster.state.buffer("color_px2", bytes: B * 3 * plane * 2)
        _ = refPx2.withUnsafeBytes { memcpy(colorBuffer.contents(), $0.baseAddress!, $0.count) }
        let cb = dev.queue.makeCommandBuffer()!
        _ = try raster.encodeLoss(cb, targets: targets, settings: .init(lambdaDSSIM: 0.2, lambdaL2: 6.0))
        cb.commit()
        cb.waitUntilCompleted()
        if let e = cb.error { throw e }
        let refGradient = try NPYFile(in: r2, "gradient_float32_B3HW").floats()
        let gradient = raster.unpackPx2("gradient_px2")
        let gscale = InstantGSRasterizer.pixelGradientScale(W * H)
        log(String(format: "loss gradient (CUDA colour) vs CUDA: %@ (gradient scale %.0f)", compare(gradient, refGradient).description, gscale))

        try stepCheck(dump: dump, scene: scene, cameras: cameras, targets: targets, log: log)
    }

    /// get_expon_lr_func at `step` of `steps` (NumPy: float32 initial / final values are logged in float32).
    static func exponLR(_ initial: Double, _ final: Double, step: Int, steps: Int, float32: Bool) -> Double {
        if initial == final { return initial }
        let li = float32 ? Double(Foundation.log(Float(initial))) : Foundation.log(initial)
        let lf = float32 ? Double(Foundation.log(Float(final))) : Foundation.log(final)
        let t = Double(step) / Double(steps)
        return Foundation.exp(li * (1 - t) + lf * t)
    }

    static func stepCheck(dump: URL, scene: InstantGSScene, cameras: [InstantGSCamera], targets: MTLBuffer,
                          log: (String) -> Void) throws {
        let dev = InstantGSDevice.shared
        let storage = try InstantGSStorage.load(dump: dump.appendingPathComponent("d1"), capacity: 2_000_000, device: dev)
        let stepper = InstantGSStepper(device: dev, extent: scene.radius)
        let extent = scene.radius
        let xyzInit = Double(Float(0.00016) * extent), xyzFinal = Double(Float(5e-6) * extent)
        let lrs = (xyz: exponLR(xyzInit, xyzFinal, step: 1, steps: 1000, float32: true), dc: 0.0025, opacity: 0.05,
                   scale: exponLR(0.04, 0.01, step: 1, steps: 1000, float32: false),
                   rotation: exponLR(0.004, 0.002, step: 1, steps: 1000, float32: false), sh: 0.00065)
        let settings = InstantGSStepSettings(
            degree: 0, collectDensificationStats: true, collectFrequencyStats: false, entropyWeight: 0, sparse: true,
            scaleReg: 1e-7, rates: .at(step: 1, lrs: lrs, beta1: 0.6, beta2: 0.9985), beta1: Float(0.6), beta2: Float(0.9985),
            eps: Float(1e-8), adamStep: 1, lambdaDSSIM: 0.2, lambdaL2: 6.0)
        if ProcessInfo.processInfo.environment["IGS_PARITY_CUDA_PIXELS"] == "1" {
            // Diagnostic: the backward on the reference colour and dL/dpixel (isolates the backward kernels).
            let r2 = dump.appendingPathComponent("d2/raster")
            let color = try NPYFile(in: r2, "color_px2_raw_fp16")
            let grad = try NPYFile(in: r2, "gradient_px2_raw_fp16")
            stepper.afterLoss = { state in
                let plane = state.W * 2 * ((state.H + 1) / 2)
                let c = state.buffer("color_px2", bytes: state.B * 3 * plane * 2)
                let g = state.buffer("gradient_px2", bytes: state.B * 3 * plane * 2)
                _ = color.data.withUnsafeBytes { memcpy(c.contents(), $0.baseAddress!, $0.count) }
                _ = grad.data.withUnsafeBytes { memcpy(g.contents(), $0.baseAddress!, $0.count) }
            }
            log("(backward on the reference colour and dL/dpixel)")
        }
        let t0 = Date()
        try stepper.step(storage: storage, cameras: cameras, targets: targets, settings: settings)
        log(String(format: "train_step(1): %.1f ms", Date().timeIntervalSince(t0) * 1000))
        let r2 = dump.appendingPathComponent("d2/raster")
        let st = dump.appendingPathComponent("d2/storage")
        func ref(_ folder: URL, _ name: String) throws -> [Float] { try NPYFile(in: folder, name).floats() }
        let B = cameras.count, P = storage.count
        let records = stepper.projected.array(Float.self, count: B * P * 8)
        let visBits = stepper.raster.state.buffer("visibility", bytes: B * ((P + 31) / 32) * 4).pointer(UInt32.self)
        let words = (P + 31) / 32
        func visible(_ splat: Int) -> Bool { (visBits[(splat / P) * words + (splat % P) / 32] >> UInt32((splat % P) % 32)) & 1 != 0 }
        func column(_ k: Int, _ n: Int) -> [Float] {
            var out = [Float](repeating: 0, count: B * P * n)
            for i in 0..<(B * P) { for c in 0..<n { out[i * n + c] = records[i * 8 + k + c] } }
            return out
        }
        log("dL_dmean2D vs CUDA: \(compare(column(0, 2), try ref(r2, "dL_dmean2D")) { visible($0 / 2) })")
        for f in [0.001, 0.01, 0.1] {
            log("   dL_dmean2D \(topRelative(column(0, 2), try ref(r2, "dL_dmean2D"), fraction: f) { visible($0 / 2) })"
                + "  conic \(topRelative(column(2, 3), try ref(r2, "dL_dconic2D_abc"), fraction: f) { visible($0 / 3) })"
                + "  opacity \(topRelative(stepper.opacityGrads.array(Float.self, count: P), try ref(r2, "dL_dopacity_summed_over_views"), fraction: f))")
        }
        log("dL_dconic vs CUDA: \(compare(column(2, 3), try ref(r2, "dL_dconic2D_abc")) { visible($0 / 3) })")
        log("dL_dcolors vs CUDA: \(compare(column(5, 3), try ref(r2, "dL_dcolors")) { visible($0 / 3) })")
        log("dL_dmean2D_abs vs CUDA: \(compare(stepper.absGrads.array(Float.self, count: B * P * 2), try ref(r2, "dL_dmean2D_abs")) { visible($0 / 2) })")
        log("dL_dopacity vs CUDA: \(compare(stepper.opacityGrads.array(Float.self, count: P), try ref(r2, "dL_dopacity_summed_over_views")))")
        log("xyz after step vs CUDA: \(compare(storage.floats(storage.xyz, 3), try ref(st, "xyz")))")
        log("dc after step vs CUDA: \(compare(storage.floats(storage.dc, 3), try ref(st, "dc")))")
        log("opacity after step vs CUDA: \(compare(storage.floats(storage.opacity, 1), try ref(st, "opacity_raw")))")
        log("scale after step vs CUDA: \(compare(storage.floats(storage.scale, 3), try ref(st, "scaling_raw")))")
        log("rotation after step vs CUDA: \(compare(storage.floats(storage.rotation, 4), try ref(st, "rotation_raw")))")
        let xm = storage.mainMoments(storage.xyzMoments, storage.xyzExponents, components: 3)
        log("xyz m1 vs CUDA: \(compare(xm.m1, try ref(st, "adam_xyz_m1")))  sqrt(v): \(compare(xm.root, try ref(st, "adam_xyz_sqrt_v")))")
        let om = storage.mainMoments(storage.opacityMoments, storage.opacityExponents, components: 1)
        log("opacity m1 vs CUDA: \(compare(om.m1, try ref(st, "adam_opacity_m1")))  sqrt(v): \(compare(om.root, try ref(st, "adam_opacity_sqrt_v")))")
        let sm = storage.mainMoments(storage.scaleMoments, storage.scaleExponents, components: 3)
        log("scale m1 vs CUDA: \(compare(sm.m1, try ref(st, "adam_scale_m1")))  sqrt(v): \(compare(sm.root, try ref(st, "adam_scale_sqrt_v")))")
        let rm = storage.mainMoments(storage.rotationMoments, storage.rotationExponents, components: 4)
        log("rotation m1 vs CUDA: \(compare(rm.m1, try ref(st, "adam_rotation_m1")))  sqrt(v): \(compare(rm.root, try ref(st, "adam_rotation_sqrt_v")))")
        let shm = storage.shMoments()
        log("sh/dc m1 vs CUDA: \(compare(shm.m1, try ref(st, "adam_sh_m1_row_channel")))  sqrt(v): \(compare(shm.root, try ref(st, "adam_sh_sqrt_v_row")))")
        log("sh rest after step vs CUDA: \(compare(storage.shRestValues(), try ref(st, "sh_rest_float32_coef_channel")))")
        let density = storage.density.array(Float.self, count: P * 3)
        let refDensity = try ref(st, "density_as_float32")
        log("densification accum vs CUDA: \(compare(density, refDensity) { $0 % 3 != 2 })")
        let dw = storage.density.array(UInt32.self, count: P * 3)
        let rw = try NPYFile(in: st, "density").array(Int32.self)
        var wordMismatch = 0
        for g in 0..<P where dw[3 * g + 2] != UInt32(bitPattern: rw[3 * g + 2]) { wordMismatch += 1 }
        log("densification count words: \(wordMismatch) of \(P) differ")
    }
}
