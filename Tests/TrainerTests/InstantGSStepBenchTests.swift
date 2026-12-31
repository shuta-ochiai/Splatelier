// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The training step on a trained model that the steps leave as it is, so that two versions of a kernel do the same work:
// IGS_STEP_BENCH=<COLMAP export>,<trained PLY>[,<rounds>]. With IGS_PROFILE=1 the GPU times of the kernels. With
// IGS_STEP_BENCH_AGAINST=<folder with igs_*.metal> two sets of kernels, the folder's (A) and the bundle's (B), take the
// steps in turn, so that the GPU's clock and other work weigh on both alike; their pictures and, on the same gradients,
// their optimizer steps are first compared bit for bit. `radix` instead of a folder: A makes the tiles' lists with the
// radix sort of all pairs; `radix+<folder>`: also with the folder's kernels.

import Foundation
import Metal
import Testing
@testable import Trainer

@Suite(.serialized)
struct InstantGSStepBenchTests {
    /// The model, the views and the settings of a benchmark.
    private struct Setup {
        var scene: InstantGSScene
        var model: InstantGSParameters
        var picked: [InstantGSScene.View]
        var rounds: Int
        static let draws = [(factor: 4, batch: 4), (2, 4), (1, 4), (1, 2)]

        init(_ arguments: [String]) throws {
            scene = try InstantGSScene.load(directory: URL(fileURLWithPath: arguments[0]))
            model = try InstantGSPLY.read(URL(fileURLWithPath: arguments[1]))
            rounds = arguments.count > 2 ? Int(arguments[2])! : 4
            let views = scene.views
            picked = stride(from: 0, to: views.count, by: max(1, views.count / 8)).prefix(8).map { views[$0] }
        }

        func size(_ factor: Int) -> (width: Int, height: Int) {
            (picked[0].camera.width / factor, picked[0].camera.height / factor)
        }

        func targets(_ factor: Int) throws -> MTLBuffer {
            let (w, h) = size(factor)
            var targets: [UInt8] = []
            for view in picked {
                let image = try InstantGSScene.loadImageCHW(view.imagePath)
                for c in 0..<3 {
                    for y in 0..<h {
                        for x in 0..<w {
                            let sy = min(y * factor, image.height - 1), sx = min(x * factor, image.width - 1)
                            targets.append(image.bytes[(c * image.height + sy) * image.width + sx])
                        }
                    }
                }
            }
            return InstantGSDevice.shared.buffer(targets)
        }

        func settings(rate: Float, statistics: Bool = false) -> InstantGSStepSettings {
            let rates = InstantGSStepRates(xyz: rate, dc: rate, opacity: rate, scale: rate, rotation: rate, sh: rate,
                                           opacityLR: rate, scaleLR: rate, invBiasCorrection2Sqrt: 1)
            return InstantGSStepSettings(
                degree: 3, collectDensificationStats: statistics, collectFrequencyStats: false, entropyWeight: 0, sparse: true,
                scaleReg: 0, rates: rates, beta1: 0.9, beta2: 0.999, eps: 1e-15, adamStep: 1, lambdaDSSIM: 0.2, lambdaL2: 0)
        }
    }

    /// A stepper with its own copy of the model.
    private final class Arm {
        let device: InstantGSDevice, storage: InstantGSStorage, stepper: InstantGSStepper, entropy: InstantGSEntropyCounters
        let against: String

        init(_ setup: Setup, _ device: InstantGSDevice, against: String = "") {
            self.device = device
            self.against = against
            let model = setup.model
            storage = InstantGSStorage(capacity: model.count, count: model.count, device: device, structure: false, probes: false)
            func fill<T>(_ buffer: MTLBuffer, _ values: [T]) {
                _ = values.withUnsafeBytes { memcpy(buffer.contents(), $0.baseAddress!, min($0.count, buffer.length)) }
            }
            fill(storage.xyz, model.xyz)
            fill(storage.scale, model.scaling)
            fill(storage.rotation, model.rotation)
            fill(storage.opacity, model.opacity)
            fill(storage.dc, model.dc)
            fill(storage.shRest, model.shRest)
            stepper = InstantGSStepper(device: device, extent: setup.scene.radius)
            entropy = InstantGSEntropyCounters(device: device)
        }

        func step(_ setup: Setup, factor: Int, views: [Int], targets: MTLBuffer, settings: InstantGSStepSettings,
                  hooks: InstantGSTrainingHooks = InstantGSTrainingHooks()) throws -> Double {
            let (w, h) = setup.size(factor)
            let lists = InstantGSRasterizer.tileLists
            defer { InstantGSRasterizer.tileLists = lists }
            if against.hasPrefix("radix") { InstantGSRasterizer.tileLists = false }
            let step = try stepper.encodeStep(
                storage: storage, cameras: views.map { setup.picked[$0].camera.resized(width: w, height: h) },
                targets: InstantGSStepTargets(buffer: targets, offsets: views.map { $0 * 3 * w * h }),
                settings: settings, entropy: entropy, ema: nil, frequency: nil, hooks: hooks)
            step.waitUntilCompleted()
            try device.commandErrors.check(step)
            return step.gpuEndTime - step.gpuStartTime
        }
    }

    private static func views(_ start: Int, _ batch: Int, _ count: Int) -> [Int] { Array(start..<min(start + batch, count)) }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["IGS_STEP_BENCH"] != nil))
    func instantGSStepBench() throws {
        let env = ProcessInfo.processInfo.environment
        let setup = try Setup(env["IGS_STEP_BENCH"]!.split(separator: ",").map(String.init))
        let new = Arm(setup, .shared)
        var arms = [new]
        if let against = env["IGS_STEP_BENCH_AGAINST"] {
            let folder = against.replacingOccurrences(of: "radix+", with: "")
            let device = folder == "radix" ? .shared : try InstantGSDevice(sources: URL(fileURLWithPath: folder))
            arms = [Arm(setup, device, against: against), new]
            try compareSteps(setup, arms)
            // The same model again, for steps that leave it as it is.
            arms = arms.map { Arm(setup, $0.device, against: $0.against) }
        }
        for (factor, batch) in Setup.draws {
            let (w, h) = setup.size(factor)
            let targets = try setup.targets(factor)
            var spans = arms.map { _ in [Double]() }
            for round in 0..<(setup.rounds + 2) {
                for start in stride(from: 0, to: setup.picked.count, by: batch) {
                    // A B, then B A.
                    for arm in round % 2 == 0 ? Array(arms.indices) : arms.indices.reversed() {
                        let time = try arms[arm].step(setup, factor: factor, views: Self.views(start, batch, setup.picked.count),
                                                      targets: targets, settings: setup.settings(rate: 0))
                        // The pairs of the first rounds' draws are counted by a command buffer of their own.
                        if round > 1 { spans[arm].append(time) }
                    }
                }
            }
            func median(_ values: [Double]) -> Double { values.sorted()[values.count / 2] }
            if arms.count == 1 {
                print(String(format: "step %dx%d B%d: least %.3f ms, median %.3f ms", w, h, batch, 1000 * spans[0].min()!,
                             1000 * median(spans[0])))
            } else {
                let differences = zip(spans[1], spans[0]).map { $0 - $1 }.sorted()
                let n = differences.count
                print(String(format: "step %dx%d B%d: A %.3f ms, B %.3f ms (medians), B - A median %.3f ms (quartiles %.3f, %.3f), %.2f %%",
                             w, h, batch, 1000 * median(spans[0]), 1000 * median(spans[1]), 1000 * median(differences),
                             1000 * differences[n / 4], 1000 * differences[3 * n / 4],
                             100 * median(differences) / median(spans[0])))
            }
        }
        InstantGSProfiler.shared?.kernelTimes(wallSeconds: 0).filter { $0.contains("per kernel") }.forEach { print($0) }
    }

    /// Steps that move the model, both arms with the first one's gradients: the backward adds in any order, everything else
    /// in the step gives the same bits in every run.
    private func compareSteps(_ setup: Setup, _ arms: [Arm]) throws {
        let count = setup.model.count
        // Every draw at the full SH degree, and every lower degree.
        let steps = Setup.draws.map { ($0, degree: 3) } + (0..<3).map { (Setup.draws[$0], degree: $0) }
        var largest = 0.0
        for (index, ((factor, batch), degree)) in steps.enumerated() {
            let targets = try setup.targets(factor)
            var settings = setup.settings(rate: 1e-3, statistics: true)
            settings.degree = degree
            settings.adamStep = index + 1
            settings.entropyWeight = index < 2 ? 0 : 0.01
            settings.scaleReg = index % 2 == 0 ? 0 : 0.01
            var gradients: [MTLBuffer] = [], others: [MTLBuffer] = []
            for arm in arms {
                var hooks = InstantGSTrainingHooks()
                hooks.beforeOptimizer = { cb, context in
                    let own = [context.projectedGrads!, context.absGrads!, context.opacityGrads!]
                    let blit = cb.makeBlitCommandEncoder()!
                    if gradients.isEmpty {
                        gradients = own.map { arm.device.device.makeBuffer(length: $0.length, options: .storageModeShared)! }
                        for (from, to) in zip(own, gradients) {
                            blit.copy(from: from, sourceOffset: 0, to: to, destinationOffset: 0, size: from.length)
                        }
                    } else {
                        others = own.map { arm.device.device.makeBuffer(length: $0.length, options: .storageModeShared)! }
                        for (from, to) in zip(own, others) {
                            blit.copy(from: from, sourceOffset: 0, to: to, destinationOffset: 0, size: from.length)
                        }
                        for (from, to) in zip(gradients, own) {
                            blit.copy(from: from, sourceOffset: 0, to: to, destinationOffset: 0, size: min(from.length, to.length))
                        }
                    }
                    blit.endEncoding()
                }
                _ = try arm.step(setup, factor: factor, views: Self.views(index, batch, setup.picked.count), targets: targets,
                                 settings: settings, hooks: hooks)
            }
            // The gradients before the copy: the same sums, in any order.
            for (kind, (a, b)) in zip(gradients, others).enumerated() {
                let n = min(a.length, b.length) / 4
                let x = UnsafeBufferPointer(start: a.contents().assumingMemoryBound(to: Float.self), count: n)
                let y = UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: Float.self), count: n)
                var difference = 0.0, size = 0.0
                for i in 0..<n where x[i].isFinite || y[i].isFinite {
                    difference += pow(Double(x[i]) - Double(y[i]), 2)
                    size += Double(x[i]) * Double(x[i])
                }
                largest = max(largest, (difference / max(size, .leastNormalMagnitude)).squareRoot())
                #expect(size > 0 && difference <= 1e-8 * size, "gradient \(kind) of step \(index + 1)")
            }
            // The picture, its gradient and what the render leaves for the backward.
            for name in ["color_px2", "n_contrib", "max_contrib", "bucket_to_tile", "sampled_T_ar", "gradient_px2"] {
                let a = arms[0].stepper.raster.state.buffers[name]!, b = arms[1].stepper.raster.state.buffers[name]!
                #expect(a.length == b.length && memcmp(a.contents(), b.contents(), a.length) == 0,
                        "\(name) differs in step \(index + 1)")
            }
            compareStorage(arms, "after step \(index + 1)")
        }
        let moved = zip(arms[1].storage.xyz.array(Float.self, count: 3 * count), setup.model.xyz).filter { $0 != $1 }.count
        print("steps compared: \(steps.count) steps, \(moved) of \(3 * count) coordinates moved; "
            + String(format: "gradients: largest relative L2 difference %.1e", largest))
        #expect(moved > 0)
        // The gather of a density event codes the moments and the SH records of the reordered Gaussians again.
        for arm in arms {
            try InstantGSDensifier.gatherInitialGaussians(arm.storage, shRestCoefficients: 15)
            try arm.storage.sync()
        }
        compareStorage(arms, "after a gather")
    }

    private func compareStorage(_ arms: [Arm], _ place: String) {
        for t in InstantGSStorage.Tensor.allCases where arms[0].storage.defined(t) && t != .probeSlot {
            let a = arms[0].storage.buffer(t), b = arms[1].storage.buffer(t)
            #expect(a.length == b.length && memcmp(a.contents(), b.contents(), a.length) == 0, "\(t) differs \(place)")
        }
    }
}
