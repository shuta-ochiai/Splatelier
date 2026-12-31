// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Testing
@testable import Capture

/// The bar over a run whose stages take `seconds` (four before training, training, the mesh),
/// sampled every half second: (share of the time, bar).
private func bar(_ plan: TrainingProgressPlan, seconds: [Double]) -> [(time: Double, bar: Double)] {
    let total = seconds.reduce(0, +)
    var out: [(time: Double, bar: Double)] = []
    var start = 0.0
    for (stage, length) in seconds.enumerated() {
        for step in 0..<Int(length * 2) {
            let elapsed = Double(step) / 2
            let value: Double
            switch stage {
            case 0..<4: value = plan.preparing(finished: stage, elapsed: elapsed)
            case 4:
                // The regularized 70 % of the iterations take nine tenths of training.
                let x = elapsed / length
                let iteration = x < 0.1 ? x / 0.1 * 300 : 300 + (x - 0.1) / 0.9 * 700
                value = plan.training(iteration: Int(iteration), of: 1000)
            default: value = plan.meshing(elapsed: elapsed)
            }
            out.append(((start + elapsed) / total, value))
        }
        start += length
    }
    return out
}

/// Stage times of a phone run: the bar keeps to the time instead of waiting at one place.
@Test
func progressFollowsTheTimeOfAPhoneRun() {
    let plan = TrainingProgressPlan(frameCount: 600, iterations: 1000, wideLoopClosure: false, mesh: true)
    let samples = bar(plan, seconds: [6.7, 20.8, 17.2, 5.9, 28.7, 20.1])
    #expect(samples.allSatisfy { abs($0.bar - $0.time) < 0.06 })
    #expect(zip(samples, samples.dropFirst()).allSatisfy { $0.bar <= $1.bar })
    #expect(samples.last!.bar > 0.95 && samples.last!.bar < 1)
}

/// A device three times slower at everything: later than the plan, but never back and never full.
@Test
func progressOfASlowerDeviceNeverGoesBack() {
    let plan = TrainingProgressPlan(frameCount: 600, iterations: 1000, wideLoopClosure: false, mesh: true)
    let samples = bar(plan, seconds: [20, 62, 52, 18, 86, 60])
    #expect(zip(samples, samples.dropFirst()).allSatisfy { $0.bar <= $1.bar })
    #expect(samples.allSatisfy { $0.bar < 1 })
}

@Test
func progressSharesFollowTheRun() {
    let plan = TrainingProgressPlan(frameCount: 600, iterations: 1000, wideLoopClosure: false, mesh: true)
    #expect(plan.preparationStages == 4)
    #expect(abs(plan.preparing(finished: 4, elapsed: 0) - 0.5) < 1e-9)
    #expect(plan.preparing(finished: 4, elapsed: 0) == plan.training(iteration: 0, of: 1000))
    #expect(abs(plan.training(iteration: 1000, of: 1000) - plan.meshing(elapsed: 0)) < 1e-9)
    // Few frames: the preparation is short, so training begins earlier in the bar.
    let small = TrainingProgressPlan(frameCount: 150, iterations: 1000, wideLoopClosure: false, mesh: true)
    #expect(small.training(iteration: 0, of: 1000) < 0.3)
    // The wide-angle loop closure makes the poses the longest stage.
    let wide = TrainingProgressPlan(frameCount: 600, iterations: 1000, wideLoopClosure: true, mesh: true)
    // Measured: 80 of 132 s had passed when training began.
    #expect(abs(wide.training(iteration: 0, of: 1000) - 0.61) < 0.03)
    // Without a mesh training fills the bar.
    let noMesh = TrainingProgressPlan(frameCount: 600, iterations: 1000, wideLoopClosure: false, mesh: false)
    #expect(noMesh.training(iteration: 1000, of: 1000) == 1)
}
