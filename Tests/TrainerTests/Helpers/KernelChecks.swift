// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Shared parts of the kernel tests: running a Slang kernel over n items and comparing its gradient
// with central differences.

import MLX
import MLXRandom
import Testing
@testable import Trainer

/// Runs `body` with its own random state: the tests run in parallel, so the global one gives
/// different numbers from run to run.
func seeded<R>(_ seed: UInt64, _ body: () throws -> R) rethrows -> R {
    try withRandomState(MLXRandom.RandomState(seed: seed), body: body)
}

/// Runs a Slang kernel with one thread per item, in groups of `group`. Each output holds `width`
/// values per item and comes back as [n, width].
func runSlang(
    _ name: String, _ inputs: [MLXArray], items n: Int, group: Int = 1,
    widths: [Int], dtypes: [DType]? = nil
) throws -> [MLXArray] {
    let kernel = try SlangCompiledKernel.load(name: name)
    let outputs = kernel(
        inputs, grid: ((n + group - 1) / group * group, 1, 1), threadGroup: (group, 1, 1),
        outputShapes: widths.map { [n * $0] },
        outputDTypes: dtypes ?? widths.map { _ in .float32 })
    eval(outputs)
    return zip(outputs, widths).map { $0.reshaped([n, $1]) }
}

func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
    MLX.abs(a.reshaped([-1]).asType(.float32) - b.reshaped([-1]).asType(.float32)).max().item(Float.self)
}

/// Largest difference relative to the largest value of `reference`.
func maxRelDiff(_ a: MLXArray, _ reference: MLXArray) -> Float {
    maxAbsDiff(a, reference) / MLX.abs(reference).max().item(Float.self)
}

/// Σ a·b, for the loss whose gradient with respect to `b` is the cotangent `a`.
func dot(_ a: MLXArray, _ b: MLXArray) -> Float {
    zip(a.asArray(Float.self), b.asArray(Float.self)).reduce(0) { $0 + $1.0 * $1.1 }
}

/// Compares an analytic gradient with the central differences of `loss` around `x`: no entry may be
/// off by more than `tol` times the largest one. (A fixed tolerance can exceed the whole gradient.)
func expectGradient(
    _ label: String, _ analytic: MLXArray, at x: MLXArray, eps: Float = 1e-3, tol: Float = 1e-2,
    sourceLocation: SourceLocation = #_sourceLocation, loss: (MLXArray) -> Float
) {
    let gradient = analytic.asArray(Float.self), start = x.asArray(Float.self)
    #expect(gradient.count == start.count, "\(label): shape mismatch", sourceLocation: sourceLocation)
    var worst: Float = 0, worstIndex = -1, largest: Float = 0
    for i in start.indices {
        func lossMoved(by step: Float) -> Float {
            var moved = start
            moved[i] += step
            return loss(MLXArray(moved, x.shape))
        }
        let numeric = (lossMoved(by: eps) - lossMoved(by: -eps)) / (2 * eps)
        let diff = abs(numeric - gradient[i])
        if diff > worst { (worst, worstIndex) = (diff, i) }
        largest = max(largest, abs(numeric))
    }
    #expect(worst < tol * largest,
            "\(label): entry \(worstIndex) of the gradient is off by \(worst), the largest one is \(largest)",
            sourceLocation: sourceLocation)
}
