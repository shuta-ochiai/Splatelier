// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation

/// How far one bar over a whole run has come: preparing the frames, training, the mesh. Each stage
/// has the share of the bar that it takes of the time, so the bar moves evenly instead of waiting
/// at one place.
///
/// The seconds are an iPhone 16 Pro's with the app's InstantGS (600 frames, 1,000 iterations, the
/// mesh from the trained surface; five runs). Other devices are slower at everything, so the
/// shares hold. Reading the frames, the poses and the depth maps grow with the frame count,
/// training with the iterations. The matches across wide view angles stop at a fixed number of
/// pairs, so their time does not depend on the frame count (one run with their models loaded
/// before).
public struct TrainingProgressPlan: Sendable, Equatable {
    /// Seconds of what runs before training: checking the frames, camera poses, depth maps, the
    /// initial Gaussians.
    private let preparation: [Double]
    private let training: Double
    private let mesh: Double

    /// Number of stages before training.
    public var preparationStages: Int { preparation.count }

    public init(frameCount: Int, iterations: Int, wideLoopClosure: Bool, mesh: Bool) {
        let frames = Double(min(max(frameCount, 60), 1200)) / 600
        preparation = [7 * frames, 20 * frames + (wideLoopClosure ? 35 : 0), 17 * frames, 6]
        training = 30 * Double(max(iterations, 1)) / 1000
        self.mesh = mesh ? 20 : 0
    }

    private var total: Double { preparation.reduce(0, +) + training + mesh }

    /// The bar (0…1) when `finished` stages before training are done and the next one has run for
    /// `elapsed` seconds.
    public func preparing(finished: Int, elapsed: Double) -> Double {
        let done = preparation.prefix(finished).reduce(0, +)
        guard finished < preparation.count else { return done / total }
        return (done + preparation[finished] * Self.creep(elapsed, usual: preparation[finished])) / total
    }

    /// The bar after `iteration` of `count` training iterations. The first 30 % of them run without
    /// the geometric regularization and take about a tenth of the time.
    public func training(iteration: Int, of count: Int) -> Double {
        let x = min(max(Double(iteration) / Double(max(count, 1)), 0), 1)
        let time = x < 0.3 ? x / 0.3 * 0.1 : 0.1 + (x - 0.3) / 0.7 * 0.9
        return (preparation.reduce(0, +) + training * time) / total
    }

    /// The bar when the mesh has been under way for `elapsed` seconds.
    public func meshing(elapsed: Double) -> Double {
        (total - mesh + mesh * Self.creep(elapsed, usual: mesh)) / total
    }

    /// Share of a stage to show after `elapsed` seconds when it usually takes `usual`: evenly up to
    /// nine tenths, then ever slower, since only the log tells when it has ended.
    private static func creep(_ elapsed: Double, usual: Double) -> Double {
        let x = max(elapsed, 0) / max(usual, 0.1)
        return x < 1 ? 0.9 * x : 1 - 0.1 * exp(1 - x)
    }
}
