// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The multi-view terms of the InstantGS app variant's geometric regularization (not upstream), after
// Geometry-Grounded Gaussian Splatting (Zhang et al., arXiv 2601.17835, App. C eq. 26-32), which takes them from PGSR
// (Chen et al. 2024). Written from the paper's text and formulas alone; no code from either repository was read. The
// paper's depth (the 0.5 crossing of the stochastic-solid transmittance, with its gradient) and its normal consistency
// are `GeometryRegularization`'s already; these are the terms that the variant's MVS depth loss stood in for:
//   - photo (weight 0.6): the plane through a reference sample's rendered depth and normal carries the patch around it
//     into a neighbour photo; the loss is 1 - NCC of the two patches;
//   - cycle (weight 0.02): the reprojection error φ of the sample through the neighbour's own rendered depth and back;
//   both weighted per sample by exp(-φ), and 0 from φ = 1 px on, so occluded samples drop out.
//
// What the paper leaves open and what is chosen here (our choices, not looked up anywhere):
//   - the losses are means over the samples with a weight, as the other two terms of the regularization are;
//   - the weight is a constant of the step (no gradient through it), and so is the neighbour's depth;
//   - patches of 7 × 7 pixels of the draw, in grey, read bilinearly; patches with almost no texture are left out;
//   - the samples are the regularization's own grid (every s-th pixel of the draw);
//   - neighbours: `neighbourList` below, taken in turn.

import Foundation
import Metal

/// The multi-view terms' settings.
public struct InstantGSMultiViewConfig: Sendable, Equatable {
    /// Weight of the photo term (1 - NCC); the steps that regularize use `every` times it, as the other terms do.
    public var photoWeight: Float = 0.6
    /// Weight of the cycle term (pixels).
    public var cycleWeight: Float = 0.02
    /// The terms start at this fraction of the iterations (on the regularized ones from there on).
    public var startFraction: Float = 0.6
    /// The patch: (2 radius + 1)² pixels, `patchStep` pixels apart.
    public var patchRadius = 3
    public var patchStep = 1
    /// Neighbours per view, taken in turn.
    public var neighbours = 4
    /// Samples across the draw while the terms run; nil: the regularization's own.
    public var sampleWidth: Int?
    /// Samples with a larger cycle error (px of the draw) are not used.
    public var maxError: Float = 1
    /// Smallest cosine between a sample's normal and its ray.
    public var minCosine: Float = 0.1
    /// Smallest standard deviation of a patch's grey values in either photo ([0, 1]).
    public var minDeviation: Float = 2.0 / 255
    /// The neighbour's depth is interpolated where its four samples lie within this relative spread.
    public var depthEdge: Float = 0.05
    public init() {}
}

/// The terms' views and photos over a training (one instance per training).
public final class InstantGSMultiView {
    public let config: InstantGSMultiViewConfig
    /// The first iteration the terms run on.
    public let start: Int
    /// Per scene view its neighbours, best first (empty: none qualifies).
    public let neighbours: [[Int]]
    let cameras: [InstantGSCamera]
    /// A view's photo at the size of a draw of view `like`: buffer, offset, width, height (nil: not held).
    let photo: (_ view: Int, _ like: Int, _ width: Int, _ height: Int) -> (MTLBuffer, Int, Int, Int)?
    private var visits: [Int]
    /// Five words per pair encoded, 8 apart (igs_mv_pair's stats).
    let stats: MTLBuffer
    private let capacity: Int
    private(set) var pairs = 0
    private var iterations: [Int] = []

    public init(config: InstantGSMultiViewConfig, iterations: Int, cameras: [InstantGSCamera], points: [Float],
                maxPairs: Int, device: InstantGSDevice = .shared,
                photo: @escaping (Int, Int, Int, Int) -> (MTLBuffer, Int, Int, Int)?) {
        self.config = config
        self.cameras = cameras
        self.photo = photo
        start = Swift.max(1, Int(Float(iterations) * config.startFraction))
        neighbours = Self.neighbourList(cameras: cameras, points: points, count: config.neighbours)
        visits = [Int](repeating: 0, count: cameras.count)
        capacity = Swift.max(1, maxPairs)
        stats = device.buffer([UInt32](repeating: 0, count: 8 * capacity))
    }

    /// The pair for a draw's view on an iteration: the neighbour whose turn it is, both photos and the relative pose.
    func pair(view: Int, camera: InstantGSCamera, iteration: Int) -> InstantGSNativeGeometry.Pair? {
        guard iteration >= start, pairs < capacity, view < neighbours.count, !neighbours[view].isEmpty else { return nil }
        let j = neighbours[view][visits[view] % neighbours[view].count]
        guard let own = photo(view, view, camera.width, camera.height), own.2 == camera.width, own.3 == camera.height,
              let other = photo(j, view, camera.width, camera.height) else { return nil }
        visits[view] += 1
        let nb = InstantGSNativeGeometry.view(cameras[j].resized(width: other.2, height: other.3), mvs: nil)
        let slot = pairs
        pairs += 1
        iterations.append(iteration)
        return InstantGSNativeGeometry.Pair(
            viewmat: nb.viewmat, intrinsics: nb.intrinsics, width: nb.width, height: nb.height,
            photo: (own.0, own.1), neighbourPhoto: (other.0, other.1), stats: (stats, slot * 32), config: config)
    }

    /// Whose turn it is and the pairs so far, for `InstantGSRecovery` (the GPU idle): the returned closure puts them back.
    func save() -> () -> Void {
        let stats = stats.saved(), (visits, pairs, iterations) = (visits, pairs, iterations)
        return { [self] in
            stats()
            (self.visits, self.pairs, self.iterations) = (visits, pairs, iterations)
        }
    }

    /// For each view its `count` best neighbours. Over up to 256 of the scene's points the view sees, a candidate is
    /// scored by the share c of them it sees too and by their median parallax θ: c · exp(-(θ - 10°)² / 2σ²) with σ = 5°
    /// below 10° and 10° above, so a neighbour has a baseline that measures depth and still sees the same surface from
    /// a similar side. Candidates with c < 0.3 or θ outside 2-40° are left out.
    static func neighbourList(cameras: [InstantGSCamera], points: [Float], count: Int) -> [[Int]] {
        let n = points.count / 3
        guard n > 0, cameras.count > 1, count > 0 else { return cameras.map { _ in [] } }
        // At most 20,000 points, evenly over the cloud.
        let every = Swift.max(1, n / 20_000)
        let cloud = stride(from: 0, to: n, by: every).map { SIMD3<Float>(points[3 * $0], points[3 * $0 + 1], points[3 * $0 + 2]) }
        @Sendable func sees(_ c: InstantGSCamera, _ p: SIMD3<Float>) -> Bool {
            let m = c.worldView
            let z = m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]
            guard z > 1e-3 else { return false }
            let x = m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12], y = m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13]
            return Swift.abs(x) < z * c.tanFovX && Swift.abs(y) < z * c.tanFovY
        }
        var lists = [[Int]](repeating: [], count: cameras.count)
        lists.withUnsafeMutableBufferPointer { out in
            nonisolated(unsafe) let out = out
            DispatchQueue.concurrentPerform(iterations: cameras.count) { i in
                var seen = cloud.filter { sees(cameras[i], $0) }
                guard seen.count >= 16 else { return }
                if seen.count > 256 { let m = seen.count; seen = (0..<256).map { seen[$0 * m / 256] } }
                var scored: [(Int, Float)] = []
                for j in cameras.indices where j != i {
                    var angles: [Float] = []
                    for p in seen where sees(cameras[j], p) {
                        let a = cameras[i].center - p, b = cameras[j].center - p
                        let d = (a * b).sum() / ((a * a).sum() * (b * b).sum()).squareRoot()
                        angles.append(acos(Swift.max(-1, Swift.min(1, d))) * 180 / .pi)
                    }
                    let share = Float(angles.count) / Float(seen.count)
                    guard share >= 0.3 else { continue }
                    angles.sort()
                    let angle = angles[angles.count / 2]
                    guard angle >= 2, angle <= 40 else { continue }
                    let sigma: Float = angle < 10 ? 5 : 10
                    scored.append((j, share * exp(-(angle - 10) * (angle - 10) / (2 * sigma * sigma))))
                }
                scored.sort { $0.1 != $1.1 ? $0.1 > $1.1 : $0.0 < $1.0 }
                out[i] = scored.prefix(count).map(\.0)
            }
        }
        return lists
    }

    /// The log lines after a training (the GPU's work must be done): the samples used, the mean 1 - NCC over them, and
    /// the weighted cycle error, by quarter of the terms' run. 1 - NCC also rises over a run whose terms weigh nothing
    /// (the surface gets rougher as the photo loss refines it), so compare runs quarter by quarter.
    func summary() -> String {
        let u = stats.contents().assumingMemoryBound(to: UInt32.self)
        let f = stats.contents().assumingMemoryBound(to: Float.self)
        let without = neighbours.filter(\.isEmpty).count
        var line = "[InstantGS] multi-view terms: \(pairs) pairs from iteration \(start), \(without) of \(neighbours.count) views without a neighbour"
        guard pairs > 0 else { return line }
        for q in 0..<4 {
            let range = pairs * q / 4 ..< pairs * (q + 1) / 4
            guard !range.isEmpty else { continue }
            var used = 0.0, valid = 0.0, ncc = 0.0, cycle = 0.0
            for i in range {
                used += Double(u[8 * i]); valid += Double(u[8 * i + 1])
                ncc += Double(f[8 * i + 4]); cycle += Double(f[8 * i + 3])
            }
            line += String(format: "; from %d: %.0f%% of the samples used, 1 - NCC %.3f, w·φ %.3f px",
                           iterations[range.lowerBound], 100 * used / Swift.max(1, valid), ncc / Swift.max(1, used),
                           cycle / Swift.max(1, used))
        }
        return line
    }
}
