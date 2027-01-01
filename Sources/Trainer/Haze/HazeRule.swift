// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The rule of `HazeSplats` on the measured weights.

import Foundation

struct HazeRule {
    private let count: Int
    /// The nearest neighbours of every splat, itself first.
    private let near: [Int32]
    private static let k = HazeSplats.neighbours + 1
    private let measured: [Bool]
    let sharp: [Bool]
    /// The distance to the nearest solid splat, in units of dc.
    private let toSolid: [Float]
    /// Candidates whatever their neighbours do: in front of a measured surface.
    private var front: [Bool]
    private var candidates: [Bool]
    private(set) var haze: [Bool]

    init(_ splats: HazeSplats.Splats, cameras: [SIMD3<Float>], sums: HazeWeights.Sums, seen: [Int32],
         medianDepth: Float) throws {
        let n = splats.count, k = Self.k
        count = n
        let points = (0..<n).map { SIMD3(splats.positions[3 * $0], splats.positions[3 * $0 + 1], splats.positions[3 * $0 + 2]) }
        // Sigmas in ascending order, and the opacity.
        var sigma = [SIMD3<Float>](), opacity = [Float]()
        sigma.reserveCapacity(n)
        opacity.reserveCapacity(n)
        for i in 0..<n {
            let s = (0..<3).map { expf(splats.logScales[3 * i + $0]) }.sorted()
            sigma.append(SIMD3(s[0], s[1], s[2]))
            opacity.append(1 / (1 + expf(-splats.logitOpacities[i])))
        }
        let dc = PointTree(cameras).distance(points).map { Swift.max($0, 1e-6) }
        let area = (0..<n).map { opacity[$0] * sigma[$0].y * sigma[$0].z }
        let unmeasured = (0..<n).map { sums.on[$0] < 0.01 * sums.all[$0] }
        let measured = (0..<n).map { !unmeasured[$0] && sums.onViews[$0] >= 2 }
        guard measured.contains(true) else { throw HazeSplats.Unusable.nothingMeasured }
        let sharp = (0..<n).map { opacity[$0] >= 0.5 && sigma[$0].x <= 0.01 * dc[$0] && sigma[$0].y <= 0.1 * dc[$0] }
        let blurred = (0..<n).map {
            unmeasured[$0] && (sigma[$0].x > 0.01 * dc[$0] || seen[$0] <= 8 || sigma[$0].y > 0.1 * dc[$0])
        }

        func distance(to mask: [Bool]) -> [Float] { PointTree((0..<n).filter { mask[$0] }.map { points[$0] }).distance(points) }
        let toMeasured = distance(to: measured)
        let toSolid = zip(distance(to: (0..<n).map { measured[$0] || (sharp[$0] && seen[$0] >= 3) }), dc).map { $0 / $1 }

        let (squared, near) = PointTree(points).nearest(points, k: k)
        let spacing = (0..<n).map { squared[$0 * k + k - 1].squareRoot() / dc[$0] }
        let dense = 1.5 * (Self.median((0..<n).filter { measured[$0] }.map { spacing[$0] }) ?? 0)

        // Away from the measured places, or among blurred unmeasured splats: more than half of the area around it.
        let away = (0..<n).map { i -> Bool in
            if measured[i] { return false }
            if toMeasured[i] > 0.15 * medianDepth { return true }
            var bad: Float = 0, all: Float = 0
            for j in near[(i * k) ..< ((i + 1) * k)] where j >= 0 {
                all += area[Int(j)]
                if blurred[Int(j)] { bad += area[Int(j)] }
            }
            return bad > 0.5 * all
        }
        // Of these, the ones that show least for their size, up to 5 % of the captured weight.
        var small = [Bool](repeating: false, count: n)
        let limit = 0.05 * sums.all.reduce(0.0) { $0 + Double($1) }
        let shown = (0..<n).map { sums.all[$0] / Swift.max(area[$0], .leastNormalMagnitude) }
        var held = 0.0
        for i in (0..<n).filter({ away[$0] }).sorted(by: { shown[$0] < shown[$1] }) {
            held += Double(sums.all[i])
            guard held <= limit else { break }
            small[i] = true
        }

        var front = [Bool](repeating: false, count: n), candidates = front
        for i in 0..<n where !sharp[i] {
            let floats = toSolid[i] > 0.03
            front[i] = !measured[i] && floats && sums.all[i] > 0 && sums.front[i] >= 0.3 * sums.all[i]
            let few = unmeasured[i] && floats && seen[i] <= 12
            let faint = ((unmeasured[i] && seen[i] <= 2) || small[i]) && spacing[i] > dense && blurred[i]
            candidates[i] = front[i] || few || faint
        }
        (self.near, self.measured, self.sharp, self.toSolid) = (near, measured, sharp, toSolid)
        (self.front, self.candidates, haze) = (front, candidates, candidates)
    }

    /// The candidates without those among splats that stay.
    mutating func pick() {
        haze = candidates
        for _ in 0..<5 {
            var next = haze, changed = false
            for i in 0..<count where haze[i] && !front[i] {
                var stay = 0
                for j in near[(i * Self.k + 1) ..< ((i + 1) * Self.k)] where j < 0 || !haze[Int(j)] { stay += 1 }
                if 2 * stay > HazeSplats.neighbours {
                    next[i] = false
                    changed = true
                }
            }
            haze = next
            if !changed { break }
        }
    }

    /// Takes out of the haze what is near something solid and has 30 % of its weight in the holes; whether there was any.
    mutating func putBack(inHoles: [Float], of all: [Float]) -> Bool {
        var any = false
        for i in 0..<count where haze[i] && toSolid[i] < 0.1 && inHoles[i] > 0 && inHoles[i] >= 0.3 * all[i] {
            haze[i] = false
            any = true
        }
        return any
    }

    func count(of flags: [Bool]) -> Int { flags.reduce(0) { $0 + ($1 ? 1 : 0) } }

    static func median(_ values: [Float]) -> Float? {
        guard !values.isEmpty else { return nil }
        let s = values.sorted()
        return s.count % 2 == 1 ? s[s.count / 2] : 0.5 * (s[s.count / 2 - 1] + s[s.count / 2])
    }
}
