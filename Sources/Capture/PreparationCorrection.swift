// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// How PreparationScene shows a step of the pose correction: everything glides from where it was to its new place. The
// real moves are millimeters to a few centimeters, too small to be seen, so the first step is shown enlarged: it starts
// at final + factor · (before - final). The factor is one for the whole step, from the step's own moves, 10 at most, and
// the display tells that it is enlarged (PreparationScene.correction). What did not move stays still at any factor.

import Foundation
import simd

struct PreparationCorrection {
    typealias Pose = (rotation: simd_float3x3, center: SIMD3<Float>)

    // The parts of a step (s): the old state gives way to the enlarged one, which is held, glides, and leaves its trace.
    static let swap: Float = 0.5, hold: Float = 0.35, glide: Float = 1.6, trace: Float = 1.0
    static let seconds = swap + hold + glide

    /// The part of the way back to the state before that is left (1 … 0).
    static func left(_ age: Float) -> Float {
        let t = max(0, min(1, (age - swap - hold) / glide))
        return 1 - t * t * (3 - 2 * t)
    }
    /// 1 … 0 … 1 while the old state gives way.
    static func shown(_ age: Float) -> Float { min(1, max(0, abs(age / swap * 2 - 1))) }
    /// The visibility of the old places.
    static func trace(_ age: Float) -> Float { max(0, min(1, age / swap * 2 - 1)) * max(0, min(1, 1 - (age - seconds) / trace)) }

    /// The factor for a step whose cameras moved by `moves` and turned by `turns` (radians): the 90th percentile move
    /// comes out about as large as `size`, if ten times are enough for that, and the turn stays readable.
    static func factor(moves: [Float], turns: [Float], size: Float) -> Int {
        func high(_ v: [Float]) -> Float { v.isEmpty ? 0 : v.sorted()[min(v.count - 1, v.count * 9 / 10)] }
        let wanted = min(size / max(high(moves), 1e-9), 0.6 / max(high(turns), 1e-9))
        let steps: [Int] = [1, 2, 5, 10]
        return steps.min { (a: Int, b: Int) -> Bool in abs(log(Float(a) / wanted)) < abs(log(Float(b) / wanted)) } ?? 1
    }

    /// A camera's last move.
    struct Camera {
        /// Where it is now, and the way back to where it was: the step, and the turn as axis · angle.
        var pose: Pose
        var back = SIMD3<Float>(0, 0, 0), turn = SIMD3<Float>(0, 0, 0)
        var factor: Float = 1
        var start: Float = -100

        init(_ pose: Pose) { self.pose = pose }

        mutating func go(to next: Pose) {
            back = pose.center - next.center
            // From the antisymmetric part: exact for the small turns there are.
            let d = pose.rotation * next.rotation.transpose
            let w = SIMD3<Float>(d.columns.1.z - d.columns.2.y, d.columns.2.x - d.columns.0.z, d.columns.0.y - d.columns.1.x) / 2
            let sine = simd_length(w)
            turn = sine > 1e-9 ? w / sine * asin(min(1, sine)) : SIMD3<Float>(0, 0, 0)
            pose = next
        }

        /// The pose with `times` of the way back.
        func placed(_ times: Float) -> Pose {
            let angle = simd_length(turn) * times
            guard angle > 1e-7 else { return (pose.rotation, pose.center + back * times) }
            return (simd_float3x3(simd_quatf(angle: angle, axis: simd_normalize(turn))) * pose.rotation, pose.center + back * times)
        }
        /// The (enlarged) start of the step.
        var first: Pose { placed(factor) }
        func at(_ time: Float) -> Pose {
            let age = time - start
            if age >= PreparationCorrection.seconds { return pose }
            return placed(age < PreparationCorrection.swap / 2 ? 1 : factor * PreparationCorrection.left(age))
        }
    }
}
