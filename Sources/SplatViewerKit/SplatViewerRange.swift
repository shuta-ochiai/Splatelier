// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// How far the view may go: the angles, distances and look-at points from which a capture looks like
// something. There is no hard stop. A drag past the range gets harder the further out it is, and the
// view eases back once it is let go. `SplatViewerRangeEstimate` works the range out from the
// capture's cameras; a scene without them has none and moves freely.
//
// Plain arithmetic, so it is unit-tested without a device.

#if os(iOS) || os(macOS)

import Foundation
import simd

/// What the gestures change: the orbit camera without its lens.
struct SplatViewerOrbit: Equatable, Sendable {
    var azimuth: Float
    var elevation: Float
    var distance: Float
    var center: SIMD3<Float>
}

struct SplatViewerRange: Equatable, Sendable {
    /// nil all around: no sideways limit.
    var azimuth: ClosedRange<Float>?
    var elevation: ClosedRange<Float>
    var distance: ClosedRange<Float>
    /// The look-at point stays within `pan` of `center`.
    var center: SIMD3<Float>
    var pan: Float

    /// How far past the range (radians; for the distance, a factor of e to this) a drag has slowed
    /// down to a quarter.
    static let stretch: Float = 0.9
    /// Time constant of easing back, in seconds.
    static let settleTime: Float = 0.16

    /// `azimuth` as the turn nearest to the middle of the range.
    private func nearest(_ angle: Float) -> Float {
        guard let azimuth else { return angle }
        let middle = (azimuth.lowerBound + azimuth.upperBound) / 2
        return angle - 2 * .pi * ((angle - middle) / (2 * .pi)).rounded()
    }

    /// `value` moved by `change`, the less the further it is outside of `range` and still leaving.
    private static func stretched(_ value: Float, by change: Float, in range: ClosedRange<Float>) -> Float {
        let over = max(0, change > 0 ? value - range.upperBound : range.lowerBound - value)
        let slowed = 1 + over / stretch
        return value + change / (slowed * slowed)
    }

    /// The view after a drag that turns it by these angles.
    func turned(_ view: SplatViewerOrbit, azimuth dAzimuth: Float, elevation dElevation: Float) -> SplatViewerOrbit {
        var view = view
        if let azimuth {
            view.azimuth = Self.stretched(nearest(view.azimuth), by: dAzimuth, in: azimuth)
        } else {
            view.azimuth += dAzimuth
        }
        view.elevation = Self.stretched(view.elevation, by: dElevation, in: elevation)
        return view
    }

    /// The distance after a pinch by `factor` (> 1 zooms in).
    func zoomed(_ distance: Float, by factor: Float) -> Float {
        let range = log(self.distance.lowerBound)...log(self.distance.upperBound)
        return exp(Self.stretched(log(distance), by: -log(factor), in: range))
    }

    /// The view `seconds` later when nobody holds it: what is inside of the range stays, what is
    /// outside eases to its edge.
    func settled(_ view: SplatViewerOrbit, seconds: Float) -> SplatViewerOrbit {
        let step = 1 - exp(-seconds / Self.settleTime)
        func back(_ value: Float, to range: ClosedRange<Float>) -> Float {
            let goal = min(max(value, range.lowerBound), range.upperBound)
            return abs(goal - value) < 1e-4 ? goal : value + (goal - value) * step
        }
        var view = view
        if let azimuth {
            let angle = nearest(view.azimuth), settled = back(angle, to: azimuth)
            if settled != angle { view.azimuth = settled }
        }
        view.elevation = back(view.elevation, to: elevation)
        view.distance = back(view.distance, to: distance)
        let away = simd_distance(view.center, center)
        if away > pan { view.center = center + (view.center - center) * (back(away, to: 0...pan) / away) }
        return view
    }

    /// The range widened to hold this look-at point and distance.
    func including(center point: SIMD3<Float>, distance near: Float) -> SplatViewerRange {
        var range = self
        range.distance = min(distance.lowerBound, near)...max(distance.upperBound, near)
        // Rounded up, so that the point itself counts as inside.
        range.pan = max(pan, simd_distance(point, center).nextUp)
        return range
    }

    /// The range widened to hold `view`.
    func including(_ view: SplatViewerOrbit) -> SplatViewerRange {
        var range = including(center: view.center, distance: view.distance)
        if let azimuth {
            let angle = nearest(view.azimuth)
            range.azimuth = min(azimuth.lowerBound, angle)...max(azimuth.upperBound, angle)
        }
        range.elevation = min(elevation.lowerBound, view.elevation)...max(elevation.upperBound, view.elevation)
        return range
    }
}

/// The range as the viewer applies it. Nothing ever pulls at a view that was let in: when the range
/// starts to count (it has been worked out, or a tool that moves freely was closed) it reaches as
/// far as the view is then, and closes in behind the view as that comes back.
struct SplatViewerRangeKeeper {
    /// As worked out from the capture.
    private(set) var capture: SplatViewerRange?
    /// `capture`, and the points the user has zoomed to since.
    private var wanted: SplatViewerRange?
    /// `wanted`, as far out as the view still is. nil while the range doesn't count.
    private var current: SplatViewerRange?

    mutating func set(_ range: SplatViewerRange?) {
        capture = range
        reset()
    }

    /// Back to the capture's own range, at the opening view.
    mutating func reset() {
        wanted = capture
        current = nil
    }

    /// The range now, for a view that is at `view`. `applies` is false while the view moves freely.
    mutating func range(at view: SplatViewerOrbit, applies: Bool) -> SplatViewerRange? {
        if !applies {
            current = nil
        } else if current == nil {
            current = wanted?.including(view)
        }
        return current
    }

    /// Lets in a point that was zoomed to, and the distance to it, until `reset`.
    mutating func admit(center: SIMD3<Float>, distance: Float) {
        wanted = wanted?.including(center: center, distance: distance)
        current = current?.including(center: center, distance: distance)
    }

    /// The view `seconds` later when nobody holds it.
    mutating func settle(_ view: SplatViewerOrbit, seconds: Float, applies: Bool) -> SplatViewerOrbit {
        guard let range = range(at: view, applies: applies) else { return view }
        let settled = range.settled(view, seconds: seconds)
        if settled == view { current = wanted?.including(view) }
        return settled
    }
}

#endif // os(iOS) || os(macOS)
