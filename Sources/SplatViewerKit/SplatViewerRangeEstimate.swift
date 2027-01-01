// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// From where a capture can be looked at, worked out from its cameras and its splats, the same way
// for every capture. The angles are those of the photos and some more. Sideways the camera must also
// fit: walking from the opening view to both sides at the cameras' usual distance, the range ends
// where no camera that looked a similar way is near, or where something close hides the middle of the
// picture. A capture taken from all around has no sideways limit.

#if os(iOS) || os(macOS)

import Foundation
import MetalSplatter
import simd

enum SplatViewerRangeEstimate {
    private static let degree: Float = .pi / 180

    /// Angle the view may go past the photos.
    static let margin: Float = 35 * degree
    /// Directions that few photos share don't count: one photo in this many has to lie within
    /// `together` of them.
    static let sharedBy = 25
    static let together: Float = 12 * degree
    /// Photos without a sideways gap this wide were taken from all around.
    static let widestGap: Float = 75 * degree
    /// Step of the walk to both sides.
    static let step: Float = 3 * degree
    /// A camera looked a similar way when its direction is within this angle.
    static let similar: Float = 40 * degree
    /// The walk ends this far from the nearest such camera, in usual distances.
    static let farthest: Float = 0.7
    /// The middle of the picture may be hidden up to this share, and up to twice that within
    /// `besideCamera` usual distances of a photo that was taken there.
    static let hidden: Float = 0.25
    static let besideCamera: Float = 0.25
    /// Something is close when it is nearer than this part of the distance to the look-at point.
    static let close: Float = 0.45
    /// The view may go this many times as far away as the photos were taken from: a small thing photographed
    /// from close by can be seen with what is around it.
    static let back: Float = 3
    /// Fewer cameras than this don't tell a range.
    static let fewestCameras = 8

    /// Share of the middle of the picture that something nearer than `depth` hides.
    typealias HiddenShare = @Sendable (_ camera: SplatViewerCamera, _ depth: Float) -> Float

    /// From the splats themselves.
    static func estimate(
        cameras: [SplatViewerCaptureCameras.Camera], opening: SplatViewerOrbit, upright: simd_quatf,
        chunk: SplatChunk
    ) -> SplatViewerRange? {
        let away = cameras.map { simd_distance($0.eye, opening.center) }
        // No view of the walk looks at what is close from further away than this.
        let radius = (1 + close) * max(away.isEmpty ? 0 : percentile(away, 0.5), opening.distance)
        let splats = SplatViewerNearSplats(chunk: chunk, center: opening.center, radius: radius)
        return estimate(cameras: cameras, opening: opening, upright: upright) {
            splats.hiddenShare(from: $0, before: $1)
        }
    }

    /// - Parameters:
    ///   - cameras: the capture's, in the scene's coordinates.
    ///   - opening: the view the viewer opens on. It turns about the middle of the range, and is
    ///     inside of it.
    ///   - upright: turn from the scene's coordinates to the viewer's, in which the angles are
    ///     (`SplatViewerCamera.sceneRotation`).
    static func estimate(
        cameras: [SplatViewerCaptureCameras.Camera], opening: SplatViewerOrbit, upright: simd_quatf,
        hiddenShare: HiddenShare
    ) -> SplatViewerRange? {
        guard cameras.count >= fewestCameras else { return nil }
        let target = opening.center
        let forwards = cameras.map { upright.act($0.forward) }
        let away = cameras.map { simd_distance($0.eye, target) }
        let usual = percentile(away, 0.5)
        guard usual.isFinite, usual > SplatViewerCamera.near else { return nil }

        // Up and down: as the photos looked, but not from below where the phone was.
        let looking = forwards.map { asin(min(1, max(-1, -$0.y))) }
        let standing = zip(cameras, away).map { camera, distance in
            asin(min(1, max(-1, upright.act(camera.eye - target).y / max(distance, 1e-6))))
        }
        let low = max(percentile(looking, 0.05), percentile(standing, 0.05))
        let high = percentile(looking, 0.95)
        let steepest = 85 * degree
        let elevation = max(min(low, opening.elevation) - margin, -steepest)...min(
            max(high, opening.elevation) + margin, steepest)

        // Sideways, as angles from the opening view.
        var azimuth: ClosedRange<Float>?
        if let photos = sideways(forwards.map { wrapped(atan2($0.x, -$0.z) - opening.azimuth) }) {
            let start = min(max(0, photos.lowerBound), photos.upperBound)
            let widest = (photos.lowerBound - margin)...(photos.upperBound + margin)
            let usually = percentile(looking, 0.5)
            /// The view turned by `angle`, from the cameras' usual distance.
            @Sendable func view(_ angle: Float, elevation: Float) -> SplatViewerCamera {
                SplatViewerCamera(
                    azimuth: opening.azimuth + angle, elevation: elevation, distance: usual,
                    center: target, fovyRadians: 1, aspect: 1, sceneRotation: upright)
            }
            /// Distance to the nearest camera that looked a similar way, in usual distances.
            @Sendable func nearestCamera(_ view: SplatViewerCamera) -> Float {
                let eye = view.eye, forward = view.forward
                return cameras.lazy
                    .filter { simd_dot($0.forward, forward) > cos(similar) }
                    .map { simd_distance($0.eye, eye) / usual }.min() ?? .infinity
            }
            @Sendable func fits(_ angle: Float) -> Bool {
                var seen = view(angle, elevation: opening.elevation)
                // Also as high as most photos: the opening view may have been taken from a height
                // that nobody walked around at.
                let nearest = min(nearestCamera(seen), nearestCamera(view(angle, elevation: usually)))
                guard nearest <= farthest else { return false }
                let allowed = nearest > besideCamera ? hidden : 2 * hidden
                guard hiddenShare(seen, close * usual) <= allowed else { return false }
                // Also where the view is when nobody has zoomed.
                seen.distance = opening.distance
                return hiddenShare(seen, close * opening.distance) <= allowed
            }
            let left = Int((start - widest.lowerBound) / step), right = Int((widest.upperBound - start) / step)
            let steps = Array(-left..<0) + (right > 0 ? Array(1...right) : [])
            let fitting = Dictionary(uniqueKeysWithValues: zip(
                steps, SplatViewerSubject.concurrentMap(steps) { fits(start + Float($0) * step) }))
            /// Angle the walk in this direction ends at; the edge itself when nothing ended it.
            func end(_ sign: Int, _ count: Int, _ edge: Float) -> Float {
                for k in 0..<count where fitting[sign * (k + 1)] == false { return start + Float(sign * k) * step }
                return edge
            }
            // However narrow the place, the view can always turn by the margin.
            let from = min(end(-1, left, widest.lowerBound), -margin)
            let to = max(end(1, right, widest.upperBound), margin)
            azimuth = (opening.azimuth + from)...(opening.azimuth + to)
        }

        let looked = cameras.map { simd_distance($0.eye + $0.forward * usual, target) }
        let farthestCamera = percentile(away, 0.95)
        return SplatViewerRange(
            azimuth: azimuth, elevation: elevation,
            distance: min(0.25 * usual, 0.6 * opening.distance)...(back * max(farthestCamera, opening.distance)),
            center: target, pan: max(0.75 * usual, percentile(looked, 0.8))
        ).including(opening)
    }

    /// The directions of the photos as one range around 0, nil when they go all around.
    private static func sideways(_ angles: [Float]) -> ClosedRange<Float>? {
        let needed = max(2, angles.count / sharedBy)
        let shared = angles.filter { angle in
            angles.lazy.filter { abs(wrapped($0 - angle)) < together }.count > needed
        }
        let sorted = (shared.isEmpty ? angles : shared).sorted()
        let gaps = sorted.indices.map { i in
            i + 1 < sorted.count ? sorted[i + 1] - sorted[i] : sorted[0] + 2 * .pi - sorted[i]
        }
        guard let widest = gaps.indices.max(by: { gaps[$0] < gaps[$1] }), gaps[widest] >= widestGap,
              2 * .pi - gaps[widest] + 2 * margin <= 330 * degree
        else { return nil }
        // From the far side of the gap around to its near side, whichever turn is nearest to 0.
        let low = sorted[(widest + 1) % sorted.count], width = 2 * .pi - gaps[widest]
        let middle = wrapped(low + width / 2)
        return (middle - width / 2)...(middle + width / 2)
    }

    /// An angle in -π...π.
    private static func wrapped(_ angle: Float) -> Float {
        angle - 2 * .pi * (angle / (2 * .pi)).rounded()
    }

    /// Linear between the two nearest values.
    private static func percentile(_ values: [Float], _ q: Float) -> Float {
        let sorted = values.sorted(), x = q * Float(sorted.count - 1), i = Int(x)
        return i + 1 < sorted.count ? simd_mix(sorted[i], sorted[i + 1], x - Float(i)) : sorted[i]
    }
}

/// The splats near the look-at point, to ask what stands in front of a view. Composites them as the
/// picture does, so haze counts as much as it hides.
struct SplatViewerNearSplats: Sendable {
    struct Splat {
        var position: SIMD3<Float>
        /// Covariance: (xx, xy, xz) and (yy, yz, zz).
        var upper: SIMD3<Float>
        var lower: SIMD3<Float>
        var opacity: Float
    }

    private struct Shape {
        /// Inverse covariance, packed as in `Splat`.
        var upper: SIMD3<Float>
        var lower: SIMD3<Float>
        var opacity: Float
    }

    /// Center and the distance a splat reaches (3σ). Apart from the shapes, as every view goes
    /// through all of these and few of those.
    private var bounds: [SIMD4<Float>] = []
    private var shapes: [Shape] = []

    /// Rays of a view: a square of `rays` × `rays`, `halfWidth` (tangent) to each side of its axis.
    static let rays = 15
    static let halfWidth: Float = 0.35
    /// A ray is hidden when this much of what is behind is covered.
    static let hiddenOpacity: Float = 0.5
    private static let minAlpha: Float = 1 / 255

    /// The splats of `chunk` within `radius` of `center`.
    init(chunk: SplatChunk, center: SIMD3<Float>, radius: Float) {
        let values = chunk.splats.values
        self.init((0..<chunk.splatCount).lazy.map { i in
            let splat = values[i], covariance = splat.covariance
            return Splat(
                position: splat.worldPosition, upper: covariance.upper, lower: covariance.lower,
                opacity: splat.linearOpacity)
        }, center: center, radius: radius)
    }

    init(_ splats: some Sequence<Splat>, center: SIMD3<Float>, radius: Float) {
        for splat in splats where splat.opacity >= Self.minAlpha {
            // As `SplatViewerRayCaster`: what half precision may have taken from a thin splat.
            let extra = 2e-3 * max(splat.upper.x, splat.lower.x, splat.lower.z) + 1e-7
            let reach = 3 * (splat.upper.x + splat.lower.x + splat.lower.z + 3 * extra).squareRoot()
            guard simd_distance(splat.position, center) <= radius + reach else { continue }
            let a = Double(splat.upper.x + extra), b = Double(splat.upper.y), c = Double(splat.upper.z)
            let e = Double(splat.lower.x + extra), f = Double(splat.lower.y), g = Double(splat.lower.z + extra)
            let i00 = e * g - f * f, i01 = c * f - b * g, i02 = b * f - c * e
            let determinant = a * i00 + b * i01 + c * i02
            guard determinant > 0, determinant.isFinite else { continue }
            bounds.append(SIMD4(splat.position, reach))
            shapes.append(Shape(
                upper: SIMD3<Float>(SIMD3(i00, i01, i02) / determinant),
                lower: SIMD3<Float>(SIMD3(a * g - c * c, b * c - a * f, a * e - b * b) / determinant),
                opacity: splat.opacity))
        }
    }

    /// Share of the rays in the middle of the picture that are hidden before `depth`.
    func hiddenShare(from camera: SplatViewerCamera, before depth: Float) -> Float {
        let eye = camera.eye, right = camera.axis(0), up = camera.axis(1), forward = camera.forward
        let n = Self.rays, spacing = 2 * Self.halfWidth / Float(n - 1)
        var clear = [Float](repeating: 1, count: n * n)
        /// Rays within the splat's reach along one axis of the picture.
        func span(_ offset: Float, _ z: Float, _ reach: Float) -> ClosedRange<Int>? {
            guard z > reach * 1.01 else { return 0...(n - 1) }
            let low = min((offset - reach) / (z - reach), (offset - reach) / (z + reach))
            let high = max((offset + reach) / (z - reach), (offset + reach) / (z + reach))
            guard low <= Self.halfWidth, high >= -Self.halfWidth else { return nil }
            let first = max(0, Int(((low + Self.halfWidth) / spacing).rounded(.up)))
            let last = min(n - 1, Int((min(high, Self.halfWidth) + Self.halfWidth) / spacing))
            return first <= last ? first...last : nil
        }
        bounds.withUnsafeBufferPointer { bounds in
            for k in bounds.indices {
                let reach = bounds[k].w
                let v = SIMD3(bounds[k].x, bounds[k].y, bounds[k].z) - eye
                let z = simd_dot(v, forward)
                guard z < depth + reach, z > -reach else { continue }
                guard let columns = span(simd_dot(v, right), z, reach), let rows = span(simd_dot(v, up), z, reach)
                else { continue }
                let shape = shapes[k]
                func inverse(_ x: SIMD3<Float>) -> SIMD3<Float> {
                    SIMD3(
                        simd_dot(shape.upper, x),
                        shape.upper.y * x.x + shape.lower.x * x.y + shape.lower.y * x.z,
                        shape.upper.z * x.x + shape.lower.y * x.y + shape.lower.z * x.z)
                }
                for row in rows {
                    for column in columns {
                        // A ray of depth 1, from where it passes the splat's center.
                        let ray = forward + right * (Float(column) * spacing - Self.halfWidth)
                            + up * (Float(row) * spacing - Self.halfWidth)
                        let w = ray * z - v
                        let inverseRay = inverse(ray)
                        let a = simd_dot(ray, inverseRay), b = simd_dot(w, inverseRay)
                        let t = z - b / a
                        guard t > SplatViewerCamera.near, t < depth else { continue }
                        let q = max(0, simd_dot(w, inverse(w)) - b * b / a)
                        guard q <= 9 else { continue }
                        let alpha = min(0.99, shape.opacity * exp(-0.5 * q))
                        if alpha >= Self.minAlpha { clear[row * n + column] *= 1 - alpha }
                    }
                }
            }
        }
        return Float(clear.lazy.filter { 1 - $0 >= Self.hiddenOpacity }.count) / Float(clear.count)
    }
}

#endif // os(iOS) || os(macOS)
