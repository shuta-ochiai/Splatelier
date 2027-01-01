// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Where a capture was taken and which way it faces: the latitude and longitude of the model's
// origin and the azimuth from true north of one of its horizontal axes. The captured world is
// ARKit's, gravity-aligned (+Y up) with an arbitrary yaw, so one angle orients it: the azimuth of
// its -Z axis. That angle is estimated from pairs of camera directions, one from ARKit and one from
// the compass-referenced device attitude (`CaptureGeoRecorder`); the ARKit session itself is not
// aligned to the compass, so compass corrections never move the coordinates of a capture.

import Foundation
import simd

public struct CaptureGeoTag: Codable, Sendable, Equatable {
    /// Of the model's origin (WGS 84), degrees.
    public var latitude: Double
    public var longitude: Double
    /// Of the model's origin, metres above sea level. nil without a vertical fix.
    public var altitude: Double?
    /// 68% radius of the location fix, metres.
    public var horizontalAccuracy: Double
    public var verticalAccuracy: Double?
    /// Azimuth of the captured world's -Z axis, degrees clockwise from true north, 0..<360.
    /// nil without enough compass samples.
    public var headingDegrees: Double?
    /// Circular standard deviation of the samples behind `headingDegrees`, degrees. It measures
    /// how much they agree, not a compass bias they share.
    public var headingSpreadDegrees: Double?
    public var headingSampleCount: Int
    public var capturedAt: Date

    public init(latitude: Double, longitude: Double, altitude: Double?, horizontalAccuracy: Double,
                verticalAccuracy: Double?, headingDegrees: Double?, headingSpreadDegrees: Double?,
                headingSampleCount: Int, capturedAt: Date) {
        self.latitude = latitude
        self.longitude = longitude
        self.altitude = altitude
        self.horizontalAccuracy = horizontalAccuracy
        self.verticalAccuracy = verticalAccuracy
        self.headingDegrees = headingDegrees
        self.headingSpreadDegrees = headingSpreadDegrees
        self.headingSampleCount = headingSampleCount
        self.capturedAt = capturedAt
    }
}

// MARK: - Estimation

extension CaptureGeoTag {
    /// A location fix, with the camera's position in the captured world when it arrived.
    struct Fix {
        var latitude: Double
        var longitude: Double
        var altitude: Double?
        var horizontalAccuracy: Double
        var verticalAccuracy: Double?
        var cameraPosition: SIMD3<Float>
    }

    static let minHeadingSamples = 10
    /// Samples further than this from the mean of all are left out (degrees).
    static let headingOutlierDegrees = 30.0

    /// The azimuth of the world's -Z axis from one pair of camera directions: `worldForward` in the
    /// captured world and `trueForward` as (north, west, up). nil when the camera looks too close
    /// to straight up or down for an azimuth, or when the two disagree on the tilt (they were not
    /// taken at the same moment).
    static func headingSample(worldForward: SIMD3<Float>, trueForward: SIMD3<Float>) -> Double? {
        let w = simd_normalize(worldForward), t = simd_normalize(trueForward)
        guard simd_length(SIMD2(w.x, w.z)) > 0.3, simd_length(SIMD2(t.x, t.y)) > 0.3 else { return nil }
        guard abs(asin(simd_clamp(w.y, -1, 1)) - asin(simd_clamp(t.z, -1, 1))) < 5 * .pi / 180 else { return nil }
        let inWorld = atan2(Double(w.x), Double(-w.z))
        let fromNorth = atan2(Double(-t.y), Double(t.x))
        return normalized(degrees: (fromNorth - inWorld) * 180 / .pi)
    }

    /// The mean direction of `samples` (degrees) after leaving outliers out, and their circular
    /// standard deviation. nil with fewer than `minHeadingSamples`, or when they have no common
    /// direction.
    static func meanHeading(_ samples: [Double]) -> (degrees: Double, spread: Double, count: Int)? {
        func mean(_ values: [Double]) -> (degrees: Double, length: Double) {
            var x = 0.0, y = 0.0
            for v in values {
                x += cos(v * .pi / 180)
                y += sin(v * .pi / 180)
            }
            let n = Double(max(values.count, 1))
            return (normalized(degrees: atan2(y, x) * 180 / .pi), (x * x + y * y).squareRoot() / n)
        }
        guard samples.count >= minHeadingSamples else { return nil }
        let all = mean(samples)
        let kept = samples.filter { abs(remainder($0 - all.degrees, 360)) <= headingOutlierDegrees }
        // Most must agree: otherwise the mean is between two directions and means nothing.
        guard kept.count >= minHeadingSamples, kept.count * 2 > samples.count else { return nil }
        let m = mean(kept)
        let spread = (-2 * log(min(max(m.length, 1e-9), 1))).squareRoot() * 180 / .pi
        return (m.degrees, spread, kept.count)
    }

    /// The tag of a capture: the most accurate fix, moved from where the camera was to the world's
    /// origin, and the mean heading. Without a heading the fix is kept as it is.
    static func make(fixes: [Fix], headingSamples: [Double], capturedAt: Date) -> CaptureGeoTag? {
        guard let fix = fixes.min(by: { $0.horizontalAccuracy < $1.horizontalAccuracy }) else { return nil }
        let heading = meanHeading(headingSamples)
        var latitude = fix.latitude, longitude = fix.longitude
        if let heading {
            let p = fix.cameraPosition
            let distance = Double(simd_length(SIMD2(p.x, p.z)))
            let azimuth = heading.degrees * .pi / 180 + atan2(Double(p.x), Double(-p.z))
            let metresPerDegree = 111_320.0
            latitude -= distance * cos(azimuth) / metresPerDegree
            longitude -= distance * sin(azimuth) / (metresPerDegree * max(cos(fix.latitude * .pi / 180), 0.01))
        }
        return CaptureGeoTag(
            latitude: latitude, longitude: longitude,
            altitude: fix.altitude.map { $0 - Double(fix.cameraPosition.y) },
            horizontalAccuracy: fix.horizontalAccuracy, verticalAccuracy: fix.verticalAccuracy,
            headingDegrees: heading?.degrees, headingSpreadDegrees: heading?.spread,
            headingSampleCount: heading?.count ?? 0, capturedAt: capturedAt)
    }

    private static func normalized(degrees: Double) -> Double {
        let d = degrees.truncatingRemainder(dividingBy: 360)
        return d < 0 ? d + 360 : d
    }
}

// MARK: - Sidecar

/// `<base>.geo.json`: the tag, and for each model file it was written for, which way up that file is
/// and which of its axes `headingDegrees` is the azimuth of.
public struct CaptureGeoSidecar: Codable, Sendable, Equatable {
    public struct Axes: Codable, Sendable, Equatable {
        public var file: String
        public var up: [Int]
        public var headingAxis: [Int]

        /// The axes of a model file by its name. The captured world is +Y up and measured along -Z;
        /// PLY-space files are turned 180° about Z from it (`PLYAxes`), GLB and USD are turned back,
        /// SPZ stores its own right-up-back axes, and the mesh stays in the captured world.
        public static func of(file: String) -> Axes {
            switch (file as NSString).pathExtension.lowercased() {
            case "glb", "usda", "obj": return Axes(file: file, up: [0, 1, 0], headingAxis: [0, 0, -1])
            case "spz": return Axes(file: file, up: [0, 1, 0], headingAxis: [0, 0, 1])
            default: return Axes(file: file, up: [0, -1, 0], headingAxis: [0, 0, -1])
            }
        }
    }

    public var geo: CaptureGeoTag
    public var axes: [Axes]

    public static func url(for model: URL) -> URL {
        model.deletingPathExtension().appendingPathExtension("geo.json")
    }

    public static func load(for model: URL) -> CaptureGeoTag? {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        guard let data = try? Data(contentsOf: url(for: model)) else { return nil }
        return try? decoder.decode(CaptureGeoSidecar.self, from: data).geo
    }

    /// Writes the tag to `url` for the model files named `files`.
    public static func write(_ geo: CaptureGeoTag, files: [String], to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(CaptureGeoSidecar(geo: geo, axes: files.map(Axes.of(file:))))
            .write(to: url, options: .atomic)
    }
}
