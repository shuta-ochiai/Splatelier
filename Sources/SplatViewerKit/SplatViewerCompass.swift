// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Where a scene was captured, shown in the viewer: a compass that turns with the view with the
// latitude and longitude under it, and on a tap the details with a link to Maps.

import Foundation
import SwiftUI
import simd

public struct SplatViewerLocation: Sendable, Equatable {
    public var latitude: Double
    public var longitude: Double
    /// Metres.
    public var horizontalAccuracy: Double
    public var altitude: Double?
    /// Azimuth from true north of the splats' -Z axis (a capture's PLY), degrees. nil: no compass.
    public var headingDegrees: Double?
    public var headingSpreadDegrees: Double?

    public init(latitude: Double, longitude: Double, horizontalAccuracy: Double, altitude: Double?,
                headingDegrees: Double?, headingSpreadDegrees: Double?) {
        self.latitude = latitude
        self.longitude = longitude
        self.horizontalAccuracy = horizontalAccuracy
        self.altitude = altitude
        self.headingDegrees = headingDegrees
        self.headingSpreadDegrees = headingSpreadDegrees
    }

    var mapsURL: URL? {
        URL(string: String(format: "https://maps.apple.com/?ll=%.7f,%.7f&q=%.7f,%.7f",
                           locale: Locale(identifier: "en_US_POSIX"), latitude, longitude, latitude, longitude))
    }

    /// Where north is on screen, in degrees clockwise from up: the angle between the view's
    /// direction and north, both seen from above. `fileRotation` stands the file's coordinates
    /// upright, `viewRotation` is the scene's whole turn (with Orient) and `azimuth` the orbit's
    /// (radians). nil when north points straight up or down (a scene turned on its side).
    static func northAngle(headingDegrees: Double, fileRotation: simd_quatf, viewRotation: simd_quatf,
                           azimuth: Float) -> Float? {
        let up = fileRotation.inverse.act(SIMD3<Float>(0, 1, 0))
        let forward = SIMD3<Float>(0, 0, -1)
        let h = Float(headingDegrees * .pi / 180)
        let north = cos(h) * forward - sin(h) * simd_cross(forward, up)
        let v = simd_quatf(angle: azimuth, axis: SIMD3(0, 1, 0)).act(viewRotation.act(north))
        guard simd_length(SIMD2(v.x, v.z)) > 0.2 else { return nil }
        return atan2(v.x, -v.z) * 180 / .pi
    }
}

/// The compass needle's angle, set by the renderer each frame (whole degrees, so a still view
/// publishes nothing).
@MainActor
final class SplatViewerCompassProjection: ObservableObject {
    @Published private(set) var northAngle: Int?

    func update(_ angle: Float?) {
        let next = angle.map { Int($0.rounded()) }
        if next != northAngle { northAngle = next }
    }
}

struct SplatViewerCompassButton: View {
    let location: SplatViewerLocation
    @ObservedObject var projection: SplatViewerCompassProjection
    @State private var showInfo = false

    var body: some View {
        Button {
            showInfo = true
        } label: {
            VStack(alignment: .trailing, spacing: 2) {
                VStack(spacing: 2) {
                    dial
                    // The way the view faces, to check the heading against the real place.
                    if let north = projection.northAngle {
                        Text(verbatim: "\((360 - north) % 360)°")
                    }
                }
                Text(verbatim: String(format: "%.6f", location.latitude))
                Text(verbatim: String(format: "%.6f", location.longitude))
            }
            .font(.caption2.monospacedDigit())
            .foregroundStyle(.white)
            .shadow(color: .black.opacity(0.8), radius: 2)
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Location")
        .popover(isPresented: $showInfo) {
            info.presentationCompactAdaptation(.popover)
        }
    }

    private var dial: some View {
        ZStack {
            Circle().fill(.ultraThinMaterial)
            if let north = projection.northAngle {
                VStack(spacing: 0) {
                    Text(verbatim: "N").font(.system(size: 10, weight: .bold)).foregroundStyle(.red)
                    Image(systemName: "arrowtriangle.up.fill").font(.system(size: 9)).foregroundStyle(.red)
                    Spacer()
                }
                .padding(.top, 4)
                .rotationEffect(.degrees(Double(north)))
            } else {
                Image(systemName: "location.fill").font(.body).foregroundStyle(.primary)
            }
        }
        .frame(width: 44, height: 44)
    }

    private var info: some View {
        VStack(alignment: .leading, spacing: 8) {
            row("Latitude", String(format: "%.6f", location.latitude))
            row("Longitude", String(format: "%.6f", location.longitude))
            row("Accuracy", String(format: "±%.0f m", location.horizontalAccuracy))
            if let altitude = location.altitude {
                row("Altitude", String(format: "%.0f m", altitude))
            }
            if location.headingDegrees == nil {
                Text("No heading was recorded").font(.caption).foregroundStyle(.secondary)
            } else if let spread = location.headingSpreadDegrees {
                row("Heading spread", String(format: "±%.0f°", spread))
            }
            if let url = location.mapsURL {
                Link(destination: url) { Label("Open in Maps", systemImage: "map") }
                    .padding(.top, 4)
            }
        }
        .padding(16)
        .frame(width: 240, alignment: .leading)
    }

    private func row(_ title: LocalizedStringKey, _ value: String) -> some View {
        HStack {
            Text(title).foregroundStyle(.secondary)
            Spacer()
            Text(verbatim: value).monospacedDigit().textSelection(.enabled)
        }
        .font(.subheadline)
    }
}
