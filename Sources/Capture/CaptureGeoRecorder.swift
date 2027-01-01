// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Collects what a `CaptureGeoTag` is made of while a capture runs: location fixes, and pairs of
// camera directions from ARKit and from the true-north referenced device attitude.

#if canImport(ARKit) && os(iOS)
import CoreLocation
import CoreMotion
import Foundation
import simd

/// Asks for the location permission ahead of a capture, so the dialog does not cover the camera.
@MainActor
public enum CaptureGeoPermission {
    private static let manager = CLLocationManager()

    public static func request() {
        if manager.authorizationStatus == .notDetermined { manager.requestWhenInUseAuthorization() }
    }

    public static var isDenied: Bool {
        manager.authorizationStatus == .denied || manager.authorizationStatus == .restricted
    }
}

final class CaptureGeoRecorder: NSObject, CLLocationManagerDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var fixes: [CaptureGeoTag.Fix] = []
    private var headingSamples: [Double] = []
    private var cameraPosition: SIMD3<Float>?
    private var lastSampleTime: TimeInterval = 0
    private let startedAt = Date()
    private let motion = CMMotionManager()
    // Created and used on the main thread: a location manager delivers to the run loop it was made on.
    private var locationManager: CLLocationManager?

    override init() {
        super.init()
        DispatchQueue.main.async { [self] in
            let manager = CLLocationManager()
            manager.delegate = self    // calls locationManagerDidChangeAuthorization
            manager.desiredAccuracy = kCLLocationAccuracyBest
            locationManager = manager
        }
    }

    func stop() {
        DispatchQueue.main.async { [self] in
            locationManager?.stopUpdatingLocation()
            locationManager?.delegate = nil
            locationManager = nil
            motion.stopDeviceMotionUpdates()
        }
    }

    /// One ARKit camera pose with reliable tracking.
    func add(cameraToWorld: simd_float4x4, timestamp: TimeInterval) {
        lock.lock()
        defer { lock.unlock() }
        let t = cameraToWorld.columns.3
        cameraPosition = SIMD3(t.x, t.y, t.z)
        // 5 Hz is plenty for a mean over a capture.
        guard timestamp - lastSampleTime >= 0.2,
              let device = motion.deviceMotion, abs(device.timestamp - timestamp) < 0.1 else { return }
        // The back camera looks along -Z of both the device and the ARKit camera. The rotation
        // matrix takes reference (north, west, up) to device coordinates, so the device's -Z in
        // the reference is minus its third row.
        let r = device.attitude.rotationMatrix
        let trueForward = SIMD3<Float>(Float(-r.m31), Float(-r.m32), Float(-r.m33))
        let z = cameraToWorld.columns.2
        guard let sample = CaptureGeoTag.headingSample(
            worldForward: SIMD3(-z.x, -z.y, -z.z), trueForward: trueForward) else { return }
        lastSampleTime = timestamp
        headingSamples.append(sample)
    }

    func tag() -> CaptureGeoTag? {
        lock.lock()
        defer { lock.unlock() }
        return CaptureGeoTag.make(fixes: fixes, headingSamples: headingSamples, capturedAt: startedAt)
    }

    // MARK: CLLocationManagerDelegate (main thread)

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        switch manager.authorizationStatus {
        case .notDetermined:
            manager.requestWhenInUseAuthorization()
        case .authorizedWhenInUse, .authorizedAlways:
            manager.startUpdatingLocation()
            // True north needs the location permission.
            if motion.isDeviceMotionAvailable,
               CMMotionManager.availableAttitudeReferenceFrames().contains(.xTrueNorthZVertical) {
                motion.deviceMotionUpdateInterval = 1.0 / 60
                motion.startDeviceMotionUpdates(using: .xTrueNorthZVertical)
            }
        default:
            break
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        lock.lock()
        defer { lock.unlock() }
        guard let cameraPosition else { return }
        for l in locations {
            // A cached fix from before the capture is from somewhere else.
            guard l.horizontalAccuracy >= 0, l.timestamp >= startedAt.addingTimeInterval(-5) else { continue }
            let vertical = l.verticalAccuracy > 0
            fixes.append(CaptureGeoTag.Fix(
                latitude: l.coordinate.latitude, longitude: l.coordinate.longitude,
                altitude: vertical ? l.altitude : nil, horizontalAccuracy: l.horizontalAccuracy,
                verticalAccuracy: vertical ? l.verticalAccuracy : nil, cameraPosition: cameraPosition))
        }
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {}
}
#endif
