// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// What the capture looked at, and where the orbit turns when the viewer opens. The splats alone
// don't say what was captured: a model that keeps its far surroundings among the splats it frames
// has a bounding box many times the size of the thing captured, with its middle far from it. The
// capture's cameras do. The surface on each camera's optical axis is something the capture looked
// at; the middle and the reach of those points are the subject. The orbit then turns about the
// surface in the middle of the opening view, as long as that surface belongs to the subject.

#if os(iOS) || os(macOS)

import Foundation
import simd

/// The capture's training cameras, from `<base>.cams.json` beside the splats (the app writes it
/// when training starts).
struct SplatViewerCaptureCameras: Sendable {
    struct Camera: Sendable, Equatable {
        var eye: SIMD3<Float>
        /// Unit vector along the optical axis.
        var forward: SIMD3<Float>
    }

    var cameras: [Camera]

    private struct Entry: Decodable {
        /// Row-major world→camera (OpenCV, +Z forward), as in `<base>.preview.json`.
        let viewmat: [Float]
    }

    /// `sceneFromWorld` brings the cameras from the capture's world into the splats' coordinates
    /// (`SplatViewerFileAxes`). nil without the file or without a usable camera in it.
    static func load(
        siblingOf url: URL,
        sceneFromWorld: simd_quatf = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    ) -> SplatViewerCaptureCameras? {
        let camerasURL = url.deletingPathExtension().appendingPathExtension("cams.json")
        guard let data = try? Data(contentsOf: camerasURL),
              let entries = try? JSONDecoder().decode([Entry].self, from: data)
        else { return nil }
        let cameras = entries.compactMap { entry -> Camera? in
            guard entry.viewmat.count == 16,
                  let forward = SplatViewerPreviewCamera.cameraForwardWorld(fromTrainingViewmat: entry.viewmat),
                  let eye = SplatViewerPreviewCamera.cameraCenterWorld(fromTrainingViewmat: entry.viewmat)
            else { return nil }
            return Camera(eye: sceneFromWorld.act(eye), forward: sceneFromWorld.act(forward))
        }
        return cameras.isEmpty ? nil : SplatViewerCaptureCameras(cameras: cameras)
    }
}

/// The part of the scene the capture looked at.
struct SplatViewerSubject: Sendable, Equatable {
    /// Middle (per-axis median) of the surface points on the cameras' optical axes.
    var center: SIMD3<Float>
    /// Median distance of those points from `center`. A median, as `center` is: some cameras look
    /// past the subject (through a gap, over its edge) at something far.
    var reach: Float
    /// Median distance from a camera to the surface on its axis.
    var viewingDistance: Float

    /// Distance from `origin` along the unit `direction` to the surface there, nil if there is
    /// none (`SplatViewerRayCaster.cast`).
    typealias SurfaceDepth = @Sendable (_ origin: SIMD3<Float>, _ direction: SIMD3<Float>) -> Float?

    /// Cameras looked through, spread evenly over the capture: each one costs a pass over the splats.
    static let sampledCameras = 48
    /// A sphere of this many `reach` about `center` holds the subject, for framing it.
    static let frameReach: Float = 2
    /// A surface within this many `reach` of `center` belongs to the subject. On two captures a
    /// few metres across, the cameras' surface points on the subject lay within 2 and what a
    /// camera saw past it beyond 10.
    static let memberReach: Float = 3

    static func estimate(
        cameras: [SplatViewerCaptureCameras.Camera], surfaceDepth: SurfaceDepth
    ) -> SplatViewerSubject? {
        guard !cameras.isEmpty else { return nil }
        let count = min(cameras.count, sampledCameras)
        let sampled = (0..<count).map { cameras[count == 1 ? 0 : $0 * (cameras.count - 1) / (count - 1)] }
        let depths = concurrentMap(sampled) { surfaceDepth($0.eye, $0.forward) }
        var points: [SIMD3<Float>] = []
        var seen: [Float] = []
        for (camera, depth) in zip(sampled, depths) {
            guard let depth, depth.isFinite, depth > 0 else { continue }
            points.append(camera.eye + camera.forward * depth)
            seen.append(depth)
        }
        // Too few to tell a subject from stray hits (or the cameras aren't this scene's).
        guard points.count >= max(4, count / 4) else { return nil }
        let center = SIMD3<Float>(
            median(points.map(\.x)), median(points.map(\.y)), median(points.map(\.z)))
        let reach = median(points.map { simd_distance($0, center) })
        return SplatViewerSubject(center: center, reach: max(reach, 0.01), viewingDistance: median(seen))
    }

    // MARK: Opening pivot

    /// Angle between neighbouring rays of the 3 × 3 window looked through around the opening
    /// view's axis.
    static let windowSpacing: Float = 2.5 * .pi / 180
    /// A depth within this fraction of the middle ray's agrees with it.
    static let windowAgreement: Float = 0.2

    /// How far along `forward` from `eye` the orbit turns when the viewer opens on that view: at
    /// the surface in the middle of the view. With a subject, only when that surface belongs to
    /// it; when the middle of the view looks past it (or at nothing), where the view's axis comes
    /// nearest the subject's center, or the capture's usual viewing distance when that is behind
    /// the view. nil without a subject and without a surface.
    static func openingPivotDistance(
        eye: SIMD3<Float>, forward: SIMD3<Float>, subject: SplatViewerSubject?, surfaceDepth: SurfaceDepth
    ) -> Float? {
        let seen = centralSurfaceDepth(eye: eye, forward: forward, surfaceDepth: surfaceDepth)
        guard let subject else { return seen }
        if let seen, simd_distance(eye + forward * seen, subject.center) <= subject.reach * memberReach {
            return seen
        }
        let nearest = simd_dot(subject.center - eye, forward)
        return nearest > SplatViewerCamera.near ? nearest : subject.viewingDistance
    }

    /// Depth along `forward` of the surface in the middle of a view: the middle ray's when two of
    /// its eight neighbours agree with it (a surface, not a hairline gap or a stray splat),
    /// otherwise the median of the window when most of it hits something.
    static func centralSurfaceDepth(
        eye: SIMD3<Float>, forward: SIMD3<Float>, surfaceDepth: SurfaceDepth
    ) -> Float? {
        let helper: SIMD3<Float> = abs(forward.y) < 0.9 ? SIMD3(0, 1, 0) : SIMD3(1, 0, 0)
        let right = simd_normalize(simd_cross(forward, helper))
        let up = simd_cross(right, forward)
        let step = tanf(windowSpacing)
        let offsets = (0..<9).map { (i: $0 % 3 - 1, j: $0 / 3 - 1) }
        let depths = concurrentMap(offsets) { offset -> Float? in
            let direction = simd_normalize(forward + right * (Float(offset.i) * step) + up * (Float(offset.j) * step))
            guard let t = surfaceDepth(eye, direction), t.isFinite, t > 0 else { return nil }
            return t * simd_dot(direction, forward)
        }
        let hits = depths.compactMap { $0 }
        if let middle = depths[4] {
            let agreeing = hits.filter { abs($0 - middle) <= windowAgreement * middle }.count - 1
            if agreeing >= 2 { return middle }
        }
        guard hits.count >= 5 else { return nil }
        return median(hits)
    }

    private static func median(_ values: [Float]) -> Float {
        let sorted = values.sorted()
        return sorted[sorted.count / 2]
    }

    /// `transform` over `items` on all cores, in order.
    private static func concurrentMap<Item: Sendable, Result: Sendable>(
        _ items: [Item], _ transform: @Sendable (Item) -> Result
    ) -> [Result] {
        guard !items.isEmpty else { return [] }
        return [Result](unsafeUninitializedCapacity: items.count) { buffer, initialized in
            // Each iteration writes only its own element.
            nonisolated(unsafe) let out = buffer
            DispatchQueue.concurrentPerform(iterations: items.count) { k in
                (out.baseAddress! + k).initialize(to: transform(items[k]))
            }
            initialized = items.count
        }
    }
}

#endif // os(iOS) || os(macOS)
