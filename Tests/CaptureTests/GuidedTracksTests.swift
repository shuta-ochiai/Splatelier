// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Wide-angle tracks measured from a first bundle adjustment's geometry: a textured board seen from
// known cameras, with poses that are off by a few pixels.

import Foundation
import simd
import Testing
import Trainer
@testable import Capture

private let width = 480, height = 360
private let intrinsics: Intrinsics = (fx: 400, fy: 400, cx: 240, cy: 180)

/// w2c of a camera on a circle around the board's centre (the board is the plane z = 0, facing +z).
private func viewmat(angleDeg: Float, turnedDeg: Float = 0) -> [Float] {
    let a = angleDeg * .pi / 180, center = SIMD3<Float>(1.2 * sin(a), 0, 1.2 * cos(a))
    let z = simd_normalize(-center), x = simd_normalize(simd_cross(SIMD3<Float>(0, 1, 0), z))
    let turn = simd_float3x3(simd_quatf(angle: turnedDeg * .pi / 180, axis: SIMD3(0, 1, 0)))
    return viewmat(turn * simd_float3x3(rows: [x, simd_cross(z, x), z]), center: center)
}

private func project(_ v: [Float], _ p: SIMD3<Float>) -> SIMD2<Float> {
    let c = toCamera(p, v)
    return SIMD2(400 * c.x / c.z + 240, 400 * c.y / c.z + 180)
}

/// The point of the board (z = 0) under a pixel.
private func boardPoint(_ v: [Float], _ pixel: SIMD2<Float>) -> SIMD3<Float> {
    let center = FrameSubsampler.cameraCenter(viewmat: v)
    let x = (pixel.x - 240) / 400, y = (pixel.y - 180) / 400
    let d = SIMD3(v[0], v[1], v[2]) * x + SIMD3(v[4], v[5], v[6]) * y + SIMD3(v[8], v[9], v[10])
    return center + d * (-center.z / d.z)
}

/// A smooth random pattern on the board, with details of 1-4 cm.
private func texture(_ x: Float, _ y: Float, seed: Float) -> Float {
    var s: Float = 0
    for k in 0..<14 {
        let f = Float(k)
        let d = SIMD2<Float>(cos(f * 2.4 + seed), sin(f * 2.4 + seed)) * (160 + 38 * f)
        s += sin(d.x * x + d.y * y + f * f * 1.7 + seed)
    }
    return 128 + 16 * s
}

private func render(_ v: [Float], seed: Float) -> CaptureBA.LumaPyramid {
    var out = [UInt8](repeating: 0, count: width * height)
    for y in 0..<height { for x in 0..<width {
        let p = boardPoint(v, SIMD2(Float(x) + 0.5, Float(y) + 0.5))
        out[y * width + x] = UInt8(max(0, min(255, texture(p.x, p.y, seed: seed))))
    } }
    return CaptureBA.LumaPyramid(full: out, width: width, height: height)
}

/// Views from -40° to 40°; the first bundle adjustment has points on the board seen by neighbouring
/// views, and the poses of the views from 20° up are turned by 0.4° (2.8 px).
private func measure(otherPatternFrom wrong: Float? = nil) -> (tracks: [[CaptureBA.TrackObservation]], truth: [[Float]], angles: [Float]) {
    let angles = stride(from: Float(-40), through: 40, by: 2.5).map { $0 }
    let truth = angles.map { viewmat(angleDeg: $0) }
    let solved = angles.map { viewmat(angleDeg: $0, turnedDeg: $0 >= 20 ? 0.4 : 0) }
    let lumas = zip(angles, truth).map { a, v in render(v, seed: wrong.map { a >= $0 } == true ? 5 : 0) }
    var points: [SIMD3<Float>] = [], observations: [BundleAdjustment.Observation] = []
    for iy in -8...8 { for ix in -10...10 {
        let p = SIMD3<Float>(Float(ix) * 0.025 + 0.004 * sin(Float(iy)), Float(iy) * 0.025, 0), j = points.count
        points.append(p)
        let first = 10 + (ix + iy + 100) % 6   // seen by three views 5° apart around -15° ... 0°
        for f in [first, first + 2, first + 4] { observations.append(.init(cameraIndex: f, pointIndex: j, pixel: project(truth[f], p))) }
    } }
    let g = CaptureBA.guidedWideTracks(
        viewmats: solved, points: points, observations: observations, intrinsics: Array(repeating: intrinsics, count: angles.count),
        distortion: .none, sizes: Array(repeating: (width, height), count: angles.count), luma: { lumas[$0] })
    return (g.tracks, truth, angles)
}

@Test
func guidedTracksFindWhereTheSurfaceIsNotWhereThePosesPutIt() {
    let (tracks, truth, angles) = measure()
    #expect(tracks.count > 100)
    var errors: [Float] = [], wide = 0
    for t in tracks {
        let p = boardPoint(truth[t[0].frame], t[0].pixel)
        for q in t.dropFirst() {
            errors.append(simd_length(q.pixel - project(truth[q.frame], p)))
            if angles[q.frame] >= 20 { wide += 1 }
        }
    }
    errors.sort()
    #expect(wide > 50, "measured in the views with wrong poses too")
    #expect(errors[errors.count / 2] < 0.1, "median \(errors[errors.count / 2]) px")
    #expect(errors[errors.count * 95 / 100] < 0.4, "95 % \(errors[errors.count * 95 / 100]) px")
}

/// Where a view shows something else at the predicted place, no track may reach it.
@Test
func guidedTracksDropViewsThatShowSomethingElse() {
    let (tracks, _, angles) = measure(otherPatternFrom: 20)
    let wrong = tracks.reduce(0) { $0 + $1.filter { angles[$0.frame] >= 20 }.count }
    let all = tracks.reduce(0) { $0 + $1.count }
    #expect(wrong * 50 < all, "\(wrong) of \(all) observations in views of another pattern")
}
