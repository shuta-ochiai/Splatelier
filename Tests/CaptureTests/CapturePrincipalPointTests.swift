// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The last BA, which solves the frames' principal points, and a frame whose principal point it moved.

import Foundation
import MLX
import simd
import Testing
@testable import Capture
@testable import Trainer

@Suite struct CapturePrincipalPointTests {

    /// BA solves them unless a developer switch says off.
    @Test func switchValues() {
        #expect(CaptureBA.defaultPrincipalPointSigma == 0.002)
        for value in [nil, "", "1", "on"] {
            #expect(CaptureBA.principalPointSigma(setting: value) == CaptureBA.defaultPrincipalPointSigma)
        }
        for value in ["0", "0.0", "off", "No", "false"] { #expect(CaptureBA.principalPointSigma(setting: value) == nil) }
        #expect(CaptureBA.principalPointSigma(setting: "0.01") == 0.01)
        for value in [nil, "", "1", "on"] {
            #expect(CaptureBA.focalSigma(setting: value) == CaptureBA.defaultFocalSigma)
        }
        for value in ["0", "0.0", "off", "No", "false"] { #expect(CaptureBA.focalSigma(setting: value) == nil) }
        #expect(CaptureBA.focalSigma(setting: "0.02") == 0.02)
    }

    /// The LiDAR samples keep the pixels they were measured at, and undistortion resamples around the moved
    /// principal point.
    @Test func movedPrincipalPoint() throws {
        let k: Intrinsics = (fx: 700, fy: 710, cx: 320, cy: 240)
        let sample = LiDARSample(cameraPoint: SIMD3(0.4, -0.3, 2), confidenceLevel: 2, depthSpread: 0.01)
        let frame = CapturedFrame(
            image: MLXArray.zeros([480, 640, 3], type: UInt8.self),
            viewmat: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], intrinsics: k, width: 640, height: 480,
            timestamp: 1, lidarSamples: [sample])
        let offset = SIMD2<Float>(3, -2)
        let moved = frame.withPrincipalPoint(movedBy: offset)
        #expect(moved.intrinsics.cx == 323 && moved.intrinsics.cy == 238)
        #expect(moved.intrinsics.fx == k.fx && moved.intrinsics.fy == k.fy)
        func pixel(_ p: SIMD3<Float>, _ k: Intrinsics) -> SIMD2<Float> {
            SIMD2(k.fx * p.x / p.z + k.cx, k.fy * p.y / p.z + k.cy)
        }
        let after = moved.lidarSamples[0]
        #expect(simd_distance(pixel(sample.cameraPoint, k), pixel(after.cameraPoint, moved.intrinsics)) < 1e-3)
        #expect(after.cameraPoint.z == 2 && after.confidenceLevel == 2 && after.depthSpread == 0.01)

        let distortion = RadialDistortion(k1: 0.02, k2: -0.03)
        let undistorted = CaptureBA.undistortFrames([moved], distortion: distortion, log: { _ in })[0]
        #expect(undistorted.intrinsics.cx == 323 && undistorted.intrinsics.cy == 238)
        let source = try #require(undistorted.lensUndistortion).source
        #expect(source.cx == 323 && source.cy == 238)
    }

    /// Frames along an arc, whose images the lens shift moved by `shifts` px, with ARKit's poses exact but for the first
    /// one, wrong by 1.5°, which the rounds before kept (they fix the first camera).
    /// The lens has the `distortion`; `focalSigma` lets the BA solve it.
    static func solve(shifts: [SIMD2<Float>], distortion: RadialDistortion = .none,
                      focalSigma: Float? = nil) -> (state: BundleAdjustment.State, truth: [[Float]]) {
        let k: Intrinsics = (fx: 700, fy: 700, cx: 540, cy: 405)
        let points = (0..<500).map { i -> SIMD3<Float> in
            let a = Float(i) * 2.399963, r = sqrt(Float(i) / 500)
            return SIMD3(1.6 * r * cos(a), 1.2 * r * sin(a), 3 + 0.8 * sin(Float(i) * 0.7))
        }
        let truth = shifts.indices.map { i -> [Float] in
            let step = Float(i - shifts.count / 2) * 10 / Float(shifts.count), a = step * 0.04
            return [cos(a), 0, sin(a), 0.12 * step, 0, 1, 0, 0.02 * Float(i % 3), -sin(a), 0, cos(a), 0, 0, 0, 0, 1]
        }
        var observations: [BundleAdjustment.Observation] = []
        for (j, q) in points.enumerated() {
            for (c, v) in truth.enumerated() {
                let p = SIMD3(v[0] * q.x + v[1] * q.y + v[2] * q.z + v[3], v[4] * q.x + v[5] * q.y + v[6] * q.z + v[7],
                              v[8] * q.x + v[9] * q.y + v[10] * q.z + v[11])
                let d = distortion.distort(SIMD2(p.x, p.y) / p.z), u = SIMD2(k.fx * d.x + k.cx, k.fy * d.y + k.cy) + shifts[c]
                guard u.x > 0, u.y > 0, u.x < 1080, u.y < 810 else { continue }
                observations.append(.init(cameraIndex: c, pointIndex: j, pixel: u))
            }
        }
        var arkit = truth
        arkit[0] = BundleAdjustment.applyLeftSE3Perturbation(
            viewmat: truth[0], omega: SIMD3(0, 1.5 * .pi / 180, 0), v: SIMD3(0, 0, 0))
        let state = CaptureBA.refinePrincipalPoints(
            result: .init(state: .init(viewmats: arkit, points: points), observations: observations, rounds: []),
            distortion: .none, intrinsics: Array(repeating: k, count: shifts.count), capturedObservations: observations,
            priorViewmats: arkit, parameters: IterativeGeometricRefinement.Parameters().baParameters, sigmaPx: 2.2,
            focalSigma: focalSigma, sizes: Array(repeating: (width: 1080, height: 810), count: shifts.count), log: { _ in })
        return (state, truth)
    }

    static let shifts = (0..<30).map { SIMD2<Float>(1.5 * sin(Float($0) * 2.1 + 1), 1.5 * cos(Float($0) * 1.3 + 1)) }

    /// The first frame's principal point does not take up the error of ARKit's first pose: the pose is corrected.
    @Test func wrongFirstPose() throws {
        let (state, truth) = Self.solve(shifts: Self.shifts)
        try #require(state.principalPointOffsets.count == Self.shifts.count)
        for (c, offset) in state.principalPointOffsets.enumerated() {
            #expect(simd_distance(offset, Self.shifts[c]) < 1, "frame \(c): \(offset), its image moved by \(Self.shifts[c])")
        }
        // Against the next frame: the wrong prior may turn all of them together a little.
        let turned = (0..<2).map { BundleAdjustment.PosePrior.rot(state.viewmats[$0]) * BundleAdjustment.PosePrior.rot(truth[$0]).transpose }
        #expect(abs((turned[0] * turned[1].transpose)[0, 2]) < 0.1 * .pi / 180)
    }

    /// A frame that no lens shift explains would narrow every image: ARKit's principal points stay, all of them.
    @Test func keepsARKitsBeyondTheLimit() {
        var shifts = Self.shifts
        shifts[4] = SIMD2(0, 14)
        let state = Self.solve(shifts: shifts).state
        #expect(state.principalPointOffsets.isEmpty)
    }

    /// The lens is solved with the poses and comes back with them; one no camera has leaves the lens as it was.
    @Test func solvesPlausibleLens() {
        let lens = RadialDistortion(k1: 0.04, k2: 0)
        let found = Self.solve(shifts: Self.shifts, distortion: lens, focalSigma: 0.01).state
        #expect(!found.principalPointOffsets.isEmpty && abs(found.focalScale - 1) < 0.03)
        #expect(abs(found.distortion.radialShift(atRadius: 0.6) - lens.radialShift(atRadius: 0.6)) < 2e-3, "\(found.distortion)")
        let refused = Self.solve(shifts: Self.shifts, distortion: RadialDistortion(k1: 0.2, k2: 0), focalSigma: 0.01).state
        #expect(refused.focalScale == 1 && refused.distortion.isNone)
    }
}
