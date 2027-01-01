// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// How a capture's frames become the views of a COLMAP scene for another 3DGS trainer (PINHOLE, principal point at
// the image centre, the usual 3DGS axes), shared by the CLI's `export-colmap`, which writes the scene, and the app's
// InstantGS mode, which builds the same scene in memory (`CaptureTraining.instantGSScene`).
//
// Most 3DGS trainers ignore the principal point and put it at the image centre, so each training frame is cropped
// to centre its principal point (a few pixels at one edge) and each held-out frame is placed on a slightly larger
// canvas with its principal point at the centre; the sub-pixel rest is folded into the pose as a small rotation
// about the camera centre. The world is turned 180° about Z from the capture's Y-up world to the usual 3DGS axes,
// as train-capture's PLY is.

import Foundation
import MLX
import simd
import Trainer

public enum CaptureColmapLayout {
    /// The usual 3DGS axes from the capture's Y-up world: 180° about Z (x, y negated).
    public static let turn = simd_double3x3(diagonal: SIMD3(-1, -1, 1))

    /// One integer placement of a frame of `frameSize` pixels whose principal point is `c` in an
    /// image of `size` pixels: `origin` is where the frame's first pixel lands (clamped so the
    /// image stays inside the frame for a crop, or the frame inside the image for a canvas) and
    /// `residual` how far the principal point is then from the image centre.
    public static func place(principal c: Float, frameSize: Int, size: Int) -> (origin: Int, residual: Float) {
        let lo = Swift.min(0, size - frameSize), hi = Swift.max(0, size - frameSize)
        let origin = Swift.max(lo, Swift.min(hi, Int((Float(size) / 2 - c).rounded())))
        return (origin, c + Float(origin) - Float(size) / 2)
    }

    /// The common exported size along one axis for principal points `cs` in frames of `frameSize`
    /// pixels: the largest crop (`crop`) or the smallest canvas that can centre every frame's
    /// principal point to within half a pixel.
    public static func centredSize(_ cs: [Float], frameSize: Int, crop: Bool) -> Int {
        let halves = cs.map { crop ? Swift.min($0, Float(frameSize) - $0) : Swift.max($0, Float(frameSize) - $0) }
        return crop ? Int((2 * (halves.min() ?? 0)).rounded(.down)) : Int((2 * (halves.max() ?? 0)).rounded(.up))
    }

    /// COLMAP world-to-camera rotation and translation of a frame (row-major `viewmat`) in the
    /// turned world, with the principal point residual (pixels) folded in as a rotation about the
    /// camera centre: `x/z` gains `residual.x / fx` to first order (and `y/z` `residual.y / fy`),
    /// exact at the image centre and off by `residual · (x/z)²` at the edges.
    public static func pose(viewmat v: [Float], residual: SIMD2<Float>, fx: Float, fy: Float)
        -> (rotation: simd_double3x3, translation: SIMD3<Double>) {
        let r = simd_double3x3(rows: [
            SIMD3(Double(v[0]), Double(v[1]), Double(v[2])),
            SIMD3(Double(v[4]), Double(v[5]), Double(v[6])),
            SIMD3(Double(v[8]), Double(v[9]), Double(v[10])),
        ])
        let t = SIMD3(Double(v[3]), Double(v[7]), Double(v[11]))
        let phi = atan(Double(residual.x) / Double(fx)), psi = atan(Double(residual.y) / Double(fy))
        let ry = simd_double3x3(rows: [SIMD3(cos(phi), 0, sin(phi)), SIMD3(0, 1, 0), SIMD3(-sin(phi), 0, cos(phi))])
        let rx = simd_double3x3(rows: [SIMD3(1, 0, 0), SIMD3(0, cos(psi), sin(psi)), SIMD3(0, -sin(psi), cos(psi))])
        let correction = rx * ry
        return (correction * r * turn, correction * t)
    }

    /// Hamilton (w, x, y, z) of a rotation matrix, as COLMAP stores it (w ≥ 0).
    public static func quaternion(_ m: simd_double3x3) -> SIMD4<Double> {
        let q = simd_quatd(m)
        let wxyz = SIMD4(q.real, q.imag.x, q.imag.y, q.imag.z)
        return q.real < 0 ? -wxyz : wxyz
    }

    /// A frame placed in its exported image.
    public struct View {
        /// The exported image's file name (`NNNN.png`).
        public let name: String
        public let frame: CapturedFrame
        /// Where the frame's top-left pixel lands in the exported image (negative for a crop).
        public let origin: SIMD2<Int>
        /// The exported image's size.
        public let size: SIMD2<Int>
        /// The principal point's offset from the image centre left after the integer placement (pixels).
        public let residual: SIMD2<Float>

        /// The COLMAP camera (PINHOLE fx, fy, cx, cy) as written: the frame's focal lengths, the image centre.
        public var pinholeParameters: [Double] {
            [Double(frame.intrinsics.fx), Double(frame.intrinsics.fy), Double(size.x) / 2, Double(size.y) / 2]
        }

        /// The COLMAP image record (qvec w x y z, tvec) as written.
        public var colmapPose: (qvec: SIMD4<Double>, tvec: SIMD3<Double>) {
            let k = frame.intrinsics
            let (r, t) = CaptureColmapLayout.pose(viewmat: frame.viewmat, residual: residual, fx: k.fx, fy: k.fy)
            return (CaptureColmapLayout.quaternion(r), t)
        }
    }

    /// Lays the frames out (centred crops for training, centred canvases for held-out) and names
    /// them in their order.
    public static func layout(_ frames: [CapturedFrame], crop: Bool) -> [View] {
        guard let first = frames.first else { return [] }
        let w = centredSize(frames.map(\.intrinsics.cx), frameSize: first.width, crop: crop)
        let h = centredSize(frames.map(\.intrinsics.cy), frameSize: first.height, crop: crop)
        return frames.enumerated().map { i, f in
            let x = place(principal: f.intrinsics.cx, frameSize: f.width, size: w)
            let y = place(principal: f.intrinsics.cy, frameSize: f.height, size: h)
            return View(name: String(format: "%04d.png", i), frame: f, origin: SIMD2(x.origin, y.origin),
                        size: SIMD2(w, h), residual: SIMD2(x.residual, y.residual))
        }
    }

    /// The frame's image (undistorted as training reads it, float [0, 1]) cropped to, or placed on, its view.
    public static func image(_ v: View) -> MLXArray {
        let f = v.frame
        var image = f.imageFloat
        if v.origin.x <= 0 && v.origin.y <= 0 && v.size.x - v.origin.x <= f.width && v.size.y - v.origin.y <= f.height {
            image = image[(-v.origin.y) ..< (v.size.y - v.origin.y), (-v.origin.x) ..< (v.size.x - v.origin.x), 0...]
        } else {
            // A canvas: pad, then crop where the frame is larger along one axis.
            let padY = (Swift.max(0, v.origin.y), Swift.max(0, v.size.y - f.height - v.origin.y))
            let padX = (Swift.max(0, v.origin.x), Swift.max(0, v.size.x - f.width - v.origin.x))
            image = MLX.padded(image, widths: [IntOrPair([padY.0, padY.1]), IntOrPair([padX.0, padX.1]), IntOrPair([0, 0])])
            let y0 = padY.0 - v.origin.y, x0 = padX.0 - v.origin.x
            image = image[y0 ..< (y0 + v.size.y), x0 ..< (x0 + v.size.x), 0...]
        }
        return image
    }

    /// The initial Gaussians train-capture starts from (`CaptureTraining.seedPoints` + `initialModel`, at most
    /// `maxInitGaussians`) as COLMAP points: their centres in the capture's world and turned, and their 8-bit colours.
    /// Takes the geometry's seed cloud (`CaptureGeometry.takeSeedCloud`), so call it once per geometry. `inspect`
    /// sees the initial model.
    public static func seedPoints(geometry: CaptureGeometry, maxInitGaussians: Int, log: (String) -> Void,
                                  inspect: (GaussianModel) -> Void = { _ in })
        -> (points: [SIMD3<Float>], turned: [SIMD3<Float>], colors: [SIMD3<UInt8>]) {
        let (positions, colors) = CaptureTraining.seedPoints(geometry: geometry, maxPoints: maxInitGaussians, log: log)
        let model = CaptureTraining.initialModel(positions: positions, colors: colors, maxInitGaussians: maxInitGaussians,
                                                 log: log)
        inspect(model)
        let means = model.means.asArray(Float.self)
        let rgb = MLX.clip(model.sh0 * GaussianModel.shC0 + 0.5, min: 0, max: 1).asArray(Float.self)
        let n = model.count
        let points = (0..<n).map { SIMD3(means[$0 * 3], means[$0 * 3 + 1], means[$0 * 3 + 2]) }
        let turned = points.map { SIMD3(-$0.x, -$0.y, $0.z) }
        let pointColors = (0..<n).map { i in
            SIMD3((0..<3).map { UInt8((rgb[i * 3 + $0] * 255).rounded()) })
        }.map { SIMD3<UInt8>($0[0], $0[1], $0[2]) }
        return (points, turned, pointColors)
    }
}
