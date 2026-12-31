// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// CostVolumeMVS orchestrator (PocketGS Operator G).

import MLX
import simd
import Testing
@testable import Trainer

/// The app's MVS parameters (the same values as `CaptureTraining.MVSMode.mvsParameters`, which this
/// target cannot import).
private let appMVSParameters = CostVolumeMVS.Parameters.mobile3DRecon(
    m: 5, voxelDedupSize: 0.003,
    fusionConsistency: CostVolumeMVS.FusionConsistency(vMin: 3),
    refSelection: ReferenceSelection.Parameters(minCovisibility: 0.6))

/// 5 cameras in a row looking at a textured fronto-parallel plane at a known depth give a cloud
/// whose world z is within ±5% of the true depth (the depth hypotheses are ~2% apart here): with the
/// app's parameters, and with the coarse-to-fine search, whose coarse pass over the whole range runs
/// at half or at full size before 8 hypotheses within ±6% at full size.
@Test(arguments: [nil, 2, 1])
func costVolumeMVSMultiViewPlane(coarseFactor: Int?) throws {
    var p = appMVSParameters
    p.bandRefinement = coarseFactor.map { .init(factor: $0, hypotheses: 8, halfWidth: 0.06) } ?? p.bandRefinement
    try multiViewPlane(parameters: p)
}

/// Band factors run from 1 + halfWidth down to 1 − halfWidth (far to near, as the depth
/// hypotheses do), evenly spaced in inverse depth.
@Test
func bandRefinementFactors() {
    let f = CostVolumeMVS.BandRefinement(factor: 2, hypotheses: 8, halfWidth: 0.06).factors
    #expect(f.count == 8)
    #expect(abs(f.first! - 1.06) < 1e-5 && abs(f.last! - 0.94) < 1e-5)
    let inv = f.map { 1 / $0 }
    let steps = zip(inv.dropFirst(), inv).map { $0 - $1 }
    #expect(steps.allSatisfy { $0 > 0 && abs($0 - steps[0]) < 1e-5 })
}

/// The point cloud takes every `pointStride`-th pixel in each direction, so about 1/25 of the points
/// with a stride of 5 (no dedup, so points count pixels; the image's sides are no multiples of 5),
/// each with the position, colour and confidence the pixel has in the full cloud.
@Test
func costVolumeMVSPointStride() throws {
    func points(_ parameters: CostVolumeMVS.Parameters) throws -> [[Float]] {
        let out = try multiViewPlane(parameters: parameters)
        let (p, c, a) = (out.positions.asArray(Float.self), out.colors.asArray(Float.self), out.confidences.asArray(Float.self))
        return a.indices.map { Array(p[3 * $0 ..< 3 * $0 + 3]) + Array(c[3 * $0 ..< 3 * $0 + 3]) + [a[$0]] }
    }
    var p = appMVSParameters
    p.voxelDedupSize = nil
    let every = try points(p)
    p.pointStride = 5
    let strided = try points(p)
    #expect(strided.count > 0 && abs(strided.count * 25 - every.count) <= every.count / 4,
            "stride 5: \(strided.count) of \(every.count) points")
    #expect(Set(strided).isSubset(of: Set(every)))
}

@discardableResult
private func multiViewPlane(parameters: CostVolumeMVS.Parameters) throws -> CostVolumeMVS.Output {
    let w = 48, h = 24
    let fx: Float = 50, fy: Float = 50, cx: Float = Float(w) / 2, cy: Float = Float(h) / 2
    let spacing: Float = 0.5
    let trueDepth: Float = 5.0
    let n = 5
    let shiftPixels = Int((fx * spacing / trueDepth).rounded())   // = 5 per camera

    // Slice each camera's image out of a shared textured canvas: camera i stands at world x =
    // spacing·i, so a point appears shift·i px further left in its image than in camera 0's.
    let canvas = randomTexture(width: w + shiftPixels * (n - 1), height: h, seed: 31)
    let extRgb = MLX.stacked([canvas, canvas, canvas], axis: 2)
    let images = (0..<n).map { i -> MLXArray in
        let img = extRgb[0..., (shiftPixels * i)..<(shiftPixels * i + w), 0...]
        eval(img)
        return img
    }
    let viewmats = (0..<n).map { viewmat(center: SIMD3(spacing * Float($0), 0, 0)) }
    // Sparse points on the plane inside every camera's view (they set the depth range and the
    // covisibility).
    var sparse: [SIMD3<Float>] = []
    for xi in 0...8 {
        for y: Float in [-0.5, 0, 0.5] {
            sparse.append(SIMD3<Float>(Float(xi) * 0.25, y, trueDepth))
        }
    }
    let inputs = CostVolumeMVS.Inputs(
        viewmats: viewmats,
        intrinsics: [Intrinsics](repeating: (fx: fx, fy: fy, cx: cx, cy: cy), count: n),
        images: images.map { .init($0, parameters: parameters) },
        sparsePoints: sparse,
        sceneCenter: SIMD3<Float>(spacing * Float(n - 1) / 2, 0, trueDepth)
    )
    let result = try CostVolumeMVS.build(inputs: inputs, parameters: parameters)

    #expect(result.positions.shape[0] > 0,
        "expected non-empty cloud; got shape \(result.positions.shape)")
    let depths = result.positions[0..., 2].asArray(Float.self)
    let near = depths.filter { abs($0 - trueDepth) < trueDepth * 0.05 }.count
    #expect(near * 100 >= depths.count * 95, "\(near) of \(depths.count) points near the true depth")
    return result
}

/// No crash on hard input (uniform image, 2 cameras), and nothing passes: the uniform image has no
/// confident depth, and 2 cameras cannot reach 3 agreeing views.
@Test
func costVolumeMVSDoesNotCrashOnDifficultScene() throws {
    let w = 16, h = 8
    let rgb = MLXArray([Float](repeating: 0.5, count: h * w * 3), [h, w, 3])   // uniform image
    eval(rgb)
    let inputs = CostVolumeMVS.Inputs(
        viewmats: [viewmat(center: .zero), viewmat(center: SIMD3(-0.5, 0, 0))],
        intrinsics: [(30, 30, 8, 4), (30, 30, 8, 4)],
        images: [rgb, rgb].map { .init($0, parameters: appMVSParameters) },
        sparsePoints: [SIMD3<Float>(0, 0, 5)],
        sceneCenter: SIMD3<Float>(0, 0, 5)
    )
    let result = try CostVolumeMVS.build(inputs: inputs, parameters: appMVSParameters)
    #expect(result.positions.shape == [0, 3])
    #expect(result.colors.shape == [0, 3])
}

/// The points that agree between views, computed pixel by pixel: a pixel stays when at least `vMin`
/// of its frame's neighbors have a depth within `relTol` at the pixel its point falls on, and with
/// `averageDepth` moves along its ray to the mean of the agreeing depths.
private func consistentPoints(
    depths: [[Float]], width: Int, height: Int, viewmats: [[Float]], k: Intrinsics,
    neighbors: (Int) -> [Int], fusion: CostVolumeMVS.FusionConsistency
) -> [(frame: Int, pixel: Int, position: SIMD3<Float>)] {
    func world(_ x: Int, _ y: Int, _ depth: Float, _ vm: [Float]) -> SIMD3<Float> {
        let ray = SIMD3((Float(x) + 0.5 - k.cx) / k.fx, (Float(y) + 0.5 - k.cy) / k.fy, 1)
        return rotation(of: vm).transpose * (ray * depth - SIMD3(vm[3], vm[7], vm[11]))
    }
    var points: [(frame: Int, pixel: Int, position: SIMD3<Float>)] = []
    for frame in depths.indices {
        for pixel in 0..<(width * height) where depths[frame][pixel] > 0 {
            let (x, y) = (pixel % width, pixel / width)
            let p = world(x, y, depths[frame][pixel], viewmats[frame])
            var agreeing = [depths[frame][pixel]]
            for n in neighbors(frame) {
                guard let uv = project(p, viewmats[n], k) else { continue }
                let (u, v) = (Int(uv.x.rounded(.down)), Int(uv.y.rounded(.down)))
                guard (0..<width).contains(u), (0..<height).contains(v) else { continue }
                let seen = depths[n][v * width + u], z = toCamera(p, viewmats[n]).z
                guard seen > 0, abs(z - seen) / z < fusion.relTol else { continue }
                agreeing.append(toCamera(world(u, v, seen, viewmats[n]), viewmats[frame]).z)
            }
            guard agreeing.count > fusion.vMin else { continue }
            let mean = agreeing.reduce(0, +) / Float(agreeing.count)
            points.append((frame, pixel, fusion.averageDepth ? world(x, y, mean, viewmats[frame]) : p))
        }
    }
    return points
}

/// The GPU consistency check keeps the same points, in frame and pixel order, as the check written
/// out above. Depth maps of 6 cameras side by side, each turned a little, viewing a tilted plane,
/// mixed with outliers and invalid pixels.
@Test(arguments: [true, false])
func fusionConsistencyMatchesCPUReference(averageDepth: Bool) {
    let (w, h, n) = (40, 30, 6)
    let k: Intrinsics = (fx: 40, fy: 40, cx: 20, cy: 15)
    let centers = (0..<n).map { SIMD3<Float>(0.3 * Float($0), 0, 0) }
    let viewmats = centers.enumerated().map {
        viewmat(rotation(degrees: Float($0.offset) - 2.5, axis: SIMD3(0.2, 1, 0.1)), center: $0.element)
    }
    var rng = TestLCG(seed: 7)
    let depths = (0..<n).map { i in
        (0..<(w * h)).map { pixel -> Float in
            // The depth at which the pixel's ray meets the plane z = 4 + 0.1·x.
            let ray = rotation(of: viewmats[i]).transpose
                * SIMD3((Float(pixel % w) + 0.5 - k.cx) / k.fx, (Float(pixel / w) + 0.5 - k.cy) / k.fy, 1)
            let z = (4 + 0.1 * centers[i].x) / (ray.z - 0.1 * ray.x)
            let kind = rng.next()
            if kind < 0.1 { return -1 }
            return kind < 0.2 ? z * 1.3 : z * (1 + 0.004 * (rng.next() - 0.5))   // outlier / small noise
        }
    }
    let selection = ReferenceSelection.Parameters(bTarget: 0.6, sigmaB: 0.5, alphaMin: 0.01, baselineToDepth: nil)
    let fusion = CostVolumeMVS.FusionConsistency(neighborCount: 4, vMin: 2, relTol: 0.02, averageDepth: averageDepth)
    let sceneCenter = SIMD3<Float>(0.75, 0, 4)
    let expected = consistentPoints(
        depths: depths, width: w, height: h, viewmats: viewmats, k: k,
        neighbors: {
            ReferenceSelection.selectTopK(
                targetIndex: $0, cameraCenters: centers, sceneCenter: sceneCenter, k: 4, parameters: selection)
        }, fusion: fusion)
    // The color of a pixel is its index and its frame.
    let got = CostVolumeMVS.fuseWithConsistency(
        depth: { depths[$0] },
        dims: Dictionary(uniqueKeysWithValues: (0..<n).map { ($0, (w: w, h: h)) }),
        viewmats: viewmats, intrinsics: Array(repeating: k, count: n),
        colors: { i in (0..<(w * h)).flatMap { [Float($0), Float(i), 0] } },
        cameraCenters: centers, selCenter: Array(repeating: sceneCenter, count: n),
        selParams: Array(repeating: selection, count: n), fusion: fusion)
    let valid = depths.joined().filter { $0 > 0 }.count
    #expect(expected.count > valid / 2 && expected.count < valid, "outliers are dropped and most points remain")
    #expect(got.total == valid && got.kept == expected.count)
    #expect(got.colors.asArray(Float.self) == expected.flatMap { [Float($0.pixel), Float($0.frame), 0] })
    let difference = zip(got.positions.asArray(Float.self), expected.flatMap { [$0.position.x, $0.position.y, $0.position.z] })
        .map { abs($0 - $1) }.max() ?? 0
    #expect(difference < 1e-5, "max |Δpos| = \(difference)")
}
