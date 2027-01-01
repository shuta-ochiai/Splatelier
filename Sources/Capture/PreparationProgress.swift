// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// What the preparation before training (intake, camera poses, depth maps, seed) reports about itself for a display:
// the capture's own cameras and points, step by step (PreparationScene draws them). The reports are small copies of
// what the stages computed anyway; nothing a stage uses depends on them.

import Foundation
import MLX
import simd
import Trainer

/// A point of the display: world position and 8-bit RGB (`color`: r | g << 8 | b << 16).
public struct PreparationPoint: Sendable, Equatable, Codable {
    public var x: Float, y: Float, z: Float
    public var color: UInt32
    public init(_ p: SIMD3<Float>, color: UInt32) {
        (x, y, z) = (p.x, p.y, p.z)
        self.color = color
    }
    public var position: SIMD3<Float> { SIMD3<Float>(x, y, z) }
    static func pack(_ r: UInt8, _ g: UInt8, _ b: UInt8) -> UInt32 { UInt32(r) | UInt32(g) << 8 | UInt32(b) << 16 }
}

/// A camera of the capture as the display draws it.
public struct PreparationCamera: Sendable, Equatable, Codable {
    /// Row-major 4×4 world→camera.
    public var viewmat: [Float]
    /// Half width and half height of the image at depth 1.
    public var halfSize: SIMD2<Float>
    /// Median depth of the ARKit points it sees; nil without any.
    public var sceneDepth: Float?
    public init(viewmat: [Float], halfSize: SIMD2<Float>, sceneDepth: Float?) {
        self.viewmat = viewmat
        self.halfSize = halfSize
        self.sceneDepth = sceneDepth
    }
}

/// Steps of the preparation. Cameras are numbered as in the capture. A stage that is run again (GPUStage) reports again
/// from its first step.
public enum PreparationEvent: Sendable, Codable {
    public enum Comparison: Sendable, Codable { case neighbours, loop, wideLoop }

    /// The cameras as captured and the points ARKit saw (a subset).
    case started(cameras: [PreparationCamera], points: [SIMD3<Float>])
    /// A frame's image is measured (the quality filter, the wide-angle matching, the measuring of tracks).
    case reading(frame: Int)
    /// The frames that go on.
    case kept(frames: [Int])
    /// The feature points of a frame, with the frame's colors; `tracks` tells the same point in other frames.
    case features(frame: Int, points: [PreparationPoint], tracks: [UInt64])
    /// The wide-angle matching waits for its models, which takes long the first time after an install or update.
    case preparingModels(Bool)
    /// The frames the wide-angle matching takes its pairs from.
    case wideAngle(frames: [Int])
    /// Two frames were compared; `matched`: they show the same things.
    case compared(a: Int, b: Int, kind: Comparison, matched: Bool)
    /// Cameras (by frame) and points after a step of the adjustment, in the capture's coordinates. The points are the
    /// same ones, in the same order, each time (none: only cameras moved). `errors`: how far (px) a point is from where
    /// the frames saw it; negative: no longer used.
    case adjusted(cameras: [Int: [Float]], points: [PreparationPoint], errors: [Float])
    /// The final poses, by frame.
    case posesFinished(cameras: [Int: [Float]])
    /// Points of a frame's depth map.
    case depth(frame: Int, points: [PreparationPoint])
    /// Which of these points the other depth maps confirm.
    case depthChecked(frame: Int, kept: [Bool])
    /// The points training starts from (a subset).
    case seed(points: [PreparationPoint])
}

/// Hands the events to an observer; the stages hold it as an optional (nil: nothing is computed for the display).
/// The observer is called on the threads of the stages and must return at once.
public struct PreparationReporter: Sendable {
    /// Most points of a kind it reports.
    static let sparseBudget = 18_000, adjustedBudget = 24_000, depthBudget = 36_000, seedBudget = 40_000

    let send: @Sendable (PreparationEvent) -> Void
    private let indexOfTimestamp: [TimeInterval: Int]

    init(scene: CapturedScene, send: @escaping @Sendable (PreparationEvent) -> Void) {
        self.send = send
        var index: [TimeInterval: Int] = [:]
        for (i, f) in scene.frames.enumerated() { index[f.timestamp] = i }
        indexOfTimestamp = index
    }

    func index(_ frame: CapturedFrame) -> Int { indexOfTimestamp[frame.timestamp] ?? 0 }
    func indices(_ frames: [CapturedFrame]) -> [Int] { frames.map { (f: CapturedFrame) -> Int in index(f) } }

    func started(_ scene: CapturedScene) {
        send(.started(cameras: Self.cameras(of: scene), points: Self.subset(scene.sparsePoints, Self.sparseBudget)))
    }

    /// Cameras of a capture for the display (also what it shows before the preparation starts).
    static func cameras(of scene: CapturedScene) -> [PreparationCamera] {
        scene.frames.map { (f: CapturedFrame) -> PreparationCamera in
            let depths: [Float] = f.featureObservations.map(\.cameraPoint.z).filter { (z: Float) -> Bool in z > 0 }.sorted()
            let half = SIMD2<Float>(Float(f.width) / (2 * f.intrinsics.fx), Float(f.height) / (2 * f.intrinsics.fy))
            return PreparationCamera(viewmat: f.viewmat, halfSize: half, sceneDepth: depths.isEmpty ? nil : depths[depths.count / 2])
        }
    }

    static func subset<T>(_ values: [T], _ budget: Int) -> [T] {
        guard values.count > budget else { return values }
        return (0..<budget).map { (i: Int) -> T in values[i * values.count / budget] }
    }

    /// Camera-to-world: rotation (columns: right, down, forward) and center.
    static func pose(_ v: [Float]) -> (rotation: simd_float3x3, center: SIMD3<Float>) {
        let columns = simd_float3x3(SIMD3<Float>(v[0], v[1], v[2]), SIMD3<Float>(v[4], v[5], v[6]), SIMD3<Float>(v[8], v[9], v[10]))
        let t = SIMD3<Float>(v[3], v[7], v[11])
        return (columns, -(columns * t))
    }

    /// The colors of a frame at given pixels, read from the image's own memory.
    static func colors(_ image: MLXArray, at pixels: [SIMD2<Float>]) -> [UInt32] {
        let bytes: MLXArray = image.dtype == .uint8 ? image : (image * 255).asType(.uint8)
        let h = bytes.shape[0], w = bytes.shape[1]
        let data = bytes.asData(access: .noCopyIfContiguous).data
        guard data.count >= h * w * 3 else { return [UInt32](repeating: 0x808080, count: pixels.count) }
        return data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> [UInt32] in
            pixels.map { (p: SIMD2<Float>) -> UInt32 in
                let x = max(0, min(w - 1, Int(p.x))), y = max(0, min(h - 1, Int(p.y)))
                let o = (y * w + x) * 3
                return PreparationPoint.pack(raw[o], raw[o + 1], raw[o + 2])
            }
        }
    }

    /// Every `step`-th valid pixel of a depth map, so that a frame gives about `count` points.
    static func samples(_ v: CostVolumeMVS.DepthView, count: Int) -> [Int] {
        var valid: [Int] = []
        // A coarse grid first: the display needs a few of the map's pixels only.
        let grid = max(1, Int((Float(v.width * v.height) / Float(max(1, count * 6))).squareRoot()))
        for y in stride(from: grid / 2, to: v.height, by: grid) {
            for x in stride(from: grid / 2, to: v.width, by: grid) where v.depth[y * v.width + x] > 0 { valid.append(y * v.width + x) }
        }
        return subset(valid, count)
    }

    static func points(_ v: CostVolumeMVS.DepthView, at pixels: [Int]) -> [PreparationPoint] {
        let (rotation, center) = pose(v.viewmat)
        return pixels.map { (i: Int) -> PreparationPoint in
            let z = v.depth[i]
            let x = (Float(i % v.width) + 0.5 - v.intrinsics.cx) / v.intrinsics.fx * z
            let y = (Float(i / v.width) + 0.5 - v.intrinsics.cy) / v.intrinsics.fy * z
            let color = PreparationPoint.pack(v.rgb[i * 3], v.rgb[i * 3 + 1], v.rgb[i * 3 + 2])
            return PreparationPoint(rotation * SIMD3<Float>(x, y, z) + center, color: color)
        }
    }

    func seed(_ cloud: CaptureTraining.SeedCloud) {
        let n = cloud.count, m = min(n, Self.seedBudget)
        guard m > 0 else { return }
        let picked = MLXArray((0..<m).map { (i: Int) -> Int32 in Int32(i * n / m) })
        let positions: [Float] = cloud.positions.take(picked, axis: 0).hostValues(Float.self)
        let colors: [Float] = cloud.colors.take(picked, axis: 0).hostValues(Float.self)
        func byte(_ v: Float) -> UInt8 { UInt8(max(0, min(255, v * 255))) }
        send(.seed(points: (0..<m).map { (i: Int) -> PreparationPoint in
            let p = SIMD3<Float>(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2])
            return PreparationPoint(p, color: PreparationPoint.pack(byte(colors[i * 3]), byte(colors[i * 3 + 1]), byte(colors[i * 3 + 2])))
        }))
    }
}

/// Reports the depth maps of one run of MVS: points as each map is estimated, then which of them the others confirm.
final class PreparationDepthReport {
    private let reporter: PreparationReporter
    private var frameOfPose: [[Float]: Int] = [:]
    private var sampled: [Int: [Int]] = [:]
    private let perFrame: Int

    init(_ reporter: PreparationReporter, frames: [CapturedFrame]) {
        self.reporter = reporter
        for f in frames { frameOfPose[f.viewmat] = reporter.index(f) }
        perFrame = max(24, PreparationReporter.depthBudget / max(1, frames.count))
    }

    func estimated(_ v: CostVolumeMVS.DepthView) {
        guard let frame = frameOfPose[v.viewmat] else { return }
        let pixels = PreparationReporter.samples(v, count: perFrame)
        sampled[frame] = pixels
        reporter.send(.depth(frame: frame, points: PreparationReporter.points(v, at: pixels)))
    }

    func checked(_ v: CostVolumeMVS.DepthView) {
        guard let frame = frameOfPose[v.viewmat], let pixels = sampled[frame] else { return }
        reporter.send(.depthChecked(frame: frame, kept: pixels.map { (i: Int) -> Bool in v.depth[i] > 0 }))
    }
}

/// Reports the pose stage: the features with their colors, then the state after each step of the adjustment, moved onto
/// ARKit's cameras as the final result is (the solver's own origin and scale drift from round to round).
final class PreparationPoseReport {
    private let reporter: PreparationReporter
    private let frames: [Int]
    private let priorCenters: [SIMD3<Double>]
    private var pixels: [[SIMD2<Float>]], colors: [[UInt32]]
    /// The points shown: index in the solver's state → place in the report.
    private var slots: [Int32] = [], shown: [Int] = [], shownColors: [UInt32] = []

    init(_ reporter: PreparationReporter, scene: CapturedScene) {
        self.reporter = reporter
        frames = reporter.indices(scene.frames)
        priorCenters = scene.frames.map { (f: CapturedFrame) -> SIMD3<Double> in SIMD3<Double>(FrameSubsampler.cameraCenter(viewmat: f.viewmat)) }
        pixels = .init(repeating: [], count: scene.frames.count)
        colors = .init(repeating: [], count: scene.frames.count)
    }

    func reading(_ i: Int) { reporter.send(.reading(frame: frames[i])) }

    func compared(_ a: Int, _ b: Int, _ kind: PreparationEvent.Comparison, matched: Bool) {
        reporter.send(.compared(a: frames[a], b: frames[b], kind: kind, matched: matched))
    }

    func features(_ i: Int, frame: CapturedFrame, image: MLXArray, keypoints: [SIMD2<Float>]) {
        let k = frame.intrinsics
        let seen: [ARKitFeatureObservation] = frame.featureObservations.filter { (o: ARKitFeatureObservation) -> Bool in o.cameraPoint.z > 0 }
        let projected: [SIMD2<Float>] = seen.map { (o: ARKitFeatureObservation) -> SIMD2<Float> in
            let p = o.cameraPoint
            return SIMD2<Float>(k.fx * p.x / p.z + k.cx, k.fy * p.y / p.z + k.cy)
        }
        pixels[i] = projected + keypoints
        colors[i] = PreparationReporter.colors(image, at: pixels[i])
        let (rotation, center) = PreparationReporter.pose(frame.viewmat)
        let points: [PreparationPoint] = seen.enumerated().map { (j: Int, o: ARKitFeatureObservation) -> PreparationPoint in
            PreparationPoint(rotation * o.cameraPoint + center, color: colors[i][j])
        }
        reporter.send(.features(frame: frames[i], points: points, tracks: seen.map(\.trackID)))
    }

    /// Picks the points to show: `tracks` first (seen from many frames), then evenly from the pairs.
    func choose(observations: [BundleAdjustment.Observation], pairCount: Int, pointCount: Int) {
        let budget = PreparationReporter.adjustedBudget
        let tracks = PreparationReporter.subset(Array(pairCount..<pointCount), budget * 3 / 4)
        shown = tracks + PreparationReporter.subset(Array(0..<pairCount), budget - tracks.count)
        slots = [Int32](repeating: -1, count: pointCount)
        for (s, p) in shown.enumerated() { slots[p] = Int32(s) }
        shownColors = [UInt32](repeating: 0, count: shown.count)
        for o in observations where slots[o.pointIndex] >= 0 {
            let s = Int(slots[o.pointIndex])
            guard shownColors[s] == 0 else { continue }
            // The color of the nearest feature the frame was read at; it is the same corner, or one beside it.
            var best: Float = 24 * 24, color: UInt32 = 0
            for (q, c) in zip(pixels[o.cameraIndex], colors[o.cameraIndex]) {
                let d = simd_distance_squared(q, o.pixel)
                if d < best { (best, color) = (d, c) }
            }
            shownColors[s] = color
        }
        for s in shownColors.indices where shownColors[s] == 0 { shownColors[s] = 0x90808C }
        pixels = []
        colors = []
    }

    /// Cameras only (the pose graph).
    func moved(viewmats: [[Float]]) { send(BundleAdjustment.State(viewmats: viewmats, points: []), errors: []) }

    func adjusted(_ state: BundleAdjustment.State, observations: [BundleAdjustment.Observation], intrinsics: [Intrinsics]) {
        var sum = [Float](repeating: 0, count: shown.count), count = [Float](repeating: 0, count: shown.count)
        for o in observations where o.pointIndex < slots.count && slots[o.pointIndex] >= 0 {
            let s = Int(slots[o.pointIndex]), v = state.viewmats[o.cameraIndex], k = intrinsics[o.cameraIndex], p = state.points[o.pointIndex]
            let x = v[0] * p.x + v[1] * p.y + v[2] * p.z + v[3]
            let y = v[4] * p.x + v[5] * p.y + v[6] * p.z + v[7]
            let z = v[8] * p.x + v[9] * p.y + v[10] * p.z + v[11]
            guard z > 1e-3 else { continue }
            sum[s] += simd_distance(SIMD2<Float>(k.fx * x / z + k.cx, k.fy * y / z + k.cy), o.pixel)
            count[s] += 1
        }
        send(state, errors: zip(sum, count).map { (s: Float, n: Float) -> Float in n > 0 ? s / n : -1 })
    }

    private func send(_ state: BundleAdjustment.State, errors: [Float]) {
        let picked: [SIMD3<Float>] = state.points.isEmpty ? [] : shown.map { (p: Int) -> SIMD3<Float> in state.points[p] }
        var small = BundleAdjustment.State(viewmats: state.viewmats, points: picked)
        let centers: [SIMD3<Double>] = state.viewmats.map { (v: [Float]) -> SIMD3<Double> in SIMD3<Double>(FrameSubsampler.cameraCenter(viewmat: v)) }
        if centers.count >= 3, let s = CaptureBA.umeyamaSimilarity(src: centers, dst: priorCenters) {
            small = CaptureBA.applySimilarity(s, to: small)
        }
        var cameras: [Int: [Float]] = [:]
        for (i, v) in small.viewmats.enumerated() { cameras[frames[i]] = v }
        let points: [PreparationPoint] = zip(small.points, shownColors).map { (p: SIMD3<Float>, c: UInt32) -> PreparationPoint in PreparationPoint(p, color: c) }
        reporter.send(.adjusted(cameras: cameras, points: points, errors: points.isEmpty ? [] : errors))
    }
}
