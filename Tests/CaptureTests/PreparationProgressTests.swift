// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The reports of the preparation (PreparationEvent) change nothing in its result, and the picture made of them is the
// right way round.

import Foundation
import Metal
import MLX
import simd
import Testing
@testable import Capture
@testable import Trainer

private final class Events: @unchecked Sendable {
    private let lock = NSLock()
    private var list: [PreparationEvent] = []
    func add(_ e: PreparationEvent) { lock.withLock { list.append(e) } }
    var all: [PreparationEvent] { lock.withLock { list } }
}

@Suite(.serialized)
struct PreparationProgressTests {
    /// The stages one by one on the same input. The whole preparation cannot be compared: the pose solve does not
    /// repeat bit for bit even without reports, and on this plane its small differences grow. The solver hands its state
    /// out as values after each round.
    @Test
    func reportsLeaveTheStagesAsTheyAre() throws {
        let scene = planeScene(), events = Events()
        let reporter = PreparationReporter(scene: scene) { events.add($0) }
        let features: [ORBPipeline.FrameFeatures] = scene.frames.map { (f: CapturedFrame) -> ORBPipeline.FrameFeatures in
            ORBPipeline.extract(luma: CensusTransform.rgbToLuma(f.imageFloat), fastThreshold: 0.05, maxKeypoints: 500)
        }
        let pairs = (0..<13).map { (a: features[$0], b: features[$0 + 1], epipolar: ORBPipeline.EpipolarGuide?.none) }
        var told: [Int: [ORBPipeline.Match]] = [:]
        let matches = ORBPipeline.matchBatch(pairs, pairsPerEval: 5) { told[$0] = $1 }
        #expect(matches == ORBPipeline.matchBatch(pairs) && matches == (0..<13).map { told[$0] ?? [] })

        func intake(_ r: PreparationReporter?) throws -> [TimeInterval] {
            try CaptureTraining.filterFrames(scene: scene, frameQualityFilter: .init(), reporter: r, log: { _ in }).scene.frames.map(\.timestamp)
        }
        #expect(try intake(nil) == intake(reporter))

        func cloud(_ r: PreparationReporter?) throws -> (positions: [Float], colors: [Float], depths: [[Float]]) {
            var depths: [[Float]] = []
            let clip = CaptureTraining.SeedFarClip(frames: scene.frames, sceneScale: CaptureTraining.sceneScale(scene.frames), factor: 6)
            let c = try #require(try CaptureTraining.mvsSeedCloud(
                scene: scene, parameters: CaptureTraining.MVSMode.mvsParameters, downscale: 1, farClip: clip,
                depthMaps: { depths.append($0.depth) }, reporter: r, log: { _ in }))
            return (c.positions.hostValues(Float.self), c.colors.hostValues(Float.self), depths)
        }
        let a = try cloud(nil), b = try cloud(reporter)
        // The cloud's points come in no fixed order.
        func sorted(_ v: [Float]) -> [[Float]] { stride(from: 0, to: v.count, by: 3).map { Array(v[$0..<($0 + 3)]) }.sorted { $0.lexicographicallyPrecedes($1) } }
        #expect(a.depths == b.depths && sorted(a.positions) == sorted(b.positions) && sorted(a.colors) == sorted(b.colors))
        #expect(!a.positions.isEmpty && events.all.count > 14)
    }

    @Test
    func stepsAreReportedInOrder() throws {
        let events = Events()
        let geometry = try CaptureTraining.prepareGeometry(scene: planeScene(), progress: { events.add($0) }, mvsDownscale: 1) { _ in }
        let cloud = try #require(geometry.takeSeedCloud())
        var order: [String] = [], finished: [Int: [Float]] = [:], read: Set<Int> = [], depths: Set<Int> = [], seeds = 0
        for e in events.all {
            let name: String
            switch e {
            case .started(let cameras, _): name = "started"; #expect(cameras.count == 14)
            case .reading(let f): name = order.contains("kept") ? "measured" : "reading"; read.insert(f)
            case .kept: name = "kept"
            case .features: name = "features"
            case .compared: name = "compared"
            case .preparingModels: name = "models"
            case .wideAngle: name = "wide"
            case .adjusted(_, let points, let errors): name = "adjusted"; #expect(points.count == errors.count)
            case .posesFinished(let cameras): name = "finished"; finished = cameras
            case .depth(let f, let points): name = "depth"; depths.insert(f); #expect(!points.isEmpty)
            case .depthChecked: name = "checked"
            case .seed(let points): name = "seed"; seeds = points.count
            }
            if order.last != name { order.append(name) }
        }
        #expect(order == ["started", "reading", "kept", "features", "compared", "adjusted", "finished", "depth", "checked", "seed"])
        #expect(read.count == 14 && !depths.isEmpty && seeds == min(cloud.count, PreparationReporter.seedBudget))
        for f in geometry.scene.frames { #expect(finished[Int(f.timestamp)] == f.viewmat) }
    }

    /// A camera 2 m before the origin, looking along -z with +y up.
    private static let camera = PreparationCamera(viewmat: [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 2, 0, 0, 0, 1],
                                                  halfSize: SIMD2<Float>(0.5, 0.5), sceneDepth: 2)

    @Test
    func pictureIsUprightAndNotMirrored() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let scene = PreparationScene(), renderer = try PreparationRenderer(scene: scene, device: device)
        let red: UInt32 = 0x0000FF, green: UInt32 = 0x00FF00
        scene.receive(.started(cameras: [Self.camera], points: []))
        scene.receive(.seed(points: [PreparationPoint(SIMD3<Float>(0.5, 0, 0), color: red), PreparationPoint(SIMD3<Float>(0, 0.5, 0), color: green)]))
        for i in 0...90 { scene.advance(to: Double(i) / 30) }   // the points have come up
        // (x right, y down) of the picture's points where channel `c` (BGRA) stands out
        func place(_ image: [UInt8], _ c: Int) -> SIMD2<Float>? {
            var sum = SIMD2<Float>(0, 0), n: Float = 0
            for y in 0..<200 { for x in 0..<200 {
                let o = (y * 200 + x) * 4
                if image[o + c] > 150, image[o + 3 - c] < 100 { sum += SIMD2<Float>(Float(x), Float(y)); n += 1 }
            } }
            return n > 0 ? sum / n : nil
        }
        // Through the camera: (0.5, 0) at 2 m is at half of the half width.
        let seen = try #require(renderer.image(width: 200, height: 200, scale: 4, viewProjection: PreparationScene.viewProjection(of: Self.camera)))
        let r = try #require(place(seen, 2)), g = try #require(place(seen, 1))
        #expect(simd_distance(r, SIMD2<Float>(150, 100)) < 2)
        #expect(simd_distance(g, SIMD2<Float>(100, 50)) < 2)
        // The orbit starts behind the camera and swings; up stays up and right stays right.
        let orbit = try #require(renderer.image(width: 200, height: 200, scale: 4))
        let ro = try #require(place(orbit, 2)), go = try #require(place(orbit, 1))
        #expect(go.y < ro.y - 5 && ro.x > go.x + 5)
    }

    @Test
    func rejectedPointsAndDroppedFramesGo() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let scene = PreparationScene(), renderer = try PreparationRenderer(scene: scene, device: device)
        scene.receive(.started(cameras: [Self.camera, Self.camera], points: []))
        scene.receive(.kept(frames: [0]))
        scene.receive(.depth(frame: 0, points: [PreparationPoint(SIMD3<Float>(0, 0, 0), color: 0xFFFFFF)]))
        scene.advance(to: 0)
        let withFrame = scene.segments().lines.count
        for i in 0...60 { scene.advance(to: Double(i) / 30) }
        let before = try #require(renderer.image(width: 100, height: 100, scale: 8, viewProjection: PreparationScene.viewProjection(of: Self.camera)))
        scene.receive(.depthChecked(frame: 0, kept: [false]))
        scene.receive(.compared(a: 0, b: 7, kind: .loop, matched: true))   // a frame it does not know
        for i in 0...100 { scene.advance(to: 2 + Double(i) / 30) }
        let after = try #require(renderer.image(width: 100, height: 100, scale: 8, viewProjection: PreparationScene.viewProjection(of: Self.camera)))
        let middle = (50 * 100 + 50) * 4
        #expect(before[middle] > 150 && after[middle] < 90)
        #expect(scene.segments().lines.count < withFrame)
    }

    /// The pair that matched is shown, and not beyond the matching.
    @Test
    func wideAnglePairIsShown() {
        let scene = PreparationScene()
        var side = Self.camera
        side.viewmat = [0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, 2, 0, 0, 0, 1]   // from +x, looking along -x
        scene.receive(.started(cameras: [Self.camera, side, Self.camera], points: [SIMD3<Float>(0, 0, 0)]))
        scene.receive(.compared(a: 0, b: 1, kind: .wideLoop, matched: true))
        scene.receive(.compared(a: 0, b: 2, kind: .wideLoop, matched: false))
        scene.advance(to: 0.1)
        #expect(scene.shownWidePair == [0, 1])
        scene.receive(.adjusted(cameras: [:], points: [], errors: []))
        scene.advance(to: 0.2)
        #expect(scene.shownWidePair == nil)
    }

    /// Of many cameras only some are drawn; those of the wide-angle matching are, before one of them grows.
    @Test
    func wideAngleCamerasAreDrawnBeforeTheyGrow() {
        let scene = PreparationScene()
        let cameras = (0..<90).map { Self.camera(Float($0) * 0.1) }
        scene.receive(.started(cameras: cameras, points: []))
        scene.receive(.compared(a: 0, b: 1, kind: .neighbours, matched: false))
        func isDrawn(_ i: Int) -> Bool {
            let c = scene.poses[i].center
            return scene.segments().lines.contains { simd_distance(SIMD3<Float>($0.ax, $0.ay, $0.az), c) < 1e-5 }
        }
        scene.advance(to: 0)
        for k in 1...10 { scene.advance(to: Double(k) * 0.1) }
        #expect(!isDrawn(7) && !isDrawn(49))
        scene.receive(.wideAngle(frames: [7, 49]))
        for k in 11...20 { scene.advance(to: Double(k) * 0.1) }
        #expect(isDrawn(7) && isDrawn(49) && !isDrawn(9) && scene.shownWidePair == nil)
    }

    /// While the surface is measured for the mesh: a camera lights up only where a small one is seen already.
    @Test
    func measuringCamerasAreDrawnBeforeTheyLightUp() {
        let scene = PreparationScene(), cameras = (0..<90).map { Self.camera(Float($0) * 0.1) }
        scene.receive(.started(cameras: cameras, points: []))
        scene.receive(.seed(points: [PreparationPoint(SIMD3<Float>(0, 0, 0), color: 0)]))
        var time = 0.0
        func wait(_ seconds: Double) { for _ in 0..<Int((seconds * 20).rounded()) { time += 0.05; scene.advance(to: time) } }
        /// The strongest line at a camera's center; its width, which grows with the light.
        func look(_ i: Int) -> (alpha: UInt32, width: Float) {
            let at = scene.poses[i].center
            let lines = scene.segments().lines.filter { simd_distance(SIMD3<Float>($0.ax, $0.ay, $0.az), at) < 1e-5 }
            return (lines.map { $0.colorA >> 24 }.max() ?? 0, lines.map(\.width).max() ?? 0)
        }
        wait(6)
        guard let drawn = (0..<5).first(where: { look($0).width > 0 }) else { Issue.record("no camera drawn"); return }
        #expect(look(drawn).alpha < 10)
        let hidden = drawn + 1, points = [PreparationPoint(SIMD3<Float>(0, 0, 0), color: 0)]
        scene.flash(viewmat: cameras[drawn].viewmat, points: points)
        wait(0.05)
        #expect(look(drawn).width < 1.2)   // not out of nothing
        for _ in 0..<4 { scene.flash(viewmat: cameras[hidden].viewmat, points: points); wait(0.5) }
        #expect(look(drawn).alpha > 60 && look(drawn).width < 1.2 && look(hidden).width == 0)
        scene.flash(viewmat: cameras[drawn].viewmat, points: points)
        wait(0.05)
        #expect(look(drawn).width > 2)
        wait(7)
        #expect(look(drawn).alpha < 10)
    }

    /// Only a long wait for the models is told, and it ends with them.
    @Test
    func longWaitForTheModelsIsTold() {
        let scene = PreparationScene()
        scene.receive(.started(cameras: [Self.camera], points: []))
        scene.receive(.preparingModels(true))
        scene.advance(to: 0)
        scene.advance(to: 1)
        #expect(!scene.waitsForModels)
        scene.advance(to: 2)
        #expect(scene.waitsForModels)
        scene.receive(.preparingModels(false))
        scene.advance(to: 2.1)
        #expect(!scene.waitsForModels)
    }

    @Test
    func factorFollowsTheMoves() {
        func factor(_ move: Float, turn: Float = 0) -> Int {
            PreparationCorrection.factor(moves: [Float](repeating: move, count: 20), turns: [Float](repeating: turn, count: 20), size: 0.1)
        }
        #expect([0.0001, 0.002, 0.0049, 0.011, 0.02, 0.05, 0.1, 3].map { factor($0) } == [10, 10, 10, 10, 5, 2, 1, 1])
        #expect(factor(0) == 10 && factor(0.002, turn: 0.12) == 5)
        // One camera far off does not make the others' moves invisible.
        #expect(PreparationCorrection.factor(moves: [Float](repeating: 0.002, count: 19) + [1], turns: [], size: 0.1) == 10)
    }

    /// World to camera of a camera at (x, 0, 2), turned about y, looking along -z
    private static func camera(_ x: Float, angle: Float = 0) -> PreparationCamera {
        let (c, s) = (cos(angle), sin(angle))
        return PreparationCamera(viewmat: [c, 0, s, -(c * x + s * 2), 0, -1, 0, 0, s, 0, -c, -(s * x - c * 2), 0, 0, 0, 1],
                                 halfSize: SIMD2<Float>(0.5, 0.5), sceneDepth: 2)
    }

    /// The first step is shown from final + factor · (before - final), a later one at true size, and a camera that did
    /// not move is not moved.
    @Test
    func onlyTheFirstStepIsEnlargedAndStillCamerasStayStill() throws {
        let scene = PreparationScene()
        scene.receive(.started(cameras: [Self.camera(0), Self.camera(1), Self.camera(2)], points: []))
        scene.advance(to: 0)
        #expect(scene.correction == nil && scene.segments().lines.count == 3 * 8)   // the cameras, no path between them
        let still = Self.camera(1)
        func adjusted(_ a: PreparationCamera, _ b: PreparationCamera) -> PreparationEvent {
            .adjusted(cameras: [0: a.viewmat, 1: still.viewmat, 2: b.viewmat], points: [], errors: [])
        }
        var time: Float = 0
        func run(_ seconds: Float) -> (begun: Float?, told: PreparationScene.Correction?, places: [[PreparationCorrection.Pose]]) {
            var begun: Float?, told: PreparationScene.Correction?, places: [[PreparationCorrection.Pose]] = []
            let from = time
            while time < from + seconds {
                time += 1 / 30
                scene.advance(to: Double(time))
                if begun == nil, let c = scene.correction { (begun, told) = (time - from, c) }
                places.append(scene.poses)
            }
            return (begun, told, places)
        }
        scene.receive(adjusted(Self.camera(0.01), Self.camera(2.01, angle: 0.002)))
        let first = run(6), start = try #require(first.begun), told = try #require(first.told), factor = Float(told.factor)
        #expect(factor >= 5 && factor <= 10 && told.enlarged && abs(told.largest - 0.01) < 1e-5 && scene.correction == nil)
        for p in first.places { #expect(p[1].center == SIMD3<Float>(1, 0, 2) && p[1].rotation == first.places[0][1].rotation) }
        let held = first.places[Int((start + PreparationCorrection.swap) * 30) + 1], end = try #require(first.places.last)
        #expect(abs(held[0].center.x - (0.01 - factor * 0.01)) < 1e-4 && abs(held[2].center.x - (2.01 - factor * 0.01)) < 1e-4)
        #expect(simd_distance(end[0].center, SIMD3<Float>(0.01, 0, 2)) < 1e-6)
        let turned = acos(min(1, simd_dot(held[2].rotation.columns.2, end[2].rotation.columns.2)))
        #expect(abs(turned - factor * 0.002) < 1e-3)

        scene.receive(adjusted(Self.camera(0.02), Self.camera(2.01, angle: 0.002)))
        let second = run(4), then = try #require(second.told)
        #expect(!then.enlarged && abs(then.largest - 0.01) < 1e-5 && scene.correction == nil)
        for p in second.places { #expect(p[0].center.x > 0.01 - 1e-5 && p[0].center.x < 0.02 + 1e-5 && p[1].center == SIMD3<Float>(1, 0, 2)) }
        #expect(abs(scene.poses[0].center.x - 0.02) < 1e-6)
    }

    /// With Reduce Motion the view does not turn or travel, and the first step is at true size.
    @Test
    func calmStandsStill() throws {
        let scene = PreparationScene()
        scene.calm = true
        scene.receive(.started(cameras: [Self.camera(0), Self.camera(1), Self.camera(2)], points: []))
        scene.advance(to: 0)
        let view = scene.viewProjection(aspect: 1)
        scene.receive(.adjusted(cameras: [0: Self.camera(0.01).viewmat, 2: Self.camera(2.01).viewmat], points: [], errors: []))
        var told: PreparationScene.Correction?
        for _ in 0..<120 {
            scene.advance(by: 1 / 30)
            told = told ?? scene.correction
            #expect(scene.viewProjection(aspect: 1) == view && scene.poses[0].center.x > -1e-5)
        }
        #expect(told?.enlarged == false && abs(scene.poses[0].center.x - 0.01) < 1e-6)
    }

    /// The orbit's center comes to the middle of what the texts leave free, and what filled the smaller side fills that.
    @Test
    func textsKeepTheirRoom() {
        let scene = PreparationScene()
        scene.receive(.started(cameras: [Self.camera(0), Self.camera(1), Self.camera(2)], points: []))
        scene.advance(to: 0)
        let size = SIMD2<Float>(400, 500), center = SIMD4<Float>(scene.subject.x, scene.subject.y, scene.subject.z, 1)
        let plain = scene.viewProjection(aspect: 0.8), roomy = scene.viewProjection(viewport: size, top: 150, bottom: 50)
        func pixel(_ m: simd_float4x4, _ p: SIMD4<Float>) -> SIMD2<Float> {
            let c = m * p
            return SIMD2<Float>(1 + c.x / c.w, 1 - c.y / c.w) / 2 * size
        }
        #expect(simd_distance(pixel(plain, center), SIMD2<Float>(200, 250)) < 0.1)
        #expect(simd_distance(pixel(roomy, center), SIMD2<Float>(200, 300)) < 0.1)
        let aside = center + SIMD4<Float>(0, 0.3, 0, 0)
        #expect(abs((pixel(roomy, aside).y - 300) / (pixel(plain, aside).y - 250) - 0.75) < 1e-3)
    }

    /// From one side, all that the photos show is shown; around a thing seen from all sides, only the thing.
    @Test
    func aWallIsShownWhole() {
        // Three places before a wall 3 m away, each photo 3 m wide
        let wall = (0..<3).map { PreparationCamera(viewmat: [1, 0, 0, 1 - Float($0), 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
                                                   halfSize: SIMD2<Float>(0.5, 0.45), sceneDepth: 3) }
        let scene = PreparationScene()
        scene.receive(.started(cameras: wall, points: []))
        scene.advance(to: 0)
        let s = scene.subject, edge = simd_distance(SIMD3<Float>(2.5, 1.35, 3), SIMD3<Float>(s.x, s.y, s.z))
        #expect(edge <= MeshScene.near * s.w * scene.range + 1e-3 && scene.range < 3)
        let around = (0..<12).map { (i: Int) -> PreparationCamera in
            let a = Float(i) * .pi / 6, c = cos(a), s = sin(a)
            return PreparationCamera(viewmat: [c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 3, 0, 0, 0, 1], halfSize: SIMD2<Float>(0.6, 0.45), sceneDepth: 3)
        }
        scene.receive(.started(cameras: around, points: []))
        scene.advance(to: 0.1)
        #expect(scene.range == 1)
    }

    /// The swing before a thing seen from one side goes no further to the sides than the photos were taken from.
    @Test
    func theSwingStaysWhereThePhotosWereTaken() {
        func furthest(_ widest: Float) -> Float {
            let scene = PreparationScene()
            scene.receive(.started(cameras: (0...20).map { Self.camera(0, angle: widest * (Float($0) / 10 - 1)) }, points: []))
            return (0..<600).map { (i: Int) -> Float in
                scene.advance(to: Double(i) * 0.1)
                let d = scene.viewDirection
                return abs(atan2(d.x, d.z))
            }.max() ?? 0
        }
        let narrow = furthest(0.5), wide = furthest(1.2)
        #expect(narrow > 0.35 && narrow < 0.5)
        #expect(wide > 0.85 && wide < 0.91)
    }

    /// The depth maps can come in the middle of the enlarged step: it ends there, also what is told of it.
    @Test
    func depthEndsTheCorrection() {
        let scene = PreparationScene(), last = Self.camera(0.02)
        scene.receive(.started(cameras: [Self.camera(0), Self.camera(1)], points: []))
        scene.receive(.adjusted(cameras: [0: Self.camera(0.01).viewmat], points: [], errors: []))
        for i in 0...45 { scene.advance(to: Double(i) / 30) }
        #expect(scene.correction?.enlarged == true && scene.poses[0].center.x < 0)
        scene.receive(.posesFinished(cameras: [0: last.viewmat, 1: Self.camera(1).viewmat]))
        scene.receive(.depth(frame: 0, points: []))
        scene.advance(to: 1.6)
        #expect(scene.stage == .depth && scene.correction == nil && scene.poses[0].center.x > 0.01 - 1e-5)
        for i in 48...150 { scene.advance(to: Double(i) / 30) }
        #expect(scene.correction == nil && abs(scene.poses[0].center.x - 0.02) < 1e-6)
    }
}
