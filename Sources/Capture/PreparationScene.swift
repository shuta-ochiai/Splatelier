// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The picture of the preparation: takes its events (PreparationEvent, from any thread) and keeps what is to be drawn at
// a given time, for PreparationRenderer. Everything shown is the capture's own data: cameras, points and the pairs of
// frames as the stages reported them. The first step of the pose correction is shown enlarged (PreparationCorrection), the
// later ones at their true size; `correction` has the real distance and the factor. Amber: before a step, or far off;
// mint: matched, corrected.

import Foundation
import simd

public final class PreparationScene: @unchecked Sendable {
    /// A point as the shader reads it (64 bytes, `Point` there). A step that begins at `move` shows it at `old`, then
    /// gliding from `from` (enlarged in the first step) to `to`.
    struct PointVertex {
        var fx: Float, fy: Float, fz: Float
        var birth: Float
        var tx: Float, ty: Float, tz: Float
        var move: Float
        var color: UInt32
        var death: Float = .greatestFiniteMagnitude
        var flash: Float = -100
        /// 0 (fits) … 1 (far off) before and after the move.
        var heatFrom: Float = 0
        var heatTo: Float = 0
        var ox: Float, oy: Float, oz: Float

        init(_ p: SIMD3<Float>, color: UInt32, birth: Float) {
            (fx, fy, fz) = (p.x, p.y, p.z)
            (tx, ty, tz) = (p.x, p.y, p.z)
            (ox, oy, oz) = (p.x, p.y, p.z)
            (self.birth, move, self.color) = (birth, -100, color)
        }
        var to: SIMD3<Float> { SIMD3<Float>(tx, ty, tz) }
        /// `reach`: a point that would start further off than this is not shown moving, only at its new place.
        mutating func go(to p: SIMD3<Float>, factor: Float, reach: Float, heat: Float, at time: Float) {
            let way = to - p
            let start = simd_length(way) * factor < reach ? p + way * factor : p
            (ox, oy, oz) = (tx, ty, tz)
            (fx, fy, fz) = (start.x, start.y, start.z)
            (tx, ty, tz) = (p.x, p.y, p.z)
            (heatFrom, heatTo, move) = (heatTo, heat, time)
        }
    }

    /// A line (48 bytes, `Segment` in the shader); colors with alpha, width in points.
    struct Segment {
        var ax: Float, ay: Float, az: Float
        var width: Float
        var bx: Float, by: Float, bz: Float
        var pad: Float = 0
        var colorA: UInt32, colorB: UInt32
        var pad1: UInt32 = 0, pad2: UInt32 = 0
    }

    /// Points drawn alike. `version` changes with its vertices.
    struct Layer {
        var vertices: [PointVertex] = []
        var version = 0
        var opacity: Float = 1
        var opacityGoal: Float = 1
        /// Size in points at the distance of the orbit.
        var size: Float = 2
    }
    enum LayerKind: Int, CaseIterable { case captured, features, adjusted, depth, seed }

    /// Points further from the center than this many radii of the orbit are left out.
    private static let reach: Float = 2.5
    private static let widest: Float = 3
    public static let background = SIMD3<Float>(22, 27, 70) / 255

    private static let lavender = SIMD3<Float>(176, 156, 255) / 255, purple = SIMD3<Float>(124, 92, 230) / 255
    /// ARKit's points come without a color: a gray, so that they stand apart from the lavender cameras.
    private static let uncolored = SIMD3<Float>(206, 202, 194) / 255
    private static let white = SIMD3<Float>(0.96, 0.95, 1), amber = SIMD3<Float>(1, 0.68, 0.25), mint = SIMD3<Float>(0.45, 0.95, 0.85)

    private struct CameraState {
        var motion: PreparationCorrection.Camera
        var halfSize: SIMD2<Float>
        var lit: Float = -100
        /// Its place in the order the cameras were lit.
        var turn = -1000
        var kept = true
        var gone: Float = .greatestFiniteMagnitude
        /// The matching shows pairs with it.
        var paired = false
        /// How much of it is drawn: a few dozen cameras are, and only these light up, grow or get lines.
        var drawn: Float = 0
        var read = false, matched = false
    }
    /// A step of the correction that waits until the one before has been seen; later ones join it.
    private struct Step { var cameras: [Int: [Float]] = [:], points: [PreparationPoint] = [], errors: [Float] = [] }
    /// The current step of the correction.
    public struct Correction: Sendable, Equatable {
        /// How many times larger than they are the moves are shown.
        public var factor: Int
        /// The cameras' real moves (m): nine tenths are shorter than `typical`, none is longer than `largest`.
        public var typical: Float, largest: Float
        /// The picture is not to scale.
        public var enlarged: Bool { factor > 1 }
    }
    private struct Link { var a: Int, b: Int, at: Float, shared: [SIMD3<Float>] }
    /// Two photos from far apart angles that are being compared: the points both of them see.
    private struct WidePair { var a: Int, b: Int, at: Float, matched: Bool, shared: [SIMD3<Float>] }
    private struct Depths { var start: Int, count: Int }
    public enum Stage: Int, Sendable { case waiting, reading, comparing, adjusting, depth, seed }

    private let lock = NSLock()
    private var inbox: [PreparationEvent] = []

    /// For Reduce Motion: the view stands still and no step is enlarged. Set it on the drawing thread.
    public var calm = false

    private(set) var layers: [Layer] = LayerKind.allCases.map { (_: LayerKind) -> Layer in Layer() }
    public private(set) var stage = Stage.waiting
    /// The step being shown, nil between and after the steps.
    public private(set) var correction: Correction?
    /// The matching has been waiting for its models long enough to say so.
    public var waitsForModels: Bool { modelsSince.map { (t: Float) -> Bool in now - t > 1.5 } ?? false }
    private var modelsSince: Float?
    private var cameras: [CameraState] = []
    /// The frames of the wide-angle matching's pair that is shown.
    var shownWidePair: [Int]? { widePair.map { (w: WidePair) -> [Int] in [w.a, w.b] } }
    private var widePair: WidePair?, leavingPair: (pair: WidePair, since: Float)?, waitingWide: [(a: Int, b: Int, matched: Bool)] = []
    /// ARKit's points near the subject, for what two cameras both see.
    private var nearPoints: [SIMD3<Float>] = []
    private var links: [Link] = [], waitingLinks: [(a: Int, b: Int, kind: PreparationEvent.Comparison, matched: Bool)] = []
    private var step: Step?, nextStep: Float = 0
    /// When the first step began, the only one that is enlarged.
    private var firstStep: Float?
    /// The cameras with the largest moves of the step near its focus: they are drawn larger, with their old places.
    private var heroes: [Int] = []
    private var tracks: [Int: [UInt64: SIMD3<Float>]] = [:]
    private var featureRange: [Int: Range<Int>] = [:]
    private var knownTracks: Set<UInt64> = []
    private var depthRange: [Int: Depths] = [:]
    private var rays: (frame: Int, points: [SIMD3<Float>], at: Float)?
    private var adjustedReady = false
    private var now: Float = 0
    private var cameraOpacity: Float = 1
    /// When the surface was last measured from a camera, for the mesh.
    private var measuredAt: Float = -100
    private var linkCredit: Float = 0
    private var turns = 0
    // The orbit
    private var center = SIMD3<Float>(0, 0, 0), centerGoal = SIMD3<Float>(0, 0, 0), centerSpeed = SIMD3<Float>(0, 0, 0)
    private var radius: Float = 1, radiusGoal: Float = 1, radiusSpeed: Float = 0
    private var azimuth: Float = 0, sweep: Float = .pi, phase: Float = 0
    /// How far around the subject everything is shown (× its radius, `MeshScene.near` and `far`).
    public private(set) var range: Float = 1
    private var zoom: Float = 1, zoomSpeed: Float = 0
    private var focus: SIMD3<Float>?
    private var frustumDepth: Float = 0.05, frustumStep = 1

    public init() {}

    /// For the time before the preparation: the capture's cameras and ARKit's points.
    public convenience init(capture: CapturedScene) {
        self.init()
        receive(.started(cameras: PreparationReporter.cameras(of: capture),
                         points: PreparationReporter.subset(capture.sparsePoints, PreparationReporter.sparseBudget)))
    }

    /// Takes an event of the preparation (`CaptureTraining.prepareGeometry(progress:)`), on any thread; never waits for
    /// the drawing.
    public func receive(_ event: PreparationEvent) { lock.withLock { inbox.append(event) } }

    /// Brings the picture to `time` (seconds, growing). Call it from one thread, the one that draws.
    public func advance(to time: Double) {
        let next = Float(time), dt = max(0, min(0.2, next - now))
        now = next
        let events: [PreparationEvent] = lock.withLock {
            let e = inbox
            inbox.removeAll(keepingCapacity: true)
            return e
        }
        for e in events { apply(e) }
        takeStep()
        releaseLinks(dt)
        releaseWidePair()
        settleCameras(dt)
        settle(dt)
    }

    /// `advance(to:)`, `seconds` after the last time.
    public func advance(by seconds: Double) { advance(to: Double(now) + seconds) }

    // MARK: Events

    private func apply(_ event: PreparationEvent) {
        switch event {
        case .started(let cameras, let points): start(cameras, points)
        case .reading(let frame):
            guard cameras.indices.contains(frame) else { return }
            if stage == .waiting { stage = .reading }
            light(frame)
        case .kept(let frames):
            let kept = Set(frames)
            for i in cameras.indices where !kept.contains(i) && cameras[i].kept { (cameras[i].kept, cameras[i].gone) = (false, now) }
        case .features(let frame, let points, let ids): addFeatures(frame, points, ids)
        case .preparingModels(let on): modelsSince = on ? now : nil
        case .wideAngle(let frames): for i in frames where cameras.indices.contains(i) { cameras[i].paired = true }
        case .compared(let a, let b, let kind, let matched):
            if stage.rawValue < Stage.comparing.rawValue { stage = .comparing }
            if kind == .wideLoop { waitingWide.append((a, b, matched)) } else { waitingLinks.append((a, b, kind, matched)) }
            if kind == .loop, matched, cameras.indices.contains(a), cameras.indices.contains(b), cameras.count(where: \.paired) < 80 {
                (cameras[a].paired, cameras[b].paired) = (true, true)
            }
        case .adjusted(let moved, let points, let errors): adjust(moved, points, errors)
        case .posesFinished(let moved):
            correct(Step(cameras: moved))
            for i in cameras.indices where moved[i] == nil && cameras[i].kept { (cameras[i].kept, cameras[i].gone) = (false, now) }
            waitingLinks = []
        case .depth(let frame, let points):
            if stage != .depth {
                stage = .depth
                endSteps()
                set(.captured, 0); set(.features, 0); set(.adjusted, 0.5); set(.depth, 1)
                change(.depth) { $0.vertices = [] }
                depthRange = [:]
            }
            if depthRange[frame] == nil { depthRange[frame] = Depths(start: layer(.depth).vertices.count, count: points.count) }
            let t = now
            change(.depth) { l in
                for p in points {
                    var v = PointVertex(p.position, color: p.color, birth: t)
                    v.flash = t - 0.3
                    l.vertices.append(v)
                }
            }
            light(frame, rays: points.map(\.position))
        case .depthChecked(let frame, let kept):
            guard let r = depthRange[frame], r.count == kept.count else { return }
            let t = now
            change(.depth) { l in for (i, k) in kept.enumerated() where !k { l.vertices[r.start + i].death = t } }
            light(frame)
        case .seed(let points): plant(points)
        }
    }

    private func start(_ list: [PreparationCamera], _ points: [SIMD3<Float>]) {
        let again = !cameras.isEmpty   // shown before the start: keep the orbit where it is
        stage = .waiting
        cameras = list.map { (c: PreparationCamera) -> CameraState in
            CameraState(motion: PreparationCorrection.Camera(PreparationReporter.pose(c.viewmat)), halfSize: c.halfSize) }
        (links, waitingLinks, rays, tracks) = ([], [], nil, [:])
        (step, firstStep, correction, heroes, focus) = (nil, nil, nil, [], nil)
        (modelsSince, widePair, leavingPair, waitingWide) = (nil, nil, nil, [])
        (featureRange, knownTracks, depthRange, adjustedReady) = ([:], [], [:], false)
        for k in LayerKind.allCases { change(k) { $0.vertices = [] } }
        frame(list)
        settleCameras(1)
        let reach = radius * Self.reach, c = centerGoal, born = again ? now - 10 : now
        let packed = Self.packed(Self.uncolored)
        change(.captured) { l in
            l.vertices = points.filter { (p: SIMD3<Float>) -> Bool in simd_distance(p, c) < reach }
                .map { (p: SIMD3<Float>) -> PointVertex in PointVertex(p, color: packed, birth: born) }
        }
        nearPoints = points.filter { (p: SIMD3<Float>) -> Bool in simd_distance(p, c) < radiusGoal }
        set(.captured, 0.8); set(.features, 0.9); set(.adjusted, 1); set(.depth, 1); set(.seed, 1)
        layers[LayerKind.captured.rawValue].opacity = again ? 0.8 : 0
        layers[LayerKind.captured.rawValue].size = 2
        layers[LayerKind.features.rawValue].size = 3.8
        layers[LayerKind.adjusted.rawValue].size = 3.4
        layers[LayerKind.depth.rawValue].size = 3
        layers[LayerKind.seed.rawValue].size = 3.2
        if !again { (center, radius) = (centerGoal, radiusGoal) }
    }

    /// The orbit around what the cameras look at: their centers and the places at the depth of their points.
    private func frame(_ list: [PreparationCamera]) {
        guard !list.isEmpty else { return }
        var seen: [SIMD3<Float>] = [], centers: [SIMD3<Float>] = [], looks: [SIMD3<Float>] = [], look = SIMD3<Float>(0, 0, 0)
        for c in list {
            let (rotation, center) = PreparationReporter.pose(c.viewmat)
            centers.append(center)
            seen.append(center + rotation.columns.2 * min(c.sceneDepth ?? 1.5, 8))
            looks.append(rotation.columns.2)
            look += rotation.columns.2
        }
        let all = centers + seen
        func middle(_ axis: Int) -> Float {
            let v = all.map { (p: SIMD3<Float>) -> Float in p[axis] }.sorted()
            return (v[v.count / 20] + v[v.count - 1 - v.count / 20]) / 2
        }
        centerGoal = SIMD3<Float>(middle(0), middle(1), middle(2))
        let c = centerGoal
        let distances = all.map { (p: SIMD3<Float>) -> Float in simd_distance(p, c) }.sorted()
        radiusGoal = max(0.15, distances[distances.count * 9 / 10] * 1.02)
        frustumDepth = radiusGoal * 0.07
        frustumStep = max(1, list.count / 30)
        // From behind the cameras; all the way round if they looked from all sides, else swinging before the subject.
        look /= Float(list.count)
        let side = SIMD2<Float>(look.x, look.z)
        azimuth = simd_length(side) > 0.05 ? atan2(-side.x, -side.y) : 0
        // No further to the sides than the photos were taken from: what is there was not seen, and may hide the subject.
        let turns = looks.map { (l: SIMD3<Float>) -> Float in
            let turn = atan2(-l.x, -l.z) - azimuth
            return abs(atan2(sin(turn), cos(turn)))
        }.sorted()
        sweep = simd_length(side) > 0.45 ? min(0.9, max(0.3, turns[turns.count * 9 / 10])) : .infinity
        phase = 0
        // What is around a thing seen from all sides would hide it. From one side, the whole of what the photos show is the
        // subject: a wall goes on beyond the places that the cameras look at.
        range = 1
        if sweep.isFinite {
            var corners: [Float] = []
            for c in list {
                let (rotation, eye) = PreparationReporter.pose(c.viewmat), depth = min(c.sceneDepth ?? 1.5, 8)
                for s in [SIMD2<Float>(-1, -1), SIMD2<Float>(1, -1), SIMD2<Float>(-1, 1), SIMD2<Float>(1, 1)] {
                    corners.append(simd_distance(eye + rotation * (SIMD3<Float>(s * c.halfSize, 1) * depth), centerGoal))
                }
            }
            corners.sort()
            range = min(Self.widest, max(1, corners[corners.count * 9 / 10] / (MeshScene.near * radiusGoal)))
        }
    }

    private func addFeatures(_ frame: Int, _ points: [PreparationPoint], _ ids: [UInt64]) {
        guard cameras.indices.contains(frame) else { return }
        if stage.rawValue < Stage.comparing.rawValue { stage = .comparing }
        set(.captured, 0.3)
        var known: [UInt64: SIMD3<Float>] = [:]
        let t = now, first = layer(.features).vertices.count
        var added: [PointVertex] = []
        for (p, id) in zip(points, ids) {
            known[id] = p.position
            guard knownTracks.count < PreparationReporter.sparseBudget, simd_distance(p.position, centerGoal) < radiusGoal * Self.reach,
                  knownTracks.insert(id).inserted else { continue }
            added.append(PointVertex(p.position, color: p.color, birth: t))
        }
        change(.features) { $0.vertices += added }
        featureRange[frame] = first..<(first + added.count)
        tracks[frame] = known
        light(frame, rays: points.map(\.position))
    }

    private func light(_ frame: Int) {
        guard cameras.indices.contains(frame) else { return }
        turns += 1
        (cameras[frame].lit, cameras[frame].turn, cameras[frame].read) = (now, turns, true)
    }

    private func light(_ frame: Int, rays points: [SIMD3<Float>]) {
        guard cameras.indices.contains(frame) else { return }
        light(frame)
        guard cameras[frame].drawn > 0.5 else { return }
        let c = centerGoal, near = radiusGoal * 1.3   // not into the background
        rays = (frame, PreparationReporter.subset(points.filter { (p: SIMD3<Float>) -> Bool in simd_distance(p, c) < near }, 8), now)
    }

    /// Shows the compared pairs one after another: the quick comparison hands over a burst of hundreds. The pairs of a
    /// burst are gone through within a few seconds, of which two or three a frame get their lines; the wide loops all do.
    private func releaseLinks(_ dt: Float) {
        guard !waitingLinks.isEmpty else { linkCredit = 0; return }
        linkCredit += max(14, Float(waitingLinks.count) / 3) * dt
        let n = min(waitingLinks.count, Int(linkCredit))
        guard n > 0 else { return }
        linkCredit -= Float(n)
        let t = now, every = max(1, n / 2)
        for (k, p) in waitingLinks.prefix(n).enumerated() where cameras.indices.contains(p.a) && cameras.indices.contains(p.b) {
            if p.matched { (cameras[p.a].matched, cameras[p.b].matched) = (true, true) }
            guard p.matched, k % every == 0 else { continue }
            light(p.a)
            light(p.b)
            let ranges = [featureRange[p.a], featureRange[p.b]].compactMap { $0 }
            change(.features) { l in for r in ranges { for i in r { l.vertices[i].flash = t } } }
            // A line between neighbours would draw the path.
            guard p.kind != .neighbours, min(cameras[p.a].drawn, cameras[p.b].drawn) > 0.5 else { continue }
            var shared: [SIMD3<Float>] = []
            if let a = tracks[p.a], let b = tracks[p.b] {
                shared = a.filter { (e: (key: UInt64, value: SIMD3<Float>)) -> Bool in b[e.key] != nil }.sorted { $0.key < $1.key }.map(\.value)
                shared = PreparationReporter.subset(shared, 5)
            }
            links.append(Link(a: p.a, b: p.b, at: t, shared: shared))
        }
        waitingLinks.removeFirst(n)
        links.removeAll { (l: Link) -> Bool in t - l.at > Self.linkSeconds }
    }

    /// Shows the pairs of the wide-angle matching one at a time, long enough to be seen; some are passed over when they
    /// come faster. The last one stays while the next is compared.
    private func releaseWidePair() {
        guard stage == .comparing else { waitingWide = []; return endWidePair() }
        let t = now
        if let w = widePair {
            if t - w.at < Self.widePairSeconds { return }
            if waitingWide.isEmpty {
                if t - w.at > 3 { endWidePair() }
                return
            }
        }
        // A pair that matched, if one waits; the newest, so that the picture keeps up.
        guard let p = waitingWide.last(where: \.matched) ?? waitingWide.last else { return }
        waitingWide = []
        guard cameras.indices.contains(p.a), cameras.indices.contains(p.b), p.a != p.b else { return }
        if p.matched { (cameras[p.a].matched, cameras[p.b].matched) = (true, true) }
        (cameras[p.a].paired, cameras[p.b].paired) = (true, true)
        endWidePair()
        let a = cameras[p.a], b = cameras[p.b]
        func sees(_ c: CameraState, _ q: SIMD3<Float>) -> Bool {
            let v = c.motion.pose.rotation.transpose * (q - c.motion.pose.center)
            return v.z > 0.05 && abs(v.x) < c.halfSize.x * v.z && abs(v.y) < c.halfSize.y * v.z
        }
        let both = nearPoints.filter { (q: SIMD3<Float>) -> Bool in sees(a, q) && sees(b, q) }
        widePair = WidePair(a: p.a, b: p.b, at: t, matched: p.matched, shared: PreparationReporter.subset(both, 9))
    }

    private func endWidePair() {
        if let w = widePair { (widePair, leavingPair) = (nil, (w, now)) }
        if let l = leavingPair, now - l.since > Self.growSeconds { leavingPair = nil }
    }

    /// Which cameras are drawn: some of all, spread evenly, and while the photos are compared those with pairs to show.
    private func settleCameras(_ dt: Float) {
        var kept = 0
        for i in cameras.indices {
            if cameras[i].kept { kept += 1 }
            let on = (cameras[i].kept ? kept : i) % frustumStep == 0 || (cameras[i].paired && stage == .comparing) || heroes.contains(i)
            let way = dt / 0.5
            cameras[i].drawn = on ? min(1, cameras[i].drawn + way) : max(0, cameras[i].drawn - way)
        }
    }

    private func adjust(_ moved: [Int: [Float]], _ points: [PreparationPoint], _ errors: [Float]) {
        if stage != .adjusting { nextStep = now + 0.9 }   // the matching's last pictures first
        stage = .adjusting
        waitingLinks = []
        guard !points.isEmpty, !adjustedReady || layer(.adjusted).vertices.count != points.count else {
            return correct(Step(cameras: moved, points: points, errors: errors))
        }
        // The points as they are before they are adjusted
        let t = now, c = centerGoal, reach = radiusGoal * Self.reach
        change(.adjusted) { l in
            l.vertices = zip(points, errors).map { (p: PreparationPoint, e: Float) -> PointVertex in
                var v = PointVertex(p.position, color: p.color, birth: t)
                (v.heatFrom, v.heatTo) = (Self.heat(e), Self.heat(e))
                if e < 0 || simd_distance(p.position, c) > reach { v.death = t - 10 }
                return v
            }
        }
        adjustedReady = true
        set(.features, 0); set(.captured, 0.12)
        correct(Step(cameras: moved))
    }
    private static func heat(_ error: Float) -> Float { min(1, max(0, error) / 3) }

    private func correct(_ next: Step) {
        var s = step ?? Step()
        s.cameras.merge(next.cameras) { $1 }
        if !next.points.isEmpty { (s.points, s.errors) = (next.points, next.errors) }
        step = s
    }

    /// Shows the waiting step when the one before has been seen. The steps' moves are between the states shown, so they
    /// are real however many of the solver's rounds they join.
    private func takeStep() {
        if now >= nextStep { correction = nil }
        if let first = firstStep, now > first + PreparationCorrection.seconds + PreparationCorrection.trace { focus = nil }
        guard let s = step, now >= nextStep else { return }
        (step, heroes, nextStep) = (nil, [], now + PreparationCorrection.seconds)
        let eye = viewDirection, moves = moveCameras(s), sorted = moves.values.sorted()
        guard let largest = sorted.last, largest > 0 else { return movePoints(s, factor: 1) }
        let typical = sorted[min(sorted.count - 1, sorted.count * 9 / 10)]
        var factor = 1
        if firstStep == nil {
            firstStep = now
            factor = PreparationCorrection.factor(moves: sorted, turns: cameras.filter(\.kept).map { simd_length($0.motion.turn) }, size: frustumDepth * 0.45)
            // Too small to be seen even so: not worth a show
            if calm || typical * Float(factor) < frustumDepth * 0.2 { factor = 1 } else { aim(moves, from: eye, factor: Float(factor)) }
            for i in cameras.indices { cameras[i].motion.factor = Float(factor) }
        }
        movePoints(s, factor: Float(factor))
        if !heroes.isEmpty { nextStep += PreparationCorrection.trace }
        if largest >= 0.0005 { correction = Correction(factor: factor, typical: typical, largest: largest) }
    }

    /// Brings the cameras of a step on their way, at true size; how far each one goes.
    private func moveCameras(_ s: Step) -> [Int: Float] {
        var moves: [Int: Float] = [:]
        for (i, v) in s.cameras where cameras.indices.contains(i) {
            cameras[i].motion.go(to: PreparationReporter.pose(v))
            (cameras[i].motion.start, cameras[i].motion.factor) = (now, 1)
            if cameras[i].kept { moves[i] = simd_length(cameras[i].motion.back) }
        }
        return moves
    }

    /// The depth maps belong to the final poses: what waits is taken at true size, and nothing stays enlarged.
    private func endSteps() {
        if correction?.enlarged == true {
            for i in cameras.indices { cameras[i].motion.start = -100 }
            change(.adjusted) { l in for i in l.vertices.indices { l.vertices[i].move = -100 } }
        }
        if let s = step {
            _ = moveCameras(s)
            movePoints(s, factor: 1)
        }
        (step, correction, heroes, focus) = (nil, nil, [], nil)
    }

    private func movePoints(_ s: Step, factor: Float) {
        guard !s.points.isEmpty else { return }
        let t = now, c = centerGoal, reach = radiusGoal * Self.reach, longest = radiusGoal * (factor > 1 ? 0.2 : 0.05)
        change(.adjusted) { l in
            for (i, p) in s.points.enumerated() where i < l.vertices.count {
                let gone = s.errors[i] < 0 || simd_distance(p.position, c) > reach, was = l.vertices[i].death < t
                l.vertices[i].go(to: p.position, factor: factor, reach: longest, heat: gone ? l.vertices[i].heatTo : Self.heat(s.errors[i]), at: t)
                if gone { l.vertices[i].death = min(l.vertices[i].death, t) }
                else if was { (l.vertices[i].death, l.vertices[i].birth) = (.greatestFiniteMagnitude, t + PreparationCorrection.swap / 2) }
            }
        }
    }

    /// Turns the view to where the cameras moved most, on the side the view is on, and picks the cameras to look at.
    private func aim(_ moves: [Int: Float], from eye: SIMD3<Float>, factor: Float) {
        let near = radiusGoal * 0.4, places = moves.sorted { $0.key < $1.key }.map { (i: Int, m: Float) -> (Int, Float, SIMD3<Float>) in (i, m, cameras[i].motion.pose.center) }
        func score(at p: SIMD3<Float>) -> Float {
            let sum = places.reduce(Float(0)) { $0 + $1.1 * exp(-simd_distance_squared($1.2, p) / (near * near)) }
            return sum * (1 + 0.7 * simd_dot(eye, simd_normalize(p - centerGoal + SIMD3<Float>(0, 1e-4, 0))))
        }
        var best: SIMD3<Float>?, high: Float = -1
        for p in PreparationReporter.subset(places, 80) {
            let s = score(at: p.2)
            if s > high { (best, high) = (p.2, s) }
        }
        guard let at = best else { return }
        focus = at
        let ranked = places.map { (i: Int, m: Float, p: SIMD3<Float>) -> (Int, Float, SIMD3<Float>) in
            (i, m * exp(-simd_distance_squared(p, at) / (near * near)), p) }.sorted { ($0.1, $1.0) > ($1.1, $0.0) }
        // Apart from each other as the eye sees them
        func seen(_ p: SIMD3<Float>) -> SIMD3<Float> { p - eye * simd_dot(p, eye) }
        for (i, _, p) in ranked where heroes.count < 4 && cameras[i].drawn > 0.5 && (moves[i] ?? 0) * factor > frustumDepth * 0.3 {
            if heroes.allSatisfy({ simd_distance(seen(cameras[$0].motion.pose.center), seen(p)) > frustumDepth * 2.6 }) { heroes.append(i) }
        }
    }

    private func plant(_ points: [PreparationPoint]) {
        stage = .seed
        let heights = points.map(\.y).sorted()
        guard !heights.isEmpty else { return }
        let low = heights[heights.count / 50], high = max(low + 1e-3, heights[heights.count - 1 - heights.count / 50]), t = now
        ground = low
        change(.seed) { l in
            l.vertices = points.map { (p: PreparationPoint) -> PointVertex in
                let birth = t + 1.6 * max(0, min(1, (p.y - low) / (high - low)))
                var v = PointVertex(p.position, color: p.color, birth: birth)
                v.flash = birth
                return v
            }
        }
        set(.depth, 0); set(.adjusted, 0); set(.captured, 0)
    }

    // MARK: After the preparation (ProcessingRenderer)

    /// The training's splats take the place of the points they start from.
    func fadeSeed() { set(.seed, 0) }

    /// The surface is measured from the camera with this pose. Some of the cameras come back meanwhile; one of these, once
    /// it can be seen, lights up in its turn with rays to some of its points. The others' points come without a camera.
    func flash(viewmat: [Float], points: [PreparationPoint]) {
        measuredAt = now
        let at = PreparationReporter.pose(viewmat).center, places = poses
        guard let i = places.indices.min(by: { simd_distance_squared(places[$0].center, at) < simd_distance_squared(places[$1].center, at) }),
              cameras[i].kept, cameras[i].drawn > 0.5, cameraOpacity > 0.5 else { return }
        light(i, rays: points.map(\.position))
    }

    // MARK: State at the current time

    private func layer(_ k: LayerKind) -> Layer { layers[k.rawValue] }
    private func set(_ k: LayerKind, _ opacity: Float) { layers[k.rawValue].opacityGoal = opacity }
    private func change(_ k: LayerKind, _ body: (inout Layer) -> Void) {
        body(&layers[k.rawValue])
        layers[k.rawValue].version += 1
    }

    private func settle(_ dt: Float) {
        for i in layers.indices { layers[i].opacity += (layers[i].opacityGoal - layers[i].opacity) * min(1, dt * 1.8) }
        // Critically damped, so that the view starts and stops softly
        let quick: Float = stage == .adjusting ? 1.9 : 1.3
        func follow<V: SIMD>(_ x: inout V, _ speed: inout V, _ goal: V) where V.Scalar == Float {
            speed += (quick * quick * (goal - x) - 2 * quick * speed) * dt
            x += speed * dt
        }
        let zoomGoal: Float = focus != nil ? 0.5 : stage == .seed ? 0.7 : stage == .waiting || stage == .reading ? 1 : 0.74
        follow(&center, &centerSpeed, focus.map { simd_mix(centerGoal, $0, SIMD3<Float>(repeating: 0.55)) } ?? centerGoal)
        var size = SIMD2<Float>(radius, zoom), speed = SIMD2<Float>(radiusSpeed, zoomSpeed)
        follow(&size, &speed, SIMD2<Float>(radiusGoal, zoomGoal))
        (radius, zoom, radiusSpeed, zoomSpeed) = (size.x, size.y, speed.x, speed.y)
        cameraOpacity += ((stage == .seed ? (now - measuredAt < 1 ? 1 : 0) : stage == .depth ? 0.6 : 1) - cameraOpacity) * min(1, dt * 1.5)
        if calm { (center, radius, zoom) = (centerGoal, radiusGoal, 0.85) } else { phase += dt * (focus != nil ? 0.5 : 1) }
    }

    var time: Float { now }
    /// The height of the lowest points training starts from.
    public private(set) var ground: Float = -.greatestFiniteMagnitude
    /// The center and the radius of what the cameras are around.
    public var subject: SIMD4<Float> { SIMD4<Float>(centerGoal, radiusGoal) }

    /// From the center of the orbit to the eye.
    var viewDirection: SIMD3<Float> {
        let speed: Float = 0.12, elevation: Float = 0.42
        let angle = sweep.isFinite ? azimuth + sweep * sin(phase * speed / sweep) : azimuth + phase * speed
        return SIMD3<Float>(sin(angle) * cos(elevation), sin(elevation), cos(angle) * cos(elevation))
    }

    /// `viewProjection(aspect:)` with what fills the picture's smaller side fitted between `top` and `bottom` (pixels
    /// that texts cover; at most 0.3 of the height each).
    func viewProjection(viewport: SIMD2<Float>, top: Float, bottom: Float) -> simd_float4x4 {
        let t = min(top, 0.3 * viewport.y), b = min(bottom, 0.3 * viewport.y)
        let size = min(viewport.x, viewport.y - t - b) / min(viewport.x, viewport.y)
        let place = simd_float4x4(SIMD4<Float>(size, 0, 0, 0), SIMD4<Float>(0, size, 0, 0), SIMD4<Float>(0, 0, 1, 0),
                                  SIMD4<Float>(0, (b - t) / viewport.y, 0, 1))
        return place * viewProjection(aspect: viewport.x / viewport.y)
    }

    /// World→clip for a picture `aspect` wide against its height. The world is ARKit's: +y up, right-handed.
    func viewProjection(aspect: Float) -> simd_float4x4 {
        let fov = Self.fov, distance = eyeDistance(aspect: aspect)
        let view = Self.lookAt(eye: center + viewDirection * distance, target: center)
        return Self.perspective(fov: fov, aspect: aspect, near: distance * 0.05, far: distance * 12) * view
    }
    /// The view of one of the capture's cameras, to compare the picture with its photo.
    public static func viewProjection(of camera: PreparationCamera) -> simd_float4x4 {
        let v = camera.viewmat
        // The capture's cameras look along +z with y down, clip space has y up.
        let view = simd_float4x4(rows: [SIMD4<Float>(v[0], v[1], v[2], v[3]), SIMD4<Float>(-v[4], -v[5], -v[6], -v[7]),
                                        SIMD4<Float>(-v[8], -v[9], -v[10], -v[11]), SIMD4<Float>(0, 0, 0, 1)])
        return perspective(fov: 2 * atan(camera.halfSize.y), aspect: camera.halfSize.x / camera.halfSize.y, near: 0.02, far: 100) * view
    }
    private static let fov: Float = 0.7
    /// From the center to the eye of `viewProjection(aspect:)`.
    func eyeDistance(aspect: Float) -> Float { orbitDistance / min(1, aspect) * 0.98 }
    var orbitDistance: Float { radius * zoom / tan(Self.fov / 2) }

    static func lookAt(eye: SIMD3<Float>, target: SIMD3<Float>) -> simd_float4x4 {
        let z = simd_normalize(eye - target), x = simd_normalize(simd_cross(SIMD3<Float>(0, 1, 0), z)), y = simd_cross(z, x)
        let r = simd_float3x3(x, y, z).transpose, t = -(r * eye)
        return simd_float4x4(SIMD4<Float>(r.columns.0, 0), SIMD4<Float>(r.columns.1, 0), SIMD4<Float>(r.columns.2, 0), SIMD4<Float>(t, 1))
    }

    static func perspective(fov: Float, aspect: Float, near: Float, far: Float) -> simd_float4x4 {
        let f = 1 / tan(fov / 2)
        return simd_float4x4(SIMD4<Float>(f / aspect, 0, 0, 0), SIMD4<Float>(0, f, 0, 0),
                             SIMD4<Float>(0, 0, far / (near - far), -1), SIMD4<Float>(0, 0, near * far / (near - far), 0))
    }

    /// How long the line between two frames can be seen, and a pair of the wide-angle matching at least (s).
    private static let linkSeconds: Float = 0.35, widePairSeconds: Float = 0.9
    /// How long a camera grows out of the small one, and shrinks back into it.
    private static let growSeconds: Float = 0.3
    private static func packed(_ c: SIMD3<Float>, _ alpha: Float = 1) -> UInt32 {
        func byte(_ v: Float) -> UInt32 { UInt32(max(0, min(1, v)) * 255) }
        return byte(c.x) | byte(c.y) << 8 | byte(c.z) << 16 | byte(alpha) << 24
    }

    /// The cameras as they are shown now.
    var poses: [PreparationCorrection.Pose] { cameras.map { (c: CameraState) -> PreparationCorrection.Pose in c.motion.at(now) } }

    /// The lines now. The first `behind` are hidden by points before them, the others always show.
    func segments() -> (lines: [Segment], behind: Int) {
        var lines: [Segment] = [], front: [Segment] = []
        func line(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ ca: UInt32, _ cb: UInt32, _ width: Float, inFront: Bool) {
            let s = Segment(ax: a.x, ay: a.y, az: a.z, width: width, bx: b.x, by: b.y, bz: b.z, colorA: ca, colorB: cb)
            if inFront { front.append(s) } else { lines.append(s) }
        }
        let poses = self.poses
        let age = now - (firstStep ?? -100), trace = heroes.isEmpty ? 0 : PreparationCorrection.trace(age)
        let dip = correction?.enlarged == true ? PreparationCorrection.shown(age) : 1
        func alive(_ i: Int) -> Float { cameras[i].kept ? 1 : max(0, 1 - (now - cameras[i].gone) / 1.5) }
        for i in cameras.indices {
            let c = cameras[i], life = alive(i)
            guard life > 0 else { continue }
            // Brighter where the work has been
            let done: Bool = stage == .reading ? c.read : stage == .comparing ? c.matched : stage != .waiting
            // The last few are lit, however fast they follow each other.
            let light = max(0, 1 - (now - c.lit) / 0.9) * max(0, 1 - Float(turns - c.turn) / 8) * (widePair == nil ? c.drawn : 0)
            guard c.drawn > 0 else { continue }
            let color = simd_mix(c.kept ? Self.lavender : Self.amber, Self.white, SIMD3<Float>(repeating: light))
            let alpha = max(light, (done && c.kept ? 0.6 : 0.42) * cameraOpacity * c.drawn) * life * dip
            frustum(poses[i], c.halfSize, depth: frustumDepth * (1 + 0.6 * light), Self.packed(color, alpha), 1.1 + 1.2 * light) {
                line($0, $1, $2, $2, $3, inFront: light > 0)
            }
        }
        // The quick comparison may still run beside the wide-angle matching, whose pair then stands alone.
        for l in links where widePair == nil && alive(l.a) > 0 && alive(l.b) > 0 {
            let fade = max(0, 1 - (now - l.at) / Self.linkSeconds), a = poses[l.a].center, b = poses[l.b].center
            let c = Self.packed(Self.mint, fade * cameraOpacity)
            line(a, b, c, c, 1.4 + 2 * fade, inFront: true)
            for p in l.shared where fade > 0 {
                let near = Self.packed(Self.mint, 0.25 * fade), far = Self.packed(Self.mint, 0.1 * fade)
                line(a, p, near, far, 1, inFront: true)
                line(b, p, near, far, 1, inFront: true)
            }
        }
        func showPair(_ w: WidePair, grown: Float) {
            // Two of the small cameras grow; from both of them rays to what both see, which turn to mint where the photos match.
            let age = now - w.at, found = w.matched ? min(1, max(0, age - 0.35) / 0.25) : 0
            let tint = simd_mix(Self.white, Self.mint, SIMD3<Float>(repeating: found)), gone = w.matched ? 1 : max(0.25, 1 - age / 1.5)
            for i in [w.a, w.b] {
                let color = simd_mix(Self.lavender, tint, SIMD3<Float>(repeating: grown))
                frustum(poses[i], cameras[i].halfSize, depth: frustumDepth * (1 + 1.4 * grown), Self.packed(color, 0.6 + 0.4 * grown * gone), 1.1 + 1.5 * grown) {
                    line($0, $1, $2, $2, $3, inFront: true)
                }
                for q in w.shared {
                    let c = poses[i].center
                    line(c, c + (q - c) * grown, Self.packed(tint, 0.7 * gone * grown), Self.packed(tint, (0.25 + 0.5 * found) * gone * grown), 1.4, inFront: true)
                }
            }
        }
        if let w = widePair { showPair(w, grown: min(1, (now - w.at) / Self.growSeconds)) }
        if let l = leavingPair { showPair(l.pair, grown: max(0, 1 - (now - l.since) / Self.growSeconds)) }
        if let r = rays, widePair == nil, stage == .comparing || stage == .depth || stage == .seed {
            let fade = max(0, 1 - (now - r.at) / 0.6)
            for p in r.points where fade > 0 {
                line(poses[r.frame].center, p, Self.packed(Self.lavender, 0.25 * fade), Self.packed(Self.lavender, 0.05 * fade), 1, inFront: true)
            }
        }
        if trace > 0 { showStep(poses, trace: trace, left: PreparationCorrection.left(age)) { line($0, $1, $2, $3, $4, inFront: true) } }
        return (lines + front, lines.count)
    }

    /// The cameras of the first step to look at: their (enlarged) old places in amber, themselves turning to mint as they
    /// arrive.
    private func showStep(_ poses: [PreparationCorrection.Pose], trace: Float, left: Float,
                          _ line: (SIMD3<Float>, SIMD3<Float>, UInt32, UInt32, Float) -> Void) {
        let depth = frustumDepth * 1.5
        let old = Self.packed(Self.amber, 0.55 * trace), here = Self.packed(simd_mix(Self.mint, Self.amber, SIMD3<Float>(repeating: left)), trace)
        for i in heroes {
            let first = cameras[i].motion.first
            frustum(first, cameras[i].halfSize, depth: depth, old, 1.3) { line($0, $1, $2, $2, $3) }
            frustum(poses[i], cameras[i].halfSize, depth: depth, here, 2.4) { line($0, $1, $2, $2, $3) }
        }
    }

    private func frustum(_ pose: (rotation: simd_float3x3, center: SIMD3<Float>), _ half: SIMD2<Float>, depth: Float,
                         _ color: UInt32, _ width: Float, _ line: (SIMD3<Float>, SIMD3<Float>, UInt32, Float) -> Void) {
        let signs: [SIMD2<Float>] = [SIMD2<Float>(-1, -1), SIMD2<Float>(1, -1), SIMD2<Float>(1, 1), SIMD2<Float>(-1, 1)]
        let corners = signs.map { (s: SIMD2<Float>) -> SIMD3<Float> in
            pose.center + pose.rotation * SIMD3<Float>(s.x * half.x, s.y * half.y, 1) * depth
        }
        for k in 0..<4 {
            line(pose.center, corners[k], color, width)
            line(corners[k], corners[(k + 1) % 4], color, width)
        }
    }
}
