// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The picture of the preparation: takes its events (PreparationEvent, from any thread) and keeps what is to be drawn at
// a given time, for PreparationRenderer. Everything shown is the capture's own data: cameras, points and the pairs of
// frames as the stages reported them. Moves are drawn at their true size; how far off a point or how large a step was
// shows as color (amber: far off, large), because most steps are millimeters.

import Foundation
import simd

public final class PreparationScene: @unchecked Sendable {
    /// A point as the shader reads it (64 bytes, `Point` there). It moves `from` → `to` within `moveSeconds` of `move`.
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
        var pad0: Float = 0, pad1: Float = 0, pad2: Float = 0

        init(_ p: SIMD3<Float>, color: UInt32, birth: Float) {
            (fx, fy, fz) = (p.x, p.y, p.z)
            (tx, ty, tz) = (p.x, p.y, p.z)
            (self.birth, move, self.color) = (birth, -100, color)
        }
        mutating func go(to p: SIMD3<Float>, heat: Float, at time: Float) {
            (fx, fy, fz) = (tx, ty, tz)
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

    static let moveSeconds: Float = 0.9
    /// Points further from the center than this many radii of the orbit are left out.
    private static let reach: Float = 2.5
    public static let background = SIMD3<Float>(22, 27, 70) / 255

    private static let lavender = SIMD3<Float>(176, 156, 255) / 255, purple = SIMD3<Float>(124, 92, 230) / 255
    private static let white = SIMD3<Float>(0.96, 0.95, 1), amber = SIMD3<Float>(1, 0.68, 0.25), mint = SIMD3<Float>(0.45, 0.95, 0.85)

    private struct CameraState {
        var from: [Float], to: [Float]
        var move: Float = -100
        var halfSize: SIMD2<Float>
        /// Size of the last step against the largest of its round.
        var step: Float = 0
        var lit: Float = -100
        /// Its place in the order the cameras were lit.
        var turn = -1000
        var kept = true
        var gone: Float = .greatestFiniteMagnitude
        var read = false, matched = false
    }
    private struct Link { var a: Int, b: Int, at: Float, kind: PreparationEvent.Comparison, matched: Bool, shared: [SIMD3<Float>] }
    private struct Trail { var a: SIMD3<Float>, b: SIMD3<Float>, at: Float, strength: Float }
    private struct Depths { var start: Int, count: Int }
    enum Stage: Int { case waiting, reading, comparing, adjusting, depth, seed }

    private let lock = NSLock()
    private var inbox: [PreparationEvent] = []

    private(set) var layers: [Layer] = LayerKind.allCases.map { (_: LayerKind) -> Layer in Layer() }
    private(set) var stage = Stage.waiting
    private var cameras: [CameraState] = []
    private var links: [Link] = [], waitingLinks: [(a: Int, b: Int, kind: PreparationEvent.Comparison, matched: Bool)] = []
    private var trails: [Trail] = []
    private var tracks: [Int: [UInt64: SIMD3<Float>]] = [:]
    private var featureRange: [Int: Range<Int>] = [:]
    private var knownTracks: Set<UInt64> = []
    private var depthRange: [Int: Depths] = [:]
    private var rays: (frame: Int, points: [SIMD3<Float>], at: Float)?
    private var adjustedReady = false
    private var now: Float = 0
    private var pathGlow: Float = 1
    private var cameraOpacity: Float = 1
    private var linkCredit: Float = 0
    private var turns = 0
    // The orbit
    private var center = SIMD3<Float>(0, 0, 0), centerGoal = SIMD3<Float>(0, 0, 0)
    private var radius: Float = 1, radiusGoal: Float = 1
    private var azimuth: Float = 0, sweep: Float = .pi, phase: Float = 0
    private var zoom: Float = 1
    private var frustumDepth: Float = 0.05, frustumStep = 1

    public init() {}

    /// For the time before the preparation: the capture's camera path and ARKit's points.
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
        releaseLinks(dt)
        settle(dt)
    }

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
        case .compared(let a, let b, let kind, let matched):
            if stage.rawValue < Stage.comparing.rawValue { stage = .comparing }
            waitingLinks.append((a, b, kind, matched))
        case .adjusted(let moved, let points, let errors): adjust(moved, points, errors)
        case .posesFinished(let moved):
            move(moved)
            for i in cameras.indices where moved[i] == nil && cameras[i].kept { (cameras[i].kept, cameras[i].gone) = (false, now) }
            waitingLinks = []
        case .depth(let frame, let points):
            if stage != .depth {
                stage = .depth
                set(.captured, 0); set(.features, 0); set(.adjusted, 0.35); set(.depth, 1)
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
        cameras = list.map { (c: PreparationCamera) -> CameraState in CameraState(from: c.viewmat, to: c.viewmat, halfSize: c.halfSize) }
        (links, waitingLinks, trails, rays, tracks) = ([], [], [], nil, [:])
        (featureRange, knownTracks, depthRange, adjustedReady) = ([:], [], [:], false)
        for k in LayerKind.allCases { change(k) { $0.vertices = [] } }
        frame(list)
        let reach = radius * Self.reach, c = centerGoal, born = again ? now - 10 : now
        let packed = Self.packed(Self.lavender)
        change(.captured) { l in
            l.vertices = points.filter { (p: SIMD3<Float>) -> Bool in simd_distance(p, c) < reach }
                .map { (p: SIMD3<Float>) -> PointVertex in PointVertex(p, color: packed, birth: born) }
        }
        set(.captured, 0.8); set(.features, 0.9); set(.adjusted, 1); set(.depth, 1); set(.seed, 1)
        layers[LayerKind.captured.rawValue].opacity = again ? 0.8 : 0
        layers[LayerKind.captured.rawValue].size = 1.7
        layers[LayerKind.features.rawValue].size = 3
        layers[LayerKind.adjusted.rawValue].size = 2.4
        layers[LayerKind.depth.rawValue].size = 2.4
        layers[LayerKind.seed.rawValue].size = 2.8
        if !again { (center, radius) = (centerGoal, radiusGoal) }
    }

    /// The orbit around what the cameras look at: their centers and the places at the depth of their points.
    private func frame(_ list: [PreparationCamera]) {
        guard !list.isEmpty else { return }
        var seen: [SIMD3<Float>] = [], centers: [SIMD3<Float>] = [], look = SIMD3<Float>(0, 0, 0)
        for c in list {
            let (rotation, center) = PreparationReporter.pose(c.viewmat)
            centers.append(center)
            seen.append(center + rotation.columns.2 * min(c.sceneDepth ?? 1.5, 8))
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
        frustumStep = max(1, list.count / 90)
        // From behind the cameras; all the way round if they looked from all sides, else swinging before the subject.
        look /= Float(list.count)
        let side = SIMD2<Float>(look.x, look.z)
        azimuth = simd_length(side) > 0.05 ? atan2(-side.x, -side.y) : 0
        sweep = simd_length(side) > 0.45 ? 0.9 : .infinity
        phase = 0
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
        rays = (frame, PreparationReporter.subset(points, 14), now)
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
            guard p.kind == .wideLoop || k % every == 0 else { continue }
            var shared: [SIMD3<Float>] = []
            if p.matched, let a = tracks[p.a], let b = tracks[p.b] {
                shared = a.filter { (e: (key: UInt64, value: SIMD3<Float>)) -> Bool in b[e.key] != nil }.sorted { $0.key < $1.key }.map(\.value)
                shared = PreparationReporter.subset(shared, p.kind == .wideLoop ? 12 : 5)
            }
            links.append(Link(a: p.a, b: p.b, at: t, kind: p.kind, matched: p.matched, shared: shared))
            light(p.a)
            light(p.b)
            if p.matched {
                let ranges = [featureRange[p.a], featureRange[p.b]].compactMap { $0 }
                change(.features) { l in for r in ranges { for i in r { l.vertices[i].flash = t } } }
            }
        }
        waitingLinks.removeFirst(n)
        links.removeAll { (l: Link) -> Bool in t - l.at > (l.kind == .wideLoop && l.matched ? 1e6 : Self.linkSeconds(l.kind)) }
    }

    private func adjust(_ moved: [Int: [Float]], _ points: [PreparationPoint], _ errors: [Float]) {
        stage = .adjusting
        waitingLinks = []
        move(moved)
        guard !points.isEmpty else { return }
        let t = now, fresh = !adjustedReady || layer(.adjusted).vertices.count != points.count
        let c = centerGoal, reach = radiusGoal * Self.reach
        change(.adjusted) { l in
            if fresh { l.vertices = points.map { (p: PreparationPoint) -> PointVertex in PointVertex(p.position, color: p.color, birth: t) } }
            for (i, p) in points.enumerated() {
                let heat = min(1, max(0, errors[i]) / 3)
                if fresh { l.vertices[i].heatTo = heat }
                l.vertices[i].go(to: p.position, heat: heat, at: t)
                if errors[i] < 0 || simd_distance(p.position, c) > reach { l.vertices[i].death = min(l.vertices[i].death, t) }
                else { l.vertices[i].death = .greatestFiniteMagnitude }
            }
        }
        adjustedReady = true
        set(.features, 0); set(.captured, 0.12)
    }

    private func move(_ moved: [Int: [Float]]) {
        var steps: [Int: Float] = [:]
        for (i, v) in moved where cameras.indices.contains(i) {
            let a = PreparationReporter.pose(cameras[i].to), b = PreparationReporter.pose(v)
            // How far a thing at the scene's distance seems to move: the step and the turn.
            let turn = simd_distance(a.rotation.columns.2, b.rotation.columns.2) * radius
            steps[i] = simd_distance(a.center, b.center) + turn
            if simd_distance(a.center, b.center) > 1e-5 { trails.append(Trail(a: a.center, b: b.center, at: now, strength: 1)) }
            cameras[i].from = pose(i)
            cameras[i].to = v
            cameras[i].move = now
        }
        // Against the largest step, but steps under a thousandth of the scene stay faint.
        let largest = max(steps.values.max() ?? 0, radius * 0.004)
        for (i, s) in steps { cameras[i].step = s / largest }
        let t = now
        trails.removeAll { (e: Trail) -> Bool in t - e.at > 4 }
    }

    private func plant(_ points: [PreparationPoint]) {
        stage = .seed
        let heights = points.map(\.y).sorted()
        guard !heights.isEmpty else { return }
        let low = heights[heights.count / 50], high = max(low + 1e-3, heights[heights.count - 1 - heights.count / 50]), t = now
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

    // MARK: State at the current time

    private func layer(_ k: LayerKind) -> Layer { layers[k.rawValue] }
    private func set(_ k: LayerKind, _ opacity: Float) { layers[k.rawValue].opacityGoal = opacity }
    private func change(_ k: LayerKind, _ body: (inout Layer) -> Void) {
        body(&layers[k.rawValue])
        layers[k.rawValue].version += 1
    }

    private func settle(_ dt: Float) {
        for i in layers.indices { layers[i].opacity += (layers[i].opacityGoal - layers[i].opacity) * min(1, dt * 1.8) }
        let slow = min(1, dt * 0.8)
        center += (centerGoal - center) * slow
        radius += (radiusGoal - radius) * slow
        zoom += ((stage == .adjusting ? 0.78 : stage == .seed ? 0.74 : 1) - zoom) * slow
        pathGlow += ((stage == .waiting ? 1 : 0.35) - pathGlow) * min(1, dt * 3)
        cameraOpacity += ((stage == .seed ? 0 : stage == .depth ? 0.55 : 1) - cameraOpacity) * min(1, dt * 1.5)
        phase += dt
    }

    var time: Float { now }

    /// World→clip for a picture `aspect` wide against its height. The world is ARKit's: +y up, right-handed.
    func viewProjection(aspect: Float) -> simd_float4x4 {
        let speed: Float = 0.12
        let angle = sweep.isFinite ? azimuth + sweep * sin(phase * speed / sweep) : azimuth + phase * speed
        let elevation: Float = 0.42
        let fov: Float = 0.7
        let distance = radius * zoom / (tan(fov / 2) * min(1, aspect)) * 0.98
        let back = SIMD3<Float>(sin(angle) * cos(elevation), sin(elevation), cos(angle) * cos(elevation))
        let view = Self.lookAt(eye: center + back * distance, target: center)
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
    var orbitDistance: Float { radius * zoom / tan(0.35) }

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

    private static func linkSeconds(_ kind: PreparationEvent.Comparison) -> Float { kind == .wideLoop ? 1.4 : 0.35 }
    private static func ease(_ x: Float) -> Float { let t = max(0, min(1, x)); return t * t * (3 - 2 * t) }
    private static func packed(_ c: SIMD3<Float>, _ alpha: Float = 1) -> UInt32 {
        func byte(_ v: Float) -> UInt32 { UInt32(max(0, min(1, v)) * 255) }
        return byte(c.x) | byte(c.y) << 8 | byte(c.z) << 16 | byte(alpha) << 24
    }

    /// A camera's pose now, between its last two.
    private func pose(_ i: Int) -> [Float] {
        let c = cameras[i], s = Self.ease((now - c.move) / Self.moveSeconds)
        if s >= 1 { return c.to }
        return zip(c.from, c.to).map { (a: Float, b: Float) -> Float in a + (b - a) * s }
    }

    /// The lines now. The first `behind` are hidden by points before them, the others always show.
    func segments() -> (lines: [Segment], behind: Int) {
        var lines: [Segment] = [], front: [Segment] = []
        func line(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ ca: UInt32, _ cb: UInt32, _ width: Float, inFront: Bool) {
            let s = Segment(ax: a.x, ay: a.y, az: a.z, width: width, bx: b.x, by: b.y, bz: b.z, colorA: ca, colorB: cb)
            if inFront { front.append(s) } else { lines.append(s) }
        }
        let poses = cameras.indices.map { (i: Int) -> (rotation: simd_float3x3, center: SIMD3<Float>) in PreparationReporter.pose(pose(i)) }
        func alive(_ i: Int) -> Float { cameras[i].kept ? 1 : max(0, 1 - (now - cameras[i].gone) / 1.5) }
        var last = -1, shown = 0
        for i in cameras.indices {
            let c = cameras[i], life = alive(i)
            guard life > 0 else { continue }
            // The path, brighter where the work has been
            let done: Bool = stage == .reading ? c.read : stage == .comparing ? c.matched : stage != .waiting
            let glow: Float = (done ? 0.8 : pathGlow * 0.8) * cameraOpacity
            if last >= 0, c.kept {
                let color = Self.packed(done ? Self.lavender : Self.purple, glow)
                line(poses[last].center, poses[i].center, color, color, done ? 1.8 : 1.3, inFront: false)
            }
            if c.kept { last = i; shown += 1 }
            // The last few are lit, however fast they follow each other.
            let light = max(0, 1 - (now - c.lit) / 0.9) * max(0, 1 - Float(turns - c.turn) / 8)
            let settling = stage == .adjusting || stage == .depth ? c.step * max(0, 1 - (now - c.move - 0.4) / 2.4) : 0
            guard (c.kept && shown % frustumStep == 0) || light > 0 || !c.kept else { continue }
            var color: SIMD3<Float> = c.kept ? simd_mix(Self.lavender, Self.amber, SIMD3<Float>(repeating: min(1, settling))) : Self.amber
            color = simd_mix(color, Self.white, SIMD3<Float>(repeating: light))
            let alpha = max(light, (done ? 0.6 : 0.35) * cameraOpacity + 0.4 * settling) * life
            frustum(poses[i], c.halfSize, depth: frustumDepth * (1 + 0.6 * light), Self.packed(color, alpha), 1.2 + 1.2 * light) {
                line($0, $1, $2, $2, $3, inFront: light > 0)
            }
        }
        for l in links where alive(l.a) > 0 && alive(l.b) > 0 {
            let age = now - l.at, fade = max(0, 1 - age / Self.linkSeconds(l.kind)), a = poses[l.a].center, b = poses[l.b].center
            if l.matched {
                let color = l.kind == .neighbours ? Self.white : Self.mint
                let stays: Float = l.kind == .wideLoop && stage.rawValue <= Stage.adjusting.rawValue ? 0.3 : 0
                let alpha = max(fade, stays) * cameraOpacity
                line(a, b, Self.packed(color, alpha), Self.packed(color, alpha), 1.4 + (l.kind == .neighbours ? 1.2 : 2.2) * fade, inFront: true)
                for p in l.shared where fade > 0 {
                    line(a, p, Self.packed(color, (l.kind == .wideLoop ? 0.6 : 0.3) * fade), Self.packed(color, 0.1 * fade), 1, inFront: true)
                    line(b, p, Self.packed(color, (l.kind == .wideLoop ? 0.6 : 0.3) * fade), Self.packed(color, 0.1 * fade), 1, inFront: true)
                }
            } else {
                let c = Self.packed(Self.purple, 0.7 * fade)
                line(a, b, c, c, 1.2, inFront: true)
            }
        }
        if let r = rays, stage == .comparing || stage == .depth {
            let fade = max(0, 1 - (now - r.at) / 0.6)
            for p in r.points where fade > 0 {
                line(poses[r.frame].center, p, Self.packed(Self.lavender, 0.5 * fade), Self.packed(Self.lavender, 0.05 * fade), 1, inFront: true)
            }
        }
        for t in trails {
            let c = Self.packed(Self.amber, 0.9 * max(0, 1 - (now - t.at) / 4))
            line(t.a, t.b, c, c, 2, inFront: true)
        }
        return (lines + front, lines.count)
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
