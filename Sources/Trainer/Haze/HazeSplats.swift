// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Which splats of a finished model are haze: soft splats in the open that no depth map confirms, or that stand in front
// of a measured surface. They hardly show in the captured pictures, but veil the views between them. The app leaves
// them out of the model it saves (`TrainingDriver.exportInstantGS`); training, the scores and the mesh made in the
// same run see the whole model.
//
// The rule. Sizes and distances are in units of the splat's distance to the nearest captured camera (dc); s0 <= s1 <= s2
// are its sigmas. Its weight is what the captured frames show of it, on the measured depth (within max(2 cm, 3 %)), in
// front of it, and altogether.
// - Measured: at least 1 % of the weight on the depth, and on it in two frames. Sharp: opacity >= 0.5, s0 <= 1 %,
//   s1 <= 10 %. Solid: measured, or sharp and seen in three training photos. Floating: over 3 % from everything solid.
// - Candidates: (a) floating, with 30 % of the weight in front of the depth; (b) floating, unmeasured, seen in at most 12
//   training photos; (c) blurred and unmeasured, not in a dense place, and either seen in at most two training photos or
//   among those that show least for their size, up to 5 % of all weight, away from measured places. Never a measured
//   one in (a), and never a sharp one.
// - Except in (a), a candidate stays when more than half of its 24 neighbours do.
// - Check against the captured pictures: a removed splat near something solid comes back when 30 % of its weight lies in
//   holes that the removal tears.

import Foundation

public enum HazeSplats {
    /// How far from the measured depth still counts as on it: metres, and a share of the depth.
    static let marginAbs: Float = 0.02, marginRel: Float = 0.03
    static let neighbours = 24
    /// The width the weights are measured at when there is no depth map to say it (1080-pixel frames: half size).
    static let defaultWidth: Float = 540
    /// A set larger than this share of the model is not trusted: nothing is removed.
    public static let largestShare = 0.5

    /// The splats, in the frames' world: xyz, log sigmas, wxyz, logit opacities.
    public struct Splats {
        public var positions: [Float]
        public var logScales: [Float]
        public var quats: [Float]
        public var logitOpacities: [Float]
        public var count: Int { logitOpacities.count }

        public init(positions: [Float], logScales: [Float], quats: [Float], logitOpacities: [Float]) {
            self.positions = positions
            self.logScales = logScales
            self.quats = quats
            self.logitOpacities = logitOpacities
        }

        /// Of a table in the frames' world.
        public init(_ table: SplatTable) {
            self.init(positions: table.positions, logScales: table.logScales, quats: table.quats,
                      logitOpacities: table.logitOpacities)
        }

        var isUsable: Bool {
            count > 0 && positions.count == 3 * count && logScales.count == 3 * count && quats.count == 4 * count
                && [positions, logScales, quats, logitOpacities].allSatisfy { $0.allSatisfy(\.isFinite) }
        }
    }

    /// A measured depth map (metres along the view axis; 0: none).
    public struct Depth {
        public var width: Int
        public var height: Int
        public var values: [Float]
        public var intrinsics: (fx: Float, fy: Float, cx: Float, cy: Float)

        public init(width: Int, height: Int, values: [Float], intrinsics: (fx: Float, fy: Float, cx: Float, cy: Float)) {
            (self.width, self.height, self.values, self.intrinsics) = (width, height, values, intrinsics)
        }

        /// The depth under every pixel centre of `view` drawn at this size.
        func fill(_ out: UnsafeMutablePointer<Float>, camera view: View, width w: Int, height h: Int) {
            if w == width, h == height {
                values.withUnsafeBufferPointer { out.update(from: $0.baseAddress!, count: w * h) }
                return
            }
            let sx = Float(w) / Float(view.width), sy = Float(h) / Float(view.height), k = view.intrinsics, m = intrinsics
            for y in 0..<h {
                let v = Int((((Float(y) + 0.5) / sy - k.cy) / k.fy * m.fy + m.cy).rounded(.down))
                for x in 0..<w {
                    let u = Int((((Float(x) + 0.5) / sx - k.cx) / k.fx * m.fx + m.cx).rounded(.down))
                    out[y * w + x] = u >= 0 && v >= 0 && u < width && v < height ? values[v * width + u] : 0
                }
            }
        }
    }

    /// A captured frame: world to camera (row-major 4 x 4, camera looking along +z), its intrinsics at `width` x `height`,
    /// whether training saw it, and its depth map, read when it is needed.
    public struct View {
        public var viewmat: [Float]
        public var intrinsics: (fx: Float, fy: Float, cx: Float, cy: Float)
        public var width: Int
        public var height: Int
        public var isTraining: Bool
        public var depth: (() throws -> Depth?)?

        public init(viewmat: [Float], intrinsics: (fx: Float, fy: Float, cx: Float, cy: Float), width: Int, height: Int,
                    isTraining: Bool, depth: (() throws -> Depth?)? = nil) {
            (self.viewmat, self.intrinsics, self.width, self.height) = (viewmat, intrinsics, width, height)
            (self.isTraining, self.depth) = (isTraining, depth)
        }

        var position: SIMD3<Float> {
            var c = SIMD3<Float>()
            for r in 0..<3 { for k in 0..<3 { c[r] -= viewmat[k * 4 + r] * viewmat[k * 4 + 3] } }
            return c
        }

        /// The rasterizer's camera at `scale` of the frame's size. It puts the principal point at the image centre: the
        /// frame's own is a shear of the view, which leaves the projected covariances as they are.
        func camera(scale: Float, centred: Bool = false) -> InstantGSCamera {
            let w = Int((Float(width) * scale).rounded()), h = Int((Float(height) * scale).rounded())
            var m = viewmat
            if !centred {
                let sx = (intrinsics.cx - Float(width) / 2) / intrinsics.fx, sy = (intrinsics.cy - Float(height) / 2) / intrinsics.fy
                for k in 0..<4 {
                    m[k] += sx * m[8 + k]
                    m[4 + k] += sy * m[8 + k]
                }
            }
            var view = [Float](repeating: 0, count: 16)
            for r in 0..<4 { for k in 0..<4 { view[k * 4 + r] = m[r * 4 + k] } }
            let rotation = (0..<9).map { (k: Int) -> Float in viewmat[(k / 3) * 4 + k % 3] }
            return InstantGSCamera(worldView: view, center: position, viewRotation: rotation,
                                   tanFovX: Float(width) / (2 * intrinsics.fx), tanFovY: Float(height) / (2 * intrinsics.fy),
                                   width: w, height: h)
        }
    }

    public struct Found {
        /// One per splat, in their order.
        public var isHaze: [Bool]
        public var count: Int
        /// Opaque, thin, narrow splats: never among the haze.
        public var isSharp: [Bool]
    }

    public enum Unusable: Error, CustomStringConvertible {
        case splats, views, noDepth, nothingMeasured, tooMany(Int, of: Int)

        public var description: String {
            switch self {
            case .splats: "no splats, or non-finite values in them"
            case .views: "fewer than two usable frames"
            case .noDepth: "no measured depth"
            case .nothingMeasured: "no splat lies on the measured depth"
            case .tooMany(let n, let all): "\(n) of \(all) splats would go"
            }
        }
    }

    /// Whether the developer switch (CLI `HAZE`, the app's `SPLATELIER_HAZE`) leaves the removal on.
    public static func isOn(setting: String?) -> Bool { ToneFinish.isOn(setting: setting) }

    /// The PLY header line of a model that `count` haze splats were left out of.
    public static func plyComment(removed count: Int) -> String { "comment splatelier: haze splats removed: \(count)" }

    /// The haze among `splats`, seen from every captured frame. Throws `Unusable` when the rule has nothing to go by.
    /// `depthIsEroded`: the maps hold the nearest depth of each pixel's 5 x 5 neighbourhood already.
    public static func find(_ splats: Splats, views: [View], depthIsEroded: Bool = false,
                            log: (String) -> Void) throws -> Found {
        guard splats.isUsable else { throw Unusable.splats }
        guard views.count > 1, views.contains(where: \.isTraining), views.allSatisfy({
            $0.width > 0 && $0.height > 0 && $0.intrinsics.fx > 0 && $0.intrinsics.fy > 0 && $0.viewmat.count == 16
                && $0.viewmat.allSatisfy(\.isFinite) && $0.intrinsics.cx.isFinite && $0.intrinsics.cy.isFinite
        }) else { throw Unusable.views }
        var scale: Float?
        for view in views where scale == nil {
            if let map = try view.depth?(), map.width > 0 { scale = Float(map.width) / Float(view.width) }
        }
        guard let scale else { throw Unusable.noDepth }

        let device = InstantGSDevice.shared
        var marks = [("", Date())]
        func mark(_ name: String) { marks.append((name, Date())) }
        let depths = DepthSample(eroded: depthIsEroded)
        let gpu = HazeWeights(splats, device: device)
        let measuredViews = views.map { view in
            var v = view
            v.depth = view.depth.map { read in { try read().map { depths.add($0); return $0 } } }
            return v
        }
        let sums = try device.retryingAborts("the haze weights", log: log) { () -> HazeWeights.Sums in
            depths.reset()
            return try gpu.sums(measuredViews, scale: scale, depthIsEroded: depthIsEroded)
        }
        mark("weights")
        let seen = try device.retryingAborts("the haze view counts", log: log) { try gpu.viewCounts(views.filter(\.isTraining)) }
        mark("view counts")
        guard let median = depths.median() else { throw Unusable.noDepth }
        var rule = try HazeRule(splats, cameras: views.map(\.position), sums: sums, seen: seen, medianDepth: median)
        rule.pick()
        mark("rule")
        // The first check looks at every second frame. What comes back only closes holes, so the next ones look at the frames
        // that had some.
        let checked = stride(from: 0, to: views.count, by: 2).map { views[$0].camera(scale: scale / 2) }
        let pixels = checked.reduce(0.0) { $0 + Double($1.width * $1.height) }
        let candidates = rule.count(of: rule.haze)
        var rounds = 0, open = Array(checked.indices), all: [Float] = []
        while rounds < 4, !open.isEmpty, rule.haze.contains(true) {
            let holes = try device.retryingAborts("the haze check", log: log) {
                try gpu.holes(open.map { checked[$0] }, removed: rule.haze)
            }
            if rounds == 0 { all = holes.all }
            rounds += 1
            if Double(holes.pixels.reduce(0, +)) < 5e-4 * pixels || !rule.putBack(inHoles: holes.weight, of: all) { break }
            open = zip(open, holes.pixels).filter { $0.1 > 0 }.map(\.0)
        }
        mark("\(rounds) checks")
        let n = rule.count(of: rule.haze)
        log("[haze] \(n) of \(splats.count) splats (\(candidates - n) put back), \(views.count) frames; "
            + zip(marks, marks.dropFirst()).map { String(format: "%@ %.0f ms", $1.0, $1.1.timeIntervalSince($0.1) * 1000) }
                .joined(separator: ", "))
        guard Double(n) <= largestShare * Double(splats.count) else { throw Unusable.tooMany(n, of: splats.count) }
        return Found(isHaze: rule.haze, count: n, isSharp: rule.sharp)
    }

    /// Every 97th measured depth of the capture, for its median.
    private final class DepthSample {
        private let eroded: Bool
        private var values: [Float] = []

        init(eroded: Bool) { self.eroded = eroded }

        func reset() { values = [] }

        func add(_ map: Depth) {
            let (w, h) = (map.width, map.height)
            for i in stride(from: 0, to: map.values.count, by: 97) where map.values[i] > 0 {
                var best = map.values[i], valid = 0, total = 0
                if !eroded {
                    for y in Swift.max(0, i / w - 2)...Swift.min(h - 1, i / w + 2) {
                        for x in Swift.max(0, i % w - 2)...Swift.min(w - 1, i % w + 2) {
                            total += 1
                            let d = map.values[y * w + x]
                            if d > 0 {
                                valid += 1
                                best = Swift.min(best, d)
                            }
                        }
                    }
                }
                if 2 * valid >= total { values.append(best) }
            }
        }

        func median() -> Float? { HazeRule.median(values.filter(\.isFinite)) }
    }
}
