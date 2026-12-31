// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import Testing
@testable import Trainer

@Suite struct HazeSplatsTests {
    private enum Part: CaseIterable { case wall, plainWall, unmeasuredWall, blobInFront, farBlob }

    /// Eight cameras in a row look at a wall 2 m away. Its left end is plain (few large splats), its right end has no
    /// measured depth. A soft blob stands between it and the cameras, another in the open beyond its right end.
    private struct Scene {
        var splats = HazeSplats.Splats(positions: [], logScales: [], quats: [], logitOpacities: [])
        var parts: [Part] = []

        mutating func add(_ p: SIMD3<Float>, sigma s: SIMD3<Float>, opacity: Float, _ part: Part) {
            splats.positions += [p.x, p.y, p.z]
            splats.logScales += [logf(s.x), logf(s.y), logf(s.z)]
            splats.quats += [1, 0, 0, 0]
            splats.logitOpacities.append(logf(opacity / (1 - opacity)))
            parts.append(part)
        }

        init() {
            func grid(_ x: ClosedRange<Float>, step: Float, _ part: Part) {
                for px in stride(from: x.lowerBound, through: x.upperBound, by: step) {
                    for py in stride(from: Float(-1.2), through: 1.2, by: step) {
                        add([px, py, 2], sigma: [step / 2, step / 2, 0.002], opacity: 0.95, part)
                    }
                }
            }
            grid(-0.8...0.8, step: 0.04, .wall)
            grid(-2...(-1), step: 0.3, .plainWall)
            grid(0.9...1.1, step: 0.1, .unmeasuredWall)
            for i in 0..<60 {
                let a = Float(i) * 2.4, r = 0.1 * (Float(i) / 60).squareRoot(), z = 0.05 * sinf(Float(i))
                add([r * cosf(a), r * sinf(a), 1.2 + z], sigma: [0.05, 0.04, 0.03], opacity: 0.2, .blobInFront)
                add([4 + 3 * r * cosf(a), 3 * r * sinf(a), 5 + z], sigma: [0.3, 0.25, 0.2], opacity: 0.2, .farBlob)
            }
        }

        static func views(depth: Bool = true, count: Int = 8) -> [HazeSplats.View] {
            (0..<count).map { i in
                let x = 0.08 * (Float(i) - 3.5)
                // The wall up to x = 0.85, seen at half size.
                let k: (fx: Float, fy: Float, cx: Float, cy: Float) = (120, 120, 81, 59)
                var values = [Float](repeating: 0, count: 160 * 120)
                for v in 0..<120 { for u in 0..<160 where (Float(u) + 0.5 - k.cx) / k.fx * 2 + x < 0.85 { values[v * 160 + u] = 2 } }
                let map = HazeSplats.Depth(width: 160, height: 120, values: values, intrinsics: k)
                return HazeSplats.View(viewmat: [1, 0, 0, -x, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], intrinsics: (240, 240, 162, 118),
                                       width: 320, height: 240, isTraining: true, depth: depth ? { map } : nil)
            }
        }
    }

    @Test func blobsGoAndWallsStay() throws {
        let scene = Scene()
        let found = try HazeSplats.find(scene.splats, views: Scene.views()) { print($0) }
        #expect(found.isHaze.count == scene.parts.count)
        for part in Part.allCases {
            let of = scene.parts.indices.filter { scene.parts[$0] == part }
            let gone = of.filter { found.isHaze[$0] }.count
            let isBlob = part == .blobInFront || part == .farBlob
            #expect(gone == (isBlob ? of.count : 0), "\(part): \(gone) of \(of.count) removed")
        }
    }

    @Test func nothingIsFoundWithoutTheMeansTo() {
        let scene = Scene()
        func fails(_ splats: HazeSplats.Splats, _ views: [HazeSplats.View]) {
            #expect(throws: HazeSplats.Unusable.self) { try HazeSplats.find(splats, views: views) { _ in } }
        }
        fails(scene.splats, Scene.views(depth: false))
        fails(scene.splats, Scene.views(count: 1))
        fails(HazeSplats.Splats(positions: [], logScales: [], quats: [], logitOpacities: []), Scene.views())
        var broken = scene.splats
        broken.positions[7] = .nan
        fails(broken, Scene.views())
        // More than half of the splats: not trusted.
        var mostlyHaze = Scene()
        for i in 0..<4000 {
            let a = Float(i) * 2.4, r = 0.2 * (Float(i) / 4000).squareRoot()
            mostlyHaze.add([r * cosf(a), r * sinf(a), 1.2], sigma: [0.05, 0.04, 0.03], opacity: 0.02, .blobInFront)
        }
        fails(mostlyHaze.splats, Scene.views())
    }

    /// The saved PLY is the whole one without the rows of the haze, and says so; the model for the mesh and the scores is
    /// whole. Without haze the file is the same as ever.
    @Test func exportLeavesTheHazeOut() throws {
        let n = 70
        func row(_ width: Int, _ f: (Int) -> Float) -> [Float] { (0..<(n * width)).map(f) }
        let parameters = InstantGSParameters(
            count: n, xyz: row(3) { Float($0) * 0.01 }, opacity: row(1) { Float($0) * 0.02 }, scaling: row(3) { -3 - Float($0 % 5) },
            rotation: row(4) { $0 % 4 == 0 ? 1 : 0 }, dc: row(3) { Float($0 % 7) * 0.1 }, shRest: [Int8](repeating: 0, count: 96 * 64))
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        func export(_ name: String, _ haze: (SplatTable) -> [Bool]?) throws -> (data: Data, saved: Int, url: URL) {
            let url = folder.appendingPathComponent(name)
            let out = try TrainingDriver.exportInstantGS(parameters, views: [], outputPLY: url, thumbnailPNG: nil, haze: haze) { _ in }
            #expect(out.trained.means.shape[0] == n)
            return (try Data(contentsOf: url), out.saved, url)
        }
        let whole = try export("whole.ply") { _ in nil }
        #expect(try export("none.ply") { [Bool](repeating: false, count: $0.count) }.data == whole.data)
        let isHaze = (0..<n).map { $0 % 3 == 1 }, removed = isHaze.filter { $0 }.count
        let clean = try export("clean.ply") { table in
            // In the capture's world: the file's axes turned about z.
            #expect(table.positions[3] == -0.03)
            return isHaze
        }
        #expect(clean.saved == n - removed)
        let end = Data("end_header\n".utf8)
        func parts(_ d: Data) -> (header: String, rows: Data) {
            let r = d.range(of: end)!
            return (String(decoding: d[..<r.upperBound], as: UTF8.self), d[r.upperBound...])
        }
        let (a, b) = (parts(whole.data), parts(clean.data))
        let comment = HazeSplats.plyComment(removed: removed) + "\n"
        #expect(!a.header.contains(comment) && b.header.contains(comment))
        #expect(b.header.replacingOccurrences(of: comment, with: "")
                == a.header.replacingOccurrences(of: "element vertex \(n)\n", with: "element vertex \(n - removed)\n"))
        let width = a.rows.count / n
        let expected = (0..<n).filter { !isHaze[$0] }.reduce(into: Data()) {
            $0.append(a.rows.dropFirst($1 * width).prefix(width))
        }
        #expect(Data(b.rows) == expected)
        #expect(try InstantGSPLY.read(clean.url).count == n - removed)
    }

    @Test func treeFindsTheNearest() {
        var generator = SystemRandomNumberGenerator()
        func points(_ n: Int) -> [SIMD3<Float>] {
            // Some coincide.
            (0..<n).map { _ in SIMD3((Float.random(in: 0...1, using: &generator) * 40).rounded() / 40, .random(in: 0...1), .random(in: 0...3)) }
        }
        for n in [1, 5, 13, 1500] {
            let p = points(n) + (n > 100 ? [SIMD3<Float>](repeating: [0.5, 0.5, 0.5], count: 40) : []), q = points(50)
            let (squared, index) = PointTree(p).nearest(q, k: 9)
            for i in q.indices {
                let all = p.map { (($0 - q[i]) * ($0 - q[i])).sum() }, sorted = all.sorted()
                for j in 0..<9 {
                    #expect(squared[i * 9 + j] == (j < p.count ? sorted[j] : .infinity))
                    #expect(j < p.count ? all[Int(index[i * 9 + j])] == sorted[j] : index[i * 9 + j] == -1)
                }
            }
        }
    }
}
