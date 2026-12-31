// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Splatelier contributors
//
// The tiles' splat lists (igs_tile_lists.metal) against the radix sort of all pairs and its tie ranking: the same ranges
// and the same ids in the same order, bit for bit.

import Foundation
import Metal
import Testing
@testable import Trainer

/// A coloured cloud before eight cameras in a row, with images of a horizontal and a vertical colour ramp.
private func previewScene(points n: Int) -> InstantGSScene {
    var state: UInt64 = 7
    func random() -> Float {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return Float(state >> 40) / Float(1 << 24)
    }
    var points = [Float](), colors = [Float]()
    for _ in 0..<n {
        points += [2 * random() - 1, 1.2 * random() - 0.6, 2 + random()]
        colors += [random(), random(), random()]
    }
    let (w, h) = (960, 720)
    let views = (0..<8).map { i -> InstantGSScene.View in
        let x = 0.1 * Double(i) - 0.35
        var view = InstantGSScene.colmapView(
            imageName: String(format: "%04d.png", i), imagePath: URL(fileURLWithPath: "\(i).png"), qvec: [1, 0, 0, 0],
            tvec: [-x, 0, 0], cameraModel: 1, width: w, height: h, params: [900, 900, Double(w) / 2, Double(h) / 2])
        view.memoryImage = InstantGSMemoryImage(width: w, height: h) {
            var image = [UInt8](repeating: 0, count: 3 * w * h)
            for y in 0..<h {
                for x in 0..<w {
                    image[y * w + x] = UInt8(255 * x / w)
                    image[w * h + y * w + x] = UInt8(255 * y / h)
                    image[2 * w * h + y * w + x] = 128
                }
            }
            return image
        }
        return view
    }
    return InstantGSScene(views: views, points: points, colors: colors)
}

@Suite(.serialized)
struct InstantGSTileListTests {
    /// Splats of every size over four views: some lists longer than a sorted chunk and than two of them, splats walked by
    /// a threadgroup of their own, a plane of equal depths, and splats that no camera sees.
    static func scene(_ n: Int = 40_000) -> InstantGSParameters {
        var state: UInt64 = 11
        func random(_ low: Float, _ high: Float) -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return low + (high - low) * Float(state >> 40) / Float(1 << 24)
        }
        var p = InstantGSParameters(count: n, xyz: [], opacity: [], scaling: [], rotation: [], dc: [],
                                    shRest: [Int8](repeating: 0, count: InstantGSParameters.wholeExponentBlocks(n) * 47))
        for i in 0..<n {
            var scale: Float
            switch i % 40 {
            case 0..<20:
                p.xyz += [random(-2, 2), random(-1.5, 1.5), random(1, 6)]
                scale = random(-7, -3)
            case 20..<30:   // the long lists
                p.xyz += [random(-0.06, 0.06), random(-0.04, 0.04), random(2.5, 3.5)]
                scale = random(-8, -5)
            case 30..<37:   // equal depths
                p.xyz += [random(-0.5, 0.5), random(-0.5, 0.5), 3]
                scale = random(-6, -4)
            case 37, 38:
                p.xyz += [random(-3, 3), random(-3, 3), random(-4, 1)]
                scale = random(-6, -2)
            default:
                p.xyz += [random(-2, 2), random(-1.5, 1.5), random(2, 6)]
                scale = i % 120 == 39 ? random(-1, 1.5) : random(-3, -1)
            }
            p.scaling += [scale, scale + random(-2, 0), scale + random(-1, 0)]
            p.rotation += [random(-1, 1), random(-1, 1), random(-1, 1), random(-1, 1)]
            p.opacity.append(random(-3, 4))
            p.dc += [random(-1, 1), random(-1, 1), random(-1, 1)]
        }
        return p
    }

    static func cameras(_ count: Int, width: Int, height: Int) -> [InstantGSCamera] {
        previewScene(points: 1).views.prefix(count).map { $0.camera.resized(width: width, height: height) }
    }

    struct Lists: Equatable { var ranges: [UInt32], ids: [UInt32], color: [UInt16], pairs: Int }

    /// The lists and the picture of the last draw.
    static func lists(_ raster: InstantGSRasterizer) -> Lists {
        let s = raster.state
        let ranges = s.buffers["ranges"]!.array(UInt32.self, count: 2 * s.totalTiles)
        var pairs = 0
        for t in 0..<s.totalTiles { pairs += Int(ranges[2 * t + 1] - ranges[2 * t]) }
        return Lists(ranges: ranges, ids: s.buffers["point_list"]!.array(UInt32.self, count: pairs),
                     color: s.buffers["color_px2"]!.array(UInt16.self, count: s.B * 3 * s.W * 2 * ((s.H + 1) / 2)), pairs: pairs)
    }

    @Test(arguments: [(4, 264, 200), (4, 528, 400), (4, 1056, 800), (2, 1056, 800), (1, 1590, 1200)])
    func tileListsEqualTheSortOfAllPairs(views: Int, width: Int, height: Int) throws {
        defer { InstantGSRasterizer.tileLists = true }
        let scene = Self.scene().sceneBuffers(degree: 0)
        let cameras = Self.cameras(views, width: width, height: height)
        var results: [[Lists]] = []
        for tileLists in [false, true] {
            InstantGSRasterizer.tileLists = tileLists
            let raster = InstantGSRasterizer()
            var draws: [Lists] = []
            // The first draws count exactly, the later ones have a capacity.
            for draw in 0..<4 {
                try raster.forward(scene: scene, cameras: cameras, settings: .init(depthScale: 2))
                #expect((raster.state.pairSlot >= 0) == (draw >= 2))
                draws.append(Self.lists(raster))
            }
            results.append(draws)
        }
        let reference = results[0][0]
        #expect(reference.pairs > 100_000)
        let longest = (0..<reference.ranges.count / 2).map { reference.ranges[2 * $0 + 1] - reference.ranges[2 * $0] }.max()!
        #expect(longest > (width == 264 ? 5000 : 1024))
        for draws in results { for draw in draws { #expect(draw == reference) } }
    }

    /// A draw with more pairs than its buffers hold gets empty lists and says so.
    @Test
    func tileListsOfAnOverflowingDrawAreEmpty() throws {
        let scene = Self.scene().sceneBuffers(degree: 0)
        let cameras = Self.cameras(4, width: 528, height: 400)
        let raster = InstantGSRasterizer()
        for _ in 0..<3 { try raster.forward(scene: scene, cameras: cameras, settings: .init(depthScale: 2)) }
        let pairs = Self.lists(raster).pairs
        let tracker = raster.replay.batch
        tracker.drain()
        (tracker.ratioMax, tracker.capRun) = (0, UInt32(pairs - 1))
        try raster.forward(scene: scene, cameras: cameras, settings: .init(depthScale: 2))
        #expect(raster.state.sortCapacity == pairs - 1)
        #expect(Self.lists(raster).pairs == 0)
        #expect(tracker.consumeRender(raster.state.pairSlot))
        try raster.forward(scene: scene, cameras: cameras, settings: .init(depthScale: 2))
        #expect(Self.lists(raster).pairs == pairs)
    }
}
