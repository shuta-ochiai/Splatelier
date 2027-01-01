// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// `haze-splats <ply> <cams.json> <split.json> <maps> <out>`: which splats of a PLY that the app variant trained are haze
// (`HazeSplats`), for a check against another implementation of the rule and for timing. The cameras of every captured
// frame (train-capture's POSE_DUMP), the split that names the training frames, `<maps>.json` and `<maps>.f32` with the
// depth maps (their nearest depth of 5 x 5 pixels; timestamp, width, height, k, offset in floats). Writes a byte per
// splat, in the PLY's order: 1 haze, 2 sharp.

import Capture
import Foundation
import Trainer

enum HazeCommand {
    private struct Frame: Decodable { let timestamp: Double; let viewmat: [Float]; let intrinsics: [Float]; let width: Int; let height: Int }
    private struct Map: Decodable { let timestamp: Double; let width: Int; let height: Int; let k: [Float]; let offset: Int }

    static func run(_ args: [String]) {
        guard args.count == 5 else {
            print("usage: splatelier haze-splats <ply> <cams.json> <split.json> <maps> <out>")
            exit(2)
        }
        do {
            let url = args.map { URL(fileURLWithPath: $0) }
            func decode<T: Decodable>(_ url: URL) throws -> T { try JSONDecoder().decode(T.self, from: Data(contentsOf: url)) }
            let table = SplatTable.fromInstantGS(try InstantGSPLY.read(url[0]), cull: .init(enabled: false)).table.turnedAboutZ()
            let frames: [Frame] = try decode(url[1])
            let split: EvaluationSplit = try decode(url[2])
            let maps: [Map] = try decode(URL(fileURLWithPath: args[3] + ".json"))
            let data = try Data(contentsOf: URL(fileURLWithPath: args[3] + ".f32"), options: .alwaysMapped)
            let training = Set(split.training), byTime = Dictionary(maps.map { ($0.timestamp, $0) }, uniquingKeysWith: { a, _ in a })
            let views = frames.map { f in
                HazeSplats.View(
                    viewmat: f.viewmat, intrinsics: (f.intrinsics[0], f.intrinsics[1], f.intrinsics[2], f.intrinsics[3]),
                    width: f.width, height: f.height, isTraining: training.contains(f.timestamp),
                    depth: byTime[f.timestamp].map { m in
                        {
                            let n = m.width * m.height
                            let values = [Float](unsafeUninitializedCapacity: n) { buffer, count in
                                count = data.copyBytes(to: buffer, from: (m.offset * 4) ..< ((m.offset + n) * 4)) / 4
                            }
                            return HazeSplats.Depth(width: m.width, height: m.height, values: values,
                                                    intrinsics: (m.k[0], m.k[1], m.k[2], m.k[3]))
                        }
                    })
            }
            let splats = HazeSplats.Splats(table)
            // The first run compiles the kernels; the second one's times count.
            _ = try HazeSplats.find(splats, views: views, depthIsEroded: true) { _ in }
            let memory = MemoryFootprintSampler(interval: 0.02, resetMLXPeak: false), start = Date()
            let found = try HazeSplats.find(splats, views: views, depthIsEroded: true) { print($0) }
            print(String(format: "%.2f s", Date().timeIntervalSince(start)) + ", " + memory.stageLine("haze"))
            try Data(zip(found.isHaze, found.isSharp).map { ($0 ? 1 : 0) + ($1 ? 2 : 0) }).write(to: url[4])
        } catch {
            print("haze-splats failed: \(error)")
            exit(1)
        }
    }
}
