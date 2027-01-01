// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Parity check of the structure-tensor maps (training/densification/structure_tensor.cpp of InstantGS,
// Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won) against the CUDA reference's D4 dump.

import Foundation
import Metal

extension InstantGSParity {
    /// The images `names` as one uint8 [N, 3, H, W] image stack at H×W (the antialiased downscale below full size).
    static func imageStack(_ names: [String], scene: InstantGSScene, width W: Int, height H: Int,
                           dev: InstantGSDevice, torchOrder: Bool = false) throws -> MTLBuffer {
        let byName = Dictionary(uniqueKeysWithValues: scene.views.map { ($0.name, $0) })
        var bytes: [UInt8] = []
        for name in names {
            let image = try InstantGSScene.loadImageCHW(byName[name]!.imagePath)
            bytes += image.width == W && image.height == H ? image.bytes
                : InstantGSScene.downscale(image.bytes, width: image.width, height: image.height, toWidth: W, toHeight: H,
                                           fused: torchOrder)
        }
        return dev.buffer(bytes)
    }

    /// The fp16 values of a structure-tensor map as float.
    static func mapValues(_ map: InstantGSStructureTensor.Map) -> [Float] {
        let p = (map.buffer.contents() + map.offset).bindMemory(to: Float16.self, capacity: map.height * map.width)
        return (0..<(map.height * map.width)).map { Float(p[$0]) }
    }

    /// Share of fp16 values within `ulps` units in the last place of the reference.
    static func halfUlpShare(_ a: [Float], _ b: [Float], ulps: Int) -> Double {
        var ok = 0
        for i in 0..<Swift.min(a.count, b.count) {
            let x = Int(Float16(a[i]).bitPattern), y = Int(Float16(b[i]).bitPattern)
            if abs(x - y) <= ulps { ok += 1 }
        }
        return 100 * Double(ok) / Double(Swift.max(1, Swift.min(a.count, b.count)))
    }

    /// Checks the multi-scale structure tensor against D4: the maps of three images at each resolution, computed
    /// from the D0 images as prepare_training_state computes them (the torch-CUDA downscale of `InstantGSScene`;
    /// option `unfused-downscale`: the plain float reading instead).
    static func checkStructureTensor(dump: URL, options: [String], log: (String) -> Void) throws {
        let dev = InstantGSDevice.shared
        let scene = try InstantGSScene.load(directory: dump.appendingPathComponent("d0/export"))
        let d4 = dump.appendingPathComponent("d4")
        let folders = try FileManager.default.contentsOfDirectory(atPath: d4.path).filter { !$0.hasPrefix(".") }.sorted()
        let structure = InstantGSStructureTensor(device: dev)
        var allGroups: [(group: InstantGSStructureTensor.Group, stack: MTLBuffer, height: Int, width: Int)] = []
        for folder in folders {
            let dir = d4.appendingPathComponent(folder)
            guard let info = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("dump.json")))
                as? [String: Any] else { continue }
            let H = info["height"] as! Int, W = info["width"] as! Int, iteration = info["iteration"] as! Int
            let names = info["images"] as! [String]
            let stack = try imageStack(names, scene: scene, width: W, height: H, dev: dev,
                                       torchOrder: !options.contains("unfused-downscale"))
            let n = names.count
            // Image indices in reverse so the stack lookup is exercised.
            let group = InstantGSStructureTensor.Group(stack: 0, imageIndices: Array((0..<n).reversed()),
                                                       cameras: Array((0..<n).reversed()))
            allGroups.append((InstantGSStructureTensor.Group(stack: allGroups.count, imageIndices: Array(0..<n),
                                                             cameras: (0..<n).map { allGroups.count * 1000 + $0 }),
                              stack, H, W))
            var maps: [Int: InstantGSStructureTensor.Map] = [:]
            var times: [Double] = []
            for _ in 0..<3 {
                maps = try structure.compute(groups: [group]) { _ in (stack, H, W) }
                times.append(structure.elapsedSeconds * 1000)
            }
            var all = Stats(), mine: [Float] = [], refs: [Float] = []
            for (i, name) in names.enumerated() {
                let ref = try NPYFile(in: dir, "map_\(i)_\(name)").floats()
                let values = mapValues(maps[i]!)
                let s = compare(values, ref)
                log(String(format: "structure %dx%d (iteration %d) image %d: %@, ≤1 ulp %.3f%%", W, H, iteration, i,
                           s.description, halfUlpShare(values, ref, ulps: 1)))
                mine += values
                refs += ref
                for k in 0..<values.count { all.add(values[k], ref[k], index: k) }
            }
            log(String(format: "structure %dx%d all: exact %.3f%%, ≤1 ulp %.3f%%, ≤2 ulp %.3f%%, %@; time %@ ms", W, H,
                       100 * Double(all.equal) / Double(all.count), halfUlpShare(mine, refs, ulps: 1),
                       halfUlpShare(mine, refs, ulps: 2), topRelative(mine, refs, fraction: 0.01),
                       times.map { String(format: "%.1f", $0) }.joined(separator: "/")))
        }
        // The app path's shared intermediates (sharesScratch): every resolution's group in one call, against one
        // set of intermediates per group; the maps must be identical byte for byte.
        var results: [[Int: InstantGSStructureTensor.Map]] = []
        for shared in [false, true] {
            structure.sharesScratch = shared
            results.append(try structure.compute(groups: allGroups.map(\.group)) { id in
                (allGroups[id].stack, allGroups[id].height, allGroups[id].width)
            })
        }
        var differing = 0, bytes = 0
        for (camera, map) in results[0] {
            let other = results[1][camera]!
            let n = map.height * map.width * 2
            bytes += n
            if memcmp(map.buffer.contents() + map.offset, other.buffer.contents() + other.offset, n) != 0 { differing += 1 }
        }
        log("structure shared intermediates (\(allGroups.count) groups in one call): \(differing) of \(results[0].count) "
            + "maps differ (\(bytes) bytes compared)")
    }
}
