// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import MLX
import Testing
@testable import Trainer

/// The property names and float records of a binary PLY.
private func parseBinaryPLY(_ url: URL) throws -> (properties: [String], records: [[Float]]) {
    let data = try Data(contentsOf: url)
    let end = try #require(data.range(of: Data("end_header\n".utf8))).upperBound
    let header = try #require(String(data: data[..<end], encoding: .utf8)).split(separator: "\n")
    func values(after prefix: String) -> [String] {
        header.filter { $0.hasPrefix(prefix) }.map { String($0.dropFirst(prefix.count)) }
    }
    let properties = values(after: "property float ")
    let count = try #require(values(after: "element vertex ").first.flatMap { Int($0) })
    #expect(data.count == end + count * properties.count * 4)
    let records = data[end...].withUnsafeBytes { bytes in
        (0..<count).map { i in
            properties.indices.map { p in
                let offset = (i * properties.count + p) * 4
                return Float(bitPattern: UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: offset, as: UInt32.self)))
            }
        }
    }
    return (properties, records)
}

private func temporaryPLY() -> URL {
    FileManager.default.temporaryDirectory.appendingPathComponent("gs_\(UUID().uuidString).ply")
}

@Test
func plyWriterRoundTrips() throws {
    let model = smallModel(), n = model.count
    let url = temporaryPLY()
    defer { try? FileManager.default.removeItem(at: url) }
    try PLYWriter.writeGaussianPLY(model: model, to: url)

    // The header names the version that wrote it.
    let header = try #require(PLYAxes.header(of: url))
    #expect(header.split(separator: "\n").contains { $0 == PLYWriter.versionComment })

    let (properties, records) = try parseBinaryPLY(url)
    #expect(properties == PLYWriter.properties)
    #expect(records.count == n)

    func rows(_ x: MLXArray) -> [[Float]] {
        let v = x.asArray(Float.self), width = v.count / n
        return (0..<n).map { Array(v[($0 * width)..<(($0 + 1) * width)]) }
    }
    let means = rows(model.means), sh0 = rows(model.sh0), shN = rows(model.shN)
    let logScales = rows(model.logScales), logits = rows(model.logitOpacities), quats = rows(model.quats)
    for i in 0..<n {
        // Degree-3 layout for viewer compatibility: 15 f_rest per channel, channel by channel; the
        // bands the model does not have are 0.
        let rest = (0..<3).flatMap { channel in
            (0..<PLYWriter.exportRestBands).map { $0 < GaussianModel.shRestBands ? shN[i][$0 * 3 + channel] : 0 }
        }
        let norm = quats[i].reduce(0) { $0 + $1 * $1 }.squareRoot()
        // Position, normal (0), f_dc = sh0, f_rest, raw opacity and scale, normalized rotation.
        let expected = means[i] + [0, 0, 0] + sh0[i] + rest + logits[i] + logScales[i] + quats[i].map { $0 / norm }
        #expect(records[i].count == expected.count)
        for (p, (got, want)) in zip(records[i], expected).enumerated() {
            #expect(abs(got - want) < 1e-5, "splat \(i), \(properties[p])")
        }
    }
}

// MARK: - Pre-export cull

/// A splat the exporter keeps, unless a value it is given trips one of the default `CullOptions`
/// conditions.
private struct Splat {
    var mean = SIMD3<Float>(0.5, 0.5, 0.5)
    var scale: Float = 0.2
    var opacity: Float = 0.5

    static let nonFinite = Splat(mean: SIMD3(.nan, 0, 0))
    static let faint = Splat(opacity: 0.001)            // sigmoid(logit) ≤ 1/255
    static let giant = Splat(scale: 5)                  // max exp(logScale) ≥ 3
    static let stray = Splat(mean: SIMD3(1000, -2, 5))  // |mean| ≥ 50
}

private func write(_ splats: [Splat], environment: Int = 0, cull: PLYWriter.CullOptions = .init()) throws
    -> (stats: PLYWriter.CullStats, x: [Float]) {
    let n = splats.count
    let model = GaussianModel(
        means: MLXArray(splats.flatMap { [$0.mean.x, $0.mean.y, $0.mean.z] }, [n, 3]),
        quats: MLXArray(splats.flatMap { _ in [Float(1), 0, 0, 0] }, [n, 4]),
        logScales: MLXArray(splats.flatMap { [Float](repeating: log($0.scale), count: 3) }, [n, 3]),
        logitOpacities: MLXArray(splats.map { logit($0.opacity) }, [n]),
        sh0: MLXArray.zeros([n, 3]), shN: MLXArray.zeros([n, GaussianModel.shRestBands, 3]))
    model.environmentCount = environment
    let url = temporaryPLY()
    defer { try? FileManager.default.removeItem(at: url) }
    let stats = try PLYWriter.writeGaussianPLY(model: model, to: url, cull: cull)
    return (stats, try parseBinaryPLY(url).records.map { $0[0] })
}

/// Each default condition drops its splat, unless the cull is off (raw export for debugging). Giant
/// discs and stray positions break SuperSplat's auto-fit (equivalent to gsplat exporter.py).
@Test
func plyWriterCullsOutliersAndLowOpacity() throws {
    let splats = [Splat.nonFinite, .faint, .giant, .stray, Splat(mean: SIMD3(0.25, 0, 0))]
    let (stats, x) = try write(splats)
    #expect(stats.total == 5 && stats.kept == 1)
    #expect(stats.droppedNonFinite == 1 && stats.droppedLowOpacity == 1)
    #expect(stats.droppedGiantScale == 1 && stats.droppedOutlierPosition == 1)
    #expect(x == [0.25])
    #expect(try write(splats, cull: .init(enabled: false)).x.count == 5)
}

/// The environment sphere (the trailing `environmentCount` splats) is exempt from the position,
/// scale and opacity cull; only the NaN guard applies. The fixed thresholds do not follow the scene
/// scale and would cut the intentional distant shell (R=24×scene_scale) as outliers.
@Test
func plyWriterExemptsEnvironmentSphereFromOutlierCull() throws {
    let (stats, x) = try write([Splat(), .stray, .stray, .giant, .faint, .nonFinite], environment: 4)
    #expect(stats.total == 6 && stats.kept == 4 && stats.keptEnvironment == 3)
    #expect(stats.droppedOutlierPosition == 1 && stats.droppedNonFinite == 1)
    #expect(stats.droppedGiantScale == 0 && stats.droppedLowOpacity == 0)
    #expect(x == [0.5, 1000, 0.5, 0.5])
}

/// The background sidecar names the trailing background rows, and a count of 0 removes it.
@Test
func plyWriterBackgroundSidecar() throws {
    let url = temporaryPLY()
    let metaURL = url.deletingPathExtension().appendingPathExtension("background.json")
    defer { try? FileManager.default.removeItem(at: metaURL) }

    try PLYWriter.writeBackgroundSidecar(splatCount: 6000, siblingOf: url)
    let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: metaURL)) as? [String: Any]
    #expect(meta?["version"] as? Int == 1)
    #expect(meta?["backgroundSplatCount"] as? Int == 6000)
    #expect(try PLYWriter.readBackgroundSidecar(siblingOf: url) == 6000)

    // A file without the count reads as none; a file that is not JSON is an error for the caller to judge.
    try Data("{\"version\":1}".utf8).write(to: metaURL)
    #expect(try PLYWriter.readBackgroundSidecar(siblingOf: url) == nil)
    try Data("not json".utf8).write(to: metaURL)
    #expect(throws: (any Error).self) { try PLYWriter.readBackgroundSidecar(siblingOf: url) }

    try PLYWriter.writeBackgroundSidecar(splatCount: 0, siblingOf: url)
    #expect(!FileManager.default.fileExists(atPath: metaURL.path))
    #expect(try PLYWriter.readBackgroundSidecar(siblingOf: url) == nil)
}
