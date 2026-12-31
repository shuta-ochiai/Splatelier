// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The tone finish (levels and S curve from the photos) against numbers of the reference script it was chosen with, and
// that it can be read back from a PLY's header and undone.

import Foundation
import MLX
import Testing
@testable import Trainer

struct ToneFinishTests {
    private let finish = ToneFinish(black: 0.05, white: 0.98, pivot: 0.45, slope: 1.15)

    @Test func curveMatchesTheReference() {
        // x, curve, derivative.
        let reference: [(Float, Float, Float)] = [
            (-0.1, -0.1612903, 1.0752688), (0.03, -0.0215054, 1.0752688), (0.2, 0.1557269, 1.0218100),
            (0.45, 0.4273816, 1.2089850), (0.6, 0.6031039, 1.1026774), (0.9, 0.9156810, 1.0366527),
            (1.05, 1.0752688, 1.0752688),
        ]
        for (x, y, d) in reference {
            #expect(abs(finish(x) - y) < 2e-6)
            #expect(abs(finish.derivative(x) - d) < 2e-6)
        }
    }

    @Test func curveIsMonotoneAndItsDerivativeAndInverseFit() {
        let steepest = ToneFinish(black: 0.05, white: 0.95, pivot: 0.65, slope: 1.2)
        for f in [finish, steepest] {
            for i in -20...220 {
                let x = Float(i) / 200, h: Float = 1e-2
                #expect(f(x + 0.005) > f(x))
                #expect(abs(f.inverse(f(x)) - x) < 2e-6)
                // The curve is a cubic on each side of the pivot, with kinks in the slope only at black and white.
                let kinks = [f.black, f.white, f.pivot * (f.white - f.black) + f.black]
                guard kinks.allSatisfy({ abs($0 - x) > h }) else { continue }
                #expect(abs((f(x + h) - f(x - h)) / (2 * h) - f.derivative(x)) < 5e-4)
            }
        }
        let none = ToneFinish(black: 0, white: 1, pivot: 0.5, slope: 1)
        for x: Float in [-0.2, 0, 0.3, 0.5, 1, 1.3] {
            #expect(none(x) == x)
            #expect(none.derivative(x) == 1)
        }
    }

    @Test func photosGiveTheReferencesParameters() throws {
        // The first set leaves the black level free and has contrast enough, the second the white level and the slope.
        let sets: [(value: (Int) -> Int, black: Float, white: Float, pivot: Float, slope: Float)] = [
            ({ 10 + ($0 * 7) % 206 }, 0.031826, 0.95, 0.459743, 1),
            ({ 26 + ($0 * 7) % 180 + ($0 * 11) % 26 }, 0.05, 0.971961, 0.503014, 1.115175),
        ]
        for set in sets {
            let pixels = (0..<4000).flatMap { i -> [UInt8] in
                let v = set.value(i)
                return [v, v + (i * 13) % 9, v + (i * 5) % 12].map(UInt8.init)
            }
            let f = try #require(ToneFinish(pixels: pixels))
            #expect(abs(f.black - set.black) < 1e-4)
            #expect(abs(f.white - set.white) < 1e-4)
            #expect(abs(f.pivot - set.pivot) < 1e-4)
            #expect(abs(f.slope - set.slope) < 1e-4)
        }
    }

    @Test func noFinishWithoutPhotosOrContrast() {
        func photo(_ value: UInt8) -> MLXArray { MLXArray([UInt8](repeating: value, count: 432 * 324 * 3), [324, 432, 3]) }
        for value: UInt8 in [0, 128, 255] { #expect(ToneFinish(photos: [photo(value), photo(value)]) == nil) }
        #expect(ToneFinish(photos: [] as [MLXArray]) == nil)
        #expect(ToneFinish(photos: [photo(0), photo(255)]) != nil)
        #expect(ToneFinish(photos: [photo(128)]) == nil)
        #expect(ToneFinish.sampleIndices(count: 0).isEmpty)
        #expect(ToneFinish.sampleIndices(count: 2) == [0, 1])
        #expect(ToneFinish.sampleIndices(count: 401).count == 40)
        #expect(ToneFinish.sampleIndices(count: 401).first == 20 && ToneFinish.sampleIndices(count: 401).last == 400)
        for off in ["0", "off", "No"] { #expect(!ToneFinish.isOn(setting: off)) }
        for on in [nil, "", "1"] { #expect(ToneFinish.isOn(setting: on)) }
    }

    /// A PLY with the finish says so in its header, and the scorers' reader gives the model before it back.
    @Test func headerRoundTripUndoesTheFinish() throws {
        let f = ToneFinish(black: 0.049_999_97, white: 1, pivot: 0.546_123_4, slope: 1.133_333_3)
        #expect(ToneFinish(plyHeader: "ply\n" + f.plyComment + "\nelement vertex 0\n") == f)
        #expect(ToneFinish(plyHeader: "ply\n" + PLYWriter.versionComment + "\n") == nil)

        let model = smallModel()
        var table = SplatTable.fromModel(model).table
        table.apply(f)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("tone-\(UUID().uuidString).ply")
        defer { try? FileManager.default.removeItem(at: url) }
        try PLYWriter.write(table, to: url, comments: [f.plyComment])
        func values(_ m: GaussianModel) -> [Float] { m.sh0.asArray(Float.self) + m.shN.asArray(Float.self) }
        func farthest(_ a: [Float], _ b: [Float]) -> Float { zip(a, b).map { abs($0 - $1) }.max() ?? .infinity }
        #expect(farthest(values(try PLYReader.readGaussianPLY(url: url)), values(model)) > 0.05)
        #expect(farthest(values(try PLYReader.readTrainedGaussianPLY(url: url)), values(model)) < 1e-5)
    }

    @Test func meshColoursGetTheCurveAndNothingElseChanges() {
        let points = [SIMD3<Float>(0, 0, 0), SIMD3<Float>(1, 0, 0), SIMD3<Float>(0, 1, 0)]
        let colors = [SIMD3<Float>(0, 0.2, 0.45), SIMD3<Float>(0.6, 0.9, 1), SIMD3<Float>(0.03, 0.98, 0.5)]
        var mesh = TriangleMesh(positions: points, normals: points, colors: colors, indices: [0, 1, 2])
        mesh.apply(finish)
        #expect(mesh.positions == points && mesh.indices == [0, 1, 2])
        #expect(mesh.colors[0].x == 0 && mesh.colors[1].z == 1 && mesh.colors[2].x == 0)
        #expect(mesh.colors[0].y == finish(0.2) && mesh.colors[1].x == finish(0.6))
    }
}
