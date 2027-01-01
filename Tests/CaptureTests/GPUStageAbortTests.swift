// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// `GPUStage`: the stages around training that run on MLX go on after the system aborted one of their command buffers.
// Without it MLX ends the process.

import Foundation
import MLX
import simd
import Testing
@testable import Capture
@testable import Trainer

@Suite(.serialized)
struct GPUStageAbortTests {
    /// The log lines a stage's GPU work lies between.
    private static let lines = [
        "intake": ("CapturedScene:", "pre-BA scene scale"),
        "poses": ("pre-BA scene scale", "post-BA scene scale"),
        "MVS": ("MVS depth-range source", "[MVS diag] postDedup"),
    ]

    /// Prepares the plane's geometry with the `chosen` command buffers of `stage` aborted, in its first `attempts`
    /// attempts. Returns also how many the stage committed (in its last attempt), how many were aborted, and the retries logged.
    private func prepare(_ stage: String, aborting chosen: Set<Int>, attempts: Int = 1, code: Int = 14) throws
        -> (geometry: CaptureGeometry, committed: Int, aborted: Int, retries: Int) {
        let (first, last) = Self.lines[stage]!
        var started = 0, committed = 0, aborted = 0, retries = 0
        defer { MetalAborts.disarm() }
        let geometry = try Stream.withNewDefaultStream {
            try CaptureTraining.prepareGeometry(scene: planeScene(), mvsDownscale: 1) { line in
                if line.contains("running the stage again") { retries += 1; aborted += MetalAborts.disarm().aborted }
                if line.hasPrefix(last) {
                    let counts = MetalAborts.disarm()
                    committed = counts.committed
                    aborted += counts.aborted
                }
                if line.hasPrefix(first) || (started > 0 && retries == started && stage == "intake") {
                    started += 1
                    MetalAborts.arm(started <= attempts ? chosen : [], code: code)
                }
            }
        }
        return (geometry, committed, aborted, retries)
    }

    /// The first, a middle and the last command buffer of each stage: it is run again, and the geometry comes out as
    /// without the abort.
    @Test(arguments: ["intake", "poses", "MVS"])
    func geometryStageRunsAgain(stage: String) throws {
        let plain = try prepare(stage, aborting: [])
        #expect(plain.committed > 2 && plain.retries == 0)
        let truth = planeScene().frames.map { FrameSubsampler.cameraCenter(viewmat: $0.viewmat) }
        for chosen in sweep(plain.committed) {
            let (geometry, _, aborted, retries) = try prepare(stage, aborting: [chosen])
            // Bundle adjustment does not take the same number of steps every time: the last ones may not come.
            #expect(retries == aborted && (aborted == 1 || chosen > plain.committed / 2), "command buffer \(chosen) of \(plain.committed)")
            let centers = geometry.scene.frames.map { FrameSubsampler.cameraCenter(viewmat: $0.viewmat) }
            #expect(centers.count == truth.count && zip(centers, truth).allSatisfy { simd_distance($0, $1) < 0.01 })
            let depths = try geometry.depthViews()
            #expect(depths.count == truth.count)
            let median = try #require(GaussianOpacityField.medianDepth(depths))
            #expect(abs(median - 2) < 0.02, "depth \(median)")
        }
    }

    /// An abort in every attempt ends in an error the app shows, after two more attempts; a GPU error that is no abort
    /// (8: out of memory) at once.
    @Test
    func geometryStageGivesUp() throws {
        for (code, retried) in [(3, true), (8, false)] {
            let error = #expect(throws: GPUStage.Failure.self) {
                try prepare("MVS", aborting: [2], attempts: 3, code: code)
            }
            #expect(error?.stage == "MVS" && (error?.abort != nil) == retried)
        }
        #expect(try prepare("MVS", aborting: [2], attempts: 2).retries == 2)
    }

    /// The mesh of the trained Gaussians after an abort is the same, triangle for triangle, also with a display, which
    /// gets everything again from the start.
    @Test
    func meshRunsAgain() throws {
        _ = TileBinning.gpuArgSortWorks   // checked once, with command buffers of its own
        let (model, cameras) = planeModel()
        var parameters = CaptureMeshing.Parameters()
        parameters.slabVoxels = 32   // in slabs, as the app's
        func mesh(aborting chosen: Set<Int>, progress: MeshingReporter? = nil) throws -> (mesh: TriangleMesh, committed: Int, aborted: Int, retries: Int) {
            var retries = 0, aborted = 0
            let mesh = try Stream.withNewDefaultStream {
                MetalAborts.arm(chosen)
                return try CaptureMeshing.reconstruct(model: model, cameras: cameras, shDegree: 0, parameters: parameters, progress: progress) { line in
                    if line.contains("running the stage again") { retries += 1; aborted += MetalAborts.disarm().aborted; MetalAborts.arm() }
                }
            }
            let counts = MetalAborts.disarm()
            return (try #require(mesh), counts.committed, aborted + counts.aborted, retries)
        }
        _ = try mesh(aborting: [])        // the first run also evaluates the model's arrays
        let plain = try mesh(aborting: [])
        #expect(plain.mesh.triangleCount > 1000 && plain.retries == 0)
        for chosen in sweep(plain.committed) {
            var starts = 0, views = 0, pieces = 0, finished: TriangleMesh?
            let again = try mesh(aborting: [chosen], progress: MeshingReporter(subject: SIMD4<Float>(0, 0, 2, 4)) { event in
                switch event {
                case .started: (starts, views, pieces, finished) = (starts + 1, 0, 0, nil)
                case .measured: views += 1
                case .built(let piece, _, _): pieces += piece.triangleCount
                case .finished(let mesh): finished = mesh
                }
            })
            #expect(starts == 2)
            #expect(views == cameras.count)
            #expect(pieces > 0)
            #expect(finished?.positions == again.mesh.positions)
            #expect(again.aborted == 1 && again.retries == 1, "command buffer \(chosen) of \(plain.committed)")
            #expect(again.mesh.positions == plain.mesh.positions && again.mesh.indices == plain.mesh.indices
                    && again.mesh.colors == plain.mesh.colors)
        }
    }

    private func sweep(_ committed: Int) -> [Int] {
        if ProcessInfo.processInfo.environment["ABORT_SWEEP"] != nil { print("SWEEP \(committed)"); return Array(1...committed) }
        return [1, committed / 2, committed]
    }
}

/// 14 cameras in a row, 4 px of parallax apart, in front of a textured plane at 2 m.
func planeScene() -> CapturedScene {
    let w = 160, h = 120, n = 14, shift = 4, f: Float = 150, depth: Float = 2
    let wide = w + shift * (n - 1)
    var rng = SplitMix64(seed: 5)
    var cells = [UInt8](repeating: 0, count: (wide / 4 + 1) * (h / 4 + 1))
    for i in cells.indices { cells[i] = UInt8(truncatingIfNeeded: rng.next()) }
    let frames = (0..<n).map { i -> CapturedFrame in
        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        for y in 0..<h { for x in 0..<w {
            let v = cells[y / 4 * (wide / 4 + 1) + (x + shift * i) / 4]
            for c in 0..<3 { rgb[(y * w + x) * 3 + c] = v }
        } }
        let image = MLXArray(rgb, [h, w, 3])
        return CapturedFrame(
            image: image, viewmat: viewmat(center: SIMD3(Float(i * shift) * depth / f, 0, 0)),
            intrinsics: (f, f, Float(w) / 2, Float(h) / 2), width: w, height: h, timestamp: Double(i))
    }
    var points: [SIMD3<Float>] = []
    for x in 0..<24 { for y in 0..<12 { points.append(SIMD3(Float(x) * 0.08 - 0.7, Float(y) * 0.1 - 0.55, depth)) } }
    return CapturedScene(frames: frames, sparsePoints: points)
}

/// A sheet of opaque Gaussians at 2 m, seen by 4 cameras.
private func planeModel() -> (GaussianModel, [Camera]) {
    let side = 40, n = side * side, spacing: Float = 0.03
    var means: [Float] = [], colors: [Float] = []
    for i in 0..<n {
        means += [(Float(i % side) - Float(side) / 2) * spacing, (Float(i / side) - Float(side) / 2) * spacing, 2]
        colors += [Float(i % 7) / 7, Float(i % 5) / 5, 0.3]
    }
    let model = GaussianModel(
        means: MLXArray(means, [n, 3]), quats: MLXArray([[Float]](repeating: [1, 0, 0, 0], count: n).flatMap { $0 }, [n, 4]),
        logScales: MLXArray([Float](repeating: log(0.015), count: 3 * n), [n, 3]),
        logitOpacities: MLXArray([Float](repeating: 5, count: n), [n]), sh0: MLXArray(colors, [n, 3]),
        shN: MLXArray.zeros([n, GaussianModel.shRestBands, 3]))
    let cameras = (0..<4).map { i in
        Camera(viewmat: viewmat(center: SIMD3(Float(i) * 0.1 - 0.15, 0, 0)), intrinsics: (150, 150, 80, 60),
               width: 160, height: 120, tileSize: 16)
    }
    return (model, cameras)
}
