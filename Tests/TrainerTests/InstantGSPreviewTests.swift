// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The live preview of an InstantGS training (`InstantGSPreview`): the frames are Splatelier's `TrainingPreviewFrame`s
// at its size and view order, and drawing them leaves every byte the training steps read as it was.

import Foundation
import Metal
import Testing
@testable import Trainer

/// About a capture's size: at a quarter of a much smaller one the structure tensors' blurs do not fit.
let trainingSize = (width: 960, height: 720)

func previewOptions() -> InstantGSOptions {
    var options = InstantGSOptions().scaled(to: 100)
    options.initialCapacity = 20_000
    return options
}

/// A coloured cloud before eight cameras in a row, with images of a horizontal and a vertical colour ramp.
func previewScene(points n: Int = 600) -> InstantGSScene {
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
    let (w, h) = trainingSize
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

private func previewViews(_ scene: InstantGSScene) -> [InstantGSPreview.View] {
    scene.views.enumerated().map { i, v in .init(camera: v.camera, viewmat: [Float](repeating: Float(i), count: 16)) }
}

/// Every buffer of the storage, the entropy counters and the EMA residuals.
func trainingState(_ trainer: InstantGSTrainer) throws -> [Data] {
    try trainer.synchronize()
    let buffers = trainer.storage.tensors.compactMap { $0 } + [trainer.entropy.counts, trainer.entropy.reciprocals]
        + [trainer.ema?.opacity, trainer.ema?.scaling].compactMap { $0 }
    return buffers.filter { $0.storageMode == .shared }.map { Data(bytes: $0.contents(), count: $0.length) }
}

/// One at a time: they share the GPU device.
@Suite(.serialized, .instantGSDevice)
struct InstantGSPreviewTests {
    @Test
    func instantGSPreviewLeavesTheTrainingStateUntouched() throws {
        let scene = previewScene()
        let trainer = try InstantGSTrainer(scene: scene, options: previewOptions(), leanMemory: true)
        var frames: [TrainingPreviewFrame] = []
        let preview = InstantGSPreview(views: previewViews(scene), interval: 0) { frames.append($0) }
        // Previews right behind a step still on the GPU, over the resolution, batch and densification stages.
        for iteration in 1..<100 {
            try trainer.trainStep(iteration)
            if trainer.schedule.densityEvents[iteration] != nil { try trainer.densifyAndPrune(iteration) }
            preview.afterStep(trainer) { Issue.record("\($0)") }
            if iteration % 9 == 0 {
                let capacities = [trainer.pairReplay.single, trainer.pairReplay.batch].map { [$0.ratioMax, Double($0.capRun)] }
                let before = try trainingState(trainer)
                preview.afterStep(trainer) { Issue.record("\($0)") }
                #expect(try trainingState(trainer) == before)
                #expect([trainer.pairReplay.single, trainer.pairReplay.batch].map { [$0.ratioMax, Double($0.capRun)] }
                        == capacities)
            }
        }
        try trainer.finalizeTraining()
        #expect(trainer.storage.count > 0)
        #expect(frames.count == 99 + 11)
        #expect(preview.sent == frames.count)
    }

    @Test
    func instantGSPreviewFramesAreTheStandardOnes() throws {
        let scene = previewScene()
        let trainer = try InstantGSTrainer(scene: scene, options: previewOptions(), leanMemory: true)
        var frames: [TrainingPreviewFrame] = []
        let preview = InstantGSPreview(views: previewViews(scene), interval: 0) { frames.append($0) }
        for iteration in 1..<100 {
            try trainer.trainStep(iteration)
            if trainer.schedule.densityEvents[iteration] != nil { try trainer.densifyAndPrune(iteration) }
            if iteration > 83 { preview.afterStep(trainer) { Issue.record("\($0)") } }
        }
        try trainer.finalizeTraining()
        // `viewIndex`'s walk through the views, each frame with its own view's pose, at half size.
        let walk = (0..<16).map { TrainingPreviewFrame.viewIndex(forPreview: $0, viewCount: 8) }
        #expect(frames.map { Int($0.viewmat[0]) } == walk)
        #expect(frames.allSatisfy { $0.width == 480 && $0.height == 360 && $0.rgba.count == 480 * 360 * 4 })
        #expect(frames.allSatisfy { f in stride(from: 3, to: f.rgba.count, by: 4).allSatisfy { f.rgba[$0] == 255 } })
        // The picture is upright and in RGB order: red grows to the right, green downwards (as in the images).
        let last = try #require(frames.last)
        func mean(_ channel: Int, x: Range<Int>, y: Range<Int>) -> Double {
            var sum = 0.0
            for v in y { for u in x { sum += Double(last.rgba[4 * (v * last.width + u) + channel]) } }
            return sum / Double(x.count * y.count)
        }
        #expect(mean(0, x: 270..<390, y: 105..<255) > mean(0, x: 90..<210, y: 105..<255) + 20)
        #expect(mean(1, x: 120..<360, y: 195..<285) > mean(1, x: 120..<360, y: 75..<165) + 20)
    }

    @Test
    func instantGSPreviewKeepsItsInterval() throws {
        let scene = previewScene(points: 200)
        let trainer = try InstantGSTrainer(scene: scene, options: previewOptions(), leanMemory: true)
        var count = 0
        let preview = InstantGSPreview(views: previewViews(scene), interval: 3600) { _ in count += 1 }
        for iteration in 1...5 {
            try trainer.trainStep(iteration)
            preview.afterStep(trainer) { Issue.record("\($0)") }
        }
        try trainer.synchronize()
        // The first comes with the first step.
        #expect(count == 1)
    }
}
