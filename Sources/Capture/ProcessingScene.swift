// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// What the stages of a run hand to the picture of it (ProcessingRenderer): the preparation's events, the copies of the
// training's splats and the mesh as it is made. Each comes on its stage's own thread, which never waits for the drawing.

#if canImport(Metal)

import Foundation
import Metal
import Trainer

public final class ProcessingScene: @unchecked Sendable {
    public enum Stage: String, Sendable { case preparation, training, mesh }

    public let preparation: PreparationScene
    let device: MTLDevice
    /// Whether there is memory for more; without it what comes is left out, and the picture stays as it is.
    private let hasRoom: @Sendable () -> Bool
    private let lock = NSLock(), queue = DispatchQueue(label: "processing.scene", qos: .userInitiated)
    private var splats: (snapshot: InstantGSSplatSnapshot, seconds: Float)?, lastAt: Date?, isBroken = false
    private var meshing: [MeshScene.Update] = []
    private var isReady = false, finishedAt: Date?
    private struct Drawn { var pictures = 0, gpuSeconds = 0.0, bytes = 0 }
    private var drawn: [Stage: Drawn] = [:], held = 0

    public init(preparation: PreparationScene, device: MTLDevice, hasRoom: @escaping @Sendable () -> Bool = { true }) {
        (self.preparation, self.device, self.hasRoom) = (preparation, device, hasRoom)
    }

    /// There is a renderer for it: the training needs no other preview.
    public internal(set) var canDraw: Bool {
        get { lock.withLock { isReady } }
        set { lock.withLock { isReady = newValue } }
    }

    // MARK: From the stages

    /// The next copy of the splats (`InstantGSSplatStream`). Only the latest waits to be drawn: none pile up while nothing
    /// is drawn. The one after a copy that was left out has no relation to what is shown.
    public func receive(_ s: InstantGSSplatSnapshot) {
        let room = hasRoom(), now = Date()
        lock.withLock {
            let seconds = lastAt.map { Float(min(3, now.timeIntervalSince($0))) } ?? 0.5
            lastAt = now
            guard room else { isBroken = true; return }
            splats = (isBroken || splats != nil ? s.unrelated : s, seconds)
            isBroken = false
        }
    }

    /// An event of the mesh making (`MeshingReporter`).
    public func receive(_ event: MeshingEvent) {
        queue.async { [weak self] in
            guard let self, hasRoom() else { return }
            let update = MeshScene.Update(event, device: device)
            lock.withLock { meshing.append(update) }
        }
    }

    // MARK: For the drawing

    func take() -> (splats: (snapshot: InstantGSSplatSnapshot, seconds: Float)?, meshing: [MeshScene.Update]) {
        lock.withLock {
            defer { (splats, meshing) = (nil, []) }
            return (splats, meshing)
        }
    }
    /// The finished mesh is in the picture from now on; nil: not any more.
    func finish(at date: Date?) { lock.withLock { finishedAt = date } }

    /// Notes a picture and what was held for it.
    public func drew(_ stage: Stage, gpuSeconds: Double, bytes: Int) {
        lock.withLock {
            let d = drawn[stage] ?? Drawn()
            drawn[stage] = Drawn(pictures: d.pictures + 1, gpuSeconds: d.gpuSeconds + gpuSeconds, bytes: max(d.bytes, bytes))
            held = bytes
        }
    }

    // MARK: For the app

    /// Bytes of the splats and the mesh held for the last picture.
    public var bytes: Int { lock.withLock { held } }

    /// How long the finished mesh has to stay to be seen (s), 0 where none is in the picture.
    public var secondsToFinish: Double {
        lock.withLock { finishedAt.map { max(0, Self.finishSeconds + $0.timeIntervalSinceNow) } ?? 0 }
    }
    private static let finishSeconds = 3.0

    /// A log line of the pictures drawn in a stage.
    public func summary(_ stage: Stage) -> String {
        let d = lock.withLock { drawn[stage] } ?? Drawn()
        return String(format: "[display] %@: %d pictures, %.2f ms of the GPU each (%.2f s in all), at most %.1f MB held", stage.rawValue, d.pictures,
                      1000 * d.gpuSeconds / Double(max(1, d.pictures)), d.gpuSeconds, Double(d.bytes) / 1_048_576)
    }
}

#endif
