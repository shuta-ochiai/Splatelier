// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The picture of the training and the mesh after it (`ProcessingRenderer`): in the same place and the same way round as the
// preparation's, and the splats end well without a mesh.

import Foundation
import Metal
import simd
import Testing
@testable import Capture
@testable import Trainer

struct ProcessingRendererTests {
    private static let camera = PreparationCamera(viewmat: [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 2, 0, 0, 0, 1], halfSize: SIMD2<Float>(0.5, 0.5), sceneDepth: 2)
    /// Opposite, so that the subject is between them.
    private static let other = PreparationCamera(viewmat: [-1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 2, 0, 0, 0, 1], halfSize: SIMD2<Float>(0.5, 0.5), sceneDepth: 2)
    private static let right = SIMD3<Float>(0.4, 0, 0), up = SIMD3<Float>(0, 0.4, 0)

    private func renderer(_ device: MTLDevice) throws -> ProcessingRenderer {
        let scene = PreparationScene()
        scene.receive(.started(cameras: [Self.camera, Self.other], points: []))
        scene.receive(.seed(points: [PreparationPoint(SIMD3<Float>(0, -0.5, 0), color: 0)]))
        let r = try ProcessingRenderer(scene: ProcessingScene(preparation: scene, device: device))
        r.advance(to: 0)
        return r
    }

    private func snapshot(_ device: MTLDevice, _ places: [(SIMD3<Float>, UInt32)], ancestors: [UInt32]?) throws -> InstantGSSplatSnapshot {
        let s = Float16(log(Float(0.03)))
        let splats = places.map { InstantGSSplatSnapshot.Splat(x: $0.0.x, y: $0.0.y, z: $0.0.z, color: $0.1 | 0xFF00_0000, logScale: (s, s, s), unused: 0, rotation: (32767, 0, 0, 0)) }
        func buffer<T>(_ v: [T]) throws -> MTLBuffer { try #require(v.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared) }) }
        return InstantGSSplatSnapshot(iteration: 1, iterations: 10, count: splats.count, splats: try buffer(splats),
                                      ancestors: try ancestors.map(buffer), continues: ancestors != nil)
    }

    /// (x right, y down) of the pixels where channel `c` (BGRA) stands out.
    private func place(_ r: ProcessingRenderer, _ c: Int) throws -> SIMD2<Float>? {
        let image = try #require(r.image(for: .init(viewport: SIMD2<Float>(200, 200), scale: 1, viewProjection: PreparationScene.viewProjection(of: Self.camera))))
        var sum = SIMD2<Float>(0, 0), n: Float = 0
        for y in 0..<200 { for x in 0..<200 {
            let o = (y * 200 + x) * 4
            if image[o + c] > 110, image[o + 3 - c] < 90 { sum += SIMD2<Float>(Float(x), Float(y)); n += 1 }
        } }
        return n > 0 ? sum / n : nil
    }

    @Test
    func splatsAndMeshAreUprightAndInPlace() throws {
        let device = try #require(MTLCreateSystemDefaultDevice()), r = try renderer(device)
        let (red, green) = (UInt32(0x0000FF), UInt32(0x00FF00))
        r.show(try snapshot(device, [(Self.right, red), (Self.up, green)], ancestors: nil), within: 1)
        for i in 0...60 { r.advance(to: Double(i) / 30) }
        #expect(simd_distance(try #require(try place(r, 2)), SIMD2<Float>(140, 100)) < 2)
        #expect(simd_distance(try #require(try place(r, 1)), SIMD2<Float>(100, 60)) < 2)
        // The red one moves down by 0.2 and the green one is removed: halfway, then at the end.
        r.show(try snapshot(device, [(Self.right - SIMD3<Float>(0, 0.2, 0), red)], ancestors: [0]), within: 1)
        r.advance(to: 2.2); r.advance(to: 2.4); r.advance(to: 2.5)
        #expect(simd_distance(try #require(try place(r, 2)), SIMD2<Float>(140, 110)) < 2)
        for i in 0...30 { r.advance(to: 2.5 + Double(i) / 30) }
        #expect(simd_distance(try #require(try place(r, 2)), SIMD2<Float>(140, 120)) < 2)
        #expect(try place(r, 1) == nil)
        #expect(r.mesh == nil)

        func square(_ p: SIMD3<Float>, _ color: SIMD3<Float>) -> TriangleMesh {
            let d: Float = 0.06, z = SIMD3<Float>(0, 0, 1)
            return TriangleMesh(positions: [p + SIMD3<Float>(-d, -d, 0), p + SIMD3<Float>(d, -d, 0), p + SIMD3<Float>(d, d, 0), p + SIMD3<Float>(-d, d, 0)],
                                normals: [z, z, z, z], colors: [color, color, color, color], indices: [0, 1, 2, 0, 2, 3])
        }
        r.receive(.built(piece: square(Self.right, SIMD3<Float>(1, 0, 0)), end: 1, triangles: 2))
        for i in 0...150 { r.advance(to: 3.5 + Double(i) / 30) }
        #expect(r.splats.count == 0)   // freed for the mesh making
        r.receive(.finished(square(Self.up, SIMD3<Float>(0, 1, 0))))
        for i in 0...90 { r.advance(to: 8.5 + Double(i) / 30) }
        #expect(simd_distance(try #require(try place(r, 1)), SIMD2<Float>(100, 60)) < 2)
        #expect(try place(r, 2) == nil)
    }

    /// The way the app takes: everything through the scene, from other threads.
    @Test
    func sceneHandsOverWhatIsNew() throws {
        let device = try #require(MTLCreateSystemDefaultDevice()), r = try renderer(device), scene = r.scene
        let red = UInt32(0x0000FF)
        func copy(_ x: Float, ancestors: [UInt32]?) throws -> InstantGSSplatSnapshot {
            try snapshot(device, [(SIMD3<Float>(x, 0, 0), red)], ancestors: ancestors)
        }
        #expect(scene.canDraw)
        #expect(r.stage == .preparation)
        scene.receive(try copy(0, ancestors: nil))
        r.advance(by: 0.05)
        #expect(r.stage == .training)
        // While nothing is drawn only the last copy waits, and it is not taken for the next one of what is shown.
        scene.receive(try copy(0.2, ancestors: [0]))
        scene.receive(try copy(0.4, ancestors: [0]))
        let waiting = try #require(scene.take().splats).snapshot
        #expect(!waiting.continues && waiting.ancestors == nil)
        scene.receive(try copy(0.4, ancestors: [0]))
        let next = try #require(scene.take().splats)
        #expect(next.snapshot.continues && next.snapshot.ancestors != nil && next.seconds <= 3)

        let z = SIMD3<Float>(0, 0, 1), red3 = SIMD3<Float>(1, 0, 0)
        let mesh = TriangleMesh(positions: [Self.right, Self.up, .zero], normals: [z, z, z], colors: [red3, red3, red3], indices: [0, 1, 2])
        scene.receive(.started)
        scene.receive(.built(piece: mesh, end: 1, triangles: 1))
        scene.receive(.finished(mesh))
        let end = Date(timeIntervalSinceNow: 5)
        while r.mesh?.finishing != true, Date() < end { r.advance(by: 0.01) }
        #expect(r.stage == .mesh)
        #expect(scene.secondsToFinish > 2 && scene.secondsToFinish <= 3)
        for _ in 0...60 { r.advance(by: 0.05) }
        #expect(r.splats.count == 0)
        // The mesh making had to begin again.
        scene.receive(.started)
        while r.mesh?.finishing == true, Date() < end { r.advance(by: 0.01) }
        #expect(r.mesh?.hasSurface == false)
        #expect(scene.secondsToFinish == 0)
    }

    @Test
    func withoutRoomNothingIsTaken() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let room = Room(), scene = ProcessingScene(preparation: PreparationScene(), device: device) { room.left }
        #expect(!scene.canDraw)
        room.left = false
        scene.receive(try snapshot(device, [(.zero, 0)], ancestors: nil))
        #expect(scene.take().splats == nil)
        room.left = true
        scene.receive(try snapshot(device, [(.zero, 0)], ancestors: [0]))
        #expect(try #require(scene.take().splats).snapshot.continues == false)
    }
    private final class Room: @unchecked Sendable { var left = true }

    /// What a picture holds goes with its scene: the stages' closures hold it weakly.
    @Test
    func everythingIsFreed() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        var r: ProcessingRenderer? = try renderer(device)
        weak var scene = r?.scene, mesh: MeshScene?
        try autoreleasepool {
            r?.show(try snapshot(device, [(.zero, 0xFF)], ancestors: nil), within: 1)
            r?.receive(.started)
            r?.advance(by: 0.05)
            _ = r?.image(for: .init(viewport: SIMD2<Float>(64, 64), scale: 1))
            mesh = r?.mesh
            #expect(mesh != nil)
            r = nil
        }
        #expect(scene == nil && mesh == nil)
    }
}
