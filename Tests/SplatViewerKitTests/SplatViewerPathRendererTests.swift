// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

#if os(macOS)

import Foundation
import Metal
import simd
import Testing
@testable import SplatViewerKit

/// Looks down +Z of an OpenCV camera at (1, 2, 3) in a Y-up world, so the world is upside down in it.
private let camera = SplatViewerPathCamera(
    viewmat: [1, 0, 0, -1, 0, -1, 0, 2, 0, 0, -1, 3, 0, 0, 0, 1],
    intrinsics: [40, 50, 12, 20], width: 32, height: 24)

@Test
func pathCameraProjectsAsItsIntrinsicsDo() {
    let world = SIMD3<Float>(1.5, 2.2, 1)
    // OpenCV: x right, y down, z forward.
    let q = SIMD3<Float>(0.5, -0.2, 2)
    let expected = SIMD2<Float>(40 * q.x / q.z + 12, 50 * q.y / q.z + 20)
    for turn in [simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), SplatViewerFileAxes.halfTurnZ] {
        let clip = camera.projectionMatrix(near: 0.05, far: 1000) * camera.viewMatrix(sceneFromWorld: turn)
            * SIMD4(turn.act(world), 1)
        let ndc = SIMD3(clip.x, clip.y, clip.z) / clip.w
        let pixel = SIMD2((ndc.x + 1) / 2 * 32, (1 - ndc.y) / 2 * 24)
        #expect(simd_distance(pixel, expected) < 1e-3)
        #expect(ndc.z > 0 && ndc.z < 1)
    }
}

@Test
func pathPictureIsAveragedAndTurnedToRGBA() {
    // Two 2x2 blocks side by side: one flat, one of four values.
    let flat: [UInt8] = [10, 20, 30, 255]
    let row = flat + flat + [0, 0, 0, 255] + [4, 8, 100, 255]
    let row2 = flat + flat + [0, 0, 0, 255] + [4, 8, 101, 255]
    #expect(SplatViewerPathRenderer.averaged(bgra: row + row2, width: 4, height: 2, factor: 2)
        == [30, 20, 10, 255, 50, 4, 2, 255])
}

@Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil))
@MainActor
func pathRendererDrawsAMeshWhereItsCameraSeesIt() async throws {
    // A red triangle about the point the camera sees at pixel (12, 20) from 2 m, drawn on blue.
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("path-\(UUID().uuidString).obj")
    defer { try? FileManager.default.removeItem(at: url) }
    try """
        v 0.9 1.95 1 1 0 0
        v 1.1 1.95 1 1 0 0
        v 1 2.1 1 1 0 0
        f 1 2 3
        """.write(to: url, atomically: true, encoding: .utf8)
    let renderer = try SplatViewerPathRenderer()
    await #expect(throws: SplatViewerPathRenderer.PathError.self) { try await renderer.render(.mesh, camera: camera) }
    try renderer.loadMesh(url)
    let picture = try await renderer.render(.mesh, camera: camera, supersample: 2, background: SIMD3(0, 0, 1))
    #expect(picture.count == 32 * 24 * 4)
    func pixel(_ x: Int, _ y: Int) -> [UInt8] { Array(picture[((y * 32 + x) * 4)..<((y * 32 + x) * 4 + 4)]) }
    #expect(pixel(12, 19) == [255, 0, 0, 255])
    #expect(pixel(12, 4) == [0, 0, 255, 255] && pixel(25, 19) == [0, 0, 255, 255])
}

#endif
