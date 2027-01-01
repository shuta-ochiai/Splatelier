// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import MLX
import Testing
@testable import Trainer

private func makeCamerasBin() -> Data {
    var w = BinaryWriter()
    w.writeUInt64(1)            // num_cameras
    w.writeUInt32(1)           // camera_id
    w.writeInt32(1)            // model_id = PINHOLE
    w.writeUInt64(640)         // width
    w.writeUInt64(480)         // height
    w.writeFloat64(500.0)      // fx
    w.writeFloat64(510.0)      // fy
    w.writeFloat64(320.0)      // cx
    w.writeFloat64(240.0)      // cy
    return w.data
}

private func makeImagesBin() -> Data {
    var w = BinaryWriter()
    w.writeUInt64(2)            // num_images

    // Image 1: identity rotation, translation (0, 0, 5)
    w.writeUInt32(1)
    w.writeFloat64(1.0); w.writeFloat64(0.0); w.writeFloat64(0.0); w.writeFloat64(0.0)  // qvec
    w.writeFloat64(0.0); w.writeFloat64(0.0); w.writeFloat64(5.0)                       // tvec
    w.writeUInt32(1)            // camera_id
    w.writeCString("img_001.png")
    w.writeUInt64(2)            // num_points2D
    w.writeFloat64(100.0); w.writeFloat64(200.0); w.writeUInt64(1)
    w.writeFloat64(150.0); w.writeFloat64(250.0); w.writeUInt64(2)

    // Image 2: a third of a turn about (1, 1, 1), which takes x to y to z, and translation (1, 2, 6)
    w.writeUInt32(2)
    for _ in 0..<4 { w.writeFloat64(0.5) }  // qvec
    w.writeFloat64(1.0); w.writeFloat64(2.0); w.writeFloat64(6.0)
    w.writeUInt32(1)
    w.writeCString("img_000.png")   // sorts before img_001 (checks ordering)
    w.writeUInt64(0)            // num_points2D

    return w.data
}

private func makePoints3DBin() -> Data {
    var w = BinaryWriter()
    w.writeUInt64(3)           // num_points

    // Point 1
    w.writeUInt64(1)
    w.writeFloat64(0.5); w.writeFloat64(-0.5); w.writeFloat64(2.0)
    w.writeUInt8(255); w.writeUInt8(0); w.writeUInt8(0)
    w.writeFloat64(0.3)        // error
    w.writeUInt64(1)           // track length
    w.writeUInt32(1); w.writeUInt32(0)

    // Point 2
    w.writeUInt64(2)
    w.writeFloat64(-1.0); w.writeFloat64(1.0); w.writeFloat64(3.0)
    w.writeUInt8(0); w.writeUInt8(255); w.writeUInt8(0)
    w.writeFloat64(0.2)
    w.writeUInt64(0)           // track length

    // Point 3
    w.writeUInt64(3)
    w.writeFloat64(0.0); w.writeFloat64(0.0); w.writeFloat64(4.0)
    w.writeUInt8(0); w.writeUInt8(0); w.writeUInt8(128)
    w.writeFloat64(0.1)
    w.writeUInt64(2)
    w.writeUInt32(1); w.writeUInt32(1)
    w.writeUInt32(2); w.writeUInt32(0)

    return w.data
}

/// Writes the reconstruction to `subdirectory` of a new directory and returns that directory.
private func writeFixture(in subdirectory: String = "") throws -> URL {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("colmap_test_\(UUID().uuidString)")
    let dir = root.appendingPathComponent(subdirectory)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    try makeCamerasBin().write(to: dir.appendingPathComponent("cameras.bin"))
    try makeImagesBin().write(to: dir.appendingPathComponent("images.bin"))
    try makePoints3DBin().write(to: dir.appendingPathComponent("points3D.bin"))
    return root
}

@Test
func colmapLoaderParsesCamerasImagesPoints() throws {
    let dir = try writeFixture()
    defer { try? FileManager.default.removeItem(at: dir) }

    let scene = try ColmapLoader.load(directory: dir)

    // Sorted by image name.
    #expect(scene.cameras.count == 2)
    #expect(scene.cameras[0].imageName == "img_000.png")
    #expect(scene.cameras[1].imageName == "img_001.png")

    func expectClose(_ got: [Float], _ expected: [Float]) {
        #expect(got.count == expected.count && zip(got, expected).allSatisfy { abs($0 - $1) < 1e-5 }, "\(got)")
    }
    // img_001: identity rotation + tvec (0,0,5), PINHOLE.
    let cam1 = scene.cameras[1]
    #expect([cam1.fx, cam1.fy, cam1.cx, cam1.cy] == [500, 510, 320, 240])
    #expect(cam1.width == 640 && cam1.height == 480)
    expectClose(cam1.viewmat, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 5, 0, 0, 0, 1])
    // img_000: qvec=(½,½,½,½) → R = [[0,0,1],[1,0,0],[0,1,0]], tvec = (1,2,6).
    expectClose(scene.cameras[0].viewmat, [0, 0, 1, 1, 1, 0, 0, 2, 0, 1, 0, 6, 0, 0, 0, 1])

    #expect(scene.pointPositions.shape == [3, 3])
    expectClose(scene.pointPositions.asArray(Float.self), [0.5, -0.5, 2, -1, 1, 3, 0, 0, 4])
    expectClose(scene.pointColors.asArray(Float.self), [1, 0, 0, 0, 1, 0, 0, 0, 128.0 / 255])
}

/// Finds the bins under <dir>/sparse/0/ automatically, and reports a directory without them.
@Test
func colmapLoaderFindsSparseSubdirectory() throws {
    let root = try writeFixture(in: "sparse/0")
    defer { try? FileManager.default.removeItem(at: root) }
    #expect(try ColmapLoader.load(directory: root).cameras.count == 2)
    #expect(throws: ColmapLoader.Error.self) {
        _ = try ColmapLoader.load(directory: root.appendingPathComponent("sparse"))
    }
}
