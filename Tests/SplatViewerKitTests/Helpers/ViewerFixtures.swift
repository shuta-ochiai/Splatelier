// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import Metal
import SplatIO
import Testing
import simd
@testable import SplatViewerKit

/// Runs `body` with a new folder and deletes it afterwards.
func withTemporaryDirectory(_ body: (URL) throws -> Void) throws {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("viewer-tests-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }
    try body(dir)
}

func splat(
    _ position: SIMD3<Float> = .zero, color: SplatPoint.Color = .sRGBUInt8(SIMD3(128, 128, 128)),
    opacity: Float = 0.5, scale: SIMD3<Float> = SIMD3(repeating: 0.01),
    rotation: simd_quatf = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
) -> SplatPoint {
    SplatPoint(
        position: position, color: color, opacity: .linearFloat(opacity), scale: .linearFloat(scale), rotation: rotation)
}

func rayGeometry(_ positions: [Float], _ indices: [UInt32]) throws -> MeshRayGeometry {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let p = try #require(device.makeBuffer(bytes: positions, length: positions.count * 4, options: .storageModeShared))
    let i = try #require(device.makeBuffer(bytes: indices, length: indices.count * 4, options: .storageModeShared))
    return MeshRayGeometry(positions: p, indices: i, triangleCount: indices.count / 3)
}

/// The photo a capture's preview is made from, looking down and to the side, in the capture's world.
enum PreviewPhoto {
    /// Row-major world→camera (OpenCV, +Z forward).
    static let viewmat: [Float] = [
        0.9786774, -0.0004100761, -0.2054106, -0.64733285,
        0.10346492, -0.862895, 0.4946805, 0.35901976,
        -0.17745036, -0.5053845, -0.8444519, -1.6583405,
        0, 0, 0, 1,
    ]
    static let eye = SIMD3<Float>((0..<3).map { k in
        -(viewmat[k] * viewmat[3] + viewmat[4 + k] * viewmat[7] + viewmat[8 + k] * viewmat[11])
    })
    static let forward = simd_normalize(SIMD3<Float>(viewmat[8], viewmat[9], viewmat[10]))

    /// Writes the `.preview.json` the trainer leaves beside `file`.
    static func writeMetadata(beside file: URL, viewmat: [Float] = viewmat) throws {
        let json = """
            {"version":1,"width":1080,"height":810,"viewmat":\(viewmat),"intrinsics":[757.8,757.8,540,405]}
            """
        let url = file.deletingPathExtension().appendingPathExtension("preview.json")
        try json.write(to: url, atomically: true, encoding: .utf8)
    }
}
