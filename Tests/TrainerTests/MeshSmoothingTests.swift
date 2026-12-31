// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import Testing
@testable import Trainer

/// `gridMesh` shaped as z = height(x, y) plus deterministic noise of ± `noise`.
private func noisyGrid(n: Int, noise: Float, height: (Float, Float) -> Float) -> TriangleMesh {
    var state: UInt32 = 12345
    func random() -> Float {
        state = state &* 1_664_525 &+ 1_013_904_223
        return Float(state >> 8) / Float(1 << 24) * 2 - 1
    }
    return gridMesh(n: n, height: { height($0, $1) + noise * random() })
}

private func rmsError(_ mesh: TriangleMesh, interiorOf n: Int, _ height: (Float, Float) -> Float) -> Float {
    var se: Float = 0
    var count = 0
    for (i, p) in mesh.positions.enumerated() {
        let (x, y) = (i % (n + 1), i / (n + 1))
        guard x > 0, y > 0, x < n, y < n else { continue }
        let d = p.z - height(p.x, p.y)
        se += d * d
        count += 1
    }
    return (se / Float(count)).squareRoot()
}

/// Noise on a flat surface averages out; no vertex moves farther than allowed and the outline
/// stays where it was.
@Test
func smoothingFlattensNoiseOnAPlane() {
    let flat: (Float, Float) -> Float = { _, _ in 0 }
    let mesh = noisyGrid(n: 40, noise: 0.001, height: flat)
    let out = mesh.smoothed(.init(spatialSigma: 0.01, maxDisplacement: 0.002))
    #expect(rmsError(out, interiorOf: 40, flat) < 0.4 * rmsError(mesh, interiorOf: 40, flat))
    #expect(zip(mesh.positions, out.positions).allSatisfy { (($0 - $1) * ($0 - $1)).sum() <= 0.002 * 0.002 + 1e-9 })
    #expect(out.positions[0] == mesh.positions[0] && out.positions[40] == mesh.positions[40])
}

/// A ridge between two faces at 90° stays sharp while the noise on both faces goes down.
@Test
func smoothingKeepsCreases() {
    let roof: (Float, Float) -> Float = { x, _ in 0.2 - abs(x - 0.2) }
    let mesh = noisyGrid(n: 40, noise: 0.001, height: roof)
    let out = mesh.smoothed(.init(spatialSigma: 0.01, maxDisplacement: 0.003))
    #expect(rmsError(out, interiorOf: 40, roof) < 0.6 * rmsError(mesh, interiorOf: 40, roof))
    // The ridge (x = 0.2) keeps its height within the noise level.
    let ridge = out.positions.enumerated().filter { $0.offset % 41 == 20 && $0.offset / 41 > 2 && $0.offset / 41 < 38 }
    let meanHeight = ridge.map { $0.element.z }.reduce(0, +) / Float(ridge.count)
    #expect(abs(meanHeight - 0.2) < 0.001, "ridge at \(meanHeight)")
}
