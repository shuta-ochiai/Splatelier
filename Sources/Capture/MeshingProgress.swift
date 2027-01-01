// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// What the mesh making tells a display (MeshScene) as it goes: small parts of its own data. Nothing is computed for it
// without an observer, and the mesh does not depend on it.

import Foundation
import simd
import Trainer

public enum MeshingEvent: Sendable {
    /// From the beginning: the first event, and again when the system aborted the GPU's work (GPUStage).
    case started
    /// Points of the surface measured from a view (row-major world→camera).
    case measured(viewmat: [Float], points: [PreparationPoint])
    /// The triangles of the next slab, coarser; the surface is done up to the height `end` along z
    /// (`greatestFiniteMagnitude`: all of it).
    case built(piece: TriangleMesh, end: Float, triangles: Int)
    /// The mesh cleaned and simplified.
    case finished(TriangleMesh)
}

/// Hands the events to an observer, which is called on the meshing thread and must return at once.
public final class MeshingReporter {
    private let send: (MeshingEvent) -> Void
    /// The part of the world the display shows: a cube of half edge `reach` around `center`.
    private let center: SIMD3<Float>, reach: Float, cell: Float
    /// Time spent for the display (s), without the observer's.
    public private(set) var seconds = 0.0
    private var coarsener: MeshCoarsener
    /// `cells`: cubes of the coarse copy across the subject, of the same size in what is shown around it: in larger ones the
    /// edges of the triangles would stand out.
    static let pointsPerView = 700, cells: Float = 220

    /// `subject`: center and radius of what the display shows, `range`: how far around it (`PreparationScene`).
    public init(subject: SIMD4<Float>, range: Float = 1, send: @escaping (MeshingEvent) -> Void) {
        (center, reach, self.send) = (SIMD3<Float>(subject.x, subject.y, subject.z), MeshScene.far * range * subject.w, send)
        cell = 2 * MeshScene.far * subject.w / Self.cells
        coarsener = MeshCoarsener(cell: cell, center: center, reach: reach)
    }

    func started() {
        coarsener = MeshCoarsener(cell: cell, center: center, reach: reach)
        send(.started)
    }

    private func timed(_ event: () -> MeshingEvent) {
        let start = Date(), e = event()
        seconds += Date().timeIntervalSince(start)
        send(e)
    }

    func measured(_ v: CostVolumeMVS.DepthView) {
        timed {
            let points = PreparationReporter.points(v, at: PreparationReporter.samples(v, count: Self.pointsPerView))
            return .measured(viewmat: v.viewmat, points: points.filter { simd_distance($0.position, center) < reach })
        }
    }

    func built(_ builder: MarchingCubes.SlabMeshBuilder, end: Float) {
        timed { .built(piece: coarsener.add(builder, end: end), end: end, triangles: builder.triangleCount) }
    }

    func finished(_ mesh: TriangleMesh) { send(.finished(mesh)) }
}
