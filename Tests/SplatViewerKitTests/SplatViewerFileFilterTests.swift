// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// A PLY trained by InstantGS is drawn with the filter its header records; every other file keeps the
// viewer's.

import Foundation
import MetalSplatter
import SplatIO
import Testing
import Trainer
import simd
@testable import SplatViewerKit

private func filter(_ comments: [String]) -> SplatScreenFilter {
    let header = (["ply", "format binary_little_endian 1.0"] + comments
        + ["element vertex 0", "property float x"]).joined(separator: "\n") + "\n"
    return SplatViewerFileFilter.filter(comment: SplatViewerFileFilter.comment(inHeader: header))
}

private func instantGS(minAlpha: Float) -> SplatScreenFilter {
    SplatScreenFilter(variance: InstantGSRendererConventions.filterVariance, compensatesOpacity: true, minAlpha: minAlpha)
}

@Test
func instantGSCommentsSetTheFilter() {
    typealias Conventions = InstantGSRendererConventions
    #expect(filter([PLYWriter.versionComment, PLYAxes.turnedComment, Conventions.plyComment])
        == instantGS(minAlpha: Conventions.minAlpha))
    #expect(filter([Conventions.plyComment(nearPlane: 0.01)]) == instantGS(minAlpha: 1.0 / 256))
    // Files of earlier app variants, which could cut at another alpha.
    let start = "comment splatelier: trained by InstantGS, app variant (experimental); its rasterizer: "
        + "2D filter variance 0.1, near 0.01, alpha cutoff "
    #expect(filter([start + "4/255, alpha clamp 255/256"]) == instantGS(minAlpha: 4.0 / 255))
    #expect(filter([start + "0.02, alpha clamp 255/256"]) == instantGS(minAlpha: 0.02))
    // Only the large splats are cut at 4/255: the small ones' cutoff holds for all.
    #expect(filter([start + "4/255 (splats above σ 12.0 px at width 1080; others 1/256), alpha clamp 255/256"])
        == instantGS(minAlpha: 1.0 / 256))
}

@Test
func otherFilesKeepTheStandardFilter() throws {
    #expect(SplatScreenFilter.standard == SplatScreenFilter(variance: 0.3, compensatesOpacity: false, minAlpha: 0))
    #expect(filter([]) == .standard)
    #expect(filter([PLYWriter.versionComment, PLYAxes.turnedComment]) == .standard)
    #expect(filter(["comment made elsewhere, 2D filter variance 0.1, alpha cutoff 1/256"]) == .standard)
    // Settings that can't be read.
    let start = "comment splatelier: trained by InstantGS (experimental); its rasterizer: "
    #expect(filter([start]) == .standard)
    #expect(filter([start + "2D filter variance 0.1"]) == .standard)
    #expect(filter([start + "2D filter variance x, alpha cutoff 1/256"]) == .standard)
    #expect(filter([start + "2D filter variance 0, alpha cutoff 1/256"]) == .standard)
    #expect(filter([start + "2D filter variance 0.1, alpha cutoff 1/0"]) == .standard)
    #expect(filter([start + "2D filter variance 0.1, alpha cutoff 1/"]) == .standard)
    #expect(SplatViewerFileFilter.filter(forSplatsAt: nil) == .standard)
    #expect(SplatViewerFileFilter.filter(forSplatsAt: URL(fileURLWithPath: "/nowhere/x.ply")) == .standard)
    #expect(SplatViewerFileFilter.filter(forSplatsAt: URL(fileURLWithPath: "/nowhere/x.spz")) == .standard)
}

/// An edited copy keeps the comments, so it looks the same when it is opened again and still says that the tone
/// finish is in its colours; without them it is written as before.
@Test
func editedPLYKeepsTheFilter() async throws {
    let points = (0..<3).map { splat(SIMD3(Float($0), 0, 0), color: .sphericalHarmonicFloat([SIMD3(repeating: 0.1)])) }
    let comment = InstantGSRendererConventions.plyComment(nearPlane: 0.01)
    let tone = ToneFinish(black: 0.05, white: 1, pivot: 0.546, slope: 1.133)
    let haze = HazeSplats.plyComment(removed: 12)
    let source = FileManager.default.temporaryDirectory.appendingPathComponent("filter-\(UUID().uuidString).ply")
    defer { try? FileManager.default.removeItem(at: source) }
    let header = ["ply", PLYWriter.versionComment, comment, tone.plyComment, haze, "end_header"].joined(separator: "\n")
    try Data((header + "\n").utf8).write(to: source)
    let comments = SplatViewerFileFilter.keptComments(forSplatsAt: source)
    #expect(comments == [comment, tone.plyComment, haze])
    let kept = try await writeEditedPLY(points, name: "filter-\(UUID().uuidString)", comments: comments)
    defer { try? FileManager.default.removeItem(at: kept) }
    #expect(SplatViewerFileFilter.filter(forSplatsAt: kept) == instantGS(minAlpha: 1.0 / 256))
    #expect(PLYAxes.header(of: kept).flatMap(ToneFinish.init(plyHeader:)) == tone)
    #expect(try await AutodetectSceneReader(kept).readAll().map(\.position) == points.map(\.position))

    let plain = try await writeEditedPLY(points, name: "filter-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: plain) }
    #expect(SplatViewerFileFilter.filter(forSplatsAt: plain) == .standard)
    #expect(SplatViewerFileAxes.header(of: plain)?.contains("comment") == false)
}
