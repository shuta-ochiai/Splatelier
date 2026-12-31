// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// How a splats file wants its splats filtered on screen. The InstantGS port trains with another
// rasterizer than Splatelier's renderer (a narrower 2D filter that keeps each splat's light, and its own alpha
// cutoff) and records it in a header comment of the PLY (Trainer's
// `InstantGSRendererConventions.plyComment`). The viewer draws such a file with those settings, so it
// looks as trained. Every other file (models of the app's earlier trainer, PLYs from elsewhere or from before the
// comment, .spz, .splat) has no such comment and keeps the viewer's filter, as does one whose comment
// can't be read.
//
// InstantGS also composites its splats in the order of view depth, so the viewer sorts such a file that
// way (`SplatRenderer.sortsByViewDepth`) instead of by distance.
//
// The comment's near plane is not used: it says which splats training skipped around its own cameras,
// and the viewer's camera gets closer than that.

import Foundation
import MetalSplatter

public enum SplatViewerFileFilter {
    /// What the comment of an InstantGS model starts with, up to the settings.
    private static let commentStart = "comment splatelier: trained by InstantGS"

    /// What the comment of a model with the tone finish starts with (Trainer's `ToneFinish.plyComment`).
    private static let toneStart = "comment splatelier: tone finish applied; "

    /// What the comment of a model without its haze splats starts with (Trainer's `HazeSplats.plyComment`).
    private static let hazeStart = "comment splatelier: haze splats removed: "

    /// The filter for the splats at `url`.
    public static func filter(forSplatsAt url: URL?) -> SplatScreenFilter {
        filter(comment: comment(forSplatsAt: url))
    }

    /// The header lines at `url` that a copy of the splats has to keep: the one with the settings, the one that
    /// says the tone finish is in the colours, and the one that says its haze splats are gone.
    static func keptComments(forSplatsAt url: URL?) -> [String] {
        guard let url, url.pathExtension.lowercased() == "ply",
              let header = SplatViewerFileAxes.header(of: url) else { return [] }
        return [commentStart, toneStart, hazeStart].compactMap { line(startingWith: $0, inHeader: header) }
    }

    /// The header line at `url` with the settings. nil when there is none.
    static func comment(forSplatsAt url: URL?) -> String? {
        guard let url, url.pathExtension.lowercased() == "ply" else { return nil }
        return SplatViewerFileAxes.header(of: url).flatMap(comment(inHeader:))
    }

    static func comment(inHeader header: String) -> String? { line(startingWith: commentStart, inHeader: header) }

    private static func line(startingWith start: String, inHeader header: String) -> String? {
        header.split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .first { $0.hasPrefix(start) }
    }

    /// The filter the comment asks for.
    static func filter(comment: String?) -> SplatScreenFilter {
        guard let line = comment,
              let variance = number(after: "2D filter variance ", in: line), variance > 0, variance <= 1,
              var minAlpha = number(after: "alpha cutoff ", in: line), minAlpha >= 0, minAlpha < 0.5
        else { return .standard }
        // A cutoff for large splats only names the small ones' after it. It is the lower one, which
        // hides nothing that was trained.
        if let others = number(after: "others ", in: line) { minAlpha = min(minAlpha, max(0, others)) }
        return SplatScreenFilter(variance: variance, compensatesOpacity: true, minAlpha: minAlpha)
    }

    /// The number after `label`, written as a decimal or as a fraction (1/256).
    private static func number(after label: String, in line: String) -> Float? {
        guard let range = line.range(of: label) else { return nil }
        let parts = line[range.upperBound...].prefix { "0123456789./e-".contains($0) }
            .split(separator: "/", omittingEmptySubsequences: false).map { Float($0) }
        switch parts.count {
        case 1: return parts[0]
        case 2:
            guard let a = parts[0], let b = parts[1], b > 0 else { return nil }
            return a / b
        default: return nil
        }
    }
}
