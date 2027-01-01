// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The pose stage for captures whose photos hold few corners: a small object on a plain, glossy surface. There ORB finds
// a tenth of the usual corners, many consecutive photos share only a handful, and ARKit's own tracking drifts by
// centimeters, tens of pixels at such short distances. BA then drops the matches that disagree with the drifted
// poses instead of moving the cameras, and its small residual hides that photos sit pixels off each other, which
// blurs whatever is trained on them. Captures with enough corners never come here (`applies`).

import Foundation
import simd

extension CaptureBA {

    /// What `refine` does differently for a capture with few corners.
    public struct SparseFeatureParameters: Sendable {
        /// The capture has few corners when the median photo has fewer than this at the usual FAST threshold.
        public var maxMedianKeypoints = 300
        /// Photos with fewer corners are searched again at half the FAST threshold, and half again, ...
        public var minKeypointsPerFrame = 1000
        /// ... but not below this (3 grey levels of 255).
        public var lowestFASTThreshold: Float = 0.0125
        /// Outlier threshold (px) of the first refinement round, halved every round
        /// (`IterativeGeometricRefinement.Parameters.firstReprojectionThresholdPx`): the true matches between drifted
        /// photos start many pixels off, and the usual 2 px would drop them before the cameras have moved.
        public var firstReprojectionThresholdPx: Float = 32
        /// Loop closure candidates per photo, times the usual number (half the gap between them).
        public var loopCandidateFactor = 2
        /// Photos with fewer observations left after BA are left out: nothing holds their pose.
        public var minObservationsPerFrame = 30
        /// At most this share of the photos is left out, those with the fewest observations first.
        public var maxDroppedShare: Float = 0.2
        /// With fewer than this share of the photos held by `minObservationsPerFrame` observations, too little is left
        /// to build on and the capture is solved the usual way, with all its photos.
        public var minHeldShare: Float = 0.5

        public init() {}

        func applies(keypointCounts: [Int]) -> Bool {
            guard !keypointCounts.isEmpty else { return false }
            return keypointCounts.sorted()[keypointCounts.count / 2] < maxMedianKeypoints
        }

        /// The first of `start` / 2, `start` / 4, ... at which `count` (the corners found at a threshold) reaches
        /// `minKeypointsPerFrame`, else the last one not below `lowestFASTThreshold`.
        func loweredFASTThreshold(from start: Float, count: (Float) -> Int) -> Float {
            var threshold = start
            while threshold / 2 >= lowestFASTThreshold {
                threshold /= 2
                if count(threshold) >= minKeypointsPerFrame { break }
            }
            return threshold
        }

        /// Whether enough photos are held after BA (`minHeldShare`), given each one's observations.
        func holdsEnough(observationCounts: [Int]) -> Bool {
            let held = observationCounts.reduce(0) { $0 + ($1 >= minObservationsPerFrame ? 1 : 0) }
            return Float(held) >= minHeldShare * Float(observationCounts.count)
        }

        /// The photos to leave out, given each one's observations after BA. `kept` ones stay in any case.
        func weakFrames(observationCounts: [Int], kept: Set<Int> = []) -> Set<Int> {
            let weak = observationCounts.indices
                .filter { observationCounts[$0] < minObservationsPerFrame && !kept.contains($0) }
                .sorted { (observationCounts[$0], $0) < (observationCounts[$1], $1) }
            return Set(weak.prefix(Int(maxDroppedShare * Float(observationCounts.count))))
        }
    }

    /// The parameters the CLI's `BA_SPARSE` asks for: the app's if it is unset, nil (every capture solved the usual
    /// way) for 0 or off, and for `all` those that apply to every capture.
    public static func sparseFeatures(setting: String?) -> SparseFeatureParameters? {
        let setting = setting?.lowercased()
        if let setting, ["0", "off", "no", "false"].contains(setting) { return nil }
        var parameters = SparseFeatureParameters()
        if setting == "all" { parameters.maxMedianKeypoints = .max }
        return parameters
    }

    /// Joins two-view matches that share a keypoint into tracks over three or more photos. Two-view points say
    /// nothing about the length of one baseline relative to the next; a point seen from three photos does. A track with two keypoints in
    /// one photo holds a wrong match somewhere, so its matches stay two-view points.
    /// - Returns: the tracks (observations by frame), and the indices of the matches that are in none.
    static func mergedTracks(
        matches: [(a: TrackObservation, b: TrackObservation)]
    ) -> (tracks: [[TrackObservation]], unmerged: [Int]) {
        var ids: [SIMD3<Float>: Int] = [:]   // (frame, pixel) → node
        var nodes: [TrackObservation] = [], parent: [Int] = []
        func node(_ o: TrackObservation) -> Int {
            let key = SIMD3<Float>(Float(o.frame), o.pixel.x, o.pixel.y)
            if let i = ids[key] { return i }
            ids[key] = nodes.count
            nodes.append(o)
            parent.append(parent.count)
            return nodes.count - 1
        }
        func root(_ i: Int) -> Int {
            var r = i
            while parent[r] != r { parent[r] = parent[parent[r]]; r = parent[r] }
            return r
        }
        let ends = matches.map { m in
            let a = node(m.a), b = node(m.b)
            parent[root(a)] = root(b)
            return a
        }
        var members: [Int: [Int]] = [:]
        for i in nodes.indices { members[root(i), default: []].append(i) }
        let merged = members.filter { $0.value.count >= 3 && Set($0.value.map { nodes[$0].frame }).count == $0.value.count }
        return (merged.keys.sorted().map { merged[$0]!.map { nodes[$0] }.sorted { $0.frame < $1.frame } },
                matches.indices.filter { merged[root(ends[$0])] == nil })
    }
}
