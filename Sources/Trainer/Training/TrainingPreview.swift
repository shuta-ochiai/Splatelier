// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation

/// A small picture of what the model looks like right now, for the app to show while it trains.
public struct TrainingPreviewFrame: Sendable {
    public let width: Int
    public let height: Int
    /// Row-major RGBA8, alpha 255.
    public let rgba: [UInt8]
    /// Row-major world→camera of the view it is drawn from (OpenCV), so the app can turn the
    /// picture (in sensor orientation) upright.
    public let viewmat: [Float]

    /// Seconds between two previews (the first one comes with the first step).
    public static let interval: TimeInterval = 3

    /// Which of the training views the `n`th preview (from 0) is drawn from. It walks through up to
    /// six views spread over the capture, and stays on each for two previews, so the picture is
    /// seen to sharpen before the angle changes.
    static func viewIndex(forPreview n: Int, viewCount: Int) -> Int {
        guard viewCount > 1 else { return 0 }
        let slots = Swift.min(6, viewCount)
        let slot = (n / 2) % slots
        return Swift.min(viewCount - 1, slot * viewCount / slots + viewCount / (2 * slots))
    }
}
