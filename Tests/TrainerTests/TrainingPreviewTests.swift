// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Testing
@testable import Trainer

@Test
func trainingPreviewWalksThroughViewsSpreadOverTheCapture() {
    // 120 views, 6 slots: one per 20 views, taken from the middle of each stretch.
    let picked = (0..<12).map { TrainingPreviewFrame.viewIndex(forPreview: $0, viewCount: 120) }
    #expect(picked == [10, 10, 30, 30, 50, 50, 70, 70, 90, 90, 110, 110])
    // Then it starts over.
    #expect(TrainingPreviewFrame.viewIndex(forPreview: 12, viewCount: 120) == 10)
    // Few views: one slot per view; a single view stays put; every index is in range.
    #expect((0..<8).map { TrainingPreviewFrame.viewIndex(forPreview: $0, viewCount: 2) } == [0, 0, 1, 1, 0, 0, 1, 1])
    #expect(TrainingPreviewFrame.viewIndex(forPreview: 5, viewCount: 1) == 0)
    for count in [2, 3, 7, 50, 301] {
        for n in 0..<40 {
            let i = TrainingPreviewFrame.viewIndex(forPreview: n, viewCount: count)
            #expect(i >= 0 && i < count)
        }
    }
}
