// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Testing
@testable import Capture

/// Training view cap: 0.4 view/frame, at least 120.
@Test
func recommendedTrainingViewCapScalesWithFrameCount() {
    #expect([0, 100, 300, 450, 600].map { CaptureTraining.recommendedTrainingViewCap(frameCount: $0) } == [120, 120, 120, 180, 240])
}
