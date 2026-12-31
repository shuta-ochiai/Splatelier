// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Testing
@testable import Trainer

@Test func photometricGainsStartAtOne() {
    let gains = PhotometricGains(viewCount: 4)
    for i in 0..<4 {
        let g = gains.gain(view: i)
        #expect(g == SIMD3<Float>(1, 1, 1))
    }
}

/// A fit moves the gain part of the way to `Σxt / Σx²`, the mean log gain over the views stays 0,
/// and the gain stays inside the bound.
@Test func photometricGainsFitMovesTowardsLeastSquaresGain() {
    let config = PhotometricGainConfig(startFraction: 0, rate: 1, maxLogGain: 0.7)
    let gains = PhotometricGains(viewCount: 2, config: config)
    // Exact fit for view 1: the image is the render × (2, 1, 0.5).
    gains.fit(view: 1, crossSum: SIMD3(2, 1, 0.5), squareSum: SIMD3(1, 1, 1))
    let g0 = gains.gain(view: 0), g1 = gains.gain(view: 1)
    // The mean removal splits the difference between the two views, so only the ratio is known.
    // log 2 = 0.693 is inside the bound.
    #expect(abs(g1.x / g0.x - 2) < 1e-3)
    #expect(abs(g1.y / g0.y - 1) < 1e-3)
    #expect(abs(g1.z / g0.z - 0.5) < 1e-3)
    for c in 0..<3 { #expect(abs(gains.logGain(view: 0)[c] + gains.logGain(view: 1)[c]) < 1e-5) }

    // A gain far from 1 is cut at the bound; a channel without any render says nothing.
    let bounded = PhotometricGains(viewCount: 1, config: config)
    bounded.fit(view: 0, crossSum: SIMD3(100, 0, 1), squareSum: SIMD3(1, 0, 1))
    #expect(bounded.logGains[0] <= 0.7 + 1e-6)
    #expect(bounded.logGains[1] == 0)
}
