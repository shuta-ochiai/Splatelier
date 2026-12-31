// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Testing
@testable import Trainer

/// A narrow bar in front of a wall is thin; a wide box, the wall and a bar in front of nothing are not.
@Test
func thinStructuresFindNarrowPartsInFrontOfTheirBackground() {
    let w = 64, h = 32, radius = 6
    var depth = [Float](repeating: 2.0, count: w * h)
    for y in 0 ..< h {
        for x in 5 ..< 26 { depth[y * w + x] = 1.5 }      // a box 21 pixels wide: wider than 2 · radius
        for x in 40 ..< 43 { depth[y * w + x] = 1.5 }     // a bar 3 pixels wide
        for x in 52 ..< 64 { depth[y * w + x] = 0 }       // no depth
        depth[y * w + 57] = 1.5                           // a bar with no depth on either side
    }
    let thin = Set(ThinStructures.pixels(depth: depth, width: w, height: h, radius: radius))
    let bar = Set((0 ..< h).flatMap { y in (40 ..< 43).map { y * w + $0 } })
    #expect(thin == bar)
    // A step of less than the margin is not a thin part.
    let shallow = depth.map { $0 == 1.5 ? Float(1.95) : $0 }
    #expect(ThinStructures.pixels(depth: shallow, width: w, height: h, radius: radius).isEmpty)
    // A horizontal bar is found along the columns.
    var rows = [Float](repeating: 2.0, count: w * h)
    for x in 0 ..< w { rows[10 * w + x] = 1.2; rows[11 * w + x] = 1.2 }
    let found = Set(ThinStructures.pixels(depth: rows, width: w, height: h, radius: radius))
    #expect(found == Set((0 ..< w).flatMap { x in [10 * w + x, 11 * w + x] }))
}
