// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

#if os(iOS) || os(macOS)
import simd
import Testing
@testable import SplatViewerKit

/// A capture PLY: turned 180° about Z from its Y-up world.
private let file = simd_quatf(ix: 0, iy: 0, iz: 1, r: 0)

@Test func northIsUpWhenTheViewFacesNorth() throws {
    let a = try #require(SplatViewerLocation.northAngle(
        headingDegrees: 0, fileRotation: file, viewRotation: file, azimuth: 0))
    #expect(abs(a) < 1e-3)
}

@Test func compassFollowsTheHeadingAndTheOrbit() throws {
    // -Z points east, so a view along it has north on the left.
    let east = try #require(SplatViewerLocation.northAngle(
        headingDegrees: 90, fileRotation: file, viewRotation: file, azimuth: 0))
    #expect(abs(east + 90) < 1e-3)
    // -Z points north and the orbit has turned to look east.
    let turned = try #require(SplatViewerLocation.northAngle(
        headingDegrees: 0, fileRotation: file, viewRotation: file, azimuth: .pi / 2))
    #expect(abs(turned + 90) < 1e-3)
}

@Test func compassHidesWhenNorthPointsUp() {
    let onItsSide = simd_quatf(angle: .pi / 2, axis: SIMD3<Float>(1, 0, 0)) * file
    #expect(SplatViewerLocation.northAngle(
        headingDegrees: 0, fileRotation: file, viewRotation: onItsSide, azimuth: 0) == nil)
}
#endif
