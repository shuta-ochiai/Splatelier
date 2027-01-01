// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// What the capture looked at, from its cameras, and where the orbit turns when the viewer opens.

import Foundation
import Metal
import MetalSplatter
import SplatIO
import Testing
import simd
@testable import SplatViewerKit

/// A ball at the origin in front of a wall far behind it in every direction.
private let ballRadius: Float = 0.3
private let wallDistance: Float = 20

/// Distance along the ray to the ball, or to the wall when the ray misses it.
private let ballBeforeWall: SplatViewerSubject.SurfaceDepth = { origin, direction in
    let b = simd_dot(origin, direction)
    let c = simd_length_squared(origin) - ballRadius * ballRadius
    let discriminant = b * b - c
    if discriminant >= 0 {
        let t = -b - discriminant.squareRoot()
        if t > 0 { return t }
    }
    return wallDistance
}

/// Cameras on a ring around the ball, a little above it, looking at it. Every `pastEvery`-th one
/// looks past the ball instead.
private func ring(count: Int = 60, pastEvery: Int? = nil) -> [SplatViewerCaptureCameras.Camera] {
    (0..<count).map { k in
        let angle = 2 * Float.pi * Float(k) / Float(count)
        let eye = SIMD3<Float>(2 * cos(angle), 0.5, 2 * sin(angle))
        var target = SIMD3<Float>.zero
        if let pastEvery, k % pastEvery == 0 { target = SIMD3(0, 1.5, 0) }
        return .init(eye: eye, forward: simd_normalize(target - eye))
    }
}

/// The subject is where the cameras looked, also when some of them looked past it at something far.
@Test
func subjectIsWhatTheCamerasLookedAt() throws {
    for pastEvery in [nil, 6] as [Int?] {
        let subject = try #require(
            SplatViewerSubject.estimate(cameras: ring(pastEvery: pastEvery), surfaceDepth: ballBeforeWall))
        #expect(simd_length(subject.center) < ballRadius)
        #expect(subject.reach < 2 * ballRadius)
        // From the ring to the near side of the ball.
        #expect(abs(subject.viewingDistance - (SIMD3<Float>(2, 0.5, 0).length - ballRadius)) < 0.05)
    }
}

/// No subject from cameras that see nothing, or from none.
@Test
func subjectNeedsCamerasThatSeeTheScene() {
    #expect(SplatViewerSubject.estimate(cameras: [], surfaceDepth: ballBeforeWall) == nil)
    #expect(SplatViewerSubject.estimate(cameras: ring(), surfaceDepth: { _, _ in nil }) == nil)
}

/// The orbit turns about the surface in the middle of the opening view.
@Test
func openingPivotIsTheSurfaceInTheMiddleOfTheView() throws {
    let subject = try #require(SplatViewerSubject.estimate(cameras: ring(), surfaceDepth: ballBeforeWall))
    let eye = SIMD3<Float>(1.2, 0.9, -0.4)
    let forward = simd_normalize(-eye)
    let distance = try #require(SplatViewerSubject.openingPivotDistance(
        eye: eye, forward: forward, subject: subject, surfaceDepth: ballBeforeWall))
    #expect(abs(distance - (simd_length(eye) - ballRadius)) < 1e-3)
    // The same without the capture's cameras.
    let alone = try #require(SplatViewerSubject.openingPivotDistance(
        eye: eye, forward: forward, subject: nil, surfaceDepth: ballBeforeWall))
    #expect(abs(alone - distance) < 1e-6)
}

/// A view whose middle looks past the subject turns about where its axis comes nearest the
/// subject, not about the far thing behind; one that looks away from it, at the capture's usual
/// viewing distance.
@Test
func openingPivotStaysWithTheSubjectWhenTheViewLooksPastIt() throws {
    let subject = try #require(SplatViewerSubject.estimate(cameras: ring(), surfaceDepth: ballBeforeWall))
    let eye = SIMD3<Float>(0, 0.2, 2)
    // Past the ball's side: the middle of the view sees the wall.
    let past = simd_normalize(SIMD3<Float>(0.6, 0, 0) - eye)
    let seen = try #require(
        SplatViewerSubject.centralSurfaceDepth(eye: eye, forward: past, surfaceDepth: ballBeforeWall))
    #expect(abs(seen - wallDistance) < 1e-3)
    let distance = try #require(SplatViewerSubject.openingPivotDistance(
        eye: eye, forward: past, subject: subject, surfaceDepth: ballBeforeWall))
    #expect(abs(distance - simd_dot(subject.center - eye, past)) < 1e-4)
    #expect(distance < 2.5)

    let away = SIMD3<Float>(0, 0, 1)
    let behind = try #require(SplatViewerSubject.openingPivotDistance(
        eye: eye, forward: away, subject: subject, surfaceDepth: ballBeforeWall))
    #expect(behind == subject.viewingDistance)
}

/// Without cameras and without a surface in the middle of the view there is nothing to say.
@Test
func openingPivotIsUnknownWithoutCamerasAndSurface() {
    #expect(SplatViewerSubject.openingPivotDistance(
        eye: .zero, forward: SIMD3(0, 0, -1), subject: nil, surfaceDepth: { _, _ in nil }) == nil)
}

/// The middle of a view: a hairline gap in a near surface is still that surface, and a bar across
/// the middle in front of a far surface is the bar.
@Test
func middleOfTheViewIgnoresAHairlineGapAndSeesABar() throws {
    let eye = SIMD3<Float>.zero
    let forward = SIMD3<Float>(0, 0, -1)
    let step = tanf(SplatViewerSubject.windowSpacing)
    // A wall 1 m ahead with a gap only the middle ray passes through, onto one 9 m ahead.
    let gap: SplatViewerSubject.SurfaceDepth = { _, direction in
        let x = direction.x / -direction.z, y = direction.y / -direction.z
        let depth: Float = abs(x) < step / 4 && abs(y) < step / 4 ? 9 : 1
        return depth / -direction.z
    }
    let behindGap = try #require(SplatViewerSubject.centralSurfaceDepth(eye: eye, forward: forward, surfaceDepth: gap))
    #expect(abs(behindGap - 1) < 1e-4)

    // A bar 1 m ahead that covers the middle column of the window, a wall 9 m ahead elsewhere.
    let bar: SplatViewerSubject.SurfaceDepth = { _, direction in
        let x = direction.x / -direction.z
        let depth: Float = abs(x) < step / 2 ? 1 : 9
        return depth / -direction.z
    }
    let onBar = try #require(SplatViewerSubject.centralSurfaceDepth(eye: eye, forward: forward, surfaceDepth: bar))
    #expect(abs(onBar - 1) < 1e-4)

    // Most of the window sees nothing: no surface.
    let speck: SplatViewerSubject.SurfaceDepth = { _, direction in
        abs(direction.x) < 1e-6 && abs(direction.y) < 1e-6 ? 1 : nil
    }
    #expect(SplatViewerSubject.centralSurfaceDepth(eye: eye, forward: forward, surfaceDepth: speck) == nil)
}

/// The cameras beside the splats come in the splats' coordinates, like the opening view.
@Test
func captureCamerasAreReadInTheSplatsCoordinates() throws {
    try withTemporaryDirectory { dir in
        let ply = dir.appendingPathComponent("scene.ply"), cameras = dir.appendingPathComponent("scene.cams.json")
        #expect(SplatViewerCaptureCameras.load(siblingOf: ply) == nil)

        let json = """
            [{"viewmat":\(PreviewPhoto.viewmat),"intrinsics":[757.8,757.8,540,405],"width":1080,"height":810,"timestamp":1.5},
             {"viewmat":[1,2,3],"intrinsics":[],"width":0,"height":0,"timestamp":2}]
            """
        try json.write(to: cameras, atomically: true, encoding: .utf8)

        // The splats turned half a turn about z from the capture's world.
        let sceneFromWorld = simd_quatf(angle: .pi, axis: SIMD3(0, 0, 1))
        let loaded = try #require(SplatViewerCaptureCameras.load(siblingOf: ply, sceneFromWorld: sceneFromWorld))
        // The entry without a camera matrix is left out.
        #expect(loaded.cameras.count == 1)
        #expect(simd_distance(loaded.cameras[0].eye, PreviewPhoto.eye * SIMD3(-1, -1, 1)) < 1e-5)
        #expect(simd_distance(loaded.cameras[0].forward, PreviewPhoto.forward * SIMD3(-1, -1, 1)) < 1e-5)

        try "not json".write(to: cameras, atomically: true, encoding: .utf8)
        #expect(SplatViewerCaptureCameras.load(siblingOf: ply) == nil)
    }
}

/// With the splats' own surface: a model that keeps far surroundings among its splats has its box
/// around those, while the subject and the opening pivot stay on what the cameras looked at.
@Test
func subjectIgnoresFarSurroundingsKeptAmongTheSplats() throws {
    var points: [SplatPoint] = []
    // A 1 m panel at z = -2, densely covered.
    for i in 0..<21 {
        for j in 0..<21 {
            points.append(splat(SIMD3(Float(i) * 0.05 - 0.5, Float(j) * 0.05 - 0.5, -2), opacity: 0.95, scale: SIMD3(repeating: 0.03)))
        }
    }
    // Surroundings 30 m behind and to one side, as many again.
    for i in 0..<21 {
        for j in 0..<21 {
            points.append(splat(SIMD3(Float(i) * 2 + 5, Float(j) * 2 - 20, -30), opacity: 0.95, scale: SIMD3(repeating: 1.2)))
        }
    }
    let device = try #require(MTLCreateSystemDefaultDevice())
    let caster = SplatViewerRayCaster(splatChunks: [try SplatChunk(device: device, from: points)], mesh: nil)
    let surfaceDepth: SplatViewerSubject.SurfaceDepth = {
        caster.cast(origin: $0, direction: $1, pixelAngle: 0.001)
    }
    // Cameras sweeping across the panel from 1.5 m, looking at it.
    let cameras = (0..<40).map { k -> SplatViewerCaptureCameras.Camera in
        let x = Float(k) / 39 - 0.5
        let eye = SIMD3<Float>(x * 1.6, 0.1, -0.5)
        return .init(eye: eye, forward: simd_normalize(SIMD3(x * 0.6, 0, -2) - eye))
    }
    let subject = try #require(SplatViewerSubject.estimate(cameras: cameras, surfaceDepth: surfaceDepth))
    #expect(simd_distance(subject.center, SIMD3(0, 0, -2)) < 0.1)
    #expect(subject.reach < 0.5)

    // A view of the panel's edge from the side turns about the panel.
    let eye = SIMD3<Float>(1.0, 0.2, -0.6)
    let forward = simd_normalize(SIMD3<Float>(0.3, 0, -2) - eye)
    let distance = try #require(SplatViewerSubject.openingPivotDistance(
        eye: eye, forward: forward, subject: subject, surfaceDepth: surfaceDepth))
    #expect(abs((eye + forward * distance).z - -2) < 0.05)

    // A view past the panel sees the surroundings 30 m away and still turns beside the panel.
    let past = simd_normalize(SIMD3<Float>(1.2, 0, -2) - SIMD3(0, 0, -0.5))
    let pastDistance = try #require(SplatViewerSubject.openingPivotDistance(
        eye: SIMD3(0, 0, -0.5), forward: past, subject: subject, surfaceDepth: surfaceDepth))
    #expect(pastDistance < 3)
}

private extension SIMD3 where Scalar == Float {
    var length: Float { simd_length(self) }
}
