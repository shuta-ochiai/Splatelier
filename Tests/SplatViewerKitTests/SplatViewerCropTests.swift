// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Viewer crop tool: containment, handle drags that follow the finger on screen, and the edit
// history (apply / undo / restore).

import Foundation
import Testing
import simd
@testable import SplatViewerKit

private let viewSize = SIMD2<Float>(1000, 800)

private func camera(azimuth: Float = 0.3, elevation: Float = -0.2) -> SplatViewerCamera {
    SplatViewerCamera(
        azimuth: azimuth, elevation: elevation, distance: 5, center: SIMD3(0, 0, 0),
        fovyRadians: 1.0, aspect: viewSize.x / viewSize.y)
}

/// Pixel position of a world point on the view.
private func screen(_ p: SIMD3<Float>, _ camera: SplatViewerCamera) -> SIMD2<Float> {
    let n = camera.project(cameraSpace: camera.cameraSpace(p)) ?? .zero
    return n * viewSize
}

/// Pixel movement on screen of moving `from` by `step` in the world.
private func pixels(moving from: SIMD3<Float>, by step: SIMD3<Float>, _ camera: SplatViewerCamera) -> SIMD2<Float> {
    screen(from + step, camera) - screen(from, camera)
}

@Test
func boxAndSphereContainment() {
    let box = SplatViewerCropRegion(
        shape: .box, center: SIMD3(1, 0, 0), halfExtent: SIMD3(1, 2, 3), radius: 1)
    #expect(box.contains(SIMD3(1.5, 1.9, -2.9)))
    #expect(!box.contains(SIMD3(2.1, 0, 0)))
    #expect(!box.contains(SIMD3(0, 0, 3.5)))

    let sphere = SplatViewerCropRegion(
        shape: .sphere, center: .zero, halfExtent: SIMD3(repeating: 1), radius: 1)
    #expect(sphere.contains(SIMD3(0.6, 0.6, 0.6)) == false)
    #expect(sphere.contains(SIMD3(0.5, 0.5, 0.5)))
}

/// Switching shape keeps the center; the sphere takes the box's largest half size, and back, the
/// box takes the radius on every side.
@Test
func shapeConversionKeepsCenter() {
    let box = SplatViewerCropRegion(
        shape: .box, center: SIMD3(1, 2, 3), halfExtent: SIMD3(1, 4, 2), radius: 1)
    let sphere = box.converted(to: .sphere)
    #expect(sphere.center == box.center)
    #expect(sphere.radius == 4)
    let back = sphere.converted(to: .box)
    #expect(back.center == box.center)
    #expect(back.halfExtent == SIMD3(repeating: 4))
}

/// Dragging a box face by the screen movement of a world step moves that face by the step and
/// leaves the opposite face where it was.
@Test
func boxFaceFollowsTheFinger() {
    let cam = camera()
    let region = SplatViewerCropRegion(
        shape: .box, center: .zero, halfExtent: SIMD3(repeating: 1), radius: 1)
    let face = SIMD3<Float>(1, 0, 0)
    let d = pixels(moving: face, by: SIMD3(0.2, 0, 0), cam)
    let moved = region.dragged(.face(axis: 0, side: 1), byPixels: d, camera: cam, viewSize: viewSize)
    #expect(abs(moved.center.x + moved.halfExtent.x - 1.2) < 0.01)
    #expect(abs(moved.center.x - moved.halfExtent.x + 1) < 0.001)
    #expect(moved.halfExtent.y == 1 && moved.center.y == 0)
}

/// The other face moves the low side. Shrinking past the minimum stops at it.
@Test
func boxFaceStopsAtMinimumSize() {
    let cam = camera()
    let region = SplatViewerCropRegion(
        shape: .box, center: .zero, halfExtent: SIMD3(repeating: 1), radius: 1)
    let low = SIMD3<Float>(-1, 0, 0)
    // Dragging the low face past the high face (x = 1).
    let d = pixels(moving: low, by: SIMD3(2.5, 0, 0), cam)
    let moved = region.dragged(.face(axis: 0, side: -1), byPixels: d, camera: cam, viewSize: viewSize)
    // The high side stays; the low side stops just short of it at the minimum size.
    #expect(abs(moved.center.x + moved.halfExtent.x - 1) < 1e-4)
    #expect(abs(moved.halfExtent.x - SplatViewerCropRegion.minimumSize) < 1e-3)
}

@Test
func sphereRadiusFollowsTheFinger() {
    let cam = camera()
    let region = SplatViewerCropRegion(
        shape: .sphere, center: .zero, halfExtent: SIMD3(repeating: 1), radius: 1)
    let right = cam.axis(0)
    let d = pixels(moving: right * region.radius, by: right * 0.3, cam)
    let moved = region.dragged(.radius, byPixels: d, camera: cam, viewSize: viewSize)
    #expect(abs(moved.radius - 1.3) < 0.01)
    #expect(moved.center == region.center)
}

/// The center follows the finger; size and turn stay.
@Test(arguments: [SplatViewerCropShape.box, .sphere])
func centerFollowsTheFinger(shape: SplatViewerCropShape) {
    let cam = camera()
    let region = SplatViewerCropRegion(shape: shape, center: .zero, halfExtent: SIMD3(1, 2, 3), radius: 1)
    // Drag by a screen movement equal to 0.2 along camera right and 0.1 along camera up.
    let step = cam.axis(0) * 0.2 + cam.axis(1) * 0.1
    let d = pixels(moving: .zero, by: step, cam)
    var moved = region.dragged(.center, byPixels: d, camera: cam, viewSize: viewSize)
    #expect(simd_distance(moved.center, step) < 0.005)
    moved.center = region.center
    #expect(moved == region)
}

/// A box turns by the CAD model's rings: small full rings beside it at the top right. Dragging one
/// turns the box about that axis of its own, keeping its center and size, and any point round the
/// ring can be grabbed.
@Test
func boxTurnsByTheModelRingsBesideIt() {
    let cam = camera()
    let region = SplatViewerCropRegion(
        shape: .box, center: SIMD3(1, 0, 0), halfExtent: SIMD3(1, 1, 1), radius: 1)
    let rings = SplatViewerCADGizmo(box: region, camera: cam)
    #expect(!region.contains(rings.anchor))
    for axis in 0..<3 {
        let touch = screen(rings.ringPoint(axis: axis, angle: 3.5), cam) / viewSize
        guard let ring = rings.ring(at: touch, camera: cam, viewSize: viewSize, ringReach: 15),
              case .ring(axis: axis, _) = ring else {
            Issue.record("expected the ring round axis \(axis)"); continue
        }
        let turned = rings.dragged(ring, byPixels: SIMD2(40, 25), camera: cam, viewSize: viewSize)
        #expect(turned.center == region.center)
        #expect(turned.halfExtent == region.halfExtent)
        var e = SIMD3<Float>.zero
        e[axis] = 1
        // Turned about that axis, which stays where it was.
        #expect(abs(turned.rotation.angle) > 1e-3)
        #expect(simd_distance(turned.rotation.act(e), e) < 1e-4)
    }
}

/// A turned box contains what lies inside it, not inside the axis-aligned box around the same
/// center, and its face handles follow it.
@Test
func turnedBoxContainsAlongItsOwnAxes() {
    var region = SplatViewerCropRegion(
        shape: .box, center: SIMD3(1, 0, 0), halfExtent: SIMD3(2, 0.5, 0.5), radius: 1)
    region.rotation = simd_quatf(angle: .pi / 2, axis: SIMD3(0, 0, 1))
    // The long side now runs along world Y.
    #expect(region.contains(SIMD3(1, 1.8, 0)))
    #expect(!region.contains(SIMD3(2.8, 0, 0)))
    let face = region.handles(camera: camera()).first { $0.handle == .face(axis: 0, side: 1) }!.position
    #expect(simd_distance(face, SIMD3(1, 2, 0)) < 1e-4)
}

/// A face of a turned box moves along the box's own axis.
@Test
func turnedBoxFaceMovesAlongItsAxis() {
    let cam = camera()
    var region = SplatViewerCropRegion(
        shape: .box, center: .zero, halfExtent: SIMD3(repeating: 1), radius: 1)
    region.rotation = simd_quatf(angle: .pi / 2, axis: SIMD3(0, 0, 1))
    let face = SIMD3<Float>(0, 1, 0)
    let d = pixels(moving: face, by: SIMD3(0, 0.2, 0), cam)
    let moved = region.dragged(.face(axis: 0, side: 1), byPixels: d, camera: cam, viewSize: viewSize)
    #expect(abs(moved.halfExtent.x - 1.1) < 0.01)
    #expect(abs(moved.center.y - 0.1) < 0.01)
    #expect(abs(moved.center.x) < 1e-4)
}

@Test
func initialRegionIgnoresStrayPoints() {
    var positions = (0..<100).map { SIMD3<Float>(Float($0) * 0.01, 0, 0) }
    positions.append(SIMD3(1000, 0, 0))
    let region = SplatViewerCropRegion.initial(shape: .box, positions: positions)
    #expect(region.halfExtent.x < 1)
    #expect(region.contains(SIMD3(0.5, 0, 0)))
}

/// A model that keeps the far surroundings among its splats: the box starts about the subject, not
/// about everything.
@Test
func initialRegionStartsAtTheSubject() {
    var near: [SIMD3<Float>] = []
    for x in 0..<10 { for y in 0..<10 { for z in 0..<6 {
        near.append(SIMD3(Float(x), Float(y), Float(z)) * 0.1)
    } } }
    var far: [SIMD3<Float>] = []
    for x in 20..<40 { for y in 0..<20 { far.append(SIMD3(Float(x), Float(y), 15)) } }
    let subject = SplatViewerSubject(center: SIMD3(0.45, 0.45, 0.25), reach: 0.4, viewingDistance: 1)

    let all = SplatViewerCropRegion.initial(shape: .box, positions: near + far)
    #expect(all.halfExtent.x > 10)
    let region = SplatViewerCropRegion.initial(shape: .box, positions: near + far, subject: subject)
    #expect(region.halfExtent.max() < 0.5)
    #expect(region.contains(subject.center))
    #expect(!region.contains(far[0]))
    let sphere = SplatViewerCropRegion.initial(shape: .sphere, positions: near + far, subject: subject)
    #expect(sphere.radius < 0.5)

    // Nothing near the subject (cameras of another scene): the box of all the splats, as before.
    let elsewhere = SplatViewerSubject(center: SIMD3(-100, 0, 0), reach: 0.4, viewingDistance: 1)
    #expect(SplatViewerCropRegion.initial(shape: .box, positions: near + far, subject: elsewhere) == all)
}

@Test
func editsApplyUndoAndRestore() {
    var edits = SplatViewerCropEdits(count: 5)
    #expect(edits.apply { $0 >= 2 } == .applied)
    #expect(edits.kept == [2, 3, 4])
    #expect(edits.apply { $0 >= 3 } == .applied)
    #expect(edits.kept == [3, 4])
    #expect(edits.apply { $0 >= 10 } == .emptied)
    #expect(edits.kept == [3, 4])
    #expect(edits.apply { _ in true } == .unchanged)
    #expect(edits.isEdited && edits.canUndo)

    edits.undo()
    #expect(edits.kept == [2, 3, 4])
    edits.restoreAll()
    #expect(edits.kept == [0, 1, 2, 3, 4])
    #expect(!edits.isEdited && !edits.canUndo)
}

/// The orange selection of a Box or Sphere is the kept splats inside the region, by their place in
/// the kept list, not in the loaded splats.
@Test
func regionSelectsTheKeptSplatsInside() {
    let positions: [SIMD3<Float>] = [SIMD3(0, 0, 0), SIMD3(5, 0, 0), SIMD3(0.5, 0.5, 0), SIMD3(9, 9, 9)]
    let box = SplatViewerCropRegion(shape: .box, center: .zero, halfExtent: SIMD3(1, 1, 1), radius: 1)
    // Splat 2 and 0 are inside; splat 1 was cropped away already, so it is not in `kept`.
    let kept: [UInt32] = [0, 2, 3]
    #expect(box.insideIndices(kept: kept) { positions[Int($0)] } == [0, 1])
    #expect(box.converted(to: .sphere).insideIndices(kept: kept) { positions[Int($0)] } == [0, 1])
}
