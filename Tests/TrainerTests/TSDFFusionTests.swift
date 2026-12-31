// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// TSDF fusion (GPU kernel `tsdf_integrate`) → Marching Cubes, end to end.

import Foundation
import MLX
import Testing
@testable import Trainer

/// Fusing depth maps of the world plane z = 1 seen by 5 cameras at z = 0 (facing +z) puts the
/// surface at z = 1, with normals facing the cameras (-z) and colors taken from the images.
@Test
func tsdfFusionPlaneEndToEnd() {
    let w = 64, h = 48
    let intr: Intrinsics = (fx: 60, fy: 60, cx: 32, cy: 24)
    let centers: [SIMD3<Float>] = [
        SIMD3(0, 0, 0), SIMD3(0.1, 0, 0), SIMD3(-0.1, 0, 0), SIMD3(0, 0.1, 0), SIMD3(0, -0.1, 0),
    ]
    let views = centers.map { c in
        // No rotation: P_c = P_w - C (t = -C). Depth to the plane z = 1 is 1 at every pixel.
        CostVolumeMVS.DepthView(
            width: w, height: h,
            depth: [Float](repeating: 1, count: w * h),
            rgb: [UInt8]((0..<(w * h)).flatMap { _ in [UInt8(200), 100, 50] }),
            viewmat: [1, 0, 0, -c.x,
                      0, 1, 0, -c.y,
                      0, 0, 1, -c.z,
                      0, 0, 0, 1],
            intrinsics: intr)
    }
    let vs: Float = 0.01
    // Also exercise multiple dispatches with a small dispatch unit.
    let params = TSDFFusion.Parameters(voxelSize: vs, truncationVoxels: 4, voxelsPerDispatch: 100_000)
    guard let volume = TSDFFusion.integrate(views: views, parameters: params, log: { _ in }) else {
        Issue.record("integrate returned nil")
        return
    }
    #expect(volume.voxelCount > 100_000)
    let mesh = MarchingCubes.extract(volume: volume, minWeight: 3)
    #expect(mesh.triangleCount > 1000)
    #expect(mesh.positions.allSatisfy { abs($0.z - 1) < 0.1 * vs })
    #expect(mesh.normals.allSatisfy { $0.z < -0.99 })
    #expect(mesh.colors.allSatisfy {
        abs($0.x - 200.0 / 255) < 2.0 / 255 && abs($0.y - 100.0 / 255) < 2.0 / 255
            && abs($0.z - 50.0 / 255) < 2.0 / 255
    })
    // No surface outside the field of view (x ∈ [-0.53, 0.53] at z = 1)
    #expect(mesh.positions.allSatisfy { abs($0.x) < 0.7 && abs($0.y) < 0.6 })
}

/// nil if there are no valid pixels.
@Test
func tsdfFusionWithoutValidDepthReturnsNil() {
    let view = CostVolumeMVS.DepthView(
        width: 4, height: 4, depth: [Float](repeating: -1, count: 16),
        rgb: [UInt8](repeating: 0, count: 48),
        viewmat: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        intrinsics: (fx: 4, fy: 4, cx: 2, cy: 2))
    #expect(TSDFFusion.integrate(views: [view], log: { _ in }) == nil)
}

/// Depth maps of a sphere (radius `r` at the origin) from `count` cameras on a ring of radius
/// `distance` in the xz plane, all looking at the origin; colors vary with height.
private func sphereViews(count: Int = 12, r: Float = 0.3, distance: Float = 1, w: Int = 80, h: Int = 60,
                         focal: Float = 70) -> [CostVolumeMVS.DepthView]
{
    let intr: Intrinsics = (fx: focal, fy: focal, cx: Float(w) / 2, cy: Float(h) / 2)
    return (0..<count).map { k in
        let a = Float(k) / Float(count) * 2 * .pi
        let c = SIMD3<Float>(distance * sin(a), 0.15 * cos(3 * a), distance * cos(a))
        // Camera axes (rows of R): z toward the origin, x horizontal, y = z × x.
        let fz = -c / (c * c).sum().squareRoot()
        var fx = SIMD3<Float>(fz.z, 0, -fz.x)
        fx /= (fx * fx).sum().squareRoot()
        let fy = SIMD3<Float>(fz.y * fx.z - fz.z * fx.y, fz.z * fx.x - fz.x * fx.z, fz.x * fx.y - fz.y * fx.x)
        let t = SIMD3<Float>(-(fx * c).sum(), -(fy * c).sum(), -(fz * c).sum())
        var depth = [Float](repeating: -1, count: w * h)
        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        for y in 0..<h {
            for x in 0..<w {
                // Ray d (world) from c; first hit of |c + s d| = r, camera depth = s (d · fz).
                let dc = SIMD3<Float>((Float(x) + 0.5 - intr.cx) / intr.fx, (Float(y) + 0.5 - intr.cy) / intr.fy, 1)
                let d = dc.x * fx + dc.y * fy + dc.z * fz
                let b = (c * d).sum(), cc = (c * c).sum() - r * r, dd = (d * d).sum()
                let disc = b * b - dd * cc
                guard disc > 0 else { continue }
                let s = (-b - disc.squareRoot()) / dd
                depth[y * w + x] = s
                let p = c + s * d
                rgb[(y * w + x) * 3] = UInt8(clamping: Int(128 + 400 * p.y))
                rgb[(y * w + x) * 3 + 1] = 90
                rgb[(y * w + x) * 3 + 2] = 40
            }
        }
        return CostVolumeMVS.DepthView(
            width: w, height: h, depth: depth, rgb: rgb,
            viewmat: [fx.x, fx.y, fx.z, t.x, fy.x, fy.y, fy.z, t.y, fz.x, fz.y, fz.z, t.z, 0, 0, 0, 1],
            intrinsics: intr)
    }
}

/// Fusing and meshing slab by slab gives exactly the mesh of the whole grid at once.
@Test
func tsdfSlabsMatchWholeGrid() {
    let views = sphereViews()
    let params = TSDFFusion.Parameters(voxelSize: 0.01, truncationVoxels: 4)
    guard let volume = TSDFFusion.integrate(views: views, parameters: params, log: { _ in }) else {
        Issue.record("integrate returned nil")
        return
    }
    let whole = MarchingCubes.extract(volume: volume, minWeight: 3)
    var builder = MarchingCubes.SlabMeshBuilder()
    var slabs = 0
    let fused = TSDFFusion.integrateInSlabs(views: views, parameters: params, slabVoxels: 20_000, log: { _ in }) {
        slab, offset, owned in
        slabs += 1
        builder.add(volume: slab, minWeight: 3, voxelZOffset: offset, ownedVoxelZ: owned)
    }
    let sliced = builder.finish()
    #expect(slabs > 3)
    #expect(fused?.voxels == volume.voxelCount)
    #expect(whole.triangleCount > 1000)
    #expect(sliced.positions == whole.positions)
    #expect(sliced.indices == whole.indices)
    #expect(sliced.colors == whole.colors)
}

/// Bilinear depth lookup takes the stair steps of nearest-pixel depth out of a sphere seen at a
/// voxel finer than its depth pixels (the normals follow the sphere more closely); with the
/// weighting options on as well, the surface still lies on the sphere.
@Test
func tsdfBilinearDepthIsSmootherThanNearest() {
    // Depth pixels of about 2.5 mm on the sphere, voxels of 5 mm (2 pixels, as the app's meshes).
    let views = sphereViews(w: 280, h: 210, focal: 280)
    /// Median distance to the sphere (m) and median normal error against the radial direction (rad).
    func errors(_ params: TSDFFusion.Parameters) -> (radius: Float, normal: Float) {
        guard let volume = TSDFFusion.integrate(views: views, parameters: params, log: { _ in }) else {
            return (.infinity, .infinity)
        }
        let mesh = MarchingCubes.extract(volume: volume, minWeight: 3)
        guard mesh.vertexCount > 100 else { return (.infinity, .infinity) }
        var radius: [Float] = [], normal: [Float] = []
        for (p, n) in zip(mesh.positions, mesh.normals) {
            let r = (p * p).sum().squareRoot()
            radius.append(abs(r - 0.3))
            normal.append(acos(Swift.min(1, Swift.max(-1, (p * n).sum() / r))))
        }
        radius.sort()
        normal.sort()
        return (radius[radius.count / 2], normal[normal.count / 2])
    }
    let nearest = TSDFFusion.Parameters(voxelSize: 0.005, truncationVoxels: 4)
    var bilinear = nearest
    bilinear.bilinearDepth = true
    var all = bilinear
    all.viewAngleWeight = true
    all.behindFalloff = true
    let (en, eb, ea) = (errors(nearest), errors(bilinear), errors(all))
    #expect(eb.normal < 0.8 * en.normal, "normal error: bilinear \(eb.normal) vs nearest \(en.normal)")
    #expect(eb.radius < 0.003 && ea.radius < 0.003, "radius error: bilinear \(eb.radius), all \(ea.radius)")
    #expect(ea.normal < 0.8 * en.normal, "normal error: all options \(ea.normal) vs nearest \(en.normal)")
}

/// Eight views see the plane z = 1, three see 6 voxels past it. Within a 3-voxel truncation their
/// free-space votes outweigh the eight's (which fall off behind the surface) and the plane is lost. A
/// 12-voxel truncation keeps it, in the same blocks when only those within 3 voxels are allocated.
@Test
func tsdfWideTruncationKeepsASurfaceSomeViewsSeePast() throws {
    let w = 64, h = 48, voxel: Float = 0.01
    let views = (0..<11).map { i in
        CostVolumeMVS.DepthView(
            width: w, height: h, depth: [Float](repeating: i < 8 ? 1 : 1.06, count: w * h),
            rgb: [UInt8](repeating: 128, count: w * h * 3),
            viewmat: [1, 0, 0, Float(i) * 0.01, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
            intrinsics: (fx: 60, fy: 60, cx: 32, cy: 24))
    }
    func fuse(truncation: Float, allocation: Float?) throws -> (voxels: Int, plane: Int) {
        let volume = try #require(TSDFFusion.integrate(
            views: views,
            parameters: .init(voxelSize: voxel, truncationVoxels: truncation, allocationVoxels: allocation, behindFalloff: true),
            log: { _ in }))
        let mesh = MarchingCubes.extract(volume: volume, minWeight: 4)
        return (volume.voxelCount, mesh.positions.filter { abs($0.z - 1) < 4 * voxel && $0.x * $0.x + $0.y * $0.y < 0.04 }.count)
    }
    let narrow = try fuse(truncation: 3, allocation: nil)
    let wide = try fuse(truncation: 12, allocation: 3)
    #expect(narrow.plane == 0)
    #expect(wide.plane > 500)
    #expect(wide.voxels == narrow.voxels)
    #expect(try fuse(truncation: 12, allocation: nil).voxels > wide.voxels)
}

/// Depth maps of a room corner whose vertical edge, the line x = y = 0, is the extreme of the x axis: the walls are |y| = -x, and
/// `count` cameras side by side 1 m in front of it look along +x. The first camera also has 4 stray pixels 1.3 m behind the walls.
private func roomCornerViews(count: Int = 6, w: Int = 120, h: Int = 90) -> [CostVolumeMVS.DepthView] {
    let intr: Intrinsics = (fx: 90, fy: 90, cx: Float(w) / 2, cy: Float(h) / 2)
    return (0..<count).map { i in
        // The cameras look along +x at the corner at the origin; the walls are |y| = -x.
        let c = SIMD3<Float>(-1, 0.05 * (Float(i) - Float(count - 1) / 2), 0)
        var depth = [Float](repeating: -1, count: w * h)
        for v in 0..<h {
            for u in 0..<w {
                // Camera x = world -y, camera y = world -z, camera z = world x.
                let dy = -(Float(u) + 0.5 - intr.cx) / intr.fx
                // On the ray (c.x + t, c.y + t dy): |c.y + t dy| = -(c.x + t).
                let t = Swift.min((-c.x - c.y) / (1 + dy), (-c.x + c.y) / (1 - dy))
                depth[v * w + u] = i == 0 && u < 2 && v < 2 ? t + 1.3 : t
            }
        }
        return CostVolumeMVS.DepthView(
            width: w, height: h, depth: depth, rgb: [UInt8](repeating: 128, count: w * h * 3),
            viewmat: [0, -1, 0, c.y,
                      0, 0, -1, c.z,
                      1, 0, 0, -c.x,
                      0, 0, 0, 1],
            intrinsics: intr)
    }
}

/// Trimming the extremes of the depth points off the grid cuts a room's corner open. Allocating the blocks beyond that box
/// where several views' depth lies keeps the corner, allocates nothing around depths only one view has, leaves the blocks inside
/// the box as they were, and does not widen the voxels for strays when the grid may hold no more cells.
@Test
func tsdfKeepsARoomCornerBeyondTheTrimmedBounds() throws {
    let views = roomCornerViews()
    func fuse(beyond: Int?, cells: Int = 16_000_000) throws -> (tip: Float, far: Int, volume: TSDFFusion.Volume) {
        // The outer 10% of these depth points lie within 6 cm of the edge.
        let params = TSDFFusion.Parameters(
            voxelSize: 0.0025, truncationVoxels: 6, allocationVoxels: 4, maxBlockCells: cells, boundsQuantile: 0.1,
            minViewsBeyondBounds: beyond)
        let volume = try #require(TSDFFusion.integrate(views: views, parameters: params, log: { _ in }))
        let mesh = MarchingCubes.extract(volume: volume, minWeight: 2)
        // How far into the corner the surface reaches at mid-height, and the blocks beyond the walls.
        let tip = mesh.positions.filter { abs($0.z) < 0.2 }.map(\.x).max() ?? -1
        let far = volume.blockCoords.filter { volume.origin.x + Float($0.x * 8) * volume.voxelSize > 0.1 }.count
        return (tip, far, volume)
    }
    let trimmed = try fuse(beyond: nil)
    let anyView = try fuse(beyond: 1)
    let several = try fuse(beyond: 4)
    #expect(trimmed.tip < -0.02)
    #expect(anyView.tip > -0.003)
    #expect(several.tip > -0.003)
    #expect(anyView.far > 0)
    #expect(several.far == 0)

    // Every block of the trimmed box is allocated at the same place.
    func corners(_ v: TSDFFusion.Volume) -> Set<SIMD3<Int32>> {
        Set(v.blockCoords.map { c in
            let p = (v.origin - trimmed.volume.origin) / (8 * v.voxelSize) + SIMD3<Float>(c)
            return SIMD3<Int32>(p.rounded(.toNearestOrAwayFromZero))
        })
    }
    #expect(corners(trimmed.volume).isSubset(of: corners(several.volume)))

    let dims = trimmed.volume.blockDims
    let capped = try fuse(beyond: 4, cells: Int(dims.x) * Int(dims.y) * Int(dims.z) + 1)
    #expect(capped.volume.voxelSize == trimmed.volume.voxelSize)
}
