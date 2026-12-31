// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Splatelier contributors
//
// coarse-to-fine helpers (TrainingDriver.coarseCamera / coarseDownsample).
// Pins down the math of the downscaled camera + downscaled target used early in training.

import Foundation
import MLX
import Testing
@testable import Trainer

@Test
func coarseDownsampleBoxAveragesFactor2() {
    // 4×4 → 2×2 box mean: [0,1,4,5]=2.5, [2,3,6,7]=4.5, [8,9,12,13]=10.5, [10,11,14,15]=12.5
    let img = MLXArray((0..<16).map { Float($0) }, [4, 4, 1])
    let out = TrainingDriver.coarseDownsample(img, factor: 2)
    eval(out)
    #expect(out.shape == [2, 2, 1], "shape \(out.shape)")
    let v = out.reshaped([4]).asArray(Float.self)
    #expect(abs(v[0] - 2.5) < 1e-5)
    #expect(abs(v[1] - 4.5) < 1e-5)
    #expect(abs(v[2] - 10.5) < 1e-5)
    #expect(abs(v[3] - 12.5) < 1e-5)
}

@Test
func coarseDownsampleCropsIndivisibleEdge() {
    // 5×5 → crop the last row/column to get 2×2. Constant image, so values are unchanged.
    let img = MLXArray([Float](repeating: 0.7, count: 5 * 5 * 3), [5, 5, 3])
    let out = TrainingDriver.coarseDownsample(img, factor: 2)
    eval(out)
    #expect(out.shape == [2, 2, 3], "shape \(out.shape)")
    let v = out.reshaped([12]).asArray(Float.self)
    for x in v { #expect(abs(x - 0.7) < 1e-5) }
}

@Test
func coarseDownsampleFactor1IsCrop() {
    // A uniform image keeps its value after downscaling.
    let img = MLXArray([Float](repeating: 0.25, count: 8 * 8 * 3), [8, 8, 3])
    let half = TrainingDriver.coarseDownsample(img, factor: 2)
    eval(half)
    #expect(half.shape == [4, 4, 3])
    #expect(abs(half.mean().item(Float.self) - 0.25) < 1e-5)
}

@Test
func coarseCameraScalesIntrinsicsAndDims() {
    let cam = Camera(
        viewmat: MLXArray([
            Float(1), 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 2, 0, 0, 0, 1,
        ], [16]),
        intrinsics: MLXArray([Float(1000), 1100, 720, 540], [4]),
        width: 1440, height: 1080,
        background: MLXArray([Float(0), 0, 0], [3])
    )
    let coarse = TrainingDriver.coarseCamera(cam, factor: 2)
    #expect(coarse.width == 720 && coarse.height == 540)
    eval(coarse.intrinsics, coarse.viewmat)
    let intr = coarse.intrinsics.asArray(Float.self)
    #expect(abs(intr[0] - 500) < 1e-3, "fx")
    #expect(abs(intr[1] - 550) < 1e-3, "fy")
    #expect(abs(intr[2] - 360) < 1e-3, "cx")
    #expect(abs(intr[3] - 270) < 1e-3, "cy")
    // extrinsics are unchanged.
    let vm = coarse.viewmat.asArray(Float.self)
    #expect(vm == cam.viewmat.asArray(Float.self), "viewmat must be unchanged")
    #expect(coarse.tileSize == cam.tileSize)
}

// MARK: - fine-resample (rational-ratio area, for 720×540)

/// The 2/3 resample of a uint8 capture is the exact area average up to float rounding (the earlier
/// float32 matmul formulation was off by up to ~1e-3 on the GPU).
@Test
func coarseCameraScaled2over3() {
    // 1080×810 → 720×540, intrinsics ×2/3.
    let cam = Camera(
        viewmat: MLXArray((0..<16).map { Float($0) }, [16]),
        intrinsics: MLXArray([Float(900), 900, 540, 405], [4]),
        width: 1080, height: 810, tileSize: 16,
        background: MLXArray([Float(0), 0, 0], [3]))
    let s = TrainingDriver.coarseCameraScaled(cam, num: 2, den: 3)
    #expect(s.width == 720 && s.height == 540, "size \(s.width)x\(s.height)")
    let k = s.intrinsics.asArray(Float.self)
    #expect(abs(k[0] - 600) < 1e-3 && abs(k[2] - 360) < 1e-3, "intrinsics \(k)")  // ×2/3
}
