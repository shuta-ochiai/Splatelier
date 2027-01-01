// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import MLX

/// What training a capture needs around InstantGS (`trainInstantGS`): the MVS geometry prior, the exports and the
/// evaluation. Keeps MLX usage inside the library; the CLI only parses arguments.
/// Uses the GPU, so it runs only in builds with MLX's metallib (xcodebuild), not under `swift run`.
public enum TrainingDriver {

    /// Override for the thermalState seen by the thermal guard. For A/B runs that reproduce iOS's
    /// serious-state slowdown on the Mac to measure GPU energy (CLI THERMAL_SIM). nil uses the
    /// actual value.
    public nonisolated(unsafe) static var simulatedThermalState: ProcessInfo.ThermalState?

    public struct Result {
        public let gaussianCount: Int
        public let viewCount: Int
        /// The model for the Gaussian-surface mesh when it trained with the geometric regularization; nil: the mesh
        /// uses the MVS depth.
        public var meshSource: GaussianMeshSource? = nil

        public init(gaussianCount: Int, viewCount: Int, meshSource: GaussianMeshSource? = nil) {
            self.gaussianCount = gaussianCount
            self.viewCount = viewCount
            self.meshSource = meshSource
        }
    }

    /// A trained model for `CaptureMeshing.reconstruct`: the model in the capture's world, the training views'
    /// cameras, and the SH degree to render it with. The model is the one before the tone finish: `finish` is for the
    /// mesh's colours.
    public struct GaussianMeshSource: @unchecked Sendable {
        public let model: GaussianModel
        public let cameras: [Camera]
        public let shDegree: Int
        public let finish: ToneFinish?

        public init(model: GaussianModel, cameras: [Camera], shDegree: Int, finish: ToneFinish? = nil) {
            self.model = model
            self.cameras = cameras
            self.shDegree = shDegree
            self.finish = finish
        }
    }

    /// gsplat-style scene scale (max distance from the centroid of camera centers × 1.1). The
    /// distances of the frame selection and the seed scale with it.
    public static func sceneScale(viewmats: [[Float]]) -> Float {
        guard !viewmats.isEmpty else { return 1 }
        let centers = viewmats.map { FrameSubsampler.cameraCenter(viewmat: $0) }
        let centroid = centers.reduce(SIMD3<Float>(repeating: 0), +) / Float(centers.count)
        var maxDist: Float = 0
        for c in centers {
            let d = c - centroid
            maxDist = Swift.max(maxDist, (d.x * d.x + d.y * d.y + d.z * d.z).squareRoot())
        }
        return Swift.max(maxDist * 1.1, 1e-3)
    }

    /// Builds a dense point cloud with MVS (CostVolumeMVS / PocketGS Operator G) (displacement gate
    /// → scene center → build). nil if no points come out. `depthMaps` receives the per-frame
    /// depth maps behind the points (for meshing, see `CostVolumeMVS.build`). `image` gives a frame's
    /// [H, W, 3] float image; it is called once for each frame that passes the gate, and only what MVS
    /// needs of the image is kept (`CostVolumeMVS.Image`).
    public static func runGeometryPrior(
        viewmats: [[Float]],
        intrinsics: [Intrinsics],
        image: (Int) -> MLXArray,
        sparsePoints: [SIMD3<Float>],
        parameters: CostVolumeMVS.Parameters,
        depthMaps: ((CostVolumeMVS.DepthView) -> Void)? = nil,
        estimatedDepths: ((CostVolumeMVS.DepthView) -> Void)? = nil,
        log: (String) -> Void = { print($0) }
    ) throws -> (positions: MLXArray, colors: MLXArray, confidences: MLXArray)? {
        precondition(viewmats.count == intrinsics.count, "viewmats / intrinsics counts must match")

        // 1. FrameSubsampler: drop redundant (low-parallax) viewpoints. Blurred frames were already
        // dropped by the intake quality filter (CaptureFrameQualityFilter).
        let keptIndices = FrameSubsampler.selectFrames(viewmats: viewmats)
        log("MVS frame subsampling kept \(keptIndices.count)/\(viewmats.count) frames")
        let mvsViewmats = keptIndices.map { viewmats[$0] }
        let mvsIntrTuples = keptIndices.map { intrinsics[$0] }
        let mvsImages = keptIndices.map { CostVolumeMVS.Image(image($0), parameters: parameters) }

        // 2. scene center = centroid of camera centers.
        var cx: Float = 0, cy: Float = 0, cz: Float = 0
        for vm in mvsViewmats {
            let c = FrameSubsampler.cameraCenter(viewmat: vm)
            cx += c.x; cy += c.y; cz += c.z
        }
        let invN = 1.0 / Float(max(mvsViewmats.count, 1))
        let sceneCenter = SIMD3<Float>(cx * invN, cy * invN, cz * invN)

        // 3. CostVolumeMVS
        log("running MVS geometry prior (CostVolumeMVS) over \(mvsViewmats.count) views...")
        func mvsLog(_ msg: String) { log(msg) }
        let mvs = try CostVolumeMVS.build(
            inputs: CostVolumeMVS.Inputs(
                viewmats: mvsViewmats, intrinsics: mvsIntrTuples,
                images: mvsImages, sparsePoints: sparsePoints,
                sceneCenter: sceneCenter
            ),
            parameters: parameters,
            depthMaps: depthMaps,
            estimatedDepths: estimatedDepths,
            log: mvsLog
        )
        let denseCount = mvs.positions.shape[0]
        let frameCounts = mvs.perFramePointCount
        let positiveCounts = frameCounts.filter { $0 > 0 }
        let pcMin = positiveCounts.min() ?? 0
        let pcMax = positiveCounts.max() ?? 0
        let pcMean = positiveCounts.isEmpty ? 0 : positiveCounts.reduce(0, +) / positiveCounts.count
        log("CostVolumeMVS produced \(denseCount) points (post-fusion); "
            + "per-frame min=\(pcMin) mean=\(pcMean) max=\(pcMax), "
            + "zero-frames=\(frameCounts.count - positiveCounts.count)")
        guard denseCount > 0 else { return nil }
        // Each point's weight in Operator G's confidence-weighted fusion is the peak-ratio
        // confidence of the pixels behind it.
        return (positions: mvs.positions, colors: mvs.colors, confidences: mvs.confidences)
    }
}
