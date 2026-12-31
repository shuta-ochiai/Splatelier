// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The MVS depth of an InstantGS app training, held once: the caller hands its depth targets over
// (`InstantGSDepthTargets`), each view's map becomes one Metal buffer (`InstantGSDepthMap`) that the geometric
// regularization and the free-space term both read, and the MLX arrays it came from are released.

import Foundation
import Metal
import MLX

/// The MVS depth targets of a training by scene view, for the training to take: whoever made this keeps no reference
/// to the arrays, so they are gone once the training has its own copy.
public final class InstantGSDepthTargets {
    private var targets: [Int: DepthTarget]

    public init(_ targets: [Int: DepthTarget] = [:]) { self.targets = targets }

    /// The targets; empty from the second call on.
    func take() -> [Int: DepthTarget] {
        defer { targets = [:] }
        return targets
    }
}

/// One view's MVS depth on the GPU: [height * width] camera-space depth, <= 0 where MVS gave none.
struct InstantGSDepthMap {
    let buffer: MTLBuffer
    let width: Int
    let height: Int
    let intrinsics: Intrinsics

    init(_ target: DepthTarget, device: InstantGSDevice = .shared) {
        buffer = device.buffer(target.depth.asArray(Float.self))
        width = target.width
        height = target.height
        intrinsics = target.intrinsics
    }
}
