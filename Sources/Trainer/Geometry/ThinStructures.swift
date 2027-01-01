// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

/// Thin structures of a depth map (a bar, a rail, a leg in front of its background), to measure
/// whether a mesh keeps them without ground-truth geometry (CLI mesh-eval's thin recall).
public enum ThinStructures {
    /// The pixels of a row-major depth map (<= 0: no depth) on thin structures: nearer by more than
    /// `margin` (relative) than the depth `radius` pixels away on both sides, along the row or along
    /// the column. All of a part narrower than `radius` pixels counts, and the middle of one up to
    /// twice as wide; both sides must have a depth, so a part in front of nothing is not counted.
    public static func pixels(
        depth: [Float], width: Int, height: Int, radius: Int, margin: Float = 0.04
    ) -> [Int] {
        precondition(depth.count == width * height && radius >= 1 && margin > 0)
        var pixels: [Int] = []
        for y in 0 ..< height {
            for x in 0 ..< width {
                let z = depth[y * width + x]
                guard z > 0 else { continue }
                let far = z * (1 + margin)
                func behind(_ dx: Int, _ dy: Int) -> Bool {
                    let u = x + dx, v = y + dy
                    return u >= 0 && v >= 0 && u < width && v < height && depth[v * width + u] > far
                }
                if (behind(-radius, 0) && behind(radius, 0)) || (behind(0, -radius) && behind(0, radius)) {
                    pixels.append(y * width + x)
                }
            }
        }
        return pixels
    }
}
