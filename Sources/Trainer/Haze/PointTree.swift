// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Exact nearest neighbours among a few hundred thousand points, on the CPU: a balanced k-d tree cut at the medians of
// the widest side, searched for many queries at a time on all cores.

import Foundation

struct PointTree {
    private static let leafSize = 12
    /// The points in tree order, and where they came from.
    private var points: [SIMD3<Float>]
    private(set) var order: [Int32]
    /// The cut of every inner node, in heap order: its axis (-1: none) and its coordinate.
    private var axes: [Int8]
    private var cuts: [Float]

    var count: Int { points.count }

    init(_ source: [SIMD3<Float>]) {
        let n = source.count
        var order = (0..<Int32(n)).map { $0 }
        var levels = 0
        while n >> levels > Self.leafSize { levels += 1 }
        var axes = [Int8](repeating: -1, count: Swift.max(1, 1 << levels))
        var cuts = [Float](repeating: 0, count: axes.count)
        source.withUnsafeBufferPointer { p in
            order.withUnsafeMutableBufferPointer { order in
                axes.withUnsafeMutableBufferPointer { axes in
                    cuts.withUnsafeMutableBufferPointer { cuts in
                        nonisolated(unsafe) let (p, order, axes, cuts) = (p, order, axes, cuts)
                        // The nodes of a level are independent.
                        for level in 0..<levels {
                            DispatchQueue.concurrentPerform(iterations: 1 << level) { k in
                                var lo = 0, hi = n
                                for bit in stride(from: level - 1, through: 0, by: -1) {
                                    let mid = (lo + hi) / 2
                                    if (k >> bit) & 1 == 0 { hi = mid } else { lo = mid }
                                }
                                var a = SIMD3<Float>(repeating: .infinity), b = -a
                                for i in lo..<hi {
                                    a = pointwiseMin(a, p[Int(order[i])])
                                    b = pointwiseMax(b, p[Int(order[i])])
                                }
                                let side = b - a
                                let axis = side.x >= side.y && side.x >= side.z ? 0 : side.y >= side.z ? 1 : 2
                                let mid = (lo + hi) / 2
                                Self.select(order, p, axis: axis, lo: lo, hi: hi - 1, nth: mid)
                                axes[(1 << level) + k] = Int8(axis)
                                cuts[(1 << level) + k] = p[Int(order[mid])][axis]
                            }
                        }
                    }
                }
            }
        }
        points = order.map { source[Int($0)] }
        (self.order, self.axes, self.cuts) = (order, axes, cuts)
    }

    /// Moves the element of rank `nth` to its place, smaller ones before it and larger ones after it (quickselect).
    private static func select(_ order: UnsafeMutableBufferPointer<Int32>, _ p: UnsafeBufferPointer<SIMD3<Float>>,
                               axis: Int, lo: Int, hi: Int, nth: Int) {
        var lo = lo, hi = hi
        while lo < hi {
            let pivot = p[Int(order[(lo + hi) / 2])][axis]
            var i = lo, j = hi
            while i <= j {
                while p[Int(order[i])][axis] < pivot { i += 1 }
                while p[Int(order[j])][axis] > pivot { j -= 1 }
                if i <= j {
                    order.swapAt(i, j)
                    i += 1
                    j -= 1
                }
            }
            if nth <= j { hi = j } else if nth >= i { lo = i } else { return }
        }
    }

    /// The `k` nearest points of every query, nearest first: squared distances and indices, `k` per query (infinity and
    /// -1 beyond the number of points).
    func nearest(_ queries: [SIMD3<Float>], k: Int) -> (squared: [Float], index: [Int32]) {
        var squared = [Float](repeating: .infinity, count: queries.count * k)
        var index = [Int32](repeating: -1, count: queries.count * k)
        guard count > 0, k > 0 else { return (squared, index) }
        squared.withUnsafeMutableBufferPointer { squared in
            index.withUnsafeMutableBufferPointer { index in
                queries.withUnsafeBufferPointer { queries in
                    points.withUnsafeBufferPointer { points in
                        order.withUnsafeBufferPointer { order in
                            axes.withUnsafeBufferPointer { axes in
                                cuts.withUnsafeBufferPointer { cuts in
                                    let search = Search(points: points, order: order, axes: axes, cuts: cuts, k: k)
                                    nonisolated(unsafe) let (search_, queries, squared, index) = (search, queries, squared, index)
                                    concurrentChunks(queries.count) { range in
                                        for q in range {
                                            search_.run(queries[q], squared.baseAddress! + q * k, index.baseAddress! + q * k)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return (squared, index)
    }

    /// The distance of every query to its nearest point (infinity without points).
    func distance(_ queries: [SIMD3<Float>]) -> [Float] { nearest(queries, k: 1).squared.map { $0.squareRoot() } }

    private struct Search {
        let points: UnsafeBufferPointer<SIMD3<Float>>
        let order: UnsafeBufferPointer<Int32>
        let axes: UnsafeBufferPointer<Int8>
        let cuts: UnsafeBufferPointer<Float>
        let k: Int

        func run(_ q: SIMD3<Float>, _ squared: UnsafeMutablePointer<Float>, _ index: UnsafeMutablePointer<Int32>) {
            visit(1, 0, points.count, q, .zero, squared, index)
        }

        /// `offset`: how far the node's cell lies from the query along each axis.
        private func visit(_ node: Int, _ lo: Int, _ hi: Int, _ q: SIMD3<Float>, _ offset: SIMD3<Float>,
                           _ squared: UnsafeMutablePointer<Float>, _ index: UnsafeMutablePointer<Int32>) {
            guard node < axes.count, axes[node] >= 0 else {
                for i in lo..<hi {
                    let d = points[i] - q
                    let r = (d * d).sum()
                    guard r < squared[k - 1] else { continue }
                    var j = k - 1
                    while j > 0, squared[j - 1] > r {
                        squared[j] = squared[j - 1]
                        index[j] = index[j - 1]
                        j -= 1
                    }
                    squared[j] = r
                    index[j] = order[i]
                }
                return
            }
            let axis = Int(axes[node]), side = q[axis] - cuts[node], mid = (lo + hi) / 2
            var far = offset
            far[axis] = side
            if side < 0 {
                visit(2 * node, lo, mid, q, offset, squared, index)
                if (far * far).sum() < squared[k - 1] { visit(2 * node + 1, mid, hi, q, far, squared, index) }
            } else {
                visit(2 * node + 1, mid, hi, q, offset, squared, index)
                if (far * far).sum() <= squared[k - 1] { visit(2 * node, lo, mid, q, far, squared, index) }
            }
        }
    }
}

/// Runs `body` on parts of 0 ..< `count` on all cores.
func concurrentChunks(_ count: Int, _ body: @Sendable (Range<Int>) -> Void) {
    let size = Swift.max(256, count / 64 + 1), chunks = (count + size - 1) / size
    DispatchQueue.concurrentPerform(iterations: chunks) { c in body(c * size ..< Swift.min(count, (c + 1) * size)) }
}
