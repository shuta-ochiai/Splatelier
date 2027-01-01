// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Diagnostic trace of a variant run (IGS_VARIANT_TRACE=1; not upstream).

import Foundation
import Metal

/// Snapshots of a variant run every `every` iterations, taken by blit copies in the step's command buffer after the
/// loss hooks and read after the run: the draw's first view's final transmittance (from its contributor words).
public final class InstantGSVariantTrace {
    public let every: Int
    let device: InstantGSDevice
    private struct Slot {
        var iteration: Int, width: Int, height: Int, views: Int
        var words: MTLBuffer
    }
    private var slots: [Int: Slot] = [:]

    public init(every: Int = 50, device: InstantGSDevice = .shared) {
        self.every = every
        self.device = device
    }

    /// The `afterLoss` addition (after the gains' fit in the same command buffer).
    public func encode(_ cb: MTLCommandBuffer, _ c: InstantGSDrawContext) {
        guard c.iteration % every == 0, let blit = cb.makeBlitCommandEncoder() else { return }
        let plane = c.width * 2 * ((c.height + 1) / 2)
        func copy(_ src: MTLBuffer, _ bytes: Int) -> MTLBuffer {
            let dst = device.device.makeBuffer(length: bytes, options: .storageModeShared)!
            blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: bytes)
            return dst
        }
        let slot = Slot(iteration: c.iteration, width: c.width, height: c.height, views: c.views,
                        words: copy(c.nContrib, plane * 4))
        blit.endEncoding()
        slots[c.iteration] = slot
    }

    /// One line per snapshot (read after the trainer synchronized).
    public func summary() -> [String] {
        var lines: [String] = []
        for it in slots.keys.sorted() {
            let s = slots[it]!
            let W = s.width, H = s.height
            let words = s.words.array(UInt32.self, count: W * 2 * ((H + 1) / 2))
            var sumT = 0.0, over = 0
            for y in 0..<H { for x in 0..<W {
                let w = words[2 * (W * (y >> 1) + x) + (y & 1)]
                let t = Float(Float16(bitPattern: UInt16(truncatingIfNeeded: w >> 17))) / 128
                sumT += Double(t)
                if t > 0.05 { over += 1 }
            } }
            let line = String(format: "[trace] iter %d (%dx%d, B %d): first view T mean %.4f, T > 0.05 %.1f%%", it, W, H,
                              s.views, sumT / Double(W * H), 100 * Double(over) / Double(W * H))
            lines.append(line)
        }
        return lines
    }
}
