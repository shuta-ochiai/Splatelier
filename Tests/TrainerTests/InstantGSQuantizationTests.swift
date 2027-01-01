// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The fp8 (e4m3) helpers of igs_common.metal against the format written out: every code, and floats of every exponent.

import Foundation
import Metal
import Testing
@testable import Trainer

struct InstantGSQuantizationTests {
    private static let kernel = """
    inline float written(uint byte)
    {
        const uint exponent = (byte >> 3) & 0xfu, mantissa = byte & 7u;
        const float value = exponent == 15u && mantissa == 7u ? NAN
            : exponent == 0u ? float(mantissa) / 512.0f : (1.0f + float(mantissa) / 8.0f) * e4m3Pow2(int(exponent) - 7);
        return byte >= 128u ? -value : value;
    }

    // Round to nearest, ties to the even code; the largest finite value (448) from 464 on.
    inline uint nearest(float x)
    {
        if (isnan(x))
            return 0x7fu;
        const uint sign = signbit(x) ? 0x80u : 0u;
        const float a = fabs(x);
        if (a >= 464.0f)
            return sign | 0x7eu;
        uint low = 0u, high = 0x7eu;   // written(low) <= a
        while (low < high)
        {
            const uint mid = (low + high + 1u) / 2u;
            if (written(mid) <= a)
                low = mid;
            else
                high = mid - 1u;
        }
        if (low == 0x7eu)
            return sign | low;
        const float below = a - written(low), above = written(low + 1u) - a;
        return sign | (above < below || (above == below && (low & 1u) != 0u) ? low + 1u : low);
    }

    inline float roundedDown(float y, float u)
    {
        const int e = max(int(as_type<uint>(y) >> 23) - 127, -6);
        const float q = min(floorScaledSumRd(y, e4m3Pow2(3 - e), u) * e4m3Pow2(e - 3), 448.0f);
        return y > 0.0f ? max(q, 1.0f / 512.0f) : q;
    }

    kernel void quantization_test(device atomic_uint* wrong [[buffer(0)]], constant uint& stride [[buffer(1)]],
        uint i [[thread_position_in_grid]])
    {
        if (i < 256u)
        {
            const float a = e4m3Decode(i), b = written(i);
            if (as_type<uint>(a) != as_type<uint>(b) && !(isnan(a) && isnan(b)))
                atomic_fetch_add_explicit(wrong, 1u, memory_order_relaxed);
            // The value, the ties beside it, and their neighbours.
            const float next = written(min(i & 0x7fu, 0x7du) + 1u), tie = 0.5f * (written(min(i & 0x7fu, 0x7du)) + next);
            for (int d = -2; d <= 2; ++d)
                for (int s = 0; s < 2; ++s)
                {
                    const float x = as_type<float>(as_type<uint>(tie) + uint(d)) * (s == 0 ? 1.0f : -1.0f);
                    if (e4m3EncodeRne(x) != nearest(x))
                        atomic_fetch_add_explicit(wrong + 1, 1u, memory_order_relaxed);
                }
        }
        const uint bits = i * stride;
        const float x = as_type<float>(bits);
        if (e4m3EncodeRne(x) != nearest(x))
            atomic_fetch_add_explicit(wrong + 1, 1u, memory_order_relaxed);
        // The roots: not negative and, after the scaling by their block's exponent, below 512.
        const float y = as_type<float>(bits % 0x44000000u);
        const float draws[3] = {hashUniform(pcgHash(i)), 0.0f, 1.0f - 1.0f / 16777216.0f};
        for (int k = 0; k < 3; ++k)
            if (roundStochasticCode(y, draws[k]) != nearest(roundedDown(y, draws[k])))
                atomic_fetch_add_explicit(wrong + 2, 1u, memory_order_relaxed);
        const float moments[4] = {x, -x, y, 0.0f};
        const uint code = roundStochasticCode(y, draws[0]);
        if (quantizeAppearanceWord(moments, code) != (nearest(x) | nearest(-x) << 8 | nearest(y) << 16 | code << 24)
            || mainQuantize(y, 3, code) != (nearest(y * 0.125f) | code << 8))
            atomic_fetch_add_explicit(wrong + 3, 1u, memory_order_relaxed);
    }
    """

    @Test func quantizationIsTheFormatWrittenOut() throws {
        let dev = InstantGSDevice.shared
        let library = try dev.device.makeLibrary(source: InstantGSDevice.source() + Self.kernel,
                                                 options: InstantGSDevice.compileOptions)
        let pipeline = try dev.device.makeComputePipelineState(function: library.makeFunction(name: "quantization_test")!)
        let wrong = dev.buffer([UInt32](repeating: 0, count: 4))
        let cb = dev.queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
        e.setComputePipelineState(pipeline)
        e.setBuffer(wrong, offset: 0, index: 0)
        e.setU32(257, index: 1)   // odd: 2^24 different floats over the whole range
        e.dispatchThreads(MTLSize(width: 1 << 24, height: 1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        e.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        // Codes, encoded floats, rounded roots, packed words.
        #expect(wrong.array(UInt32.self, count: 4) == [0, 0, 0, 0])
    }
}
