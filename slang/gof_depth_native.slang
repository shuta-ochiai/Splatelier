// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The surface-depth kernels of gof_depth.slang as the training regularization's native path runs
// them (InstantGSNativeGeometry): the same depth, slope and gradient with less work, bit for bit
// in the search (every sum takes the same terms in the same order) and term for term in the
// backwards (whose atomic sums have no order to keep).
//   gof_depth_coop_listed      gof_depth_coop that computes a Gaussian's ray terms once instead of
//                              in every pass, measures a pass's transmittance only at the points a
//                              bisection over them asks for, and lists the Gaussians the backward
//                              differentiates at the depth found.
//   gof_depth_bwd_coop_listed  gof_depth_bwd_coop over that list: one listed Gaussian per lane
//                              instead of one tile-list entry per lane.
//   gof_depth_bwd_tile         gof_depth_bwd for the pixels of a tile in one SIMD group: what they
//                              add to a Gaussian is summed over the lanes and added once.

import gof_depth;

// The chunks (of kLanes tile-list entries) whose ray terms a lane keeps and whose contributors are
// listed; a longer tile list is searched as gof_depth_coop searches it, and the backward walks the
// part of it past the list.
static const int kCacheChunks = 16;
static const int kListWords = kCacheChunks + 2;
// A lane past the end of its tile list: beyond every depth.
static const float kNoDepth = 3.402823466e+38;
// A measured transmittance within this of 0.5 is not taken as on one side of it (see coopSearch).
static const float kUnsure = 1e-4;

// The search's list, kListWords words per evaluated pixel: bit l of word c < kCacheChunks is set
// when gof_depth_bwd_coop differentiates entry 32 c + l of the pixel's tile list at the depth
// found; then (words listed << 8) | 2 (the slope after it is the backward's pass 1) | 1 (the tile
// list goes on past the listed words: the backward walks the rest); then that slope's bits.
RWStructuredBuffer<uint> contributors;

// Index of the n-th (from 0) set bit of m; below 32 for any n.
uint nthSetBit(uint m, uint n)
{
    uint pos = 0u;
    uint c = countbits(m & 0xFFFFu);
    if (n >= c) { n -= c; pos += 16u; m >>= 16u; }
    c = countbits(m & 0xFFu);
    if (n >= c) { n -= c; pos += 8u; m >>= 8u; }
    c = countbits(m & 0xFu);
    if (n >= c) { n -= c; pos += 4u; m >>= 4u; }
    c = countbits(m & 0x3u);
    if (n >= c) { n -= c; pos += 2u; m >>= 2u; }
    c = m & 1u;
    if (n >= c) { pos += 1u; }
    return pos;
}

// gof_depth_coop's search of one pixel by a SIMD group, and the list. CACHED 0: every pass walks
// and evaluates as gof_depth_coop does. CACHED 1, for a tile list of at most kCacheChunks chunks:
// each lane keeps the ray terms of its entries from the first walk that needs them, and a pass
// measures T only at the points a bisection over its points asks for, each as gof_depth_coop
// measures it (the lanes' terms in the walk's order, then the sum over the lanes). T does not rise
// with depth, so the first point below 0.5 and the two values kept on either side of it are the
// ones gof_depth_coop finds unless rounding could turn a comparison: a pass with a measured T
// within kUnsure of 0.5 measures every point instead.
void coopSearch<let CACHED : int>(uint3 tid)
{
    int imageWidth  = dims[0];
    int imageHeight = dims[1];
    int tileSize    = dims[2];
    int numTilesX   = dims[3];
    int iterations  = dims[4];
    int stride      = dims[5];

    int lane = int(WaveGetLaneIndex());
    int sx = int(tid.x) / kLanes;
    int sy = int(tid.y);
    if (sx >= imageWidth / stride || sy >= imageHeight / stride) { return; }
    int pixel_x = sx * stride + stride / 2;
    int pixel_y = sy * stride + stride / 2;
    int tile_id = (pixel_y / tileSize) * numTilesX + (pixel_x / tileSize);
    int isect_start = tile_offsets[tile_id];
    int isect_end   = tile_offsets[tile_id + 1];
    int pix_idx = sy * (imageWidth / stride) + sx;

    float px = float(pixel_x) + 0.5;
    float py = float(pixel_y) + 0.5;
    float nearPlane = depth_params[0];
    float maxExtent = depth_params[1];
    int profile = int(depth_params[2]);
    float xn = (px - camera[18]) / camera[16];
    float yn = (py - camera[19]) / camera[17];
    float3 d = float3(
        camera[0] * xn + camera[4] * yn + camera[8],
        camera[1] * xn + camera[5] * yn + camera[9],
        camera[2] * xn + camera[6] * yn + camera[10]);

    // What a lane keeps of its entry in chunk c < `cached`: the peak alpha (0: the Gaussian
    // contributes nothing; < 0: not computed yet, because no walk so far reached its depth range), t*,
    // A, 4σ along the ray, log(1 - α), and the center depth minus the Gaussian's own and the view's
    // largest extent (kNoDepth past the list's end).
    float cPeak[kCacheChunks];
    float cStar[kCacheChunks];
    float cRayA[kCacheChunks];
    float cSigma4[kCacheChunks];
    float cLog[kCacheChunks];
    float cNear[kCacheChunks];
    float cFar[kCacheChunks];
    int cached = 0;

    // Bracket (as gof_depth_coop), keeping the chunks it walks.
    float logT = 0.0;
    float tHi = nearPlane;
    float tCross = nearPlane;
    float sCross = 0.0;
    bool reached = false;
    int chunk = 0;
    for (int base = isect_start; base < isect_end && !reached; base += kLanes) {
        int k = base + lane;
        float lf = 0.0;
        float tS = nearPlane;
        float sg = 0.0;
        float ext = nearPlane;
        float peak = 0.0;
        float rayA = 0.0;
        float sigma4 = 0.0;
        float nearZ = kNoDepth;
        float farZ = kNoDepth;
        if (k < isect_end) {
            int gi = flatten_ids[k];
            if (CACHED != 0) {
                nearZ = center_depths[gi] - extents[gi];
                farZ = center_depths[gi] - maxExtent;
            }
            if (!farFromFootprint(px - means2d[gi * 2 + 0], py - means2d[gi * 2 + 1],
                                  conics[gi * 3 + 0], conics[gi * 3 + 1], conics[gi * 3 + 2])) {
                int o = gi * 12;
                RayGaussian g = rayGaussian(
                    float3(frames[o + 0], frames[o + 1], frames[o + 2]),
                    float3(frames[o + 3], frames[o + 4], frames[o + 5]),
                    float3(frames[o + 6], frames[o + 7], frames[o + 8]),
                    float3(frames[o + 9], frames[o + 10], frames[o + 11]), d);
                float tStar;
                float a = peakAlpha(g, opacities[gi], nearPlane, tStar);
                if (a > 0.0) {
                    lf = log(1.0 - a);
                    tS = tStar;
                    sg = 1.0 / sqrt(g.A);
                    ext = profile == 0 ? tStar : tStar + 4.0 * sg;
                    peak = a;
                    rayA = g.A;
                    sigma4 = 4.0 / sqrt(g.A);
                }
            }
        }
        if (CACHED != 0 && chunk < kCacheChunks) {
            cPeak[chunk] = peak;
            cStar[chunk] = tS;
            cRayA[chunk] = rayA;
            cSigma4[chunk] = sigma4;
            cLog[chunk] = lf;
            cNear[chunk] = nearZ;
            cFar[chunk] = farZ;
            cached = chunk + 1;
        }
        chunk++;
        float incl = WavePrefixSum(lf) + lf;
        bool crossed = lf < 0.0 && logT + incl < log(0.5);
        if (WaveActiveAnyTrue(crossed)) {
            int first = WaveActiveMin(crossed ? lane : kLanes);
            tCross = WaveReadLaneAt(tS, first);
            sCross = WaveReadLaneAt(sg, first);
            tHi = max(tHi, WaveActiveMax(lane <= first ? ext : nearPlane));
            reached = true;
        } else {
            logT += WaveActiveSum(lf);
            tHi = max(tHi, WaveActiveMax(ext));
        }
    }
    if (!reached) {
        if (lane == 0) {
            surface_depth[pix_idx] = -1.0;
            surface_slope[pix_idx] = 0.0;
        }
        return;
    }

    // The search passes (as gof_depth_coop), then, for the list, one more walk at the depth found.
    float lo = nearPlane;
    float hi = tHi;
    float Tlo = 1.0;
    float Thi = 0.0;
    bool hiExact = false;
    int passes = (iterations + 2) / 3;
    float around = 3.0 * sCross;
    int beyond = 0;
    int listBase = pix_idx * kListWords;
    float depthOut = 0.0;
    bool measure = false;
    for (int pass = 0; pass <= passes; pass++) {
        bool listing = pass == passes;
        float pts[kMaxPoints];
        int count = kSplit - 1;
        float tLast = 0.0;
        bool bracket = false;
        if (listing) {
            tLast = depthOut;
        } else {
            float a0 = max(lo, tCross - around);
            float b0 = min(hi, tCross + around);
            bracket = pass == 0 && a0 < b0;
            if (bracket) {
                count = kMaxPoints;
                for (int j = 0; j < kMaxPoints; j++) { pts[j] = a0 + (b0 - a0) * float(j) / float(kSplit); }
            } else if (beyond != 0) {
                for (int j = 0; j < kSplit - 1; j++) { pts[j] = pointBeyond(beyond, lo, hi, around, j); }
            } else {
                float step = (hi - lo) / float(kSplit);
                for (int j = 0; j < kSplit - 1; j++) { pts[j] = lo + float(j + 1) * step; }
            }
            tLast = pts[count - 1];
        }
        float ls[kMaxPoints];
        for (int j = 0; j < kMaxPoints; j++) { ls[j] = 0.0; }
        float part = 0.0;
        int listed = 0;
        bool ended = true;
        // CACHED: the chunks where this lane's entry has passed every point, and where it is near them.
        uint passedBits = 0u;
        uint nearBits = 0u;
        chunk = 0;
        for (int base = isect_start; base < isect_end; base += kLanes) {
            if (listing && chunk >= kCacheChunks) {
                ended = false;
                break;
            }
            int k = base + lane;
            bool known = CACHED != 0 && chunk < cached;
            float peak = 0.0;
            float tStar = 0.0;
            float rayA = 0.0;
            float sigma4 = 0.0;
            float logFinal = 0.0;
            float nearZ = kNoDepth;
            float farZ = kNoDepth;
            if (known) {
                peak = cPeak[chunk];
                tStar = cStar[chunk];
                rayA = cRayA[chunk];
                sigma4 = cSigma4[chunk];
                logFinal = cLog[chunk];
                nearZ = cNear[chunk];
                farZ = cFar[chunk];
            } else if (k < isect_end) {
                int gi = flatten_ids[k];
                nearZ = center_depths[gi] - extents[gi];
                farZ = center_depths[gi] - maxExtent;
                peak = -1.0;
            }
            bool beyond = farZ > tLast;
            bool asked = !beyond && nearZ <= tLast;
            if (asked && peak < 0.0) {
                int gi = flatten_ids[k];
                peak = 0.0;
                if (!farFromFootprint(px - means2d[gi * 2 + 0], py - means2d[gi * 2 + 1],
                                      conics[gi * 3 + 0], conics[gi * 3 + 1], conics[gi * 3 + 2])) {
                    int o = gi * 12;
                    RayGaussian g = rayGaussian(
                        float3(frames[o + 0], frames[o + 1], frames[o + 2]),
                        float3(frames[o + 3], frames[o + 4], frames[o + 5]),
                        float3(frames[o + 6], frames[o + 7], frames[o + 8]),
                        float3(frames[o + 9], frames[o + 10], frames[o + 11]), d);
                    float a = peakAlpha(g, opacities[gi], nearPlane, tStar);
                    if (a > 0.0) {
                        peak = a;
                        rayA = g.A;
                        sigma4 = 4.0 / sqrt(g.A);
                        logFinal = log(1.0 - a);
                    }
                }
                if (known) {
                    cPeak[chunk] = peak;
                    cStar[chunk] = tStar;
                    cRayA[chunk] = rayA;
                    cSigma4[chunk] = sigma4;
                    cLog[chunk] = logFinal;
                }
            }
            if (CACHED != 0 && chunk == cached && chunk < kCacheChunks) {
                cPeak[chunk] = peak;
                cStar[chunk] = tStar;
                cRayA[chunk] = rayA;
                cSigma4[chunk] = sigma4;
                cLog[chunk] = logFinal;
                cNear[chunk] = nearZ;
                cFar[chunk] = farZ;
                cached = chunk + 1;
            }
            bool active = asked && peak > 0.0;
            if (listing) {
                bool contributes = active && !negligibleAhead(peak, rayA, tLast - tStar);
                uint mask = WaveActiveBitOr(contributes ? (1u << uint(lane)) : 0u);
                if (lane == 0) { contributors[listBase + chunk] = mask; }
                listed = chunk + 1;
                if (measure && contributes) {
                    part += logTransmittanceGrad(rayA, 1.0, peak, true, tStar, tLast, profile).dt;
                }
            } else {
                bool passed = active && pts[0] - tStar > sigma4;
                bool inRange = active && !passed && pts[count - 1] - tStar >= -sigma4;
                if (CACHED != 0) {
                    if (passed) { passedBits |= 1u << uint(chunk); }
                    if (inRange) { nearBits |= 1u << uint(chunk); }
                } else {
                    if (passed) {
                        for (int j = 0; j < count; j++) { ls[j] += logFinal; }
                    }
                    if (inRange) {
                        for (int j = 0; j < count; j++) {
                            ls[j] += log(transmittanceAt(peak, tStar, rayA, pts[j], profile));
                        }
                    }
                }
            }
            chunk++;
            // The list is sorted by center depth: once every lane is beyond, so is the rest.
            if (WaveActiveAllTrue(beyond)) { break; }
        }
        if (listing) {
            float measured = WaveActiveSum(part);
            uint state = (uint(listed) << 8u) | (measure && ended ? 2u : 0u) | (ended ? 0u : 1u);
            if (lane == 0) {
                contributors[listBase + kCacheChunks] = state;
                contributors[listBase + kCacheChunks + 1] = asuint(measured);
            }
        } else {
            int seg = count;
            bool every = CACHED == 0;
            if (CACHED != 0) {
                // A point's sum takes this lane's terms of the walk in the walk's order, from what the
                // lane kept of them.
                int walked = chunk;
                uint terms = WaveActiveBitOr(passedBits | nearBits);
                int first = 0;
                int end = count;
                float below = 0.0;
                float above = 0.0;
                while (first < end) {
                    int mid = (first + end) / 2;
                    float at = pts[mid];
                    float l = 0.0;
                    for (int c = 0; c < walked; c++) {
                        uint bit = 1u << uint(c);
                        if ((terms & bit) == 0u) { continue; }
                        if ((nearBits & bit) != 0u) {
                            l += log(transmittanceAt(cPeak[c], cStar[c], cRayA[c], at, profile));
                        } else if ((passedBits & bit) != 0u) {
                            l += cLog[c];
                        }
                    }
                    float T = exp(WaveActiveSum(l));
                    if (abs(T - 0.5) <= kUnsure) {
                        every = true;
                        break;
                    }
                    if (T < 0.5) {
                        end = mid;
                        below = T;
                    } else {
                        first = mid + 1;
                        above = T;
                    }
                }
                if (every) {
                    for (int c = 0; c < walked; c++) {
                        uint bit = 1u << uint(c);
                        if ((terms & bit) == 0u) { continue; }
                        if ((nearBits & bit) != 0u) {
                            for (int j = 0; j < count; j++) {
                                ls[j] += log(transmittanceAt(cPeak[c], cStar[c], cRayA[c], pts[j], profile));
                            }
                        } else if ((passedBits & bit) != 0u) {
                            for (int j = 0; j < count; j++) { ls[j] += cLog[c]; }
                        }
                    }
                } else {
                    seg = first;
                    if (seg > 0) { Tlo = above; }
                    if (seg < count) { Thi = below; hiExact = true; }
                }
            }
            if (every) {
                float Ts[kMaxPoints];
                for (int j = 0; j < kMaxPoints; j++) { Ts[j] = exp(WaveActiveSum(ls[j])); }
                for (int j = 0; j < count; j++) {
                    if (Ts[j] < 0.5) { seg = j; break; }
                }
                if (seg > 0) { Tlo = Ts[seg - 1]; }
                if (seg < count) { Thi = Ts[seg]; hiExact = true; }
            }
            float newLo = seg == 0 ? lo : pts[seg - 1];
            float newHi = seg == count ? hi : pts[seg];
            lo = newLo;
            hi = newHi;
            beyond = !bracket ? 0 : seg == 0 ? -1 : seg == count ? 1 : 0;
            if (beyond != 0) { passes++; }
        }
        if (pass + 1 == passes) {
            // The depth and slope (as gof_depth_coop), also what the list is taken at.
            depthOut = 0.5 * (lo + hi);
            float slopeOut = 0.0;
            if (hiExact && Tlo > 0.5 && Thi < 0.5 && hi > lo) {
                float llo = log(Tlo), lhi = log(max(Thi, 1e-30));
                depthOut = lo + (hi - lo) * (llo - log(0.5)) / (llo - lhi);
                slopeOut = llo - lhi > 1e-3 ? (lhi - llo) / (hi - lo) : 0.0;
            }
            if (lane == 0) {
                surface_depth[pix_idx] = depthOut;
                surface_slope[pix_idx] = slopeOut;
            }
            measure = slopeOut == 0.0;
        }
    }
}

// Dispatch as gof_depth_coop: (samples across * 32, samples down), each SIMD group one sample.
[shader("compute")]
[numthreads(32, 1, 1)]
void gof_depth_coop_listed(uint3 tid : SV_DispatchThreadID)
{
    // The same for every lane of the SIMD group.
    int stride = dims[5];
    int pixel_x = (int(tid.x) / kLanes) * stride + stride / 2;
    int pixel_y = int(tid.y) * stride + stride / 2;
    int tile_id = (pixel_y / dims[2]) * dims[3] + (pixel_x / dims[2]);
    bool inside = int(tid.x) / kLanes < dims[0] / stride && int(tid.y) < dims[1] / stride;
    if (inside && tile_offsets[tile_id + 1] - tile_offsets[tile_id] > kCacheChunks * kLanes) {
        coopSearch<0>(tid);
    } else {
        coopSearch<1>(tid);
    }
}

// What gof_depth_bwd_coop adds for Gaussian gi of a pixel's tile list (the pixel's ray d, its depth
// t and -v_depth / slope `scale`), if the Gaussian contributes there.
void addEntry(int gi, float3 d, float t, float scale, float nearPlane, int profile)
{
    int o = gi * 12;
    float3 m0 = float3(frames[o + 0], frames[o + 1], frames[o + 2]);
    float3 m1 = float3(frames[o + 3], frames[o + 4], frames[o + 5]);
    float3 m2 = float3(frames[o + 6], frames[o + 7], frames[o + 8]);
    float3 og = float3(frames[o + 9], frames[o + 10], frames[o + 11]);
    RayGaussian g = rayGaussian(m0, m1, m2, og, d);
    float tStar;
    float a = peakAlpha(g, opacities[gi], nearPlane, tStar);
    if (a > 0.0 && !negligibleAhead(a, g.A, t - tStar)) {
        LogTransmittanceGrad gr = logTransmittanceGrad(g.A, opacities[gi], a, a >= kMaxAlpha, tStar, t, profile);
        float3 dg = float3(dot(m0, d), dot(m1, d), dot(m2, d));
        FrameGrad f = frameGrad(gr, g.A, t - tStar, m0, m1, m2, og, dg);
        float3 vog = scale * f.og;
        float3 w = scale * f.along;
        InterlockedAdd(v_frames[o + 0], vog.x * f.point.x + w.x * d.x);
        InterlockedAdd(v_frames[o + 1], vog.x * f.point.y + w.x * d.y);
        InterlockedAdd(v_frames[o + 2], vog.x * f.point.z + w.x * d.z);
        InterlockedAdd(v_frames[o + 3], vog.y * f.point.x + w.y * d.x);
        InterlockedAdd(v_frames[o + 4], vog.y * f.point.y + w.y * d.y);
        InterlockedAdd(v_frames[o + 5], vog.y * f.point.z + w.y * d.z);
        InterlockedAdd(v_frames[o + 6], vog.z * f.point.x + w.z * d.x);
        InterlockedAdd(v_frames[o + 7], vog.z * f.point.y + w.z * d.y);
        InterlockedAdd(v_frames[o + 8], vog.z * f.point.z + w.z * d.z);
        InterlockedAdd(v_frames[o + 9], vog.x);
        InterlockedAdd(v_frames[o + 10], vog.y);
        InterlockedAdd(v_frames[o + 11], vog.z);
        InterlockedAdd(v_frame_opacities[gi], scale * gr.dO);
    }
}

// Dispatch as gof_depth_bwd_coop, after gof_depth_coop_listed on the same inputs.
[shader("compute")]
[numthreads(32, 1, 1)]
void gof_depth_bwd_coop_listed(uint3 tid : SV_DispatchThreadID)
{
    int imageWidth  = dims[0];
    int imageHeight = dims[1];
    int tileSize    = dims[2];
    int numTilesX   = dims[3];
    int stride      = dims[5];

    int lane = int(WaveGetLaneIndex());
    int sx = int(tid.x) / kLanes;
    int sy = int(tid.y);
    if (sx >= imageWidth / stride || sy >= imageHeight / stride) { return; }
    int pix_idx = sy * (imageWidth / stride) + sx;
    float t = fwd_depth[pix_idx];
    float vt = v_depth[pix_idx];
    if (t <= 0.0 || vt == 0.0) { return; }
    int pixel_x = sx * stride + stride / 2;
    int pixel_y = sy * stride + stride / 2;
    int tile_id = (pixel_y / tileSize) * numTilesX + (pixel_x / tileSize);
    int isect_start = tile_offsets[tile_id];
    int isect_end   = tile_offsets[tile_id + 1];

    float px = float(pixel_x) + 0.5;
    float py = float(pixel_y) + 0.5;
    float nearPlane = depth_params[0];
    float maxExtent = depth_params[1];
    int profile = int(depth_params[2]);
    float xn = (px - camera[18]) / camera[16];
    float yn = (py - camera[19]) / camera[17];
    float3 d = float3(
        camera[0] * xn + camera[4] * yn + camera[8],
        camera[1] * xn + camera[5] * yn + camera[9],
        camera[2] * xn + camera[6] * yn + camera[10]);

    // The search's list of this pixel.
    int listBase = pix_idx * kListWords;
    uint state = contributors[listBase + kCacheChunks];
    int listed = min(int(state >> 8u), kCacheChunks);
    bool more = (state & 1u) != 0u;
    uint masks[kCacheChunks];
    int total = 0;
    for (int c = 0; c < kCacheChunks; c++) {
        uint mask = 0u;
        if (c < listed) { mask = contributors[listBase + c]; }
        masks[c] = mask;
        total += int(countbits(mask));
    }

    float slope = fwd_slope[pix_idx];
    if (slope == 0.0) {
        if ((state & 2u) != 0u) {
            slope = asfloat(contributors[listBase + kCacheChunks + 1]);
        } else {
            // Pass 1 of gof_depth_bwd_coop: the listed entries in their own lanes and order, then the
            // rest of the tile list.
            float part = 0.0;
            for (int c = 0; c < listed; c++) {
                if (((masks[c] >> uint(lane)) & 1u) != 0u) {
                    int gi = flatten_ids[isect_start + c * kLanes + lane];
                    int o = gi * 12;
                    RayGaussian g = rayGaussian(
                        float3(frames[o + 0], frames[o + 1], frames[o + 2]),
                        float3(frames[o + 3], frames[o + 4], frames[o + 5]),
                        float3(frames[o + 6], frames[o + 7], frames[o + 8]),
                        float3(frames[o + 9], frames[o + 10], frames[o + 11]), d);
                    float tStar;
                    float a = peakAlpha(g, opacities[gi], nearPlane, tStar);
                    part += logTransmittanceGrad(g.A, opacities[gi], a, a >= kMaxAlpha, tStar, t, profile).dt;
                }
            }
            if (more) {
                for (int base = isect_start + kCacheChunks * kLanes; base < isect_end; base += kLanes) {
                    int k = base + lane;
                    bool beyond = true;
                    if (k < isect_end) {
                        int gi = flatten_ids[k];
                        beyond = center_depths[gi] - maxExtent > t;
                        if (!beyond && center_depths[gi] - extents[gi] <= t
                            && !farFromFootprint(px - means2d[gi * 2 + 0], py - means2d[gi * 2 + 1],
                                                 conics[gi * 3 + 0], conics[gi * 3 + 1], conics[gi * 3 + 2])) {
                            int o = gi * 12;
                            RayGaussian g = rayGaussian(
                                float3(frames[o + 0], frames[o + 1], frames[o + 2]),
                                float3(frames[o + 3], frames[o + 4], frames[o + 5]),
                                float3(frames[o + 6], frames[o + 7], frames[o + 8]),
                                float3(frames[o + 9], frames[o + 10], frames[o + 11]), d);
                            float tStar;
                            float a = peakAlpha(g, opacities[gi], nearPlane, tStar);
                            if (a > 0.0 && !negligibleAhead(a, g.A, t - tStar)) {
                                part += logTransmittanceGrad(g.A, opacities[gi], a, a >= kMaxAlpha, tStar, t, profile).dt;
                            }
                        }
                    }
                    if (WaveActiveAllTrue(beyond)) { break; }
                }
            }
            slope = WaveActiveSum(part);
        }
    }
    if (slope > -1e-8) { return; }
    float scale = -vt / slope;

    // Pass 2 of gof_depth_bwd_coop over the list: lane l of a round takes the (round * 32 + l)-th
    // listed entry.
    for (int first = 0; first < total; first += kLanes) {
        int want = first + lane;
        if (want < total) {
            int c = 0;
            int before = 0;
            int seen = 0;
            for (int q = 0; q < listed; q++) {
                int n = int(countbits(masks[q]));
                if (seen + n <= want) {
                    c = q + 1;
                    before = seen + n;
                }
                seen += n;
            }
            int k = isect_start + c * kLanes + int(nthSetBit(masks[c], uint(want - before)));
            addEntry(flatten_ids[k], d, t, scale, nearPlane, profile);
        }
    }
    // The rest of a tile list longer than the search's list (as gof_depth_bwd_coop).
    if (more) {
        for (int base = isect_start + kCacheChunks * kLanes; base < isect_end; base += kLanes) {
            int k = base + lane;
            bool beyond = true;
            if (k < isect_end) {
                int gi = flatten_ids[k];
                beyond = center_depths[gi] - maxExtent > t;
                if (!beyond && center_depths[gi] - extents[gi] <= t
                    && !farFromFootprint(px - means2d[gi * 2 + 0], py - means2d[gi * 2 + 1],
                                         conics[gi * 3 + 0], conics[gi * 3 + 1], conics[gi * 3 + 2])) {
                    addEntry(gi, d, t, scale, nearPlane, profile);
                }
            }
            if (WaveActiveAllTrue(beyond)) { break; }
        }
    }
}

// gof_depth_bwd where every pixel is evaluated (stride 1), for the pixels of one tile that share a
// SIMD group: dispatch (W, H) in groups that lie in one tile and are one SIMD group (8 x 4 with
// 8-pixel tiles). The lanes walk the tile's list in step, each with its own pixel's terms exactly
// as gof_depth_bwd computes them; what the pixels add to a Gaussian is summed over the lanes first
// and added once, instead of once per pixel.
[shader("compute")]
[numthreads(8, 4, 1)]
void gof_depth_bwd_tile(uint3 tid : SV_DispatchThreadID)
{
    int imageWidth  = dims[0];
    int imageHeight = dims[1];
    int tileSize    = dims[2];
    int numTilesX   = dims[3];

    int pixel_x = int(tid.x);
    int pixel_y = int(tid.y);
    // No lane leaves before the group's sums: a pixel outside the image, without a depth or without
    // a cotangent adds zeros.
    bool inside = pixel_x < imageWidth && pixel_y < imageHeight;
    int pix_idx = inside ? pixel_y * imageWidth + pixel_x : 0;
    float t = inside ? fwd_depth[pix_idx] : 0.0;
    float vt = inside ? v_depth[pix_idx] : 0.0;
    bool live = inside && !(t <= 0.0 || vt == 0.0);
    if (!WaveActiveAnyTrue(live)) { return; }

    // Uniform over the SIMD group.
    int tile_id = (min(pixel_y, imageHeight - 1) / tileSize) * numTilesX + (min(pixel_x, imageWidth - 1) / tileSize);
    int isect_start = tile_offsets[tile_id];
    int isect_end   = tile_offsets[tile_id + 1];

    float px = float(pixel_x) + 0.5;
    float py = float(pixel_y) + 0.5;
    float nearPlane = depth_params[0];
    float maxExtent = depth_params[1];
    int profile = int(depth_params[2]);
    float xn = (px - camera[18]) / camera[16];
    float yn = (py - camera[19]) / camera[17];
    float3 d = float3(
        camera[0] * xn + camera[4] * yn + camera[8],
        camera[1] * xn + camera[5] * yn + camera[9],
        camera[2] * xn + camera[6] * yn + camera[10]);

    // Pass 1 (as gof_depth_bwd: each pixel's own sum, in the list's order), for the lanes whose slope
    // the forward did not measure.
    float slope = inside ? fwd_slope[pix_idx] : 0.0;
    bool walking = live && slope == 0.0;
    for (int k = isect_start; k < isect_end; k++) {
        int gi = flatten_ids[k];
        if (center_depths[gi] - maxExtent > t) { walking = false; }
        if (!WaveActiveAnyTrue(walking)) { break; }
        if (walking && !(center_depths[gi] - extents[gi] > t)
            && !farFromFootprint(px - means2d[gi * 2 + 0], py - means2d[gi * 2 + 1],
                                 conics[gi * 3 + 0], conics[gi * 3 + 1], conics[gi * 3 + 2])) {
            int o = gi * 12;
            RayGaussian g = rayGaussian(
                float3(frames[o + 0], frames[o + 1], frames[o + 2]),
                float3(frames[o + 3], frames[o + 4], frames[o + 5]),
                float3(frames[o + 6], frames[o + 7], frames[o + 8]),
                float3(frames[o + 9], frames[o + 10], frames[o + 11]), d);
            float tStar;
            float a = peakAlpha(g, opacities[gi], nearPlane, tStar);
            if (!(a <= 0.0 || negligibleAhead(a, g.A, t - tStar))) {
                bool clamped = a >= kMaxAlpha;
                slope += logTransmittanceGrad(g.A, opacities[gi], a, clamped, tStar, t, profile).dt;
            }
        }
    }
    bool scatter = live && !(slope > -1e-8);
    float scale = scatter ? -vt / slope : 0.0;

    // Pass 2: the lanes' shares of the list's Gaussians (see gof_depth_bwd), summed over the group.
    walking = scatter;
    for (int k = isect_start; k < isect_end; k++) {
        int gi = flatten_ids[k];
        if (center_depths[gi] - maxExtent > t) { walking = false; }
        if (!WaveActiveAnyTrue(walking)) { break; }
        int o = gi * 12;
        bool share = false;
        float3 w = float3(0.0, 0.0, 0.0);
        float3 vog = float3(0.0, 0.0, 0.0);
        float3 point = float3(0.0, 0.0, 0.0);
        float vo = 0.0;
        if (walking && !(center_depths[gi] - extents[gi] > t)
            && !farFromFootprint(px - means2d[gi * 2 + 0], py - means2d[gi * 2 + 1],
                                 conics[gi * 3 + 0], conics[gi * 3 + 1], conics[gi * 3 + 2])) {
            float3 m0 = float3(frames[o + 0], frames[o + 1], frames[o + 2]);
            float3 m1 = float3(frames[o + 3], frames[o + 4], frames[o + 5]);
            float3 m2 = float3(frames[o + 6], frames[o + 7], frames[o + 8]);
            float3 og = float3(frames[o + 9], frames[o + 10], frames[o + 11]);
            RayGaussian g = rayGaussian(m0, m1, m2, og, d);
            float tStar;
            float a = peakAlpha(g, opacities[gi], nearPlane, tStar);
            if (!(a <= 0.0 || negligibleAhead(a, g.A, t - tStar))) {
                bool clamped = a >= kMaxAlpha;
                LogTransmittanceGrad gr = logTransmittanceGrad(g.A, opacities[gi], a, clamped, tStar, t, profile);
                float3 dg = float3(dot(m0, d), dot(m1, d), dot(m2, d));
                FrameGrad f = frameGrad(gr, g.A, t - tStar, m0, m1, m2, og, dg);
                w = scale * f.along;
                vog = scale * f.og;
                point = f.point;
                vo = scale * gr.dO;
                share = true;
            }
        }
        if (!WaveActiveAnyTrue(share)) { continue; }
        float s0 = WaveActiveSum(vog.x * point.x + w.x * d.x);
        float s1 = WaveActiveSum(vog.x * point.y + w.x * d.y);
        float s2 = WaveActiveSum(vog.x * point.z + w.x * d.z);
        float s3 = WaveActiveSum(vog.y * point.x + w.y * d.x);
        float s4 = WaveActiveSum(vog.y * point.y + w.y * d.y);
        float s5 = WaveActiveSum(vog.y * point.z + w.y * d.z);
        float s6 = WaveActiveSum(vog.z * point.x + w.z * d.x);
        float s7 = WaveActiveSum(vog.z * point.y + w.z * d.y);
        float s8 = WaveActiveSum(vog.z * point.z + w.z * d.z);
        float s9 = WaveActiveSum(vog.x);
        float s10 = WaveActiveSum(vog.y);
        float s11 = WaveActiveSum(vog.z);
        float s12 = WaveActiveSum(vo);
        if (WaveIsFirstLane()) {
            InterlockedAdd(v_frames[o + 0], s0);
            InterlockedAdd(v_frames[o + 1], s1);
            InterlockedAdd(v_frames[o + 2], s2);
            InterlockedAdd(v_frames[o + 3], s3);
            InterlockedAdd(v_frames[o + 4], s4);
            InterlockedAdd(v_frames[o + 5], s5);
            InterlockedAdd(v_frames[o + 6], s6);
            InterlockedAdd(v_frames[o + 7], s7);
            InterlockedAdd(v_frames[o + 8], s8);
            InterlockedAdd(v_frames[o + 9], s9);
            InterlockedAdd(v_frames[o + 10], s10);
            InterlockedAdd(v_frames[o + 11], s11);
            InterlockedAdd(v_frame_opacities[gi], s12);
        }
    }
}
