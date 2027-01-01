// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// TSDF fusion (Curless & Levoy 1996). 1 thread = 1 voxel loops over all frames and averages the
// projective SDF (d - z) against the depth maps, normalized by the truncation distance. Voxels are
// allocated in blocks of 8³; voxel number g is in block g / 512, at in-block index g % 512 (x
// fastest). Each output is written exactly once per voxel, so no init needed.
//
// Optional (params_i[3] bits), all off by default:
//   1  behind the surface, an observation's weight falls linearly to 0 at -truncation, so views
//      that see a voxel deep behind their surface (the far side of a thin part) do not outvote
//      those that see it in front of theirs (Bylow et al. 2013).
//   2  weight by |cos| of the angle between the pixel ray and the depth map's surface normal (from
//      the neighboring pixels), floored at params_f[5]: grazing views measure the projective
//      distance along the ray, stretched by 1 / cos, and their depth is the noisiest.
//   4  the depth is interpolated bilinearly between the 4 nearest pixels unless they differ by more
//      than params_f[6] + params_f[7] · depth (a depth edge), where the nearest pixel is used.
// The observation count (weight_out) is unweighted, so the minimum-observation test of the
// surface extraction keeps its meaning.

StructuredBuffer<int>   block_coords;    // [nBlocks*3] block coordinates (voxel coordinate = block*8 + local)
StructuredBuffer<float> depth;           // [Σ H*W] all frames concatenated, <= 0 is invalid
StructuredBuffer<uint>  rgb_packed;      // [Σ H*W] r | g<<8 | b<<16
StructuredBuffer<float> viewmats;        // [F*16] row-major world→camera
StructuredBuffer<float> intrinsics_buf;  // [F*4] (fx, fy, cx, cy)
StructuredBuffer<int>   frame_meta;      // [F*3] (W, H, pixel offset)
StructuredBuffer<float> params_f;        // [8] (voxelSize, truncation, originX, originY, originZ, minCos, gap, gapRelative)
StructuredBuffer<int>   params_i;        // [4] (voxelStart, voxelCount, frameCount, flags)

RWStructuredBuffer<float> tsdf_out;      // [voxelCount] normalized TSDF (-1..1, positive = free space on the camera side)
RWStructuredBuffer<float> weight_out;    // [voxelCount] observation count (unweighted)
RWStructuredBuffer<uint>  color_out;     // [voxelCount] packed RGB8

[shader("compute")]
[numthreads(256, 1, 1)]
void tsdf_integrate(uint3 tid : SV_DispatchThreadID)
{
    int local = int(tid.x);
    if (local >= params_i[1]) { return; }
    int g = params_i[0] + local;
    int b = g >> 9;
    int l = g & 511;
    float voxelSize = params_f[0];
    float trunc = params_f[1];
    // World coordinates of the voxel center
    float wx = params_f[2] + (float(block_coords[b * 3 + 0] * 8 + (l & 7)) + 0.5) * voxelSize;
    float wy = params_f[3] + (float(block_coords[b * 3 + 1] * 8 + ((l >> 3) & 7)) + 0.5) * voxelSize;
    float wz = params_f[4] + (float(block_coords[b * 3 + 2] * 8 + (l >> 6)) + 0.5) * voxelSize;

    int flags = params_i[3];
    bool behindFalloff = (flags & 1) != 0;
    bool angleWeight = (flags & 2) != 0;
    bool bilinear = (flags & 4) != 0;
    float minCos = params_f[5];
    float gap = params_f[6];
    float gapRel = params_f[7];

    float sdfSum = 0.0;
    float wSum = 0.0;
    float count = 0.0;
    float cr = 0.0;
    float cg = 0.0;
    float cb = 0.0;
    float cw = 0.0;
    int frameCount = params_i[2];
    for (int f = 0; f < frameCount; f++) {
        int vo = f * 16;
        float z = viewmats[vo + 8] * wx + viewmats[vo + 9] * wy + viewmats[vo + 10] * wz + viewmats[vo + 11];
        if (z <= 1e-4) { continue; }
        float xc = viewmats[vo + 0] * wx + viewmats[vo + 1] * wy + viewmats[vo + 2] * wz + viewmats[vo + 3];
        float yc = viewmats[vo + 4] * wx + viewmats[vo + 5] * wy + viewmats[vo + 6] * wz + viewmats[vo + 7];
        float fx = intrinsics_buf[f * 4 + 0];
        float fy = intrinsics_buf[f * 4 + 1];
        float cx = intrinsics_buf[f * 4 + 2];
        float cy = intrinsics_buf[f * 4 + 3];
        float u = fx * xc / z + cx;
        float v = fy * yc / z + cy;
        // Pixel center = i + 0.5 convention, so index is floor
        if (u < 0.0 || v < 0.0) { continue; }
        int W = frame_meta[f * 3 + 0];
        int H = frame_meta[f * 3 + 1];
        int ix = int(u);
        int iy = int(v);
        if (ix >= W || iy >= H) { continue; }
        int base = frame_meta[f * 3 + 2];
        int pix = base + iy * W + ix;
        float d = depth[pix];
        if (d <= 0.0) { continue; }
        if (bilinear) {
            float su = u - 0.5;
            float sv = v - 0.5;
            int x0 = int(floor(su));
            int y0 = int(floor(sv));
            if (x0 >= 0 && y0 >= 0 && x0 + 1 < W && y0 + 1 < H) {
                int p00 = base + y0 * W + x0;
                float d00 = depth[p00];
                float d10 = depth[p00 + 1];
                float d01 = depth[p00 + W];
                float d11 = depth[p00 + W + 1];
                float lo = min(min(d00, d10), min(d01, d11));
                float hi = max(max(d00, d10), max(d01, d11));
                if (lo > 0.0 && hi - lo <= gap + gapRel * d) {
                    float tx = su - float(x0);
                    float ty = sv - float(y0);
                    d = (d00 * (1.0 - tx) + d10 * tx) * (1.0 - ty) + (d01 * (1.0 - tx) + d11 * tx) * ty;
                }
            }
        }
        float sdf = d - z;
        // Behind the surface (beyond the truncation distance) is occluded and cannot be observed
        if (sdf < -trunc) { continue; }
        float w = 1.0;
        if (angleWeight) {
            // Normal of the depth map at the pixel from its 4 neighbors (one-sided at depth edges
            // and the border); views without a usable neighbor keep the floor weight.
            float c = minCos;
            float dl = ix > 0 ? depth[pix - 1] : 0.0;
            float dr = ix + 1 < W ? depth[pix + 1] : 0.0;
            float du = iy > 0 ? depth[pix - W] : 0.0;
            float dd = iy + 1 < H ? depth[pix + W] : 0.0;
            float d0 = depth[pix];
            float lim = gap + gapRel * d0;
            bool okl = dl > 0.0 && abs(dl - d0) <= lim;
            bool okr = dr > 0.0 && abs(dr - d0) <= lim;
            bool oku = du > 0.0 && abs(du - d0) <= lim;
            bool okd = dd > 0.0 && abs(dd - d0) <= lim;
            if ((okl || okr) && (oku || okd)) {
                float px = (float(ix) + 0.5 - cx) / fx;
                float py = (float(iy) + 0.5 - cy) / fy;
                float3 p0 = float3(px * d0, py * d0, d0);
                float3 ex;
                if (okl && okr) {
                    ex = float3((px + 1.0 / fx) * dr, py * dr, dr) - float3((px - 1.0 / fx) * dl, py * dl, dl);
                } else if (okr) {
                    ex = float3((px + 1.0 / fx) * dr, py * dr, dr) - p0;
                } else {
                    ex = p0 - float3((px - 1.0 / fx) * dl, py * dl, dl);
                }
                float3 ey;
                if (oku && okd) {
                    ey = float3(px * dd, (py + 1.0 / fy) * dd, dd) - float3(px * du, (py - 1.0 / fy) * du, du);
                } else if (okd) {
                    ey = float3(px * dd, (py + 1.0 / fy) * dd, dd) - p0;
                } else {
                    ey = p0 - float3(px * du, (py - 1.0 / fy) * du, du);
                }
                float3 n = cross(ex, ey);
                float nl = length(n);
                if (nl > 0.0) {
                    c = max(minCos, abs(dot(n, p0)) / (nl * length(p0)));
                }
            }
            w *= c;
        }
        if (behindFalloff && sdf < 0.0) {
            w *= max(0.02, 1.0 + sdf / trunc);
        }
        sdfSum += w * min(1.0, sdf / trunc);
        wSum += w;
        count += 1.0;
        if (abs(sdf) < trunc) {
            // Color averages only observations near the surface, weighting closer ones more
            float wc = w * (1.0 - abs(sdf) / trunc);
            uint p = rgb_packed[pix];
            cr += wc * float(p & 0xFF);
            cg += wc * float((p >> 8) & 0xFF);
            cb += wc * float((p >> 16) & 0xFF);
            cw += wc;
        }
    }
    tsdf_out[local] = wSum > 0.0 ? sdfSum / wSum : 1.0;
    weight_out[local] = count;
    uint packed = 0;
    if (cw > 0.0) {
        uint r = uint(min(255.0, cr / cw + 0.5));
        uint gg = uint(min(255.0, cg / cw + 0.5));
        uint bb = uint(min(255.0, cb / cw + 0.5));
        packed = r | (gg << 8) | (bb << 16);
    }
    color_out[local] = packed;
}
