// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// SSIM map of two images ([H, W, C], range [0, 1]). The separable tiled evaluation follows
// rahul-goel/fused-ssim (MIT, Copyright (c) 2024 Rahul Goel).

// C1 = 0.01², C2 = 0.03² (Wang 2004 / gsplat)
static const float kC1 = 0.0001;
static const float kC2 = 0.0009;

float ssim_pixel(float mu1, float m1x2, float m1xy, float mu2, float m2x2)
{
    float mu1sq = mu1 * mu1;
    float mu2sq = mu2 * mu2;
    float sigma1_sq = m1x2 - mu1sq;
    float sigma2_sq = m2x2 - mu2sq;
    float sigma12   = m1xy - mu1 * mu2;

    float A  = mu1sq + mu2sq + kC1;
    float B  = sigma1_sq + sigma2_sq + kC2;
    float Cn = 2.0 * mu1 * mu2 + kC1;
    float Dn = 2.0 * sigma12 + kC2;
    return (Cn * Dn) / (A * B);
}

StructuredBuffer<float> img1;           // [H*W*C] HWC
StructuredBuffer<float> img2;           // [H*W*C]
StructuredBuffer<float> gauss;          // [2*rad + 1] normalized 1D Gaussian weights
StructuredBuffer<int>   dims;           // [H, W, C, rad]
// Compute in fp32, store as half only.
RWStructuredBuffer<half> ssim_map;      // [H*W*C]

// Each group handles one tile: tile + halo in threadgroup memory, computed in 2 passes (horizontal →
// vertical). Assumes rad <= 5 (`FusedSSIM` checks it). Outside the image is zero-filled (equivalent to
// skipping taps).

static const int SSIM_TILE = 16;
static const int SSIM_HALO = 26;   // 16 + 2*5

groupshared float s_img1[SSIM_HALO * SSIM_HALO];
groupshared float s_img2[SSIM_HALO * SSIM_HALO];
groupshared float s_hX[SSIM_TILE * SSIM_HALO];   // horizontal-pass partial sum: μ1
groupshared float s_hX2[SSIM_TILE * SSIM_HALO];  // E[x^2]
groupshared float s_hY[SSIM_TILE * SSIM_HALO];   // μ2
groupshared float s_hY2[SSIM_TILE * SSIM_HALO];  // E[y^2]
groupshared float s_hXY[SSIM_TILE * SSIM_HALO];  // E[xy]

[shader("compute")]
[numthreads(16, 16, 1)]
void ssim_fwd(
    uint3 gid  : SV_DispatchThreadID,
    uint3 ltid : SV_GroupThreadID,
    uint3 grp  : SV_GroupID)
{
    int H   = dims[0];
    int W   = dims[1];
    int C   = dims[2];
    int rad = dims[3];

    int lx = int(ltid.x), ly = int(ltid.y);
    int lidx = ly * SSIM_TILE + lx;
    int tx0 = int(grp.x) * SSIM_TILE;
    int ty0 = int(grp.y) * SSIM_TILE;
    int gx = int(gid.x), gy = int(gid.y);
    int taps = 2 * rad + 1;

    for (int c = 0; c < C; ++c) {
        // 1. halo load. halo[col,row] = global (tx0-rad+col, ty0-rad+row)
        for (int i = lidx; i < SSIM_HALO * SSIM_HALO; i += SSIM_TILE * SSIM_TILE) {
            int col = i % SSIM_HALO;
            int row = i / SSIM_HALO;
            int hx = tx0 - rad + col;
            int hy = ty0 - rad + row;
            bool inb = (hx >= 0 && hx < W && hy >= 0 && hy < H);
            int gidx = (hy * W + hx) * C + c;
            s_img1[i] = inb ? img1[gidx] : 0.0;
            s_img2[i] = inb ? img2[gidx] : 0.0;
        }
        GroupMemoryBarrierWithGroupSync();

        // 2. horizontal pass (output column c0 × halo row r)
        for (int j = lidx; j < SSIM_TILE * SSIM_HALO; j += SSIM_TILE * SSIM_TILE) {
            int c0 = j % SSIM_TILE;
            int r  = j / SSIM_TILE;
            int base = r * SSIM_HALO + c0;
            float aX = 0.0, aX2 = 0.0, aY = 0.0, aY2 = 0.0, aXY = 0.0;
            for (int k = 0; k < taps; ++k) {
                float w = gauss[k];
                float a = s_img1[base + k];
                float b = s_img2[base + k];
                aX  += w * a;
                aX2 += w * a * a;
                aY  += w * b;
                aY2 += w * b * b;
                aXY += w * a * b;
            }
            s_hX[j] = aX; s_hX2[j] = aX2; s_hY[j] = aY; s_hY2[j] = aY2; s_hXY[j] = aXY;
        }
        GroupMemoryBarrierWithGroupSync();

        // 3. vertical pass (1 thread = 1 output pixel)
        if (gx < W && gy < H) {
            float sX = 0.0, sX2 = 0.0, sY = 0.0, sY2 = 0.0, sXY = 0.0;
            for (int m = 0; m < taps; ++m) {
                float w = gauss[m];
                int pidx = (ly + m) * SSIM_TILE + lx;
                sX  += w * s_hX[pidx];
                sX2 += w * s_hX2[pidx];
                sY  += w * s_hY[pidx];
                sY2 += w * s_hY2[pidx];
                sXY += w * s_hXY[pidx];
            }
            ssim_map[(gy * W + gx) * C + c] = half(ssim_pixel(sX, sX2, sXY, sY, sY2));
        }
        GroupMemoryBarrierWithGroupSync();   // before the next c reuses shared memory
    }
}
