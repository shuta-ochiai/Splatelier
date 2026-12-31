// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// SH color (up to degree 3). The math is in gs_math.slang.
// degree_buf is [active degree (0-3), rest bands per Gaussian in shN (3, 8 or 15)]; the caller
// clamps the degree to what shN holds. Coefficients come in 2 buffers, sh0 and shN, to avoid
// concatenation. shN is not read at degree 0.

import gs_math;

StructuredBuffer<float> dirs;
StructuredBuffer<float> sh0;            // [N, 3]   band 0 (DC)
StructuredBuffer<float> shN;            // [N, R*3] rest bands, shN[i*R*3 + (k-1)*3 + ch]
StructuredBuffer<int> degree_buf;       // [2] : (degree, R)
StructuredBuffer<int> n_buf;            // [1] : N
StructuredBuffer<int> radii;           // [N, 2] (rx, ry). 0 means culled in this view
// Evaluation is fp32, only storage is half. The caller (GaussianRenderer) converts back to fp32 and
// passes it to rasterize.
RWStructuredBuffer<half> colors;

[shader("compute")]
[numthreads(64, 1, 1)]
void sh_eval_deg3_fwd(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    if (int(i) >= n_buf[0]) { return; }
    uint oBase = i * 3;
    // Culled ones (radii = 0) are not rasterized, so skip evaluation and write 0
    if (radii[i * 2 + 0] <= 0 || radii[i * 2 + 1] <= 0) {
        colors[oBase + 0] = half(0.0);
        colors[oBase + 1] = half(0.0);
        colors[oBase + 2] = half(0.0);
        return;
    }
    uint dBase = i * 3;
    uint s0 = i * 3;
    uint rest = uint(degree_buf[1]);
    uint sN = i * rest * 3;
    int deg = degree_buf[0];

    float3 dir = float3(dirs[dBase + 0], dirs[dBase + 1], dirs[dBase + 2]);

    SHBands16 sh;
    sh.b0  = float3(sh0[s0 + 0], sh0[s0 + 1], sh0[s0 + 2]);
    // Inactive bands are 0 (no contribution)
    sh.b1 = float3(0.0); sh.b2 = float3(0.0); sh.b3 = float3(0.0);
    sh.b4 = float3(0.0); sh.b5 = float3(0.0); sh.b6 = float3(0.0);
    sh.b7 = float3(0.0); sh.b8 = float3(0.0);
    sh.b9 = float3(0.0); sh.b10 = float3(0.0); sh.b11 = float3(0.0); sh.b12 = float3(0.0);
    sh.b13 = float3(0.0); sh.b14 = float3(0.0); sh.b15 = float3(0.0);
    if (deg >= 1) {
        sh.b1 = float3(shN[sN + 0],  shN[sN + 1],  shN[sN + 2]);
        sh.b2 = float3(shN[sN + 3],  shN[sN + 4],  shN[sN + 5]);
        sh.b3 = float3(shN[sN + 6],  shN[sN + 7],  shN[sN + 8]);
    }
    if (deg >= 2) {
        sh.b4 = float3(shN[sN + 9],  shN[sN + 10], shN[sN + 11]);
        sh.b5 = float3(shN[sN + 12], shN[sN + 13], shN[sN + 14]);
        sh.b6 = float3(shN[sN + 15], shN[sN + 16], shN[sN + 17]);
        sh.b7 = float3(shN[sN + 18], shN[sN + 19], shN[sN + 20]);
        sh.b8 = float3(shN[sN + 21], shN[sN + 22], shN[sN + 23]);
    }
    if (deg >= 3) {
        sh.b9  = float3(shN[sN + 24], shN[sN + 25], shN[sN + 26]);
        sh.b10 = float3(shN[sN + 27], shN[sN + 28], shN[sN + 29]);
        sh.b11 = float3(shN[sN + 30], shN[sN + 31], shN[sN + 32]);
        sh.b12 = float3(shN[sN + 33], shN[sN + 34], shN[sN + 35]);
        sh.b13 = float3(shN[sN + 36], shN[sN + 37], shN[sN + 38]);
        sh.b14 = float3(shN[sN + 39], shN[sN + 40], shN[sN + 41]);
        sh.b15 = float3(shN[sN + 42], shN[sN + 43], shN[sN + 44]);
    }

    float3 c = sh_eval_deg3(deg, dir, sh);
    colors[oBase + 0] = half(c.x);
    colors[oBase + 1] = half(c.y);
    colors[oBase + 2] = half(c.z);
}
