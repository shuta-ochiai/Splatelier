// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The InstantGS app variant's native geometric regularization (not upstream; InstantGSNativeGeometry.swift): the glue
// around Splatelier's own Slang-compiled geometry kernels, which run unchanged on the InstantGS storage. Activations,
// the list of the Gaussians in view (the per-Gaussian work of a view runs on those only), the sort keys of
// Splatelier's tile binning, the largest extent of the surface-depth search, the geometric losses of
// GeometryRegularization.swift (normal consistency against the normals of the surface-depth map, relative MVS depth
// with truncation) with their gradients, and the sum of the gradients into the step's parameter-gradient buffer.

// exp(log scale) and sigmoid(logit) of the live Gaussians (GaussianModel.scales() / opacities()).
kernel void igs_geo_activate(const device float* log_scale [[buffer(0)]], const device float* logit [[buffer(1)]],
                             constant uint& n [[buffer(2)]], device float* scales [[buffer(3)]],
                             device float* opacities [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    // As MLX's exp and sigmoid ops compute them.
    for (uint c = 0; c < 3; ++c) scales[3 * i + c] = metal::precise::exp(log_scale[3 * i + c]);
    float x = logit[i];
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    opacities[i] = x < 0.0f ? y : 1.0f - y;
}

// The tile pairs' total (inclusive end of the exclusive scan) for the sort's count and the host.
kernel void igs_geo_total(const device int* counts [[buffer(0)]], const device uint* starts [[buffer(1)]],
                          constant uint& n [[buffer(2)]], device uint* total [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i != 0) return;
    total[0] = n == 0 ? 0 : starts[n - 1] + uint(counts[n - 1]);
}

// The Gaussians in view: the ones in a tile's list (tile_aabb's count is not 0). The others take no part in a view's
// composites and searches, so their cotangents are zero and so is what the view adds to their gradients. First their
// flags for a scan, then the list in index order, its length in total[1], and behind it one thread group of entries
// that no kernel takes (an index past every Gaussian: the kernels' own bound checks turn it away where a dispatch
// rounds the list up).
kernel void igs_geo_in_view(const device int* counts [[buffer(0)]], constant uint& n [[buffer(1)]],
                            device uint* flags [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    flags[i] = counts[i] > 0 ? 1u : 0u;
}

kernel void igs_geo_in_view_list(const device uint* flags [[buffer(0)]], const device uint* starts [[buffer(1)]],
                                 constant uint& n [[buffer(2)]], device int* list [[buffer(3)]],
                                 device uint* total [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    if (flags[i] != 0) list[starts[i]] = int(i);
    if (i + 1 == n) {
        uint m = starts[i] + flags[i];
        total[1] = m;
        for (uint k = 0; k < 256; ++k) list[m + k] = 0x7fffffff;
    }
}

// Zero cotangents for the view's scatter kernels, at the listed Gaussians (the others are neither added to nor read).
kernel void igs_geo_clear(const device int* list [[buffer(0)]], constant uint& n [[buffer(1)]],
                          device float* v_frames [[buffer(2)]], device float* v_frame_opac [[buffer(3)]],
                          device float* v_means2d [[buffer(4)]], device float* v_conics [[buffer(5)]],
                          device float* v_colors [[buffer(6)]], device float* v_opac [[buffer(7)]],
                          uint j [[thread_position_in_grid]]) {
    uint i = uint(list[j]);
    if (i >= n) return;
    for (uint c = 0; c < 12; ++c) v_frames[12 * i + c] = 0.0f;
    v_frame_opac[i] = 0.0f;
    for (uint c = 0; c < 2; ++c) v_means2d[2 * i + c] = 0.0f;
    for (uint c = 0; c < 3; ++c) {
        v_conics[3 * i + c] = 0.0f;
        v_colors[3 * i + c] = 0.0f;
    }
    v_opac[i] = 0.0f;
}

// (31-bit sort key, Gaussian index) as one ulong, the key in the high word (the sort runs over bits 32..62 only, and
// is stable, so equal keys keep the emission order as Splatelier's sort of the keys does).
kernel void igs_geo_pack_keys(const device int* sort_keys [[buffer(0)]], const device int* gauss [[buffer(1)]],
                              const device uint* total [[buffer(2)]], device ulong* keys [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
    if (i >= total[0]) return;
    keys[i] = (ulong(uint(sort_keys[i])) << 32) | ulong(uint(gauss[i]));
}

kernel void igs_geo_unpack_keys(const device ulong* keys [[buffer(0)]], const device uint* total [[buffer(1)]],
                                constant uint& depth_bits [[buffer(2)]], device int* flatten_ids [[buffer(3)]],
                                device int* sorted_tiles [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= total[0]) return;
    ulong k = keys[i];
    flatten_ids[i] = int(uint(k & 0xffffffffUL));
    sorted_tiles[i] = int(uint(k >> 32) >> depth_bits);
}

// The listed Gaussians' camera normals as halves (three each), for the composite.
kernel void igs_geo_to_half(const device float* in [[buffer(0)]], const device int* list [[buffer(1)]],
                            constant uint& n [[buffer(2)]], device half* out [[buffer(3)]],
                            uint j [[thread_position_in_grid]]) {
    uint i = uint(list[j]);
    if (i >= n) return;
    for (uint c = 0; c < 3; ++c) out[3 * i + c] = half(in[3 * i + c]);
}

// GaussianSurfaceDepth's search parameters: (near plane, the largest extent among the Gaussians in view, profile).
// One threadgroup of 1024.
kernel void igs_geo_depth_params(const device float* extents [[buffer(0)]], const device int* radii [[buffer(1)]],
                                 constant uint& n [[buffer(2)]], constant float2& near_profile [[buffer(3)]],
                                 device float* params [[buffer(4)]], uint t [[thread_position_in_threadgroup]],
                                 uint simd_lane [[thread_index_in_simdgroup]],
                                 uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[32];
    float m = 0.0f;
    for (uint i = t; i < n; i += 1024) {
        if (radii[2 * i] > 0 || radii[2 * i + 1] > 0) m = max(m, extents[i]);
    }
    m = simd_max(m);
    if (simd_lane == 0) partial[simd_id] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        m = simd_max(partial[simd_lane]);
        if (simd_lane == 0) {
            params[0] = near_profile.x;
            params[1] = m;
            params[2] = near_profile.y;
        }
    }
}

// The MVS depth at each sample (GeometryRegularization.mvsSamples): the MVS pixel containing the sample's ray.
struct GeoSampleGrid {
    uint hs, ws, width, stride, offset;
    float fx, fy, cx, cy;        // the draw's pinhole
};

struct GeoMVSParams {
    uint width, height;
    float fx, fy, cx, cy;
};

static inline float geo_x(constant GeoSampleGrid& g, uint j) {
    return (float(j * g.stride + g.offset) + 0.5f - g.cx) / g.fx;
}
static inline float geo_y(constant GeoSampleGrid& g, uint i) {
    return (float(i * g.stride + g.offset) + 0.5f - g.cy) / g.fy;
}

kernel void igs_geo_mvs_samples(const device float* mvs [[buffer(0)]], constant GeoMVSParams& m [[buffer(1)]],
                                constant GeoSampleGrid& g [[buffer(2)]], device float* target [[buffer(3)]],
                                device float* mask [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= g.ws || p.y >= g.hs) return;
    uint s = p.y * g.ws + p.x;
    float v = floor(geo_y(g, p.y) * m.fy + m.cy), u = floor(geo_x(g, p.x) * m.fx + m.cx);
    float d = 0.0f, inside = 0.0f;
    if (u >= 0.0f && v >= 0.0f && u < float(m.width) && v < float(m.height)) {
        d = mvs[uint(v) * m.width + uint(u)];
        inside = 1.0f;
    }
    target[s] = max(d, 1e-3f);
    mask[s] = inside * (d > 0.0f ? 1.0f : 0.0f);
}

// The losses (GeometryRegularization.gradients). stats: [0] normal-mask count, [1] MVS-mask count, [2] valid count
// (uints), [3] Σ normal residual, [4] Σ relative MVS error (floats).
struct GeoLossParams {
    float wn, wm;          // the weights × every (/ views)
    float truncation;      // < 0: none
    uint has_mvs;
};

// The normal ñ of the depth map at an interior sample from central differences of the back-projected points, -(a × b),
// with a and b; false where it is not meaningful (GeometryRegularization.depthNormals' mask).
static inline bool geo_depth_normal(const device float* t, constant GeoSampleGrid& g, uint i, uint j,
                                    thread float3& n, thread float3& a, thread float3& b, thread float& len) {
    uint ws = g.ws;
    float c = t[i * ws + j];
    float tr = t[i * ws + j + 1], tl = t[i * ws + j - 1], td = t[(i + 1) * ws + j], tu = t[(i - 1) * ws + j];
    float xr = geo_x(g, j + 1), xl = geo_x(g, j - 1), xc = geo_x(g, j);
    float yd = geo_y(g, i + 1), yu = geo_y(g, i - 1), yc = geo_y(g, i);
    a = float3(tr * xr - tl * xl, tr * yc - tl * yc, tr - tl);
    b = float3(td * xc - tu * xc, td * yd - tu * yu, td - tu);
    float3 cr = float3(-(a.y * b.z - a.z * b.y), -(a.z * b.x - a.x * b.z), -(a.x * b.y - a.y * b.x));
    len = sqrt(max(dot(cr, cr), 1e-20f));
    n = cr / len;
    bool valid = c > 0.0f && tr > 0.0f && tl > 0.0f && td > 0.0f && tu > 0.0f;
    return valid && abs(a.z) < 0.05f * c && abs(b.z) < 0.05f * c;
}

// The composited normals and alphas and their cotangents lie one per sample (igs_geometry_view.metal), not one per pixel
// of the draw.
constant bool kGeoSampleMapsValue [[function_constant(21)]];
constant bool kGeoSampleMaps = is_function_constant_defined(kGeoSampleMapsValue) && kGeoSampleMapsValue;

static inline uint geo_pixel(constant GeoSampleGrid& g, uint i, uint j) {
    if (kGeoSampleMaps) return i * g.ws + j;
    return (i * g.stride + g.offset) * g.width + (j * g.stride + g.offset);
}

kernel void igs_geo_loss_masks(const device float* t [[buffer(0)]], const device float* normal_map [[buffer(1)]],
                               const device float* alpha [[buffer(2)]], const device float* mvs_target [[buffer(3)]],
                               const device float* mvs_mask [[buffer(4)]], constant GeoSampleGrid& g [[buffer(5)]],
                               constant GeoLossParams& lp [[buffer(6)]], device float* nmask [[buffer(7)]],
                               device float* mmask [[buffer(8)]], device atomic_uint* stats [[buffer(9)]],
                               uint2 p [[thread_position_in_grid]]) {
    if (p.x >= g.ws || p.y >= g.hs) return;
    uint i = p.y, j = p.x, s = i * g.ws + j;
    float ts = t[s];
    bool valid = ts > 0.0f;
    if (valid) atomic_fetch_add_explicit(&stats[2], 1u, memory_order_relaxed);
    float nm = 0.0f;
    if (i >= 1 && j >= 1 && i + 1 < g.hs && j + 1 < g.ws) {
        float3 n, a, b;
        float len;
        if (geo_depth_normal(t, g, i, j, n, a, b, len)) {
            nm = 1.0f;
            uint px = geo_pixel(g, i, j);
            float3 N = float3(normal_map[3 * px], normal_map[3 * px + 1], normal_map[3 * px + 2]);
            atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit((device atomic_float*)&stats[3], alpha[px] - dot(N, n), memory_order_relaxed);
        }
    }
    nmask[s] = nm;
    float mm = 0.0f;
    if (lp.has_mvs != 0 && valid && mvs_mask[s] > 0.0f) {
        float rel = abs(ts - mvs_target[s]) / mvs_target[s];
        if (lp.truncation < 0.0f || rel < lp.truncation) {
            mm = 1.0f;
            atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit((device atomic_float*)&stats[4], rel, memory_order_relaxed);
        }
    }
    mmask[s] = mm;
}

// Per interior sample with a normal: the cotangents of the composited normal and alpha at its pixel, and of a and b
// (ga, gb) for the depth gradient.
kernel void igs_geo_loss_centers(const device float* t [[buffer(0)]], const device float* normal_map [[buffer(1)]],
                                 const device float* nmask [[buffer(2)]], constant GeoSampleGrid& g [[buffer(3)]],
                                 constant GeoLossParams& lp [[buffer(4)]], const device uint* stats [[buffer(5)]],
                                 device float* gab [[buffer(6)]], device float* v_normal_map [[buffer(7)]],
                                 device float* v_alpha [[buffer(8)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= g.ws || p.y >= g.hs) return;
    uint i = p.y, j = p.x, s = i * g.ws + j;
    float3 ga = 0.0f, gb = 0.0f;
    // Every sample pixel is written (0 without a normal), so the strided composite backward, which reads only the
    // sample pixels, needs no cleared full-resolution cotangents.
    uint px = geo_pixel(g, i, j);
    float3 vn = 0.0f;
    float va = 0.0f;
    if (nmask[s] > 0.0f) {
        float3 n, a, b;
        float len;
        geo_depth_normal(t, g, i, j, n, a, b, len);
        float w = lp.wn / max(float(stats[0]), 1.0f);
        float3 N = float3(normal_map[3 * px], normal_map[3 * px + 1], normal_map[3 * px + 2]);
        va = w;
        vn = -w * n;
        // d/dn of -w N·n, through n = c / len (len = sqrt(max(c·c, 1e-20))) and c = -(a × b).
        float3 gn = -w * N;
        float cc = len * len;
        float3 gc = cc > 1e-20f ? (gn - n * dot(n, gn)) / len : gn / len;
        ga = cross(gc, b);
        gb = cross(a, gc);
    }
    v_alpha[px] = va;
    v_normal_map[3 * px] = vn.x;
    v_normal_map[3 * px + 1] = vn.y;
    v_normal_map[3 * px + 2] = vn.z;
    for (uint c = 0; c < 3; ++c) {
        gab[6 * s + c] = ga[c];
        gab[6 * s + 3 + c] = gb[c];
    }
}

// dL/dt at each sample: the normal term through its four neighbours' a / b, and the relative MVS term; zero where the
// depth is invalid.
kernel void igs_geo_loss_depth(const device float* t [[buffer(0)]], const device float* gab [[buffer(1)]],
                               const device float* mmask [[buffer(2)]], const device float* mvs_target [[buffer(3)]],
                               constant GeoSampleGrid& g [[buffer(4)]], constant GeoLossParams& lp [[buffer(5)]],
                               const device uint* stats [[buffer(6)]], device float* v_depth [[buffer(7)]],
                               uint2 p [[thread_position_in_grid]]) {
    if (p.x >= g.ws || p.y >= g.hs) return;
    uint i = p.y, j = p.x, ws = g.ws, s = i * ws + j;
    float ts = t[s];
    if (!(ts > 0.0f)) { v_depth[s] = 0.0f; return; }
    float d = 0.0f;
    float xc = geo_x(g, j), yc = geo_y(g, i);
    // As the right neighbour of (i, j-1): a gets +t·(x_j, y_i, 1); as the left one of (i, j+1): -t·(x_j, y_i, 1).
    if (j >= 1) d += dot(float3(gab[6 * (s - 1)], gab[6 * (s - 1) + 1], gab[6 * (s - 1) + 2]), float3(xc, yc, 1.0f));
    if (j + 1 < ws) d -= dot(float3(gab[6 * (s + 1)], gab[6 * (s + 1) + 1], gab[6 * (s + 1) + 2]), float3(xc, yc, 1.0f));
    // As the lower neighbour of (i-1, j): b gets +t·(x_j, y_i, 1); as the upper one of (i+1, j): -t·(x_j, y_i, 1).
    if (i >= 1) d += dot(float3(gab[6 * (s - ws) + 3], gab[6 * (s - ws) + 4], gab[6 * (s - ws) + 5]), float3(xc, yc, 1.0f));
    if (i + 1 < g.hs) d -= dot(float3(gab[6 * (s + ws) + 3], gab[6 * (s + ws) + 4], gab[6 * (s + ws) + 5]), float3(xc, yc, 1.0f));
    if (lp.has_mvs != 0 && mmask[s] > 0.0f) {
        float diff = ts - mvs_target[s];
        float sgn = diff > 0.0f ? 1.0f : (diff < 0.0f ? -1.0f : 0.0f);
        d += lp.wm / max(float(stats[1]), 1.0f) * sgn / mvs_target[s];
    }
    v_depth[s] = d;
}

// The view's parameter gradients added into the step's buffer (12 floats per Gaussian: xyz, log-scale, rotation,
// logit opacity, unused), with the activation derivatives: surface depth (frames, opacity), the normal composite
// (projection backward, opacity) and the camera normals. At the listed Gaussians: the others have none.
kernel void igs_geo_combine(const device float* scales [[buffer(0)]], const device float* opacities [[buffer(1)]],
                            const device float* d_means_g [[buffer(2)]], const device float* d_quats_g [[buffer(3)]],
                            const device float* d_scales_g [[buffer(4)]], const device float* v_opac_g [[buffer(5)]],
                            const device float* d_means_n [[buffer(6)]], const device float* d_quats_n [[buffer(7)]],
                            const device float* d_scales_n [[buffer(8)]], const device float* v_opac_n [[buffer(9)]],
                            const device float* d_means_f [[buffer(10)]], const device float* d_quats_f [[buffer(11)]],
                            const device float* d_scales_f [[buffer(12)]], constant uint& n [[buffer(13)]],
                            device float* out [[buffer(14)]], const device int* list [[buffer(15)]],
                            uint j [[thread_position_in_grid]]) {
    uint i = uint(list[j]);
    if (i >= n) return;
    device float* o = out + 12 * i;
    for (uint c = 0; c < 3; ++c) {
        o[c] += (d_means_g[3 * i + c] + d_means_n[3 * i + c]) + d_means_f[3 * i + c];
        o[3 + c] += d_scales_g[3 * i + c] * scales[3 * i + c] + d_scales_n[3 * i + c] * scales[3 * i + c]
            + d_scales_f[3 * i + c] * scales[3 * i + c];
    }
    for (uint c = 0; c < 4; ++c) o[6 + c] += (d_quats_g[4 * i + c] + d_quats_n[4 * i + c]) + d_quats_f[4 * i + c];
    float sg = opacities[i] * (1.0f - opacities[i]);
    o[10] += v_opac_g[i] * sg + v_opac_n[i] * sg;
}
