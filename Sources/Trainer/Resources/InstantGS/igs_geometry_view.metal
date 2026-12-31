// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The geometric regularization of one view on compact data (InstantGSNativeGeometry+Compact.swift; not upstream).
// The math is that of the kernels it replaces, which stay as its reference: project_to_screen, tile_binning,
// gof_depth (the surface depth, its bracket, its search grid and its gradient), rasterize_fwd / rasterize_bwd (the
// normal composite), geo_reg and igs_geo_combine. What differs is what is read and written, and when:
//   - The Gaussians in view are put in order of depth once (equal quantised depths in index order), and everything a
//     view needs of one lies at its rank in that order. The tile pairs are emitted in rank order, so a stable sort by
//     the tile alone gives the tile lists of a sort by tile and depth.
//   - One walk over a sample's tile list composites the normals, brackets the depth, and keeps the ray terms of the
//     Gaussians that can matter up to the bracket's end in threadgroup memory. The search runs on those.
//   - The search is the replaced one's passes over the same points with the same sums, but measures T only at the two
//     points around a guess of the crossing (from the ends found so far), which is nearly always enough for a pass.
//   - The backwards of the depth and of the composite share one walk over the Gaussians that the forward listed for a
//     sample, and one kernel takes the sums of a Gaussian through frame, projection and normal to its parameters.
//   - Everything per pixel is per sample.
//
// Every SIMD group here has 32 lanes (Apple GPUs from A14 on), as in the kernels replaced. Contraction to fused
// multiply-adds is allowed, as in those kernels, and unlike in the rest of this folder. This file comes last.

#pragma METAL fp contract(on)

// The view also has the composite and lists its Gaussians for the backward (false: a multi-view neighbour, whose
// surface depth is all that is needed).
constant bool kGVCompositeValue [[function_constant(20)]];
constant bool kGVComposite = is_function_constant_defined(kGVCompositeValue) ? kGVCompositeValue : true;

// Only the marked samples are searched (a multi-view neighbour: igs_mv_marks); the others get no surface.
constant bool kGVMarkedValue [[function_constant(22)]];
constant bool kGVMarked = is_function_constant_defined(kGVMarkedValue) && kGVMarkedValue;

struct GVView {
    uint n, width, height, tile_size;
    uint tiles_x, tiles_y, stride, offset;
    uint ws, hs, depth_shift, depth_max;    // samples across and down; the quantised depth
    uint near_bits, far_bits;               // the projection's depth range, as float bits
    uint rank_bits, passes;                 // tile pair = tile << rank_bits | rank; search passes
    uint profile, entries_cap;              // GaussianSurfaceDepth's profile; capacity of the samples' lists
    float near_plane;                       // of the surface depth
    float fx, fy, cx, cy;
    float m[12];                            // world to camera, row by row
};

// ---- one Gaussian ---------------------------------------------------------------------------------

// The expressions from here to igs_gv_pack are those of the kernels replaced, statement by statement: contraction works
// within a statement, and a thin Gaussian's conic keeps only a few digits, so that another rounding of its frame gives
// a visibly different one.
struct GVRotation { float3 r0, r1, r2; float4 unit; float inverse; };    // rows; the unit quaternion; 1 / norm

static inline GVRotation gv_rotation(float4 q) {
    GVRotation R;
    R.inverse = rsqrt(q.y * q.y + q.z * q.z + q.w * q.w + q.x * q.x);
    float w = q.x * R.inverse, x = q.y * R.inverse, y = q.z * R.inverse, z = q.w * R.inverse;
    R.unit = float4(w, x, y, z);
    float x2 = x * x, y2 = y * y, z2 = z * z, xy = x * y, xz = x * z, yz = y * z, wx = w * x, wy = w * y, wz = w * z;
    R.r0 = float3(1.0f - 2.0f * (y2 + z2), 2.0f * (xy - wz), 2.0f * (xz + wy));
    R.r1 = float3(2.0f * (xy + wz), 1.0f - 2.0f * (x2 + z2), 2.0f * (yz - wx));
    R.r2 = float3(2.0f * (xz - wy), 2.0f * (yz + wx), 1.0f - 2.0f * (x2 + y2));
    return R;
}

static inline float gv_dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline float3 gv_rotate(GVRotation R, float3 x) { return float3(gv_dot(R.r0, x), gv_dot(R.r1, x), gv_dot(R.r2, x)); }
static inline float3 gv_rotate_transposed(GVRotation R, float3 x) {
    return float3(R.r0.x * x.x + R.r1.x * x.y + R.r2.x * x.z, R.r0.y * x.x + R.r1.y * x.y + R.r2.y * x.z,
                  R.r0.z * x.x + R.r1.z * x.y + R.r2.z * x.z);
}

static inline float gv_opacity(float logit) {
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(logit)));
    return logit < 0.0f ? y : 1.0f - y;
}

static inline float3 gv_row(constant GVView& v, uint r) { return float3(v.m[4 * r], v.m[4 * r + 1], v.m[4 * r + 2]); }
static inline float3 gv_translation(constant GVView& v) { return float3(v.m[3], v.m[7], v.m[11]); }
static inline float3 gv_camera_centre(constant GVView& v) {
    return -float3(v.m[0] * v.m[3] + v.m[4] * v.m[7] + v.m[8] * v.m[11],
                   v.m[1] * v.m[3] + v.m[5] * v.m[7] + v.m[9] * v.m[11],
                   v.m[2] * v.m[3] + v.m[6] * v.m[7] + v.m[10] * v.m[11]);
}

// The rows of J R_view (gs_math's persp_proj: J from the mean clamped to the frustum widened by 0.3) and what the
// backward needs of them.
struct GVJacobian { float3 k0, k1; float2 centre; float2 clamped; bool2 free; float rz; };

static inline GVJacobian gv_jacobian(constant GVView& v, float3 mean) {
    GVJacobian j;
    float rz = 1.0f / mean.z;
    float tan_x = 0.5f * float(v.width) / v.fx, tan_y = 0.5f * float(v.height) / v.fy;
    float2 high = float2((float(v.width) - v.cx) / v.fx + 0.3f * tan_x, (float(v.height) - v.cy) / v.fy + 0.3f * tan_y);
    float2 low = -float2(v.cx / v.fx + 0.3f * tan_x, v.cy / v.fy + 0.3f * tan_y);
    float2 ratio = mean.xy * rz;
    j.clamped = min(high, max(low, ratio));
    j.free = j.clamped == ratio;
    float3 v2 = gv_row(v, 2);
    j.k0 = (v.fx * rz) * (gv_row(v, 0) - j.clamped.x * v2);
    j.k1 = (v.fy * rz) * (gv_row(v, 1) - j.clamped.y * v2);
    j.centre = float2(v.fx * mean.x * rz + v.cx, v.fy * mean.y * rz + v.cy);
    j.rz = rz;
    return j;
}

struct GVProjection { float2 centre; float3 conic; float z; int2 radii; };    // radii 0: not in the view

struct GVCovariance { float c00, c01, c02, c11, c12, c22; };

// gs_math's quat_scale_to_cov3d and the covariance of world_to_cam.
static inline GVCovariance gv_camera_covariance(constant GVView& v, GVRotation R, float3 s) {
    float3 a = R.r0 * s, b = R.r1 * s, c = R.r2 * s;
    GVCovariance w;
    w.c00 = gv_dot(a, a); w.c01 = gv_dot(a, b); w.c02 = gv_dot(a, c);
    w.c11 = gv_dot(b, b); w.c12 = gv_dot(b, c); w.c22 = gv_dot(c, c);
    float3 v0 = gv_row(v, 0), v1 = gv_row(v, 1), v2 = gv_row(v, 2);
    float3 x = float3(w.c00, w.c01, w.c02), y = float3(w.c01, w.c11, w.c12), z = float3(w.c02, w.c12, w.c22);
    float3 m0 = float3(gv_dot(v0, x), gv_dot(v0, y), gv_dot(v0, z));
    float3 m1 = float3(gv_dot(v1, x), gv_dot(v1, y), gv_dot(v1, z));
    float3 m2 = float3(gv_dot(v2, x), gv_dot(v2, y), gv_dot(v2, z));
    GVCovariance o;
    o.c00 = gv_dot(m0, v0); o.c01 = gv_dot(m0, v1); o.c02 = gv_dot(m0, v2);
    o.c11 = gv_dot(m1, v1); o.c12 = gv_dot(m1, v2); o.c22 = gv_dot(m2, v2);
    return o;
}

// project_to_screen_fwd: the centre, the inverse of the 2D covariance (plus 0.3 px²), and the radii.
static inline GVProjection gv_project(constant GVView& v, float3 mean, GVRotation R, float3 s, float opacity) {
    GVProjection p;
    float mx = v.m[0] * mean.x + v.m[1] * mean.y + v.m[2] * mean.z + v.m[3];
    float my = v.m[4] * mean.x + v.m[5] * mean.y + v.m[6] * mean.z + v.m[7];
    p.z = v.m[8] * mean.x + v.m[9] * mean.y + v.m[10] * mean.z + v.m[11];
    float near = as_type<float>(v.near_bits), far = as_type<float>(v.far_bits), mz = max(p.z, near);
    GVCovariance c = gv_camera_covariance(v, R, s);
    float W = float(v.width), H = float(v.height), fx = v.fx, fy = v.fy, cx = v.cx, cy = v.cy;
    float rz = 1.0f / mz;
    float rz2 = rz * rz;
    float wide_x = 0.3f * (0.5f * W / fx);
    float wide_y = 0.3f * (0.5f * H / fy);
    float j00 = fx * rz;
    float j02 = -fx * (mz * min((W - cx) / fx + wide_x, max(-(cx / fx + wide_x), mx * rz))) * rz2;
    float j11 = fy * rz;
    float j12 = -fy * (mz * min((H - cy) / fy + wide_y, max(-(cy / fy + wide_y), my * rz))) * rz2;
    float t01 = j00 * c.c01 + j02 * c.c12;
    float t02 = j00 * c.c02 + j02 * c.c22;
    float t11 = j11 * c.c11 + j12 * c.c12;
    float t12 = j11 * c.c12 + j12 * c.c22;
    float a = (j00 * c.c00 + j02 * c.c02) * j00 + t02 * j02;
    float b = t01 * j11 + t02 * j12;
    float d = t11 * j11 + t12 * j12;
    a = a + 0.3f;
    d = d + 0.3f;
    float det = a * d - b * b;
    float inverse = 1.0f / max(det, 1e-9f);
    p.centre = float2(fx * mx * rz + cx, fy * my * rz + cy);
    p.conic = float3(d * inverse, -b * inverse, a * inverse);
    p.radii = 0;
    if (p.z >= near && p.z <= far && det > 0.0f && opacity >= 4.0f / 255.0f) {
        float extend = min(3.33f, sqrt(2.0f * log(opacity / (4.0f / 255.0f))));
        int2 r = int2(ceil(extend * sqrt(max(0.0f, float2(a, d)))));
        if (float(max(r.x, r.y)) <= 4.0f * float(max(v.width, v.height))) p.radii = r;
    }
    return p;
}

// tile_aabb's box (xMin, yMin, xMax, yMax); false: no tile.
static inline bool gv_box(constant GVView& v, GVProjection p, thread int4& box) {
    if (p.radii.x <= 0 || p.radii.y <= 0) return false;
    float size = float(v.tile_size);
    int2 low = max(int2(0), int2(floor((p.centre - float2(p.radii)) / size)));
    int2 high = min(int2(int(v.tiles_x) - 1, int(v.tiles_y) - 1), int2(floor((p.centre + float2(p.radii)) / size)));
    box = int4(low, high);
    return low.x <= high.x && low.y <= high.y;
}

// tile_binning.slang's ellipse_x_range and scanline_tile_range: the tiles an ellipse reaches in one row (or column).
static inline float2 gv_ellipse_range(float a, float b, float c, float rr, float y0, float y1) {
    float det = a * c - b * b, slope = -b / a, reach = sqrt(rr / a);
    if (det > 1e-3f * a * c) {
        float top = sqrt(rr * a / det);
        if (y0 > top || y1 < -top) return float2(1.0f, -1.0f);
        float at = -b / c * sqrt(rr * c / det);
        float v0 = clamp(-at, y0, y1), v1 = clamp(at, y0, y1);
        float left = slope * v0 - sqrt(max(0.0f, a * rr - det * v0 * v0)) / a;
        float right = slope * v1 + sqrt(max(0.0f, a * rr - det * v1 * v1)) / a;
        float pad = 1e-3f * reach;
        return float2(left - pad, right + pad);
    }
    float m0 = slope * y0, m1 = slope * y1;
    return float2(min(m0, m1) - reach, max(m0, m1) + reach);
}

struct GVScan { float2 centre; float3 conic; float rr; int2 radii; int4 box; float size; bool rows; };

static inline GVScan gv_scan(constant GVView& v, float2 centre, float3 conic, float opacity, int2 radii, int4 box) {
    GVScan s;
    float extend = min(3.33f, sqrt(2.0f * log(opacity * 63.75f)));
    s.centre = centre; s.conic = conic; s.rr = extend * extend; s.radii = radii; s.box = box; s.size = float(v.tile_size);
    s.rows = box.w - box.y <= box.z - box.x;
    return s;
}

static inline int2 gv_scanline(thread const GVScan& s, int line) {
    float u = s.rows ? s.centre.x : s.centre.y, w = s.rows ? s.centre.y : s.centre.x;
    float reach = float(s.rows ? s.radii.y : s.radii.x);
    int low = s.rows ? s.box.x : s.box.y, high = s.rows ? s.box.z : s.box.w;
    float w0 = max(float(line) * s.size - w, -reach), w1 = min(float(line) * s.size + s.size - w, reach);
    float2 r = gv_ellipse_range(s.rows ? s.conic.x : s.conic.z, s.conic.y, s.rows ? s.conic.z : s.conic.x, s.rr, w0, w1);
    if (!(r.x <= r.y)) return int2(1, 0);
    return int2(max(int(floor((r.x + u) / s.size)), low), min(int(floor((r.y + u) / s.size)), high));
}

// ---- the Gaussians in view, in order of depth -----------------------------------------------------

// Which Gaussians are in view (a bit each, 32 to a word, and the words' counts for a scan), and their quantised depths.
kernel void igs_gv_visible(const device packed_float3* xyz [[buffer(0)]], const device packed_float4* rotation [[buffer(1)]],
                           const device packed_float3* log_scale [[buffer(2)]], const device float* logit [[buffer(3)]],
                           constant GVView& v [[buffer(4)]], device uint* words [[buffer(5)]],
                           device uint* counts [[buffer(6)]], device uint* depths [[buffer(7)]],
                           uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    bool visible = false;
    if (i < v.n) {
        float opacity = gv_opacity(logit[i]);
        if (opacity >= 4.0f / 255.0f) {
            GVProjection p = gv_project(v, float3(xyz[i]), gv_rotation(float4(rotation[i])),
                                        metal::precise::exp(float3(log_scale[i])), opacity);
            int4 box;
            visible = gv_box(v, p, box);
            if (visible) {
                uint bits = clamp(as_type<uint>(p.z), v.near_bits, v.far_bits);
                depths[i] = min((bits - v.near_bits) >> v.depth_shift, v.depth_max);
            }
        }
    }
    uint word = ballot(visible);
    if (lane == 0 && i < v.n) {
        words[i >> 5] = word;
        counts[i >> 5] = popcount(word);
    }
}

// Their sort keys (quantised depth, index) in index order, and their number in total[0]; total[1], the pairs, cleared.
kernel void igs_gv_keys(const device uint* words [[buffer(0)]], const device uint* starts [[buffer(1)]],
                        const device uint* depths [[buffer(2)]], constant GVView& v [[buffer(3)]],
                        device ulong* keys [[buffer(4)]], device uint* total [[buffer(5)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= v.n) return;
    uint word = words[i >> 5], bit = 1u << (i & 31u), at = starts[i >> 5];
    if ((word & bit) != 0u) keys[at + popcount(word & (bit - 1u))] = (ulong(depths[i]) << 32) | ulong(i);
    if (i + 1 == v.n) {
        total[0] = at + popcount(word);
        total[1] = 0u;
    }
}

struct GVDraw { packed_float2 centre; packed_float3 conic; float opacity; };
struct GVFrame { packed_float3 m0, m1, m2, og; };    // gof_prepare: the rows of S⁻¹Rᵀ, and S⁻¹Rᵀ (camera - mean)
struct GVBox { ushort x0, y0, x1, y1, rx, ry; };

// What the view needs of the Gaussian at each rank, its tile count, and the sum of those in total[1].
kernel void igs_gv_pack(const device ulong* keys [[buffer(0)]], device atomic_uint* total [[buffer(1)]],
                        constant GVView& v [[buffer(2)]], const device packed_float3* xyz [[buffer(3)]],
                        const device packed_float4* rotation [[buffer(4)]], const device packed_float3* log_scale [[buffer(5)]],
                        const device float* logit [[buffer(6)]], device uint* index [[buffer(7)]],
                        device GVDraw* draws [[buffer(8)]], device float* nearest [[buffer(9)]],
                        device GVFrame* frames [[buffer(10)]], device GVBox* boxes [[buffer(11)]],
                        device uint* counts [[buffer(12)]],
                        device packed_half3* normals [[buffer(13), function_constant(kGVComposite)]],
                        uint r [[thread_position_in_grid]]) {
    // The grid is whole thread groups: the threads past the last Gaussian only take part in the sum.
    uint count = 0;
    if (r < atomic_load_explicit(&total[0], memory_order_relaxed)) {
        uint i = uint(keys[r] & 0xffffffffUL);
        index[r] = i;
        float3 mean = float3(xyz[i]), s = metal::precise::exp(float3(log_scale[i]));
        float opacity = gv_opacity(logit[i]);
        GVRotation R = gv_rotation(float4(rotation[i]));
        GVProjection p = gv_project(v, mean, R, s, opacity);
        int4 box;
        if (gv_box(v, p, box)) {
            GVScan scan = gv_scan(v, p.centre, p.conic, opacity, p.radii, box);
            int last = scan.rows ? box.w : box.z;
            for (int line = scan.rows ? box.y : box.x; line <= last; ++line) {
                int2 range = gv_scanline(scan, line);
                count += uint(max(0, range.y - range.x + 1));
            }
            boxes[r] = GVBox { ushort(box.x), ushort(box.y), ushort(box.z), ushort(box.w), ushort(p.radii.x), ushort(p.radii.y) };
        }
        draws[r].centre = p.centre;
        draws[r].conic = p.conic;
        draws[r].opacity = opacity;

        float3 inverse = 1.0f / max(s, 1e-9f), centre = gv_camera_centre(v), away = centre - mean;
        float3 m0 = float3(R.r0.x, R.r1.x, R.r2.x) * inverse.x;
        float3 m1 = float3(R.r0.y, R.r1.y, R.r2.y) * inverse.y;
        float3 m2 = float3(R.r0.z, R.r1.z, R.r2.z) * inverse.z;
        frames[r].m0 = m0; frames[r].m1 = m1; frames[r].m2 = m2;
        frames[r].og = float3(gv_dot(m0, away), gv_dot(m1, away), gv_dot(m2, away));
        float3 along = gv_rotate_transposed(R, gv_row(v, 2));
        float3 sz = s * along;
        float extent = 3.0f * sqrt(gv_dot(sz, sz));
        nearest[r] = p.z - extent;

        if (kGVComposite) {
            float3 d = mean - centre;
            float3 b = gv_rotate_transposed(R, d) / max(s * s, float3(1e-20f));
            float3 n = gv_rotate(R, b);
            float len = sqrt(max(dot(n, n), 1e-30f));
            float flip = dot(n, d) > 0.0f ? -1.0f : 1.0f;
            float3 turned = n * float3(flip / len);
            normals[r] = half3(float3(gv_dot(gv_row(v, 0), turned), gv_dot(gv_row(v, 1), turned), gv_dot(gv_row(v, 2), turned)));
        }
    }
    if (r < v.n) counts[r] = count;
    uint sum = simd_sum(count);
    if (simd_is_first() && sum != 0u) atomic_fetch_add_explicit(&total[1], sum, memory_order_relaxed);
}

// ---- the tile lists -------------------------------------------------------------------------------

// The tile pairs of each Gaussian in view, as tile << rank_bits | rank, at its place in the counts' scan. Where the
// recount finds fewer tiles than the count, the places left get a tile past the last one.
template <typename Key>
kernel void gv_emit(const device GVDraw* draws [[buffer(0)]], const device GVBox* boxes [[buffer(1)]],
                    const device uint* counts [[buffer(2)]], const device uint* starts [[buffer(3)]],
                    constant GVView& v [[buffer(4)]], constant uint& listed [[buffer(5)]], device Key* pairs [[buffer(6)]],
                    uint r [[thread_position_in_grid]]) {
    if (r >= listed) return;
    uint count = counts[r];
    if (count == 0u) return;
    GVBox b = boxes[r];
    GVScan scan = gv_scan(v, float2(draws[r].centre), float3(draws[r].conic), draws[r].opacity, int2(b.rx, b.ry),
                          int4(b.x0, b.y0, b.x1, b.y1));
    device Key* out = pairs + starts[r];
    uint k = 0;
    int last = scan.rows ? scan.box.w : scan.box.z;
    for (int line = scan.rows ? scan.box.y : scan.box.x; line <= last; ++line) {
        int2 range = gv_scanline(scan, line);
        for (int j = range.x; j <= range.y && k < count; ++j) {
            uint tile = scan.rows ? uint(line) * v.tiles_x + uint(j) : uint(j) * v.tiles_x + uint(line);
            out[k++] = (Key(tile) << v.rank_bits) | Key(r);
        }
    }
    for (; k < count; ++k) out[k] = (Key(v.tiles_x * v.tiles_y) << v.rank_bits) | Key(r);
}
template [[host_name("igs_gv_emit_32")]] kernel decltype(gv_emit<uint>) gv_emit<uint>;
template [[host_name("igs_gv_emit_64")]] kernel decltype(gv_emit<ulong>) gv_emit<ulong>;

// igs_radix_histogram and igs_radix_scatter on 32-bit keys.
struct GVRadix { uint count, shift, bits, blocks; };

kernel void igs_gv_histogram(const device uint* keys [[buffer(0)]], constant GVRadix& a [[buffer(1)]],
                             device uint* hist [[buffer(2)]], uint block [[threadgroup_position_in_grid]],
                             uint t [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint counts[kRadixDigits];
    atomic_store_explicit(&counts[t], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint first = block * kRadixTileItems, mask = (1u << a.bits) - 1u;
    for (uint r = 0; r < kRadixRounds; ++r) {
        const uint i = first + r * kRadixThreads + t;
        if (i < a.count) atomic_fetch_add_explicit(&counts[(keys[i] >> a.shift) & mask], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t <= mask) hist[t * a.blocks + block] = atomic_load_explicit(&counts[t], memory_order_relaxed);
}

kernel void igs_gv_scatter(const device uint* keys_in [[buffer(0)]], constant GVRadix& a [[buffer(1)]],
                           const device uint* offsets [[buffer(2)]], device uint* keys_out [[buffer(3)]],
                           uint block [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint kGroups = kRadixThreads / 32;
    threadgroup uint sg_count[kGroups][kRadixDigits];
    threadgroup uint run[kRadixDigits];
    const uint first = block * kRadixTileItems, mask = (1u << a.bits) - 1u;
    if (t <= mask) run[t] = offsets[t * a.blocks + block];
    for (uint r = 0; r < kRadixRounds; ++r) {
        // Past the last key in every block but the last: nothing to do for the whole group.
        if (first + r * kRadixThreads >= a.count) break;
        for (uint s = 0; s < kGroups; ++s) sg_count[s][t] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint i = first + r * kRadixThreads + t;
        const bool live = i < a.count;
        const uint key = live ? keys_in[i] : 0u, digit = (key >> a.shift) & mask;
        uint same = ballot(live);
        for (uint b = 0; b < a.bits; ++b) {
            const uint ones = ballot(((digit >> b) & 1u) != 0u);
            same &= ((digit >> b) & 1u) != 0u ? ones : ~ones;
        }
        const uint below = same & ((1u << lane) - 1u);
        const uint rank = popcount(below);
        if (live && below == 0u) sg_count[sg][digit] = popcount(same);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint acc = t <= mask ? run[t] : 0u;
        for (uint s = 0; s < kGroups; ++s) {
            const uint c = sg_count[s][t];
            sg_count[s][t] = acc;
            acc += c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) keys_out[sg_count[sg][digit] + rank] = key;
        run[t] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The first pair of each tile in the sorted pairs, and their end behind the last tile (pairs of no tile lie past it).
template <typename Key>
kernel void gv_ranges(const device Key* pairs [[buffer(0)]], constant GVView& v [[buffer(1)]],
                      constant uint& count [[buffer(2)]], device uint* offsets [[buffer(3)]],
                      uint t [[thread_position_in_grid]]) {
    if (t > v.tiles_x * v.tiles_y) return;
    uint low = 0, high = count;
    while (low < high) {
        uint mid = (low + high) >> 1;
        if (uint(pairs[mid] >> v.rank_bits) < t) low = mid + 1; else high = mid;
    }
    offsets[t] = low;
}
template [[host_name("igs_gv_ranges_32")]] kernel decltype(gv_ranges<uint>) gv_ranges<uint>;
template [[host_name("igs_gv_ranges_64")]] kernel decltype(gv_ranges<ulong>) gv_ranges<ulong>;

// ---- a sample's ray through the Gaussians ---------------------------------------------------------

constant constexpr float kGVMinAlpha = 0.00392157f;          // gof_depth's kMinAlpha
constant constexpr float kGVMaxAlpha = 0.99f;
constant constexpr float kGVCompositeCut = 0.01568627f;      // rasterize_fwd's 4 / 255
constant constexpr float kGVStop = 1e-4f;                    // rasterize_fwd stops below this transmittance
constant constexpr float kGVLogHalf = -0.6931471805599453f;
constant constexpr uint kGVDeep = 12;                        // ray terms a lane keeps of its places in the tile list
constant constexpr uint kGVChunks = 32;                      // chunks of 32 list entries with bits for the backward
constant constexpr float kGVLead = 0.0f;                     // the first guess, in widths before the Gaussian that crosses
constant constexpr uint kGVInDepth = 1u << 31, kGVInComposite = 1u << 30;
constant constexpr uint kGVRank = (1u << 30) - 1u;
constant constexpr uint kGVNoList = 0xffffffffu;

struct GVRay { float2 pixel; float3 d; };

static inline GVRay gv_ray(constant GVView& v, uint2 sample) {
    GVRay r;
    r.pixel = float2(sample * v.stride + v.offset) + 0.5f;
    float x = (r.pixel.x - v.cx) / v.fx, y = (r.pixel.y - v.cy) / v.fy;
    r.d = float3(v.m[0] * x + v.m[4] * y + v.m[8], v.m[1] * x + v.m[5] * y + v.m[9], v.m[2] * x + v.m[6] * y + v.m[10]);
    return r;
}

// Half the squared distance to the projected centre in standard deviations.
static inline float gv_footprint(const device GVDraw& g, float2 pixel, thread float2& at) {
    at = pixel - float2(g.centre);
    return 0.5f * (g.conic[0] * at.x * at.x + g.conic[2] * at.y * at.y) + g.conic[1] * at.x * at.y;
}

// The 1D Gaussian on the ray: peak alpha (0: none), its depth, and A (g(t) = peak exp(-A (t - depth)² / 2)).
struct GVTerm { float peak, at, A; };

// The ray's squared distance to the centre in standard deviations, D, is also |og|² - B² / A. Both of those are about
// (distance / thickness)², so that for a thin Gaussian their difference in single precision is off by several units.
static inline GVTerm gv_term(float3 dg, float3 og, float opacity, float near) {
    GVTerm e;
    float A = dot(dg, dg);
    float B = dot(og, dg);
    e.A = A;
    e.peak = 0.0f;
    e.at = 0.0f;
    if (A > 1e-20f) {
        e.at = -B / A;
        if (e.at >= near) {
            float3 across = cross(og, dg);
            float D = dot(across, across) / A;
            float a = min(kGVMaxAlpha, opacity * exp(-0.5f * D));
            e.peak = a < kGVMinAlpha ? 0.0f : a;
        }
    }
    return e;
}

static inline GVTerm gv_term(const device GVFrame& f, float3 d, float opacity, float near) {
    return gv_term(float3(dot(float3(f.m0), d), dot(float3(f.m1), d), dot(float3(f.m2), d)), float3(f.og), opacity, near);
}

// gof_depth's transmittanceAt.
static inline float gv_transmittance(GVTerm e, float t, uint profile) {
    float dt = t - e.at;
    float gt = e.peak * exp(-0.5f * e.A * dt * dt);
    if (profile == 0) return dt >= 0.0f ? 1.0f - e.peak : 1.0f - gt;
    float v = sqrt(1.0f - gt);
    return dt <= 0.0f ? v : (1.0f - e.peak) / v;
}

// Depths a pass of the search measures the transmittance at, from the first to the last.
struct GVSpan { float first, last; };

// The term's log transmittance at depth t as a pass over `span` takes it: none where the Gaussian begins behind the span,
// and the final one or none where the whole span lies more than 4σ behind its peak or ahead of it.
static inline float gv_log_transmittance(GVTerm e, float near, float t, GVSpan span, uint profile) {
    if (!(e.peak > 0.0f) || !(near <= span.last)) return 0.0f;
    float sigma4 = 4.0f / sqrt(e.A);
    if (span.first - e.at > sigma4) return log(1.0f - e.peak);
    if (span.last - e.at >= -sigma4) return log(gv_transmittance(e, t, profile));
    return 0.0f;
}

// ∂ log T / ∂ log g of the term at depth u behind its peak, with g(t) = peak exp(-A u² / 2) (logTransmittanceGrad).
static inline float gv_by_g(GVTerm e, float u, uint profile) {
    float gt = e.peak * exp(-0.5f * e.A * u * u);
    float k = profile == 0 ? (u < 0.0f ? 1.0f : 0.0f) : 0.5f;
    return (u < 0.0f ? -k : k) * gt / max(1.0f - gt, 1e-6f);
}

// ∂ log T / ∂t there.
static inline float gv_slope(GVTerm e, float u, uint profile) { return -gv_by_g(e, u, profile) * e.A * u; }

static inline bool gv_negligible_ahead(GVTerm e, float u) {
    return u < 0.0f && e.peak * exp(-0.5f * e.A * u * u) < 1e-4f;
}

// A pass's points over [lo, hi] (gof_depth): nine over the bracket [a, b] the first time, else the seven between the ends;
// after a bracket that the crossing lies ahead of (`beyond` -1) or behind (1), seven at 1, 3, 7 ... 127 times `around`
// from it, no farther than the interval's other end.
struct GVGrid { float start, extent, limit; uint count; int beyond; };

static inline GVGrid gv_grid(uint pass, float lo, float hi, float a, float b, int beyond, float around) {
    GVGrid g;
    g.limit = 0.0f; g.beyond = beyond;
    if (pass == 0 && a < b) { g.start = a; g.extent = b - a; g.count = 9; }
    else if (beyond != 0) { g.start = beyond < 0 ? hi : lo; g.extent = around; g.count = 7; g.limit = beyond < 0 ? lo : hi; }
    else { g.start = lo; g.extent = (hi - lo) / 8.0f; g.count = 7; }
    return g;
}
static inline float gv_point(GVGrid g, uint j) {
    if (g.beyond < 0) return max(g.limit, g.start - g.extent * float((1u << (7u - j)) - 1u));
    if (g.beyond > 0) return min(g.limit, g.start + g.extent * float((1u << (j + 1u)) - 1u));
    if (g.count == 9u) return g.start + g.extent * float(j) / 8.0f;
    return g.start + float(j + 1u) * g.extent;
}

// An end of the interval that holds the crossing: its depth and the transmittance there (`known` false: not measured, it
// is an end of the bracket).
struct GVEnd { float t, T; bool known; };

// One SIMD group per sample: the walk over its tile list, the search, and the list for the backward (see the head).
// `counters`: [0] list entries of all samples, and for the log [1] walks of the searches, [2] samples with more terms than
// kept, [3] samples without a list.
template <typename Key>
kernel void gv_forward(constant GVView& v [[buffer(0)]], const device Key* pairs [[buffer(1)]],
                       const device uint* offsets [[buffer(2)]], const device GVDraw* draws [[buffer(3)]],
                       const device float* nearest [[buffer(4)]], const device GVFrame* frames [[buffer(5)]],
                       device float* depth [[buffer(6)]], device atomic_uint* counters [[buffer(7)]],
                       const device packed_half3* normals [[buffer(8), function_constant(kGVComposite)]],
                       device float* slope [[buffer(9), function_constant(kGVComposite)]],
                       device packed_float3* normal_map [[buffer(10), function_constant(kGVComposite)]],
                       device float* alpha_map [[buffer(11), function_constant(kGVComposite)]],
                       device uint2* lists [[buffer(12), function_constant(kGVComposite)]],
                       device uint* entries [[buffer(13), function_constant(kGVComposite)]],
                       const device uint* marks [[buffer(14), function_constant(kGVMarked)]],
                       uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 kept[kGVDeep * 32];                   // per lane in order: peak, depth, A, nearest depth
    threadgroup ushort places[kGVDeep * 32];                 // their places in the tile list
    threadgroup atomic_uint in_depth[kGVChunks];
    threadgroup uint in_composite[kGVChunks];

    if (kGVMarked && marks[group] == 0u) {
        if (lane == 0) depth[group] = -1.0f;
        return;
    }
    const uint2 sample = uint2(group % v.ws, group / v.ws);
    const GVRay ray = gv_ray(v, sample);
    const uint2 tile = (sample * v.stride + v.offset) / v.tile_size;
    const uint start = offsets[tile.y * v.tiles_x + tile.x], end = offsets[tile.y * v.tiles_x + tile.x + 1];
    const uint chunks = (end - start + 31u) / 32u;
    const Key rank_mask = (Key(1) << v.rank_bits) - Key(1);
    const bool listing = kGVComposite && chunks <= kGVChunks;
    if (listing) {
        atomic_store_explicit(&in_depth[lane], 0u, memory_order_relaxed);
        in_composite[lane] = 0u;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The walk.
    float log_t = 0.0f, far = v.near_plane, crossing = v.near_plane, width = 0.0f;
    bool reached = false, composited = !kGVComposite;
    float transmittance = 1.0f;
    float3 normal = 0.0f;
    uint count = 0, blended = 0;                              // terms of the lane; places up to the last one composited
    for (uint c = 0; c < chunks; ++c) {
        const uint k = start + 32u * c + lane;
        const bool live = k < end;
        const uint r = live ? uint(pairs[k] & rank_mask) : 0u;
        const float near = live ? nearest[r] : INFINITY;
        const bool wanted = live && (!reached || near <= far);
        GVTerm e = { 0.0f, 0.0f, 0.0f };
        float alpha = 0.0f;
        if (wanted || (live && !composited)) {
            const device GVDraw& g = draws[r];
            float2 at;
            float f = gv_footprint(g, ray.pixel, at);
            if (!composited && f >= 0.0f) {
                alpha = min(kGVMaxAlpha, g.opacity * exp(-f));
                if (alpha < kGVCompositeCut) alpha = 0.0f;
            }
            if (wanted && !(f > 12.5f)) e = gv_term(frames[r], ray.d, g.opacity, v.near_plane);
        }
        if (!composited) {
            // One after the other, as rasterize_fwd: few of the 32 have an alpha.
            uint bits = ballot(alpha > 0.0f), shares = 0u;
            const float4 own = alpha > 0.0f ? float4(float3(normals[r]), alpha) : float4(0.0f);
            while (bits != 0u) {
                const uint l = ctz(bits);
                const float4 q = simd_shuffle(own, ushort(l));
                const float next = transmittance * (1.0f - q.w);
                if (next < kGVStop) { composited = true; break; }
                const float weight = transmittance * q.w;
                normal += weight * q.xyz;
                transmittance = next;
                shares |= 1u << l;
                blended = 32u * c + l + 1u;
                bits &= bits - 1u;
            }
            if (listing && lane == 0) in_composite[c] = shares;
        }
        if (!reached) {
            float l = 0.0f, w = 0.0f, reach = v.near_plane;
            if (e.peak > 0.0f) {
                l = log(1.0f - e.peak);
                w = 1.0f / sqrt(e.A);
                reach = v.profile == 0 ? e.at : e.at + 4.0f * w;
            }
            float sum = simd_prefix_exclusive_sum(l) + l;
            uint first = simd_min(l < 0.0f && log_t + sum < kGVLogHalf ? lane : 32u);
            far = max(far, simd_max(lane <= first ? reach : v.near_plane));
            if (first < 32u) {
                crossing = simd_shuffle(e.at, ushort(first));
                width = simd_shuffle(w, ushort(first));
                reached = true;
            } else {
                log_t += simd_sum(l);
            }
        }
        if (e.peak > 0.0f && (!reached || near <= far)) {
            if (count < kGVDeep) {
                kept[32u * count + lane] = float4(e.peak, e.at, e.A, near);
                places[32u * count + lane] = ushort(min(32u * c + lane, 65535u));
            }
            ++count;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint out = group;
    if (kGVComposite && lane == 0) {
        normal_map[out] = normal;
        alpha_map[out] = 1.0f - transmittance;
    }

    // The terms from here on: the ones kept, or the tile list again where a lane has more. Either way each lane goes over
    // its own places of the list in order, so that the sums (a lane's, then the lanes') round as the replaced search's.
    const uint deepest = simd_max(count);
    const bool whole = deepest <= kGVDeep;
    const uint rounds = whole ? deepest : chunks;
    if (!whole && lane == 0) atomic_fetch_add_explicit(&counters[2], 1u, memory_order_relaxed);
#define GV_TERM(round, e, near, place) \
    GVTerm e = { 0.0f, 0.0f, 1.0f }; float near = INFINITY; uint place = 32u * (round) + lane; \
    if (whole) { \
        if ((round) < count) { float4 q = kept[place]; e.peak = q.x; e.at = q.y; e.A = q.z; near = q.w; place = places[place]; } \
    } else if (start + place < end) { \
        uint r = uint(pairs[start + place] & rank_mask); near = nearest[r]; \
        float2 at; \
        if (near <= far && !(gv_footprint(draws[r], ray.pixel, at) > 12.5f)) \
            e = gv_term(frames[r], ray.d, draws[r].opacity, v.near_plane); \
    }

    float found = -1.0f, found_slope = 0.0f;
    if (reached) {
        const float around = 3.0f * width;                   // by itself, so that it is not fused into the sums below
        const float a = max(v.near_plane, crossing - around), b = min(far, crossing + around);
        // The replaced search's passes, each over the points of its grid. The segment a pass keeps lies between the last
        // point where T is at least 0.5 and the first where it is below; a walk measures the two points around a guess
        // of the crossing, which comes from the ends measured so far (log T is nearly linear between them).
        GVEnd lo = { v.near_plane, 1.0f, false }, hi = { far, 0.0f, false };
        float guess = crossing - kGVLead * width;
        uint walks = 0, passes = v.passes;
        int beyond = 0;
        for (uint pass = 0; pass < passes; ++pass) {
            const GVGrid g = gv_grid(pass, lo.t, hi.t, a, b, beyond, around);
            const GVSpan span = { gv_point(g, 0u), gv_point(g, g.count - 1u) };
            uint from = 0, to = g.count;
            while (from < to) {
                ++walks;
                uint s = 0;
                for (uint j = 0; j < g.count; ++j) s += gv_point(g, j) <= guess ? 1u : 0u;
                // From the bracket outwards: most crossings beyond it are close to it.
                if (beyond != 0) s = beyond < 0 ? max(to, 1u) - 1u : from + 1u;
                s = clamp(s, from, to);
                const bool below = s > from, above = s < to;
                const float2 t = float2(below ? gv_point(g, s - 1u) : 0.0f, above ? gv_point(g, s) : 0.0f);
                float2 sum = 0.0f;
                for (uint c = 0; c < rounds; ++c) {
                    GV_TERM(c, e, near, place)
                    if (below) sum.x += gv_log_transmittance(e, near, t.x, span, v.profile);
                    if (above) sum.y += gv_log_transmittance(e, near, t.y, span, v.profile);
                }
                const float2 T = exp(simd_sum(sum));
                if (below) {
                    if (T.x < 0.5f) { to = s - 1u; hi = GVEnd { t.x, T.x, true }; }
                    else { from = s; lo = GVEnd { t.x, T.x, true }; }
                }
                if (above && to >= s) {
                    if (T.y < 0.5f) { to = s; hi = GVEnd { t.y, T.y, true }; }
                    else { from = s + 1u; lo = GVEnd { t.y, T.y, true }; }
                }
                if (lo.known && hi.known) {
                    const float llo = log(lo.T), lhi = log(max(hi.T, 1e-30f));
                    guess = lo.t + (hi.t - lo.t) * (llo > lhi ? (llo - kGVLogHalf) / (llo - lhi) : 0.5f);
                } else if (from < to) {
                    guess = gv_point(g, (from + to) / 2u);
                }
            }
            beyond = pass == 0 && a < b ? (from == 0u ? -1 : from == g.count ? 1 : 0) : 0;
            if (beyond != 0) ++passes;                       // the pass that widens the bracket is an extra one
        }
        if (lane == 0) atomic_fetch_add_explicit(&counters[1], walks, memory_order_relaxed);
        found = 0.5f * (lo.t + hi.t);
        if (hi.known && lo.T > 0.5f && hi.T < 0.5f && hi.t > lo.t) {
            const float llo = log(lo.T), lhi = log(max(hi.T, 1e-30f));
            found = lo.t + (hi.t - lo.t) * (llo - kGVLogHalf) / (llo - lhi);
            found_slope = llo - lhi > 1e-3f ? (lhi - llo) / (hi.t - lo.t) : 0.0f;
        }
    }
    if (lane == 0) depth[out] = found;
    if (!kGVComposite) return;

    // The Gaussians that move the depth, and its slope where the search left it to be summed over them.
    if (reached) {
        float sum = 0.0f;
        for (uint c = 0; c < rounds; ++c) {
            GV_TERM(c, e, near, place)
            if (e.peak > 0.0f && near <= found && !gv_negligible_ahead(e, found - e.at)) {
                if (found_slope == 0.0f) sum += gv_slope(e, found - e.at, v.profile);
                if (listing) atomic_fetch_or_explicit(&in_depth[place >> 5], 1u << (place & 31u), memory_order_relaxed);
            }
        }
        if (found_slope == 0.0f) found_slope = simd_sum(sum);
    }
#undef GV_TERM
    if (lane == 0) slope[out] = found_slope;
    uint2 list = uint2(blended, kGVNoList);
    if (listing) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint own = lane < chunks ? popcount(atomic_load_explicit(&in_depth[lane], memory_order_relaxed) | in_composite[lane]) : 0u;
        uint total = simd_sum(own), first = 0u;
        if (total > 0u && lane == 0) first = atomic_fetch_add_explicit(&counters[0], total, memory_order_relaxed);
        first = simd_broadcast_first(first);
        if (first + total <= v.entries_cap) {
            list = uint2(first, total);
            for (uint c = 0; c < chunks; ++c) {
                uint d = atomic_load_explicit(&in_depth[c], memory_order_relaxed), n = in_composite[c], both = d | n;
                uint bit = 1u << lane;
                if ((both & bit) != 0u)
                    entries[first + popcount(both & (bit - 1u))] = uint(pairs[start + 32u * c + lane] & rank_mask)
                        | ((d & bit) != 0u ? kGVInDepth : 0u) | ((n & bit) != 0u ? kGVInComposite : 0u);
                first += popcount(both);
            }
        }
    }
    if (lane == 0) {
        lists[out] = list;
        if (list.y == kGVNoList) atomic_fetch_add_explicit(&counters[3], 1u, memory_order_relaxed);
    }
}
template [[host_name("igs_gv_forward_32")]] kernel decltype(gv_forward<uint>) gv_forward<uint>;
template [[host_name("igs_gv_forward_64")]] kernel decltype(gv_forward<ulong>) gv_forward<ulong>;

// ---- the backward ---------------------------------------------------------------------------------

// The sums of a rank: the frame (12: the rows of S⁻¹Rᵀ, then og), the opacity, the projected centre (2), the conic
// (3) and the camera normal (3), and what the sum of the opacity's gradients loses to rounding.
constant constexpr uint kGVSums = 22;

// gof_depth_bwd's share of the Gaussian, `scale` = -dL/dt / slope: dL/dog, dL/dM for a fixed mean as og ⊗ point + along ⊗ d,
// and dL/d(opacity). In the Gaussian's space, where a point x from the mean is M x, the ray's point at t is
// v = og + t dg = nearest + u dg, and g and the peak fall with |v|² / 2 and |nearest|² / 2. Written with og and dg apart
// the gradients would be differences of terms (distance / thickness) times as large (gof_depth.slang's frameGrad).
struct GVShare { float3 og, point, along; float opacity; };

static inline GVShare gv_depth_share(GVTerm e, const device GVFrame& f, float3 dg, float opacity, float t, uint profile, float scale) {
    float u = t - e.at;
    float by_g = gv_by_g(e, u, profile);
    float by_peak = u < 0.0f ? 0.0f : -e.peak / max(1.0f - e.peak, 1e-6f);
    bool clamped = e.peak >= kGVMaxAlpha;                    // the peak is a constant there
    float by_v = -by_g, by_nearest = clamped ? by_g : -by_peak;
    float3 m0 = float3(f.m0), m1 = float3(f.m1), m2 = float3(f.m2);
    float3 nearest = cross(dg, cross(float3(f.og), dg)) / e.A;
    float3 v = nearest + u * dg;
    GVShare s;
    s.og = by_v * v + by_nearest * nearest;
    s.og = scale * s.og;
    s.along = (by_v * u) * v;
    s.along = scale * s.along;
    // M⁻¹ nearest: the rows of M = S⁻¹Rᵀ are orthogonal.
    s.point = m0 * (nearest.x / dot(m0, m0)) + m1 * (nearest.y / dot(m1, m1)) + m2 * (nearest.z / dot(m2, m2));
    s.opacity = scale * (clamped ? 0.0f : (by_g + by_peak) / max(opacity, 1e-12f));
    return s;
}

// Adds x to a sum, and what the addition loses to rounding to `lost` (Knuth's two-sum with the value the atomic returns;
// the library is compiled without fast math). A large Gaussian close to the camera has a term of one sign from nearly every
// sample: their plain sum is off by up to 1e-5 of itself.
static inline void gv_add_exactly(device atomic_float* sum, device atomic_float* lost, float x) {
    const float before = atomic_fetch_add_explicit(sum, x, memory_order_relaxed), after = before + x, added = after - before;
    const float rest = (before - (after - added)) + (x - added);
    if (rest != 0.0f) atomic_fetch_add_explicit(lost, rest, memory_order_relaxed);
}

// One SIMD group per sample: the cotangents of its depth and of its normal and alpha, to the sums of the Gaussians
// that the forward listed (or of its whole tile list, where it has no list; each term checks for itself).
template <typename Key>
kernel void gv_backward(constant GVView& v [[buffer(0)]], const device Key* pairs [[buffer(1)]],
                        const device uint* offsets [[buffer(2)]], const device GVDraw* draws [[buffer(3)]],
                        const device float* nearest [[buffer(4)]], const device GVFrame* frames [[buffer(5)]],
                        const device float* depth [[buffer(6)]], const device float* slope [[buffer(7)]],
                        const device packed_half3* normals [[buffer(8)]], const device packed_float3* normal_map [[buffer(9)]],
                        const device float* alpha_map [[buffer(10)]], const device uint2* lists [[buffer(11)]],
                        const device uint* entries [[buffer(12)]], const device float* v_depth [[buffer(13)]],
                        const device packed_float3* v_normal_map [[buffer(14)]], const device float* v_alpha [[buffer(15)]],
                        device atomic_float* sums [[buffer(16)]], uint group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint2 sample = uint2(group % v.ws, group / v.ws);
    const float t = depth[group], vt = v_depth[group], s = slope[group], va = v_alpha[group];
    const float3 vn = float3(v_normal_map[group]);
    const bool moves = t > 0.0f && vt != 0.0f && !(s > -1e-8f), blends = va != 0.0f || any(vn != 0.0f);
    if (!moves && !blends) return;
    const float scale = moves ? -vt / s : 0.0f;
    const GVRay ray = gv_ray(v, sample);
    const uint2 list = lists[group], tile = (sample * v.stride + v.offset) / v.tile_size;
    const bool listed = list.y != kGVNoList;
    const uint start = listed ? list.x : offsets[tile.y * v.tiles_x + tile.x];
    const uint end = listed ? list.x + list.y : offsets[tile.y * v.tiles_x + tile.x + 1];
    const Key rank_mask = (Key(1) << v.rank_bits) - Key(1);

    // The composite's walk from the last entry to the first (rasterize_bwd): the transmittance ahead of the entry, and
    // the normals behind it as they were composited.
    const float left = 1.0f - alpha_map[group];
    float transmittance = left;
    float3 behind = 0.0f;
    for (uint c = (end - start + 31u) / 32u; c-- > 0u;) {
        const uint k = start + 32u * c + lane;
        const uint entry = k >= end ? 0u : listed ? entries[k] : uint(pairs[k] & rank_mask) | kGVInDepth
            | (k - start < list.x ? kGVInComposite : 0u);
        const uint r = entry & kGVRank;
        const bool in_composite = blends && (entry & kGVInComposite) != 0u;
        const bool in_depth = moves && (entry & kGVInDepth) != 0u && nearest[r] <= t;
        float2 at = 0.0f, dcentre = 0.0f;
        float3 conic = 0.0f, dconic = 0.0f, dnormal = 0.0f;
        GVShare share = {};
        float opacity = 0.0f, dopacity = 0.0f, f = 0.0f;
        if (in_composite || in_depth) {
            f = gv_footprint(draws[r], ray.pixel, at);
            conic = float3(draws[r].conic);
            opacity = draws[r].opacity;
        }
        bool adds_composite = false, adds_depth = false;
        if (blends) {
            const float seen = in_composite && f >= 0.0f ? exp(-f) : 0.0f;
            const float raw = opacity * seen;
            float alpha = min(kGVMaxAlpha, raw);
            if (alpha < kGVCompositeCut) alpha = 0.0f;
            adds_composite = alpha > 0.0f;
            const float inverse = 1.0f / max(1e-6f, 1.0f - alpha);
            const float4 own = adds_composite ? float4(float3(normals[r]), alpha) : float4(0.0f);
            float ahead = 0.0f, weight = 0.0f;
            float3 covered = 0.0f;
            for (uint bits = ballot(adds_composite); bits != 0u;) {
                const uint l = 31u - clz(bits);
                const float4 q = simd_shuffle(own, ushort(l));
                transmittance = transmittance * simd_shuffle(inverse, ushort(l));
                const float w = transmittance * q.w;
                if (l == lane) { ahead = transmittance; weight = w; covered = behind; }
                behind += w * q.xyz;
                bits &= ~(1u << l);
            }
            if (adds_composite) {
                dnormal = weight * vn;
                if (raw <= kGVMaxAlpha) {
                    const float rest = left * inverse;
                    const float3 n = own.xyz;
                    const float dalpha = (n.x * ahead - covered.x * inverse) * vn.x + (n.y * ahead - covered.y * inverse) * vn.y
                        + (n.z * ahead - covered.z * inverse) * vn.z + rest * va;
                    const float ds = -opacity * seen * dalpha;
                    dopacity = seen * dalpha;
                    dconic = float3(0.5f * ds * at.x * at.x, ds * at.x * at.y, 0.5f * ds * at.y * at.y);
                    const float ax = conic.x * at.x, bx = conic.y * at.x, cy = conic.z * at.y;
                    dcentre = -ds * float2(ax + conic.y * at.y, bx + cy);
                }
            }
        }
        if (in_depth && !(f > 12.5f)) {
            const device GVFrame& frame = frames[r];
            float3 dg = float3(dot(float3(frame.m0), ray.d), dot(float3(frame.m1), ray.d), dot(float3(frame.m2), ray.d));
            GVTerm e = gv_term(dg, float3(frame.og), opacity, v.near_plane);
            if (e.peak > 0.0f && !gv_negligible_ahead(e, t - e.at)) {
                share = gv_depth_share(e, frame, dg, opacity, t, v.profile, scale);
                dopacity += share.opacity;
                adds_depth = true;
            }
        }
        device atomic_float* sum = sums + kGVSums * r;
#define GV_ADD(i, x) atomic_fetch_add_explicit(sum + (i), (x), memory_order_relaxed)
        if (adds_depth) {
            for (uint row = 0; row < 3; ++row) {
                for (uint c = 0; c < 3; ++c) GV_ADD(3 * row + c, share.og[row] * share.point[c] + share.along[row] * ray.d[c]);
                GV_ADD(9 + row, share.og[row]);
            }
        }
        if (adds_depth || adds_composite) gv_add_exactly(sum + 12, sum + 21, dopacity);
        if (adds_composite) {
            GV_ADD(13, dcentre.x); GV_ADD(14, dcentre.y);
            for (uint c = 0; c < 3; ++c) { GV_ADD(15 + c, dconic[c]); GV_ADD(18 + c, dnormal[c]); }
        }
#undef GV_ADD
    }
}
template [[host_name("igs_gv_backward_32")]] kernel decltype(gv_backward<uint>) gv_backward<uint>;
template [[host_name("igs_gv_backward_64")]] kernel decltype(gv_backward<ulong>) gv_backward<ulong>;

// The sums of a rank through gof_frame_bwd, project_to_screen_bwd and geo_normals_bwd to the Gaussian's mean, scale,
// rotation and opacity, added to the step's buffer (igs_geo_combine's layout and activations).
kernel void igs_gv_gradients(const device float* sums [[buffer(0)]], const device uint* index [[buffer(1)]],
                             constant GVView& v [[buffer(2)]], constant uint& listed [[buffer(3)]],
                             const device packed_float3* xyz [[buffer(4)]], const device packed_float4* rotation [[buffer(5)]],
                             const device packed_float3* log_scale [[buffer(6)]], const device float* logit [[buffer(7)]],
                             device float* out [[buffer(8)]], uint r [[thread_position_in_grid]]) {
    if (r >= listed) return;
    const device float* sum = sums + kGVSums * r;
    float any_sum = 0.0f;
    for (uint c = 0; c < kGVSums; ++c) any_sum = max(any_sum, abs(sum[c]));
    if (any_sum == 0.0f) return;
    const uint i = index[r];
    const float3 mean = float3(xyz[i]), s = metal::precise::exp(float3(log_scale[i])), centre = gv_camera_centre(v);
    const GVRotation R = gv_rotation(float4(rotation[i]));
    const float3 c0 = float3(R.r0.x, R.r1.x, R.r2.x), c1 = float3(R.r0.y, R.r1.y, R.r2.y), c2 = float3(R.r0.z, R.r1.z, R.r2.z);

    // The frame: M = S⁻¹Rᵀ, og = M (camera - mean); the sums of M hold what it moves through og. The columns of dL/dR,
    // dL/d(log scale) and dL/d(mean).
    const float3 inverse = 1.0f / max(s, 1e-9f);
    const float3 dog = float3(sum[9], sum[10], sum[11]);
    const float3 f0 = float3(sum[0], sum[1], sum[2]) * inverse.x;
    const float3 f1 = float3(sum[3], sum[4], sum[5]) * inverse.y;
    const float3 f2 = float3(sum[6], sum[7], sum[8]) * inverse.z;
    float3 g0 = f0, g1 = f1, g2 = f2;
    float3 dscale = -float3(dot(f0, c0), dot(f1, c1), dot(f2, c2));
    float3 dmean = -(dog.x * inverse.x * c0 + dog.y * inverse.y * c1 + dog.z * inverse.z * c2);

    // The projection: C = W Wᵀ + 0.3, W = K R S, K = J R_view, conic = C⁻¹ (with its off-diagonal counted once).
    {
        const float3 t = gv_translation(v);
        const float3 camera = float3(dot(gv_row(v, 0), mean) + t.x, dot(gv_row(v, 1), mean) + t.y, dot(gv_row(v, 2), mean) + t.z);
        const GVJacobian j = gv_jacobian(v, camera);
        const float3 u0 = gv_rotate_transposed(R, j.k0), u1 = gv_rotate_transposed(R, j.k1);
        const float3 s2 = s * s, w0 = u0 * s2, w1 = u1 * s2;
        const float a = dot(u0, w0) + 0.3f, b = dot(u0, w1), d = dot(u1, w1) + 0.3f;
        const float q = 1.0f / max(a * d - b * b, 1e-9f);
        const float qa = d * q, qb = -b * q, qd = a * q;
        const float va = sum[15], vb = 0.5f * sum[16], vd = sum[17];
        // G = -Q V Q.
        const float m00 = qa * va + qb * vb, m01 = qa * vb + qb * vd, m10 = qb * va + qd * vb, m11 = qb * vb + qd * vd;
        const float g00 = -(m00 * qa + m01 * qb), g01 = -(m00 * qb + m01 * qd), g11 = -(m10 * qb + m11 * qd);
        // dL/dR = 2 Kᵀ G (K R S²): column k of it is Σ_rows K_row (G W S)_row,k.
        const float3 h0 = 2.0f * (g00 * w0 + g01 * w1), h1 = 2.0f * (g01 * w0 + g11 * w1);
        g0 += j.k0 * h0.x + j.k1 * h1.x;
        g1 += j.k0 * h0.y + j.k1 * h1.y;
        g2 += j.k0 * h0.z + j.k1 * h1.z;
        dscale += h0 * u0 + h1 * u1;
        // dL/dJ = 2 G J Σ_camera; J's entries: fx/z, -fx x̂/z, fy/z, -fy ŷ/z with x̂ = x/z clamped.
        const float3 e0 = gv_rotate(R, h0), e1 = gv_rotate(R, h1);
        const float3 v0 = gv_row(v, 0), v1 = gv_row(v, 1), v2 = gv_row(v, 2);
        const float d00 = dot(e0, v0), d02 = dot(e0, v2), d11 = dot(e1, v1), d12 = dot(e1, v2);
        const float fx = v.fx * j.rz, fy = v.fy * j.rz, cx = sum[13], cy = sum[14];
        float3 dc;
        dc.x = fx * cx - (j.free.x ? fx * j.rz * d02 : 0.0f);
        dc.y = fy * cy - (j.free.y ? fy * j.rz * d12 : 0.0f);
        dc.z = -j.rz * (fx * (camera.x * cx + d00 - (j.free.x ? 2.0f : 1.0f) * j.clamped.x * d02)
                        + fy * (camera.y * cy + d11 - (j.free.y ? 2.0f : 1.0f) * j.clamped.y * d12));
        dmean += v0 * dc.x + v1 * dc.y + v2 * dc.z;
    }

    // The camera normal: n = R S⁻² Rᵀ d, turned to the camera and normalised.
    {
        const float3 d = mean - centre, a = gv_rotate_transposed(R, d), s2 = max(s * s, 1e-20f), b = a / s2;
        const float3 n = gv_rotate(R, b);
        const float len = sqrt(max(dot(n, n), 1e-30f));
        const float3 unit = n / len;
        const float3 vw = (gv_row(v, 0) * sum[18] + gv_row(v, 1) * sum[19] + gv_row(v, 2) * sum[20])
            * (dot(n, d) > 0.0f ? -1.0f : 1.0f);
        const float3 vn = (vw - unit * dot(unit, vw)) / len;
        const float3 vb = gv_rotate_transposed(R, vn), va = vb / s2;
        g0 += vn * b.x + d * va.x;
        g1 += vn * b.y + d * va.y;
        g2 += vn * b.z + d * va.z;
        dscale -= 2.0f * vb * a * s / (s2 * max(s, 1e-10f));
        dmean += gv_rotate(R, va);
    }

    // dL/dR (its columns g0, g1, g2) to the unit quaternion, and through the normalisation to the stored one.
    const float w = R.unit.x, x = R.unit.y, y = R.unit.z, z = R.unit.w;
    float4 dq;
    dq.x = 2.0f * (z * (g0.y - g1.x) + y * (g2.x - g0.z) + x * (g1.z - g2.y));
    dq.y = 2.0f * (y * (g1.x + g0.y) + z * (g2.x + g0.z) + w * (g1.z - g2.y) - 2.0f * x * (g1.y + g2.z));
    dq.z = 2.0f * (x * (g1.x + g0.y) + z * (g2.y + g1.z) + w * (g2.x - g0.z) - 2.0f * y * (g0.x + g2.z));
    dq.w = 2.0f * (x * (g2.x + g0.z) + y * (g2.y + g1.z) + w * (g0.y - g1.x) - 2.0f * z * (g0.x + g1.y));
    dq = (dq - R.unit * dot(R.unit, dq)) * R.inverse;

    const float o = gv_opacity(logit[i]);
    device float* to = out + 12 * i;
    for (uint c = 0; c < 3; ++c) { to[c] += dmean[c]; to[3 + c] += dscale[c]; }
    for (uint c = 0; c < 4; ++c) to[6 + c] += dq[c];
    to[10] += (sum[12] + sum[21]) * (o * (1.0f - o));
}
