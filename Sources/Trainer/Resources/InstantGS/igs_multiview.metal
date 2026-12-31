// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The multi-view terms of the geometric regularization (InstantGSMultiView.swift), after Geometry-Grounded Gaussian
// Splatting (Zhang et al., arXiv 2601.17835, App. C eq. 26-32, which takes them from PGSR, Chen et al. 2024). Written
// from the paper's formulas alone; no code from either repository.
//
// A reference sample u with depth t on its ray d (z = 1) and the composited normal n spans the plane n·X = n·(t d). With
// m = n / (t n·d) the plane is m·X = 1, and the homography of eq. 26 takes the ray d' of any pixel of the patch around u
// to the neighbour's camera space as q(d') = R d' + T (m·d') (up to scale), so no matrix is formed. The patch of the
// neighbour photo read at π(q) is compared with the reference patch by NCC (eq. 27), and the sample's weight is
// w = exp(-φ) for φ < 1 px, else 0 (eq. 29), with φ the reprojection error of the cycle through the neighbour's own
// rendered depth at π(q(d)) (eq. 28). L = w_pc mean w (1 - NCC) + w_gc mean w φ over the samples with w > 0.
//
// The derivatives in closed form. All of the patch depends on the geometry through m alone: with J_k = ∂I_n(u_k)/∂m and
// L = 1 - NCC, g = ∂L/∂m = Σ_k (∂L/∂b_k) J_k, and ∂L/∂b_k is linear in a_k and b_k, so g follows from the sums of J,
// a J and b J that one pass over the patch collects. Then ∂L/∂t = -(g·m) / t and ∂L/∂n = (g - (g·m) t d) / (t n·d).

struct MVPairParams {
    GeoSampleGrid ref;            // the reference draw and its samples
    GeoSampleGrid nb;             // the neighbour's
    uint ref_height, nb_height;
    uint radius, step;            // patch: (2 radius + 1)² pixels, `step` pixels apart
    float r00, r01, r02, r10, r11, r12, r20, r21, r22;    // X_nb = R X_ref + T
    float t0, t1, t2;
    float wpc, wgc;               // weights (× every / views)
    float max_error;              // φ above this is not used (1 px)
    float min_cos;                // smallest cosine between the normal and the ray
    float min_variance;           // smallest patch variance of either photo ([0, 1]² units)
    float depth_edge;             // largest relative spread of the 4 neighbour depths interpolated
};

// A photo of the training stack (uint8, CHW) as grey in [0, 1].
kernel void igs_mv_gray(const device uchar* photo [[buffer(0)]], constant uint2& size [[buffer(1)]],
                        device half* gray [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= size.x || p.y >= size.y) return;
    uint i = p.y * size.x + p.x, plane = size.x * size.y;
    float3 c = float3(photo[i], photo[plane + i], photo[2 * plane + i]);
    gray[i] = half(dot(c, float3(0.299f, 0.587f, 0.114f)) / 255.0f);
}

// Bilinear value and gradient of a grey photo at continuous pixel coordinates (pixel i spans [i, i + 1)); the caller
// keeps the four pixels inside.
static inline float3 mv_photo(const device half* gray, uint width, float2 u) {
    float2 q = u - 0.5f, f0 = floor(q), f = q - f0;
    uint i = uint(f0.y) * width + uint(f0.x);
    float a = float(gray[i]), b = float(gray[i + 1]), c = float(gray[i + width]), d = float(gray[i + width + 1]);
    float top = mix(a, b, f.x), bottom = mix(c, d, f.x);
    return float3(mix(top, bottom, f.y), mix(b - a, d - c, f.y), bottom - top);
}

static inline bool mv_inside(float2 u, uint width, uint height) {
    return u.x >= 1.0f && u.y >= 1.0f && u.x <= float(width) - 1.0f && u.y <= float(height) - 1.0f;
}

// The derivative of the pixel π(q) (f q.xy / q.z + c), transposed: a gradient at the pixel taken to one at q.
static inline float3 mv_pixel_transpose(float2 g, float3 q, float2 f) {
    float iz = 1.0f / q.z;
    float gx = g.x * f.x * iz, gy = g.y * f.y * iz;
    return float3(gx, gy, -(gx * q.x + gy * q.y) * iz);
}

struct MVSample {
    float weight;            // 0: not used
    float ncc, error;        // 1 - NCC, φ
    float4 patch_grad;       // ∂(1 - NCC)/∂t, ∂/∂n
    float cycle_grad;        // ∂φ/∂t
};

// A reference sample's plane and where it lands in the neighbour.
struct MVTarget {
    float t, nd;             // depth, n·d
    float3 n, d, q;          // normal, ray, the sample in the neighbour's camera (/ t)
    float2 u, un;            // its pixel in either photo
    uint k;                  // the first of the 2 x 2 neighbour samples around un
    float2 f;                // un between them
};

static inline float3x3 mv_rotation(constant MVPairParams& p) {
    return float3x3(float3(p.r00, p.r10, p.r20), float3(p.r01, p.r11, p.r21), float3(p.r02, p.r12, p.r22));
}

// The tests of reference sample (i, j) that need neither the neighbour's depth nor a photo.
static inline bool mv_target(constant MVPairParams& p, uint i, uint j, const device float* depth,
                             const device float* normal_map, thread MVTarget& a) {
    a.t = depth[i * p.ref.ws + j];
    if (!(a.t > 0.0f)) return false;
    uint px = geo_pixel(p.ref, i, j);
    a.n = float3(normal_map[3 * px], normal_map[3 * px + 1], normal_map[3 * px + 2]);
    a.d = float3(geo_x(p.ref, j), geo_y(p.ref, i), 1.0f);
    a.nd = dot(a.n, a.d);
    // The composite faces the camera (n·d < 0) and is not seen at a grazing angle.
    if (!(a.nd < 0.0f) || a.nd * a.nd < p.min_cos * p.min_cos * dot(a.n, a.n) * dot(a.d, a.d)) return false;
    a.q = mv_rotation(p) * a.d + float3(p.t0, p.t1, p.t2) / a.t;
    if (!(a.q.z > 1e-6f)) return false;
    a.un = float2(p.nb.fx, p.nb.fy) * a.q.xy / a.q.z + float2(p.nb.cx, p.nb.cy);
    if (!mv_inside(a.un, p.nb.width, p.nb_height)) return false;
    float2 g = (a.un - 0.5f - float(p.nb.offset)) / float(p.nb.stride), g0 = floor(g);
    a.f = g - g0;
    if (g0.x < 0.0f || g0.y < 0.0f || g0.x + 1.0f >= float(p.nb.ws) || g0.y + 1.0f >= float(p.nb.hs)) return false;
    a.k = uint(g0.y) * p.nb.ws + uint(g0.x);
    // The patch lies inside the reference photo.
    a.u = float2(p.ref.fx, p.ref.fy) * a.d.xy + float2(p.ref.cx, p.ref.cy);
    float2 reach = float(p.radius) * float(p.step) + 0.5f;
    return mv_inside(a.u - reach, p.ref.width, p.ref_height) && mv_inside(a.u + reach, p.ref.width, p.ref_height);
}

// One reference sample (i, j): see the header. The neighbour's depth is a constant of the step.
static MVSample mv_sample(constant MVPairParams& p, uint i, uint j, const device float* depth,
                          const device float* normal_map, const device float* nb_depth, const device half* gray,
                          const device half* nb_gray) {
    MVSample s;
    s.weight = 0.0f; s.ncc = 0.0f; s.error = 0.0f; s.patch_grad = 0.0f; s.cycle_grad = 0.0f;
    MVTarget a0;
    if (!mv_target(p, i, j, depth, normal_map, a0)) return s;
    const float t = a0.t, nd = a0.nd;
    const float3 n = a0.n, d = a0.d, q = a0.q;
    const float2 u = a0.u, un = a0.un, f = a0.f;
    const uint k = a0.k;
    float3x3 R = mv_rotation(p);
    float3 T = float3(p.t0, p.t1, p.t2);
    float2 fr = float2(p.ref.fx, p.ref.fy), cr = float2(p.ref.cx, p.ref.cy);
    float2 fn = float2(p.nb.fx, p.nb.fy), cn = float2(p.nb.cx, p.nb.cy);
    float3 m = n / (t * nd);

    // The cycle: the sample in the neighbour, the neighbour's surface there, and back.
    float d00 = nb_depth[k], d10 = nb_depth[k + 1], d01 = nb_depth[k + p.nb.ws], d11 = nb_depth[k + p.nb.ws + 1];
    float lo = min(min(d00, d10), min(d01, d11)), hi = max(max(d00, d10), max(d01, d11));
    if (!(lo > 0.0f) || hi - lo > p.depth_edge * lo) return s;
    float tn = mix(mix(d00, d10, f.x), mix(d01, d11, f.x), f.y);
    float3 dn = float3((un - cn) / fn, 1.0f);
    float3 Y = transpose(R) * (tn * dn - T);
    if (!(Y.z > 1e-6f)) return s;
    float2 back = fr * Y.xy / Y.z + cr;
    float error = length(back - u);
    if (!(error < p.max_error)) return s;

    // The patch.
    int radius = int(p.radius);
    uint column = j * p.ref.stride + p.ref.offset, row = i * p.ref.stride + p.ref.offset;
    // The photos relative to the centre's grey: the sums below lose no digits to a common offset.
    float base = float(gray[row * p.ref.width + column]);
    float Sa = 0.0f, Sb = 0.0f, Saa = 0.0f, Sbb = 0.0f, Sab = 0.0f;
    float3 SJ = 0.0f, SaJ = 0.0f, SbJ = 0.0f;
    for (int y = -radius; y <= radius; ++y) {
        for (int x = -radius; x <= radius; ++x) {
            int2 o = int2(x, y) * int(p.step);
            float3 dk = float3(d.xy + float2(o) / fr, 1.0f);
            float3 qk = R * dk + T * dot(m, dk);
            if (!(qk.z > 1e-6f)) return s;
            float2 uk = fn * qk.xy / qk.z + cn;
            if (!mv_inside(uk, p.nb.width, p.nb_height)) return s;
            float a = float(gray[uint(int(row) + o.y) * p.ref.width + uint(int(column) + o.x)]) - base;
            float3 v = mv_photo(nb_gray, p.nb.width, uk);
            float b = v.x - base;
            float3 J = dot(mv_pixel_transpose(v.yz, qk, fn), T) * dk;
            Sa += a; Sb += b; Saa += a * a; Sbb += b * b; Sab += a * b;
            SJ += J; SaJ += a * J; SbJ += b * J;
        }
    }
    float count = float((2 * radius + 1) * (2 * radius + 1));
    float ma = Sa / count, mb = Sb / count;
    float Caa = Saa - Sa * ma, Cbb = Sbb - Sb * mb, Cab = Sab - Sa * mb;
    if (!(Caa > p.min_variance * count) || !(Cbb > p.min_variance * count)) return s;
    float root = sqrt(Caa * Cbb), ncc = Cab / root;

    s.weight = exp(-error);
    s.ncc = 1.0f - ncc;
    s.error = error;
    float3 gm = (ncc / Cbb) * (SbJ - mb * SJ) - (SaJ - ma * SJ) / root;
    float along = dot(gm, m);
    s.patch_grad = float4(-along / t, (gm - along * t * d) / (t * nd));
    if (error > 1e-6f) {
        // φ through the neighbour's point X = tn(un) dn(un), and un through t.
        float3 gX = R * mv_pixel_transpose((back - u) / error, Y, fr);
        float gt = dot(gX, dn);
        float2 slope = float2(mix(d10 - d00, d11 - d01, f.y), mix(d01, d11, f.x) - mix(d00, d10, f.x)) / float(p.nb.stride);
        float2 gu = tn * gX.xy / fn + gt * slope;
        s.cycle_grad = -dot(mv_pixel_transpose(gu, q, fn), T) / (t * t);
    }
    return s;
}

// Marks the neighbour samples whose depth igs_mv_pair can use: the four around each reference sample that passes the
// tests before them and whose own patch has the texture the photo term asks for (the test with some slack, so that no
// rounding decides; a sample without a mark needs no depth).
kernel void igs_mv_marks(constant MVPairParams& p [[buffer(0)]], const device float* depth [[buffer(1)]],
                         const device float* normal_map [[buffer(2)]], const device half* gray [[buffer(3)]],
                         device atomic_uint* marks [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
    if (at.x >= p.ref.ws || at.y >= p.ref.hs) return;
    MVTarget a;
    if (!mv_target(p, at.y, at.x, depth, normal_map, a)) return;
    uint centre = (at.y * p.ref.stride + p.ref.offset) * p.ref.width + at.x * p.ref.stride + p.ref.offset;
    float base = float(gray[centre]), sum = 0.0f, squares = 0.0f;
    int reach = int(p.radius) * int(p.step);
    for (int y = -reach; y <= reach; y += int(p.step)) {
        for (int x = -reach; x <= reach; x += int(p.step)) {
            float v = float(gray[uint(int(centre) + y * int(p.ref.width) + x)]) - base;
            sum += v; squares += v * v;
        }
    }
    float count = float((2 * p.radius + 1) * (2 * p.radius + 1));
    if (!(squares - sum * (sum / count) > 0.99f * p.min_variance * count)) return;
    for (uint k = 0; k < 4; ++k)
        atomic_store_explicit(&marks[a.k + (k & 1u) + (k >> 1) * p.nb.ws], 1u, memory_order_relaxed);
}

// Per sample 8 floats: the weight w, then w ∂(1 - NCC)/∂(t, n), w ∂φ/∂t, and (for the tests) 1 - NCC and φ; and the
// sums: [0] samples used, [1] samples with a depth (uints), [2] Σ w (1 - NCC), [3] Σ w φ, [4] Σ (1 - NCC) (floats).
kernel void igs_mv_pair(constant MVPairParams& p [[buffer(0)]], const device float* depth [[buffer(1)]],
                        const device float* normal_map [[buffer(2)]], const device float* nb_depth [[buffer(3)]],
                        const device half* gray [[buffer(4)]], const device half* nb_gray [[buffer(5)]],
                        device float* grads [[buffer(6)]], device atomic_uint* stats [[buffer(7)]],
                        uint2 at [[thread_position_in_grid]]) {
    if (at.x >= p.ref.ws || at.y >= p.ref.hs) return;
    uint i = at.y * p.ref.ws + at.x;
    MVSample s = mv_sample(p, at.y, at.x, depth, normal_map, nb_depth, gray, nb_gray);
    grads[8 * i] = s.weight;
    for (uint c = 0; c < 4; ++c) grads[8 * i + 1 + c] = s.weight * s.patch_grad[c];
    grads[8 * i + 5] = s.weight * s.cycle_grad;
    grads[8 * i + 6] = s.ncc;
    grads[8 * i + 7] = s.error;
    if (depth[i] > 0.0f) atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
    if (s.weight > 0.0f) {
        atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit((device atomic_float*)&stats[2], s.weight * s.ncc, memory_order_relaxed);
        atomic_fetch_add_explicit((device atomic_float*)&stats[3], s.weight * s.error, memory_order_relaxed);
        atomic_fetch_add_explicit((device atomic_float*)&stats[4], s.ncc, memory_order_relaxed);
    }
}

// The mean's gradients added to the cotangents of the sample's depth and of the composited normal at its pixel.
kernel void igs_mv_apply(constant MVPairParams& p [[buffer(0)]], const device float* grads [[buffer(1)]],
                         const device uint* stats [[buffer(2)]], device float* v_depth [[buffer(3)]],
                         device float* v_normal_map [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
    if (at.x >= p.ref.ws || at.y >= p.ref.hs) return;
    uint i = at.y * p.ref.ws + at.x;
    if (!(grads[8 * i] > 0.0f)) return;
    float scale = 1.0f / max(float(stats[0]), 1.0f);
    v_depth[i] += scale * (p.wpc * grads[8 * i + 1] + p.wgc * grads[8 * i + 5]);
    uint px = geo_pixel(p.ref, at.y, at.x);
    for (uint c = 0; c < 3; ++c) v_normal_map[3 * px + c] += scale * p.wpc * grads[8 * i + 2 + c];
}
