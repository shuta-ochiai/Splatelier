// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The InstantGS app variant's appearance terms (not upstream; InstantGSViewGains.swift): Splatelier's
// per-view photometric gains (PhotometricGains.swift) on InstantGS's training draws. Every kernel that changes state
// skips once the draw's pair overflow flag is set, as the training kernels do, so a replayed call starts from the
// state its first encoding saw.

struct ViewGainParams
{
	uint B;              // views of the draw
	uint views;          // views of the scene (the gains' count)
	float rate;          // PhotometricGainConfig.rate
	float max_log_gain;  // PhotometricGainConfig.maxLogGain
	uint W, H;
	uint view_index[kMaxBatchViews];   // the draw's views in the scene
};

// PhotometricGains.logGain / gain for the draw's views: exp(stored − mean of the stored log gains), [B, 3]. Also clears
// the fit sums of the draw.
kernel void igs_variant_view_gains(const device float* log_gains [[buffer(0)]], const device float* log_sum [[buffer(1)]],
	constant ViewGainParams& a [[buffer(2)]], device float* gains [[buffer(3)]], device float* sums [[buffer(4)]],
	uint i [[thread_position_in_grid]])
{
	if (i >= a.B * 3u)
		return;
	const uint b = i / 3u, c = i - b * 3u;
	const float mean = log_sum[c] / float(max(1u, a.views));
	gains[i] = metal::precise::exp(log_gains[a.view_index[b] * 3u + c] - mean);
	sums[2u * i] = 0.0f;
	sums[2u * i + 1u] = 0.0f;
}

// Σ render·image and Σ render² per view and channel over the draw's pixels (the render before the gain), into
// sums [B, 3, 2]. One threadgroup of 256 threads per (row block, view); threads walk the block's pixels.
kernel void igs_variant_gain_sums(const device half* color_px2 [[buffer(0)]], const device uchar* targets [[buffer(1)]],
	constant ViewGainParams& a [[buffer(2)]], constant ulong* view_offsets [[buffer(3)]], device atomic_float* sums [[buffer(4)]],
	const device uint* pair_overflow [[buffer(5)]],
	uint2 group [[threadgroup_position_in_grid]], uint2 groups [[threadgroups_per_grid]],
	uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
	uint warp [[simdgroup_index_in_threadgroup]])
{
	threadgroup float partial[8][6];
	if (pair_overflow[0] != 0u)
		return;
	const uint b = group.y;
	const uint W = a.W, H = a.H;
	const uint pixels = W * H;
	const uint plane = W * 2u * pixel2Rows(H);
	const device uchar* target = targets + view_offsets[b];
	float s[6] = {0, 0, 0, 0, 0, 0};
	for (uint p = group.x * 256u + tid; p < pixels; p += groups.x * 256u)
	{
		const uint y = p / W, x = p - y * W;
		const uint color_id = 2u * (W * (y >> 1) + x) + (y & 1u);
		for (uint c = 0; c < 3u; ++c)
		{
			const float r = float(color_px2[(b * 3u + c) * plane + color_id]);
			const float t = byteToNormalized(target[c * pixels + p]);
			s[2u * c] += r * t;
			s[2u * c + 1u] += r * r;
		}
	}
	for (uint k = 0; k < 6u; ++k)
	{
		const float v = simd_sum(s[k]);
		if (lane == 0u)
			partial[warp][k] = v;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (tid < 6u)
	{
		float v = 0.0f;
		for (uint w = 0; w < 8u; ++w)
			v += partial[w][tid];
		atomic_fetch_add_explicit(sums + b * 6u + tid, v, memory_order_relaxed);
	}
}

// PhotometricGains.fit for the draw's views in order: each view's stored log gain moves `rate` of the way from its
// gain (mean removed) to the closed-form fit log(Σrt / Σr²), clamped to ±max_log_gain (a channel with no render or
// image in it fits 0), and the sum of the stored log gains follows.
kernel void igs_variant_gain_fit(device float* log_gains [[buffer(0)]], device float* log_sum [[buffer(1)]],
	constant ViewGainParams& a [[buffer(2)]], const device float* sums [[buffer(3)]],
	const device uint* pair_overflow [[buffer(4)]], uint i [[thread_position_in_grid]])
{
	if (i != 0u || pair_overflow[0] != 0u)
		return;
	const float count = float(max(1u, a.views));
	for (uint b = 0; b < a.B; ++b)
	{
		const uint v = a.view_index[b];
		float target[3] = {0.0f, 0.0f, 0.0f};
		for (uint c = 0; c < 3u; ++c)
		{
			const float cross = sums[b * 6u + 2u * c], square = sums[b * 6u + 2u * c + 1u];
			if (!(square > 1e-6f) || !(cross > 1e-6f))
				continue;
			target[c] = min(a.max_log_gain, max(-a.max_log_gain, metal::precise::log(cross / square)));
		}
		float moved[3], old[3];
		for (uint c = 0; c < 3u; ++c)
		{
			old[c] = log_gains[v * 3u + c];
			const float gain = old[c] - log_sum[c] / count;
			moved[c] = old[c] + a.rate * (target[c] - gain);
		}
		for (uint c = 0; c < 3u; ++c)
		{
			log_gains[v * 3u + c] = moved[c];
			log_sum[c] += moved[c] - old[c];
		}
	}
}

// ---- the free-space term's gradient in float ------------------------------------------------------------------------
//
// The term penalises F = Σ_i m_i α_i Π_{j<i} (1 − α_j), the alpha of the splats that lie in front of the pixel's test
// depth (m_i, `freeSpaceFloating`). A float pass of its own, after the bucket backward, adds its gradient to the same
// projected-gradient records the fused preprocess-backward + Adam step reads (dL/dmean2D, dL/dconic, dL/dopacity), in
// the records' units. It leaves out the abs mean-gradient sums of the densification statistics: there its gradient
// would select the floaters it removes for clones and splits. With α = 2^power, power = c_x dx² + 2 c_y dx dy + c_z dy²
// + log2(opacity) (the packed conic in −½·log2(e) units, the conic c as the bucket backward prepares it, dx = mean −
// pixel), the per-pixel weight dp = 128 · dL/dF · α · dF/dα (the bucket backward's d_power for a cotangent entering as
// its colour behind) is summed over the tile's pixels per splat and turned into the record's fields by the bucket
// backward's formulas and scales. The splats of a pixel are the forward's: its tile's list up to its last contributor,
// those with power ≥ −8. F is computed in float (a first walk), α in float from the packed records. One threadgroup per
// tile (16 × 8 pixels), one thread per pixel.

struct AlphaBackwardParams
{
	uint W, H;
	uint horizontal_blocks;
	uint tiles_per_image;
	uint P;                  // Gaussians per camera
	float pair_inv_scale;    // 1 / pixelGradientScale(H · W)
	float fs_cotangent;      // dL/dF per pixel (weight · pgs / (B · W · H))
	float margin_abs, margin_rel;
	float fx, fy;            // the draw's pinhole (principal point at the frame's centre)
};

// The free-space term's test depth for a view of the draw: its eroded MVS map (offset into the draw's maps, size and
// pinhole); valid 0 where the view has none.
struct FreeSpaceView
{
	uint offset, width, height, valid;
	float fx, fy, cx, cy;
};

constant constexpr int kAlphaTile = BLOCK_X * BLOCK_Y;

// Whether a splat lies in front of the pixel's test depth D by more than the margin: its depth along the camera ray
// r = (ru, rv, 1), t = rᵀ A μ / rᵀ A r (the ray's point of largest density, A = Σ⁻¹ in the camera frame, b = A μ),
// clamped to the centre's depth ± 3 of its largest scale (floater-eval's splat depth).
inline bool freeSpaceFloating(float4 c, float4 d, float4 e, float ru, float rv, float D, float margin)
{
	const float rar = ru * (c.x * ru + 2.0f * (c.y * rv + c.z)) + rv * (c.w * rv + 2.0f * d.x) + d.y;
	const float rb = ru * d.z + rv * d.w + e.x;
	const float t = rar > 0.0f ? clamp(rb / rar, e.y, e.z) : e.y;
	return D - t >= margin;
}

// The free-space term's per-splat data for each camera of the draw: A = Σ⁻¹ in the camera frame (InstantGS's
// world-view matrix, exp of the log scales, the normalised quaternion), b = A μ_cam, and the centre's depth ± 3 of its
// largest scale. One thread per (camera, Gaussian); records at cam · P + idx as the draw's.
kernel void igs_variant_fs_prepare(const device float* xyz [[buffer(0)]], const device float* log_scale [[buffer(1)]],
	const device float4* rotation [[buffer(2)]], constant float* world_view [[buffer(3)]],
	constant uint2& counts [[buffer(4)]], device float4* out [[buffer(5)]], uint2 gid [[thread_position_in_grid]])
{
	const uint P = counts.x, B = counts.y;
	if (gid.x >= P || gid.y >= B)
		return;
	const uint i = gid.x;
	constant float* m = world_view + 16u * gid.y;
	const float3 p = float3(xyz[3u * i], xyz[3u * i + 1u], xyz[3u * i + 2u]);
	const float3 mu = float3(m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12], m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
		m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]);
	const float3 s = exp(float3(log_scale[3u * i], log_scale[3u * i + 1u], log_scale[3u * i + 2u]));
	float4 q = rotation[i];
	q *= rsqrt(max(dot(q, q), 1e-30f));
	const float r = q.x, x = q.y, y = q.z, z = q.w;
	// The rotation's columns (world frame), then in the camera frame (W's rows: m[0], m[4], m[8] ...).
	const float3 c0 = float3(1.f - 2.f * (y * y + z * z), 2.f * (x * y + r * z), 2.f * (x * z - r * y));
	const float3 c1 = float3(2.f * (x * y - r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z + r * x));
	const float3 c2 = float3(2.f * (x * z + r * y), 2.f * (y * z - r * x), 1.f - 2.f * (x * x + y * y));
	const float3 w0 = float3(m[0], m[4], m[8]), w1 = float3(m[1], m[5], m[9]), w2 = float3(m[2], m[6], m[10]);
	const float3 k0 = float3(dot(w0, c0), dot(w1, c0), dot(w2, c0)) / s.x;
	const float3 k1 = float3(dot(w0, c1), dot(w1, c1), dot(w2, c1)) / s.y;
	const float3 k2 = float3(dot(w0, c2), dot(w1, c2), dot(w2, c2)) / s.z;
	// A = Σ_k k kᵀ.
	const float a00 = k0.x * k0.x + k1.x * k1.x + k2.x * k2.x, a01 = k0.x * k0.y + k1.x * k1.y + k2.x * k2.y;
	const float a02 = k0.x * k0.z + k1.x * k1.z + k2.x * k2.z, a11 = k0.y * k0.y + k1.y * k1.y + k2.y * k2.y;
	const float a12 = k0.y * k0.z + k1.y * k1.z + k2.y * k2.z, a22 = k0.z * k0.z + k1.z * k1.z + k2.z * k2.z;
	const float3 b = float3(a00 * mu.x + a01 * mu.y + a02 * mu.z, a01 * mu.x + a11 * mu.y + a12 * mu.z,
		a02 * mu.x + a12 * mu.y + a22 * mu.z);
	const float reach = 3.0f * max(s.x, max(s.y, s.z));
	const uint o = 3u * (gid.y * P + i);
	out[o] = float4(a00, a01, a02, a11);
	out[o + 1u] = float4(a12, a22, b.x, b.y);
	out[o + 2u] = float4(b.z, mu.z - reach, mu.z + reach, 0.0f);
}

// The free-space term's erosion of a view's MVS map: a measured pixel keeps the nearest depth of its 5 x 5
// neighbourhood if at least half of the neighbourhood (inside the map) is measured, else none (0).
kernel void igs_variant_fs_erode(const device float* depth [[buffer(0)]], device float* out [[buffer(1)]],
	constant uint2& size [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
	const int w = int(size.x), h = int(size.y), x = int(gid.x), y = int(gid.y);
	float eroded = 0.0f;
	if (depth[y * w + x] > 0.0f)
	{
		float best = INFINITY;
		int valid = 0, total = 0;
		for (int yy = max(y - 2, 0); yy <= min(y + 2, h - 1); ++yy)
			for (int xx = max(x - 2, 0); xx <= min(x + 2, w - 1); ++xx)
			{
				const float v = depth[yy * w + xx];
				++total;
				if (v > 0.0f)
				{
					++valid;
					best = min(best, v);
				}
			}
		if (2 * valid >= total)
			eroded = best;
	}
	out[y * w + x] = eroded;
}

kernel void igs_variant_alpha_backward(
	const device uint2* ranges [[buffer(0)]],
	const device uint* point_list [[buffer(1)]],
	const device uint* max_contrib [[buffer(2)]],
	const device uint* n_contrib [[buffer(3)]],
	const device Mean2DConicOpacity* means2D_conic_opacity [[buffer(4)]],
	const device RGBOpacity* rgb_opacity [[buffer(5)]],
	device float* dL_dmean2D_conic_color [[buffer(6)]],
	device float* dL_dopacity [[buffer(7)]],
	constant AlphaBackwardParams& a [[buffer(8)]],
	const device uint* pair_overflow [[buffer(9)]],
	const device float4* fs_splats [[buffer(10)]],
	const device float* fs_depth [[buffer(11)]],
	constant FreeSpaceView* fs_views [[buffer(12)]],
	device atomic_float* fs_sums [[buffer(13)]],
	uint group_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
	uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]])
{
	threadgroup float4 splat_a[kAlphaTile];     // mean x, mean y, c_x, c_y
	threadgroup float4 splat_b[kAlphaTile];     // c_z (prepared), log2 opacity, gid (bits), -
	threadgroup float4 splat_c[kAlphaTile];     // A00, A01, A02, A11
	threadgroup float4 splat_d[kAlphaTile];     // A12, A22, b0, b1
	threadgroup float4 splat_e[kAlphaTile];     // b2, z lo, z hi, -
	threadgroup float partial[kAlphaTile / 32][kAlphaTile][6];
	threadgroup atomic_uint live_pixels;
	threadgroup float front[kAlphaTile / 32];   // the largest D - margin of each SIMD group's pixels
	threadgroup atomic_int last_candidate;      // the end of the part of the list that can float
	if (pair_overflow[0] != 0u)
		return;
	const uint tile_id = group_id;
	const uint cam = tile_id / a.tiles_per_image;
	const uint local_tile = tile_id - cam * a.tiles_per_image;
	// The free-space records exist for the cameras the term runs on (a map bound); others never read them.
	const bool fs_cam = fs_views[cam].valid != 0u;
	const uint tile_y = local_tile / a.horizontal_blocks, tile_x = local_tile - tile_y * a.horizontal_blocks;
	const uint x = tile_x * uint(BLOCK_X) + tid % uint(BLOCK_X), y = tile_y * uint(BLOCK_Y) + tid / uint(BLOCK_X);
	const bool inside = x < a.W && y < a.H;
	int last = 0;
	// The pixel's test depth D (0: none), its margin and its camera ray (x, y, 1).
	float D = 0.0f, margin = 0.0f;
	const float ru = (float(x) + 0.5f - 0.5f * float(a.W)) / a.fx, rv = (float(y) + 0.5f - 0.5f * float(a.H)) / a.fy;
	if (inside)
	{
		const uint px2_count = a.W * pixel2Rows(a.H);
		last = int(n_contrib[cam * 2u * px2_count + 2u * ((y >> 1) * a.W + x) + (y & 1u)] & kContributorMask);
		if (fs_cam)
		{
			const FreeSpaceView m = fs_views[cam];
			const float mu = floor(ru * m.fx + m.cx), mv = floor(rv * m.fy + m.cy);
			if (mu >= 0.0f && mv >= 0.0f && mu < float(m.width) && mv < float(m.height))
				D = max(fs_depth[m.offset + uint(mv) * m.width + uint(mu)], 0.0f);
			margin = max(a.margin_abs, a.margin_rel * D);
		}
	}
	if (tid == 0u)
		atomic_store_explicit(&live_pixels, 0u, memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (simd_any(D > 0.0f && last > 0) && lane == 0u)
		atomic_fetch_add_explicit(&live_pixels, 1u, memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (atomic_load_explicit(&live_pixels, memory_order_relaxed) == 0u)
		return;
	const uint2 range = ranges[tile_id];
	int n = min(int(range.y - range.x), int(max_contrib[tile_id]));
	// A splat floats only if the front end of its depth range (e.y) passes the test, and the splats behind the last one
	// that floats add nothing to F or to its gradient. So the walks end at the last splat whose range passes for any
	// pixel of the tile (a little slack keeps the bound on the safe side of the rounding), and a tile without one is
	// done.
	const float own_bound = simd_max(D > 0.0f && last > 0 ? D - margin + 1e-4f * D : -INFINITY);
	if (lane == 0u)
		front[warp] = own_bound;
	if (tid == 0u)
		atomic_store_explicit(&last_candidate, 0, memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	float bound = -INFINITY;
	for (int w = 0; w < kAlphaTile / 32; ++w)
		bound = max(bound, front[w]);
	int candidate = 0;
	for (int i = int(tid); i < n; i += kAlphaTile)
		if (fs_splats[3u * point_list[range.x + uint(i)] + 2u].y <= bound)
			candidate = i + 1;
	candidate = simd_max(candidate);
	if (lane == 0u)
		atomic_fetch_max_explicit(&last_candidate, candidate, memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	n = atomic_load_explicit(&last_candidate, memory_order_relaxed);
	if (n == 0)
		return;
	const float px = float(x), py = float(y);

	// The first walk: the pixel's floating alpha F = Σ T_j α_j over the splats whose depth along the ray lies in front
	// of D by more than the margin.
	float T = 1.0f, F = 0.0f;
	for (int base = 0; base < n; base += kAlphaTile)
	{
		const int count = min(kAlphaTile, n - base);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (int(tid) < count)
		{
			const uint g = point_list[range.x + uint(base) + tid];
			const Mean2DConicOpacity mco = means2D_conic_opacity[g];
			const float4 c = unpackConicOpacity(mco);
			const float w = conicCholesky(c).w;
			splat_a[tid] = float4(mco.xy.x, mco.xy.y, c.x, c.y);
			splat_b[tid] = float4(min(c.z, -(w * w)), float(rgb_opacity[g].bo.y), as_type<float>(g), 0.0f);
			if (fs_cam)
			{
				splat_c[tid] = fs_splats[3u * g];
				splat_d[tid] = fs_splats[3u * g + 1u];
				splat_e[tid] = fs_splats[3u * g + 2u];
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		for (int j = 0; j < count && base + j < last; ++j)
		{
			const float4 sa = splat_a[j], sb = splat_b[j];
			const float dx = sa.x - px, dy = sa.y - py;
			const float power = fma(sa.z * dx, dx, fma(2.0f * sa.w * dx, dy, fma(sb.x * dy, dy, sb.y)));
			if (power >= kMinAlphaLog2)
			{
				const float alpha = exp2(power);
				if (D > 0.0f && freeSpaceFloating(splat_c[j], splat_d[j], splat_e[j], ru, rv, D, margin))
					F += T * alpha;
				T *= 1.0f - alpha;
			}
		}
	}
	// Without floating alpha on the pixel the gradient is zero (no splat floats there).
	const float KF = F > 0.0f ? kHalfColorScale * a.fs_cotangent : 0.0f;
	// Σ F per view (the term's value, for the log), one atomic per SIMD group.
	const float f = simd_sum(F);
	if (lane == 0u && f != 0.0f)
		atomic_fetch_add_explicit(fs_sums + cam, f, memory_order_relaxed);
	// A tile without floating alpha on any pixel skips the second walk (every thread has read the first flag).
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (tid == 0u)
		atomic_store_explicit(&live_pixels, 0u, memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (simd_any(KF != 0.0f) && lane == 0u)
		atomic_fetch_add_explicit(&live_pixels, 1u, memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (atomic_load_explicit(&live_pixels, memory_order_relaxed) == 0u)
		return;
	float T_run = 1.0f, F_run = 0.0f;

	// bucketReductionLane's scales.
	const float kConicReductionScale = -0.5f * kHalfColorInvScale;
	const float kMeanUnits = 2.0f / kLog2e;
	const float pis = a.pair_inv_scale;
	const float scale_mean_x = -1.0f * float(a.W) * kConicReductionScale * kMeanUnits * pis;
	const float scale_mean_y = -1.0f * float(a.H) * kConicReductionScale * kMeanUnits * pis;
	const float scale_conic = kConicReductionScale * pis;
	const float scale_opacity = kHalfColorInvScale * pis;

	// The second walk: each splat's weights, summed per SIMD group, then over the tile.
	for (int base = 0; base < n; base += kAlphaTile)
	{
		const int count = min(kAlphaTile, n - base);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (int(tid) < count)
		{
			const uint g = point_list[range.x + uint(base) + tid];
			const Mean2DConicOpacity mco = means2D_conic_opacity[g];
			const float4 c = unpackConicOpacity(mco);
			const float w = conicCholesky(c).w;
			splat_a[tid] = float4(mco.xy.x, mco.xy.y, c.x, c.y);
			splat_b[tid] = float4(min(c.z, -(w * w)), float(rgb_opacity[g].bo.y), as_type<float>(g), 0.0f);
			if (fs_cam)
			{
				splat_c[tid] = fs_splats[3u * g];
				splat_d[tid] = fs_splats[3u * g + 1u];
				splat_e[tid] = fs_splats[3u * g + 2u];
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		for (int j = 0; j < count; ++j)
		{
			const float4 sa = splat_a[j], sb = splat_b[j];
			const float dx = sa.x - px, dy = sa.y - py;
			float dp = 0.0f;
			if (KF != 0.0f && base + j < last)
			{
				const float power = fma(sa.z * dx, dx, fma(2.0f * sa.w * dx, dy, fma(sb.x * dy, dy, sb.y)));
				if (power >= kMinAlphaLog2)
				{
					const float alpha = exp2(power);
					// dF/dα_j = m_j T_j − (F − F_≤j) / (1 − α_j), F_≤j the floating alpha up to and with j.
					const bool floating = freeSpaceFloating(splat_c[j], splat_d[j], splat_e[j], ru, rv, D, margin);
					const float own = floating ? T_run : 0.0f;
					F_run += own * alpha;
					dp = KF * alpha * (own - (F - F_run) / (1.0f - alpha));
					T_run *= 1.0f - alpha;
				}
			}
			float sums[6] = {0, 0, 0, 0, 0, 0};
			if (simd_any(dp != 0.0f))
			{
				sums[0] = simd_sum(dp);
				sums[1] = simd_sum(dp * dx);
				sums[2] = simd_sum(dp * dy);
				sums[3] = simd_sum(dp * dx * dx);
				sums[4] = simd_sum(dp * dx * dy);
				sums[5] = simd_sum(dp * dy * dy);
			}
			if (lane < 6u)
				partial[warp][j][lane] = sums[lane];
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (int(tid) < count)
		{
			float S[6] = {0, 0, 0, 0, 0, 0};
			for (uint w = 0; w < uint(kAlphaTile / 32); ++w)
				for (int k = 0; k < 6; ++k)
					S[k] += partial[w][tid][k];
			const float4 sa = splat_a[tid], sb = splat_b[tid];
			const uint g = as_type<uint>(sb.z);
			const float V = S[1], U = S[2];
			device float* record = dL_dmean2D_conic_color + g * uint(kProjectedGradRecordFloats);
			atomicAddNonZero(record, 0u, fma(sa.z, V, sa.w * U) * scale_mean_x);
			atomicAddNonZero(record, 1u, fma(sb.x, U, sa.w * V) * scale_mean_y);
			atomicAddNonZero(record, 2u, S[3] * scale_conic);
			atomicAddNonZero(record, 3u, S[4] * scale_conic);
			atomicAddNonZero(record, 4u, S[5] * scale_conic);
			atomicAddNonZero(dL_dopacity, g - cam * a.P, S[0] * scale_opacity * exp2(-sb.y));
		}
	}
}
