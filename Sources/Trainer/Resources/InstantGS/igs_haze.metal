// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The rendered weights that `HazeSplats` judges the finished splats by (not upstream). Both passes walk the tiles'
// sorted splat lists of a draw that stopped there (`InstantGSRasterizer.DrawSettings.listsOnly`), one threadgroup per
// 16 x 8 tile; nothing is rendered.

// A splat's view depth at its centre and the change of the depth along the image, by view and splat.
struct HazeDepthParams
{
	uint B, P;
	float fx[kMaxBatchViews], fy[kMaxBatchViews];
};

kernel void igs_haze_depth_plane(const device packed_float3* xyz [[buffer(0)]], const device packed_float3* log_scales [[buffer(1)]],
	const device packed_float4* rotations [[buffer(2)]], constant float4x4* views [[buffer(3)]],
	constant HazeDepthParams& a [[buffer(4)]], device packed_float3* planes [[buffer(5)]], uint k [[thread_position_in_grid]])
{
	if (k >= a.B * a.P)
		return;
	const uint b = k / a.P, i = k - b * a.P;
	const float4x4 V = views[b];
	const float3 r0(V[0][0], V[1][0], V[2][0]), r1(V[0][1], V[1][1], V[2][1]), r2(V[0][2], V[1][2], V[2][2]);
	const float4 p = V * float4(float3(xyz[i]), 1.0f);
	planes[k] = float3(p.z, 0.0f, 0.0f);
	if (!(p.z > 0.0f))
		return;
	const float4 q = normalize(float4(rotations[i]));   // w, x, y, z
	const float3 s = exp(float3(log_scales[i]));
	const float w = q.x, x = q.y, y = q.z, z = q.w;
	// The columns of R S: the splat's axes.
	const float3 ax = s.x * float3(1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y + w * z), 2.0f * (x * z - w * y));
	const float3 ay = s.y * float3(2.0f * (x * y - w * z), 1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z + w * x));
	const float3 az = s.z * float3(2.0f * (x * z + w * y), 2.0f * (y * z - w * x), 1.0f - 2.0f * (x * x + y * y));
	const float3 ju = a.fx[b] / p.z * (r0 - p.x / p.z * r2), jv = a.fy[b] / p.z * (r1 - p.y / p.z * r2);
	const float3 A(dot(ju, ax), dot(ju, ay), dot(ju, az)), B(dot(jv, ax), dot(jv, ay), dot(jv, az));
	const float3 D(dot(r2, ax), dot(r2, ay), dot(r2, az));
	// With the rasterizer's filter variance.
	const float suu = dot(A, A) + 0.1f, suv = dot(A, B), svv = dot(B, B) + 0.1f, suz = dot(A, D), svz = dot(B, D);
	const float det = suu * svv - suv * suv;
	const float2 g((suz * svv - svz * suv) / det, (svz * suu - suz * suv) / det);
	if (all(isfinite(g)))
		planes[k] = float3(p.z, g);
}

struct HazeWeightParams
{
	uint W, H, horizontal_blocks, tiles_per_image;
	float stop;                        // a pixel stops at this transmittance
	float margin_abs, margin_rel;      // on the measured depth: within max(abs, rel x depth)
	uint erode;                        // 1: a pixel's depth is the nearest of its 5 x 5 neighbourhood
	uint has_depth[kMaxBatchViews];
};

// The nearest valid depth of the 5 x 5 neighbourhood; 0 where the pixel has none or under half of it is valid.
inline float hazeDepth(const device float* depth, uint x, uint y, constant HazeWeightParams& a)
{
	const float d = depth[y * a.W + x];
	if (!(d > 0.0f) || a.erode == 0u)
		return d;
	float best = d;
	uint valid = 0u, total = 0u;
	for (int dy = -2; dy <= 2; ++dy)
		for (int dx = -2; dx <= 2; ++dx)
		{
			const int u = int(x) + dx, v = int(y) + dy;
			if (u < 0 || v < 0 || u >= int(a.W) || v >= int(a.H))
				continue;
			++total;
			const float n = depth[uint(v) * a.W + uint(u)];
			if (n > 0.0f)
			{
				++valid;
				best = min(best, n);
			}
		}
	return 2u * valid >= total ? best : 0.0f;
}

inline float hazeAlpha(float4 sa, float4 sb, float px, float py)
{
	const float dx = sa.x - px, dy = sa.y - py;
	const float power = fma(sa.z * dx, dx, fma(2.0f * sa.w * dx, dy, fma(sb.x * dy, dy, sb.y)));
	return power >= kMinAlphaLog2 ? min(exp2(power), 255.0f / 256.0f) : 0.0f;
}

inline void hazeSplat(const device Mean2DConicOpacity* means, const device RGBOpacity* rgb, uint g, threadgroup float4& a,
	threadgroup float4& b)
{
	const Mean2DConicOpacity m = means[g];
	const float4 c = unpackConicOpacity(m);
	const float w = conicCholesky(c).w;
	a = float4(m.xy.x, m.xy.y, c.x, c.y);
	b = float4(min(c.z, -(w * w)), float(rgb[g].bo.y), as_type<float>(g), 0.0f);
}

// Per view and splat: the weight on the measured depth, in front of it, and all of it. With 128 threads every pixel is
// looked at, with 32 every fourth one, on a lattice that moves from view to view, and stands for four.
kernel void igs_haze_weights(const device uint2* ranges [[buffer(0)]], const device uint* point_list [[buffer(1)]],
	const device Mean2DConicOpacity* means2D_conic_opacity [[buffer(2)]], const device RGBOpacity* rgb_opacity [[buffer(3)]],
	const device packed_float3* planes [[buffer(4)]], const device float* depth [[buffer(5)]],
	device atomic_float* weights [[buffer(6)]], constant HazeWeightParams& a [[buffer(7)]],
	uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
	uint threads [[threads_per_threadgroup]],
	uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]])
{
	threadgroup float4 splat_a[kAlphaTile];
	threadgroup float4 splat_b[kAlphaTile];
	threadgroup float4 plane[kAlphaTile];
	threadgroup float4 partial[kAlphaTile / 32][kAlphaTile];
	threadgroup bool open[kAlphaTile / 32];   // a pixel of the SIMD group still lets light through
	const uint view = group / a.tiles_per_image, tile_id = group % a.tiles_per_image;
	const uint tile_y = tile_id / a.horizontal_blocks, tile_x = tile_id - tile_y * a.horizontal_blocks;
	const uint stride = uint(kAlphaTile) / threads, per_row = uint(BLOCK_X) / stride, row = tid / per_row;
	const uint shift = (row * (stride / 2u) + view) % stride;
	const uint x = tile_x * uint(BLOCK_X) + (tid % per_row) * stride + shift, y = tile_y * uint(BLOCK_Y) + row;
	const uint warps = threads / 32u;
	const uint2 range = ranges[group];
	const int n = int(range.y - range.x);
	const float px = float(x), py = float(y);
	const bool inside = x < a.W && y < a.H;
	const bool measured = a.has_depth[view] != 0u;
	const float d = inside && measured ? hazeDepth(depth + view * a.W * a.H, x, y, a) : 0.0f;
	const float margin = max(a.margin_abs, a.margin_rel * d);
	float T = inside ? 1.0f : 0.0f;
	for (int base = 0; base < n; base += int(threads))
	{
		const int count = min(int(threads), n - base);
		if (int(tid) < count)
		{
			const uint g = point_list[range.x + uint(base) + tid];
			hazeSplat(means2D_conic_opacity, rgb_opacity, g, splat_a[tid], splat_b[tid]);
			if (measured)
				plane[tid] = float4(float3(planes[g]), 0.0f);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		for (int j = 0; j < count; ++j)
		{
			float3 w(0.0f);
			if (T >= a.stop)
			{
				const float4 sa = splat_a[j];
				const float weight = T * hazeAlpha(sa, splat_b[j], px, py);
				T -= weight;
				w.z = weight;
				if (d > 0.0f && weight > 0.0f)
				{
					const float3 q = plane[j].xyz;
					const float z = q.x + q.y * (px - sa.x) + q.z * (py - sa.y);
					if (z < d - margin)
						w.y = weight;
					else if (!(z > d + margin))
						w.x = weight;
				}
			}
			w = simd_sum(w);
			if (lane == 0u)
				partial[warp][j] = float4(w, 0.0f);
		}
		const bool passes = simd_any(T >= a.stop);
		if (lane == 0u)
			open[warp] = passes;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (int(tid) < count)
		{
			float3 sum(0.0f);
			for (uint w = 0; w < warps; ++w)
				sum += partial[w][tid].xyz;
			sum *= float(stride);
			device atomic_float* to = weights + 3u * as_type<uint>(splat_b[tid].z);
			if (sum.x > 0.0f)
				atomic_fetch_add_explicit(to, sum.x, memory_order_relaxed);
			if (sum.y > 0.0f)
				atomic_fetch_add_explicit(to + 1, sum.y, memory_order_relaxed);
			if (sum.z > 0.0f)
				atomic_fetch_add_explicit(to + 2, sum.z, memory_order_relaxed);
		}
		bool any = false;
		for (uint w = 0; w < warps; ++w)
			any = any || open[w];
		if (!any)
			break;
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
}

struct HazeFoldParams
{
	uint P, views;
	float threshold;
};

// Adds the views of a draw to the splats' sums (on, in front, all), counts the views in which the weight on the depth
// and the whole weight pass the threshold, and clears the draw's weights.
kernel void igs_haze_fold(device float* weights [[buffer(0)]], device packed_float3* sums [[buffer(1)]],
	device uint2* counts [[buffer(2)]], constant HazeFoldParams& a [[buffer(3)]], uint i [[thread_position_in_grid]])
{
	if (i >= a.P)
		return;
	float3 sum(0.0f);
	uint2 seen(0u);
	for (uint v = 0; v < a.views; ++v)
	{
		device float* w = weights + 3u * (v * a.P + i);
		const float3 one(w[0], w[1], w[2]);
		sum += one;
		seen += uint2(one.x > a.threshold ? 1u : 0u, one.z > a.threshold ? 1u : 0u);
		w[0] = 0.0f;
		w[1] = 0.0f;
		w[2] = 0.0f;
	}
	sums[i] = float3(sums[i]) + sum;
	counts[i] += seen;
}

struct HazeHoleParams
{
	uint W, H, horizontal_blocks, tiles_per_image;
	uint P;
	float stop, covered, open;   // hole: alpha >= covered with all splats, < open without the removed ones
};

// Holes that the removed splats leave in the captured pictures: their pixels by view, every splat's weight everywhere (of the
// picture with all splats), and its weight in them.
kernel void igs_haze_holes(const device uint2* ranges [[buffer(0)]], const device uint* point_list [[buffer(1)]],
	const device Mean2DConicOpacity* means2D_conic_opacity [[buffer(2)]], const device RGBOpacity* rgb_opacity [[buffer(3)]],
	const device uchar* removed [[buffer(4)]], device atomic_float* weights [[buffer(5)]],
	device atomic_uint* hole_pixels [[buffer(6)]], constant HazeHoleParams& a [[buffer(7)]],
	uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
	uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]])
{
	threadgroup float4 splat_a[kAlphaTile];
	threadgroup float4 splat_b[kAlphaTile];
	threadgroup float partial[kAlphaTile / 32][kAlphaTile];
	threadgroup uint flags[kAlphaTile / 32];
	const uint view = group / a.tiles_per_image, tile_id = group % a.tiles_per_image;
	const uint tile_y = tile_id / a.horizontal_blocks, tile_x = tile_id - tile_y * a.horizontal_blocks;
	const uint x = tile_x * uint(BLOCK_X) + tid % uint(BLOCK_X), y = tile_y * uint(BLOCK_Y) + tid / uint(BLOCK_X);
	const uint warps = uint(kAlphaTile) / 32u;
	const uint2 range = ranges[group];
	const int n = int(range.y - range.x);
	const float px = float(x), py = float(y);
	const bool inside = x < a.W && y < a.H;
	bool hole = false;
	for (uint pass = 0; pass < 2u; ++pass)   // 0: every weight, and which pixels are holes; 1: the weights in them
	{
		float every = inside && (pass == 0u || hole) ? 1.0f : 0.0f;   // transmittance with all splats
		float left = pass == 0u ? every : 0.0f;                        // and without the removed ones
		for (int base = 0; base < n; base += kAlphaTile)
		{
			const int count = min(int(kAlphaTile), n - base);
			if (int(tid) < count)
			{
				const uint g = point_list[range.x + uint(base) + tid];
				hazeSplat(means2D_conic_opacity, rgb_opacity, g, splat_a[tid], splat_b[tid]);
				splat_b[tid].w = removed[g - view * a.P] != 0u ? 1.0f : 0.0f;
			}
			threadgroup_barrier(mem_flags::mem_threadgroup);
			for (int j = 0; j < count; ++j)
			{
				float weight = 0.0f;
				if (every >= a.stop || left >= a.stop)
				{
					const float4 sb = splat_b[j];
					const float alpha = hazeAlpha(splat_a[j], sb, px, py);
					if (every >= a.stop)
					{
						weight = every * alpha;
						every -= weight;
					}
					if (left >= a.stop && sb.w == 0.0f)
						left -= left * alpha;
				}
				weight = simd_sum(weight);
				if (lane == 0u)
					partial[warp][j] = weight;
			}
			const bool passes = simd_any(every >= a.stop || left >= a.stop);
			if (lane == 0u)
				flags[warp] = passes ? 1u : 0u;
			threadgroup_barrier(mem_flags::mem_threadgroup);
			if (int(tid) < count)
			{
				float sum = 0.0f;
				for (uint w = 0; w < warps; ++w)
					sum += partial[w][tid];
				if (sum > 0.0f)
					atomic_fetch_add_explicit(weights + 2u * (as_type<uint>(splat_b[tid].z) - view * a.P) + pass, sum,
						memory_order_relaxed);
			}
			uint any = 0u;
			for (uint w = 0; w < warps; ++w)
				any |= flags[w];
			threadgroup_barrier(mem_flags::mem_threadgroup);
			if (any == 0u)
				break;
		}
		if (pass == 1u)
			break;
		hole = inside && 1.0f - every >= a.covered && 1.0f - left < a.open;
		const uint found = simd_sum(hole ? 1u : 0u);
		if (lane == 0u)
			flags[warp] = found;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		uint holes = 0u;
		for (uint w = 0; w < warps; ++w)
			holes += flags[w];
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (holes == 0u)
			break;
		if (tid == 0u)
			atomic_fetch_add_explicit(hole_pixels + view, holes, memory_order_relaxed);
	}
}
