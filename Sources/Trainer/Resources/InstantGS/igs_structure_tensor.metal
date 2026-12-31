// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Multi-scale structure tensor of the InstantGS port: training/densification/structure_tensor_kernels.cu and
// structure_kernels.h of InstantGS (Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won). The output per
// pixel is fp16 sqrt(λ_max) of a blend of four trace-normalized structure tensors (scales 1, 1.5, 2.25, 3.375)
// weighted by the cube of their band responses. The kernels keep upstream's tiles, threadgroup staging, tap
// order and template variants. One difference of layout: the fused base kernel stages the presmooth one colour
// channel at a time and drops upstream's +32 bank padding of its rows, so its threadgroup memory fits Apple's
// 32 KB (upstream uses 46 KB); every value is computed from the same taps in the same order.

inline int reflectIndex(int x, int size)
{
	if (size <= 1)
		return 0;
	while (x < 0 || x >= size)
	{
		if (x < 0)
			x = -x;
		if (x >= size)
			x = 2 * size - 2 - x;
	}
	return x;
}

inline float stSourceIndex(float scale, int dst)
{
	const float src = scale * (float(dst) + 0.5f) - 0.5f;
	return src < 0.0f ? 0.0f : src;
}

struct StBilinearTaps { int y0, y1, x0, x1; float ly0, ly1, lx0, lx1; };

inline StBilinearTaps stBilinearTaps(float h_scale, float w_scale, int y, int x, int h, int w)
{
	StBilinearTaps tap;
	const float sy = stSourceIndex(h_scale, y);
	const float sx = stSourceIndex(w_scale, x);
	tap.y0 = min(int(floor(sy)), h - 1);
	tap.x0 = min(int(floor(sx)), w - 1);
	tap.y1 = min(tap.y0 + 1, h - 1);
	tap.x1 = min(tap.x0 + 1, w - 1);
	tap.ly1 = min(max(sy - float(tap.y0), 0.0f), 1.0f);
	tap.lx1 = min(max(sx - float(tap.x0), 0.0f), 1.0f);
	tap.ly0 = 1.0f - tap.ly1;
	tap.lx0 = 1.0f - tap.lx1;
	return tap;
}

inline float stBilinearSample(const device float* input, int base, int in_w, StBilinearTaps tap)
{
	const float v0 = tap.lx0 * input[base + tap.y0 * in_w + tap.x0] + tap.lx1 * input[base + tap.y0 * in_w + tap.x1];
	const float v1 = tap.lx0 * input[base + tap.y1 * in_w + tap.x0] + tap.lx1 * input[base + tap.y1 * in_w + tap.x1];
	return tap.ly0 * v0 + tap.ly1 * v1;
}

// bandResponseAt: |current - next| over the channels at one pixel (current is float or byte).
inline float stBandResponseAt(const device float* current, const device float* next, int p, int C, int plane)
{
	float sum_sq = 0.0f;
	for (int c = 0; c < C; ++c)
	{
		const float d = current[c * plane + p] - next[c * plane + p];
		sum_sq += d * d;
	}
	return sqrtApprox(sum_sq);
}

inline float stBandResponseAt(const device uchar* current, const device float* next, int p, int C, int plane)
{
	float sum_sq = 0.0f;
	for (int c = 0; c < C; ++c)
	{
		const float d = byteToNormalized(current[c * plane + p]) - next[c * plane + p];
		sum_sq += d * d;
	}
	return sqrtApprox(sum_sq);
}

// UpsampledNext: the next (lower) level at reduced size, resampled to the current level's grid.
struct StUpsampledNext { int low_h, low_w; float h_scale, w_scale; };

inline float stBandResponseAtUpsampled(const device float* current, const device float* low, StUpsampledNext next,
	int b, int y, int x, int C, int in_w, int in_plane)
{
	const StBilinearTaps tap = stBilinearTaps(next.h_scale, next.w_scale, y, x, next.low_h, next.low_w);
	const int low_plane = next.low_h * next.low_w;
	float sum_sq = 0.0f;
	for (int c = 0; c < C; ++c)
	{
		const float next_value = stBilinearSample(low, (b * C + c) * low_plane, next.low_w, tap);
		const float d = current[(b * C + c) * in_plane + y * in_w + x] - next_value;
		sum_sq += d * d;
	}
	return sqrtApprox(sum_sq);
}

template <bool UPSAMPLED>
inline float stBandSample(const device float* current, const device float* next, StUpsampledNext up, int b, int y,
	int x, int C, int in_w, int in_plane)
{
	if (UPSAMPLED)
		return stBandResponseAtUpsampled(current, next, up, b, y, x, C, in_w, in_plane);
	return stBandResponseAt(current + b * C * in_plane, next + b * C * in_plane, y * in_w + x, C, in_plane);
}

inline float stBandWeight(float band) { return band * band * band; }

struct StResampledLevel { int height, width; float height_scale, width_scale; };

struct StWeightedTensor { float xx, xy, yy, weight; };

inline StWeightedTensor stWeightedTensor(float xx, float xy, float yy, float band, float wavelength_sq_inv)
{
	const float kTraceOffset = 1e-6f;
	const float trace = xx + yy + kTraceOffset;
	const float weight = stBandWeight(band);
	const float scale = weight * wavelength_sq_inv * rcpApprox(trace);
	StWeightedTensor t;
	t.xx = xx * scale;
	t.xy = xy * scale;
	t.yy = yy * scale;
	t.weight = weight;
	return t;
}

inline void stAddLevel(thread StWeightedTensor& sum, const device float* band_values, StResampledLevel band,
	const device float* tensor_values, StResampledLevel tensor, int b, int x, int y, float wavelength_sq_inv)
{
	const float response = stBilinearSample(band_values, b * band.height * band.width, band.width,
		stBilinearTaps(band.height_scale, band.width_scale, y, x, band.height, band.width));
	const StBilinearTaps tap = stBilinearTaps(tensor.height_scale, tensor.width_scale, y, x, tensor.height, tensor.width);
	const int plane = tensor.height * tensor.width, base = b * 3 * plane;
	const float xx = stBilinearSample(tensor_values, base, tensor.width, tap);
	const float xy = stBilinearSample(tensor_values, base + plane, tensor.width, tap);
	const float yy = stBilinearSample(tensor_values, base + 2 * plane, tensor.width, tap);
	const StWeightedTensor contribution = stWeightedTensor(xx, xy, yy, response, wavelength_sq_inv);
	sum.xx = sum.xx + contribution.xx;
	sum.xy = sum.xy + contribution.xy;
	sum.yy = sum.yy + contribution.yy;
	sum.weight = sum.weight + contribution.weight;
}

// ---- computeStructureTensorCUDA: presmooth (σ 1, 9 taps), Sobel products, product blur, per-tile max trace --

constant constexpr int kStBaseTileW = 32, kStBaseTileH = 16;
constant constexpr int kStBaseRadius = 4;
constant constexpr int kStBaseHalo = kStBaseRadius + 1;
constant constexpr int kStBaseSmoothW = kStBaseTileW + 2 * kStBaseHalo;
constant constexpr int kStBaseSmoothH = kStBaseTileH + 2 * kStBaseHalo;
constant constexpr int kStBaseHorizH = kStBaseSmoothH + 2 * kStBaseRadius;
constant constexpr int kStBaseInputW = kStBaseSmoothW + 2 * kStBaseRadius;
constant constexpr int kStBaseProdW = kStBaseTileW + 2 * kStBaseRadius;
constant constexpr int kStBaseProdH = kStBaseTileH + 2 * kStBaseRadius;
constant constexpr int kStBaseThreads = kStBaseTileW * kStBaseTileH;
constant constexpr int kStBaseSmoothPlane = kStBaseSmoothH * kStBaseSmoothW;
constant constexpr int kStBaseInputPlane = kStBaseHorizH * kStBaseInputW;
constant constexpr int kStBaseHorizPlane = kStBaseHorizH * kStBaseSmoothW;
constant constexpr int kStBaseProdPlane = kStBaseProdH * kStBaseProdW;
constant constexpr int kStBaseHblurPlane = kStBaseProdH * kStBaseTileW;
// Region A: the three smoothed planes, later the horizontal pass of the product blur.
// Region B: one channel's input and horizontal presmooth, later the three Sobel product planes.
constant constexpr int kStBaseRegionA = 3 * kStBaseSmoothPlane;
constant constexpr int kStBaseRegionB = kStBaseInputPlane + kStBaseHorizPlane;
static_assert(3 * kStBaseHblurPlane <= kStBaseRegionA, "product blur fits region A");
static_assert(3 * kStBaseProdPlane <= kStBaseRegionB, "products fit region B");
static_assert((kStBaseRegionA + kStBaseRegionB + 32) * 4 <= 32 * 1024, "base staging fits 32 KB");

inline void stSobelProductsAt(const threadgroup float* smooth, int ly, int lx, int y, int x, int H, int W,
	thread float& sxx, thread float& sxy, thread float& syy)
{
	for (int c = 0; c < 3; ++c)
	{
		float ix = 0.0f, iy = 0.0f;
		for (int dy = -1; dy <= 1; ++dy)
		{
			const int yy = y + dy;
			if (yy < 0 || yy >= H) continue;
			for (int dx = -1; dx <= 1; ++dx)
			{
				const int xx = x + dx;
				if (xx < 0 || xx >= W) continue;
				const float v = smooth[c * kStBaseSmoothPlane + (ly + dy) * kStBaseSmoothW + lx + dx];
				const float wx = float(dx) * ((dy == 0) ? 2.0f : 1.0f);
				const float wy = float(dy) * ((dx == 0) ? 2.0f : 1.0f);
				ix += wx * v;
				iy += wy * v;
			}
		}
		sxx += ix * ix;
		sxy += ix * iy;
		syy += iy * iy;
	}
}

struct StBaseParams { uint H, W; };

// Threadgroups of 32×16 threads; grid (tiles x, tiles y, images).
kernel void igs_st_base(
	const device uchar* image [[buffer(0)]],
	const device int* image_indices [[buffer(1)]],
	const device float* weights [[buffer(2)]],
	device float* out [[buffer(3)]],
	device float* smooth_out [[buffer(4)]],
	device float* partial_max [[buffer(5)]],
	constant StBaseParams& a [[buffer(6)]],
	uint3 block [[threadgroup_position_in_grid]],
	uint3 grid [[threadgroups_per_grid]],
	uint3 thread3 [[thread_position_in_threadgroup]],
	uint simd_lane [[thread_index_in_simdgroup]],
	uint simd_group [[simdgroup_index_in_threadgroup]],
	uint simd_groups [[simdgroups_per_threadgroup]])
{
	threadgroup float region_a[kStBaseRegionA];
	threadgroup float region_b[kStBaseRegionB];
	threadgroup float group_max[32];
	const int radius = kStBaseRadius, halo = kStBaseHalo;
	const int H = int(a.H), W = int(a.W);
	const int tile_x = int(block.x) * kStBaseTileW, tile_y = int(block.y) * kStBaseTileH;
	const int b = int(block.z), plane = H * W;
	const int tx = int(thread3.x), ty = int(thread3.y);
	const int tid = ty * kStBaseTileW + tx;
	const device uchar* source = image + size_t(image_indices[b]) * 3u * size_t(plane);

	threadgroup float* input = region_b;
	threadgroup float* horiz = region_b + kStBaseInputPlane;
	for (int c = 0; c < 3; ++c)
	{
		for (int pos = tid; pos < kStBaseInputPlane; pos += kStBaseThreads)
		{
			const int hy = pos / kStBaseInputW, hx = pos - hy * kStBaseInputW;
			const int gy = reflectIndex(tile_y - halo - radius + hy, H);
			const int gx = reflectIndex(tile_x - halo - radius + hx, W);
			input[pos] = byteToNormalized(source[c * plane + gy * W + gx]);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		for (int pos = tid; pos < kStBaseHorizPlane; pos += kStBaseThreads)
		{
			const int hy = pos / kStBaseSmoothW, hx = pos - hy * kStBaseSmoothW;
			float acc = 0.0f;
			for (int k = -radius; k <= radius; ++k)
				acc += input[hy * kStBaseInputW + hx + k + radius] * weights[k + radius];
			horiz[pos] = acc;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		for (int pos = tid; pos < kStBaseSmoothPlane; pos += kStBaseThreads)
		{
			const int ey = pos / kStBaseSmoothW, ex = pos - ey * kStBaseSmoothW;
			float acc = 0.0f;
			for (int k = -radius; k <= radius; ++k)
				acc += horiz[(ey + k + radius) * kStBaseSmoothW + ex] * weights[k + radius];
			region_a[c * kStBaseSmoothPlane + pos] = acc;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	const int x = tile_x + tx, y = tile_y + ty;
	const bool inside = x < W && y < H;
	if (inside)
	{
		for (int c = 0; c < 3; ++c)
			smooth_out[(b * 3 + c) * plane + y * W + x] =
				region_a[c * kStBaseSmoothPlane + (ty + halo) * kStBaseSmoothW + tx + halo];
	}

	threadgroup float* products = region_b;
	for (int pos = tid; pos < kStBaseProdPlane; pos += kStBaseThreads)
	{
		const int sy = pos / kStBaseProdW, sx = pos - sy * kStBaseProdW;
		const int ry = reflectIndex(tile_y - radius + sy, H);
		const int rx = reflectIndex(tile_x - radius + sx, W);
		const int ly = ry - tile_y + halo, lx = rx - tile_x + halo;
		float sxx = 0.0f, sxy = 0.0f, syy = 0.0f;
		if (ly >= 1 && ly < kStBaseSmoothH - 1 && lx >= 1 && lx < kStBaseSmoothW - 1)
			stSobelProductsAt(region_a, ly, lx, ry, rx, H, W, sxx, sxy, syy);
		products[pos] = sxx;
		products[kStBaseProdPlane + pos] = sxy;
		products[2 * kStBaseProdPlane + pos] = syy;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	threadgroup float* hblur = region_a;
	for (int pos = tid; pos < 3 * kStBaseHblurPlane; pos += kStBaseThreads)
	{
		const int c = pos / kStBaseHblurPlane, q = pos - c * kStBaseHblurPlane;
		const int sy = q / kStBaseTileW, qx = q - sy * kStBaseTileW;
		float acc = 0.0f;
		if (tile_x + qx < W)
		{
			for (int k = -radius; k <= radius; ++k)
				acc += products[c * kStBaseProdPlane + sy * kStBaseProdW + qx + k + radius] * weights[k + radius];
		}
		hblur[pos] = acc;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	float local_max = 0.0f;
	if (inside)
	{
		float blurred[3];
		for (int c = 0; c < 3; ++c)
		{
			float acc = 0.0f;
			for (int k = -radius; k <= radius; ++k)
				acc += hblur[c * kStBaseHblurPlane + (ty + k + radius) * kStBaseTileW + tx] * weights[k + radius];
			blurred[c] = acc;
			out[(b * 3 + c) * plane + y * W + x] = acc;
		}
		local_max = blurred[0] + blurred[2];
	}
	// warpMaxNonNegative per row, then over the rows (max is order independent).
	local_max = simd_max(local_max);
	if (simd_lane == 0)
		group_max[simd_group] = local_max;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (tid == 0)
	{
		float value = 0.0f;
		for (uint s = 0; s < simd_groups; ++s)
			value = max(value, group_max[s]);
		partial_max[b * int(grid.x * grid.y) + int(block.y) * int(grid.x) + int(block.x)] = value;
	}
}

// reduceMaxTraceCUDA: 256 threads per image; max of the tile maxima + 1e-6.
kernel void igs_st_reduce_max_trace(
	const device float* partial [[buffer(0)]],
	device float* max_vals [[buffer(1)]],
	constant uint& blocks_per_batch [[buffer(2)]],
	uint b [[threadgroup_position_in_grid]],
	uint tid [[thread_index_in_threadgroup]])
{
	threadgroup float sdata[256];
	float local = 0.0f;
	for (uint i = tid; i < blocks_per_batch; i += 256u)
		local = max(local, partial[b * blocks_per_batch + i]);
	sdata[tid] = local;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint stride = 128u; stride > 32u; stride /= 2u)
	{
		if (tid < stride)
			sdata[tid] = max(sdata[tid], sdata[tid + stride]);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	if (tid < 32u)
	{
		const float value = simd_max(max(sdata[tid], sdata[tid + 32u]));
		const float kMaximumOffset = 1e-6f;
		if (tid == 0u)
			max_vals[b] = value + kMaximumOffset;
	}
}

// ---- downsampleBlurCUDA<NORMALIZED, RADIUS>: 16×16 tiles, bilinear resample then separable blur -----------

constant constexpr int kStDownsampleTile = 16;

struct StDownsampleParams { int in_h, in_w, out_h, out_w; float h_scale, w_scale; };

#define IGS_ST_DOWNSAMPLE_ARGS \
	const device float* image [[buffer(0)]], const device float* weights [[buffer(1)]], \
	device float* out [[buffer(2)]], const device float* max_trace [[buffer(3)]], \
	constant StDownsampleParams& a [[buffer(4)]], uint3 block [[threadgroup_position_in_grid]], \
	uint3 thread3 [[thread_position_in_threadgroup]]

template <bool NORMALIZED, int RADIUS>
kernel void igs_st_downsample_blur(IGS_ST_DOWNSAMPLE_ARGS)
{
	constexpr int blur_radius = RADIUS;
	constexpr int shared_h = kStDownsampleTile + 2 * RADIUS, shared_width = kStDownsampleTile + 2 * RADIUS;
	threadgroup float storage[shared_h * shared_width];
	threadgroup float horizontal[shared_h * kStDownsampleTile];
	const int tile_x = int(block.x) * kStDownsampleTile;
	const int tile_y = int(block.y) * kStDownsampleTile;
	const int plane = int(block.z);
	const int in_plane = a.in_h * a.in_w;
	const int out_plane = a.out_h * a.out_w;
	const int linear_tid = int(thread3.y) * kStDownsampleTile + int(thread3.x);
	const int block_threads = kStDownsampleTile * kStDownsampleTile;

	for (int pos = linear_tid; pos < shared_h * shared_width; pos += block_threads)
	{
		const int sy = pos / shared_width, sx = pos - sy * shared_width;
		const int oy = reflectIndex(tile_y + sy - blur_radius, a.out_h);
		const int ox = reflectIndex(tile_x + sx - blur_radius, a.out_w);
		const StBilinearTaps tap = stBilinearTaps(a.h_scale, a.w_scale, oy, ox, a.in_h, a.in_w);
		if (NORMALIZED)
		{
			const int batch = plane / 3;
			storage[pos] = stBilinearSample(image, plane * in_plane, a.in_w, tap) * rcpApprox(max_trace[batch]);
		}
		else
			storage[pos] = stBilinearSample(image, plane * in_plane, a.in_w, tap);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	for (int pos = linear_tid; pos < shared_h * kStDownsampleTile; pos += block_threads)
	{
		const int sy = pos / kStDownsampleTile, tx = pos - sy * kStDownsampleTile;
		const int x = tile_x + tx;
		float acc = 0.0f;
		if (x < a.out_w)
		{
			for (int k = -blur_radius; k <= blur_radius; ++k)
				acc += storage[sy * shared_width + tx + k + blur_radius] * weights[k + blur_radius];
		}
		horizontal[pos] = acc;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const int x = tile_x + int(thread3.x);
	const int y = tile_y + int(thread3.y);
	if (x >= a.out_w || y >= a.out_h)
		return;
	float acc = 0.0f;
	for (int k = -blur_radius; k <= blur_radius; ++k)
		acc += horizontal[(int(thread3.y) + k + blur_radius) * kStDownsampleTile + int(thread3.x)] * weights[k + blur_radius];
	out[plane * out_plane + y * a.out_w + x] = acc;
}

template [[host_name("igs_st_downsample_blur_raw5")]] kernel void igs_st_downsample_blur<false, 5>(IGS_ST_DOWNSAMPLE_ARGS);
template [[host_name("igs_st_downsample_blur_norm2")]] kernel void igs_st_downsample_blur<true, 2>(IGS_ST_DOWNSAMPLE_ARGS);
template [[host_name("igs_st_downsample_blur_norm3")]] kernel void igs_st_downsample_blur<true, 3>(IGS_ST_DOWNSAMPLE_ARGS);
template [[host_name("igs_st_downsample_blur_norm4")]] kernel void igs_st_downsample_blur<true, 4>(IGS_ST_DOWNSAMPLE_ARGS);
template [[host_name("igs_st_downsample_blur_norm5")]] kernel void igs_st_downsample_blur<true, 5>(IGS_ST_DOWNSAMPLE_ARGS);

// ---- blurStrip / gaussianBlurCUDA<RADIUS, STRIP_H>: 32-wide strips, 256 threads -------------------------

constant constexpr int kStBlurTileW = 32;
constant constexpr int kStBlurStripThreads = 256;

template <int RADIUS, int TILE_W, int STRIP_H>
inline void stBlurStrip(threadgroup float* storage, threadgroup float* horizontal, const device float* weights,
	device float* out, int W, int H, int tile_x, int tile_y, int tid, int threads)
{
	constexpr int shared_w = TILE_W + 2 * RADIUS;
	constexpr int shared_h = STRIP_H + 2 * RADIUS;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (int pos = tid; pos < shared_h * TILE_W; pos += threads)
	{
		const int sy = pos / TILE_W, tx = pos - sy * TILE_W;
		float acc = 0.0f;
		if (tile_x + tx < W)
		{
			for (int k = -RADIUS; k <= RADIUS; ++k)
				acc += storage[sy * shared_w + tx + k + RADIUS] * weights[k + RADIUS];
		}
		horizontal[pos] = acc;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (int pos = tid; pos < STRIP_H * TILE_W; pos += threads)
	{
		const int ty = pos / TILE_W, tx = pos - ty * TILE_W;
		const int x = tile_x + tx, y = tile_y + ty;
		if (x >= W || y >= H)
			continue;
		float acc = 0.0f;
		for (int k = -RADIUS; k <= RADIUS; ++k)
			acc += horizontal[(ty + k + RADIUS) * TILE_W + tx] * weights[k + RADIUS];
		out[y * W + x] = acc;
	}
}

struct StBlurParams { int H, W; };

#define IGS_ST_BLUR_ARGS \
	const device float* image [[buffer(0)]], const device float* weights [[buffer(1)]], \
	device float* out [[buffer(2)]], constant StBlurParams& a [[buffer(3)]], \
	uint3 block [[threadgroup_position_in_grid]], uint3 thread3 [[thread_position_in_threadgroup]]

template <int RADIUS, int STRIP_H>
kernel void igs_st_gaussian_blur(IGS_ST_BLUR_ARGS)
{
	constexpr int shared_h = STRIP_H + 2 * RADIUS, shared_w = kStBlurTileW + 2 * RADIUS;
	threadgroup float storage[shared_h * shared_w];
	threadgroup float horizontal[shared_h * kStBlurTileW];
	const int H = a.H, W = a.W;
	const int tile_x = int(block.x) * kStBlurTileW;
	const int tile_y = int(block.y) * STRIP_H;
	const int plane = int(block.z), plane_base = plane * H * W;
	const int tid = int(thread3.y) * kStBlurTileW + int(thread3.x);
	for (int pos = tid; pos < shared_h * shared_w; pos += kStBlurStripThreads)
	{
		const int sy = pos / shared_w, sx = pos - sy * shared_w;
		const int yy = reflectIndex(tile_y + sy - RADIUS, H);
		const int xx = reflectIndex(tile_x + sx - RADIUS, W);
		storage[pos] = image[plane_base + yy * W + xx];
	}
	stBlurStrip<RADIUS, kStBlurTileW, STRIP_H>(storage, horizontal, weights, out + plane_base, W, H, tile_x, tile_y,
		tid, kStBlurStripThreads);
}

template [[host_name("igs_st_gaussian_blur_r4")]] kernel void igs_st_gaussian_blur<4, 48>(IGS_ST_BLUR_ARGS);
template [[host_name("igs_st_gaussian_blur_r7")]] kernel void igs_st_gaussian_blur<7, 64>(IGS_ST_BLUR_ARGS);

// ---- bandDownsampleBlurCUDA<RADIUS, UPSAMPLED>: band response, bilinear to the output grid, strip blur ----

constant constexpr int kStBandTileW = 32, kStBandStripH = 48;

struct StBandParams
{
	int C, in_h, in_w, out_h, out_w;
	float h_scale, w_scale;
	StUpsampledNext up;
};

#define IGS_ST_BAND_ARGS \
	const device float* current [[buffer(0)]], const device float* next [[buffer(1)]], \
	const device float* weights [[buffer(2)]], device float* out [[buffer(3)]], \
	constant StBandParams& a [[buffer(4)]], uint3 block [[threadgroup_position_in_grid]], \
	uint3 thread3 [[thread_position_in_threadgroup]]

template <int RADIUS, bool UPSAMPLED>
kernel void igs_st_band_blur(IGS_ST_BAND_ARGS)
{
	constexpr int radius = RADIUS, tile_w = kStBandTileW, strip_h = kStBandStripH;
	constexpr int shared_h = strip_h + 2 * radius, shared_w = tile_w + 2 * radius;
	threadgroup float storage[shared_h * shared_w];
	threadgroup float horizontal[shared_h * tile_w];
	const int tile_x = int(block.x) * tile_w;
	const int tile_y = int(block.y) * strip_h;
	const int b = int(block.z);
	const int in_plane = a.in_h * a.in_w;
	const int out_plane = a.out_h * a.out_w;
	const int tid = int(thread3.y) * kStBandTileW + int(thread3.x);
	const int threads = kStBlurStripThreads;

	for (int pos = tid; pos < shared_h * shared_w; pos += threads)
	{
		const int sy = pos / shared_w, sx = pos - sy * shared_w;
		const int oy = reflectIndex(tile_y + sy - radius, a.out_h);
		const int ox = reflectIndex(tile_x + sx - radius, a.out_w);
		const StBilinearTaps tap = stBilinearTaps(a.h_scale, a.w_scale, oy, ox, a.in_h, a.in_w);
		const float v00 = stBandSample<UPSAMPLED>(current, next, a.up, b, tap.y0, tap.x0, a.C, a.in_w, in_plane);
		const float v01 = stBandSample<UPSAMPLED>(current, next, a.up, b, tap.y0, tap.x1, a.C, a.in_w, in_plane);
		const float v10 = stBandSample<UPSAMPLED>(current, next, a.up, b, tap.y1, tap.x0, a.C, a.in_w, in_plane);
		const float v11 = stBandSample<UPSAMPLED>(current, next, a.up, b, tap.y1, tap.x1, a.C, a.in_w, in_plane);
		const float v0 = tap.lx0 * v00 + tap.lx1 * v01;
		const float v1 = tap.lx0 * v10 + tap.lx1 * v11;
		storage[pos] = tap.ly0 * v0 + tap.ly1 * v1;
	}
	stBlurStrip<RADIUS, kStBandTileW, kStBandStripH>(storage, horizontal, weights, out + b * out_plane, a.out_w,
		a.out_h, tile_x, tile_y, tid, threads);
}

template [[host_name("igs_st_band_blur_r4")]] kernel void igs_st_band_blur<4, false>(IGS_ST_BAND_ARGS);
template [[host_name("igs_st_band_blur_r4_up")]] kernel void igs_st_band_blur<4, true>(IGS_ST_BAND_ARGS);
template [[host_name("igs_st_band_blur_r5")]] kernel void igs_st_band_blur<5, false>(IGS_ST_BAND_ARGS);
template [[host_name("igs_st_band_blur_r5_up")]] kernel void igs_st_band_blur<5, true>(IGS_ST_BAND_ARGS);

// ---- multiscaleAccumulateCUDA: one thread per output pixel, 256 per threadgroup -----------------------

struct StMultiscaleParams
{
	int B, out_w, out_plane;
	StResampledLevel tensor[4];
	StResampledLevel band[3];
	float wavelength_sq_inv[4];
};

kernel void igs_st_multiscale(
	const device uchar* image [[buffer(0)]],
	const device int* image_indices [[buffer(1)]],
	const device float* smooth [[buffer(2)]],
	device half* out [[buffer(3)]],
	const device float* tensor0 [[buffer(4)]],
	const device float* tensor1 [[buffer(5)]],
	const device float* tensor2 [[buffer(6)]],
	const device float* tensor3 [[buffer(7)]],
	const device float* band0 [[buffer(8)]],
	const device float* band1 [[buffer(9)]],
	const device float* band2 [[buffer(10)]],
	constant StMultiscaleParams& a [[buffer(11)]],
	uint gid [[thread_position_in_grid]])
{
	const int idx = int(gid);
	const int pixels = a.out_plane;
	if (idx >= a.B * pixels)
		return;
	const int b = idx / pixels, p = idx - b * pixels;
	const int y = p / a.out_w, x = p - y * a.out_w;

	const StResampledLevel t0 = a.tensor[0];
	const StBilinearTaps i_tap = stBilinearTaps(t0.height_scale, t0.width_scale, y, x, t0.height, t0.width);
	const int scale0_st_plane = t0.height * t0.width;
	const int scale0_st_base = b * 3 * scale0_st_plane;
	const float i_sxx = stBilinearSample(tensor0, scale0_st_base, t0.width, i_tap);
	const float i_sxy = stBilinearSample(tensor0, scale0_st_base + scale0_st_plane, t0.width, i_tap);
	const float i_syy = stBilinearSample(tensor0, scale0_st_base + 2 * scale0_st_plane, t0.width, i_tap);
	const float scale0_band = stBandResponseAt(image + size_t(image_indices[b]) * 3u * size_t(pixels),
		smooth + b * 3 * pixels, p, 3, pixels);
	StWeightedTensor sum = stWeightedTensor(i_sxx, i_sxy, i_syy, scale0_band, a.wavelength_sq_inv[0]);
	stAddLevel(sum, band0, a.band[0], tensor1, a.tensor[1], b, x, y, a.wavelength_sq_inv[1]);
	stAddLevel(sum, band1, a.band[1], tensor2, a.tensor[2], b, x, y, a.wavelength_sq_inv[2]);
	stAddLevel(sum, band2, a.band[2], tensor3, a.tensor[3], b, x, y, a.wavelength_sq_inv[3]);
	const float kWeightOffset = 1e-6f;
	const float inv = rcpApprox(sum.weight + kWeightOffset);
	const float sxx = sum.xx * inv, sxy = sum.xy * inv;
	const float syy = sum.yy * inv, half_trace = (sxx + syy) * 0.5f;
	const float det = sxx * syy - sxy * sxy;
	const float delta = sqrtApprox(max(half_trace * half_trace - det, 0.0f));
	out[b * pixels + p] = half(sqrtApprox(half_trace + delta));
}
