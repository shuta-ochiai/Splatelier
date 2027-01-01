// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Forward rasterizer of the InstantGS port: the render kernels of rasterizer/forward.cu, ported from
// InstantGS (Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won). A tile is 16×8 pixels and one
// threadgroup of 128 threads; splats are fetched in rounds of 128 into threadgroup memory as fp16 row
// coefficients of the conic's Cholesky factor (relative to the tile centre), and each pixel blends two splats
// per fp16x2 step with the transmittance scaled by 128 and its colour flushed to float every 64 splats.
// Training draws store bucket checkpoints for the backward pass.
//
// P2: upstream renders a heavy tile as several parts in blocks that wait on each other's published exit
// transmittance and colour. Here the parts run as three dispatches (local exit transmittance, scaled part
// render, composite) with the same arithmetic.

constant bool kTraining [[function_constant(0)]];
constant bool kRenderFP16 [[function_constant(1)]];   // render variants: fp16 or uint8 CHW output

constant constexpr uint kColorFlush = 64u;
constant constexpr uint kColorFlushMask = kColorFlush - 1u;
constant constexpr int kBlendChunkSize = 16;
constant constexpr int kTileSplitAlign = 1 << kMaxBucketShift;
constant constexpr int kContributorBits = 17;
constant constexpr uint kContributorMask = (1u << kContributorBits) - 1u;
constant constexpr uint kFaultTileDepth = 204u;   // overflow.h CapacityFault
constant constexpr uint kDeadBucket = 0xffffffffu;
constant constexpr uint kTileSplitStopped = 0x80000000u;

struct RenderParams
{
	uint W, H;
	uint horizontal_blocks;
	uint tiles_per_image;
	uint num_tiles;        // all tiles of the draw (B images)
	float bg0, bg1, bg2;
	uint split_cap;
	// TileOrderTable: heavy-first tile order per camera (word offsets into tile_orders), or the identity.
	uint use_order;
	uint views;
	uint order_offset[kMaxBatchViews];
};

// orderedTile: unsplit-tile threadgroup i draws camera i % B's tile of rank i / B in its order.
inline uint orderedTile(uint linear_tile, constant RenderParams& a, const device uint* tile_orders)
{
	if (a.use_order == 0u)
		return linear_tile;
	const uint cam = linear_tile % a.views;
	const uint rank = linear_tile / a.views;
	return cam * a.tiles_per_image + tile_orders[a.order_offset[cam] + rank];
}

inline uint packHalves(half lo, half hi) { return uint(as_type<ushort>(lo)) | (uint(as_type<ushort>(hi)) << 16); }

inline uint2 packBucketStateWord(uint2 sampled_T_ar, float3 color)
{
	return uint2((sampled_T_ar.x & 0xffffu) | (uint(as_type<ushort>(half(color.x))) << 16),
		packHalves(half(color.y), half(color.z)));
}

inline uint2 packBucketState(half T, float3 color) { return packBucketStateWord(uint2(uint(as_type<ushort>(T)), 0u), color); }

inline void unpackBucketState(uint2 sampled_T_ar, thread half& T, thread half* prefix)
{
	T = as_type<half>(ushort(sampled_T_ar.x & 0xffffu));
	prefix[0] = as_type<half>(ushort(sampled_T_ar.x >> 16));
	prefix[1] = as_type<half>(ushort(sampled_T_ar.y & 0xffffu));
	prefix[2] = as_type<half>(ushort(sampled_T_ar.y >> 16));
}

inline uint bucketStateIndex(uint i)
{
	return (i & ~(2u * uint(BLOCK_X) - 1u)) | ((i << 1) & (2u * uint(BLOCK_X) - 2u)) | ((i / uint(BLOCK_X)) & 1u);
}

inline uint packContributor(uint last, half T) { return min(last, kContributorMask) | (uint(as_type<ushort>(T)) << kContributorBits); }

inline float2 tilePixelOffset(uint rank) { return float2(float(int(rank % uint(BLOCK_X)) - BLOCK_X / 2), float(int(rank / uint(BLOCK_X)) - BLOCK_Y / 2)); }

inline float2 doubledTileReference(float2 pixf, uint rank)
{
	const float2 l = tilePixelOffset(rank);
	return float2(2.0f * (pixf.x - l.x), 2.0f * (pixf.y - l.y));
}

struct TileCholeskyTerms { ConicCholesky factor; float u, v, opacity_exponent; };

inline TileCholeskyTerms tileCholeskyTerms(float2 xy, float4 conic, float2 ref2, float opacity_exponent)
{
	TileCholeskyTerms q;
	q.factor = conicCholesky(conic);
	const float2 e2 = float2(fma(2.0f, xy.x, -ref2.x), fma(2.0f, xy.y, -ref2.y));
	q.u = -0.5f * fma(q.factor.s, e2.x, q.factor.w * e2.y);
	q.v = -0.5f * (q.factor.t * e2.y);
	q.opacity_exponent = opacity_exponent;
	return q;
}

struct PixelBlend
{
	half2 C_rg;
	half2 C_bT;
	float total_r, total_g, total_b;
	uint last_contributor;
};

inline half blendT(PixelBlend px) { return px.C_bT.y; }

inline PixelBlend startBlend()
{
	PixelBlend px;
	px.C_rg = half2(0.0h);
	px.C_bT = half2(0.0h, half(kHalfColorScale));
	px.total_r = 0.0f; px.total_g = 0.0f; px.total_b = 0.0f;
	px.last_contributor = 0u;
	return px;
}

inline float3 blendedColor(bool scaled, PixelBlend px, float T_start)
{
	const float2 rg = float2(px.C_rg);
	const float b = float(px.C_bT.x);
	if (scaled)
		return float3(px.total_r + T_start * rg.x, px.total_g + T_start * rg.y, px.total_b + T_start * b);
	return float3(px.total_r + rg.x, px.total_g + rg.y, px.total_b + b);
}

inline void flushColor(thread PixelBlend& px, float3 color)
{
	px.total_r = color.x;
	px.total_g = color.y;
	px.total_b = color.z;
	px.C_rg = half2(0.0h);
	px.C_bT = half2(0.0h, blendT(px));
}

inline half stepTransmittance(half T, half alpha) { return T - T * alpha; }
inline bool belowMinAlpha(half power) { return power < half(kMinAlphaLog2); }

inline void blendAlpha(thread PixelBlend& px, bool skip, half alpha, half2 rg, half2 blue_and_neg_one, uint contributor)
{
	if (skip)
		return;
	const half weight = blendT(px) * alpha;
	const half2 weight_halves = half2(weight, weight);
	px.C_rg = fma(rg, weight_halves, px.C_rg);
	px.C_bT = fma(blue_and_neg_one, weight_halves, px.C_bT);
	px.last_contributor = contributor;
}

// Threadgroup copies of a round of splats: rows[r * 64 + pair] = (peak, offset, slope) of two splats per pixel row
// (the slope is the same in every row; one 16-byte load per splat pair).
struct Splat2RowCoefficients { half2 peak, offset, slope, pad; };
struct Splat2RGB { half2 rg[2]; half2 blue_and_neg_one[2]; };

struct Collected
{
	threadgroup Splat2RowCoefficients* rows;
	threadgroup Splat2RGB* rgb;
};

inline void storeRows(Collected collected, int j, TileCholeskyTerms q)
{
	for (int r = 0; r < BLOCK_Y; ++r)
	{
		const float ly = float(r - BLOCK_Y / 2);
		const float v = fma(q.factor.t, ly, q.v);
		threadgroup half* splats = reinterpret_cast<threadgroup half*>(collected.rows + r * (BLOCK_SIZE / 2) + (j >> 1));
		splats[j & 1] = half(fma(-v, v, q.opacity_exponent));
		splats[2 + (j & 1)] = half(fma(q.factor.w, ly, q.u));
		splats[4 + (j & 1)] = half(q.factor.s);
	}
}

inline void storeAppearance(Collected collected, int j, RGBOpacity appearance)
{
	threadgroup Splat2RGB& splats = collected.rgb[j >> 1];
	splats.rg[j & 1] = appearance.rg;
	splats.blue_and_neg_one[j & 1] = half2(appearance.bo.x, half(-1.0f));
}

// fetchRound: loads round i of the splat list, pads an odd chunk with a splat of zero alpha.
inline int fetchRound(bool color, uint rank, int i, uint begin, int count, int toDo, const device uint* point_list,
	const device Mean2DConicOpacity* means2D_conic_opacity, const device RGBOpacity* rgb_opacity, float2 ref2,
	Collected collected)
{
	const int progress = i * BLOCK_SIZE + int(rank);
	if (progress < count)
	{
		const uint coll_id = point_list[begin + uint(progress)];
		const Mean2DConicOpacity m = means2D_conic_opacity[coll_id];
		const RGBOpacity appearance = rgb_opacity[coll_id];
		storeRows(collected, int(rank), tileCholeskyTerms(m.xy, unpackConicOpacity(m), ref2, float(appearance.bo.y)));
		if (color)
			storeAppearance(collected, int(rank), appearance);
	}
	const int chunk = min(BLOCK_SIZE, toDo);
	if ((chunk & 1) && int(rank) == chunk)
	{
		TileCholeskyTerms pad;
		pad.factor.s = 0.0f; pad.factor.w = 0.0f; pad.factor.t = 0.0f;
		pad.u = 0.0f; pad.v = 0.0f; pad.opacity_exponent = -INFINITY;
		storeRows(collected, chunk, pad);
		if (color)
		{
			RGBOpacity p;
			p.rg = half2(0.0h);
			p.bo = half2(0.0h);
			storeAppearance(collected, chunk, p);
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return (chunk + 1) & ~1;
}

struct Splat2Alpha { half2 power, alpha; };

inline Splat2Alpha splat2Alpha(Splat2RowCoefficients coefficients, half2 slope, half2 lx)
{
	const half2 u = fma(slope, lx, coefficients.offset);
	Splat2Alpha a;
	a.power = fma(-u, u, coefficients.peak);
	a.alpha = h2exp2Approx(a.power);
	return a;
}

struct PixelRow { threadgroup const Splat2RowCoefficients* coefficients; half2 lx; };

inline PixelRow pixelRow(Collected collected, uint rank)
{
	PixelRow row;
	row.coefficients = collected.rows + (rank / uint(BLOCK_X)) * uint(BLOCK_SIZE / 2);
	row.lx = half2(half(tilePixelOffset(rank).x));
	return row;
}

inline Splat2Alpha splat2AlphaAt(Collected collected, int j, PixelRow row)
{
	const Splat2RowCoefficients c = row.coefficients[j >> 1];
	return splat2Alpha(c, c.slope, row.lx);
}

inline half stopThreshold(float T_start)
{
	return half(T_start > 0.0f ? min(fast::divide(kStopTransmittance, T_start), kHalfMaxFinite) : kHalfMaxFinite);
}

inline bool stopped(half T, half stop_T) { return !(T > stop_T); }

inline bool blendSplat2(thread PixelBlend& px, Splat2RGB appearance, Splat2Alpha alpha, uint member)
{
	const bool skip0 = belowMinAlpha(alpha.power.x), skip1 = belowMinAlpha(alpha.power.y);
	blendAlpha(px, skip0, alpha.alpha.x, appearance.rg[0], appearance.blue_and_neg_one[0], member + 1u);
	blendAlpha(px, skip1, alpha.alpha.y, appearance.rg[1], appearance.blue_and_neg_one[1], member + 2u);
	return skip1;
}

// blendChunk<CONTRIBUTORS, NO_TILE_SPLIT>: full chunks check the stop every 4 splats in an unsplit tile and every
// 2 in a split part; a short tail checks every 2.
inline bool blendChunk(bool contributors, bool no_tile_split, thread PixelBlend& px, Collected collected, int j_begin,
	int j_end, PixelRow row, uint member, half stop_T)
{
	bool second_skipped = false;
	if (j_end - j_begin == kBlendChunkSize)
	{
		const int stop_step = no_tile_split ? 4 : 2;
		for (int p = 0; p < kBlendChunkSize; p += stop_step)
		{
			if (stopped(blendT(px), stop_T))
			{
				if (!contributors)
					return true;
				break;
			}
			for (int q = p; q < p + stop_step; q += 2)
			{
				const int j = j_begin + q;
				second_skipped = blendSplat2(px, collected.rgb[j >> 1], splat2AlphaAt(collected, j, row), member + uint(q));
			}
		}
	}
	else
	{
		for (int j = j_begin; j < j_end; j += 2)
		{
			if (stopped(blendT(px), stop_T))
			{
				if (!contributors)
					return true;
				break;
			}
			second_skipped = blendSplat2(px, collected.rgb[j >> 1], splat2AlphaAt(collected, j, row), member + uint(j - j_begin));
		}
	}
	if (contributors)
		return stopped(blendT(px), stop_T) && px.last_contributor != member + uint(j_end - j_begin);
	return second_skipped && stopped(blendT(px), stop_T);
}

// __syncthreads_count(predicate) == BLOCK_SIZE
inline bool allDone(bool done, threadgroup atomic_uint* counter, uint rank)
{
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (rank == 0)
		atomic_store_explicit(counter, 0u, memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (done)
		atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const bool all = atomic_load_explicit(counter, memory_order_relaxed) == uint(BLOCK_SIZE);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return all;
}

inline void storeBucketState(device uint2* sampled_T_ar, uint slot, uint pixel, half T, float3 color)
{
	sampled_T_ar[bucketStateIndex(slot * uint(BLOCK_SIZE) + pixel)] = packBucketState(T, color);
}

// renderWalk<SCALED, CHECKPOINTS = training>
inline void renderWalk(bool scaled, uint rank, uint begin, int count, const device uint* point_list,
	const device Mean2DConicOpacity* means2D_conic_opacity, const device RGBOpacity* rgb_opacity, Collected collected,
	float2 pixf, uint bucket_mask, device uint2* sampled_T_ar, thread bool& done, uint contributor,
	thread PixelBlend& px, thread uint& bucket_slot, float T_start, threadgroup atomic_uint* counter)
{
	const int rounds = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
	int toDo = count;
	const float2 ref2 = doubledTileReference(pixf, rank);
	const PixelRow row = pixelRow(collected, rank);
	const half stop_T = stopThreshold(T_start);
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		if (i != 0 && allDone(done, counter, rank))
			break;
		threadgroup_barrier(mem_flags::mem_threadgroup);   // the previous round's splats are no longer read
		const int pair_limit = fetchRound(true, rank, i, begin, count, toDo, point_list, means2D_conic_opacity,
			rgb_opacity, ref2, collected);
		const uint round_base = contributor + uint(i) * uint(BLOCK_SIZE);
		const uint exit_mask = kTraining ? (bucket_mask & kColorFlushMask) : kColorFlushMask;
		for (int j_begin = 0; !done && j_begin < pair_limit; j_begin += kBlendChunkSize)
		{
			const uint depth = uint(i * BLOCK_SIZE + j_begin);
			if ((i | j_begin) != 0 && (depth & exit_mask) == 0u)
			{
				const float3 exit = blendedColor(scaled, px, T_start);
				if ((depth & kColorFlushMask) == 0u)
					flushColor(px, exit);
				if (kTraining && (depth & bucket_mask) == 0u)
					storeBucketState(sampled_T_ar, bucket_slot++, rank,
						scaled ? half(T_start * float(blendT(px))) : blendT(px), exit);
			}
			done = blendChunk(kTraining, !scaled, px, collected, j_begin, min(j_begin + kBlendChunkSize, pair_limit), row,
				round_base + uint(j_begin), stop_T);
		}
	}
}

struct TilePixel { float2 position; bool inside; uint state, color; };

inline uint colorPlanePixels(bool training, uint W, uint H) { return W * (training ? 2u * pixel2Rows(H) : H); }

inline TilePixel tilePixel(uint tile_id, constant RenderParams& a, uint local_pixel_id)
{
	const uint cam = tile_id / a.tiles_per_image;
	const uint local_tile = tile_id - cam * a.tiles_per_image;
	const uint tile_y = local_tile / a.horizontal_blocks;
	const uint tile_x = local_tile - tile_y * a.horizontal_blocks;
	const uint2 pix = uint2(tile_x * uint(BLOCK_X) + local_pixel_id % uint(BLOCK_X), tile_y * uint(BLOCK_Y) + local_pixel_id / uint(BLOCK_X));
	const uint pix_id = a.W * pix.y + pix.x;
	const uint color_id = kTraining ? 2u * (a.W * (pix.y >> 1) + pix.x) + (pix.y & 1u) : pix_id;
	const uint plane = colorPlanePixels(kTraining, a.W, a.H);
	TilePixel t;
	t.position = float2(float(pix.x), float(pix.y));
	t.inside = pix.x < a.W && pix.y < a.H;
	t.color = cam * uint(NUM_CHANNELS) * plane + color_id;
	t.state = cam * plane + color_id;
	return t;
}

inline void storePixel(device half* out_half, device uchar* out_byte, uint plane, uint color_pix_id, float3 total,
	float T, constant RenderParams& a)
{
	const float bg[3] = {a.bg0, a.bg1, a.bg2};
	const float tot[3] = {total.x, total.y, total.z};
	for (int ch = 0; ch < NUM_CHANNELS; ch++)
	{
		const half color = half(tot[ch] * kHalfColorInvScale + T * bg[ch]);
		if (kTraining || kRenderFP16)
			out_half[uint(ch) * plane + color_pix_id] = color;
		else
		{
			const float x = saturate(float(color));
			out_byte[uint(ch) * plane + color_pix_id] = uchar(uint(fma(x, float(kImageByteMax), kImageRoundingOffset)));
		}
	}
}

// storeTile: pixel, contributor word and the block maximum of the contributor counts.
inline uint storeTile(bool inside, uint last, float3 total, float T, device uint* n_contrib, uint state_pix_id,
	device half* out_half, device uchar* out_byte, uint plane, uint color_pix_id, constant RenderParams& a,
	device uint* max_contrib, uint tile_id, uint rank, threadgroup atomic_uint* reduce, device uint* capacity_fault)
{
	if (inside)
	{
		if (kTraining)
			n_contrib[state_pix_id] = last;
		storePixel(out_half, out_byte, plane, color_pix_id, total, T, a);
	}
	else
		last = 0u;
	if (kTraining)
	{
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (rank == 0)
			atomic_store_explicit(reduce, 0u, memory_order_relaxed);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		atomic_fetch_max_explicit(reduce, last & kContributorMask, memory_order_relaxed);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		last = atomic_load_explicit(reduce, memory_order_relaxed);
		if (rank == 0)
		{
			max_contrib[tile_id] = last;
			if (last == kContributorMask)
				capacity_fault[0] = kFaultTileDepth;   // pair_overflow::recordCapacityFault
		}
	}
	return last;
}

inline void writeBucketTiles(uint rank, uint tile_id, uint2 range, uint first_bucket, int bucket_shift, uint last,
	device uint* bucket_to_tile)
{
	if (rank >= 32u)
		return;
	const uint bucket_mask = (1u << uint(bucket_shift)) - 1u;
	const uint num_buckets = ((range.y - range.x) + bucket_mask) >> uint(bucket_shift);
	const uint live_buckets = (last + bucket_mask) >> uint(bucket_shift);
	for (uint b = rank; b < num_buckets; b += 32u)
		bucket_to_tile[first_bucket + b] = b < live_buckets ? tile_id : kDeadBucket;
}

inline uint firstBucket(const device uint* per_tile_bucket_offset, uint tile_id)
{
	return tile_id == 0 ? 0 : per_tile_bucket_offset[tile_id - 1];
}

#define IGS_COLLECTED_STORAGE \
	threadgroup Splat2RowCoefficients collected_rows[BLOCK_Y * (BLOCK_SIZE / 2)]; \
	threadgroup Splat2RGB collected_rgb[BLOCK_SIZE / 2]; \
	threadgroup atomic_uint tg_counter; \
	Collected collected; \
	collected.rows = collected_rows; \
	collected.rgb = collected_rgb;

// renderTile: one unsplit tile per threadgroup (tiles with a split plan return; the split dispatches draw them).
kernel void igs_render_tiles(
	const device uint2* ranges [[buffer(0)]],
	const device uint* point_list [[buffer(1)]],
	const device uint* per_tile_bucket_offset [[buffer(2)]],
	device uint* bucket_to_tile [[buffer(3)]],
	device uint2* sampled_T_ar [[buffer(4)]],
	const device Mean2DConicOpacity* means2D_conic_opacity [[buffer(5)]],
	const device RGBOpacity* rgb_opacity [[buffer(6)]],
	device uint* n_contrib [[buffer(7)]],
	device uint* max_contrib [[buffer(8)]],
	device half* out_half [[buffer(9)]],
	device uchar* out_byte [[buffer(10)]],
	const device uint* tile_split_first [[buffer(11)]],
	constant RenderParams& a [[buffer(12)]],
	device uint* capacity_fault [[buffer(13)]],
	const device uint* tile_orders [[buffer(14)]],
	uint linear_tile [[threadgroup_position_in_grid]],
	uint rank [[thread_index_in_threadgroup]])
{
	IGS_COLLECTED_STORAGE
	const uint tile_id = orderedTile(linear_tile, a, tile_orders);
	const uint2 range = ranges[tile_id];
	const uint split_word = tile_split_first[tile_id];
	if (split_word < kNoTileSplit)
		return;
	const int bucket_shift = int(split_word & kBucketShiftMask);
	const uint bucket_mask = kTraining ? (1u << uint(bucket_shift)) - 1u : 0u;
	const TilePixel pixel = tilePixel(tile_id, a, rank);
	bool done = !pixel.inside;
	uint first_bucket = 0;
	if (kTraining)
		first_bucket = firstBucket(per_tile_bucket_offset, tile_id);
	PixelBlend px = startBlend();
	uint bucket_slot = first_bucket;
	renderWalk(false, rank, range.x, int(range.y - range.x), point_list, means2D_conic_opacity, rgb_opacity, collected,
		pixel.position, bucket_mask, sampled_T_ar, done, 0u, px, bucket_slot, 1.0f, &tg_counter);
	const float3 color = blendedColor(false, px, 1.0f);
	const uint plane = colorPlanePixels(kTraining, a.W, a.H);
	const uint last = storeTile(pixel.inside, kTraining ? packContributor(px.last_contributor, blendT(px)) : px.last_contributor,
		color, float(blendT(px)) * kHalfColorInvScale, n_contrib, pixel.state, out_half, out_byte, plane, pixel.color, a,
		max_contrib, tile_id, rank, &tg_counter, capacity_fault);
	if (kTraining)
		writeBucketTiles(rank, tile_id, range, first_bucket, bucket_shift, last, bucket_to_tile);
}

// ---- split tiles (P2: three dispatches instead of blocks waiting on each other) -------------------------

inline int2 tileSplitSpan(int depth, int tile_split_len, int n, int p)
{
	const int last_begin = (n - 1) * tile_split_len - ((n * tile_split_len - depth) & ~(kTileSplitAlign - 1));
	return p + 1 == n ? int2(last_begin, depth) : int2(p * tile_split_len, min((p + 1) * tile_split_len, last_begin));
}

struct SplitPart
{
	uint tile_id;
	uint first_tile_split;
	int p;
	int n;
	int2 span;
	bool last;
};

inline SplitPart loadSplitPart(uint i, const device uint* tile_split_list, const device uint* tile_split_first,
	const device uint2* ranges, int tile_split_len)
{
	SplitPart s;
	s.tile_id = tile_split_list[i];
	s.first_tile_split = tile_split_first[s.tile_id];
	const uint2 range = ranges[s.tile_id];
	const int depth = int(range.y - range.x);
	s.n = int(tileSplitCount(uint(depth), uint(tile_split_len)));
	s.p = int(i - s.first_tile_split);
	s.span = tileSplitSpan(depth, tile_split_len, s.n, s.p);
	s.last = s.p + 1 == s.n;
	return s;
}

// localExitTransmittance of every part but the last (part 0's equals the T of its own render).
kernel void igs_render_split_local_T(
	const device uint2* ranges [[buffer(0)]],
	const device uint* point_list [[buffer(1)]],
	const device Mean2DConicOpacity* means2D_conic_opacity [[buffer(2)]],
	const device RGBOpacity* rgb_opacity [[buffer(3)]],
	const device uint* tile_split_first [[buffer(4)]],
	const device uint* tile_split_list [[buffer(5)]],
	const device uint* tile_split_count [[buffer(6)]],
	const device uint2* image_plan [[buffer(7)]],
	device half* tile_split_local_T [[buffer(8)]],
	constant RenderParams& a [[buffer(9)]],
	uint i [[threadgroup_position_in_grid]],
	uint rank [[thread_index_in_threadgroup]])
{
	IGS_COLLECTED_STORAGE
	if (i >= min(*tile_split_count, a.split_cap))
		return;
	const SplitPart s = loadSplitPart(i, tile_split_list, tile_split_first, ranges, int(image_plan->x));
	if (s.last)
		return;
	const TilePixel pixel = tilePixel(s.tile_id, a, rank);
	const uint begin = ranges[s.tile_id].x + uint(s.span.x);
	const int count = s.span.y - s.span.x;
	half T = half(kHalfColorScale);
	bool done = !pixel.inside;
	const int rounds = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
	int toDo = count;
	const float2 ref2 = doubledTileReference(pixel.position, rank);
	const PixelRow row = pixelRow(collected, rank);
	const half stop_T = stopThreshold(1.0f);
	for (int r = 0; r < rounds; r++, toDo -= BLOCK_SIZE)
	{
		if (r != 0 && allDone(done, &tg_counter, rank))
			break;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		const int pair_limit = fetchRound(false, rank, r, begin, count, toDo, point_list, means2D_conic_opacity,
			rgb_opacity, ref2, collected);
		for (int j = 0; !done && j < pair_limit; j += 2)
		{
			if (stopped(T, stop_T))
				break;
			const Splat2Alpha splats = splat2AlphaAt(collected, j, row);
			if (!belowMinAlpha(splats.power.x))
				T = stepTransmittance(T, splats.alpha.x);
			if (!belowMinAlpha(splats.power.y))
				T = stepTransmittance(T, splats.alpha.y);
		}
		done = done || stopped(T, stop_T);
	}
	tile_split_local_T[i * uint(BLOCK_SIZE) + rank] = T;
}

// The scaled render of every part: its own colour, contributors and bucket checkpoints, and the exit state that
// the composite dispatch reads.
kernel void igs_render_split_parts(
	const device uint2* ranges [[buffer(0)]],
	const device uint* point_list [[buffer(1)]],
	const device uint* per_tile_bucket_offset [[buffer(2)]],
	device uint2* sampled_T_ar [[buffer(3)]],
	const device Mean2DConicOpacity* means2D_conic_opacity [[buffer(4)]],
	const device RGBOpacity* rgb_opacity [[buffer(5)]],
	const device uint* tile_split_first [[buffer(6)]],
	const device uint* tile_split_list [[buffer(7)]],
	const device uint* tile_split_count [[buffer(8)]],
	const device uint2* image_plan [[buffer(9)]],
	const device half* tile_split_local_T [[buffer(10)]],
	device uint2* tile_split_exit [[buffer(11)]],
	device uint* tile_split_last [[buffer(12)]],
	device uint* tile_split_slot_end [[buffer(13)]],
	device float* tile_split_own_color [[buffer(14)]],
	constant RenderParams& a [[buffer(15)]],
	uint i [[threadgroup_position_in_grid]],
	uint rank [[thread_index_in_threadgroup]])
{
	IGS_COLLECTED_STORAGE
	if (i >= min(*tile_split_count, a.split_cap))
		return;
	const uint2 plan = *image_plan;
	const int bucket_shift = int(plan.y);
	const uint bucket_mask = kTraining ? (1u << uint(bucket_shift)) - 1u : 0u;
	const SplitPart s = loadSplitPart(i, tile_split_list, tile_split_first, ranges, int(plan.x));
	const TilePixel pixel = tilePixel(s.tile_id, a, rank);
	const uint2 range = ranges[s.tile_id];
	float T_start = 1.0f;
	for (int r = 0; r < s.p; ++r)
		T_start *= max(float(tile_split_local_T[(s.first_tile_split + uint(r)) * uint(BLOCK_SIZE) + rank]), 0.0f) * kHalfColorInvScale;
	bool done = !pixel.inside;
	PixelBlend px = startBlend();
	uint slot_begin = 0;
	if (kTraining)
		slot_begin = firstBucket(per_tile_bucket_offset, s.tile_id) + (uint(s.span.x) >> uint(bucket_shift));
	uint bucket_slot = slot_begin;
	renderWalk(true, rank, range.x + uint(s.span.x), s.span.y - s.span.x, point_list, means2D_conic_opacity, rgb_opacity,
		collected, pixel.position, bucket_mask, sampled_T_ar, done, uint(s.span.x), px, bucket_slot, T_start, &tg_counter);
	const half T_true = half(T_start * float(blendT(px)));
	if (!s.last && !done)
	{
		const float3 exit = blendedColor(true, px, T_start);
		flushColor(px, exit);
		if (kTraining)
			storeBucketState(sampled_T_ar, bucket_slot++, rank, T_true, exit);
	}
	const float3 own = blendedColor(true, px, T_start);
	const uint o = i * uint(BLOCK_SIZE) + rank;
	tile_split_exit[o] = packBucketState(T_true, own);
	tile_split_last[o] = (kTraining ? px.last_contributor : 0u) | ((pixel.inside && done) ? kTileSplitStopped : 0u);
	tile_split_slot_end[o] = bucket_slot;
	tile_split_own_color[3 * o] = own.x;
	tile_split_own_color[3 * o + 1] = own.y;
	tile_split_own_color[3 * o + 2] = own.z;
}

// Composite: earlier parts' colours into each later part's bucket checkpoints (training), and the pixel of the
// last part from the parts in front of it (compositeEarlierTileSplits, storeTile).
kernel void igs_render_split_composite(
	const device uint2* ranges [[buffer(0)]],
	const device uint* per_tile_bucket_offset [[buffer(1)]],
	device uint* bucket_to_tile [[buffer(2)]],
	device uint2* sampled_T_ar [[buffer(3)]],
	device uint* n_contrib [[buffer(4)]],
	device uint* max_contrib [[buffer(5)]],
	device half* out_half [[buffer(6)]],
	device uchar* out_byte [[buffer(7)]],
	const device uint* tile_split_first [[buffer(8)]],
	const device uint* tile_split_list [[buffer(9)]],
	const device uint* tile_split_count [[buffer(10)]],
	const device uint2* image_plan [[buffer(11)]],
	const device uint2* tile_split_exit [[buffer(12)]],
	const device uint* tile_split_last [[buffer(13)]],
	const device uint* tile_split_slot_end [[buffer(14)]],
	const device float* tile_split_own_color [[buffer(15)]],
	constant RenderParams& a [[buffer(16)]],
	device uint* capacity_fault [[buffer(17)]],
	uint i [[threadgroup_position_in_grid]],
	uint rank [[thread_index_in_threadgroup]])
{
	threadgroup atomic_uint tg_counter;
	if (i >= min(*tile_split_count, a.split_cap))
		return;
	const uint2 plan = *image_plan;
	const int bucket_shift = int(plan.y);
	const SplitPart s = loadSplitPart(i, tile_split_list, tile_split_first, ranges, int(plan.x));
	if (s.p == 0 && !s.last)
		return;
	if (!kTraining && !s.last)
		return;
	const TilePixel pixel = tilePixel(s.tile_id, a, rank);
	const uint2 range = ranges[s.tile_id];
	const uint o = i * uint(BLOCK_SIZE) + rank;
	half own_T;
	half own_color[3];
	unpackBucketState(tile_split_exit[o], own_T, own_color);
	uint last = tile_split_last[o] & ~kTileSplitStopped;
	half last_T = own_T;
	half stop_T = own_T;
	float before_r = 0.0f, before_g = 0.0f, before_b = 0.0f;
	bool earlier_stopped = false;
	if (s.p > 0)
	{
		uint earlier_last = 0u;
		half earlier_T = last_T;
		for (int r = 0; r < s.p && !earlier_stopped; ++r)
		{
			const uint offset = (s.first_tile_split + uint(r)) * uint(BLOCK_SIZE) + rank;
			half exit_T;
			half color[3];
			unpackBucketState(tile_split_exit[offset], exit_T, color);
			before_r += float(color[0]);
			before_g += float(color[1]);
			before_b += float(color[2]);
			if (s.last)
			{
				const uint v = tile_split_last[offset];
				if (kTraining && (v & ~kTileSplitStopped) > earlier_last)
				{
					earlier_last = v & ~kTileSplitStopped;
					earlier_T = exit_T;
				}
				if ((v & kTileSplitStopped) != 0u)
				{
					earlier_stopped = true;
					stop_T = exit_T;
				}
			}
		}
		if (kTraining && s.last)
		{
			last_T = earlier_stopped || earlier_last > last ? earlier_T : last_T;
			last = earlier_stopped ? earlier_last : max(last, earlier_last);
		}
		if (kTraining)
		{
			const uint slot_begin = firstBucket(per_tile_bucket_offset, s.tile_id) + (uint(s.span.x) >> uint(bucket_shift));
			const uint slot_end = tile_split_slot_end[o];
			for (uint k = slot_begin; k < slot_end; ++k)
			{
				const uint idx = bucketStateIndex(k * uint(BLOCK_SIZE) + rank);
				const uint2 packed = sampled_T_ar[idx];
				half T;
				half prefix[3];
				unpackBucketState(packed, T, prefix);
				sampled_T_ar[idx] = packBucketStateWord(packed, float3(float(prefix[0]) + before_r,
					float(prefix[1]) + before_g, float(prefix[2]) + before_b));
			}
		}
	}
	if (!s.last)
		return;
	const float T = float(stop_T) * kHalfColorInvScale;
	float3 total = float3(before_r, before_g, before_b);
	if (!earlier_stopped)
		total += float3(tile_split_own_color[3 * o], tile_split_own_color[3 * o + 1], tile_split_own_color[3 * o + 2]);
	uint word = last;
	if (kTraining)
		word = packContributor(last, last_T);
	const uint plane = colorPlanePixels(kTraining, a.W, a.H);
	word = storeTile(pixel.inside, word, total, T, n_contrib, pixel.state, out_half, out_byte, plane, pixel.color, a,
		max_contrib, s.tile_id, rank, &tg_counter, capacity_fault);
	if (kTraining)
		writeBucketTiles(rank, s.tile_id, range, firstBucket(per_tile_bucket_offset, s.tile_id), bucket_shift, word,
			bucket_to_tile);
}
