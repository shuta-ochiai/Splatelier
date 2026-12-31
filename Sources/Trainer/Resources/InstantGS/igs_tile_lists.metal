// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// The tiles' splat lists without a sort of all pairs (P2, P4): the same lists as the radix sort and tie ranking of
// igs_binning.metal, bit for bit. A tile's list is ordered by (depth key, splat id) and both are known when a pair is
// made, so the lists do not need a stable sort over the whole draw: the preprocess counts the pairs of every tile, a
// scan gives each tile its place, every pair goes straight to its tile, and each tile sorts its own list in threadgroup
// memory. Lists of more than `kTileSortItems` splats are sorted in chunks and merged by a threadgroup each. A pair is
// written once and read once there (16 bytes, where three radix passes over 8-byte keys move about 90), and no pass runs
// over the capacity. The walk of the large splats is upstream's (tile_walk.cuh and forward.cu of InstantGS, Apache-2.0,
// Copyright 2026 Jongyoon Kim and Jungdam Won).

constant constexpr uint kTileSortIndexBits = 10u;
constant constexpr uint kTileSortItems = 1u << kTileSortIndexBits;
constant constexpr uint kTileSortThreads = 128u;
constant constexpr uint kTileShortItems = 256u;
constant constexpr uint kTileShortThreads = 32u;
constant constexpr uint kTileMergeThreads = 256u;
constant constexpr uint kTilePlanThreads = 1024u;

struct TileListParams
{
	uint emit_cap;       // pairs the buffers hold; a draw with more gets empty lists (it is drawn again)
	uint total_tiles;
	uint P, total;       // Gaussians, and splats of all cameras
	float compact_box_mult;
	uint grid_x, grid_y;
	float last_pixel_x, last_pixel_y;
	uint large_blocks;   // threadgroups of the large splats' walk
	uint chunk_cap;      // entries of the chunk list, the long lists from its back
};

// Indirect arguments, three words each: small splats, large splats, chunks to sort, lists to merge.
constant constexpr uint kArgsSmall = 0u, kArgsLarge = 1u, kArgsChunks = 2u, kArgsMerge = 3u, kArgsCount = 4u;

// `count` pairs from `start`: a chunk of a long list, or the list.
struct TileChunk { uint start, count; };

// The scan of the tiles' pair counts, one threadgroup: ranges[t] = (start, start), the second word being the cursor of
// the pairs to come, which leaves (start, end); tile_ends (the counts' buffer) the end each tile has room for.
kernel void igs_tile_list_plan(device uint* tile_counts [[buffer(0)]], constant TileListParams& a [[buffer(1)]],
	device uint* emit_counter [[buffer(2)]], device uint2* ranges [[buffer(3)]], device uint* args [[buffer(4)]],
	device TileChunk* chunks [[buffer(5)]],
	uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
	uint sg [[simdgroup_index_in_threadgroup]])
{
	constexpr uint kGroups = kTilePlanThreads / 32u;
	threadgroup uint3 sg_totals[kGroups];
	const uint per = (a.total_tiles + kTilePlanThreads - 1u) / kTilePlanThreads;
	const uint first = min(t * per, a.total_tiles), last = min(first + per, a.total_tiles);
	uint3 local = uint3(0u);   // pairs, chunks, long lists
	for (uint i = first; i < last; ++i)
	{
		const uint n = tile_counts[i];
		local += uint3(n, n > kTileSortItems ? uint2((n + kTileSortItems - 1u) / kTileSortItems, 1u) : uint2(0u));
	}
	const uint3 inclusive = uint3(simd_prefix_inclusive_sum(local.x), simd_prefix_inclusive_sum(local.y),
		simd_prefix_inclusive_sum(local.z));
	if (lane == 31u)
		sg_totals[sg] = inclusive;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	uint3 base = inclusive - local, total = uint3(0u);
	for (uint s = 0u; s < kGroups; ++s)
	{
		base += s < sg ? sg_totals[s] : uint3(0u);
		total += sg_totals[s];
	}
	const bool fits = total.x <= a.emit_cap;
	for (uint i = first; i < last; ++i)
	{
		const uint n = fits ? tile_counts[i] : 0u;
		ranges[i] = n != 0u ? uint2(base.x) : uint2(0u);
		if (n > kTileSortItems)
		{
			chunks[a.chunk_cap - 1u - base.z++] = TileChunk{base.x, n};
			for (uint c = 0u; c < n; c += kTileSortItems)
				chunks[base.y++] = TileChunk{base.x + c, min(n - c, kTileSortItems)};
		}
		base.x += n;
		tile_counts[i] = base.x;
	}
	if (t < kArgsCount)
	{
		const uint groups = t == kArgsSmall ? (emit_counter[kEmitCountedLarge] + kTileSortThreads - 1u) / kTileSortThreads
			: t == kArgsLarge ? min(emit_counter[kEmitUncountedLarge], a.large_blocks) : t == kArgsChunks ? total.y : total.z;
		args[3u * t] = fits ? groups : 0u;
		args[3u * t + 1u] = 1u;
		args[3u * t + 2u] = 1u;
	}
	if (t == 0u)
		emit_counter[kEmitPairs] = total.x;
}

// Puts a splat's pairs into its tiles' lists, in any order.
struct TileListEmit
{
	device atomic_uint* cursors;       // ranges, as words
	const device uint* tile_ends;
	device uint2* pairs;
	uint tile_base;
	uint2 pair;                        // splat id, depth key
	void operator()(uint tile)
	{
		const uint slot = atomic_fetch_add_explicit(cursors + 2u * (tile_base + tile) + 1u, 1u, memory_order_relaxed);
		if (slot < tile_ends[tile_base + tile])
			pairs[slot] = pair;
	}
};

kernel void igs_tile_list_emit(const device uint2* splat_list [[buffer(0)]], const device uint* emit_counter [[buffer(1)]],
	const device Mean2DConicOpacity* means2D_conic_opacity [[buffer(2)]], constant TileListParams& a [[buffer(3)]],
	device atomic_uint* cursors [[buffer(4)]], const device uint* tile_ends [[buffer(5)]], device uint2* pairs [[buffer(6)]],
	uint gid [[thread_position_in_grid]])
{
	if (gid >= emit_counter[kEmitCountedLarge])
		return;
	const uint2 item = splat_list[gid];
	const Mean2DConicOpacity m = means2D_conic_opacity[item.x];
	const float4 con_o = negatedConicOpacity(m);
	const uint2 grid = uint2(a.grid_x, a.grid_y);
	const TileWalkGeometry g = prepareTileWalk(m.xy, con_o, grid, a.compact_box_mult, float2(a.last_pixel_x, a.last_pixel_y));
	if (!g.valid)
		return;
	TileListEmit emit{cursors, tile_ends, pairs, (item.x / a.P) * (a.grid_x * a.grid_y), item};
	visitTiles(g, con_o, m.xy, a.grid_x, emit);
}

// The upper span `processTiles` has at slice u: at the slice's far edge, past the ellipse's end the last one before it.
inline float2 upperSpan(TileWalkGeometry g, float4 con_o, float2 p, int u, float tile_u)
{
	const int line = min(u + 1, int(floor(g.hi.x / tile_u)));
	return line > g.cut_lo.x ? computeEllipseIntersection(con_o, g.disc, g.t, p, g.along_y, float(line) * tile_u, g.inv_a_v)
		: float2(g.hi.y, g.lo.y);
}

// A large splat's tiles, walked by a threadgroup: every thread takes one slice, then the SIMD groups share the slices'
// tiles out, one per lane.
template <typename Visitor>
inline void walkLargeSplat(Mean2DConicOpacity m, constant TileListParams& a, threadgroup int2* slice_tiles,
	thread Visitor& visit, uint tid, uint lane)
{
	const float4 con_o = negatedConicOpacity(m);
	const TileWalkGeometry g = prepareTileWalk(m.xy, con_o, uint2(a.grid_x, a.grid_y), a.compact_box_mult,
		float2(a.last_pixel_x, a.last_pixel_y));
	const float tile_u = g.along_y ? float(BLOCK_Y) : float(BLOCK_X);
	const float inv_tile_v = g.along_y ? 1.0f / float(BLOCK_X) : 1.0f / float(BLOCK_Y);
	const int slices = g.valid ? g.cut_hi.x - g.cut_lo.x : 0;
	for (int first = 0; first < slices; first += int(kLargeSplatThreads))
	{
		const int u = g.cut_lo.x + first + int(tid);
		if (u < g.cut_hi.x)
		{
			const float u0 = float(u) * tile_u;
			const float2 lower = u == g.cut_lo.x ? firstSpan(g, con_o, m.xy, u0) : upperSpan(g, con_o, m.xy, u - 1, tile_u);
			slice_tiles[tid] = sliceTiles(g, u0, u0 + tile_u, lower, upperSpan(g, con_o, m.xy, u, tile_u), inv_tile_v,
				g.cut_lo, g.cut_hi);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		for (int k = int(tid / 32u); k < min(int(kLargeSplatThreads), slices - first); k += int(kLargeSplatWarps))
		{
			const int2 tiles = slice_tiles[k];
			for (int v = tiles.x + int(lane); v < tiles.y; v += 32)
				visit(walkTileId(g.along_y, g.cut_lo.x + first + k, v, a.grid_x));
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
}

kernel void igs_tile_list_count_large(const device uint2* splat_list [[buffer(0)]],
	const device uint* emit_counter [[buffer(1)]], const device Mean2DConicOpacity* means2D_conic_opacity [[buffer(2)]],
	constant TileListParams& a [[buffer(3)]], device atomic_uint* tile_counts [[buffer(4)]],
	uint block [[threadgroup_position_in_grid]], uint blocks [[threadgroups_per_grid]],
	uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
	threadgroup int2 slice_tiles[kLargeSplatThreads];
	const uint count = emit_counter[kEmitUncountedLarge];
	for (uint i = block; i < count; i += blocks)
	{
		const uint splat = splat_list[a.total - 1u - i].x;
		TileCount visit{tile_counts + (splat / a.P) * (a.grid_x * a.grid_y)};
		walkLargeSplat(means2D_conic_opacity[splat], a, slice_tiles, visit, tid, lane);
	}
}

kernel void igs_tile_list_emit_large(const device uint2* splat_list [[buffer(0)]],
	const device uint* emit_counter [[buffer(1)]], const device Mean2DConicOpacity* means2D_conic_opacity [[buffer(2)]],
	constant TileListParams& a [[buffer(3)]], device atomic_uint* cursors [[buffer(4)]],
	const device uint* tile_ends [[buffer(5)]], device uint2* pairs [[buffer(6)]],
	uint block [[threadgroup_position_in_grid]], uint blocks [[threadgroups_per_grid]],
	uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
	threadgroup int2 slice_tiles[kLargeSplatThreads];
	const uint count = emit_counter[kEmitUncountedLarge];
	for (uint i = block; i < count; i += blocks)
	{
		const uint2 item = splat_list[a.total - 1u - i];
		TileListEmit visit{cursors, tile_ends, pairs, (item.x / a.P) * (a.grid_x * a.grid_y), item};
		walkLargeSplat(means2D_conic_opacity[item.x], a, slice_tiles, visit, tid, lane);
	}
}

// The last five steps of a bitonic merge: 32 lanes whose keys are bitonic, into ascending order.
inline uint mergeLanes(uint v, uint lane)
{
	for (uint bit = 16u; bit != 0u; bit >>= 1u)
	{
		const uint other = simd_shuffle_xor(v, ushort(bit));
		v = (lane & bit) == 0u ? min(v, other) : max(v, other);
	}
	return v;
}

// The 32 lanes' keys in ascending order (Batcher's bitonic network).
inline uint sortLanes(uint v, uint lane)
{
	for (uint k = 2u; k < 32u; k *= 2u)
		for (uint bit = k / 2u; bit != 0u; bit >>= 1u)
		{
			const uint other = simd_shuffle_xor(v, ushort(bit));
			v = ((lane & bit) == 0u) == ((lane & k) == 0u) ? min(v, other) : max(v, other);
		}
	return mergeLanes(v, lane);
}

// `rows` (1 to 4) rows of 32 keys in ascending order, one key of every row in each lane. Keys past the last are ~0.
inline void sortRows(thread uint* v, uint rows, uint lane)
{
	for (uint r = 0u; r < rows; ++r)
		v[r] = sortLanes(v[r], lane);
	const ushort mirror = 31;
	for (uint r = 0u; r + 1u < rows; r += 2u)
	{
		const uint other = simd_shuffle_xor(v[r + 1u], mirror);
		v[r + 1u] = mergeLanes(max(v[r], other), lane);
		v[r] = mergeLanes(min(v[r], other), lane);
	}
	if (rows <= 2u)
		return;
	const uint x = simd_shuffle_xor(v[3], mirror), y = simd_shuffle_xor(v[2], mirror);
	const uint low0 = min(v[0], x), low1 = min(v[1], y), high0 = max(v[0], x), high1 = max(v[1], y);
	v[0] = mergeLanes(min(low0, low1), lane);
	v[1] = mergeLanes(max(low0, low1), lane);
	v[2] = mergeLanes(min(high0, high1), lane);
	v[3] = mergeLanes(max(high0, high1), lane);
}

// Sorts `n` (at most kTileSortItems) pairs from `start` by depth key and splat id. The keys sorted are the depth key
// (at most 32 - kTileSortIndexBits bits) and the pair's place, 32 bits; equal depth keys, few, are ranked by id at the end.
// `store(i, id, depth)` gets the pair of rank i.
template <uint THREADS, typename Store>
inline void sortTileList(const device uint2* pairs, uint start, uint n, threadgroup uint* a, threadgroup uint* b,
	threadgroup uint* ids, Store store, uint t, uint lane, uint sg)
{
	constexpr uint kRun = 128u;   // keys a SIMD group sorts in its registers
	for (uint first = sg * kRun; first < n; first += THREADS / 32u * kRun)
	{
		uint v[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
		for (uint r = 0u; r < 4u; ++r)
		{
			const uint i = first + 32u * r + lane;
			if (i < n)
			{
				const uint2 pair = pairs[start + i];
				ids[i] = pair.x;
				v[r] = (pair.y << kTileSortIndexBits) | i;
			}
		}
		sortRows(v, min(4u, (n - first + 31u) / 32u), lane);
		for (uint r = 0u; r < 4u; ++r)
			if (first + 32u * r + lane < n)
				a[first + 32u * r + lane] = v[r];
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	// Merges of two runs: every thread finds where its outputs begin in both (merge path), then takes them in turn.
	const uint per = n <= THREADS ? 1u : 1u << (32u - clz((n - 1u) / THREADS));
	const uint begin = t * per;
	threadgroup uint* src = a;
	threadgroup uint* dst = b;
	for (uint w = kRun; w < n; w *= 2u)
	{
		if (begin < n)
		{
			const uint base = begin & ~(2u * w - 1u);
			const uint end_a = min(base + w, n), end_b = min(base + 2u * w, n);
			const uint d = begin - base;
			uint lo = d > end_b - end_a ? d - (end_b - end_a) : 0u, hi = min(d, end_a - base);
			while (lo < hi)
			{
				const uint mid = (lo + hi) >> 1;
				if (src[base + mid] < src[end_a + d - 1u - mid])
					lo = mid + 1u;
				else
					hi = mid;
			}
			uint i = base + lo, j = end_a + d - lo;
			uint x = i < end_a ? src[i] : 0xFFFFFFFFu, y = j < end_b ? src[j] : 0xFFFFFFFFu;
			for (uint o = begin; o < min(begin + per, n); ++o)
			{
				const bool left = j >= end_b || (i < end_a && x < y);
				dst[o] = left ? x : y;
				if (left)
				{
					++i;
					x = i < end_a ? src[i] : 0xFFFFFFFFu;
				}
				else
				{
					++j;
					y = j < end_b ? src[j] : 0xFFFFFFFFu;
				}
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		threadgroup uint* const other = src;
		src = dst;
		dst = other;
	}
	for (uint i = t; i < n; i += THREADS)
	{
		const uint key = src[i], depth = key >> kTileSortIndexBits;
		const uint id = ids[key & (kTileSortItems - 1u)];
		uint rank = i;
		if ((i > 0u && src[i - 1u] >> kTileSortIndexBits == depth) || (i + 1u < n && src[i + 1u] >> kTileSortIndexBits == depth))
		{
			for (uint k = i; k-- > 0u && src[k] >> kTileSortIndexBits == depth;)
				rank -= ids[src[k] & (kTileSortItems - 1u)] > id ? 1u : 0u;
			for (uint k = i + 1u; k < n && src[k] >> kTileSortIndexBits == depth; ++k)
				rank += ids[src[k] & (kTileSortItems - 1u)] < id ? 1u : 0u;
		}
		store(rank, id, depth);
	}
}

struct StoreIds
{
	device uint* out;
	void operator()(uint i, uint id, uint) const { out[i] = id; }
};

struct StorePairs
{
	device uint2* out;
	void operator()(uint i, uint id, uint depth) const { out[i] = uint2(id, depth); }
};

// One threadgroup per tile, for the lists of LOW < n <= ITEMS splats.
template <uint LOW, uint ITEMS, uint THREADS>
kernel void igs_tile_list_sort(const device uint2* ranges [[buffer(0)]], const device uint2* pairs [[buffer(1)]],
	device uint* point_list [[buffer(2)]],
	uint tile [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
	uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
	threadgroup uint a[ITEMS], b[ITEMS], ids[ITEMS];
	const uint2 range = ranges[tile];
	const uint n = range.y - range.x;
	if (n > LOW && n <= ITEMS)
		sortTileList<THREADS>(pairs, range.x, n, a, b, ids, StoreIds{point_list + range.x}, t, lane, sg);
}

template [[host_name("igs_tile_list_sort_short")]] kernel void igs_tile_list_sort<0, kTileShortItems, kTileShortThreads>(
	const device uint2*, const device uint2*, device uint*, uint, uint, uint, uint);
template [[host_name("igs_tile_list_sort")]] kernel void igs_tile_list_sort<kTileShortItems, kTileSortItems, kTileSortThreads>(
	const device uint2*, const device uint2*, device uint*, uint, uint, uint, uint);

// One threadgroup per chunk of a longer list, in place.
kernel void igs_tile_list_sort_chunk(const device TileChunk* chunks [[buffer(0)]], device uint2* pairs [[buffer(1)]],
	uint group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
	uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
	threadgroup uint a[kTileSortItems], b[kTileSortItems], ids[kTileSortItems];
	const TileChunk c = chunks[group];
	sortTileList<kTileSortThreads>(pairs, c.start, c.count, a, b, ids, StorePairs{pairs + c.start}, t, lane, sg);
}

inline ulong pairOrder(uint2 pair) { return as_type<ulong>(pair); }   // depth key, then splat id

// One threadgroup per long list: merges its sorted chunks, every round into the other buffer and the last one into the
// splat ids.
kernel void igs_tile_list_merge(const device TileChunk* chunks [[buffer(0)]], constant TileListParams& a [[buffer(1)]],
	device uint2* pairs [[buffer(2)]], device uint2* spare [[buffer(3)]], device uint* point_list [[buffer(4)]],
	uint group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]])
{
	const TileChunk list = chunks[a.chunk_cap - 1u - group];
	const uint n = list.count;
	const uint per = (n + kTileMergeThreads - 1u) / kTileMergeThreads;
	const uint2 none = uint2(0xFFFFFFFFu);
	device uint2* src = pairs + list.start;
	device uint2* dst = spare + list.start;
	device uint* ids = point_list + list.start;
	for (uint w = kTileSortItems; w < n; w *= 2u)
	{
		const bool last = 2u * w >= n;
		// The thread's outputs, up to `per`, can lie in two pairs of runs.
		for (uint o = min(t * per, n), end = min(o + per, n); o < end;)
		{
			const uint base = o & ~(2u * w - 1u);
			const uint end_a = min(base + w, n), end_b = min(base + 2u * w, n);
			const uint d = o - base;
			uint lo = d > end_b - end_a ? d - (end_b - end_a) : 0u, hi = min(d, end_a - base);
			while (lo < hi)
			{
				const uint mid = (lo + hi) >> 1;
				if (pairOrder(src[base + mid]) < pairOrder(src[end_a + d - 1u - mid]))
					lo = mid + 1u;
				else
					hi = mid;
			}
			uint i = base + lo, j = end_a + d - lo;
			uint2 x = i < end_a ? src[i] : none, y = j < end_b ? src[j] : none;
			for (; o < min(end, end_b); ++o)
			{
				const bool left = j >= end_b || (i < end_a && pairOrder(x) < pairOrder(y));
				if (last)
					ids[o] = left ? x.x : y.x;
				else
					dst[o] = left ? x : y;
				if (left)
				{
					++i;
					x = i < end_a ? src[i] : none;
				}
				else
				{
					++j;
					y = j < end_b ? src[j] : none;
				}
			}
		}
		threadgroup_barrier(mem_flags::mem_device);
		device uint2* const other = src;
		src = dst;
		dst = other;
	}
}
