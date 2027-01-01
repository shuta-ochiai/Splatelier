// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Scan, radix sort, tile ranges with tie ranking, bucket offsets and tile-split plan of the InstantGS port.
// Ported from InstantGS (Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won): rasterizer/binning.cu,
// rasterizer/kernels.h (imageTileSplitPlan) and common/radix_sort.cu.
//
// P2: upstream's onesweep radix sort and its bucket-offset scan chain blocks with a decoupled look-back,
// which spins on flags of other blocks. Metal does not promise that a spinning threadgroup lets an
// earlier one run, so the sort here is a reduce-then-scan LSD radix sort over the same key bits (stable,
// so the order is the same), and the scans are three-phase scans.

// ---- three-phase inclusive scan of uint ----------------------------------------------------------

constant constexpr uint kScanThreads = 256;
constant constexpr uint kScanItems = 4;
constant constexpr uint kScanBlockItems = kScanThreads * kScanItems;

struct ScanParams { uint n; uint exclusive; };

// Phase 1: each threadgroup scans 1024 items into `out` (inclusive) and writes its total.
kernel void igs_scan_blocks(const device uint* in [[buffer(0)]], constant ScanParams& a [[buffer(1)]],
	device uint* out [[buffer(2)]], device uint* block_totals [[buffer(3)]],
	uint block [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
	uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
	threadgroup uint sg_totals[kScanThreads / 32];
	const uint first = block * kScanBlockItems + t * kScanItems;
	uint v[kScanItems];
	uint local = 0;
	for (uint k = 0; k < kScanItems; ++k)
	{
		v[k] = first + k < a.n ? in[first + k] : 0u;
		local += v[k];
	}
	const uint inclusive = simd_prefix_inclusive_sum(local);
	if (lane == 31)
		sg_totals[sg] = inclusive;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	uint sg_base = 0;
	for (uint s = 0; s < sg; ++s)
		sg_base += sg_totals[s];
	uint running = sg_base + inclusive - local;
	for (uint k = 0; k < kScanItems; ++k)
	{
		running += v[k];
		if (first + k < a.n)
			out[first + k] = a.exclusive != 0u ? running - v[k] : running;
	}
	if (t == kScanThreads - 1)
		block_totals[block] = sg_base + inclusive;
}

// Phase 2: one threadgroup turns the block totals into exclusive block offsets.
kernel void igs_scan_totals(device uint* block_totals [[buffer(0)]], constant uint& blocks [[buffer(1)]],
	uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
	uint sg [[simdgroup_index_in_threadgroup]])
{
	threadgroup uint sg_totals[kScanThreads / 32];
	threadgroup uint carry;
	if (t == 0)
		carry = 0;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint base = 0; base < blocks; base += kScanThreads)
	{
		const uint i = base + t;
		const uint v = i < blocks ? block_totals[i] : 0u;
		const uint inclusive = simd_prefix_inclusive_sum(v);
		if (lane == 31)
			sg_totals[sg] = inclusive;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		uint sg_base = 0;
		for (uint s = 0; s < sg; ++s)
			sg_base += sg_totals[s];
		const uint c = carry;
		if (i < blocks)
			block_totals[i] = c + sg_base + inclusive - v;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (t == kScanThreads - 1)
			carry = c + sg_base + inclusive;
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
}

// Phase 3: add each block's offset.
kernel void igs_scan_add(device uint* out [[buffer(0)]], const device uint* block_offsets [[buffer(1)]],
	constant ScanParams& a [[buffer(2)]], uint block [[threadgroup_position_in_grid]],
	uint t [[thread_index_in_threadgroup]])
{
	const uint offset = block_offsets[block];
	const uint first = block * kScanBlockItems + t * kScanItems;
	for (uint k = 0; k < kScanItems; ++k)
		if (first + k < a.n)
			out[first + k] += offset;
}

// ---- LSD radix sort of ulong keys over bits [begin, end) ----------------------------------------

constant constexpr uint kRadixThreads = 256;
constant constexpr uint kRadixDigits = 256;
constant constexpr uint kRadixRounds = 16;
constant constexpr uint kRadixTileItems = kRadixThreads * kRadixRounds;   // 4096, upstream's kTileItems

struct RadixParams
{
	uint cap;
	uint shift;
	uint bits;      // digit bits of this pass (8, or fewer for the last one)
	uint blocks;
};

inline uint radixDigit(ulong key, constant RadixParams& a)
{
	return uint(key >> a.shift) & ((1u << a.bits) - 1u);
}

// Digit counts per block, digit-major: hist[digit * blocks + block].
kernel void igs_radix_histogram(const device ulong* keys [[buffer(0)]], const device uint* count_buf [[buffer(1)]],
	constant RadixParams& a [[buffer(2)]], device uint* hist [[buffer(3)]],
	uint block [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]])
{
	threadgroup atomic_uint counts[kRadixDigits];
	const uint count = min(*count_buf, a.cap);
	const uint first = block * kRadixTileItems;
	if (first >= count)
	{
		// Blocks past the live count (capacity-sized grids) contribute nothing.
		hist[t * a.blocks + block] = 0u;
		return;
	}
	atomic_store_explicit(&counts[t], 0u, memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint r = 0; r < kRadixRounds; ++r)
	{
		const uint i = first + r * kRadixThreads + t;
		if (i < count)
			atomic_fetch_add_explicit(&counts[radixDigit(keys[i], a)], 1u, memory_order_relaxed);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	hist[t * a.blocks + block] = atomic_load_explicit(&counts[t], memory_order_relaxed);
}

// Stable scatter: keys keep their input order within a digit. `offsets` is the exclusive scan of `hist`.
kernel void igs_radix_scatter(const device ulong* keys_in [[buffer(0)]], const device uint* count_buf [[buffer(1)]],
	constant RadixParams& a [[buffer(2)]], const device uint* offsets [[buffer(3)]], device ulong* keys_out [[buffer(4)]],
	uint block [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
	uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
	constexpr uint kGroups = kRadixThreads / 32;
	threadgroup uint sg_count[kGroups][kRadixDigits];
	threadgroup uint run[kRadixDigits];
	const uint count = min(*count_buf, a.cap);
	const uint first = block * kRadixTileItems;
	if (first >= count)
		return;
	run[t] = offsets[t * a.blocks + block];
	for (uint r = 0; r < kRadixRounds; ++r)
	{
		for (uint s = 0; s < kGroups; ++s)
			sg_count[s][t] = 0;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		const uint i = first + r * kRadixThreads + t;
		const bool live = i < count;
		const ulong key = live ? keys_in[i] : 0ul;
		const uint digit = live ? radixDigit(key, a) : 0u;
		// Lanes of this SIMD group with the same digit (the 8-bit match of upstream's multisplit).
		uint same = ballot(live);
		for (uint b = 0; b < 8; ++b)
		{
			const uint ones = ballot(live && ((digit >> b) & 1u) != 0u);
			same &= ((digit >> b) & 1u) != 0u ? ones : ~ones;
		}
		const uint below = same & ((1u << lane) - 1u);
		const uint rank = popcount(below);
		if (live && below == 0u)
			sg_count[sg][digit] = popcount(same);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		// Thread t owns digit t: exclusive prefix over SIMD groups in order, on top of the running offset.
		uint acc = run[t];
		for (uint s = 0; s < kGroups; ++s)
		{
			const uint c = sg_count[s][t];
			sg_count[s][t] = acc;
			acc += c;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (live)
			keys_out[sg_count[sg][digit] + rank] = key;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		run[t] = acc;
	}
}

// ---- identifyTileRangesAndRankTies (binning.cu) ---------------------------------------------------

struct TileRangeParams
{
	uint cap;
	uint num_tiles;
	int packed_begin_bit;
	uint low_mask;
	uint tie_max;
};

inline uint keyPayload(uint2 key, uint low_mask) { return (key.x & low_mask) | (key.y & ~low_mask); }

inline bool keySortedEqual(uint2 a, uint b_lo, uint b_tile, uint low_mask, uint tie_max)
{
	return (a.y & low_mask) == b_tile && (a.x ^ b_lo) <= tie_max;
}

inline uint binningTieDepth(uint lo, int packed_begin_bit) { return (lo >> uint(packed_begin_bit)) & ((1u << kTieDepthBits) - 1u); }

inline uint bitToMask(uint x, uint k) { return uint(int(x << (31u - k)) >> 31); }

// For every lane j: lt bit j = x_j < q, le bit j = x_j <= q (8-bit values, compared from the low bit up).
inline void warpTieDepthMasks(uint x, uint q, thread uint& lt, thread uint& le)
{
	lt = 0u;
	le = 0xFFFFFFFFu;
	for (uint k = 0; k < uint(kTieDepthBits); ++k)
	{
		const uint ones = ballot((x & (1u << k)) != 0u);
		const uint qbit = bitToMask(q, k);
		lt = (lt & ~ones) | (qbit & (lt | ~ones));
		le = (le & ~ones) | (qbit & (le | ~ones));
	}
}

inline uint warpTieIdRank(uint same, uint before, uint v, uint value)
{
	uint rank = 0;
	while (simd_any(same != 0u))
	{
		const uint src = same != 0u ? ctz(same) : 0u;
		const uint w = simd_shuffle(v, ushort(src));
		if (same != 0u)
		{
			rank += (w < value || (w == value && ((before >> src) & 1u) != 0u)) ? 1u : 0u;
			same &= same - 1u;
		}
	}
	return rank;
}

inline uint matchAny8(uint x)
{
	uint equal = 0xFFFFFFFFu;
	for (uint k = 0; k < 8; ++k)
	{
		const uint ones = ballot(((x >> k) & 1u) != 0u);
		equal &= ((x >> k) & 1u) != 0u ? ones : ~ones;
	}
	return equal;
}

kernel void igs_tile_ranges(const device uint* count_buf [[buffer(0)]], constant TileRangeParams& a [[buffer(1)]],
	const device uint2* keys [[buffer(2)]], device uint* point_list [[buffer(3)]], device uint* ranges [[buffer(4)]],
	uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
	uint grid_size [[threads_per_grid]])
{
	const uint count = min(*count_buf, a.cap);
	const uint low_mask = a.low_mask, tie_max = a.tie_max;
	const uint2 none = uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
	for (uint base = gid - lane; base < count; base += grid_size)
	{
		const uint idx = base + lane;
		const bool in = idx < count;
		const uint2 key = in ? keys[idx] : none;
		const uint2 prev = in ? keys[idx - (idx != 0u ? 1u : 0u)] : none;
		const uint2 next = in ? keys[min(idx + 1u, count - 1u)] : none;
		const uint splat = keyPayload(key, low_mask);
		const uint tile = key.y & low_mask;
		const bool valid = tile < a.num_tiles;

		uint tie_prev = 0u, tie_next = 0u;
		if (valid)
		{
			const bool starts = idx == 0u || (prev.y & low_mask) != tile;
			// Scalar stores: the start and end of a tile are written by different threads.
			if (starts)
				ranges[2 * tile] = idx;
			else
				tie_prev = (prev.x ^ key.x) <= tie_max ? 1u : 0u;
			const bool ends = idx + 1u == count || (next.y & low_mask) != tile;
			if (ends)
				ranges[2 * tile + 1] = idx + 1u;
			else
				tie_next = (next.x ^ key.x) <= tie_max ? 1u : 0u;
		}

		uint point_list_slot = idx;
		const uint tied = tie_prev | tie_next;
		if (simd_any(tied != 0u))
		{
			const uint tie_depth = binningTieDepth(key.x, a.packed_begin_bit);
			const uint equal = matchAny8(tie_depth);
			const uint starts_run = ballot(tie_prev == 0u);
			const uint heads = starts_run | 1u;
			const uint upto = 0xFFFFFFFFu >> (31u - lane);
			const uint head = 31u - clz(heads & upto);
			const uint later = heads & ~upto;
			const uint run = tied != 0u ? ((later & (0u - later)) - 1u) & (0u - (1u << head)) : 0u;
			const uint self = 1u << lane;
			uint lt, le;
			warpTieDepthMasks(tie_depth, tie_depth, lt, le);
			uint rank = popcount(lt & run) + warpTieIdRank(equal & run & ~self, self - 1u, splat, splat);
			uint start = base + head;
			const bool first_run = tied != 0u && head == 0u;
			const bool last_run = tied != 0u && (run >> 31) != 0u;
			if ((starts_run & 1u) == 0u)
			{
				const uint ref_lo = simd_shuffle(key.x, ushort(0));
				const uint ref_tile = simd_shuffle(tile, ushort(0));
				for (uint c = base; c > 0u;)
				{
					c -= 32u;
					const uint2 k = keys[c + lane];
					const uint m = ballot(keySortedEqual(k, ref_lo, ref_tile, low_mask, tie_max));
					const uint part = first_run ? m : 0u;
					warpTieDepthMasks(binningTieDepth(k.x, a.packed_begin_bit), tie_depth, lt, le);
					rank += popcount(lt & part) + warpTieIdRank(le & ~lt & part, 0xFFFFFFFFu, keyPayload(k, low_mask), splat);
					if (first_run)
						start = c + (32u - popcount(m));
					if (m != 0xFFFFFFFFu)
						break;
				}
			}
			if (simd_shuffle(tie_next, ushort(31)) != 0u)
			{
				const uint ref_lo = simd_shuffle(key.x, ushort(31));
				const uint ref_tile = simd_shuffle(tile, ushort(31));
				for (uint c = base + 32u; c < count; c += 32u)
				{
					const uint j = c + lane;
					const uint2 k = j < count ? keys[j] : none;
					const uint m = ballot(keySortedEqual(k, ref_lo, ref_tile, low_mask, tie_max));
					const uint part = last_run ? m : 0u;
					warpTieDepthMasks(binningTieDepth(k.x, a.packed_begin_bit), tie_depth, lt, le);
					rank += popcount(lt & part) + warpTieIdRank(le & ~lt & part, 0u, keyPayload(k, low_mask), splat);
					if (m != 0xFFFFFFFFu)
						break;
				}
			}
			if (tied != 0u)
				point_list_slot = start + rank;
		}
		if (in)
			point_list[point_list_slot] = splat;
	}
}

// ---- bucket offsets and tile-split plan (countTileBucketsCUDA, imageTileSplitPlan) -------------------

constant constexpr int kMinBucketShift = 4;
constant constexpr int kMidBucketShift = 5;
constant constexpr int kMaxBucketShift = 6;
constant constexpr uint kBucketShiftBits = 4;
constant constexpr uint kBucketShiftMask = (1u << kBucketShiftBits) - 1u;
constant constexpr uint kNoTileSplit = ~kBucketShiftMask;

// Scalars of upstream's ImageTileSplitRule (P4: derived from this GPU by the host).
struct TileSplitRule
{
	uint cap;
	uint num_tiles;
	uint tile_split_min;
	uint pairs_per_tile_split;
	float depth_factor;
	uint light_pairs;
	uint heavy_pairs;
	uint split_cap;
};

struct ImageTileSplitPlan { uint tile_split_len; uint tile_split_depth; int bucket_shift; };

inline ImageTileSplitPlan imageTileSplitPlan(uint pairs, constant TileSplitRule& r)
{
	ImageTileSplitPlan p;
	const uint m = uint(BLOCK_SIZE) * r.pairs_per_tile_split;
	const uint blocks = pairs / m + (pairs % m + uint(BLOCK_SIZE - 1) * r.pairs_per_tile_split) / m;
	const uint len = blocks * uint(BLOCK_SIZE);
	p.tile_split_len = len > r.tile_split_min ? len : r.tile_split_min;
	// (uint32_t)(double depth_factor * double len): exact for the integer factors used.
	p.tile_split_depth = uint(float(r.depth_factor) * float(p.tile_split_len));
	p.bucket_shift = pairs < r.light_pairs ? kMinBucketShift : pairs >= r.heavy_pairs ? kMaxBucketShift : kMidBucketShift;
	return p;
}

inline uint tileSplitCount(uint depth, uint len) { return (depth + len - 1u) / len; }

// Per-tile bucket counts (scanned afterwards into inclusive bucket offsets) and the split parts of heavy tiles.
kernel void igs_count_tile_buckets(const device uint* count_buf [[buffer(0)]], constant TileSplitRule& rule [[buffer(1)]],
	const device uint2* ranges [[buffer(2)]], device uint* bucket_counts [[buffer(3)]],
	device uint* tile_split_first [[buffer(4)]], device uint* tile_split_list [[buffer(5)]],
	device atomic_uint* tile_split_count [[buffer(6)]], device uint2* image_plan [[buffer(7)]],
	uint idx [[thread_position_in_grid]])
{
	const uint count = min(*count_buf, rule.cap);
	const ImageTileSplitPlan plan = imageTileSplitPlan(count, rule);
	if (idx == 0)
		*image_plan = uint2(plan.tile_split_len, uint(plan.bucket_shift));
	if (idx >= rule.num_tiles)
		return;
	const uint2 range = ranges[idx];
	const uint num_splats = range.y - range.x;
	bucket_counts[idx] = (num_splats + (1u << plan.bucket_shift) - 1u) >> plan.bucket_shift;
	uint first_split = kNoTileSplit;
	if (num_splats > plan.tile_split_depth)
	{
		const uint n = tileSplitCount(num_splats, plan.tile_split_len);
		const uint base = atomic_fetch_add_explicit(tile_split_count, n, memory_order_relaxed);
		if (ulong(base) + ulong(n) <= ulong(rule.split_cap))
			first_split = base;
		if (first_split != kNoTileSplit)
			for (uint q = 0; q < n; ++q)
				tile_split_list[first_split + q] = idx;
	}
	tile_split_first[idx] = first_split == kNoTileSplit ? (first_split | uint(plan.bucket_shift)) : first_split;
}

// publishPairCountCUDA (capacity path): the draw's pair count into its readback slot, the overflow flag when it
// exceeds the capacity (training draws), and the emit counters zeroed for the next draw. The host reads the slot
// once the command buffer has completed (upstream: a mapped word and a ready sentinel).
struct PairReadback { uint slot, cap, set_flag, ready_seq; };

kernel void igs_publish_pair_count(device uint* emit_counter [[buffer(0)]], device uint* slots [[buffer(1)]],
	device uint* overflow_flag [[buffer(2)]], constant PairReadback& rb [[buffer(3)]],
	uint tid [[thread_position_in_grid]])
{
	if (tid != 0u)
		return;
	const uint c = emit_counter[0];
	slots[rb.slot] = c;
	if (rb.set_flag != 0u && c > rb.cap)
		overflow_flag[0] = 1u;
	for (uint w = 0u; w < 3u; ++w)
		emit_counter[w] = 0u;
	slots[64u + rb.slot] = rb.ready_seq;
}

// ---- bucketWorkOrderCUDA: the backward's bucket work order -----------------------------------------
// The backward's persistent half SIMD groups claim work items from a counter; items below `order_base` are buckets
// in their natural order, the last `window` items (the queue's tail) are this order: the tail's buckets by predicted
// fill, full ones first, then half-full or more, then short ones (stable within a class). A bucket is full unless it
// is the last of its tile. One 1024-thread threadgroup, eight ids per thread; cub's BlockScan is a SIMD prefix sum
// over the SIMD-group totals (same integer sums).
constant constexpr uint kWorkOrderThreads = 1024u;
constant constexpr uint kWorkOrderIdsPerThread = 8u;
constant constexpr uint kWorkOrderWindow = kWorkOrderThreads * kWorkOrderIdsPerThread;
constant constexpr uint kFillCountBits = 14u;
constant constexpr uint kFillCountMask = (1u << kFillCountBits) - 1u;

struct WorkOrderParams { int T; uint cap; };

kernel void igs_bucket_work_order(const device uint2* ranges [[buffer(0)]],
	const device uint* bucket_offsets [[buffer(1)]], const device uint2* image_plan [[buffer(2)]],
	constant WorkOrderParams& a [[buffer(3)]], device uint* work_order [[buffer(4)]],
	device uint* order_base [[buffer(5)]],
	uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
	uint sg [[simdgroup_index_in_threadgroup]])
{
	enum BucketFill : uint { Full, HalfOrMore, Short, Inactive };
	constexpr int kClasses = Inactive;
	threadgroup uint coarse_s[kWorkOrderThreads];
	threadgroup uint sg_totals[kWorkOrderThreads / 32u];
	const int T = a.T;
	const uint len = 1u << image_plan->y;
	const uint total = min(bucket_offsets[T - 1], a.cap);
	const uint window = min(kWorkOrderWindow, total);
	const uint base = total - window;
	const uint first = t * kWorkOrderIdsPerThread;
	const int stride = (T + int(kWorkOrderThreads) - 1) / int(kWorkOrderThreads);
	coarse_s[t] = bucket_offsets[min(int(t + 1u) * stride, T) - 1];
	threadgroup_barrier(mem_flags::mem_threadgroup);
	uint cls[kWorkOrderIdsPerThread];
	uint packed = 0u;
	int lo = 0;
	if (first < window)
	{
		const uint b = base + first;
		int stretch = 0;
		for (int step = int(kWorkOrderThreads) / 2; step > 0; step >>= 1)
			stretch += coarse_s[stretch + step - 1] <= b ? step : 0;
		lo = stretch * stride;
		int hi = min(lo + stride, T) - 1;
		while (lo < hi)
		{
			const int mid = (lo + hi) >> 1;
			if (bucket_offsets[mid] > b)
				hi = mid;
			else
				lo = mid + 1;
		}
	}
	for (uint k = 0; k < kWorkOrderIdsPerThread; ++k)
	{
		cls[k] = Inactive;
		if (first + k >= window)
			continue;
		const uint b = base + first + k;
		if (bucket_offsets[lo] <= b)
		{
			int hi = lo + 1;
			for (int step = 1; hi < T - 1 && bucket_offsets[hi] <= b; step <<= 1)
			{
				lo = hi;
				hi = min(hi + step, T - 1);
			}
			++lo;
			while (lo < hi)
			{
				const int mid = (lo + hi) >> 1;
				if (bucket_offsets[mid] > b)
					hi = mid;
				else
					lo = mid + 1;
			}
		}
		uint predicted = len;
		if (b + 1u == bucket_offsets[lo])
		{
			const uint2 range = ranges[lo];
			predicted = ((range.y - range.x - 1u) & (len - 1u)) + 1u;
		}
		cls[k] = predicted >= len ? Full : predicted >= len / 2u ? HalfOrMore : Short;
		packed += cls[k] == Full ? 1u : cls[k] == HalfOrMore ? 1u << kFillCountBits : 0u;
	}
	// BlockScan::ExclusiveSum(packed, packed_at, packed_sum)
	const uint inclusive = simd_prefix_inclusive_sum(packed);
	if (lane == 31u)
		sg_totals[sg] = inclusive;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	uint sg_base = 0u, packed_sum = 0u;
	for (uint s = 0; s < kWorkOrderThreads / 32u; ++s)
	{
		sg_base += s < sg ? sg_totals[s] : 0u;
		packed_sum += sg_totals[s];
	}
	const uint packed_at = sg_base + inclusive - packed;
	const uint sum0 = packed_sum & kFillCountMask;
	const uint at0 = packed_at & kFillCountMask;
	const uint at1 = packed_at >> kFillCountBits;
	uint at[kClasses] = {at0, sum0 + at1, sum0 + (packed_sum >> kFillCountBits) + min(first, window) - at0 - at1};
	if (t == 0u)
		*order_base = base;
	for (uint k = 0; k < kWorkOrderIdsPerThread; ++k)
		for (int c = 0; c < kClasses; ++c)
			if (cls[k] == uint(c))
				work_order[at[c]++] = base + first + k;
}

// ---- tile_schedule.cuh: heavy-first tile order ----------------------------------------------------
// Per camera slot (grid y), a histogram of the tiles' pair counts over 32 octaves x 32 mantissas, then a scatter of
// tile ids in descending bin order (the order within a bin follows the per-bin atomics). The bins are cleared before
// the histogram (upstream: the scatter's last block clears them behind a completion counter, P2).
constant constexpr uint kTileScheduleMantissaBits = 5u;
constant constexpr uint kTileScheduleMantissas = 1u << kTileScheduleMantissaBits;
constant constexpr uint kTileScheduleBins = 32u * kTileScheduleMantissas;
constant constexpr uint kTileScheduleThreads = 128u;

struct TileScheduleParams
{
	uint n;                                  // tiles per camera
	uint range_offset[kMaxBatchViews];       // first tile of the slot's camera in the draw
	uint order_out[kMaxBatchViews];          // word offset of the slot's order in tile_orders
};

inline uint tileScheduleBin(uint w)
{
	if (w == 0u)
		return 0u;
	const int e = 31 - int(clz(w));
	const int shift = e > int(kTileScheduleMantissaBits) ? e - int(kTileScheduleMantissaBits) : 0;
	const uint m = (w >> uint(shift)) & (kTileScheduleMantissas - 1u);
	return uint(e) * kTileScheduleMantissas + m;
}

kernel void igs_tile_schedule_histogram(const device uint2* ranges [[buffer(0)]],
	constant TileScheduleParams& a [[buffer(1)]], device atomic_uint* bins [[buffer(2)]],
	uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
	threadgroup atomic_uint s_hist[kTileScheduleBins];
	for (uint i = tid; i < kTileScheduleBins; i += kTileScheduleThreads)
		atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const uint slot = group.y;
	const uint t = group.x * kTileScheduleThreads + tid;
	if (t < a.n)
	{
		const uint2 r = ranges[a.range_offset[slot] + t];
		atomic_fetch_add_explicit(&s_hist[tileScheduleBin(r.y - r.x)], 1u, memory_order_relaxed);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint i = tid; i < kTileScheduleBins; i += kTileScheduleThreads)
	{
		const uint c = atomic_load_explicit(&s_hist[i], memory_order_relaxed);
		if (c != 0u)
			atomic_fetch_add_explicit(&bins[slot * kTileScheduleBins + i], c, memory_order_relaxed);
	}
}

kernel void igs_tile_schedule_scatter(const device uint2* ranges [[buffer(0)]],
	constant TileScheduleParams& a [[buffer(1)]], const device uint* bins [[buffer(2)]],
	device atomic_uint* used [[buffer(3)]], device uint* tile_orders [[buffer(4)]],
	uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
	uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]])
{
	constexpr uint PER = kTileScheduleBins / kTileScheduleThreads;
	constexpr uint kWarps = kTileScheduleThreads / 32u;
	threadgroup uint s_off[kTileScheduleBins];
	threadgroup uint s_warp[kWarps];
	const uint slot = group.y;
	const device uint* slot_bins = bins + slot * kTileScheduleBins;
	// Exclusive scan of the bins from the heaviest down (BlockScan over PER items per thread).
	uint v[PER];
	uint sum = 0u;
	for (uint j = 0; j < PER; ++j)
	{
		v[j] = slot_bins[kTileScheduleBins - 1u - (tid * PER + j)];
		sum += v[j];
	}
	const uint inclusive = simd_prefix_inclusive_sum(sum);
	if (lane == 31u)
		s_warp[warp] = inclusive;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	uint base = inclusive - sum;
	for (uint w = 0; w < warp; ++w)
		base += s_warp[w];
	for (uint j = 0; j < PER; ++j)
	{
		s_off[kTileScheduleBins - 1u - (tid * PER + j)] = base;
		base += v[j];
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const uint t = group.x * kTileScheduleThreads + tid;
	const bool valid = t < a.n;
	const uint b = valid ? tileScheduleBin(ranges[a.range_offset[slot] + t].y - ranges[a.range_offset[slot] + t].x) : 0u;
	// __match_any_sync over the 10 bin bits.
	uint peers = ballot(valid);
	for (uint k = 0; k < 10u; ++k)
	{
		const uint ones = ballot(valid && ((b >> k) & 1u) != 0u);
		peers &= ((b >> k) & 1u) != 0u ? ones : ~ones;
	}
	const uint leader = valid ? ctz(peers) : 0u;
	const uint rank = popcount(peers & ((1u << lane) - 1u));
	uint start = 0u;
	if (valid && lane == leader)
		start = atomic_fetch_add_explicit(&used[slot * kTileScheduleBins + b], popcount(peers), memory_order_relaxed);
	start = simd_shuffle(start, ushort(leader));
	if (valid)
		tile_orders[a.order_out[slot] + s_off[b] + start + rank] = t;
}
