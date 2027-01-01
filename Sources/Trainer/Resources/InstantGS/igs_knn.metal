// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Initial-scale KNN of the InstantGS port: the mean squared distance of every seed point to its three nearest
// neighbours (training/knn.cu of InstantGS, Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won). Points are
// ordered along a 30-bit Hilbert curve, cut into 32-point leaves under a 32-ary box tree, and each SIMD group
// searches its leaf, the two adjacent leaves, a shared walk over the leaves its warp box overlaps (128-leaf budget),
// then per query the leaves the shared walk left untested. A CUDA warp is a Metal SIMD group (32 lanes on Apple
// GPUs). The search is exact: the pruning tests are conservative, so the result is the true three-nearest set.
//
// Also the correctly rounded and directed-rounding float operations upstream's kernels spell out
// (__fdiv_rn, __fsqrt_rn, __fsqrt_ru, __fadd_ru, __fsub_rd) and CUDA's logf, used by igs_init.metal too.

// ---- exact float operations ---------------------------------------------------------------------------

inline float igsNextUp(float x)
{
	if (isnan(x) || x == INFINITY)
		return x;
	if (x == 0.0f)
		return as_type<float>(1u);
	const uint u = as_type<uint>(x);
	return as_type<float>(x > 0.0f ? u + 1u : u - 1u);
}

inline float igsNextDown(float x) { return -igsNextUp(-x); }

// __fdiv_rn: Metal's division, then corrected to the nearest float with the exact FMA residual a - q b (exact
// for a faithful q). The quotient rounds up when a/b > q + ulp/2, i.e. the residual exceeds b ulp/2; ties
// cannot occur for a binary32 quotient.
inline float divideRN(float a, float b)
{
	const float q = a / b;
	if (!isfinite(q) || q == 0.0f || !isfinite(a) || !isfinite(b))
		return q;
	const float aa = fabs(a), bb = fabs(b);
	float r = fabs(q);
	for (int k = 0; k < 3; ++k)
	{
		const float e = fma(-r, bb, aa);
		const float up = igsNextUp(r), down = igsNextDown(r);
		if (e > 0.5f * bb * (up - r))
			r = up;
		else if (e < -(0.5f * bb * (r - down)))
			r = down;
		else
			break;
	}
	return (q < 0.0f) ? -r : r;
}

// __fsqrt_rn: Metal's square root corrected with the exact residual x - r^2. Rounding up when sqrt(x) > r + ulp/2
// is e > r ulp (the residual is a multiple of ulp^2); rounding down when sqrt(x) < r - ulp_below/2 is
// e <= -r ulp_below.
inline float sqrtRN(float x)
{
	float r = sqrt(x);
	if (!(x > 0.0f) || !isfinite(x) || !isfinite(r))
		return r;
	for (int k = 0; k < 3; ++k)
	{
		const float e = fma(-r, r, x);
		const float up = igsNextUp(r), down = igsNextDown(r);
		if (e > r * (up - r))
			r = up;
		else if (e <= -(r * (r - down)))
			r = down;
		else
			break;
	}
	return r;
}

// __fsqrt_ru: the smallest float whose square is at least x.
inline float sqrtRU(float x)
{
	const float r = sqrtRN(x);
	if (!(x > 0.0f) || !isfinite(r))
		return r;
	return fma(-r, r, x) > 0.0f ? igsNextUp(r) : r;
}

// The exact rounding error of s = fl(a + b) (TwoSum).
inline float twoSumError(float a, float b, float s)
{
	const float bv = s - a;
	const float av = s - bv;
	return (a - av) + (b - bv);
}

// __fadd_ru / __fsub_rd.
inline float addRU(float a, float b)
{
	const float s = a + b;
	if (!isfinite(s))
		return s;
	return twoSumError(a, b, s) > 0.0f ? igsNextUp(s) : s;
}

inline float subRD(float a, float b)
{
	const float s = a - b;
	if (!isfinite(s))
		return s;
	return twoSumError(a, -b, s) < 0.0f ? igsNextDown(s) : s;
}

// CUDA's logf (libdevice, without flush-to-zero): reduction to m in [2/3, 4/3], log1p(m - 1) by a degree-9
// polynomial, plus e ln 2. Bit-identical to the CUDA reference (checked on the initial log-scales).
inline float cudaLogf(float a)
{
	float i = 0.0f;
	if (a < 1.175494351e-38f)
	{
		a = a * 8388608.0f;
		i = -23.0f;
	}
	const int bits = as_type<int>(a);
	const int e = (bits - 0x3f2aaaab) & int(0xff800000u);
	const float m = as_type<float>(bits - e);
	i = fma(float(e), 1.1920928955078125e-7f, i);
	const float f = m - 1.0f;
	float r = fma(as_type<float>(0xBE055027u), f, as_type<float>(0x3E1039F6u));
	r = fma(r, f, as_type<float>(0xBDF8CDCCu));
	r = fma(r, f, as_type<float>(0x3E0F2955u));
	r = fma(r, f, as_type<float>(0xBE2AD8B9u));
	r = fma(r, f, as_type<float>(0x3E4CED0Bu));
	r = fma(r, f, as_type<float>(0xBE7FFF22u));
	r = fma(r, f, as_type<float>(0x3EAAAA78u));
	r = fma(r, f, -0.5f);
	r = f * r;
	r = fma(r, f, f);
	r = fma(i, as_type<float>(0x3F317218u), r);
	if (!(a > 0.0f && a < INFINITY))
	{
		r = a + a;
		if (a < 0.0f)
			r = NAN;
		if (a == 0.0f)
			r = -INFINITY;
	}
	return r;
}

// ---- knn.cu -------------------------------------------------------------------------------------------

constant constexpr int kKnnHilbertBits = 10;
constant constexpr int kKnnFanOutBits = 5;
constant constexpr int kKnnFanOut = 1 << kKnnFanOutBits;
constant constexpr int kKnnBoxSize = 32;
constant constexpr int kKnnMaxLevels = 7;
constant constexpr uint kKnnWalkBudget = 128;
constant constexpr float kKnnFloatMax = 3.402823466e38f;

// BoxTree: level sizes and offsets of the box array (leaves are level 0).
struct KnnTree
{
	int top;
	uint count[kKnnMaxLevels];
	uint offset[kKnnMaxLevels];
};

// MinMax: two float4 (min, max); levels >= 2 hold order-preserving bits (filled with atomics).
struct KnnMinMax
{
	float4 minn;
	float4 maxx;
};

inline uint knnAncestor(uint leaf_index, int levels_up) { return leaf_index >> (kKnnFanOutBits * levels_up); }

inline uint knnFfs(uint x) { return x == 0u ? 0u : ctz(x) + 1u; }

inline uint knnSpreadHilbertAxis(uint value)
{
	value = (value * 0x00010001u) & 0x030000ffu;
	value = (value * 0x00000101u) & 0x0300f00fu;
	value = (value * 0x00000011u) & 0x030c30c3u;
	return (value * 0x00000005u) & 0x09249249u;
}

inline uint knnCoord2Hilbert(float3 coord, float3 minn, float3 maxx)
{
	const float cells = float((1 << kKnnHilbertBits) - 1);
	uint X[3] = {
		uint(fmin(fmax(divideRN(coord.x - minn.x, maxx.x - minn.x) * cells, 0.0f), cells)),
		uint(fmin(fmax(divideRN(coord.y - minn.y, maxx.y - minn.y) * cells, 0.0f), cells)),
		uint(fmin(fmax(divideRN(coord.z - minn.z, maxx.z - minn.z) * cells, 0.0f), cells)) };
	for (uint Q = 1u << (kKnnHilbertBits - 1); Q > 1u; Q >>= 1)
	{
		for (int i = 0; i < 3; i++)
		{
			if (X[i] & Q)
				X[0] ^= Q - 1u;
			else
			{
				const uint t = (X[0] ^ X[i]) & (Q - 1u);
				X[0] ^= t;
				X[i] ^= t;
			}
		}
	}
	X[1] ^= X[0];
	X[2] ^= X[1];
	// Each correction bit is the XOR of the higher bits of the last axis.
	uint t = X[2] >> 1;
	t ^= t >> 1;
	t ^= t >> 2;
	t ^= t >> 4;
	t ^= t >> 8;
	return (knnSpreadHilbertAxis(X[0] ^ t) << 2) | (knnSpreadHilbertAxis(X[1] ^ t) << 1) | knnSpreadHilbertAxis(X[2] ^ t);
}

inline uint knnOrderedBits(float f)
{
	const uint u = as_type<uint>(f);
	return (u & 0x80000000u) ? ~u : u | 0x80000000u;
}

inline float knnOrderedFloat(uint u)
{
	return as_type<float>((u & 0x80000000u) ? u ^ 0x80000000u : ~u);
}

inline void knnWarpMinMax(thread float3& lo, thread float3& hi)
{
	for (ushort off = 16; off >= 1; off /= 2)
	{
		lo.x = fmin(lo.x, simd_shuffle_xor(lo.x, off));
		lo.y = fmin(lo.y, simd_shuffle_xor(lo.y, off));
		lo.z = fmin(lo.z, simd_shuffle_xor(lo.z, off));
		hi.x = fmax(hi.x, simd_shuffle_xor(hi.x, off));
		hi.y = fmax(hi.y, simd_shuffle_xor(hi.y, off));
		hi.z = fmax(hi.z, simd_shuffle_xor(hi.z, off));
	}
}

inline float3 knnPoint(const device float* points, uint i)
{
	return float3(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
}

// pointBounds: per-threadgroup bounds over a strided range of points (1024 threads = 32 SIMD groups).
kernel void igs_knn_point_bounds(const device float* points [[buffer(0)]], constant uint& P [[buffer(1)]],
	device float* partials [[buffer(2)]],
	uint t [[thread_position_in_grid]], uint threads [[threads_per_grid]], uint block [[threadgroup_position_in_grid]],
	uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]])
{
	float3 lo = float3(kKnnFloatMax), hi = float3(-kKnnFloatMax);
	for (uint i = t; i < P; i += threads)
	{
		const float3 p = knnPoint(points, i);
		lo = float3(fmin(lo.x, p.x), fmin(lo.y, p.y), fmin(lo.z, p.z));
		hi = float3(fmax(hi.x, p.x), fmax(hi.y, p.y), fmax(hi.z, p.z));
	}
	knnWarpMinMax(lo, hi);
	threadgroup float3 warp_min[32], warp_max[32];
	if (lane == 0)
	{
		warp_min[warp] = lo;
		warp_max[warp] = hi;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (warp != 0)
		return;
	lo = warp_min[lane];
	hi = warp_max[lane];
	knnWarpMinMax(lo, hi);
	if (lane == 0)
	{
		for (int k = 0; k < 3; ++k)
		{
			partials[6 * block + k] = lo[k];
			partials[6 * block + 3 + k] = hi[k];
		}
	}
}

struct KnnHilbertParams { uint P; uint num_partials; uint upper_begin; uint num_upper; };

// coord2Hilbert: the scene bounds from the partials, the upper boxes' atomic identities, and per point the
// sort key (Hilbert code << 32 | index, the pair cub sorts).
kernel void igs_knn_hilbert(const device float* points [[buffer(0)]], const device float* partials [[buffer(1)]],
	constant KnnHilbertParams& a [[buffer(2)]], device ulong* keys [[buffer(3)]], device uint4* boxes [[buffer(4)]],
	uint idx [[thread_position_in_grid]], uint t [[thread_index_in_threadgroup]])
{
	threadgroup float3 bounds[2];
	if (t < 32)
	{
		float3 lo = float3(kKnnFloatMax), hi = float3(-kKnnFloatMax);
		for (uint b = t; b < a.num_partials; b += 32)
		{
			const float3 l = float3(partials[6 * b], partials[6 * b + 1], partials[6 * b + 2]);
			const float3 h = float3(partials[6 * b + 3], partials[6 * b + 4], partials[6 * b + 5]);
			lo = float3(fmin(lo.x, l.x), fmin(lo.y, l.y), fmin(lo.z, l.z));
			hi = float3(fmax(hi.x, h.x), fmax(hi.y, h.y), fmax(hi.z, h.z));
		}
		knnWarpMinMax(lo, hi);
		if (t == 0)
		{
			bounds[0] = lo;
			bounds[1] = hi;
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (idx < a.num_upper)
	{
		const uint lo = knnOrderedBits(kKnnFloatMax), hi = knnOrderedBits(-kKnnFloatMax);
		boxes[2 * (a.upper_begin + idx)] = uint4(lo);
		boxes[2 * (a.upper_begin + idx) + 1] = uint4(hi);
	}
	if (idx >= a.P)
		return;
	keys[idx] = (ulong(knnCoord2Hilbert(knnPoint(points, idx), bounds[0], bounds[1])) << 32) | ulong(idx);
}

struct KnnBoxParams { uint P; KnnTree tree; };

// boxMinMax: sorted points (padded leaves hold NaN), leaf boxes, level-1 boxes per threadgroup of 32 leaves and
// the upper levels by atomic min / max of ordered bits. Needs 1024-thread threadgroups.
kernel void igs_knn_box_min_max(const device float* points [[buffer(0)]], const device ulong* sorted_keys [[buffer(1)]],
	constant KnnBoxParams& a [[buffer(2)]], device float4* sorted [[buffer(3)]], device KnnMinMax* boxes [[buffer(4)]],
	uint idx [[thread_position_in_grid]], uint block [[threadgroup_position_in_grid]],
	uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]])
{
	const uint leaf = idx / kKnnBoxSize;
	float3 lo = float3(kKnnFloatMax), hi = float3(-kKnnFloatMax);
	if (idx < a.P)
	{
		const uint i = uint(sorted_keys[idx]);   // the low 32 bits: the point index
		const float3 p = knnPoint(points, i);
		sorted[idx] = float4(p, as_type<float>(i));
		lo = float3(fmin(lo.x, p.x), fmin(lo.y, p.y), fmin(lo.z, p.z));
		hi = float3(fmax(hi.x, p.x), fmax(hi.y, p.y), fmax(hi.z, p.z));
	}
	else if (leaf < a.tree.count[0])
		sorted[idx] = float4(NAN, NAN, NAN, 0.0f);
	knnWarpMinMax(lo, hi);

	threadgroup float3 leaf_min[kKnnFanOut], leaf_max[kKnnFanOut];
	if (lane == 0)
	{
		if (leaf < a.tree.count[0])
			boxes[a.tree.offset[0] + leaf] = KnnMinMax{float4(lo, 0.0f), float4(hi, 0.0f)};
		leaf_min[warp] = lo;
		leaf_max[warp] = hi;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (warp != 0 || a.tree.top < 1)
		return;
	lo = leaf_min[lane];
	hi = leaf_max[lane];
	knnWarpMinMax(lo, hi);
	if (lane != 0)
		return;
	boxes[a.tree.offset[1] + block] = KnnMinMax{float4(lo, 0.0f), float4(hi, 0.0f)};
	for (int k = 2; k <= a.tree.top; k++)
	{
		device atomic_uint* box = reinterpret_cast<device atomic_uint*>(boxes + a.tree.offset[k] + knnAncestor(block, k - 1));
		atomic_fetch_min_explicit(&box[0], knnOrderedBits(lo.x), memory_order_relaxed);
		atomic_fetch_min_explicit(&box[1], knnOrderedBits(lo.y), memory_order_relaxed);
		atomic_fetch_min_explicit(&box[2], knnOrderedBits(lo.z), memory_order_relaxed);
		atomic_fetch_max_explicit(&box[4], knnOrderedBits(hi.x), memory_order_relaxed);
		atomic_fetch_max_explicit(&box[5], knnOrderedBits(hi.y), memory_order_relaxed);
		atomic_fetch_max_explicit(&box[6], knnOrderedBits(hi.z), memory_order_relaxed);
	}
}

inline float knnSquaredDistance(float dx, float dy, float dz)
{
	return fma(dz, dz, fma(dx, dx, dy * dy));
}

inline float knnDistPointPoint(float4 point, float4 ref)
{
	const float dx = point.x - ref.x, dy = point.y - ref.y, dz = point.z - ref.z;
	return knnSquaredDistance(dx, dy, dz);
}

inline float knnDistBoxPoint(KnnMinMax box, float4 p)
{
	const float dx = fmax(fmax(box.minn.x - p.x, p.x - box.maxx.x), 0.0f);
	const float dy = fmax(fmax(box.minn.y - p.y, p.y - box.maxx.y), 0.0f);
	const float dz = fmax(fmax(box.minn.z - p.z, p.z - box.maxx.z), 0.0f);
	return knnSquaredDistance(dx, dy, dz);
}

inline void knnInsertDistance(float d, thread float* best)
{
	if (isnan(d))
		return;
	const float carry0 = fmax(d, best[0]);
	best[0] = fmin(d, best[0]);
	const float carry1 = fmax(carry0, best[1]);
	best[1] = fmin(carry0, best[1]);
	best[2] = fmin(carry1, best[2]);
}

inline KnnMinMax knnTreeBox(const device KnnMinMax* boxes, thread const KnnTree& tree, int level, uint node)
{
	KnnMinMax box = boxes[tree.offset[level] + node];
	if (level >= 2)
	{
		box.minn = float4(knnOrderedFloat(as_type<uint>(box.minn.x)), knnOrderedFloat(as_type<uint>(box.minn.y)),
			knnOrderedFloat(as_type<uint>(box.minn.z)), 0.0f);
		box.maxx = float4(knnOrderedFloat(as_type<uint>(box.maxx.x)), knnOrderedFloat(as_type<uint>(box.maxx.y)),
			knnOrderedFloat(as_type<uint>(box.maxx.z)), 0.0f);
	}
	return box;
}

inline bool knnOverlaps(KnnMinMax box, float3 qlo, float3 qhi)
{
	return !(box.maxx.x < qlo.x || box.minn.x > qhi.x || box.maxx.y < qlo.y || box.minn.y > qhi.y
		|| box.maxx.z < qlo.z || box.minn.z > qhi.z);
}

// offerLeaf: lane q's query against the 32 candidates of a leaf, the smallest qualifying distances first.
inline void knnOfferLeaf(float4 cand, uint q, float4 ref, uint lane, thread float* best)
{
	const float dist = knnDistPointPoint(cand, ref);
	uint m = ballot(dist < simd_shuffle(best[2], ushort(q)));
	while (m)
	{
		const bool mine = (m >> lane) & 1u;
		const uint dmin = simd_min(mine ? as_type<uint>(dist) : 0xffffffffu);
		if (lane == q)
			knnInsertDistance(as_type<float>(dmin), best);
		m &= ~(1u << (knnFfs(ballot(mine && as_type<uint>(dist) == dmin)) - 1u));
		m &= ballot(dist < simd_shuffle(best[2], ushort(q)));
	}
}

inline float4 knnLaneQuery(float4 self, uint q)
{
	return float4(simd_shuffle(self.x, ushort(q)), simd_shuffle(self.y, ushort(q)), simd_shuffle(self.z, ushort(q)), 0.0f);
}

inline void knnSearchLeaf(uint f, const device float4* sorted, const device KnnMinMax* boxes, thread const KnnTree& tree,
	float4 self, bool seeking, uint lane, thread float* best)
{
	const KnnMinMax box = boxes[tree.offset[0] + f];
	uint hit = ballot(seeking && knnDistBoxPoint(box, self) < best[2]);
	if (!hit)
		return;
	const float4 cand = sorted[f * kKnnBoxSize + lane];
	while (hit)
	{
		const uint q = knnFfs(hit) - 1u;
		hit &= hit - 1u;
		knnOfferLeaf(cand, q, knnLaneQuery(self, q), lane, best);
	}
}

// walkLeaves: depth-first over the children each ballot selects, in index order, skipping the own leaf and its
// two neighbours (already searched); `visit` returning false ends the walk.
template <typename Walk>
inline void knnWalkLeaves(thread const KnnTree& tree, uint leaf, thread uint* parent_masks, thread Walk& walk)
{
	int level = tree.top;
	uint first = 0;
	uint pending = walk.ballotChildren(level, first);
	while (true)
	{
		if (!pending)
		{
			if (++level > tree.top)
				return;
			const uint parent = knnAncestor(first, 1);
			first = parent - parent % uint(kKnnFanOut);
			pending = parent_masks[level];
			continue;
		}
		const uint node = first + knnFfs(pending) - 1u;
		pending &= pending - 1u;
		if (level > 0)
		{
			parent_masks[level] = pending;
			--level;
			first = node * uint(kKnnFanOut);
			pending = walk.ballotChildren(level, first);
			continue;
		}
		if ((node + 1u < leaf || node > leaf + 1u) && !walk.visit(node))
			return;
	}
}

// The shared walk of boxMeanDist: leaves overlapping the warp's query box, at most kKnnWalkBudget of them.
struct KnnSharedWalk
{
	thread const KnnTree* tree;
	const device KnnMinMax* boxes;
	const device float4* sorted;
	float3 warp_lo, warp_hi;
	float4 self;
	bool live;
	uint lane;
	thread float* best;
	uint shared_leaves_tested;
	uint first_untested_leaf;

	uint ballotChildren(int level, uint first)
	{
		const uint child = first + lane;
		return ballot(child < tree->count[level] && knnOverlaps(knnTreeBox(boxes, *tree, level, child), warp_lo, warp_hi));
	}

	bool visit(uint node)
	{
		if (shared_leaves_tested == kKnnWalkBudget)
		{
			first_untested_leaf = node;
			return false;
		}
		++shared_leaves_tested;
		knnSearchLeaf(node, sorted, boxes, *tree, self, live, lane, best);
		return true;
	}
};

// searchQuery's walk: for lane q alone, the leaves from first_untested_leaf on within its current radius.
struct KnnQueryWalk
{
	thread const KnnTree* tree;
	const device KnnMinMax* boxes;
	const device float4* sorted;
	float4 ref;
	uint q;
	uint lane;
	uint first_untested_leaf;
	thread float* best;

	uint ballotChildren(int level, uint first)
	{
		const uint child = first + lane;
		const float radius_sq = simd_shuffle(best[2], ushort(q));
		return ballot(child < tree->count[level] && child >= knnAncestor(first_untested_leaf, level)
			&& knnDistBoxPoint(knnTreeBox(boxes, *tree, level, child), ref) < radius_sq);
	}

	bool visit(uint node)
	{
		knnOfferLeaf(sorted[node * kKnnBoxSize + lane], q, ref, lane, best);
		return true;
	}
};

// boxMeanDist: one SIMD group per leaf; any threadgroup size that is a multiple of 32 gives the same result.
kernel void igs_knn_box_mean_dist(const device float4* sorted [[buffer(0)]], const device KnnMinMax* boxes [[buffer(1)]],
	constant KnnBoxParams& a [[buffer(2)]], device float* mean_dists [[buffer(3)]],
	uint idx [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
	const KnnTree tree = a.tree;
	const uint leaf = idx / kKnnBoxSize;
	if (leaf >= tree.count[0])
		return;

	const float4 self = sorted[idx];
	const bool live = idx < a.P;
	float best[3] = {kKnnFloatMax, kKnnFloatMax, kKnnFloatMax};

	for (uint c = 0; c < uint(kKnnBoxSize); c++)
	{
		const float4 cand = knnLaneQuery(self, c);
		knnInsertDistance(c == lane ? kKnnFloatMax : knnDistPointPoint(cand, self), best);
	}
	if (leaf > 0)
		knnSearchLeaf(leaf - 1, sorted, boxes, tree, self, live, lane, best);
	if (leaf + 1 < tree.count[0])
		knnSearchLeaf(leaf + 1, sorted, boxes, tree, self, live, lane, best);

	const float r = sqrtRU(best[2]);
	float3 warp_lo = float3(INFINITY), warp_hi = float3(-INFINITY);
	if (live)
	{
		warp_lo = float3(subRD(self.x, r), subRD(self.y, r), subRD(self.z, r));
		warp_hi = float3(addRU(self.x, r), addRU(self.y, r), addRU(self.z, r));
	}
	knnWarpMinMax(warp_lo, warp_hi);

	uint parent_masks[kKnnMaxLevels];
	KnnSharedWalk shared_walk{&tree, boxes, sorted, warp_lo, warp_hi, self, live, lane, best, 0u, tree.count[0]};
	knnWalkLeaves(tree, leaf, parent_masks, shared_walk);
	const uint first_untested_leaf = shared_walk.first_untested_leaf;
	if (first_untested_leaf < tree.count[0])
		for (uint seekers = ballot(live); seekers; seekers &= seekers - 1u)
		{
			const uint q = knnFfs(seekers) - 1u;
			KnnQueryWalk query_walk{&tree, boxes, sorted, knnLaneQuery(self, q), q, lane, first_untested_leaf, best};
			knnWalkLeaves(tree, leaf, parent_masks, query_walk);
		}

	if (live)
		mean_dists[as_type<uint>(self.w)] = divideRN((best[0] + best[1]) + best[2], 3.0f);
}
