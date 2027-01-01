// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Density control of the InstantGS port: training/densification/densification_kernels.cu,
// densification_select.cu and prune_select.cuh of InstantGS (Apache-2.0, Copyright 2026 Jongyoon Kim and
// Jungdam Won). Structure densification (clone small / split large Gaussians on the split grid of the frequency
// statistics, children only in probe cells that are still high-frequency and high-error), the optimizer-guided
// prune (the k smallest v / (1 - o)² by a three-digit radix select), long-axis splits of Gaussians with
// conflicting gradients, survivor masks and the Morton order the storage is gathered in afterwards. Every count
// stays on the GPU (event_counts_and_flags); the host reads them once per event, as upstream.

constant constexpr uint kLongAxisSplitThreads = 128;
constant constexpr uint kSplitParentThreads = 128;
constant constexpr uint kSplitParentLanes = 8;
constant constexpr uint kBoundsThreads = 256;
constant constexpr int kBoundsMaxBlocks = 1024;
constant constexpr int kDensityProbeAxisCells = 3;
constant constexpr int kDensityProbePlaneCells = 9;
constant constexpr int kDensityProbeCells = 27;
constant constexpr int kDensitySplitKMax = 0xffff;
constant constexpr long kMortonAxisMax = (1l << kMortonAxisBits) - 1;
constant constexpr float kMortonMinAxisSpan = 1e-12f;
constant constexpr int kEvClone = 0, kEvSplit = 1, kEvTotal = 2, kEvFlag = 3, kEvFits = 4, kEvSurvivors = 5;

struct DensityStatsWords { float accum, accum_abs; uint denom; bool ever_visible; uint moment_start_step; };

inline DensityStatsWords densityStats(const device uint* stats, uint idx)
{
	const uint w2 = stats[3 * idx + 2];
	return {as_type<float>(stats[3 * idx]), as_type<float>(stats[3 * idx + 1]), w2 & 0xffffu, ((w2 >> 16) & 1u) != 0u,
		w2 >> kMomentStartStepShift};
}

inline void meanGradients(DensityStatsWords stats, thread float& grads, thread float& grads_abs)
{
	const float inv_den = rcpApprox(float(stats.denom));
	grads = stats.denom != 0u ? stats.accum * inv_den : 0.0f;
	grads_abs = stats.denom != 0u ? stats.accum_abs * inv_den : 0.0f;
}

inline float childOpacityLogit(float parent_logit, float scale)
{
	if (scale == 1.0f)
		return parent_logit;
	return logitApprox(sigmoidApprox(parent_logit) * scale);
}

// FreqStats: ushort accum_view_count, eta_high_count, eta_low_count, split_k[3].
inline uint freqField(const device uint* freq, uint idx, int field)
{
	const uint word = freq[3 * idx + uint(field >> 1)];
	return (field & 1) ? word >> 16 : word & 0xffffu;
}

// ---- parent selection -------------------------------------------------------------------------------

struct SelectLongAxisParentsArgs
{
	uint n_points;
	float grad_threshold;
	float densify_child_opacity_scale;
	float prune_min_opacity;
	float score_base;
	float score_weight;
	float score_ratio_epsilon;
	uint opacity_gate;
};

kernel void igs_select_long_axis_parents(const device uint* densification_stats [[buffer(0)]],
	const device float* opacity [[buffer(1)]], constant SelectLongAxisParentsArgs& a [[buffer(2)]],
	device uchar* densify_parent_mask [[buffer(3)]], uint idx [[thread_position_in_grid]])
{
	if (idx >= a.n_points)
		return;
	float grads, grads_abs;
	meanGradients(densityStats(densification_stats, idx), grads, grads_abs);
	const float r = fmin(1.0f, fmax(0.0f, divApprox(grads + a.score_ratio_epsilon, grads_abs + a.score_ratio_epsilon)));
	const float x = 1.0f - r;
	const float x2 = x * x, x4 = x2 * x2, x8 = x4 * x4;
	const float w = fma(a.score_weight, (x8 * x4) * (x2 * x), a.score_base);
	const float score = fabs(grads_abs) * w;
	bool selected_pts_mask = score >= a.grad_threshold;
	if (a.opacity_gate != 0u)
		selected_pts_mask = selected_pts_mask
			&& sigmoidApprox(childOpacityLogit(opacity[idx], a.densify_child_opacity_scale)) >= a.prune_min_opacity;
	densify_parent_mask[idx] = selected_pts_mask ? 1 : 0;
}

struct StructureDensifySelectArgs
{
	uint n_points;
	float split_ratio_grad_threshold;
	float split_ratio_threshold;
	float prune_ratio_threshold;
	float structure_grad_threshold;
	float structure_grad_abs_threshold;
	float dense_extent_threshold;
	float importance_score_threshold;
	uint optimizer_prune;
};

kernel void igs_structure_densify_select(const device uint* densification_stats [[buffer(0)]],
	const device uint* freq_stats [[buffer(1)]], const device float* scaling_raw [[buffer(2)]],
	constant StructureDensifySelectArgs& a [[buffer(3)]], device uchar* final_clone_mask [[buffer(4)]],
	device uchar* split_candidates [[buffer(5)]], device uchar* prune_mask [[buffer(6)]],
	device uchar* protected_parent_mask [[buffer(7)]], uint idx [[thread_position_in_grid]])
{
	if (idx >= a.n_points)
		return;
	const DensityStatsWords stats = densityStats(densification_stats, idx);
	float grads, grads_abs;
	meanGradients(stats, grads, grads_abs);
	const bool clone_grad_high = fabs(grads) >= a.structure_grad_threshold;
	const bool abs_high = fabs(grads_abs) >= a.structure_grad_abs_threshold;
	const bool ratio_grad_high = fabs(grads) >= a.split_ratio_grad_threshold;
	const float accum_view_count = float(freqField(freq_stats, idx, 0));
	const bool valid = accum_view_count > 0.0f;
	const float inv_count = rcpApprox(accum_view_count);
	const float high_ratio = valid ? float(freqField(freq_stats, idx, 1)) * inv_count : 0.0f;
	const float low_ratio = valid ? float(freqField(freq_stats, idx, 2)) * inv_count : 0.0f;
	const bool high_ratio_and_grad = (high_ratio > a.split_ratio_threshold) && ratio_grad_high;
	const device float* raw = scaling_raw + idx * 3;
	const float max_scale = expApprox(fmax(raw[0], fmax(raw[1], raw[2])));
	const bool small = max_scale <= a.dense_extent_threshold;
	const bool large = max_scale > a.dense_extent_threshold;
	const bool important = accum_view_count > a.importance_score_threshold;
	const bool clone = important && small && (high_ratio_and_grad || clone_grad_high);
	const bool split = important && large && (high_ratio_and_grad || abs_high);
	final_clone_mask[idx] = clone ? 1 : 0;
	split_candidates[idx] = split ? 1 : 0;
	prune_mask[idx] = (((low_ratio > a.prune_ratio_threshold) && valid) || !stats.ever_visible) ? 1 : 0;
	if (a.optimizer_prune != 0u)
		protected_parent_mask[idx] = (high_ratio_and_grad || clone || split) ? 1 : 0;
}

// ---- optimizer prune: k-smallest select (prune_select.cuh) ------------------------------------------

constant constexpr uint kPruneThreads = 256;
constant constexpr long kPruneGaussiansPerBlock = 8192;
constant constexpr int kPruneLeadingDigitBits = 11;
constant constexpr int kPruneDigits = 3;
constant constexpr int kPruneKeyBits = 32;
constant constexpr int kPruneLastDigit = kPruneDigits - 1;
inline int pruneBits(int digit) { return digit == kPruneLastDigit ? kPruneKeyBits - kPruneLastDigit * kPruneLeadingDigitBits : kPruneLeadingDigitBits; }
inline int pruneShift(int digit) { return digit == kPruneLastDigit ? 0 : kPruneKeyBits - (digit + 1) * kPruneLeadingDigitBits; }
inline int pruneHistogram(int digit) { return digit * (1 << kPruneLeadingDigitBits); }
constant constexpr int kPruneBins0 = 1 << kPruneLeadingDigitBits;   // 2048
constant constexpr int kPruneBinsLast = 1 << (kPruneKeyBits - kPruneLastDigit * kPruneLeadingDigitBits);   // 1024
constant constexpr int kPruneCut = kPruneLastDigit * kPruneBins0 + kPruneBinsLast;
constant constexpr int kPruneTies = kPruneCut + 3;
constant constexpr uint kPruneSignBit = 1u << (kPruneKeyBits - 1);
constant constexpr uint kPruneInfBin = ((0xffu << kFloatExponentShift) | kPruneSignBit) >> (kPruneKeyBits - kPruneLeadingDigitBits);

inline uint orderedBits(float key)
{
	const uint u = as_type<uint>(key);
	return (u & kPruneSignBit) ? ~u : (u | kPruneSignBit);
}

struct PruneSelectArgs
{
	int P;
	int max_remove;
	int moments_zeroed_step;
	int moment_step;
	float log2_beta2;
	float exclude_opacity_below;
	float denominator_floor;
	uint pad;
};

// OptimizerPruneKey: v / max((1 - o)², floor), v the bias-corrected opacity second moment; ineligible → +inf.
inline float optimizerPruneKey(int idx, const device float* opacity_raw, const device ushort* opacity_moments,
	const device char* opacity_exponents, const device uchar* prune_mask, const device uchar* protected_parent_mask,
	const device uint* densification_stats, constant PruneSelectArgs& a)
{
	float moment1, root;
	mainDequantize(opacity_moments[idx], loadGroupExponents(opacity_exponents, exponentBlockFirstGaussian(uint(idx))), 0,
		moment1, root);
	const int start_step = max(int(densityStats(densification_stats, uint(idx)).moment_start_step), a.moments_zeroed_step);
	const float moment = divApprox(root * root, 1.0f - exp2Approx(float(max(a.moment_step - start_step, 1)) * a.log2_beta2));
	const float opacity = sigmoidApprox(opacity_raw[idx]);
	const float one_minus = 1.0f - opacity;
	const float denominator = fmax(one_minus * one_minus, a.denominator_floor);
	const float score = divApprox(moment, denominator);
	const bool eligible = prune_mask[idx] == 0 && protected_parent_mask[idx] == 0
		&& opacity >= a.exclude_opacity_below && moment > 0.0f;
	return eligible ? score : INFINITY;
}

// Block-wide exclusive sum of 256 ints (cub::BlockScan).
inline int pruneExclusiveSum(int v, uint tid, threadgroup int* sg_sums, thread int& total)
{
	const uint lane = tid & 31u, sg = tid >> 5;
	const int inclusive = simd_prefix_inclusive_sum(v);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (lane == 31u)
		sg_sums[sg] = inclusive;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	int base = 0, sum = 0;
	for (uint s = 0; s < kPruneThreads / 32; ++s)
	{
		const int x = sg_sums[s];
		if (s < sg) base += x;
		sum += x;
	}
	total = sum;
	return base + inclusive - v;
}

inline void pruneFindBin(const device atomic_uint* hist, int bins, int need, thread uint& bin, thread int& rank,
	thread uint& count, uint tid, threadgroup int* sg_sums, threadgroup uint* found)
{
	const int per = bins / int(kPruneThreads);
	const int first = int(tid) * per;
	int local = 0;
	for (int b = 0; b < per; ++b)
		local += int(atomic_load_explicit(&hist[first + b], memory_order_relaxed));
	int total;
	int before = pruneExclusiveSum(local, tid, sg_sums, total);
	if (before < need && need <= before + local)
	{
		for (int b = 0; b < per; ++b)
		{
			const int c = int(atomic_load_explicit(&hist[first + b], memory_order_relaxed));
			if (need <= before + c)
			{
				found[0] = uint(first + b);
				found[1] = uint(need - before);
				found[2] = uint(c);
				break;
			}
			before += c;
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	bin = found[0];
	rank = int(found[1]);
	count = found[2];
	threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline bool pruneCutPrefix(const device atomic_uint* ws, int depth, int P, int max_remove, thread uint& prefix,
	thread int& rank, thread uint& count, uint tid, threadgroup int* sg_sums, threadgroup uint* found)
{
	const int m = min(max_remove, P - int(atomic_load_explicit(&ws[kPruneInfBin], memory_order_relaxed)) - 1);
	if (m <= 0)
		return false;
	prefix = 0u;
	rank = m;
	for (int d = 0; d < depth; ++d)
	{
		uint bin;
		pruneFindBin(ws + pruneHistogram(d), d != kPruneLastDigit ? kPruneBins0 : kPruneBinsLast, rank, bin, rank, count,
			tid, sg_sums, found);
		prefix = (prefix << uint(pruneBits(d))) | bin;
	}
	return true;
}

inline void pruneFlushBins(threadgroup atomic_uint* hist, int bins, device atomic_uint* out, uint tid)
{
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (int b = int(tid); b < bins; b += int(kPruneThreads))
	{
		const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
		if (c != 0u)
			atomic_fetch_add_explicit(&out[b], c, memory_order_relaxed);
	}
}

// keysCUDA<OptimizerPruneKey>: the keys and the histogram of their leading 11 bits.
kernel void igs_prune_select_keys(const device float* opacity_raw [[buffer(0)]],
	const device ushort* opacity_moments [[buffer(1)]], const device char* opacity_exponents [[buffer(2)]],
	const device uchar* prune_mask [[buffer(3)]], const device uchar* protected_parent_mask [[buffer(4)]],
	const device uint* densification_stats [[buffer(5)]], constant PruneSelectArgs& a [[buffer(6)]],
	device float* keys [[buffer(7)]], device atomic_uint* ws [[buffer(8)]],
	uint block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
	threadgroup atomic_uint hist[kPruneBins0];
	for (int b = int(tid); b < kPruneBins0; b += int(kPruneThreads))
		atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const long begin = long(block) * kPruneGaussiansPerBlock;
	const long end = min(begin + kPruneGaussiansPerBlock, long(a.P));
	for (long i = begin + tid; i - long(tid) < end; i += kPruneThreads)
	{
		const bool valid = i < end;
		const float k = valid ? optimizerPruneKey(int(i), opacity_raw, opacity_moments, opacity_exponents, prune_mask,
			protected_parent_mask, densification_stats, a) : 0.0f;
		if (valid)
		{
			keys[i] = k;
			atomic_fetch_add_explicit(&hist[orderedBits(k) >> uint(pruneShift(0))], 1u, memory_order_relaxed);
		}
	}
	pruneFlushBins(hist, kPruneBins0, ws + pruneHistogram(0), tid);
}

// digitCUDA<DEPTH>: the histogram of the next digit of the keys inside the cut prefix.
kernel void igs_prune_select_digit(const device float* keys [[buffer(0)]], device atomic_uint* ws [[buffer(1)]],
	constant PruneSelectArgs& a [[buffer(2)]], constant int& depth [[buffer(3)]],
	uint block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
	threadgroup atomic_uint hist[kPruneBins0];
	threadgroup int sg_sums[kPruneThreads / 32];
	threadgroup uint found[3];
	const int bins = depth == kPruneLastDigit ? kPruneBinsLast : kPruneBins0;
	uint prefix, count;
	int rank;
	if (!pruneCutPrefix(ws, depth, a.P, a.max_remove, prefix, rank, count, tid, sg_sums, found))
		return;
	for (int b = int(tid); b < bins; b += int(kPruneThreads))
		atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const long begin = long(block) * kPruneGaussiansPerBlock;
	const long end = min(begin + kPruneGaussiansPerBlock, long(a.P));
	for (long i = begin + tid; i - long(tid) < end; i += kPruneThreads)
	{
		const uint u = i < end ? orderedBits(keys[i]) : 0u;
		const bool valid = i < end && (u >> uint(pruneShift(depth - 1))) == prefix;
		if (valid)
			atomic_fetch_add_explicit(&hist[(u >> uint(pruneShift(depth))) & uint(bins - 1)], 1u, memory_order_relaxed);
	}
	pruneFlushBins(hist, bins, ws + pruneHistogram(depth), tid);
}

// markCUDA: keys below the cut are pruned (and the whole cut bin when it is taken entirely); ties counted per block.
kernel void igs_prune_select_mark(const device float* keys [[buffer(0)]], device atomic_uint* ws [[buffer(1)]],
	constant PruneSelectArgs& a [[buffer(2)]], device uchar* prune_mask [[buffer(3)]],
	uint block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
	threadgroup int sg_sums[kPruneThreads / 32];
	threadgroup uint found[3];
	threadgroup atomic_uint ties;
	uint cut, count;
	int rank;
	const bool any = pruneCutPrefix(ws, kPruneDigits, a.P, a.max_remove, cut, rank, count, tid, sg_sums, found);
	if (block == 0 && tid == 0)
	{
		atomic_store_explicit(&ws[kPruneCut + 1], any ? uint(rank) : 0u, memory_order_relaxed);
		if (any)
		{
			atomic_store_explicit(&ws[kPruneCut], cut, memory_order_relaxed);
			atomic_store_explicit(&ws[kPruneCut + 2], count, memory_order_relaxed);
		}
	}
	if (!any)
		return;
	if (tid == 0)
		atomic_store_explicit(&ties, 0u, memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const bool all = uint(rank) == count;
	const long begin = long(block) * kPruneGaussiansPerBlock;
	const long end = min(begin + kPruneGaussiansPerBlock, long(a.P));
	uint equal = 0u;
	for (long i = begin + tid; i < end; i += kPruneThreads)
	{
		const uint u = orderedBits(keys[i]);
		if (u < cut || (all && u == cut))
			prune_mask[i] = 1;
		equal += u == cut ? 1u : 0u;
	}
	if (equal != 0u)
		atomic_fetch_add_explicit(&ties, equal, memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (tid == 0)
		atomic_store_explicit(&ws[kPruneTies + int(block)], atomic_load_explicit(&ties, memory_order_relaxed),
			memory_order_relaxed);
}

// tiesCUDA: the remaining ties, in index order.
kernel void igs_prune_select_ties(const device float* keys [[buffer(0)]], const device uint* ws [[buffer(1)]],
	constant PruneSelectArgs& a [[buffer(2)]], device uchar* prune_mask [[buffer(3)]],
	uint block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
	threadgroup int sg_sums[kPruneThreads / 32];
	const int take = int(ws[kPruneCut + 1]);
	if (take == 0 || uint(take) == ws[kPruneCut + 2] || ws[kPruneTies + int(block)] == 0u)
		return;
	const uint cut = ws[kPruneCut];
	int earlier = 0;
	for (int b = int(tid); b < int(block); b += int(kPruneThreads))
		earlier += int(ws[kPruneTies + b]);
	int before;
	pruneExclusiveSum(earlier, tid, sg_sums, before);
	int rank = before;
	if (rank >= take)
		return;
	const long begin = long(block) * kPruneGaussiansPerBlock;
	const long end = min(begin + kPruneGaussiansPerBlock, long(a.P));
	for (long base = begin; base < end && rank < take; base += kPruneThreads)
	{
		const long i = base + tid;
		const int equal = (i < end && orderedBits(keys[i]) == cut) ? 1 : 0;
		int total;
		const int offset = pruneExclusiveSum(equal, tid, sg_sums, total);
		if (equal != 0 && rank + offset < take)
			prune_mask[i] = 1;
		rank += total;
	}
}

// ---- flagged selection (cub::DeviceSelect::Flagged / If over a counting iterator) ------------------------

struct SelectFlagsArgs { uint n; uint invert; };

kernel void igs_select_flag_words(const device uchar* flags [[buffer(0)]], constant SelectFlagsArgs& a [[buffer(1)]],
	device uint* out [[buffer(2)]], uint i [[thread_position_in_grid]])
{
	if (i < a.n)
		out[i] = ((flags[i] != 0) != (a.invert != 0u)) ? 1u : 0u;
}

// out[inclusive[i] - 1] = i for selected i (order kept); the 64-bit count is written by the last thread.
kernel void igs_select_flagged_scatter(const device uchar* flags [[buffer(0)]], const device uint* inclusive [[buffer(1)]],
	constant SelectFlagsArgs& a [[buffer(2)]], device long* gaussians [[buffer(3)]], device long* count [[buffer(4)]],
	uint i [[thread_position_in_grid]])
{
	if (a.n == 0u)
	{
		if (i == 0)
			count[0] = 0;
		return;
	}
	if (i >= a.n)
		return;
	if ((flags[i] != 0) != (a.invert != 0u))
		gaussians[inclusive[i] - 1u] = long(i);
	if (i == a.n - 1u)
		count[0] = long(inclusive[i]);
}

// ---- 64-bit exclusive sum (cub::DeviceScan::ExclusiveSum of the child counts) ----------------------------

constant constexpr uint kScan64Threads = 256;
constant constexpr uint kScan64Items = 4;

inline long scan64ThreadgroupExclusive(long v, uint tid, threadgroup long* buffer, thread long& total)
{
	buffer[tid] = v;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint offset = 1; offset < kScan64Threads; offset <<= 1)
	{
		const long add = tid >= offset ? buffer[tid - offset] : 0l;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		buffer[tid] += add;
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	total = buffer[kScan64Threads - 1];
	const long inclusive = buffer[tid];
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return inclusive - v;
}

kernel void igs_scan64_blocks(const device long* in [[buffer(0)]], constant uint& n [[buffer(1)]],
	device long* out [[buffer(2)]], device long* block_totals [[buffer(3)]],
	uint block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
	threadgroup long buffer[kScan64Threads];
	const uint first = (block * kScan64Threads + tid) * kScan64Items;
	long items[kScan64Items];
	long sum = 0;
	for (uint k = 0; k < kScan64Items; ++k)
	{
		items[k] = first + k < n ? in[first + k] : 0l;
		sum += items[k];
	}
	long total;
	long running = scan64ThreadgroupExclusive(sum, tid, buffer, total);
	for (uint k = 0; k < kScan64Items; ++k)
	{
		if (first + k < n)
			out[first + k] = running;
		running += items[k];
	}
	if (tid == 0)
		block_totals[block] = total;
}

kernel void igs_scan64_totals(device long* block_totals [[buffer(0)]], constant uint& blocks [[buffer(1)]],
	uint tid [[thread_index_in_threadgroup]])
{
	threadgroup long buffer[kScan64Threads];
	long carry = 0;
	for (uint base = 0; base < blocks; base += kScan64Threads)
	{
		const uint i = base + tid;
		const long v = i < blocks ? block_totals[i] : 0l;
		long total;
		const long exclusive = scan64ThreadgroupExclusive(v, tid, buffer, total);
		if (i < blocks)
			block_totals[i] = carry + exclusive;
		carry += total;
	}
}

kernel void igs_scan64_add(device long* out [[buffer(0)]], const device long* block_offsets [[buffer(1)]],
	constant uint& n [[buffer(2)]], uint block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
	const uint first = (block * kScan64Threads + tid) * kScan64Items;
	const long offset = block_offsets[block];
	for (uint k = 0; k < kScan64Items; ++k)
		if (first + k < n)
			out[first + k] += offset;
}

// ---- structure split plan ---------------------------------------------------------------------------

struct PlanSplitGridArgs { int n; };

kernel void igs_plan_split_grid(const device long* gaussians [[buffer(0)]], const device long* count [[buffer(1)]],
	const device uint* freq_stats [[buffer(2)]], constant PlanSplitGridArgs& a [[buffer(3)]],
	device int* split_k [[buffer(4)]], device long* full [[buffer(5)]], uint i [[thread_position_in_grid]])
{
	if (int(i) >= a.n || long(i) >= *count)
		return;
	const uint g = uint(gaussians[i]);
	int k[3];
	bool saturated = false;
	for (int c = 0; c < 3; ++c)
	{
		k[c] = max(int(freqField(freq_stats, g, 3 + c)), 1);
		saturated |= k[c] == kDensitySplitKMax;
		split_k[i * 3 + uint(c)] = k[c];
	}
	const long cells = long(k[0]) * long(k[1]) * long(k[2]);
	full[i] = saturated || cells > 2147483647l ? -1l : cells;
}

inline int probeAxisPartition(int children, int cell) { return cell == 1 ? (children & 1) : (children >> 1); }

inline long keptChildCount(uint keep_bits, int kx, int ky, int kz)
{
	long kept = 0;
	for (int id = 0; id < kDensityProbeCells; ++id)
		if ((keep_bits >> uint(id)) & 1u)
			kept += long(probeAxisPartition(kx, id / kDensityProbePlaneCells))
				* long(probeAxisPartition(ky, (id / kDensityProbeAxisCells) % kDensityProbeAxisCells))
				* long(probeAxisPartition(kz, id % kDensityProbeAxisCells));
	return kept;
}

// probeKeepBits<8>: eight lanes per parent; the cells whose high-frequency share and loss share stay high.
inline uint probeKeepBits(const device uint* cells, const device float* lossgrad, uint lane,
	float probe_split_ratio_threshold, float probe_loss_ratio_threshold, float loss_eps)
{
	constexpr int kCells = (kDensityProbeCells + int(kSplitParentLanes) - 1) / int(kSplitParentLanes);
	float cell_seen[kCells], cell_high[kCells], cell_lossgrad[kCells];
	for (int c = 0; c < kCells; ++c)
	{
		const int j = int(lane) + c * int(kSplitParentLanes);
		const uint cell = j < kDensityProbeCells ? cells[j] : 0u;
		cell_seen[c] = float(cell & 0xffffu);
		cell_high[c] = float(cell >> 16);
		cell_lossgrad[c] = j < kDensityProbeCells ? lossgrad[j] : 0.0f;
	}
	float inv_seen[kCells], grad_sum = 0.0f, seen_cells = 0.0f;
	for (int c = 0; c < kCells; ++c)
	{
		inv_seen[c] = rcpApprox(fmax(cell_seen[c], 1.0f));
		if (cell_seen[c] > 0.0f)
		{
			grad_sum = fma(cell_lossgrad[c], inv_seen[c], grad_sum);
			seen_cells += 1.0f;
		}
	}
	for (ushort offset = kSplitParentLanes / 2; offset > 0; offset >>= 1)
	{
		grad_sum += simd_shuffle_xor(grad_sum, offset);
		seen_cells += simd_shuffle_xor(seen_cells, offset);
	}
	const float mean_lossgrad = grad_sum * rcpApprox(fmax(seen_cells, 1.0f));
	const float inv_mean_lossgrad = rcpApprox(fmax(mean_lossgrad, loss_eps));
	uint bits = 0u;
	for (int c = 0; c < kCells; ++c)
	{
		const int id = int(lane) + c * int(kSplitParentLanes);
		if (id < kDensityProbeCells)
		{
			const float raw_score = cell_high[c] * inv_seen[c];
			const bool base_keep = (cell_seen[c] > 0.0f) && (raw_score > probe_split_ratio_threshold);
			const float loss_rel = (mean_lossgrad > loss_eps) ? cell_lossgrad[c] * inv_seen[c] * inv_mean_lossgrad : 1.0f;
			if (base_keep && (loss_rel >= probe_loss_ratio_threshold))
				bits |= 1u << uint(id);
		}
	}
	for (ushort offset = kSplitParentLanes / 2; offset > 0; offset >>= 1)
		bits |= simd_shuffle_xor(bits, offset);
	return bits;
}

struct SplitParentKeepCountArgs
{
	int n;
	float probe_split_ratio_threshold;
	float probe_loss_ratio_threshold;
	float loss_eps;
	uint full_grid;
	uint pad;
};

// splitParentKeepCountCUDA<FULL_GRID>: the children of each split parent (the whole k-grid, or only the cells
// the probes keep); a saturated or oversized grid raises the flag.
kernel void igs_split_parent_keep_count(const device long* count [[buffer(0)]], const device long* gaussians [[buffer(1)]],
	const device int* split_k [[buffer(2)]], const device long* full [[buffer(3)]], const device int* probe_slot [[buffer(4)]],
	const device uint* probe_count [[buffer(5)]], const device float* probe_lossgrad [[buffer(6)]],
	constant SplitParentKeepCountArgs& a [[buffer(7)]], device uint* keep_bits [[buffer(8)]],
	device long* repeats [[buffer(9)]], device atomic_uint* flag [[buffer(10)]],
	uint block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
	uint grid [[threadgroups_per_grid]])
{
	const uint lanes = a.full_grid != 0u ? 1u : kSplitParentLanes;
	const uint parents_per_block = kSplitParentThreads / lanes;
	const long parents = min(*count, long(a.n));
	const int t = int(block * kSplitParentThreads + tid);
	if (t < a.n && long(t) >= parents)
		repeats[t] = 0;
	const uint g = tid / lanes;
	const uint lane = tid % lanes;
	const int groups = int(grid * parents_per_block);
	for (int p = int(block * parents_per_block + g); long(p) < parents; p += groups)
	{
		if (a.full_grid != 0u)
		{
			const long cells = full[p];
			if (cells < 0)
				atomic_fetch_or_explicit(flag, 1u, memory_order_relaxed);
			repeats[p] = cells < 0 ? 0l : cells;
		}
		else
		{
			const uint slot = uint(probe_slot[gaussians[p]]);
			const uint bits = probeKeepBits(probe_count + ulong(slot) * kDensityProbeCells,
				probe_lossgrad + ulong(slot) * kDensityProbeCells, lane, a.probe_split_ratio_threshold,
				a.probe_loss_ratio_threshold, a.loss_eps);
			if (lane == 0)
			{
				keep_bits[p] = bits;
				if (full[p] < 0)
				{
					atomic_fetch_or_explicit(flag, 1u, memory_order_relaxed);
					repeats[p] = 0;
				}
				else
				{
					repeats[p] = keptChildCount(bits, split_k[p * 3 + 0], split_k[p * 3 + 1], split_k[p * 3 + 2]);
				}
			}
		}
	}
}

struct SplitPlanTotalsArgs { long n; long capacity; long probe_used; int probes; int pad; };

kernel void igs_split_plan_totals(const device long* starts [[buffer(0)]], const device long* repeats [[buffer(1)]],
	device long* event_counts_and_flags [[buffer(2)]], constant SplitPlanTotalsArgs& a [[buffer(3)]],
	uint i [[thread_position_in_grid]])
{
	if (i != 0)
		return;
	const long count = event_counts_and_flags[kEvSplit];
	const long total = count > 0 ? starts[count - 1] + repeats[count - 1] : 0l;
	event_counts_and_flags[kEvTotal] = total;
	const long fresh = event_counts_and_flags[kEvClone] + total;
	const bool fit = a.n + fresh <= a.capacity && (a.probes == 0 || a.probe_used + fresh <= a.capacity);
	event_counts_and_flags[kEvFits] = (event_counts_and_flags[kEvFlag] == 0 && fit) ? 1 : 0;
}

// ---- clones and split children ----------------------------------------------------------------------

struct CloneAppendField { device uchar* base; long element_bytes; };
struct CloneAppendPlan { CloneAppendField fields[8]; int count; };
struct DensifyAndCloneArgs { long n; long probe_used; uint has_slot; uint pad; };

kernel void igs_densify_and_clone(constant CloneAppendPlan& plan [[buffer(0)]],
	const device long* event_counts_and_flags [[buffer(1)]], const device long* gaussians [[buffer(2)]],
	constant DensifyAndCloneArgs& a [[buffer(3)]], device int* slot [[buffer(4)]],
	uint linear [[thread_position_in_grid]], uint threads [[threads_per_grid]])
{
	if (event_counts_and_flags[kEvFits] == 0)
		return;
	const long k = event_counts_and_flags[kEvClone];
	for (long j = linear; j < k; j += threads)
	{
		const long src = gaussians[j], dst = a.n + j;
		for (int f = 0; f < plan.count; ++f)
		{
			const CloneAppendField fd = plan.fields[f];
			if ((fd.element_bytes & 3) == 0)
				for (long b = 0; b < fd.element_bytes; b += 4)
					*reinterpret_cast<device uint*>(fd.base + dst * fd.element_bytes + b)
						= *reinterpret_cast<const device uint*>(fd.base + src * fd.element_bytes + b);
			else
				for (long b = 0; b < fd.element_bytes; ++b)
					fd.base[dst * fd.element_bytes + b] = fd.base[src * fd.element_bytes + b];
		}
		if (a.has_slot != 0u)
			slot[dst] = int(a.probe_used + j);
	}
}

inline int lastStartLE(const device long* starts, int K, long j)
{
	int lo = 0, hi = K - 1;
	while (lo < hi)
	{
		const int mid = (lo + hi + 1) >> 1;
		if (starts[mid] <= j) lo = mid; else hi = mid - 1;
	}
	return lo;
}

inline int keptCellFlat(uint keep_bits, int kx, int ky, int kz, int r)
{
	int line[kDensityProbePlaneCells], slab[kDensityProbeAxisCells];
	for (int cx = 0; cx < kDensityProbeAxisCells; ++cx)
	{
		slab[cx] = 0;
		for (int cy = 0; cy < kDensityProbeAxisCells; ++cy)
		{
			int kept = 0;
			for (int cz = 0; cz < kDensityProbeAxisCells; ++cz)
				if ((keep_bits >> uint(kDensityProbePlaneCells * cx + kDensityProbeAxisCells * cy + cz)) & 1u)
					kept += probeAxisPartition(kz, cz);
			line[kDensityProbeAxisCells * cx + cy] = kept;
			slab[cx] += kept * probeAxisPartition(ky, cy);
		}
	}
	int cx = 0, ix = 0;
	while (r >= probeAxisPartition(kx, cx) * slab[cx])
	{
		r -= probeAxisPartition(kx, cx) * slab[cx];
		ix += probeAxisPartition(kx, cx);
		++cx;
	}
	ix += r / slab[cx];
	r %= slab[cx];
	int cy = 0, iy = 0;
	while (r >= probeAxisPartition(ky, cy) * line[kDensityProbeAxisCells * cx + cy])
	{
		r -= probeAxisPartition(ky, cy) * line[kDensityProbeAxisCells * cx + cy];
		iy += probeAxisPartition(ky, cy);
		++cy;
	}
	iy += r / line[kDensityProbeAxisCells * cx + cy];
	r %= line[kDensityProbeAxisCells * cx + cy];
	int cz = 0, iz = 0;
	for (;;)
	{
		const int width = ((keep_bits >> uint(kDensityProbePlaneCells * cx + kDensityProbeAxisCells * cy + cz)) & 1u)
			? probeAxisPartition(kz, cz) : 0;
		if (r < width)
			break;
		r -= width;
		iz += probeAxisPartition(kz, cz);
		++cz;
	}
	iz += r;
	return (ix * ky + iy) * kz + iz;
}

struct DensifyAndSplitArgs
{
	int n;
	uint full_grid;
	long probe_used;
	float structure_child_scale_power;
	float structure_child_opacity_scale;
	uint has_slot;
	uint pad;
};

// densifyAndSplitCUDA / writeAnalyticSplitChild: child j of parent p sits on the parent's k-grid (spacing √12·s/k
// along each axis), its log-scales lowered by power · log k.
kernel void igs_densify_and_split(const device long* event_counts_and_flags [[buffer(0)]],
	const device long* split_indices [[buffer(1)]], const device int* split_k [[buffer(2)]],
	const device long* starts [[buffer(3)]], const device uint* keep_bits [[buffer(4)]],
	constant DensifyAndSplitArgs& a [[buffer(5)]], device long* child_parents [[buffer(6)]],
	device uchar* parents_with_children [[buffer(7)]], device float* xyz_storage [[buffer(8)]],
	device float* scaling_storage [[buffer(9)]], device float4* rotation_storage [[buffer(10)]],
	device float* dc_storage [[buffer(11)]], device float* opacity_storage [[buffer(12)]],
	device int* probe_slot [[buffer(13)]], uint linear [[thread_position_in_grid]], uint threads [[threads_per_grid]])
{
	if (event_counts_and_flags[kEvFits] == 0)
		return;
	const long total = event_counts_and_flags[kEvTotal];
	const int K = int(event_counts_and_flags[kEvSplit]);
	const int n_old = a.n + int(event_counts_and_flags[kEvClone]);
	const int slot_base = int(a.probe_used + event_counts_and_flags[kEvClone]);
	for (long jj = linear; jj < total; jj += threads)
	{
		const int j = int(jj);
		const int p = lastStartLE(starts, K, long(j));
		const int pidx = int(split_indices[p]);
		const int kx = split_k[p * 3 + 0], ky = split_k[p * 3 + 1], kz = split_k[p * 3 + 2];
		const int r = int(long(j) - starts[p]);
		const int flat = a.full_grid != 0u ? r : keptCellFlat(keep_bits[p], kx, ky, kz, r);
		if (r == 0)
			parents_with_children[pidx] = 1;
		child_parents[j] = pidx;
		const int dst = n_old + j;
		const int iz = flat % kz;
		const int iy = (flat / kz) % ky;
		const int ix = flat / (ky * kz);
		const float gx = float(ix) - float(kx - 1) * 0.5f;
		const float gy = float(iy) - float(ky - 1) * 0.5f;
		const float gz = float(iz) - float(kz - 1) * 0.5f;
		const float raw0 = scaling_storage[pidx * 3 + 0], raw1 = scaling_storage[pidx * 3 + 1],
			raw2 = scaling_storage[pidx * 3 + 2];
		scaling_storage[dst * 3 + 0] = fma(-a.structure_child_scale_power, logApprox(float(kx)), raw0);
		scaling_storage[dst * 3 + 1] = fma(-a.structure_child_scale_power, logApprox(float(ky)), raw1);
		scaling_storage[dst * 3 + 2] = fma(-a.structure_child_scale_power, logApprox(float(kz)), raw2);
		constexpr float kSqrt12 = 3.4641016151377544f;
		const float local_x = kSqrt12 * gx * divApprox(expApprox(raw0), float(kx));
		const float local_y = kSqrt12 * gy * divApprox(expApprox(raw1), float(ky));
		const float local_z = kSqrt12 * gz * divApprox(expApprox(raw2), float(kz));
		const float4 q = rotation_storage[pidx];
		float R[9];
		quatToRotationRowMajor(q, R);
		// offsetSplitCentre
		xyz_storage[dst * 3 + 0] = xyz_storage[pidx * 3 + 0] + fma(R[2], local_z, fma(R[0], local_x, R[1] * local_y));
		xyz_storage[dst * 3 + 1] = xyz_storage[pidx * 3 + 1] + fma(R[5], local_z, fma(R[3], local_x, R[4] * local_y));
		xyz_storage[dst * 3 + 2] = xyz_storage[pidx * 3 + 2] + fma(R[8], local_z, fma(R[6], local_x, R[7] * local_y));
		if (a.has_slot != 0u)
			probe_slot[dst] = slot_base + j;
		rotation_storage[dst] = q;
		for (int c = 0; c < 3; ++c)
			dc_storage[dst * 3 + c] = dc_storage[pidx * 3 + c];
		opacity_storage[dst] = childOpacityLogit(opacity_storage[pidx], a.structure_child_opacity_scale);
	}
}

// ---- long-axis split --------------------------------------------------------------------------------

struct LongAxisSplitArgs
{
	long capacity;
	long probe_used;
	int n_old;
	float log_long_axis_scale;
	float log_other_axis_scale;
	float densify_child_opacity_scale;
	float densify_child_offset;
	uint split_blocks;
	uint probe_windows;
	uint has_slot;
	device uint* probe_tensors[4];
	int probe_words[4];
	int probe_count;
	uint pad;
};

inline int densifyProbeWindows(int probe_words) { return (probe_words * 4 + 12 + 15) >> 4; }

// longAxisSplitCUDA: the parent moves +offset along its longest axis, the child at n_old + p sits at -offset;
// both get the shrunk scales and the scaled opacity. The blocks after `split_blocks` give the children fresh
// probe slots and clear the parents' probe rows.
kernel void igs_long_axis_split(const device long* parents_count [[buffer(0)]], const device long* split_indices [[buffer(1)]],
	constant LongAxisSplitArgs& a [[buffer(2)]], device float* xyz [[buffer(3)]], device float* scaling_raw [[buffer(4)]],
	device float4* rotation_raw [[buffer(5)]], device float* dc [[buffer(6)]], device float* opacity_raw [[buffer(7)]],
	device int* slot [[buffer(8)]], uint block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
	uint grid [[threadgroups_per_grid]])
{
	const long parents = *parents_count;
	if (long(a.n_old) + parents > a.capacity)
		return;
	if (block >= a.split_blocks)
	{
		// longAxisSplitElements
		const uint K = uint(parents);
		const uint total = K * (1u + a.probe_windows);
		const bool fresh = a.probe_used + long(K) <= a.capacity;
		const uint stride = (grid - a.split_blocks) * kLongAxisSplitThreads;
		for (uint u = (block - a.split_blocks) * kLongAxisSplitThreads + tid; u < total; u += stride)
		{
			if (u < K)
			{
				if (a.has_slot != 0u && fresh)
					slot[a.n_old + int(u)] = int(a.probe_used + long(u));
				continue;
			}
			const uint j = (u - K) / a.probe_windows;
			uint w = (u - K) - j * a.probe_windows;
			int g = 0;
			int probe_words = a.probe_words[0];
			for (int next = 1; next < 4; ++next)
			{
				const uint windows = uint(densifyProbeWindows(probe_words));
				if (w >= windows)
				{
					w -= windows;
					g = next;
					probe_words = a.probe_words[next];
				}
			}
			const ulong offset = ulong(uint(slot[split_indices[j]])) * ulong(probe_words) * 4u;
			zeroWindow16(reinterpret_cast<device uchar*>(a.probe_tensors[g]) + offset, uint(offset & 15u),
				ulong(probe_words) * 4u, w);
		}
		return;
	}
	const int p = int(block * kLongAxisSplitThreads + tid);
	if (long(p) >= parents)
		return;
	const int pidx = int(split_indices[p]);
	const int child_gaussian = a.n_old + p;
	const float3 parent_xyz = float3(xyz[pidx * 3 + 0], xyz[pidx * 3 + 1], xyz[pidx * 3 + 2]);
	float parent_scaling[3];
	for (int k = 0; k < 3; ++k)
		parent_scaling[k] = scaling_raw[pidx * 3 + k];
	const float4 parent_rotation = rotation_raw[pidx];
	const float parent_opacity = opacity_raw[pidx];
	int axis = 0;
	float max_raw = parent_scaling[0];
	if (parent_scaling[1] > max_raw) { max_raw = parent_scaling[1]; axis = 1; }
	if (parent_scaling[2] > max_raw) { max_raw = parent_scaling[2]; axis = 2; }
	const float max_s = expApprox(max_raw);
	const float new_scaling_x = parent_scaling[0] + (axis == 0 ? a.log_long_axis_scale : a.log_other_axis_scale);
	const float new_scaling_y = parent_scaling[1] + (axis == 1 ? a.log_long_axis_scale : a.log_other_axis_scale);
	const float new_scaling_z = parent_scaling[2] + (axis == 2 ? a.log_long_axis_scale : a.log_other_axis_scale);
	const float new_opacity = childOpacityLogit(parent_opacity, a.densify_child_opacity_scale);
	float R[9];
	quatToRotationRowMajor(parent_rotation, R);
	const float3 direction = axis == 0 ? float3(R[0], R[3], R[6]) : axis == 1 ? float3(R[1], R[4], R[7])
		: float3(R[2], R[5], R[8]);
	const float local_offset = max_s * a.densify_child_offset;
	const float3 displacement = direction * local_offset;
	for (int c = 0; c < 2; ++c)
	{
		const int dst = c == 0 ? pidx : child_gaussian;
		const float3 new_xyz = c == 0 ? parent_xyz + displacement : parent_xyz - displacement;
		xyz[dst * 3 + 0] = new_xyz.x;
		xyz[dst * 3 + 1] = new_xyz.y;
		xyz[dst * 3 + 2] = new_xyz.z;
		scaling_raw[dst * 3 + 0] = new_scaling_x;
		scaling_raw[dst * 3 + 1] = new_scaling_y;
		scaling_raw[dst * 3 + 2] = new_scaling_z;
		opacity_raw[dst] = new_opacity;
	}
	rotation_raw[child_gaussian] = parent_rotation;
	for (int c = 0; c < 3; ++c)
		dc[child_gaussian * 3 + c] = dc[pidx * 3 + c];
}

// ---- prune masks ------------------------------------------------------------------------------------

constant constexpr uint kLiveAll = 0, kLiveDensify = 1, kLiveStructureEvent = 2;

struct PruneMaskArgs
{
	long capacity;          // DensifyGaussians
	int gaussian_count;
	int n;
	uint live_kind;
	uint survivors;
	float min_opacity;
	int max_scale_gate;
	float max_scale;
	int n_custom;
	uint has_custom;
	uint has_parents;
};

// pruneMaskCUDA<Live, SURVIVORS>: opacity / scale prune of the live Gaussians (rows past the live count are
// pruned), merged with a custom mask and the split parents; SURVIVORS writes the complement.
kernel void igs_prune_mask(const device long* live_counts [[buffer(0)]], const device float* opacity [[buffer(1)]],
	const device float* scaling [[buffer(2)]], constant PruneMaskArgs& a [[buffer(3)]],
	const device uchar* custom_prune [[buffer(4)]], const device uchar* parents_with_children [[buffer(5)]],
	device uchar* out [[buffer(6)]], uint i [[thread_position_in_grid]])
{
	if (int(i) >= a.gaussian_count)
		return;
	long live;
	if (a.live_kind == kLiveAll)
		live = a.n;
	else if (a.live_kind == kLiveDensify)
	{
		const long K = live_counts[0];
		live = long(a.n) + ((long(a.n) + K <= a.capacity) ? K : 0l);
	}
	else
		live = live_counts[kEvFits] == 0 ? 0l : long(a.n) + live_counts[kEvClone] + live_counts[kEvTotal];
	bool prune_mask = long(i) >= live;
	if (!prune_mask)
	{
		// shouldPruneByOpacityOrScale
		prune_mask = sigmoidApprox(opacity[i]) < a.min_opacity;
		if (a.max_scale_gate != 0)
		{
			const float max_scale = expApprox(maxPropagateNaN(maxPropagateNaN(scaling[i * 3 + 0], scaling[i * 3 + 1]),
				scaling[i * 3 + 2]));
			prune_mask = prune_mask || max_scale > a.max_scale;
		}
	}
	if (a.has_custom != 0u && int(i) < a.n_custom)
		prune_mask = prune_mask || custom_prune[i] != 0;
	if (a.has_parents != 0u)
		prune_mask = prune_mask || parents_with_children[i] != 0;
	out[i] = (a.survivors != 0u ? !prune_mask : prune_mask) ? 1 : 0;
}

// ---- Morton order (mortonOrder: bounds of the kept Gaussians, 21-bit codes, two stable 32-bit sorts) ------

struct MortonGaussianCount
{
	long lo, hi;
	uint has_gate;
	uint cap;
};

inline long mortonGaussianCount(const device long* count, const device long* gate, constant MortonGaussianCount& r)
{
	if (r.has_gate != 0u)
	{
		const long g = *gate;
		if (g < r.lo || g > r.hi)
			return 0;
	}
	return *count;
}

inline void reduceBounds(threadgroup float (*s)[kBoundsThreads], uint tid)
{
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint w = kBoundsThreads / 2; w > 0; w >>= 1)
	{
		if (tid < w)
			for (int c = 0; c < 3; ++c)
			{
				s[c][tid] = minPropagateNaN(s[c][tid], s[c][tid + w]);
				s[3 + c][tid] = maxPropagateNaN(s[3 + c][tid], s[3 + c][tid + w]);
			}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
}

kernel void igs_morton_bounds_partial(const device float* xyz [[buffer(0)]], const device long* gaussians [[buffer(1)]],
	const device long* count [[buffer(2)]], const device long* gate [[buffer(3)]],
	constant MortonGaussianCount& live [[buffer(4)]], device float* partial [[buffer(5)]],
	uint block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
	threadgroup float s[6][kBoundsThreads];
	const long m = mortonGaussianCount(count, gate, live);
	const long need = (m + long(kBoundsThreads) - 1) / long(kBoundsThreads);
	const long blocks = need < kBoundsMaxBlocks ? need : long(kBoundsMaxBlocks);
	if (long(block) >= blocks)
	{
		if (tid < 6)
			partial[block * 6 + tid] = tid < 3 ? INFINITY : -INFINITY;
		return;
	}
	float v[6];
	bool any = false;
	for (long i = long(block) * kBoundsThreads + tid; i < m; i += blocks * long(kBoundsThreads))
	{
		const device float* p = xyz + 3 * gaussians[i];
		for (int c = 0; c < 3; ++c)
		{
			const float x = p[c];
			v[c] = any ? minPropagateNaN(v[c], x) : x;
			v[3 + c] = any ? maxPropagateNaN(v[3 + c], x) : x;
		}
		any = true;
	}
	for (int c = 0; c < 3; ++c)
	{
		s[c][tid] = any ? v[c] : INFINITY;
		s[3 + c][tid] = any ? v[3 + c] : -INFINITY;
	}
	reduceBounds(s, tid);
	if (tid < 6)
		partial[block * 6 + tid] = s[tid][0];
}

kernel void igs_morton_bounds_final(const device float* partial [[buffer(0)]], constant int& blocks [[buffer(1)]],
	device float* bounds [[buffer(2)]], const device long* count [[buffer(3)]], const device long* gate [[buffer(4)]],
	constant MortonGaussianCount& live [[buffer(5)]], device uint* sort_count [[buffer(6)]],
	uint tid [[thread_index_in_threadgroup]])
{
	threadgroup float s[6][kBoundsThreads];
	for (int c = 0; c < 3; ++c)
	{
		s[c][tid] = INFINITY;
		s[3 + c][tid] = -INFINITY;
	}
	for (int b = int(tid); b < blocks; b += int(kBoundsThreads))
		for (int c = 0; c < 3; ++c)
		{
			s[c][tid] = minPropagateNaN(s[c][tid], partial[b * 6 + c]);
			s[3 + c][tid] = maxPropagateNaN(s[3 + c][tid], partial[b * 6 + 3 + c]);
		}
	reduceBounds(s, tid);
	if (tid < 6)
		bounds[tid] = s[tid][0];
	if (tid == 0)
	{
		const long m = mortonGaussianCount(count, gate, live);
		sort_count[0] = m < 0 ? 0u : (m > long(live.cap) ? live.cap : uint(m));
	}
}

inline ulong prepMorton(ulong v)
{
	v = (v | (v << 32)) & 0x001F00000000FFFFul;
	v = (v | (v << 16)) & 0x001F0000FF0000FFul;
	v = (v | (v << 8)) & 0x100F00F00F00F00Ful;
	v = (v | (v << 4)) & 0x10C30C30C30C30C3ul;
	v = (v | (v << 2)) & 0x1249249249249249ul;
	return v;
}

// coord2Morton: __float2ll_rz of the scaled coordinate, clamped to the 21-bit axis range (NaN → 0).
inline ulong coord2Morton(const device float* p, const device float* mn, const device float* mx)
{
	ulong code = 0;
	for (int c = 0; c < 3; ++c)
	{
		float denom = mx[c] - mn[c];
		denom = denom < kMortonMinAxisSpan ? kMortonMinAxisSpan : denom;
		const float q = (p[c] - mn[c]) * (float(kMortonAxisMax) * rcpApprox(denom));
		const long v = (isnan(q) || q < 1.0f) ? 0l : (q >= float(kMortonAxisMax) ? kMortonAxisMax : long(q));
		code |= prepMorton(ulong(v)) << uint(c);
	}
	return code;
}

kernel void igs_morton_keys(const device float* xyz [[buffer(0)]], const device long* gaussians [[buffer(1)]],
	const device float* bounds [[buffer(2)]], device ulong* low_keys [[buffer(3)]], device uint* high [[buffer(4)]],
	const device long* count [[buffer(5)]], const device long* gate [[buffer(6)]],
	constant MortonGaussianCount& live [[buffer(7)]], uint i [[thread_position_in_grid]])
{
	if (long(i) >= mortonGaussianCount(count, gate, live))
		return;
	const ulong code = coord2Morton(xyz + 3 * gaussians[i], bounds, bounds + 3);
	low_keys[i] = (code << 32) | ulong(i);
	high[i] = uint(code >> 32);
}

kernel void igs_morton_high_keys(const device ulong* sorted_low [[buffer(0)]], const device uint* high [[buffer(1)]],
	device ulong* high_keys [[buffer(2)]], const device uint* count [[buffer(3)]], uint j [[thread_position_in_grid]])
{
	if (j >= count[0])
		return;
	const uint i = uint(sorted_low[j]);
	high_keys[j] = (ulong(high[i]) << 32) | ulong(i);
}

kernel void igs_morton_gather(const device ulong* sorted [[buffer(0)]], const device long* gaussians [[buffer(1)]],
	device long* out [[buffer(2)]], const device uint* count [[buffer(3)]], uint j [[thread_position_in_grid]])
{
	if (j >= count[0])
		return;
	out[j] = gaussians[uint(sorted[j])];
}

// at::arange of the initial gather.
kernel void igs_iota_long(device long* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint i [[thread_position_in_grid]])
{
	if (i < n)
		out[i] = long(i);
}
