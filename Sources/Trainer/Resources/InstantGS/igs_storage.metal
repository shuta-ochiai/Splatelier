// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Storage kernels of the InstantGS port: training/storage/storage_kernels.cu and storage.cuh of InstantGS
// (Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won). After a density event the Gaussians are gathered
// into fresh buffers in Morton order. Rows that land in another 32-Gaussian block are re-quantized against that
// block's exponents: SH rest values with hash-based stochastic rounding, Adam moments re-blocked with the roots
// rounded stochastically. An index ~v marks a Gaussian whose moments (or statistics) restart from zero.
//
// Upstream passes field plans of raw device pointers by value; here the plans hold the buffers' GPU addresses
// (MTLBuffer.gpuAddress, made resident with useResource) and are passed with setBytes, so one dispatch still
// serves every field of a plan. Absolute 16-byte alignment, which upstream reads from the pointer, comes from
// the host as `residue` (the GPU addresses themselves are 16-byte aligned).

constant constexpr uint kGatherStreamShRoot = 256;
constant constexpr uint kGatherStreamShRest = 288;
constant constexpr uint kGatherStreamMainRoot = 336;
constant constexpr int kStorageMaxFields = 32;
constant constexpr int kAdamGatherMaxPairs = 8;
constant constexpr int kProbeCompactMaxFields = 8;
constant constexpr uint kStorageThreads = 256;   // every storage kernel's block size, as upstream
constant constexpr uint kGatherAdamWarps = kStorageThreads / 32;
constant constexpr uint kDensificationMetadataMask = 0xffff0000u;
constant constexpr uint kGatherCopy = 0, kGatherZeroResetGaussians = 1, kGatherResetGradientWindow = 2,
	kGatherShRest = 3;

// warpMaxAbsLive: the maximum over the uint bits of |v| (NaN wins, as upstream's __reduce_max_sync).
inline float gatherWarpMaxAbsLive(float v, bool live)
{
	return as_type<float>(simd_max(live ? as_type<uint>(fabs(v)) : 0u));
}

template <typename Plan>
inline int fieldOf(constant Plan& plan, uint block)
{
	int lo = 0, hi = plan.count;
	while (lo + 1 < hi)
	{
		const int mid = (lo + hi) >> 1;
		if (long(plan.fields[mid].block_begin) <= long(block)) lo = mid;
		else hi = mid;
	}
	return lo;
}

inline void storeChunk(device uchar* dst, const device uchar* src, uint chunk, bool zero)
{
	switch (chunk)
	{
	case 16:
		if (zero) *reinterpret_cast<device uint4*>(dst) = uint4(0u);
		else *reinterpret_cast<device uint4*>(dst) = *reinterpret_cast<const device uint4*>(src);
		break;
	case 8:
		if (zero) *reinterpret_cast<device uint2*>(dst) = uint2(0u);
		else *reinterpret_cast<device uint2*>(dst) = *reinterpret_cast<const device uint2*>(src);
		break;
	case 4:
		if (zero) *reinterpret_cast<device uint*>(dst) = 0u;
		else *reinterpret_cast<device uint*>(dst) = *reinterpret_cast<const device uint*>(src);
		break;
	case 2:
		if (zero) *reinterpret_cast<device ushort*>(dst) = ushort(0);
		else *reinterpret_cast<device ushort*>(dst) = *reinterpret_cast<const device ushort*>(src);
		break;
	default:
		*dst = zero ? uchar(0) : *src;
		break;
	}
}

// zeroWindow16: window w of the 16-byte-aligned windows covering [begin, begin + bytes); `residue` is begin's
// absolute address modulo 16.
inline void zeroWindow16(device uchar* begin, uint residue, ulong bytes, uint w)
{
	const long base = long(w) * 16 - long(residue);
	if (base >= long(bytes))
		return;
	long lo = base < 0 ? 0 : base;
	const long hi = base + 16 < long(bytes) ? base + 16 : long(bytes);
	if (lo == base && hi == base + 16)
	{
		*reinterpret_cast<device uint4*>(begin + lo) = uint4(0u);
		return;
	}
	while (lo < hi)
	{
		const long a = lo + long(residue);
		if ((a & 7) == 0 && hi - lo >= 8) { *reinterpret_cast<device uint2*>(begin + lo) = uint2(0u); lo += 8; }
		else if ((a & 3) == 0 && hi - lo >= 4) { *reinterpret_cast<device uint*>(begin + lo) = 0u; lo += 4; }
		else if ((a & 1) == 0 && hi - lo >= 2) { *reinterpret_cast<device ushort*>(begin + lo) = ushort(0); lo += 2; }
		else { begin[lo] = uchar(0); lo += 1; }
	}
}

inline long zeroWindows16(uint residue, long words) { return (words * 4 + long(residue) + 15) >> 4; }

// ---- zero plan --------------------------------------------------------------------------------------

struct ZeroField
{
	device uchar* data;
	long elements;      // 4-byte words
	long block_begin;
	uint residue;
	uint pad;
};

struct ZeroPlan
{
	ZeroField fields[kStorageMaxFields];
	int count;
};

inline void zeroFieldWindow(constant ZeroPlan& plan, uint block, uint tid)
{
	const ZeroField field = plan.fields[fieldOf(plan, block)];
	const long w = (long(block) - field.block_begin) * long(kStorageThreads) + long(tid);
	if (w < zeroWindows16(field.residue, field.elements))
		zeroWindow16(field.data, field.residue, ulong(field.elements) * 4u, uint(w));
}

kernel void igs_zero_tensors(constant ZeroPlan& plan [[buffer(0)]], uint block [[threadgroup_position_in_grid]],
	uint tid [[thread_index_in_threadgroup]])
{
	zeroFieldWindow(plan, block, tid);
}

// ---- moment-reset indices ---------------------------------------------------------------------------

struct MomentResetIndexArgs { uint from; uint m; };

kernel void igs_encode_moment_reset_indices(const device long* indices [[buffer(0)]],
	const device uchar* moment_reset_mask [[buffer(1)]], constant MomentResetIndexArgs& a [[buffer(2)]],
	device long* out [[buffer(3)]], uint i [[thread_position_in_grid]])
{
	if (i >= a.m)
		return;
	const long v = indices[i];
	out[i] = (v >= long(a.from) || moment_reset_mask[v] != 0) ? ~v : v;
}

// ---- gathers ----------------------------------------------------------------------------------------

struct GatherField
{
	const device uchar* src;
	device uchar* dst;
	uint block_begin;
	uint total;
	uint element_bytes;
	uint chunk;
	uint chunks_per_gaussian;
	uint mode;
	uint coefficients;
	uint pad;
};

struct GatherPlan
{
	GatherField fields[kStorageMaxFields];
	const device uchar* sh_adam_src_exponents;
	device uchar* sh_adam_dst_exponents;
	int sh_adam_field;   // -1: no SH Adam field (gatherGaussiansCUDA<false>)
	int count;
};

struct GatherArgs
{
	long append_start;   // ShRestSourceMap
	long clone_count;
	uint m;
	uint step;
};

struct GatherSource
{
	uint gaussian;
	bool live, zero;
	uint source;
};

inline GatherSource gatherSource(const device long* indices, uint m, uint block_first_gaussian, uint lane,
	bool moment_reset)
{
	GatherSource g;
	g.gaussian = block_first_gaussian + lane;
	g.live = g.gaussian < m;
	const long v = g.live ? indices[g.gaussian] : 0l;
	g.zero = !g.live || (moment_reset && v < 0);
	g.source = uint(v < 0 ? ~v : v);
	return g;
}

// reblockWord: an appearance Adam word re-quantized against its new block's exponents, the root rounded
// stochastically.
inline uint gatherReblockWord(uint word, uint exponents, bool live, float u, thread uint& next_exponents)
{
	float value[4];
	dequantizeWord(word, exponents, value);
	int exponent[4];
	float scaled[4];
	for (int c = 0; c < 4; ++c)
	{
		exponent[c] = e4m3BlockExponent(gatherWarpMaxAbsLive(value[c], live));
		scaled[c] = value[c] * e4m3Pow2(-exponent[c]);
	}
	next_exponents = e4m3PackExponents(exponent[0], exponent[1], exponent[2], exponent[3]);
	return quantizeAppearanceWord(scaled, roundStochasticCode(scaled[3], u));
}

// shAdamGatherWarp: the appearance Adam rows (DC and the active SH coefficients) of a destination block.
inline void shAdamGatherWarp(const device uint* src_state, const device uchar* src_exponents, device uint* dst_state,
	device uchar* dst_exponents, const device long* indices, uint m, int rows, bool moment_reset, uint step,
	uint warp, uint lane)
{
	const uint block_first_gaussian = warp * uint(kExponentBlockGaussians);
	if (block_first_gaussian >= m)
		return;
	const GatherSource src = gatherSource(indices, m, block_first_gaussian, lane, moment_reset);
	const uint gaussian = src.gaussian;
	const bool live = src.live, zero = src.zero;
	const uint source = src.source;
	const uint source_lane = source & uint(kExponentBlockGaussians - 1);
	const int z = kMinBlockExponent;
	uint my_exponent_word = e4m3PackExponents(z, z, z, z);
	for (int j = 0; j < rows; ++j)
	{
		uint word = 0u, exponents = 0u;
		if (!zero)
		{
			word = src_state[recordRowOffset(kShStateRows, uint(j), source) + source_lane];
			exponents = reinterpret_cast<const device uint*>(
				src_exponents + recordRowOffset(kShStateExponentRows, 0, source))[j];
		}
		uint next_exponents;
		const uint next_word = gatherReblockWord(word, exponents, live,
			roundingUniform(step, kGatherStreamShRoot + uint(j), gaussian), next_exponents);
		if (live)
			dst_state[recordRowOffset(kShStateRows, uint(j), gaussian) + lane] = next_word;
		if (int(lane) == j)
			my_exponent_word = next_exponents;
	}
	if (lane < uint(kShStateRows))
		reinterpret_cast<device uint*>(dst_exponents + recordRowOffset(kShStateExponentRows, 0, block_first_gaussian))[lane]
			= my_exponent_word;
}

// shRestGatherWarp: one SIMD group per destination block; clones and split children read their parent's values.
inline void shRestGatherWarp(GatherField field, const device long* indices, const device long* clone_sources,
	const device long* split_parents, constant GatherArgs& a, uint warp, uint lane)
{
	const int coefficients = int(field.coefficients);
	const uint block_first_gaussian = warp * uint(kExponentBlockGaussians);
	const bool live = block_first_gaussian + lane < a.m;
	const long v = live ? indices[block_first_gaussian + lane] : 0l;
	long gaussian = v < 0 ? ~v : v;
	if (gaussian >= a.append_start)
	{
		const long j = gaussian - a.append_start;
		gaussian = j < a.clone_count ? clone_sources[j] : split_parents[j - a.clone_count];
	}
	const device char* source = reinterpret_cast<const device char*>(field.src);
	device char* const dst = reinterpret_cast<device char*>(field.dst);
	uint word = int(lane) < coefficients ? 0u : (uint(shRestExponent(0.0f)) & 0xffu) * 0x010101u;
	for (int c = 0; c < coefficients; ++c)
	{
		const float3 value = live ? readShRest(source, uint(gaussian), c) : float3(0.0f);
		char sh_rest[3];
		// quantizeShCoefficient<false, kGatherStreamShRest>
		for (int k = 0; k < 3; ++k)
		{
			const float x = value[k];
			const int exponent = shRestExponent(gatherWarpMaxAbsLive(x, live));
			if (live)
				sh_rest[k] = quantizeShRest(x, exponent, roundingUniform(a.step,
					kGatherStreamShRest + uint(c) * kAdamRgbStreamStride + uint(k), block_first_gaussian + lane));
			if (int(lane) == c)
				word |= (uint(exponent) & 0xffu) << uint(8 * k);
		}
		if (live)
		{
			device char* const coefficient = dst + shRestRowOffset(uint(c), block_first_gaussian);
			reinterpret_cast<device ushort*>(coefficient)[lane] = ushort(uchar(sh_rest[0])) | (ushort(uchar(sh_rest[1])) << 8);
			coefficient[kShBlueOffset + lane] = sh_rest[2];
		}
	}
	if (lane < uint(kShRestCoefficients))
		reinterpret_cast<device uint*>(dst + recordRowOffset(kShRestRows, kShRestValues, block_first_gaussian))[lane] = word;
}

inline uint resetDensificationStatsWord(const device uint* source_stats, uint element, uint words, bool reset_gaussian,
	uint step)
{
	return element + 1 < words ? 0u : reset_gaussian ? (step << kMomentStartStepShift)
		: source_stats[element] & kDensificationMetadataMask;
}

// gatherGaussiansCUDA<SH_ADAM>: every copy field of a wave (and the appearance Adam pair) in one dispatch.
kernel void igs_gather_gaussians(constant GatherPlan& plan [[buffer(0)]], const device long* indices [[buffer(1)]],
	constant GatherArgs& a [[buffer(2)]], const device long* clone_sources [[buffer(3)]],
	const device long* split_parents [[buffer(4)]], uint block [[threadgroup_position_in_grid]],
	uint tid [[thread_index_in_threadgroup]])
{
	const int field_index = fieldOf(plan, block);
	const GatherField field = plan.fields[field_index];
	const uint linear = (block - field.block_begin) * kStorageThreads + tid;
	if (linear >= field.total)
		return;
	const uint lane = tid & 31u;
	if (field_index == plan.sh_adam_field)
	{
		shAdamGatherWarp(reinterpret_cast<const device uint*>(field.src), plan.sh_adam_src_exponents,
			reinterpret_cast<device uint*>(field.dst), plan.sh_adam_dst_exponents, indices, a.m,
			int(field.coefficients) + 1, field.mode != kGatherCopy, a.step, linear >> 5, lane);
		return;
	}
	if (field.mode == kGatherShRest)
	{
		shRestGatherWarp(field, indices, clone_sources, split_parents, a, linear >> 5, lane);
		return;
	}
	const uint i = linear / field.chunks_per_gaussian;
	const uint element = linear - i * field.chunks_per_gaussian;
	const long v = indices[i];
	const uint gaussian = uint(v < 0 ? ~v : v);
	device uchar* dst = field.dst + ulong(i) * field.element_bytes + ulong(element) * field.chunk;
	if (field.mode == kGatherResetGradientWindow)
		*reinterpret_cast<device uint*>(dst) = resetDensificationStatsWord(
			reinterpret_cast<const device uint*>(field.src + ulong(gaussian) * field.element_bytes), element,
			field.chunks_per_gaussian, v < 0, a.step);
	else if (field.mode == kGatherZeroResetGaussians && v < 0)
		storeChunk(dst, field.src, field.chunk, true);
	else
		storeChunk(dst, field.src + ulong(gaussian) * field.element_bytes + ulong(element) * field.chunk, field.chunk,
			false);
}

struct AdamGatherPair
{
	const device ushort* src_words;
	const device uchar* src_exponents;
	device ushort* dst_words;
	device uchar* dst_exponents;
	int components;
	int moment_reset;
	uint block_begin;
	uint pad;
};

struct AdamGatherPlan
{
	AdamGatherPair fields[kAdamGatherMaxPairs];
	int count;
};

struct AdamGatherArgs { uint m; uint step; };

// adamGatherWarp<C>: a main group's moments of a destination block, re-blocked.
template <int C>
inline void adamGatherWarp(AdamGatherPair pair, const device long* indices, uint m, uint step, uint stream, uint warp,
	uint lane)
{
	const uint block_first_gaussian = warp * uint(kExponentBlockGaussians);
	if (block_first_gaussian >= m)
		return;
	const GatherSource src = gatherSource(indices, m, block_first_gaussian, lane, pair.moment_reset != 0);
	const uint gaussian = src.gaussian;
	const bool live = src.live, zero = src.zero;
	const uint source = src.source;
	uint2 record = uint2(0u);
	ushort word[C];
	for (int k = 0; k < C; ++k)
		word[k] = 0;
	if (!zero)
	{
		record = *reinterpret_cast<const device uint2*>(pair.src_exponents + recordOffset(exponentBlockFirstGaussian(source)));
		for (int k = 0; k < C; ++k)
			word[k] = pair.src_words[ulong(source) * C + k];
	}
	int m1_exponents[4] = {0, 0, 0, 0};
	int root_exponents[4] = {0, 0, 0, 0};
	for (int k = 0; k < C; ++k)
	{
		float moment1, root;
		mainDequantize(word[k], record, k, moment1, root);
		m1_exponents[k] = e4m3BlockExponent(gatherWarpMaxAbsLive(moment1, live));
		root_exponents[k] = e4m3BlockExponent(gatherWarpMaxAbsLive(root, live));
		const uint root_code = roundStochasticCode(root * e4m3Pow2(-root_exponents[k]),
			roundingUniform(step, stream + uint(k), gaussian));
		if (live)
			pair.dst_words[ulong(gaussian) * C + k] = mainQuantize(moment1, m1_exponents[k], root_code);
	}
	if (lane == 0)
		*reinterpret_cast<device uint2*>(pair.dst_exponents + recordOffset(block_first_gaussian)) = uint2(
			e4m3PackExponents(m1_exponents[0], m1_exponents[1], m1_exponents[2], m1_exponents[3]),
			e4m3PackExponents(root_exponents[0], root_exponents[1], root_exponents[2], root_exponents[3]));
}

kernel void igs_gather_adam_states(constant AdamGatherPlan& plan [[buffer(0)]], const device long* indices [[buffer(1)]],
	constant AdamGatherArgs& a [[buffer(2)]], uint block [[threadgroup_position_in_grid]],
	uint tid [[thread_index_in_threadgroup]])
{
	int p = 0;
	while (p + 1 < plan.count && plan.fields[p + 1].block_begin <= block)
		++p;
	const AdamGatherPair pair = plan.fields[p];
	const uint warp = (block - pair.block_begin) * kGatherAdamWarps + (tid >> 5);
	const uint lane = tid & 31u;
	const uint stream = kGatherStreamMainRoot + 4u * uint(p);
	switch (pair.components)
	{
	case 1: adamGatherWarp<1>(pair, indices, a.m, a.step, stream, warp, lane); break;
	case 3: adamGatherWarp<3>(pair, indices, a.m, a.step, stream, warp, lane); break;
	default: adamGatherWarp<4>(pair, indices, a.m, a.step, stream, warp, lane); break;
	}
}

// ---- storage growth ---------------------------------------------------------------------------------

struct CopyStorageRangeField
{
	const device uchar* src;
	device uchar* dst;
	ulong copy_bytes;
	uint total;
	uint chunk;
};

kernel void igs_copy_storage_range(constant CopyStorageRangeField& field [[buffer(0)]],
	uint linear [[thread_position_in_grid]])
{
	if (linear >= field.total)
		return;
	const ulong byte_offset = ulong(linear) * field.chunk;
	device uchar* dst = field.dst + byte_offset;
	if (byte_offset >= field.copy_bytes)
	{
		storeChunk(dst, field.src, field.chunk, true);
		return;
	}
	const device uchar* src = field.src + byte_offset;
	if (byte_offset + field.chunk <= field.copy_bytes)
	{
		storeChunk(dst, src, field.chunk, false);
		return;
	}
	for (uint k = 0; k < field.chunk; ++k)
		dst[k] = byte_offset + k < field.copy_bytes ? src[k] : uchar(0);
}

// ---- probe slots ------------------------------------------------------------------------------------

struct CompactProbeTensorsField
{
	const device uchar* src;
	device uchar* dst;
	uint element_bytes;
	uint chunk;
	uint block_begin;
	uint total;
	uint residue;   // absolute alignment (mod 16) of the tail dst + n * element_bytes
	uint pad;
};

struct CompactProbeTensorsPlan
{
	CompactProbeTensorsField fields[kProbeCompactMaxFields];
	int count;
};

struct CompactProbeArgs { uint n; uint tail_slots; uint gather_blocks; uint pad; };

// compactProbeTensorsCUDA: probe rows move to their Gaussian's index, the tail is cleared.
kernel void igs_compact_probe_tensors(constant CompactProbeTensorsPlan& plan [[buffer(0)]], device int* slot [[buffer(1)]],
	constant CompactProbeArgs& a [[buffer(2)]], uint block [[threadgroup_position_in_grid]],
	uint tid [[thread_index_in_threadgroup]])
{
	if (block < a.gather_blocks)
	{
		const uint i = block * kStorageThreads + tid;
		if (i >= a.n)
			return;
		const ulong source_slot = ulong(uint(slot[i]));
		for (int f = 0; f < plan.count; ++f)
		{
			const CompactProbeTensorsField field = plan.fields[f];
			for (uint b = 0; b < field.element_bytes; b += field.chunk)
				storeChunk(field.dst + ulong(i) * field.element_bytes + b, field.src + source_slot * field.element_bytes + b,
					field.chunk, false);
		}
		slot[i] = int(i);
		return;
	}
	const uint tail_block = block - a.gather_blocks;
	const CompactProbeTensorsField field = plan.fields[fieldOf(plan, tail_block)];
	const uint w = (tail_block - field.block_begin) * kStorageThreads + tid;
	if (w >= field.total)
		return;
	zeroWindow16(field.dst + ulong(a.n) * field.element_bytes, field.residue, ulong(a.tail_slots) * field.element_bytes, w);
}

kernel void igs_assign_probe_slots(device int* slot [[buffer(0)]], constant int2& a [[buffer(1)]],
	uint i [[thread_position_in_grid]])
{
	if (int(i) < a.y)
		slot[i] = a.x + int(i);
}

// ---- opacity reset / decay --------------------------------------------------------------------------

struct OpacityUpdateArgs
{
	uint value_blocks;
	uint n;
	float value;
	uint ceiling;
	uint has_slot;
	uint pad;
};

// updateOpacityAndZeroMomentsCUDA<CEILING>: the opacity reset (min(sigmoid, ceiling), probe slots reset to the
// identity) or decay (sigmoid · decay) and the zeroed moment words, in one dispatch. The decay skips itself when
// the step's pair count overflowed (the step is replayed).
kernel void igs_update_opacity_and_zero_moments(constant ZeroPlan& plan [[buffer(0)]], device float* opacity [[buffer(1)]],
	device int* slot [[buffer(2)]], constant OpacityUpdateArgs& a [[buffer(3)]],
	const device uint* pair_overflow [[buffer(4)]], uint block [[threadgroup_position_in_grid]],
	uint tid [[thread_index_in_threadgroup]])
{
	if (a.ceiling == 0u && pair_overflow[0] != 0u)
		return;
	if (block < a.value_blocks)
	{
		const uint i = block * kStorageThreads + tid;
		if (i >= a.n)
			return;
		if (a.ceiling != 0u)
		{
			const float s = sigmoidApprox(opacity[i]);
			opacity[i] = logitApprox(minPropagateNaN(s, a.value));
			if (a.has_slot != 0u)
				slot[i] = int(i);
		}
		else
		{
			opacity[i] = logitApprox(sigmoidApprox(opacity[i]) * a.value);
		}
		return;
	}
	zeroFieldWindow(plan, block - a.value_blocks, tid);
}
