// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Bucket backward of the InstantGS port: rasterizer/backward.cu of InstantGS (Apache-2.0, Copyright 2026
// Jongyoon Kim and Jungdam Won). A bucket is up to 2^shift splats of one tile; it starts from the forward's
// checkpoint at its end (transmittance and colour in front) and walks its splats back to front. A half SIMD
// group holds one tile (lane = column, eight rows as four fp16 pixel pairs), so a SIMD group runs two buckets,
// taken from a work queue (see igs_backward_buckets).
// The per-pixel arithmetic is upstream's: fp16 transmittance reconstruction T = min(128, T / (1 - α)), the
// colour-behind recurrence, and float forward differences of the log2 power converted to fp16 for exp2.
//
// P3: upstream reduces a splat's per-lane fp16 sums over the 16 columns with m16n8k16 tensor-core products
// (f16 inputs, f32 accumulation); here the same fp16 sums are converted to float and reduced with SIMD
// shuffles, then combined with the same formulas (U, V, conic and mean terms) and scales.

constant constexpr uint kBucketHalfWarp = 16u;
constant constexpr int kBucketLanePixel2 = BLOCK_Y / 2;

// Render variants of the backward: abs mean-gradient sums (densification statistics) and the max-T flag
// (frequency statistics).
constant bool kAbsGrad [[function_constant(2)]];
constant bool kStatistics [[function_constant(3)]];

struct BucketParams
{
	uint W, H;
	uint horizontal_blocks;
	uint tiles_per_image;
	uint gaussians_per_camera;
	uint cap;              // bucket capacity (the scan's total is clamped to it)
	uint total_tiles;
	float pair_inv_scale;  // 1 / pixelGradientScale(H * W)
	uint maxT_gate;        // fp16x2 bits of the frequency-statistics transmittance gate
	uint background;       // 1: non-black background (the BACKGROUND variants)
	uint bg_words0, bg_words1, bg_words2;
};

// 32 bytes per splat (packed conic), so a SIMD group's two 64-splat buckets take 4 KB of threadgroup memory.
struct BucketSlotData
{
	float2 xy;
	packed_float3 conic;
	int gid;
	RGBOpacity appearance;
};

inline half2 half2Masked(half2 value, uint mask) { return as_type<half2>(as_type<uint>(value) & mask); }

// Device atomic float add with upstream's predicate (skip exact zeros).
inline void atomicAddNonZero(device float* base, uint index, float value)
{
	if (value != 0.0f)
		atomic_fetch_add_explicit(reinterpret_cast<device atomic_float*>(base + index), value, memory_order_relaxed);
}

inline float halfSum16(float v)
{
	v += simd_shuffle_xor(v, ushort(8));
	v += simd_shuffle_xor(v, ushort(4));
	v += simd_shuffle_xor(v, ushort(2));
	v += simd_shuffle_xor(v, ushort(1));
	return v;
}

constant constexpr int kCopyPasses = (1 << kMaxBucketShift) / 32;

// renderCUDA of backward.cu: a persistent grid of one-SIMD-group threadgroups (kBucketWarpsPerBlock = 1). Each half
// SIMD group holds one bucket; when its bucket is done it claims the next work item from the queue counter (items
// below order_base are buckets in their natural order, the rest come from the work order) while the other half
// waits, and the whole SIMD group sets the claimed bucket up: the owner half's lanes the tile's rows 0-3, the other
// half's lanes rows 4-7, handed to the owner by shuffles, and all 32 lanes copy its splats. Both halves then walk
// together for as many splats as the half with fewer left. When the queue runs dry for one half, that half takes
// over rows 4-7 of its partner's bucket (the hand-over), so a splat's sums come from two halves there.
// P2: threadgroups only take items from the atomic counter; none waits for another.
kernel void igs_backward_buckets(
	const device uint2* ranges [[buffer(0)]],
	const device uint* point_list [[buffer(1)]],
	const device uint* per_tile_bucket_offset [[buffer(2)]],
	const device uint* bucket_to_tile [[buffer(3)]],
	const device uint2* sampled_T_ar [[buffer(4)]],
	const device Mean2DConicOpacity* means2D_conic_opacity [[buffer(5)]],
	const device RGBOpacity* rgb_opacity [[buffer(6)]],
	const device uint* n_contrib [[buffer(7)]],
	const device uint* max_contrib [[buffer(8)]],
	const device half2* out_color [[buffer(9)]],
	const device half2* dL_dpixels_px2 [[buffer(10)]],
	device float* dL_dmean2D_conic_color [[buffer(11)]],
	device float* dL_dmean2D_abs [[buffer(12)]],
	device float* dL_dopacity [[buffer(13)]],
	device float* cov2D_depth [[buffer(14)]],
	const device uint2* image_plan [[buffer(15)]],
	constant BucketParams& a [[buffer(16)]],
	device atomic_uint* work_counter [[buffer(17)]],
	const device uint* queue_order_base [[buffer(18)]],
	const device uint* work_order [[buffer(19)]],
	uint lane [[thread_index_in_simdgroup]])
{
	threadgroup BucketSlotData bucket_smem[2 << kMaxBucketShift];
	const uint column = lane % kBucketHalfWarp;
	const uint own_half = lane / kBucketHalfWarp;
	const uint num_work_items = min(per_tile_bucket_offset[a.total_tiles - 1], a.cap);
	const uint order_base = *queue_order_base;
	const int bucket_shift = int(image_plan->y);
	const uint W = a.W, H = a.H;

	// bucketReductionLane: each column's field scale (upstream's per-lane reduction target).
	const float kConicReductionScale = -0.5f * kHalfColorInvScale;
	const float kMeanUnits = 2.0f / kLog2e;
	const float pis = a.pair_inv_scale;
	float lane_scale = 0.0f;
	lane_scale = column == 0u ? -1.0f * float(W) * kConicReductionScale * kMeanUnits * pis : lane_scale;
	lane_scale = column == 1u ? -1.0f * float(H) * kConicReductionScale * kMeanUnits * pis : lane_scale;
	lane_scale = column >= 2u && column <= 4u ? kConicReductionScale * pis : lane_scale;
	lane_scale = column >= 5u && column <= 7u ? kHalfColorInvScale * pis : lane_scale;
	lane_scale = column == 8u ? kHalfColorInvScale * pis : lane_scale;
	lane_scale = column == 9u ? float(W) * -kConicReductionScale * kMeanUnits * pis : lane_scale;
	lane_scale = column == 10u ? float(H) * -kConicReductionScale * kMeanUnits * pis : lane_scale;
	const bool lane_on = column < 9u || (kAbsGrad && column < 11u);
	const bool column_bit0 = (column & 1u) != 0u, column_bit1 = (column & 2u) != 0u;
	const bool column_bit2 = (column & 4u) != 0u, column_bit3 = (column & 8u) != 0u;
	device float* const lane_base = column < 8u ? dL_dmean2D_conic_color + column : column == 8u ? dL_dopacity
		: dL_dmean2D_abs + (column - 9u);
	const uint lane_stride = column < 8u ? uint(kProjectedGradRecordFloats) : column == 8u ? 1u : 2u;
	const half h_power_min = half(kMinAlphaLog2);
	const half2 maxT_gate = as_type<half2>(a.maxT_gate);
	const uint bg[3] = {a.bg_words0, a.bg_words1, a.bg_words2};
	constexpr uint kLowHalfMask = 0x0000ffffu;
	constexpr uint kHighHalfMask = kLowHalfMask << 16;

	half2 dlp[kBucketLanePixel2][3];
	half2 T[kBucketLanePixel2], rec[kBucketLanePixel2], live_end[kBucketLanePixel2];
	for (int p = 0; p < kBucketLanePixel2; ++p)
	{
		T[p] = half2(0.0h); rec[p] = half2(0.0h); live_end[p] = half2(0.0h);
		for (int ch = 0; ch < 3; ++ch)
			dlp[p][ch] = half2(0.0h);
	}
	float x_pix = 0.0f, y_pix_base = 0.0f;
	uint slot_index = own_half << uint(bucket_shift);
	uint cam_id = 0u;
	half2 j_rel = half2(0.0h);

	for (;;)
	{
		{
			const uint need = ballot(as_type<uint>(j_rel) == 0u);
			bool exhausted = false;
			for (uint h = 0u; h < 2u; ++h)
			{
				if (((need >> (h * kBucketHalfWarp)) & 1u) == 0u)
					continue;
				const bool owner = own_half == h;
				const uint slot_base = h << uint(bucket_shift);
				for (;;)
				{
					// claimWork: the half's first lane takes the next item.
					uint work = 0u;
					if (lane == h * kBucketHalfWarp)
						work = atomic_fetch_add_explicit(work_counter, 1u, memory_order_relaxed);
					work = simd_broadcast(work, ushort(h * kBucketHalfWarp));
					if (work >= num_work_items)
					{
						exhausted = exhausted || owner;
						break;
					}
					const uint bucket = work < order_base ? work : work_order[work - order_base];
					const uint tile_id = bucket_to_tile[bucket];
					if (tile_id == kDeadBucket)
						continue;
					const uint cam = tile_id / a.tiles_per_image;
					const uint local_tile = tile_id - cam * a.tiles_per_image;
					const uint tile_y = local_tile / a.horizontal_blocks;
					const uint tile_x = local_tile - tile_y * a.horizontal_blocks;
					const int x = int(tile_x * uint(BLOCK_X) + column);
					const int row_base = owner ? 0 : BLOCK_Y / 2;
					const int y_base = int(tile_y * uint(BLOCK_Y)) + row_base;
					const uint px2_count = W * pixel2Rows(H);
					const uint state_base = cam * 2u * px2_count;
					const uint px2_base = cam * 3u * px2_count;

					// loadLanePixelStates: this lane's four rows (two pixel pairs).
					int last[4];
					half exit_T[4];
					for (int p = 0; p < 2; ++p)
					{
						const int y = y_base + 2 * p;
						uint2 words = uint2(0u);
						if (x < int(W) && y < int(H))
							words = reinterpret_cast<const device uint2*>(n_contrib + state_base)[uint(y >> 1) * W + uint(x)];
						last[2 * p] = int(words.x & kContributorMask);
						last[2 * p + 1] = y + 1 < int(H) ? int(words.y & kContributorMask) : 0;
						exit_T[2 * p] = as_type<half>(ushort(words.x >> kContributorBits));
						exit_T[2 * p + 1] = as_type<half>(ushort(words.y >> kContributorBits));
					}
					const uint first_bucket = firstBucket(per_tile_bucket_offset, tile_id);
					const int bucket_begin = int((bucket - first_bucket) << uint(bucket_shift));
					const uint2 range = ranges[tile_id];
					const int bucket_end = min(min(bucket_begin + (1 << bucket_shift), int(range.y - range.x)),
						int(max_contrib[tile_id]));
					if (bucket_end <= bucket_begin)
						continue;
					const int bucket_count = bucket_end - bucket_begin;
					int copy_gid[kCopyPasses];
					for (int i = 0; i < kCopyPasses; ++i)
					{
						const int s = int(lane) + 32 * i;
						copy_gid[i] = s < bucket_count ? int(point_list[range.x + uint(bucket_end) - 1u - uint(s)]) : 0;
					}

					for (int p = 0; p < 2; ++p)
					{
						uint inside_mask = 0u;
						for (int m = 0; m < 2; ++m)
							if (last[2 * p + m] > bucket_begin)
								inside_mask |= m ? kHighHalfMask : kLowHalfMask;
						half T_pix[2];
						half prefix_pix[2][3];
						uint behind_mask = 0u;
						uint dlp_word[3];
						half2 color_word[3];
						const uint px2_id = uint(((y_base >> 1) + p) * int(W) + x);
						const bool px2_behind = max(last[2 * p], last[2 * p + 1]) > bucket_begin + (1 << bucket_shift);
						const uint px2_state_index = bucketStateIndex(
							bucket * uint(BLOCK_SIZE) + uint(row_base + 2 * p) * uint(BLOCK_X) + column);
						uint4 states = uint4(0u);
						if (px2_behind)
						{
							const uint2 s0 = sampled_T_ar[px2_state_index];
							const uint2 s1 = sampled_T_ar[px2_state_index + 1];
							states = uint4(s0.x, s0.y, s1.x, s1.y);
						}
						for (int ch = 0; ch < 3; ++ch)
						{
							dlp_word[ch] = inside_mask != 0u ? as_type<uint>(dL_dpixels_px2[px2_base + uint(ch) * px2_count + px2_id]) : 0u;
							color_word[ch] = px2_behind ? out_color[px2_base + uint(ch) * px2_count + px2_id] : half2(0.0h);
						}
						for (int m = 0; m < 2; ++m)
						{
							const int k = 2 * p + m;
							const bool live = (inside_mask & (m ? kHighHalfMask : kLowHalfMask)) != 0u;
							const bool behind = live && last[k] > bucket_begin + (1 << bucket_shift);
							const uint2 packed = !behind ? uint2(0u) : (m ? states.zw : states.xy);
							unpackBucketState(packed, T_pix[m], prefix_pix[m]);
							if (!behind)
								T_pix[m] = live ? exit_T[k] : 0.0h;
							behind_mask |= behind ? (m ? kHighHalfMask : kLowHalfMask) : 0u;
						}
						if (p == 0)
						{
							// The bucket's splats, back to front, prepared in place (the conic's c clamped to -(w²)).
							for (int i = 0; i < kCopyPasses; ++i)
							{
								const int s = int(lane) + 32 * i;
								if (s >= bucket_count)
									break;
								const uint g = uint(copy_gid[i]);
								const Mean2DConicOpacity mco = means2D_conic_opacity[g];
								const float4 c = unpackConicOpacity(mco);
								const float w = conicCholesky(c).w;
								BucketSlotData d;
								d.xy = mco.xy;
								d.conic = packed_float3(c.x, c.y, min(c.z, -(w * w)));
								d.gid = int(g);
								d.appearance = rgb_opacity[g];
								bucket_smem[slot_base + uint(s)] = d;
							}
						}
						half end_pix[2];
						for (int m = 0; m < 2; ++m)
						{
							const int k = 2 * p + m;
							const bool live = (inside_mask & (m ? kHighHalfMask : kLowHalfMask)) != 0u;
							end_pix[m] = half(live ? min(last[k] - bucket_begin, 1 << bucket_shift) : 0);
						}
						const half2 T_px2 = half2(T_pix[0], T_pix[1]);
						uint px2_state[6];
						px2_state[1] = as_type<uint>(half2(end_pix[0], end_pix[1]));
						px2_state[2] = as_type<uint>(T_px2);
						half2 dlp_px2[3];
						for (int ch = 0; ch < 3; ++ch)
						{
							px2_state[3 + ch] = dlp_word[ch] & inside_mask;
							dlp_px2[ch] = as_type<half2>(px2_state[3 + ch]);
						}
						const half2 inv_T = h2rcp(T_px2);
						half2 behind_colour[3];
						for (int ch = 0; ch < 3; ++ch)
						{
							const half2 prefix_px2 = half2(prefix_pix[0][ch], prefix_pix[1][ch]);
							const half2 rest = fma(color_word[ch], half2(half(kHalfColorScale)), -prefix_px2);
							if (a.background != 0u)
								behind_colour[ch] = as_type<half2>((as_type<uint>(rest * inv_T) & behind_mask) | (bg[ch] & ~behind_mask));
							else
								behind_colour[ch] = half2Masked(rest * inv_T, behind_mask);
						}
						// pixelGradientDot(behind, dlp, -0.0)
						half2 dot = fma(behind_colour[0], dlp_px2[0], half2(-0.0h));
						dot = fma(behind_colour[1], dlp_px2[1], dot);
						dot = fma(behind_colour[2], dlp_px2[2], dot);
						px2_state[0] = as_type<uint>(dot);
						uint helped[6];
						for (int w = 0; w < 6; ++w)
							helped[w] = simd_shuffle_xor(px2_state[w], ushort(kBucketHalfWarp));
						if (owner)
						{
							rec[p] = as_type<half2>(px2_state[0]);
							live_end[p] = as_type<half2>(px2_state[1]);
							T[p] = as_type<half2>(px2_state[2]);
							rec[p + 2] = as_type<half2>(helped[0]);
							live_end[p + 2] = as_type<half2>(helped[1]);
							T[p + 2] = as_type<half2>(helped[2]);
							for (int ch = 0; ch < 3; ++ch)
							{
								dlp[p][ch] = as_type<half2>(px2_state[3 + ch]);
								dlp[p + 2][ch] = as_type<half2>(helped[3 + ch]);
							}
						}
					}
					simdgroup_barrier(mem_flags::mem_threadgroup);
					if (owner)
					{
						x_pix = float(x);
						y_pix_base = float(y_base);
						slot_index = slot_base;
						j_rel = half2(half(bucket_count));
						cam_id = cam;
					}
					break;
				}
			}
			const uint out = ballot(exhausted);
			if (out == 0xffffffffu)
				return;
			if (out != 0u)
			{
				// The hand-over: the exhausted half takes rows 4-7 of its partner's bucket.
				for (int p = 0; p < kBucketLanePixel2 / 2; ++p)
				{
					const half2 T_px2 = simd_shuffle_xor(T[p + 2], ushort(kBucketHalfWarp));
					const half2 rec_px2 = simd_shuffle_xor(rec[p + 2], ushort(kBucketHalfWarp));
					const half2 end_px2 = simd_shuffle_xor(live_end[p + 2], ushort(kBucketHalfWarp));
					half2 dlp_px2[3];
					for (int ch = 0; ch < 3; ++ch)
						dlp_px2[ch] = simd_shuffle_xor(dlp[p + 2][ch], ushort(kBucketHalfWarp));
					if (exhausted)
					{
						T[p] = T_px2;
						rec[p] = rec_px2;
						live_end[p] = end_px2;
						for (int ch = 0; ch < 3; ++ch)
							dlp[p][ch] = dlp_px2[ch];
					}
					live_end[p + 2] = half2(0.0h);
				}
				const float partner_x = simd_shuffle_xor(x_pix, ushort(kBucketHalfWarp));
				const float partner_y = simd_shuffle_xor(y_pix_base, ushort(kBucketHalfWarp));
				const uint partner_slot = simd_shuffle_xor(slot_index, ushort(kBucketHalfWarp));
				const uint partner_cam = simd_shuffle_xor(cam_id, ushort(kBucketHalfWarp));
				const half2 partner_left = simd_shuffle_xor(j_rel, ushort(kBucketHalfWarp));
				if (exhausted)
				{
					x_pix = partner_x;
					y_pix_base = partner_y + float(BLOCK_Y / 2);
					slot_index = partner_slot;
					cam_id = partner_cam;
					j_rel = partner_left;
				}
			}
		}

		// Both halves walk as many splats as the half with fewer left.
		uint run = simd_min(uint(int(j_rel.x)));
		for (; run != 0u; --run)
		{
			j_rel = j_rel - half2(1.0h);
			const BucketSlotData slot = bucket_smem[slot_index];
			const float3 conic = float3(slot.conic);
			const float dx = slot.xy.x - x_pix;
			const float dy0 = slot.xy.y - y_pix_base;
			const float opacity_exponent = float(slot.appearance.bo.y);
			// conicTerms, powerForwardDifference
			const float tH = conic.x * dx, thb = conic.y, tK = conic.y * dx, tc = conic.z;
			const float Y = fma(tc, dy0, tK);
			const float first_power = fma(dx, tH, fma(dy0, Y + tK, opacity_exponent));
			const float first_difference = fma(-2.0f, Y, tc);
			half2 abs_x0 = half2(0.0h), abs_y0 = half2(0.0h), abs_hb = half2(0.0h), abs_c = half2(0.0h);
			if (kAbsGrad)
			{
				abs_x0 = half2(half(fma(dy0, thb, tH)));
				abs_y0 = half2(half(fma(dy0, tc, tK)));
				abs_hb = half2(half(thb));
				abs_c = half2(half(tc));
			}
			const half r = slot.appearance.rg.x, g = slot.appearance.rg.y, b = slot.appearance.bo.x;
			const half2 color_halves[3] = {half2(r, r), half2(g, g), half2(b, b)};

			half2 grad_color[3] = {half2(0.0h), half2(0.0h), half2(0.0h)};
			half2 w0 = half2(-0.0h), w1 = half2(-0.0h), w2 = half2(-0.0h), s_ax = half2(-0.0h), s_ay = half2(-0.0h);
			uint maxT_hit = 0u;
			for (int P = 0; P < kBucketLanePixel2; ++P)
			{
				// gatePixel2<P>
				float power0, power1;
				if (P == 0)
				{
					power0 = first_power;
					power1 = first_power + first_difference;
				}
				else
				{
					const float n = 2.0f * float(P);
					power0 = fma(n * (n - 1.0f), tc, fma(n, first_difference, first_power));
					power1 = power0 + fma(2.0f * n, tc, first_difference);
				}
				const half2 power_px2 = half2(half(power0), half(power1));
				half2 alpha = h2exp2Approx(power_px2);
				const bool2 live = j_rel < live_end[P];
				const bool2 above = power_px2 >= half2(h_power_min);
				const uint valid = (live.x && above.x ? kLowHalfMask : 0u) | (live.y && above.y ? kHighHalfMask : 0u);
				alpha = half2Masked(alpha, valid);
				if (P != 0 && !simd_any(valid != 0u))
					continue;
				// bucketBlendPixel2
				const half2 h_one = half2(1.0h);
				const half2 h_scale = half2(half(kHalfColorScale));
				const half2 reci = h2rcp(h_one - alpha);
				T[P] = min(h_scale, T[P] * reci);
				const half2 dchannel_dcolor = alpha * T[P];
				for (int ch = 0; ch < 3; ++ch)
					grad_color[ch] = grad_color[ch] + dchannel_dcolor * dlp[P][ch];
				half2 delta = fma(color_halves[0], dlp[P][0], -rec[P]);
				delta = fma(color_halves[1], dlp[P][1], delta);
				delta = fma(color_halves[2], dlp[P][2], delta);
				rec[P] = fma(alpha, delta, rec[P]);
				const half2 d_power = dchannel_dcolor * delta;
				const half2 rows = half2(half(2 * P), half(2 * P + 1));
				const half2 rows_squared = half2(half(4 * P * P), half((2 * P + 1) * (2 * P + 1)));
				w0 = w0 + d_power;
				w1 = fma(rows, d_power, w1);
				w2 = fma(rows_squared, d_power, w2);
				if (kAbsGrad)
				{
					s_ax = fma(abs(d_power), abs(fma(-rows, abs_hb, abs_x0)), s_ax);
					s_ay = fma(abs(d_power), abs(fma(-rows, abs_c, abs_y0)), s_ay);
				}
				if (kStatistics)
				{
					const bool2 hit = T[P] > maxT_gate;
					maxT_hit |= ((hit.x ? kLowHalfMask : 0u) | (hit.y ? kHighHalfMask : 0u)) & valid;
				}
			}

			// bucketReduceGaussian (P3: shuffles over the half's 16 columns instead of tensor-core products)
			const float w0sum = float(w0.x) + float(w0.y);
			const float w1sum = float(w1.x) + float(w1.y);
			const float w2sum = float(w2.x) + float(w2.y);
			const float S0 = halfSum16(w0sum);
			const float Sx = halfSum16(dx * w0sum);
			const float Sxx = halfSum16(dx * dx * w0sum);
			const float R1 = halfSum16(w1sum);
			const float R1x = halfSum16(dx * w1sum);
			const float R2 = halfSum16(w2sum);
			const float cr = halfSum16(float(grad_color[0].x) + float(grad_color[0].y));
			const float cg = halfSum16(float(grad_color[1].x) + float(grad_color[1].y));
			const float cb = halfSum16(float(grad_color[2].x) + float(grad_color[2].y));
			float ax = 0.0f, ay = 0.0f;
			if (kAbsGrad)
			{
				ax = halfSum16(float(s_ax.x) + float(s_ax.y));
				ay = halfSum16(float(s_ay.x) + float(s_ay.y));
			}
			const bool hit_any = kStatistics && ((ballot(maxT_hit != 0u) >> (lane & kBucketHalfWarp)) & 0xffffu) != 0u;
			const float U = fma(dy0, S0, -R1);                  // Σ dp · dy
			const float V = Sx;                                 // Σ dp · dx
			const float mean_x = fma(conic.x, V, conic.y * U);
			const float mean_y = fma(conic.z, U, conic.y * V);
			const float conic_a = Sxx;
			const float conic_b = fma(dy0, Sx, -R1x);           // Σ dp · dx · dy
			const float conic_c = fma(dy0, fma(dy0, S0, -R1) - R1, R2);  // Σ dp · dy²
			const uint gid = uint(slot.gid);
			// bucketReductionLane: column c of the half adds the splat's field c (the record's 8 floats, the opacity,
			// the two abs sums), so the adds go out as one atomic instruction across the half.
			const float s01 = column_bit0 ? mean_y : mean_x;
			const float s23 = column_bit0 ? conic_b : conic_a;
			const float s45 = column_bit0 ? cr : conic_c;
			const float s67 = column_bit0 ? cb : cg;
			const float s89 = column_bit0 ? ax : S0;
			const float s03 = column_bit1 ? s23 : s01;
			const float s47 = column_bit1 ? s67 : s45;
			const float s811 = column_bit1 ? ay : s89;
			const float s07 = column_bit2 ? s47 : s03;
			const float sum = column_bit3 ? s811 : s07;
			device float* target = (column == 8u ? lane_base - cam_id * a.gaussians_per_camera : lane_base) + gid * lane_stride;
			const float scale = column == 8u ? lane_scale * exp2Approx(-opacity_exponent) : lane_scale;
			if (hit_any && column == 0u)
				cov2D_depth[gid * uint(kCov2DDepthFloats) + kCov2DMaxTHit] = 1.0f;
			if (lane_on)
				atomicAddNonZero(target, 0u, sum * scale);
			++slot_index;
		}
	}
}

// zeroVisibleProjectedGradsCUDA + the entropy view counts: clears the records of Gaussians visible in a view and
// counts each view's visible Gaussians; with `reset`, thread 0 clears the other entropy slot (resetEntropyCounts,
// upstream's double-buffered counters).
struct ZeroGradParams { uint B, P, entropy, reset; };

kernel void igs_zero_projected_grads(const device uint* visibility [[buffer(0)]], constant ZeroGradParams& a [[buffer(1)]],
	device float* projected [[buffer(2)]], device float* abs_grads [[buffer(3)]], device float* opacity_grads [[buffer(4)]],
	device atomic_uint* entropy_counts [[buffer(5)]], device atomic_uint* entropy_reset [[buffer(6)]],
	const device uint* pair_overflow [[buffer(7)]],
	uint idx [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
	if (pair_overflow[0] != 0u)
		return;
	if (a.reset != 0u && idx == 0u)
		for (int k = 0; k < kMaxBatchViews; ++k)
			atomic_store_explicit(entropy_reset + k, 0u, memory_order_relaxed);
	const uint words = visibilityWords(a.P);
	bool visible_any = false;
	for (uint cam = 0; cam < a.B; ++cam)
	{
		const uint word = idx / 32u < words ? visibility[cam * words + (idx >> 5)] : 0u;
		if (a.entropy != 0u && lane == 0 && word != 0u && idx < ((a.P + 31u) & ~31u))
			atomic_fetch_add_explicit(entropy_counts + cam, popcount(word), memory_order_relaxed);
		if (idx < a.P && ((word >> (idx & 31u)) & 1u) != 0u)
		{
			const uint splat = cam * a.P + idx;
			// zeroProjectedGradView: the 32-byte record as two float4 stores, the abs pair as one float2.
			device float4* record = reinterpret_cast<device float4*>(projected + splat * uint(kProjectedGradRecordFloats));
			record[0] = float4(0.0f);
			record[1] = float4(0.0f);
			reinterpret_cast<device float2*>(abs_grads)[splat] = float2(0.0f);
			visible_any = true;
		}
	}
	if (visible_any)
		opacity_grads[idx] = 0.0f;
}

kernel void igs_entropy_reciprocals(const device uint* counts [[buffer(0)]], device float* reciprocals [[buffer(1)]],
	const device uint* pair_overflow [[buffer(2)]], uint view [[thread_position_in_grid]])
{
	if (pair_overflow[0] != 0u)
		return;
	const uint count = counts[view];
	reciprocals[view] = count > 0 ? rcpApprox(float(count)) : 0.0f;
}
