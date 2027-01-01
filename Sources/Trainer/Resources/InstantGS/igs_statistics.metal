// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Frequency statistics and probes of the InstantGS port: training/densification/statistics_kernels.cu and
// statistics_kernels.h of InstantGS (Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won). For each
// Gaussian visible in a frequency-statistics view, with opacity above the threshold, hit in front of the
// transmittance gate and with a screen-space gradient above the threshold, the projected axis lengths are
// compared with the local inverse wavelength (the structure-tensor map) at a random point of its footprint:
// the ratio η sets the split grid and counts high / low views. With probes, a 3×3×3 lattice at ±probe_radius
// scale along the Gaussian's axes counts per cell the views where η is high there and sums the image loss
// gradient; as upstream, groups of 8 lanes of a simdgroup share one Gaussian's 27 cells.

constant constexpr int kFreqMaxViews = 4;
constant constexpr int kSplitKMax = 0xffff;
constant constexpr int kFreqProbeAxisCells = 3;
constant constexpr int kFreqProbePlaneCells = kFreqProbeAxisCells * kFreqProbeAxisCells;
constant constexpr int kProbeCells = kFreqProbePlaneCells * kFreqProbeAxisCells;
constant constexpr int kFreqGroup = 8;
constant constexpr int kFreqRotationFloats = 9, kFreqGeometryFloats = kFreqRotationFloats + 3;
constant constexpr int kFreqThreads = 128;
constant constexpr int kFreqPids = (kProbeCells + kFreqGroup - 1) / kFreqGroup;
static_assert(kFreqPids * 4 * 2 <= 32, "probe count fields fit one word");

// FreqStats: camera counts and the split grid shape, three int32 words per Gaussian.
struct FreqStats { ushort accum_view_count, eta_high_count, eta_low_count; ushort split_k[3]; };
struct ProbeCount { ushort seen, high; };

inline int probeCellX(int index) { return index / kFreqProbePlaneCells; }
inline int probeCellY(int index) { return (index / kFreqProbeAxisCells) % kFreqProbeAxisCells; }
inline int probeCellZ(int index) { return index % kFreqProbeAxisCells; }

// FreqStatsArgs without its pointers: FreqCameraArgs scalars and FreqCameraTerms of up to four views.
struct FreqStatsParams
{
	int n_points;
	float freq_opacity_threshold;
	float freq_grad_threshold2;
	float probe_radius;
	float eta_high_threshold;
	float eta_low_threshold;
	uint seed_hash0[kFreqMaxViews], seed_hash1[kFreqMaxViews];
	int st_H[kFreqMaxViews], st_W[kFreqMaxViews];
	float R_view[kFreqMaxViews][9];
	float cx[kFreqMaxViews], cy[kFreqMaxViews];
	float limx[kFreqMaxViews], limy[kFreqMaxViews];
	float fx[kFreqMaxViews], fy[kFreqMaxViews];
	float inv_fx[kFreqMaxViews], inv_fy[kFreqMaxViews];
	float grad_scale[kFreqMaxViews];
};

// __float2int_rz: truncation, NaN → 0, saturating.
inline int float2IntRz(float x)
{
	if (isnan(x))
		return 0;
	if (x >= 2147483648.0f)
		return 2147483647;
	if (x < -2147483648.0f)
		return -2147483647 - 1;
	return int(x);
}

inline float2 hashNormal2(uint seed_hash0, uint seed_hash1, uint idx)
{
	const uint h1 = pcgHash(idx ^ seed_hash0);
	const uint h2 = pcgHash(idx ^ seed_hash1);
	const float u1 = 1.0f - hashUniform(h1);
	const float u2 = hashUniform(h2);
	const float r = sqrtApprox(-2.0f * logApprox(u1));
	float cos_a;
	const float sin_a = fast::sincos(6.2831853071795864f * u2, cos_a);
	return float2(r * cos_a, r * sin_a);
}

inline void freqViewRotation(constant float* R_view, thread const float* Rl, thread float* Rt)
{
	for (int i = 0; i < 3; ++i)
		for (int j = 0; j < 3; ++j)
			Rt[i * 3 + j] = R_view[i * 3 + 0] * Rl[j] + R_view[i * 3 + 1] * Rl[3 + j] + R_view[i * 3 + 2] * Rl[6 + j];
}

// viewRotationSharedRl: the Gaussian's rotation from the threadgroup's geometry columns.
inline void freqViewRotationShared(constant float* R_view, const threadgroup float* geometry, int col, thread float* Rt)
{
	float Rl[9];
	for (int j = 0; j < 9; ++j)
		Rl[j] = geometry[j * kFreqThreads + col];
	freqViewRotation(R_view, Rl, Rt);
}

// sampleFrequency: zero-padded bilinear sample of the fp16 map + 1e-5.
inline float sampleFrequency(const device half* st_map, int st_H, int st_W, float px, float py)
{
	float frequency = 0.f;
	const float fx0 = floor(px), fy0 = floor(py);
	const int x0 = int(fx0), y0 = int(fy0);
	const float wx1 = px - fx0, wy1 = py - fy0;
	for (int dy = 0; dy <= 1; dy++)
	{
		const int yy = y0 + dy;
		if (yy < 0 || yy >= st_H) continue;
		const float wy = dy ? wy1 : 1.f - wy1;
		for (int dx = 0; dx <= 1; dx++)
		{
			const int xx = x0 + dx;
			if (xx < 0 || xx >= st_W) continue;
			const float w = wy * (dx ? wx1 : 1.f - wx1);
			frequency += w * float(st_map[size_t(yy) * size_t(st_W) + size_t(xx)]);
		}
	}
	const float kSampleOffset = 1e-5f;
	return frequency + kSampleOffset;
}

inline float projectedAxisLengthSq(thread const float* Rt, thread const float* scale, int j, float J00, float J02,
	float J11, float J12)
{
	const float axx = Rt[0 * 3 + j] * scale[j];
	const float axy = Rt[1 * 3 + j] * scale[j];
	const float axz = Rt[2 * 3 + j] * scale[j];
	const float u = J00 * axx + J02 * axz;
	const float v = J11 * axy + J12 * axz;
	const float kSquaredLengthOffset = 1e-8f;
	return u * u + v * v + kSquaredLengthOffset;
}

inline bool activeGaussian(const device float* c, float op, const device float* dL_dmean2D_conic_color, int idx,
	float freq_opacity_threshold, float freq_grad_threshold2)
{
	if (!(c[kCov2DMaxTHit] != 0.0f && op > freq_opacity_threshold))
		return false;
	const float x = dL_dmean2D_conic_color[idx * kProjectedGradRecordFloats];
	const float y = dL_dmean2D_conic_color[idx * kProjectedGradRecordFloats + 1];
	return x * x + y * y > freq_grad_threshold2;
}

inline void projectionJacobian(float x_z, float y_z, float inv_z, float fx, float fy, float limx, float limy,
	thread float& J00, thread float& J02, thread float& J11, thread float& J12)
{
	J00 = fx * inv_z;
	J02 = -J00 * min(limx, max(-limx, x_z));
	J11 = fy * inv_z;
	J12 = -J11 * min(limy, max(-limy, y_z));
}

inline void accumulateFreqCamera(int idx, const device float* c, float2 mean2D, thread const float* Rl,
	thread const float* scale, constant FreqStatsParams& a, const device half* st_map, int cam, thread FreqStats& stats)
{
	const float cov_xx = c[0], cov_xy = c[1], cov_yy = c[2];
	const float mx = mean2D.x, my = mean2D.y, depth = c[3];

	const float fx = a.fx[cam], fy = a.fy[cam];
	const float2 eps = hashNormal2(a.seed_hash0[cam], a.seed_hash1[cam], uint(idx));
	const float kMinimumPivot = 1e-6f;
	const float L11 = sqrtApprox(max(cov_xx, kMinimumPivot));
	const float L21 = divApprox(cov_xy, L11);
	const float L22 = sqrtApprox(max(cov_yy - L21 * L21, kMinimumPivot));
	const float sx = L11 * eps.x + mx;
	const float sy = my + (L21 * eps.x + L22 * eps.y);

	const float inv_wavelength_min = sampleFrequency(st_map, a.st_H[cam], a.st_W[cam], sx, sy);

	float J00, J02, J11, J12;
	projectionJacobian((mx - a.cx[cam]) * a.inv_fx[cam], (my - a.cy[cam]) * a.inv_fy[cam], rcpApprox(depth), fx, fy,
		a.limx[cam], a.limy[cam], J00, J02, J11, J12);
	float Rt[9];
	freqViewRotation(a.R_view[cam], Rl, Rt);

	float a2[3];
	for (int j = 0; j < 3; j++)
		a2[j] = projectedAxisLengthSq(Rt, scale, j, J00, J02, J11, J12);

	++stats.accum_view_count;
	for (int j = 0; j < 3; j++)
	{
		const float eta = sqrtApprox(a2[j]) * inv_wavelength_min;
		const int k = float2IntRz(ceil(sqrtApprox(max(eta, 1.0f))));
		stats.split_k[j] = ushort(max(int(stats.split_k[j]), min(k, kSplitKMax)));
	}

	const float eta_max = sqrtApprox(max(a2[0], max(a2[1], a2[2]))) * inv_wavelength_min;
	if (eta_max > a.eta_high_threshold)
		++stats.eta_high_count;
	else if (eta_max <= a.eta_low_threshold)
		++stats.eta_low_count;
}

// imageGradMagnitude: zero-padded bilinear Σ|dL/dpixel| over the channels; a row pair shares one fp16x2 word.
inline float imageGradMagnitude(const device half2* dL_dpixels_px2, int ig_W, int ig_H, float px, float py)
{
	const int px2_rows = int(pixel2Rows(uint(ig_H)));
	const bool one_px2 = (int(floor(py)) & 1) == 0;
	half2 px2[2][3];
	float grad_mag = 0.0f;
	const float fx0 = floor(px), fy0 = floor(py);
	const int x0 = int(fx0), y0 = int(fy0);
	const float wx1 = px - fx0, wy1 = py - fy0;
	for (int dy = 0; dy <= 1; dy++)
	{
		const int yy = y0 + dy;
		if (yy < 0 || yy >= ig_H) continue;
		const float wy = dy ? wy1 : 1.f - wy1;
		for (int dx = 0; dx <= 1; dx++)
		{
			const int xx = x0 + dx;
			if (xx < 0 || xx >= ig_W) continue;
			const float w = wy * (dx ? wx1 : 1.f - wx1);
			for (int ch = 0; ch < 3; ++ch)
			{
				if (dy == 0 || !one_px2)
					px2[dx][ch] = dL_dpixels_px2[(ch * px2_rows + (yy >> 1)) * ig_W + xx];
				const half g = (yy & 1) ? px2[dx][ch].y : px2[dx][ch].x;
				grad_mag += w * fabs(float(g));
			}
		}
	}
	return grad_mag;
}

inline void updateProbeStats(int probe_slot, int lane, uint counts, thread const float* lossgrad,
	device ProbeCount* probe_count, device float* probe_lossgrad_sum)
{
	ProbeCount c[kFreqPids];
	for (int k = 0; k < kFreqPids; ++k)
		if (((counts >> (4 * k)) & 0xfu) != 0u)
			c[k] = probe_count[probe_slot * kProbeCells + lane + kFreqGroup * k];
	for (int k = 0; k < kFreqPids; ++k)
	{
		const uint n_seen = (counts >> (4 * k)) & 0xfu;
		if (n_seen != 0u)
		{
			c[k].seen += ushort(n_seen);
			c[k].high += ushort((counts >> (16 + 4 * k)) & 0xfu);
			probe_count[probe_slot * kProbeCells + lane + kFreqGroup * k] = c[k];
			probe_lossgrad_sum[probe_slot * kProbeCells + lane + kFreqGroup * k] = lossgrad[k];
		}
	}
}

template <int B>
inline void accumulateProbeCameras(int idx, uint active_bits, int lane, int col, int n_points,
	const device float* cov2D_depth, const device Mean2DConicOpacity* means2D_conic_opacity,
	const threadgroup float* shared_geometry, constant FreqStatsParams& a, thread const device half* const* st_maps,
	thread const device half2* const* grads, device ProbeCount* probe_count, device float* probe_lossgrad_sum,
	const device int* probe_slots)
{
	static_assert(B <= 15, "a count field holds at most 15");
	const int probe_slot = probe_slots[idx];
	const float scale[3] = {shared_geometry[kFreqRotationFloats * kFreqThreads + col],
		shared_geometry[(kFreqRotationFloats + 1) * kFreqThreads + col],
		shared_geometry[(kFreqRotationFloats + 2) * kFreqThreads + col]};
	float lossgrad[kFreqPids] = {};
	uint counts = 0u;
	for (int c = 0; c < B; ++c)
	{
		if (!((active_bits >> c) & 1u))
			continue;
		const size_t splat = size_t(c) * size_t(n_points) + size_t(idx);
		const float2 mean2D = means2D_conic_opacity[splat].xy;
		const float mx = mean2D.x, my = mean2D.y, depth = cov2D_depth[splat * kCov2DDepthFloats + kViewDepth];
		float Rt[9];
		freqViewRotationShared(a.R_view[c], shared_geometry, col, Rt);
		const device half* st_map = st_maps[c];
		const int st_H = a.st_H[c], st_W = a.st_W[c];
		const float fx = a.fx[c], fy = a.fy[c];
		const device half2* dL_dpixels_px2 = grads[c];
		const float cx = a.cx[c], cy = a.cy[c];
		const float limx = a.limx[c], limy = a.limy[c];
		const float vec_x = (mx - cx) * (depth * a.inv_fx[c]);
		const float vec_y = (my - cy) * (depth * a.inv_fy[c]);
		const float grad_scale = a.grad_scale[c];

		for (int k = 0; k < kFreqPids; ++k)
		{
			const int pid = lane + kFreqGroup * k;
			if (pid >= kProbeCells)
				continue;
			const int gx = probeCellX(pid) - 1;
			const int gy = probeCellY(pid) - 1;
			const int gz = probeCellZ(pid) - 1;
			const float lx = float(gx) * a.probe_radius * scale[0];
			const float ly = float(gy) * a.probe_radius * scale[1];
			const float lz = float(gz) * a.probe_radius * scale[2];
			const float pcx = vec_x + (Rt[0] * lx + Rt[1] * ly + Rt[2] * lz);
			const float pcy = vec_y + (Rt[3] * lx + Rt[4] * ly + Rt[5] * lz);
			const float pcz = depth + (Rt[6] * lx + Rt[7] * ly + Rt[8] * lz);
			if (!(pcz > kNearPlane))
				continue;
			const float inv_pcz = rcpApprox(pcz);
			const float pcx_z = pcx * inv_pcz, pcy_z = pcy * inv_pcz;
			const float sxp = fx * pcx_z + cx;
			const float syp = fy * pcy_z + cy;
			if (sxp < 0.0f || sxp >= float(st_W) || syp < 0.0f || syp >= float(st_H))
				continue;

			const float inv_pwavelength_min = sampleFrequency(st_map, st_H, st_W, sxp, syp);
			float pJ00, pJ02, pJ11, pJ12;
			projectionJacobian(pcx_z, pcy_z, inv_pcz, fx, fy, limx, limy, pJ00, pJ02, pJ11, pJ12);
			float a_max = 0.0f;
			for (int j = 0; j < 3; ++j)
				a_max = max(a_max, projectedAxisLengthSq(Rt, scale, j, pJ00, pJ02, pJ11, pJ12));
			const float p_eta_max = sqrtApprox(a_max) * inv_pwavelength_min;

			const int out = probe_slot * kProbeCells + pid;
			if (((counts >> (4 * k)) & 0xfu) == 0u)
				lossgrad[k] = probe_lossgrad_sum[out];
			counts += 1u << (4 * k);
			if (p_eta_max > a.eta_high_threshold)
				counts += 1u << (16 + 4 * k);
			const float grad_mag = imageGradMagnitude(dL_dpixels_px2, st_W, st_H, sxp, syp);
			lossgrad[k] += grad_mag * grad_scale;
		}
	}
	updateProbeStats(probe_slot, lane, counts, lossgrad, probe_count, probe_lossgrad_sum);
}

#define IGS_FREQ_ARGS \
	const device uint* visibility_filter_bits [[buffer(0)]], const device float* cov2D_depth [[buffer(1)]], \
	const device Mean2DConicOpacity* means2D_conic_opacity [[buffer(2)]], const device float* opacity_raw [[buffer(3)]], \
	const device float* scaling_raw [[buffer(4)]], const device float4* rotation_raw [[buffer(5)]], \
	const device float* dL_dmean2D_conic_color [[buffer(6)]], \
	const device half* st_map0 [[buffer(7)]], const device half* st_map1 [[buffer(8)]], \
	const device half* st_map2 [[buffer(9)]], const device half* st_map3 [[buffer(10)]], \
	const device half2* grad0 [[buffer(11)]], const device half2* grad1 [[buffer(12)]], \
	const device half2* grad2 [[buffer(13)]], const device half2* grad3 [[buffer(14)]], \
	device FreqStats* freq_stats [[buffer(15)]], device ProbeCount* probe_count [[buffer(16)]], \
	device float* probe_lossgrad_sum [[buffer(17)]], const device int* probe_slot [[buffer(18)]], \
	const device uint* pair_overflow [[buffer(19)]], constant FreqStatsParams& a [[buffer(20)]], \
	uint gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
	uint warp_lane_u [[thread_index_in_simdgroup]]

// updateFreqStatsCUDA<B, PROBE>: 128 threads per threadgroup, one Gaussian per thread; then, with probes,
// groups of 8 lanes take the simdgroup's active Gaussians four at a time. GROUPED = false (a parity-test variant)
// walks the eight lanes' cells of its own Gaussian in one thread instead, which writes the same values.
template <int B, bool PROBE, bool GROUPED = true>
kernel void igs_update_freq_stats(IGS_FREQ_ARGS)
{
	static_assert(B >= 1 && B <= kFreqMaxViews, "1..kFreqMaxViews cameras");
	if (pair_overflow[0] != 0u)
		return;
	threadgroup float shared_geometry[(PROBE ? kFreqGeometryFloats : 1) * kFreqThreads];
	const device half* st_maps[kFreqMaxViews] = {st_map0, st_map1, st_map2, st_map3};
	const device half2* grads[kFreqMaxViews] = {grad0, grad1, grad2, grad3};
	const int idx = int(gid);
	uint active_bits = 0u;
	if (idx < a.n_points)
	{
		const int words = int(visibilityWords(uint(a.n_points)));
		uint visible_views = 0u;
		for (int c = 0; c < B; ++c)
			visible_views |= uint(gaussianVisible(visibility_filter_bits + c * words, uint(idx))) << c;
		if (visible_views != 0u)
		{
			const float op = sigmoidApprox(opacity_raw[idx]);
			float Rl[9], scale[3];
			FreqStats stats;
			bool geometry_loaded = false;
			for (int c = 0; c < B; ++c)
			{
				if (!viewVisible(visible_views, c))
					continue;
				const size_t splat = size_t(c) * size_t(a.n_points) + size_t(idx);
				const device float* cc = cov2D_depth + splat * kCov2DDepthFloats;
				if (!activeGaussian(cc, op, dL_dmean2D_conic_color + size_t(c) * size_t(a.n_points) * kProjectedGradRecordFloats,
						idx, a.freq_opacity_threshold, a.freq_grad_threshold2))
					continue;
				if (!geometry_loaded)
				{
					quatToRotationRowMajor(rotation_raw[idx], Rl);
					const float3 s = activateScale(float3(scaling_raw[idx * 3], scaling_raw[idx * 3 + 1], scaling_raw[idx * 3 + 2]));
					scale[0] = s.x;
					scale[1] = s.y;
					scale[2] = s.z;
					stats = freq_stats[idx];
					geometry_loaded = true;
				}
				accumulateFreqCamera(idx, cc, means2D_conic_opacity[splat].xy, Rl, scale, a, st_maps[c], c, stats);
				active_bits |= 1u << c;
			}
			if (geometry_loaded)
			{
				freq_stats[idx] = stats;
				if (PROBE)
				{
					for (int j = 0; j < kFreqRotationFloats; ++j)
						shared_geometry[j * kFreqThreads + int(tid)] = Rl[j];
					for (int j = 0; j < 3; ++j)
						shared_geometry[(kFreqRotationFloats + j) * kFreqThreads + int(tid)] = scale[j];
				}
			}
		}
	}
	if (!PROBE)
		return;
	if (!GROUPED)
	{
		if (active_bits != 0u)
			for (int lane = 0; lane < kFreqGroup; ++lane)
				accumulateProbeCameras<B>(idx, active_bits, lane, int(tid), a.n_points, cov2D_depth, means2D_conic_opacity,
					shared_geometry, a, st_maps, grads, probe_count, probe_lossgrad_sum, probe_slot);
		return;
	}
	simdgroup_barrier(mem_flags::mem_threadgroup);
	uint rest = ballot(active_bits != 0u);
	const int warp_lane = int(warp_lane_u);
	const int group = warp_lane / kFreqGroup;
	const int lane = warp_lane & (kFreqGroup - 1);
	const int warp_first_gaussian = idx - warp_lane;
	const int warp_first_column = int(tid) - warp_lane;
	while (rest != 0u)
	{
		uint mine = rest;
		for (int g = 0; g < 32 / kFreqGroup - 1; ++g)
			if (g < group)
				mine &= mine - 1u;
		const int src = mine != 0u ? int(ctz(mine)) : 0;
		const uint bits = simd_shuffle(active_bits, ushort(src));
		for (int g = 0; g < 32 / kFreqGroup; ++g)
			rest &= rest - 1u;
		if (mine != 0u)
			accumulateProbeCameras<B>(warp_first_gaussian + src, bits, lane, warp_first_column + src, a.n_points,
				cov2D_depth, means2D_conic_opacity, shared_geometry, a, st_maps, grads, probe_count, probe_lossgrad_sum,
				probe_slot);
	}
}

template [[host_name("igs_update_freq_stats_b1")]] kernel void igs_update_freq_stats<1, false>(IGS_FREQ_ARGS);
template [[host_name("igs_update_freq_stats_b2")]] kernel void igs_update_freq_stats<2, false>(IGS_FREQ_ARGS);
template [[host_name("igs_update_freq_stats_b3")]] kernel void igs_update_freq_stats<3, false>(IGS_FREQ_ARGS);
template [[host_name("igs_update_freq_stats_b4")]] kernel void igs_update_freq_stats<4, false>(IGS_FREQ_ARGS);
template [[host_name("igs_update_freq_stats_b1_probe")]] kernel void igs_update_freq_stats<1, true>(IGS_FREQ_ARGS);
template [[host_name("igs_update_freq_stats_b2_probe")]] kernel void igs_update_freq_stats<2, true>(IGS_FREQ_ARGS);
template [[host_name("igs_update_freq_stats_b3_probe")]] kernel void igs_update_freq_stats<3, true>(IGS_FREQ_ARGS);
template [[host_name("igs_update_freq_stats_b4_probe")]] kernel void igs_update_freq_stats<4, true>(IGS_FREQ_ARGS);
template [[host_name("igs_update_freq_stats_b4_probe_serial")]] kernel void igs_update_freq_stats<4, true, false>(IGS_FREQ_ARGS);
