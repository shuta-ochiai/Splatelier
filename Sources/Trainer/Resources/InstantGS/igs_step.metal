// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Per-Gaussian backward and the fused Adam step of the InstantGS port: rasterizer/backward_step.cu
// (preprocessAndStepCUDA) and training/adam.cuh of InstantGS (Apache-2.0, Copyright 2026 Jongyoon Kim and
// Jungdam Won). One thread per Gaussian; a SIMD group is one 32-Gaussian block, whose fp8 (e4m3) Adam moments
// and int8 SH values share per-component power-of-two exponents, re-derived from the block's maxima on every
// update, with hash-based stochastic rounding of the second-moment roots and the SH values. The appearance
// Adam (DC and SH rest) shares one second moment over RGB: v = β₂v + (1 - β₂)/3·(g_r² + g_g² + g_b²).

constant constexpr uint kAdamStreamShRoot = 0;
constant constexpr uint kAdamRgbStreamStride = 3;
constant constexpr uint kAdamStreamShRest = 128;
constant constexpr uint kAdamStreamXyz = 64;
constant constexpr uint kAdamStreamDc = 72;
constant constexpr uint kAdamStreamOpacity = 80;
constant constexpr uint kAdamStreamScale = 88;
constant constexpr uint kAdamStreamRotation = 96;
constant constexpr uint kStepThreads = 128;
constant constexpr int kMomentStartStepShift = 17;

// App variant (not upstream): gradients w.r.t. the raw xyz, scale, rotation and opacity from a loss outside the
// rasterizer (InstantGSTrainingHooks.parameterGradients: 12 floats per Gaussian, xyz 0-2, scale 3-5, rotation 6-9,
// opacity 10), added to the step's own before the Adam update. Undefined (the default specialisation): upstream's
// kernel.
constant bool kExtraGradientsValue [[function_constant(6)]];
constant bool kExtraGradients = is_function_constant_defined(kExtraGradientsValue) && kExtraGradientsValue;
constant constexpr uint kExtraGradientFloats = 12;

struct StepParams
{
	uint B, P;
	int degree;
	uint sparse;
	uint has_stats;
	uint has_ema;
	uint W, H;
	float opacity_raw_lr;
	float entropy_weight;
	float entropy_probability_cutoff;
	float normalized_penalty_limit;
	float xyz_step, dc_step, opacity_step, scale_step, rotation_step, sh_step;
	float scale_reg_raw_lr, scale_reg_coefficient;
	float beta1, beta2, eps;
	float inv_bias_correction2_sqrt;
	uint adam_step;
	float ema_weight;
	ViewIntrinsics intrinsics[kMaxBatchViews];
};

inline float warpMaxNonNegative(float v) { return simd_max(v); }
inline float warpMaxAbsLive(float v, bool live) { return simd_max(live ? fabs(v) : 0.0f); }

inline void storeParamIfChanged(device float& param, float old, float x)
{
	if (as_type<uint>(x) != as_type<uint>(old))
		param = x;
}

inline float applyPenalty(float raw, float raw_lr, float gradient, float inv_denominator, float limit)
{
	return raw - raw_lr * clamp(gradient * inv_denominator, -limit, limit);
}

// ---- main Adam groups (xyz, opacity, scale, rotation) ----------------------------------------------

template <int COMPONENTS, bool SCALE_DAR>
inline void mainAdamStepWarpGaussians(constant StepParams& step, device float* param, device ushort* moments,
	device char* exponents, uint gaussian, uint gaussian_count, threadgroup const float* scratch, float register_gradient,
	uint update_mask, float step_size, uint stream, float opacity_entropy, device half* tail_residual, uint lane)
{
	if (update_mask == 0u)
		return;
	const uint warp_first_gaussian = gaussian - lane;
	const int elements = min(32, max(0, int(gaussian_count) - int(warp_first_gaussian))) * COMPONENTS;
	const uint2 record = loadGroupExponents(exponents, warp_first_gaussian);
	bool live[COMPONENTS];
	bool update[COMPONENTS];
	ushort old_word[COMPONENTS];
	float old_param[COMPONENTS];
	float moment1[COMPONENTS];
	float root[COMPONENTS];
	for (int round = 0; round < COMPONENTS; ++round)
	{
		const int linear = int(lane) + round * 32;
		live[round] = linear < elements;
		const int source_lane = live[round] ? linear / COMPONENTS : 0;
		update[round] = live[round] && ((update_mask >> uint(source_lane)) & 1u) != 0u;
		old_word[round] = 0;
		old_param[round] = 0.0f;
		if (live[round])
		{
			const uint index = warp_first_gaussian * uint(COMPONENTS) + uint(linear);
			old_word[round] = moments[index];
			if (update[round])
				old_param[round] = param[index];
		}
	}
	for (int round = 0; round < COMPONENTS; ++round)
	{
		const int linear = int(lane) + round * 32;
		mainDequantize(old_word[round], record, linear % COMPONENTS, moment1[round], root[round]);
		if (update[round])
		{
			const float g = scratch != nullptr ? scratch[linear] : register_gradient;
			moment1[round] = fma(1.0f - step.beta1, g, moment1[round] * step.beta1);
			const float moment2 = root[round] * root[round];
			root[round] = sqrtApprox(fma(1.0f - step.beta2, g * g, moment2 * step.beta2));
			const uint index = warp_first_gaussian * uint(COMPONENTS) + uint(linear);
			// adamStepParam
			const float inv_denominator = rcpApprox(fma(root[round], step.inv_bias_correction2_sqrt, step.eps));
			const float old_raw = old_param[round];
			float new_raw = old_raw - (step_size * moment1[round]) * inv_denominator;
			if (SCALE_DAR && step.scale_reg_coefficient != 0.0f)
				new_raw = applyPenalty(new_raw, step.scale_reg_raw_lr, step.scale_reg_coefficient * expApprox(old_raw),
					inv_denominator, step.normalized_penalty_limit);
			if (opacity_entropy != 0.0f)
				new_raw = applyPenalty(new_raw, step.opacity_raw_lr, opacity_entropy, inv_denominator,
					step.normalized_penalty_limit);
			storeParamIfChanged(param[index], old_raw, new_raw);
			if (tail_residual != nullptr)
			{
				// updateEma: residual += -delta * weight (fp16)
				const float value = fma(-(new_raw - old_raw), step.ema_weight, float(tail_residual[index]));
				tail_residual[index] = half(value);
			}
		}
	}
	// adamQuantizeAndStore
	float m1_max[4] = {0, 0, 0, 0};
	float root_max[4] = {0, 0, 0, 0};
	for (int round = 0; round < COMPONENTS; ++round)
	{
		const int component = (int(lane) + round * 32) % COMPONENTS;
		for (int k = 0; k < COMPONENTS; ++k)
			if (live[round] && k == component)
			{
				m1_max[k] = max(m1_max[k], fabs(moment1[round]));
				root_max[k] = max(root_max[k], root[round]);
			}
	}
	int m1_exponents[4] = {0, 0, 0, 0};
	int root_exponents[4] = {0, 0, 0, 0};
	for (int k = 0; k < COMPONENTS; ++k)
	{
		m1_exponents[k] = e4m3BlockExponent(warpMaxNonNegative(m1_max[k]));
		root_exponents[k] = e4m3BlockExponent(warpMaxNonNegative(root_max[k]));
	}
	for (int round = 0; round < COMPONENTS; ++round)
	{
		if (!live[round])
			continue;
		const int linear = int(lane) + round * 32;
		const int component = linear % COMPONENTS;
		const int m1_exponent = m1_exponents[component];
		const int root_exponent = root_exponents[component];
		const uint root_code = roundStochasticCode(root[round] * e4m3Pow2(-root_exponent),
			roundingUniform(step.adam_step, stream + uint(component), warp_first_gaussian + uint(linear / COMPONENTS)));
		const ushort word = mainQuantize(moment1[round], m1_exponent, root_code);
		if (word != old_word[round])
			moments[warp_first_gaussian * uint(COMPONENTS) + uint(linear)] = word;
	}
	const uint2 next = uint2(e4m3PackExponents(m1_exponents[0], m1_exponents[1], m1_exponents[2], m1_exponents[3]),
		e4m3PackExponents(root_exponents[0], root_exponents[1], root_exponents[2], root_exponents[3]));
	if (lane == 0 && (next.x != record.x || next.y != record.y))
		*reinterpret_cast<device uint2*>(exponents + recordOffset(warp_first_gaussian)) = next;
}

// ---- appearance Adam (shared second moment over RGB) ----------------------------------------------

inline uint shStateRowOffset(uint row, uint gaussian) { return recordRowOffset(kShStateRows, row, gaussian); }
inline uint shStateExponentWordOffset(uint gaussian) { return recordRowOffset(kShStateExponentRows, 0, gaussian) / 4u; }

inline uint sharedSecondMomentStep(device float* param, device uint* word_address, uint word, uint exponents,
	thread const float* gradients, bool live, bool update, float beta1, float beta2, float moment2_weight, float eps,
	float step_size, float inv_bias_correction2_sqrt, uint step, uint gaussian, uint stream, thread float* delta)
{
	float old_value[4];
	dequantizeWord(word, exponents, old_value);
	const float square_sum = fma(gradients[2], gradients[2], fma(gradients[1], gradients[1], gradients[0] * gradients[0]));
	const float root = update ? sqrtApprox(fma(moment2_weight, square_sum, (old_value[3] * old_value[3]) * beta2))
		: old_value[3];
	const float inv_denominator = rcpApprox(fma(root, inv_bias_correction2_sqrt, eps));
	const int root_exponent = e4m3BlockExponent(warpMaxAbsLive(root, live));
	const uint root_code = roundStochasticCode(root * e4m3Pow2(-root_exponent),
		roundingUniform(step, stream, gaussian));
	float scaled_m1[3];
	int m1_exponent[3];
	for (int k = 0; k < 3; ++k)
	{
		const float next_m1 = fma(1.0f - beta1, gradients[k], old_value[k] * beta1);
		delta[k] = update ? (step_size * next_m1) * inv_denominator : 0.0f;
		if (param != nullptr && live && update)
		{
			const float old_param = param[k];
			storeParamIfChanged(param[k], old_param, old_param - delta[k]);
		}
		const float stored = update ? next_m1 : old_value[k];
		m1_exponent[k] = e4m3BlockExponent(warpMaxAbsLive(stored, live));
		scaled_m1[k] = stored * e4m3Pow2(-m1_exponent[k]);
	}
	const uint next_word = quantizeAppearanceWord(scaled_m1, root_code);
	if (live && next_word != word)
		*word_address = next_word;
	return e4m3PackExponents(m1_exponent[0], m1_exponent[1], m1_exponent[2], root_exponent);
}

inline float moment2Weight(float beta2) { return (1.0f - beta2) * (1.0f / 3.0f); }

// ---- covariance backward (computeCov2DBackward) ---------------------------------------------------

inline float inverseDiagonalNumerator(float opposite_diag, float mixed, float determinant_residual, float direct_grad,
	float off_diag_grad, float opposite_grad)
{
	const float direct = -opposite_diag * opposite_diag * direct_grad;
	const float coupling = mixed * off_diag_grad;
	return (direct + coupling) + determinant_residual * opposite_grad;
}

inline float3 computeCov2DBackward(float3 mean, float3 scale, Mat3 R, ViewIntrinsics intrinsics, const thread float* view,
	float3 dL_dconic, float2 grad2d, thread Mat3& grad_scaled_rotation)
{
	const float h_x = intrinsics.focal_x, h_y = intrinsics.focal_y;
	const float limx = intrinsics.limx, limy = intrinsics.limy;
	const float3 mean_view = transformPoint4x3(mean, view);
	const float inv_tz = rcpApprox(mean_view.z);
	const float2 ratios = perspectiveRatios(mean_view, inv_tz);
	const float3 t = clampCovarianceMean(ratios, mean_view.z, intrinsics);
	const float x_grad_mul = (ratios.x < -limx || ratios.x > limx) ? 0.0f : 1.0f;
	const float y_grad_mul = (ratios.y < -limy || ratios.y > limy) ? 0.0f : 1.0f;
	const ProjectedCov pc = projectCov(t, inv_tz, intrinsics, scale, R, view);
	const float3 T0 = pc.T0, T1 = pc.T1;
	const float3 cov = projectedCovEntries(pc);
	const float a = cov.x + kFilterVariance;
	const float b = cov.y;
	const float c = cov.z + kFilterVariance;
	const float denom = a * c - b * b;
	const float kInverseRegularizer = 0.0000001f;
	const float denom2inv = rcpApprox((denom * denom) + kInverseRegularizer);
	float dL_da = 0.0f, dL_db = 0.0f, dL_dc = 0.0f;
	if (denom2inv != 0.0f)
	{
		const float determinant_residual = denom - a * c;
		dL_da = denom2inv * inverseDiagonalNumerator(c, 2 * b * c, determinant_residual, dL_dconic.x, dL_dconic.y, dL_dconic.z);
		dL_dc = denom2inv * inverseDiagonalNumerator(a, 2 * a * b, determinant_residual, dL_dconic.z, dL_dconic.y, dL_dconic.x);
		const float cross_from_x = b * c * dL_dconic.x;
		const float cross_from_z = a * b * dL_dconic.z;
		const float cross_from_y = (denom + 2 * b * b) * dL_dconic.y;
		dL_db = (denom2inv * 2) * ((cross_from_x - cross_from_y) + cross_from_z);
	}
	const float3 dL_du0 = (2.0f * dL_da) * pc.u0 + dL_db * pc.u1;
	const float3 dL_du1 = (2.0f * dL_dc) * pc.u1 + dL_db * pc.u0;
	for (int k = 0; k < 3; ++k)
	{
		grad_scaled_rotation.c[k] += dL_du0 * T0[k];
		grad_scaled_rotation.c[k] += dL_du1 * T1[k];
	}
	const float3 depth_axis = projectAxis(scale, R, float3(view[2], view[6], view[10]));
	const float dL_dJ02 = dot3(depth_axis, dL_du0);
	const float dL_dJ12 = dot3(depth_axis, dL_du1);
	const float inv_tz2 = inv_tz * inv_tz;
	const float gx = grad2d.x * intrinsics.inv_tan_fovx;
	const float gy = grad2d.y * intrinsics.inv_tan_fovy;
	const float dL_dtx = x_grad_mul * -h_x * inv_tz2 * dL_dJ02 + gx * inv_tz;
	const float dL_dty = y_grad_mul * -h_y * inv_tz2 * dL_dJ12 + gy * inv_tz;
	// Along a camera ray the projected mean is fixed and unfiltered covariance scales as z^-2.
	const float radial = cov.x * dL_da + cov.y * dL_db + cov.z * dL_dc;
	const float dL_dtz = -2.0f * inv_tz * radial - (ratios.x * dL_dtx + ratios.y * dL_dty);
	return transformVec4x3Transpose(float3(dL_dtx, dL_dty, dL_dtz), view);
}

inline float4 quaternionNormalizationBackward(float4 rotation, float inv_norm, float4 grad_normalized, bool clamped)
{
	const float g_dot_q = clamped ? 0.0f : dot4(grad_normalized, rotation);
	return (grad_normalized - rotation * g_dot_q) * inv_norm;
}

inline float length2D(float x, float y) { return sqrtApprox(x * x + y * y); }

kernel void igs_preprocess_and_step(
	device float* xyz [[buffer(0)]],
	const device uint* visibility [[buffer(1)]],
	device float* scales [[buffer(2)]],
	device float4* rotations [[buffer(3)]],
	const device float* viewmatrices [[buffer(4)]],
	device char* sh_rest [[buffer(5)]],
	const device uint* clamped_bits [[buffer(6)]],
	const device float* campos [[buffer(7)]],
	const device float* projected [[buffer(8)]],
	const device float* abs_grads [[buffer(9)]],
	const device float* dL_dopacity [[buffer(10)]],
	device float* dc [[buffer(11)]],
	device float* opacity [[buffer(12)]],
	device ushort* xyz_moments [[buffer(13)]],
	device char* xyz_exponents [[buffer(14)]],
	device ushort* opacity_moments [[buffer(15)]],
	device char* opacity_exponents [[buffer(16)]],
	device ushort* scale_moments [[buffer(17)]],
	device char* scale_exponents [[buffer(18)]],
	device ushort* rotation_moments [[buffer(19)]],
	device char* rotation_exponents [[buffer(20)]],
	device uint* sh_state [[buffer(21)]],
	device char* sh_exponents [[buffer(22)]],
	device uint* densification_stats [[buffer(23)]],
	const device float* entropy_reciprocals [[buffer(24)]],
	device half* ema_opacity [[buffer(25)]],
	device half* ema_scaling [[buffer(26)]],
	constant StepParams& step [[buffer(27)]],
	const device uint* pair_overflow [[buffer(28)]],
	const device float* extra_gradients [[buffer(29), function_constant(kExtraGradients)]],
	uint block [[threadgroup_position_in_grid]],
	uint blocks [[threadgroups_per_grid]],
	uint tid [[thread_index_in_threadgroup]],
	uint lane [[thread_index_in_simdgroup]],
	uint warp [[simdgroup_index_in_threadgroup]])
{
	if (pair_overflow[0] != 0u)
		return;
	threadgroup float scale_gradient_warp[kStepThreads / 32][32 * 3];
	threadgroup float rotation_gradient_warp[kStepThreads / 32][32 * 4];
	threadgroup float xyz_gradient_warp[kStepThreads / 32][32 * 3];
	const uint B = step.B, P = step.P;
	// descendingBlockThreadRank
	const uint idx = (blocks - 1u - block) * kStepThreads + tid;
	const uint words = visibilityWords(P);
	uint visible_views = 0u;
	if (idx < P)
		for (uint v = 0; v < B; ++v)
			visible_views |= uint(gaussianVisible(visibility + v * words, idx)) << v;
	const bool valid = idx < P;
	const bool visible_any = visible_views != 0u;

	// ---- computeCov2DAndStep ----
	float3 scale_raw = float3(0.0f);
	float4 rotation_raw = float4(0.0f);
	float3 mean = float3(0.0f);
	if (visible_any)
	{
		scale_raw = float3(scales[3 * idx], scales[3 * idx + 1], scales[3 * idx + 2]);
		rotation_raw = rotations[idx];
		mean = float3(xyz[3 * idx], xyz[3 * idx + 1], xyz[3 * idx + 2]);
	}
	bool skip_main_update = false;
	if (visible_any && step.sparse != 0u)
	{
		// renderGradientIsZero<B>
		bool zero = dL_dopacity[idx] == 0.0f;
		if (zero)
			for (uint v = 0; v < B && zero; ++v)
			{
				if (!viewVisible(visible_views, int(v)))
					continue;
				uint bits = 0u;
				for (int k = 0; k < kProjectedGradRecordFloats; ++k)
					bits |= as_type<uint>(projected[(v * P + idx) * uint(kProjectedGradRecordFloats) + uint(k)]);
				if ((bits & 0x7fffffffu) != 0u)
					zero = false;
			}
		if (kExtraGradients && zero)
			for (uint k = 0; k < 11u && zero; ++k)
				if ((as_type<uint>(extra_gradients[idx * kExtraGradientFloats + k]) & 0x7fffffffu) != 0u)
					zero = false;
		skip_main_update = zero;
	}
	Mat3 R = mat3Columns(0, 0, 0, 0, 0, 0, 0, 0, 0);
	float3 act_scale = float3(0.0f);
	float4 act_rotation = float4(0.0f);
	float act_inv_norm = 0.0f;
	bool act_clamped = false;
	if (visible_any && !skip_main_update)
	{
		const float norm_squared = rotationNormSquared(rotation_raw);
		act_inv_norm = rotationInverseNorm(norm_squared);
		act_scale = activateScale(scale_raw);
		act_rotation = rotation_raw * act_inv_norm;
		act_clamped = norm_squared < kRotationNormSquaredFloor;
		R = quatToRotation(act_rotation);
	}
	const uint cov_views = skip_main_update ? 0u : visible_views;
	// opacityEntropy<B> for a visible Gaussian whose render gradient is zero
	float opacity_only_gradient = 0.0f;
	bool opacity_only_applies = false;
	float inverse_counts = 0.0f;
	for (uint v = 0; v < B; ++v)
	{
		const float reciprocal = (step.entropy_weight != 0.0f && viewVisible(visible_views, int(v))) ? entropy_reciprocals[v] : 0.0f;
		if (reciprocal > 0.0f)
			inverse_counts += reciprocal;
	}
	if (skip_main_update && step.entropy_weight != 0.0f)
	{
		const float raw = opacity[idx];
		const float p = sigmoidApprox(raw);
		if (inverse_counts > 0.0f && !(p <= step.entropy_probability_cutoff || p >= 1.0f - step.entropy_probability_cutoff))
		{
			opacity_only_applies = true;
			opacity_only_gradient = step.entropy_weight * inverse_counts * (p * (1.0f - p) * -raw);
		}
	}
	Mat3 grad_scaled_rotation = mat3Columns(0, 0, 0, 0, 0, 0, 0, 0, 0);
	float3 mean_grad = float3(0.0f);
	for (uint v = 0; v < B; ++v)
	{
		if (!viewVisible(cov_views, int(v)))
			continue;
		float view[16];
		for (int k = 0; k < 16; ++k)
			view[k] = viewmatrices[v * 16 + uint(k)];
		const device float* record = projected + (v * P + idx) * uint(kProjectedGradRecordFloats);
		const float3 mean_grad_v = computeCov2DBackward(mean, act_scale, R, step.intrinsics[v], view,
			float3(record[2], record[3], record[4]), float2(record[0], record[1]), grad_scaled_rotation);
		mean_grad = v == 0 ? mean_grad_v : mean_grad + mean_grad_v;
	}
	if (step.has_stats != 0u && visible_any)
	{
		float accum = as_type<float>(densification_stats[3 * idx]);
		float accum_abs = as_type<float>(densification_stats[3 * idx + 1]);
		uint word = densification_stats[3 * idx + 2];
		for (uint v = 0; v < B; ++v)
			if (viewVisible(visible_views, int(v)))
			{
				const device float* record = projected + (v * P + idx) * uint(kProjectedGradRecordFloats);
				accum += length2D(record[0], record[1]);
				accum_abs += length2D(abs_grads[2u * (v * P + idx)], abs_grads[2u * (v * P + idx) + 1u]);
				word = (word & 0xffff0000u) | ((word + 1u) & 0xffffu);
			}
		word |= 1u << 16;   // ever_visible
		densification_stats[3 * idx] = as_type<uint>(accum);
		densification_stats[3 * idx + 1] = as_type<uint>(accum_abs);
		densification_stats[3 * idx + 2] = word;
	}
	const float3 mean_gradient = (visible_any && !skip_main_update) ? mean_grad : float3(0.0f);
	const bool update = valid && (step.sparse == 0u || visible_any) && !skip_main_update;
	float3 grad_scale = float3(0.0f);
	float4 grad_rotation = float4(0.0f);
	if (update && visible_any)
	{
		// scaleRotationGrad
		const Mat3 Rt = transposeMat3(R);
		const Mat3 dL_dMt = transposeMat3(grad_scaled_rotation);
		Mat3 dL_dRt;
		dL_dRt.c[0] = dL_dMt.c[0] * act_scale.x;
		dL_dRt.c[1] = dL_dMt.c[1] * act_scale.y;
		dL_dRt.c[2] = dL_dMt.c[2] * act_scale.z;
		grad_scale = float3(dot3(Rt.c[0], dL_dRt.c[0]), dot3(Rt.c[1], dL_dRt.c[1]), dot3(Rt.c[2], dL_dRt.c[2]));
		grad_rotation = quatToRotationBackward(act_rotation, dL_dRt);
		grad_rotation = quaternionNormalizationBackward(act_rotation, act_inv_norm, grad_rotation, act_clamped);
	}
	if (kExtraGradients && update)
	{
		const device float* extra = extra_gradients + idx * kExtraGradientFloats;
		grad_scale += float3(extra[3], extra[4], extra[5]);
		grad_rotation += float4(extra[6], extra[7], extra[8], extra[9]);
	}
	threadgroup float* scale_warp = scale_gradient_warp[warp];
	threadgroup float* rotation_warp = rotation_gradient_warp[warp];
	for (int k = 0; k < 3; ++k)
		scale_warp[lane * 3u + uint(k)] = grad_scale[k];
	for (int k = 0; k < 4; ++k)
		rotation_warp[lane * 4u + uint(k)] = grad_rotation[k];
	const uint update_mask = ballot(update);
	simdgroup_barrier(mem_flags::mem_threadgroup);
	mainAdamStepWarpGaussians<3, true>(step, scales, scale_moments, scale_exponents, idx, P, scale_warp, 0.0f, update_mask,
		step.scale_step, kAdamStreamScale, 0.0f, step.has_ema != 0u ? ema_scaling : nullptr, lane);
	mainAdamStepWarpGaussians<4, false>(step, reinterpret_cast<device float*>(rotations), rotation_moments,
		rotation_exponents, idx, P, rotation_warp, 0.0f, update_mask, step.rotation_step, kAdamStreamRotation, 0.0f,
		nullptr, lane);

	// ---- computeColorFromSHAndStep ----
	const bool update_self = ((update_mask >> lane) & 1u) != 0u;
	const uint color_views = update_self ? visible_views : 0u;
	float3 xyz_accum = float3(0.0f);
	if (visible_any)
		xyz_accum = mean_gradient;
	if (kExtraGradients && update_self)
		xyz_accum += float3(extra_gradients[idx * kExtraGradientFloats], extra_gradients[idx * kExtraGradientFloats + 1],
			extra_gradients[idx * kExtraGradientFloats + 2]);
	float3 direction[kMaxBatchViews];
	float inv_length[kMaxBatchViews];
	float3 dL_ddir[kMaxBatchViews];
	float3 gradient[kMaxBatchViews];
	float3 dc_gradient = float3(0.0f);
	for (uint v = 0; v < B; ++v)
	{
		direction[v] = float3(0.0f);
		gradient[v] = float3(0.0f);
		if (!viewVisible(color_views, int(v)))
			continue;
		// colorGradient
		const device float* record = projected + (v * P + idx) * uint(kProjectedGradRecordFloats);
		float3 dL_dRGB = float3(record[5], record[6], record[7]);
		const uint bit = 1u << (idx & 31u);
		const device uint* clamp_word = clamped_bits + v * words + (idx >> 5);
		dL_dRGB.x *= (clamp_word[0] & bit) ? 0 : 1;
		dL_dRGB.y *= (clamp_word[B * words] & bit) ? 0 : 1;
		dL_dRGB.z *= (clamp_word[2u * B * words] & bit) ? 0 : 1;
		gradient[v] = dL_dRGB;
		if (step.degree > 0)
		{
			// computeColorFromSHPositionGradient
			const float3 cpos = float3(campos[3 * v], campos[3 * v + 1], campos[3 * v + 2]);
			direction[v] = viewDirection(mean - cpos, inv_length[v]);
			dL_ddir[v] = float3(0.0f);
		}
		dc_gradient = B == 1 ? SH_C0 * dL_dRGB : dc_gradient + SH_C0 * dL_dRGB;
	}
	// dcAdamStepGaussian (SH state row 0)
	if (update_mask != 0u)
	{
		const uint state_offset = shStateRowOffset(0, idx) + lane;
		const uint exponent_word = shStateExponentWordOffset(idx);
		const uint exponents_value = reinterpret_cast<device uint*>(sh_exponents)[exponent_word];
		const bool live = idx < P;
		const float gradients[3] = {dc_gradient.x, dc_gradient.y, dc_gradient.z};
		float delta[3];
		const uint next_exponents = sharedSecondMomentStep(dc + idx * 3u, sh_state + state_offset,
			live ? sh_state[state_offset] : 0u, exponents_value, gradients, live, update_self, step.beta1, step.beta2,
			moment2Weight(step.beta2), step.eps, step.dc_step, step.inv_bias_correction2_sqrt, step.adam_step, idx,
			kAdamStreamDc, delta);
		if (lane == 0 && next_exponents != exponents_value)
			reinterpret_cast<device uint*>(sh_exponents)[exponent_word] = next_exponents;
	}

	float opacity_gradient = 0.0f;
	float opacity_entropy = 0.0f;
	bool opacity_step = update_self;
	if (opacity_only_applies)
	{
		opacity_step = true;
		opacity_entropy = opacity_only_gradient;
	}
	if (update_self)
	{
		const float raw = opacity[idx];
		const float sig = sigmoidApprox(raw);
		const float accumulated = visible_any ? dL_dopacity[idx] : 0.0f;
		opacity_gradient = accumulated * (1.0f - sig) * sig;
		if (kExtraGradients)
			opacity_gradient += extra_gradients[idx * kExtraGradientFloats + 10];
		if (step.entropy_weight != 0.0f)
		{
			opacity_entropy = 0.0f;
			if (inverse_counts > 0.0f && !(sig <= step.entropy_probability_cutoff || sig >= 1.0f - step.entropy_probability_cutoff))
				opacity_entropy = step.entropy_weight * inverse_counts * (sig * (1.0f - sig) * -raw);
		}
	}
	mainAdamStepWarpGaussians<1, false>(step, opacity, opacity_moments, opacity_exponents, idx, P, nullptr,
		opacity_gradient, ballot(opacity_step), step.opacity_step, kAdamStreamOpacity, opacity_entropy,
		step.has_ema != 0u ? ema_opacity : nullptr, lane);

	// shAdamStepGaussian<B>
	const bool active = color_views != 0u;
	const int coefficients = simd_any(active) && step.degree > 0 ? shRestCoefficients(step.degree) : 0;
	device uint* exponent_words = reinterpret_cast<device uint*>(sh_exponents);
	const uint moment_exponent_index = shStateExponentWordOffset(idx) + 1u + lane;
	const uint param_exponent_index = (recordRowOffset(kShRestRows, kShRestValues, idx) / 4u) + lane;
	device uint* param_exponent_words = reinterpret_cast<device uint*>(sh_rest);
	const uint moment_exponent_words = int(lane) < coefficients ? exponent_words[moment_exponent_index] : 0u;
	uint next_moment_exponent_words = moment_exponent_words;
	const uint param_exponent_words_value = int(lane) < coefficients ? param_exponent_words[param_exponent_index] : 0u;
	uint next_param_exponent_words = param_exponent_words_value;
	const float moment2_weight = moment2Weight(step.beta2);
	const bool live = idx < P;
	for (int k = 0; k < coefficients; ++k)
	{
		// shLoadCoefficient
		uint old_word = 0u;
		ushort old_red_green = 0;
		char old_blue = 0;
		const uint coefficient_offset = shRestRowOffset(uint(k), idx);
		if (live)
		{
			old_word = sh_state[shStateRowOffset(uint(k) + 1u, idx) + lane];
			old_red_green = reinterpret_cast<device ushort*>(sh_rest + coefficient_offset)[lane];
			old_blue = sh_rest[coefficient_offset + kShBlueOffset + lane];
		}
		const uint param_exponents = simd_shuffle(param_exponent_words_value, ushort(k));
		const float3 coefficient = float3(float(char(uchar(old_red_green & 0xffu))) * shRestScale(param_exponents, 0),
			float(char(uchar(old_red_green >> 8))) * shRestScale(param_exponents, 1), float(old_blue) * shRestScale(param_exponents, 2));
		// shRestGradient<B>
		float3 g = float3(0.0f);
		for (uint v = 0; v < B; ++v)
			if (viewVisible(color_views, int(v)))
			{
				const ShDirection d = shDirection(direction[v]);
				g += shRestBasis(k, d) * gradient[v];
				dL_ddir[v] += shRestBasisGradient(k, d) * dot3(coefficient, gradient[v]);
			}
		const float gradients[3] = {g.x, g.y, g.z};
		// shAdamStepCoefficient
		float delta[3];
		const uint next_exponents = sharedSecondMomentStep(nullptr, sh_state + shStateRowOffset(uint(k) + 1u, idx) + lane,
			old_word, simd_shuffle(moment_exponent_words, ushort(k)), gradients, live, active, step.beta1, step.beta2,
			moment2_weight, step.eps, step.sh_step, step.inv_bias_correction2_sqrt, step.adam_step, idx,
			kAdamStreamShRoot + uint(k) * kAdamRgbStreamStride, delta);
		// quantizeShCoefficient<ROUND_INACTIVE = true, kAdamStreamShRest>
		char next_values[3];
		uint next_param_exponents = 0u;
		for (int c = 0; c < 3; ++c)
		{
			const char old_value = c == 2 ? old_blue : char(uchar(old_red_green >> uint(8 * c)));
			const float x = coefficient[c] - delta[c];
			const int exponent = shRestExponent(warpMaxAbsLive(x, live));
			next_values[c] = quantizeShRest(x, exponent,
				roundingUniform(step.adam_step, kAdamStreamShRest + uint(k) * kAdamRgbStreamStride + uint(c), idx));
			next_param_exponents |= (uint(exponent) & 0xffu) << uint(8 * c);
		}
		const ushort next_red_green = ushort(uchar(next_values[0])) | (ushort(uchar(next_values[1])) << 8);
		if (live && next_red_green != old_red_green)
			reinterpret_cast<device ushort*>(sh_rest + coefficient_offset)[lane] = next_red_green;
		if (live && next_values[2] != old_blue)
			sh_rest[coefficient_offset + kShBlueOffset + lane] = next_values[2];
		if (int(lane) == k)
		{
			next_moment_exponent_words = next_exponents;
			next_param_exponent_words = next_param_exponents;
		}
	}
	if (next_moment_exponent_words != moment_exponent_words)
		exponent_words[moment_exponent_index] = next_moment_exponent_words;
	if (next_param_exponent_words != param_exponent_words_value)
		param_exponent_words[param_exponent_index] = next_param_exponent_words;

	// The position's step, whose gradient has a part from the view directions.
	if (step.degree > 0)
		for (uint v = 0; v < B; ++v)
			if (viewVisible(color_views, int(v)))
				xyz_accum += dnormvdv(direction[v], dL_ddir[v], inv_length[v]);
	threadgroup float* xyz_scratch = xyz_gradient_warp[warp];
	for (int k = 0; k < 3; ++k)
		xyz_scratch[lane * 3u + uint(k)] = xyz_accum[k];
	simdgroup_barrier(mem_flags::mem_threadgroup);

	mainAdamStepWarpGaussians<3, false>(step, xyz, xyz_moments, xyz_exponents, idx, P, xyz_scratch, 0.0f, update_mask,
		step.xyz_step, kAdamStreamXyz, 0.0f, nullptr, lane);
}

// commitEma: param += weight * residual where the residual is not zero.
kernel void igs_commit_ema(device float* opacity [[buffer(0)]], device float* scaling [[buffer(1)]],
	const device half* residual_opacity [[buffer(2)]], const device half* residual_scaling [[buffer(3)]],
	constant uint& count [[buffer(4)]], constant float& weight [[buffer(5)]], uint g [[thread_position_in_grid]])
{
	if (g >= count)
		return;
	const float d = float(residual_opacity[g]);
	if (d != 0.f)
		opacity[g] = fma(weight, d, opacity[g]);
	for (int k = 0; k < 3; ++k)
	{
		const float s = float(residual_scaling[3 * g + uint(k)]);
		if (s != 0.f)
			scaling[3 * g + uint(k)] = fma(weight, s, scaling[3 * g + uint(k)]);
	}
}

// rescaleEmaCUDA: residual = half_rn(residual * weight) (Optimizer::rebaseEma).
kernel void igs_rescale_ema(device half* residual_opacity [[buffer(0)]], device half* residual_scaling [[buffer(1)]],
	constant uint& count [[buffer(2)]], constant float& weight [[buffer(3)]], uint g [[thread_position_in_grid]])
{
	if (g >= count)
		return;
	residual_opacity[g] = half(float(residual_opacity[g]) * weight);
	for (int k = 0; k < 3; ++k)
		residual_scaling[3 * g + uint(k)] = half(float(residual_scaling[3 * g + uint(k)]) * weight);
}
