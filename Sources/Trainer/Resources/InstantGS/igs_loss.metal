// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// The fused image loss gradient of the InstantGS port: training/loss.cu (fusedssimCUDA) of InstantGS
// (Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won). It writes dL/dpixel for
// (1 - λ)·L1 + λ·(1 - SSIM) + λ₂·L2 with a 3×3 Gaussian SSIM window (σ 1.5), each view's terms averaged over
// its own pixels and scaled by pixelGradientScale for the fp16 store, without forming the scalar loss. A
// SIMD group walks a strip of 28 columns (32 lanes with a 2-pixel halo) down pairs of rows, keeping rolling
// 3-row sums of the moments and of the SSIM derivatives.

// App variant (not upstream; InstantGSViewGains): Splatelier's per-view photometric gains. The view's gain multiplies
// the render before it meets the image, and dL/dpixel is scaled by the gain on its way back to the render. Undefined
// (upstream's loss): no gains.
constant bool kViewGainsValue [[function_constant(7)]];
constant bool kViewGains = is_function_constant_defined(kViewGainsValue) && kViewGainsValue;

constant constexpr int kLossWindowRadius = 1;
constant constexpr int kLossStripHalo = 2 * kLossWindowRadius;
constant constexpr int kLossStripColumns = 32 - 2 * kLossStripHalo;

struct LossParams
{
	int H, W, CH, strip_rows;
	float C1, C2;
	float lambda_l1, lambda_dssim, lambda_l2;
	float gradient_scale;
	uint views;
	int channel_groups;
	uint strips_x;
	uint offsets_pad;
	ulong view_offsets[8];  // byte offset of each view's target (upstream passes one pointer per view)
};

inline float lossWeight(int k)
{
	const float weights[2] = {0.384397341753f, 0.307801329123f};
	return weights[abs(k - kLossWindowRadius)];
}

struct LossWeights { float ssim, l1, l2; };

inline LossWeights lossWeights(uint views, int CH, int H, int W, float dL_dloss, float lambda_l1, float lambda_dssim,
	float lambda_l2)
{
	const float inv_count = rcpApprox(float(views * uint(CH) * uint(H) * uint(W)));
	LossWeights w;
	w.ssim = -2.0f * lambda_dssim * inv_count * dL_dloss;
	w.l1 = lambda_l1 * inv_count * dL_dloss;
	w.l2 = 2.0f * lambda_l2 * inv_count * dL_dloss;
	return w;
}

inline float3 ssimDerivatives(float mu1, float sum_x, float mu2, float sum_y, float sum_xx, float sum_yy, float sum_xy,
	float C1, float scaled_C2, float edge_sq)
{
	const float sigma1_sq = sum_xx - mu1 * sum_x;
	const float sigma2_sq = sum_yy - mu2 * sum_y;
	const float sigma12 = sum_xy - mu1 * sum_y;
	const float C = 2.0f * mu1 * mu2 + C1;
	const float D = 2.0f * sigma12 + scaled_C2;
	const float A = mu1 * mu1 + mu2 * mu2 + C1;
	const float B = sigma1_sq + sigma2_sq + scaled_C2;
	const float inv_ab = rcpApprox(A * B);
	const float cd_inv_ab2 = C * D * inv_ab * inv_ab;
	const float dm_dmu1 = mu2 * fma(edge_sq, D, -C) * inv_ab - mu1 * cd_inv_ab2 * fma(edge_sq, B, -A);
	const float dm_dsigma1_sq = -cd_inv_ab2 * A;
	const float dm_dsigma12 = C * inv_ab;
	return float3(dm_dmu1, dm_dsigma1_sq, dm_dsigma12);
}

inline float pixelGradient(LossWeights weights, float dmu1, float dsigma1_sq, float dsigma12, float pix1, float pix2)
{
	const float diff = pix1 - pix2;
	const float moments = dmu1 + pix1 * dsigma1_sq + pix2 * dsigma12;
	const float dL_dssim = weights.ssim * moments;
	const float dL_dssim_l1 = fma(weights.l1, float(diff > 0.0f) - float(diff < 0.0f), dL_dssim);
	return fma(weights.l2, diff, weights.l1 == 0.0f ? dL_dssim : dL_dssim_l1);
}

inline float lossRoll(thread float* partial, float value, float middle)
{
	const float sum = partial[1] + value;
	partial[1] = partial[0] + middle * value;
	partial[0] = value;
	return sum;
}

// img1: training colour px2 halves [B, CH, rows2, W, 2]; targets: B uint8 CHW images, view v at view_offsets[v].
kernel void igs_loss(const device half2* img1 [[buffer(0)]], const device uchar* targets [[buffer(1)]],
	constant LossParams& a [[buffer(2)]], device half2* dL_dpx2 [[buffer(3)]],
	const device float* view_gains [[buffer(4), function_constant(kViewGains)]],
	uint3 group [[threadgroup_position_in_grid]], uint3 groups [[threadgroups_per_grid]],
	uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
	uint warp [[simdgroup_index_in_threadgroup]])
{
	const int H = a.H, W = a.W, CH = a.CH;
	const uint strip = group.x * 2u + warp;
	const uint strip_x = strip % a.strips_x;
	const int y0 = int(strip / a.strips_x) * a.strip_rows;
	if (y0 >= H)
		return;
	const int x = int(strip_x) * kLossStripColumns + int(lane) - kLossStripHalo;
	const bool reads = uint(x) < uint(W);
	const bool writes = int(lane) < kLossStripColumns && x + kLossStripHalo < W;
	const int rows = min(a.strip_rows, (H - y0 + 1) & ~1);

	const float edge = lossWeight(0), ratio = lossWeight(1) / edge;
	const float edge_sq = edge * edge, scaled_C2 = a.C2 * (1.0f / edge_sq);
	const int batch = int(group.z) / a.channel_groups;
	const int first_channel = int(group.z) - batch * a.channel_groups;
	const device uchar* view_target = targets + a.view_offsets[batch];
	const LossWeights weights = lossWeights(a.views, CH, H, W, a.gradient_scale, a.lambda_l1, a.lambda_dssim, a.lambda_l2);
	const int px2_rows = int(pixel2Rows(uint(H)));

	const int y_begin = y0 - kLossStripHalo, y_end = y0 + rows + kLossStripHalo;
	for (int c = first_channel; c < CH; c += a.channel_groups)
	{
		float gain = 1.0f;
		if (kViewGains)
			gain = view_gains[batch * 3 + c];
		float moment_sums[5][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}};
		float filtered_sums[3][2] = {{0, 0}, {0, 0}, {0, 0}};
		float2 center[2] = {float2(0.0f), float2(0.0f)};
		// pixel2Index(batch, CH, c, H, W, y_begin >> 1, x); y_begin may be negative (arithmetic shift)
		int px2 = (batch * CH + c) * (px2_rows * W) + (y_begin >> 1) * W + x;
		int target_row = y_begin;
		for (int y = y_begin; y < y_end; y += 2, px2 += W, target_row += 2)
		{
			float image_rows[2] = {0.0f, 0.0f};
			uint target_rows[2] = {0u, 0u};
			if (reads && uint(y) < uint(H))
			{
				const half2 image_px2 = img1[px2];
				image_rows[0] = float(image_px2.x);
				target_rows[0] = view_target[uint(c * H * W + target_row * W + x)];
				if (y + 1 < H)
				{
					image_rows[1] = float(image_px2.y);
					target_rows[1] = view_target[uint(c * H * W + (target_row + 1) * W + x)];
				}
				if (kViewGains)
				{
					image_rows[0] *= gain;
					image_rows[1] *= gain;
				}
			}
			float grad[2];
			for (int o = 0; o < 2; ++o)
			{
				float2 tap0 = float2(image_rows[o], byteToNormalized(uchar(target_rows[o])));
				float2 tap1 = float2(simd_shuffle_down(tap0.x, ushort(1)), simd_shuffle_down(tap0.y, ushort(1)));
				float2 tap2 = float2(simd_shuffle_down(tap0.x, ushort(2)), simd_shuffle_down(tap0.y, ushort(2)));
				const float ratio1 = ratio * tap1.x, ratio2 = ratio * tap1.y;
				const float sum_x = lossRoll(moment_sums[0], tap0.x + tap2.x + ratio1, ratio);
				const float sum_xx = lossRoll(moment_sums[1], tap0.x * tap0.x + tap2.x * tap2.x + ratio1 * tap1.x, ratio);
				const float sum_y = lossRoll(moment_sums[2], tap0.y + tap2.y + ratio2, ratio);
				const float sum_yy = lossRoll(moment_sums[3], tap0.y * tap0.y + tap2.y * tap2.y + ratio2 * tap1.y, ratio);
				const float sum_xy = lossRoll(moment_sums[4], tap0.x * tap0.y + tap2.x * tap2.y + ratio1 * tap1.y, ratio);

				const bool inside = uint(x + 1) < uint(W) && uint(y + o - 1) < uint(H);
				const float3 d = ssimDerivatives(edge_sq * sum_x, sum_x, edge_sq * sum_y, sum_y, sum_xx, sum_yy, sum_xy,
					a.C1, scaled_C2, edge_sq);
				const float derivative[3] = {inside ? d.x : 0.0f, inside ? d.y : 0.0f, inside ? d.z : 0.0f};
				float filtered[3];
				for (int i = 0; i < 3; ++i)
				{
					const float sum = derivative[i] + simd_shuffle_down(derivative[i], ushort(2))
						+ ratio * simd_shuffle_down(derivative[i], ushort(1));
					filtered[i] = lossRoll(filtered_sums[i], sum, ratio);
				}
				grad[o] = pixelGradient(weights, filtered[0], filtered[1], filtered[2], center[o].x, center[o].y);
				if (kViewGains)
					grad[o] *= gain;
				center[o] = tap2;
			}
			const int py = y - kLossStripHalo;
			if (writes && py >= y0)
				dL_dpx2[px2 - W + kLossStripHalo] = half2(half(grad[0]), py + 1 < H ? half(grad[1]) : 0.0h);
		}
	}
}
