// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Initial Gaussians of the InstantGS port (training/storage/storage_kernels.cu of InstantGS, Apache-2.0,
// Copyright 2026 Jongyoon Kim and Jungdam Won): createFromPcdCUDA (point-cloud parameters from colours and the
// KNN mean squared distance), appendBboxFacesCUDA (16 x 16 Gaussians on each face of the point bounds),
// zeroShRestGaussian and assignProbeSlotsCUDA. The kernels write straight into the training storage, which
// upstream fills by copying the point-cloud model's tensors (same values).

// zeroShRestGaussian: SH-rest codes 0; with `exponents`, the Gaussian's lane of the block exponent rows: the
// exponent of 0 (-126) for each coefficient's red, green and blue byte, 0 elsewhere.
inline void initZeroShRestGaussian(device char* sh_rest, uint r, bool exponents)
{
	const uint lane = r & uint(kExponentBlockGaussians - 1);
	for (int c = 0; c < kShRestCoefficients; ++c)
	{
		device char* coefficient = sh_rest + shRestRowOffset(uint(c), r);
		reinterpret_cast<device ushort*>(coefficient)[lane] = 0;
		coefficient[kShBlueOffset + lane] = 0;
	}
	if (!exponents)
		return;
	for (int row = 0; row < kShRestExponentRows; ++row)
	{
		const uint word = uint(kShExponentWordsPerRow * row) + lane / uint(kShExponentWordBytes);
		sh_rest[recordRowOffset(kShRestRows, uint(kShRestValues + row), r) + lane] =
			word < uint(kShRestCoefficients) && (lane & uint(kShExponentWordBytes - 1)) < uint(kShChannels)
			? char(shRestExponent(0.0f)) : char(0);
	}
}

// initializeRotationAndOpacity: identity rotation and logit(opacity).
inline void initRotationAndOpacity(device float* rotation, device float* opacity_logit, uint gaussian, float opacity)
{
	reinterpret_cast<device float4*>(rotation)[gaussian] = float4(1.0f, 0.0f, 0.0f, 0.0f);
	opacity_logit[gaussian] = cudaLogf(divideRN(opacity, 1.0f - opacity));
}

struct CreateFromPcdParams { uint n; uint gaussian_count; float min_dist2; float opacity; float inv_sh_c0; };

// createFromPcdCUDA: SH-rest records zeroed over whole exponent blocks; for each point, DC = (colour - 0.5) / C0,
// log-scale = log(sqrt(max(dist2, min_dist2))) on all three axes, identity rotation, logit(opacity).
kernel void igs_init_create_from_pcd(const device float* colors [[buffer(0)]], const device float* dist2 [[buffer(1)]],
	constant CreateFromPcdParams& a [[buffer(2)]], device float* features_dc [[buffer(3)]],
	device char* sh_rest [[buffer(4)]], device float* scales [[buffer(5)]], device float* rots [[buffer(6)]],
	device float* opacity_logits [[buffer(7)]], uint gaussian [[thread_position_in_grid]])
{
	if (gaussian >= a.gaussian_count)
		return;
	initZeroShRestGaussian(sh_rest, gaussian, true);
	if (gaussian >= a.n)
		return;
	const float distance2 = dist2[gaussian];
	const float scale = cudaLogf(sqrtRN(isnan(distance2) ? distance2 : fmax(distance2, a.min_dist2)));
	for (int k = 0; k < 3; ++k)
	{
		features_dc[3 * gaussian + k] = (colors[3 * gaussian + k] - 0.5f) * a.inv_sh_c0;
		scales[3 * gaussian + k] = scale;
	}
	initRotationAndOpacity(rots, opacity_logits, gaussian, a.opacity);
}

// linspaceAt: torch.linspace's element i (the first half from start, the second half from end).
inline float initLinspaceAt(float start, float end, float step, int steps, int i)
{
	return i < steps / 2 ? fma(step, float(i), start) : fma(-step, float(steps - 1 - i), end);
}

struct BboxFaceParams
{
	uint start; uint end; uint exponent_start; int grid;
	float low_x; float low_y; float low_z; float high_x; float high_y; float high_z; float opacity;
};

// appendBboxFacesCUDA: Gaussian start + t for t < 6 grid^2 sits on face t / grid^2 (axis face / 2, low or high
// side) at the linspace cell (t mod grid^2); all share log-scale log(mean extent / grid), DC 0, identity
// rotation and logit(opacity). SH-rest codes are zeroed up to the whole block `end`, exponents from the first
// block the point cloud did not reach.
kernel void igs_init_append_bbox_faces(constant BboxFaceParams& a [[buffer(0)]], device float* xyz [[buffer(1)]],
	device float* features_dc [[buffer(2)]], device char* sh_rest [[buffer(3)]], device float* scaling [[buffer(4)]],
	device float* rotation [[buffer(5)]], device float* opacity [[buffer(6)]], uint t [[thread_position_in_grid]])
{
	const uint r = a.start + t;
	if (r >= a.end)
		return;
	initZeroShRestGaussian(sh_rest, r, r >= a.exponent_start);
	const uint cells = uint(a.grid * a.grid);
	if (t >= 6u * cells)
		return;
	const float lo[3] = {a.low_x, a.low_y, a.low_z}, hi[3] = {a.high_x, a.high_y, a.high_z};
	const int face = int(t / cells), cell = int(t % cells), axis = face >> 1;
	const int ia = axis == 0 ? 1 : 0, ib = axis == 2 ? 1 : 2;
	float p[3];
	p[axis] = (face & 1) ? hi[axis] : lo[axis];
	p[ia] = initLinspaceAt(lo[ia], hi[ia], divideRN(hi[ia] - lo[ia], float(a.grid - 1)), a.grid, cell / a.grid);
	p[ib] = initLinspaceAt(lo[ib], hi[ib], divideRN(hi[ib] - lo[ib], float(a.grid - 1)), a.grid, cell % a.grid);
	const float mean = (((hi[0] - lo[0]) + (hi[2] - lo[2])) + (hi[1] - lo[1])) * (1.0f / 3.0f);
	const float step = mean * divideRN(1.0f, float(a.grid));
	const float scale = cudaLogf(sqrtRN(step * step));
	for (int k = 0; k < 3; ++k)
	{
		xyz[3 * r + k] = p[k];
		features_dc[3 * r + k] = 0.0f;
		scaling[3 * r + k] = scale;
	}
	initRotationAndOpacity(rotation, opacity, r, a.opacity);
}

// assignProbeSlotsCUDA: slot[i] = slot_base + i.
kernel void igs_init_assign_probe_slots(device int* slot [[buffer(0)]], constant int& slot_base [[buffer(1)]],
	constant uint& k [[buffer(2)]], uint i [[thread_position_in_grid]])
{
	if (i < k)
		slot[i] = slot_base + int(i);
}
