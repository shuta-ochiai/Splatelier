// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Shared definitions of the InstantGS port. Ported from InstantGS (Apache-2.0, Copyright 2026 Jongyoon Kim
// and Jungdam Won), common/formats.h, common/math.cuh, common/gaussian.cuh, common/cuda.{h,cuh} and
// common/quantization.cuh. Names follow upstream so each function can be checked against its original.
// The source files of this folder are concatenated in a fixed order and compiled at run time
// (`InstantGSDevice`), so this file comes first and holds no kernels.

#include <metal_stdlib>
#include <metal_atomic>
using namespace metal;

#pragma METAL fp contract(off)

// ---- formats.h ------------------------------------------------------------------------------------

constant constexpr int kExponentBlockGaussians = 32;
constant constexpr int kGroupExponentBytes = 8;
constant constexpr int kShChannels = 3;
constexpr int shRestCoefficients(int degree) { return (degree + 1) * (degree + 1) - 1; }
constant constexpr int kShRestCoefficients = 15;
constant constexpr int kShRestValues = kShRestCoefficients * kShChannels;
constant constexpr int kShExponentWordBytes = 4;
constant constexpr int kShExponentWordsPerRow = kExponentBlockGaussians / kShExponentWordBytes;
constexpr int shExponentRows(int words) { return (words + kShExponentWordsPerRow - 1) / kShExponentWordsPerRow; }
constant constexpr int kShRestExponentRows = 2;   // shExponentRows(kShRestCoefficients)
constant constexpr int kShRestRows = kShRestValues + kShRestExponentRows;
constant constexpr uint kFloatMantissaMask = 0x7fffffu;
constant constexpr uint kShRestExponentMantissaCutoff = 0x7e0000u;
constant constexpr int kFloatExponentShift = 23;
constant constexpr int kFloatExponentBias = 127;
constant constexpr int kShRestSmallMantissaShift = 6;
constant constexpr int kShRestLargeMantissaShift = 5;

// e4m3
constant constexpr uint kE4m3ExponentMantissaCutoff = 0x600000u;
constant constexpr float kE4m3MinSubnormal = 0.001953125f;
constant constexpr int kMinBlockExponent = -126;
// Appearance Adam keeps one word per SH coefficient (0 is DC).
constant constexpr int kShStateRows = kShRestCoefficients + 1;
constant constexpr int kShStateExponentRows = 2;  // shExponentRows(kShStateRows)

constant constexpr float kHalfMaxFinite = 65504.0f;
constant constexpr float kHalfColorScale = 128.0f;
constant constexpr float kHalfColorInvScale = 1.0f / 128.0f;

constant constexpr int kPairKeyDepthBudget = 32;
constant constexpr int kTieDepthBits = 8;
constant constexpr int kMortonAxisBits = 21;

constant constexpr int NUM_CHANNELS = 3;
constant constexpr int kImageByteMax = 255;
constant constexpr float kImageRoundingOffset = 0.5f;
constant constexpr int BLOCK_X = 16;
constant constexpr int BLOCK_Y = 8;
constant constexpr int BLOCK_SIZE = BLOCK_X * BLOCK_Y;
constant constexpr int kMaxBatchViews = 8;

constant constexpr int kCov2DXX = 0, kCov2DXY = 1, kCov2DYY = 2, kViewDepth = 3, kCov2DMaxTHit = 4;
constant constexpr int kCov2DDepthFloats = 5;

inline uint pixel2Rows(uint H) { return (H + 1u) >> 1; }

inline float pixelGradientScale(int pixels)
{
	int shift = -8;
	for (int p = pixels; p > 1; p >>= 1)
		++shift;
	return float(1 << (shift > 0 ? shift : 0));
}

// ---- cuda.h ---------------------------------------------------------------------------------------

inline uint exponentBlockFirstGaussian(uint index) { return index & ~uint(kExponentBlockGaussians - 1); }
inline uint wholeExponentBlocks(uint count) { return exponentBlockFirstGaussian(count + uint(kExponentBlockGaussians - 1)); }
inline uint visibilityWords(uint count) { return (count + 31u) >> 5; }

inline uint pcgHash(uint input)
{
	const uint state = input * 747796405u + 2891336453u;
	const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
	return (word >> 22u) ^ word;
}

// Bytes of a 32-Gaussian block's exponent record of a main Adam group: one signed byte per component for
// moment1, then for the root.
inline uint recordOffset(uint block_first_gaussian)
{
	return block_first_gaussian / uint(kExponentBlockGaussians) * uint(kGroupExponentBytes);
}

// ---- cuda.cuh -------------------------------------------------------------------------------------

inline float byteToNormalized(uchar byte)
{
	const float kByteNormalizedHigh = 0x1.010102p-8f;
	const float kByteNormalizedLow = -0x1.fdfdfep-33f;
	const float value = float(byte);
	return fma(value, kByteNormalizedHigh, value * kByteNormalizedLow);
}

// ---- math.cuh (P1: approximate intrinsics map to Metal's fast functions) ------------------------

constant constexpr float kLog2e = 1.4426950408889634f;
constant constexpr float kLn2 = 0.6931471805599453f;

inline float rcpApprox(float x) { return fast::divide(1.0f, x); }
inline float sqrtApprox(float x) { return fast::sqrt(x); }
inline float rsqrtApprox(float x) { return fast::rsqrt(x); }
inline float divApprox(float a, float b) { return fast::divide(a, b); }
inline float exp2Approx(float x) { return fast::exp2(x); }
inline float expApprox(float x) { return exp2Approx(x * kLog2e); }
inline float log2Approx(float x) { return fast::log2(x); }
inline float logApprox(float x) { return log2Approx(x) * kLn2; }
inline float sigmoidApprox(float x) { return rcpApprox(1.0f + expApprox(-x)); }
inline float logitApprox(float y) { return logApprox(divApprox(y, 1.0f - y)); }
inline float minPropagateNaN(float a, float b) { return (isnan(a) || a < b) ? a : b; }
inline float maxPropagateNaN(float a, float b) { return (isnan(a) || a > b) ? a : b; }
inline half2 h2exp2Approx(half2 x) { return exp2(x); }
// h2rcp: upstream converts to f32, takes rcp.approx.ftz.f32 and rounds back to half (P1: fast::divide).
inline half2 h2rcp(half2 x) { return half2(fast::divide(float2(1.0f), float2(x))); }

// vec3/mat3 of upstream: mat3 is indexed by column, then row.
struct Mat3 { float3 c[3]; };

inline Mat3 mat3Columns(float x0, float y0, float z0, float x1, float y1, float z1, float x2, float y2, float z2)
{
	Mat3 m;
	m.c[0] = float3(x0, y0, z0);
	m.c[1] = float3(x1, y1, z1);
	m.c[2] = float3(x2, y2, z2);
	return m;
}

inline Mat3 transposeMat3(Mat3 m)
{
	return mat3Columns(m.c[0].x, m.c[1].x, m.c[2].x, m.c[0].y, m.c[1].y, m.c[2].y, m.c[0].z, m.c[1].z, m.c[2].z);
}

inline float dot3(float3 a, float3 b)
{
	const float3 p = a * b;
	return p.x + p.y + p.z;
}

inline float dot4(float4 a, float4 b)
{
	const float4 p = a * b;
	return (p.x + p.y) + (p.z + p.w);
}

// transformPoint4x3 of upstream reads a column-major 4x4 (`matrix[12..14]` is the translation).
inline float3 transformPoint4x3(float3 p, const thread float* m)
{
	return float3(m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
		m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
		m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]);
}

inline float3 transformVec4x3Transpose(float3 p, const thread float* m)
{
	return float3(m[0] * p.x + m[1] * p.y + m[2] * p.z,
		m[4] * p.x + m[5] * p.y + m[6] * p.z,
		m[8] * p.x + m[9] * p.y + m[10] * p.z);
}

inline float3 dnormvdv(float3 direction, float3 gradient, float inv_len)
{
	const float3 tangent = gradient - dot3(direction, gradient) * direction;
	return inv_len * tangent;
}

// ---- gaussian.cuh ---------------------------------------------------------------------------------

constant constexpr float SH_C0 = 0.28209479177387814f;
constant constexpr float SH_C1 = 0.4886025119029199f;
constant constexpr float SH_C2[5] = {
	1.0925484305920792f, -1.0925484305920792f, 0.31539156525252005f, -1.0925484305920792f, 0.5462742152960396f
};
constant constexpr float SH_C3[7] = {
	-0.5900435899266435f, 2.890611442640554f, -0.4570457994644658f, 0.3731763325901154f, -0.4570457994644658f,
	1.445305721320277f, -0.5900435899266435f
};

inline float3 activateScale(float3 raw) { return float3(expApprox(raw.x), expApprox(raw.y), expApprox(raw.z)); }
inline float rotationNormSquared(float4 raw) { return raw.x * raw.x + raw.y * raw.y + raw.z * raw.z + raw.w * raw.w; }
constant constexpr float kRotationNormSquaredFloor = 1.0e-24f;
inline float rotationInverseNorm(float norm_squared) { return rsqrtApprox(max(norm_squared, kRotationNormSquaredFloor)); }
inline float4 activateRotation(float4 raw) { return raw * rotationInverseNorm(rotationNormSquared(raw)); }

inline float2 quaternionPlaneEntries(float a, float b, float r, float normal)
{
	return float2(2.f * (a * b - r * normal), 2.f * (a * b + r * normal));
}

// Quaternion components are stored in scalar-first order. The matrix is returned by columns.
inline Mat3 quatToRotation(float4 q)
{
	const float r = q.x, x = q.y, y = q.z, z = q.w;
	const float2 xy = quaternionPlaneEntries(x, y, r, z);
	const float2 xz = quaternionPlaneEntries(x, z, r, y);
	const float2 yz = quaternionPlaneEntries(y, z, r, x);
	const float3 diagonal(1.f - 2.f * (y * y + z * z), 1.f - 2.f * (x * x + z * z), 1.f - 2.f * (x * x + y * y));
	return mat3Columns(diagonal.x, xy.x, xz.y, xy.y, diagonal.y, yz.x, xz.x, yz.y, diagonal.z);
}

inline float4 quatToRotationBackward(float4 q, Mat3 g)
{
	const float twice_r = 2.f * q.x;
	const float3 twice_axis(2.f * q.y, 2.f * q.z, 2.f * q.w);
	const float symmetric_xy = g.c[1][0] + g.c[0][1];
	const float symmetric_xz = g.c[2][0] + g.c[0][2];
	const float symmetric_yz = g.c[1][2] + g.c[2][1];
	const float skew_xy = g.c[0][1] - g.c[1][0];
	const float skew_xz = g.c[2][0] - g.c[0][2];
	const float skew_yz = g.c[1][2] - g.c[2][1];
	return float4(
		twice_axis.z * skew_xy + twice_axis.y * skew_xz + twice_axis.x * skew_yz,
		twice_axis.y * symmetric_xy + twice_axis.z * symmetric_xz + twice_r * skew_yz
			- 4.f * q.y * (g.c[2][2] + g.c[1][1]),
		twice_axis.x * symmetric_xy + twice_r * skew_xz + twice_axis.z * symmetric_yz
			- 4.f * q.z * (g.c[2][2] + g.c[0][0]),
		twice_r * skew_xy + twice_axis.x * symmetric_xz + twice_axis.y * symmetric_yz
			- 4.f * q.w * (g.c[1][1] + g.c[0][0]));
}

inline float viewDirInverseLength(float x, float y, float z) { return rsqrtApprox(fma(z, z, fma(y, y, x * x))); }

inline float3 viewDirection(float3 delta, thread float& inverse)
{
	inverse = viewDirInverseLength(delta.x, delta.y, delta.z);
	return delta * inverse;
}

struct ShDirection { float x, y, z, xx, yy, zz, xy, yz, xz; };

inline ShDirection shDirection(float3 d)
{
	ShDirection s;
	s.x = d.x; s.y = d.y; s.z = d.z;
	s.xx = d.x * d.x; s.yy = d.y * d.y; s.zz = d.z * d.z;
	s.xy = d.x * d.y; s.yz = d.y * d.z; s.xz = d.x * d.z;
	return s;
}

inline float shRestBasis(int k, ShDirection d)
{
	switch (k)
	{
	case 0: return SH_C1 * -d.y;
	case 1: return SH_C1 * d.z;
	case 2: return SH_C1 * -d.x;
	case 3: return SH_C2[0] * d.xy;
	case 4: return SH_C2[1] * d.yz;
	case 5: return SH_C2[2] * (2.0f * d.zz - d.xx - d.yy);
	case 6: return SH_C2[3] * d.xz;
	case 7: return SH_C2[4] * (d.xx - d.yy);
	case 8: return SH_C3[0] * (d.y * (3.0f * d.xx - d.yy));
	case 9: return SH_C3[1] * (d.xy * d.z);
	case 10: return SH_C3[2] * (d.y * (4.0f * d.zz - d.xx - d.yy));
	case 11: return SH_C3[3] * (d.z * (2.0f * d.zz - 3.0f * d.xx - 3.0f * d.yy));
	case 12: return SH_C3[4] * (d.x * (4.0f * d.zz - d.xx - d.yy));
	case 13: return SH_C3[5] * (d.z * (d.xx - d.yy));
	default: return SH_C3[6] * (d.x * (d.xx - 3.0f * d.yy));
	}
}

inline float3 shRestBasisGradient(int k, ShDirection d)
{
	switch (k)
	{
	case 0: return SH_C1 * float3(0.0f, -1.0f, 0.0f);
	case 1: return SH_C1 * float3(0.0f, 0.0f, 1.0f);
	case 2: return SH_C1 * float3(-1.0f, 0.0f, 0.0f);
	case 3: return SH_C2[0] * float3(d.y, d.x, 0.0f);
	case 4: return SH_C2[1] * float3(0.0f, d.z, d.y);
	case 5: return SH_C2[2] * float3(-2.0f * d.x, -2.0f * d.y, 4.0f * d.z);
	case 6: return SH_C2[3] * float3(d.z, 0.0f, d.x);
	case 7: return SH_C2[4] * float3(2.0f * d.x, -2.0f * d.y, 0.0f);
	case 8: return SH_C3[0] * float3(6.0f * d.xy, 3.0f * (d.xx - d.yy), 0.0f);
	case 9: return SH_C3[1] * float3(d.yz, d.xz, d.xy);
	case 10: return SH_C3[2] * float3(-2.0f * d.xy, 4.0f * d.zz - d.xx - 3.0f * d.yy, 8.0f * d.yz);
	case 11: return SH_C3[3] * float3(-6.0f * d.xz, -6.0f * d.yz, 3.0f * (2.0f * d.zz - d.xx - d.yy));
	case 12: return SH_C3[4] * float3(4.0f * d.zz - 3.0f * d.xx - d.yy, -2.0f * d.xy, 8.0f * d.xz);
	case 13: return SH_C3[5] * float3(2.0f * d.xz, -2.0f * d.yz, d.xx - d.yy);
	default: return SH_C3[6] * float3(3.0f * (d.xx - d.yy), -6.0f * d.xy, 0.0f);
	}
}

inline bool gaussianVisible(const device uint* bits, uint idx) { return ((bits[idx >> 5] >> (idx & 31u)) & 1u) != 0u; }
inline bool viewVisible(uint views, int v) { return ((views >> uint(v)) & 1u) != 0u; }

// R[i * 3 + j] = M[i][j] (column i, row j), as upstream's quatToRotationRowMajor.
inline void quatToRotationRowMajor(float4 raw, thread float* R)
{
	const Mat3 M = quatToRotation(activateRotation(raw));
	for (int i = 0; i < 3; ++i)
		for (int j = 0; j < 3; ++j)
			R[i * 3 + j] = M.c[i][j];
}

// ---- exact rounding helpers (CUDA directed rounding without a Metal intrinsic) -------------------

// floor(a * b + c) where a * b is exact (b a power of two): CUDA computes floorf(__fmaf_rd(a, b, c)), and
// floor of a rounded-down sum is the floor of the exact sum. Here the sum is rounded to nearest and
// corrected with its exact error (TwoSum), which gives the same integer.
inline float floorScaledSumRd(float a, float b, float c)
{
	const float p = a * b;
	const float s = p + c;
	const float bb = s - p;
	const float err = (p - (s - bb)) + (c - bb);
	const float f = floor(s);
	return (f == s && err < 0.0f) ? f - 1.0f : f;
}

// ---- quantization.cuh -----------------------------------------------------------------------------

inline float hashUniform(uint h) { return float(h >> 8) * 5.9604644775390625e-8f; }

inline float roundingUniform(uint step, uint stream, uint gaussian)
{
	return hashUniform(pcgHash(step) + gaussian * 2882110345u + stream * 2360945575u);
}

inline float e4m3Pow2(int exponent) { return as_type<float>(uint(kFloatExponentBias + exponent) << kFloatExponentShift); }

inline int e4m3BlockExponent(float amax)
{
	const uint bits = as_type<uint>(amax);
	const int e = int(bits >> kFloatExponentShift) - kFloatExponentBias;
	return max((bits & kFloatMantissaMask) <= kE4m3ExponentMantissaCutoff ? e - 8 : e - 7, kMinBlockExponent);
}

inline int e4m3ExponentByte(uint word, int c)
{
	const int s = int(char(uchar(word >> uint(8 * c))));
	return max(s, kMinBlockExponent);
}

inline uint e4m3PackExponents(int s0, int s1, int s2, int s3)
{
	return (uint(s0) & 0xffu) | ((uint(s1) & 0xffu) << 8) | ((uint(s2) & 0xffu) << 16) | ((uint(s3) & 0xffu) << 24);
}

// FP8 E4M3 (bias 7, no infinities, 0x7f/0xff NaN) decode, exact.
inline float e4m3Decode(uint byte)
{
	const uint code = byte & 0x7fu;
	const float value = code < 8u ? float(code) * kE4m3MinSubnormal
		: as_type<float>(code == 0x7fu ? 0x7fc00000u : (code << 20) + (120u << 23));
	return as_type<float>(as_type<uint>(value) | ((byte & 0x80u) << 24));
}

// __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3): round to nearest even, saturate to ±448, NaN → NaN.
inline uint e4m3EncodeRne(float x)
{
	const uint bits = as_type<uint>(x);
	const uint magnitude = bits & 0x7fffffffu;
	const uint normal = min(((magnitude + 0x7ffffu + ((magnitude >> 20) & 1u)) >> 20) - (120u << 3), 0x7eu);
	const uint code = magnitude < 0x3c800000u ? uint(rint(as_type<float>(magnitude) * 512.0f)) : normal;
	return magnitude > 0x7f800000u ? 0x7fu : ((bits >> 24) & 0x80u) | code;
}

// An appearance Adam word: the scaled first moments of red, green and blue, and the code of the shared root.
inline uint quantizeAppearanceWord(const thread float* scaled_m1, uint root_code)
{
	return e4m3EncodeRne(scaled_m1[0]) | (e4m3EncodeRne(scaled_m1[1]) << 8) | (e4m3EncodeRne(scaled_m1[2]) << 16) | (root_code << 24);
}

inline void dequantizeWord(uint word, uint exponents, thread float* value)
{
	value[0] = e4m3Decode(word & 0xffu) * e4m3Pow2(e4m3ExponentByte(exponents, 0));
	value[1] = e4m3Decode((word >> 8) & 0xffu) * e4m3Pow2(e4m3ExponentByte(exponents, 1));
	value[2] = e4m3Decode((word >> 16) & 0xffu) * e4m3Pow2(e4m3ExponentByte(exponents, 2));
	value[3] = e4m3Decode(word >> 24) * e4m3Pow2(e4m3ExponentByte(exponents, 3));
}

// The fp8 code of upstream's roundStochasticNonNegative(y, u): y >= 0 rounded down after adding u units in the last place, at
// most the largest finite value, and not to zero unless y is.
inline uint roundStochasticCode(float y, float u)
{
	const int e = max(int(as_type<uint>(y) >> 23) - 127, -6);
	const uint code = min((uint(e + 6) << 3) + uint(floorScaledSumRd(y, e4m3Pow2(3 - e), u)), 0x7eu);
	return y > 0.0f ? max(code, 1u) : code;
}

inline int shRestExponent(float amax)
{
	const uint bits = as_type<uint>(amax);
	const int e = int(bits >> kFloatExponentShift) - kFloatExponentBias;
	return max((bits & kFloatMantissaMask) <= kShRestExponentMantissaCutoff
		? e - kShRestSmallMantissaShift : e - kShRestLargeMantissaShift, kMinBlockExponent);
}

inline char quantizeShRest(float value, int exponent, float u)
{
	return char(int(floorScaledSumRd(value, e4m3Pow2(-exponent), u)));
}

inline float shRestScale(uint word, int k)
{
	const int exponent = int(char(uchar(word >> uint(8 * k))));
	return as_type<float>(uint(kFloatExponentBias + exponent) << kFloatExponentShift);
}

// Records of [Gaussians, rows]: the rows of one 32-Gaussian block follow each other, 32 elements per row.
inline uint recordRowOffset(uint rows, uint row, uint gaussian)
{
	return exponentBlockFirstGaussian(gaussian) * rows + row * uint(kExponentBlockGaussians);
}

// Each SH coefficient stores a row pair of interleaved red and green values, then a blue row.
inline uint shRestRowOffset(uint coefficient, uint gaussian)
{
	return recordRowOffset(kShRestRows, coefficient * kShChannels, gaussian);
}
constant constexpr uint kShBlueOffset = 2 * kExponentBlockGaussians;

inline float3 readShRest(const device char* sh_rest, uint idx, int c)
{
	const uint word = *reinterpret_cast<const device uint*>(
		sh_rest + recordRowOffset(kShRestRows, kShRestValues, idx) + uint(c) * kShExponentWordBytes);
	const device char* coefficient = sh_rest + shRestRowOffset(uint(c), idx);
	const uint lane = idx & uint(kExponentBlockGaussians - 1);
	const ushort red_green = reinterpret_cast<const device ushort*>(coefficient)[lane];
	return float3(float(char(uchar(red_green & 0xffu))) * shRestScale(word, 0),
		float(char(uchar(red_green >> 8))) * shRestScale(word, 1),
		float(coefficient[kShBlueOffset + lane]) * shRestScale(word, 2));
}

// Main Adam groups: one ushort (moment1 byte, root byte) per element, 8-byte exponent record per block.
inline uint2 loadGroupExponents(const device char* exponents, uint block_first_gaussian)
{
	return *reinterpret_cast<const device uint2*>(exponents + recordOffset(block_first_gaussian));
}

inline void mainDequantize(ushort word, uint2 record, int k, thread float& moment1, thread float& root)
{
	moment1 = e4m3Decode(uint(word) & 0xffu) * e4m3Pow2(e4m3ExponentByte(record.x, k));
	root = e4m3Decode(uint(word) >> 8) * e4m3Pow2(e4m3ExponentByte(record.y, k));
}

inline ushort mainQuantize(float moment1, int m1_exponent, uint root_code)
{
	return ushort(e4m3EncodeRne(moment1 * e4m3Pow2(-m1_exponent)) | (root_code << 8));
}

// ---- splat records (rasterizer.h) -----------------------------------------------------------------

// Mean2DConicOpacity: float2 xy, half2 (conic a, b) and half2 (conic c, opacity), conic in -0.5·log2e units.
struct Mean2DConicOpacity
{
	float2 xy;
	half2 conic_ab;
	half2 conic_c_opacity;
};

// RGBOpacity: half2 (r, g), half2 (b, opacity exponent).
struct RGBOpacity
{
	half2 rg;
	half2 bo;
};

// Mean2DConicColorGrad: 8 floats (dL/dmean2D xy, dL/dconic abc, dL/dcolor rgb).
constant constexpr int kProjectedGradRecordFloats = 8;

// ---- simdgroup helpers ----------------------------------------------------------------------------

inline uint ballot(bool predicate)
{
	return uint(uint64_t(simd_vote::vote_t(simd_ballot(predicate))));
}
