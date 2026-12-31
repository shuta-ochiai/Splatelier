// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Preprocess and pair keys of the InstantGS port. Ported from InstantGS (Apache-2.0, Copyright 2026 Jongyoon
// Kim and Jungdam Won): rasterizer/projection.cuh, rasterizer/tile_walk.cuh, the preprocess of
// rasterizer/forward.cu and duplicateWithKeys of rasterizer/binning.cu. Both of upstream's paths: the exact-count
// path (count tiles, scan, duplicate keys) seeds each draw size, then the capacity path (preprocess with
// EMIT: block-reserved key slots, large splats queued for the large-splat walk) writes the same keys into a
// buffer sized from the previous draws, its pair count published for the overflow check.

// ---- projection.cuh -------------------------------------------------------------------------------

// The near plane: upstream's 0.2, or the app variant's (InstantGSVariant.nearPlane) when function constant 5 is set.
constant float kNearPlaneValue [[function_constant(5)]];
constant float kNearPlane = is_function_constant_defined(kNearPlaneValue) ? kNearPlaneValue : 0.2f;
constant constexpr float kFilterVariance = 0.1f;

struct ViewIntrinsics
{
	float limx, limy, focal_x, focal_y, inv_tan_fovx, inv_tan_fovy;
};

constant constexpr int kMinAlphaExponent = 8;
constant constexpr float kMinAlphaLog2 = -8.0f;
constant constexpr int kInverseMinAlpha = 1 << kMinAlphaExponent;
constant constexpr float kMaxAlpha = (float(kInverseMinAlpha) - 1.0f) / float(kInverseMinAlpha);
constant constexpr float kStopTransmittance = kHalfColorScale / 8192.0f;
constant constexpr float kConicLog2Scale = -0.5f * kLog2e;
constant constexpr float kMinCholeskyPivot = 5.9604644775390625e-08f;

inline bool inFrontOfNearPlane(float3 p_orig, const thread float* view, thread float3& p_view)
{
	p_view.z = view[2] * p_orig.x + view[6] * p_orig.y + view[10] * p_orig.z + view[14];
	if (!(p_view.z > kNearPlane))
		return false;
	p_view.x = view[0] * p_orig.x + view[4] * p_orig.y + view[8] * p_orig.z + view[12];
	p_view.y = view[1] * p_orig.x + view[5] * p_orig.y + view[9] * p_orig.z + view[13];
	return true;
}

inline float2 perspectiveRatios(float3 t, float inv_tz) { return float2(t.x * inv_tz, t.y * inv_tz); }

inline float2 clampCovarianceRatios(float2 ratios, ViewIntrinsics intrinsics)
{
	return float2(min(intrinsics.limx, max(-intrinsics.limx, ratios.x)),
		min(intrinsics.limy, max(-intrinsics.limy, ratios.y)));
}

inline float3 clampCovarianceMean(float2 ratios, float z, ViewIntrinsics intrinsics)
{
	const float2 clamped = clampCovarianceRatios(ratios, intrinsics);
	return float3(clamped.x * z, clamped.y * z, z);
}

inline float3 projectAxis(float3 scale, Mat3 R, float3 axis)
{
	return scale * (R.c[0] * axis.x + R.c[1] * axis.y + R.c[2] * axis.z);
}

struct ProjectedCov { float3 T0, T1, u0, u1; };

inline ProjectedCov projectCov(float3 t, float inv_tz, ViewIntrinsics intrinsics, float3 scale, Mat3 R,
	const thread float* view)
{
	const float focal_x = intrinsics.focal_x, focal_y = intrinsics.focal_y;
	const float J00 = focal_x * inv_tz;
	const float J02 = -(focal_x * t.x) * (inv_tz * inv_tz);
	const float J11 = focal_y * inv_tz;
	const float J12 = -(focal_y * t.y) * (inv_tz * inv_tz);
	ProjectedCov pc;
	pc.T0 = float3(view[0] * J00 + view[2] * J02, view[4] * J00 + view[6] * J02, view[8] * J00 + view[10] * J02);
	pc.T1 = float3(view[1] * J11 + view[2] * J12, view[5] * J11 + view[6] * J12, view[9] * J11 + view[10] * J12);
	pc.u0 = projectAxis(scale, R, pc.T0);
	pc.u1 = projectAxis(scale, R, pc.T1);
	return pc;
}

inline float3 projectedCovEntries(ProjectedCov pc) { return float3(dot3(pc.u0, pc.u0), dot3(pc.u0, pc.u1), dot3(pc.u1, pc.u1)); }

inline Mean2DConicOpacity packConicOpacity(float2 xy, float3 conic, half opacity)
{
	Mean2DConicOpacity m;
	m.xy = xy;
	m.conic_ab = half2(half(kConicLog2Scale * conic.x), half(kConicLog2Scale * conic.y));
	m.conic_c_opacity = half2(half(kConicLog2Scale * conic.z), opacity);
	return m;
}

inline float4 unpackConicOpacity(Mean2DConicOpacity m)
{
	return float4(float(m.conic_ab.x), float(m.conic_ab.y), float(m.conic_c_opacity.x), float(m.conic_c_opacity.y));
}

inline float4 negatedConicOpacity(Mean2DConicOpacity m)
{
	const float4 c = unpackConicOpacity(m);
	return float4(-c.x, -c.y, -c.z, c.w);
}

struct ConicCholesky { float s, w, t; };

inline ConicCholesky conicCholesky(float4 conic)
{
	const float a = max(-conic.x, kMinCholeskyPivot);
	const float inv_s = rsqrtApprox(a);
	const float w = -conic.y * inv_s;
	ConicCholesky f;
	f.s = a * inv_s;
	f.w = w;
	f.t = sqrtApprox(max(fma(-w, w, -conic.z), 0.0f));
	return f;
}

// ---- tile_walk.cuh --------------------------------------------------------------------------------

inline float2 computeEllipseIntersection(float4 con_o, float disc, float t, float2 p, bool along_y, float u_line,
	float inv_a_v)
{
	const float h = u_line - (along_y ? p.y : p.x);
	const float a_v = along_y ? con_o.x : con_o.z;
	// A tile edge at a rounded projection limit can lie just beyond tangency.
	const float root = sqrtApprox(max(0.0f, disc * h * h + t * a_v));
	const float p_v = along_y ? p.x : p.y;
	return float2((-con_o.y * h - root) * inv_a_v + p_v, (-con_o.y * h + root) * inv_a_v + p_v);
}

inline ulong packBinningKeyPayload(ulong key, uint value, int packed_begin_bit, int packed_end_bit)
{
	const ulong low_mask = (ulong(1) << packed_begin_bit) - 1ul;
	const ulong payload = ulong(value);
	const ulong sorted_mask = ((ulong(1) << packed_end_bit) - 1ul) & ~low_mask;
	return (key & sorted_mask) | (payload & low_mask) | ((payload >> packed_begin_bit) << packed_end_bit);
}

inline uint encodePackedSortDepth(float depth, int packed_begin_bit, float depth_scale)
{
	const int depth_bits = kPairKeyDepthBudget - packed_begin_bit;
	const uint max_depth_key = (uint(1) << depth_bits) - 1u;
	const float q = divApprox(depth, depth + depth_scale);
	const uint depth_key = min(uint(floor(q * float(uint(1) << depth_bits))), max_depth_key);
	return depth_key << packed_begin_bit;
}

inline ulong packedBinningSentinelKey(int packed_begin_bit, int packed_end_bit)
{
	ulong key = ulong(0xFFFFFFFFu) << kPairKeyDepthBudget;
	key |= ulong(as_type<uint>(FLT_MAX));
	return packBinningKeyPayload(key, 0xFFFFFFFFu, packed_begin_bit, packed_end_bit);
}

struct TileWalkGeometry
{
	bool valid;
	bool along_y;
	float disc, t;
	float inv_a_v;
	float2 lo, hi;
	float u_at_v_lo, u_at_v_hi;
	int2 rect_lo, rect_hi;
	int2 cut_lo, cut_hi;
};

inline int2 sliceTiles(TileWalkGeometry g, float u0, float u1, float2 lower, float2 upper, float inv_tile_v,
	int2 rect_lo, int2 rect_hi)
{
	const bool holds_v_lo = u0 <= g.u_at_v_lo && g.u_at_v_lo < u1;
	const bool holds_v_hi = u0 <= g.u_at_v_hi && g.u_at_v_hi < u1;
	const float v_lo = holds_v_lo ? g.lo.y : min(lower.x, upper.x);
	const float v_hi = holds_v_hi ? g.hi.y : max(lower.y, upper.y);
	return int2(max(rect_lo.y, min(rect_hi.y, int(v_lo * inv_tile_v))),
		min(rect_hi.y, max(rect_lo.y, int(v_hi * inv_tile_v + 1))));
}

inline uint walkTileId(bool along_y, int u, int v, uint grid_x) { return along_y ? uint(u) * grid_x + uint(v) : uint(v) * grid_x + uint(u); }
inline ulong tileKey(uint base, uint tile) { return ulong(base + tile) << kPairKeyDepthBudget; }

inline float2 firstSpan(TileWalkGeometry g, float4 con_o, float2 p, float u)
{
	return g.lo.x <= u ? computeEllipseIntersection(con_o, g.disc, g.t, p, g.along_y, u, g.inv_a_v)
		: float2(g.hi.y, g.lo.y);
}

constant constexpr float kCutoffMarginBase = 0.0625f;
constant constexpr float kCutoffMarginTerms = 1.0f / 262144.0f;

inline TileWalkGeometry prepareTileWalk(float2 p, float4 con_o, uint2 grid, float compact_box_mult, float2 last_pixel)
{
	TileWalkGeometry g;
	g.valid = false;
	const float disc = con_o.y * con_o.y - con_o.x * con_o.z;
	const float t_full = log2Approx(con_o.w * float(kInverseMinAlpha));
	const float t = compact_box_mult * t_full;
	if (!(con_o.x > 0.0f && disc < 0.0f && isfinite(disc) && t >= 0.0f && isfinite(t)))
		return g;

	// For q^T Q q <= t, the squared coordinate radii are the diagonal of t Q^-1.
	const float inv_neg_disc = rcpApprox(-disc);
	const float scale = t * inv_neg_disc;
	const float2 radius = float2(sqrtApprox(scale * con_o.z), sqrtApprox(scale * con_o.x));
	const float2 lo = float2(p.x - radius.x, p.y - radius.y);
	const float2 hi = float2(p.x + radius.x, p.y + radius.y);

	const int2 rect_lo = int2(max(0, min(int(grid.x), int(lo.x / float(BLOCK_X)))),
		max(0, min(int(grid.y), int(lo.y / float(BLOCK_Y)))));
	const int2 rect_hi = int2(max(0, min(int(grid.x), int(hi.x / float(BLOCK_X) + 1))),
		max(0, min(int(grid.y), int(hi.y / float(BLOCK_Y) + 1))));
	const int tiles_x = rect_hi.x - rect_lo.x;
	const int tiles_y = rect_hi.y - rect_lo.y;
	if (tiles_x * tiles_y == 0)
		return g;

	const float cut_t = t_full + kCutoffMarginBase + kCutoffMarginTerms
		* (8.0f * con_o.x * con_o.z * inv_neg_disc * t_full + 256.0f * con_o.x + 64.0f * con_o.z);
	const float half_x = sqrtApprox(cut_t * con_o.z * inv_neg_disc);
	const float half_y = sqrtApprox(cut_t * con_o.x * inv_neg_disc);
	const int2 pix_min = int2(int(max(ceil(p.x - half_x), 0.0f)), int(max(ceil(p.y - half_y), 0.0f)));
	const int2 pix_max = int2(int(min(floor(p.x + half_x), last_pixel.x)), int(min(floor(p.y + half_y), last_pixel.y)));
	const int2 cut_lo = int2(max(rect_lo.x, pix_min.x >> 4), max(rect_lo.y, pix_min.y >> 3));
	int2 cut_hi = int2(min(rect_hi.x, (pix_max.x >> 4) + 1), min(rect_hi.y, (pix_max.y >> 3) + 1));
	if (pix_min.x > pix_max.x || pix_min.y > pix_max.y)
		cut_hi.x = cut_lo.x;

	const bool along_y = tiles_y < tiles_x;
	// At each v extremum the u derivative vanishes, so a_u * du + b * dv = 0.
	const float u = along_y ? p.y : p.x;
	const float radius_v = along_y ? radius.x : radius.y;
	const float inv_a_u = rcpApprox(along_y ? con_o.z : con_o.x);
	const float shift = con_o.y * radius_v * inv_a_u;
	g.along_y = along_y;
	g.disc = disc;
	g.t = t;
	g.inv_a_v = rcpApprox(along_y ? con_o.x : con_o.z);
	g.lo = along_y ? lo.yx : lo;
	g.hi = along_y ? hi.yx : hi;
	g.u_at_v_lo = u + shift;
	g.u_at_v_hi = u - shift;
	g.rect_lo = along_y ? rect_lo.yx : rect_lo;
	g.rect_hi = along_y ? rect_hi.yx : rect_hi;
	g.cut_lo = along_y ? cut_lo.yx : cut_lo;
	g.cut_hi = along_y ? cut_hi.yx : cut_hi;
	g.valid = true;
	return g;
}

enum TileWalkMode { WalkCount = 0, WalkTestRectangle = 1, WalkEmit = 2 };

struct PairKeyEmit
{
	device ulong* keys;
	uint off, idx, tile_base, max_emit;
	float depth, depth_scale;
	int packed_begin_bit, packed_end_bit;
};

inline uint processTiles(int purpose, TileWalkGeometry g, float4 con_o, float2 p, uint2 grid, PairKeyEmit emit)
{
	const int2 rect_lo = purpose == WalkTestRectangle ? g.rect_lo : g.cut_lo;
	const int2 rect_hi = purpose == WalkTestRectangle ? g.rect_hi : g.cut_hi;
	const float tile_u = g.along_y ? float(BLOCK_Y) : float(BLOCK_X);
	const float inv_tile_v = g.along_y ? 1.0f / float(BLOCK_X) : 1.0f / float(BLOCK_Y);
	ulong key_without_tile = 0ul;
	if (purpose == WalkEmit)
	{
		const uint depth_key = encodePackedSortDepth(emit.depth, emit.packed_begin_bit, emit.depth_scale);
		key_without_tile = packBinningKeyPayload(ulong(depth_key), emit.idx, emit.packed_begin_bit, emit.packed_end_bit);
	}
	const float2 empty_span = float2(g.hi.y, g.lo.y);
	float u0 = float(rect_lo.x) * tile_u;
	float2 lower = firstSpan(g, con_o, p, u0);
	float2 upper = empty_span;
	uint touched = 0, off = emit.off;
	for (int u = rect_lo.x; u < rect_hi.x; ++u)
	{
		const float u1 = u0 + tile_u;
		if (u1 <= g.hi.x)
			upper = computeEllipseIntersection(con_o, g.disc, g.t, p, g.along_y, u1, g.inv_a_v);
		const int2 tiles = sliceTiles(g, u0, u1, lower, upper, inv_tile_v, rect_lo, rect_hi);
		if (purpose == WalkEmit)
		{
			for (int v = tiles.x; v < tiles.y; ++v)
				if (++touched <= emit.max_emit)
					emit.keys[off++] = key_without_tile | tileKey(emit.tile_base, walkTileId(g.along_y, u, v, grid.x));
		}
		else
			touched += uint(max(0, tiles.y - tiles.x));
		if (purpose == WalkTestRectangle && touched != 0)
			break;
		lower = upper;
		u0 = u1;
	}
	return touched;
}

// The tiles `processTiles` emits (within the cut), given to `visit` one after the other. A single loop, so that the lanes
// of a SIMD group stay busy although their splats have slices of different lengths.
template <typename Visitor>
inline void visitTiles(TileWalkGeometry g, float4 con_o, float2 p, uint grid_x, thread Visitor& visit)
{
	const float tile_u = g.along_y ? float(BLOCK_Y) : float(BLOCK_X);
	const float inv_tile_v = g.along_y ? 1.0f / float(BLOCK_X) : 1.0f / float(BLOCK_Y);
	float u0 = float(g.cut_lo.x) * tile_u;
	float2 lower = firstSpan(g, con_o, p, u0);
	float2 upper = float2(g.hi.y, g.lo.y);
	int u = g.cut_lo.x;
	int2 tiles = int2(0);
	for (;;)
	{
		if (tiles.x >= tiles.y)
		{
			if (u >= g.cut_hi.x)
				break;
			const float u1 = u0 + tile_u;
			if (u1 <= g.hi.x)
				upper = computeEllipseIntersection(con_o, g.disc, g.t, p, g.along_y, u1, g.inv_a_v);
			tiles = sliceTiles(g, u0, u1, lower, upper, inv_tile_v, g.cut_lo, g.cut_hi);
			lower = upper;
			u0 = u1;
			++u;
		}
		if (tiles.x < tiles.y)
			visit(walkTileId(g.along_y, u - 1, tiles.x++, grid_x));
	}
}

inline bool rectangleTouched(TileWalkGeometry g, float2 p, float4 con_o, uint2 grid)
{
	PairKeyEmit none;
	none.keys = nullptr;
	none.off = 0; none.idx = 0; none.tile_base = 0; none.max_emit = 0;
	none.depth = 0; none.depth_scale = 0; none.packed_begin_bit = 0; none.packed_end_bit = 0;
	return processTiles(WalkTestRectangle, g, con_o, p, grid, none) != 0u;
}

inline void padSentinels(device ulong* keys, uint base, uint from, uint to, int packed_begin_bit, int packed_end_bit)
{
	const ulong sentinel = packedBinningSentinelKey(packed_begin_bit, packed_end_bit);
	for (uint f = from; f < to; ++f)
		keys[base + f] = sentinel;
}

inline void writePairKeys(float2 p, float4 con_o, uint2 grid, float compact_box_mult, float2 last_pixel, PairKeyEmit emit)
{
	const TileWalkGeometry geometry = prepareTileWalk(p, con_o, grid, compact_box_mult, last_pixel);
	const uint written = geometry.valid ? processTiles(WalkEmit, geometry, con_o, p, grid, emit) : 0u;
	if (written != emit.max_emit)
		padSentinels(emit.keys, emit.off, written, emit.max_emit, emit.packed_begin_bit, emit.packed_end_bit);
}

// ---- forward.cu preprocess -----------------------------------------------------------------------

inline half opacityExponent(half opacity) { return half(log2Approx(min(float(opacity), kMaxAlpha))); }

inline float3 computeColorFromSH(uint idx, int deg, float3 pos, float3 campos, const device float* dc,
	const device char* sh_rest, thread uint& clamp_bits)
{
	float3 result = SH_C0 * float3(dc[3 * idx], dc[3 * idx + 1], dc[3 * idx + 2]);
	if (deg > 0)
	{
		float inverse;
		const ShDirection d = shDirection(viewDirection(pos - campos, inverse));
		const int coefficients = shRestCoefficients(deg);
		if (coefficients == kShRestCoefficients)   // a loop the compiler can unroll
			for (int k = 0; k < kShRestCoefficients; ++k)
				result = result + shRestBasis(k, d) * readShRest(sh_rest, idx, k);
		else
			for (int k = 0; k < coefficients; ++k)
				result = result + shRestBasis(k, d) * readShRest(sh_rest, idx, k);
	}
	result += 0.5f;
	clamp_bits = (result.x < 0 ? 1u : 0u) | (result.y < 0 ? 2u : 0u) | (result.z < 0 ? 4u : 0u);
	return max(result, float3(0.0f));
}

inline float4 computeCov2D(float3 t, float inv_tz, ViewIntrinsics intrinsics, float3 scale, float4 rotation,
	const thread float* viewmatrix)
{
	const float3 clamped = clampCovarianceMean(perspectiveRatios(t, inv_tz), t.z, intrinsics);
	const Mat3 R = quatToRotation(rotation);
	const float3 cov = projectedCovEntries(projectCov(clamped, inv_tz, intrinsics, scale, R, viewmatrix));
	const float kDeterminantFloor = 1e-6f;
	const float det_cov = max(kDeterminantFloor, cov.x * cov.z - cov.y * cov.y);
	return float4(cov.x + kFilterVariance, cov.y, cov.z + kFilterVariance, det_cov);
}

constant constexpr float kOffGridVarianceMargin = 1.001f;
constant constexpr float kOffGridSlack = 16.0f;
constant constexpr float kOffGridMaxVariance = 1.0e4f;
constant constexpr float kOffGridMaxCentre = 16777216.0f;
constant constexpr float kOffGridConditionBound = 256.0f;

// Parameter structs hold only 4-byte scalars, so the host packs them as a flat word array.
struct OffGridBounds
{
	float grid_max_x, grid_max_y;
	float slack_max_x, slack_max_y;
	float tmax_rotation;
	float tmax_covariance;
};

inline bool offTileGridForAnyRotation(float3 p_view, float inv_z, float2 p, float3 s, const thread float* view,
	ViewIntrinsics intrinsics, float compact_box_mult, OffGridBounds bounds, thread bool& centre_off)
{
	const float gx = bounds.grid_max_x;
	const float gy = bounds.grid_max_y;
	if (p.x >= -kOffGridSlack && p.x < bounds.slack_max_x && p.y >= -kOffGridSlack && p.y < bounds.slack_max_y)
		return false;
	if (!(compact_box_mult > 0.0f && fabs(p.x) < kOffGridMaxCentre && fabs(p.y) < kOffGridMaxCentre))
		return false;
	centre_off = true;
	const float smax = max(s.x, max(s.y, s.z));
	const float2 clamped = clampCovarianceRatios(perspectiveRatios(p_view, inv_z), intrinsics);
	const float ux0 = view[0] - clamped.x * view[2], ux1 = view[4] - clamped.x * view[6],
		ux2 = view[8] - clamped.x * view[10];
	const float uy0 = view[1] - clamped.y * view[2], uy1 = view[5] - clamped.y * view[6],
		uy2 = view[9] - clamped.y * view[10];
	const float jx = intrinsics.focal_x * inv_z;
	const float jy = intrinsics.focal_y * inv_z;
	const float smax_sq = smax * smax * kOffGridVarianceMargin;
	const float bx = jx * jx * (ux0 * ux0 + ux1 * ux1 + ux2 * ux2) * smax_sq + kFilterVariance;
	const float by = jy * jy * (uy0 * uy0 + uy1 * uy1 + uy2 * uy2) * smax_sq + kFilterVariance;
	if (!(bx <= kOffGridMaxVariance && by <= kOffGridMaxVariance))
		return false;
	const float ex = 2.0f * sqrtApprox(bounds.tmax_rotation * bx) + kOffGridSlack;
	const float ey = 2.0f * sqrtApprox(bounds.tmax_rotation * by) + kOffGridSlack;
	return p.x + ex < 0.0f || p.x - ex >= gx || p.y + ey < 0.0f || p.y - ey >= gy;
}

inline bool offTileGridForCovariance(float2 p, float4 cov, float det, OffGridBounds bounds)
{
	const float diagonal = cov.x * cov.z;
	if (!(cov.x <= kOffGridMaxVariance && cov.z <= kOffGridMaxVariance && diagonal <= kOffGridConditionBound * det))
		return false;
	const float t = bounds.tmax_covariance * divApprox(det, det - diagonal * (1.0f / 500.0f));
	const float ex = sqrtApprox(t * cov.x) + kOffGridSlack;
	const float ey = sqrtApprox(t * cov.z) + kOffGridSlack;
	return p.x + ex < 0.0f || p.x - ex >= bounds.grid_max_x || p.y + ey < 0.0f || p.y - ey >= bounds.grid_max_y;
}

inline float2 projectToPixel(float3 p_view, float inv_z, ViewIntrinsics intrinsics, float2 image_centre)
{
	return float2(fma(intrinsics.focal_x * p_view.x, inv_z, image_centre.x),
		fma(intrinsics.focal_y * p_view.y, inv_z, image_centre.y));
}

// Per-draw constants. Cameras of a batch draw are flat (the tiles of view v follow those of view v - 1).
struct PreprocessParams
{
	uint B, P, D;
	float compact_box_mult;
	float image_centre_x, image_centre_y;
	float last_pixel_x, last_pixel_y;
	uint grid_x, grid_y;
	uint store_cov2D;     // 1: write cov2D_depth (frequency statistics draws)
	uint store_visibility;  // 1: write visibility and clamp bits (training)
	OffGridBounds off_grid;
	ViewIntrinsics intrinsics[kMaxBatchViews];
	uint image_indices[kMaxBatchViews];
	// capacity path (EMIT)
	uint emit_cap, counted_large_cap;
	float depth_scale;
	int packed_begin_bit, packed_end_bit;
};

constant constexpr uint kPreprocessThreads = 64;

// ---- forward.cu capacity path (EMIT) -------------------------------------------------------------

constant bool kEmit [[function_constant(4)]];
// The pairs go to their tiles' lists (igs_tile_lists.metal): this pass counts each tile's and lists the splats that have any.
constant bool kTileListsValue [[function_constant(9)]];
constant bool kTileLists = is_function_constant_defined(kTileListsValue) && kTileListsValue;
constant constexpr uint kLargeSplatTiles = 64u;
constant constexpr int kMaxCountedSlices = 16;
constant constexpr uint kLargeSplatThreads = 128u;
constant constexpr uint kLargeSplatWarps = kLargeSplatThreads / 32u;
// emit_counter words: pairs, counted large splats, uncounted large splats; with tile lists: pairs, small splats, large ones.
constant constexpr uint kEmitPairs = 0u, kEmitCountedLarge = 1u, kEmitUncountedLarge = 2u, kEmitCounterWords = 3u;

// The uncounted items (one uint2 per splat) follow the counted uint4 items.
inline device uint2* uncountedLargeList(device uint4* large_splat_list, uint counted_large_cap)
{
	return reinterpret_cast<device uint2*>(large_splat_list) + size_t(counted_large_cap) * 2u;
}

// reserveBlockPairs: one atomic per block on the pair counter; each thread's slots follow the block's exclusive
// prefix of the pair counts.
inline uint reserveBlockPairs(uint count, device atomic_uint* emit_counter, uint tid, uint lane,
	threadgroup uint* warp_base)
{
	constexpr uint kWarps = kPreprocessThreads / 32u;
	const uint inclusive = simd_prefix_inclusive_sum(count);
	if (lane == 31u)
		warp_base[tid >> 5] = inclusive;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (tid < 32u)
	{
		const uint warp_total = lane < kWarps ? warp_base[lane] : 0u;
		const uint through = simd_prefix_inclusive_sum(warp_total);
		const uint total = simd_shuffle(through, ushort(kWarps - 1u));
		uint block_base = 0u;
		if (lane == 0u && total != 0u)
			block_base = atomic_fetch_add_explicit(emit_counter + kEmitPairs, total, memory_order_relaxed);
		block_base = simd_shuffle(block_base, ushort(0));
		if (lane < kWarps)
			warp_base[lane] = block_base + through - warp_total;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return count != 0u ? warp_base[tid >> 5] + inclusive - count : 0u;
}

inline void emitPackedPairs(constant PreprocessParams& a, float depth, uint tiles_count, Mean2DConicOpacity m,
	uint splat, uint off, uint cam, device ulong* keys, device atomic_uint* emit_counter, device uint4* large_splat_list)
{
	if (off >= a.emit_cap)
		return;
	if (tiles_count > a.emit_cap - off)
	{
		padSentinels(keys, 0u, off, a.emit_cap, a.packed_begin_bit, a.packed_end_bit);
		return;
	}
	if (tiles_count > kLargeSplatTiles)
	{
		const uint item = atomic_fetch_add_explicit(emit_counter + kEmitCountedLarge, 1u, memory_order_relaxed);
		if (item < a.counted_large_cap)
		{
			large_splat_list[item] = uint4(splat, off, tiles_count,
				encodePackedSortDepth(depth, a.packed_begin_bit, a.depth_scale));
			return;
		}
	}
	PairKeyEmit emit;
	emit.keys = keys;
	emit.off = off;
	emit.idx = splat;
	emit.tile_base = cam * (a.grid_x * a.grid_y);
	emit.max_emit = tiles_count;
	emit.depth = depth;
	emit.depth_scale = a.depth_scale;
	emit.packed_begin_bit = a.packed_begin_bit;
	emit.packed_end_bit = a.packed_end_bit;
	writePairKeys(m.xy, negatedConicOpacity(m), uint2(a.grid_x, a.grid_y), a.compact_box_mult,
		float2(a.last_pixel_x, a.last_pixel_y), emit);
}

struct TileCount
{
	device atomic_uint* counts;
	void operator()(uint tile) { atomic_fetch_add_explicit(counts + tile, 1u, memory_order_relaxed); }
};

// The exact-count preprocess (upstream preprocessCUDA<EMIT=false>): one thread per (camera, Gaussian), the
// 32 lanes of a SIMD group being 32 consecutive Gaussians of one camera, which the visibility ballots need.
kernel void igs_preprocess(
	const device float* orig_points [[buffer(0)]],
	const device float* scales [[buffer(1)]],
	const device float4* rotations [[buffer(2)]],
	const device float* opacities [[buffer(3)]],
	const device float* dc [[buffer(4)]],
	const device char* sh_rest [[buffer(5)]],
	const device float* viewmatrices [[buffer(6)]],
	const device float* campos [[buffer(7)]],
	constant PreprocessParams& a [[buffer(8)]],
	device Mean2DConicOpacity* means2D_conic_opacity [[buffer(9)]],
	device RGBOpacity* rgb_opacity [[buffer(10)]],
	device uint* tiles_touched [[buffer(11)]],
	device float* cov2D_depth [[buffer(12)]],
	device uint* visibility_filter_bits [[buffer(13)]],
	device uint* clamped_bits [[buffer(14)]],
	device ulong* point_list_keys_unsorted [[buffer(15), function_constant(kEmit)]],
	device atomic_uint* emit_counter [[buffer(16), function_constant(kEmit)]],
	device uint4* large_splat_list [[buffer(17), function_constant(kEmit)]],
	device atomic_uint* list_counter [[buffer(18), function_constant(kTileLists)]],
	device atomic_uint* tile_counts [[buffer(19), function_constant(kTileLists)]],
	device uint2* splat_list [[buffer(20), function_constant(kTileLists)]],
	uint block [[threadgroup_position_in_grid]],
	uint thread_index [[thread_index_in_threadgroup]],
	uint lane [[thread_index_in_simdgroup]])
{
	const uint cam = block % a.B;
	const uint idx = (block / a.B) * kPreprocessThreads + thread_index;
	uint clamp_bits = 0u;
	bool visible = false;
	float pair_depth = 0.0f;
	uint pair_tiles = 0u;
	Mean2DConicOpacity pair_m;
	if (idx < a.P)
	{
		const uint splat = cam * a.P + idx;
		const uint image_index = a.image_indices[cam];
		float view[16];
		for (int k = 0; k < 16; ++k)
			view[k] = viewmatrices[image_index * 16 + k];
		const float3 cam_pos = float3(campos[3 * image_index], campos[3 * image_index + 1], campos[3 * image_index + 2]);
		const ViewIntrinsics intrinsics = a.intrinsics[cam];
		if (!kEmit && !kTileLists)
			tiles_touched[splat] = 0;

		const float3 p_orig = float3(orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2]);
		float3 p_view;
		if (inFrontOfNearPlane(p_orig, view, p_view))
		{
			const float inv_z = rcpApprox(p_view.z);
			const float2 point_image = projectToPixel(p_view, inv_z, intrinsics, float2(a.image_centre_x, a.image_centre_y));
			const float3 scale = activateScale(float3(scales[3 * idx], scales[3 * idx + 1], scales[3 * idx + 2]));
			bool centre_off = false;
			if (!offTileGridForAnyRotation(p_view, inv_z, point_image, scale, view, intrinsics, a.compact_box_mult,
					a.off_grid, centre_off))
			{
				const float opacity_raw = opacities[idx];
				const float4 rotation = activateRotation(rotations[idx]);
				const float4 cov = computeCov2D(p_view, inv_z, intrinsics, scale, rotation, view);
				const float det = cov.x * cov.z - cov.y * cov.y;
				if (det != 0.0f && !(centre_off && offTileGridForCovariance(point_image, cov, det, a.off_grid)))
				{
					const float det_inv = rcpApprox(det);
					const float3 conic = float3(cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv);
					const float unfiltered_determinant = cov.w;
					const half opacity_h = half(sigmoidApprox(opacity_raw) * sqrtApprox(unfiltered_determinant * det_inv));
					const Mean2DConicOpacity m = packConicOpacity(point_image, conic, opacity_h);
					const float4 con_o = negatedConicOpacity(m);
					const TileWalkGeometry geometry = prepareTileWalk(m.xy, con_o, uint2(a.grid_x, a.grid_y), a.compact_box_mult, float2(a.last_pixel_x, a.last_pixel_y));
					if (geometry.valid)
					{
						const bool uncounted = (kEmit || kTileLists) && geometry.rect_hi.x - geometry.rect_lo.x > kMaxCountedSlices;
						means2D_conic_opacity[splat] = m;
						PairKeyEmit none;
						none.keys = nullptr;
						none.off = 0; none.idx = 0; none.tile_base = 0; none.max_emit = 0;
						none.depth = 0; none.depth_scale = 0; none.packed_begin_bit = 0; none.packed_end_bit = 0;
						const uint tiles_count = uncounted ? 0u
							: processTiles(WalkCount, geometry, con_o, m.xy, uint2(a.grid_x, a.grid_y), none);
						if (tiles_count != 0u || rectangleTouched(geometry, m.xy, con_o, uint2(a.grid_x, a.grid_y)))
						{
							visible = true;
							if (kEmit && uncounted)
								uncountedLargeList(large_splat_list, a.counted_large_cap)[atomic_fetch_add_explicit(
									emit_counter + kEmitUncountedLarge, 1u, memory_order_relaxed)] =
									uint2(splat, encodePackedSortDepth(p_view.z, a.packed_begin_bit, a.depth_scale));
							if (a.store_cov2D != 0u)
							{
								cov2D_depth[splat * kCov2DDepthFloats + kCov2DXX] = cov.x;
								cov2D_depth[splat * kCov2DDepthFloats + kCov2DXY] = cov.y;
								cov2D_depth[splat * kCov2DDepthFloats + kCov2DYY] = cov.z;
								cov2D_depth[splat * kCov2DDepthFloats + kViewDepth] = p_view.z;
								cov2D_depth[splat * kCov2DDepthFloats + kCov2DMaxTHit] = 0.0f;
							}
							if (!kEmit && !kTileLists)
								tiles_touched[splat] = tiles_count;
							if (kTileLists)
							{
								pair_depth = p_view.z;
								pair_tiles = uncounted ? kLargeSplatTiles + 1u : tiles_count;
								if (pair_tiles != 0u && pair_tiles <= kLargeSplatTiles)
								{
									TileCount count{tile_counts + cam * (a.grid_x * a.grid_y)};
									visitTiles(geometry, con_o, m.xy, a.grid_x, count);
								}
							}
							if (tiles_count != 0u || uncounted)
							{
								const float3 result = computeColorFromSH(idx, int(a.D), p_orig, cam_pos, dc, sh_rest,
									clamp_bits);
								RGBOpacity appearance;
								appearance.rg = half2(half(result.x), half(result.y));
								appearance.bo = half2(half(result.z), opacityExponent(opacity_h));
								rgb_opacity[splat] = appearance;
								if (kEmit && !uncounted)
								{
									pair_depth = p_view.z;
									pair_tiles = tiles_count;
									pair_m = m;
								}
							}
						}
					}
				}
			}
		}
	}
	if (a.store_visibility != 0u)
	{
		const uint camera_words = visibilityWords(a.P);
		const uint visible_word = ballot(visible);
		if (lane == 0 && idx < a.P)
			visibility_filter_bits[cam * camera_words + (idx >> 5)] = visible_word;
		if (visible_word != 0u)
		{
			for (uint c = 0; c < uint(NUM_CHANNELS); ++c)
			{
				const uint word = ballot(((clamp_bits >> c) & 1u) != 0u);
				if (lane == 0 && idx < a.P)
					clamped_bits[(c * a.B + cam) * camera_words + (idx >> 5)] = word;
			}
		}
	}
	if (kTileLists)
	{
		// The small splats from the front of the list, a SIMD group's together; the large ones from its back.
		const bool small = pair_tiles != 0u && pair_tiles <= kLargeSplatTiles;
		const uint listed = ballot(small);
		uint base = 0u;
		if (lane == 0u && listed != 0u)
			base = atomic_fetch_add_explicit(list_counter + kEmitCountedLarge, popcount(listed), memory_order_relaxed);
		base = simd_broadcast_first(base);
		if (pair_tiles != 0u)
		{
			const uint slot = small ? base + popcount(listed & ((1u << lane) - 1u))
				: a.B * a.P - 1u - atomic_fetch_add_explicit(list_counter + kEmitUncountedLarge, 1u, memory_order_relaxed);
			splat_list[slot] = uint2(cam * a.P + idx,
				encodePackedSortDepth(pair_depth, a.packed_begin_bit, a.depth_scale) >> uint(a.packed_begin_bit));
		}
	}
	if (kEmit)
	{
		threadgroup uint warp_base[kPreprocessThreads / 32u];
		const uint off = reserveBlockPairs(pair_tiles, emit_counter, thread_index, lane, warp_base);
		if (pair_tiles != 0u)
			emitPackedPairs(a, pair_depth, pair_tiles, pair_m, cam * a.P + idx, off, cam, point_list_keys_unsorted,
				emit_counter, large_splat_list);
	}
}

// walkLargeSplatsCUDA: one block per large splat (grid-stride over the counted list, then the uncounted queue).
// A block walks 128 slices per round; counted splats write at their reserved offset, uncounted ones reserve each
// round's keys on the pair counter.
struct LargeSplatWalkParams
{
	uint emit_cap, counted_large_cap, uncounted_large_cap;
	float compact_box_mult;
	uint grid_x, grid_y;
	float last_pixel_x, last_pixel_y;
	uint P;
	int packed_begin_bit, packed_end_bit;
};

kernel void igs_walk_large_splats(
	device uint4* large_splat_list [[buffer(0)]],
	device atomic_uint* emit_counter [[buffer(1)]],
	const device Mean2DConicOpacity* means2D_conic_opacity [[buffer(2)]],
	constant LargeSplatWalkParams& a [[buffer(3)]],
	device ulong* keys [[buffer(4)]],
	uint block [[threadgroup_position_in_grid]],
	uint blocks [[threadgroups_per_grid]],
	uint tid [[thread_index_in_threadgroup]],
	uint lane [[thread_index_in_simdgroup]])
{
	threadgroup float2 sh_upper[kLargeSplatThreads];
	threadgroup uint sh_first[kLargeSplatThreads];
	threadgroup uint sh_count[kLargeSplatThreads];
	threadgroup int sh_min_tile_v[kLargeSplatThreads];
	threadgroup uint sh_warp_total[kLargeSplatWarps];
	threadgroup uint sh_computed[kLargeSplatWarps];
	threadgroup uint sh_round_base;
	const uint warp = tid >> 5;
	const uint counted = min(atomic_load_explicit(emit_counter + kEmitCountedLarge, memory_order_relaxed),
		a.counted_large_cap);
	const uint count = counted + min(atomic_load_explicit(emit_counter + kEmitUncountedLarge, memory_order_relaxed),
		a.uncounted_large_cap);
	const device uint2* uncounted = uncountedLargeList(large_splat_list, a.counted_large_cap);
	const uint2 grid = uint2(a.grid_x, a.grid_y);
	for (uint i = block; i < count; i += blocks)
	{
		const bool reserve = i >= counted;
		uint4 item;
		if (reserve)
		{
			const uint2 queued = uncounted[i - counted];
			item = uint4(queued.x, 0u, 0u, queued.y);
		}
		else
			item = large_splat_list[i];
		const uint splat = item.x, off = item.y, tiles = item.z;
		const Mean2DConicOpacity m = means2D_conic_opacity[splat];
		const float2 p = m.xy;
		const float4 con_o = negatedConicOpacity(m);
		const TileWalkGeometry g = prepareTileWalk(p, con_o, grid, a.compact_box_mult, float2(a.last_pixel_x, a.last_pixel_y));
		const uint tile_base = (splat / a.P) * (a.grid_x * a.grid_y);
		const uint max_emit = reserve ? 0xFFFFFFFFu : tiles;
		device atomic_uint* const reserve_counter = reserve ? emit_counter + kEmitPairs : nullptr;

		// walkTilesBlock
		const ulong key_without_tile = packBinningKeyPayload(ulong(item.w), splat, a.packed_begin_bit, a.packed_end_bit);
		const float tile_u = g.along_y ? float(BLOCK_Y) : float(BLOCK_X);
		const float inv_tile_v = g.along_y ? 1.0f / float(BLOCK_X) : 1.0f / float(BLOCK_Y);
		const int2 rect_lo = g.cut_lo, rect_hi = g.cut_hi;
		const float2 empty_span = float2(g.hi.y, g.lo.y);
		const float first_u = float(rect_lo.x) * tile_u;
		const float2 first_min = firstSpan(g, con_o, p, first_u);
		const int slices = rect_hi.x - rect_lo.x;
		float2 carry = empty_span;
		uint walked = 0;
		for (int round_begin = 0; round_begin < slices; round_begin += int(kLargeSplatThreads))
		{
			const int u = rect_lo.x + round_begin + int(tid);
			const bool in = round_begin + int(tid) < slices;
			const float min_line = float(u) * tile_u;
			const float max_line = min_line + tile_u;
			const bool computed = in && max_line <= g.hi.x;
			float2 upper = float2(0.0f, 0.0f);
			if (computed)
				upper = computeEllipseIntersection(con_o, g.disc, g.t, p, g.along_y, max_line, g.inv_a_v);
			sh_upper[tid] = upper;
			// __syncthreads_count(computed)
			const uint warp_computed = simd_sum(computed ? 1u : 0u);
			if (lane == 0u)
				sh_computed[warp] = warp_computed;
			threadgroup_barrier(mem_flags::mem_threadgroup);
			int computed_count = 0;
			for (uint w = 0; w < kLargeSplatWarps; ++w)
				computed_count += int(sh_computed[w]);
			const float2 latest = computed_count > 0 ? sh_upper[computed_count - 1] : carry;
			if (!computed)
				upper = latest;
			const float2 lower = tid > 0u
				? (int(tid) - 1 < computed_count ? sh_upper[tid - 1] : latest)
				: (round_begin == 0 ? first_min : carry);
			carry = latest;

			const int2 tiles_v = sliceTiles(g, min_line, max_line, lower, upper, inv_tile_v, rect_lo, rect_hi);
			const uint run_count = in ? uint(max(0, tiles_v.y - tiles_v.x)) : 0u;
			const uint inclusive = simd_prefix_inclusive_sum(run_count);
			if (lane == 31u)
				sh_warp_total[warp] = inclusive;
			threadgroup_barrier(mem_flags::mem_threadgroup);
			const uint warp_total = lane < kLargeSplatWarps ? sh_warp_total[lane] : 0u;
			const uint through = simd_prefix_inclusive_sum(warp_total);
			const uint warp_base = simd_shuffle(through - warp_total, ushort(warp));
			const uint round_tiles = simd_shuffle(through, ushort(kLargeSplatWarps - 1u));
			sh_first[tid] = walked + warp_base + inclusive - run_count;
			sh_count[tid] = run_count;
			sh_min_tile_v[tid] = tiles_v.x;
			if (reserve_counter != nullptr && tid == 0u)
				sh_round_base = round_tiles != 0u
					? atomic_fetch_add_explicit(reserve_counter, round_tiles, memory_order_relaxed) : 0u;
			threadgroup_barrier(mem_flags::mem_threadgroup);
			uint round_off = off;
			bool round_writes = true;
			if (reserve_counter != nullptr)
			{
				const uint base = sh_round_base;
				round_off = base - walked;
				round_writes = round_tiles != 0u && base < a.emit_cap && round_tiles <= a.emit_cap - base;
				if (round_tiles != 0u && base < a.emit_cap && !round_writes)
				{
					const ulong sentinel = packedBinningSentinelKey(a.packed_begin_bit, a.packed_end_bit);
					for (uint f = base + tid; f < a.emit_cap; f += kLargeSplatThreads)
						keys[f] = sentinel;
				}
			}
			const int round_slices = round_writes ? min(int(kLargeSplatThreads), slices - round_begin) : 0;
			for (int k = int(warp); k < round_slices; k += int(kLargeSplatWarps))
			{
				const uint first = sh_first[k];
				const uint run = sh_count[k];
				const int min_v = sh_min_tile_v[k];
				const int uk = rect_lo.x + round_begin + k;
				for (uint j = lane; j < run && first + j < max_emit; j += 32u)
					keys[round_off + first + j] = key_without_tile
						| tileKey(tile_base, walkTileId(g.along_y, uk, min_v + int(j), grid.x));
			}
			walked += round_tiles;
		}
		if (tid == 0u && !reserve && walked != tiles)
			padSentinels(keys, off, walked, tiles, a.packed_begin_bit, a.packed_end_bit);
	}
}

struct DuplicateParams
{
	uint B, P, total;
	float compact_box_mult;
	uint grid_x, grid_y;
	float last_pixel_x, last_pixel_y;
	int packed_begin_bit, packed_end_bit;
	float depth_scale;
	uint image_indices[kMaxBatchViews];
};

// duplicateWithKeys: the pair keys of a splat at its offset of the inclusive scan of tiles_touched.
kernel void igs_duplicate_keys(
	const device float* orig_points [[buffer(0)]],
	const device float* viewmatrices [[buffer(1)]],
	const device Mean2DConicOpacity* means2D_conic_opacity [[buffer(2)]],
	const device uint* offsets [[buffer(3)]],
	constant DuplicateParams& a [[buffer(4)]],
	device ulong* point_list_keys_unsorted [[buffer(5)]],
	uint splat [[thread_position_in_grid]])
{
	if (splat >= a.total)
		return;
	const uint off = splat == 0 ? 0 : offsets[splat - 1];
	const uint expected = offsets[splat] - off;
	if (expected == 0)
		return;
	const uint camera = splat / a.P;
	const uint tile_base = camera * (a.grid_x * a.grid_y);
	const uint idx = splat - camera * a.P;
	const float3 p = float3(orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2]);
	const uint image_index = a.image_indices[camera];
	const device float* view = viewmatrices + image_index * 16;
	const float depth = view[2] * p.x + view[6] * p.y + view[10] * p.z + view[14];
	const Mean2DConicOpacity m = means2D_conic_opacity[splat];
	PairKeyEmit emit;
	emit.keys = point_list_keys_unsorted;
	emit.off = off;
	emit.idx = splat;
	emit.tile_base = tile_base;
	emit.max_emit = expected;
	emit.depth = depth;
	emit.depth_scale = a.depth_scale;
	emit.packed_begin_bit = a.packed_begin_bit;
	emit.packed_end_bit = a.packed_end_bit;
	writePairKeys(m.xy, negatedConicOpacity(m), uint2(a.grid_x, a.grid_y), a.compact_box_mult,
		float2(a.last_pixel_x, a.last_pixel_y), emit);
}
