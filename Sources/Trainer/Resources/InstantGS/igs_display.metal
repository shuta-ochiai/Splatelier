// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The splats of a running training for the display (InstantGSSplatStream.swift; not upstream). Only reads the storage.

// InstantGSSplatSnapshot's layout (32 bytes)
struct DisplaySplat
{
	packed_float3 position;
	uint color;               // r | g << 8 | b << 16 | opacity << 24
	packed_half3 log_scale;
	half unused;
	packed_short4 rotation;   // w, x, y, z as snorm16
};

struct DisplayArgs
{
	uint count;
	uint turned;   // the scene's axes are the capture's, turned half a turn about z
};

kernel void igs_display_splats(const device packed_float3* xyz [[buffer(0)]], const device packed_float3* log_scale [[buffer(1)]],
	const device packed_float4* rotation [[buffer(2)]], const device float* opacity [[buffer(3)]],
	const device packed_float3* dc [[buffer(4)]], constant DisplayArgs& a [[buffer(5)]], device DisplaySplat* out [[buffer(6)]],
	uint i [[thread_position_in_grid]])
{
	if (i >= a.count)
		return;
	float3 p = xyz[i];
	float4 q = rotation[i];
	q /= max(length(q), 1e-12f);
	if (a.turned != 0u) {
		p.xy = -p.xy;
		q = float4(-q.w, -q.z, q.y, q.x);
	}
	const float3 rgb = saturate(0.28209479177387814f * float3(dc[i]) + 0.5f);
	out[i].position = p;
	out[i].color = pack_float_to_unorm4x8(float4(rgb, 1.0f / (1.0f + exp(-opacity[i]))));
	out[i].log_scale = half3(float3(log_scale[i]));
	out[i].unused = 0.0h;
	out[i].rotation = short4(round(clamp(q, -1.0f, 1.0f) * 32767.0f));
}

struct LineageArgs
{
	uint count;          // splats after the gather
	uint has_previous;   // `previous` is set; else the splats before the gather are their own ancestors
	ulong append_start;  // from here on an index is a clone, then a split child
	ulong clone_count;
};

// Which splat of the last snapshot each splat comes from, after a gather moved, dropped and added some.
kernel void igs_display_lineage(const device long* indices [[buffer(0)]], const device long* clone_sources [[buffer(1)]],
	const device long* split_parents [[buffer(2)]], const device uint* previous [[buffer(3)]],
	constant LineageArgs& a [[buffer(4)]], device uint* out [[buffer(5)]], uint i [[thread_position_in_grid]])
{
	if (i >= a.count)
		return;
	ulong j = ulong(indices[i]);
	if (j >= a.append_start) {
		const ulong k = j - a.append_start;
		j = ulong(k < a.clone_count ? clone_sources[k] : split_parents[k - a.clone_count]);
	}
	out[i] = a.has_previous != 0u ? previous[j] : uint(j);
}
