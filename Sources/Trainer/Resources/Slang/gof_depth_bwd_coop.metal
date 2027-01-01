#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
bool farFromFootprint_0(float dx_0, float dy_0, float ca_0, float cb_0, float cc_0)
{
    return (0.5 * (ca_0 * dx_0 * dx_0 + cc_0 * dy_0 * dy_0) + cb_0 * dx_0 * dy_0) > 12.5;
}

struct RayGaussian_0
{
    float A_0;
    float B_0;
    float D_0;
};

RayGaussian_0 rayGaussian_0(float3 m0_0, float3 m1_0, float3 m2_0, float3 og_0, float3 d_0)
{
    float3 dg_0 = float3(dot(m0_0, d_0), dot(m1_0, d_0), dot(m2_0, d_0));
    thread RayGaussian_0 g_0;
    float _S1 = dot(dg_0, dg_0);
    (&g_0)->A_0 = _S1;
    (&g_0)->B_0 = dot(og_0, dg_0);
    float3 across_0 = cross(og_0, dg_0);
    float _S2;
    if(_S1 > 0.0)
    {
        _S2 = dot(across_0, across_0) / (&g_0)->A_0;
    }
    else
    {
        _S2 = 0.0;
    }
    (&g_0)->D_0 = _S2;
    return g_0;
}

float peakAlpha_0(const RayGaussian_0 thread* g_1, float opacity_0, float nearPlane_0, float thread* tStar_0)
{
    *tStar_0 = 0.0;
    float _S3 = g_1->A_0;
    if((g_1->A_0) <= 9.99999968265522539e-21)
    {
        return 0.0;
    }
    float _S4 = - g_1->B_0 / _S3;
    *tStar_0 = _S4;
    if(_S4 < nearPlane_0)
    {
        return 0.0;
    }
    float _S5 = min(0.99000000953674316, opacity_0 * exp(-0.5 * g_1->D_0));
    float _S6;
    if(_S5 < 0.00392156979069114)
    {
        _S6 = 0.0;
    }
    else
    {
        _S6 = _S5;
    }
    return _S6;
}

bool negligibleAhead_0(float peak_0, float A_1, float u_0)
{
    bool _S7;
    if(u_0 < 0.0)
    {
        _S7 = (peak_0 * exp(-0.5 * A_1 * u_0 * u_0)) < 0.00009999999747379;
    }
    else
    {
        _S7 = false;
    }
    return _S7;
}

struct LogTransmittanceGrad_0
{
    float dt_0;
    float dV_0;
    float dPeak_0;
    float dO_0;
};

LogTransmittanceGrad_0 logTransmittanceGrad_0(float A_2, float opacity_1, float peak_1, bool clamped_0, float tStar_1, float t_0, int profile_0)
{
    float u_1 = t_0 - tStar_1;
    float gt_0 = peak_1 * exp(-0.5 * A_2 * u_1 * u_1);
    float k_0;
    if(profile_0 == int(0))
    {
        if(u_1 < 0.0)
        {
            k_0 = 1.0;
        }
        else
        {
            k_0 = 0.0;
        }
    }
    else
    {
        k_0 = 0.5;
    }
    bool _S8 = u_1 < 0.0;
    if(_S8)
    {
        k_0 = - k_0;
    }
    float byG_0 = k_0 * gt_0 / max(1.0 - gt_0, 9.99999997475242708e-07);
    float byP_0;
    if(_S8)
    {
        byP_0 = 0.0;
    }
    else
    {
        byP_0 = - peak_1 / max(1.0 - peak_1, 9.99999997475242708e-07);
    }
    thread LogTransmittanceGrad_0 r_0;
    float _S9 = - byG_0;
    (&r_0)->dt_0 = _S9 * A_2 * u_1;
    (&r_0)->dV_0 = _S9;
    if(clamped_0)
    {
        k_0 = byG_0;
    }
    else
    {
        k_0 = - byP_0;
    }
    (&r_0)->dPeak_0 = k_0;
    if(clamped_0)
    {
        k_0 = 0.0;
    }
    else
    {
        k_0 = (byG_0 + byP_0) / max(opacity_1, 9.999999960041972e-13);
    }
    (&r_0)->dO_0 = k_0;
    return r_0;
}

struct FrameGrad_0
{
    float3 og_1;
    float3 point_0;
    float3 along_0;
};

FrameGrad_0 frameGrad_0(const LogTransmittanceGrad_0 thread* r_1, float A_3, float u_2, float3 m0_1, float3 m1_1, float3 m2_1, float3 og_2, float3 dg_1)
{
    float3 vStar_0 = cross(dg_1, cross(og_2, dg_1)) / float3(A_3) ;
    float3 vt_0 = vStar_0 + float3(u_2)  * dg_1;
    thread FrameGrad_0 f_0;
    (&f_0)->og_1 = float3(r_1->dV_0)  * vt_0 + float3(r_1->dPeak_0)  * vStar_0;
    (&f_0)->along_0 = float3((r_1->dV_0 * u_2))  * vt_0;
    (&f_0)->point_0 = m0_1 * float3((vStar_0.x / dot(m0_1, m0_1)))  + m1_1 * float3((vStar_0.y / dot(m1_1, m1_1)))  + m2_1 * float3((vStar_0.z / dot(m2_1, m2_1))) ;
    return f_0;
}

struct KernelContext_0
{
    int device* dims_0;
    float device* fwd_depth_0;
    float device* v_depth_0;
    int device* tile_offsets_0;
    float device* depth_params_0;
    float device* camera_0;
    float device* fwd_slope_0;
    int device* flatten_ids_0;
    float device* center_depths_0;
    float device* extents_0;
    float device* means2d_0;
    float device* conics_0;
    float device* frames_0;
    float device* opacities_0;
    float device* v_frames_0;
    float device* v_frame_opacities_0;
    uint _S10;
};

[[kernel]] void gof_depth_bwd_coop(uint3 tid_0 [[thread_position_in_grid]], uint _builtinWaveLaneIndex_0 [[thread_index_in_simdgroup]], int device* dims_1 [[buffer(15)]], float device* fwd_depth_1 [[buffer(20)]], float device* v_depth_1 [[buffer(22)]], int device* tile_offsets_1 [[buffer(14)]], float device* depth_params_1 [[buffer(17)]], float device* camera_1 [[buffer(16)]], float device* fwd_slope_1 [[buffer(21)]], int device* flatten_ids_1 [[buffer(13)]], float device* center_depths_1 [[buffer(9)]], float device* extents_1 [[buffer(8)]], float device* means2d_1 [[buffer(11)]], float device* conics_1 [[buffer(12)]], float device* frames_1 [[buffer(7)]], float device* opacities_1 [[buffer(10)]], float device* v_frames_1 [[buffer(23)]], float device* v_frame_opacities_1 [[buffer(24)]])
{
    float part_0;
    thread KernelContext_0 kernelContext_0;
    (&kernelContext_0)->dims_0 = dims_1;
    (&kernelContext_0)->fwd_depth_0 = fwd_depth_1;
    (&kernelContext_0)->v_depth_0 = v_depth_1;
    (&kernelContext_0)->tile_offsets_0 = tile_offsets_1;
    (&kernelContext_0)->depth_params_0 = depth_params_1;
    (&kernelContext_0)->camera_0 = camera_1;
    (&kernelContext_0)->fwd_slope_0 = fwd_slope_1;
    (&kernelContext_0)->flatten_ids_0 = flatten_ids_1;
    (&kernelContext_0)->center_depths_0 = center_depths_1;
    (&kernelContext_0)->extents_0 = extents_1;
    (&kernelContext_0)->means2d_0 = means2d_1;
    (&kernelContext_0)->conics_0 = conics_1;
    (&kernelContext_0)->frames_0 = frames_1;
    (&kernelContext_0)->opacities_0 = opacities_1;
    (&kernelContext_0)->v_frames_0 = v_frames_1;
    (&kernelContext_0)->v_frame_opacities_0 = v_frame_opacities_1;
    (&kernelContext_0)->_S10 = _builtinWaveLaneIndex_0;
    int imageWidth_0 = dims_1[int(0)];
    int imageHeight_0 = dims_1[int(1)];
    int tileSize_0 = dims_1[int(2)];
    int numTilesX_0 = dims_1[int(3)];
    int stride_0 = dims_1[int(5)];
    int _S11 = int(_builtinWaveLaneIndex_0);
    int sx_0 = int(tid_0.x) / int(32);
    int sy_0 = int(tid_0.y);
    int _S12 = imageWidth_0 / stride_0;
    bool beyond_0;
    if(sx_0 >= _S12)
    {
        beyond_0 = true;
    }
    else
    {
        int _S13 = imageHeight_0 / stride_0;
        beyond_0 = sy_0 >= _S13;
    }
    if(beyond_0)
    {
        return;
    }
    int _S14 = imageWidth_0 / stride_0;
    int pix_idx_0 = sy_0 * _S14 + sx_0;
    float t_1 = (&kernelContext_0)->fwd_depth_0[pix_idx_0];
    float vt_1 = (&kernelContext_0)->v_depth_0[pix_idx_0];
    if(t_1 <= 0.0)
    {
        beyond_0 = true;
    }
    else
    {
        beyond_0 = vt_1 == 0.0;
    }
    if(beyond_0)
    {
        return;
    }
    int pixel_x_0 = sx_0 * stride_0 + stride_0 / int(2);
    int pixel_y_0 = sy_0 * stride_0 + stride_0 / int(2);
    int _S15 = pixel_y_0 / tileSize_0;
    int _S16 = _S15 * numTilesX_0;
    int _S17 = pixel_x_0 / tileSize_0;
    int tile_id_0 = _S16 + _S17;
    int isect_start_0 = (&kernelContext_0)->tile_offsets_0[tile_id_0];
    int _S18 = (&kernelContext_0)->tile_offsets_0[tile_id_0 + int(1)];
    float px_0 = float(pixel_x_0) + 0.5;
    float py_0 = float(pixel_y_0) + 0.5;
    float _S19 = (&kernelContext_0)->depth_params_0[int(0)];
    float _S20 = (&kernelContext_0)->depth_params_0[int(1)];
    int _S21 = int((&kernelContext_0)->depth_params_0[int(2)]);
    float xn_0 = (px_0 - (&kernelContext_0)->camera_0[int(18)]) / (&kernelContext_0)->camera_0[int(16)];
    float yn_0 = (py_0 - (&kernelContext_0)->camera_0[int(19)]) / (&kernelContext_0)->camera_0[int(17)];
    float _S22 = (&kernelContext_0)->camera_0[int(0)] * xn_0 + (&kernelContext_0)->camera_0[int(4)] * yn_0 + (&kernelContext_0)->camera_0[int(8)];
    float _S23 = (&kernelContext_0)->camera_0[int(1)] * xn_0 + (&kernelContext_0)->camera_0[int(5)] * yn_0 + (&kernelContext_0)->camera_0[int(9)];
    float _S24 = (&kernelContext_0)->camera_0[int(2)] * xn_0 + (&kernelContext_0)->camera_0[int(6)] * yn_0 + (&kernelContext_0)->camera_0[int(10)];
    float3 _S25 = float3(_S22, _S23, _S24);
    float slope_0 = (&kernelContext_0)->fwd_slope_0[pix_idx_0];
    bool _S26;
    bool _S27;
    int base_0;
    float slope_1;
    if(slope_0 == 0.0)
    {
        base_0 = isect_start_0;
        slope_1 = 0.0;
        for(;;)
        {
            if(base_0 < _S18)
            {
            }
            else
            {
                part_0 = slope_1;
                break;
            }
            int k_1 = base_0 + _S11;
            if(k_1 < _S18)
            {
                int gi_0 = (&kernelContext_0)->flatten_ids_0[k_1];
                bool beyond_1 = ((&kernelContext_0)->center_depths_0[gi_0] - _S20) > t_1;
                if(!beyond_1)
                {
                    beyond_0 = ((&kernelContext_0)->center_depths_0[gi_0] - (&kernelContext_0)->extents_0[gi_0]) <= t_1;
                }
                else
                {
                    beyond_0 = false;
                }
                if(beyond_0)
                {
                    int _S28 = gi_0 * int(2);
                    int _S29 = gi_0 * int(3);
                    _S26 = !farFromFootprint_0(px_0 - (&kernelContext_0)->means2d_0[_S28], py_0 - (&kernelContext_0)->means2d_0[_S28 + int(1)], (&kernelContext_0)->conics_0[_S29], (&kernelContext_0)->conics_0[_S29 + int(1)], (&kernelContext_0)->conics_0[_S29 + int(2)]);
                }
                else
                {
                    _S26 = false;
                }
                if(_S26)
                {
                    int o_0 = gi_0 * int(12);
                    RayGaussian_0 g_2 = rayGaussian_0(float3((&kernelContext_0)->frames_0[o_0], (&kernelContext_0)->frames_0[o_0 + int(1)], (&kernelContext_0)->frames_0[o_0 + int(2)]), float3((&kernelContext_0)->frames_0[o_0 + int(3)], (&kernelContext_0)->frames_0[o_0 + int(4)], (&kernelContext_0)->frames_0[o_0 + int(5)]), float3((&kernelContext_0)->frames_0[o_0 + int(6)], (&kernelContext_0)->frames_0[o_0 + int(7)], (&kernelContext_0)->frames_0[o_0 + int(8)]), float3((&kernelContext_0)->frames_0[o_0 + int(9)], (&kernelContext_0)->frames_0[o_0 + int(10)], (&kernelContext_0)->frames_0[o_0 + int(11)]), _S25);
                    float _S30 = (&kernelContext_0)->opacities_0[gi_0];
                    thread RayGaussian_0 _S31 = g_2;
                    thread float tStar_2;
                    float _S32 = peakAlpha_0(&_S31, _S30, _S19, &tStar_2);
                    if(_S32 > 0.0)
                    {
                        _S27 = !negligibleAhead_0(_S32, g_2.A_0, t_1 - tStar_2);
                    }
                    else
                    {
                        _S27 = false;
                    }
                    if(_S27)
                    {
                        part_0 = slope_1 + logTransmittanceGrad_0(g_2.A_0, (&kernelContext_0)->opacities_0[gi_0], _S32, _S32 >= 0.99000000953674316, tStar_2, t_1, _S21).dt_0;
                    }
                    else
                    {
                        part_0 = slope_1;
                    }
                }
                else
                {
                    part_0 = slope_1;
                }
                beyond_0 = beyond_1;
            }
            else
            {
                beyond_0 = true;
                part_0 = slope_1;
            }
            bool _S33 = simd_all(beyond_0);
            if(_S33)
            {
                break;
            }
            base_0 = base_0 + int(32);
            slope_1 = part_0;
        }
        float _S34 = simd_sum(part_0);
        slope_1 = _S34;
    }
    else
    {
        slope_1 = slope_0;
    }
    if(slope_1 > -9.99999993922529029e-09)
    {
        return;
    }
    float _S35 = - vt_1 / slope_1;
    base_0 = isect_start_0;
    for(;;)
    {
        if(base_0 < _S18)
        {
        }
        else
        {
            break;
        }
        int k_2 = base_0 + _S11;
        if(k_2 < _S18)
        {
            int gi_1 = (&kernelContext_0)->flatten_ids_0[k_2];
            bool beyond_2 = ((&kernelContext_0)->center_depths_0[gi_1] - _S20) > t_1;
            if(!beyond_2)
            {
                beyond_0 = ((&kernelContext_0)->center_depths_0[gi_1] - (&kernelContext_0)->extents_0[gi_1]) <= t_1;
            }
            else
            {
                beyond_0 = false;
            }
            if(beyond_0)
            {
                int _S36 = gi_1 * int(2);
                int _S37 = gi_1 * int(3);
                _S26 = !farFromFootprint_0(px_0 - (&kernelContext_0)->means2d_0[_S36], py_0 - (&kernelContext_0)->means2d_0[_S36 + int(1)], (&kernelContext_0)->conics_0[_S37], (&kernelContext_0)->conics_0[_S37 + int(1)], (&kernelContext_0)->conics_0[_S37 + int(2)]);
            }
            else
            {
                _S26 = false;
            }
            if(_S26)
            {
                int o_1 = gi_1 * int(12);
                int _S38 = o_1 + int(1);
                int _S39 = o_1 + int(2);
                float3 m0_2 = float3((&kernelContext_0)->frames_0[o_1], (&kernelContext_0)->frames_0[_S38], (&kernelContext_0)->frames_0[_S39]);
                int _S40 = o_1 + int(3);
                int _S41 = o_1 + int(4);
                int _S42 = o_1 + int(5);
                float3 m1_2 = float3((&kernelContext_0)->frames_0[_S40], (&kernelContext_0)->frames_0[_S41], (&kernelContext_0)->frames_0[_S42]);
                int _S43 = o_1 + int(6);
                int _S44 = o_1 + int(7);
                int _S45 = o_1 + int(8);
                float3 m2_2 = float3((&kernelContext_0)->frames_0[_S43], (&kernelContext_0)->frames_0[_S44], (&kernelContext_0)->frames_0[_S45]);
                int _S46 = o_1 + int(9);
                int _S47 = o_1 + int(10);
                int _S48 = o_1 + int(11);
                float3 og_3 = float3((&kernelContext_0)->frames_0[_S46], (&kernelContext_0)->frames_0[_S47], (&kernelContext_0)->frames_0[_S48]);
                RayGaussian_0 g_3 = rayGaussian_0(m0_2, m1_2, m2_2, og_3, _S25);
                float _S49 = (&kernelContext_0)->opacities_0[gi_1];
                thread RayGaussian_0 _S50 = g_3;
                thread float tStar_3;
                float _S51 = peakAlpha_0(&_S50, _S49, _S19, &tStar_3);
                if(_S51 > 0.0)
                {
                    _S27 = !negligibleAhead_0(_S51, g_3.A_0, t_1 - tStar_3);
                }
                else
                {
                    _S27 = false;
                }
                if(_S27)
                {
                    LogTransmittanceGrad_0 gr_0 = logTransmittanceGrad_0(g_3.A_0, (&kernelContext_0)->opacities_0[gi_1], _S51, _S51 >= 0.99000000953674316, tStar_3, t_1, _S21);
                    float3 dg_2 = float3(dot(m0_2, _S25), dot(m1_2, _S25), dot(m2_2, _S25));
                    float _S52 = t_1 - tStar_3;
                    thread LogTransmittanceGrad_0 _S53 = gr_0;
                    FrameGrad_0 _S54 = frameGrad_0(&_S53, g_3.A_0, _S52, m0_2, m1_2, m2_2, og_3, dg_2);
                    float3 _S55 = float3(_S35) ;
                    float3 vog_0 = _S55 * _S54.og_1;
                    float3 w_0 = _S55 * _S54.along_0;
                    float _S56 = vog_0.x;
                    float _S57 = _S54.point_0.x;
                    float _S58 = w_0.x;
                    float _S59 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+o_1)), _S56 * _S57 + _S58 * _S22, memory_order_relaxed);
                    float _S60 = _S54.point_0.y;
                    float _S61 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+_S38)), _S56 * _S60 + _S58 * _S23, memory_order_relaxed);
                    float _S62 = _S54.point_0.z;
                    float _S63 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+_S39)), _S56 * _S62 + _S58 * _S24, memory_order_relaxed);
                    float _S64 = vog_0.y;
                    float _S65 = w_0.y;
                    float _S66 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+_S40)), _S64 * _S57 + _S65 * _S22, memory_order_relaxed);
                    float _S67 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+_S41)), _S64 * _S60 + _S65 * _S23, memory_order_relaxed);
                    float _S68 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+_S42)), _S64 * _S62 + _S65 * _S24, memory_order_relaxed);
                    float _S69 = vog_0.z;
                    float _S70 = w_0.z;
                    float _S71 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+_S43)), _S69 * _S57 + _S70 * _S22, memory_order_relaxed);
                    float _S72 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+_S44)), _S69 * _S60 + _S70 * _S23, memory_order_relaxed);
                    float _S73 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+_S45)), _S69 * _S62 + _S70 * _S24, memory_order_relaxed);
                    float _S74 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+_S46)), _S56, memory_order_relaxed);
                    float _S75 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+_S47)), _S64, memory_order_relaxed);
                    float _S76 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+_S48)), _S69, memory_order_relaxed);
                    float _S77 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frame_opacities_0+gi_1)), _S35 * gr_0.dO_0, memory_order_relaxed);
                }
            }
            beyond_0 = beyond_2;
        }
        else
        {
            beyond_0 = true;
        }
        bool _S78 = simd_all(beyond_0);
        if(_S78)
        {
            break;
        }
        base_0 = base_0 + int(32);
    }
    return;
}

