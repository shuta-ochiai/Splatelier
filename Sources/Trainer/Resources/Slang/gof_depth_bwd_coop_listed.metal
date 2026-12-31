#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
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

struct LogTransmittanceGrad_0
{
    float dt_0;
    float dV_0;
    float dPeak_0;
    float dO_0;
};

LogTransmittanceGrad_0 logTransmittanceGrad_0(float A_1, float opacity_1, float peak_0, bool clamped_0, float tStar_1, float t_0, int profile_0)
{
    float u_0 = t_0 - tStar_1;
    float gt_0 = peak_0 * exp(-0.5 * A_1 * u_0 * u_0);
    float k_0;
    if(profile_0 == int(0))
    {
        if(u_0 < 0.0)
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
    bool _S7 = u_0 < 0.0;
    if(_S7)
    {
        k_0 = - k_0;
    }
    float byG_0 = k_0 * gt_0 / max(1.0 - gt_0, 9.99999997475242708e-07);
    float byP_0;
    if(_S7)
    {
        byP_0 = 0.0;
    }
    else
    {
        byP_0 = - peak_0 / max(1.0 - peak_0, 9.99999997475242708e-07);
    }
    thread LogTransmittanceGrad_0 r_0;
    float _S8 = - byG_0;
    (&r_0)->dt_0 = _S8 * A_1 * u_0;
    (&r_0)->dV_0 = _S8;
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

bool farFromFootprint_0(float dx_0, float dy_0, float ca_0, float cb_0, float cc_0)
{
    return (0.5 * (ca_0 * dx_0 * dx_0 + cc_0 * dy_0 * dy_0) + cb_0 * dx_0 * dy_0) > 12.5;
}

bool negligibleAhead_0(float peak_1, float A_2, float u_1)
{
    bool _S9;
    if(u_1 < 0.0)
    {
        _S9 = (peak_1 * exp(-0.5 * A_2 * u_1 * u_1)) < 0.00009999999747379;
    }
    else
    {
        _S9 = false;
    }
    return _S9;
}

uint nthSetBit_0(uint m_0, uint n_0)
{
    uint c_0 = ((uint)popcount((m_0 & 65535U)));
    uint _S10;
    uint _S11;
    uint pos_0;
    if(n_0 >= c_0)
    {
        uint _S12 = n_0 - c_0;
        _S10 = m_0 >> 16U;
        _S11 = _S12;
        pos_0 = 16U;
    }
    else
    {
        _S10 = m_0;
        _S11 = n_0;
        pos_0 = 0U;
    }
    uint c_1 = ((uint)popcount((_S10 & 255U)));
    if(_S11 >= c_1)
    {
        uint _S13 = _S11 - c_1;
        uint pos_1 = pos_0 + 8U;
        _S10 = _S10 >> 8U;
        _S11 = _S13;
        pos_0 = pos_1;
    }
    uint c_2 = ((uint)popcount((_S10 & 15U)));
    if(_S11 >= c_2)
    {
        uint _S14 = _S11 - c_2;
        uint pos_2 = pos_0 + 4U;
        _S10 = _S10 >> 4U;
        _S11 = _S14;
        pos_0 = pos_2;
    }
    uint c_3 = ((uint)popcount((_S10 & 3U)));
    if(_S11 >= c_3)
    {
        uint _S15 = _S11 - c_3;
        uint pos_3 = pos_0 + 2U;
        _S10 = _S10 >> 2U;
        _S11 = _S15;
        pos_0 = pos_3;
    }
    if(_S11 >= (_S10 & 1U))
    {
        pos_0 = pos_0 + 1U;
    }
    return pos_0;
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
    uint device* contributors_0;
    float device* fwd_slope_0;
    int device* flatten_ids_0;
    float device* frames_0;
    float device* opacities_0;
    float device* center_depths_0;
    float device* extents_0;
    float device* means2d_0;
    float device* conics_0;
    float device* v_frames_0;
    float device* v_frame_opacities_0;
    uint _S16;
};

void addEntry_0(int gi_0, float3 d_1, float t_1, float scale_0, float nearPlane_1, int profile_1, KernelContext_0 thread* kernelContext_0)
{
    int o_0 = gi_0 * int(12);
    int _S17 = o_0 + int(1);
    int _S18 = o_0 + int(2);
    float3 m0_2 = float3(kernelContext_0->frames_0[o_0], kernelContext_0->frames_0[_S17], kernelContext_0->frames_0[_S18]);
    int _S19 = o_0 + int(3);
    int _S20 = o_0 + int(4);
    int _S21 = o_0 + int(5);
    float3 m1_2 = float3(kernelContext_0->frames_0[_S19], kernelContext_0->frames_0[_S20], kernelContext_0->frames_0[_S21]);
    int _S22 = o_0 + int(6);
    int _S23 = o_0 + int(7);
    int _S24 = o_0 + int(8);
    float3 m2_2 = float3(kernelContext_0->frames_0[_S22], kernelContext_0->frames_0[_S23], kernelContext_0->frames_0[_S24]);
    int _S25 = o_0 + int(9);
    int _S26 = o_0 + int(10);
    int _S27 = o_0 + int(11);
    float3 og_3 = float3(kernelContext_0->frames_0[_S25], kernelContext_0->frames_0[_S26], kernelContext_0->frames_0[_S27]);
    RayGaussian_0 g_2 = rayGaussian_0(m0_2, m1_2, m2_2, og_3, d_1);
    float _S28 = kernelContext_0->opacities_0[gi_0];
    thread RayGaussian_0 _S29 = g_2;
    thread float tStar_2;
    float _S30 = peakAlpha_0(&_S29, _S28, nearPlane_1, &tStar_2);
    bool _S31;
    if(_S30 > 0.0)
    {
        _S31 = !negligibleAhead_0(_S30, g_2.A_0, t_1 - tStar_2);
    }
    else
    {
        _S31 = false;
    }
    if(_S31)
    {
        LogTransmittanceGrad_0 gr_0 = logTransmittanceGrad_0(g_2.A_0, kernelContext_0->opacities_0[gi_0], _S30, _S30 >= 0.99000000953674316, tStar_2, t_1, profile_1);
        float3 dg_2 = float3(dot(m0_2, d_1), dot(m1_2, d_1), dot(m2_2, d_1));
        float _S32 = t_1 - tStar_2;
        thread LogTransmittanceGrad_0 _S33 = gr_0;
        FrameGrad_0 _S34 = frameGrad_0(&_S33, g_2.A_0, _S32, m0_2, m1_2, m2_2, og_3, dg_2);
        float3 _S35 = float3(scale_0) ;
        float3 vog_0 = _S35 * _S34.og_1;
        float3 w_0 = _S35 * _S34.along_0;
        float _S36 = vog_0.x;
        float _S37 = _S34.point_0.x;
        float _S38 = w_0.x;
        float _S39 = d_1.x;
        float _S40 = atomic_fetch_add_explicit(((atomic_float device*)(kernelContext_0->v_frames_0+o_0)), _S36 * _S37 + _S38 * _S39, memory_order_relaxed);
        float _S41 = _S34.point_0.y;
        float _S42 = d_1.y;
        float _S43 = atomic_fetch_add_explicit(((atomic_float device*)(kernelContext_0->v_frames_0+_S17)), _S36 * _S41 + _S38 * _S42, memory_order_relaxed);
        float _S44 = _S34.point_0.z;
        float _S45 = d_1.z;
        float _S46 = atomic_fetch_add_explicit(((atomic_float device*)(kernelContext_0->v_frames_0+_S18)), _S36 * _S44 + _S38 * _S45, memory_order_relaxed);
        float _S47 = vog_0.y;
        float _S48 = w_0.y;
        float _S49 = atomic_fetch_add_explicit(((atomic_float device*)(kernelContext_0->v_frames_0+_S19)), _S47 * _S37 + _S48 * _S39, memory_order_relaxed);
        float _S50 = atomic_fetch_add_explicit(((atomic_float device*)(kernelContext_0->v_frames_0+_S20)), _S47 * _S41 + _S48 * _S42, memory_order_relaxed);
        float _S51 = atomic_fetch_add_explicit(((atomic_float device*)(kernelContext_0->v_frames_0+_S21)), _S47 * _S44 + _S48 * _S45, memory_order_relaxed);
        float _S52 = vog_0.z;
        float _S53 = w_0.z;
        float _S54 = atomic_fetch_add_explicit(((atomic_float device*)(kernelContext_0->v_frames_0+_S22)), _S52 * _S37 + _S53 * _S39, memory_order_relaxed);
        float _S55 = atomic_fetch_add_explicit(((atomic_float device*)(kernelContext_0->v_frames_0+_S23)), _S52 * _S41 + _S53 * _S42, memory_order_relaxed);
        float _S56 = atomic_fetch_add_explicit(((atomic_float device*)(kernelContext_0->v_frames_0+_S24)), _S52 * _S44 + _S53 * _S45, memory_order_relaxed);
        float _S57 = atomic_fetch_add_explicit(((atomic_float device*)(kernelContext_0->v_frames_0+_S25)), _S36, memory_order_relaxed);
        float _S58 = atomic_fetch_add_explicit(((atomic_float device*)(kernelContext_0->v_frames_0+_S26)), _S47, memory_order_relaxed);
        float _S59 = atomic_fetch_add_explicit(((atomic_float device*)(kernelContext_0->v_frames_0+_S27)), _S52, memory_order_relaxed);
        float _S60 = atomic_fetch_add_explicit(((atomic_float device*)(kernelContext_0->v_frame_opacities_0+gi_0)), scale_0 * gr_0.dO_0, memory_order_relaxed);
    }
    return;
}

[[kernel]] void gof_depth_bwd_coop_listed(uint3 tid_0 [[thread_position_in_grid]], uint _builtinWaveLaneIndex_0 [[thread_index_in_simdgroup]], int device* dims_1 [[buffer(16)]], float device* fwd_depth_1 [[buffer(21)]], float device* v_depth_1 [[buffer(23)]], int device* tile_offsets_1 [[buffer(15)]], float device* depth_params_1 [[buffer(18)]], float device* camera_1 [[buffer(17)]], uint device* contributors_1 [[buffer(0)]], float device* fwd_slope_1 [[buffer(22)]], int device* flatten_ids_1 [[buffer(14)]], float device* frames_1 [[buffer(8)]], float device* opacities_1 [[buffer(11)]], float device* center_depths_1 [[buffer(10)]], float device* extents_1 [[buffer(9)]], float device* means2d_1 [[buffer(12)]], float device* conics_1 [[buffer(13)]], float device* v_frames_1 [[buffer(24)]], float device* v_frame_opacities_1 [[buffer(25)]])
{
    float part_0;
    int before_0;
    thread KernelContext_0 kernelContext_1;
    (&kernelContext_1)->dims_0 = dims_1;
    (&kernelContext_1)->fwd_depth_0 = fwd_depth_1;
    (&kernelContext_1)->v_depth_0 = v_depth_1;
    (&kernelContext_1)->tile_offsets_0 = tile_offsets_1;
    (&kernelContext_1)->depth_params_0 = depth_params_1;
    (&kernelContext_1)->camera_0 = camera_1;
    (&kernelContext_1)->contributors_0 = contributors_1;
    (&kernelContext_1)->fwd_slope_0 = fwd_slope_1;
    (&kernelContext_1)->flatten_ids_0 = flatten_ids_1;
    (&kernelContext_1)->frames_0 = frames_1;
    (&kernelContext_1)->opacities_0 = opacities_1;
    (&kernelContext_1)->center_depths_0 = center_depths_1;
    (&kernelContext_1)->extents_0 = extents_1;
    (&kernelContext_1)->means2d_0 = means2d_1;
    (&kernelContext_1)->conics_0 = conics_1;
    (&kernelContext_1)->v_frames_0 = v_frames_1;
    (&kernelContext_1)->v_frame_opacities_0 = v_frame_opacities_1;
    (&kernelContext_1)->_S16 = _builtinWaveLaneIndex_0;
    int imageWidth_0 = dims_1[int(0)];
    int imageHeight_0 = dims_1[int(1)];
    int tileSize_0 = dims_1[int(2)];
    int numTilesX_0 = dims_1[int(3)];
    int stride_0 = dims_1[int(5)];
    int _S61 = int(_builtinWaveLaneIndex_0);
    int sx_0 = int(tid_0.x) / int(32);
    int sy_0 = int(tid_0.y);
    int _S62 = imageWidth_0 / stride_0;
    bool beyond_0;
    if(sx_0 >= _S62)
    {
        beyond_0 = true;
    }
    else
    {
        int _S63 = imageHeight_0 / stride_0;
        beyond_0 = sy_0 >= _S63;
    }
    if(beyond_0)
    {
        return;
    }
    int _S64 = imageWidth_0 / stride_0;
    int pix_idx_0 = sy_0 * _S64 + sx_0;
    float t_2 = (&kernelContext_1)->fwd_depth_0[pix_idx_0];
    float vt_1 = (&kernelContext_1)->v_depth_0[pix_idx_0];
    if(t_2 <= 0.0)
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
    int _S65 = pixel_y_0 / tileSize_0;
    int _S66 = _S65 * numTilesX_0;
    int _S67 = pixel_x_0 / tileSize_0;
    int tile_id_0 = _S66 + _S67;
    int isect_start_0 = (&kernelContext_1)->tile_offsets_0[tile_id_0];
    int _S68 = (&kernelContext_1)->tile_offsets_0[tile_id_0 + int(1)];
    float px_0 = float(pixel_x_0) + 0.5;
    float py_0 = float(pixel_y_0) + 0.5;
    float _S69 = (&kernelContext_1)->depth_params_0[int(0)];
    float _S70 = (&kernelContext_1)->depth_params_0[int(1)];
    int _S71 = int((&kernelContext_1)->depth_params_0[int(2)]);
    float xn_0 = (px_0 - (&kernelContext_1)->camera_0[int(18)]) / (&kernelContext_1)->camera_0[int(16)];
    float yn_0 = (py_0 - (&kernelContext_1)->camera_0[int(19)]) / (&kernelContext_1)->camera_0[int(17)];
    float3 _S72 = float3((&kernelContext_1)->camera_0[int(0)] * xn_0 + (&kernelContext_1)->camera_0[int(4)] * yn_0 + (&kernelContext_1)->camera_0[int(8)], (&kernelContext_1)->camera_0[int(1)] * xn_0 + (&kernelContext_1)->camera_0[int(5)] * yn_0 + (&kernelContext_1)->camera_0[int(9)], (&kernelContext_1)->camera_0[int(2)] * xn_0 + (&kernelContext_1)->camera_0[int(6)] * yn_0 + (&kernelContext_1)->camera_0[int(10)]);
    int listBase_0 = pix_idx_0 * int(18);
    int _S73 = listBase_0 + int(16);
    uint device* _S74 = (&kernelContext_1)->contributors_0+_S73;
    uint state_0 = *_S74;
    int _S75 = min(int((*_S74) >> 8U), int(16));
    bool more_0 = ((*_S74) & 1U) != 0U;
    thread array<uint, int(16)> masks_0;
    int c_4 = int(0);
    int total_0 = int(0);
    for(;;)
    {
        if(c_4 < int(16))
        {
        }
        else
        {
            break;
        }
        uint mask_0;
        if(c_4 < _S75)
        {
            mask_0 = *((&kernelContext_1)->contributors_0+(listBase_0 + c_4));
        }
        else
        {
            mask_0 = 0U;
        }
        masks_0[c_4] = mask_0;
        int total_1 = total_0 + int(((uint)popcount((mask_0))));
        c_4 = c_4 + int(1);
        total_0 = total_1;
    }
    float slope_0 = (&kernelContext_1)->fwd_slope_0[pix_idx_0];
    bool _S76;
    int first_0;
    float slope_1;
    if(slope_0 == 0.0)
    {
        if((state_0 & 2U) != 0U)
        {
            slope_1 = (as_type<float>((*((&kernelContext_1)->contributors_0+(_S73 + int(1))))));
        }
        else
        {
            c_4 = int(0);
            slope_1 = 0.0;
            for(;;)
            {
                if(c_4 < _S75)
                {
                }
                else
                {
                    break;
                }
                if((((masks_0[c_4]) >> uint(_S61)) & 1U) != 0U)
                {
                    int gi_1 = (&kernelContext_1)->flatten_ids_0[isect_start_0 + c_4 * int(32) + _S61];
                    int o_1 = gi_1 * int(12);
                    RayGaussian_0 g_3 = rayGaussian_0(float3((&kernelContext_1)->frames_0[o_1], (&kernelContext_1)->frames_0[o_1 + int(1)], (&kernelContext_1)->frames_0[o_1 + int(2)]), float3((&kernelContext_1)->frames_0[o_1 + int(3)], (&kernelContext_1)->frames_0[o_1 + int(4)], (&kernelContext_1)->frames_0[o_1 + int(5)]), float3((&kernelContext_1)->frames_0[o_1 + int(6)], (&kernelContext_1)->frames_0[o_1 + int(7)], (&kernelContext_1)->frames_0[o_1 + int(8)]), float3((&kernelContext_1)->frames_0[o_1 + int(9)], (&kernelContext_1)->frames_0[o_1 + int(10)], (&kernelContext_1)->frames_0[o_1 + int(11)]), _S72);
                    float _S77 = (&kernelContext_1)->opacities_0[gi_1];
                    thread RayGaussian_0 _S78 = g_3;
                    thread float tStar_3;
                    float _S79 = peakAlpha_0(&_S78, _S77, _S69, &tStar_3);
                    part_0 = slope_1 + logTransmittanceGrad_0(g_3.A_0, (&kernelContext_1)->opacities_0[gi_1], _S79, _S79 >= 0.99000000953674316, tStar_3, t_2, _S71).dt_0;
                }
                else
                {
                    part_0 = slope_1;
                }
                c_4 = c_4 + int(1);
                slope_1 = part_0;
            }
            if(more_0)
            {
                first_0 = isect_start_0 + int(512);
                for(;;)
                {
                    if(first_0 < _S68)
                    {
                    }
                    else
                    {
                        part_0 = slope_1;
                        break;
                    }
                    int k_1 = first_0 + _S61;
                    if(k_1 < _S68)
                    {
                        int gi_2 = (&kernelContext_1)->flatten_ids_0[k_1];
                        bool beyond_1 = ((&kernelContext_1)->center_depths_0[gi_2] - _S70) > t_2;
                        if(!beyond_1)
                        {
                            beyond_0 = ((&kernelContext_1)->center_depths_0[gi_2] - (&kernelContext_1)->extents_0[gi_2]) <= t_2;
                        }
                        else
                        {
                            beyond_0 = false;
                        }
                        if(beyond_0)
                        {
                            int _S80 = gi_2 * int(2);
                            int _S81 = gi_2 * int(3);
                            _S76 = !farFromFootprint_0(px_0 - (&kernelContext_1)->means2d_0[_S80], py_0 - (&kernelContext_1)->means2d_0[_S80 + int(1)], (&kernelContext_1)->conics_0[_S81], (&kernelContext_1)->conics_0[_S81 + int(1)], (&kernelContext_1)->conics_0[_S81 + int(2)]);
                        }
                        else
                        {
                            _S76 = false;
                        }
                        if(_S76)
                        {
                            int o_2 = gi_2 * int(12);
                            RayGaussian_0 g_4 = rayGaussian_0(float3((&kernelContext_1)->frames_0[o_2], (&kernelContext_1)->frames_0[o_2 + int(1)], (&kernelContext_1)->frames_0[o_2 + int(2)]), float3((&kernelContext_1)->frames_0[o_2 + int(3)], (&kernelContext_1)->frames_0[o_2 + int(4)], (&kernelContext_1)->frames_0[o_2 + int(5)]), float3((&kernelContext_1)->frames_0[o_2 + int(6)], (&kernelContext_1)->frames_0[o_2 + int(7)], (&kernelContext_1)->frames_0[o_2 + int(8)]), float3((&kernelContext_1)->frames_0[o_2 + int(9)], (&kernelContext_1)->frames_0[o_2 + int(10)], (&kernelContext_1)->frames_0[o_2 + int(11)]), _S72);
                            float _S82 = (&kernelContext_1)->opacities_0[gi_2];
                            thread RayGaussian_0 _S83 = g_4;
                            thread float tStar_4;
                            float _S84 = peakAlpha_0(&_S83, _S82, _S69, &tStar_4);
                            bool _S85;
                            if(_S84 > 0.0)
                            {
                                _S85 = !negligibleAhead_0(_S84, g_4.A_0, t_2 - tStar_4);
                            }
                            else
                            {
                                _S85 = false;
                            }
                            if(_S85)
                            {
                                part_0 = slope_1 + logTransmittanceGrad_0(g_4.A_0, (&kernelContext_1)->opacities_0[gi_2], _S84, _S84 >= 0.99000000953674316, tStar_4, t_2, _S71).dt_0;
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
                    bool _S86 = simd_all(beyond_0);
                    if(_S86)
                    {
                        break;
                    }
                    first_0 = first_0 + int(32);
                    slope_1 = part_0;
                }
            }
            else
            {
                part_0 = slope_1;
            }
            float _S87 = simd_sum(part_0);
            slope_1 = _S87;
        }
    }
    else
    {
        slope_1 = slope_0;
    }
    if(slope_1 > -9.99999993922529029e-09)
    {
        return;
    }
    float _S88 = - vt_1 / slope_1;
    first_0 = int(0);
    for(;;)
    {
        if(first_0 < total_0)
        {
        }
        else
        {
            break;
        }
        int want_0 = first_0 + _S61;
        if(want_0 < total_0)
        {
            c_4 = int(0);
            before_0 = int(0);
            int q_0 = int(0);
            int seen_0 = int(0);
            for(;;)
            {
                if(q_0 < _S75)
                {
                }
                else
                {
                    break;
                }
                int _S89 = seen_0 + int(((uint)popcount((masks_0[q_0]))));
                if(_S89 <= want_0)
                {
                    c_4 = q_0 + int(1);
                    before_0 = _S89;
                }
                q_0 = q_0 + int(1);
                seen_0 = _S89;
            }
            addEntry_0((&kernelContext_1)->flatten_ids_0[isect_start_0 + c_4 * int(32) + int(nthSetBit_0(masks_0[c_4], uint(want_0 - before_0)))], _S72, t_2, _S88, _S69, _S71, &kernelContext_1);
        }
        first_0 = first_0 + int(32);
    }
    if(more_0)
    {
        before_0 = isect_start_0 + int(512);
        for(;;)
        {
            if(before_0 < _S68)
            {
            }
            else
            {
                break;
            }
            int k_2 = before_0 + _S61;
            if(k_2 < _S68)
            {
                int gi_3 = (&kernelContext_1)->flatten_ids_0[k_2];
                bool beyond_2 = ((&kernelContext_1)->center_depths_0[gi_3] - _S70) > t_2;
                if(!beyond_2)
                {
                    beyond_0 = ((&kernelContext_1)->center_depths_0[gi_3] - (&kernelContext_1)->extents_0[gi_3]) <= t_2;
                }
                else
                {
                    beyond_0 = false;
                }
                if(beyond_0)
                {
                    int _S90 = gi_3 * int(2);
                    int _S91 = gi_3 * int(3);
                    _S76 = !farFromFootprint_0(px_0 - (&kernelContext_1)->means2d_0[_S90], py_0 - (&kernelContext_1)->means2d_0[_S90 + int(1)], (&kernelContext_1)->conics_0[_S91], (&kernelContext_1)->conics_0[_S91 + int(1)], (&kernelContext_1)->conics_0[_S91 + int(2)]);
                }
                else
                {
                    _S76 = false;
                }
                if(_S76)
                {
                    addEntry_0(gi_3, _S72, t_2, _S88, _S69, _S71, &kernelContext_1);
                }
                beyond_0 = beyond_2;
            }
            else
            {
                beyond_0 = true;
            }
            bool _S92 = simd_all(beyond_0);
            if(_S92)
            {
                break;
            }
            before_0 = before_0 + int(32);
        }
    }
    return;
}

