#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
struct KernelContext_0
{
    int device* dims_0;
    int device* tile_offsets_0;
    float device* depth_params_0;
    float device* camera_0;
    int device* flatten_ids_0;
    float device* center_depths_0;
    float device* extents_0;
    float device* means2d_0;
    float device* conics_0;
    float device* frames_0;
    float device* opacities_0;
    float device* surface_depth_0;
    float device* surface_slope_0;
    uint device* contributors_0;
    uint _S1;
};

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
    float _S2 = dot(dg_0, dg_0);
    (&g_0)->A_0 = _S2;
    (&g_0)->B_0 = dot(og_0, dg_0);
    float3 across_0 = cross(og_0, dg_0);
    float _S3;
    if(_S2 > 0.0)
    {
        _S3 = dot(across_0, across_0) / (&g_0)->A_0;
    }
    else
    {
        _S3 = 0.0;
    }
    (&g_0)->D_0 = _S3;
    return g_0;
}

float peakAlpha_0(const RayGaussian_0 thread* g_1, float opacity_0, float nearPlane_0, float thread* tStar_0)
{
    *tStar_0 = 0.0;
    float _S4 = g_1->A_0;
    if((g_1->A_0) <= 9.99999968265522539e-21)
    {
        return 0.0;
    }
    float _S5 = - g_1->B_0 / _S4;
    *tStar_0 = _S5;
    if(_S5 < nearPlane_0)
    {
        return 0.0;
    }
    float _S6 = min(0.99000000953674316, opacity_0 * exp(-0.5 * g_1->D_0));
    float _S7;
    if(_S6 < 0.00392156979069114)
    {
        _S7 = 0.0;
    }
    else
    {
        _S7 = _S6;
    }
    return _S7;
}

float pointBeyond_0(int beyond_0, float lo_0, float hi_0, float around_0, int j_0)
{
    if(beyond_0 < int(0))
    {
        return max(lo_0, hi_0 - around_0 * float((1U << uint(int(7) - j_0)) - 1U));
    }
    return min(hi_0, lo_0 + around_0 * float((1U << uint(j_0 + int(1))) - 1U));
}

bool negligibleAhead_0(float peak_0, float A_1, float u_0)
{
    bool _S8;
    if(u_0 < 0.0)
    {
        _S8 = (peak_0 * exp(-0.5 * A_1 * u_0 * u_0)) < 0.00009999999747379;
    }
    else
    {
        _S8 = false;
    }
    return _S8;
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
    bool _S9 = u_1 < 0.0;
    if(_S9)
    {
        k_0 = - k_0;
    }
    float byG_0 = k_0 * gt_0 / max(1.0 - gt_0, 9.99999997475242708e-07);
    float byP_0;
    if(_S9)
    {
        byP_0 = 0.0;
    }
    else
    {
        byP_0 = - peak_1 / max(1.0 - peak_1, 9.99999997475242708e-07);
    }
    thread LogTransmittanceGrad_0 r_0;
    float _S10 = - byG_0;
    (&r_0)->dt_0 = _S10 * A_2 * u_1;
    (&r_0)->dV_0 = _S10;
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

float transmittanceAt_0(float peak_2, float tStar_2, float A_3, float t_1, int profile_1)
{
    float dt_1 = t_1 - tStar_2;
    float gt_1 = peak_2 * exp(-0.5 * A_3 * dt_1 * dt_1);
    float _S11;
    if(profile_1 == int(0))
    {
        if(dt_1 >= 0.0)
        {
            _S11 = 1.0 - peak_2;
        }
        else
        {
            _S11 = 1.0 - gt_1;
        }
        return _S11;
    }
    float v_0 = sqrt(1.0 - gt_1);
    if(dt_1 <= 0.0)
    {
        _S11 = v_0;
    }
    else
    {
        _S11 = (1.0 - peak_2) / v_0;
    }
    return _S11;
}

void coopSearch_0(uint3 tid_0, KernelContext_0 thread* kernelContext_0)
{
    bool measure_0;
    bool crossed_0;
    float tS_0;
    float lf_0;
    float sg_0;
    float ext_0;
    float Thi_0;
    float farZ_0;
    float nearZ_0;
    float peak_3;
    float rayA_0;
    float sigma4_0;
    int beyond_1;
    bool ended_0;
    bool every_0;
    bool hiExact_0;
    bool hiExact_1;
    float Tlo_0;
    float Thi_1;
    float Tlo_1;
    float Thi_2;
    float part_0;
    int chunk_0;
    int listed_0;
    uint passedBits_0;
    uint nearBits_0;
    int seg_0;
    int imageWidth_0 = kernelContext_0->dims_0[int(0)];
    int imageHeight_0 = kernelContext_0->dims_0[int(1)];
    int tileSize_0 = kernelContext_0->dims_0[int(2)];
    int numTilesX_0 = kernelContext_0->dims_0[int(3)];
    int iterations_0 = kernelContext_0->dims_0[int(4)];
    int stride_0 = kernelContext_0->dims_0[int(5)];
    int lane_0 = int(kernelContext_0->_S1);
    int sx_0 = int(tid_0.x) / int(32);
    int sy_0 = int(tid_0.y);
    int _S12 = imageWidth_0 / stride_0;
    bool reached_0;
    if(sx_0 >= _S12)
    {
        reached_0 = true;
    }
    else
    {
        int _S13 = imageHeight_0 / stride_0;
        reached_0 = sy_0 >= _S13;
    }
    if(reached_0)
    {
        return;
    }
    int pixel_x_0 = sx_0 * stride_0 + stride_0 / int(2);
    int pixel_y_0 = sy_0 * stride_0 + stride_0 / int(2);
    int _S14 = pixel_y_0 / tileSize_0;
    int _S15 = _S14 * numTilesX_0;
    int _S16 = pixel_x_0 / tileSize_0;
    int tile_id_0 = _S15 + _S16;
    int isect_start_0 = kernelContext_0->tile_offsets_0[tile_id_0];
    int _S17 = kernelContext_0->tile_offsets_0[tile_id_0 + int(1)];
    int _S18 = imageWidth_0 / stride_0;
    int pix_idx_0 = sy_0 * _S18 + sx_0;
    float px_0 = float(pixel_x_0) + 0.5;
    float py_0 = float(pixel_y_0) + 0.5;
    float nearPlane_1 = kernelContext_0->depth_params_0[int(0)];
    float _S19 = kernelContext_0->depth_params_0[int(1)];
    int _S20 = int(kernelContext_0->depth_params_0[int(2)]);
    float xn_0 = (px_0 - kernelContext_0->camera_0[int(18)]) / kernelContext_0->camera_0[int(16)];
    float yn_0 = (py_0 - kernelContext_0->camera_0[int(19)]) / kernelContext_0->camera_0[int(17)];
    float3 _S21 = float3(kernelContext_0->camera_0[int(0)] * xn_0 + kernelContext_0->camera_0[int(4)] * yn_0 + kernelContext_0->camera_0[int(8)], kernelContext_0->camera_0[int(1)] * xn_0 + kernelContext_0->camera_0[int(5)] * yn_0 + kernelContext_0->camera_0[int(9)], kernelContext_0->camera_0[int(2)] * xn_0 + kernelContext_0->camera_0[int(6)] * yn_0 + kernelContext_0->camera_0[int(10)]);
    thread array<float, int(16)> cPeak_0;
    thread array<float, int(16)> cStar_0;
    thread array<float, int(16)> cRayA_0;
    thread array<float, int(16)> cSigma4_0;
    thread array<float, int(16)> cLog_0;
    thread array<float, int(16)> cNear_0;
    thread array<float, int(16)> cFar_0;
    reached_0 = false;
    float tHi_0 = nearPlane_1;
    float sCross_0 = 0.0;
    float tCross_0 = nearPlane_1;
    int cached_0 = int(0);
    int base_0 = isect_start_0;
    int chunk_1 = int(0);
    float logT_0 = 0.0;
    for(;;)
    {
        if(base_0 < _S17)
        {
            measure_0 = !reached_0;
        }
        else
        {
            measure_0 = false;
        }
        if(measure_0)
        {
        }
        else
        {
            break;
        }
        int k_1 = base_0 + lane_0;
        if(k_1 < _S17)
        {
            int gi_0 = kernelContext_0->flatten_ids_0[k_1];
            float _S22 = kernelContext_0->center_depths_0[gi_0] - kernelContext_0->extents_0[gi_0];
            float _S23 = kernelContext_0->center_depths_0[gi_0] - _S19;
            int _S24 = gi_0 * int(2);
            int _S25 = gi_0 * int(3);
            if(!farFromFootprint_0(px_0 - kernelContext_0->means2d_0[_S24], py_0 - kernelContext_0->means2d_0[_S24 + int(1)], kernelContext_0->conics_0[_S25], kernelContext_0->conics_0[_S25 + int(1)], kernelContext_0->conics_0[_S25 + int(2)]))
            {
                int o_0 = gi_0 * int(12);
                RayGaussian_0 g_2 = rayGaussian_0(float3(kernelContext_0->frames_0[o_0], kernelContext_0->frames_0[o_0 + int(1)], kernelContext_0->frames_0[o_0 + int(2)]), float3(kernelContext_0->frames_0[o_0 + int(3)], kernelContext_0->frames_0[o_0 + int(4)], kernelContext_0->frames_0[o_0 + int(5)]), float3(kernelContext_0->frames_0[o_0 + int(6)], kernelContext_0->frames_0[o_0 + int(7)], kernelContext_0->frames_0[o_0 + int(8)]), float3(kernelContext_0->frames_0[o_0 + int(9)], kernelContext_0->frames_0[o_0 + int(10)], kernelContext_0->frames_0[o_0 + int(11)]), _S21);
                float _S26 = kernelContext_0->opacities_0[gi_0];
                thread RayGaussian_0 _S27 = g_2;
                thread float tStar_3;
                float _S28 = peakAlpha_0(&_S27, _S26, nearPlane_1, &tStar_3);
                if(_S28 > 0.0)
                {
                    float _S29 = log(1.0 - _S28);
                    float _S30 = tStar_3;
                    float _S31 = sqrt(g_2.A_0);
                    float sg_1 = 1.0 / _S31;
                    if(_S20 == int(0))
                    {
                        tS_0 = tStar_3;
                    }
                    else
                    {
                        tS_0 = tStar_3 + 4.0 * sg_1;
                    }
                    float _S32 = 4.0 / _S31;
                    float _S33 = tS_0;
                    peak_3 = _S28;
                    tS_0 = _S30;
                    rayA_0 = g_2.A_0;
                    sigma4_0 = _S32;
                    lf_0 = _S29;
                    sg_0 = sg_1;
                    ext_0 = _S33;
                }
                else
                {
                    peak_3 = 0.0;
                    tS_0 = nearPlane_1;
                    rayA_0 = 0.0;
                    sigma4_0 = 0.0;
                    lf_0 = 0.0;
                    sg_0 = 0.0;
                    ext_0 = nearPlane_1;
                }
            }
            else
            {
                peak_3 = 0.0;
                tS_0 = nearPlane_1;
                rayA_0 = 0.0;
                sigma4_0 = 0.0;
                lf_0 = 0.0;
                sg_0 = 0.0;
                ext_0 = nearPlane_1;
            }
            nearZ_0 = _S22;
            farZ_0 = _S23;
        }
        else
        {
            peak_3 = 0.0;
            tS_0 = nearPlane_1;
            rayA_0 = 0.0;
            sigma4_0 = 0.0;
            lf_0 = 0.0;
            nearZ_0 = 3.4028234663852886e+38;
            farZ_0 = 3.4028234663852886e+38;
            sg_0 = 0.0;
            ext_0 = nearPlane_1;
        }
        if(chunk_1 < int(16))
        {
            cPeak_0[chunk_1] = peak_3;
            cStar_0[chunk_1] = tS_0;
            cRayA_0[chunk_1] = rayA_0;
            cSigma4_0[chunk_1] = sigma4_0;
            cLog_0[chunk_1] = lf_0;
            cNear_0[chunk_1] = nearZ_0;
            cFar_0[chunk_1] = farZ_0;
            cached_0 = chunk_1 + int(1);
        }
        int _S34 = chunk_1 + int(1);
        float _S35 = simd_prefix_exclusive_sum(lf_0);
        float incl_0 = _S35 + lf_0;
        if(lf_0 < 0.0)
        {
            crossed_0 = (logT_0 + incl_0) < (log(0.5));
        }
        else
        {
            crossed_0 = false;
        }
        bool _S36 = simd_any(crossed_0);
        if(_S36)
        {
            if(crossed_0)
            {
                beyond_1 = lane_0;
            }
            else
            {
                beyond_1 = int(32);
            }
            int first_0 = simd_min(beyond_1);
            float _S37 = (simd_shuffle((tS_0), ushort((first_0))));
            float _S38 = (simd_shuffle((sg_0), ushort((first_0))));
            if(lane_0 <= first_0)
            {
                Thi_0 = ext_0;
            }
            else
            {
                Thi_0 = nearPlane_1;
            }
            float _S39 = simd_max(Thi_0);
            float _S40 = max(tHi_0, _S39);
            reached_0 = true;
            tHi_0 = _S40;
            sCross_0 = _S38;
            tCross_0 = _S37;
        }
        else
        {
            float _S41 = simd_sum(lf_0);
            float logT_1 = logT_0 + _S41;
            float _S42 = simd_max(ext_0);
            tHi_0 = max(tHi_0, _S42);
            logT_0 = logT_1;
        }
        base_0 = base_0 + int(32);
        chunk_1 = _S34;
    }
    if(!reached_0)
    {
        if(lane_0 == int(0))
        {
            *(kernelContext_0->surface_depth_0+pix_idx_0) = -1.0;
            *(kernelContext_0->surface_slope_0+pix_idx_0) = 0.0;
        }
        return;
    }
    int _S43 = (iterations_0 + int(2)) / int(3);
    float _S44 = 3.0 * sCross_0;
    int _S45 = pix_idx_0 * int(18);
    tS_0 = 0.0;
    lf_0 = nearPlane_1;
    sg_0 = tHi_0;
    beyond_1 = int(0);
    measure_0 = false;
    crossed_0 = false;
    ext_0 = 1.0;
    Thi_0 = 0.0;
    int pass_0 = int(0);
    int passes_0 = _S43;
    for(;;)
    {
        if(pass_0 <= passes_0)
        {
        }
        else
        {
            break;
        }
        bool listing_0 = pass_0 == passes_0;
        thread array<float, int(9)> pts_0;
        bool bracket_0;
        float tLast_0;
        int count_0;
        if(listing_0)
        {
            tLast_0 = tS_0;
            count_0 = int(7);
            bracket_0 = false;
        }
        else
        {
            float _S46 = max(lf_0, tCross_0 - _S44);
            float _S47 = min(sg_0, tCross_0 + _S44);
            if(pass_0 == int(0))
            {
                bracket_0 = _S46 < _S47;
            }
            else
            {
                bracket_0 = false;
            }
            if(bracket_0)
            {
                count_0 = int(0);
                for(;;)
                {
                    if(count_0 < int(9))
                    {
                    }
                    else
                    {
                        break;
                    }
                    pts_0[count_0] = _S46 + (_S47 - _S46) * float(count_0) / 8.0;
                    count_0 = count_0 + int(1);
                }
                count_0 = int(9);
            }
            else
            {
                if(beyond_1 != int(0))
                {
                    count_0 = int(0);
                    for(;;)
                    {
                        if(count_0 < int(7))
                        {
                        }
                        else
                        {
                            break;
                        }
                        pts_0[count_0] = pointBeyond_0(beyond_1, lf_0, sg_0, _S44, count_0);
                        count_0 = count_0 + int(1);
                    }
                }
                else
                {
                    float _S48 = (sg_0 - lf_0) / 8.0;
                    count_0 = int(0);
                    for(;;)
                    {
                        if(count_0 < int(7))
                        {
                        }
                        else
                        {
                            break;
                        }
                        int _S49 = count_0 + int(1);
                        pts_0[count_0] = lf_0 + float(_S49) * _S48;
                        count_0 = _S49;
                    }
                }
                count_0 = int(7);
            }
            tLast_0 = pts_0[count_0 - int(1)];
        }
        thread array<float, int(9)> ls_0;
        int j_1 = int(0);
        for(;;)
        {
            if(j_1 < int(9))
            {
            }
            else
            {
                break;
            }
            ls_0[j_1] = 0.0;
            j_1 = j_1 + int(1);
        }
        int cached_1 = cached_0;
        int listed_1 = int(0);
        base_0 = isect_start_0;
        chunk_1 = int(0);
        float part_1 = 0.0;
        uint passedBits_1 = 0U;
        uint nearBits_1 = 0U;
        for(;;)
        {
            if(base_0 < _S17)
            {
            }
            else
            {
                listed_0 = listed_1;
                ended_0 = true;
                cached_0 = cached_1;
                part_0 = part_1;
                chunk_0 = chunk_1;
                passedBits_0 = passedBits_1;
                nearBits_0 = nearBits_1;
                break;
            }
            if(listing_0)
            {
                reached_0 = chunk_1 >= int(16);
            }
            else
            {
                reached_0 = false;
            }
            if(reached_0)
            {
                listed_0 = listed_1;
                ended_0 = false;
                cached_0 = cached_1;
                part_0 = part_1;
                chunk_0 = chunk_1;
                passedBits_0 = passedBits_1;
                nearBits_0 = nearBits_1;
                break;
            }
            int k_2 = base_0 + lane_0;
            bool _S50 = chunk_1 < cached_1;
            thread float tStar_4 = 0.0;
            if(_S50)
            {
                tStar_4 = cStar_0[chunk_1];
                farZ_0 = cFar_0[chunk_1];
                nearZ_0 = cNear_0[chunk_1];
                Tlo_0 = cPeak_0[chunk_1];
                Thi_1 = cRayA_0[chunk_1];
                Tlo_1 = cSigma4_0[chunk_1];
                Thi_2 = cLog_0[chunk_1];
            }
            else
            {
                if(k_2 < _S17)
                {
                    int gi_1 = kernelContext_0->flatten_ids_0[k_2];
                    float _S51 = kernelContext_0->center_depths_0[gi_1] - kernelContext_0->extents_0[gi_1];
                    farZ_0 = kernelContext_0->center_depths_0[gi_1] - _S19;
                    nearZ_0 = _S51;
                    Tlo_0 = -1.0;
                }
                else
                {
                    farZ_0 = 3.4028234663852886e+38;
                    nearZ_0 = 3.4028234663852886e+38;
                    Tlo_0 = 0.0;
                }
                Thi_1 = 0.0;
                Tlo_1 = 0.0;
                Thi_2 = 0.0;
            }
            bool beyond_2 = farZ_0 > tLast_0;
            if(!beyond_2)
            {
                ended_0 = nearZ_0 <= tLast_0;
            }
            else
            {
                ended_0 = false;
            }
            if(ended_0)
            {
                every_0 = Tlo_0 < 0.0;
            }
            else
            {
                every_0 = false;
            }
            float logFinal_0;
            if(every_0)
            {
                int gi_2 = kernelContext_0->flatten_ids_0[k_2];
                int _S52 = gi_2 * int(2);
                int _S53 = gi_2 * int(3);
                if(!farFromFootprint_0(px_0 - kernelContext_0->means2d_0[_S52], py_0 - kernelContext_0->means2d_0[_S52 + int(1)], kernelContext_0->conics_0[_S53], kernelContext_0->conics_0[_S53 + int(1)], kernelContext_0->conics_0[_S53 + int(2)]))
                {
                    int o_1 = gi_2 * int(12);
                    RayGaussian_0 g_3 = rayGaussian_0(float3(kernelContext_0->frames_0[o_1], kernelContext_0->frames_0[o_1 + int(1)], kernelContext_0->frames_0[o_1 + int(2)]), float3(kernelContext_0->frames_0[o_1 + int(3)], kernelContext_0->frames_0[o_1 + int(4)], kernelContext_0->frames_0[o_1 + int(5)]), float3(kernelContext_0->frames_0[o_1 + int(6)], kernelContext_0->frames_0[o_1 + int(7)], kernelContext_0->frames_0[o_1 + int(8)]), float3(kernelContext_0->frames_0[o_1 + int(9)], kernelContext_0->frames_0[o_1 + int(10)], kernelContext_0->frames_0[o_1 + int(11)]), _S21);
                    float _S54 = kernelContext_0->opacities_0[gi_2];
                    thread RayGaussian_0 _S55 = g_3;
                    float _S56 = peakAlpha_0(&_S55, _S54, nearPlane_1, &tStar_4);
                    if(_S56 > 0.0)
                    {
                        float _S57 = 4.0 / sqrt(g_3.A_0);
                        float _S58 = log(1.0 - _S56);
                        peak_3 = _S56;
                        rayA_0 = g_3.A_0;
                        sigma4_0 = _S57;
                        logFinal_0 = _S58;
                    }
                    else
                    {
                        peak_3 = 0.0;
                        rayA_0 = Thi_1;
                        sigma4_0 = Tlo_1;
                        logFinal_0 = Thi_2;
                    }
                }
                else
                {
                    peak_3 = 0.0;
                    rayA_0 = Thi_1;
                    sigma4_0 = Tlo_1;
                    logFinal_0 = Thi_2;
                }
                if(_S50)
                {
                    cPeak_0[chunk_1] = peak_3;
                    cStar_0[chunk_1] = tStar_4;
                    cRayA_0[chunk_1] = rayA_0;
                    cSigma4_0[chunk_1] = sigma4_0;
                    cLog_0[chunk_1] = logFinal_0;
                }
            }
            else
            {
                peak_3 = Tlo_0;
                rayA_0 = Thi_1;
                sigma4_0 = Tlo_1;
                logFinal_0 = Thi_2;
            }
            if(chunk_1 == cached_1)
            {
                hiExact_0 = chunk_1 < int(16);
            }
            else
            {
                hiExact_0 = false;
            }
            if(hiExact_0)
            {
                cPeak_0[chunk_1] = peak_3;
                cStar_0[chunk_1] = tStar_4;
                cRayA_0[chunk_1] = rayA_0;
                cSigma4_0[chunk_1] = sigma4_0;
                cLog_0[chunk_1] = logFinal_0;
                cNear_0[chunk_1] = nearZ_0;
                cFar_0[chunk_1] = farZ_0;
                chunk_0 = chunk_1 + int(1);
            }
            else
            {
                chunk_0 = cached_1;
            }
            if(ended_0)
            {
                hiExact_1 = peak_3 > 0.0;
            }
            else
            {
                hiExact_1 = false;
            }
            bool contributes_0;
            bool _S59;
            if(listing_0)
            {
                if(hiExact_1)
                {
                    contributes_0 = !negligibleAhead_0(peak_3, rayA_0, tLast_0 - tStar_4);
                }
                else
                {
                    contributes_0 = false;
                }
                if(contributes_0)
                {
                    passedBits_0 = 1U << uint(lane_0);
                }
                else
                {
                    passedBits_0 = 0U;
                }
                uint mask_0 = simd_or(passedBits_0);
                if(lane_0 == int(0))
                {
                    *(kernelContext_0->contributors_0+(_S45 + chunk_1)) = mask_0;
                }
                int _S60 = chunk_1 + int(1);
                if(measure_0)
                {
                    _S59 = contributes_0;
                }
                else
                {
                    _S59 = false;
                }
                if(_S59)
                {
                    part_0 = part_1 + logTransmittanceGrad_0(rayA_0, 1.0, peak_3, true, tStar_4, tLast_0, _S20).dt_0;
                }
                else
                {
                    part_0 = part_1;
                }
                listed_0 = _S60;
                passedBits_0 = passedBits_1;
                nearBits_0 = nearBits_1;
            }
            else
            {
                if(hiExact_1)
                {
                    contributes_0 = (pts_0[int(0)] - tStar_4) > sigma4_0;
                }
                else
                {
                    contributes_0 = false;
                }
                if(hiExact_1)
                {
                    _S59 = !contributes_0;
                }
                else
                {
                    _S59 = false;
                }
                bool inRange_0;
                if(_S59)
                {
                    inRange_0 = (pts_0[count_0 - int(1)] - tStar_4) >= (- sigma4_0);
                }
                else
                {
                    inRange_0 = false;
                }
                if(contributes_0)
                {
                    passedBits_0 = passedBits_1 | (1U << uint(chunk_1));
                }
                else
                {
                    passedBits_0 = passedBits_1;
                }
                if(inRange_0)
                {
                    nearBits_0 = nearBits_1 | (1U << uint(chunk_1));
                }
                else
                {
                    nearBits_0 = nearBits_1;
                }
                listed_0 = listed_1;
                part_0 = part_1;
            }
            int _S61 = chunk_1 + int(1);
            bool _S62 = simd_all(beyond_2);
            if(_S62)
            {
                ended_0 = true;
                cached_0 = chunk_0;
                chunk_0 = _S61;
                break;
            }
            int base_1 = base_0 + int(32);
            cached_1 = chunk_0;
            listed_1 = listed_0;
            base_0 = base_1;
            chunk_1 = _S61;
            part_1 = part_0;
            passedBits_1 = passedBits_0;
            nearBits_1 = nearBits_0;
        }
        if(listing_0)
        {
            float measured_0 = simd_sum(part_0);
            uint _S63 = uint(listed_0) << 8U;
            if(measure_0)
            {
                reached_0 = ended_0;
            }
            else
            {
                reached_0 = false;
            }
            uint _S64;
            if(reached_0)
            {
                _S64 = 2U;
            }
            else
            {
                _S64 = 0U;
            }
            uint _S65 = _S63 | _S64;
            uint _S66;
            if(ended_0)
            {
                _S66 = 0U;
            }
            else
            {
                _S66 = 1U;
            }
            uint state_0 = _S65 | _S66;
            if(lane_0 == int(0))
            {
                int _S67 = _S45 + int(16);
                *(kernelContext_0->contributors_0+_S67) = state_0;
                *(kernelContext_0->contributors_0+(_S67 + int(1))) = (as_type<uint>((measured_0)));
            }
            hiExact_0 = crossed_0;
            Tlo_0 = ext_0;
            Thi_1 = Thi_0;
        }
        else
        {
            uint _S68 = simd_or(passedBits_0 | nearBits_0);
            int first_1 = int(0);
            int end_0 = count_0;
            farZ_0 = 0.0;
            nearZ_0 = 0.0;
            for(;;)
            {
                if(first_1 < end_0)
                {
                }
                else
                {
                    every_0 = false;
                    break;
                }
                int mid_0 = (first_1 + end_0) / int(2);
                float _S69 = pts_0[mid_0];
                seg_0 = int(0);
                Tlo_0 = 0.0;
                for(;;)
                {
                    if(seg_0 < chunk_0)
                    {
                    }
                    else
                    {
                        break;
                    }
                    uint bit_0 = 1U << uint(seg_0);
                    if((_S68 & bit_0) == 0U)
                    {
                        Thi_1 = Tlo_0;
                        seg_0 = seg_0 + int(1);
                        Tlo_0 = Thi_1;
                        continue;
                    }
                    if((nearBits_0 & bit_0) != 0U)
                    {
                        Thi_1 = Tlo_0 + log(transmittanceAt_0(cPeak_0[seg_0], cStar_0[seg_0], cRayA_0[seg_0], _S69, _S20));
                    }
                    else
                    {
                        if((passedBits_0 & bit_0) != 0U)
                        {
                            Thi_1 = Tlo_0 + cLog_0[seg_0];
                        }
                        else
                        {
                            Thi_1 = Tlo_0;
                        }
                    }
                    seg_0 = seg_0 + int(1);
                    Tlo_0 = Thi_1;
                }
                float _S70 = simd_sum(Tlo_0);
                float T_0 = exp(_S70);
                if((abs(T_0 - 0.5)) <= 0.00009999999747379)
                {
                    every_0 = true;
                    break;
                }
                if(T_0 < 0.5)
                {
                    end_0 = mid_0;
                    nearZ_0 = T_0;
                }
                else
                {
                    first_1 = mid_0 + int(1);
                    farZ_0 = T_0;
                }
            }
            int beyond_3;
            if(every_0)
            {
                seg_0 = int(0);
                for(;;)
                {
                    if(seg_0 < chunk_0)
                    {
                    }
                    else
                    {
                        break;
                    }
                    uint bit_1 = 1U << uint(seg_0);
                    if((_S68 & bit_1) == 0U)
                    {
                        seg_0 = seg_0 + int(1);
                        continue;
                    }
                    if((nearBits_0 & bit_1) != 0U)
                    {
                        beyond_3 = int(0);
                        for(;;)
                        {
                            if(beyond_3 < count_0)
                            {
                            }
                            else
                            {
                                break;
                            }
                            ls_0[beyond_3] = ls_0[beyond_3] + log(transmittanceAt_0(cPeak_0[seg_0], cStar_0[seg_0], cRayA_0[seg_0], pts_0[beyond_3], _S20));
                            beyond_3 = beyond_3 + int(1);
                        }
                    }
                    else
                    {
                        if((passedBits_0 & bit_1) != 0U)
                        {
                            beyond_3 = int(0);
                            for(;;)
                            {
                                if(beyond_3 < count_0)
                                {
                                }
                                else
                                {
                                    break;
                                }
                                ls_0[beyond_3] = ls_0[beyond_3] + cLog_0[seg_0];
                                beyond_3 = beyond_3 + int(1);
                            }
                        }
                    }
                    seg_0 = seg_0 + int(1);
                }
                seg_0 = count_0;
                hiExact_0 = crossed_0;
                Tlo_0 = ext_0;
                Thi_1 = Thi_0;
            }
            else
            {
                if(first_1 > int(0))
                {
                    Tlo_0 = farZ_0;
                }
                else
                {
                    Tlo_0 = ext_0;
                }
                if(first_1 < count_0)
                {
                    hiExact_0 = true;
                    Thi_1 = nearZ_0;
                }
                else
                {
                    hiExact_0 = crossed_0;
                    Thi_1 = Thi_0;
                }
                seg_0 = first_1;
            }
            int passes_1;
            int seg_1;
            if(every_0)
            {
                thread array<float, int(9)> Ts_0;
                beyond_3 = int(0);
                for(;;)
                {
                    if(beyond_3 < int(9))
                    {
                    }
                    else
                    {
                        break;
                    }
                    float _S71 = simd_sum(ls_0[beyond_3]);
                    Ts_0[beyond_3] = exp(_S71);
                    beyond_3 = beyond_3 + int(1);
                }
                passes_1 = int(0);
                for(;;)
                {
                    if(passes_1 < count_0)
                    {
                    }
                    else
                    {
                        seg_1 = seg_0;
                        break;
                    }
                    if((Ts_0[passes_1]) < 0.5)
                    {
                        seg_1 = passes_1;
                        break;
                    }
                    passes_1 = passes_1 + int(1);
                }
                if(seg_1 > int(0))
                {
                    Tlo_1 = Ts_0[seg_1 - int(1)];
                }
                else
                {
                    Tlo_1 = Tlo_0;
                }
                if(seg_1 < count_0)
                {
                    hiExact_1 = true;
                    Thi_2 = Ts_0[seg_1];
                }
                else
                {
                    hiExact_1 = hiExact_0;
                    Thi_2 = Thi_1;
                }
            }
            else
            {
                seg_1 = seg_0;
                hiExact_1 = hiExact_0;
                Tlo_1 = Tlo_0;
                Thi_2 = Thi_1;
            }
            bool _S72 = seg_1 == int(0);
            if(_S72)
            {
                peak_3 = lf_0;
            }
            else
            {
                peak_3 = pts_0[seg_1 - int(1)];
            }
            bool _S73 = seg_1 == count_0;
            if(_S73)
            {
                rayA_0 = sg_0;
            }
            else
            {
                rayA_0 = pts_0[seg_1];
            }
            if(!bracket_0)
            {
                beyond_3 = int(0);
            }
            else
            {
                if(_S72)
                {
                    beyond_3 = int(-1);
                }
                else
                {
                    if(_S73)
                    {
                        beyond_3 = int(1);
                    }
                    else
                    {
                        beyond_3 = int(0);
                    }
                }
            }
            if(beyond_3 != int(0))
            {
                passes_1 = passes_0 + int(1);
            }
            else
            {
                passes_1 = passes_0;
            }
            lf_0 = peak_3;
            sg_0 = rayA_0;
            hiExact_0 = hiExact_1;
            Tlo_0 = Tlo_1;
            Thi_1 = Thi_2;
            beyond_1 = beyond_3;
            passes_0 = passes_1;
        }
        int _S74 = pass_0 + int(1);
        if(_S74 == passes_0)
        {
            float _S75 = 0.5 * (lf_0 + sg_0);
            if(hiExact_0)
            {
                reached_0 = Tlo_0 > 0.5;
            }
            else
            {
                reached_0 = false;
            }
            if(reached_0)
            {
                every_0 = Thi_1 < 0.5;
            }
            else
            {
                every_0 = false;
            }
            if(every_0)
            {
                hiExact_1 = sg_0 > lf_0;
            }
            else
            {
                hiExact_1 = false;
            }
            if(hiExact_1)
            {
                float llo_0 = log(Tlo_0);
                float lhi_0 = log(max(Thi_1, 1.00000000317107685e-30));
                float _S76 = sg_0 - lf_0;
                float _S77 = llo_0 - lhi_0;
                float _S78 = lf_0 + _S76 * (llo_0 - log(0.5)) / _S77;
                if(_S77 > 0.00100000004749745)
                {
                    tHi_0 = (lhi_0 - llo_0) / _S76;
                }
                else
                {
                    tHi_0 = 0.0;
                }
                farZ_0 = _S78;
                nearZ_0 = tHi_0;
            }
            else
            {
                farZ_0 = _S75;
                nearZ_0 = 0.0;
            }
            if(lane_0 == int(0))
            {
                *(kernelContext_0->surface_depth_0+pix_idx_0) = farZ_0;
                *(kernelContext_0->surface_slope_0+pix_idx_0) = nearZ_0;
            }
            bool _S79 = nearZ_0 == 0.0;
            tS_0 = farZ_0;
            measure_0 = _S79;
        }
        crossed_0 = hiExact_0;
        ext_0 = Tlo_0;
        Thi_0 = Thi_1;
        pass_0 = _S74;
    }
    return;
}

void coopSearch_1(uint3 tid_1, KernelContext_0 thread* kernelContext_1)
{
    bool measure_1;
    bool crossed_1;
    float tS_1;
    float lf_1;
    float sg_2;
    float ext_1;
    float Thi_3;
    int beyond_4;
    bool ended_1;
    bool hiExact_2;
    bool active_0;
    float depthOut_0;
    float slopeOut_0;
    float newLo_0;
    float newHi_0;
    float part_2;
    int listed_2;
    uint _S80;
    int seg_2;
    int imageWidth_1 = kernelContext_1->dims_0[int(0)];
    int imageHeight_1 = kernelContext_1->dims_0[int(1)];
    int tileSize_1 = kernelContext_1->dims_0[int(2)];
    int numTilesX_1 = kernelContext_1->dims_0[int(3)];
    int iterations_1 = kernelContext_1->dims_0[int(4)];
    int stride_1 = kernelContext_1->dims_0[int(5)];
    int lane_1 = int(kernelContext_1->_S1);
    int sx_1 = int(tid_1.x) / int(32);
    int sy_1 = int(tid_1.y);
    int _S81 = imageWidth_1 / stride_1;
    bool reached_1;
    if(sx_1 >= _S81)
    {
        reached_1 = true;
    }
    else
    {
        int _S82 = imageHeight_1 / stride_1;
        reached_1 = sy_1 >= _S82;
    }
    if(reached_1)
    {
        return;
    }
    int pixel_x_1 = sx_1 * stride_1 + stride_1 / int(2);
    int pixel_y_1 = sy_1 * stride_1 + stride_1 / int(2);
    int _S83 = pixel_y_1 / tileSize_1;
    int _S84 = _S83 * numTilesX_1;
    int _S85 = pixel_x_1 / tileSize_1;
    int tile_id_1 = _S84 + _S85;
    int isect_start_1 = kernelContext_1->tile_offsets_0[tile_id_1];
    int _S86 = kernelContext_1->tile_offsets_0[tile_id_1 + int(1)];
    int _S87 = imageWidth_1 / stride_1;
    int pix_idx_1 = sy_1 * _S87 + sx_1;
    float px_1 = float(pixel_x_1) + 0.5;
    float py_1 = float(pixel_y_1) + 0.5;
    float nearPlane_2 = kernelContext_1->depth_params_0[int(0)];
    float _S88 = kernelContext_1->depth_params_0[int(1)];
    int _S89 = int(kernelContext_1->depth_params_0[int(2)]);
    float xn_1 = (px_1 - kernelContext_1->camera_0[int(18)]) / kernelContext_1->camera_0[int(16)];
    float yn_1 = (py_1 - kernelContext_1->camera_0[int(19)]) / kernelContext_1->camera_0[int(17)];
    float3 _S90 = float3(kernelContext_1->camera_0[int(0)] * xn_1 + kernelContext_1->camera_0[int(4)] * yn_1 + kernelContext_1->camera_0[int(8)], kernelContext_1->camera_0[int(1)] * xn_1 + kernelContext_1->camera_0[int(5)] * yn_1 + kernelContext_1->camera_0[int(9)], kernelContext_1->camera_0[int(2)] * xn_1 + kernelContext_1->camera_0[int(6)] * yn_1 + kernelContext_1->camera_0[int(10)]);
    reached_1 = false;
    float tHi_1 = nearPlane_2;
    float sCross_1 = 0.0;
    float tCross_1 = nearPlane_2;
    int base_2 = isect_start_1;
    int chunk_2 = int(0);
    float logT_2 = 0.0;
    for(;;)
    {
        if(base_2 < _S86)
        {
            measure_1 = !reached_1;
        }
        else
        {
            measure_1 = false;
        }
        if(measure_1)
        {
        }
        else
        {
            break;
        }
        int k_3 = base_2 + lane_1;
        if(k_3 < _S86)
        {
            int gi_3 = kernelContext_1->flatten_ids_0[k_3];
            int _S91 = gi_3 * int(2);
            int _S92 = gi_3 * int(3);
            if(!farFromFootprint_0(px_1 - kernelContext_1->means2d_0[_S91], py_1 - kernelContext_1->means2d_0[_S91 + int(1)], kernelContext_1->conics_0[_S92], kernelContext_1->conics_0[_S92 + int(1)], kernelContext_1->conics_0[_S92 + int(2)]))
            {
                int o_2 = gi_3 * int(12);
                RayGaussian_0 g_4 = rayGaussian_0(float3(kernelContext_1->frames_0[o_2], kernelContext_1->frames_0[o_2 + int(1)], kernelContext_1->frames_0[o_2 + int(2)]), float3(kernelContext_1->frames_0[o_2 + int(3)], kernelContext_1->frames_0[o_2 + int(4)], kernelContext_1->frames_0[o_2 + int(5)]), float3(kernelContext_1->frames_0[o_2 + int(6)], kernelContext_1->frames_0[o_2 + int(7)], kernelContext_1->frames_0[o_2 + int(8)]), float3(kernelContext_1->frames_0[o_2 + int(9)], kernelContext_1->frames_0[o_2 + int(10)], kernelContext_1->frames_0[o_2 + int(11)]), _S90);
                float _S93 = kernelContext_1->opacities_0[gi_3];
                thread RayGaussian_0 _S94 = g_4;
                thread float tStar_5;
                float _S95 = peakAlpha_0(&_S94, _S93, nearPlane_2, &tStar_5);
                if(_S95 > 0.0)
                {
                    float _S96 = log(1.0 - _S95);
                    float _S97 = tStar_5;
                    float sg_3 = 1.0 / sqrt(g_4.A_0);
                    if(_S89 == int(0))
                    {
                        tS_1 = tStar_5;
                    }
                    else
                    {
                        tS_1 = tStar_5 + 4.0 * sg_3;
                    }
                    float _S98 = tS_1;
                    tS_1 = _S97;
                    lf_1 = _S96;
                    sg_2 = sg_3;
                    ext_1 = _S98;
                }
                else
                {
                    tS_1 = nearPlane_2;
                    lf_1 = 0.0;
                    sg_2 = 0.0;
                    ext_1 = nearPlane_2;
                }
            }
            else
            {
                tS_1 = nearPlane_2;
                lf_1 = 0.0;
                sg_2 = 0.0;
                ext_1 = nearPlane_2;
            }
        }
        else
        {
            tS_1 = nearPlane_2;
            lf_1 = 0.0;
            sg_2 = 0.0;
            ext_1 = nearPlane_2;
        }
        int _S99 = chunk_2 + int(1);
        float _S100 = simd_prefix_exclusive_sum(lf_1);
        float incl_1 = _S100 + lf_1;
        if(lf_1 < 0.0)
        {
            crossed_1 = (logT_2 + incl_1) < (log(0.5));
        }
        else
        {
            crossed_1 = false;
        }
        bool _S101 = simd_any(crossed_1);
        if(_S101)
        {
            if(crossed_1)
            {
                beyond_4 = lane_1;
            }
            else
            {
                beyond_4 = int(32);
            }
            int first_2 = simd_min(beyond_4);
            float _S102 = (simd_shuffle((tS_1), ushort((first_2))));
            float _S103 = (simd_shuffle((sg_2), ushort((first_2))));
            if(lane_1 <= first_2)
            {
                Thi_3 = ext_1;
            }
            else
            {
                Thi_3 = nearPlane_2;
            }
            float _S104 = simd_max(Thi_3);
            float _S105 = max(tHi_1, _S104);
            reached_1 = true;
            tHi_1 = _S105;
            sCross_1 = _S103;
            tCross_1 = _S102;
        }
        else
        {
            float _S106 = simd_sum(lf_1);
            float logT_3 = logT_2 + _S106;
            float _S107 = simd_max(ext_1);
            tHi_1 = max(tHi_1, _S107);
            logT_2 = logT_3;
        }
        base_2 = base_2 + int(32);
        chunk_2 = _S99;
    }
    if(!reached_1)
    {
        if(lane_1 == int(0))
        {
            *(kernelContext_1->surface_depth_0+pix_idx_1) = -1.0;
            *(kernelContext_1->surface_slope_0+pix_idx_1) = 0.0;
        }
        return;
    }
    int _S108 = (iterations_1 + int(2)) / int(3);
    float _S109 = 3.0 * sCross_1;
    int _S110 = pix_idx_1 * int(18);
    tS_1 = 0.0;
    lf_1 = nearPlane_2;
    sg_2 = tHi_1;
    beyond_4 = int(0);
    measure_1 = false;
    crossed_1 = false;
    ext_1 = 1.0;
    Thi_3 = 0.0;
    int pass_1 = int(0);
    int passes_2 = _S108;
    for(;;)
    {
        if(pass_1 <= passes_2)
        {
        }
        else
        {
            break;
        }
        bool listing_1 = pass_1 == passes_2;
        thread array<float, int(9)> pts_1;
        bool bracket_1;
        float tLast_1;
        int count_1;
        if(listing_1)
        {
            tLast_1 = tS_1;
            count_1 = int(7);
            bracket_1 = false;
        }
        else
        {
            float _S111 = max(lf_1, tCross_1 - _S109);
            float _S112 = min(sg_2, tCross_1 + _S109);
            if(pass_1 == int(0))
            {
                bracket_1 = _S111 < _S112;
            }
            else
            {
                bracket_1 = false;
            }
            if(bracket_1)
            {
                count_1 = int(0);
                for(;;)
                {
                    if(count_1 < int(9))
                    {
                    }
                    else
                    {
                        break;
                    }
                    pts_1[count_1] = _S111 + (_S112 - _S111) * float(count_1) / 8.0;
                    count_1 = count_1 + int(1);
                }
                count_1 = int(9);
            }
            else
            {
                if(beyond_4 != int(0))
                {
                    count_1 = int(0);
                    for(;;)
                    {
                        if(count_1 < int(7))
                        {
                        }
                        else
                        {
                            break;
                        }
                        pts_1[count_1] = pointBeyond_0(beyond_4, lf_1, sg_2, _S109, count_1);
                        count_1 = count_1 + int(1);
                    }
                }
                else
                {
                    float _S113 = (sg_2 - lf_1) / 8.0;
                    count_1 = int(0);
                    for(;;)
                    {
                        if(count_1 < int(7))
                        {
                        }
                        else
                        {
                            break;
                        }
                        int _S114 = count_1 + int(1);
                        pts_1[count_1] = lf_1 + float(_S114) * _S113;
                        count_1 = _S114;
                    }
                }
                count_1 = int(7);
            }
            tLast_1 = pts_1[count_1 - int(1)];
        }
        thread array<float, int(9)> ls_1;
        int j_2 = int(0);
        for(;;)
        {
            if(j_2 < int(9))
            {
            }
            else
            {
                break;
            }
            ls_1[j_2] = 0.0;
            j_2 = j_2 + int(1);
        }
        int listed_3 = int(0);
        base_2 = isect_start_1;
        chunk_2 = int(0);
        float part_3 = 0.0;
        for(;;)
        {
            if(base_2 < _S86)
            {
            }
            else
            {
                listed_2 = listed_3;
                ended_1 = true;
                part_2 = part_3;
                break;
            }
            if(listing_1)
            {
                reached_1 = chunk_2 >= int(16);
            }
            else
            {
                reached_1 = false;
            }
            if(reached_1)
            {
                listed_2 = listed_3;
                ended_1 = false;
                part_2 = part_3;
                break;
            }
            int k_4 = base_2 + lane_1;
            thread float tStar_6 = 0.0;
            if(k_4 < _S86)
            {
                int gi_4 = kernelContext_1->flatten_ids_0[k_4];
                float _S115 = kernelContext_1->center_depths_0[gi_4] - kernelContext_1->extents_0[gi_4];
                depthOut_0 = kernelContext_1->center_depths_0[gi_4] - _S88;
                slopeOut_0 = _S115;
                newLo_0 = -1.0;
            }
            else
            {
                depthOut_0 = 3.4028234663852886e+38;
                slopeOut_0 = 3.4028234663852886e+38;
                newLo_0 = 0.0;
            }
            bool beyond_5 = depthOut_0 > tLast_1;
            if(!beyond_5)
            {
                ended_1 = slopeOut_0 <= tLast_1;
            }
            else
            {
                ended_1 = false;
            }
            if(ended_1)
            {
                hiExact_2 = newLo_0 < 0.0;
            }
            else
            {
                hiExact_2 = false;
            }
            float rayA_1;
            float sigma4_1;
            float logFinal_1;
            if(hiExact_2)
            {
                int gi_5 = kernelContext_1->flatten_ids_0[k_4];
                int _S116 = gi_5 * int(2);
                int _S117 = gi_5 * int(3);
                if(!farFromFootprint_0(px_1 - kernelContext_1->means2d_0[_S116], py_1 - kernelContext_1->means2d_0[_S116 + int(1)], kernelContext_1->conics_0[_S117], kernelContext_1->conics_0[_S117 + int(1)], kernelContext_1->conics_0[_S117 + int(2)]))
                {
                    int o_3 = gi_5 * int(12);
                    RayGaussian_0 g_5 = rayGaussian_0(float3(kernelContext_1->frames_0[o_3], kernelContext_1->frames_0[o_3 + int(1)], kernelContext_1->frames_0[o_3 + int(2)]), float3(kernelContext_1->frames_0[o_3 + int(3)], kernelContext_1->frames_0[o_3 + int(4)], kernelContext_1->frames_0[o_3 + int(5)]), float3(kernelContext_1->frames_0[o_3 + int(6)], kernelContext_1->frames_0[o_3 + int(7)], kernelContext_1->frames_0[o_3 + int(8)]), float3(kernelContext_1->frames_0[o_3 + int(9)], kernelContext_1->frames_0[o_3 + int(10)], kernelContext_1->frames_0[o_3 + int(11)]), _S90);
                    float _S118 = kernelContext_1->opacities_0[gi_5];
                    thread RayGaussian_0 _S119 = g_5;
                    float _S120 = peakAlpha_0(&_S119, _S118, nearPlane_2, &tStar_6);
                    if(_S120 > 0.0)
                    {
                        float _S121 = 4.0 / sqrt(g_5.A_0);
                        float _S122 = log(1.0 - _S120);
                        newHi_0 = _S120;
                        rayA_1 = g_5.A_0;
                        sigma4_1 = _S121;
                        logFinal_1 = _S122;
                    }
                    else
                    {
                        newHi_0 = 0.0;
                        rayA_1 = 0.0;
                        sigma4_1 = 0.0;
                        logFinal_1 = 0.0;
                    }
                }
                else
                {
                    newHi_0 = 0.0;
                    rayA_1 = 0.0;
                    sigma4_1 = 0.0;
                    logFinal_1 = 0.0;
                }
            }
            else
            {
                newHi_0 = newLo_0;
                rayA_1 = 0.0;
                sigma4_1 = 0.0;
                logFinal_1 = 0.0;
            }
            if(ended_1)
            {
                active_0 = newHi_0 > 0.0;
            }
            else
            {
                active_0 = false;
            }
            bool contributes_1;
            bool _S123;
            if(listing_1)
            {
                if(active_0)
                {
                    contributes_1 = !negligibleAhead_0(newHi_0, rayA_1, tLast_1 - tStar_6);
                }
                else
                {
                    contributes_1 = false;
                }
                if(contributes_1)
                {
                    _S80 = 1U << uint(lane_1);
                }
                else
                {
                    _S80 = 0U;
                }
                uint mask_1 = simd_or(_S80);
                if(lane_1 == int(0))
                {
                    *(kernelContext_1->contributors_0+(_S110 + chunk_2)) = mask_1;
                }
                int _S124 = chunk_2 + int(1);
                if(measure_1)
                {
                    _S123 = contributes_1;
                }
                else
                {
                    _S123 = false;
                }
                if(_S123)
                {
                    part_2 = part_3 + logTransmittanceGrad_0(rayA_1, 1.0, newHi_0, true, tStar_6, tLast_1, _S89).dt_0;
                }
                else
                {
                    part_2 = part_3;
                }
                listed_2 = _S124;
            }
            else
            {
                if(active_0)
                {
                    contributes_1 = (pts_1[int(0)] - tStar_6) > sigma4_1;
                }
                else
                {
                    contributes_1 = false;
                }
                if(active_0)
                {
                    _S123 = !contributes_1;
                }
                else
                {
                    _S123 = false;
                }
                bool inRange_1;
                if(_S123)
                {
                    inRange_1 = (pts_1[count_1 - int(1)] - tStar_6) >= (- sigma4_1);
                }
                else
                {
                    inRange_1 = false;
                }
                if(contributes_1)
                {
                    listed_2 = int(0);
                    for(;;)
                    {
                        if(listed_2 < count_1)
                        {
                        }
                        else
                        {
                            break;
                        }
                        ls_1[listed_2] = ls_1[listed_2] + logFinal_1;
                        listed_2 = listed_2 + int(1);
                    }
                }
                if(inRange_1)
                {
                    listed_2 = int(0);
                    for(;;)
                    {
                        if(listed_2 < count_1)
                        {
                        }
                        else
                        {
                            break;
                        }
                        ls_1[listed_2] = ls_1[listed_2] + log(transmittanceAt_0(newHi_0, tStar_6, rayA_1, pts_1[listed_2], _S89));
                        listed_2 = listed_2 + int(1);
                    }
                }
                listed_2 = listed_3;
                part_2 = part_3;
            }
            int _S125 = chunk_2 + int(1);
            bool _S126 = simd_all(beyond_5);
            if(_S126)
            {
                ended_1 = true;
                break;
            }
            int base_3 = base_2 + int(32);
            listed_3 = listed_2;
            base_2 = base_3;
            chunk_2 = _S125;
            part_3 = part_2;
        }
        if(listing_1)
        {
            float measured_1 = simd_sum(part_2);
            uint _S127 = uint(listed_2) << 8U;
            if(measure_1)
            {
                reached_1 = ended_1;
            }
            else
            {
                reached_1 = false;
            }
            if(reached_1)
            {
                _S80 = 2U;
            }
            else
            {
                _S80 = 0U;
            }
            uint _S128 = _S127 | _S80;
            uint _S129;
            if(ended_1)
            {
                _S129 = 0U;
            }
            else
            {
                _S129 = 1U;
            }
            uint state_1 = _S128 | _S129;
            if(lane_1 == int(0))
            {
                int _S130 = _S110 + int(16);
                *(kernelContext_1->contributors_0+_S130) = state_1;
                *(kernelContext_1->contributors_0+(_S130 + int(1))) = (as_type<uint>((measured_1)));
            }
        }
        else
        {
            thread array<float, int(9)> Ts_1;
            int j_3 = int(0);
            for(;;)
            {
                if(j_3 < int(9))
                {
                }
                else
                {
                    break;
                }
                float _S131 = simd_sum(ls_1[j_3]);
                Ts_1[j_3] = exp(_S131);
                j_3 = j_3 + int(1);
            }
            int j_4 = int(0);
            for(;;)
            {
                if(j_4 < count_1)
                {
                }
                else
                {
                    seg_2 = count_1;
                    break;
                }
                if((Ts_1[j_4]) < 0.5)
                {
                    seg_2 = j_4;
                    break;
                }
                j_4 = j_4 + int(1);
            }
            if(seg_2 > int(0))
            {
                depthOut_0 = Ts_1[seg_2 - int(1)];
            }
            else
            {
                depthOut_0 = ext_1;
            }
            if(seg_2 < count_1)
            {
                hiExact_2 = true;
                slopeOut_0 = Ts_1[seg_2];
            }
            else
            {
                hiExact_2 = crossed_1;
                slopeOut_0 = Thi_3;
            }
            bool _S132 = seg_2 == int(0);
            if(_S132)
            {
                newLo_0 = lf_1;
            }
            else
            {
                newLo_0 = pts_1[seg_2 - int(1)];
            }
            bool _S133 = seg_2 == count_1;
            if(_S133)
            {
                newHi_0 = sg_2;
            }
            else
            {
                newHi_0 = pts_1[seg_2];
            }
            int beyond_6;
            if(!bracket_1)
            {
                beyond_6 = int(0);
            }
            else
            {
                if(_S132)
                {
                    beyond_6 = int(-1);
                }
                else
                {
                    if(_S133)
                    {
                        beyond_6 = int(1);
                    }
                    else
                    {
                        beyond_6 = int(0);
                    }
                }
            }
            int passes_3;
            if(beyond_6 != int(0))
            {
                passes_3 = passes_2 + int(1);
            }
            else
            {
                passes_3 = passes_2;
            }
            lf_1 = newLo_0;
            sg_2 = newHi_0;
            crossed_1 = hiExact_2;
            ext_1 = depthOut_0;
            Thi_3 = slopeOut_0;
            beyond_4 = beyond_6;
            passes_2 = passes_3;
        }
        int _S134 = pass_1 + int(1);
        if(_S134 == passes_2)
        {
            float _S135 = 0.5 * (lf_1 + sg_2);
            if(crossed_1)
            {
                reached_1 = ext_1 > 0.5;
            }
            else
            {
                reached_1 = false;
            }
            if(reached_1)
            {
                hiExact_2 = Thi_3 < 0.5;
            }
            else
            {
                hiExact_2 = false;
            }
            if(hiExact_2)
            {
                active_0 = sg_2 > lf_1;
            }
            else
            {
                active_0 = false;
            }
            if(active_0)
            {
                float llo_1 = log(ext_1);
                float lhi_1 = log(max(Thi_3, 1.00000000317107685e-30));
                float _S136 = sg_2 - lf_1;
                float _S137 = llo_1 - lhi_1;
                float _S138 = lf_1 + _S136 * (llo_1 - log(0.5)) / _S137;
                if(_S137 > 0.00100000004749745)
                {
                    tHi_1 = (lhi_1 - llo_1) / _S136;
                }
                else
                {
                    tHi_1 = 0.0;
                }
                depthOut_0 = _S138;
                slopeOut_0 = tHi_1;
            }
            else
            {
                depthOut_0 = _S135;
                slopeOut_0 = 0.0;
            }
            if(lane_1 == int(0))
            {
                *(kernelContext_1->surface_depth_0+pix_idx_1) = depthOut_0;
                *(kernelContext_1->surface_slope_0+pix_idx_1) = slopeOut_0;
            }
            bool _S139 = slopeOut_0 == 0.0;
            tS_1 = depthOut_0;
            measure_1 = _S139;
        }
        pass_1 = _S134;
    }
    return;
}

[[kernel]] void gof_depth_coop_listed(uint3 tid_2 [[thread_position_in_grid]], uint _builtinWaveLaneIndex_0 [[thread_index_in_simdgroup]], int device* dims_1 [[buffer(16)]], int device* tile_offsets_1 [[buffer(15)]], float device* depth_params_1 [[buffer(18)]], float device* camera_1 [[buffer(17)]], int device* flatten_ids_1 [[buffer(14)]], float device* center_depths_1 [[buffer(10)]], float device* extents_1 [[buffer(9)]], float device* means2d_1 [[buffer(12)]], float device* conics_1 [[buffer(13)]], float device* frames_1 [[buffer(8)]], float device* opacities_1 [[buffer(11)]], float device* surface_depth_1 [[buffer(19)]], float device* surface_slope_1 [[buffer(20)]], uint device* contributors_1 [[buffer(0)]])
{
    thread KernelContext_0 kernelContext_2;
    (&kernelContext_2)->dims_0 = dims_1;
    (&kernelContext_2)->tile_offsets_0 = tile_offsets_1;
    (&kernelContext_2)->depth_params_0 = depth_params_1;
    (&kernelContext_2)->camera_0 = camera_1;
    (&kernelContext_2)->flatten_ids_0 = flatten_ids_1;
    (&kernelContext_2)->center_depths_0 = center_depths_1;
    (&kernelContext_2)->extents_0 = extents_1;
    (&kernelContext_2)->means2d_0 = means2d_1;
    (&kernelContext_2)->conics_0 = conics_1;
    (&kernelContext_2)->frames_0 = frames_1;
    (&kernelContext_2)->opacities_0 = opacities_1;
    (&kernelContext_2)->surface_depth_0 = surface_depth_1;
    (&kernelContext_2)->surface_slope_0 = surface_slope_1;
    (&kernelContext_2)->contributors_0 = contributors_1;
    (&kernelContext_2)->_S1 = _builtinWaveLaneIndex_0;
    int stride_2 = dims_1[int(5)];
    int _S140 = int(tid_2.x);
    int pixel_x_2 = _S140 / int(32) * stride_2 + stride_2 / int(2);
    int _S141 = int(tid_2.y);
    int _S142 = (_S141 * stride_2 + stride_2 / int(2)) / dims_1[int(2)];
    int _S143 = _S142 * (&kernelContext_2)->dims_0[int(3)];
    int _S144 = pixel_x_2 / (&kernelContext_2)->dims_0[int(2)];
    int tile_id_2 = _S143 + _S144;
    int _S145 = _S140 / int(32);
    int _S146 = (&kernelContext_2)->dims_0[int(0)] / stride_2;
    bool inside_0;
    if(_S145 < _S146)
    {
        int _S147 = (&kernelContext_2)->dims_0[int(1)] / stride_2;
        inside_0 = _S141 < _S147;
    }
    else
    {
        inside_0 = false;
    }
    if(inside_0)
    {
        inside_0 = ((&kernelContext_2)->tile_offsets_0[tile_id_2 + int(1)] - (&kernelContext_2)->tile_offsets_0[tile_id_2]) > int(512);
    }
    else
    {
        inside_0 = false;
    }
    if(inside_0)
    {
        coopSearch_1(tid_2, &kernelContext_2);
    }
    else
    {
        coopSearch_0(tid_2, &kernelContext_2);
    }
    return;
}

