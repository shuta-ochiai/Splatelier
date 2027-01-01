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

float pointBeyond_0(int beyond_0, float lo_0, float hi_0, float around_0, int j_0)
{
    if(beyond_0 < int(0))
    {
        return max(lo_0, hi_0 - around_0 * float((1U << uint(int(7) - j_0)) - 1U));
    }
    return min(hi_0, lo_0 + around_0 * float((1U << uint(j_0 + int(1))) - 1U));
}

float transmittanceAt_0(float peak_0, float tStar_1, float A_1, float t_0, int profile_0)
{
    float dt_0 = t_0 - tStar_1;
    float gt_0 = peak_0 * exp(-0.5 * A_1 * dt_0 * dt_0);
    float _S7;
    if(profile_0 == int(0))
    {
        if(dt_0 >= 0.0)
        {
            _S7 = 1.0 - peak_0;
        }
        else
        {
            _S7 = 1.0 - gt_0;
        }
        return _S7;
    }
    float v_0 = sqrt(1.0 - gt_0);
    if(dt_0 <= 0.0)
    {
        _S7 = v_0;
    }
    else
    {
        _S7 = (1.0 - peak_0) / v_0;
    }
    return _S7;
}

struct KernelContext_0
{
    int device* dims_0;
    int device* tile_offsets_0;
    float device* depth_params_0;
    float device* camera_0;
    int device* flatten_ids_0;
    float device* means2d_0;
    float device* conics_0;
    float device* frames_0;
    float device* opacities_0;
    float device* surface_depth_0;
    float device* surface_slope_0;
    float device* center_depths_0;
    float device* extents_0;
};

[[kernel]] void gof_depth_train(uint3 tid_0 [[thread_position_in_grid]], int device* dims_1 [[buffer(15)]], int device* tile_offsets_1 [[buffer(14)]], float device* depth_params_1 [[buffer(17)]], float device* camera_1 [[buffer(16)]], int device* flatten_ids_1 [[buffer(13)]], float device* means2d_1 [[buffer(11)]], float device* conics_1 [[buffer(12)]], float device* frames_1 [[buffer(7)]], float device* opacities_1 [[buffer(10)]], float device* surface_depth_1 [[buffer(18)]], float device* surface_slope_1 [[buffer(19)]], float device* center_depths_1 [[buffer(9)]], float device* extents_1 [[buffer(8)]])
{
    float sCross_0;
    float tCross_0;
    int j_1;
    int seg_0;
    thread KernelContext_0 kernelContext_0;
    (&kernelContext_0)->dims_0 = dims_1;
    (&kernelContext_0)->tile_offsets_0 = tile_offsets_1;
    (&kernelContext_0)->depth_params_0 = depth_params_1;
    (&kernelContext_0)->camera_0 = camera_1;
    (&kernelContext_0)->flatten_ids_0 = flatten_ids_1;
    (&kernelContext_0)->means2d_0 = means2d_1;
    (&kernelContext_0)->conics_0 = conics_1;
    (&kernelContext_0)->frames_0 = frames_1;
    (&kernelContext_0)->opacities_0 = opacities_1;
    (&kernelContext_0)->surface_depth_0 = surface_depth_1;
    (&kernelContext_0)->surface_slope_0 = surface_slope_1;
    (&kernelContext_0)->center_depths_0 = center_depths_1;
    (&kernelContext_0)->extents_0 = extents_1;
    int imageWidth_0 = dims_1[int(0)];
    int imageHeight_0 = dims_1[int(1)];
    int tileSize_0 = dims_1[int(2)];
    int numTilesX_0 = dims_1[int(3)];
    int iterations_0 = dims_1[int(4)];
    int stride_0 = dims_1[int(5)];
    int _S8 = int(tid_0.x);
    int _S9 = imageWidth_0 / stride_0;
    bool reached_0;
    if(_S8 >= _S9)
    {
        reached_0 = true;
    }
    else
    {
        int _S10 = int(tid_0.y);
        int _S11 = imageHeight_0 / stride_0;
        reached_0 = _S10 >= _S11;
    }
    if(reached_0)
    {
        return;
    }
    int pixel_x_0 = _S8 * stride_0 + stride_0 / int(2);
    int _S12 = int(tid_0.y);
    int pixel_y_0 = _S12 * stride_0 + stride_0 / int(2);
    int _S13 = pixel_y_0 / tileSize_0;
    int _S14 = _S13 * numTilesX_0;
    int _S15 = pixel_x_0 / tileSize_0;
    int tile_id_0 = _S14 + _S15;
    int isect_start_0 = (&kernelContext_0)->tile_offsets_0[tile_id_0];
    int _S16 = (&kernelContext_0)->tile_offsets_0[tile_id_0 + int(1)];
    int _S17 = imageWidth_0 / stride_0;
    int pix_idx_0 = _S12 * _S17 + _S8;
    float px_0 = float(pixel_x_0) + 0.5;
    float py_0 = float(pixel_y_0) + 0.5;
    float nearPlane_1 = (&kernelContext_0)->depth_params_0[int(0)];
    float _S18 = (&kernelContext_0)->depth_params_0[int(1)];
    int _S19 = int((&kernelContext_0)->depth_params_0[int(2)]);
    float xn_0 = (px_0 - (&kernelContext_0)->camera_0[int(18)]) / (&kernelContext_0)->camera_0[int(16)];
    float yn_0 = (py_0 - (&kernelContext_0)->camera_0[int(19)]) / (&kernelContext_0)->camera_0[int(17)];
    float3 _S20 = float3((&kernelContext_0)->camera_0[int(0)] * xn_0 + (&kernelContext_0)->camera_0[int(4)] * yn_0 + (&kernelContext_0)->camera_0[int(8)], (&kernelContext_0)->camera_0[int(1)] * xn_0 + (&kernelContext_0)->camera_0[int(5)] * yn_0 + (&kernelContext_0)->camera_0[int(9)], (&kernelContext_0)->camera_0[int(2)] * xn_0 + (&kernelContext_0)->camera_0[int(6)] * yn_0 + (&kernelContext_0)->camera_0[int(10)]);
    float tHi_0 = nearPlane_1;
    int k_0 = isect_start_0;
    float T_0 = 1.0;
    for(;;)
    {
        if(k_0 < _S16)
        {
        }
        else
        {
            reached_0 = false;
            sCross_0 = 0.0;
            tCross_0 = nearPlane_1;
            break;
        }
        int gi_0 = (&kernelContext_0)->flatten_ids_0[k_0];
        int _S21 = gi_0 * int(2);
        int _S22 = gi_0 * int(3);
        if(farFromFootprint_0(px_0 - (&kernelContext_0)->means2d_0[_S21], py_0 - (&kernelContext_0)->means2d_0[_S21 + int(1)], (&kernelContext_0)->conics_0[_S22], (&kernelContext_0)->conics_0[_S22 + int(1)], (&kernelContext_0)->conics_0[_S22 + int(2)]))
        {
            k_0 = k_0 + int(1);
            continue;
        }
        int o_0 = gi_0 * int(12);
        RayGaussian_0 g_2 = rayGaussian_0(float3((&kernelContext_0)->frames_0[o_0], (&kernelContext_0)->frames_0[o_0 + int(1)], (&kernelContext_0)->frames_0[o_0 + int(2)]), float3((&kernelContext_0)->frames_0[o_0 + int(3)], (&kernelContext_0)->frames_0[o_0 + int(4)], (&kernelContext_0)->frames_0[o_0 + int(5)]), float3((&kernelContext_0)->frames_0[o_0 + int(6)], (&kernelContext_0)->frames_0[o_0 + int(7)], (&kernelContext_0)->frames_0[o_0 + int(8)]), float3((&kernelContext_0)->frames_0[o_0 + int(9)], (&kernelContext_0)->frames_0[o_0 + int(10)], (&kernelContext_0)->frames_0[o_0 + int(11)]), _S20);
        float _S23 = (&kernelContext_0)->opacities_0[gi_0];
        thread RayGaussian_0 _S24 = g_2;
        thread float tStar_2;
        float _S25 = peakAlpha_0(&_S24, _S23, nearPlane_1, &tStar_2);
        if(_S25 <= 0.0)
        {
            k_0 = k_0 + int(1);
            continue;
        }
        float T_1 = T_0 * (1.0 - _S25);
        if(_S19 == int(0))
        {
            sCross_0 = tStar_2;
        }
        else
        {
            sCross_0 = tStar_2 + 4.0 / sqrt(g_2.A_0);
        }
        float _S26 = max(tHi_0, sCross_0);
        if(T_1 < 0.5)
        {
            float _S27 = 1.0 / sqrt(g_2.A_0);
            reached_0 = true;
            tHi_0 = _S26;
            sCross_0 = _S27;
            tCross_0 = tStar_2;
            break;
        }
        tHi_0 = _S26;
        T_0 = T_1;
        k_0 = k_0 + int(1);
    }
    if(!reached_0)
    {
        *((&kernelContext_0)->surface_depth_0+pix_idx_0) = -1.0;
        *((&kernelContext_0)->surface_slope_0+pix_idx_0) = 0.0;
        return;
    }
    int _S28 = (iterations_0 + int(2)) / int(3);
    float _S29 = 3.0 * sCross_0;
    float newLo_0 = nearPlane_1;
    float newHi_0 = tHi_0;
    int beyond_1 = int(0);
    bool hiExact_0 = false;
    float Tlo_0 = 1.0;
    float Thi_0 = 0.0;
    int pass_0 = int(0);
    int passes_0 = _S28;
    for(;;)
    {
        if(pass_0 < passes_0)
        {
        }
        else
        {
            break;
        }
        thread array<float, int(9)> pts_0;
        float _S30 = max(newLo_0, tCross_0 - _S29);
        float _S31 = min(newHi_0, tCross_0 + _S29);
        bool bracket_0;
        if(pass_0 == int(0))
        {
            bracket_0 = _S30 < _S31;
        }
        else
        {
            bracket_0 = false;
        }
        int count_0;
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
                pts_0[count_0] = _S30 + (_S31 - _S30) * float(count_0) / 8.0;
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
                    pts_0[count_0] = pointBeyond_0(beyond_1, newLo_0, newHi_0, _S29, count_0);
                    count_0 = count_0 + int(1);
                }
            }
            else
            {
                float _S32 = (newHi_0 - newLo_0) / 8.0;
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
                    int _S33 = count_0 + int(1);
                    pts_0[count_0] = newLo_0 + float(_S33) * _S32;
                    count_0 = _S33;
                }
            }
            count_0 = int(7);
        }
        float _S34 = pts_0[count_0 - int(1)];
        thread array<float, int(9)> Ts_0;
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
            Ts_0[j_2] = 1.0;
            j_2 = j_2 + int(1);
        }
        k_0 = isect_start_0;
        for(;;)
        {
            if(k_0 < _S16)
            {
            }
            else
            {
                break;
            }
            int gi_1 = (&kernelContext_0)->flatten_ids_0[k_0];
            if(((&kernelContext_0)->center_depths_0[gi_1] - _S18) > _S34)
            {
                break;
            }
            if(((&kernelContext_0)->center_depths_0[gi_1] - (&kernelContext_0)->extents_0[gi_1]) > _S34)
            {
                k_0 = k_0 + int(1);
                continue;
            }
            int _S35 = gi_1 * int(2);
            int _S36 = gi_1 * int(3);
            if(farFromFootprint_0(px_0 - (&kernelContext_0)->means2d_0[_S35], py_0 - (&kernelContext_0)->means2d_0[_S35 + int(1)], (&kernelContext_0)->conics_0[_S36], (&kernelContext_0)->conics_0[_S36 + int(1)], (&kernelContext_0)->conics_0[_S36 + int(2)]))
            {
                k_0 = k_0 + int(1);
                continue;
            }
            int o_1 = gi_1 * int(12);
            RayGaussian_0 g_3 = rayGaussian_0(float3((&kernelContext_0)->frames_0[o_1], (&kernelContext_0)->frames_0[o_1 + int(1)], (&kernelContext_0)->frames_0[o_1 + int(2)]), float3((&kernelContext_0)->frames_0[o_1 + int(3)], (&kernelContext_0)->frames_0[o_1 + int(4)], (&kernelContext_0)->frames_0[o_1 + int(5)]), float3((&kernelContext_0)->frames_0[o_1 + int(6)], (&kernelContext_0)->frames_0[o_1 + int(7)], (&kernelContext_0)->frames_0[o_1 + int(8)]), float3((&kernelContext_0)->frames_0[o_1 + int(9)], (&kernelContext_0)->frames_0[o_1 + int(10)], (&kernelContext_0)->frames_0[o_1 + int(11)]), _S20);
            float _S37 = (&kernelContext_0)->opacities_0[gi_1];
            thread RayGaussian_0 _S38 = g_3;
            thread float tStar_3;
            float _S39 = peakAlpha_0(&_S38, _S37, nearPlane_1, &tStar_3);
            if(_S39 <= 0.0)
            {
                k_0 = k_0 + int(1);
                continue;
            }
            float sigma4_0 = 4.0 / sqrt(g_3.A_0);
            if((pts_0[int(0)] - tStar_3) > sigma4_0)
            {
                j_1 = int(0);
                for(;;)
                {
                    if(j_1 < count_0)
                    {
                    }
                    else
                    {
                        break;
                    }
                    Ts_0[j_1] = Ts_0[j_1] * (1.0 - _S39);
                    j_1 = j_1 + int(1);
                }
            }
            else
            {
                if((pts_0[count_0 - int(1)] - tStar_3) >= (- sigma4_0))
                {
                    j_1 = int(0);
                    for(;;)
                    {
                        if(j_1 < count_0)
                        {
                        }
                        else
                        {
                            break;
                        }
                        Ts_0[j_1] = Ts_0[j_1] * transmittanceAt_0(_S39, tStar_3, g_3.A_0, pts_0[j_1], _S19);
                        j_1 = j_1 + int(1);
                    }
                }
            }
            if((Ts_0[int(0)]) < 0.5)
            {
                break;
            }
            k_0 = k_0 + int(1);
        }
        j_1 = int(0);
        for(;;)
        {
            if(j_1 < count_0)
            {
            }
            else
            {
                seg_0 = count_0;
                break;
            }
            if((Ts_0[j_1]) < 0.5)
            {
                seg_0 = j_1;
                break;
            }
            j_1 = j_1 + int(1);
        }
        if(seg_0 > int(0))
        {
            Tlo_0 = Ts_0[seg_0 - int(1)];
        }
        bool _S40 = seg_0 == int(0);
        if(_S40)
        {
            hiExact_0 = false;
        }
        else
        {
            bool hiExact_1;
            float Thi_1;
            if(seg_0 < count_0)
            {
                hiExact_1 = true;
                Thi_1 = Ts_0[seg_0];
            }
            else
            {
                hiExact_1 = hiExact_0;
                Thi_1 = Thi_0;
            }
            hiExact_0 = hiExact_1;
            Thi_0 = Thi_1;
        }
        if(_S40)
        {
        }
        else
        {
            newLo_0 = pts_0[seg_0 - int(1)];
        }
        bool _S41 = seg_0 == count_0;
        if(_S41)
        {
        }
        else
        {
            newHi_0 = pts_0[seg_0];
        }
        if(!bracket_0)
        {
            beyond_1 = int(0);
        }
        else
        {
            int _S42;
            if(_S40)
            {
                _S42 = int(-1);
            }
            else
            {
                if(_S41)
                {
                    _S42 = int(1);
                }
                else
                {
                    _S42 = int(0);
                }
            }
            beyond_1 = _S42;
        }
        if(beyond_1 != int(0))
        {
            passes_0 = passes_0 + int(1);
        }
        pass_0 = pass_0 + int(1);
    }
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
        reached_0 = Thi_0 < 0.5;
    }
    else
    {
        reached_0 = false;
    }
    if(reached_0)
    {
        reached_0 = newHi_0 > newLo_0;
    }
    else
    {
        reached_0 = false;
    }
    if(reached_0)
    {
        float llo_0 = log(Tlo_0);
        float lhi_0 = log(max(Thi_0, 1.00000000317107685e-30));
        float _S43 = newHi_0 - newLo_0;
        float _S44 = llo_0 - lhi_0;
        *((&kernelContext_0)->surface_depth_0+pix_idx_0) = newLo_0 + _S43 * (llo_0 - log(0.5)) / _S44;
        float device* _S45 = (&kernelContext_0)->surface_slope_0+pix_idx_0;
        if(_S44 > 0.00100000004749745)
        {
            tHi_0 = (lhi_0 - llo_0) / _S43;
        }
        else
        {
            tHi_0 = 0.0;
        }
        *_S45 = tHi_0;
    }
    else
    {
        *((&kernelContext_0)->surface_depth_0+pix_idx_0) = 0.5 * (newLo_0 + newHi_0);
        *((&kernelContext_0)->surface_slope_0+pix_idx_0) = 0.0;
    }
    return;
}

