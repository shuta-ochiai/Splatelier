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
};

[[kernel]] void gof_depth_bwd_tile(uint3 tid_0 [[thread_position_in_grid]], int device* dims_1 [[buffer(16)]], float device* fwd_depth_1 [[buffer(21)]], float device* v_depth_1 [[buffer(23)]], int device* tile_offsets_1 [[buffer(15)]], float device* depth_params_1 [[buffer(18)]], float device* camera_1 [[buffer(17)]], float device* fwd_slope_1 [[buffer(22)]], int device* flatten_ids_1 [[buffer(14)]], float device* center_depths_1 [[buffer(10)]], float device* extents_1 [[buffer(9)]], float device* means2d_1 [[buffer(12)]], float device* conics_1 [[buffer(13)]], float device* frames_1 [[buffer(8)]], float device* opacities_1 [[buffer(11)]], float device* v_frames_1 [[buffer(24)]], float device* v_frame_opacities_1 [[buffer(25)]])
{
    bool scatter_0;
    bool share_0;
    float vo_0;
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
    int imageWidth_0 = dims_1[int(0)];
    int imageHeight_0 = dims_1[int(1)];
    int tileSize_0 = dims_1[int(2)];
    int numTilesX_0 = dims_1[int(3)];
    int pixel_x_0 = int(tid_0.x);
    int pixel_y_0 = int(tid_0.y);
    bool inside_0;
    if(pixel_x_0 < imageWidth_0)
    {
        inside_0 = pixel_y_0 < imageHeight_0;
    }
    else
    {
        inside_0 = false;
    }
    int pix_idx_0;
    if(inside_0)
    {
        pix_idx_0 = pixel_y_0 * imageWidth_0 + pixel_x_0;
    }
    else
    {
        pix_idx_0 = int(0);
    }
    float t_1;
    if(inside_0)
    {
        t_1 = (&kernelContext_0)->fwd_depth_0[pix_idx_0];
    }
    else
    {
        t_1 = 0.0;
    }
    float vt_1;
    if(inside_0)
    {
        vt_1 = (&kernelContext_0)->v_depth_0[pix_idx_0];
    }
    else
    {
        vt_1 = 0.0;
    }
    bool live_0;
    if(inside_0)
    {
        if(t_1 <= 0.0)
        {
            live_0 = true;
        }
        else
        {
            live_0 = vt_1 == 0.0;
        }
        live_0 = !live_0;
    }
    else
    {
        live_0 = false;
    }
    bool _S10 = simd_any(live_0);
    if(!_S10)
    {
        return;
    }
    int _S11 = min(pixel_y_0, imageHeight_0 - int(1)) / tileSize_0;
    int _S12 = _S11 * numTilesX_0;
    int _S13 = min(pixel_x_0, imageWidth_0 - int(1)) / tileSize_0;
    int tile_id_0 = _S12 + _S13;
    int isect_start_0 = (&kernelContext_0)->tile_offsets_0[tile_id_0];
    int _S14 = (&kernelContext_0)->tile_offsets_0[tile_id_0 + int(1)];
    float px_0 = float(pixel_x_0) + 0.5;
    float py_0 = float(pixel_y_0) + 0.5;
    float _S15 = (&kernelContext_0)->depth_params_0[int(0)];
    float _S16 = (&kernelContext_0)->depth_params_0[int(1)];
    int _S17 = int((&kernelContext_0)->depth_params_0[int(2)]);
    float xn_0 = (px_0 - (&kernelContext_0)->camera_0[int(18)]) / (&kernelContext_0)->camera_0[int(16)];
    float yn_0 = (py_0 - (&kernelContext_0)->camera_0[int(19)]) / (&kernelContext_0)->camera_0[int(17)];
    float _S18 = (&kernelContext_0)->camera_0[int(0)] * xn_0 + (&kernelContext_0)->camera_0[int(4)] * yn_0 + (&kernelContext_0)->camera_0[int(8)];
    float _S19 = (&kernelContext_0)->camera_0[int(1)] * xn_0 + (&kernelContext_0)->camera_0[int(5)] * yn_0 + (&kernelContext_0)->camera_0[int(9)];
    float _S20 = (&kernelContext_0)->camera_0[int(2)] * xn_0 + (&kernelContext_0)->camera_0[int(6)] * yn_0 + (&kernelContext_0)->camera_0[int(10)];
    float3 _S21 = float3(_S18, _S19, _S20);
    float slope_0;
    if(inside_0)
    {
        slope_0 = (&kernelContext_0)->fwd_slope_0[pix_idx_0];
    }
    else
    {
        slope_0 = 0.0;
    }
    if(live_0)
    {
        inside_0 = slope_0 == 0.0;
    }
    else
    {
        inside_0 = false;
    }
    bool walking_0 = inside_0;
    int k_1 = isect_start_0;
    for(;;)
    {
        if(k_1 < _S14)
        {
        }
        else
        {
            break;
        }
        int gi_0 = (&kernelContext_0)->flatten_ids_0[k_1];
        if(((&kernelContext_0)->center_depths_0[gi_0] - _S16) > t_1)
        {
            walking_0 = false;
        }
        bool _S22 = simd_any(walking_0);
        if(!_S22)
        {
            break;
        }
        if(walking_0)
        {
            inside_0 = !(((&kernelContext_0)->center_depths_0[gi_0] - (&kernelContext_0)->extents_0[gi_0]) > t_1);
        }
        else
        {
            inside_0 = false;
        }
        if(inside_0)
        {
            int _S23 = gi_0 * int(2);
            int _S24 = gi_0 * int(3);
            scatter_0 = !farFromFootprint_0(px_0 - (&kernelContext_0)->means2d_0[_S23], py_0 - (&kernelContext_0)->means2d_0[_S23 + int(1)], (&kernelContext_0)->conics_0[_S24], (&kernelContext_0)->conics_0[_S24 + int(1)], (&kernelContext_0)->conics_0[_S24 + int(2)]);
        }
        else
        {
            scatter_0 = false;
        }
        if(scatter_0)
        {
            int o_0 = gi_0 * int(12);
            RayGaussian_0 g_2 = rayGaussian_0(float3((&kernelContext_0)->frames_0[o_0], (&kernelContext_0)->frames_0[o_0 + int(1)], (&kernelContext_0)->frames_0[o_0 + int(2)]), float3((&kernelContext_0)->frames_0[o_0 + int(3)], (&kernelContext_0)->frames_0[o_0 + int(4)], (&kernelContext_0)->frames_0[o_0 + int(5)]), float3((&kernelContext_0)->frames_0[o_0 + int(6)], (&kernelContext_0)->frames_0[o_0 + int(7)], (&kernelContext_0)->frames_0[o_0 + int(8)]), float3((&kernelContext_0)->frames_0[o_0 + int(9)], (&kernelContext_0)->frames_0[o_0 + int(10)], (&kernelContext_0)->frames_0[o_0 + int(11)]), _S21);
            float _S25 = (&kernelContext_0)->opacities_0[gi_0];
            thread RayGaussian_0 _S26 = g_2;
            thread float tStar_2;
            float _S27 = peakAlpha_0(&_S26, _S25, _S15, &tStar_2);
            if(_S27 <= 0.0)
            {
                share_0 = true;
            }
            else
            {
                share_0 = negligibleAhead_0(_S27, g_2.A_0, t_1 - tStar_2);
            }
            if(!share_0)
            {
                vo_0 = slope_0 + logTransmittanceGrad_0(g_2.A_0, (&kernelContext_0)->opacities_0[gi_0], _S27, _S27 >= 0.99000000953674316, tStar_2, t_1, _S17).dt_0;
            }
            else
            {
                vo_0 = slope_0;
            }
            slope_0 = vo_0;
        }
        k_1 = k_1 + int(1);
    }
    if(live_0)
    {
        scatter_0 = !(slope_0 > -9.99999993922529029e-09);
    }
    else
    {
        scatter_0 = false;
    }
    if(scatter_0)
    {
        vt_1 = - vt_1 / slope_0;
    }
    else
    {
        vt_1 = 0.0;
    }
    walking_0 = scatter_0;
    k_1 = isect_start_0;
    for(;;)
    {
        if(k_1 < _S14)
        {
        }
        else
        {
            break;
        }
        int gi_1 = (&kernelContext_0)->flatten_ids_0[k_1];
        if(((&kernelContext_0)->center_depths_0[gi_1] - _S16) > t_1)
        {
            walking_0 = false;
        }
        bool _S28 = simd_any(walking_0);
        if(!_S28)
        {
            break;
        }
        int o_1 = gi_1 * int(12);
        float3 _S29 = float3(0.0, 0.0, 0.0);
        if(walking_0)
        {
            inside_0 = !(((&kernelContext_0)->center_depths_0[gi_1] - (&kernelContext_0)->extents_0[gi_1]) > t_1);
        }
        else
        {
            inside_0 = false;
        }
        if(inside_0)
        {
            int _S30 = gi_1 * int(2);
            int _S31 = gi_1 * int(3);
            live_0 = !farFromFootprint_0(px_0 - (&kernelContext_0)->means2d_0[_S30], py_0 - (&kernelContext_0)->means2d_0[_S30 + int(1)], (&kernelContext_0)->conics_0[_S31], (&kernelContext_0)->conics_0[_S31 + int(1)], (&kernelContext_0)->conics_0[_S31 + int(2)]);
        }
        else
        {
            live_0 = false;
        }
        float3 vog_0;
        float3 point_1;
        float3 w_0;
        if(live_0)
        {
            float3 m0_2 = float3((&kernelContext_0)->frames_0[o_1], (&kernelContext_0)->frames_0[o_1 + int(1)], (&kernelContext_0)->frames_0[o_1 + int(2)]);
            float3 m1_2 = float3((&kernelContext_0)->frames_0[o_1 + int(3)], (&kernelContext_0)->frames_0[o_1 + int(4)], (&kernelContext_0)->frames_0[o_1 + int(5)]);
            float3 m2_2 = float3((&kernelContext_0)->frames_0[o_1 + int(6)], (&kernelContext_0)->frames_0[o_1 + int(7)], (&kernelContext_0)->frames_0[o_1 + int(8)]);
            float3 og_3 = float3((&kernelContext_0)->frames_0[o_1 + int(9)], (&kernelContext_0)->frames_0[o_1 + int(10)], (&kernelContext_0)->frames_0[o_1 + int(11)]);
            RayGaussian_0 g_3 = rayGaussian_0(m0_2, m1_2, m2_2, og_3, _S21);
            float _S32 = (&kernelContext_0)->opacities_0[gi_1];
            thread RayGaussian_0 _S33 = g_3;
            thread float tStar_3;
            float _S34 = peakAlpha_0(&_S33, _S32, _S15, &tStar_3);
            if(_S34 <= 0.0)
            {
                scatter_0 = true;
            }
            else
            {
                scatter_0 = negligibleAhead_0(_S34, g_3.A_0, t_1 - tStar_3);
            }
            bool _S35 = !scatter_0;
            if(_S35)
            {
                LogTransmittanceGrad_0 gr_0 = logTransmittanceGrad_0(g_3.A_0, (&kernelContext_0)->opacities_0[gi_1], _S34, _S34 >= 0.99000000953674316, tStar_3, t_1, _S17);
                float3 dg_2 = float3(dot(m0_2, _S21), dot(m1_2, _S21), dot(m2_2, _S21));
                float _S36 = t_1 - tStar_3;
                thread LogTransmittanceGrad_0 _S37 = gr_0;
                FrameGrad_0 _S38 = frameGrad_0(&_S37, g_3.A_0, _S36, m0_2, m1_2, m2_2, og_3, dg_2);
                float3 _S39 = float3(vt_1)  * _S38.along_0;
                float _S40 = vt_1 * gr_0.dO_0;
                vog_0 = float3(vt_1)  * _S38.og_1;
                point_1 = _S38.point_0;
                w_0 = _S39;
                vo_0 = _S40;
            }
            else
            {
                vog_0 = _S29;
                point_1 = _S29;
                w_0 = _S29;
                vo_0 = 0.0;
            }
            share_0 = _S35;
        }
        else
        {
            share_0 = false;
            vog_0 = _S29;
            point_1 = _S29;
            w_0 = _S29;
            vo_0 = 0.0;
        }
        bool _S41 = simd_any(share_0);
        if(!_S41)
        {
            k_1 = k_1 + int(1);
            continue;
        }
        float _S42 = vog_0.x;
        float _S43 = point_1.x;
        float _S44 = w_0.x;
        float s0_0 = simd_sum(_S42 * _S43 + _S44 * _S18);
        float _S45 = point_1.y;
        float s1_0 = simd_sum(_S42 * _S45 + _S44 * _S19);
        float _S46 = point_1.z;
        float s2_0 = simd_sum(_S42 * _S46 + _S44 * _S20);
        float _S47 = vog_0.y;
        float _S48 = w_0.y;
        float s3_0 = simd_sum(_S47 * _S43 + _S48 * _S18);
        float s4_0 = simd_sum(_S47 * _S45 + _S48 * _S19);
        float s5_0 = simd_sum(_S47 * _S46 + _S48 * _S20);
        float _S49 = vog_0.z;
        float _S50 = w_0.z;
        float s6_0 = simd_sum(_S49 * _S43 + _S50 * _S18);
        float s7_0 = simd_sum(_S49 * _S45 + _S50 * _S19);
        float s8_0 = simd_sum(_S49 * _S46 + _S50 * _S20);
        float s9_0 = simd_sum(_S42);
        float s10_0 = simd_sum(_S47);
        float s11_0 = simd_sum(_S49);
        float s12_0 = simd_sum(vo_0);
        bool _S51 = simd_is_first();
        if(_S51)
        {
            float _S52 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+o_1)), s0_0, memory_order_relaxed);
            float _S53 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+(o_1 + int(1)))), s1_0, memory_order_relaxed);
            float _S54 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+(o_1 + int(2)))), s2_0, memory_order_relaxed);
            float _S55 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+(o_1 + int(3)))), s3_0, memory_order_relaxed);
            float _S56 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+(o_1 + int(4)))), s4_0, memory_order_relaxed);
            float _S57 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+(o_1 + int(5)))), s5_0, memory_order_relaxed);
            float _S58 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+(o_1 + int(6)))), s6_0, memory_order_relaxed);
            float _S59 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+(o_1 + int(7)))), s7_0, memory_order_relaxed);
            float _S60 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+(o_1 + int(8)))), s8_0, memory_order_relaxed);
            float _S61 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+(o_1 + int(9)))), s9_0, memory_order_relaxed);
            float _S62 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+(o_1 + int(10)))), s10_0, memory_order_relaxed);
            float _S63 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frames_0+(o_1 + int(11)))), s11_0, memory_order_relaxed);
            float _S64 = atomic_fetch_add_explicit(((atomic_float device*)((&kernelContext_0)->v_frame_opacities_0+gi_1)), s12_0, memory_order_relaxed);
        }
        k_1 = k_1 + int(1);
    }
    return;
}

