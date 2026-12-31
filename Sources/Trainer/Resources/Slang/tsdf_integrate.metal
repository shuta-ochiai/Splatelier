#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
struct KernelContext_0
{
    int device* params_i_0;
    float device* params_f_0;
    int device* block_coords_0;
    float device* viewmats_0;
    float device* intrinsics_buf_0;
    int device* frame_meta_0;
    float device* depth_0;
    uint device* rgb_packed_0;
    float device* tsdf_out_0;
    float device* weight_out_0;
    uint device* color_out_0;
};

[[kernel]] void tsdf_integrate(uint3 tid_0 [[thread_position_in_grid]], int device* params_i_1 [[buffer(7)]], float device* params_f_1 [[buffer(6)]], int device* block_coords_1 [[buffer(0)]], float device* viewmats_1 [[buffer(3)]], float device* intrinsics_buf_1 [[buffer(4)]], int device* frame_meta_1 [[buffer(5)]], float device* depth_1 [[buffer(1)]], uint device* rgb_packed_1 [[buffer(2)]], float device* tsdf_out_1 [[buffer(8)]], float device* weight_out_1 [[buffer(9)]], uint device* color_out_1 [[buffer(10)]])
{
    thread KernelContext_0 kernelContext_0;
    (&kernelContext_0)->params_i_0 = params_i_1;
    (&kernelContext_0)->params_f_0 = params_f_1;
    (&kernelContext_0)->block_coords_0 = block_coords_1;
    (&kernelContext_0)->viewmats_0 = viewmats_1;
    (&kernelContext_0)->intrinsics_buf_0 = intrinsics_buf_1;
    (&kernelContext_0)->frame_meta_0 = frame_meta_1;
    (&kernelContext_0)->depth_0 = depth_1;
    (&kernelContext_0)->rgb_packed_0 = rgb_packed_1;
    (&kernelContext_0)->tsdf_out_0 = tsdf_out_1;
    (&kernelContext_0)->weight_out_0 = weight_out_1;
    (&kernelContext_0)->color_out_0 = color_out_1;
    int local_0 = int(tid_0.x);
    if(local_0 >= params_i_1[int(1)])
    {
        return;
    }
    int g_0 = (&kernelContext_0)->params_i_0[int(0)] + local_0;
    int l_0 = g_0 & int(511);
    float voxelSize_0 = (&kernelContext_0)->params_f_0[int(0)];
    float _S1 = (&kernelContext_0)->params_f_0[int(1)];
    int _S2 = (g_0 >> 9U) * int(3);
    float _S3 = (&kernelContext_0)->params_f_0[int(2)] + (float((&kernelContext_0)->block_coords_0[_S2] * int(8) + (l_0 & int(7))) + 0.5) * voxelSize_0;
    float _S4 = (&kernelContext_0)->params_f_0[int(3)] + (float((&kernelContext_0)->block_coords_0[_S2 + int(1)] * int(8) + ((l_0 >> 3U) & int(7))) + 0.5) * voxelSize_0;
    float _S5 = (&kernelContext_0)->params_f_0[int(4)] + (float((&kernelContext_0)->block_coords_0[_S2 + int(2)] * int(8) + (l_0 >> 6U)) + 0.5) * voxelSize_0;
    int flags_0 = (&kernelContext_0)->params_i_0[int(3)];
    bool _S6 = (flags_0 & int(1)) != int(0);
    bool _S7 = (flags_0 & int(2)) != int(0);
    bool _S8 = (flags_0 & int(4)) != int(0);
    float _S9 = (&kernelContext_0)->params_f_0[int(5)];
    float _S10 = (&kernelContext_0)->params_f_0[int(6)];
    float _S11 = (&kernelContext_0)->params_f_0[int(7)];
    int _S12 = (&kernelContext_0)->params_i_0[int(2)];
    int f_0 = int(0);
    float sdfSum_0 = 0.0;
    float wSum_0 = 0.0;
    float count_0 = 0.0;
    float cr_0 = 0.0;
    float cg_0 = 0.0;
    float cb_0 = 0.0;
    float cw_0 = 0.0;
    for(;;)
    {
        if(f_0 < _S12)
        {
        }
        else
        {
            break;
        }
        int vo_0 = f_0 * int(16);
        float z_0 = (&kernelContext_0)->viewmats_0[vo_0 + int(8)] * _S3 + (&kernelContext_0)->viewmats_0[vo_0 + int(9)] * _S4 + (&kernelContext_0)->viewmats_0[vo_0 + int(10)] * _S5 + (&kernelContext_0)->viewmats_0[vo_0 + int(11)];
        if(z_0 <= 0.00009999999747379)
        {
            f_0 = f_0 + int(1);
            continue;
        }
        int _S13 = f_0 * int(4);
        float fx_0 = (&kernelContext_0)->intrinsics_buf_0[_S13];
        float fy_0 = (&kernelContext_0)->intrinsics_buf_0[_S13 + int(1)];
        float cx_0 = (&kernelContext_0)->intrinsics_buf_0[_S13 + int(2)];
        float cy_0 = (&kernelContext_0)->intrinsics_buf_0[_S13 + int(3)];
        float u_0 = fx_0 * ((&kernelContext_0)->viewmats_0[vo_0] * _S3 + (&kernelContext_0)->viewmats_0[vo_0 + int(1)] * _S4 + (&kernelContext_0)->viewmats_0[vo_0 + int(2)] * _S5 + (&kernelContext_0)->viewmats_0[vo_0 + int(3)]) / z_0 + cx_0;
        float v_0 = fy_0 * ((&kernelContext_0)->viewmats_0[vo_0 + int(4)] * _S3 + (&kernelContext_0)->viewmats_0[vo_0 + int(5)] * _S4 + (&kernelContext_0)->viewmats_0[vo_0 + int(6)] * _S5 + (&kernelContext_0)->viewmats_0[vo_0 + int(7)]) / z_0 + cy_0;
        bool _S14;
        if(u_0 < 0.0)
        {
            _S14 = true;
        }
        else
        {
            _S14 = v_0 < 0.0;
        }
        if(_S14)
        {
            f_0 = f_0 + int(1);
            continue;
        }
        int _S15 = f_0 * int(3);
        int W_0 = (&kernelContext_0)->frame_meta_0[_S15];
        int H_0 = (&kernelContext_0)->frame_meta_0[_S15 + int(1)];
        int ix_0 = int(u_0);
        int iy_0 = int(v_0);
        bool _S16;
        if(ix_0 >= W_0)
        {
            _S16 = true;
        }
        else
        {
            _S16 = iy_0 >= H_0;
        }
        if(_S16)
        {
            f_0 = f_0 + int(1);
            continue;
        }
        int base_0 = (&kernelContext_0)->frame_meta_0[_S15 + int(2)];
        int pix_0 = base_0 + iy_0 * W_0 + ix_0;
        float d_0 = (&kernelContext_0)->depth_0[pix_0];
        if(d_0 <= 0.0)
        {
            f_0 = f_0 + int(1);
            continue;
        }
        float d_1;
        bool okl_0;
        bool okr_0;
        bool oku_0;
        bool okd_0;
        if(_S8)
        {
            float su_0 = u_0 - 0.5;
            float sv_0 = v_0 - 0.5;
            int x0_0 = int(floor(su_0));
            int y0_0 = int(floor(sv_0));
            if(x0_0 >= int(0))
            {
                okl_0 = y0_0 >= int(0);
            }
            else
            {
                okl_0 = false;
            }
            if(okl_0)
            {
                okr_0 = (x0_0 + int(1)) < W_0;
            }
            else
            {
                okr_0 = false;
            }
            if(okr_0)
            {
                oku_0 = (y0_0 + int(1)) < H_0;
            }
            else
            {
                oku_0 = false;
            }
            if(oku_0)
            {
                int p00_0 = base_0 + y0_0 * W_0 + x0_0;
                float d00_0 = (&kernelContext_0)->depth_0[p00_0];
                float d10_0 = (&kernelContext_0)->depth_0[p00_0 + int(1)];
                int _S17 = p00_0 + W_0;
                float d01_0 = (&kernelContext_0)->depth_0[_S17];
                float d11_0 = (&kernelContext_0)->depth_0[_S17 + int(1)];
                float _S18 = min(min(d00_0, d10_0), min(d01_0, d11_0));
                float _S19 = max(max(d00_0, d10_0), max(d01_0, d11_0));
                if(_S18 > 0.0)
                {
                    okd_0 = (_S19 - _S18) <= (_S10 + _S11 * d_0);
                }
                else
                {
                    okd_0 = false;
                }
                if(okd_0)
                {
                    float tx_0 = su_0 - float(x0_0);
                    float ty_0 = sv_0 - float(y0_0);
                    float _S20 = 1.0 - tx_0;
                    d_1 = (d00_0 * _S20 + d10_0 * tx_0) * (1.0 - ty_0) + (d01_0 * _S20 + d11_0 * tx_0) * ty_0;
                }
                else
                {
                    d_1 = d_0;
                }
            }
            else
            {
                d_1 = d_0;
            }
        }
        else
        {
            d_1 = d_0;
        }
        float sdf_0 = d_1 - z_0;
        if(sdf_0 < (- _S1))
        {
            f_0 = f_0 + int(1);
            continue;
        }
        float w_0;
        float w_1;
        float cr_1;
        float cg_1;
        float cb_1;
        if(_S7)
        {
            if(ix_0 > int(0))
            {
                w_0 = (&kernelContext_0)->depth_0[pix_0 - int(1)];
            }
            else
            {
                w_0 = 0.0;
            }
            if((ix_0 + int(1)) < W_0)
            {
                w_1 = (&kernelContext_0)->depth_0[pix_0 + int(1)];
            }
            else
            {
                w_1 = 0.0;
            }
            if(iy_0 > int(0))
            {
                cr_1 = (&kernelContext_0)->depth_0[pix_0 - W_0];
            }
            else
            {
                cr_1 = 0.0;
            }
            if((iy_0 + int(1)) < H_0)
            {
                cg_1 = (&kernelContext_0)->depth_0[pix_0 + W_0];
            }
            else
            {
                cg_1 = 0.0;
            }
            float d0_0 = (&kernelContext_0)->depth_0[pix_0];
            float lim_0 = _S10 + _S11 * d0_0;
            if(w_0 > 0.0)
            {
                okl_0 = (abs(w_0 - d0_0)) <= lim_0;
            }
            else
            {
                okl_0 = false;
            }
            if(w_1 > 0.0)
            {
                okr_0 = (abs(w_1 - d0_0)) <= lim_0;
            }
            else
            {
                okr_0 = false;
            }
            if(cr_1 > 0.0)
            {
                oku_0 = (abs(cr_1 - d0_0)) <= lim_0;
            }
            else
            {
                oku_0 = false;
            }
            if(cg_1 > 0.0)
            {
                okd_0 = (abs(cg_1 - d0_0)) <= lim_0;
            }
            else
            {
                okd_0 = false;
            }
            bool _S21;
            if(okl_0)
            {
                _S21 = true;
            }
            else
            {
                _S21 = okr_0;
            }
            bool _S22;
            if(_S21)
            {
                if(oku_0)
                {
                    _S22 = true;
                }
                else
                {
                    _S22 = okd_0;
                }
            }
            else
            {
                _S22 = false;
            }
            if(_S22)
            {
                float px_0 = (float(ix_0) + 0.5 - cx_0) / fx_0;
                float py_0 = (float(iy_0) + 0.5 - cy_0) / fy_0;
                float3 p0_0 = float3(px_0 * d0_0, py_0 * d0_0, d0_0);
                bool _S23;
                if(okl_0)
                {
                    _S23 = okr_0;
                }
                else
                {
                    _S23 = false;
                }
                float3 ex_0;
                if(_S23)
                {
                    ex_0 = float3((px_0 + 1.0 / fx_0) * w_1, py_0 * w_1, w_1) - float3((px_0 - 1.0 / fx_0) * w_0, py_0 * w_0, w_0);
                }
                else
                {
                    if(okr_0)
                    {
                        ex_0 = float3((px_0 + 1.0 / fx_0) * w_1, py_0 * w_1, w_1) - p0_0;
                    }
                    else
                    {
                        ex_0 = p0_0 - float3((px_0 - 1.0 / fx_0) * w_0, py_0 * w_0, w_0);
                    }
                }
                bool _S24;
                if(oku_0)
                {
                    _S24 = okd_0;
                }
                else
                {
                    _S24 = false;
                }
                float3 ey_0;
                if(_S24)
                {
                    ey_0 = float3(px_0 * cg_1, (py_0 + 1.0 / fy_0) * cg_1, cg_1) - float3(px_0 * cr_1, (py_0 - 1.0 / fy_0) * cr_1, cr_1);
                }
                else
                {
                    if(okd_0)
                    {
                        ey_0 = float3(px_0 * cg_1, (py_0 + 1.0 / fy_0) * cg_1, cg_1) - p0_0;
                    }
                    else
                    {
                        ey_0 = p0_0 - float3(px_0 * cr_1, (py_0 - 1.0 / fy_0) * cr_1, cr_1);
                    }
                }
                float3 n_0 = cross(ex_0, ey_0);
                float nl_0 = length(n_0);
                if(nl_0 > 0.0)
                {
                    cb_1 = max(_S9, abs(dot(n_0, p0_0)) / (nl_0 * length(p0_0)));
                }
                else
                {
                    cb_1 = _S9;
                }
            }
            else
            {
                cb_1 = _S9;
            }
            w_0 = cb_1;
        }
        else
        {
            w_0 = 1.0;
        }
        if(_S6)
        {
            okl_0 = sdf_0 < 0.0;
        }
        else
        {
            okl_0 = false;
        }
        if(okl_0)
        {
            w_1 = w_0 * max(0.01999999955296516, 1.0 + sdf_0 / _S1);
        }
        else
        {
            w_1 = w_0;
        }
        float sdfSum_1 = sdfSum_0 + w_1 * min(1.0, sdf_0 / _S1);
        float wSum_1 = wSum_0 + w_1;
        float count_1 = count_0 + 1.0;
        float _S25 = abs(sdf_0);
        float cw_1;
        if(_S25 < _S1)
        {
            float wc_0 = w_1 * (1.0 - _S25 / _S1);
            uint p_0 = (&kernelContext_0)->rgb_packed_0[pix_0];
            float cg_2 = cg_0 + wc_0 * float((p_0 >> 8U) & 255U);
            float cb_2 = cb_0 + wc_0 * float((p_0 >> 16U) & 255U);
            float cw_2 = cw_0 + wc_0;
            cr_1 = cr_0 + wc_0 * float(p_0 & 255U);
            cg_1 = cg_2;
            cb_1 = cb_2;
            cw_1 = cw_2;
        }
        else
        {
            cr_1 = cr_0;
            cg_1 = cg_0;
            cb_1 = cb_0;
            cw_1 = cw_0;
        }
        sdfSum_0 = sdfSum_1;
        wSum_0 = wSum_1;
        count_0 = count_1;
        cr_0 = cr_1;
        cg_0 = cg_1;
        cb_0 = cb_1;
        cw_0 = cw_1;
        f_0 = f_0 + int(1);
    }
    float device* _S26 = (&kernelContext_0)->tsdf_out_0+local_0;
    if(wSum_0 > 0.0)
    {
        sdfSum_0 = sdfSum_0 / wSum_0;
    }
    else
    {
        sdfSum_0 = 1.0;
    }
    *_S26 = sdfSum_0;
    *((&kernelContext_0)->weight_out_0+local_0) = count_0;
    uint packed_0;
    if(cw_0 > 0.0)
    {
        packed_0 = (uint(min(255.0, cr_0 / cw_0 + 0.5)) | (uint(min(255.0, cg_0 / cw_0 + 0.5)) << 8U)) | (uint(min(255.0, cb_0 / cw_0 + 0.5)) << 16U);
    }
    else
    {
        packed_0 = 0U;
    }
    *((&kernelContext_0)->color_out_0+local_0) = packed_0;
    return;
}

