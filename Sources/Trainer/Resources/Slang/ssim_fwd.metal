#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
float ssim_pixel_0(float mu1_0, float m1x2_0, float m1xy_0, float mu2_0, float m2x2_0)
{
    float mu1sq_0 = mu1_0 * mu1_0;
    float mu2sq_0 = mu2_0 * mu2_0;
    return (2.0 * mu1_0 * mu2_0 + 0.00009999999747379) * (2.0 * (m1xy_0 - mu1_0 * mu2_0) + 0.00089999998454005) / ((mu1sq_0 + mu2sq_0 + 0.00009999999747379) * (m1x2_0 - mu1sq_0 + (m2x2_0 - mu2sq_0) + 0.00089999998454005));
}

struct KernelContext_0
{
    int device* dims_0;
    float device* img1_0;
    float device* img2_0;
    float device* gauss_0;
    half device* ssim_map_0;
    array<float, int(676)> threadgroup* s_img1_0;
    array<float, int(676)> threadgroup* s_img2_0;
    array<float, int(416)> threadgroup* s_hX_0;
    array<float, int(416)> threadgroup* s_hX2_0;
    array<float, int(416)> threadgroup* s_hY_0;
    array<float, int(416)> threadgroup* s_hY2_0;
    array<float, int(416)> threadgroup* s_hXY_0;
};

[[kernel]] void ssim_fwd(uint3 gid_0 [[thread_position_in_grid]], uint3 ltid_0 [[thread_position_in_threadgroup]], uint3 grp_0 [[threadgroup_position_in_grid]], int device* dims_1 [[buffer(3)]], float device* img1_1 [[buffer(0)]], float device* img2_1 [[buffer(1)]], float device* gauss_1 [[buffer(2)]], half device* ssim_map_1 [[buffer(4)]])
{
    bool _S1;
    float aX_0;
    float aX2_0;
    int k_0;
    float aY_0;
    float aY2_0;
    float aXY_0;
    thread KernelContext_0 kernelContext_0;
    (&kernelContext_0)->dims_0 = dims_1;
    (&kernelContext_0)->img1_0 = img1_1;
    (&kernelContext_0)->img2_0 = img2_1;
    (&kernelContext_0)->gauss_0 = gauss_1;
    (&kernelContext_0)->ssim_map_0 = ssim_map_1;
    threadgroup array<float, int(676)> s_img1_1;
    (&kernelContext_0)->s_img1_0 = &s_img1_1;
    threadgroup array<float, int(676)> s_img2_1;
    (&kernelContext_0)->s_img2_0 = &s_img2_1;
    threadgroup array<float, int(416)> s_hX_1;
    (&kernelContext_0)->s_hX_0 = &s_hX_1;
    threadgroup array<float, int(416)> s_hX2_1;
    (&kernelContext_0)->s_hX2_0 = &s_hX2_1;
    threadgroup array<float, int(416)> s_hY_1;
    (&kernelContext_0)->s_hY_0 = &s_hY_1;
    threadgroup array<float, int(416)> s_hY2_1;
    (&kernelContext_0)->s_hY2_0 = &s_hY2_1;
    threadgroup array<float, int(416)> s_hXY_1;
    (&kernelContext_0)->s_hXY_0 = &s_hXY_1;
    int _S2 = dims_1[int(0)];
    int _S3 = dims_1[int(1)];
    int _S4 = dims_1[int(2)];
    int rad_0 = dims_1[int(3)];
    int lx_0 = int(ltid_0.x);
    int ly_0 = int(ltid_0.y);
    int _S5 = ly_0 * int(16) + lx_0;
    int _S6 = int(grp_0.x) * int(16);
    int _S7 = int(grp_0.y) * int(16);
    int _S8 = int(gid_0.x);
    int _S9 = int(gid_0.y);
    int _S10 = int(2) * rad_0 + int(1);
    int c_0 = int(0);
    for(;;)
    {
        if(c_0 < _S4)
        {
        }
        else
        {
            break;
        }
        int i_0 = _S5;
        for(;;)
        {
            if(i_0 < int(676))
            {
            }
            else
            {
                break;
            }
            int hx_0 = _S6 - rad_0 + i_0 % int(26);
            int hy_0 = _S7 - rad_0 + i_0 / int(26);
            if(hx_0 >= int(0))
            {
                _S1 = hx_0 < _S3;
            }
            else
            {
                _S1 = false;
            }
            bool _S11;
            if(_S1)
            {
                _S11 = hy_0 >= int(0);
            }
            else
            {
                _S11 = false;
            }
            bool inb_0;
            if(_S11)
            {
                inb_0 = hy_0 < _S2;
            }
            else
            {
                inb_0 = false;
            }
            int gidx_0 = (hy_0 * _S3 + hx_0) * _S4 + c_0;
            if(inb_0)
            {
                aX_0 = (&kernelContext_0)->img1_0[gidx_0];
            }
            else
            {
                aX_0 = 0.0;
            }
            (*(&kernelContext_0)->s_img1_0)[i_0] = aX_0;
            if(inb_0)
            {
                aX2_0 = (&kernelContext_0)->img2_0[gidx_0];
            }
            else
            {
                aX2_0 = 0.0;
            }
            (*(&kernelContext_0)->s_img2_0)[i_0] = aX2_0;
            i_0 = i_0 + int(256);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int j_0 = _S5;
        for(;;)
        {
            if(j_0 < int(416))
            {
            }
            else
            {
                break;
            }
            int _S12 = j_0 / int(16) * int(26) + j_0 % int(16);
            k_0 = int(0);
            aX_0 = 0.0;
            aX2_0 = 0.0;
            aY_0 = 0.0;
            aY2_0 = 0.0;
            aXY_0 = 0.0;
            for(;;)
            {
                if(k_0 < _S10)
                {
                }
                else
                {
                    break;
                }
                float w_0 = (&kernelContext_0)->gauss_0[k_0];
                int _S13 = _S12 + k_0;
                float _S14 = w_0 * (*(&kernelContext_0)->s_img1_0)[_S13];
                float aX_1 = aX_0 + _S14;
                float aX2_1 = aX2_0 + _S14 * (*(&kernelContext_0)->s_img1_0)[_S13];
                float _S15 = w_0 * (*(&kernelContext_0)->s_img2_0)[_S13];
                float aY_1 = aY_0 + _S15;
                float aY2_1 = aY2_0 + _S15 * (*(&kernelContext_0)->s_img2_0)[_S13];
                float aXY_1 = aXY_0 + _S14 * (*(&kernelContext_0)->s_img2_0)[_S13];
                k_0 = k_0 + int(1);
                aX_0 = aX_1;
                aX2_0 = aX2_1;
                aY_0 = aY_1;
                aY2_0 = aY2_1;
                aXY_0 = aXY_1;
            }
            (*(&kernelContext_0)->s_hX_0)[j_0] = aX_0;
            (*(&kernelContext_0)->s_hX2_0)[j_0] = aX2_0;
            (*(&kernelContext_0)->s_hY_0)[j_0] = aY_0;
            (*(&kernelContext_0)->s_hY2_0)[j_0] = aY2_0;
            (*(&kernelContext_0)->s_hXY_0)[j_0] = aXY_0;
            j_0 = j_0 + int(256);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(_S8 < _S3)
        {
            _S1 = _S9 < _S2;
        }
        else
        {
            _S1 = false;
        }
        if(_S1)
        {
            k_0 = int(0);
            aX_0 = 0.0;
            aX2_0 = 0.0;
            aY_0 = 0.0;
            aY2_0 = 0.0;
            aXY_0 = 0.0;
            for(;;)
            {
                if(k_0 < _S10)
                {
                }
                else
                {
                    break;
                }
                float w_1 = (&kernelContext_0)->gauss_0[k_0];
                int pidx_0 = (ly_0 + k_0) * int(16) + lx_0;
                float sX_0 = aX_0 + w_1 * (*(&kernelContext_0)->s_hX_0)[pidx_0];
                float sX2_0 = aX2_0 + w_1 * (*(&kernelContext_0)->s_hX2_0)[pidx_0];
                float sY_0 = aY_0 + w_1 * (*(&kernelContext_0)->s_hY_0)[pidx_0];
                float sY2_0 = aY2_0 + w_1 * (*(&kernelContext_0)->s_hY2_0)[pidx_0];
                float sXY_0 = aXY_0 + w_1 * (*(&kernelContext_0)->s_hXY_0)[pidx_0];
                k_0 = k_0 + int(1);
                aX_0 = sX_0;
                aX2_0 = sX2_0;
                aY_0 = sY_0;
                aY2_0 = sY2_0;
                aXY_0 = sXY_0;
            }
            *((&kernelContext_0)->ssim_map_0+((_S9 * _S3 + _S8) * _S4 + c_0)) = half(ssim_pixel_0(aX_0, aX2_0, aXY_0, aY_0, aY2_0));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c_0 = c_0 + int(1);
    }
    return;
}

