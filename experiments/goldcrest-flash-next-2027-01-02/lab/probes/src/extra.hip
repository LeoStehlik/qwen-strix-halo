#include "strata/kernels/iq_kernels.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"
namespace strata::kernels {
namespace {
#define ggml_cuda_dp4a(a,b,c) __dp4a((a),(b),(c))
#define STRATA_IQ_W32_DPP 1
template <class T> __device__ __forceinline__ int get_int_b4(const T* a,int i) {return reinterpret_cast<const int*>(a)[i];}
__device__ __forceinline__ float warp_sum(float v) {
#if STRATA_IQ_W32_DPP
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}
template<int W>
__device__ __forceinline__ float subwarp_sum(float v) {
#if STRATA_IQ_W32_DPP
    if constexpr (W >= 16) v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    if constexpr (W >= 8)  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    if constexpr (W >= 4)  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    if constexpr (W >= 2)  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    return v;
#else
#pragma unroll
    for (int o = W / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}
#include "down.inc"
}
void extra_down(int m,const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, int cap_groups,
                           int cap_entries, void* scratch, float* out, void* stream){
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    auto s=static_cast<cudaStream_t>(stream);
    if(L.d_type!=7||L.n_ff!=640||L.n_embd!=2560)std::abort();
    switch(m) {
case 0:flash_down<8,128,1,1><<<dim3(160,cap_groups),128,0,s>>>(grp_ptr,grp_start,n_groups,ent_dst,hq,L.down_off,out);break;
case 1:flash_down<8,256,1,1><<<dim3(80,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_dst,hq,L.down_off,out);break;
case 2:flash_down<16,128,1,1><<<dim3(320,cap_groups),128,0,s>>>(grp_ptr,grp_start,n_groups,ent_dst,hq,L.down_off,out);break;
case 3:flash_down<16,256,1,1><<<dim3(160,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_dst,hq,L.down_off,out);break;
case 4:flash_down<32,256,1,1><<<dim3(320,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_dst,hq,L.down_off,out);break;
case 5:flash_down<8,256,1,0><<<dim3(80,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_dst,hq,L.down_off,out);break;
case 6:flash_down<16,256,1,0><<<dim3(160,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_dst,hq,L.down_off,out);break;
case 7:flash_down<32,256,1,0><<<dim3(320,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_dst,hq,L.down_off,out);break;
case 8:flash_down<8,256,2,1><<<dim3(40,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_dst,hq,L.down_off,out);break;
case 9:flash_down<16,256,2,1><<<dim3(80,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_dst,hq,L.down_off,out);break;
case 10:flash_down<32,256,2,1><<<dim3(160,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_dst,hq,L.down_off,out);break;
case 11:flash_down<16,512,1,1><<<dim3(80,cap_groups),512,0,s>>>(grp_ptr,grp_start,n_groups,ent_dst,hq,L.down_off,out);break;
case 12:flash_down<8,512,1,1><<<dim3(40,cap_groups),512,0,s>>>(grp_ptr,grp_start,n_groups,ent_dst,hq,L.down_off,out);break;
default:std::abort();
}
}
}
