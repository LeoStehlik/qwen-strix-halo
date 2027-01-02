#include "strata/kernels/iq_kernels.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"
#include "strata/kernels/q8_1_finite.hpp"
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
__device__ __forceinline__ float warp_max(float v) {
#if STRATA_IQ_W32_DPP
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false)));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}
__device__ __forceinline__ void k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = (const uint16_t*) scales8;
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
}
#include "gate.inc"
}
void extra_gate(int m,const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_tok,const void* x, int cap_groups,
                           int cap_entries, void* scratch, float* out, void* stream){
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    auto s=static_cast<cudaStream_t>(stream);
    if(L.gu_type!=12||L.n_ff!=640||L.n_embd!=2560)std::abort();
    switch(m) {
case 0:flash_gate<256,2,4,1,0,1><<<dim3(20,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 1:flash_gate<512,2,4,1,0,1><<<dim3(20,cap_groups),512,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 2:flash_gate<256,2,4,1,0,5><<<dim3(20,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 3:flash_gate<512,2,4,1,0,5><<<dim3(20,cap_groups),512,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 4:flash_gate<256,2,2,1,0,1><<<dim3(20,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 5:flash_gate<512,2,2,1,0,1><<<dim3(20,cap_groups),512,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 6:flash_gate<256,2,2,1,0,5><<<dim3(20,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 7:flash_gate<512,2,2,1,0,5><<<dim3(20,cap_groups),512,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 8:flash_gate<256,2,2,0,0,5><<<dim3(20,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 9:flash_gate<512,2,2,0,0,5><<<dim3(20,cap_groups),512,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 10:flash_gate<256,2,2,0,1,5><<<dim3(20,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 11:flash_gate<512,2,2,0,1,5><<<dim3(20,cap_groups),512,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 12:flash_gate<256,1,2,0,0,5><<<dim3(20,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 13:flash_gate<512,1,2,0,0,5><<<dim3(20,cap_groups),512,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 14:flash_gate<128,2,2,0,1,5><<<dim3(20,cap_groups),128,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 15:flash_gate<256,2,1,0,1,5><<<dim3(20,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 16:flash_gate<256,2,4,0,1,1><<<dim3(20,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 17:flash_gate<512,2,4,0,1,1><<<dim3(20,cap_groups),512,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 18:flash_gate<256,2,4,0,1,5><<<dim3(20,cap_groups),256,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
case 19:flash_gate<512,2,4,0,1,5><<<dim3(20,cap_groups),512,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,static_cast<const block_q8_1*>(x),hq,L.up_off);break;
default:std::abort();
}
}
}
