#include "s26_tsum.cuh"
#include "build/tree/engine/src/backends/cuda/native_bf16.cuh"
#include "strata/core/dispatch_stats.hpp"
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && defined(STRATA_HALO_Q4_BUILD)
#include "s26_tsum.cuh"
#include "strata/core/halo_q4.hpp"
#endif
// src/kernels/cuda/qsa_decode_attn.cu - see include/strata/kernels/qsa_decode_attn.hpp.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/attn_pre75_pipe.hpp"

#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900))
#define STRATA_PDL_RESTRICT_SM90 __restrict__
#else
#define STRATA_PDL_RESTRICT_SM90
#endif
#if defined(STRATA_HIP_GFX906)
#include "strata/kernels/gfx_arch.hpp"
#endif
#include "strata/program/batch_window_planner.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int HD = 256;          // head_dim
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;   // query heads per KV head (12 for Flash-Next; 1..16, a multiple of 4)
static_assert(G % 4 == 0 && G <= 16, "qsa_decode_attn: query heads per KV head must be 4, 8, 12 or 16 (float4 probability rows, the 16-lane score reduce)");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv, "qsa_decode_attn is compiled for core/geometry.hpp");
constexpr int CHUNK = 64;        // cells per block
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// KV_MODE of the chunk kernels: 0 fp16, 1 int8, 2 q4_0, 3 int8 K with q4_0 V, and (builds with STRATA_KV_FP8 only)
// kKvModeFp8: mode 1's layout holding E4M3 bytes (--kv fp8, kv_fp8.hpp).  The format is a template argument, not a
// branch on QsaAttnPools::fp8 inside the kernel (#8089): with the branch compiled into the int8 kernels, the lane-cell
// one (attn_chunk_kernel<1, true>, and <3, true>) carried an E4M3 decode beside every key and spilled on gfx1100
// (256 VGPRs, 571 spilled, 2,044 B of scratch per lane; without the branch 107 VGPRs, no scratch).  The int8 kernels now carry no FP8 code - the int8
// arithmetic is the same expressions in the same order - and the host launches mode kKvModeFp8 for fp8 pools (with warp
// scoring: the lane-cell form of mode kKvModeFp8 spills by itself).
constexpr int kKvModeFp8 = 5;

// 8 consecutive values of one cell's key or value row for KV head `kvh`, dimensions [d0, d0+8).
// Per-format bodies; `load8` below is the KV_MODE dispatcher. value=false is the K side, true the V side.
__device__ __forceinline__ void load8_f16(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * HD + d0;
    const uint4 raw = *reinterpret_cast<const uint4*>(base);
    if(p.storage==memory::KvFormat::Bf16){
        const uint32_t words[4]={raw.x,raw.y,raw.z,raw.w};
#pragma unroll
        for(int j=0;j<4;++j){
            out[2*j]=kv16::read_bf16(uint16_t(words[j]));
            out[2*j+1]=kv16::read_bf16(uint16_t(words[j]>>16));
        }
        return;
    }
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}
// FP8: the bytes are E4M3 (KV_MODE kKvModeFp8), else INT8 codes
template <bool FP8>
__device__ __forceinline__ void load8_q8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const int8_t* codes = (value ? p.v_q : p.k_q) + row * HD + d0;
    const uint16_t sbits = (value ? p.v_scale : p.k_scale)[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint2 raw = *reinterpret_cast<const uint2*>(codes);
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
    if constexpr (FP8) {   // --kv fp8: E4M3 bytes in the int8 layout (kv_fp8.hpp)
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = kv_fp8_to_f32((uint8_t) c[j]) * sc;
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
    }
}
// One int8-layout code as a float (before the scale): an E4M3 byte under --kv fp8 (FP8), else an INT8 code
template <bool FP8> __device__ __forceinline__ float q8_code(int8_t c) {
    if constexpr (FP8) return kv_fp8_to_f32((uint8_t) c);
    else return (float) c;
}
__device__ __forceinline__ void load8_q4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((value ? p.v_q4 : p.k_q4) + row * bytes_per_head) + b;
    const float d = __half2float(__ushort_as_half(blk->d));
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    const uint8_t* bytes = blk->qs + j;
    if (rem < 16) {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] & 0x0F) - 8) * d;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] >> 4) - 8) * d;
    }
}
template <int KV_MODE>
__device__ __forceinline__ void load8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    if constexpr (KV_MODE == 0) load8_f16(p, value, row, d0, out);
    else if constexpr (KV_MODE == 1) load8_q8<false>(p, value, row, d0, out);
    else if constexpr (KV_MODE == kKvModeFp8) load8_q8<true>(p, value, row, d0, out);
    else if constexpr (KV_MODE == 3) {
        // hybrid K8V4: both sides are defined - K unrotated INT8, V rotated Q4_0 - so a value=true call
        // reads the Q4_0 pool instead of dereferencing the null v_q (no call site does today; PR review)
        if (value) load8_q4(p, value, row, d0, out);
        else load8_q8<false>(p, value, row, d0, out);
    } else load8_q4(p, value, row, d0, out);
}

// One cell's G probabilities (G/4 broadcast float4 loads) into the G accumulators: every accumulator takes one fmaf,
// so the sums are the per-head loop's, bit for bit, for any G.
template <int GG> __device__ __forceinline__ void fold_cell(float (&acc)[GG], const float* w, float v) {
    const float4* w4 = reinterpret_cast<const float4*>(w);
    if constexpr (GG == 12) {   // Flash-Next: the expressions this replaced, so its device code is unchanged
        const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2];
        acc[0] = fmaf(w0.x, v, acc[0]);  acc[1] = fmaf(w0.y, v, acc[1]);
        acc[2] = fmaf(w0.z, v, acc[2]);  acc[3] = fmaf(w0.w, v, acc[3]);
        acc[4] = fmaf(w1.x, v, acc[4]);  acc[5] = fmaf(w1.y, v, acc[5]);
        acc[6] = fmaf(w1.z, v, acc[6]);  acc[7] = fmaf(w1.w, v, acc[7]);
        acc[8] = fmaf(w2.x, v, acc[8]);  acc[9] = fmaf(w2.y, v, acc[9]);
        acc[10] = fmaf(w2.z, v, acc[10]); acc[11] = fmaf(w2.w, v, acc[11]);
        return;
    }
#pragma unroll
    for (int i = 0; i < GG / 4; ++i) {
        const float4 x = w4[i];
        acc[4 * i + 0] = fmaf(x.x, v, acc[4 * i + 0]);
        acc[4 * i + 1] = fmaf(x.y, v, acc[4 * i + 1]);
        acc[4 * i + 2] = fmaf(x.z, v, acc[4 * i + 2]);
        acc[4 * i + 3] = fmaf(x.w, v, acc[4 * i + 3]);
    }
}

// the q8_v3 kernel's value loop: Flash-Next (12 heads per KV head) keeps the expressions this kernel always had (its device code is
// unchanged); any other G folds the cell with fold_cell.  A template, so the branch not taken is not instantiated (G is not 12 in a
// non-Flash-Next build, and the 12-element initialiser below would not compile).
template <int GG> __device__ __forceinline__ void fold_cell_v3(float (&acc)[GG], const float* w, float v) {
    if constexpr (GG == 12) {
        const float4 p0 = *reinterpret_cast<const float4*>(&w[0]);
        const float4 p1 = *reinterpret_cast<const float4*>(&w[4]);
        const float4 p2 = *reinterpret_cast<const float4*>(&w[8]);
        const float pr[GG] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w, p2.x, p2.y, p2.z, p2.w};
#pragma unroll
        for (int h = 0; h < GG; ++h) acc[h] = fmaf(pr[h], v, acc[h]);
    } else {
        fold_cell<GG>(acc, w, v);
    }
}


// Exact-intent score reduce-scatter: the same butterfly pairs as twelve warp_sum calls,
// with 16 shuffle exchanges instead of 60. Used only by the opt-in gfx906 INT8
// query-swizzled specialization; softmax, value accumulation and merge are unchanged.
__device__ __forceinline__ float reduce12_gfx906(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}
__device__ __forceinline__ int reduce12_head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

__global__ void __launch_bounds__(THREADS) attn_chunk_q8_v3_kernel(const float* q_, QsaAttnPools p,
                                                                   const int32_t* ids_,
                                                                   const int32_t* step_, int n_kv_heads,
                                                                   int page_size, float scale, float* part_acc_,
                                                                   float* part_m_, float* part_l_,
                                                                   int n_chunks, int cap = 0, long long scratch_stride = 0) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 q = q_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 ids = ids_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 step = step_;
    float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ __align__(16) float spt[CHUNK][G];   // cell-major: one cell's 12 heads are 3 float4
    __shared__ long long srow[CHUNK];
    const int n_ids = step[kStepWidth];
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // stored with the gfx906 swizzle (the two float4 halves of lanes with bit 2 swapped): fewer conflicts on the one read
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        sq[i / HD][d ^ ((d >> 3) & 4)] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    float qr[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const int qflip = lane & 4;
        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
        qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
        qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
    }
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) spt[c][lane] = -FLT_MAX;
            continue;
        }
        float k8[8];
        load8<1>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h)
            part[h] = k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                      k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) spt[c][head] = score * scale;
    }
    __syncthreads();
    for (int h = warp; h < G; h += WARPS) {
        const float a = spt[lane][h], b = spt[lane + 32][h];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
        const float v = q8_code<false>(p.v_q[srow[c] * HD + t]) * sc;   // INT8 only: fp8 pools take attn_chunk_kernel<kKvModeFp8>
        fold_cell_v3<G>(acc, &spt[c][0], v);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}
// Int8 decode only. Stage V bytes beside K, then replay each column in cell order.
template<int F,int W,int VEC,int UNROLL,int HSEL,int Step>
__global__ void __launch_bounds__(W*32) flash_qsa(
 const float* __restrict__ qs,QsaAttnPools p,const int32_t* __restrict__ ids,const int32_t* __restrict__ steps,int nh,int ps,float scale,
 float* __restrict__ part,float* __restrict__ maxima,float* __restrict__ sums,int nc,int cap,long long stride){
    static_assert(G==12 && HD==256 && CHUNK==64 && KV_Q8_GROUP==64);
    static_assert(G%F==0 && 64%W==0 && (F*8)%(W*HSEL)==0 && W*HSEL>=8);
    constexpr int Count=G/F;
    const int base=F*(blockIdx.y%Count);
    const int cta=blockIdx.x,kv=blockIdx.y/Count,z=blockIdx.z,t=threadIdx.x,warp=t>>5,lane=t&31;
    const int slot=kv*nc+cta;
    const int n=min(CHUNK,steps[z*kStepCount+kStepWidth]-cta*CHUNK);
    part+=z*stride+(slot*G+base)*HD;
    sums+=z*stride+slot*G+base;
    maxima+=z*stride+slot*G+base;
    if(n<=0){
        if(t<F){maxima[t]=-FLT_MAX;sums[t]=0;}
        return;
    }
    qs+=(((size_t)z*nh+kv)*G+base)*HD;
    ids+=z*cap+cta*CHUNK;
    __shared__ int row[CHUNK];
    __shared__ __align__(16) float prob[CHUNK][F];
    __shared__ uint2 vb[CHUNK][32];
    __shared__ float mul[CHUNK][4];
    __shared__ unsigned invalid[2];
    if(t<64){
        int r=-1;
        if(t<n){
            const int c=ids[t];
            const int page=ps==4?p.page_table[c>>2]:p.page_table[c/ps];
            if(page>=0)r=(page*nh+kv)*ps+(ps==4?(c&3):(c%ps));
        }
        row[t]=r;
        unsigned miss=__ballot(r<0);
        if(!lane)invalid[warp]=miss;
    }
    float qr[F][8];
#pragma unroll
    for(int h=0;h<F;h++)__builtin_memcpy(qr[h],qs+h*256+lane*8,32);
    __syncthreads();
#pragma unroll UNROLL
    for(int it=0;it<64/W;it++){
        int i=it*W+warp;
        const int rr=row[i],r=max(0,rr);
        float k[8]={};
        if(rr>=0){
            load8<1>(p,false,r,lane*8,k);
            vb[i][lane]=reinterpret_cast<const uint2*>(p.v_q+size_t(r)*256)[lane];
            if(lane<4)mul[i][lane]=__half2float(__ushort_as_half(p.v_scale[size_t(r)*4+lane]));
        }else{
            vb[i][lane]={0u,0u};if(lane<4)mul[i][lane]=0;
        }
        float a[16]={};
#pragma unroll
        for(int h=0;h<F;h++)a[h]=k[0]*qr[h][0]+k[1]*qr[h][1]+k[2]*qr[h][2]+k[3]*qr[h][3]+k[4]*qr[h][4]+k[5]*qr[h][5]+k[6]*qr[h][6]+k[7]*qr[h][7];
        if constexpr(F==12) {
            float f=reduce12_gfx906(a,lane);
            int h=reduce12_head_of_lane(lane);
            if(!(lane&1)&&h<F)prob[i][h]=rr<0?-FLT_MAX:f*scale;
        }else{
            constexpr int P=F==6?8:4;
            float b[P]={};
#pragma unroll
            for(int j=0;j<F;j++)b[j]=a[j];
            float f=s26ts::tsum<P>(b,lane);
            int h=lane/(32/P);
            if(lane%(32/P)==0 && h<F)prob[i][h]=rr<0?-FLT_MAX:f*scale;
        }
    }
    __syncthreads();
    for(int h=warp;h<F;h+=W) {
    float a=prob[lane][h],b=prob[lane+32][h];
    float m=warp_max(fmaxf(a,b));
    float l=row[lane]<0?0:__expf(a-m),r=row[lane+32]<0?0:__expf(b-m);
    prob[lane][h]=l;prob[lane+32][h]=r;
    float sum=warp_sum(l+r);
    if(!lane){maxima[h]=m;sums[h]=sum;}
    }
    __syncthreads();
    constexpr int L=HSEL,H=(F*8)/(W*L);
    const int d=(t%(256/L))*L,h0=(t/(256/L))*H;
    float acc[H][L]={};
    if((invalid[0]|invalid[1])==0){
#pragma unroll Step
    for(int j=0;j<64;j+=VEC){
        float v[VEC][L];
#pragma unroll
        for(int o=0;o<VEC;o++){
            int i=j+o;
            auto* val=reinterpret_cast<const int8_t*>(vb[i]);
            float sc=mul[i][d>>6];
            int8_t bytes[L];__builtin_memcpy(bytes,val+d,L);
#pragma unroll
            for(int u=0;u<L;u++)v[o][u]=float(bytes[u])*sc;
        }
#pragma unroll
        for(int o=0;o<VEC;o++){

            float e[H];__builtin_memcpy(e,prob[j+o]+h0,4*H);
#pragma unroll
            for(int h=0;h<H;h++){
#pragma unroll
                for(int u=0;u<L;++u)acc[h][u]=fmaf(e[h],v[o][u],acc[h][u]);
            }
        }
    }
    }else{
#pragma unroll 1
        for(int i=0;i<n;++i){
            if(row[i]<0)continue;
            auto* val=reinterpret_cast<const int8_t*>(vb[i]);
            float sc=mul[i][d>>6];
            float e[H];__builtin_memcpy(e,prob[i]+h0,4*H);
#pragma unroll
            for(int h=0;h<H;h++){
#pragma unroll
                for(int u=0;u<L;u++)acc[h][u]=fmaf(e[h],float(val[d+u])*sc,acc[h][u]);
            }
        }
    }
#pragma unroll
    for(int h=0;h<H;h++)__builtin_memcpy(part+(h0+h)*HD+d,acc[h],4*L);
}

}}
#include <vector>
#include <random>
#include <array>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#define CHECK(x) do{auto g_=(x);if(g_!=hipSuccess){fprintf(stderr,"error line %d %s\n",__LINE__,hipGetErrorString(g_));std::abort();}}while(false)
#include <cstdint>
static unsigned r=732913;
static unsigned mix0(){r^=r<<13;r^=r>>17;r^=r<<5;return r;}
template<class T> T* device(size_t n){
 T* p=nullptr;CHECK(hipMalloc((void**)&p,n*sizeof(T)));return p;
}
template<class T> T* generated(size_t n,auto generate){
 std::vector<T> host(n);for(size_t i=0;i<n;++i)host[i]=generate(i);
 T* p=device<T>(n);CHECK(hipMemcpy(p,host.data(),host.size()*sizeof(T),hipMemcpyHostToDevice));return p;
}
using namespace strata::kernels;
int main(int argc,char** argv){
 constexpr int B=6,TT=8,cap=2052,nc=(cap+63)/64,st=nc*24*258+96,N=16384;
 constexpr size_t block=TT*st;
 static constexpr size_t units=block*B;
 float* raw=device<float>(units);
 auto* ks=generated<unsigned short>(size_t(N)*2*4*B*2,[](size_t){return uint16_t(0x1400u+(mix0()&0x1fff));});
 auto* kv=generated<int8_t>(size_t(N)*2*256*B*2,[](size_t){return int8_t(mix0());});
 auto* queries=generated<float>(B*TT*6144,[](size_t){return (float(int32_t(mix0()))*0x1p-30f);});
 auto* lookup=generated<int>(B*N/4,[](size_t i){return (i/(N/4)==1 && i%5==1)?-1:int((i*1709+11)%(N/4));});
 auto* sel=generated<int>(B*TT*cap,[](size_t i){
     int b=i/(cap*TT), j=i%cap, z=i/cap%TT;
     return (b==0||b==4)?int(((j/4)*37+z*13)%(N/4))*4+(j%4):int(mix0()%N);
 });
 auto* steps=generated<int>(B*TT*kStepCount,[](size_t i){
    int b=i/(kStepCount*TT),z=i/kStepCount%TT;
    int a[8]={0,1,6,63,64,65,667,1355};
    return b==1?a[z]:b==2?2030+z:b==4?2051:2048;
 });
 hipStream_t stream;CHECK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
 hipEvent_t a,b;CHECK(hipEventCreate(&a));CHECK(hipEventCreate(&b));
 std::vector<float> truth(units),got(units);
 int bad=0;
 for(int width:{1,2,3,4,5,6,7,8}){
    auto issue=[&](int opt){
       for(int u=0;u<B;u++){
          QsaAttnPools p{};
          p.k_q=kv+2*u*N*2*256;
          p.v_q=p.k_q+N*2*256;
          p.k_scale=ks+u*2*N*2*4;
          p.v_scale=p.k_scale+N*2*4;
          p.page_table=lookup+u*N/4;
          float* acc=raw+u*block;
          auto grid=dim3(nc,2,width);
#define RUN(...) __VA_ARGS__<<<grid,256,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st)
          switch(opt){
          case 0:RUN(attn_chunk_q8_v3_kernel);break;
          case 1:flash_qsa<12,8,8,2,1,1><<<dim3(nc,2,width),256,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 2:flash_qsa<12,8,4,1,1,1><<<dim3(nc,2,width),256,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 3:flash_qsa<12,8,8,2,2,1><<<dim3(nc,2,width),256,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 4:flash_qsa<12,8,4,1,2,1><<<dim3(nc,2,width),256,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 5:flash_qsa<12,8,8,2,4,1><<<dim3(nc,2,width),256,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 6:flash_qsa<12,8,4,1,4,1><<<dim3(nc,2,width),256,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 7:flash_qsa<12,4,8,2,2,1><<<dim3(nc,2,width),128,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 8:flash_qsa<12,4,4,1,2,1><<<dim3(nc,2,width),128,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 9:flash_qsa<12,4,8,2,4,1><<<dim3(nc,2,width),128,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 10:flash_qsa<12,4,4,1,4,1><<<dim3(nc,2,width),128,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 11:flash_qsa<12,4,8,2,8,1><<<dim3(nc,2,width),128,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 12:flash_qsa<12,4,4,1,8,1><<<dim3(nc,2,width),128,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 13:flash_qsa<12,16,8,2,1,1><<<dim3(nc,2,width),512,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 14:flash_qsa<12,16,4,1,1,1><<<dim3(nc,2,width),512,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 15:flash_qsa<12,16,8,2,2,1><<<dim3(nc,2,width),512,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 16:flash_qsa<12,16,4,1,2,1><<<dim3(nc,2,width),512,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 17:flash_qsa<6,4,8,2,2,1><<<dim3(nc,4,width),128,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 18:flash_qsa<6,4,4,1,2,1><<<dim3(nc,4,width),128,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 19:flash_qsa<6,4,8,2,4,1><<<dim3(nc,4,width),128,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 20:flash_qsa<6,4,4,1,4,1><<<dim3(nc,4,width),128,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 21:flash_qsa<6,8,8,2,1,1><<<dim3(nc,4,width),256,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 22:flash_qsa<6,8,4,1,1,1><<<dim3(nc,4,width),256,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 23:flash_qsa<6,8,8,2,2,1><<<dim3(nc,4,width),256,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 24:flash_qsa<6,8,4,1,2,1><<<dim3(nc,4,width),256,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 25:flash_qsa<4,8,8,2,1,1><<<dim3(nc,6,width),256,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 26:flash_qsa<4,8,4,1,1,1><<<dim3(nc,6,width),256,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 27:flash_qsa<4,8,8,2,2,1><<<dim3(nc,6,width),256,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 28:flash_qsa<4,8,4,1,2,1><<<dim3(nc,6,width),256,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 29:flash_qsa<4,8,8,2,4,1><<<dim3(nc,6,width),256,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 30:flash_qsa<4,8,4,1,4,1><<<dim3(nc,6,width),256,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 31:flash_qsa<4,4,8,2,2,1><<<dim3(nc,6,width),128,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 32:flash_qsa<4,4,4,1,2,1><<<dim3(nc,6,width),128,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 33:flash_qsa<4,4,8,2,4,1><<<dim3(nc,6,width),128,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 34:flash_qsa<4,4,4,1,4,1><<<dim3(nc,6,width),128,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 35:flash_qsa<4,4,8,2,8,1><<<dim3(nc,6,width),128,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          case 36:flash_qsa<4,4,4,1,8,1><<<dim3(nc,6,width),128,0,stream>>>(queries+u*TT*6144,p,sel+u*TT*cap,steps+u*TT*kStepCount,2,4,0.0625f,acc,acc+nc*24*256,acc+nc*24*257,nc,cap,st);break;
          default:std::abort();
          }
#undef RUN
       }
    };
    constexpr int opts=37;
    for(int lap=0;lap<2;lap++)for(int j=0;j<opts;++j){
       int op=lap?opts-1-j:j;
       CHECK(hipMemsetAsync(raw,0x55,units*4,stream));
       hipGraph_t graph;hipGraphExec_t exe;
       CHECK(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));issue(op);
       CHECK(hipStreamEndCapture(stream,&graph));CHECK(hipGraphInstantiate(&exe,graph,nullptr,nullptr,0));
       CHECK(hipGraphLaunch(exe,stream));CHECK(hipStreamSynchronize(stream));
       CHECK(hipMemcpy(got.data(),raw,units*4,hipMemcpyDeviceToHost));
       if(op==0&&lap==0)truth=got;
       if(memcmp(got.data(),truth.data(),units*4)){
           int n=0,f=-1;float mx=0;
           for(size_t k=0;k<units;++k)if(memcmp(&got[k],&truth[k],4)){
             n++;if(f<0)f=k;mx=std::max(mx,std::abs(got[k]-truth[k]));
           }
           printf("FAIL %d %d %d %d %d %.9g %.9g %.9g\n",width,op,lap,n,f,truth[f],got[f],mx);bad++;
       }else{
           printf("PASS %d %d %d",width,op,lap);
           for(int it=0;it<5;it++){
              CHECK(hipEventRecord(a,stream));
              for(int i=0;i<3;i++)CHECK(hipGraphLaunch(exe,stream));
              CHECK(hipEventRecord(b,stream));CHECK(hipEventSynchronize(b));
              float ms=0;CHECK(hipEventElapsedTime(&ms,a,b));printf(" %.3f",ms*1000/(3*B));
           }
           puts("");
       }
       fflush(stdout);CHECK(hipGraphExecDestroy(exe));CHECK(hipGraphDestroy(graph));
    }
 }
 return bad?2:0;
}
