#include <hip/hip_runtime.h>
#include <cassert>
#include <cstdio>
#include <vector>
#include <string>
#include <random>
#include <cstdint>
#include <algorithm>
#include <cstring>
#define H(x) if(hipError_t code=(x);code!=hipSuccess){fprintf(stderr,"failed %d %s\n",__LINE__,hipGetErrorString(code));abort();}
using namespace std;
constexpr int W=10240, K=128;
static mt19937 gen(20270102);
static float* random_mem(int n,float** transposed=nullptr){
 float *p;H(hipMalloc(&p,n*sizeof(float)));
 vector<float> x(n);
 for(float& z:x)z=uniform_real_distribution<float>(-1.f,1.f)(gen);
 H(hipMemcpy(p,x.data(),sizeof(float)*n,hipMemcpyHostToDevice));
 if(transposed) {
  H(hipMalloc(transposed,n*sizeof(float)));
  vector<float> b(n);
  for(int m=0;m<n;m+=K*W)for(int j=0;j<W;j++)for(int k=0;k<K;k++)b[m+k*W+j]=x[m+j*K+k];
  H(hipMemcpy(*transposed,b.data(),sizeof(float)*n,hipMemcpyHostToDevice));
 }
 return p;
}
#include "s26_tsum.cuh"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/pdl.hpp"
using namespace strata::kernels;
// The FP32-activation MMVF implementation below is adapted from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/{mmvf.cu,common.cuh}.
// Scope: ordinary contiguous BF16 matrix, one FP32 activation vector, no fusion/ids/channels.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
__device__ __forceinline__ float mmvf_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

// `fast`: bit 0 = STRATA_SMALL_UNR bit 0, 2 = that plus STRATA_MMVF_CHECK (mmvf_fast).  The q4_lite 2048-wide reads (STRATA_Q4_OPT) take any
// non-zero `fast` on CUDA, as before.  A HIP q4_lite build (-DSTRATA_HALO_Q4_BUILD=ON, or the RDNA23 cards' build) compiles them only for the cards that
// switch them on: there they also need bit 2 (4), which mmvf_fast sets when q4_opt_enabled() (STRATA_HALO_Q4=1 on a Strix Halo), so every other AMD card
// in that binary reads a 2048-wide row as a build without the macro did.
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#define STRATA_MMVF_Q4W(fast) (((fast) & 4) != 0)
#else
#define STRATA_MMVF_Q4W(fast) ((fast) != 0)
#endif
#define STRATA_MMVF_CHK(fast) (((fast) & 3) == 2)

// STRATA_MMVF_CHECK=1 (diagnostic): the constant-trip fast path also runs the plain loop with volatile loads (so the loads happen again, later) and
// compares each thread's accumulator bit for bit: g_mmvf_chk[0] checks, [1] differing accumulators, [2..4] block / thread / n_in of the first one.
// A difference means the activations or weights changed between the early and the late loads (no arithmetic differs between the two loops).
__device__ unsigned long long g_mmvf_chk[8];
__device__ __forceinline__ void mmvf_chk_note(float a, float b, int blk, int t, int n_in) {
    atomicAdd(&g_mmvf_chk[0], 1ull);
    if (__float_as_uint(a) != __float_as_uint(b)) {
        if (atomicAdd(&g_mmvf_chk[1], 1ull) == 0ull) { g_mmvf_chk[2] = (unsigned long long) blk; g_mmvf_chk[3] = (unsigned long long) t; g_mmvf_chk[4] = (unsigned long long) n_in;
                                                       g_mmvf_chk[5] = __float_as_uint(a); g_mmvf_chk[6] = __float_as_uint(b); }
    }
}

template <int BLOCK_SIZE>
__global__ void bf16_f32_mmvf_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                    float* __restrict__ y, int n_in, int fast) {
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    const float2* inputs2 = reinterpret_cast<const float2*>(x);
    __shared__ float partials[32];
    if (t < 32) partials[t] = 0.0f;
    __syncthreads();
    float acc = 0.0f;
#ifdef STRATA_Q4_OPT   // qwen4-opt: the q4_lite width (2048 inputs, 256 threads: four passes of one weight pair), the same FMAs in the same order as the loop below
    if (BLOCK_SIZE == 256 && STRATA_MMVF_Q4W(fast) && n_in == 2048) {
        uint32_t wv[4];
        float2 xv[4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) { wv[qq] = weights2[t + qq * BLOCK_SIZE]; xv[qq] = inputs2[t + qq * BLOCK_SIZE]; }
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            acc = __fmaf_rn(f32_from_bf16((uint16_t) wv[qq]), xv[qq].x, acc);
            acc = __fmaf_rn(f32_from_bf16((uint16_t) (wv[qq] >> 16)), xv[qq].y, acc);
        }
    } else
#endif
    if (BLOCK_SIZE == 256 && fast != 0 && n_in == 2560) {
        // STRATA_SMALL_UNR bit 0: the router-shaped single-column read, five passes of one weight pair each (all in range), constant
        // trip count so the weight and activation loads of the five passes are in flight together.  The same FMAs in the same order.
        uint32_t wv[5];
        float2 xv[5];
#pragma unroll
        for (int qq = 0; qq < 5; ++qq) { wv[qq] = weights2[t + qq * BLOCK_SIZE]; xv[qq] = inputs2[t + qq * BLOCK_SIZE]; }
#pragma unroll
        for (int qq = 0; qq < 5; ++qq) {
            acc = __fmaf_rn(f32_from_bf16((uint16_t) wv[qq]), xv[qq].x, acc);
            acc = __fmaf_rn(f32_from_bf16((uint16_t) (wv[qq] >> 16)), xv[qq].y, acc);
        }
        if (STRATA_MMVF_CHK(fast)) {
            float acc2 = 0.0f;
            for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
                const uint32_t weight = *(const volatile uint32_t*) (weights2 + pair);
                const volatile float* ip = reinterpret_cast<const volatile float*>(inputs2 + pair);
                const float2 input = make_float2(ip[0], ip[1]);
                acc2 = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc2);
                acc2 = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc2);
            }
            mmvf_chk_note(acc, acc2, (int) blockIdx.x, t, n_in);
        }
    } else
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = weights2[pair];
        const float2 input = inputs2[pair];
        // Match the two ordered multiply-adds in ggml_cuda_mad, not a pair sum followed by one add.
        acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
        acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
    }
    acc = mmvf_warp_sum(acc);
    if constexpr (BLOCK_SIZE > 32) {
        // All lanes have the same reduced value; one store avoids a same-value shared-memory race.
        if ((t & 31) == 0) partials[t / 32] = acc;
        __syncthreads();
        if (t < 32) acc = mmvf_warp_sum(partials[t]);
    }
    if (t == 0) y[blockIdx.x] = acc;
}

// the same kernel for up to 8 activation rows - the weight row is read ONCE and every
// token keeps its own accumulator with exactly the single-row kernel's order (pairs, two ordered FMAs, the same warp
// and block reductions), so each output is bit-identical to a bf16_f32_mmvf_kernel launch of its own.
template <int BLOCK_SIZE, int NT, bool EXACT_T = true, bool GRID_T = false>
__global__ void bf16_f32_mmvf_multi_kernel(const float* x_, int64_t ldx, const uint16_t* __restrict__ w,
                                          float* y_, int64_t ldy, int n_in, int n_tok, int fast) {
    const int token0 = GRID_T ? (int) blockIdx.y * NT : 0;
    const float* STRATA_PDL_RESTRICT x = x_ + (int64_t) token0 * ldx;   // __restrict__ below sm_70 only (pdl.hpp, #1469)
    float* STRATA_PDL_RESTRICT y = y_ + (int64_t) token0 * ldy;
    if constexpr (GRID_T) n_tok = min(NT, n_tok - token0);
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    __shared__ float partials[NT][32];
    if (t < 32) {
#pragma unroll
        for (int k = 0; k < NT; ++k) partials[k][t] = 0.0f;
    }
    __syncthreads();
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    // PDL (pdl.hpp): this thread's first PRE weight pairs are loaded before waiting for the activations
    constexpr int PRE = (kPdlPrefetch && NT <= 8) ? 8 : 0;
    uint32_t wpre[PRE > 0 ? PRE : 1];
#pragma unroll
    for (int q = 0; q < PRE; ++q) {
        const int pair = t + q * BLOCK_SIZE;
        wpre[q] = pair < n_in / 2 ? __ldg(weights2 + pair) : 0u;
    }
    pdl_wait();
    bool ran_fast = false;
    if constexpr (!GRID_T && BLOCK_SIZE == 256 && NT <= 8) {
#ifdef STRATA_Q4_OPT   // qwen4-opt: the q4_lite width, as in bf16_f32_mmvf_kernel
    if (STRATA_MMVF_Q4W(fast) && n_in == 2048) {
        ran_fast = true;
        float2 xin[NT][4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) xin[k][qq] = *(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * BLOCK_SIZE));
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            uint32_t weight;
            if constexpr (PRE >= 4) weight = wpre[qq];
            else weight = __ldg(weights2 + t + qq * BLOCK_SIZE);
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (EXACT_T || k < n_tok) {
                    acc[k] = __fmaf_rn(w0, xin[k][qq].x, acc[k]);
                    acc[k] = __fmaf_rn(w1, xin[k][qq].y, acc[k]);
                }
            }
        }
    } else
#endif
    if (fast != 0 && n_in == 2560) {
        ran_fast = true;
        // BW-DENSE (STRATA_SMALL_UNR bit 0): the router-shaped read (2560 inputs, 256 threads: five passes of one weight pair each, all
        // in range) with constant trip counts, so the activation loads of every pass are in flight together instead of one memory
        // latency a pass.  The same FMAs in the same order (pass ascending, w0 then w1): bitwise the loop below.
        float2 xin[NT][5];
#pragma unroll
        for (int qq = 0; qq < 5; ++qq)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) xin[k][qq] = *(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * BLOCK_SIZE));
#pragma unroll
        for (int qq = 0; qq < 5; ++qq) {
            uint32_t weight;
            if constexpr (PRE >= 5) weight = wpre[qq];
            else weight = __ldg(weights2 + t + qq * BLOCK_SIZE);
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (EXACT_T || k < n_tok) {
                    acc[k] = __fmaf_rn(w0, xin[k][qq].x, acc[k]);
                    acc[k] = __fmaf_rn(w1, xin[k][qq].y, acc[k]);
                }
            }
        }
        if (STRATA_MMVF_CHK(fast)) {
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (EXACT_T || k < n_tok) {
                    float acc2 = 0.0f;
                    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
                        const uint32_t weight = *(const volatile uint32_t*) (weights2 + pair);
                        const volatile float* ip = reinterpret_cast<const volatile float*>(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
                        const float2 input = make_float2(ip[0], ip[1]);
                        acc2 = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc2);
                        acc2 = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc2);
                    }
                    mmvf_chk_note(acc[k], acc2, (int) blockIdx.x, t, n_in);
                }
            }
        }
    }
    }
    if (!ran_fast) {
    int q = 0;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE, ++q) {
        const uint32_t weight = q < PRE ? wpre[q] : __ldg(weights2 + pair);
        const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (EXACT_T || k < n_tok) {
                const float2 input = *(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
                acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                acc[k] = __fmaf_rn(w1, input.y, acc[k]);
            }
        }
    }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k)
        if (EXACT_T || k < n_tok) acc[k] = mmvf_warp_sum(acc[k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) partials[k][t / 32] = acc[k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) acc[k] = mmvf_warp_sum(partials[k][t]);
    }
    if (t == 0)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (EXACT_T || k < n_tok) y[(size_t) k * ldy + blockIdx.x] = acc[k];
}

// S25 (STRATA_MMVF_ROWS=1): RPB output rows per block. Each block read its row's weights once but all T activation
// rows again (n_out blocks x T x n_in floats through L2 - the part that grew with T); here a block reads the
// activations once for RPB rows. Per output, thread t still walks pairs t, t + BLOCK_SIZE, ... with the same two
// ordered FMAs and the same warp and block reductions: bit-identical to bf16_f32_mmvf_multi_kernel.
// S26 STRATA_LFUSE=1 (AUX): one more block computes row 0 of w_aux into y_aux[k * ldy_aux] - the same per-output
// code, so each aux output is bitwise what its own bf16_f32_mmvf_multi_kernel launch gave (the shared expert's gate)
template <int BLOCK_SIZE, int NT, int RPB, bool TS = false, bool AUX = false>
__global__ void bf16_f32_mmvf_rows_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                                          float* __restrict__ y, int64_t ldy, int n_in, int n_out, int n_tok,
                                          const uint16_t* __restrict__ w_aux = nullptr, float* __restrict__ y_aux = nullptr,
                                          int64_t ldy_aux = 0) {
    const int t = threadIdx.x;
    int o0 = blockIdx.x * RPB;
    if constexpr (AUX) {
        if (blockIdx.x == gridDim.x - 1) { w = w_aux; y = y_aux; ldy = ldy_aux; n_out = 1; o0 = 0; }
    }
    __shared__ float partials[RPB][NT][32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32)
#pragma unroll
            for (int r = 0; r < RPB; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[r][k][t] = 0.0f;
        __syncthreads();
    }
    float acc[RPB][NT];
#pragma unroll
    for (int r = 0; r < RPB; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        float2 in[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (k < n_tok) in[k] = reinterpret_cast<const float2*>(x + (size_t) k * ldx)[pair];
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            if (o0 + r >= n_out) break;
            const uint32_t weight = reinterpret_cast<const uint32_t*>(w + (size_t) (o0 + r) * n_in)[pair];
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (k < n_tok) {
                    acc[r][k] = __fmaf_rn(w0, in[k].x, acc[r][k]);
                    acc[r][k] = __fmaf_rn(w1, in[k].y, acc[r][k]);
                }
            }
        }
    }
    if constexpr (TS) {   // S26 STRATA_TSUM=1: the RPB x NT warp sums (both stages) as transposed butterflies, bitwise the same
        constexpr int V = RPB * NT, P = s26ts::pow2_ceil(V);
        const int lane = t & 31, j = s26ts::tsum_token<P>(lane);
        const bool own = lane == s26ts::tsum_lane<P>(j) && j < V;
        float v[P];
#pragma unroll
        for (int q = 0; q < P; ++q) v[q] = q < V ? acc[q / NT][q % NT] : 0.0f;
        float sum = s26ts::tsum<P>(v, lane);
        if constexpr (BLOCK_SIZE > 32) {
            if (own) partials[j / NT][j % NT][t / 32] = sum;
            __syncthreads();
            if (t >= 32) return;
#pragma unroll
            for (int q = 0; q < P; ++q) v[q] = q < V ? partials[q / NT][q % NT][t] : 0.0f;
            sum = s26ts::tsum<P>(v, lane);
        }
        const int r = j / NT, k = j % NT;
        if (own && o0 + r < n_out && k < n_tok) y[(size_t) k * ldy + o0 + r] = sum;
        return;
    }
#pragma unroll
    for (int r = 0; r < RPB; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = mmvf_warp_sum(acc[r][k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int r = 0; r < RPB; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[r][k][t / 32] = acc[r][k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int r = 0; r < RPB; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) acc[r][k] = mmvf_warp_sum(partials[r][k][t]);
    }
    if (t == 0)
#pragma unroll
        for (int r = 0; r < RPB; ++r)
            if (o0 + r < n_out)
#pragma unroll
                for (int k = 0; k < NT; ++k)
                    if (k < n_tok) y[(size_t) k * ldy + o0 + r] = acc[r][k];
}

template<int T, int Rows, int N = 2048, int Reduce = 0>
__global__ void __launch_bounds__(256) halo_bf16_short(
        const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
        float* __restrict__ y, int64_t ldy, int n_out,
        const uint16_t* w_aux, float* y_aux, int64_t ldy_aux) {
    constexpr int M = Rows * T;
    constexpr int P = s26ts::pow2_ceil(M);
    static_assert(T > 0 && M <= 32);
    const int tid = threadIdx.x, lane = tid & 31;
    const int o = blockIdx.x * Rows;
    const bool aux = o >= n_out;
    const auto* wp = reinterpret_cast<const uint32_t*>(aux ? w_aux : w + size_t(o) * N);
    __shared__ float part[M][8];
    float sum[P] = {};
#pragma unroll
    for (int b = 0; b < N / 512; ++b) {
        const int p = b * 256 + tid;
        float2 in[T];
#pragma unroll
        for (int j = 0; j < T; ++j)
            in[j] = reinterpret_cast<const float2*>(x + size_t(j) * ldx)[p];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (r > 0 && aux) break;
            const uint32_t u = wp[r * (N/2) + p];
            const float lo = __uint_as_float(u << 16);
            const float hi = __uint_as_float(u & 0xffff0000u);
#pragma unroll
            for (int j = 0; j < T; ++j) {
                float& s = sum[r*T+j];
                s = __fmaf_rn(lo, in[j].x, s);
                s = __fmaf_rn(hi, in[j].y, s);
            }
        }
    }
    if constexpr (Reduce == 1) {
#pragma unroll
        for (int j = 0; j < M; ++j) {
            float v = s26ts::tplain<16>(sum[j]);
            if (!lane) part[j][tid >> 5] = v;
        }
        __syncthreads();
        for (int j = tid / 32; j < M; j += 8) {
            float v = s26ts::tplain<16>(lane < 8 ? part[j][lane] : 0.0f);
            if (!lane) {
                if (!aux) y[size_t(j%T)*ldy + o + j/T] = v;
                else if (j<T) y_aux[size_t(j)*ldy_aux] = v;
            }
        }
        return;
    }
    const int i = s26ts::tsum_token<P>(lane);
    const bool owner = lane == s26ts::tsum_lane<P>(i) && i < M;
    const float h = s26ts::tsum<P>(sum, lane);
    if (owner) part[i][tid >> 5] = h;
    __syncthreads();
    if (tid >= 32) return;
#pragma unroll
    for (int j = 0; j < P; ++j)
        sum[j] = j < M && lane < 8 ? part[j][lane] : 0.0f;
    const float z = s26ts::tsum<P>(sum, lane);
    if (owner) {
        if (!aux) y[size_t(i % T) * ldy + o + i / T] = z;
        else if (i < T) y_aux[size_t(i) * ldy_aux] = z;
    }
}

template<int R, int N = 2048, int Reduce = 0>
void halo_bf16_launch(const float* x, int64_t ldx, const uint16_t* w, float* y,
        int64_t ldy, int n_out, int n_tok, cudaStream_t st,
        const uint16_t* w_aux, float* y_aux, int64_t ldy_aux) {
    const unsigned grid = n_out / R + int(w_aux != nullptr);
#define GC_SHORT(T) case T: halo_bf16_short<T, R, N, Reduce><<<grid,256,0,st>>>(x,ldx,w,y,ldy,n_out,w_aux,y_aux,ldy_aux); break
    switch (n_tok) {
        GC_SHORT(1); GC_SHORT(2); GC_SHORT(3); GC_SHORT(4);
        GC_SHORT(5); GC_SHORT(6); GC_SHORT(7); GC_SHORT(8);
    }
#undef GC_SHORT
}static uint16_t* randbf(int n) {
 uint16_t* d;H(hipMalloc(&d,n*2));
 vector<uint16_t>w(n);
 for(auto& x:w){float v=uniform_real_distribution<float>(-.15f,.15f)(gen);uint32_t t;memcpy(&t,&v,4);x=t>>16;}
 H(hipMemcpy(d,w.data(),n*2,hipMemcpyHostToDevice));return d;
}
#define BFCASE(i,R,K) case i: halo_bf16_launch<R,N,K>(x,N,w,y,rows,rows,nt,nullptr,aux,u,1);break
#define BFR(T) case T: bf16_f32_mmvf_multi_kernel<256,T><<<rows,256>>>(x,N,w,y,rows,N,nt,i);break
int main(){
 constexpr int N=2560,L=48;
 int failed=0;
 hipEvent_t start,stop;H(hipEventCreate(&start));H(hipEventCreate(&stop));
 for(int rows:{48,64,256,512,1024}){
  auto *weights=randbf(N*(rows+1)*L);
  float *xs=random_mem(8*N*L), *y=random_mem(8*(rows+1));
  float *u=y+rows*8;
  for(int nt=1;nt<=8;++nt){
   const bool hasaux=nt>1&&rows==512;
   auto run=[&](int layer,int i){
    auto *w=weights+N*(rows+1)*layer;
    auto *aux=hasaux?w+rows*N:nullptr;
    auto *x=xs+N*8*layer;
    switch(i){
     case 0:
     case 1:
      if(nt==1)bf16_f32_mmvf_kernel<256><<<rows,256>>>(x,w,y,N,i);
      else if(rows<64) {
       switch(nt){BFR(2);BFR(3);BFR(4);BFR(5);BFR(6);BFR(7);BFR(8);}
      }else if(hasaux) {
       if(nt<=4) bf16_f32_mmvf_rows_kernel<256,4,4,true,true><<<1+rows/4,256>>>(x,N,w,y,rows,N,rows,nt,aux,u,1);
       else bf16_f32_mmvf_rows_kernel<256,8,4,true,true><<<1+rows/4,256>>>(x,N,w,y,rows,N,rows,nt,aux,u,1);
      }else {
       if(nt<=4) bf16_f32_mmvf_rows_kernel<256,4,4,true><<<rows/4,256>>>(x,N,w,y,rows,N,rows,nt);
       else bf16_f32_mmvf_rows_kernel<256,8,4,true><<<rows/4,256>>>(x,N,w,y,rows,N,rows,nt);
      }
      break;
     BFCASE(2,1,0);BFCASE(3,2,0);BFCASE(4,4,0);BFCASE(5,1,1);BFCASE(6,2,1);BFCASE(7,4,1);
    }
   };
   auto copy=[&](){
    vector<float> out(nt*(rows+hasaux));
    H(hipMemcpy(out.data(),y,nt*rows*4,hipMemcpyDeviceToHost));
    if(hasaux)H(hipMemcpy(out.data()+nt*rows,u,nt*4,hipMemcpyDeviceToHost));
    return out;
   };
   for(int rev=0;rev<2;++rev){
    int id=rev?9:0;
    run(id,0);auto ref=copy();
    for(int z=0;z<8;++z){
     int i=rev?7-z:z;
     H(hipMemset(y,255,8*(rows+1)*4));
     run(id,i);auto obs=copy();int count=0;
     for(size_t j=0;j<obs.size();++j)if(memcmp(&obs[j],&ref[j],4))++count;
     failed+=count;
     float times[3];
     for(float& t:times){
      H(hipEventRecord(start));for(int j=0;j<L;++j)run(j,i);H(hipEventRecord(stop));
      H(hipEventSynchronize(stop));H(hipEventElapsedTime(&t,start,stop));t*=1000.f/L;
     }
     printf("%d %d %d %d %d %.4f %.4f %.4f\n",nt,rows,rev,i,count,times[0],times[1],times[2]);
    }
   }
   fflush(stdout);
  }
  H(hipFree(xs));H(hipFree(weights));H(hipFree(y));
 }
 return failed?2:0;
}
