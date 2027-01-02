// Decode-only Q8_0 hyper-connection loads on the Flash-Next geometry.
#include <hip/hip_runtime.h>
#include "strata/kernels/fused_gr.hpp"
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"
#include "s26_tsum.cuh"
#include <cstdint>
#include <cstdlib>

namespace strata::kernels {
namespace {
constexpr int N=2560, HC=4, D=N*HC, LR=320, PR=LR+HC;
constexpr int THREADS=256, WARPS=8;
constexpr int Q32_COLS=32, Q32_THREADS=512, Q32_WARPS=16, Q32_BLOCKS=N/Q32_COLS;
struct GrQ81 { half2 ds; int8_t qs[32]; };
using namespace s26ts;
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
struct GrMulti {
    FusedGrArgs a[kFusedGrMaxT];
    float* xn;
    int T;
};
constexpr int Q8B = 34;                             // Q8_0 block: fp16 d + 32 int8
constexpr int Q8_RPW = 4;                           // down rows per warp
constexpr int Q8_RG = LR / (WARPS * Q8_RPW);        // 10 row groups (+1: the inject rows)
// the chunk width: the largest multiple of 128 up to 1024 that divides n_embd (Flash-Next's 2560: 640, as before; q4_lite's 2048: 1024; 3072: 1024;
// 4096: 1024: at most 16 chunks of the scratch's room), so a stream is a whole number of chunks and no column of D is left out (a fixed 640 left D % 640 columns unread at 2048/3072/4096)
constexpr int q8_chunk_cols(int n) { int best = 128; for (int k = 128; k <= 1024; k += 128) if (n % k == 0) best = k; return best; }
constexpr int Q8_KC = q8_chunk_cols(N), Q8_NKC = D / Q8_KC;      // 16 chunks, 4 per stream in Flash-Next
static_assert(N % Q8_KC == 0 && D % Q8_KC == 0, "fused_gr Q8_0 read: n_embd must be a multiple of 128 (chunks of the largest such width <= 1024)");
static_assert(LR % (WARPS * 4) == 0, "fused_gr Q8_0 read: hc_lr must be a multiple of 32");
constexpr int Q8_CPS = N / Q8_KC;                   // chunks per stream
constexpr int Q8_UPS = (LR + 127) / 128;            // steps of 128 values along an up row: 3 up to hc_lr 384 (Flash-Next 320), 4 for 512 (a fixed 3 dropped columns 384-511)
constexpr int Q8_SPB = Q8_KC / 128;                 // 5 steps of 4 Q8_0 blocks (8 lanes x 4 values each)
#if defined(__HIPCC__)
__device__ __forceinline__ uint32_t q8_ld16(const uint8_t* p) { return *(const uint16_t*) p; }
#else
__device__ __forceinline__ uint32_t q8_ld16(const uint8_t* p) { return __ldg(reinterpret_cast<const uint16_t*>(p)); }
#endif
__device__ __forceinline__ uint32_t q8_smem_ld16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ float q8_half(uint32_t h) { return __half2float(__ushort_as_half((unsigned short) h)); }
__device__ __forceinline__ float4 q8_four(uint32_t q, float d) {
    return make_float4(d * (float) (int8_t) (q & 255u), d * (float) (int8_t) ((q >> 8) & 255u),
                       d * (float) (int8_t) ((q >> 16) & 255u), d * (float) (int8_t) (q >> 24));
}

__device__ __forceinline__ float gr_ssp4_released(float4 r) {
    return r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
}

// Layout 0 keeps the two aligned short loads. Layout 1 requests a single
// unaligned word. Layout 2 marks the shorts as streaming. Layout 3 reads
// two adjacent blocks from a 68-byte unit with four-byte aligned words.
// Layouts 4 and 5 put the scales in a separate plane without changing them.
template<int Layout>
__device__ inline uint32_t word29(const uint8_t* blk, int sub, int odd) {
    if constexpr(Layout==1) {
        uint32_t q;
        __builtin_memcpy(&q,blk+2+4*sub,4);
        return q;
    } else if constexpr(Layout==2) {
        auto ptr=reinterpret_cast<const uint16_t*>(blk+2+4*sub);
        return uint32_t(__builtin_nontemporal_load(ptr)) | uint32_t(__builtin_nontemporal_load(ptr+1))<<16;
    } else if constexpr(Layout==3) {
        auto ptr=reinterpret_cast<const uint32_t*>(blk-2*odd)+sub;
        uint32_t a=ptr[0], b=ptr[1];
        return odd?b:((a>>16)|(b<<16));
    } else return q8_ld16(blk+2+4*sub) | q8_ld16(blk+4+4*sub)<<16;
}

template<int Layout>
__device__ inline void plane29(const uint8_t* data, int block, int sub, uint32_t& q, float& d) {
    const auto* payload=reinterpret_cast<const uint32_t*>(data);
    const auto* scales=reinterpret_cast<const uint16_t*>(data+D*LR);
    if constexpr(Layout==5) {
        q=__builtin_nontemporal_load(payload+8*block+sub);
        d=q8_half(__builtin_nontemporal_load(scales+block));
    } else {
        q=payload[8*block+sub];
        d=q8_half(scales[block]);
    }
}
template <int T, int Layout, int RPW, bool PFS = true>
__global__ void __launch_bounds__(THREADS) gr_down_q8_fast_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    uint32_t q[RPW][Q8_SPB];
    float dq[RPW][Q8_SPB];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows || inj_bf16) break;
        const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const uint8_t* blk = row + (4 * s + bl) * Q8B;
            if (Layout >= 4 && !inj) {
                plane29<Layout>(wb,(row0+r)*(D/32)+kc*(Q8_KC/32)+4*s+bl,sub,q[r][s],dq[r][s]);
            } else {
                dq[r][s] = q8_half(q8_ld16(blk));
                q[r][s] = word29<Layout>(blk,sub,bl&1);
            }
        }
    }
    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    if constexpr (PFS) {
        // the staging loads of all T tokens issued together (Q8_KC / 4 = 160 <= THREADS, so each thread has at most one chunk a token):
        // the plain loop below ends every token's loads with a store to shared memory and waits a memory latency a token.  The same
        // values in the same operation order.
        static_assert(Q8_KC / 4 <= THREADS, "one staging chunk a thread");
        if (t < Q8_KC / 4) {
            const int col = kc * Q8_KC + 4 * t;
            float4 rr[T], bb[T], gn[T];
            float gwk[T];
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const FusedGrArgs& a = m.a[k];
                rr[k] = *reinterpret_cast<const float4*>(a.R + col);
                gn[k] = *reinterpret_cast<const float4*>(a.w_norm + col);
                gwk[k] = 0.0f;
                if (a.apply) {
                    bb[k] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                    gwk[k] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                }
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float4 r = rr[k];
                if (m.a[k].apply) {
                    const float4 b = bb[k];
                    r.x = fmaf(b.x, gwk[k], r.x); r.y = fmaf(b.y, gwk[k], r.y);
                    r.z = fmaf(b.z, gwk[k], r.z); r.w = fmaf(b.w, gwk[k], r.w);
                }
                const float4 g = gn[k];
#if STRATA_GR_FAST_SSP_LOCKED
                ssp[k] = gr_ssp4_locked(r);   // locked FMA order: NVVM must not re-contract or re-fold ssp[k] into the chain across CUDA toolkits; this runs once per thread (Q8_KC / 4 <= THREADS), so = matches the q4 and soa128 down kernels
#else
                ssp[k] += gr_ssp4_released(r);   // CUDA <= 13.1 / HIP: the released order (see STRATA_GR_FAST_SSP_LOCKED)
#endif
                *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
            }
        }
    } else {
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        for (int i = t; i < Q8_KC / 4; i += THREADS) {
            const int col = kc * Q8_KC + 4 * i;
            float4 r = *reinterpret_cast<const float4*>(a.R + col);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = *reinterpret_cast<const float4*>(a.w_norm + col);
#if STRATA_GR_FAST_SSP_LOCKED
            ssp[k] += gr_ssp4_locked(r);   // locked FMA order: the strided loop keeps += so the accumulation stays explicit
#else
            ssp[k] += gr_ssp4_released(r);   // CUDA <= 13.1 / HIP: the released order (see STRATA_GR_FAST_SSP_LOCKED)
#endif
            *reinterpret_cast<float4*>(&xs[k][4 * i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
    }
    {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                w = q8_four(q[r][s], dq[r][s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    }
}
template <int T, int Layout, int G = 1, bool Stripe = true, bool Transpose = true>
__global__ void __launch_bounds__(Q32_THREADS) gr_up_q8_q32_kernel(GrMulti m, const float* __restrict__ part,
                                                           const float* __restrict__ ssg) {
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][Q32_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * Q32_COLS;
    constexpr int RPW8 = HC * Q32_COLS / Q32_WARPS;     // 8 rows per warp
    constexpr int NG = RPW8 / G;
    constexpr int NB = 1;
    float4 w[NB][G][Q8_UPS];
    float rvA[NB][G], wnA[NB][G], boA[NB][G], ipA[NB][G];
    bool applyA[NB][G];
    // G rows a warp are loaded together (weights, R, w_norm, bo, inj) before the first of them is computed and stored: the in-place
    // R_out store of one row otherwise ends the loads the compiler could issue for the next (G = 1 is the plain one-row loop).  (A
    // pipelined variant, STRATA_GR_Q32_PL, was removed in 0.2.13: no gain over G = 2.)
    // Every row's arithmetic is unchanged, so the outputs are bitwise the same.
    auto load_grp = [&](int qq0, int bf) {
#pragma unroll
        for (int gg = 0; gg < G; ++gg) {
            const int r = warp + (qq0 + gg) * Q32_WARPS;
            const int c = r / Q32_COLS, dd = r - c * Q32_COLS, i = c * N + d0 + dd;
            const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
#pragma unroll
            for (int s = 0; s < Q8_UPS; ++s) {   // lane: values 4 lane + 128 s (the third step: lanes 0-15)
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const uint8_t* blk = row + (v >> 5) * Q8B;
                    if constexpr(Layout>=4) {
                        uint32_t q;
                        float d;
                        plane29<Layout>(m.a[0].q8_up,i*(LR/32)+(v>>5),lane&7,q,d);
                        w[bf][gg][s] = q8_four(q,d);
                    } else w[bf][gg][s] = q8_four(word29<Layout>(blk,lane&7,(v>>5)&1),q8_half(q8_ld16(blk)));
                } else {
                    w[bf][gg][s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            rvA[bf][gg] = 0.0f; wnA[bf][gg] = 0.0f; boA[bf][gg] = 0.0f; ipA[bf][gg] = 0.0f;
            applyA[bf][gg] = false;
            if (!Stripe && lane < T) {
                const FusedGrArgs& a = m.a[lane];
                rvA[bf][gg] = a.R[i];
                wnA[bf][gg] = a.w_norm[i];
                applyA[bf][gg] = a.apply;
                if (applyA[bf][gg]) { boA[bf][gg] = a.bo_prev[d0 + dd]; ipA[bf][gg] = a.inj_prev[c]; }
            }
        }
    };
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += Q32_THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || (m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr))) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            lo[k][r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    __syncthreads();
#pragma unroll
    for (int sg = 0; sg < NG; ++sg) {
        const int bf = 0;
        load_grp(sg * G, 0);
#pragma unroll
        for (int gg = 0; gg < G; ++gg) {
            const int r = warp + (sg * G + gg) * Q32_WARPS;
            const int c = r / Q32_COLS, dd = r - c * Q32_COLS, i = c * N + d0 + dd;
            float rv = rvA[bf][gg];
            float mine = 0.0f;
            static_assert(!Transpose || (Stripe && T <= 8));
            constexpr int P = Transpose ? s26ts::pow2_ceil(T) : 1;
            float partial[P] = {};
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float acc = 0.0f;
#pragma unroll
                for (int s = 0; s < Q8_UPS; ++s) {
                    const int v = 4 * lane + 128 * s;
                    if (v < LR) {
                        const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                        acc = fmaf(w[bf][gg][s].x, x.x, acc); acc = fmaf(w[bf][gg][s].y, x.y, acc);
                        acc = fmaf(w[bf][gg][s].z, x.z, acc); acc = fmaf(w[bf][gg][s].w, x.w, acc);
                    }
                }
                if constexpr (Transpose) {
                    partial[k] = acc;
                } else {
                    acc = warp_sum(acc);
                    if (lane == k) mine = acc;
                }
            }
            if constexpr (Transpose) {
                // Reduce the T independent dots together, preserving their addition order.
                const int k = s26ts::tsum_token<P>(lane);
                const float v = s26ts::tsum<P>(partial, lane);
                if (k < T && lane == s26ts::tsum_lane<P>(k)) g[k][c][dd] = v;
            } else if constexpr (Stripe) {
                // Hand one dot product per stream and column to its owner.
                if (lane < T) g[lane][c][dd] = mine;
            } else if (lane < T) {
                if (applyA[bf][gg]) {
                    rv = fmaf(boA[bf][gg], 2.0f * sigmoidf_(ipA[bf][gg] / (float) HC), rv);
                    m.a[lane].R_out[i] = rv;
                }
                const float x = rv * wnA[bf][gg] * rsS[lane][c];
                g[lane][c][dd] = x * sigmoidf_(mine);
            }
        }
    }
    __syncthreads();
    float local = 0.0f;
    for (int i = t; i < T * Q32_COLS; i += Q32_THREADS) {
        const int k = i / Q32_COLS, col = i - k * Q32_COLS;
        float sum = 0.0f;
        if constexpr (Stripe) {
            // One wave handles adjacent columns of one token. All four
            // streams reuse the same previous block output.
            static_assert(T <= Q32_WARPS && Q32_COLS == 32);
            const FusedGrArgs& a = m.a[k];
            const float bo = a.apply ? a.bo_prev[d0 + col] : 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const int idx = c * N + d0 + col;
                float rv = a.R[idx];
                if (a.apply) {
                    rv = fmaf(bo, 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), rv);
                    a.R_out[idx] = rv;
                }
                const float val = rv * a.w_norm[idx] * rsS[k][c];
                float prod = val * sigmoidf_(g[k][c][col]);
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
                // Preserve the FP32 rounding formerly forced by the LDS store.
                // A contracted multiply-add changes the Q8_1 image.
                asm volatile("" : "+v"(prod));
#endif
                sum += prod;
            }
        } else {
#pragma unroll
            for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        }
        local = sum / (float) HC;
        m.a[k].mixed[d0 + col] = local;
    }
    if constexpr (!Stripe) __syncthreads();
    if (m.a[0].q8_mixed != nullptr && warp < T) {
        const float xi = Stripe ? local : m.a[warp].mixed[d0 + lane];
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + d0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}

template<int T>
static bool launch29(int mode,const FusedGrArgs* a,float* scratch,hipStream_t st) {
    GrMulti m{};
    m.T=T;
    for(int i=0;i<T;i++)m.a[i]=a[i];
    float* part=scratch;
    float* ssg=part+T*Q8_NKC*PR;
    constexpr int RPW=T==1?1:4;
    auto run=[&]<int Dn,int Up>() {
        gr_down_q8_fast_kernel<T,Dn,RPW><<<dim3(LR/(WARPS*RPW)+1,Q8_NKC),THREADS,0,st>>>(m,part,ssg);
        gr_up_q8_q32_kernel<T,Up><<<Q32_BLOCKS,Q32_THREADS,0,st>>>(m,part,ssg);
    };
    switch(mode) {
        case 0: run.template operator()<0,0>();break;
        case 1: run.template operator()<1,1>();break;
        case 2: run.template operator()<2,2>();break;
        case 3: run.template operator()<3,3>();break;
        case 4: run.template operator()<4,4>();break;
        case 5: run.template operator()<5,5>();break;
        case 6: run.template operator()<0,1>();break;
        case 7: run.template operator()<0,2>();break;
        case 8: run.template operator()<0,3>();break;
        case 9: run.template operator()<0,4>();break;
        case 10: run.template operator()<0,5>();break;
        case 11: run.template operator()<1,0>();break;
        case 12: run.template operator()<2,0>();break;
        case 13: run.template operator()<3,0>();break;
        case 14: run.template operator()<4,0>();break;
        case 15: run.template operator()<5,0>();break;

        default: return false;
    }
    return true;
}
bool dispatch29(int mode,const FusedGrArgs* a,int w,float* scratch,hipStream_t s) {
    switch(w) {
        case 1:return launch29<1>(mode,a,scratch,s);
        case 2:return launch29<2>(mode,a,scratch,s);
        case 3:return launch29<3>(mode,a,scratch,s);
        case 4:return launch29<4>(mode,a,scratch,s);
        case 5:return launch29<5>(mode,a,scratch,s);
        case 6:return launch29<6>(mode,a,scratch,s);
        case 7:return launch29<7>(mode,a,scratch,s);
        case 8:return launch29<8>(mode,a,scratch,s);

        default:return false;
    }
}
}
}
// Small operator test for the Flash-Next Q8_0 hyper-connection read on gfx1151.
// Use the pinned target's actual HIP libraries, arithmetic and dispatch routine.
#include <hip/hip_runtime.h>
#include "strata/kernels/fused_gr.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <memory>
#include <cstdint>
#include <vector>
#include <cstring>
#define CHECK(e) do{if(!(e)){fprintf(stderr,"%s line %d\n",#e,__LINE__);return 2;}}while(0)
#define GPU(e) CHECK((e)==hipSuccess)
using namespace strata::kernels;
constexpr int HostWidth=2560,S=4,H=HostWidth*S,R=320,L=16,W=8,B=H*R/32*34,J=S*H/32*34;
struct In { float r[H],p[HostWidth],prev[S];};
struct Out {
  float r[H],mixed[HostWidth],rs[S],inject[S];
  uint8_t q[HostWidth/32*36];
  uint32_t guard[24];
};
static uint32_t stream=778865;
static uint32_t next(){stream^=stream<<13;stream^=stream>>17;stream^=stream<<5;return stream;}
static float draw(){return (int(next()%2001)-1000)*0.0009765625f;}
int main(int argc,char**argv){
 CHECK(argc==4);
 const int mode=atoi(argv[3]);
 CHECK(mode>=0&&mode<16);
 const bool pack_down=(mode==4||mode==5||mode==14||mode==15);
 const bool pack_up=(mode==4||mode==5||mode==9||mode==10);
 bool ref=strcmp(argv[1],"record")==0;
 auto data=std::unique_ptr<FILE,decltype(&fclose)>(fopen(argv[2],ref?"wb":"rb"),fclose);
 CHECK(data);
 hipStream_t s;GPU(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
 std::vector<uint8_t> weights(L*(B*2+J));
 for (size_t j=0;j<weights.size();j+=34){
  auto scale=uint16_t(0x0900+(next()%0x1400));
  std::memcpy(&weights[j],&scale,2);
  for(int i=2;i<34;i++)weights[j+i]=uint8_t(next()%255-127);
 }
 auto plane=[&](uint8_t* mat){
  std::vector<uint8_t> v(B);
  for(int i=0;i<H*R/32;i++){
   std::memcpy(&v[32*i],mat+34*i+2,32);
   std::memcpy(&v[H*R+2*i],mat+34*i,2);
  }
  std::memcpy(mat,v.data(),v.size());
 };
 for(int l=0;l<L;l++){
  auto* base=weights.data()+l*(B*2+J);
  if(pack_down)plane(base);
  if(pack_up)plane(base+B);
 }
 std::vector<float> gains(H);for(auto&f:gains)f=0.8f+draw()*.2f;
 std::vector<In> in(L*W);for(auto&z:in){
  for(float&f:z.r)f=draw()*2.2f;
  for(float&f:z.p)f=draw()*0.22f;
  for(float&f:z.prev)f=draw();
 }
 uint8_t *d;In* di;Out* dout;float *dn,*scratch,*lo;
 GPU(hipMalloc(&d,weights.size()));GPU(hipMemcpy(d,weights.data(),weights.size(),hipMemcpyHostToDevice));
 GPU(hipMalloc(&di,sizeof(In)*in.size()));GPU(hipMemcpy(di,in.data(),sizeof(In)*in.size(),hipMemcpyHostToDevice));
 GPU(hipMalloc(&dout,sizeof(Out)*in.size()));GPU(hipMemset(dout,0x55,sizeof(Out)*in.size()));
 GPU(hipMalloc(&dn,H*4));GPU(hipMemcpy(dn,gains.data(),H*4,hipMemcpyHostToDevice));
 GPU(hipMalloc(&scratch,W*H*4));GPU(hipMalloc(&lo,W*R*4));
 std::vector<uint16_t> inj(L*S*H);
 for(auto& a:inj){float f=draw()*.004f;uint32_t u;std::memcpy(&u,&f,4);a=(uint16_t)(u>>16);}
 uint16_t* bf;GPU(hipMalloc(&bf,inj.size()*2));GPU(hipMemcpy(bf,inj.data(),inj.size()*2,hipMemcpyHostToDevice));
 FusedGrArgs a[L][W]{};
 for(int l=0;l<L;l++)for(int x=0;x<W;x++){
  auto &z=a[l][x];const int i=l*W+x;
  z.R=di[i].r;z.R_out=dout[i].r;z.apply=l!=0;
  z.bo_prev=di[i].p;z.inj_prev=di[i].prev;z.w_norm=dn;
  z.q8_down=d+l*(B+B+J);z.q8_up=z.q8_down+B;z.q8_inject=l+1<L?z.q8_up+B:nullptr;
  if(l%3==1){z.q8_inject=nullptr;z.w_inject=bf+l*S*H;}
  if(l%4==2)z.apply=x%2==0;
  if(!z.apply){z.inj_prev=nullptr;z.bo_prev=nullptr;}
  z.mixed=dout[i].mixed;z.rs=dout[i].rs;z.inject_out=dout[i].inject;
  z.q8_mixed=dout[i].q;z.lo=lo+x*R;
 }
 hipEvent_t t0,t1;GPU(hipEventCreate(&t0));GPU(hipEventCreate(&t1));
 auto run=[&](int w){
  for(int l=0;l<L;l++)if(!dispatch29(mode,a[l],w,scratch,s))return false;
  return true;
 };
 std::vector<Out> host(L*W),other(L*W);
 for(int width:{1,3,7,8,2,4,5,6}){
  GPU(hipMemsetAsync(dout,0x55,sizeof(Out)*in.size(),s));
  CHECK(run(width));GPU(hipStreamSynchronize(s));
  GPU(hipMemcpy(host.data(),dout,host.size()*sizeof(Out),hipMemcpyDeviceToHost));
  for(int l=0;l<L;l++)for(int x=0;x<W;x++){
   auto& v=host[l*W+x];for(auto k:v.guard)CHECK(k==0x55555555);
   if(x<width){
    float norm=0;
    for(float f:v.mixed){CHECK(std::isfinite(f));norm+=f*f;}
    CHECK(norm>0&&norm<1e6f);
    CHECK(v.rs[0]>0.f&&v.rs[0]<10.f);
    CHECK(std::count(v.q,v.q+sizeof(v.q),uint8_t(0x55))<HostWidth);
   }
  }
  if(ref){CHECK(fwrite(host.data(),sizeof(Out),host.size(),data.get())==host.size());}
  else{
   CHECK(fread(other.data(),sizeof(Out),other.size(),data.get())==other.size());
   if(std::memcmp(host.data(),other.data(),sizeof(Out)*other.size())){
    fprintf(stderr,"mismatch width %d\n",width);
    int prior=0;
    for(size_t layer=0;layer<host.size();++layer){
        for(size_t col=0;col<sizeof(Out);col+=4){
            uint32_t first,second;
            std::memcpy(&first, (uint8_t*)&other[layer]+col,4);
            std::memcpy(&second,(uint8_t*)&host[layer]+col,4);
            if(first!=second){
                if(prior<4) fprintf(stderr,"at %zu word %zu ref %08x vs %08x\n",layer,col/4,first,second);
                ++prior;
            }
        }
    }
    fprintf(stderr,"%d different words\n",prior);return 3;
   }
  }
  hipGraph_t graph; hipGraphExec_t exec;
  GPU(hipStreamBeginCapture(s,hipStreamCaptureModeThreadLocal));CHECK(run(width));
  GPU(hipStreamEndCapture(s,&graph));GPU(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
  for(int j=0;j<5;j++)GPU(hipGraphLaunch(exec,s));GPU(hipStreamSynchronize(s));
  constexpr int repeats=7;
  printf("%d",width);
  for(int round=0;round<5;round++){
   GPU(hipEventRecord(t0,s));
   for(int j=0;j<repeats;j++)GPU(hipGraphLaunch(exec,s));
   GPU(hipEventRecord(t1,s));GPU(hipEventSynchronize(t1));float dt;
   GPU(hipEventElapsedTime(&dt,t0,t1));
   printf(" %.4f",1000.f*dt/(repeats*L));
  }
  printf("\n");fflush(stdout);
  GPU(hipMemcpy(other.data(),dout,other.size()*sizeof(Out),hipMemcpyDeviceToHost));
  CHECK(!std::memcmp(host.data(),other.data(),sizeof(Out)*other.size()));
  GPU(hipGraphExecDestroy(exec));GPU(hipGraphDestroy(graph));
 }
 if(!ref)CHECK(fgetc(data.get())==EOF);
 return 0;
}
