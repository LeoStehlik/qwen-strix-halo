// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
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
#include <hip/hip_runtime.h>
#include <random>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
__launch_bounds__(256, 1)
__global__ void route_multi(const float* __restrict__ logits, int32_t* __restrict__ ids,
                            float* __restrict__ weights, int n_tok) {
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * 512; ids += (size_t) tk * 10; weights += (size_t) tk * 10;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
template <int NT, bool AllowPartial = false>
__global__ void __launch_bounds__(NT) resident_plan_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                     int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                     long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                     uint32_t ring, volatile uint32_t* plan_err) {
    constexpr int NW = NT / 32;
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_excl[NT];
    __shared__ int32_t s_wsum[NW];
    __shared__ int s_bad;
    const int tid = threadIdx.x;
    if (tid == 0) s_bad = 0;
    __syncthreads();

    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if constexpr (!AllowPartial) {
            if (slot < 0) atomicOr(&s_bad, 1);
        }
    }
    __syncthreads();
    if constexpr (!AllowPartial) {
        if (s_bad) {
            if (tid == 0 && skip != nullptr) *skip = 0;
            if (tid == 0 && skip == nullptr) {   // #871: the all-resident graph has no host plan to fall back on
                pl[0] = 0; pl[1] = 0; pl[2] = 0;   // an empty plan: no expert runs on a stale pointer
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
            return;
        }
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    if (tid < n) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (tid < n && first_j == tid && slot >= 0);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    s_excl[tid] = pref - my_pack;
    if (lane == 31) {
        s_wsum[warp] = pref;
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (tid < n && (!AllowPartial || slot >= 0)) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < fj_warp) fj_tot += s_wsum[w];
        }
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int groups = 0, entries = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            groups += (s_wsum[w] & 0xffff);
            entries += (s_wsum[w] >> 16);
        }
        const int final_entries = AllowPartial ? entries : n;
        start[groups] = final_entries;
        start2[0] = final_entries;
        counts[0] = groups;
        counts[1] = final_entries;
        counts[2] = 0;
        if (skip != nullptr) {
            __threadfence();
            *skip = ring;
        }
    }
}

template<int Method, int Plan>
__launch_bounds__(256, 1)
__global__ void flash_route_plan(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
        int n_tok, const int32_t* __restrict__ res, const uint8_t* cache_base, const unsigned long long* slot_off,
        long long blob, int32_t* __restrict__ pl, long long capx, volatile uint32_t* plan_err) {
    const int tk = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = tk * 32 + lane;
    const int n = 10 * n_tok;
    __shared__ int chosen[80], flags[512], first[512], bad;
    if (tid == 0) bad = 0;
    if constexpr (Plan == 1) {
        flags[tid] = flags[tid + 256] = 0;
        first[tid] = first[tid + 256] = 80;
    }
    if (tk < n_tok) {
        logits += (size_t) tk * 512;
        float values[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
        float maximum = -INFINITY;
#pragma unroll
        for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
        maximum = warp_max(maximum);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            values[i] = expf(values[i] - maximum);
            sum += values[i];
        }
        const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            values[i] *= reciprocal;
            if (__isnanf(values[i])) values[i] = -FLT_MAX;
        }
        float selected = 0.0f, selected_sum = 0.0f;
        int idx = -1;
        for (int rank = 0; rank < 10; ++rank) {
            float best = values[0];
            int expert = lane;
            if constexpr (Method == 0 || Method == 1) {
#pragma unroll
                for (int i = 1; i < 16; ++i) {
                    if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
                }
#pragma unroll
                for (int mask = 16; mask; mask >>= 1) {
                    const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
                    const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
                    if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
                }
            } else {
                if constexpr (Method == 2 || Method == 3) {
#pragma unroll
                    for (int i = 1; i < 16; ++i) best = fmaxf(best, values[i]);
                } else {
                    float t[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) t[i] = fmaxf(values[2*i], values[2*i+1]);
                    float x = fmaxf(fmaxf(t[0], t[1]), fmaxf(t[2], t[3]));
                    float y = fmaxf(fmaxf(t[4], t[5]), fmaxf(t[6], t[7]));
                    best = fmaxf(x, y);
                }
                best = warp_max(best);
                if constexpr (Method == 2 || Method == 4) {
                    expert = 512;
#pragma unroll
                    for (int i = 15; i >= 0; --i) if (values[i] == best) expert = lane + i * 32;
                } else {
                    unsigned bits = 0;
#pragma unroll
                    for (int i = 0; i < 16; ++i) if (values[i] == best) bits |= 1u << i;
                    expert = bits ? lane + (__ffs(bits) - 1) * 32 : 512;
                }
#pragma unroll
                for (int mask = 16; mask; mask >>= 1)
                    expert = min(expert, __shfl_xor_sync(0xffffffffu, expert, mask, 32));
            }
            if ((expert & 31) == lane) selected_sum += best;
            if constexpr (Method == 0) {
                if ((expert & 31) == lane) values[expert / 32] = -INFINITY;
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    if (expert == lane + i * 32) values[i] = -INFINITY;
            }
            if (rank == lane) { selected = best; idx = expert; }
        }
        selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
        const float inverse_selected_sum = 1.0f / selected_sum;
        if (lane < 10) {
            const int pos = tk * 10 + lane;
            weights[pos] = selected * inverse_selected_sum;
            chosen[pos] = ids[pos] = idx;
        }
    }
    __syncthreads();
    int slot = -1, start_at = tid, rank = 0, count = 0;
    int expert = -1;
    if (tid < n) {
        expert = chosen[tid];
        slot = res[expert];
        if (slot < 0) atomicOr(&bad, 1);
        if constexpr (Plan == 1) {
            atomicOr(&flags[expert], 1 << (tid / 10));
            atomicMin(&first[expert], tid);
        } else if constexpr (Plan == 2) {
#pragma unroll
            for (int i = 0; i < 80; ++i) {
                if (i < n && chosen[i] == expert) { count++; rank += i < tid; start_at = min(start_at, i); }
            }
        } else {
            for (int i = 0; i < n; ++i) {
                if (chosen[i] == expert) { count++; rank += i < tid; start_at = min(start_at, i); }
            }
        }
    }
    __syncthreads();
    if (bad) {
        if (tid == 0 && plan_err) { *plan_err = 1; __threadfence_system(); }
        return;
    }
    if constexpr (Plan == 1) {
        if (tid < n) {
            start_at = first[expert];
            count = __popc(flags[expert]);
            rank = __popc(flags[expert] & ((1 << (tid / 10)) - 1));
        }
    }

    const bool is_first = tid < n && start_at == tid;
    int pack = is_first ? ((count << 16) | 1) : 0;
    int pref = pack;
    __shared__ int before[96], wave[3];
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    if(tid < 96) before[tid] = pref - pack;
    if (lane == 31 && tk < 3) wave[tk] = pref;
    __syncthreads();
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    long long off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    auto* ptr = (unsigned long long*)(pl + off);
    if (tid < n) {
        int prefix = before[start_at];
        if (start_at >= 32) prefix += wave[0];
        if (start_at >= 64) prefix += wave[1];
        const int group = prefix & 0xffff, entry = prefix >> 16;
        if (is_first) {
            ptr[group] = (unsigned long long)(cache_base + (slot_off ? (size_t)slot_off[slot] : (size_t)slot * blob));
            start[group] = entry;
        }
        dst[entry + rank] = tid;
        tok[entry + rank] = tid / 10;
    }
    if (tid == 0) {
        int groups = (wave[0] + wave[1] + wave[2]) & 0xffff;
        start[groups] = n;
        pl[off + 4 * capx] = n;
        pl[0] = groups; pl[1] = n; pl[2] = 0;
    }
}
} }
using namespace strata::kernels;
static void check(hipError_t err) {
    if (err != hipSuccess) { std::fprintf(stderr,"%s\n", hipGetErrorString(err)); exit(1); }
}
template<class T> T* device(size_t count) {
    T* p = nullptr;
    check(hipMalloc((void**)&p,count*sizeof(T)));
    return p;
}
constexpr int space=4096, methods=6;
int main() {
    float* logits=device<float>(8*512);
    int* plan=device<int>(space);
    auto* off=device<unsigned long long>(512);
    auto* res=device<int>(512);
    auto* ids=plan+3020;
    auto* weights=(float*)(plan+3200);
    auto* err=(uint32_t*)(plan+4000);
    auto* base=(const uint8_t*)device<char>(65536);
    int hres[512];
    unsigned long long hoff[512];
    for(int e=0;e<512;e++){hres[e]=(e*17+4)%512;hoff[e]=e*32;}
    check(hipMemcpy(off,hoff,sizeof hoff,hipMemcpyHostToDevice));
    std::mt19937 rng(4011);
    std::normal_distribution<float> dist(0,6);
    float h[8*512];
    int ref[space], now[space];
    hipEvent_t one,two; check(hipEventCreate(&one)); check(hipEventCreate(&two));
    constexpr int variants=methods*3;
    int bad[9][variants+1]{};
    for(int w=1;w<=8;w++){
        int cap=80;
        const unsigned long long* offset=off;
        auto launch=[&](int variant){
            if(variant==0) {
                route_multi<<<1,dim3(32,8)>>>(logits,ids,weights,w);
                resident_plan_kernel<128,false><<<1,128>>>(ids,10*w,10,res,512,base,offset,64,plan,cap,nullptr,0,err);
            } else switch(variant){
                case 1: flash_route_plan<0,0><<<1,dim3(32,8)>>>(logits,ids,weights,w,res,base,offset,64,plan,cap,err); break;
                case 2: flash_route_plan<1,0><<<1,dim3(32,8)>>>(logits,ids,weights,w,res,base,offset,64,plan,cap,err); break;
                case 3: flash_route_plan<2,0><<<1,dim3(32,8)>>>(logits,ids,weights,w,res,base,offset,64,plan,cap,err); break;
                case 4: flash_route_plan<3,0><<<1,dim3(32,8)>>>(logits,ids,weights,w,res,base,offset,64,plan,cap,err); break;
                case 5: flash_route_plan<4,0><<<1,dim3(32,8)>>>(logits,ids,weights,w,res,base,offset,64,plan,cap,err); break;
                case 6: flash_route_plan<5,0><<<1,dim3(32,8)>>>(logits,ids,weights,w,res,base,offset,64,plan,cap,err); break;
                case 7: flash_route_plan<0,1><<<1,dim3(32,8)>>>(logits,ids,weights,w,res,base,offset,64,plan,cap,err); break;
                case 8: flash_route_plan<1,1><<<1,dim3(32,8)>>>(logits,ids,weights,w,res,base,offset,64,plan,cap,err); break;
                case 9: flash_route_plan<2,1><<<1,dim3(32,8)>>>(logits,ids,weights,w,res,base,offset,64,plan,cap,err); break;
                case 10: flash_route_plan<3,1><<<1,dim3(32,8)>>>(logits,ids,weights,w,res,base,offset,64,plan,cap,err); break;
                case 11: flash_route_plan<4,1><<<1,dim3(32,8)>>>(logits,ids,weights,w,res,base,offset,64,plan,cap,err); break;
                case 12: flash_route_plan<5,1><<<1,dim3(32,8)>>>(logits,ids,weights,w,res,base,offset,64,plan,cap,err); break;
                case 13: flash_route_plan<0,2><<<1,dim3(32,8)>>>(logits,ids,weights,w,res,base,offset,64,plan,cap,err); break;
                case 14: flash_route_plan<1,2><<<1,dim3(32,8)>>>(logits,ids,weights,w,res,base,offset,64,plan,cap,err); break;
                case 15: flash_route_plan<2,2><<<1,dim3(32,8)>>>(logits,ids,weights,w,res,base,offset,64,plan,cap,err); break;
                case 16: flash_route_plan<3,2><<<1,dim3(32,8)>>>(logits,ids,weights,w,res,base,offset,64,plan,cap,err); break;
                case 17: flash_route_plan<4,2><<<1,dim3(32,8)>>>(logits,ids,weights,w,res,base,offset,64,plan,cap,err); break;
                case 18: flash_route_plan<5,2><<<1,dim3(32,8)>>>(logits,ids,weights,w,res,base,offset,64,plan,cap,err); break;
            }
        };
        for(int p=0;p<120;p++){
            offset=(p&1)?off:nullptr;
            cap=(p&2)?80:160;
            for(int i=0;i<8*512;i++) {
                float x=dist(rng);
                switch(p%12) {
                    case 0:x=0;break;
                    case 1:x=roundf(x);break;
                    case 2:x=i/32%16;break;
                    case 3:x=(i%32==29)?1:-120;break;
                    case 4:x=p<12?NAN:(i%512==5?INFINITY:x);break;
                    case 5:if(i%512>=2)x=-INFINITY;break;
                    case 6:x=(i%512==11?NAN:x);break;
                    case 7:x*=.00001f;break;
                    case 8:x=(i%2)?-.001f:1;break;
                    case 9:x/=2;break;
                    case 10:if(i%512==5)x=40;break;
                    default:break;
                }
                h[i]=x;
            }
            if(p%24==0)hres[5]=-1;
            check(hipMemcpy(res,hres,sizeof hres,hipMemcpyHostToDevice));
            hres[5]=(5*17+4)%512;
            check(hipMemcpy(logits,h,sizeof h,hipMemcpyHostToDevice));
            for(int v=0;v<=variants;v++){
                check(hipMemset(plan,0,space*sizeof(int)));
                launch(v);
                check(hipMemcpy(v?now:ref,plan,space*sizeof(int),hipMemcpyDeviceToHost));
                if(v&&memcmp(now,ref,sizeof ref)){
                    if(++bad[w][v]==1){
                        for(int i=0;i<space;i++)if(ref[i]!=now[i]){
                            std::fprintf(stderr,"DIFF width %d case %d variant %d entry %d ref=%08x got=%08x\n",w,p,v,i,ref[i],now[i]);
                            break;
                        }
                    }
                }
            }
        }
        for(int r=0;r<2;r++)for(int j=0;j<=variants;j++){
            int v=r?variants-j:j;
            for(int k=0;k<8;k++)launch(v);
            float timing[5];
            const int count=96;
            for(int k=0;k<5;k++){
                check(hipEventRecord(one,nullptr));
                for(int rep=0;rep<count;rep++)launch(v);
                check(hipEventRecord(two,nullptr));
                check(hipEventSynchronize(two));
                check(hipEventElapsedTime(timing+k,one,two));
                timing[k]*=1000.f/count;
            }
            std::printf("%d %d %d %d %d",w,120,r,v,bad[w][v]);
            for(auto t:timing)std::printf(" %.5f",t);
            std::puts("");std::fflush(stdout);
        }
    }
}
