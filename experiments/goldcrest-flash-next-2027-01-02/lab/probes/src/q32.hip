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
#include "strata/kernels/dp4a.hpp"
#include "s26_tsum.cuh"
#include <hip/hip_fp16.h>
#include <cmath>

using namespace strata::kernels;
constexpr int WARPS=4,WARP=32;
struct Q81Block {half2 ds; int8_t qs[32];};
static_assert(sizeof(Q81Block)==36);
#define STRATA_Q8P_LOAD(p) __builtin_nontemporal_load(p)
__device__ __forceinline__ float warp_sum(float x){return s26ts::tplain<16>(x);}
using Vec32=int __attribute__((ext_vector_type(2)));
template<int NCOLS, bool TS = false>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q8_0_packed_kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl,
                                          const Q81Block* __restrict__ x, float* __restrict__ y,
                                          int n_in, int n_out, int row_step) {
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 32;
    const int kqs = 2 * (tid % 4);
    __shared__ float partial[2][WARPS - 1][NCOLS][WARP];
    int buf = 0;
    for (int row = int(blockIdx.x); row < n_out; row += row_step, buf ^= 1) {
        float tmp[NCOLS] = {};
        for (int kbx = tid / 4; kbx < nb; kbx += 2 * WARPS * WARP / 8) {
            const std::size_t block = std::size_t(row) * nb + kbx;
            const int* p = reinterpret_cast<const int*>(qs + block * 32) + kqs;
            const int v0 = STRATA_Q8P_LOAD(p);
            const int v1 = STRATA_Q8P_LOAD(p + 1);
            const float d0 = dpl[block];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * nb + kbx;
                const int* u = reinterpret_cast<const int*>(xb->qs);
                int sumi = 0;
                sumi = STRATA_DP4A(v0, u[kqs], sumi);
                sumi = STRATA_DP4A(v1, u[kqs + 1], sumi);
                const float d1 = __low2float(xb->ds);
                tmp[j] += d0 * d1 * float(sumi);
            }
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) partial[buf][threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
        __syncthreads();
        if (TS && threadIdx.y == 0) {   // S26 STRATA_TSUM=1: one transposed butterfly, bitwise the same sums
            constexpr int P = s26ts::pow2_ceil(NCOLS);
            float v[P];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                v[j] = tmp[j];
            }
#pragma unroll
            for (int j = NCOLS; j < P; ++j) v[j] = 0.0f;
            const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
            const int j = s26ts::tsum_token<P>(int(threadIdx.x));
            if (int(threadIdx.x) == s26ts::tsum_lane<P>(j) && j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
        } else if (threadIdx.y == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                tmp[j] = warp_sum(tmp[j]);
                if (threadIdx.x == 0) y[std::size_t(j) * n_out + row] = tmp[j];
            }
        }
    }
}

// Target the width-2560 matrices only. A single wave can do the four
// partial dot products in order, preserving both the FP32 additions
// from each lane and the final transpose.
template<int NCOLS, int W, bool STREAM, bool VECTOR, bool Grouped>
__global__ void __launch_bounds__(128) q32_round(
    const int8_t* __restrict__ qs, const half* __restrict__ dpl,
    const Q81Block* __restrict__ x, float* __restrict__ y, int n_out) {
    constexpr int NB=80, P=s26ts::pow2_ceil(NCOLS), C=4/W;
    static_assert(W==1 || W==2 || W==4);
    const int lane=int(threadIdx.x)%32, wave=int(threadIdx.x)/32, off=lane%4;
    int buf=0;
    __shared__ float partial[2][4][NCOLS][32];
    for (int row = int(blockIdx.x)*(4/W) + wave/W; row < n_out; row += int(gridDim.x)*(4/W), buf ^= 1) {
        float tmp[C][NCOLS]={};
#pragma unroll
        for (int i=0; i<C*3; ++i) {
            const int z=Grouped? i/3 : i%C, u=Grouped? i%3 : i/C;
            const int q=(wave%W)*C+z;
            const int b=(4*u + q)*8 + lane/4;
            if (u==2 && q>=2) continue;
            const int at=row*NB + b;
            const Vec32* pv=reinterpret_cast<const Vec32*>(qs)+at*4+off;
            Vec32 v;
            if constexpr(VECTOR) v=STREAM ? __builtin_nontemporal_load(pv) : *pv;
            else {
                const int* ptr=reinterpret_cast<const int*>(pv);
                v.x=STREAM ? __builtin_nontemporal_load(ptr) : ptr[0];
                v.y=STREAM ? __builtin_nontemporal_load(ptr+1) : ptr[1];
            }
            const float scale=dpl[at];
#pragma unroll
            for(int j=0;j<NCOLS;++j) {
                const auto& src=x[j*NB+b];
                auto p=reinterpret_cast<const int*>(src.qs)+2*off;
                int m=STRATA_DP4A(v.x,p[0],0);
                m=STRATA_DP4A(v.y,p[1],m);
                tmp[z][j]+=scale*__low2float(src.ds)*float(m);
            }
        }
        // Each two-wave pair publishes both sets of contributions from its
        // second wave. In the 4-wave version each of the last three sends one.
        if constexpr(W>1) {
            if(wave%W>0) {
#pragma unroll
                for(int z=0;z<C;++z)
#pragma unroll
                    for(int j=0;j<NCOLS;++j)
                        partial[buf][wave/W*C+(wave%W-1)*C+z][j][lane]=tmp[z][j];
            }
            __syncthreads();
        }
        if(wave%W==0) {
            float v[P]={};
#pragma unroll
            for(int j=0;j<NCOLS;++j) {
                float a=tmp[0][j];
#pragma unroll
                for(int z=1;z<C;++z) a+=tmp[z][j];
#pragma unroll
                for(int z=0;z<4-C;++z) a+=partial[buf][wave/W*C+z][j][lane];
                v[j]=a;
            }
            float sum=s26ts::tsum<P>(v,lane);
            int k=s26ts::tsum_token<P>(lane);
            if(k<NCOLS && lane==s26ts::tsum_lane<P>(k)) y[k*n_out+row]=sum;
        }
    }
}
template<class T>
T* device32(const vector<T>& values) {
    T* p;
    H(hipMalloc(&p, values.size()*sizeof(T)));
    H(hipMemcpy(p,values.data(),values.size()*sizeof(T),hipMemcpyHostToDevice));
    return p;
}
constexpr int layers32=6;
template<int T>
void q32launch(int rows,const int8_t* v,const half* d,const Q81Block* x,float* y,int mode) {
    dim3 threads(32,4);
    int l=640;
    if(mode==1 || mode==5 || mode==9 || mode==14) l=320;
    if(mode==2 || mode==6 || mode==10 || mode==15) l=1280;
    if(mode==3) l=rows;
    if(mode<=3) {
        native_q8_0_packed_kernel<T,true><<<l,threads>>>(v,d,x,y,2560,rows,l);
        return;
    }
#define R(W,S,V,A) q32_round<T,W,S,V,A><<<l,128>>>(v,d,x,y,rows); break
    switch(mode) {
        case 4: case 5: case 6: R(4,true,true,false);
        case 7: R(4,true,false,false);
        case 8: case 9: case 10: R(2,true,true,false);
        case 11: R(2,true,true,true);
        case 12: R(2,false,true,true);
        case 13: case 14: case 15: R(1,true,true,false);
        case 16: R(1,true,true,true);
        case 17: R(1,false,true,false);
        case 18: R(1,true,false,false);
        default: abort();
    }
#undef R
}
int main(){
    int failed=0;
    mt19937 gen(20270102);
    hipEvent_t start,stop;
    H(hipEventCreate(&start));H(hipEventCreate(&stop));
    vector<Q81Block> x(8*80*layers32);
    auto scale=[&](){return __float2half(uniform_real_distribution<float>(0.0001f,0.038f)(gen));};
    for(auto& q:x){
        q.ds=__halves2half2(scale(),scale());
        for(auto& w:q.qs)w=int(gen()%255)-127;
    }
    auto* a=device32(x);
    for(int rows: {6144,10240,12288}) {
        int n=layers32*rows*80;
        vector<int8_t> v(n*32);
        vector<half> d(n);
        for(auto& q:v)q=int(gen()%256)-128;
        for(auto& q:d)q=scale();
        auto* pv=device32(v);auto* pd=device32(d);
        float* y;H(hipMalloc(&y,rows*8*sizeof(float)));
        for(int t=1;t<=8;++t) {
            auto launch=[&](int layer,int mode) {
                auto* w=pv+layer*rows*2560;
                auto* m=pd+layer*rows*80;
                auto* z=a+layer*8*80;
#define CALL(T) case T:q32launch<T>(rows,w,m,z,y,mode);break
                switch(t){CALL(1);CALL(2);CALL(3);CALL(4);CALL(5);CALL(6);CALL(7);CALL(8);}
#undef CALL
            };
            auto save=[&](){
                vector<float> out(t*rows);
                H(hipMemcpy(out.data(),y,out.size()*4,hipMemcpyDeviceToHost));
                return out;
            };
            for(int rev=0;rev<2;++rev) {
                int id=rev?layers32-1:0;
                launch(id,0);auto ref=save();
                for(int z=0;z<19;++z) {
                    int m=rev?18-z:z;
                    H(hipMemset(y,255,rows*8*4));
                    launch(id,m);auto obs=save();
                    int err=0;
                    for(size_t r=0;r<obs.size();++r)
                        if(!isfinite(ref[r])||memcmp(&obs[r],&ref[r],4))++err;
                    failed+=err;
                    float times[3];
                    for(auto& sample:times){
                        H(hipEventRecord(start));
                        for(int j=0;j<3*layers32;++j)launch(j%layers32,m);
                        H(hipEventRecord(stop));H(hipEventSynchronize(stop));
                        H(hipEventElapsedTime(&sample,start,stop));sample*=1000.f/(3*layers32);
                    }
                    printf("%d %d %d %d %d %.4f %.4f %.4f\n",t,rows,rev,m,err,times[0],times[1],times[2]);
                }
            }
            fflush(stdout);
        }
        H(hipFree(pv));H(hipFree(pd));H(hipFree(y));
    }
    H(hipFree(a));H(hipEventDestroy(start));H(hipEventDestroy(stop));
    return failed?2:0;
}
