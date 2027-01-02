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
template <int MAX_T = 8, bool EXACT_T = false>
__device__ __forceinline__ void gdn_ab_body(const int bx, const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                          const uint16_t* __restrict__ wb,
                                                          const float* __restrict__ dt,
                                                          const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                          float* __restrict__ beta, int n, int h_v, int T, int fast = 0) {
    const int row = bx * 2 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
#ifdef STRATA_Q4_OPT   // qwen4-opt: the q4_lite width (2048, eight passes), the same FMAs in the same order as the loop below
    if (STRATA_GDN_AB_Q4W(fast) && n == 2048) {
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            const int j = lane + 32 * jj;
            const uint4 wv = __ldg(w4 + j);
            const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
            const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
            const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (!EXACT_T && t >= T) break;
                const float* xt = x + (size_t) t * n;
                const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
                const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
                float a = acc[t];
                a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                acc[t] = a;
            }
        }
    } else
#endif
    if (fast != 0 && n == 2560) {
        // BW-DENSE (STRATA_SMALL_UNR bit 1): the same ten passes (j = lane + 32 jj, all < n / 8 = 320) with a constant trip count, so the
        // compiler can issue the weight and activation loads of several passes before the first FMA chain; the same FMAs in the same
        // order (pass ascending, token inside): bitwise the loop below.
#pragma unroll
        for (int jj = 0; jj < 10; ++jj) {
            const int j = lane + 32 * jj;
            const uint4 wv = __ldg(w4 + j);
            const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
            const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
            const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (!EXACT_T && t >= T) break;
                const float* xt = x + (size_t) t * n;
                const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
                const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
                float a = acc[t];
                a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                acc[t] = a;
            }
        }
    } else
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
        const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (!EXACT_T && t >= T) break;
            const float* xt = x + (size_t) t * n;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
            float a = acc[t];
            a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
            a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
            a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
            a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
            acc[t] = a;
        }
    }
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (!EXACT_T && t >= T) break;
        float a = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane != 0) continue;
        if (is_beta) {
            beta[(size_t) t * h_v + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) t * h_v + r] = sp * ssm_a[r];
        }
    }
}

template <int MAX_T = 8, bool EXACT_T = false>
__global__ void __launch_bounds__(64) gdn_ab_multi_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                          const uint16_t* __restrict__ wb,
                                                          const float* __restrict__ dt,
                                                          const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                          float* __restrict__ beta, int n, int h_v, int T, int fast) {
    gdn_ab_body<MAX_T, EXACT_T>(blockIdx.x, x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T, fast);
}
template<int W, int T, int TM, bool INTERLEAVE, int N = 2048, int H = 32>
__global__ void __launch_bounds__(32*W) halo_ab_narrow(const float* __restrict__ x, const uint16_t* __restrict__ wa,
        const uint16_t* __restrict__ wb, const float* __restrict__ dt, const float* __restrict__ ssm_a,
        float* __restrict__ gate, float* __restrict__ beta) {
    constexpr int Tiles=(T+TM-1)/TM;
    const int idx=blockIdx.x*W+threadIdx.x/32,lane=threadIdx.x&31;
    const int i=INTERLEAVE?idx/Tiles:idx%(2*H);
    const int r=i%H,t0=(INTERLEAVE?idx%Tiles:idx/(2*H))*TM;
    const auto* w=reinterpret_cast<const uint4*>((i>=H?wb:wa)+r*N);
    float acc[TM]={};
#pragma unroll
    for(int j=0;j<N/256;++j){
        const int col=lane+j*32;
        const uint4 v=w[col];
        const float wt[8]={__uint_as_float(v.x<<16),__uint_as_float(v.x&0xffff0000u),
                           __uint_as_float(v.y<<16),__uint_as_float(v.y&0xffff0000u),
                           __uint_as_float(v.z<<16),__uint_as_float(v.z&0xffff0000u),
                           __uint_as_float(v.w<<16),__uint_as_float(v.w&0xffff0000u)};
#pragma unroll
        for(int p=0;p<TM;++p) {
            const int tok=min(t0+p,T-1);
            const auto* xs=reinterpret_cast<const float4*>(x+tok*N+col*8);
            const float4 a=xs[0],b=xs[1];
            float y=acc[p];
            y=fmaf(wt[0],a.x,y);y=fmaf(wt[1],a.y,y);
            y=fmaf(wt[2],a.z,y);y=fmaf(wt[3],a.w,y);
            y=fmaf(wt[4],b.x,y);y=fmaf(wt[5],b.y,y);
            y=fmaf(wt[6],b.z,y);y=fmaf(wt[7],b.w,y);
            acc[p]=y;
        }
    }
#pragma unroll
    for(int p=0;p<TM;++p){
        float a=acc[p];
#pragma unroll
        for(int k=16;k;k>>=1)a+=__shfl_xor(a,k);
        if(!lane&&t0+p<T){
            if(i>=H)beta[(t0+p)*H+r]=1.0f/(1.0f+__expf(-a));
            else{
                const float v=a+dt[r];
                const float sp=v>20.0f?v:log1pf(__expf(v));
                gate[(t0+p)*H+r]=sp*ssm_a[r];
            }
        }
    }
}
template<int W,int TM,bool Interleaved, int N = 2048, int H = 32>
static inline void halo_ab_narrow_launch(const float* x,const uint16_t* wa,const uint16_t* wb,const float* dt,const float* ssm_a,
                                         float* gate,float* beta,int t,hipStream_t st) {
#define GC_AB_CASE(T) case T: halo_ab_narrow<W,T,TM,Interleaved,N,H><<<2*H*((T+TM-1)/TM)/W,W*32,0,st>>>(x,wa,wb,dt,ssm_a,gate,beta);break;
    switch(t) {
        GC_AB_CASE(1) GC_AB_CASE(2) GC_AB_CASE(3) GC_AB_CASE(4)
        GC_AB_CASE(5) GC_AB_CASE(6) GC_AB_CASE(7) GC_AB_CASE(8)
    }
#undef GC_AB_CASE
}
static uint16_t* randbf(int n) {
 uint16_t* d;H(hipMalloc(&d,n*2));
 vector<uint16_t>w(n);
 for(auto& x:w){float v=uniform_real_distribution<float>(-.15f,.15f)(gen);uint32_t t;memcpy(&t,&v,4);x=t>>16;}
 H(hipMemcpy(d,w.data(),n*2,hipMemcpyHostToDevice));return d;
}
int main(){
 constexpr int N=2560,HN=48,L=48;
 auto *A=randbf(N*HN*L), *B=randbf(N*HN*L);
 float *xs=random_mem(8*N*L), *dt=random_mem(HN), *ssm=random_mem(HN);
 float *gate=random_mem(8*HN), *beta=random_mem(8*HN);
 int failed=0;
 hipEvent_t start,stop;H(hipEventCreate(&start));H(hipEventCreate(&stop));
 for(int nt=1;nt<=8;++nt){
  auto run=[&](int layer,int mode){
   auto *wa=A+N*HN*layer,*wb=B+N*HN*layer;
   auto *x=xs+N*8*layer;
   switch(mode){
    case 0:
    case 1:
      switch(nt){
       case 1:gdn_ab_multi_kernel<1,true><<<HN,64>>>(x,wa,wb,dt,ssm,gate,beta,N,HN,nt,mode);break;
case 2:gdn_ab_multi_kernel<2,true><<<HN,64>>>(x,wa,wb,dt,ssm,gate,beta,N,HN,nt,mode);break;
case 3:gdn_ab_multi_kernel<3,true><<<HN,64>>>(x,wa,wb,dt,ssm,gate,beta,N,HN,nt,mode);break;
case 4:gdn_ab_multi_kernel<4,true><<<HN,64>>>(x,wa,wb,dt,ssm,gate,beta,N,HN,nt,mode);break;
case 5:gdn_ab_multi_kernel<5,true><<<HN,64>>>(x,wa,wb,dt,ssm,gate,beta,N,HN,nt,mode);break;
case 6:gdn_ab_multi_kernel<6,true><<<HN,64>>>(x,wa,wb,dt,ssm,gate,beta,N,HN,nt,mode);break;
case 7:gdn_ab_multi_kernel<7,true><<<HN,64>>>(x,wa,wb,dt,ssm,gate,beta,N,HN,nt,mode);break;
case 8:gdn_ab_multi_kernel<8,true><<<HN,64>>>(x,wa,wb,dt,ssm,gate,beta,N,HN,nt,mode);break;
      }
      break;
    case 2: halo_ab_narrow_launch<1,1,0,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 3: halo_ab_narrow_launch<2,1,0,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 4: halo_ab_narrow_launch<4,1,0,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 5: halo_ab_narrow_launch<8,1,0,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 6: halo_ab_narrow_launch<1,1,1,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 7: halo_ab_narrow_launch<2,1,1,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 8: halo_ab_narrow_launch<4,1,1,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 9: halo_ab_narrow_launch<8,1,1,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 10: halo_ab_narrow_launch<1,2,0,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 11: halo_ab_narrow_launch<2,2,0,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 12: halo_ab_narrow_launch<4,2,0,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 13: halo_ab_narrow_launch<8,2,0,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 14: halo_ab_narrow_launch<1,2,1,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 15: halo_ab_narrow_launch<2,2,1,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 16: halo_ab_narrow_launch<4,2,1,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 17: halo_ab_narrow_launch<8,2,1,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 18: halo_ab_narrow_launch<1,4,0,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 19: halo_ab_narrow_launch<2,4,0,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 20: halo_ab_narrow_launch<4,4,0,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 21: halo_ab_narrow_launch<8,4,0,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 22: halo_ab_narrow_launch<1,4,1,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 23: halo_ab_narrow_launch<2,4,1,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 24: halo_ab_narrow_launch<4,4,1,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
case 25: halo_ab_narrow_launch<8,4,1,N,HN>(x,wa,wb,dt,ssm,gate,beta,nt,nullptr);break;
   }
  };
  auto copy=[&](){
   vector<float> out(nt*HN*2);
   H(hipMemcpy(out.data(),gate,nt*HN*4,hipMemcpyDeviceToHost));
   H(hipMemcpy(out.data()+nt*HN,beta,nt*HN*4,hipMemcpyDeviceToHost));
   return out;
  };
  for(int rev=0;rev<2;++rev){
   int id=rev?9:0;
   run(id,0);auto ref=copy();
   for(int z=0;z<26;++z){
    int i=rev?25-z:z;
    H(hipMemset(gate,255,nt*HN*4));H(hipMemset(beta,255,nt*HN*4));
    run(id,i);auto obs=copy();int count=0;
    for(int j=0;j<nt*HN*2;++j)if(memcmp(&obs[j],&ref[j],4))++count;
    failed+=count;
    float times[3];
    for(float& t:times){
     H(hipEventRecord(start));for(int j=0;j<L;++j)run(j,i);H(hipEventRecord(stop));
     H(hipEventSynchronize(stop));H(hipEventElapsedTime(&t,start,stop));t*=1000.f/L;
    }
    printf("%d 1 %d %d %d %.4f %.4f %.4f\n",nt,rev,i,count,times[0],times[1],times[2]);
   }
  }
  fflush(stdout);
 }
 return failed?2:0;
}
