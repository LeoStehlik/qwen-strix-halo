#include <hip/hip_runtime.h>
#include "strata/kernels/gdn_pairing.hpp"
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <random>
namespace strata::kernels {
inline constexpr int kHistoryHeads=48;
struct alignas(64) HaloHistory {
    int count;
    float decay[15];
    float key[15][128];
    float change[15][128];
};

struct TreeGdnQ81 { half2 ds; int8_t qs[32]; };

__device__ __forceinline__ void tree_q8_1_store(TreeGdnQ81* xq, size_t idx, float xi) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));
    const int8_t q = q8_1_quant(xi, d, amax);
    xq[idx / 32].qs[idx % 32] = q;
    if (idx % 32 == 0) xq[idx / 32].ds = q8_1_ds(d, sum);
}

template<int Mode>
__device__ __forceinline__ void halo_read_history(
        float (&st)[32], float* __restrict__ bank,
        HaloHistory* __restrict__ history, int limit) {
    const int tid=threadIdx.x, row=tid/128, col=tid%128, head=blockIdx.x;
    const int off=head*128+col;
    auto& p=history[head];
    const int n=p.count;
    if (n<0 || n>15) __builtin_trap();
#pragma unroll
    for(int r=0;r<32;++r)st[r]=bank[(row*32+r)*(kHistoryHeads*128)+off];
    __shared__ float pk[Mode==0?15:1][128];
    if constexpr(Mode==0){
        for(int i=tid;i<n*128;i+=512)pk[i/128][i%128]=p.key[i/128][i%128];
    }
    __syncthreads();
    int r0=row*32;
    if constexpr(Mode==2) r0=__builtin_amdgcn_readfirstlane(r0);
#pragma unroll 1
    for(int j=0;j<n;++j) {
        const float g=p.decay[j], dx=p.change[j][col];
#pragma unroll
        for(int r=0;r<32;++r) {
            const float key=Mode==0?pk[j][r0+r]:p.key[j][r0+r];
            st[r]=fmaf(g,st[r],key*dx);
        }
    }
    if(n>=limit){
#pragma unroll
        for(int r=0;r<32;++r)bank[(row*32+r)*(kHistoryHeads*128)+off]=st[r];
        if(!tid)p.count=0;
    }
}

template<int Mode>
__global__ void __launch_bounds__(512) halo_linear_history_verify(
        float* __restrict__ bank, const float* __restrict__ hbuf,
        const float* __restrict__ gate, const float* __restrict__ beta,
        float* __restrict__ y, int T, float* __restrict__ saved,
        const float* __restrict__ z, const float* __restrict__ gamma, float eps, TreeGdnQ81* __restrict__ xq, HaloHistory* __restrict__ history, int limit) {
    constexpr int HV=kHistoryHeads, HK=16, DIM=128, V=HV*DIM, K=HK*DIM, C=2*K+V;
    const int tid=threadIdx.x, head=blockIdx.x;
    const int row=tid/DIM, col=tid%DIM, offset=head*DIM+col;
    const int qh=STRATA_GDN_QH(head,HK,HV);
    __shared__ float keys[DIM], queries[DIM], kv[4][DIM], out[4][DIM];
    __shared__ float held[8][DIM], sums[8][4];
    float st[32];
    halo_read_history<Mode>(st,bank,history,limit);
    for (int t=0; t<T; ++t) {
        const auto* ht=hbuf+t*C;
        if (!row) {
            keys[col]=ht[K+qh*DIM+col];
            queries[col]=ht[qh*DIM+col];
        }
        __syncthreads();
        const float g=__expf(gate[t*HV+head]), b=beta[t*HV+head];
        const float val=ht[2*K+offset];
        float dot=0.f;
#pragma unroll
        for (int r=0; r<32; ++r) dot=fmaf(st[r],keys[row*32+r],dot);
        kv[row][col]=dot;
        __syncthreads();
        const float key_dot=kv[0][col]+kv[1][col]+kv[2][col]+kv[3][col];
        const float dx=(val-g*key_dot)*b;
        if (!row) saved[t*V+offset]=dx;
        float o=0.f;
#pragma unroll
        for (int r=0; r<32; ++r) {
            st[r]=fmaf(g,st[r],keys[row*32+r]*dx);
            o=fmaf(st[r],queries[row*32+r],o);
        }
        out[row][col]=o;
        __syncthreads();
        if (!row) held[t][col]=(out[0][col]+out[1][col]+out[2][col]+out[3][col])*rsqrtf(128.f);
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        float e=held[t][col]*held[t][col];
        // Round the square before the first butterfly, as in the split kernel.
        asm volatile("" : "+v"(e));
#pragma unroll
        for (int k=16; k; k>>=1) e+=__shfl_xor(e,k);
        if (!(col&31)) sums[t][col/32]=e;
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        const int i=t*V+offset;
        const float* n=sums[t];
        const float norm=rsqrtf((n[0]+n[1]+n[2]+n[3])*(1.f/128)+eps);
        const float val=held[t][col]*norm*gamma[col]*(1.f/(1.f+__expf(-z[i])));
        y[i]=val;
        tree_q8_1_store(xq,i,val);
    }
}
template<int M, int Read, bool Pre, int Part>
__global__ void __launch_bounds__(512) update(
        float* __restrict__ bank, const float* __restrict__ hbuf,
        const float* __restrict__ gate, const float* __restrict__ beta,
        float* __restrict__ y, int T, float* __restrict__ saved,
        const float* __restrict__ z, const float* __restrict__ gamma, float eps, TreeGdnQ81* __restrict__ xq,
        HaloHistory* __restrict__ history, int limit) {
    constexpr int HV=kHistoryHeads, HK=16, DIM=128, V=HV*DIM, K=HK*DIM, C=2*K+V;
    const int tid=threadIdx.x, head=blockIdx.x;
    const int row=tid/DIM, col=tid%DIM, offset=head*DIM+col;
    const int qh=STRATA_GDN_QH(head,HK,HV);
    __shared__ float keys[M==1?8:1][M==1?DIM:1], queries[M==1?8:1][M==1?DIM:1], kv[4][DIM], out[4][DIM];
    __shared__ float held[8][DIM], sums[8][4];
    if constexpr(M==1){
        for(int i=tid;i<T*128;i+=512) {
            keys[i/128][i%128]=hbuf[(i/128)*C+K+qh*DIM+(i%128)];
            queries[i/128][i%128]=hbuf[(i/128)*C+qh*DIM+(i%128)];
        }
    }
    float st[32];
    halo_read_history<Read>(st,bank,history,limit);
    const int rk=(M==2 ? row*32 : __builtin_amdgcn_readfirstlane(row*32));
    for (int t=0; t<T; ++t) {
        const auto* ht=hbuf+t*C;
        const float* key=M==1?keys[t]+rk:ht+K+qh*DIM+rk;
        const float* query=M==1?queries[t]+rk:ht+qh*DIM+rk;
        const float g=__expf(gate[t*HV+head]), b=beta[t*HV+head];
        const float val=ht[2*K+offset];
        float dot=0.f;
        float kh[Pre?32:1],qhf[Pre?32:1];
        if constexpr(Pre) {
#pragma unroll
            for(int r=0;r<32;++r){kh[r]=key[r]; qhf[r]=query[r];}
        }
#pragma unroll
        for (int r=0; r<32; ++r) dot=fmaf(st[r],Pre?kh[r]:key[r],dot);
        kv[row][col]=dot;
        __syncthreads();
        const float key_dot=kv[0][col]+kv[1][col]+kv[2][col]+kv[3][col];
        const float dx=(val-g*key_dot)*b;
        if (!row) saved[t*V+offset]=dx;
        float o=0.f;
#pragma unroll
        for (int r=0; r<32; ++r) {
            st[r]=fmaf(g,st[r],(Pre?kh[r]:key[r])*dx);
            o=fmaf(st[r],Pre?qhf[r]:query[r],o);
        }
        out[row][col]=o;
        __syncthreads();
        if (!row) held[t][col]=(out[0][col]+out[1][col]+out[2][col]+out[3][col])*rsqrtf(128.f);
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        float e=held[t][col]*held[t][col];
        asm volatile("" : "+v"(e));
#pragma unroll
        for (int k=16; k; k>>=1) e+=__shfl_xor(e,k);
        if (!(col&31)) sums[t][col/32]=e;
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        const int i=t*V+offset;
        const float* n=sums[t];
        const float norm=rsqrtf((n[0]+n[1]+n[2]+n[3])*(1.f/128)+eps);
        const float val=held[t][col]*norm*gamma[col]*(1.f/(1.f+__expf(-z[i])));
        y[i]=val;
        tree_q8_1_store(xq,i,val);
    }
}
template<int M, int Read, bool Pre, int Part>
__global__ void __launch_bounds__(512) alt(
        float* __restrict__ bank, const float* __restrict__ hbuf,
        const float* __restrict__ gate, const float* __restrict__ beta,
        float* __restrict__ y, int T, float* __restrict__ saved,
        const float* __restrict__ z, const float* __restrict__ gamma, float eps, TreeGdnQ81* __restrict__ xq,
        HaloHistory* __restrict__ history, int limit) {
    constexpr int HV=kHistoryHeads, HK=16, DIM=128, V=HV*DIM, K=HK*DIM, C=2*K+V;
    const int tid=threadIdx.x, head=blockIdx.x;
    const int row=tid/DIM, col=tid%DIM, offset=head*DIM+col;
    const int qh=STRATA_GDN_QH(head,HK,HV);
    const int lane=tid%32, wave=tid/32;
    const int sub=Part==1?lane/8:lane%4;
    const int slice=wave*8+(Part==1?lane%8:lane/4);
    const int kbase=sub*32;
    const int origin=Part==1?lane%8:lane-lane%4;
    const int delta=Part==1?8:1;
    const int at=head*128+slice;
    auto& p=history[head];
    const int n=p.count;
    if(n<0||n>15) __builtin_trap();
    __shared__ float held[8][DIM], sums[8][4];
    __shared__ float keys[M==1?8:1][M==1?DIM:1], queries[M==1?8:1][M==1?DIM:1];
    if constexpr(M==1){
        for(int i=tid;i<T*128;i+=512) {
            keys[i/128][i%128]=hbuf[(i/128)*C+K+qh*DIM+(i%128)];
            queries[i/128][i%128]=hbuf[(i/128)*C+qh*DIM+(i%128)];
        }
    }
    float st[32];
#pragma unroll
    for(int r=0;r<32;++r) st[r]=bank[(kbase+r)*V+at];
    __shared__ float pk[Read==0?15:1][128];
    if constexpr(Read==0){
        for(int i=tid;i<n*128;i+=512)pk[i/128][i%128]=p.key[i/128][i%128];
    }
    __syncthreads();
#pragma unroll 1
    for(int j=0;j<n;++j){
        const float g=p.decay[j], dx=p.change[j][slice];
#pragma unroll
        for(int r=0;r<32;++r) {
            const float key=Read==0?pk[j][kbase+r]:p.key[j][kbase+r];
            st[r]=fmaf(g,st[r],key*dx);
        }
    }
    if(n>=limit){
#pragma unroll
        for(int r=0;r<32;++r)bank[(kbase+r)*V+at]=st[r];
        if(!tid)p.count=0;
    }
    for (int t=0; t<T; ++t) {
        const auto* ht=hbuf+t*C;
        const float* key=M==1?keys[t]+kbase:ht+K+qh*DIM+kbase;
        const float* query=M==1?queries[t]+kbase:ht+qh*DIM+kbase;
        const float g=__expf(gate[t*HV+head]), b=beta[t*HV+head];
        const float val=ht[2*K+at];
        float dot=0.f;
        float kh[Pre?32:1],qhf[Pre?32:1];
        if constexpr(Pre) {
#pragma unroll
            for(int r=0;r<32;++r){kh[r]=key[r]; qhf[r]=query[r];}
        }
#pragma unroll
        for (int r=0; r<32; ++r) dot=fmaf(st[r],Pre?kh[r]:key[r],dot);
        auto reduce=[&](float v) {return __shfl(v,origin)+__shfl(v,origin+delta)+__shfl(v,origin+2*delta)+__shfl(v,origin+3*delta);};
        const float dx=(val-g*reduce(dot))*b;
        if(!sub)saved[t*V+at]=dx;
        float o=0.f;
#pragma unroll
        for(int r=0;r<32;++r){
            st[r]=fmaf(g,st[r],(Pre?kh[r]:key[r])*dx);
            o=fmaf(st[r],Pre?qhf[r]:query[r],o);
        }
        const float y1=reduce(o);
        if (!sub) held[t][slice]=y1*rsqrtf(128.f);
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        float e=held[t][col]*held[t][col];
        asm volatile("" : "+v"(e));
#pragma unroll
        for (int k=16; k; k>>=1) e+=__shfl_xor(e,k);
        if (!(col&31)) sums[t][col/32]=e;
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        const int i=t*V+offset;
        const float* n=sums[t];
        const float norm=rsqrtf((n[0]+n[1]+n[2]+n[3])*(1.f/128)+eps);
        const float val=held[t][col]*norm*gamma[col]*(1.f/(1.f+__expf(-z[i])));
        y[i]=val;
        tree_q8_1_store(xq,i,val);
    }
}

}
using namespace strata::kernels;
#define HIP(x) do {auto e_=(x);if(e_!=hipSuccess){fprintf(stderr,"HIP %s at %d\n",hipGetErrorString(e_),__LINE__);return 1;}}while(0)
constexpr int D=128, H=kHistoryHeads, V=H*D, C=V+4096, L=24, B=H*D*D, X=V*8;
struct In {float h[8*C], gate[8*H], beta[8*H], z[X], gamma[D];};
struct Out {float y[X], delta[X];TreeGdnQ81 xq[X/32];};
int main(){
    std::mt19937 rng(114411);
    auto gen=[&](){return float(int(rng()%200001)-100000)*0.000001f;};
    std::vector<In> in(L);
    std::vector<float> states(L*B),buf(B),first(B);
    for(auto& x:states)x=gen();
    for(auto& a:in) {
        for(auto& x:a.h)x=gen();
        for(auto& x:a.gate)x=gen()*4-.5f;
        for(auto& x:a.beta)x=gen()*4+.45f;
        for(auto& x:a.z)x=gen()*18;
        for(auto& x:a.gamma)x=gen()*4+.99f;
    }
    std::vector<HaloHistory> rec(L*H);
    for(auto& r:rec) {
        for(auto& x:r.decay)x=.62f+gen()*3;
        for(auto& w:r.key)for(auto& x:w)x=gen();
        for(auto& w:r.change)for(auto& x:w)x=gen();
    }
    float* bank;
    HaloHistory* history;
    In* x;
    Out* result;
    HIP(hipMalloc((void**)&x,sizeof(In)*L));
    HIP(hipMalloc((void**)&result,sizeof(Out)*L));
    HIP(hipMalloc((void**)&bank,sizeof(float)*B*L));
    HIP(hipMalloc((void**)&history,sizeof(HaloHistory)*L*H));
    HIP(hipMemcpy(x,in.data(),sizeof(In)*L,hipMemcpyHostToDevice));
    hipEvent_t a,b;HIP(hipEventCreate(&a));HIP(hipEventCreate(&b));
    Out ref{},got{};
    constexpr int Modes=19;
    int bad=0;
    for(int w:{1,2,3,4,5,6,7,8})for(int count:{0,3,7,9,15}){
        for(auto& r:rec)r.count=count;
        for(int p=0;p<2;++p)for(int j=0;j<Modes;++j){
            int m=p?Modes-1-j:j;
            auto run=[&](int i){
                auto* u=x+i;
                auto* v=result+i;
#define ARGS bank+B*i, u->h,u->gate,u->beta,v->y,w,v->delta,u->z,u->gamma,1.e-6f,v->xq,history+H*i,8
#define TRY(n,k,r,p) case n: update<k,r,p,1><<<H,512>>>(ARGS);break
                switch(m){
                    case 0:halo_linear_history_verify<1><<<H,512>>>(ARGS);break;
                    TRY(1,0,2,true);TRY(2,2,2,true);
                    case 3:alt<0,0,false,1><<<H,512>>>(ARGS);break;
                    case 4:alt<0,0,false,2><<<H,512>>>(ARGS);break;
                    case 5:alt<0,0,true,1><<<H,512>>>(ARGS);break;
                    case 6:alt<0,0,true,2><<<H,512>>>(ARGS);break;
                    case 7:alt<0,1,false,1><<<H,512>>>(ARGS);break;
                    case 8:alt<0,1,false,2><<<H,512>>>(ARGS);break;
                    case 9:alt<0,1,true,1><<<H,512>>>(ARGS);break;
                    case 10:alt<0,1,true,2><<<H,512>>>(ARGS);break;
                    case 11:alt<1,0,false,1><<<H,512>>>(ARGS);break;
                    case 12:alt<1,0,false,2><<<H,512>>>(ARGS);break;
                    case 13:alt<1,0,true,1><<<H,512>>>(ARGS);break;
                    case 14:alt<1,0,true,2><<<H,512>>>(ARGS);break;
                    case 15:alt<1,1,false,1><<<H,512>>>(ARGS);break;
                    case 16:alt<1,1,false,2><<<H,512>>>(ARGS);break;
                    case 17:alt<1,1,true,1><<<H,512>>>(ARGS);break;
                    case 18:alt<1,1,true,2><<<H,512>>>(ARGS);break;
                }
            };
            HIP(hipMemcpy(bank,states.data(),B*sizeof(float),hipMemcpyHostToDevice));
            HIP(hipMemcpy(history,rec.data(),sizeof(HaloHistory)*H,hipMemcpyHostToDevice));
            HIP(hipMemset(result,0x7f,sizeof(Out)));
            run(0);HIP(hipGetLastError());
            HIP(hipMemcpy(buf.data(),bank,B*sizeof(float),hipMemcpyDeviceToHost));
            HIP(hipMemcpy(&got,result,sizeof(got),hipMemcpyDeviceToHost));
            if(!m&&!p){ref=got;first=buf;}
            const int same=!memcmp(&got,&ref,sizeof(got))&&!memcmp(first.data(),buf.data(),B*sizeof(float));
            bad+=!same;
            float ms[3];
            for(int t=0;t<3;++t){
                HIP(hipMemcpyAsync(bank,states.data(),states.size()*sizeof(float),hipMemcpyHostToDevice));
                HIP(hipMemcpyAsync(history,rec.data(),sizeof(HaloHistory)*L*H,hipMemcpyHostToDevice));
                HIP(hipEventRecord(a));
                for(int i=0;i<L;++i)run(i);
                HIP(hipEventRecord(b));HIP(hipEventSynchronize(b));
                HIP(hipEventElapsedTime(ms+t,a,b));
            }
            printf("%d %d %d %d %d %.4f %.4f %.4f\n",w,count,p,m,1-same,ms[0]*1000/L,ms[1]*1000/L,ms[2]*1000/L);
        }
        fflush(stdout);
    }
    return bad?2:0;
}
