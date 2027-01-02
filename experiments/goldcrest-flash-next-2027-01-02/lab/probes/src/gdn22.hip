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
constexpr int S=128;
__device__ __forceinline__ void gdn_conv_l2_body(const int bx, const int by, float* hist, const float* __restrict__ qkv,
                                                              const float* __restrict__ w, float* __restrict__ h,
                                                              int C, int qk_heads, float eps, int t_begin, bool commit) {
    __shared__ float part[S / 32];
    const int t = t_begin + by;
    const int c = bx * S + threadIdx.x;
    // the window of token t: [hist0, hist1, hist2, x_0, ..., x_t], its last four entries
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = t + j;          // index into [hist(3) | x...]
        win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    const float v0 = win[0], v1 = win[1], v2 = win[2], x = qkv[(size_t) t * C + c];
    if (commit) {
        hist[c * 3] = v1;
        hist[c * 3 + 1] = v2;
        hist[c * 3 + 2] = x;
    }
    float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = sum / (1.0f + __expf(-sum));
    if ((int) bx < qk_heads) {
        float sq = y * y;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

__global__ void __launch_bounds__(S) gdn_conv_l2_multi_kernel(float* hist, const float* __restrict__ qkv,
                                                              const float* __restrict__ w, float* __restrict__ h,
                                                              int C, int qk_heads, float eps, int t_begin, bool commit) {
    gdn_conv_l2_body(blockIdx.x, blockIdx.y, hist, qkv, w, h, C, qk_heads, eps, t_begin, commit);
}

struct HaloConvolution {
    float val[8][3][128];
    float sum[8][2][4];
};
template<bool Tree, bool Round, bool StoreFull>
__device__ __forceinline__ void halo_filter_history(
        HaloConvolution& u, float* __restrict__ hbuf,
        const float* __restrict__ hist, const float* __restrict__ qkv,
        const float* __restrict__ weight, int T, float eps, const int32_t* __restrict__ parent) {
    constexpr int DIM=128, C=10240, K=2048;
    const int row=threadIdx.x/DIM, col=threadIdx.x%DIM, head=blockIdx.x;
    const int qh=STRATA_GDN_QH(head,16,48);
    const int c=(row==2?2*K+head*DIM:row*K+qh*DIM)+col;
    if (row<3) {
        const float4 weights=*reinterpret_cast<const float4*>(weight+4*c);
        float a=hist[3*c],b=hist[3*c+1],d=hist[3*c+2];
#pragma unroll 1
        for (int t=0;t<T;++t) {
            const float x=qkv[C*t+c];
            if constexpr(Tree){
                const int p1=parent[t],p2=p1<0?-1:parent[p1],p3=p2<0?-1:parent[p2];
                a=p3>=0?qkv[C*p3+c]:hist[3*c+(p2>=0?2:p1>=0?1:0)];
                b=p2>=0?qkv[C*p2+c]:hist[3*c+(p1>=0?2:1)];
                d=p1>=0?qkv[C*p1+c]:hist[3*c+2];
            }
            const float dot=a*weights.x+b*weights.y+d*weights.z+x*weights.w;
            const float y=dot/(1.f+__expf(-dot));
            u.val[t][row][col]=y;
            if(row<2){
                float e=y*y;
                if constexpr(Round) asm volatile("" : "+v"(e));
#pragma unroll
                for(int s=16;s;s>>=1)e+=__shfl_xor(e,s);
                if(!(col&31))u.sum[t][row][col/32]=e;
            }else if constexpr(StoreFull) hbuf[t*C+c]=y;
            if constexpr(!Tree){a=b;b=d;d=x;}
        }
    }
    __syncthreads();
#if defined(STRATA_GDN_PAIR_GROUPED)
    const bool owner=(head&1)==0;
#else
    const bool owner=head<16;
#endif
    const int r=row%2, h=r*K+qh*DIM+col;
    for(int t=row/2;t<T;t+=2) {
        const auto* p=u.sum[t][r];
        const float v=u.val[t][r][col]*rsqrtf(p[0]+p[1]+p[2]+p[3]+eps);
        u.val[t][r][col]=v;
        if(owner&&(StoreFull||r==1)) hbuf[t*C+h]=v;
    }
}

// One workgroup per value head handles a whole straight speculative window.
// Save the FP32 corrections before scaling the outputs, so commit can replay
// exactly the accepted prefix. The four partial sums stay in row order.
template<int Mode, bool Round, bool Early, bool StoreFull, bool Fast>
__global__ void __launch_bounds__(512) halo_linear_combined_verify(
        float* __restrict__ bank, float* __restrict__ hbuf,
        const float* __restrict__ gate, const float* __restrict__ beta,
        float* __restrict__ y, int T, float* __restrict__ saved,
        const float* __restrict__ z, const float* __restrict__ gamma, float eps, TreeGdnQ81* __restrict__ xq, HaloHistory* __restrict__ history, int limit,
        const float* __restrict__ hist, const float* __restrict__ qkv,
        const float* __restrict__ weight, const int32_t* __restrict__ parent) {
    constexpr int HV=48, DIM=128, V=6144;
    const int tid=threadIdx.x, head=blockIdx.x;
    const int row=tid/DIM, col=tid%DIM, offset=head*DIM+col;
    __shared__ float kv[4][DIM], out[4][DIM];
    __shared__ float held[8][DIM], sums[8][4];
    float st[32];
    __shared__ HaloConvolution cv;
    if constexpr(Early) halo_filter_history<false,Round,StoreFull>(cv,hbuf,hist,qkv,weight,T,eps,parent);
    halo_read_history<Mode>(st,bank,history,limit);
    if constexpr(!Early) halo_filter_history<false,Round,StoreFull>(cv,hbuf,hist,qkv,weight,T,eps,parent);
    __syncthreads();
    for (int t=0; t<T; ++t) {
        const auto* keys=cv.val[t][1];
        const auto* queries=cv.val[t][0];
        if constexpr(!Fast) __syncthreads();
        float kbuf[32],qbuf[32];
        if constexpr(Fast) {
#pragma unroll
            for(int j=0;j<32;++j){kbuf[j]=keys[row*32+j];qbuf[j]=queries[row*32+j];}
        }
        const float g=__expf(gate[t*HV+head]), b=beta[t*HV+head];
        const float val=cv.val[t][2][col];
        float dot=0.f;
#pragma unroll
        for (int r=0; r<32; ++r) dot=fmaf(st[r],(Fast?kbuf[r]:keys[row*32+r]),dot);
        kv[row][col]=dot;
        __syncthreads();
        const float key_dot=kv[0][col]+kv[1][col]+kv[2][col]+kv[3][col];
        const float dx=(val-g*key_dot)*b;
        if (!row) saved[t*V+offset]=dx;
        float o=0.f;
#pragma unroll
        for (int r=0; r<32; ++r) {
            st[r]=fmaf(g,st[r],(Fast?kbuf[r]:keys[row*32+r])*dx);
            o=fmaf(st[r],(Fast?qbuf[r]:queries[row*32+r]),o);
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

}
using namespace strata::kernels;
#define HIP(x) do {auto e_=(x);if(e_!=hipSuccess){fprintf(stderr,"HIP %s at %d\n",hipGetErrorString(e_),__LINE__);return 1;}}while(0)
constexpr int D=128, H=kHistoryHeads, V=H*D, C=V+4096, L=24, B=H*D*D, X=V*8;
struct In {float qkv[C*8], hist[3*C], weight[4*C], h[8*C], gate[8*H], beta[8*H], z[X], gamma[D];};
struct Out {float y[X], delta[X];TreeGdnQ81 xq[X/32];};
int main(){
    std::mt19937 rng(114411);
    auto gen=[&](){return float(int(rng()%200001)-100000)*0.000001f;};
    std::vector<In> in(L);
    std::vector<float> states(L*B),buf(B),first(B);
    for(auto& x:states)x=gen();
    for(auto& a:in) {
        for(auto& x:a.h)x=gen();
        for(auto& x:a.qkv)x=gen()*4.f;
        for(auto& x:a.hist)x=gen()*4.f;
        for(auto& x:a.weight)x=gen()*5.f;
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
    Out ref{},got{}; In base{},cur{};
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
                if(m<=2)gdn_conv_l2_multi_kernel<<<dim3(C/128,w),128>>>(u->hist,u->qkv,u->weight,u->h,C,32,1.e-6f,0,false);
                switch(m){
                    case 0:halo_linear_history_verify<1><<<H,512>>>(ARGS);break;
                    TRY(1,0,2,true);TRY(2,2,2,true);
                    case 3:halo_linear_combined_verify<1,false,false,true,false><<<H,512>>>(ARGS,u->hist,u->qkv,u->weight,nullptr);break;
                    case 4:halo_linear_combined_verify<1,false,false,true,true><<<H,512>>>(ARGS,u->hist,u->qkv,u->weight,nullptr);break;
                    case 5:halo_linear_combined_verify<1,false,true,true,false><<<H,512>>>(ARGS,u->hist,u->qkv,u->weight,nullptr);break;
                    case 6:halo_linear_combined_verify<1,false,true,true,true><<<H,512>>>(ARGS,u->hist,u->qkv,u->weight,nullptr);break;
                    case 7:halo_linear_combined_verify<1,true,false,true,false><<<H,512>>>(ARGS,u->hist,u->qkv,u->weight,nullptr);break;
                    case 8:halo_linear_combined_verify<1,true,false,true,true><<<H,512>>>(ARGS,u->hist,u->qkv,u->weight,nullptr);break;
                    case 9:halo_linear_combined_verify<1,true,true,true,false><<<H,512>>>(ARGS,u->hist,u->qkv,u->weight,nullptr);break;
                    case 10:halo_linear_combined_verify<1,true,true,true,true><<<H,512>>>(ARGS,u->hist,u->qkv,u->weight,nullptr);break;
                    case 11:halo_linear_combined_verify<2,false,false,true,false><<<H,512>>>(ARGS,u->hist,u->qkv,u->weight,nullptr);break;
                    case 12:halo_linear_combined_verify<2,false,false,true,true><<<H,512>>>(ARGS,u->hist,u->qkv,u->weight,nullptr);break;
                    case 13:halo_linear_combined_verify<2,false,true,true,false><<<H,512>>>(ARGS,u->hist,u->qkv,u->weight,nullptr);break;
                    case 14:halo_linear_combined_verify<2,false,true,true,true><<<H,512>>>(ARGS,u->hist,u->qkv,u->weight,nullptr);break;
                    case 15:halo_linear_combined_verify<2,true,false,true,false><<<H,512>>>(ARGS,u->hist,u->qkv,u->weight,nullptr);break;
                    case 16:halo_linear_combined_verify<2,true,false,true,true><<<H,512>>>(ARGS,u->hist,u->qkv,u->weight,nullptr);break;
                    case 17:halo_linear_combined_verify<2,true,true,true,false><<<H,512>>>(ARGS,u->hist,u->qkv,u->weight,nullptr);break;
                    case 18:halo_linear_combined_verify<2,true,true,true,true><<<H,512>>>(ARGS,u->hist,u->qkv,u->weight,nullptr);break;
                }
            };
            HIP(hipMemcpy(bank,states.data(),B*sizeof(float),hipMemcpyHostToDevice));
            HIP(hipMemcpy(history,rec.data(),sizeof(HaloHistory)*H,hipMemcpyHostToDevice));
            HIP(hipMemset(result,0x7f,sizeof(Out)));HIP(hipMemset(x->h,0x7f,C*8*4));
            run(0);HIP(hipGetLastError());
            HIP(hipMemcpy(buf.data(),bank,B*sizeof(float),hipMemcpyDeviceToHost));
            HIP(hipMemcpy(&got,result,sizeof(got),hipMemcpyDeviceToHost));
            HIP(hipMemcpy(&cur,x,sizeof(In),hipMemcpyDeviceToHost));
            if(!m&&!p){ref=got;first=buf;base=cur;}
            const int same=!memcmp(base.h,cur.h,C*w*4)&&!memcmp(&got,&ref,sizeof(got))&&!memcmp(first.data(),buf.data(),B*sizeof(float));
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
