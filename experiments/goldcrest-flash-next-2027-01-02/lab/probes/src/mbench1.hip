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
__global__ void mixer_combine_kernel(const float* __restrict__ x, const float* __restrict__ tmp,
                                     const float* __restrict__ mix_b, const float* __restrict__ g_eff,
                                     const float* __restrict__ dk_eff, float* __restrict__ R_out, int hc_dim,
                                     int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = mix_b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta;
}
template<int Group, bool Tile>
__global__ void flash_mixer(const float* __restrict__ x, const float* __restrict__ tmp,
        const float* __restrict__ b, const float* __restrict__ gate, const float* __restrict__ dk,
        float* __restrict__ out, int nt) {
    constexpr int width=10240, rank=128;
    const unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
    const int first=blockIdx.y*Group;
    const float* br=b+rank*j;
    float sum[Group]={};
#pragma unroll 4
    for(int r=0;r<rank;r+=4) {
        const auto w=*reinterpret_cast<const float4*>(br+r);
#pragma unroll
        for(int i=0;i<Group;i++) {
            const auto v=*reinterpret_cast<const float4*>(tmp+rank*(first+i)+r);
            sum[i]+=w.x*v.x;
            sum[i]+=w.y*v.y;
            sum[i]+=w.z*v.z;
            sum[i]+=w.w*v.w;
        }
    }
#pragma unroll
    for(int i=0;i<Group;i++) {
        if(first+i<nt) {
            const int off=(first+i)*width+j;
            const float xv=x[off];
            out[off]=xv+dk[j]*xv+gate[j]*sum[i];
        }
    }
}

template<int R,int C,int T>
__global__ void flash_mixer_tile(const float* __restrict__ x, const float* __restrict__ tmp,
        const float* __restrict__ b, const float* __restrict__ gate, const float* __restrict__ dk,
        float* __restrict__ out, int nt) {
    constexpr int width=10240, rank=128;
    const int tid=threadIdx.x;
    const int j=blockIdx.x*R+tid%R;
    const int first=blockIdx.y*T;
    const int t=first+tid/R;
    __shared__ float panel[R][rank+1];
#pragma unroll 4
    for(int k=tid;k<R*rank;k+=R*C)panel[k/rank][k%rank]=b[blockIdx.x*R*rank+k];
    __syncthreads();
    float sums[T/C]={};
#pragma unroll 16
    for(int r=0;r<rank;++r) {
        const float w=panel[tid%R][r];
#pragma unroll
        for(int i=0;i<T/C;++i) {
            sums[i]+=w*tmp[(t+C*i)*rank+r];
        }
    }
#pragma unroll
    for(int i=0;i<T/C;++i) {
        if(t+C*i<nt) {
            const int off=(t+C*i)*width+j;
            const float xv=x[off];
            out[off]=xv+dk[j]*xv+gate[j]*sums[i];
        }
    }
}

template<int Group>
__global__ void flash_mixer_transposed(const float* __restrict__ x, const float* __restrict__ tmp,
        const float* __restrict__ b, const float* __restrict__ gate, const float* __restrict__ dk,
        float* __restrict__ out, int nt) {
    constexpr int width=10240, rank=128;
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    const int first=blockIdx.y*Group;
    float sum[Group]={};
#pragma unroll 16
    for(int r=0;r<rank;r++) {
        float w=b[r*width+j];
#pragma unroll
        for(int i=0;i<Group;i++)sum[i]+=w*tmp[rank*(first+i)+r];
    }
#pragma unroll
    for(int i=0;i<Group;i++) {
        if(first+i<nt) {
            const int off=(first+i)*width+j;
            const float xv=x[off];
            out[off]=xv+dk[j]*xv+gate[j]*sum[i];
        }
    }
}
#define TGT(i,c,r,t) case i: flash_mixer_tile<r,c,t><<<dim3(W/r,(nt+t-1)/t),r*c>>>(x,tmp,b,gate,dk,out,nt);break
#define TV(i,g,r) case i: flash_mixer<g,false><<<dim3(W/r,(nt+g-1)/g),r>>>(x,tmp,b,gate,dk,out,nt);break
#define TT(i,g,r) case i: flash_mixer_transposed<g><<<dim3(W/r,(nt+g-1)/g),r>>>(x,tmp,bt,gate,dk,out,nt);break
int main(){
 float *bw,*tw;
 bw=random_mem(16*K*W,&tw);
 float *tmp=random_mem(8*K), *x=random_mem(8*W), *gate=random_mem(W), *dk=random_mem(W);
 float *out=random_mem(8*W);
 hipEvent_t start,stop;H(hipEventCreate(&start));H(hipEventCreate(&stop));
 for(int nt=1;nt<=8;nt++){
  vector<float> ref(nt*W),obs(nt*W);
  for(int i=0;i<16;++i){
   auto run=[&](int layer) {
     auto *b=bw+layer*W*K, *bt=tw+layer*W*K;
     switch(i) {
        case 0: mixer_combine_kernel<<<dim3(W/256,nt),256>>>(x,tmp,b,gate,dk,out,W,K);break;
        TV(1,1,128);TV(2,2,128);TV(3,4,128);TV(4,8,128);TV(5,2,64);TV(6,4,64);TV(7,8,64);
        TGT(8,4,32,4);TGT(9,8,32,8);TGT(10,4,32,8);TGT(11,8,16,8);
        TT(12,1,128);TT(13,2,128);TT(14,4,128);TT(15,8,128);
     }
   };
   run(0);H(hipMemcpy(obs.data(),out,nt*W*4,hipMemcpyDeviceToHost));
   if(!i)ref=obs;
   int count=0;float err=0;
   for(int j=0;j<nt*W;j++)if(memcmp(&obs[j],&ref[j],4)){count++;err=max(err,abs(obs[j]-ref[j]));}
   float times[7];
   for(float& t:times){
     H(hipEventRecord(start));for(int j=0;j<16;++j)run(j);H(hipEventRecord(stop));
     H(hipEventSynchronize(stop));H(hipEventElapsedTime(&t,start,stop));
   }
   sort(times,times+7);
   printf("%d %2d %.6f %.6f %.6f %d %.9g\n",nt,i,times[0],times[3],times[6],count,err);
  }
  fflush(stdout);
 }
}
