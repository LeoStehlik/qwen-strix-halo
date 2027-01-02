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
__device__ __forceinline__ float warp_sum_f(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
    return __shfl(v, 0);
}
__global__ void lora_proj_a_f32_kernel(const float* __restrict__ x, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) sum += xr[k] * ar[k];
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}
__global__ void lora_proj_b_add_kernel(const float* __restrict__ tmp, const float* __restrict__ b_eff,
                                       float* __restrict__ y, int y_ld, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = b_eff + (size_t) o * (size_t) rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
    y[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
}
__device__ __forceinline__ float flash_lora_sum(float v) {
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    return v;
}

template<int In, int T, int F, bool Share>
__global__ void __launch_bounds__(256) flash_lora_a(
        const float* __restrict__ x, int ld, const float* __restrict__ a,
        float* __restrict__ tmp, int rank, int nt) {
    const int row=blockIdx.x, first=T*blockIdx.y, tid=threadIdx.x;
    const auto* w=a+row*In;
    float sum[T]={};
    int src[T];
#pragma unroll
    for(int j=0;j<T;j++)src[j]=T==1?first:min(first+j,nt-1);
#pragma unroll F
    for(int k=tid;k<In;k+=256) {
        float v=w[k];
#pragma unroll
        for(int j=0;j<T;j++)sum[j]+=x[src[j]*ld+k]*v;
    }
    __shared__ float part[T][8];
    const int lane=tid%32, wave=tid/32;
#pragma unroll
    for(int j=0;j<T;j++){
        float p=flash_lora_sum(sum[j]);
        if(!lane)part[j][wave]=p;
    }
    __syncthreads();
    if constexpr(Share){
        if(tid<T*8) {
            float p=part[tid/8][tid%8];
            p+=__shfl_xor(p,4);p+=__shfl_xor(p,2);p+=__shfl_xor(p,1);
            const int pos=first+tid/8;
            if(tid%8==0&&pos<nt)tmp[pos*rank+row]=p;
        }
    }else if(wave<T) {
        float p=flash_lora_sum(lane<8?part[wave][lane]:0.0f);
        if(!lane&&first+wave<nt)tmp[(first+wave)*rank+row]=p;
    }
}

template<int NT,int T,int Layout>
__global__ void __launch_bounds__(NT) flash_lora_b(
        const float* __restrict__ x, const float* __restrict__ b, float* __restrict__ y,
        int ld, int n, int nt) {
    int row=NT*blockIdx.x+threadIdx.x;
    const int tid=threadIdx.x;
    __shared__ float bt[Layout==1?NT:1][17];
    if constexpr(Layout==1){
#pragma unroll
        for(int j=0;j<16;++j){
            int k=j*NT+tid, r=NT*blockIdx.x+k/16;
            if(r<n) bt[k/16][k%16]=b[r*16+k%16];
        }
        __syncthreads();
    }
    if(row>=n)return;
    const int first=T*blockIdx.y;
    float acc[T]={};
#pragma unroll
    for(int i=0;i<16;++i){
        float w=Layout==1?bt[tid][i]:Layout==2?b[i*n+row]:b[row*16+i];
#pragma unroll
        for(int j=0;j<T;++j)acc[j]+=w*x[(T==1?first:min(nt-1,first+j))*16+i];
    }
#pragma unroll
    for(int j=0;j<T;++j)if(first+j<nt)y[(first+j)*ld+row]+=acc[j];
}
struct Config{ int n,k,rep; };
static void run(int mode,bool matB,Config d,int nt,float *w,float *wb,float *x,float *y){
    auto [n,rank,rep]=d;
    if(matB){
#define LB(i,t,r,l) case i: flash_lora_b<r,t,l><<<dim3((n+r-1)/r,(nt+t-1)/t),r,0,hipStreamPerThread>>>(x,l==2?wb:w,y,n,n,nt);break
        switch(mode){
        case 0:lora_proj_b_add_kernel<<<dim3((n+255)/256,nt),256,0,hipStreamPerThread>>>(x,w,y,n,n,16);break;
        LB(1,1,128,0);LB(2,1,64,0);LB(3,1,256,0);LB(4,2,128,0);LB(5,4,128,0);
        LB(6,1,128,1);LB(7,4,128,1);LB(8,8,128,1);LB(9,8,64,1);
        LB(10,1,128,2);LB(11,2,128,2);LB(12,4,128,2);LB(13,1,256,2);LB(14,8,64,2);LB(15,1,64,2);
        }
    }else{
#define LA(i,t,k,h) case i: flash_lora_a<In,t,k,h><<<dim3(rank,(nt+t-1)/t),256,0,hipStreamPerThread>>>(x,n,w,y,rank,nt);break
        auto call=[&](auto a){
            constexpr int In=decltype(a)::value;
            switch(mode){
            case 0:lora_proj_a_f32_kernel<<<dim3(rank,nt),256,0,hipStreamPerThread>>>(x,n,w,y,n,rank);break;
            LA(1,1,1,0);LA(2,1,5,0);LA(3,1,40,0);LA(4,1,40,1);
            LA(5,2,1,0);LA(6,2,5,0);LA(7,2,5,1);LA(8,2,24,1);
            LA(9,4,1,0);LA(10,4,5,0);LA(11,4,5,1);LA(12,4,10,1);
            LA(13,8,1,0);LA(14,8,5,0);LA(15,8,5,1);
            }
        };
        switch(n){
        case 2560:call(std::integral_constant<int,2560>{});break;
        case 640:call(std::integral_constant<int,640>{});break;
        case 6144:call(std::integral_constant<int,6144>{});break;
        case 10240:call(std::integral_constant<int,10240>{});break;
        }
    }
}
int main(){
 hipEvent_t start,stop;H(hipEventCreate(&start));H(hipEventCreate(&stop));
 for(bool matB:{false,true}){
  vector<Config> cc = matB? vector<Config>{{2560,16,48},{640,16,48},{48,16,36},{512,16,36},{10240,16,18},{6144,16,18},{12288,16,6}} :
                vector<Config>{{2560,16,162},{6144,16,24},{640,16,24},{10240,128,16}};
  for(auto d:cc){
    auto [n,rank,rep]=d;
    const int size=n*rank*rep;
    float *w=random_mem(size),*wb=random_mem(size);
    vector<float> v(size),u(size);
    H(hipMemcpy(v.data(),w,size*4,hipMemcpyDeviceToHost));
    for(int m=0;m<size;m+=n*rank)for(int j=0;j<n;++j)for(int k=0;k<rank;++k)u[m+k*n+j]=v[m+j*rank+k];
    H(hipMemcpy(wb,u.data(),size*4,hipMemcpyHostToDevice));
    auto *x=random_mem(8*max(n,rank));
    auto *y=random_mem(8*max(n,rank));
    for(int nt=1;nt<=8;++nt){
      vector<float> ref(nt*(matB?n:rank)),obs(ref.size());
      for(int i=0;i<16;++i){
        auto r=[&](int layer){run(i,matB,d,nt,w+layer*n*rank,wb+layer*n*rank,x,y);};
        H(hipDeviceSynchronize()); H(hipMemset(y,0,ref.size()*4)); H(hipDeviceSynchronize());
        r(rep-1); H(hipDeviceSynchronize());
        H(hipMemcpy(obs.data(),y,ref.size()*4,hipMemcpyDeviceToHost));
        if(!i)ref=obs;
        size_t diff=0;
        for(int p=0;p<(int)ref.size();++p)diff+=memcmp(&obs[p],&ref[p],4)!=0;
        float times[5];
        hipGraph_t graph;
        hipGraphExec_t ex;
        hipStream_t stream=hipStreamPerThread;
        // Benchmark launches through a captured graph, like decode.
        H(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
        for(int j=0;j<rep;j++)r(j);
        H(hipStreamEndCapture(stream,&graph));
        H(hipGraphInstantiate(&ex,graph,nullptr,nullptr,0));
        H(hipGraphLaunch(ex,stream));
        for(float& ms:times){
          H(hipEventRecord(start,stream));
          for(int z=0;z<3;z++)H(hipGraphLaunch(ex,stream));
          H(hipEventRecord(stop,stream));H(hipEventSynchronize(stop));H(hipEventElapsedTime(&ms,start,stop));ms/=3;
        }
        H(hipGraphExecDestroy(ex));H(hipGraphDestroy(graph));
        sort(times,times+5);
        printf("%d %d %d %d %d %zu %.6f %.6f\n",int(matB),n,rank,nt,i,diff,times[0],times[2]);
      }
    }
    H(hipFree(x));H(hipFree(y));H(hipFree(w));H(hipFree(wb));fflush(stdout);
  }
 }
}
