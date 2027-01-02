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
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}
__global__ void workspace_proj_a_kernel(const float* __restrict__ ns, const float* __restrict__ na,
                                        const float* __restrict__ entry_a, float* __restrict__ tmp, int hc_dim,
                                        int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* nsr = ns + (size_t) t * (size_t) hc_dim;
    const float* nar = na + (size_t) t * (size_t) hc_dim;
    const float* ar = entry_a + (size_t) r * (size_t) (2 * hc_dim);
    float sum = 0.0f;
    for (int k = tid; k < hc_dim; k += blockDim.x) {
        sum += nsr[k] * ar[k] + nar[k] * ar[hc_dim + k];
    }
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
__global__ void workspace_combine_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                         const float* __restrict__ rms_a, const float* __restrict__ tmp,
                                         const float* __restrict__ entry_b, const float* __restrict__ gs_eff,
                                         const float* __restrict__ gm_eff, float* __restrict__ R_out, int n_embd,
                                         int hc, int hc_dim, int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = entry_b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta;
}
__device__ __forceinline__ float flash_lora_sum(float v) {
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    return v;
}
template<int Inputs, int Group, int Unroll, bool Workspace = false>
__global__ void __launch_bounds__(256) flash_lora_a(
        const float* __restrict__ x, int ld, const float* __restrict__ a,
        float* __restrict__ tmp, int rank, int nt, const float* extra = nullptr) {
    const int row = blockIdx.x, first = Group * blockIdx.y, tid = threadIdx.x;
    const auto* w = a + row * Inputs * (Workspace ? 2 : 1);
    float sum[Group] = {};
    const float* src[Group];
#pragma unroll
    for (int j = 0; j < Group; ++j) src[j] = x + (Group == 1 ? first : min(first + j, nt - 1)) * ld;
#pragma unroll Unroll
    for (int k = tid; k < Inputs; k += 256) {
        const float v = w[k];
#pragma unroll
        for (int j = 0; j < Group; ++j) {
            if constexpr (Workspace) {
                const int t = min(first + j, nt - 1);
                sum[j] += src[j][k] * v + extra[t * Inputs + k] * w[Inputs + k];
            } else {
                sum[j] += src[j][k] * v;
            }
        }
    }
    __shared__ float part[Group][8];
    const int lane = tid % 32, wave = tid / 32;
#pragma unroll
    for (int j = 0; j < Group; ++j) {
        float p = flash_lora_sum(sum[j]);
        if (lane == 0) part[j][wave] = p;
    }
    __syncthreads();
    if (wave < Group) {
        float p = flash_lora_sum(lane < 8 ? part[wave][lane] : 0.0f);
        if (lane == 0 && first + wave < nt) tmp[(first + wave) * rank + row] = p;
    }
}
template<bool Workspace = false>
__global__ void flash_mixer_kernel(const float* __restrict__ x, const float* __restrict__ tmp,
                                   const float* __restrict__ mix_b, const float* __restrict__ g_eff,
                                   const float* __restrict__ dk_eff, float* __restrict__ out, int nt,
                                   const float* ns = nullptr, const float* rms = nullptr) {
    constexpr int width = 10240, rank = 128;
    const int tid = threadIdx.x;
    const int first = blockIdx.x * 32;
    const int j = first + tid % 32;
    const int t = tid / 32;
    __shared__ float panel[32][rank + 1];
#pragma unroll 4
    for (int k = tid; k < 32 * rank; k += 256) panel[k / rank][k % rank] = mix_b[first * rank + k];
    __syncthreads();
    if (t >= nt) return;
    float delta = 0.0f;
#pragma unroll 16
    for (int r = 0; r < rank; ++r) delta += tmp[t * rank + r] * panel[tid % 32][r];
    const int idx = t * width + j;
    const float xv = x[idx];
    if constexpr (Workspace) {
        const float h = ns[idx] * rms[4 * t + j / 2560];
        out[idx] = xv + dk_eff[j] * (h - xv) + g_eff[j] * delta;
    } else {
        out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta;
    }
}
#define WA(num,g,u) case num: flash_lora_a<W,g,u,true><<<dim3(K,(nt+g-1)/g),256>>>(ns,W,a,tmp,K,nt,na);break
int main(){
 const int nm=14;
 float *A=random_mem(8*2*K*W), *B=random_mem(8*K*W);
 float *tmp=random_mem(8*K), *x=random_mem(8*W), *gate=random_mem(W), *dk=random_mem(W);
 float *out=random_mem(8*W), *ns=random_mem(8*W), *na=random_mem(8*W), *rms=random_mem(8*4);
 hipEvent_t start,stop;H(hipEventCreate(&start));H(hipEventCreate(&stop));
 int errors=0;
 for(int nt=1;nt<=8;++nt){
  vector<float> ref(nt*W),obs(nt*W),tr(nt*K),to(nt*K);
  auto run=[&](int layer,int i){
   auto* a=A+2*layer*K*W;auto* b=B+layer*K*W;
   switch(i){
    case 0:
    case 1:workspace_proj_a_kernel<<<dim3(K,nt),256>>>(ns,na,a,tmp,W,K);break;
    WA(2,1,1);WA(3,1,5);WA(4,1,10);WA(5,2,1);WA(6,2,5);WA(7,2,10);WA(8,4,1);WA(9,4,5);
    WA(10,4,10);WA(11,8,1);WA(12,8,5);WA(13,8,10);
   }
   if(!i)workspace_combine_kernel<<<dim3(W/256,nt),256>>>(x,ns,rms,tmp,b,dk,gate,out,2560,4,W,K);
   else flash_mixer_kernel<true><<<320,256>>>(x,tmp,b,gate,dk,out,nt,ns,rms);
  };
  run(0,0);
  H(hipMemcpy(ref.data(),out,nt*W*4,hipMemcpyDeviceToHost));
  H(hipMemcpy(tr.data(),tmp,nt*K*4,hipMemcpyDeviceToHost));
  for(int rev=0;rev<2;++rev)for(int z=0;z<nm;++z){
   int i=rev?nm-1-z:z;
   run(0,i);H(hipMemcpy(obs.data(),out,nt*W*4,hipMemcpyDeviceToHost));
   H(hipMemcpy(to.data(),tmp,nt*K*4,hipMemcpyDeviceToHost));
   int count=0;
   for(int j=0;j<nt*W;j++)if(memcmp(&obs[j],&ref[j],4))count++;
   for(int j=0;j<nt*K;j++)if(memcmp(&to[j],&tr[j],4))count++;
   errors+=count;
   float times[3];
   for(float& t:times){
     H(hipEventRecord(start));for(int j=0;j<24;++j)run(j%8,i);H(hipEventRecord(stop));
     H(hipEventSynchronize(stop));H(hipEventElapsedTime(&t,start,stop));t*=1000.f/24;
   }
   printf("%d 1 %d %d %d %.4f %.4f %.4f\n",nt,rev,i,count,times[0],times[1],times[2]);
  }
  fflush(stdout);
 }
 return errors?2:0;
}
