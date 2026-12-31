#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdio>
#include "strata/kernels/bf16_gemv.hpp"
#include "rows_sum.inc"
namespace strata::kernels {
using cudaStream_t = hipStream_t;
#include "rows.inc"
}
using namespace strata::kernels;
#define CHECK(v) do { if(!(v)){ std::fprintf(stderr,"failed at %d: %s\n",__LINE__,#v);return 1;} }while(0)
#define GPU(op) CHECK((op)==hipSuccess)
namespace {
uint32_t val=773412;
uint32_t nextu() { val^=val<<13;val^=val>>17;val^=val<<5;return val; }
float randomf() {
    float x=(int(nextu()%100001)-50000)*0.00005f;
    return ldexpf(x,int(nextu()%17)-9);
}
template <typename T> T* device(const std::vector<T>& v) {
    T* p=nullptr;
    auto bytes=v.size()*sizeof(T);
    if(hipMalloc(&p,bytes)!=hipSuccess||hipMemcpy(p,v.data(),bytes,hipMemcpyHostToDevice)!=hipSuccess)
        std::abort();
    return p;
}
int run_shape(hipStream_t stream,int n,int t,bool aux,int gap) {
    constexpr int banks=24;
    const int ldx=2048+gap,ldy=n+gap,ldz=1+gap;
    const size_t weight_n=(n+aux)*2048, output_n=ldy*t+ldz*t+32;
    std::vector<float> act(ldx*t*banks);
    std::vector<uint16_t> weight(weight_n*banks);
    std::vector<float> ref(output_n*banks),got(ref.size());
    for (auto& f:act) f=randomf();
    for (auto& d:weight) {
        float f=randomf();uint32_t i;
        std::memcpy(&i,&f,sizeof(i));
        d=uint16_t(i>>16);
    }
    auto* x=device(act);auto* w=device(weight);
    auto* y=device(ref);
    hipEvent_t start,stop;
    GPU(hipEventCreate(&start));GPU(hipEventCreate(&stop));
    int q=0;
    for(int r:{0,1,2,4,4,2,1,0}) {
        ++q;
        auto exec=[&](int bank){
            const auto* u=x+ldx*t*bank;
            const auto* v=w+weight_n*bank;
            auto* p=y+output_n*bank+16;
            auto* z=aux?p+ldy*t:nullptr;
            const uint16_t* a=aux?v+2048*n:nullptr;
            if(!r){
                if(aux) {
                    if(!bf16_gemv_fp32_mmvf_multi_aux(u,ldx,v,p,ldy,2048,n,t,a,z,ldz,stream))std::abort();
                } else bf16_gemv_fp32_mmvf_multi(u,ldx,v,p,ldy,2048,n,t,stream);
            } else if(r==1) halo_bf16_launch<1>(u,ldx,v,p,ldy,n,t,stream,a,z,ldz);
            else if(r==2) halo_bf16_launch<2>(u,ldx,v,p,ldy,n,t,stream,a,z,ldz);
            else halo_bf16_launch<4>(u,ldx,v,p,ldy,n,t,stream,a,z,ldz);
        };
        GPU(hipMemsetAsync(y,0x55,got.size()*sizeof(float),stream));
        for(int bank=0;bank<banks;++bank)exec(bank);
        GPU(hipGetLastError());GPU(hipStreamSynchronize(stream));
        GPU(hipMemcpy(got.data(),y,got.size()*sizeof(float),hipMemcpyDeviceToHost));
        if(q==1) {
            for(int bank=0;bank<banks;++bank) {
                for(size_t j=0;j<output_n;++j) {
                    const bool out=(j>=16&&j<16+size_t(t*ldy)&&(j-16)%ldy<size_t(n));
                    const bool ax=(aux&&j>=16+size_t(t*ldy)&&j<16+size_t(t*(ldy+ldz))&&(j-16-t*ldy)%ldz==0);
                    const float f=got[output_n*bank+j];uint32_t u;
                    std::memcpy(&u,&f,4);
                    CHECK((u==0x55555555u)==!(out||ax));CHECK(std::isfinite(f));
                }
            }
            ref=got;
        } else if(std::memcmp(ref.data(),got.data(),ref.size()*4)){
            int cnt=0;for(size_t i=0;i<ref.size();++i) if(std::memcmp(&ref[i],&got[i],4))++cnt;
            std::fprintf(stderr,"mismatch t=%d n=%d aux=%d gap=%d r=%d count=%d\n",t,n,aux,gap,r,cnt);
            return 2;
        }
        if(gap) continue;
        hipGraph_t graph;hipGraphExec_t executable;
        GPU(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
        for(int bank=0;bank<banks;++bank)exec(bank);
        GPU(hipStreamEndCapture(stream,&graph));GPU(hipGraphInstantiate(&executable,graph,nullptr,nullptr,0));
        GPU(hipGraphLaunch(executable,stream));
        GPU(hipStreamSynchronize(stream));
        printf("%d %d %d %d %d",t,n,int(aux),r,q);
        for(int rep=0;rep<7;++rep){
            GPU(hipEventRecord(start,stream));
            for(int m=0;m<8;++m)GPU(hipGraphLaunch(executable,stream));
            GPU(hipEventRecord(stop,stream));
            GPU(hipStreamSynchronize(stream));
            float ms=0;GPU(hipEventElapsedTime(&ms,start,stop));
            printf(" %.6f",ms*1000/(banks*8));
        }
        printf("\n");fflush(stdout);
        GPU(hipGraphExecDestroy(executable)); GPU(hipGraphDestroy(graph));
    }
    if(gap) printf("stride %d %d %d %d %d\n",t,n,int(aux),gap,banks*t*(n+int(aux)));
    GPU(hipEventDestroy(start));GPU(hipEventDestroy(stop));
    GPU(hipFree(x));GPU(hipFree(w));GPU(hipFree(y));
    return 0;
}
}
int main(){
 hipStream_t st;GPU(hipStreamCreateWithFlags(&st,hipStreamNonBlocking));
 for(int t:{3,2,1,7,8,4,5,6})for(int n:{256,512,128})for(int gap:{16,0}){
   if(run_shape(st,n,t,n==256,gap)!=0)return 2;
 }
 GPU(hipStreamDestroy(st));puts("checked");
}
