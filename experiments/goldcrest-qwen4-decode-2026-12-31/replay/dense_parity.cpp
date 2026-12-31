// Compare the grouped projections with separate Wave32 launches on gfx1151.
// No weights required. Build against the patched pinned tree.
#include <hip/hip_runtime.h>
#include "strata/kernels/dense_i8_tc.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <array>
namespace strata::kernels {
bool halo_q8_fused(const DenseI8SegR97*, int, const void*, int, int, void*);
bool rdna_q80_dpp_mmvq(const void*, const void*, float*, int, int, int, void*);
}
#define REQUIRE(v) do { if(!(v)){std::fprintf(stderr,"failed at %d: %s\n", __LINE__, #v);std::exit(2);} } while(0)
#define GPU(e) REQUIRE((e)==hipSuccess)
using namespace strata::kernels;
static uint32_t seed=0x6a2d0811;
static uint32_t rnd() {seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;}
static void* blocks(size_t n,size_t stride) {
    std::vector<uint8_t> v(n*stride);
    for(size_t i=0;i<n;++i){
        auto* p=v.data()+i*stride;
        uint16_t scale=static_cast<uint16_t>((rnd()&0x83ff)|((6+(rnd()%11))<<10));
        if(i%97==0) scale=0;
        std::memcpy(p,&scale,2);
        for(size_t j=stride-32;j<stride;++j) p[j]=uint8_t(rnd());
    }
    void* a=nullptr; GPU(hipMalloc(&a,v.size())); GPU(hipMemcpy(a,v.data(),v.size(),hipMemcpyHostToDevice)); return a;
}
namespace strata::kernels {
bool rdna_q80_wmma_mmvq(const void*, const void*, float*, int, int, int, void*);
}
static void eight(hipStream_t stream, const char* mode, const char* filename) {
    // All test runs use the same generator, seeded independently of the DPP fixture.
    seed=0x65b3af91;
    const bool reference=(std::strcmp(mode,"reference")==0);
    FILE* file=std::fopen(filename,reference ? "wb":"rb");REQUIRE(file!=nullptr);
    size_t tested=0;
    for(int repeat=0;repeat<3;++repeat)
        for(auto shape:std::array<std::array<int,2>,6>{{{2048,8192},{4096,2048},{512,2048},{2048,512},{2048,4096},{2048,248320}}}){
            int k=shape[0],n=shape[1],t=8;
            auto* weights=blocks((size_t) (k/32)*n,34);
            auto* input=blocks((k/32)*t,36);
            int len=n*t;
            std::vector<float> a(len+16),b(len);
            float* dst=nullptr; GPU(hipMalloc(&dst,(len+16)*4));
            GPU(hipMemsetAsync(dst,0x55,(len+16)*4,stream));
            REQUIRE(rdna_q80_wmma_mmvq(weights,input,dst,k,n,t,stream));
            GPU(hipGetLastError());GPU(hipStreamSynchronize(stream));
            GPU(hipMemcpy(a.data(),dst,(len+16)*4,hipMemcpyDeviceToHost));
            for(int j=0;j<len;++j) REQUIRE(std::isfinite(a[j]));
            for(int j=len*4;j<(len+16)*4;++j) REQUIRE(reinterpret_cast<uint8_t*>(a.data())[j]==0x55);
            if(reference){
                REQUIRE(std::fwrite(a.data(),4,len,file)==size_t(len));
            }else{
                REQUIRE(std::fread(b.data(),4,len,file)==size_t(len));REQUIRE(!std::memcmp(a.data(),b.data(),len*4));
            }
            tested+=len;
            GPU(hipFree(dst));GPU(hipFree(input)); GPU(hipFree(weights));
        }
    if(!reference) REQUIRE(std::fgetc(file)==EOF);
    REQUIRE(std::fclose(file)==0);
    std::printf("width eight: %zu FP32 outputs %s, 18 launches, guards intact\n",tested,reference?"saved":"bitwise equal");
}
int main(int argc, char** argv) {
    hipStream_t stream; GPU(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    if(argc==3) {
        eight(stream,argv[1],argv[2]);
        GPU(hipStreamDestroy(stream));
        return 0;
    }
    size_t tested=0;
    for(int r=0;r<3;++r) for(int n:{2,3}){
        auto* input=blocks(64*7,36);
        DenseI8SegR97 seg[3]={};float* ref[3]={};
        const int shape[3]={8192,n==2?4096:512,512};
        for(int i=0;i<n;++i){
            seg[i].ggml_type=8;seg[i].weights=blocks(64*shape[i],34);seg[i].n_out=shape[i];
            GPU(hipMalloc(&seg[i].out,(7*shape[i]+16)*sizeof(float)));
            GPU(hipMalloc(&ref[i],(7*shape[i]+16)*sizeof(float)));
        }
        REQUIRE(!halo_q8_fused(seg,n,input,2048,8,stream));
        REQUIRE(!halo_q8_fused(seg,n,input,1024,1,stream));
        REQUIRE(!halo_q8_fused(seg,1,input,2048,1,stream));
        --seg[1].n_out;REQUIRE(!halo_q8_fused(seg,n,input,2048,1,stream));++seg[1].n_out;
        seg[1].ggml_type=14;REQUIRE(!halo_q8_fused(seg,n,input,2048,1,stream));seg[1].ggml_type=8;
        for(int t=1;t<=7;++t){
            for(int i=0;i<n;++i){
                GPU(hipMemsetAsync(seg[i].out,0x55,(t*shape[i]+16)*4,stream));
                GPU(hipMemsetAsync(ref[i],0xaa,(t*shape[i]+16)*4,stream));
                REQUIRE(rdna_q80_dpp_mmvq(seg[i].weights,input,ref[i],2048,shape[i],t,stream));
            }
            REQUIRE(halo_q8_fused(seg,n,input,2048,t,stream));GPU(hipGetLastError());GPU(hipStreamSynchronize(stream));
            for(int i=0;i<n;++i){
                int len=t*shape[i];
                std::vector<float> a(len+16),b(len+16);
                GPU(hipMemcpy(a.data(),seg[i].out,(len+16)*4,hipMemcpyDeviceToHost));
                GPU(hipMemcpy(b.data(),ref[i],(len+16)*4,hipMemcpyDeviceToHost));
                REQUIRE(!std::memcmp(a.data(),b.data(),len*4));
                for(int j=0;j<len;++j) REQUIRE(std::isfinite(a[j]));
                for(int j=len*4;j<(len+16)*4;++j){
                    REQUIRE(reinterpret_cast<uint8_t*>(a.data())[j]==0x55);
                    REQUIRE(reinterpret_cast<uint8_t*>(b.data())[j]==0xaa);
                }
                tested+=len;
            }
        }
        for(int i=0;i<n;++i){GPU(hipFree(const_cast<void*>(seg[i].weights))); GPU(hipFree(seg[i].out));GPU(hipFree(ref[i]));}
        GPU(hipFree(input));
    }
    GPU(hipStreamDestroy(stream));
    std::printf("dense parity: %zu FP32 outputs bitwise equal, 42 launches, guards intact\n",tested);
}
