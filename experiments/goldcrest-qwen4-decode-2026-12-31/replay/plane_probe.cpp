// Run the local projection variants against the linked Goldcrest Q8_0 DPP kernel.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <array>
#include <vector>
#include <cstdio>
#include <algorithm>
namespace strata::kernels {
bool rdna_q80_dpp_mmvq(const void*,const void*,float*,int,int,int,void*);
}
namespace {
#include "wave_common.inc"
#include "planes.inc"
#define TEST(t) do { if(!(t)){fprintf(stderr,"%s at %i\n",#t,__LINE__);return 2;} }while(0)
#define GPU(op) TEST((op)==hipSuccess)
uint32_t mix=334446;
uint32_t randval() {mix^=mix<<13;mix^=mix>>17;mix^=mix<<5;return mix;}
static int fill(void** data,int pitch,size_t blocks){
    std::vector<uint8_t> v(blocks*pitch);
    for(size_t i=0;i<blocks;++i) {
        uint16_t scale=0x1000+(randval()%0x1800);
        std::memcpy(&v[i*pitch],&scale,2);
        for(int j=pitch-32;j<pitch;j++)v[i*pitch+j]=uint8_t(randval()%255-127);
    }
    GPU(hipMalloc(data,v.size()));
    GPU(hipMemcpy(*data,v.data(),v.size(),hipMemcpyHostToDevice));
    return 0;
}
// Copy each stored half and integer once. No scaling, conversion or repacking of activations.
__global__ void separate(const Q80* w, unsigned char* dst, int blocks){
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= blocks)return;
    reinterpret_cast<half*>(dst + 32*blocks)[i] = w[i].d;
    __builtin_memcpy(dst + 32*i, w[i].qs, 32);
}
template<int NC, int WAVES, int PACK>
void variant(const Q80* a,const Q81* b,float* c,int k,int n,hipStream_t st) {
    halo_q8_planes<NC,WAVES,PACK><<<n/WAVES,32*WAVES,0,st>>>(a,b,c,k/32,n);
}
template<int NC> int bench(int k,int n,int jobs,hipStream_t s) {
    Q80* w; Q81* x; float* y;
    const int nb=k/32;
    TEST(!fill((void**)&w,34,(size_t)jobs*nb*n));
    TEST(!fill((void**)&x,36,jobs*nb*NC));
    unsigned char* p;
    size_t stride = (size_t)nb*n;
    GPU(hipMalloc(&p, jobs*stride*34));
    for (int j=0;j<jobs;++j) separate<<<(stride+255)/256,256,0,s>>>(w+stride*j, p+stride*34*j, stride);
    GPU(hipGetLastError());GPU(hipStreamSynchronize(s));
    const size_t count=(size_t)n*NC*jobs;
    std::vector<float> out(count+16),ref(count+16);
    GPU(hipMalloc(&y,out.size()*4));
    hipEvent_t a,b;GPU(hipEventCreate(&a));GPU(hipEventCreate(&b));
    struct Item {
        int waves,pack;
        void (*run)(const Q80*,const Q81*,float*,int,int,hipStream_t);
        hipGraph_t graph=nullptr;
        hipGraphExec_t exec=nullptr;
    };
    std::vector<Item> arms={{0,0,nullptr}};
#define ADD(W,P) if(k%(P*256)==0)arms.push_back(Item{W,P,variant<NC,W,P>})
#define BLOCK(W) ADD(W,1);ADD(W,2);ADD(W,4);ADD(W,8)
    BLOCK(1);BLOCK(2);BLOCK(4);BLOCK(8);
    const auto execute=[&](Item& item)->int{
        for(int q=0;q<jobs;++q){
            const auto wi=w+(size_t)q*nb*n; const auto xi=x+q*nb*NC;
            float* yi=y+(size_t)q*n*NC;
            if(item.run)item.run(reinterpret_cast<const Q80*>(p+stride*34*q),xi,yi,k,n,s);
            else TEST(strata::kernels::rdna_q80_dpp_mmvq(wi,xi,yi,k,n,NC,s));
        }
        return 0;
    };
    for(auto&item:arms) {
        GPU(hipMemsetAsync(y,0x55,out.size()*4,s));
        TEST(!execute(item));GPU(hipGetLastError());GPU(hipStreamSynchronize(s));
        GPU(hipMemcpy(out.data(),y,out.size()*4,hipMemcpyDeviceToHost));
        for(size_t j=0;j<count;++j)TEST(std::isfinite(out[j]));
        for(size_t j=count*4;j<out.size()*4;++j)TEST(reinterpret_cast<unsigned char*>(out.data())[j]==0x55);
        if(!item.run)ref=out;
        TEST(!std::memcmp(ref.data(),out.data(),out.size()*4));
        GPU(hipStreamBeginCapture(s,hipStreamCaptureModeThreadLocal));TEST(!execute(item));
        GPU(hipStreamEndCapture(s,&item.graph));
        GPU(hipGraphInstantiate(&item.exec,item.graph,nullptr,nullptr,0));
        GPU(hipGraphLaunch(item.exec,s));GPU(hipStreamSynchronize(s));
    }
    for(int r=0;r<7;++r){
        for(int i=0;i<int(arms.size());++i){
            auto& item=arms[((r%2?arms.size()-1-i:i)+r*7)%arms.size()];
            GPU(hipEventRecord(a,s));
            for(int j=0;j<3;++j)GPU(hipGraphLaunch(item.exec,s));
            GPU(hipEventRecord(b,s));GPU(hipEventSynchronize(b));
            float ms=0;GPU(hipEventElapsedTime(&ms,a,b));
            TEST(ms>0&&std::isfinite(ms));
            printf("%d %d %d %d %d %d %d %.5f\n",NC,k,n,jobs,item.waves,item.pack,r,ms*1000.f/(3.f*jobs));
        }
        fflush(stdout);
    }
    for(auto& item:arms){GPU(hipGraphExecDestroy(item.exec));GPU(hipGraphDestroy(item.graph));}
    GPU(hipEventDestroy(a));GPU(hipEventDestroy(b));
    GPU(hipFree(p));GPU(hipFree(w));GPU(hipFree(x));GPU(hipFree(y));
    return 0;
}
template<int NC>int sweep(hipStream_t s){
    TEST(!bench<NC>(2048,8192,6,s));
    TEST(!bench<NC>(2048,4096,10,s));
    TEST(!bench<NC>(4096,2048,10,s));
    TEST(!bench<NC>(2048,512,48,s));
    TEST(!bench<NC>(512,2048,48,s));
    return 0;
}
}
int main() {
    hipStream_t s;GPU(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
    TEST(!sweep<1>(s));TEST(!sweep<3>(s));TEST(!sweep<7>(s));TEST(!sweep<2>(s));
    GPU(hipStreamDestroy(s));return 0;
}
