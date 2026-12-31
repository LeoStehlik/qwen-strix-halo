// Verify the routed expert's actual Q8_1 intermediate, including ds, in the
// existing grouped launcher. Test groups of one, several and every input.
#include <hip/hip_runtime.h>
#include "strata/kernels/iq_kernels.hpp"
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include <memory>
#include <array>
using namespace strata::kernels;
#define TEST(t) do {if (!(t)){std::fprintf(stderr,"failed at %d: %s\n",__LINE__,#t);return 2;}}while (0)
#define GPU(op) TEST((op) == hipSuccess)
static uint32_t mix=24435788;
static uint32_t randval() {mix^=mix<<13;mix^=mix>>17;mix^=mix<<5;return mix;}
static int fill(void** data,int pitch,size_t blocks){
    std::vector<uint8_t> v(blocks*pitch);
    for(size_t i=0;i<blocks;++i) {
        uint16_t scale=0x1000+(randval()%0x1800);
        std::memcpy(&v[i*pitch],&scale,2);
        for(int j=pitch-32;j<pitch;j++)v[i*pitch+j]=uint8_t(randval()%255-127);
    }
    GPU(hipMalloc(data,v.size()));GPU(hipMemcpy(*data,v.data(),v.size(),hipMemcpyHostToDevice));return 0;
}
int main(int argc,char**argv){
    TEST(argc==3);
    const bool record=std::strcmp(argv[1],"record")==0;
    auto file=std::unique_ptr<FILE,decltype(&fclose)>(fopen(argv[2],record?"wb":"rb"),fclose);
    TEST(file);
    auto L=native_expert_layout(8,8,2048,512);
    TEST(L.gu_row==2176&&L.bytes==size_t(3)*L.up_off);
    hipStream_t stream;GPU(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    hipEvent_t a,b;GPU(hipEventCreate(&a));GPU(hipEventCreate(&b));
    native_expert_set_mode(8,1);
    // Eight banks ensure that a single hot layer cannot stay in cache.
    constexpr int experts=8, width=8, maxgroups=experts*width, banks=8;
    unsigned char* data;void *act;
    const size_t weight_count=96;
    TEST(!fill((void**)&data,34,L.bytes/34*weight_count));
    TEST(!fill((void**)&act,36,width*64));
    using Ptr=unsigned long long;
    Ptr* ptr;int *first,*tokens,*count,*dest;
    GPU(hipMalloc(&ptr,banks*maxgroups*sizeof(Ptr)));GPU(hipMalloc(&first,(maxgroups+1)*4));
    GPU(hipMalloc(&tokens,maxgroups*4));GPU(hipMalloc(&count,4));GPU(hipMalloc(&dest,maxgroups*4));
    const size_t bytes=native_expert_scratch_bytes(maxgroups,512);
    unsigned char* scratch;float* out;
    GPU(hipMalloc(&scratch,bytes+256));GPU(hipMalloc(&out,maxgroups*2048*4));
    for(int w:{1,3,7,2,4,5,6,8})for(int kind=0;kind<(w>1?3:1);++kind){
        std::array<int,maxgroups> order{},entry{};std::array<int,maxgroups+1> starts{};
        std::array<Ptr,banks*maxgroups> dev{};
        const int slots=w*experts;
        int n=0,e=0;
        for(int layer=0;layer<experts;++layer) {
            for(int i=0;i<w;){
                starts[n++]=e;
                const int num=kind==0?1:kind==1?std::min(w-i,1+(layer+i)%3):w;
                for(int j=0;j<num;++j){entry[e]=i+j;order[e++]=(i+j)*experts+layer;}
                i+=num;
            }
        }
        starts[n]=e;TEST(e==slots&&n<=slots);
        for(int v=0;v<banks;v++)for(int j=0;j<n;++j)
            dev[v*maxgroups+j]=(Ptr)(data+((13*j+v*11)%weight_count)*L.bytes);
        GPU(hipMemcpy(ptr,dev.data(),sizeof(dev),hipMemcpyHostToDevice));
        GPU(hipMemcpy(first,starts.data(),sizeof(starts),hipMemcpyHostToDevice));
        GPU(hipMemcpy(tokens,entry.data(),sizeof(entry),hipMemcpyHostToDevice));
        GPU(hipMemcpy(dest,order.data(),sizeof(order),hipMemcpyHostToDevice));
        GPU(hipMemcpy(count,&n,4,hipMemcpyHostToDevice));
        auto launch=[&](int v){native_expert_grouped(L,ptr+v*maxgroups,first,count,dest,tokens,slots,slots,act,scratch,out,stream);};
        const size_t live=slots*16*36;
        const size_t offset=slots*3*512*4;
        std::vector<uint8_t> z(live+128),ref(z.size());
        for(int v=0;v<banks;++v) {
            GPU(hipMemsetAsync(scratch,0x55,bytes+256,stream));
            launch(v);GPU(hipGetLastError());GPU(hipStreamSynchronize(stream));
            GPU(hipMemcpy(z.data(),scratch+offset,z.size(),hipMemcpyDeviceToHost));
            for(int i=0;i<slots*16;++i)TEST(std::count(z.begin()+i*36,z.begin()+(i+1)*36,0x55)<36);
            for(size_t j=live;j<z.size();++j)TEST(z[j]==0x55);
            if(record)TEST(std::fwrite(z.data(),1,z.size(),file.get())==z.size());
            else{
                TEST(std::fread(ref.data(),1,z.size(),file.get())==z.size());
                if(z!=ref) {auto it=std::mismatch(z.begin(),z.end(),ref.begin());std::fprintf(stderr,"different: w %d kind %d bank %d byte %td\n",w,kind,v,it.first-z.begin());return 2;}
            }
        }
        hipGraph_t graph;hipGraphExec_t exec;
        GPU(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
        for(int v=0;v<banks;++v)launch(v);
        GPU(hipStreamEndCapture(stream,&graph));GPU(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
        GPU(hipGraphLaunch(exec,stream));GPU(hipStreamSynchronize(stream));
        std::printf("%d %d %d",w,kind,n);
        for(int q=0;q<7;++q) {
            float ms=0;GPU(hipEventRecord(a,stream));
            for(int u=0;u<3;++u)GPU(hipGraphLaunch(exec,stream));
            GPU(hipEventRecord(b,stream));GPU(hipEventSynchronize(b));GPU(hipEventElapsedTime(&ms,a,b));TEST(ms>0);
            std::printf(" %.5f",ms*1000/(3*banks));
        }
        std::printf("\n");fflush(stdout);
        GPU(hipGraphExecDestroy(exec));GPU(hipGraphDestroy(graph));
    }
    if(!record)TEST(std::fgetc(file.get())==EOF);
    GPU(hipStreamDestroy(stream));GPU(hipEventDestroy(a));GPU(hipEventDestroy(b));
    GPU(hipFree(data));GPU(hipFree(act));GPU(hipFree(ptr));GPU(hipFree(tokens));GPU(hipFree(dest));
    GPU(hipFree(first));GPU(hipFree(out));GPU(hipFree(scratch));GPU(hipFree(count));return 0;
}
