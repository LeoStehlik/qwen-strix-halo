// Run the draft against the ordinary model's recorded inputs. Never serve a request.
#include "strata/core/dflash2.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/weights.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cassert>
#include <algorithm>
#include <vector>
#include <cstring>
#include <cstdint>
#include <stdexcept>
using namespace strata::core;
static std::string err;
#define OK(call) do{if(!(call)){fprintf(stderr,"%d %s: %s\n",__LINE__,#call,err.c_str());throw std::runtime_error("probe");}}while(0)
#define GPU_OK(call) do{auto e=(call);if(e!=cudaSuccess){fprintf(stderr,"%d %s: %s\n",__LINE__,#call,cudaGetErrorString(e));throw std::runtime_error("device");}}while(0)
int main(int argc,char** argv){
    OK(argc==5);
    GPU_OK(cudaSetDevice(0));
    std::vector<std::string> files;
    for(int k=1;k<=4;k++){
        std::string file=argv[1];auto j=file.find("-00001-of-00004");
        OK(j!=std::string::npos);file[j+5]='0'+k;
        files.push_back(file);
    }
    NativeHead head;
    NativeEmbed emb;
    OK(head.load(files,2560,248320,err));
    OK(emb.load(files,2560,248320,err));
    set_native_embed(&emb);
    WeightTable weights;
    Dflash2Drafter df;
    OK(df.load(argv[2],0,err));
    df.set_max_drafts(7);
    df.set_tree_mode(false,false);
    OK(df.bind(weights,&head,argv[3],err));
    constexpr size_t width=12800;
    float* dev=nullptr;
    GPU_OK(cudaMalloc((void**)&dev,2064*width*sizeof(float)));
    OK(df.prepare(dev,err));
    FILE* f=std::fopen(argv[4],"rb");
    OK(f);
    std::vector<float> rows;
    int64_t h[5];
    FILE* guesses=std::fopen("results","wb");OK(guesses);
    int calls=0,steps=0,ntok=0;
    using Clock=std::chrono::steady_clock;
    auto time0=Clock::now();
    for(;;){
        size_t m=std::fread(h,8,5,f);
        if(m==0&&std::feof(f))break;
        OK(m==5);
        auto op=h[0],pos=h[1],n=h[2],count=h[3],tok=h[4];
        OK(op>=0&&op<=3&&n>0&&n<=262144&&pos>=0&&pos<=262144&&count>=0&&count<=2064);
        if(op==0){
            OK(count==0);
            if(calls)std::printf("request %d tokens %d steps %d\n",calls,ntok,steps);
            ++calls;
            steps=0;ntok=n;
            df.reset();continue;
        }
        rows.resize(count*width);
        OK(std::fread(rows.data(),sizeof(float),rows.size(),f)==rows.size());
        GPU_OK(cudaMemcpy(dev,rows.data(),count*width*4,cudaMemcpyHostToDevice));
        if(op==1||op==2){
            OK(count>0);
            OK(df.context(dev,count,pos+n-count,err));
        }else{
            int32_t ids[7];float probs[7];
            OK(count>0&&count==n&&n<=8&&tok>=0&&tok<248320);
            OK(df.draft(dev,(int)n,pos,(int)tok,ids,probs,err));
            OK(std::fwrite(ids,sizeof(int32_t),7,guesses)==7);
            OK(std::fwrite(probs,sizeof(float),7,guesses)==7);
            ++steps;
        }
    }
    OK(std::fclose(f)==0);OK(std::fclose(guesses)==0);
    std::printf("request %d tokens %d steps %d\n",calls,ntok,steps);
    std::printf("%lld rounds, %.1f ms recorded draft time, %.1f ms total (includes all transfers and capture)\n",(long long)df.rounds,df.ms_draft,std::chrono::duration<double,std::milli>(Clock::now()-time0).count());
    GPU_OK(cudaFree(dev));set_native_embed(nullptr);
    return 0;
}
