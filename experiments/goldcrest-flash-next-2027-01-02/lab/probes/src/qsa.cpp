#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <algorithm>
#include <array>
#include <cstring>
#include <vector>
#include <random>
#include <cmath>
#include <cstdlib>
using namespace strata::kernels;
#define CK(x) do{auto err=(x);if(err!=hipSuccess){fprintf(stderr,"error line %d %s\n",__LINE__,hipGetErrorString(err));std::abort();}}while(false)
template<class T> T* device(size_t n) {
 T* p=nullptr;CK(hipMalloc((void**)&p,n*sizeof(T)));return p;
}
template<class T,class Fn> T* generated(size_t n,Fn f){
 std::vector<T> host(n);for(size_t i=0;i<n;++i)host[i]=f(i);
 T* p=device<T>(n);CK(hipMemcpy(p,host.data(),host.size()*sizeof(T),hipMemcpyHostToDevice));return p;
}
int main(int argc,char**argv){
 if(argc!=4)return 2;
 setenv("GC_SCORE",argv[1],1);
 setenv("GC_RANK",argv[2],1);
 setenv("STRATA_TOPK_MULTI_N","16",1);
 setenv("STRATA_TOPK_REG_MIN_BLOCKS","1",1);
 setenv("STRATA_SELECT_WMMA","1",1);
 bool save=strcmp(argv[3],"write")==0;
 auto ref=fopen("reference","rb");if(save){if(ref)return 4;ref=fopen("reference","wb");}
 if(!ref)return 2;
 setvbuf(stdout,nullptr,_IOLBF,0);
 std::mt19937 gen(7301);
 auto rnd=[&](size_t){return float(int(gen()%131071)-65535)*(.0625f/65536);};
 constexpr int M=65538,Max=8;
 const auto shape=qsa_real_shapes();
 const int cap=qsa_selection_width(262144,shape);
 if (shape.idx_n_head!=4||shape.idx_dim!=128||cap!=2051)return 3;
 hipStream_t stream;CK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
 auto* pooled=generated<float>(M*128,rnd);
 auto* dead=generated<float>(M,[&](size_t i){return (i%37==0||i==4096)?1.f:0.f;});
 auto* query=generated<float>(Max*4*128,rnd);
 int* steps=device<int>(4*Max);int* sel=device<int>(cap*Max+128);
 auto* scores=device<float>(Max*M+128);
 auto nx=qsa_topk_multi_scratch_ints(Max);int* scratch=nx?device<int>(nx):nullptr;
 int h[4*Max];
 std::vector<int> idx(Max*cap+128),idx0(idx.size());
 std::vector<float> vals(Max*M+128),vals0(vals.size());
 hipEvent_t a,b;CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
 int fails=0;
 for(int length:{34,2048,2051,2052,2119,4193,32768,125999,131072,175533,262144}){
   bool lng=length>=131072;
   for(int width:{1,2,3,4,5,6,7,8}){
    for(int u=0;u<Max;++u){
       int n=length-Max+1+u;
       h[4*u]=n-1;h[4*u+1]=n;h[4*u+2]=n/4;h[4*u+3]=qsa_selection_width(n,shape);
    }
    CK(hipMemcpyAsync(steps,h,sizeof(h),hipMemcpyHostToDevice,stream));
    CK(hipMemsetAsync(sel,0x55,idx.size()*4,stream));
    CK(hipMemsetAsync(scores,0x55,vals.size()*4,stream));
    auto issue=[&](int ph){
      if(ph!=2){
       if(lng)qsa_block_scores_long(pooled,dead,query,steps,width,M,shape,scores,stream,-1);
       else qsa_block_scores(pooled,dead,query,steps,width,M,shape,scores,stream);
      }
      if(ph!=1){
       if(lng)qsa_block_topk_long(scores,steps,width,M,cap,shape,sel,stream,-1,scratch);
       else qsa_block_topk(scores,steps,width,M,cap,shape,sel,stream);
      }
    };
    issue(0);CK(hipStreamSynchronize(stream));
    CK(hipMemcpy(vals.data(),scores,vals.size()*4,hipMemcpyDeviceToHost));
    CK(hipMemcpy(idx.data(),sel,idx.size()*4,hipMemcpyDeviceToHost));
    int nbad=0,idbad=0,guard=0;
    for(int i=width*M;i<(int)vals.size();i++){unsigned bits;memcpy(&bits,&vals[i],4);guard+=bits!=0x55555555;}
    for(int i=width*cap;i<(int)idx.size();i++)guard+=idx[i]!=0x55555555;
    for(int k=0;k<width;k++){
      int n=h[k*4+1],m=n>2051?n/4:0,w=h[k*4+3];
      float* x=vals.data()+k*M;int* y=idx.data()+k*cap;
      for(int j=0;j<w;j++)if(y[j]<0||y[j]>=n)guard++;
      if(save){if(fwrite(x,4,m,ref)!=m||fwrite(y,4,w,ref)!=w)return 5;}
      else{
       if(fread(vals0.data(),4,m,ref)!=m||fread(idx0.data(),4,w,ref)!=w)return 5;
       for(int j=0;j<m;j++)nbad+=memcmp(x+j,vals0.data()+j,4)!=0;
       for(int j=0;j<w;j++)idbad+=y[j]!=idx0[j];
      }
    }
    printf("test %s%s %d %d %d %d %d",argv[1],argv[2],length,width,nbad,idbad,guard);
    if(nbad||idbad||guard)fails++;
    for(int ph=1;ph<3;++ph){
      double t[5];
      for(int i=0;i<5;++i){
        CK(hipEventRecord(a,stream));
        for(int iter=0;iter<10;iter++)issue(ph);
        CK(hipEventRecord(b,stream));CK(hipEventSynchronize(b));
        float ms=0;CK(hipEventElapsedTime(&ms,a,b));t[i]=100*ms;
      }
      std::sort(t,t+5);
      printf(" %.4f",t[2]);
    }
    puts("");
   }
 }
 if(!save&&getc(ref)!=EOF)return 6;
 fclose(ref);
 printf("fails %d\n",fails);
 return 0;
}
