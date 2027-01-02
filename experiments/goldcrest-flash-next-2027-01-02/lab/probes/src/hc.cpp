// Small operator test for the Flash-Next Q8_0 hyper-connection read on gfx1151.
// Use the pinned target's actual HIP libraries, arithmetic and dispatch routine.
#include <hip/hip_runtime.h>
#include "strata/kernels/fused_gr.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <memory>
#include <cstdint>
#include <vector>
#include <cstring>
#define CHECK(e) do{if(!(e)){fprintf(stderr,"%s line %d\n",#e,__LINE__);return 2;}}while(0)
#define GPU(e) CHECK((e)==hipSuccess)
using namespace strata::kernels;
constexpr int N=2560,S=4,H=N*S,R=320,L=16,W=8,B=H*R/32*34,J=S*H/32*34;
struct In { float r[H],p[N],prev[S];};
struct Out {
  float r[H],mixed[N],rs[S],inject[S];
  uint8_t q[N/32*36];
  uint32_t guard[24];
};
static uint32_t stream=778865;
static uint32_t next(){stream^=stream<<13;stream^=stream>>17;stream^=stream<<5;return stream;}
static float draw(){return (int(next()%2001)-1000)*0.0009765625f;}
int main(int argc,char**argv){
 CHECK(argc==3);
 bool ref=strcmp(argv[1],"record")==0;
 auto data=std::unique_ptr<FILE,decltype(&fclose)>(fopen(argv[2],ref?"wb":"rb"),fclose);
 CHECK(data);
 hipStream_t s;GPU(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
 std::vector<uint8_t> weights(L*(B*2+J));
 for (size_t j=0;j<weights.size();j+=34){
  auto scale=uint16_t(0x0900+(next()%0x1400));
  std::memcpy(&weights[j],&scale,2);
  for(int i=2;i<34;i++)weights[j+i]=uint8_t(next()%255-127);
 }
 std::vector<float> gains(H);for(auto&f:gains)f=0.8f+draw()*.2f;
 std::vector<In> in(L*W);for(auto&z:in){
  for(float&f:z.r)f=draw()*2.2f;
  for(float&f:z.p)f=draw()*0.22f;
  for(float&f:z.prev)f=draw();
 }
 uint8_t *d;In* di;Out* dout;float *dn,*scratch,*lo;
 GPU(hipMalloc(&d,weights.size()));GPU(hipMemcpy(d,weights.data(),weights.size(),hipMemcpyHostToDevice));
 GPU(hipMalloc(&di,sizeof(In)*in.size()));GPU(hipMemcpy(di,in.data(),sizeof(In)*in.size(),hipMemcpyHostToDevice));
 GPU(hipMalloc(&dout,sizeof(Out)*in.size()));GPU(hipMemset(dout,0x55,sizeof(Out)*in.size()));
 GPU(hipMalloc(&dn,H*4));GPU(hipMemcpy(dn,gains.data(),H*4,hipMemcpyHostToDevice));
 GPU(hipMalloc(&scratch,W*H*4));GPU(hipMalloc(&lo,W*R*4));
 std::vector<uint16_t> inj(L*S*H);
 for(auto& a:inj){float f=draw()*.004f;uint32_t u;std::memcpy(&u,&f,4);a=(uint16_t)(u>>16);}
 uint16_t* bf;GPU(hipMalloc(&bf,inj.size()*2));GPU(hipMemcpy(bf,inj.data(),inj.size()*2,hipMemcpyHostToDevice));
 FusedGrArgs a[L][W]{};
 for(int l=0;l<L;l++)for(int x=0;x<W;x++){
  auto &z=a[l][x];const int i=l*W+x;
  z.R=di[i].r;z.R_out=dout[i].r;z.apply=l!=0;
  z.bo_prev=di[i].p;z.inj_prev=di[i].prev;z.w_norm=dn;
  z.q8_down=d+l*(B+B+J);z.q8_up=z.q8_down+B;z.q8_inject=l+1<L?z.q8_up+B:nullptr;
  if(l%3==1){z.q8_inject=nullptr;z.w_inject=bf+l*S*H;}
  if(l%4==2)z.apply=x%2==0;
  if(!z.apply){z.inj_prev=nullptr;z.bo_prev=nullptr;}
  z.mixed=dout[i].mixed;z.rs=dout[i].rs;z.inject_out=dout[i].inject;
  z.q8_mixed=dout[i].q;z.lo=lo+x*R;
 }
 hipEvent_t t0,t1;GPU(hipEventCreate(&t0));GPU(hipEventCreate(&t1));
 auto run=[&](int w){
  for(int l=0;l<L;l++)if(!fused_gr_read_multi(a[l],w,scratch,s))return false;
  return true;
 };
 std::vector<Out> host(L*W),other(L*W);
 for(int width:{1,3,7,8,2,4,5,6}){
  GPU(hipMemsetAsync(dout,0x55,sizeof(Out)*in.size(),s));
  CHECK(run(width));GPU(hipStreamSynchronize(s));
  GPU(hipMemcpy(host.data(),dout,host.size()*sizeof(Out),hipMemcpyDeviceToHost));
  for(int l=0;l<L;l++)for(int x=0;x<W;x++){
   auto& v=host[l*W+x];for(auto k:v.guard)CHECK(k==0x55555555);
   if(x<width){
    float norm=0;
    for(float f:v.mixed){CHECK(std::isfinite(f));norm+=f*f;}
    CHECK(norm>0&&norm<1e6f);
    CHECK(v.rs[0]>0.f&&v.rs[0]<10.f);
    CHECK(std::count(v.q,v.q+sizeof(v.q),uint8_t(0x55))<N);
   }
  }
  if(ref){CHECK(fwrite(host.data(),sizeof(Out),host.size(),data.get())==host.size());}
  else{
   CHECK(fread(other.data(),sizeof(Out),other.size(),data.get())==other.size());
   if(std::memcmp(host.data(),other.data(),sizeof(Out)*other.size())){
    fprintf(stderr,"mismatch width %d\n",width);
    int prior=0;
    for(size_t layer=0;layer<host.size();++layer){
        for(size_t col=0;col<sizeof(Out);col+=4){
            uint32_t first,second;
            std::memcpy(&first, (uint8_t*)&other[layer]+col,4);
            std::memcpy(&second,(uint8_t*)&host[layer]+col,4);
            if(first!=second){
                if(prior<4) fprintf(stderr,"at %zu word %zu ref %08x vs %08x\n",layer,col/4,first,second);
                ++prior;
            }
        }
    }
    fprintf(stderr,"%d different words\n",prior);return 3;
   }
  }
  hipGraph_t graph; hipGraphExec_t exec;
  GPU(hipStreamBeginCapture(s,hipStreamCaptureModeThreadLocal));CHECK(run(width));
  GPU(hipStreamEndCapture(s,&graph));GPU(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
  for(int j=0;j<5;j++)GPU(hipGraphLaunch(exec,s));GPU(hipStreamSynchronize(s));
  constexpr int repeats=7;
  printf("%d",width);
  for(int round=0;round<5;round++){
   GPU(hipEventRecord(t0,s));
   for(int j=0;j<repeats;j++)GPU(hipGraphLaunch(exec,s));
   GPU(hipEventRecord(t1,s));GPU(hipEventSynchronize(t1));float dt;
   GPU(hipEventElapsedTime(&dt,t0,t1));
   printf(" %.4f",1000.f*dt/(repeats*L));
  }
  printf("\n");fflush(stdout);
  GPU(hipMemcpy(other.data(),dout,other.size()*sizeof(Out),hipMemcpyDeviceToHost));
  CHECK(!std::memcmp(host.data(),other.data(),sizeof(Out)*other.size()));
  GPU(hipGraphExecDestroy(exec));GPU(hipGraphDestroy(graph));
 }
 if(!ref)CHECK(fgetc(data.get())==EOF);
 return 0;
}
