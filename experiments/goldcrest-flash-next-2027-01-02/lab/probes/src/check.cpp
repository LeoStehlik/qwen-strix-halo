#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <cmath>
#include <cstring>
#include <cassert>
namespace strata::kernels {bool halo_flash_project(const void*,const void*,const void*,float*,float*,void*,const int32_t*,float*,int*);}
#define HIP(f) do { hipError_t e = f; if(e!=hipSuccess) {fprintf(stderr,"%s: %s\n",#f,hipGetErrorString(e));return 1;} } while(0)
struct Record {
 int32_t meta[16],tokens[112]; float score[112]; uint8_t x[20160];
};
static_assert(sizeof(Record)==21120);
static constexpr size_t pad=512;
struct Buffer {
 uint8_t* d; size_t len;
 void get(size_t n,const char* path=nullptr) {
  len=n;
  if(hipMalloc((void**)&d,n+pad*2)!=hipSuccess||hipMemset(d,0x93,n+pad*2)!=hipSuccess)abort();
  d+=pad;
  if(!path)return;
  FILE *fp=fopen(path,"rb"); assert(fp);
  std::vector<uint8_t> v(n);
  assert(fread(v.data(),1,n,fp)==n&&fgetc(fp)==EOF);fclose(fp);
  if(hipMemcpy(d,v.data(),n,hipMemcpyHostToDevice)!=hipSuccess)abort();
 }
 void verify(){
  uint8_t host[pad];
  for(auto p:{d-pad,d+len}){
   if(hipMemcpy(host,p,pad,hipMemcpyDeviceToHost)!=hipSuccess)abort();
   for(auto b:host)assert(b==0x93);
  }
  if(hipFree(d-pad)!=hipSuccess)abort();
 }
};
int main(int argc,char** argv){
 assert(argc==6);
 constexpr int n=106299,G=(n+255)/256;
 Buffer w,p,x,ap,out,ids,scores,toks;
 w.get(size_t(n)*80*34,argv[1]);p.get(16003376,argv[2]);x.get(20160);
 ap.get(7*(n+8*G)*4);out.get(7*n*4);ids.get(n*4,argv[3]);scores.get(112*4);toks.get(112*4);
 FILE* inputs=fopen(argv[4],"rb"),*results=fopen(argv[5],"wbx");assert(inputs&&results);
 Record r;
 int count=0;
 while(fread(&r,sizeof r,1,inputs)){
  HIP(hipMemcpy(x.d,r.x,20160,hipMemcpyHostToDevice));
  assert(strata::kernels::halo_flash_project(w.d,p.d,x.d,(float*)ap.d,(float*)out.d,nullptr,(const int32_t*)ids.d,(float*)scores.d,(int*)toks.d));
  HIP(hipGetLastError());
  HIP(hipMemcpy(r.tokens,toks.d,112*4,hipMemcpyDeviceToHost));
  HIP(hipMemcpy(r.score,scores.d,112*4,hipMemcpyDeviceToHost));
  for(int j=0;j<112;j++){
   assert(r.tokens[j]>=0&&r.tokens[j]<248320&&std::isfinite(r.score[j]));
   if(j%16)assert(r.score[j]<=r.score[j-1]);
   for(int k=j/16*16;k<j;k++)assert(r.tokens[j]!=r.tokens[k]);
  }
  assert(fwrite(r.tokens,112*8,1,results)==1);count++;
 }
 assert(feof(inputs)&&count>0);fclose(inputs);fclose(results);
 for(auto* b:{&w,&p,&x,&ap,&out,&ids,&scores,&toks})b->verify();
 printf("%d input records, guards intact\n",count);
}
