#include <algorithm>
#include <limits>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <immintrin.h>
// Least-squares projection onto a block of 32 signed Q4_0 codes.
// Original scaling is among candidates. Ranking uses rounded FP16 scales.
static inline float fp16(float x) {return _cvtsh_ss(_cvtss_sh(x,_MM_FROUND_TO_NEAREST_INT));}
static inline __m512 sum2(__m512 a0,__m512 a1,__m512 b0,__m512 b1){return _mm512_fmadd_ps(a0,b0,_mm512_mul_ps(a1,b1));}
extern "C" double fitq(const float* x,uint8_t* out,int64_t N,int mode,const float* importance,int K){
    double total=0;
#pragma omp parallel for reduction(+:total) schedule(static)
    for (int64_t j=0;j<N;j++){
        const float* p=x+32*j;
        const __m512 m=_mm512_loadu_ps(p),n=_mm512_loadu_ps(p+16);
        const float mx=_mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(m),_mm512_abs_ps(n)));
        uint8_t* d=out+18*j;
        if(!mx){memset(d,0,2);memset(d+2,0x88,16);continue;}
        float best=std::numeric_limits<float>::max(),scale=0;
        __m512 qa=_mm512_setzero_ps(),qb=_mm512_setzero_ps();
        auto ones=_mm512_set1_ps(1.f);
        __m512 a=ones,b=ones;
        if(mode&1){const auto* wt=importance+(j%K)*32;a=_mm512_loadu_ps(wt);b=_mm512_loadu_ps(wt+16);}
        if(mode&2){a=_mm512_mul_ps(a,_mm512_add_ps(_mm512_abs_ps(m),_mm512_set1_ps(.125f*mx)));
                   b=_mm512_mul_ps(b,_mm512_add_ps(_mm512_abs_ps(n),_mm512_set1_ps(.125f*mx)));}
        const auto am=_mm512_mul_ps(a,m),bn=_mm512_mul_ps(b,n);
        const auto lo=_mm512_set1_ps(-8.f), hi=_mm512_set1_ps(7.f);
        auto quant=[&](__m512 v,__m512 inv) {
            __m512 z=_mm512_mul_ps(inv,v);
            return _mm512_min_ps(hi,_mm512_max_ps(lo,_mm512_roundscale_ps(z,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC)));
        };
        auto consider=[&](float v,int improve) {
            for(int q=0;q<improve;q++){
                const auto inv=_mm512_set1_ps(1.f/v);
                const auto g=quant(m,inv),h=quant(n,inv);
                float xy=_mm512_reduce_add_ps(sum2(g,h,am,bn));
                float xx=_mm512_reduce_add_ps(sum2(_mm512_mul_ps(g,g),_mm512_mul_ps(h,h),a,b));
                if(xx==0)break;
                float sv=fp16(xy/xx);
                if(!sv)break;
                __m512 vv=_mm512_set1_ps(sv);
                const auto e=_mm512_fmsub_ps(g,vv,m),f=_mm512_fmsub_ps(h,vv,n);
                float err=_mm512_reduce_add_ps(sum2(_mm512_mul_ps(e,e),_mm512_mul_ps(f,f),a,b));
                if(err<best){best=err;scale=sv;qa=g;qb=h;}
                if(sv==v)break;
                v=sv;
            }
        };
        for(int i=0;i<2;++i){
            const auto peak=mx*(i?-1.0f:1.0f);
            for (float den=6;den<10.51f;den+=.25f)consider(peak/den,1);
        }
        consider(scale,5);
        auto sc=_cvtss_sh(scale,_MM_FROUND_TO_NEAREST_INT);std::memcpy(d,&sc,2);
        auto lo4=_mm512_add_epi32(_mm512_cvtps_epi32(qa),_mm512_set1_epi32(8));
        auto hi4=_mm512_add_epi32(_mm512_cvtps_epi32(qb),_mm512_set1_epi32(8));
        _mm_storeu_si128((__m128i*)(d+2),_mm512_cvtepi32_epi8(_mm512_or_epi32(lo4,_mm512_slli_epi32(hi4,4))));
        total+=best;
    }
    return total;
}
