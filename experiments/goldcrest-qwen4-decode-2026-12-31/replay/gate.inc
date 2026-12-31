// Decode-only Q8_0 gate and up. Keep the 32-lane accumulation order of
// the grouped worker. Load activations directly. No cooperative input
// staging or reuse barrier. The last barrier transposes 32 grouped outputs
// to one wave which performs the original Q8_1 pack.
template <int NT,int P,int U,bool ROUND>
__global__ void __launch_bounds__(NT) halo_q8_gu_direct(
        const unsigned long long* __restrict__ ptr, const int* __restrict__ starts,
        const int* __restrict__ groups, const int* __restrict__ token,
        const Q81* __restrict__ x, Q81* __restrict__ out, size_t up_bytes) {
    constexpr int NW=NT/32;
    static_assert(NW>=8 && 32%NW==0 && 32%(NW*P)==0);
    const int g=blockIdx.y;
    if(g>=*groups)return;
    const int i=starts[g], end=starts[g+1];
    if(i>=end)return;
    const int count=end-i;
    const int lane=threadIdx.x&31, wave=threadIdx.x>>5;
    const int off=(lane&3)*8, tile=lane>>2;
    const auto* src=reinterpret_cast<const unsigned char*>(ptr[g]);
    const auto* gate=reinterpret_cast<const Q80*>(src);
    const auto* up=reinterpret_cast<const Q80*>(src+up_bytes);
    __shared__ float packed[8][64];
    auto compute=[&](auto cols, int start) {
        constexpr int C=decltype(cols)::value;
        const Q81* vx[C];
#pragma unroll
        for(int j=0;j<C;++j)vx[j]=x+token[i+start+j]*64;
#pragma unroll 1
        for(int m=0;m<32;m+=P*NW) {
            float acc[2*P][C]={};
#pragma unroll U
            for(int k=0;k<8;++k) {
                const int b=tile+k*8;
                int a0[C],a1[C];float sx[C];
#pragma unroll
                for(int j=0;j<C;++j) {
                    const Q81& h=vx[j][b];
                    const int* v=reinterpret_cast<const int*>(h.qs+off);
                    a0[j]=v[0];a1[j]=v[1];sx[j]=__low2float(h.ds);
                }
#pragma unroll
                for(int r=0;r<2*P;++r) {
                    const int row=blockIdx.x*32+wave+m+(r%P)*NW;
                    const Q80& t=(r>=P?up:gate)[row*64+b];
                    int w0=ld32_a2(t.qs+off), w1=ld32_a2(t.qs+off+4);
                    float d=__half2float(t.d);
#pragma unroll
                    for(int j=0;j<C;++j) {
                        const int s=dot4_s8(w1,a1[j],dot4_s8(w0,a0[j],0));
                        if constexpr(ROUND) {
                            float term=(d*sx[j])*float(s);
                            asm volatile("" : "+v"(term));
                            acc[r][j]+=term;
                        } else acc[r][j]=fmaf(d*sx[j],float(s),acc[r][j]);
                    }
                }
            }
#pragma unroll
            for(int r=0;r<2*P;++r) {
#pragma unroll
                for(int j=0;j<C;++j) {
                    float sum=warp_sum(acc[r][j]);
                    if(lane==0)packed[start+j][(r>=P?32:0)+wave+m+(r%P)*NW]=sum;
                }
            }
        }
    };
    int j=0;
    for(;j+2<=count;j+=2) compute(std::integral_constant<int,2>{},j);
    if(j<count)compute(std::integral_constant<int,1>{},j);
    __syncthreads();
    if(wave<count) {
        float a=packed[wave][lane],b=packed[wave][lane+32];
        float v=(a/(1.0f+__expf(-a)))*b;
        const float peak=warp_max(fabsf(v));
        const float sum=warp_sum(v);
        const float scale=q8_1_finite(peak/127.0f);
        Q81& dst=out[(i+wave)*16+blockIdx.x];
        dst.qs[lane]=q8_1_quant(v,scale,peak);
        if(!lane)dst.ds=q8_1_ds(scale,sum);
    }
}
