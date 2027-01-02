struct FlashQ5Pair {
    float2 dm;
    int a, b, c, d;
};
__device__ __forceinline__ uint32_t flash_hi(uint32_t q) {
    // The four bits in the nibble occupy bit 4 of four consecutive bytes.
    return ((q & 15u) * 0x02040810u) & 0x10101010u;
}
__device__ __forceinline__ FlashQ5Pair flash_get(const block_q5_1* row,int k) {
    const auto* src=row+(k>>1);
    const uint32_t hi=uint32_t(get_int_b4(src->qh,0))>>((k&1)*8);
    const uint32_t a=get_int_b4(src->qs,(k&1)*2), b=get_int_b4(src->qs,(k&1)*2+1);
    constexpr uint32_t lo=0x0f0f0f0fu;
    return {__half22float2(src->dm),int((a & lo)|flash_hi(hi)),int((b & lo)|flash_hi(hi>>4)),
                 int(((a>>4)&lo)|flash_hi(hi>>16)),int(((b>>4)&lo)|flash_hi(hi>>20))};
}
__device__ __forceinline__ float flash_apply(const FlashQ5Pair& w,const block_q8_1* x,int k) {
    const auto* q=x+(k>>1);
    const int i=(k&1)*2;
    const int a=get_int_b4(q->qs,i), b=get_int_b4(q->qs,i+1), c=get_int_b4(q->qs,i+4), d=get_int_b4(q->qs,i+5);
    constexpr int one=0x01010101;
    const int m=ggml_cuda_dp4a(w.d,d,ggml_cuda_dp4a(w.c,c,ggml_cuda_dp4a(w.b,b,ggml_cuda_dp4a(w.a,a,0))));
    const int t=ggml_cuda_dp4a(one,d,ggml_cuda_dp4a(one,c,ggml_cuda_dp4a(one,b,ggml_cuda_dp4a(one,a,0))));
    const float s=__low2float(q->ds);
    return m*(w.dm.x*s)+t*(w.dm.y*s);
}
// 640 inputs yield 40 half-blocks. Recreate the lane-strided warp sum on
// smaller subgroups. The first eight lanes start with the k+32 contribution.
template<int Lanes,int NT,int R=1,bool Reuse=true>
__global__ void __launch_bounds__(NT) flash_down(const unsigned long long* __restrict__ grp_ptr,
            const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
            const int32_t* __restrict__ dst, const block_q8_1* __restrict__ hq,
            size_t down_off, float* __restrict__ out) {
    const int tid=threadIdx.x, t=tid%Lanes;
    constexpr int n=40/Lanes,rows=NT/Lanes;
    constexpr int groups=(n==5?5:n+1);
    const int r0=blockIdx.x*rows*R+tid/Lanes;
    static_assert(2560%(rows*R)==0 && sizeof(block_q5_1)==24);
    const int count=*n_groups;
    for(int g=blockIdx.y;g<count;g+=gridDim.y){
        const int lo=grp_start[g],hi=grp_start[g+1];
        if(lo>=hi)continue;
        const auto* w=reinterpret_cast<const block_q5_1*>(grp_ptr[g]+down_off)+r0*20;
        FlashQ5Pair pairs[R][groups];
        if constexpr(Reuse){
#pragma unroll
            for(int r=0;r<R;++r){
#pragma unroll
                for(int j=0;j<groups;++j)if(t+j*Lanes<40)pairs[r][j]=flash_get(w+r*rows*20,t+j*Lanes);
            }
        }
        for(int e=lo;e<hi;++e){
#pragma unroll
            for(int r=0;r<R;++r) {
                float v[groups]={};
#pragma unroll
                for(int j=0;j<groups;++j) {
                    const int k=t+j*Lanes;
                    if(k<40)v[j]=flash_apply(Reuse?pairs[r][j]:flash_get(w+r*rows*20,k),hq+e*20,k);
                }
                float acc=0;
                if constexpr(Lanes==8)acc=__fadd_rn(__fadd_rn(__fadd_rn(v[0],v[4]),v[2]),__fadd_rn(v[1],v[3]));
                if constexpr(Lanes==16)acc=__fadd_rn(__fadd_rn(v[0],v[2]),v[1]);
                if constexpr(Lanes==32)acc=__fadd_rn(v[0],v[1]);
                if constexpr(Lanes==32)acc=warp_sum(acc);
                else acc=subwarp_sum<Lanes>(acc);
                if(!t)out[dst[e]*2560+r0+r*rows]=acc;
            }
        }
    }
}
