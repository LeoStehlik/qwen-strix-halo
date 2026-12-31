// Two output rows per Wave32. Four 8-value products for each lane,
// followed by the same 8, 4, 2, 1 butterfly as the 16-lane release kernel.
// ACTIVE controls whether the output of the multiply rounds before the add.
template<int NT, int ROWS, bool ACTIVE>
__global__ void __launch_bounds__(NT) halo_q8_register_down(
        const unsigned long long* __restrict__ ptr, const int* __restrict__ starts,
        const int* __restrict__ groups, const int* __restrict__ dest,
        const Q81* __restrict__ inputs, float* __restrict__ result, size_t offset) {
    constexpr int row_stride = NT / 16;
    static_assert(2048 % (ROWS * row_stride) == 0);
    const int g = blockIdx.y;
    if (g >= *groups) return;
    const int first = starts[g], last = starts[g+1];
    if (first >= last) return;
    const int lane = threadIdx.x & 15;
    const int row = blockIdx.x * (ROWS * row_stride) + threadIdx.x / 16;
    const int bl = lane >> 2, off = (lane & 3) * 8;
    const auto* base = reinterpret_cast<const Q80*>(reinterpret_cast<const unsigned char*>(ptr[g]) + offset);
    unsigned int w0[ROWS][4],w1[ROWS][4];
    float wd[ROWS][4];
#pragma unroll
    for(int r=0;r<ROWS;++r) {
#pragma unroll
        for(int k=0;k<4;++k) {
            const Q80& w=base[(row+r*row_stride)*16+bl+4*k];
            w0[r][k]=ld32_a2(w.qs+off); w1[r][k]=ld32_a2(w.qs+off+4);
            wd[r][k]=__half2float(w.d);
        }
    }
    for(int j=first;j<last;++j) {
        float s[ROWS] = {};
#pragma unroll
        for(int k=0;k<4;++k) {
            const Q81& x=inputs[j*16+bl+4*k];
            const int* v=reinterpret_cast<const int*>(x.qs+off);
            const float xs=__low2float(x.ds);
#pragma unroll
            for(int r=0;r<ROWS;++r) {
                const int d=dot4_s8(w1[r][k],v[1],dot4_s8(w0[r][k],v[0],0));
                if constexpr(ACTIVE) {
                    float term=(wd[r][k]*xs)*float(d);
                    asm volatile("" : "+v"(term));
                    s[r]+=term;
                } else s[r]=fmaf(wd[r][k]*xs,float(d),s[r]);
            }
        }
        const int out=dest[j];
#pragma unroll
        for(int r=0;r<ROWS;++r) {
            float v=s[r];
#define HALO_ADD(X) v += __int_as_float(__builtin_amdgcn_update_dpp(0,__float_as_int(v),X,0xf,0xf,false))
            HALO_ADD(0x168); HALO_ADD(0x164); HALO_ADD(0x162); HALO_ADD(0x161);
#undef HALO_ADD
            if (lane==0) result[size_t(out)*2048+row+r*row_stride]=v;
        }
    }
}
