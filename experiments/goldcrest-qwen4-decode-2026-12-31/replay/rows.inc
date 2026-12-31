// Decode-only fixed input shape. The same 256 owners see four BF16 pairs
// apiece, in release order. Materialise just the eight active wave sums.
template<int T, int Rows>
__global__ void __launch_bounds__(256) halo_bf16_short(
        const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
        float* __restrict__ y, int64_t ldy, int n_out,
        const uint16_t* w_aux, float* y_aux, int64_t ldy_aux) {
    constexpr int M = Rows * T;
    constexpr int P = s26ts::pow2_ceil(M);
    static_assert(T > 0 && M <= 32);
    const int tid = threadIdx.x, lane = tid & 31;
    const int o = blockIdx.x * Rows;
    const bool aux = o >= n_out;
    const auto* wp = reinterpret_cast<const uint32_t*>(aux ? w_aux : w + size_t(o) * 2048);
    __shared__ float part[M][8];
    float sum[P] = {};
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int p = b * 256 + tid;
        float2 in[T];
#pragma unroll
        for (int j = 0; j < T; ++j)
            in[j] = reinterpret_cast<const float2*>(x + size_t(j) * ldx)[p];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (r > 0 && aux) break;
            const uint32_t u = wp[r * 1024 + p];
            const float lo = __uint_as_float(u << 16);
            const float hi = __uint_as_float(u & 0xffff0000u);
#pragma unroll
            for (int j = 0; j < T; ++j) {
                float& s = sum[r*T+j];
                s = __fmaf_rn(lo, in[j].x, s);
                s = __fmaf_rn(hi, in[j].y, s);
            }
        }
    }
    const int i = s26ts::tsum_token<P>(lane);
    const bool owner = lane == s26ts::tsum_lane<P>(i) && i < M;
    const float h = s26ts::tsum<P>(sum, lane);
    if (owner) part[i][tid >> 5] = h;
    __syncthreads();
    if (tid >= 32) return;
#pragma unroll
    for (int j = 0; j < P; ++j)
        sum[j] = j < M && lane < 8 ? part[j][lane] : 0.0f;
    const float z = s26ts::tsum<P>(sum, lane);
    if (owner) {
        if (!aux) y[size_t(i % T) * ldy + o + i / T] = z;
        else if (i < T) y_aux[size_t(i) * ldy_aux] = z;
    }
}

template<int R>
void halo_bf16_launch(const float* x, int64_t ldx, const uint16_t* w, float* y,
        int64_t ldy, int n_out, int n_tok, cudaStream_t st,
        const uint16_t* w_aux, float* y_aux, int64_t ldy_aux) {
    const unsigned grid = n_out / R + int(w_aux != nullptr);
#define GC_SHORT(T) case T: halo_bf16_short<T, R><<<grid,256,0,st>>>(x,ldx,w,y,ldy,n_out,w_aux,y_aux,ldy_aux); break
    switch (n_tok) {
        GC_SHORT(1); GC_SHORT(2); GC_SHORT(3); GC_SHORT(4);
        GC_SHORT(5); GC_SHORT(6); GC_SHORT(7); GC_SHORT(8);
    }
#undef GC_SHORT
}
