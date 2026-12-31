// Decode-only Q8_0 dot product experiments. Each wave computes one output row.
// Changing issue order may not change FMA, block ownership or reduction order.
template<int NC, int WAVES, int PACK>
__global__ void __launch_bounds__(WAVES * 32)
halo_q8_sweep(const Q80* __restrict__ W, const Q81* __restrict__ X,
              float* __restrict__ Y, int blocks, int rows) {
    const int row = blockIdx.x * WAVES + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int offset = (lane & 3) * 8;
    const Q80* weights = W + (size_t) row * blocks;
    float sum[NC] = {};
    // The launcher checks K % (8 * PACK * 32) == 0.
    for (int base = 0; base < blocks; base += 8 * PACK) {
        int lo[PACK],hi[PACK];
        float ds[PACK];
#pragma unroll
        for (int i = 0; i < PACK; ++i) {
            const Q80& b = weights[base + (lane >> 2) + i * 8];
            lo[i] = (int) ld32_a2(b.qs + offset);
            hi[i] = (int) ld32_a2(b.qs + offset + 4);
            ds[i] = __half2float(b.d);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int i = 0; i < PACK; ++i) {
                const Q81& a = X[(size_t) c * blocks + base + (lane >> 2) + i * 8];
                const int* v = reinterpret_cast<const int*>(a.qs + offset);
                int q = dot4_s8(lo[i], v[0], 0);
                q = dot4_s8(hi[i], v[1], q);
                sum[c] = fmaf(ds[i] * __low2float(a.ds), (float)q, sum[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = wsum32(sum[c]);
        if (!lane) Y[(size_t)c * rows + row] = v;
    }
}
