// Decode-only Q8_0 dot product experiments. Each wave computes one output row.
// Changing issue order may not change FMA, block ownership or reduction order.
template<int NC, int WAVES, int PACK>
__global__ void __launch_bounds__(WAVES * 32)
halo_q8_planes(const void* __restrict__ W, const Q81* __restrict__ X,
              float* __restrict__ Y, int blocks, int rows) {
    const int row = blockIdx.x * WAVES + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int offset = (lane & 3) * 8;
    const int2* weights = static_cast<const int2*>(W) + (size_t)row * blocks * 4;
    const half* scales = reinterpret_cast<const half*>(static_cast<const int2*>(W) + (size_t)rows*blocks*4)
                        + (size_t)row*blocks;
    float sum[NC] = {};
    // The launcher checks K % (8 * PACK * 32) == 0.
    for (int base = 0; base < blocks; base += 8 * PACK) {
        int lo[PACK],hi[PACK];
        float ds[PACK];
#pragma unroll
        for (int i = 0; i < PACK; ++i) {
            const int bi = base + (lane>>2) + i*8;
            const int2 vals = weights[4*bi + (lane&3)];
            lo[i] = vals.x;
            hi[i] = vals.y;
            ds[i] = __half2float(scales[bi]);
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
