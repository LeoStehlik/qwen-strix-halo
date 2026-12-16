// Prototype search, CPU reduction probe and two-stream scheduling control.
// The production candidate and CTest live in the Strata fork.
#include <hip/hip_runtime.h>
#include "strata/prefill/gemm.hpp"
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cfloat>
#define CHECK(e)                                                                                             \
    do {                                                                                                     \
        hipError_t st_ = (e);                                                                                \
        if (st_ != hipSuccess) {                                                                             \
            fprintf(stderr, "line %d %s %s\n", __LINE__, #e, hipGetErrorString(st_));                        \
            exit(2);                                                                                         \
        }                                                                                                    \
    } while (0)
static uint32_t seed = 12345678;
uint32_t rand32() {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}
uint16_t val() {
    uint32_t r = rand32();
    return ((r & 1) << 15) | (((r >> 1) % 10 + 119) << 7) | ((r >> 8) & 127);
}
float widen(uint16_t h) {
    uint32_t r = (uint32_t)h << 16;
    float f;
    memcpy(&f, &r, 4);
    return f;
}
static constexpr int K = 8192, N = 4;
using F4 = float __attribute__((ext_vector_type(4)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));
__device__ __forceinline__ float f0(uint32_t x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float f1(uint32_t x) { return __uint_as_float(x & 0xffff0000u); }
template <int COL, int NW, int U, int PAT>
__global__ void dot3(const uint16_t *__restrict__ x, const uint16_t *__restrict__ w, float *__restrict__ y,
                     int m, int ld) {
    constexpr int SC = 4 / COL;
    constexpr int ROWS = NW * 32 / SC;
    __shared__ float part[2][NW * 32 * COL];
    int tid = threadIdx.x;
    int a = tid % (NW * 32);
    int z = tid / (NW * 32);
    if constexpr (PAT == 1) {
        a = tid / 3;
        z = tid % 3;
    }
    if constexpr (PAT == 2) {
        a = (tid % 32) + 32 * (tid / 96);
        z = (tid / 32) % 3;
    }
    int n = (a / ROWS) * COL;
    int r = blockIdx.x * ROWS + a % ROWS;
    const uint16_t *X = x + size_t(min(r, m - 1)) * ld;
    const uint16_t *W = w + n * K;
    float v[COL] = {};
#pragma unroll U
    for (int q = 0; q < 170; q++) {
        int k = q * 48 + 16 * z;
#pragma unroll
        for (int j = 0; j < 16; j += 8) {
            U4 xx = *reinterpret_cast<const U4 *>(X + k + j);
#pragma unroll
            for (int c = 0; c < COL; c++) {
                U4 ww = *reinterpret_cast<const U4 *>(W + c * K + k + j);
#pragma unroll
                for (int b = 0; b < 4; b++) {
                    v[c] = __fmaf_rn(f0(xx[b]), f0(ww[b]), v[c]);
                    v[c] = __fmaf_rn(f1(xx[b]), f1(ww[b]), v[c]);
                }
            }
        }
    }
    if (z < 2) {
#pragma unroll
        for (int j = 0; j < 16; j += 8) {
            U4 xx = *reinterpret_cast<const U4 *>(X + 8160 + z * 16 + j);
#pragma unroll
            for (int c = 0; c < COL; c++) {
                U4 ww = *reinterpret_cast<const U4 *>(W + c * K + 8160 + z * 16 + j);
#pragma unroll
                for (int b = 0; b < 4; b++) {
                    v[c] = __fmaf_rn(f0(xx[b]), f0(ww[b]), v[c]);
                    v[c] = __fmaf_rn(f1(xx[b]), f1(ww[b]), v[c]);
                }
                part[z][a * COL + c] = v[c];
            }
        }
    }
    __syncthreads();
    if (z == 2 && r < m) {
#pragma unroll
        for (int c = 0; c < COL; c++)
            y[r * 4 + n + c] = __fadd_rn(__fadd_rn(part[0][a * COL + c], part[1][a * COL + c]), v[c]);
    }
}

int main(int argc, char **argv) {
    int t = argc > 1 ? atoi(argv[1]) : 4096, ldx = argc > 2 ? atoi(argv[2]) : 8256,
        repeats = argc > 3 ? atoi(argv[3]) : 2;
    if (argc > 4)
        seed = atoi(argv[4]);
    if (t != 4096 || ldx != 8256 || repeats < 1 || repeats > 500 || !seed) {
        fprintf(stderr, "expected 4096 8256 repeats [nonzero seed]\n");
        return 2;
    }
    hipStream_t s;
    CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    {
        std::string err;
        strata::prefill::Gemm g;
        if (!g.init(s, 0, err)) {
            fprintf(stderr, "%s\n", err.c_str());
            return 2;
        }
        std::vector<uint16_t> x(t * ldx), w(N * K);
        for (auto &a : x)
            a = val();
        for (auto &a : w)
            a = val();
        std::vector<float> ref(t * N), out(t * N);
        uint16_t *X, *W;
        float *Y;
        CHECK(hipMalloc(&X, x.size() * 2));
        CHECK(hipMalloc(&W, w.size() * 2));
        CHECK(hipMalloc(&Y, out.size() * 4));
        CHECK(hipMemcpyAsync(X, x.data(), x.size() * 2, hipMemcpyHostToDevice, s));
        CHECK(hipMemcpyAsync(W, w.data(), w.size() * 2, hipMemcpyHostToDevice, s));
        hipEvent_t a, b;
        CHECK(hipEventCreate(&a));
        CHECK(hipEventCreate(&b));
        auto test = [&](const char *tag, auto launch, bool reference = false) {
            CHECK(hipMemsetAsync(Y, 0xff, out.size() * 4, s));
            launch();
            CHECK(hipGetLastError());
            CHECK(hipEventRecord(a, s));
            for (int i = 0; i < repeats; i++)
                launch();
            CHECK(hipGetLastError());
            CHECK(hipEventRecord(b, s));
            CHECK(hipMemcpyAsync(out.data(), Y, out.size() * 4, hipMemcpyDeviceToHost, s));
            CHECK(hipStreamSynchronize(s));
            float ms;
            CHECK(hipEventElapsedTime(&ms, a, b));
            if (reference)
                ref = out;
            int diff = 0;
            float mxd = 0;
            for (int i = 0; i < t * N; i++) {
                diff += memcmp(&out[i], &ref[i], 4) != 0;
                mxd = std::max(mxd, fabsf(out[i] - ref[i]));
            }
            printf("T=%d ldx=%d %s ms=%.5f diff=%d/%d max=%.9g y=%.9g\n", t, ldx, tag,
                   ms / std::max(1, repeats), diff, t * N, mxd, out[0]);
            fflush(stdout);
            if (diff)
                exit(9);
        };
        test("control", [&]() { g.bf16(X, W, Y, t, N, K, 0, 0, ldx); }, true);
        {
            int diff = 0;
            for (int i = 0; i < t * N; i++) {
                float z = 0;
                for (int k = 0; k < K; k++)
                    z = fmaf(widen(x[(i / 4) * ldx + k]), widen(w[(i % 4) * K + k]), z);
                diff += std::memcmp(&z, &ref[i], sizeof(float)) != 0;
                if (i == 0)
                    printf("scalar first=%.9g\n", z);
            }
            printf("scalar diff=%d\n", diff);
        }
        {
            std::vector<float> p(3 * t * N, 0);
            for (int m = 0; m < t; m++) {
                float a[3][4] = {};
                for (int k = 0; k < K; k++) {
                    int z = k / 16 % 3;
                    float v = widen(x[m * ldx + k]);
                    for (int n = 0; n < 4; n++)
                        a[z][n] = fmaf(v, widen(w[K * n + k]), a[z][n]);
                }
                for (int z = 0; z < 3; z++)
                    for (int n = 0; n < 4; n++)
                        p[(m * 4 + n) * 3 + z] = a[z][n];
            }
            for (int r = 0; r < 3; r++) {
                int diff = 0;
                for (int i = 0; i < t * N; i++) {
                    float z = (p[3 * i + r] + p[3 * i + (r + 1) % 3]) + p[3 * i + (r + 2) % 3];
                    diff += std::memcmp(&z, &ref[i], sizeof(float)) != 0;
                    if (i == 0)
                        printf("split %d first=%.9g ", r, z);
                }
                printf("diff=%d\n", diff);
                if (r == 0 && diff)
                    return 1;
            }
        }
#define RUN(C, NW, U, A)                                                                                     \
    test("dot3-" #C "-" #NW "-" #U "-" #A, [&]() {                                                           \
        constexpr int R = (NW) * 32 / 4 * (C);                                                               \
        dot3<C, NW, U, A><<<(t + R - 1) / R, 96 * (NW), 0, s>>>(X, W, Y, t, ldx);                            \
    })
        RUN(4, 1, 1, 0);
        RUN(4, 1, 2, 0);
        RUN(4, 1, 1, 1);
        RUN(4, 1, 2, 1);
        RUN(4, 2, 1, 2);
        RUN(2, 1, 1, 0);
        RUN(2, 1, 2, 0);
        RUN(2, 1, 1, 1);
        RUN(2, 1, 2, 1);
        RUN(2, 2, 1, 0);
        RUN(1, 1, 1, 0);
        RUN(1, 1, 2, 0);
        RUN(1, 1, 1, 1);
        RUN(1, 1, 2, 1);
        RUN(1, 4, 1, 0);
#undef RUN

        uint16_t *down;
        float *low;
        constexpr int L = 256;
        CHECK(hipMalloc(&down, K * L * 2));
        CHECK(hipMalloc(&low, t * L * 4));
        CHECK(hipMemcpyAsync(down, x.data(), K * L * 2, hipMemcpyHostToDevice, s));
        hipStream_t side;
        hipEvent_t ready, finished;
        CHECK(hipStreamCreateWithFlags(&side, hipStreamNonBlocking));
        CHECK(hipEventCreateWithFlags(&ready, hipEventDisableTiming));
        CHECK(hipEventCreateWithFlags(&finished, hipEventDisableTiming));
        auto mainop = [&]() { g.bf16(X, down, low, t, L, K, 0, 0, ldx); };
        auto inj = [&](hipStream_t stream) {
            dot3<4, 1, 1, 1><<<(t + 31) / 32, 96, 0, stream>>>(X, W, Y, t, ldx);
        };
        auto overlap = [&](bool lead) {
            CHECK(hipEventRecord(ready, s));
            CHECK(hipStreamWaitEvent(side, ready, 0));
            if (lead)
                inj(side);
            mainop();
            if (!lead)
                inj(side);
            CHECK(hipEventRecord(finished, side));
            CHECK(hipStreamWaitEvent(s, finished, 0));
        };
        test("gsu3", [&]() { inj(s); });
        test("down+inj", [&]() {
            mainop();
            inj(s);
        });
        test("parallel-early", [&]() { overlap(true); });
        test("parallel-late", [&]() { overlap(false); });
        test("inj+down", [&]() {
            inj(s);
            mainop();
        });
        test("down+inj", [&]() {
            mainop();
            inj(s);
        });
        CHECK(hipFree(down));
        CHECK(hipFree(low));

        CHECK(hipFree(X));
        CHECK(hipFree(W));
        CHECK(hipFree(Y));
        CHECK(hipEventDestroy(a));
        CHECK(hipEventDestroy(b));
        CHECK(hipEventDestroy(ready));
        CHECK(hipEventDestroy(finished));
        CHECK(hipStreamDestroy(side));
    }
    CHECK(hipStreamDestroy(s));
}
