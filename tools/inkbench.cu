// Kernel lab for kernels/inkling.cu's decode path: one layer's weights with synthetic values (no model to load), each
// decode kernel timed at 1, 3 and 5 tokens, in microseconds and GB/s of weights read. Seconds to build and run, and
// small enough for Nsight Compute's kernel replay (ncu --kernel-name ... ./inkbench).
//   nvcc -O3 -arch=sm_86 -o /tmp/inkbench tools/inkbench.cu && /tmp/inkbench [iterations]
#include "../kernels/inkling.cu"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#define CK(x)                                                                                                      \
    do {                                                                                                           \
        cudaError_t e = (x);                                                                                       \
        if (e != cudaSuccess) {                                                                                    \
            fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e));                              \
            exit(1);                                                                                               \
        }                                                                                                          \
    } while (0)

template <class T>
T* dev_fill(size_t n, unsigned seed, T (*gen)(unsigned)) {
    std::vector<T> h(n);
    for (size_t i = 0; i < n; i++) h[i] = gen(seed * 2654435761u + (unsigned)i * 40503u);
    T* d;
    CK(cudaMalloc(&d, n * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
static uint8_t rnd_byte(unsigned h) { return (uint8_t)((h >> 13) ^ (h >> 5)); }
// E4M3 near 1 (exponent 7, any mantissa), E8M0 near 2^0
static uint8_t e4m3_one(unsigned h) { return (uint8_t)(0x38 | ((h >> 9) & 7)); }
static uint8_t e8m0_one(unsigned h) { return (uint8_t)(126 + ((h >> 11) & 1)); }
static float rnd_f(unsigned h) { return ((h >> 8) & 0xffff) / 65536.f - 0.5f; }
static uint16_t rnd_bf(unsigned h) {
    float f = rnd_f(h) * 0.05f;
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}
static float one(unsigned) { return 1.f; }
static float zero(unsigned) { return 0.f; }

// lab variants: the expert kernels with R rows per warp
template <int NT, int R>
__global__ void __launch_bounds__(256) lab_up(const float* x, const int* uexp, const int* ustart, const int* upair,
                                              const int* nu, const uint8_t* w, const uint8_t* sc, const float* f,
                                              float* act) {
    exp_up<true, NT, R>(x, uexp, ustart, upair, nu, w, sc, f, act);
}
template <int NT, int R>
__global__ void __launch_bounds__(256) lab_down(const float* act, const float* wt, const int* uexp, const int* ustart,
                                                const int* upair, const int* nu, const uint8_t* w, const uint8_t* sc,
                                                const float* f, float* y) {
    exp_down<true, NT, R>(act, wt, uexp, ustart, upair, nu, w, sc, f, y);
}

template <int NT, int RW>
__global__ void __launch_bounds__(256) lab_gemv(const float* x, const uint16_t* W, float* y, int n, int M, int K) {
    int r0 = (blockIdx.x * 8 + threadIdx.x / 32) * RW;
    if (r0 < M) gemv_rw<NT, RW>(x, K, W, y, M, n, M, K, 0, r0);
}

// lab: the read ceiling: stream `bytes` from w as uint4 with a trivial reduction
__global__ void lab_stream(const uint4* w, size_t n16, unsigned* out) {
    unsigned a = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = __ldg(w + i);
        a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x12345678) out[0] = a;
}
// the same with 8-byte loads (the expert kernels' width)
__global__ void lab_stream8(const uint2* w, size_t n8, unsigned* out) {
    unsigned a = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n8; i += (size_t)gridDim.x * blockDim.x) {
        uint2 v = __ldg(w + i);
        a ^= v.x ^ v.y;
    }
    if (a == 0x12345678) out[0] = a;
}

template <int K, int R, int NT>
__global__ void __launch_bounds__(256) lab_rows_v(const float* x, int xstride, const int* iexp, const int* ip0,
                                                  const int* ic, const int* ni, const int* upair, const uint8_t* w,
                                                  const uint8_t* sc, int rows, float* out) {
    int u = blockIdx.y;
    if (u >= *ni) return;
    __shared__ const float* xs[NT];
    int e = iexp[u], p0 = ip0[u], c = ic[u];
    if (threadIdx.x < c) xs[threadIdx.x] = x + (size_t)(upair[p0 + threadIdx.x] / TOPK) * xstride;
    __syncthreads();
    int r0 = (blockIdx.x * 8 + threadIdx.x / 32) * R, lane = threadIdx.x % 32;
    float acc[R][NT];
    exp_rows_v<true, K, R, NT>(w, sc, rows, e, r0, xs, c, lane, acc);
    if (lane == 0)
#pragma unroll
        for (int j = 0; j < R; j++)
#pragma unroll
            for (int t = 0; t < NT; t++) out[((size_t)u * rows + r0 + j) * NT + t] = acc[j][t];
}

struct Timer {
    cudaEvent_t a, b;
    Timer() { cudaEventCreate(&a), cudaEventCreate(&b); }
    template <class F>
    float us(F f, int it) {
        f();
        CK(cudaDeviceSynchronize());
        cudaEventRecord(a);
        for (int i = 0; i < it; i++) f();
        cudaEventRecord(b);
        CK(cudaEventSynchronize(b));
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        return ms * 1000.f / it;
    }
};

int main(int argc, char** argv) {
    int it = argc > 1 ? atoi(argv[1]) : 200;
    // experts of one NVFP4 layer
    size_t e13 = (size_t)NE * 2 * FF * H / 2, s13n = (size_t)NE * 2 * FF * H / 16;
    size_t e2 = (size_t)NE * H * FF / 2, s2n = (size_t)NE * H * FF / 16;
    uint8_t* w13 = dev_fill<uint8_t>(e13, 1, rnd_byte);
    uint8_t* s13 = dev_fill<uint8_t>(s13n, 2, e4m3_one);
    uint8_t* w2 = dev_fill<uint8_t>(e2, 3, rnd_byte);
    uint8_t* s2 = dev_fill<uint8_t>(s2n, 4, e4m3_one);
    float* fac = dev_fill<float>(NE, 5, one);
    float* rbias = dev_fill<float>(NE, 6, zero);
    // dense: the fused q/k/v/r/sink/gate products of a visit (9,624 rows x 2304) and o_proj (2304 x 3072)
    const int QKV = QW + KVD + KVD + NH * DREL + NH + QW;
    uint16_t* wqkv = dev_fill<uint16_t>((size_t)QKV * H, 7, rnd_bf);
    uint16_t* wo = dev_fill<uint16_t>((size_t)H * QW, 8, rnd_bf);
    float* x = dev_fill<float>((size_t)DEC_TOK * QW, 9, rnd_f);
    float* y = dev_fill<float>((size_t)DEC_TOK * QKV, 10, zero);
    float* act = dev_fill<float>((size_t)DEC_TOK * TOPK * FF, 11, rnd_f);
    float* yy = dev_fill<float>((size_t)DEC_TOK * TOPK * 2 * FF * 2, 12, zero);
    float* logits = dev_fill<float>((size_t)DEC_TOK * NE, 13, rnd_f);
    int *idx, *uexp, *ustart, *upair, *nu;
    float* wt;
    CK(cudaMalloc(&idx, DEC_TOK * TOPK * 4));
    CK(cudaMalloc(&wt, DEC_TOK * TOPK * 4));
    CK(cudaMalloc(&uexp, NE * 4));
    CK(cudaMalloc(&ustart, (NE + 1) * 4));
    CK(cudaMalloc(&upair, DEC_TOK * TOPK * 4));
    CK(cudaMalloc(&nu, 4));
    Timer tm;
    if (argc > 2 && !strcmp(argv[2], "tc")) {
        // tensor-core products vs the f32 GEMV: speed and the largest difference
        const int Ms[2] = {QKV, H}, Ks[2] = {H, QW};
        const uint16_t* Ws[2] = {wqkv, wo};
        for (int which = 0; which < 2; which++) {
            int M = Ms[which], K = Ks[which];
            size_t tiles = (size_t)((M + 15) / 16) * (K / 16);
            uint4* P;
            CK(cudaMalloc(&P, tiles * 512));
            tc_pack<<<tiles, 32>>>(Ws[which], P, M, K);
            float *y1, *y2;
            CK(cudaMalloc(&y1, 8 * M * 4));
            CK(cudaMalloc(&y2, 8 * M * 4));
            double bytes = (double)M * K * 2;
            for (int n : {1, 2, 3, 5, 8}) {
                float tg = tm.us([&] { gemv_t8<<<(M + 7) / 8, 256>>>(x, Ws[which], y1, n, M, K, 0); }, it);
                std::vector<float> a(8 * M), b(8 * M);
                CK(cudaMemcpy(a.data(), y1, 8 * M * 4, cudaMemcpyDeviceToHost));
                printf("%s n=%d  gemv %5.0f GB/s |", which ? "o  " : "qkv", n, bytes / tg / 1e3);
                auto one = [&](const char* name, auto launch) {
                    float t = tm.us(launch, it);
                    CK(cudaMemcpy(b.data(), y2, 8 * M * 4, cudaMemcpyDeviceToHost));
                    float md = 0;
                    for (int i = 0; i < n * M; i++) md = fmaxf(md, fabsf(a[i] - b[i]));
                    printf(" %s %5.0f GB/s (diff %.1e) |", name, bytes / t / 1e3, md);
                };
                int RT = (M + 15) / 16;
                one("k4", [&] { tc_r1_k4<<<dim3(RT, (n + 7) / 8), 128>>>(x, P, y2, n, M, K, 0); });
                one("k8", [&] { tc_r1_k8<<<dim3(RT, (n + 7) / 8), 256>>>(x, P, y2, n, M, K, 0); });
                printf("\n");
            }
        }
        return 0;
    }
    {
        unsigned* o;
        CK(cudaMalloc(&o, 4));
        for (double mb : {24.0, 48.0, 100.0, 300.0}) {
            size_t n = (size_t)(mb * 1e6);
            float t16 = tm.us([&] { lab_stream<<<82 * 8, 256>>>((const uint4*)w13, n / 16, o); }, it);
            float t8 = tm.us([&] { lab_stream8<<<82 * 8, 256>>>((const uint2*)w13, n / 8, o); }, it);
            printf("stream %5.0f MB: 16-byte loads %5.0f GB/s, 8-byte loads %5.0f GB/s\n", mb, n / t16 / 1e3, n / t8 / 1e3);
        }
    }
    printf("%-26s %3s %9s %9s\n", "kernel", "n", "us", "GB/s");
    int *iexp, *ip0, *ic, *ni;
    CK(cudaMalloc(&iexp, DEC_TOK * TOPK * 4));
    CK(cudaMalloc(&ip0, DEC_TOK * TOPK * 4));
    CK(cudaMalloc(&ic, DEC_TOK * TOPK * 4));
    CK(cudaMalloc(&ni, 4));
    for (int n : {1, 3, 5}) {
        dec_route<<<1, 512>>>(logits, rbias, idx, wt, uexp, ustart, upair, nu, n, iexp, ip0, ic, ni);
        int hnu;
        CK(cudaMemcpy(&hnu, nu, 4, cudaMemcpyDeviceToHost));
        double up_bytes = (double)hnu * (2 * FF * (H / 2 + H / 16)), down_bytes = (double)hnu * (H * (FF / 2 + FF / 16));
        auto row = [&](const char* name, float us, double bytes) {
            printf("%-26s %3d %9.1f %9.0f\n", name, n, us, bytes / us / 1e3);
        };
        int nt = n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : 8;
        // the single-token experts (exp_*_t1 take one token per expert), as the engine launches them
        if (n == 1) {
            float t_up = tm.us([&] {
                exp_up_fp4_t1<<<dim3(2 * FF / (8 * EXP_R(1)), n * TOPK), 256>>>(x, uexp, ustart, upair, nu, w13, s13, fac, act);
            }, it);
            row("exp_up_fp4", t_up, up_bytes);
            float t_dn = tm.us([&] {
                exp_down_fp4_t1<<<dim3(H / (8 * EXP_R(1)), n * TOPK), 256>>>(act, wt, uexp, ustart, upair, nu, w2, s2, fac, yy);
            }, it);
            row("exp_down_fp4", t_dn, down_bytes);
        }
        // dense products
        int rw = RW_OF(nt);
        float t_qkv = tm.us([&] {
            dim3 g((QKV + 8 * rw - 1) / (8 * rw));
            if (nt == 1) gemv_t1<<<g, 256>>>(x, wqkv, y, n, QKV, H, 0);
            else if (nt == 2) gemv_t2<<<g, 256>>>(x, wqkv, y, n, QKV, H, 0);
            else if (nt == 4) gemv_t4<<<g, 256>>>(x, wqkv, y, n, QKV, H, 0);
            else gemv_t8<<<g, 256>>>(x, wqkv, y, n, QKV, H, 0);
        }, it);
        row("gemv qkv (9624 x 2304)", t_qkv, (double)QKV * H * 2);
        float t_o = tm.us([&] {
            dim3 g((H + 8 * rw - 1) / (8 * rw));
            if (nt == 1) gemv_t1<<<g, 256>>>(x, wo, y, n, H, QW, 0);
            else if (nt == 2) gemv_t2<<<g, 256>>>(x, wo, y, n, H, QW, 0);
            else if (nt == 4) gemv_t4<<<g, 256>>>(x, wo, y, n, H, QW, 0);
            else gemv_t8<<<g, 256>>>(x, wo, y, n, H, QW, 0);
        }, it);
        row("gemv o (2304 x 3072)", t_o, (double)H * QW * 2);
        printf("%-26s %3d %9d\n", "distinct experts", n, hnu);
        // rows per warp swept
        auto sweep = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            auto one = [&](auto r_tag) {
                constexpr int R = decltype(r_tag)::value;
                float a = tm.us([&] { lab_up<NT, R><<<dim3(2 * FF / (8 * R), n * TOPK), 256>>>(x, uexp, ustart, upair, nu, w13, s13, fac, act); }, it);
                float b = tm.us([&] { lab_down<NT, R><<<dim3(H / (8 * R), n * TOPK), 256>>>(act, wt, uexp, ustart, upair, nu, w2, s2, fac, yy); }, it);
                printf("  R=%-2d up %7.1f us %5.0f GB/s | down %7.1f us %5.0f GB/s\n", R, a, up_bytes / a / 1e3, b, down_bytes / b / 1e3);
            };
            one(std::integral_constant<int, 1>{});
            one(std::integral_constant<int, 2>{});
            one(std::integral_constant<int, 4>{});
            one(std::integral_constant<int, 8>{});
            one(std::integral_constant<int, 16>{});
        };
        // work items of at most 2 tokens (dec_route's plan), the engine's multi-token experts
        {
            int hni;
            CK(cudaMemcpy(&hni, ni, 4, cudaMemcpyDeviceToHost));
            float a = tm.us([&] { item_up_fp4<<<dim3(2 * FF / (8 * ITEM_R), n * TOPK), 256>>>(x, iexp, ip0, ic, ni, upair, w13, s13, fac, act); }, it);
            float b = tm.us([&] { item_down_fp4<<<dim3(H / (8 * ITEM_R), n * TOPK), 256>>>(act, wt, iexp, ip0, ic, ni, upair, w2, s2, fac, yy); }, it);
            printf("  items (%d): up %7.1f us %5.0f GB/s | down %7.1f us %5.0f GB/s\n", hni, a, up_bytes / a / 1e3, b, down_bytes / b / 1e3);
            {
                float av = tm.us([&] { lab_rows_v<H, 8, 2><<<dim3(2 * FF / 64, n * TOPK), 256>>>(x, H, iexp, ip0, ic, ni, upair, w13, s13, 2 * FF, yy); }, it);
                float bv = tm.us([&] { lab_rows_v<FF, 8, 2><<<dim3(H / 64, n * TOPK), 256>>>(act, FF, iexp, ip0, ic, ni, upair, w2, s2, H, yy); }, it);
                printf("  items paired: up %7.1f us %5.0f GB/s | down %7.1f us %5.0f GB/s\n", av, up_bytes / av / 1e3, bv, down_bytes / bv / 1e3);
                float av4 = tm.us([&] { lab_rows_v<H, 4, 2><<<dim3(2 * FF / 32, n * TOPK), 256>>>(x, H, iexp, ip0, ic, ni, upair, w13, s13, 2 * FF, yy); }, it);
                float bv4 = tm.us([&] { lab_rows_v<FF, 4, 2><<<dim3(H / 32, n * TOPK), 256>>>(act, FF, iexp, ip0, ic, ni, upair, w2, s2, H, yy); }, it);
                printf("  items paired R4: up %7.1f us %5.0f GB/s | down %7.1f us %5.0f GB/s\n", av4, up_bytes / av4 / 1e3, bv4, down_bytes / bv4 / 1e3);
            }
        }
        // dense rows per warp swept
        {
            auto g1 = [&](auto nt_tag, auto rw_tag, const uint16_t* W, int M, int K) {
                constexpr int NT = decltype(nt_tag)::value, RW = decltype(rw_tag)::value;
                return tm.us([&] { lab_gemv<NT, RW><<<(M + 8 * RW - 1) / (8 * RW), 256>>>(x, W, y, n, M, K); }, it);
            };
            auto dsweep = [&](auto nt_tag) {
                for (int which = 0; which < 2; which++) {
                    const uint16_t* W = which ? wo : wqkv;
                    int M = which ? H : QKV, K = which ? QW : H;
                    float t1 = g1(nt_tag, std::integral_constant<int, 1>{}, W, M, K);
                    float t2 = g1(nt_tag, std::integral_constant<int, 2>{}, W, M, K);
                    float t4 = g1(nt_tag, std::integral_constant<int, 4>{}, W, M, K);
                    float t8 = g1(nt_tag, std::integral_constant<int, 8>{}, W, M, K);
                    double by = (double)M * K * 2;
                    printf("  %s RW 1/2/4/8: %5.0f %5.0f %5.0f %5.0f GB/s\n", which ? "o  " : "qkv", by / t1 / 1e3, by / t2 / 1e3, by / t4 / 1e3, by / t8 / 1e3);
                }
            };
            if (n == 1) dsweep(std::integral_constant<int, 1>{});
            else if (n == 3) {
                printf("  (NT=3)\n");
                dsweep(std::integral_constant<int, 3>{});
                printf("  (NT=4)\n");
                dsweep(std::integral_constant<int, 4>{});
            } else {
                printf("  (NT=5)\n");
                dsweep(std::integral_constant<int, 5>{});
                printf("  (NT=8)\n");
                dsweep(std::integral_constant<int, 8>{});
            }
        }
        if (nt == 1) sweep(std::integral_constant<int, 1>{});
        else if (nt == 4) sweep(std::integral_constant<int, 4>{});
        else sweep(std::integral_constant<int, 8>{});
    }
    return 0;
}
