// Test the built Qwen4 router on ties, descending logits and a sharply peaked reversed ranking.
// cc -I/usr/local/cuda/include tools/check_qwen4_router.c -lcuda -lm -o /tmp/check-router
// /tmp/check-router $(find target/release/build -name qwen4.ptx -print -quit)
#include <assert.h>
#include <cuda.h>
#include <math.h>
#include <stdio.h>
#define CHECK(x)                                                                                             \
    do {                                                                                                     \
        CUresult r = (x);                                                                                    \
        if (r) {                                                                                             \
            fprintf(stderr, "CUDA error %d line %d\n", r, __LINE__);                                         \
            return 1;                                                                                        \
        }                                                                                                    \
    } while (0)
int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s path/to/qwen4.ptx\n", argv[0]);
        return 2;
    }
    CUcontext ctx;
    CUmodule mod;
    CUfunction fn;
    CUdeviceptr l, i, w;
    CHECK(cuInit(0));
    CHECK(cuDevicePrimaryCtxRetain(&ctx, 0));
    CHECK(cuCtxSetCurrent(ctx));
    CHECK(cuModuleLoad(&mod, argv[1]));
    CHECK(cuModuleGetFunction(&fn, mod, "topk"));
    float logits[3][256], weights[3][16];
    int ids[3][16];
    for (int t = 0; t < 3; t++)
        for (int e = 0; e < 256; e++)
            logits[t][e] = t == 0 ? 0 : t == 1 ? -e * .1f : e * .75f;
    CHECK(cuMemAlloc(&l, sizeof logits));
    CHECK(cuMemAlloc(&i, sizeof ids));
    CHECK(cuMemAlloc(&w, sizeof weights));
    CHECK(cuMemcpyHtoD(l, logits, sizeof logits));
    void *args[] = {&l, &i, &w};
    CHECK(cuLaunchKernel(fn, 3, 1, 1, 256, 1, 1, 0, 0, args, 0));
    CHECK(cuMemcpyDtoH(ids, i, sizeof ids));
    CHECK(cuMemcpyDtoH(weights, w, sizeof weights));
    for (int t = 0; t < 3; t++) {
        double mass8 = 0, mass16 = 0, total = 0;
        for (int k = 0; k < 16; k++) {
            int e = t == 2 ? 255 - k : k;
            assert(ids[t][k] == e);
            mass16 += exp(logits[t][e]);
            if (k == 7)
                mass8 = mass16;
        }
        for (int k = 0; k < 16; k++) {
            double ref = exp(logits[t][ids[t][k]]) / mass16 * (mass16 / mass8);
            assert(fabs(weights[t][k] - ref) < 1e-6);
            total += weights[t][k];
        }
        printf("token %d: 16 IDs and weights pass, sum %.7f vs alpha %.7f\n", t, total, mass16 / mass8);
    }
}
