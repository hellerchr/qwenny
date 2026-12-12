// GSQ-RCO expert rows, directly from the GGUF's IQ blocks. Each lane decodes
// eight consecutive weights from one codebook index (two for IQ3).
#pragma once
#include "iq_grids.cuh"

extern "C" __global__ void embed_bf(const __nv_bfloat16* E, const int* ids, float* h, int copies) {
    const __nv_bfloat16* src = E + (size_t)ids[blockIdx.x] * H;
    float* o = h + (size_t)blockIdx.x * copies * H;
    for (int c = threadIdx.x; c < H; c += 256) {
        float v = __bfloat162float(src[c]);
        for (int i = 0; i < copies; i++) o[i * H + c] = v;
    }
}

template<int T> __device__ constexpr int iq_bytes() {
    return T == 16 ? 66 : T == 17 ? 74 : T == 18 ? 98 : T == 21 ? 110 : T == 22 ? 82 : 56;
}
struct IQ8 { uint32_t lo, hi; float d; };
__device__ __forceinline__ uint32_t iq_signed(uint32_t q, unsigned signs) {
    unsigned mask = ((signs & 15) * 0x00204081u) & 0x01010101u;
    mask *= 255u;
    return __vsub4(q ^ mask, mask);
}
template<int T>
__device__ __forceinline__ IQ8 iq_values(const uint8_t* b, int i) {
    int j = i / 4, l = i % 4;
    const uint16_t* h = (const uint16_t*)b;
    uint64_t v = 0;
    unsigned signs = 0;
    float d = __half2float(*(const __half*)b);
    if (T == 29) {
        const uint16_t* s = h + 24;
        uint16_t u = (s[0] >> 12) | ((s[1] >> 8) & 240) | ((s[2] >> 4) & 3840) | (s[3] & 61440);
        int a = (s[i/8] >> (3 * ((i/2) % 4))) & 7;
        int hi = b[32 + i/2] >> (4 * (i%2));
        v = iq1s_grid[b[i] | ((hi & 7) << 8)];
        unsigned offset = (hi & 8) ? 0xffffffffu : 0x01010101u;
        return {__vadd4(((uint32_t)v << 3) & 0xf8f8f8f8u, offset),
                __vadd4(((uint32_t)(v >> 32) << 3) & 0xf8f8f8f8u, offset),
                __half2float(__ushort_as_half(u)) * (2*a+1) * 0.125f};
    }
    if (T == 16 || T == 18) {
        int k = T == 16 ? 3 + j*4 : 33 + j*2;
        unsigned aux = h[k] | ((unsigned)h[k+1] << 16);
        signs = (aux >> (7*l)) & 127;
        signs |= (__popc(signs) & 1) << 7;
        d *= (0.5f + (aux >> 28)) * (T == 16 ? 0.25f : 0.5f);
        if (T == 16) v = iq2xxs_grid[b[2 + j*8 + l]];
        else v = iq3xxs_grid[b[2 + i*2]] | ((uint64_t)iq3xxs_grid[b[3 + i*2]] << 32);
    }
    if (T == 17 || T == 22) {
        int a = (b[(T == 17 ? 66 : 74) + j] >> (4 * (l/2))) & 15;
        d *= (0.5f + a) * 0.25f;
        if (T == 17) {
            unsigned w = h[1+i];
            v = iq2xs_grid[w & 511];
            signs = w >> 9;
            signs |= (__popc(signs) & 1) << 7;
        } else {
            v = iq2s_grid[b[2+i] | (((b[66+j] >> (2*l)) & 3) << 8)];
            signs = b[34+i];
        }
    }
    if (T == 21) {
        int hi = b[66+j] >> (2*l);
        v = iq3s_grid[b[2 + i*2] | ((hi & 1) << 8)] |
            ((uint64_t)iq3s_grid[b[3 + i*2] | ((hi & 2) << 7)] << 32);
        signs = b[74+i];
        d *= 1 + 2 * ((b[106 + j/2] >> (4 * (j%2))) & 15);
    }
    return {iq_signed((uint32_t)v, signs), iq_signed(v >> 32, signs >> 4), d};
}

// One warp per row. Input in registers across the gate and up rows.
__device__ __forceinline__ float iq_dot(IQ8 v, const float* x) {
    float s = 0.f;
#pragma unroll
    for (int i=0; i<8; ++i) s += (float)(int8_t)((i < 4 ? v.lo : v.hi) >> (8*(i%4))) * x[i];
    return s * v.d;
}
template<int T>
__device__ __forceinline__ void iq_up(const uint8_t* wg, const uint8_t* wu, const float* x,
    const int* idx, const float* wsg, float* sg, float* act) {
    __shared__ float xt[8][257], sh[32];
    int pair = blockIdx.y, t = pair / TOPK, e = idx[pair];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, u = blockIdx.x * 16 + 2 * warp;
    const float* xr = x + (size_t)t * H;
    for (int c = threadIdx.x; c < H; c += 256) xt[c%8][c/8] = xr[c];
    if (blockIdx.x == 0 && pair % TOPK == 0) {
        float d = 0.f;
        for (int c = threadIdx.x; c < H; c += 256) d += xr[c] * wsg[c];
        d = block_sum(d, sh);
        if (threadIdx.x == 0) sg[t] = sigm(d);
    }
    __syncthreads();
    float a[4] = {};
#pragma unroll 2
    for (int k = 0; k < H/256; ++k) {
        float vec[8];
#pragma unroll
        for (int i=0;i<8;i++) vec[i] = xt[i][32*k+lane];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint8_t* p = (r < 2 ? wg : wu) + ((e*FF + u + (r&1))*(H/256) + k)*iq_bytes<T>();
            a[r] += iq_dot(iq_values<T>(p, lane), vec);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) a[i] = warp_sum(a[i]);
    if (lane < 2) {
        float g = lane ? a[1] : a[0], v = lane ? a[3] : a[2];
        act[(size_t)pair*FF + u + lane] = g * sigm(g) * v;
    }
}
template<int T>
__device__ __forceinline__ void iq_down(const uint8_t* wd, const float* act, const int* idx, const float* wt,
    const float* sg, const float* sh_out, float* out) {
    __shared__ float a[8][TOPK * FF / 8 + 1];
    int t = blockIdx.y, lane = threadIdx.x%32, row = blockIdx.x * 16 + 4*(threadIdx.x/32) + lane/8;
    for (int c=threadIdx.x; c<TOPK*FF; c+=128) a[c%8][c/8] = act[t*TOPK*FF+c];
    __syncthreads();
    float sum = 0.f;
#pragma unroll 2
    for (int k=0;k<TOPK;++k) {
        int e = idx[t*TOPK+k];
        const uint8_t* p = wd + (e*H+row)*(FF/256)*iq_bytes<T>();
        float dot = 0.f;
#pragma unroll
        for (int j=0;j<FF/64;++j) {
            float vec[8];
#pragma unroll
            for (int i=0;i<8;i++) vec[i] = a[i][k*(FF/8)+8*j+lane%8];
            dot += iq_dot(iq_values<T>(p+(j/4)*iq_bytes<T>(), (j%4)*8+lane%8), vec);
        }
        sum += wt[t*TOPK+k]*dot;
    }
    for (int i=1;i<=4;i*=2) sum += __shfl_xor_sync(0xffffffff,sum,i);
    if (lane%8==0) out[t*H+row] = sum + sg[t]*sh_out[t*H+row];
}
#define IQ_KERNELS(name, T) \
extern "C" __global__ void __launch_bounds__(256) up_##name(const uint8_t* g, const uint8_t* u, const float* x, \
    const int* idx, const float* w, float* sg, float* act) { iq_up<T>(g,u,x,idx,w,sg,act); } \
extern "C" __global__ void __launch_bounds__(128) down_##name(const uint8_t* d, const float* a, const int* idx, \
    const float* w, const float* sg, const float* sh, float* out) { iq_down<T>(d,a,idx,w,sg,sh,out); }
IQ_KERNELS(IQ2_XXS,16)
IQ_KERNELS(IQ2_XS,17)
IQ_KERNELS(IQ3_XXS,18)
// IQ3_S codes are signed odd integers -15..15. Pack (code + 15) / 2
// in the Q4_K nibble order, retaining the original fp16 d and all eight
// exact scale multipliers. This is a layout change, not requantization.
// Each warp packs one group of 256. Two sets of four lanes form a 64.
extern "C" __global__ void pack_iq3(const uint8_t* src, uint8_t* dst) {
    int i = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint8_t* b = src + i * 110;
    uint8_t* p = dst + i * 144;
    IQ8 v = iq_values<21>(b, lane);
    if (lane < 2) p[lane] = b[lane];
    if (lane < 8) p[2+lane] = 1 + 2 * ((b[106 + lane/2] >> (4 * (lane%2))) & 15);
    uint32_t lo = __vadd4(v.lo, 0x0f0f0f0fu) >> 1;
    uint32_t hi = __vadd4(v.hi, 0x0f0f0f0fu) >> 1;
    uint32_t a = __shfl_xor_sync(0xffffffff, lo, 4), c = __shfl_xor_sync(0xffffffff, hi, 4);
    if (!(lane & 4)) *(uint2*)(p + 16 + (lane/8)*32 + (lane%4)*8) = make_uint2(lo | (a << 4), hi | (c << 4));
}
IQ_KERNELS(IQ2_S,22)
IQ_KERNELS(IQ1_M,29)
#undef IQ_KERNELS
