#pragma once
// Dense matrix products with f32 inputs on the tensor cores, from kernels/inkling.cu (the same code): decode-sized
// steps take tc_r* / tc_seg_* (bf16 tiles from tc_pack, or Q8_0 matrices in Q8B blocks), prompt steps tcg_pack then
// tcg_mm / tcg_mm_q8 / tcg2_q8. y has rows = the matrix rows (ystride M) unless a Seg says otherwise.
struct Seg {
    const uint16_t* w;
    const float* x;
    float* y;
    int rows, K, xstride, ystride, block0, add;
};
#define MAXSEG 12
struct Segs {
    Seg s[MAXSEG];
    int count;
};
__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *(uint32_t*)&h;
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// Repack W [M][K] bf16 row-major into tiles [ceil(M / 16)][K / 16][32 lanes][4 x u32] (rows past M zero)
extern "C" __global__ void tc_pack(const uint16_t* W, uint4* P, int M, int K) {
    int tile = blockIdx.x, lane = threadIdx.x;  // tile = rt * (K / 16) + kt
    int NKT = K / 16, rt = tile / NKT, kt = tile % NKT, g = lane >> 2, q = lane & 3;
    auto at = [&](int r, int c) -> uint32_t {
        int row = rt * 16 + r, col = kt * 16 + c;
        if (row >= M) return 0;
        const uint16_t* p = W + (size_t)row * K + col;
        return (uint32_t)p[0] | ((uint32_t)p[1] << 16);
    };
    P[(size_t)tile * 32 + lane] = make_uint4(at(g, 2 * q), at(g + 8, 2 * q), at(g, 2 * q + 8), at(g + 8, 2 * q + 8));
}

// y[t][row] (+)= x[t] . W[row] for a block's R row tiles and up to 8 NT tokens (NT tiles of 8, the weights read once
// for all of them), K split over KS warps
template <int R, int KS, int SPLIT, int NT>
__device__ __forceinline__ void tc_gemv(const float* __restrict__ x, int xstride, const uint4* __restrict__ P,
                                        float* __restrict__ y, int ystride, int n, int M, int K, int add, int rt0) {
    __shared__ float red[KS][R][16][8 * NT];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, q = lane & 3;
    // K split over the block's KS warps and the grid's z blocks (each z its own partial y: see TC)
    int NKT = K / 16, kper = (NKT + KS * gridDim.z - 1) / (KS * gridDim.z), k0 = (blockIdx.z * KS + warp) * kper,
        k1 = min(NKT, k0 + kper);
    float c[R][NT][4];
#pragma unroll
    for (int j = 0; j < R; j++)
#pragma unroll
        for (int u = 0; u < NT; u++) c[j][u][0] = c[j][u][1] = c[j][u][2] = c[j][u][3] = 0.f;
    for (int kt = k0; kt < k1; kt++) {
        // B: token 8 u + g, k = 16 kt + 2q + {0, 1} and + 8, split into SPLIT bf16 parts
        uint32_t b0[NT][SPLIT], b1[NT][SPLIT];
#pragma unroll
        for (int u = 0; u < NT; u++) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            if (8 * u + g < n) {
                const float* xr = x + (size_t)(8 * u + g) * xstride;
                float2 a = *(const float2*)(xr + kt * 16 + 2 * q), b = *(const float2*)(xr + kt * 16 + 2 * q + 8);
                v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y;
            }
#pragma unroll
            for (int s = 0; s < SPLIT; s++) {
                float h[4];
#pragma unroll
                for (int i = 0; i < 4; i++) h[i] = __bfloat162float(__float2bfloat16_rn(v[i]));
                b0[u][s] = pack_bf2(h[0], h[1]);
                b1[u][s] = pack_bf2(h[2], h[3]);
#pragma unroll
                for (int i = 0; i < 4; i++) v[i] -= h[i];
            }
        }
#pragma unroll
        for (int j = 0; j < R; j++) {
            uint4 a = __ldg(P + ((size_t)(rt0 + j) * NKT + kt) * 32 + lane);
            // each 16-wide slice in a fresh accumulator (the tensor cores' own sums truncate), the slices summed in f32;
            // the small parts first
#pragma unroll
            for (int u = 0; u < NT; u++) {
                if (8 * u >= n) break;
                float t[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int s = SPLIT - 1; s >= 0; s--) mma_bf16(t, a, b0[u][s], b1[u][s]);
#pragma unroll
                for (int i = 0; i < 4; i++) c[j][u][i] += t[i];
            }
        }
    }
    // C: rows g and g + 8 of each tile, tokens 2q and 2q + 1 of each token tile; the K slices summed
#pragma unroll
    for (int j = 0; j < R; j++)
#pragma unroll
        for (int u = 0; u < NT; u++) {
            red[warp][j][g][8 * u + 2 * q] = c[j][u][0], red[warp][j][g][8 * u + 2 * q + 1] = c[j][u][1];
            red[warp][j][g + 8][8 * u + 2 * q] = c[j][u][2], red[warp][j][g + 8][8 * u + 2 * q + 1] = c[j][u][3];
        }
    __syncthreads();
    for (int e = threadIdx.x; e < R * 16 * 8 * NT; e += 32 * KS) {
        int j = e / (128 * NT), r = (e / (8 * NT)) % 16, t = e % (8 * NT), row = (rt0 + j) * 16 + r;
        if (t >= n || row >= M) continue;
        float s = 0.f;
        for (int w = 0; w < KS; w++) s += red[w][j][r][t];
        float* p = y + (size_t)t * ystride + row;
        *p = add ? *p + s : s;
    }
}
// Q8_0 matrices (a GGUF's dense weights: int8 values, an f16 scale per 32 of a row) packed for the tensor-core
// products: blocks [ceil(M / 16)][K / 32] of Q8B bytes, a block = 32 lanes' uint4 (the A fragments of its two 16 x 16
// tiles as int8: lane (g, q) bytes 0-7 tile 0's rows g, g + 8 at columns 2q, 2q + 1, then 2q + 8, 2q + 9 in mma order,
// bytes 8-15 tile 1's) and then the 16 rows' f16 scales (q8_pack on the host).
#define Q8B 544
// a word's 4 int8 as two packed pairs of 16-bit values (exact: |q| <= 127 is exact in bf16 and f16)
__device__ __forceinline__ void i8x4_bf2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    lo = pack_bf2((float)(int8_t)w, (float)(int8_t)(w >> 8));
    hi = pack_bf2((float)(int8_t)(w >> 16), (float)(int8_t)(w >> 24));
}
// rows g, g + 8 of the block's tile t (0, 1) as a bf16 A fragment
__device__ __forceinline__ uint4 q8_frag_bf(const uint4& v, int t) {
    uint32_t a0, a1, a2, a3;
    i8x4_bf2(t ? v.z : v.x, a0, a1);
    i8x4_bf2(t ? v.w : v.y, a2, a3);
    return make_uint4(a0, a1, a2, a3);
}
template <int R, int KS, int SPLIT, int NT>
__device__ __forceinline__ void tc_gemv_q8(const float* __restrict__ x, int xstride, const uint8_t* __restrict__ P,
                                           float* __restrict__ y, int ystride, int n, int M, int K, int add, int rt0) {
    __shared__ float red[KS][R][16][8 * NT];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, q = lane & 3;
    int NKB = K / 32, kper = (NKB + KS * gridDim.z - 1) / (KS * gridDim.z), k0 = (blockIdx.z * KS + warp) * kper,
        k1 = min(NKB, k0 + kper);
    float c[R][NT][4];
#pragma unroll
    for (int j = 0; j < R; j++)
#pragma unroll
        for (int u = 0; u < NT; u++) c[j][u][0] = c[j][u][1] = c[j][u][2] = c[j][u][3] = 0.f;
    for (int kb = k0; kb < k1; kb++) {
        // B: token 8 u + g, the block's two k tiles, each split into SPLIT bf16 parts
        uint32_t b0[NT][2][SPLIT], b1[NT][2][SPLIT];
#pragma unroll
        for (int u = 0; u < NT; u++)
#pragma unroll
            for (int t = 0; t < 2; t++) {
                float v[4] = {0.f, 0.f, 0.f, 0.f};
                if (8 * u + g < n) {
                    const float* xk = x + (size_t)(8 * u + g) * xstride + kb * 32 + t * 16 + 2 * q;
                    float2 a = *(const float2*)xk, b = *(const float2*)(xk + 8);
                    v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y;
                }
#pragma unroll
                for (int s = 0; s < SPLIT; s++) {
                    float h[4];
#pragma unroll
                    for (int i = 0; i < 4; i++) h[i] = __bfloat162float(__float2bfloat16_rn(v[i]));
                    b0[u][t][s] = pack_bf2(h[0], h[1]);
                    b1[u][t][s] = pack_bf2(h[2], h[3]);
#pragma unroll
                    for (int i = 0; i < 4; i++) v[i] -= h[i];
                }
            }
#pragma unroll
        for (int j = 0; j < R; j++) {
            const uint8_t* blk = P + ((size_t)(rt0 + j) * NKB + kb) * Q8B;
            uint4 w = __ldg((const uint4*)blk + lane);
            const __half* sc = (const __half*)(blk + 512);
            float s0 = __half2float(sc[g]), s1 = __half2float(sc[g + 8]);
            uint4 a[2] = {q8_frag_bf(w, 0), q8_frag_bf(w, 1)};
            // each 16-wide slice in a fresh accumulator, the block's two summed in f32, then times the rows' scales
#pragma unroll
            for (int u = 0; u < NT; u++) {
                if (8 * u >= n) break;
                float uu[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int t = 0; t < 2; t++) {
                    float tt[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int s = SPLIT - 1; s >= 0; s--) mma_bf16(tt, a[t], b0[u][t][s], b1[u][t][s]);
#pragma unroll
                    for (int i = 0; i < 4; i++) uu[i] += tt[i];
                }
                c[j][u][0] += uu[0] * s0, c[j][u][1] += uu[1] * s0, c[j][u][2] += uu[2] * s1, c[j][u][3] += uu[3] * s1;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < R; j++)
#pragma unroll
        for (int u = 0; u < NT; u++) {
            red[warp][j][g][8 * u + 2 * q] = c[j][u][0], red[warp][j][g][8 * u + 2 * q + 1] = c[j][u][1];
            red[warp][j][g + 8][8 * u + 2 * q] = c[j][u][2], red[warp][j][g + 8][8 * u + 2 * q + 1] = c[j][u][3];
        }
    __syncthreads();
    for (int e = threadIdx.x; e < R * 16 * 8 * NT; e += 32 * KS) {
        int j = e / (128 * NT), r = (e / (8 * NT)) % 16, t = e % (8 * NT), row = (rt0 + j) * 16 + r;
        if (t >= n || row >= M) continue;
        float s = 0.f;
        for (int w = 0; w < KS; w++) s += red[w][j][r][t];
        float* p = y + (size_t)t * ystride + row;
        *p = add ? *p + s : s;
    }
}
// The products of one matrix for n tokens in 8-token slices (grid y), and of a list of them (Segs, w = the packed
// tiles, block0 in row tiles): the engine's dense products, decode steps and prompt chunks alike. `add` bit 0:
// accumulate into y; bit 1: a Q8_0 matrix (Q8B blocks), else bf16 tiles (tc_pack).
#define TC(R, KS, NT, SFX)                                                                                           \
    extern "C" __global__ void __launch_bounds__(32 * KS)                                                           \
        tc_r##R##_k##KS##SFX(const float* x, const uint4* P, float* y, int n, int M, int K, int add) {              \
        int c = blockIdx.y * 8 * NT;                                                                                 \
        y += (size_t)blockIdx.z * n * M; /* z > 1: partial products [z][n][M] */                                     \
        if (add & 2)                                                                                                 \
            tc_gemv_q8<R, KS, 3, NT>(x + (size_t)c * K, K, (const uint8_t*)P, y + (size_t)c * M, M,                 \
                                     min(8 * NT, n - c), M, K, add & 1, blockIdx.x * R);                             \
        else                                                                                                         \
            tc_gemv<R, KS, 3, NT>(x + (size_t)c * K, K, P, y + (size_t)c * M, M, min(8 * NT, n - c), M, K, add & 1,  \
                                  blockIdx.x * R);                                                                   \
    }                                                                                                                \
    extern "C" __global__ void __launch_bounds__(32 * KS) tc_seg_r##R##_k##KS##SFX(const Segs* segs, int n) {       \
        int b = blockIdx.x, i = 0, c = blockIdx.y * 8 * NT;                                                          \
        while (i + 1 < segs->count && segs->s[i + 1].block0 <= b) i++;                                               \
        const Seg& g = segs->s[i];                                                                                   \
        if (g.add & 2)                                                                                               \
            tc_gemv_q8<R, KS, 3, NT>(g.x + (size_t)c * g.xstride, g.xstride, (const uint8_t*)g.w,                   \
                                     g.y + (size_t)c * g.ystride, g.ystride, min(8 * NT, n - c), g.rows, g.K,        \
                                     g.add & 1, (b - g.block0) * R);                                                 \
        else                                                                                                         \
            tc_gemv<R, KS, 3, NT>(g.x + (size_t)c * g.xstride, g.xstride, (const uint4*)g.w,                        \
                                  g.y + (size_t)c * g.ystride, g.ystride, min(8 * NT, n - c), g.rows, g.K,           \
                                  g.add & 1, (b - g.block0) * R);                                                    \
    }
TC(1, 4, 1, )
TC(1, 8, 1, )
TC(1, 16, 1, )
TC(1, 32, 1, )
TC(1, 4, 2, _t2)
TC(1, 8, 2, _t2)
TC(1, 16, 2, _t2)

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *(uint32_t*)&h;
}
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// Dense products of a prompt step, as the grouped experts': x [n][K] as B fragments in tiles of 8 tokens (tcg_pack:
// out[n / 8][K / 16][TCG_SPLIT][32]), then y[n][M] (+)= x . W^T with W's packed tiles (tc_pack) read once for
// TCG_T8 tiles of tokens (tc_gemv reads them once per 8 tokens). tcg_pack: grid (ceil(n / 8)), 256 threads.
#define TCG_SPLIT 1
#define TCG_T8 8
#define TCG_R 1
extern "C" __global__ void __launch_bounds__(256) tcg_pack(const float* x, int xstride, int n, int K, uint2* out) {
    int tile = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, q = lane & 3;
    int tok = tile * 8 + g, NKT = K / 16;
    const float* xr = x + (size_t)tok * xstride;
    for (int kt = warp; kt < NKT; kt += 8) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        if (tok < n) {
            float2 a = *(const float2*)(xr + kt * 16 + 2 * q), b = *(const float2*)(xr + kt * 16 + 2 * q + 8);
            v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y;
        }
        uint2* o = out + ((size_t)tile * NKT + kt) * TCG_SPLIT * 32 + lane;
#pragma unroll
        for (int s = 0; s < TCG_SPLIT; s++) {
            float h[4];
#pragma unroll
            for (int i = 0; i < 4; i++) h[i] = __half2float(__float2half_rn(v[i]));
            o[s * 32] = make_uint2(pack_h2(h[0], h[1]), pack_h2(h[2], h[3]));
#pragma unroll
            for (int i = 0; i < 4; i++) v[i] -= h[i];
        }
    }
}
// grid (ceil(M / 16), ceil(n / (8 TCG_T8))), 256 threads: a block takes a row tile and TCG_T8 tiles of tokens, its 8
// warps a slice of K each (TCG_NB k tiles' weights and inputs loaded before they are multiplied), summed in shared
// memory
#define TCG_NB 4
extern "C" __global__ void __launch_bounds__(256) tcg_mm(const uint2* xp, const uint4* P, float* y, int n, int M,
                                                         int K, int add) {
    __shared__ float red[8][TCG_T8][16][8];
    int rt = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, q = lane & 3;
    int NKT = K / 16, t0 = blockIdx.y * TCG_T8, nt = min(TCG_T8, (n + 7) / 8 - t0);
    int kper = (NKT + 7) / 8, ka = warp * kper, kb = min(NKT, ka + kper);
    float c[TCG_T8][4];
#pragma unroll
    for (int j = 0; j < TCG_T8; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
    const uint4* pr = P + (size_t)rt * NKT * 32 + lane;
    const uint2* xt = xp + (size_t)t0 * NKT * 32 + lane;
    for (int k0 = ka; k0 < kb; k0 += TCG_NB) {
        uint4 w[TCG_NB];
        uint2 b[TCG_NB][TCG_T8];
#pragma unroll
        for (int i = 0; i < TCG_NB; i++) w[i] = k0 + i < kb ? __ldg(pr + (size_t)(k0 + i) * 32) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int i = 0; i < TCG_NB; i++)
#pragma unroll
            for (int j = 0; j < TCG_T8; j++)
                b[i][j] = j < nt && k0 + i < kb ? __ldg(xt + ((size_t)j * NKT + k0 + i) * 32) : make_uint2(0, 0);
#pragma unroll
        for (int i = 0; i < TCG_NB; i++) {
            // the tile's bf16 pairs as f16 (exact but for values below f16's normal range)
            uint32_t ww[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
            for (int z = 0; z < 4; z++) {
                float2 f = __bfloat1622float2(*(__nv_bfloat162*)&ww[z]);
                ww[z] = pack_h2(f.x, f.y);
            }
            uint4 a = make_uint4(ww[0], ww[1], ww[2], ww[3]);
#pragma unroll
            for (int j = 0; j < TCG_T8; j++) {
                if (j < nt) {
                    float t[4] = {0.f, 0.f, 0.f, 0.f};
                    mma_f16(t, a, b[i][j].x, b[i][j].y);
#pragma unroll
                    for (int z = 0; z < 4; z++) c[j][z] += t[z];
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < TCG_T8; j++) {
        red[warp][j][g][2 * q] = c[j][0], red[warp][j][g][2 * q + 1] = c[j][1];
        red[warp][j][g + 8][2 * q] = c[j][2], red[warp][j][g + 8][2 * q + 1] = c[j][3];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < nt * 128; e += 256) {
        int j = e / 128, r = (e / 8) % 16, t = e % 8, tok = (t0 + j) * 8 + t, rw = rt * 16 + r;
        if (tok >= n || rw >= M) continue;
        float sum = 0.f;
#pragma unroll
        for (int wv = 0; wv < 8; wv++) sum += red[wv][j][r][t];
        float* o = y + (size_t)tok * M + rw;
        *o = add ? *o + sum : sum;
    }
}

// tcg_mm for a Q8_0 matrix (Q8B blocks): a warp's K slice in 32-wide blocks, a block's two 16-wide products in a
// fresh accumulator, times the rows' scales into the sums
__device__ __forceinline__ uint4 q8_frag_h(const uint4& v, int t) {
    uint32_t w0 = t ? v.z : v.x, w1 = t ? v.w : v.y;
    auto h2 = [](uint32_t w, int sh) { return pack_h2((float)(int8_t)(w >> sh), (float)(int8_t)(w >> (sh + 8))); };
    return make_uint4(h2(w0, 0), h2(w0, 16), h2(w1, 0), h2(w1, 16));
}
#define TCQ_NB 2
extern "C" __global__ void __launch_bounds__(256) tcg_mm_q8(const uint2* xp, const uint8_t* P, float* y, int n, int M,
                                                            int K, int add) {
    __shared__ float red[8][TCG_T8][16][8];
    int rt = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, q = lane & 3;
    int NKT = K / 16, NKB = K / 32, t0 = blockIdx.y * TCG_T8, nt = min(TCG_T8, (n + 7) / 8 - t0);
    int kper = (NKB + 7) / 8, ka = warp * kper, kb = min(NKB, ka + kper);
    float c[TCG_T8][4];
#pragma unroll
    for (int j = 0; j < TCG_T8; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
    const uint8_t* pr = P + (size_t)rt * NKB * Q8B;
    const uint2* xt = xp + (size_t)t0 * NKT * 32 + lane;
    for (int k0 = ka; k0 < kb; k0 += TCQ_NB) {
        uint4 w[TCQ_NB];
        float sc[TCQ_NB][2];
        uint2 b[TCQ_NB][2][TCG_T8];
#pragma unroll
        for (int i = 0; i < TCQ_NB; i++) {
            const uint8_t* blk = pr + (size_t)(k0 + i) * Q8B;
            bool ok = k0 + i < kb;
            w[i] = ok ? __ldg((const uint4*)blk + lane) : make_uint4(0, 0, 0, 0);
            sc[i][0] = ok ? __half2float(((const __half*)(blk + 512))[g]) : 0.f;
            sc[i][1] = ok ? __half2float(((const __half*)(blk + 512))[g + 8]) : 0.f;
        }
#pragma unroll
        for (int i = 0; i < TCQ_NB; i++)
#pragma unroll
            for (int t = 0; t < 2; t++)
#pragma unroll
                for (int j = 0; j < TCG_T8; j++)
                    b[i][t][j] = j < nt && k0 + i < kb ? __ldg(xt + ((size_t)j * NKT + 2 * (k0 + i) + t) * 32)
                                                       : make_uint2(0, 0);
#pragma unroll
        for (int i = 0; i < TCQ_NB; i++) {
            uint4 a0 = q8_frag_h(w[i], 0), a1 = q8_frag_h(w[i], 1);
#pragma unroll
            for (int j = 0; j < TCG_T8; j++) {
                if (j < nt) {
                    float t[4] = {0.f, 0.f, 0.f, 0.f};
                    mma_f16(t, a0, b[i][0][j].x, b[i][0][j].y);
                    mma_f16(t, a1, b[i][1][j].x, b[i][1][j].y);
                    c[j][0] += t[0] * sc[i][0], c[j][1] += t[1] * sc[i][0];
                    c[j][2] += t[2] * sc[i][1], c[j][3] += t[3] * sc[i][1];
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < TCG_T8; j++) {
        red[warp][j][g][2 * q] = c[j][0], red[warp][j][g][2 * q + 1] = c[j][1];
        red[warp][j][g + 8][2 * q] = c[j][2], red[warp][j][g + 8][2 * q + 1] = c[j][3];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < nt * 128; e += 256) {
        int j = e / 128, r = (e / 8) % 16, t = e % 8, tok = (t0 + j) * 8 + t, rw = rt * 16 + r;
        if (tok >= n || rw >= M) continue;
        float sum = 0.f;
#pragma unroll
        for (int wv = 0; wv < 8; wv++) sum += red[wv][j][r][t];
        float* o = y + (size_t)tok * M + rw;
        *o = add ? *o + sum : sum;
    }
}

// tcg_mm_q8 tiled: block (128 rows, 64 tokens), 8 warps of 32 rows x 32 tokens; per 32 columns of K the block stages
// its 8 Q8B blocks and the tokens' fragments (tcg_pack's) with cp.async, double buffered; A fragments from the staged
// blocks as they are (q8_frag_h), each block's two products in a fresh accumulator times the rows' scales.
extern "C" __global__ void __launch_bounds__(256) tcg2_q8(const uint2* xp, const uint8_t* P, float* y, int n, int M,
                                                          int K, int add) {
    __shared__ __align__(16) uint8_t As[2][8][Q8B];
    __shared__ __align__(16) uint2 Bs[2][8][2][32];
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane >> 2, q = lane & 3;
    int wr = warp >> 1, wt = warp & 1;
    int NKT = K / 16, NKB = K / 32, NRT = (M + 15) / 16, rt0 = blockIdx.x * 8, tt0 = blockIdx.y * 8;
    int nt = min(8, (n + 7) / 8 - tt0), nr = min(8, NRT - rt0);
    auto stage = [&](int b, int kb) {
        // A: nr blocks of 34 uint4; B: nt tiles x 2 k16 x 16 pairs of lanes
        for (int c = tid; c < nr * (Q8B / 16); c += 256) {
            int r = c / (Q8B / 16), o = c % (Q8B / 16);
            cp_async16(&As[b][r][16 * o], P + ((size_t)(rt0 + r) * NKB + kb) * Q8B + 16 * o);
        }
        for (int c = tid; c < nt * 2 * 16; c += 256) {
            int j = c / 32, kk = (c / 16) % 2, l2 = c % 16;
            cp_async16(&Bs[b][j][kk][2 * l2], xp + ((size_t)(tt0 + j) * NKT + 2 * kb + kk) * 32 + 2 * l2);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float c[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.f;
    stage(0, 0);
    int buf = 0;
    for (int kb = 0; kb < NKB; kb++, buf ^= 1) {
        if (kb + 1 < NKB) {
            stage(buf ^ 1, kb + 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            int r = 2 * wr + mt;
            if (r >= nr) break;
            uint4 wv = *(const uint4*)&As[buf][r][16 * lane];
            const __half* sc = (const __half*)&As[buf][r][512];
            float s0 = __half2float(sc[g]), s1 = __half2float(sc[g + 8]);
            uint4 a0 = q8_frag_h(wv, 0), a1 = q8_frag_h(wv, 1);
#pragma unroll
            for (int jt = 0; jt < 4; jt++) {
                int j = wt + 2 * jt;
                if (j >= nt) break;
                uint2 b0 = Bs[buf][j][0][lane], b1 = Bs[buf][j][1][lane];
                float t[4] = {0.f, 0.f, 0.f, 0.f};
                mma_f16(t, a0, b0.x, b0.y);
                mma_f16(t, a1, b1.x, b1.y);
                c[mt][jt][0] += t[0] * s0, c[mt][jt][1] += t[1] * s0, c[mt][jt][2] += t[2] * s1, c[mt][jt][3] += t[3] * s1;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
        int r = 2 * wr + mt;
        if (r >= nr) break;
#pragma unroll
        for (int jt = 0; jt < 4; jt++) {
            int j = wt + 2 * jt;
            if (j >= nt) break;
            int row = (rt0 + r) * 16 + g, tok = (tt0 + j) * 8 + 2 * q;
#pragma unroll
            for (int z = 0; z < 4; z++) {
                int rw = row + 8 * (z >> 1), tk = tok + (z & 1);
                if (rw >= M || tk >= n) continue;
                float* o = y + (size_t)tk * M + rw;
                *o = add ? *o + c[mt][jt][z] : c[mt][jt][z];
            }
        }
    }
}

// Attention of a prompt step on the tensor cores (the kernel above takes a key at a time): the relative biases of a
