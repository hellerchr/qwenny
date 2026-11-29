// Inkling 2 Mini (inkling2_loop) kernels: a looped MoE transformer (src/cuda/inkling/mod.rs runs them). A step
// processes N tokens of any mix of sequences; activations are f32 [N][dim]; weights are the checkpoint's: bf16 dense
// matrices (widened to f32 in the products), NVFP4 / MXFP8 experts (dequantized in the products). Every product
// accumulates in f32. This first version is written for exactness against Transformers (tools/make_reference_inkling.py)
// and simplicity, not speed: plain tiled f32 products, one pass per (token, head) of attention.
#include "common.cuh"

#define H 2304             // hidden size
#define NH 24              // query heads (sliding and full layers alike)
#define NKV 8              // key/value heads
#define HD 128             // head dim
#define GROUP (NH / NKV)
#define KVD (NKV * HD)     // 1024: key (value) width
#define QW (NH * HD)       // 3072: query width, attention output width
#define DREL 16            // relative-state dims per head
#define REL 1024           // relative-bias extent (the sliding window too)
#define WIN 1024           // sliding window
#define CONVK 4            // short convolutions' taps
#define CONV_RING 32       // positions of inputs a convolution state keeps per slot (mod.rs CONV_RING)
#define NE 128             // routed experts
#define TOPK 8
#define GATE_RANK 64       // the loop gates' rank
#define FF 1152            // expert intermediate size
#define VOCAB 200064       // unembedding rows used (unpadded_vocab_size 200058 rounded up to 32: the sampler's sets)
#define VOCAB_REAL 200058
#define EPS 1e-6f
#define QK_CLIP 22.627416997969522f
#define REL_CLIP 8.0f
#define LOG_FLOOR 8192.0f
#define LOG_ALPHA 0.1f
#define GATE_SOFTCAP 4.0f
#define UP_SOFTCAP 25.0f
#define ROUTE_SCALE 8.0f
#define LOGIT_SOFTCAP 30.0f

#include "sampling.cuh"

// 32 per-lane values summed over the warp at once, in 31 shuffles (not 32 x 5): a transposed butterfly; afterwards lane
// l holds the warp's sum of v[l] (in v[0])
__device__ __forceinline__ float warp_sum32(float (&v)[32]) {
    int lane = threadIdx.x % 32;
#pragma unroll
    for (int half = 16; half >= 1; half >>= 1) {
        bool up = lane & half;
#pragma unroll
        for (int j = 0; j < half; j++) {
            float send = up ? v[j] : v[j + half], keep = up ? v[j + half] : v[j];
            v[j] = keep + __shfl_xor_sync(0xffffffff, send, half);
        }
    }
    return v[0];
}

__device__ __forceinline__ float bf(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

// ---------------------------------------------------------------------------------------------------------------
// y[n][M] (+)= x[n][K] . W[M][K]^T, W bf16. 64 x 64 output tiles, 256 threads with 4 x 4 outputs each, K in steps of 16
// (K a multiple of 16). `add`: y += instead of y =.
#define MT 64
#define KT 16
extern "C" __global__ void __launch_bounds__(256) mm_bf16(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                                          float* __restrict__ y, int n, int M, int K, int add) {
    __shared__ float xs[KT][MT + 4];
    __shared__ float ws[KT][MT + 4];
    int tx = threadIdx.x % 16, ty = threadIdx.x / 16;  // tx: rows of W, ty: tokens
    int r0 = blockIdx.x * MT, t0 = blockIdx.y * MT;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += KT) {
        // 64 x 16 of each: 4 values per thread
        for (int i = threadIdx.x; i < MT * KT; i += 256) {
            int rr = i / KT, kk = i % KT;
            int t = t0 + rr, r = r0 + rr;
            xs[kk][rr] = t < n ? x[(size_t)t * K + k0 + kk] : 0.f;
            ws[kk][rr] = r < M ? bf(w[(size_t)r * K + k0 + kk]) : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < KT; kk++) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; i++) a[i] = xs[kk][ty * 4 + i], b[i] = ws[kk][tx * 4 + i];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int t = t0 + ty * 4 + i;
        if (t >= n) continue;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int r = r0 + tx * 4 + j;
            if (r >= M) continue;
            float* p = y + (size_t)t * M + r;
            *p = add ? *p + acc[i][j] : acc[i][j];
        }
    }
}

// Decode-sized products: y[n][M] (+)= x[n][K] . W[M][K]^T for n <= NT tokens. A warp takes RW rows (8 warps a block),
// reading each 16-byte chunk of them once for all the tokens and each chunk of the tokens' inputs once for all its rows;
// K a multiple of 8.
template <int NT, int RW>
__device__ __forceinline__ void gemv_rw(const float* __restrict__ x, int xstride, const uint16_t* __restrict__ W,
                                        float* __restrict__ y, int ystride, int n, int M, int K, int add, int r0) {
    int lane = threadIdx.x % 32;
    float acc[RW][NT];
#pragma unroll
    for (int j = 0; j < RW; j++)
#pragma unroll
        for (int t = 0; t < NT; t++) acc[j][t] = 0.f;
    for (int c = lane; c < K / 8; c += 32) {
        float wf[RW][8];
#pragma unroll
        for (int j = 0; j < RW; j++) {
            int r = min(r0 + j, M - 1);
            uint4 q = __ldg((const uint4*)(W + (size_t)r * K) + c);
            uint32_t qq[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                wf[j][2 * i] = __uint_as_float(qq[i] << 16);
                wf[j][2 * i + 1] = __uint_as_float(qq[i] & 0xffff0000u);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t < n) {
                const float4* xp = (const float4*)(x + (size_t)t * xstride + c * 8);
                float4 a = __ldg(xp), b = __ldg(xp + 1);
#pragma unroll
                for (int j = 0; j < RW; j++)
                    acc[j][t] += wf[j][0] * a.x + wf[j][1] * a.y + wf[j][2] * a.z + wf[j][3] * a.w + wf[j][4] * b.x +
                                 wf[j][5] * b.y + wf[j][6] * b.z + wf[j][7] * b.w;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < RW; j++)
#pragma unroll
        for (int t = 0; t < NT; t++) {
            float v = warp_sum(acc[j][t]);
            if (lane == 0 && t < n && r0 + j < M) {
                float* p = y + (size_t)t * ystride + r0 + j;
                *p = add ? *p + v : v;
            }
        }
}
// rows per warp for NT tokens: more rows where there are few tokens (registers: RW * NT accumulators)
#define RW_OF(NT) 1
template <int NT>
__device__ __forceinline__ void gemv(const float* __restrict__ x, const uint16_t* __restrict__ W, float* __restrict__ y,
                                     int n, int M, int K, int add) {
    constexpr int RW = RW_OF(NT);
    int r0 = (blockIdx.x * 8 + threadIdx.x / 32) * RW;
    if (r0 >= M) return;
    gemv_rw<NT, RW>(x, K, W, y, M, n, M, K, add, r0);
}
#define GEMV(NT)                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) gemv_t##NT(const float* x, const uint16_t* W, float* y, int n,  \
                                                                 int M, int K, int add) {                            \
        gemv<NT>(x, W, y, n, M, K, add);                                                                              \
    }
GEMV(1)
GEMV(2)
GEMV(4)
GEMV(8)
GEMV(16)

// ---------------------------------------------------------------------------------------------------------------
// Norms. One block of 256 threads per token.

// Normed embedding: y = w * e / rms(e), e the bf16 row of token ids[t]
// Value c of embedding row `id`: bf16 rows, or (q8) a GGUF's Q8_0 rows of H / 32 blocks (an f16 scale, 32 int8)
__device__ __forceinline__ float emb_at(const uint8_t* emb, int q8, int id, int c) {
    if (!q8) return bf(((const uint16_t*)emb)[(size_t)id * H + c]);
    const uint8_t* b = emb + (size_t)id * (H / 32 * 34) + (c / 32) * 34;
    return __half2float(*(const __half*)b) * (float)(int8_t)b[2 + c % 32];
}
// Row `id` of the embedding into shared memory (16-byte loads: the table may be host memory mapped for the device)
__device__ __forceinline__ void emb_load(const uint8_t* emb, int q8, int id, uint8_t* row) {
    size_t rb = q8 ? H / 32 * 34 : 2 * H;
    const uint4* src = (const uint4*)(emb + (size_t)id * rb);
    for (int i = threadIdx.x; i < (int)(rb / 16); i += blockDim.x) ((uint4*)row)[i] = src[i];
    __syncthreads();
}
extern "C" __global__ void __launch_bounds__(256) embed(const int* ids, const uint8_t* emb_tab, int q8,
                                                        const uint16_t* w, float* y) {
    __shared__ float sh[32];
    __shared__ __align__(16) uint8_t emb[2 * H];
    int t = blockIdx.x;
    emb_load(emb_tab, q8, ids[t], emb);
    const int id = 0;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += 256) {
        float e = emb_at(emb, q8, id, i);
        ss += e * e;
    }
    float r = rsqrtf(block_sum(ss, sh) / H + EPS);
    for (int i = threadIdx.x; i < H; i += 256) y[(size_t)t * H + i] = bf(w[i]) * (emb_at(emb, q8, id, i) * r);
}

// y = w * x / rms(x) (w bf16; null: unweighted)
extern "C" __global__ void __launch_bounds__(256) rmsnorm(const float* x, const uint16_t* w, float* y) {
    __shared__ float sh[32];
    size_t o = (size_t)blockIdx.x * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += 256) ss += x[o + i] * x[o + i];
    float r = rsqrtf(block_sum(ss, sh) / H + EPS);
    for (int i = threadIdx.x; i < H; i += 256) y[o + i] = w ? bf(w[i]) * (x[o + i] * r) : x[o + i] * r;
}

// Per head of D values (one warp each; grid (n, heads)): mode 0, an L2 clip after an optional bf16 scale [heads][D]
// to `clip`, then with `logscale` the full layers' log scaling by position; mode 1, an unweighted RMS norm.
extern "C" __global__ void head_norm(float* x, int heads, int D, const uint16_t* scale, int mode, float clip,
                                     int logscale, const int* tok_pos) {
    int t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    float* p = x + ((size_t)t * heads + h) * D;
    float v[4];
    float ss = 0.f;
    for (int i = 0; i < 4; i++) {
        int d = lane + 32 * i;
        v[i] = d < D ? p[d] * (scale ? bf(scale[h * D + d]) : 1.f) : 0.f;
        ss += v[i] * v[i];
    }
    ss = warp_sum(ss);
    float m;
    if (mode == 0) {
        m = fminf(clip / (sqrtf(ss) + 1e-6f), 1.f);
    } else {
        m = rsqrtf(ss / D + EPS);
    }
    float ls = 1.f;
    if (logscale) ls = 1.f + LOG_ALPHA * logf(fmaxf((float)(tok_pos[t] + 1) / LOG_FLOOR, 1.f));
    for (int i = 0; i < 4; i++) {
        int d = lane + 32 * i;
        if (d < D) p[d] = logscale ? (v[i] * m) * ls : v[i] * m;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Short causal convolutions over a sequence's positions, C channels. The inputs of the positions before a step come
// from the slot's state (state[slot][pos % CONV_RING][C], written by conv_keep after the step); a position below 0 is zero.
// Token i's input at lag l is token i - l of the step when that is the same slot's position p - l, else the state.
__device__ __forceinline__ float lag_in(const float* x, const float* state, const int* tok_slot, const int* tok_pos,
                                        int i, int l, int c, int C) {
    int slot = tok_slot[i], p = tok_pos[i] - l;
    if (p < 0) return 0.f;
    if (i - l >= 0 && tok_slot[i - l] == slot && tok_pos[i - l] == p) return x[(size_t)(i - l) * C + c];
    return state[((size_t)slot * CONV_RING + p % CONV_RING) * C + c];
}

// The rows a token's convolution reads at lags 0..3 (lag_in's choice, once per token instead of per channel): the
// step's row, the state's, or none (a position below 0)
__device__ __forceinline__ void lag_rows(const float* x, const float* state, const int* tok_slot, const int* tok_pos,
                                         int i, int C, const float** rows) {
    int slot = tok_slot[i];
    for (int l = 0; l < CONVK; l++) {
        int p = tok_pos[i] - l;
        if (p < 0) rows[l] = nullptr;
        else if (i - l >= 0 && tok_slot[i - l] == slot && tok_pos[i - l] == p) rows[l] = x + (size_t)(i - l) * C;
        else rows[l] = state + ((size_t)slot * CONV_RING + p % CONV_RING) * C;
    }
}

// y = (sum_l w[c][3 - l] x[p - l] + x[p]) / sqrt(5): ShortConvolution with its weight [C][1][4] (bf16), tap 3 the
// current token. grid (n), 256 threads.
extern "C" __global__ void conv_static(const float* x, const float* state, const uint16_t* w, float* y, int C,
                                       const int* tok_slot, const int* tok_pos) {
    int i = blockIdx.x;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < CONVK; j++) s += bf(w[c * CONVK + j]) * lag_in(x, state, tok_slot, tok_pos, i, CONVK - 1 - j, c, C);
        y[(size_t)i * C + c] = (s + x[(size_t)i * C + c]) / sqrtf((float)(CONVK + 1));
    }
}

// DynamicShortConvolution of a key or value projection (C = KVD): taps static_w[lag][c] (bf16) + dyn[t][head][lag]
// (the per-token taps, f32 [n][NKV * 4]); y = (sum_lag tap x[p - lag] + x[p]) / sqrt(9). grid (n), 256 threads.
extern "C" __global__ void conv_dynamic(const float* x, const float* state, const uint16_t* static_w, const float* dyn,
                                        float* y, const int* tok_slot, const int* tok_pos) {
    int i = blockIdx.x;
    for (int c = threadIdx.x; c < KVD; c += blockDim.x) {
        int h = c / HD;
        float s = 0.f;
#pragma unroll
        for (int l = 0; l < CONVK; l++) {
            float tap = bf(static_w[l * KVD + c]) + dyn[(size_t)i * NKV * CONVK + h * CONVK + l];
            s += lag_in(x, state, tok_slot, tok_pos, i, l, c, KVD) * tap;
        }
        y[(size_t)i * KVD + c] = (s + x[(size_t)i * KVD + c]) / sqrtf((float)(2 * CONVK + 1));
    }
}

// After a step's convolutions: each slot keeps the inputs of its last CONV_RING positions (state[slot][pos %
// CONV_RING]): the taps read three back, and a step that re-feeds positions after rejected drafts finds the inputs
// before them. grid (n), 256 threads.
extern "C" __global__ void conv_keep(const float* x, float* state, int C, const int* tok_slot, const int* tok_pos, int n) {
    int i = blockIdx.x, slot = tok_slot[i];
    // among the last CONV_RING of its segment (a later one of the step would take the same entry)
    if (i + CONV_RING < n && tok_slot[i + CONV_RING] == slot) return;
    float* dst = state + ((size_t)slot * CONV_RING + tok_pos[i] % CONV_RING) * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) dst[c] = x[(size_t)i * C + c];
}

// ---------------------------------------------------------------------------------------------------------------
// KV cache: per visit of an attention layer keys and values as rows [slots][len][row]. Full layers (len = the
// context): KROW bytes, a position's KVD int8 values and, behind them, an f32 scale per head (value = int8 * scale,
// scale = max |value| of the head / 127). Sliding layers (a ring of len positions, pos % len): KROW16 bytes, KVD f16
// values. (A scale per 16 values instead of per head measured the same KL from the reference: tools/kl_floor.py's
// noise; per head holds 344K positions in 24 GB.)
#define KROW (KVD + 4 * NKV)
#define KROW16 (2 * KVD)
// the scale of head kv (d: the dims, all of the head's)
__device__ __forceinline__ float kv_scale(const int8_t* row, int kv, int d) { return *(const float*)(row + KVD + 4 * kv); }
__device__ __forceinline__ int8_t kv_q8(float x, float mx) {
    return (int8_t)__float2int_rn(mx > 0.f ? x * (127.f / mx) : 0.f);
}
// 4 values at p times the scale s
__device__ __forceinline__ float4 kv_f4(const int8_t* p, float s) {
    int w = *(const int*)p;
    return make_float4((float)(int8_t)w * s, (float)(int8_t)(w >> 8) * s, (float)(int8_t)(w >> 16) * s,
                       (float)(w >> 24) * s);
}
__device__ __forceinline__ float4 kv_h4(const int8_t* p) {
    float2 a = __half22float2(*(const __half2*)p), b = __half22float2(*(const __half2*)(p + 4));
    return make_float4(a.x, a.y, b.x, b.y);
}
// the 4 values of head kv at dim d of the row at `row` (a sliding layer's f16, or a full one's int8 with its scale)
__device__ __forceinline__ float4 kv_at(const int8_t* row, int kv, int d, int f16) {
    return f16 ? kv_h4(row + 2 * (kv * HD + d)) : kv_f4(row + kv * HD + d, kv_scale(row, kv, d & ~15));
}
// grid (n), 256 threads: threads 0 .. 127 the keys' dims of every head, 128 .. 255 the values'
extern "C" __global__ void __launch_bounds__(256) kv_put(const float* k, const float* v, int8_t* ck, int8_t* cv,
                                                         int len, int f16, const int* tok_slot, const int* tok_pos) {
    int i = blockIdx.x, half = threadIdx.x >> 7, d = threadIdx.x & 127;
    const float* src = (half ? v : k) + (size_t)i * KVD;
    int8_t* row = (half ? cv : ck) + ((size_t)tok_slot[i] * len + tok_pos[i] % len) * (f16 ? KROW16 : KROW);
    if (f16) {  // (uniform over the block: no thread leaves before the barrier below)
#pragma unroll
        for (int g = 0; g < NKV; g++) ((__half*)row)[g * HD + d] = __float2half_rn(src[g * HD + d]);
        return;
    }
    __shared__ float red[2][NKV][4];
    int warp = d >> 5, lane = d & 31;
    float x[NKV];
#pragma unroll
    for (int g = 0; g < NKV; g++) {
        x[g] = src[g * HD + d];
        float m = warp_max(fabsf(x[g]));
        if (lane == 0) red[half][g][warp] = m;
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < NKV; g++) {
        float mx = fmaxf(fmaxf(red[half][g][0], red[half][g][1]), fmaxf(red[half][g][2], red[half][g][3]));
        row[g * HD + d] = kv_q8(x[g], mx);
        if (d == 0) *(float*)(row + KVD + 4 * g) = mx / 127.f;
    }
}

// Attention of token i, head h (grid (n, NH), 128 threads): keys of its slot at positions [lo, p] (lo = 0, or p - WIN + 1
// in the sliding layers) from the cache, logits q.k / sqrt(HD) + the relative bias (rel[i][h] . proj[:, p - kp] for
// distances below REL), softmax with the per-token sink logit (a key without value), out[i][h * HD ..].
extern "C" __global__ void __launch_bounds__(128) attention(const float* q, const int8_t* ck, const int8_t* cv, int len,
                                                            int sliding, const float* rel, const uint16_t* proj,
                                                            const float* sink, float* out, const int* tok_slot,
                                                            const int* tok_pos) {
    __shared__ float bias[REL];
    __shared__ float wm[4], wl[4], wacc[4][HD];
    int i = blockIdx.x, h = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int slot = tok_slot[i], p = tok_pos[i], kv = h / GROUP;
    const float* r = rel + ((size_t)i * NH + h) * DREL;
    for (int d = threadIdx.x; d < REL; d += 128) {
        float b = 0.f;
#pragma unroll
        for (int j = 0; j < DREL; j++) b += r[j] * bf(proj[j * REL + d]);
        bias[d] = b;
    }
    __syncthreads();
    const float scale = rsqrtf((float)HD);
    float4 qv = *(const float4*)(q + ((size_t)i * NH + h) * HD + lane * 4);
    int lo = sliding ? max(0, p - WIN + 1) : 0;
    float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int kp = lo + warp; kp <= p; kp += 4) {
        size_t o = ((size_t)slot * len + kp % len) * (sliding ? KROW16 : KROW);
        float4 kk = kv_at(ck + o, kv, lane * 4, sliding);
        float s = warp_sum(qv.x * kk.x + qv.y * kk.y + qv.z * kk.z + qv.w * kk.w) * scale;
        int dist = p - kp;
        if (dist < REL) s += bias[dist];
        float mn = fmaxf(m, s), c = expf(m - mn), e = expf(s - mn);
        float4 vv = kv_at(cv + o, kv, lane * 4, sliding);
        l = l * c + e;
        acc[0] = acc[0] * c + e * vv.x;
        acc[1] = acc[1] * c + e * vv.y;
        acc[2] = acc[2] * c + e * vv.z;
        acc[3] = acc[3] * c + e * vv.w;
        m = mn;
    }
    if (lane == 0) wm[warp] = m, wl[warp] = l;
    for (int d = 0; d < 4; d++) wacc[warp][lane * 4 + d] = acc[d];
    __syncthreads();
    float sk = sink[(size_t)i * NH + h];
    float mm = sk;
    for (int w = 0; w < 4; w++) mm = fmaxf(mm, wm[w]);
    float tot = expf(sk - mm);
    for (int w = 0; w < 4; w++) tot += wl[w] * expf(wm[w] - mm);
    int d = threadIdx.x;
    float a = 0.f;
    for (int w = 0; w < 4; w++) a += wacc[w][d] * expf(wm[w] - mm);
    out[((size_t)i * NH + h) * HD + d] = a / tot;
}

// x[t] *= sigmoid(g[t]) over QW values (the gated output projection's input). grid (n), 256 threads.
extern "C" __global__ void gate_sigmoid(float* x, const float* g) {
    size_t o = (size_t)blockIdx.x * QW;
    for (int c = threadIdx.x; c < QW; c += blockDim.x) x[o + c] *= 1.f / (1.f + expf(-g[o + c]));
}

// ---------------------------------------------------------------------------------------------------------------
// Attention over depth. Sources: nb blocks src[b][N][H] (b < nb, spaced `stride` floats) and the current partial block
// cur[N][H], each RMS-normed (unweighted); per query q (nq of them, f32 [nq][H]) softmax of q . s / sqrt(H) over the
// sources and out[q][N][H] = the weighted sum of the normed sources. grid (n), 256 threads.
#define MAXSRC 6
extern "C" __global__ void __launch_bounds__(256) attn_res(const float* src, int nb, size_t stride, const float* cur,
                                                           const float* query, int nq, float* out, int n) {
    __shared__ float sh[32];
    __shared__ float inv[MAXSRC], prob[4][MAXSRC];
    int t = blockIdx.x, ns = nb + 1;
    auto s_at = [&](int b) { return b < nb ? src + b * stride + (size_t)t * H : cur + (size_t)t * H; };
    for (int b = 0; b < ns; b++) {
        const float* s = s_at(b);
        float ss = 0.f;
        for (int c = threadIdx.x; c < H; c += 256) ss += s[c] * s[c];
        ss = block_sum(ss, sh);
        if (threadIdx.x == 0) inv[b] = rsqrtf(ss / H + EPS);
    }
    __syncthreads();
    for (int qi = 0; qi < nq; qi++)
        for (int b = 0; b < ns; b++) {
            const float* s = s_at(b);
            float d = 0.f;
            for (int c = threadIdx.x; c < H; c += 256) d += query[(size_t)qi * H + c] * (s[c] * inv[b]);
            d = block_sum(d, sh);
            if (threadIdx.x == 0) prob[qi][b] = d * rsqrtf((float)H);
        }
    __syncthreads();
    if (threadIdx.x < nq) {
        int qi = threadIdx.x;
        float mx = -INFINITY;
        for (int b = 0; b < ns; b++) mx = fmaxf(mx, prob[qi][b]);
        float sum = 0.f;
        for (int b = 0; b < ns; b++) sum += prob[qi][b] = expf(prob[qi][b] - mx);
        for (int b = 0; b < ns; b++) prob[qi][b] /= sum;
    }
    __syncthreads();
    for (int qi = 0; qi < nq; qi++)
        for (int c = threadIdx.x; c < H; c += 256) {
            float a = 0.f;
            for (int b = 0; b < ns; b++) a += prob[qi][b] * (s_at(b)[c] * inv[b]);
            out[((size_t)qi * n + t) * H + c] = a;
        }
}

// The message gate's input: [h / rms(h); m / rms(m)] (unweighted), [N][2H]. grid (n), 256 threads.
extern "C" __global__ void __launch_bounds__(256) gate_in(const float* h, const float* m, float* y) {
    __shared__ float sh[32];
    size_t t = blockIdx.x;
    for (int k = 0; k < 2; k++) {
        const float* x = (k ? m : h) + t * H;
        float ss = 0.f;
        for (int c = threadIdx.x; c < H; c += 256) ss += x[c] * x[c];
        float r = rsqrtf(block_sum(ss, sh) / H + EPS);
        for (int c = threadIdx.x; c < H; c += 256) y[t * 2 * H + k * H + c] = x[c] * r;
    }
}

// y = (1 - tanh(f)) h + tanh(g) m (the message gate's mix), [N][H]
extern "C" __global__ void gate_mix(const float* h, const float* m, const float* f, const float* g, float* y, int n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * H) return;
    y[i] = (1.f - tanhf(f[i])) * h[i] + tanhf(g[i]) * m[i];
}

// y = a + b over N * H values
extern "C" __global__ void add(const float* a, const float* b, float* y, int n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)n * H) y[i] = a[i] + b[i];
}

// ---------------------------------------------------------------------------------------------------------------
// Mixture of experts. The router: logits [N][NE] (an f32 product with the bf16 weight, mm_bf16), scores sigmoid,
// the top 8 of scores + bias, weights = score / (sum + 1e-20) * ROUTE_SCALE. One block of NE threads per token:
// idx[t][8], wt[t][8].
extern "C" __global__ void __launch_bounds__(NE) route(const float* logits, const float* bias, int* idx, float* wt) {
    __shared__ float key[NE], sc[NE];
    __shared__ int pick[TOPK];
    int t = blockIdx.x, e = threadIdx.x;
    float s = 1.f / (1.f + expf(-logits[(size_t)t * NE + e]));
    sc[e] = s;
    key[e] = s + bias[e];
    __syncthreads();
    if (e == 0) {
        float sum = 0.f;
        for (int k = 0; k < TOPK; k++) {
            int best = 0;
            for (int j = 1; j < NE; j++)
                if (key[j] > key[best]) best = j;
            pick[k] = best;
            key[best] = -INFINITY;
        }
        for (int k = 0; k < TOPK; k++) sum += sc[pick[k]];
        for (int k = 0; k < TOPK; k++) {
            idx[t * TOPK + k] = pick[k];
            wt[t * TOPK + k] = sc[pick[k]] / (sum + 1e-20f) * ROUTE_SCALE;
        }
    }
}

// Packed expert values to f16, exactly. E2M1 (s e e m) shifted into an f16's top bits is the value times 2^-14 (normal
// and subnormal alike); E4M3 (s e e e e m m m) so is the value times 2^-8. The block scales take the 2^14 / 2^8 back.
__device__ __forceinline__ float2 fp4x2(uint32_t byte) {
    uint32_t lo = byte & 15, hi = byte >> 4;
    uint32_t h = ((lo & 8) << 12) | ((lo & 7) << 9) | ((((hi & 8) << 12) | ((hi & 7) << 9)) << 16);
    return __half22float2(*(__half2*)&h);
}
// The 8 E2M1 codes of a word (code i in bits 4i .. 4i + 3) as fp4x2 gives them (times 2^-14), word-wide: each code's
// half has its sign at bit 15 and its 3 magnitude bits at 9 .. 11, so its high byte is ((c & 7) << 1) | ((c & 8) << 4)
// and its low byte 0. lo: the bytes of the even codes, hi: of the odd ones; then pairs of them as half2.
__device__ __forceinline__ void fp4x8(uint32_t w, float* v) {
    uint32_t lo = ((w << 1) & 0x0E0E0E0Eu) | ((w << 4) & 0x80808080u);
    uint32_t hi = ((w >> 3) & 0x0E0E0E0Eu) | (w & 0x80808080u);
    uint32_t h04 = (lo & 0x00FF00FFu) << 8, h26 = lo & 0xFF00FF00u, h15 = (hi & 0x00FF00FFu) << 8,
             h37 = hi & 0xFF00FF00u;
    float2 a = __half22float2(*(__half2*)&h04), b = __half22float2(*(__half2*)&h26),
           c = __half22float2(*(__half2*)&h15), d = __half22float2(*(__half2*)&h37);
    v[0] = a.x, v[4] = a.y, v[2] = b.x, v[6] = b.y, v[1] = c.x, v[5] = c.y, v[3] = d.x, v[7] = d.y;
}
// The 4 E4M3 codes of a word as fp8x2 gives them, word-wide: a code's half has its sign at 15 and its 7 other bits at
// 7 .. 13
__device__ __forceinline__ void fp8x4(uint32_t w, float* v) {
    uint32_t h02 = ((w & 0x007F007Fu) << 7) | ((w & 0x00800080u) << 8), h13 = ((w & 0x7F007F00u) >> 1) | (w & 0x80008000u);
    float2 a = __half22float2(*(__half2*)&h02), b = __half22float2(*(__half2*)&h13);
    v[0] = a.x, v[2] = a.y, v[1] = b.x, v[3] = b.y;
}
__device__ __forceinline__ float2 fp8x2(uint32_t two) {  // the low two bytes
    uint32_t a = two & 0xff, b = (two >> 8) & 0xff;
    uint32_t h = ((a & 0x80) << 8) | ((a & 0x7f) << 7) | ((((b & 0x80) << 8) | ((b & 0x7f) << 7)) << 16);
    return __half22float2(*(__half2*)&h);
}
// E4M3 to f32 (a block scale)
__device__ __forceinline__ float e4m3(uint32_t b) {
    uint32_t h = ((b & 0x80) << 8) | ((b & 0x7f) << 7);
    return __half2float(*(__half*)&h) * 256.f;
}
// The 8-bit expert formats (template int FP4: 1 NVFP4, 0 MXFP8, 2 Q8_0). MXFP8: E4M3 values (fp8x2 / fp8x4 give them
// / 256) and an E8M0 scale byte per 32; Q8_0 (a GGUF's): int8 values and an f16 scale per 32, scale [NE][rows][K / 32]
// as f16. v8x2 / v8x4: the values, scale8: the block's scale (MXFP8's times 256).
template <int F>
__device__ __forceinline__ float2 v8x2(uint32_t two) {
    if (F == 2) return make_float2((float)(int8_t)two, (float)(int8_t)(two >> 8));
    return fp8x2(two);
}
template <int F>
__device__ __forceinline__ void v8x4(uint32_t w, float* v) {
    if (F == 2) {
        v[0] = (float)(int8_t)w, v[1] = (float)(int8_t)(w >> 8), v[2] = (float)(int8_t)(w >> 16), v[3] = (float)(int8_t)(w >> 24);
    } else {
        fp8x4(w, v);
    }
}
template <int F>
__device__ __forceinline__ float scale8(const uint8_t* sc, size_t i) {
    if (F == 2) return __half2float(__ldg((const __half*)sc + i));
    return exp2f((float)__ldg(sc + i) - 127.f) * 256.f;
}

// Row r of expert e of a packed projection (K columns) dotted with x (in shared memory), by one warp.
// NVFP4: w [NE][rows][K / 2] two E2M1 codes per byte (even element low), scale [NE][rows][K / 16] E4M3, a factor per
// expert (amax / denominator). MXFP8: w [NE][rows][K] E4M3, scale [NE][rows][K / 32] E8M0 (2^(s - 127)). Each block's
// products are summed before its scale (the same values as Transformers' dequantized weights, summed in another
// order).
template <int FP4>
__device__ __forceinline__ float expert_row(const uint8_t* w, const uint8_t* sc, float factor, int rows, int K, int e,
                                            int r, const float* xs, int lane) {
    float acc = 0.f;
    if (FP4 == 1) {
        const uint8_t* wr = w + ((size_t)e * rows + r) * (K / 2);
        const uint8_t* sr = sc + ((size_t)e * rows + r) * (K / 16);
        for (int b = lane; b < K / 16; b += 32) {
            uint2 q = __ldg((const uint2*)(wr + b * 8));
            float bs = e4m3(__ldg(sr + b)) * 16384.f;
            const float4* xp = (const float4*)(xs + b * 16);
            uint32_t qq[2] = {q.x, q.y};
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                float4 x0 = xp[2 * j], x1 = xp[2 * j + 1];
                float2 v0 = fp4x2(qq[j] & 0xff), v1 = fp4x2((qq[j] >> 8) & 0xff);
                float2 v2 = fp4x2((qq[j] >> 16) & 0xff), v3 = fp4x2(qq[j] >> 24);
                s += v0.x * x0.x + v0.y * x0.y + v1.x * x0.z + v1.y * x0.w + v2.x * x1.x + v2.y * x1.y + v3.x * x1.z +
                     v3.y * x1.w;
            }
            acc += s * bs;
        }
        acc *= factor;
    } else {
        const uint8_t* wr = w + ((size_t)e * rows + r) * K;
        for (int b = lane; b < K / 32; b += 32) {
            float bs = scale8<FP4>(sc, ((size_t)e * rows + r) * (K / 32) + b);
            const uint4* q = (const uint4*)(wr + b * 32);
            const float4* xp = (const float4*)(xs + b * 32);
            float s = 0.f;
#pragma unroll
            for (int u = 0; u < 2; u++) {
                uint4 v = __ldg(q + u);
                uint32_t vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float4 xv = xp[u * 4 + j];
                    float2 a = v8x2<FP4>(vv[j] & 0xffff), c = v8x2<FP4>(vv[j] >> 16);
                    s += a.x * xv.x + a.y * xv.y + c.x * xv.z + c.y * xv.w;
                }
            }
            acc += s * bs;
        }
    }
    return warp_sum(acc);
}

// act[pair][FF] for the step's (token, k) pairs: gate and up rows of expert idx[pair] (the checkpoint interleaves them:
// row 2i gate i, row 2i + 1 up i), act = softcap(gate, 4) sigmoid(gate) softcap(up, 25). grid (FF / 8, n * TOPK),
// 256 threads: a warp per intermediate unit.
template <int FP4>
__device__ void moe_up(const float* x, const int* idx, const uint8_t* w, const uint8_t* sc, const float* factor,
                       float* act) {
    __shared__ __align__(16) float xs[H];
    int pair = blockIdx.y, t = pair / TOPK, e = idx[pair];
    for (int c = threadIdx.x; c < H; c += 256) xs[c] = x[(size_t)t * H + c];
    __syncthreads();
    int u = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    float f = FP4 == 1 ? factor[e] : 1.f;
    float g = expert_row<FP4>(w, sc, f, 2 * FF, H, e, 2 * u, xs, lane);
    float up = expert_row<FP4>(w, sc, f, 2 * FF, H, e, 2 * u + 1, xs, lane);
    if (lane == 0) {
        float a = tanhf(g / GATE_SOFTCAP) * GATE_SOFTCAP * (1.f / (1.f + expf(-g))) * (tanhf(up / UP_SOFTCAP) * UP_SOFTCAP);
        act[(size_t)pair * FF + u] = a;
    }
}
extern "C" __global__ void __launch_bounds__(256) moe_up_fp4(const float* x, const int* idx, const uint8_t* w,
                                                             const uint8_t* sc, const float* factor, float* act) {
    moe_up<1>(x, idx, w, sc, factor, act);
}
extern "C" __global__ void __launch_bounds__(256) moe_up_fp8(const float* x, const int* idx, const uint8_t* w,
                                                             const uint8_t* sc, const float* factor, float* act) {
    moe_up<0>(x, idx, w, sc, factor, act);
}
extern "C" __global__ void __launch_bounds__(256) moe_up_q8(const float* x, const int* idx, const uint8_t* w,
                                                            const uint8_t* sc, const float* factor, float* act) {
    moe_up<2>(x, idx, w, sc, factor, act);
}

// y[pair][H] = down rows of expert idx[pair] . act[pair], times the pair's routing weight. grid (H / 8, n * TOPK)
template <int FP4>
__device__ void moe_down(const float* act, const int* idx, const float* wt, const uint8_t* w, const uint8_t* sc,
                         const float* factor, float* y) {
    __shared__ __align__(16) float xs[FF];
    int pair = blockIdx.y, e = idx[pair];
    for (int c = threadIdx.x; c < FF; c += 256) xs[c] = act[(size_t)pair * FF + c];
    __syncthreads();
    int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    float v = expert_row<FP4>(w, sc, FP4 == 1 ? factor[e] : 1.f, H, FF, e, r, xs, lane);
    if (lane == 0) y[(size_t)pair * H + r] = v * wt[pair];
}
extern "C" __global__ void __launch_bounds__(256) moe_down_fp4(const float* act, const int* idx, const float* wt,
                                                               const uint8_t* w, const uint8_t* sc,
                                                               const float* factor, float* y) {
    moe_down<1>(act, idx, wt, w, sc, factor, y);
}
extern "C" __global__ void __launch_bounds__(256) moe_down_fp8(const float* act, const int* idx, const float* wt,
                                                               const uint8_t* w, const uint8_t* sc,
                                                               const float* factor, float* y) {
    moe_down<0>(act, idx, wt, w, sc, factor, y);
}
extern "C" __global__ void __launch_bounds__(256) moe_down_q8(const float* act, const int* idx, const float* wt,
                                                              const uint8_t* w, const uint8_t* sc,
                                                              const float* factor, float* y) {
    moe_down<2>(act, idx, wt, w, sc, factor, y);
}

// out[t] = sum over the token's 8 pairs (in expert order, as Transformers adds them), [N][H]
extern "C" __global__ void moe_sum(const float* y, const int* idx, float* out) {
    int t = blockIdx.x;
    int order[TOPK];
    for (int k = 0; k < TOPK; k++) order[k] = k;
    for (int a = 1; a < TOPK; a++)
        for (int b = a; b > 0 && idx[t * TOPK + order[b]] < idx[t * TOPK + order[b - 1]]; b--) {
            int tmp = order[b];
            order[b] = order[b - 1];
            order[b - 1] = tmp;
        }
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        float s = 0.f;
        for (int k = 0; k < TOPK; k++) s += y[((size_t)t * TOPK + order[k]) * H + c];
        out[(size_t)t * H + c] = s;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The output: rows out_rows of x to y [n_out][H]
extern "C" __global__ void gather_rows(const float* x, const int* rows, float* y, unsigned long long* keys) {
    int j = blockIdx.x;
    if (threadIdx.x == 0) keys[j] = 0;
    for (int c = threadIdx.x; c < H; c += blockDim.x) y[(size_t)j * H + c] = x[(size_t)rows[j] * H + c];
}

// Logits row j: softcap 30 tanh(l / 30) for the real vocabulary, -inf for the padding rows; the argmax key
// (ordered logit << 32 | ~index) as the sampler expects, the maximum over the row's blocks (keys zeroed by
// gather_rows). grid (n_out, LF_BLOCKS), 256 threads.
#define LF_BLOCKS 98
extern "C" __global__ void __launch_bounds__(256) logits_final(float* logits, unsigned long long* keys) {
    __shared__ unsigned long long best[8];
    int j = blockIdx.x;
    float* L = logits + (size_t)j * VOCAB;
    unsigned long long k = 0;
    for (int v = blockIdx.y * 256 + threadIdx.x; v < VOCAB; v += LF_BLOCKS * 256) {
        float x = v < VOCAB_REAL ? tanhf(L[v] / LOGIT_SOFTCAP) * LOGIT_SOFTCAP : -INFINITY;
        L[v] = x;
        unsigned long long kv = ((unsigned long long)ordered(x) << 32) | (unsigned)(~v);
        k = kv > k ? kv : k;
    }
    for (int o = 16; o > 0; o >>= 1) {
        unsigned long long other = __shfl_xor_sync(0xffffffff, k, o);
        k = other > k ? other : k;
    }
    if (threadIdx.x % 32 == 0) best[threadIdx.x / 32] = k;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 8; w++) k = best[w] > k ? best[w] : k;
        atomicMax(keys + j, k);
    }
}

// =================================================================================================================
// The decode path: steps of at most DEC_TOK tokens (decode, drafts), as few kernels as the data flow allows. The same
// arithmetic as the kernels above (per-token f32), fused; mod.rs picks it for n <= DEC_TOK. Within such a step a
// convolution state's entry a token writes (pos % CONV_RING) is never one another token of the step reads.
#define DEC_TOK 16
// tokens of one expert a work item takes at most (the items' kernels hold that many token rows)
#define ITEM_T 2

// A dense product of a layer: y[t][rows] (+)= x[t][K] . W^T for the step's tokens. A list of them shares a launch
// (tc_seg), each taking `blocks` blocks of 8 rows.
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

// Decode attention, split over keys: block (token i, key/value head kv, split s) with 4 warps takes every
// (S * 4)-th key from lo + s * 4 + warp for the GROUP query heads of kv; partial (max, sum, acc) per head and split to
// part[i][h][s] for dec_attn_out. Logits as `attention`'s.
#define ASPLIT 16
extern "C" __global__ void __launch_bounds__(128) dec_attn(const float* q, const int8_t* ck, const int8_t* cv, int len,
                                                           int sliding, const float* rel, const uint16_t* proj,
                                                           float* part, const int* tok_slot, const int* tok_pos) {
    __shared__ float wm[4][GROUP], wl[4][GROUP], wacc[4][GROUP][HD];
    __shared__ float rs[GROUP][DREL];
    int i = blockIdx.x, kv = blockIdx.y, s = blockIdx.z, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int slot = tok_slot[i], p = tok_pos[i];
    const float scale = rsqrtf((float)HD);
    float4 qv[GROUP];
    for (int g = 0; g < GROUP; g++) qv[g] = *(const float4*)(q + ((size_t)i * NH + kv * GROUP + g) * HD + lane * 4);
    // the relative states of the block's heads; a key's bias rel . proj[:, distance] made where it is needed (only the
    // last REL positions have one: at most REL / 64 keys a warp)
    if (threadIdx.x < GROUP * DREL)
        rs[threadIdx.x / DREL][threadIdx.x % DREL] = rel[((size_t)i * NH + kv * GROUP) * DREL + threadIdx.x];
    __syncthreads();
    int lo = sliding ? max(0, p - WIN + 1) : 0;
    float m[GROUP], l[GROUP], acc[GROUP][4];
    for (int g = 0; g < GROUP; g++) {
        m[g] = -INFINITY, l[g] = 0.f;
        for (int d = 0; d < 4; d++) acc[g][d] = 0.f;
    }
    // the relative biases of the warp's next 32 keys, lane j the j-th's (rel . proj[:, distance], in registers: no
    // reductions per key)
    const int stride = gridDim.z * 4;
    float bl[GROUP];
    int it = 0;
    for (int kp = lo + s * 4 + warp; kp <= p; kp += stride, it++) {
        if (it % 32 == 0) {
            int kl = kp + lane * stride, dl = p - kl;
#pragma unroll
            for (int g = 0; g < GROUP; g++) bl[g] = 0.f;
            if (kl <= p && dl < REL) {
#pragma unroll
                for (int j = 0; j < DREL; j++) {
                    float pj = bf(proj[j * REL + dl]);
#pragma unroll
                    for (int g = 0; g < GROUP; g++) bl[g] = fmaf(rs[g][j], pj, bl[g]);
                }
            }
        }
        size_t o = ((size_t)slot * len + kp % len) * (sliding ? KROW16 : KROW);
        float4 kk = kv_at(ck + o, kv, lane * 4, sliding), vv = kv_at(cv + o, kv, lane * 4, sliding);
        int dist = p - kp;
        for (int g = 0; g < GROUP; g++) {
            float sc = warp_sum(qv[g].x * kk.x + qv[g].y * kk.y + qv[g].z * kk.z + qv[g].w * kk.w) * scale;
            float bk = __shfl_sync(0xffffffff, bl[g], it % 32);
            if (dist < REL) sc += bk;
            float mn = fmaxf(m[g], sc), c = expf(m[g] - mn), e = expf(sc - mn);
            l[g] = l[g] * c + e;
            acc[g][0] = acc[g][0] * c + e * vv.x;
            acc[g][1] = acc[g][1] * c + e * vv.y;
            acc[g][2] = acc[g][2] * c + e * vv.z;
            acc[g][3] = acc[g][3] * c + e * vv.w;
            m[g] = mn;
        }
    }
    for (int g = 0; g < GROUP; g++) {
        if (lane == 0) wm[warp][g] = m[g], wl[warp][g] = l[g];
        for (int d = 0; d < 4; d++) wacc[warp][g][lane * 4 + d] = acc[g][d];
    }
    __syncthreads();
    // the block's partial per head: (max, sum, acc[HD])
    int d = threadIdx.x;
    for (int g = 0; g < GROUP; g++) {
        float mm = -INFINITY;
        for (int w = 0; w < 4; w++) mm = fmaxf(mm, wm[w][g]);
        float a = 0.f, tot = 0.f;
        if (mm > -INFINITY) {
            for (int w = 0; w < 4; w++) {
                float c = expf(wm[w][g] - mm);
                a += wacc[w][g][d] * c;
                tot += wl[w][g] * c;
            }
        }
        float* pp = part + (((size_t)i * NH + kv * GROUP + g) * ASPLIT + s) * (HD + 2);
        pp[2 + d] = a;
        if (d == 0) pp[0] = mm, pp[1] = tot;
    }
}

// The splits merged with the sink: out = (sum acc) / (sum l + e^sink), times sigmoid(gate). grid (n, NH), HD threads.
extern "C" __global__ void __launch_bounds__(HD) dec_attn_out(const float* part, const float* sink, const float* gate,
                                                              float* out, int splits) {
    int i = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* pp = part + ((size_t)i * NH + h) * ASPLIT * (HD + 2);
    float sk = sink[(size_t)i * NH + h], mm = sk;
    for (int s = 0; s < splits; s++) mm = fmaxf(mm, pp[s * (HD + 2)]);
    float tot = expf(sk - mm), a = 0.f;
    for (int s = 0; s < splits; s++) {
        float ms = pp[s * (HD + 2)];
        if (ms == -INFINITY) continue;
        float c = expf(ms - mm);
        tot += pp[s * (HD + 2) + 1] * c;
        a += pp[s * (HD + 2) + 2 + d] * c;
    }
    size_t o = ((size_t)i * NH + h) * HD + d;
    out[o] = (a / tot) * (1.f / (1.f + expf(-gate[o])));
}

// Top 8 of a token's router logits by a warp (lane holds experts lane + 32 j): idx and weights as `route`
__device__ __forceinline__ void topk_warp(const float* logits, const float* bias, int* idx, float* wt, int lane) {
    float sc[4], key[4];
    for (int j = 0; j < 4; j++) {
        sc[j] = 1.f / (1.f + expf(-__ldcg(logits + lane + 32 * j)));
        key[j] = sc[j] + bias[lane + 32 * j];
    }
    float sum = 0.f, chosen[TOPK];
    int pick[TOPK];
    for (int k = 0; k < TOPK; k++) {
        // the largest key, the lowest expert on ties (as route's scan)
        float bk = -INFINITY;
        int be = NE;
        for (int j = 0; j < 4; j++)
            if (key[j] > bk || (key[j] == bk && lane + 32 * j < be)) bk = key[j], be = lane + 32 * j;
        for (int o = 16; o > 0; o >>= 1) {
            float ok = __shfl_xor_sync(0xffffffff, bk, o);
            int oe = __shfl_xor_sync(0xffffffff, be, o);
            if (ok > bk || (ok == bk && oe < be)) bk = ok, be = oe;
        }
        pick[k] = be;
        if (be % 32 == lane) key[be / 32] = -INFINITY;
        chosen[k] = __shfl_sync(0xffffffff, lane == be % 32 ? sc[be / 32] : 0.f, be % 32);
        sum += chosen[k];
    }
    if (lane < TOPK) {
        idx[lane] = pick[lane];
        wt[lane] = chosen[lane] / (sum + 1e-20f) * ROUTE_SCALE;
    }
}

// ---- the experts of a decode step grouped: each distinct expert's weights are read once for all of its tokens
// The routing of a decode step (one block, a warp per token: n <= DEC_TOK) and its plan: the distinct experts in
// ascending order uexp[u], their pairs upair[ustart[u] .. ustart[u + 1]] (pair = token * TOPK + k, ascending), the
// count nu; idx[pair], wt[pair] as route's.
__device__ void route_plan(const float* logits, const float* rbias, int* idx, float* wt, int* uexp, int* ustart,
                           int* upair, int* nu, int n, int* iexp, int* ip0, int* ic, int* ni);
extern "C" __global__ void __launch_bounds__(512) dec_route(const float* logits, const float* rbias, int* idx, float* wt,
                                                            int* uexp, int* ustart, int* upair, int* nu, int n,
                                                            int* iexp, int* ip0, int* ic, int* ni) {
    route_plan(logits, rbias, idx, wt, uexp, ustart, upair, nu, n, iexp, ip0, ic, ni);
}
// dec_route's work by a block of at least 128 threads (a warp a token for the top 8)
__device__ void route_plan(const float* logits, const float* rbias, int* idx, float* wt, int* uexp, int* ustart,
                           int* upair, int* nu, int n, int* iexp, int* ip0, int* ic, int* ni) {
    // the top 8 per token (a warp each), then per expert its pairs: counts, an exclusive scan over the 128 experts (of
    // the counts, of the distinct experts and of the 2-token work items), each pair's place by its rank among its
    // expert's earlier pairs; all in parallel
    __shared__ int cnt[NE], first[NE], sidx[DEC_TOK * TOPK], wsum[3][4];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (threadIdx.x < NE) cnt[threadIdx.x] = 0;
    for (int tk = warp; tk < n; tk += blockDim.x / 32)
        topk_warp(logits + (size_t)tk * NE, rbias, idx + tk * TOPK, wt + tk * TOPK, lane);
    __syncthreads();
    int P = n * TOPK;
    for (int p = threadIdx.x; p < P; p += blockDim.x) sidx[p] = idx[p], atomicAdd(&cnt[idx[p]], 1);
    __syncthreads();
    // scan over the experts: 4 warps of 32
    int e = threadIdx.x, c = 0, inc0 = 0, inc1 = 0, inc2 = 0;
    if (e < NE) {
        c = cnt[e];
        int v0 = c, v1 = c > 0, v2 = (c + ITEM_T - 1) / ITEM_T;
        inc0 = v0, inc1 = v1, inc2 = v2;
        for (int o = 1; o < 32; o <<= 1) {
            int a = __shfl_up_sync(0xffffffff, inc0, o), b = __shfl_up_sync(0xffffffff, inc1, o),
                d = __shfl_up_sync(0xffffffff, inc2, o);
            if (lane >= o) inc0 += a, inc1 += b, inc2 += d;
        }
        if (lane == 31) wsum[0][warp] = inc0, wsum[1][warp] = inc1, wsum[2][warp] = inc2;
    }
    __syncthreads();
    if (e < NE) {
        int b0 = 0, b1 = 0, b2 = 0;
        for (int w = 0; w < warp; w++) b0 += wsum[0][w], b1 += wsum[1][w], b2 += wsum[2][w];
        int f = b0 + inc0 - c, u = b1 + inc1 - (c > 0), it = b2 + inc2 - (c + ITEM_T - 1) / ITEM_T;
        first[e] = f;
        if (c) {
            uexp[u] = e, ustart[u] = f;
            if (iexp)
                for (int k = 0; k < (c + ITEM_T - 1) / ITEM_T; k++)
                    iexp[it + k] = e, ip0[it + k] = f + ITEM_T * k, ic[it + k] = min(ITEM_T, c - ITEM_T * k);
        }
        if (e == NE - 1) {
            int nuv = b1 + inc1, total = b0 + inc0;
            ustart[nuv] = total;
            *nu = nuv;
            if (iexp) *ni = b2 + inc2;
        }
    }
    __syncthreads();
    // each pair's place: after the earlier pairs of its expert
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        int ex = sidx[p], r = 0;
        for (int q = 0; q < p; q++) r += sidx[q] == ex;
        upair[first[ex] + r] = p;
    }
}

// =================================================================================================================
// DSpark, the checkpoint's drafter (mtp.safetensors; src/cuda/inkling/dspark.rs): a 3-layer block drafter over the
// target's features (the partial block entering visits 5, 23, 41 and the final norm's output) and a recurrent head.
// Its arithmetic only decides which drafts are proposed: the target checks every one, so the output stays the
// target's whatever it proposes.
#define DS_FF 9216
#define DS_BLOCK 8
#define DS_R 256
#define DS_THETA 1000000.0f

// The mixed context features of n committed positions: out[L][t] = norm_L(sum_f alpha[L][f] feat[f][rows[t]]) for the three
// layers and the head (L = 3), alpha = softmax over fuse_w's row (bf16 [4][4]). grid (n, 4), 256 threads.
extern "C" __global__ void __launch_bounds__(256) ds_mix(const float* feat, size_t fstride, const int* rows,
                                                         const uint16_t* fuse,
                                                         const uint16_t* n0, const uint16_t* n1, const uint16_t* n2,
                                                         const uint16_t* n3, float* out, size_t ostride) {
    __shared__ float sh[32];
    int t = blockIdx.x, L = blockIdx.y;
    float a[4], mx = -INFINITY, sum = 0.f;
    for (int f = 0; f < 4; f++) a[f] = bf(fuse[L * 4 + f]), mx = fmaxf(mx, a[f]);
    for (int f = 0; f < 4; f++) sum += a[f] = expf(a[f] - mx);
    const uint16_t* nw = L == 0 ? n0 : L == 1 ? n1 : L == 2 ? n2 : n3;
    float* y = out + L * ostride + (size_t)t * H;
    float ss = 0.f;
    for (int c = threadIdx.x; c < H; c += 256) {
        float v = 0.f;
        for (int f = 0; f < 4; f++) v += (a[f] / sum) * feat[f * fstride + (size_t)rows[t] * H + c];
        y[c] = v;
        ss += v * v;
    }
    float r = rsqrtf(block_sum(ss, sh) / H + EPS);
    for (int c = threadIdx.x; c < H; c += 256) y[c] = bf(nw[c]) * (y[c] * r);
}

// Per head (a warp): x = w * x / rms(x) over HD (w bf16 [HD]), then with `rope` neox rotary at position pos
// (pairs (d, d + HD / 2), theta 1e6). x [rows][heads][HD]; row j's position pos0[j / per] + j % per (per = 1: the
// positions of the rows themselves).
__device__ __forceinline__ void head_rms_rope(float* x, const uint16_t* w, int pos, bool rope, int lane) {
    float v[4], ss = 0.f;
    for (int j = 0; j < 4; j++) v[j] = x[lane + 32 * j], ss += v[j] * v[j];
    float r = rsqrtf(warp_sum(ss) / HD + EPS);
    for (int j = 0; j < 4; j++) v[j] = bf(w[lane + 32 * j]) * (v[j] * r);
    if (rope) {
        // lane holds d = lane, lane + 32 (first half) and lane + 64, lane + 96 (their partners)
        for (int j = 0; j < 2; j++) {
            int d = lane + 32 * j;
            float inv = powf(DS_THETA, -2.f * d / HD), s, c;
            sincosf((float)pos * inv, &s, &c);
            float a = v[j], b = v[j + 2];
            v[j] = a * c - b * s;
            v[j + 2] = b * c + a * s;
        }
    }
    for (int j = 0; j < 4; j++) x[lane + 32 * j] = v[j];
}

// The context keys and values of n committed positions into draft layer L's cache [slots][len][KVD] (ring of len):
// k = rope(k_norm_ctx(k)), v as projected. grid (n), 256 threads (8 warps = the 8 kv heads).
// q8: the full layer's cache, int8 rows of KROW bytes as the target's full visits (a scale per head), else f32 rows
extern "C" __global__ void __launch_bounds__(256) ds_ctx_kv(float* k, const float* v, const uint16_t* knorm,
                                                            int8_t* ck, int8_t* cv, int len, int q8, const int* slot,
                                                            const int* pos) {
    int t = blockIdx.x, hh = threadIdx.x / 32, lane = threadIdx.x % 32;
    float* kr = k + (size_t)t * KVD + hh * HD;
    head_rms_rope(kr, knorm, pos[t], true, lane);
    __syncwarp();
    const float* vr = v + (size_t)t * KVD + hh * HD;
    size_t row = (size_t)slot[t] * len + pos[t] % len;
    if (q8) {
        float km = 0.f, vm = 0.f;
        for (int j = 0; j < 4; j++) km = fmaxf(km, fabsf(kr[lane + 32 * j])), vm = fmaxf(vm, fabsf(vr[lane + 32 * j]));
        km = warp_max(km), vm = warp_max(vm);
        int8_t *ko = ck + row * KROW, *vo = cv + row * KROW;
        for (int j = 0; j < 4; j++) {
            int d = lane + 32 * j;
            ko[hh * HD + d] = kv_q8(kr[d], km);
            vo[hh * HD + d] = kv_q8(vr[d], vm);
        }
        if (lane == 0) *(float*)(ko + KVD + 4 * hh) = km / 127.f, *(float*)(vo + KVD + 4 * hh) = vm / 127.f;
        return;
    }
    float *ko = (float*)ck + row * KVD + hh * HD, *vo = (float*)cv + row * KVD + hh * HD;
    for (int j = 0; j < 4; j++) {
        int d = lane + 32 * j;
        ko[d] = kr[d];
        vo[d] = vr[d];
    }
}

// The block's inputs, DS_BLOCK rows per drafted sequence b: row 0 the anchor's normed embedding (the target's),
// rows 1.. the mask embedding. grid (B * DS_BLOCK), 256 threads.
extern "C" __global__ void __launch_bounds__(256) ds_block_in(const int* anchor, const uint8_t* emb_tab, int q8,
                                                              const uint16_t* emb_norm, const uint16_t* mask, float* x) {
    __shared__ float sh[32];
    int r = blockIdx.x, b = r / DS_BLOCK, i = r % DS_BLOCK;
    float* y = x + (size_t)r * H;
    if (i > 0) {
        for (int c = threadIdx.x; c < H; c += 256) y[c] = bf(mask[c]);
        return;
    }
    __shared__ __align__(16) uint8_t emb[2 * H];
    emb_load(emb_tab, q8, anchor[b], emb);
    const int id = 0;
    float ss = 0.f;
    for (int c = threadIdx.x; c < H; c += 256) {
        float e = emb_at(emb, q8, id, c);
        ss += e * e;
    }
    float rr = rsqrtf(block_sum(ss, sh) / H + EPS);
    for (int c = threadIdx.x; c < H; c += 256) y[c] = bf(emb_norm[c]) * (emb_at(emb, q8, id, c) * rr);
}

// The block's queries and keys: per-head norms and rotary at P_b + i. q [B*8][NH][HD], k [B*8][NKV][HD].
// grid (B * DS_BLOCK), 256 threads.
extern "C" __global__ void __launch_bounds__(256) ds_block_qk(float* q, float* k, const uint16_t* qn,
                                                              const uint16_t* kn, const int* p0) {
    int r = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int pos = p0[r / DS_BLOCK] + r % DS_BLOCK;
    for (int hh = warp; hh < NH; hh += 8) head_rms_rope(q + ((size_t)r * NH + hh) * HD, qn, pos, true, lane);
    head_rms_rope(k + ((size_t)r * NKV + warp) * HD, kn, pos, true, lane);
}

// The block's attention: query row r (of block b, head h) over the context keys of its slot at positions
// [lo, P_b - 1] (lo = 0, or P_b - WIN in the sliding layers 0 and 2) and the block's 8 keys, no mask inside the block.
// grid (B * DS_BLOCK, NH), 128 threads.
extern "C" __global__ void __launch_bounds__(128) ds_attn(const float* q, const float* k, const float* v,
                                                          const int8_t* ck, const int8_t* cv, int len, int sliding,
                                                          const int* slot, const int* p0, float* out) {
    __shared__ float wm[4], wl[4], wacc[4][HD];
    int r = blockIdx.x, h = blockIdx.y, b = r / DS_BLOCK, warp = threadIdx.x / 32, lane = threadIdx.x % 32, kv = h / GROUP;
    int P = p0[b], sl = slot[b];
    const float scale = rsqrtf((float)HD);
    float4 qv = *(const float4*)(q + ((size_t)r * NH + h) * HD + lane * 4);
    int lo = sliding ? max(0, P - WIN) : 0;
    float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    // context positions lo .. P - 1, then the block's 8 (index P .. P + 7)
    for (int kp = lo + warp; kp < P + DS_BLOCK; kp += 4) {
        float4 kk, vv;
        if (kp < P) {
            size_t row = (size_t)sl * len + kp % len;
            if (sliding) {
                size_t o = row * KVD + kv * HD + lane * 4;
                kk = *(const float4*)((const float*)ck + o), vv = *(const float4*)((const float*)cv + o);
            } else {
                kk = kv_at(ck + row * KROW, kv, lane * 4, 0), vv = kv_at(cv + row * KROW, kv, lane * 4, 0);
            }
        } else {
            size_t o = ((size_t)(b * DS_BLOCK + kp - P) * NKV + kv) * HD + lane * 4;
            kk = *(const float4*)(k + o), vv = *(const float4*)(v + o);
        }
        float s = warp_sum(qv.x * kk.x + qv.y * kk.y + qv.z * kk.z + qv.w * kk.w) * scale;
        float mn = fmaxf(m, s), c = expf(m - mn), e = expf(s - mn);
        l = l * c + e;
        acc[0] = acc[0] * c + e * vv.x;
        acc[1] = acc[1] * c + e * vv.y;
        acc[2] = acc[2] * c + e * vv.z;
        acc[3] = acc[3] * c + e * vv.w;
        m = mn;
    }
    if (lane == 0) wm[warp] = m, wl[warp] = l;
    for (int d = 0; d < 4; d++) wacc[warp][lane * 4 + d] = acc[d];
    __syncthreads();
    int d = threadIdx.x;
    float mm = -INFINITY;
    for (int w = 0; w < 4; w++) mm = fmaxf(mm, wm[w]);
    float a = 0.f, tot = 0.f;
    for (int w = 0; w < 4; w++) {
        if (wm[w] == -INFINITY) continue;
        float c = expf(wm[w] - mm);
        a += wacc[w][d] * c, tot += wl[w] * c;
    }
    out[((size_t)r * NH + h) * HD + d] = a / tot;
}

// SwiGLU of the draft MLP: g[r][c] = silu(g) * u, [rows][DS_FF] each
extern "C" __global__ void ds_swiglu(float* g, const float* u, int rows) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)rows * DS_FF) g[i] = silu(g[i]) * u[i];
}

// The head's step i input: j[b] = [s | w1[prev]] (512) for the [768][512] product that follows. grid (B), 256 threads.
extern "C" __global__ void __launch_bounds__(256) ds_head_j(const float* state, const int* prev, const uint16_t* w1,
                                                            float* j) {
    int b = blockIdx.x;
    for (int c = threadIdx.x; c < DS_R; c += 256) {
        j[(size_t)b * 2 * DS_R + c] = state[(size_t)b * DS_R + c];
        j[(size_t)b * 2 * DS_R + DS_R + c] = bf(w1[(size_t)prev[b] * DS_R + c]);
    }
}

// The head's step i update from zj = Wsp . j ([B][768]): z = zj + zhf[b][i] + bias, g = sigmoid(z0), c = tanh(z1),
// s = g s + (1 - g) c, lat = tanh(z2). grid (B), 256 threads.
extern "C" __global__ void __launch_bounds__(256) ds_head_update(float* state, const float* zj, const float* zhf,
                                                                 const uint16_t* rb, int i, float* lat) {
    int b = blockIdx.x;
    const float* z1 = zj + (size_t)b * 3 * DS_R;
    const float* z2 = zhf + ((size_t)b * (DS_BLOCK - 1) + i) * 3 * DS_R;
    for (int c = threadIdx.x; c < DS_R; c += 256) {
        float zg = z1[c] + z2[c] + bf(rb[c]), zc = z1[DS_R + c] + z2[DS_R + c] + bf(rb[DS_R + c]);
        float zo = z1[2 * DS_R + c] + z2[2 * DS_R + c] + bf(rb[2 * DS_R + c]);
        float g = 1.f / (1.f + expf(-zg));
        state[(size_t)b * DS_R + c] = g * state[(size_t)b * DS_R + c] + (1.f - g) * tanhf(zc);
        lat[(size_t)b * DS_R + c] = tanhf(zo);
    }
}

// The head's logits of step i and the draft: logits = softcap(base[b][i] + Wf . lat + bf) over the real vocabulary
// (Wf = lm_head . hidden_out folded at load, bf16 [VOCAB][256]; bf its bias), the argmax into keys[b] (zeroed
// first: ds_head_take). grid (VOCAB / 256 / 8, B), 256 threads: a warp per 8 rows... one row per thread group.
#define DSV_BLOCKS 256
extern "C" __global__ void __launch_bounds__(256) ds_head_logits(const float* base, int i, const uint16_t* wf,
                                                                 const float* bfv, const float* lat,
                                                                 unsigned long long* keys, float* sums, int nreal,
                                                                 int nv) {
    __shared__ __align__(16) float l[DS_R];
    __shared__ unsigned long long best[8];
    int b = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int c = threadIdx.x; c < DS_R; c += 256) l[c] = lat[(size_t)b * DS_R + c];
    __syncthreads();
    // base [b][i][nv]: the rows of the vocabulary (or of the draft vocabulary), the first nreal of them candidates
    const float* bs = base + ((size_t)b * (DS_BLOCK - 1) + i) * nv;
    unsigned long long kbest = 0;
    float se = 0.f;  // sum of e^(x - 30) (the softcap bounds x by 30): the draft's probability
    // a warp per row: 256 columns = 32 lanes x 8 (one 16-byte load each)
    for (int v = blockIdx.x * 8 + warp; v < nreal; v += DSV_BLOCKS * 8) {
        uint4 q = __ldg((const uint4*)(wf + (size_t)v * DS_R) + lane);
        uint32_t qq[4] = {q.x, q.y, q.z, q.w};
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++)
            a += __uint_as_float(qq[j] << 16) * l[lane * 8 + 2 * j] + __uint_as_float(qq[j] & 0xffff0000u) * l[lane * 8 + 2 * j + 1];
        a = warp_sum(a);
        float x = tanhf((bs[v] + a + bfv[v]) / LOGIT_SOFTCAP) * LOGIT_SOFTCAP;
        unsigned long long kv = ((unsigned long long)ordered(x) << 32) | (unsigned)(~v);
        kbest = kv > kbest ? kv : kbest;
        se += expf(x - LOGIT_SOFTCAP);
    }
    __shared__ float ses[8];
    if (lane == 0) best[warp] = kbest, ses[warp] = se;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < 8; w++) t += ses[w];
        for (int w = 1; w < 8; w++) kbest = best[w] > kbest ? best[w] : kbest;
        atomicMax(keys + b, kbest);
        atomicAdd(sums + b, t);
    }
}

// The drafts of step i from the keys: drafts[b][i] = prev[b] = the argmax; the keys zeroed for the next step.
// One block of 32 threads.
extern "C" __global__ void ds_head_take(unsigned long long* keys, float* sums, int* prev, int* drafts, float* probs,
                                        int i, int B, const int* ids) {
    for (int b = threadIdx.x; b < B; b += 32) {
        int t = (int)(~(unsigned)keys[b]);
        if (ids) t = ids[t];  // a draft vocabulary's row: its token
        unsigned u = (unsigned)(keys[b] >> 32);
        float x = __uint_as_float(u & 0x80000000u ? u & 0x7fffffffu : ~u);
        prev[b] = t;
        drafts[b * (DS_BLOCK - 1) + i] = t;
        probs[b * (DS_BLOCK - 1) + i] = expf(x - LOGIT_SOFTCAP) / sums[b];
        keys[b] = 0;
        sums[b] = 0.f;
    }
}

// Rows rows[j] of x [.][C] into y [j][C]
extern "C" __global__ void ds_gather(const float* x, const int* rows, float* y, int C) {
    int j = blockIdx.x;
    for (int c = threadIdx.x; c < C; c += blockDim.x) y[(size_t)j * C + c] = x[(size_t)rows[j] * C + c];
}

// The head's per-step inputs [h_i | f] (4608) for block b's rows i = 1 .. 7: hfin's row and the sequence's f_rnn.
// grid (B * 7), 256 threads.
extern "C" __global__ void ds_hf_cat(const float* hfin, const float* frnn, float* y) {
    int r = blockIdx.x, b = r / (DS_BLOCK - 1), i = r % (DS_BLOCK - 1) + 1;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        y[(size_t)r * 2 * H + c] = hfin[((size_t)b * DS_BLOCK + i) * H + c];
        y[(size_t)r * 2 * H + H + c] = frnn[(size_t)b * H + c];
    }
}

// y[c][r] = bf16(x[r][c]): x f32 [R][C] (a load-time transpose)
extern "C" __global__ void ds_transpose_bf16(const float* x, uint16_t* y, int R, int C) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)R * C) return;
    size_t c = i / R, r = i % R;
    __nv_bfloat16 v = __float2bfloat16(x[r * C + c]);
    y[i] = *(uint16_t*)&v;
}

// ---- the experts of a decode step, lane-major: each lane holds its column blocks of the tokens' inputs in registers
// and streams R rows of the expert against them (the inputs read once per R rows, R loads in flight per lane).
// rows of expert e from r0; c <= NT inputs xs[t] (global); acc[j][t] = row r0 + j . xs[t], summed over the warp.
template <int FP4, int K, int R, int NT>
__device__ __forceinline__ void exp_rows(const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc, int rows, int e,
                                         int r0, const float* const* xs, int c, int lane, float (&acc)[R][NT]) {
#pragma unroll
    for (int j = 0; j < R; j++)
#pragma unroll
        for (int t = 0; t < NT; t++) acc[j][t] = 0.f;
    constexpr int VB = FP4 == 1 ? 16 : 32;  // values per scale block
    constexpr int NB = K / VB, IT = (NB + 31) / 32;
#pragma unroll 1
    for (int it = 0; it < IT; it++) {
        int b = lane + 32 * it;
        if (b >= NB) break;
        // this lane's block of every token's input
        float xr[NT][VB];
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t < c) {
                const float4* xp = (const float4*)(xs[t] + b * VB);
#pragma unroll
                for (int q = 0; q < VB / 4; q++) {
                    float4 v = __ldg(xp + q);
                    xr[t][4 * q] = v.x, xr[t][4 * q + 1] = v.y, xr[t][4 * q + 2] = v.z, xr[t][4 * q + 3] = v.w;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < R; j++) {
            size_t row = (size_t)e * rows + r0 + j;
            float wv[VB], bs;
            if (FP4 == 1) {
                uint2 q = __ldg((const uint2*)(w + row * (K / 2) + b * 8));
                bs = e4m3(__ldg(sc + row * NB + b)) * 16384.f;
                fp4x8(q.x, wv), fp4x8(q.y, wv + 8);
            } else {
                const uint4* qp = (const uint4*)(w + row * K + b * 32);
                bs = scale8<FP4>(sc, row * NB + b);
#pragma unroll
                for (int u = 0; u < 2; u++) {
                    uint4 q = __ldg(qp + u);
                    uint32_t qq[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                    for (int i = 0; i < 4; i++) v8x4<FP4>(qq[i], wv + u * 16 + 4 * i);
                }
            }
#pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t < c) {
                    float s = 0.f;
#pragma unroll
                    for (int i = 0; i < VB; i++) s += wv[i] * xr[t][i];
                    acc[j][t] += s * bs;
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < R; j++)
#pragma unroll
        for (int t = 0; t < NT; t++) acc[j][t] = warp_sum(acc[j][t]);
}

// rows per warp for NT tokens (registers: NT * 16 inputs, R * NT sums)
#ifndef EXP_R1
#define EXP_R1 8
#endif
#define EXP_R(NT) ((NT) == 1 ? EXP_R1 : (NT) <= 2 ? 16 : (NT) <= 4 ? 8 : (NT) <= 8 ? 4 : 2)

// Up products of the step's distinct experts (dec_route's plan): block (row block, u), 8 warps of EXP_R(NT) rows each
// (gate and up rows interleaved: row 2i gate i, 2i + 1 up i); act[pair][FF]. grid (2 FF / (8 R), n * TOPK).
template <int FP4, int NT, int R = EXP_R(NT)>
__device__ void exp_up(const float* x, const int* uexp, const int* ustart, const int* upair, const int* nu,
                       const uint8_t* w, const uint8_t* sc, const float* factor, float* act) {
    int u = blockIdx.y;
    if (u >= *nu) return;
    __shared__ const float* xs[NT];
    __shared__ int pairs[NT];
    int e = uexp[u], p0 = ustart[u], c = ustart[u + 1] - p0;
    if (threadIdx.x < c) pairs[threadIdx.x] = upair[p0 + threadIdx.x], xs[threadIdx.x] = x + (size_t)(upair[p0 + threadIdx.x] / TOPK) * H;
    __syncthreads();
    int r0 = (blockIdx.x * 8 + threadIdx.x / 32) * R, lane = threadIdx.x % 32;
    float acc[R][NT];
    exp_rows<FP4, H, R, NT>(w, sc, 2 * FF, e, r0, xs, c, lane, acc);
    float f = FP4 == 1 ? factor[e] : 1.f;
    if (lane == 0)
#pragma unroll
        for (int j = 0; j < R; j += 2)
#pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t >= c) break;
                float g = acc[j][t] * f, up = acc[j + 1][t] * f;
                act[(size_t)pairs[t] * FF + (r0 + j) / 2] =
                    tanhf(g / GATE_SOFTCAP) * GATE_SOFTCAP * (1.f / (1.f + expf(-g))) * (tanhf(up / UP_SOFTCAP) * UP_SOFTCAP);
            }
}

// Down products likewise: y[pair][H] = rows . act[pair] times the pair's weight. grid (H / (8 R), n * TOPK)
template <int FP4, int NT, int R = EXP_R(NT)>
__device__ void exp_down(const float* act, const float* wt, const int* uexp, const int* ustart, const int* upair,
                         const int* nu, const uint8_t* w, const uint8_t* sc, const float* factor, float* y) {
    int u = blockIdx.y;
    if (u >= *nu) return;
    __shared__ const float* xs[NT];
    __shared__ int pairs[NT];
    int e = uexp[u], p0 = ustart[u], c = ustart[u + 1] - p0;
    if (threadIdx.x < c) pairs[threadIdx.x] = upair[p0 + threadIdx.x], xs[threadIdx.x] = act + (size_t)upair[p0 + threadIdx.x] * FF;
    __syncthreads();
    int r0 = (blockIdx.x * 8 + threadIdx.x / 32) * R, lane = threadIdx.x % 32;
    float acc[R][NT];
    exp_rows<FP4, FF, R, NT>(w, sc, H, e, r0, xs, c, lane, acc);
    float f = FP4 == 1 ? factor[e] : 1.f;
    if (lane == 0)
#pragma unroll
        for (int j = 0; j < R; j++)
#pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t >= c) break;
                int p = pairs[t];
                y[(size_t)p * H + r0 + j] = acc[j][t] * f * wt[p];
            }
}

#define EXP(NT, F, FMT)                                                                                              \
    extern "C" __global__ void __launch_bounds__(256)                                                               \
        exp_up_##F##_t##NT(const float* x, const int* uexp, const int* ustart, const int* upair, const int* nu,     \
                           const uint8_t* w, const uint8_t* sc, const float* factor, float* act) {                  \
        exp_up<FMT, NT>(x, uexp, ustart, upair, nu, w, sc, factor, act);                                            \
    }                                                                                                                \
    extern "C" __global__ void __launch_bounds__(256)                                                               \
        exp_down_##F##_t##NT(const float* act, const float* wt, const int* uexp, const int* ustart,                 \
                             const int* upair, const int* nu, const uint8_t* w, const uint8_t* sc,                  \
                             const float* factor, float* y) {                                                       \
        exp_down<FMT, NT>(act, wt, uexp, ustart, upair, nu, w, sc, factor, y);                                      \
    }
EXP(1, fp4, 1)
EXP(1, fp8, 0)
EXP(1, q8, 2)

// exp_rows over virtual rows of 2 physical rows (2 NB scale blocks a lane strides over: no lane idles while another
// does a third pass over a row of 72 blocks); acc[j][t] for physical rows r0 .. r0 + R (R even)
template <int FP4, int K, int R, int NT>
__device__ __forceinline__ void exp_rows_v(const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc, int rows,
                                           int e, int r0, const float* const* xs, int c, int lane,
                                           float (&acc)[R][NT]) {
    static_assert(FP4 == 1, "NVFP4 only");
#pragma unroll
    for (int j = 0; j < R; j++)
#pragma unroll
        for (int t = 0; t < NT; t++) acc[j][t] = 0.f;
    constexpr int NB = K / 16, NV = 2 * NB, IT = (NV + 31) / 32;
    // the down products' short rows (K = FF: 5 passes) unrolled, their loads issued ahead (item_down 360 -> 467 GB/s
    // in a lab of 3 tokens); the up products' 9 passes stay rolled (unrolled they lose occupancy)
    constexpr int UNR = K == FF ? IT : 1;
#pragma unroll UNR
    for (int it = 0; it < IT; it++) {
        int q = lane + 32 * it;
        if (q >= NV) continue;
        int ph = q >= NB, b = q - ph * NB;
        float xr[NT][16];
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t < c) {
                const float4* xp = (const float4*)(xs[t] + b * 16);
#pragma unroll
                for (int z = 0; z < 4; z++) {
                    float4 v = __ldg(xp + z);
                    xr[t][4 * z] = v.x, xr[t][4 * z + 1] = v.y, xr[t][4 * z + 2] = v.z, xr[t][4 * z + 3] = v.w;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < R / 2; j++) {
            size_t row = (size_t)e * rows + r0 + 2 * j + ph;
            uint2 qw = __ldg((const uint2*)(w + row * (K / 2) + b * 8));
            float bs = e4m3(__ldg(sc + row * NB + b)) * 16384.f;
            float wv[16];
            fp4x8(qw.x, wv), fp4x8(qw.y, wv + 8);
#pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t < c) {
                    float s0 = 0.f, s1 = 0.f;
#pragma unroll
                    for (int i = 0; i < 16; i += 2) s0 = fmaf(wv[i], xr[t][i], s0), s1 = fmaf(wv[i + 1], xr[t][i + 1], s1);
                    float v = (s0 + s1) * bs;
                    if (ph) acc[2 * j + 1][t] += v;
                    else acc[2 * j][t] += v;
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < R; j++)
#pragma unroll
        for (int t = 0; t < NT; t++) acc[j][t] = warp_sum(acc[j][t]);
}

// exp_up / exp_down over work items (route_plan's: an expert and at most ITEM_T of its tokens): block (row block, item)
template <int FP4, int R, int NT>
__device__ void item_up(const float* x, const int* iexp, const int* ip0, const int* ic, const int* ni, const int* upair,
                        const uint8_t* w, const uint8_t* sc, const float* factor, float* act) {
    int u = blockIdx.y;
    if (u >= *ni) return;
    __shared__ const float* xs[NT];
    __shared__ int pairs[NT];
    int e = iexp[u], p0 = ip0[u], c = ic[u];
    if (threadIdx.x < c) pairs[threadIdx.x] = upair[p0 + threadIdx.x], xs[threadIdx.x] = x + (size_t)(upair[p0 + threadIdx.x] / TOPK) * H;
    __syncthreads();
    int r0 = (blockIdx.x * 8 + threadIdx.x / 32) * R, lane = threadIdx.x % 32;
    float acc[R][NT];
    if constexpr (FP4 == 1) exp_rows_v<1, H, R, NT>(w, sc, 2 * FF, e, r0, xs, c, lane, acc);
    else exp_rows<FP4, H, R, NT>(w, sc, 2 * FF, e, r0, xs, c, lane, acc);
    float f = FP4 == 1 ? factor[e] : 1.f;
    if (lane == 0)
#pragma unroll
        for (int j = 0; j < R; j += 2)
#pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t >= c) break;
                float g = acc[j][t] * f, up = acc[j + 1][t] * f;
                act[(size_t)pairs[t] * FF + (r0 + j) / 2] =
                    tanhf(g / GATE_SOFTCAP) * GATE_SOFTCAP * (1.f / (1.f + expf(-g))) * (tanhf(up / UP_SOFTCAP) * UP_SOFTCAP);
            }
}
template <int FP4, int R, int NT>
__device__ void item_down(const float* act, const float* wt, const int* iexp, const int* ip0, const int* ic,
                          const int* ni, const int* upair, const uint8_t* w, const uint8_t* sc, const float* factor,
                          float* y) {
    int u = blockIdx.y;
    if (u >= *ni) return;
    __shared__ const float* xs[NT];
    __shared__ int pairs[NT];
    int e = iexp[u], p0 = ip0[u], c = ic[u];
    if (threadIdx.x < c) pairs[threadIdx.x] = upair[p0 + threadIdx.x], xs[threadIdx.x] = act + (size_t)upair[p0 + threadIdx.x] * FF;
    __syncthreads();
    int r0 = (blockIdx.x * 8 + threadIdx.x / 32) * R, lane = threadIdx.x % 32;
    float acc[R][NT];
    if constexpr (FP4 == 1) exp_rows_v<1, FF, R, NT>(w, sc, H, e, r0, xs, c, lane, acc);
    else exp_rows<FP4, FF, R, NT>(w, sc, H, e, r0, xs, c, lane, acc);
    float f = FP4 == 1 ? factor[e] : 1.f;
    if (lane == 0)
#pragma unroll
        for (int j = 0; j < R; j++)
#pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t >= c) break;
                int p = pairs[t];
                y[(size_t)p * H + r0 + j] = acc[j][t] * f * wt[p];
            }
}
#define ITEM_R 8
#ifndef ITEM_MINB
#define ITEM_MINB 1
#endif
#define ITEMS(F, FP4)                                                                                                \
    extern "C" __global__ void __launch_bounds__(256, ITEM_MINB)                                                    \
        item_up_##F(const float* x, const int* iexp, const int* ip0, const int* ic, const int* ni, const int* upair, \
                    const uint8_t* w, const uint8_t* sc, const float* factor, float* act) {                         \
        item_up<FP4, ITEM_R, ITEM_T>(x, iexp, ip0, ic, ni, upair, w, sc, factor, act);                                   \
    }                                                                                                                \
    extern "C" __global__ void __launch_bounds__(256, ITEM_MINB)                                                    \
        item_down_##F(const float* act, const float* wt, const int* iexp, const int* ip0, const int* ic,            \
                      const int* ni, const int* upair, const uint8_t* w, const uint8_t* sc, const float* factor,    \
                      float* y) {                                                                                    \
        item_down<FP4, ITEM_R, ITEM_T>(act, wt, iexp, ip0, ic, ni, upair, w, sc, factor, y);                             \
    }
ITEMS(fp4, 1)
ITEMS(fp8, 0)
ITEMS(q8, 2)

// =================================================================================================================
// Tensor-core products for steps of 2 to 8 tokens: y[t][M] (+)= x[t][K] . W^T with W bf16 repacked in mma A-fragment
// order (tc_pack: per 16 x 16 tile, lane l's 16 bytes = its a0..a3 of mma.m16n8k16, one contiguous 512-byte read a
// warp) and x f32 split into SPLIT bf16 parts (hi, mid, lo: their sum is x to ~24 bits, so with the bf16 weights the
// products are f32's up to the summation order; SPLIT 1 for the drafter, whose precision only decides its drafts).
// Accumulation f32. Block: KS warps over K slices of R row tiles each, reduced in shared memory. M padded to 16 rows.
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
    int NKT = K / 16, kper = (NKT + KS - 1) / KS, k0 = warp * kper, k1 = min(NKT, k0 + kper);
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
    int NKB = K / 32, kper = (NKB + KS - 1) / KS, k0 = warp * kper, k1 = min(NKB, k0 + kper);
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

// =================================================================================================================
// Experts of a prompt step, grouped: the step's (token, k) pairs sorted by expert, so that an expert's rows are read
// once for all its tokens and multiplied on the tensor cores (the kernels above read them once per pair). An expert's
// pairs take slots in pair order, padded to whole tiles of 8 (the mma's n); an item is an expert and at most GRP_T8 of
// its tiles. The products are tc_gemv's: weights as bf16 A fragments (an E2M1 or E4M3 code times its block scale is
// exact in bf16: at most 6 significant bits), the input split into 3 bf16 parts, each 16-wide slice in a fresh
// accumulator, f32 sums: f32's products up to the summation order.
#define GRP_T8 8
#define GRP_SPLIT 1
// f16 fragments and products (a code times its block scale is exact in f16 too; the inputs rounded to f16, as the
// Qwen engine's products take them)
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

// The grouping (one block of 1,024 threads over the pairs): slot[pair], pair[slot] (-1: a padding slot), the items
// (expert, first tile, tiles), their count and the tiles' count. n * TOPK pairs. An expert's pairs take its slots in
// any order (a pair's sums do not depend on its slot).
extern "C" __global__ void __launch_bounds__(1024) grp_plan(const int* idx, int n, int* slot, int* pair, int* iexp,
                                                            int* it0, int* itn, int* ni, int* ntt) {
    __shared__ int cnt[NE], tile0[NE], fill[NE];
    int np = n * TOPK;
    if (threadIdx.x < NE) cnt[threadIdx.x] = 0, fill[threadIdx.x] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < np; p += blockDim.x) atomicAdd(&cnt[idx[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int t = 0, k = 0;
        for (int x = 0; x < NE; x++) {
            int tl = (cnt[x] + 7) / 8;
            tile0[x] = t;
            for (int a = 0; a < tl; a += GRP_T8) iexp[k] = x, it0[k] = t + a, itn[k] = min(GRP_T8, tl - a), k++;
            t += tl;
        }
        *ni = k, *ntt = t;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < np; p += blockDim.x) {
        int e = idx[p], s = tile0[e] * 8 + atomicAdd(&fill[e], 1);
        slot[p] = s, pair[s] = p;
    }
    if (threadIdx.x < NE) {
        int e = threadIdx.x;
        for (int s = tile0[e] * 8 + cnt[e]; s < tile0[e] * 8 + (cnt[e] + 7) / 8 * 8; s++) pair[s] = -1;
    }
}

// A tile's 8 rows of K values as B fragments in GRP_SPLIT bf16 parts: out[tile][K / 16][GRP_SPLIT][32 lanes] (lane:
// token lane / 4 of the tile, k = 16 kt + 2 (lane % 4) + {0, 1} and + 8). grid (tiles at most), 256 threads: warp w
// takes k tiles w, w + 8, ...
template <int K, bool ACT>
__device__ __forceinline__ void grp_pack(const float* x, const int* pair, const int* ntt, uint2* out) {
    int tile = blockIdx.x;
    if (tile >= *ntt) return;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, q = lane & 3;
    int p = pair[tile * 8 + g];
    // ACT: the slot's gate and up sums (row 2i gate i, 2i + 1 up i) to the activation; else the pair's token's row
    const float* xr = ACT ? x + (size_t)(tile * 8 + g) * (2 * K) : x + (size_t)(p < 0 ? 0 : p / TOPK) * K;
    for (int kt = warp; kt < K / 16; kt += 8) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        if (p >= 0) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int c = kt * 16 + 2 * q + (i & 1) + (i >> 1) * 8;
                if (ACT) {
                    float2 gu = *(const float2*)(xr + 2 * c);
                    v[i] = tanhf(gu.x / GATE_SOFTCAP) * GATE_SOFTCAP * (1.f / (1.f + expf(-gu.x))) *
                           (tanhf(gu.y / UP_SOFTCAP) * UP_SOFTCAP);
                } else {
                    v[i] = xr[c];
                }
            }
        }
        uint2* o = out + ((size_t)tile * (K / 16) + kt) * GRP_SPLIT * 32 + lane;
#pragma unroll
        for (int s = 0; s < GRP_SPLIT; s++) {
            float h[4];
#pragma unroll
            for (int i = 0; i < 4; i++) h[i] = __half2float(__float2half_rn(v[i]));
            o[s * 32] = make_uint2(pack_h2(h[0], h[1]), pack_h2(h[2], h[3]));
#pragma unroll
            for (int i = 0; i < 4; i++) v[i] -= h[i];
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) grp_pack_x(const float* x, const int* pair, const int* ntt,
                                                             uint2* out) {
    grp_pack<H, false>(x, pair, ntt, out);
}
extern "C" __global__ void __launch_bounds__(256) grp_pack_act(const float* gu, const int* pair, const int* ntt,
                                                               uint2* out) {
    grp_pack<FF, true>(gu, pair, ntt, out);
}

// Rows r and r + 8 of expert e's packed projection at k tile kt as this lane's A fragment (tc_pack's order), in two
// steps: the raw bytes (grp_raw: loads only, so that a warp has several k tiles' in flight) and their values
struct GrpRaw {
    uint32_t w[2];  // per row: its 4 code bytes (FP4: bytes q and q + 4; FP8: 2q, 2q + 1, 2q + 8, 2q + 9)
    uint16_t s[2];  // per row: the block's scale (a byte; Q8_0: f16 bits)
};
template <int FP4, int K>
__device__ __forceinline__ GrpRaw grp_raw(const uint8_t* w, const uint8_t* sc, size_t row, int kt, int q) {
    GrpRaw o;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        size_t r = row + 8 * j;
        if (FP4 == 1) {
            const uint8_t* wr = w + r * (K / 2) + kt * 8;
            o.w[j] = (uint32_t)__ldg(wr + q) | ((uint32_t)__ldg(wr + q + 4) << 8);
            o.s[j] = __ldg(sc + r * (K / 16) + kt);
        } else {
            const uint8_t* wr = w + r * K + kt * 16;
            o.w[j] = (uint32_t)__ldg((const uint16_t*)(wr + 2 * q)) | ((uint32_t)__ldg((const uint16_t*)(wr + 2 * q + 8)) << 16);
            o.s[j] = FP4 == 2 ? __ldg((const uint16_t*)sc + r * (K / 32) + kt / 2) : __ldg(sc + r * (K / 32) + kt / 2);
        }
    }
    return o;
}
template <int FP4>
__device__ __forceinline__ uint4 grp_a(const GrpRaw& o) {
    uint32_t a[2][2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        if (FP4 == 1) {
            float bs = e4m3(o.s[j]) * 16384.f;
            float2 lo = fp4x2(o.w[j] & 0xff), hi = fp4x2(o.w[j] >> 8);
            a[j][0] = pack_h2(lo.x * bs, lo.y * bs), a[j][1] = pack_h2(hi.x * bs, hi.y * bs);
        } else {
            float bs = FP4 == 2 ? __half2float(*(const __half*)&o.s[j]) : exp2f((float)o.s[j] - 127.f) * 256.f;
            float2 lo = v8x2<FP4>(o.w[j] & 0xffff), hi = v8x2<FP4>(o.w[j] >> 16);
            a[j][0] = pack_h2(lo.x * bs, lo.y * bs), a[j][1] = pack_h2(hi.x * bs, hi.y * bs);
        }
    }
    return make_uint4(a[0][0], a[1][0], a[0][1], a[1][1]);
}

// y[slot][M] = (rows of the item's expert) . x[slot] for the item's tiles, times the expert's factor: grid (M / 128,
// items at most), 256 threads: a warp takes a 16-row tile over all of K, GRP_NB k tiles' weights and inputs loaded
// before they are multiplied (a warp that waits for one tile's bytes at a time runs at a fraction of the memory's
// speed). xp: grp_pack's fragments.
#define GRP_R 1
#define GRP_NB 2
template <int FP4, int M, int K>
__device__ __forceinline__ void grp_mm(const uint2* xp, const int* iexp, const int* it0, const int* itn, const int* ni,
                                       const uint8_t* w, const uint8_t* sc, const float* factor, float* y) {
    int u = blockIdx.y;
    if (u >= *ni) return;
    int e = iexp[u], t0 = it0[u], nt = itn[u];
    int rt = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, q = lane & 3;
    size_t row = (size_t)e * M + rt * 16 + g;
    float c[GRP_T8][4];
#pragma unroll
    for (int j = 0; j < GRP_T8; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
    const uint2* xt = xp + (size_t)t0 * (K / 16) * 32 + lane;
    for (int k0 = 0; k0 < K / 16; k0 += GRP_NB) {
        GrpRaw raw[GRP_NB];
        uint2 b[GRP_NB][GRP_T8];
#pragma unroll
        for (int i = 0; i < GRP_NB; i++) raw[i] = grp_raw<FP4, K>(w, sc, row, k0 + i, q);
#pragma unroll
        for (int i = 0; i < GRP_NB; i++)
#pragma unroll
            for (int j = 0; j < GRP_T8; j++)
                b[i][j] = j < nt ? __ldg(xt + ((size_t)j * (K / 16) + k0 + i) * 32) : make_uint2(0, 0);
#pragma unroll
        for (int i = 0; i < GRP_NB; i++) {
            uint4 a = grp_a<FP4>(raw[i]);
#pragma unroll
            for (int j = 0; j < GRP_T8; j++) {
                if (j < nt) {
                    float t[4] = {0.f, 0.f, 0.f, 0.f};
                    mma_f16(t, a, b[i][j].x, b[i][j].y);
#pragma unroll
                    for (int z = 0; z < 4; z++) c[j][z] += t[z];
                }
            }
        }
    }
    float f = FP4 == 1 ? factor[e] : 1.f;
    int r = rt * 16 + g;
#pragma unroll
    for (int j = 0; j < GRP_T8; j++) {
        if (j < nt) {
            float* o = y + (size_t)((t0 + j) * 8 + 2 * q) * M + r;
            o[0] = c[j][0] * f, o[M] = c[j][1] * f, o[8] = c[j][2] * f, o[M + 8] = c[j][3] * f;
        }
    }
}
#define GRP(F, FP4)                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256)                                                               \
        grp_up_##F(const uint2* xp, const int* iexp, const int* it0, const int* itn, const int* ni, const uint8_t* w,\
                   const uint8_t* sc, const float* factor, float* y) {                                               \
        grp_mm<FP4, 2 * FF, H>(xp, iexp, it0, itn, ni, w, sc, factor, y);                                            \
    }                                                                                                                \
    extern "C" __global__ void __launch_bounds__(256)                                                               \
        grp_down_##F(const uint2* xp, const int* iexp, const int* it0, const int* itn, const int* ni,                \
                     const uint8_t* w, const uint8_t* sc, const float* factor, float* y) {                           \
        grp_mm<FP4, H, FF>(xp, iexp, it0, itn, ni, w, sc, factor, y);                                                \
    }
GRP(fp4, 1)
GRP(fp8, 0)
GRP(q8, 2)

// The grouped experts as a tiled product: block (128 rows of the item's expert, item: up to 8 tiles of 8 tokens), 8
// warps of 32 rows x 32 tokens; per 32 columns of K the block dequantizes its 128 rows into shared memory once (f16:
// a code times its block scale, as grp_a) and stages the tokens' fragments (grp_pack's) with cp.async, both double
// buffered; A fragments by ldmatrix. The same products as grp_mm (f16 weights and inputs, f32 sums).
#define G2_KC 32
#define G2_AP (G2_KC + 8)
template <int FP4, int K>
__device__ __forceinline__ void g2_load(const uint8_t* w, const uint8_t* sc, size_t row, int k0, int half,
                                        uint4& raw, uint32_t& sbits) {
    // this thread's 16 values of the row: columns k0 + 16 half ..
    int c = k0 + 16 * half;
    if (FP4 == 1) {
        uint2 v = __ldg((const uint2*)(w + row * (K / 2) + c / 2));
        raw = make_uint4(v.x, v.y, 0, 0);
        sbits = __ldg(sc + row * (K / 16) + c / 16);
    } else {
        raw = __ldg((const uint4*)(w + row * K + c));
        sbits = FP4 == 2 ? __ldg((const uint16_t*)sc + row * (K / 32) + c / 32) : __ldg(sc + row * (K / 32) + c / 32);
    }
}
template <int FP4>
__device__ __forceinline__ void g2_store(const uint4& raw, uint32_t sbits, __half* dst) {
    float v[16], bs;
    if (FP4 == 1) {
        bs = e4m3(sbits) * 16384.f;
        fp4x8(raw.x, v), fp4x8(raw.y, v + 8);
    } else {
        bs = FP4 == 2 ? __half2float(*(const __half*)&sbits) : exp2f((float)sbits - 127.f) * 256.f;
        uint32_t ww[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int i = 0; i < 4; i++) v8x4<FP4>(ww[i], v + 4 * i);
    }
    uint32_t h[8];
#pragma unroll
    for (int i = 0; i < 8; i++) h[i] = pack_h2(v[2 * i] * bs, v[2 * i + 1] * bs);
    *(uint4*)dst = make_uint4(h[0], h[1], h[2], h[3]);
    *(uint4*)(dst + 8) = make_uint4(h[4], h[5], h[6], h[7]);
}
template <int FP4, int M, int K>
__device__ __forceinline__ void grp2_mm(const uint2* xp, const int* iexp, const int* it0, const int* itn,
                                        const int* ni, const uint8_t* w, const uint8_t* sc, const float* factor,
                                        float* y) {
    __shared__ __align__(16) __half As[2][128][G2_AP];
    __shared__ __align__(16) uint2 Bs[2][8][G2_KC / 16][32];
    int u = blockIdx.y;
    if (u >= *ni) return;
    int e = iexp[u], t0 = it0[u], nt = itn[u];
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane >> 2, q = lane & 3;
    int wr = warp >> 1, wt = warp & 1;  // rows 32 wr .., token tiles wt, wt + 2, ..
    int r0 = blockIdx.x * 128;
    // the A rows this thread dequantizes: row tid / 2, 16 columns (half)
    size_t arow = (size_t)e * M + r0 + tid / 2;
    int ahalf = tid & 1;
    auto stage_b = [&](int b, int k0) {
        // nt tiles x 2 k16 x 32 lanes x 8 bytes: 16-byte copies of 2 lanes
        for (int c = tid; c < nt * (G2_KC / 16) * 16; c += 256) {
            int j = c / ((G2_KC / 16) * 16), kk = (c / 16) % (G2_KC / 16), l2 = c % 16;
            cp_async16(&Bs[b][j][kk][2 * l2], xp + ((size_t)(t0 + j) * (K / 16) + k0 / 16 + kk) * 32 + 2 * l2);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float c[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.f;
    uint4 raw;
    uint32_t sb;
    g2_load<FP4, K>(w, sc, arow, 0, ahalf, raw, sb);
    stage_b(0, 0);
    g2_store<FP4>(raw, sb, &As[0][tid / 2][16 * ahalf]);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += G2_KC, buf ^= 1) {
        bool more = k0 + G2_KC < K;
        if (more) {
            g2_load<FP4, K>(w, sc, arow, k0 + G2_KC, ahalf, raw, sb);
            stage_b(buf ^ 1, k0 + G2_KC);
        }
#pragma unroll
        for (int kk = 0; kk < G2_KC / 16; kk++) {
            uint4 a[2];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                int rr = 32 * wr + 16 * mt + (lane % 8) + 8 * ((lane / 8) % 2), cc = 16 * kk + 8 * (lane / 16);
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(&As[buf][rr][cc]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[mt].x), "=r"(a[mt].y), "=r"(a[mt].z), "=r"(a[mt].w)
                             : "r"(addr));
            }
#pragma unroll
            for (int jt = 0; jt < 4; jt++) {
                int j = wt + 2 * jt;
                if (j >= nt) break;
                uint2 bb = Bs[buf][j][kk][lane];
#pragma unroll
                for (int mt = 0; mt < 2; mt++) mma_f16(c[mt][jt], a[mt], bb.x, bb.y);
            }
        }
        if (more) {
            g2_store<FP4>(raw, sb, &As[buf ^ 1][tid / 2][16 * ahalf]);
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
    }
    float f = FP4 == 1 ? factor[e] : 1.f;
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
        int r = r0 + 32 * wr + 16 * mt + g;
#pragma unroll
        for (int jt = 0; jt < 4; jt++) {
            int j = wt + 2 * jt;
            if (j >= nt) break;
            float* o = y + (size_t)((t0 + j) * 8 + 2 * q) * M + r;
            o[0] = c[mt][jt][0] * f, o[M] = c[mt][jt][1] * f, o[8] = c[mt][jt][2] * f, o[M + 8] = c[mt][jt][3] * f;
        }
    }
}
#define GRP2(F, FP4)                                                                                                 \
    extern "C" __global__ void __launch_bounds__(256)                                                               \
        grp2_up_##F(const uint2* xp, const int* iexp, const int* it0, const int* itn, const int* ni,                 \
                    const uint8_t* w, const uint8_t* sc, const float* factor, float* y) {                            \
        grp2_mm<FP4, 2 * FF, H>(xp, iexp, it0, itn, ni, w, sc, factor, y);                                           \
    }                                                                                                                \
    extern "C" __global__ void __launch_bounds__(256)                                                               \
        grp2_down_##F(const uint2* xp, const int* iexp, const int* it0, const int* itn, const int* ni,               \
                      const uint8_t* w, const uint8_t* sc, const float* factor, float* y) {                          \
        grp2_mm<FP4, H, FF>(xp, iexp, it0, itn, ni, w, sc, factor, y);                                               \
    }
GRP2(fp4, 1)
GRP2(fp8, 0)
GRP2(q8, 2)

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
// (token, head) for every distance first, relb[n][NH][REL] = rel . proj (grid (n, NH), 256 threads)
extern "C" __global__ void __launch_bounds__(256) attn_relb(const float* rel, const uint16_t* proj, float* relb) {
    int i = blockIdx.x, h = blockIdx.y;
    const float* r = rel + ((size_t)i * NH + h) * DREL;
    float rr[DREL];
#pragma unroll
    for (int j = 0; j < DREL; j++) rr[j] = r[j];
    for (int d = threadIdx.x; d < REL; d += 256) {
        float b = 0.f;
#pragma unroll
        for (int j = 0; j < DREL; j++) b += rr[j] * bf(proj[j * REL + d]);
        relb[((size_t)i * NH + h) * REL + d] = b;
    }
}
// then a warp per (16 tokens of one slot, head): tiles of 16 keys, S = Q K^T and O += P V as m16n8k16 f16 products
// with f32 sums (Q, K, V and P rounded to f16), online softmax per row, masks per row (its position, its window), the
// sink at the end. Logits as `attention`'s. grid (ceil(n / 16), NH), 32 threads.
extern "C" __global__ void __launch_bounds__(32) attn_tile(const float* q, const int8_t* ck, const int8_t* cv, int len,
                                                           int sliding, const float* relb, const float* sink,
                                                           float* out, const int* tok_slot, const int* tok_pos,
                                                           int n) {
    int t0 = blockIdx.x * 16, h = blockIdx.y, lane = threadIdx.x, g = lane >> 2, qq = lane & 3, kv = h / GROUP;
    int row[2] = {t0 + g, t0 + g + 8}, p[2], lo[2];
    int slot = tok_slot[t0], pmax = -1, lomin = 0x7fffffff;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        p[j] = row[j] < n ? tok_pos[row[j]] : -1;
        lo[j] = sliding ? max(0, p[j] - WIN + 1) : 0;
        pmax = max(pmax, p[j]);
        if (p[j] >= 0) lomin = min(lomin, lo[j]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        pmax = max(pmax, __shfl_xor_sync(0xffffffff, pmax, o));
        lomin = min(lomin, __shfl_xor_sync(0xffffffff, lomin, o));
    }
    // Q as A fragments per 16 dims: rows g and g + 8, dims 2 qq + {0, 1} and + 8
    uint4 qf[HD / 16];
#pragma unroll
    for (int d = 0; d < HD / 16; d++) {
        uint32_t a[2][2];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float2 x = make_float2(0.f, 0.f), y = x;
            if (p[j] >= 0) {
                const float* qr = q + ((size_t)row[j] * NH + h) * HD + 16 * d + 2 * qq;
                x = *(const float2*)qr, y = *(const float2*)(qr + 8);
            }
            a[j][0] = pack_h2(x.x, x.y), a[j][1] = pack_h2(y.x, y.y);
        }
        qf[d] = make_uint4(a[0][0], a[1][0], a[0][1], a[1][1]);
    }
    const float scale = rsqrtf((float)HD);
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    float O[HD / 8][4];
#pragma unroll
    for (int d = 0; d < HD / 8; d++) O[d][0] = O[d][1] = O[d][2] = O[d][3] = 0.f;
    const int rowb = sliding ? KROW16 : KROW;
    const int8_t* kh = ck + (size_t)slot * len * rowb;
    const int8_t* vh = cv + (size_t)slot * len * rowb;
    for (int kb = lomin & ~15; kb <= pmax; kb += 16) {
        // S: this lane's rows g, g + 8 against keys kb + 8 half + 2 qq + {0, 1}
        float S[2][4];
#pragma unroll
        for (int half = 0; half < 2; half++) {
            S[half][0] = S[half][1] = S[half][2] = S[half][3] = 0.f;
            const int8_t* kr0 = kh + (size_t)((kb + half * 8 + g) % len) * rowb;
            if (sliding) {
                const uint32_t* kr = (const uint32_t*)(kr0 + 2 * (kv * HD + 2 * qq));
#pragma unroll
                for (int d = 0; d < HD / 16; d++) mma_f16(S[half], qf[d], kr[8 * d], kr[8 * d + 4]);
            } else {
                const int8_t* kr = kr0 + kv * HD + 2 * qq;
#pragma unroll
                for (int d = 0; d < HD / 16; d++) {
                    float ks = kv_scale(kr0, kv, 16 * d);
                    mma_f16(S[half], qf[d], pack_h2((float)kr[16 * d] * ks, (float)kr[16 * d + 1] * ks),
                            pack_h2((float)kr[16 * d + 8] * ks, (float)kr[16 * d + 9] * ks));
                }
            }
        }
        // scores, masks, the rows' maxima over the tile (a row's 16 keys are on the 4 lanes of its g)
        float tm[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int half = 0; half < 2; half++)
#pragma unroll
            for (int c = 0; c < 4; c++) {
                int j = c >> 1, key = kb + half * 8 + 2 * qq + (c & 1), dist = p[j] - key;
                float s = -INFINITY;
                if (key <= p[j] && key >= lo[j]) {
                    s = S[half][c] * scale;
                    if (dist < REL) s += relb[((size_t)row[j] * NH + h) * REL + dist];
                }
                S[half][c] = s;
                tm[j] = fmaxf(tm[j], s);
            }
        float f[2];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            tm[j] = fmaxf(tm[j], __shfl_xor_sync(0xffffffff, tm[j], 1));
            tm[j] = fmaxf(tm[j], __shfl_xor_sync(0xffffffff, tm[j], 2));
            float mn = fmaxf(m[j], tm[j]);
            f[j] = m[j] == -INFINITY ? 0.f : expf(m[j] - mn);
            m[j] = mn;
        }
        float ps[2] = {0.f, 0.f};
#pragma unroll
        for (int half = 0; half < 2; half++)
#pragma unroll
            for (int c = 0; c < 4; c++) {
                int j = c >> 1;
                float e = S[half][c] == -INFINITY ? 0.f : expf(S[half][c] - m[j]);
                S[half][c] = e;
                ps[j] += e;
            }
#pragma unroll
        for (int j = 0; j < 2; j++) {
            ps[j] += __shfl_xor_sync(0xffffffff, ps[j], 1);
            ps[j] += __shfl_xor_sync(0xffffffff, ps[j], 2);
            l[j] = l[j] * f[j] + ps[j];
        }
        // O += P V: P as the A fragment (rows g, g + 8; keys 2 qq + {0, 1} and + 8), V's dims 8 d + g of those keys
        // (a full layer's values times their scales, rounded to f16)
        const int8_t *vr0[4], *vr[4];
#pragma unroll
        for (int z = 0; z < 4; z++) {
            vr0[z] = vh + (size_t)((kb + 2 * qq + (z & 1) + (z >> 1) * 8) % len) * rowb;
            vr[z] = vr0[z] + (sliding ? 2 * (kv * HD + g) : kv * HD + g);
        }
        uint4 pa = make_uint4(pack_h2(S[0][0], S[0][1]), pack_h2(S[0][2], S[0][3]), pack_h2(S[1][0], S[1][1]),
                              pack_h2(S[1][2], S[1][3]));
        float sv[4] = {1.f, 1.f, 1.f, 1.f};
#pragma unroll
        for (int d = 0; d < HD / 8; d++) {
            O[d][0] *= f[0], O[d][1] *= f[0], O[d][2] *= f[1], O[d][3] *= f[1];
            if (sliding) {
                auto hh = [&](int z) { return (uint32_t) * (const uint16_t*)(vr[z] + 16 * d); };
                mma_f16(O[d], pa, hh(0) | (hh(1) << 16), hh(2) | (hh(3) << 16));
            } else {
                if ((d & 1) == 0)
#pragma unroll
                    for (int z = 0; z < 4; z++) sv[z] = kv_scale(vr0[z], kv, 8 * d);
                mma_f16(O[d], pa, pack_h2((float)vr[0][8 * d] * sv[0], (float)vr[1][8 * d] * sv[1]),
                        pack_h2((float)vr[2][8 * d] * sv[2], (float)vr[3][8 * d] * sv[3]));
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        if (p[j] < 0) continue;
        float tot = l[j] + expf(sink[(size_t)row[j] * NH + h] - m[j]);
        float* o = out + ((size_t)row[j] * NH + h) * HD + 2 * qq;
#pragma unroll
        for (int d = 0; d < HD / 8; d++) o[8 * d] = O[d][2 * j] / tot, o[8 * d + 1] = O[d][2 * j + 1] / tot;
    }
}

// Attention on the tensor cores for prompt and decode steps alike (flash attention over the KV cache): block (a tile of
// 16 tokens, key/value head kv, key split z) of GROUP warps, warp j the tile's rows for query head kv * GROUP + j. The
// block stages 64 keys at a time in shared memory as f16 (a full layer's int8 times its head's scale, a sliding
// ring's f16), read once for its 3 heads and 16 tokens. S = Q K^T and O += P V as m16n8k16 f16 products with f32 sums,
// online softmax per row, per-row masks (its position, its window, its slot), the relative bias from relb. A tile's
// tokens may belong to several slots (a decode step's sequences): one pass over the keys per slot. FA_SPLITS > 1
// (grid z): each split takes its share of the keys and writes partial (max, sum, O) rows to part for fa_combine;
// one split writes out (the sink folded in).
#define FA_KT 64
#define FA_KP (HD + 8)   // Ks row pitch (halves): rows 16 bytes apart in banks
#define FA_VP (FA_KT + 8)
extern "C" __global__ void __launch_bounds__(32 * GROUP) fa(const float* q, const int8_t* ck, const int8_t* cv, int len,
                                                            int sliding, const float* relb, const float* sink,
                                                            float* out, float* part, const int* tok_slot,
                                                            const int* tok_pos, int n) {
    __shared__ __align__(16) __half Ks[FA_KT][FA_KP];
    __shared__ __align__(16) __half Vt[HD][FA_VP];
    __shared__ int pass_slot[16], pass_any;
    int t0 = blockIdx.x * 16, kv = blockIdx.y, z = blockIdx.z, Z = gridDim.z;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, qq = lane & 3, h = kv * GROUP + warp;
    const int rowb = sliding ? KROW16 : KROW;
    // this lane's rows (tokens t0 + g, t0 + g + 8): positions, window starts, slots
    int row[2] = {t0 + g, t0 + g + 8}, p[2], lo[2], sl[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        bool ok = row[j] < n;
        p[j] = ok ? tok_pos[row[j]] : -1;
        sl[j] = ok ? tok_slot[row[j]] : -1;
        lo[j] = sliding ? max(0, p[j] - WIN + 1) : 0;
    }
    if (threadIdx.x == 0) {
        int k = 0, last = -2;
        for (int i = 0; i < 16; i++) {
            int s_ = t0 + i < n ? tok_slot[t0 + i] : -1;
            if (s_ >= 0 && s_ != last) pass_slot[k++] = s_, last = s_;
        }
        for (; k < 16; k++) pass_slot[k] = -1;
        // whether split z has keys in any pass (else its partial rows say so, and the block is done)
        int any = 0;
        for (int ps = 0; ps < 16 && pass_slot[ps] >= 0; ps++) {
            int kmin = 0x7fffffff, kmax = -1;
            for (int i = 0; i < 16; i++) {
                int t = t0 + i;
                if (t < n && tok_slot[t] == pass_slot[ps]) {
                    int pp = tok_pos[t];
                    kmin = min(kmin, sliding ? max(0, pp - WIN + 1) : 0), kmax = max(kmax, pp);
                }
            }
            kmin &= ~(FA_KT - 1);
            int ntile = (kmax - kmin) / FA_KT + 1, per = (ntile + Z - 1) / Z;
            any |= z * per < ntile;
        }
        pass_any = any;
    }
    __syncthreads();
    if (!pass_any) {
#pragma unroll
        for (int r = 0; r < 2; r++)
            if (p[r] >= 0 && qq == 0) {
                float* pp = part + (((size_t)row[r] * NH + h) * Z + z) * (HD + 2);
                pp[0] = -INFINITY, pp[1] = 0.f;
            }
        return;
    }
    // Q as A fragments per 16 dims
    uint4 qf[HD / 16];
#pragma unroll
    for (int d = 0; d < HD / 16; d++) {
        uint32_t a[2][2];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float2 x = make_float2(0.f, 0.f), y = x;
            if (p[j] >= 0) {
                const float* qr = q + ((size_t)row[j] * NH + h) * HD + 16 * d + 2 * qq;
                x = *(const float2*)qr, y = *(const float2*)(qr + 8);
            }
            a[j][0] = pack_h2(x.x, x.y), a[j][1] = pack_h2(y.x, y.y);
        }
        qf[d] = make_uint4(a[0][0], a[1][0], a[0][1], a[1][1]);
    }
    // the tile's distinct slots (tokens of a slot are contiguous)
    const float scale = rsqrtf((float)HD);
    for (int ps = 0; ps < 16; ps++) {
        int slot = pass_slot[ps];
        if (slot < 0) break;
        // the pass's key range: the block's rows of this slot (all warps share the tokens)
        int kmin = 0x7fffffff, kmax = -1;
        for (int i = 0; i < 16; i++) {
            int t = t0 + i;
            if (t < n && tok_slot[t] == slot) {
                int pp = tok_pos[t];
                kmin = min(kmin, sliding ? max(0, pp - WIN + 1) : 0), kmax = max(kmax, pp);
            }
        }
        kmin &= ~(FA_KT - 1);
        int ntile = (kmax - kmin) / FA_KT + 1, per = (ntile + Z - 1) / Z;
        int ka = kmin + z * per * FA_KT, kb = min(kmax + 1, ka + per * FA_KT);
        bool mine[2] = {sl[0] == slot, sl[1] == slot};
        float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
        float O[HD / 8][4];
#pragma unroll
        for (int d = 0; d < HD / 8; d++) O[d][0] = O[d][1] = O[d][2] = O[d][3] = 0.f;
        const int8_t* kh = ck + (size_t)slot * len * rowb;
        const int8_t* vh = cv + (size_t)slot * len * rowb;
        for (int k0 = ka; k0 < kb; k0 += FA_KT) {
            // stage keys k0 .. k0 + 63 (those outside [ka, kb) as zeros): thread i takes 16-dim chunks
            __syncthreads();
            for (int c = threadIdx.x; c < FA_KT * (HD / 16); c += 32 * GROUP) {
                int key = c / (HD / 16), d0 = (c % (HD / 16)) * 16, kp = k0 + key;
                __half kx[16], vx[16];
                if (kp >= ka && kp < kb) {
                    const int8_t* kr = kh + (size_t)(kp % len) * rowb;
                    const int8_t* vr = vh + (size_t)(kp % len) * rowb;
                    if (sliding) {
                        const uint4* k4 = (const uint4*)(kr + 2 * (kv * HD + d0));
                        const uint4* v4 = (const uint4*)(vr + 2 * (kv * HD + d0));
                        *(uint4*)kx = k4[0], *(uint4*)(kx + 8) = k4[1];
                        *(uint4*)vx = v4[0], *(uint4*)(vx + 8) = v4[1];
                    } else {
                        float ksc = kv_scale(kr, kv, 0), vsc = kv_scale(vr, kv, 0);
                        uint4 kq = *(const uint4*)(kr + kv * HD + d0), vq = *(const uint4*)(vr + kv * HD + d0);
                        const int8_t* kb8 = (const int8_t*)&kq;
                        const int8_t* vb8 = (const int8_t*)&vq;
#pragma unroll
                        for (int i = 0; i < 16; i++)
                            kx[i] = __float2half_rn((float)kb8[i] * ksc), vx[i] = __float2half_rn((float)vb8[i] * vsc);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; i++) kx[i] = vx[i] = __float2half_rn(0.f);
                }
                *(uint4*)&Ks[key][d0] = *(uint4*)kx, *(uint4*)&Ks[key][d0 + 8] = *(uint4*)(kx + 8);
#pragma unroll
                for (int i = 0; i < 16; i++) Vt[d0 + i][key] = vx[i];
            }
            __syncthreads();
            if (__all_sync(0xffffffff, !mine[0] && !mine[1])) continue;  // (no row of the warp in this slot)
            // S: 16 rows x 64 keys (8 n-tiles of 8 keys)
            float S[FA_KT / 8][4];
#pragma unroll
            for (int j = 0; j < FA_KT / 8; j++) {
                S[j][0] = S[j][1] = S[j][2] = S[j][3] = 0.f;
#pragma unroll
                for (int d = 0; d < HD / 16; d++) {
                    uint32_t b0 = *(const uint32_t*)&Ks[8 * j + g][16 * d + 2 * qq];
                    uint32_t b1 = *(const uint32_t*)&Ks[8 * j + g][16 * d + 2 * qq + 8];
                    mma_f16(S[j], qf[d], b0, b1);
                }
            }
            // scores, masks, the rows' maxima
            float tm[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int j = 0; j < FA_KT / 8; j++)
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    int r = c >> 1, key = k0 + 8 * j + 2 * qq + (c & 1), dist = p[r] - key;
                    float sc = -INFINITY;
                    if (mine[r] && key >= ka && key < kb && key <= p[r] && key >= lo[r]) {
                        sc = S[j][c] * scale;
                        if (dist < REL) sc += relb[((size_t)row[r] * NH + h) * REL + dist];
                    }
                    S[j][c] = sc;
                    tm[r] = fmaxf(tm[r], sc);
                }
            float f[2];
#pragma unroll
            for (int r = 0; r < 2; r++) {
                tm[r] = fmaxf(tm[r], __shfl_xor_sync(0xffffffff, tm[r], 1));
                tm[r] = fmaxf(tm[r], __shfl_xor_sync(0xffffffff, tm[r], 2));
                float mn = fmaxf(m[r], tm[r]);
                f[r] = mn == -INFINITY ? 1.f : expf(m[r] - mn);
                m[r] = mn;
            }
            float ps2[2] = {0.f, 0.f};
#pragma unroll
            for (int j = 0; j < FA_KT / 8; j++)
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    int r = c >> 1;
                    float e = S[j][c] == -INFINITY ? 0.f : expf(S[j][c] - m[r]);
                    S[j][c] = e;
                    ps2[r] += e;
                }
#pragma unroll
            for (int r = 0; r < 2; r++) {
                ps2[r] += __shfl_xor_sync(0xffffffff, ps2[r], 1);
                ps2[r] += __shfl_xor_sync(0xffffffff, ps2[r], 2);
                l[r] = l[r] * f[r] + ps2[r];
            }
#pragma unroll
            for (int d = 0; d < HD / 8; d++) O[d][0] *= f[0], O[d][1] *= f[0], O[d][2] *= f[1], O[d][3] *= f[1];
            // O += P V, 16 keys a step
#pragma unroll
            for (int s2 = 0; s2 < FA_KT / 16; s2++) {
                uint4 pa = make_uint4(pack_h2(S[2 * s2][0], S[2 * s2][1]), pack_h2(S[2 * s2][2], S[2 * s2][3]),
                                      pack_h2(S[2 * s2 + 1][0], S[2 * s2 + 1][1]),
                                      pack_h2(S[2 * s2 + 1][2], S[2 * s2 + 1][3]));
#pragma unroll
                for (int d = 0; d < HD / 8; d++) {
                    uint32_t b0 = *(const uint32_t*)&Vt[8 * d + g][16 * s2 + 2 * qq];
                    uint32_t b1 = *(const uint32_t*)&Vt[8 * d + g][16 * s2 + 2 * qq + 8];
                    mma_f16(O[d], pa, b0, b1);
                }
            }
        }
        // this pass's rows out: whole (one split, the sink folded in) or as a partial
#pragma unroll
        for (int r = 0; r < 2; r++) {
            if (!mine[r]) continue;
            size_t rh = (size_t)row[r] * NH + h;
            if (Z == 1) {
                float tot = l[r] + expf(sink[rh] - m[r]);
                float* o = out + rh * HD + 2 * qq;
#pragma unroll
                for (int d = 0; d < HD / 8; d++) o[8 * d] = O[d][2 * r] / tot, o[8 * d + 1] = O[d][2 * r + 1] / tot;
            } else {
                float* pp = part + (rh * Z + z) * (HD + 2);
                if (qq == 0) pp[0] = m[r], pp[1] = l[r];
#pragma unroll
                for (int d = 0; d < HD / 8; d++) pp[2 + 8 * d + 2 * qq] = O[d][2 * r], pp[2 + 8 * d + 2 * qq + 1] = O[d][2 * r + 1];
            }
        }
    }
}
// fa for the full layers' int8 cache: the 64-key stages come in raw with cp.async, two in flight, and the products
// read them as they are (int8 is exact in f16): a key's scale goes into its score, a value's into its weight in P.
// The same rows, masks and outputs as fa's (sliding 0).
#define FA8_P 144  // a staged row's bytes (128 and a pad: rows 4 banks apart)
__device__ __forceinline__ void cp_async4(void* dst, const void* src, bool ok) {
    uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(d), "l"(src), "r"(ok ? 4 : 0));
}
// bytes (selector: byte_perm's of a, b) of int8 as an f16 pair: 0x64 above the sign-flipped byte is 1024 + 128 + x
__device__ __forceinline__ uint32_t i8_h2(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r = __byte_perm(a ^ 0x80808080u, b ^ 0x80808080u, sel);
    r = __byte_perm(r, 0x64646464u, 0x5140);
    __half2 h = __hsub2(*(__half2*)&r, __floats2half2_rn(1152.f, 1152.f));
    return *(uint32_t*)&h;
}
extern "C" __global__ void __launch_bounds__(32 * GROUP) fa8(const float* q, const int8_t* ck, const int8_t* cv, int len,
                                                             int sliding, const float* relb, const float* sink,
                                                             float* out, float* part, const int* tok_slot,
                                                             const int* tok_pos, int n) {
    __shared__ __align__(16) int8_t Kr[2][FA_KT][FA8_P];
    __shared__ __align__(16) int8_t Vr[2][FA_KT][FA8_P];
    __shared__ float ksc[2][FA_KT], vsc[2][FA_KT];
    __shared__ int pass_slot[16], pass_any;
    int t0 = blockIdx.x * 16, kv = blockIdx.y, z = blockIdx.z, Z = gridDim.z;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, qq = lane & 3, h = kv * GROUP + warp;
    int row[2] = {t0 + g, t0 + g + 8}, p[2], sl[2], lo[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        bool ok = row[j] < n;
        p[j] = ok ? tok_pos[row[j]] : -1;
        sl[j] = ok ? tok_slot[row[j]] : -1;
        lo[j] = sliding ? max(0, p[j] - WIN + 1) : 0;
    }
    if (threadIdx.x == 0) {
        int k = 0, last = -2;
        for (int i = 0; i < 16; i++) {
            int s_ = t0 + i < n ? tok_slot[t0 + i] : -1;
            if (s_ >= 0 && s_ != last) pass_slot[k++] = s_, last = s_;
        }
        for (; k < 16; k++) pass_slot[k] = -1;
        // whether split z has keys in any pass (else its partial rows say so, and the block is done)
        int any = 0;
        for (int ps = 0; ps < 16 && pass_slot[ps] >= 0; ps++) {
            int kmin = 0x7fffffff, kmax = -1;
            for (int i = 0; i < 16; i++) {
                int t = t0 + i;
                if (t < n && tok_slot[t] == pass_slot[ps]) {
                    int pp = tok_pos[t];
                    kmin = min(kmin, sliding ? max(0, pp - WIN + 1) : 0), kmax = max(kmax, pp);
                }
            }
            kmin &= ~(FA_KT - 1);
            int ntile = (kmax - kmin) / FA_KT + 1, per = (ntile + Z - 1) / Z;
            any |= z * per < ntile;
        }
        pass_any = any;
    }
    __syncthreads();
    if (!pass_any) {
#pragma unroll
        for (int r = 0; r < 2; r++)
            if (p[r] >= 0 && qq == 0) {
                float* pp = part + (((size_t)row[r] * NH + h) * Z + z) * (HD + 2);
                pp[0] = -INFINITY, pp[1] = 0.f;
            }
        return;
    }
    // Q as A fragments, the head's dims permuted alike in Q and K (a dot sums them in any order): k index kk of
    // product d is dim 32 (kk % 8 / 2) + 4 d + 2 (kk / 8) + kk % 2, so that a lane's dims over all d are 32 bytes of
    // a key's row
    uint4 qf[HD / 16];
#pragma unroll
    for (int d = 0; d < HD / 16; d++) {
        uint32_t a[2][2];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float2 x = make_float2(0.f, 0.f), y = x;
            if (p[j] >= 0) {
                const float* qr = q + ((size_t)row[j] * NH + h) * HD + 32 * qq + 4 * d;
                x = *(const float2*)qr, y = *(const float2*)(qr + 2);
            }
            a[j][0] = pack_h2(x.x, x.y), a[j][1] = pack_h2(y.x, y.y);
        }
        qf[d] = make_uint4(a[0][0], a[1][0], a[0][1], a[1][1]);
    }
    const float scale = rsqrtf((float)HD);
    for (int ps = 0; ps < 16; ps++) {
        int slot = pass_slot[ps];
        if (slot < 0) break;
        int kmin = 0x7fffffff, kmax = -1;
        for (int i = 0; i < 16; i++) {
            int t = t0 + i;
            if (t < n && tok_slot[t] == slot) {
                int pp = tok_pos[t];
                kmin = min(kmin, sliding ? max(0, pp - WIN + 1) : 0), kmax = max(kmax, pp);
            }
        }
        kmin &= ~(FA_KT - 1);
        int ntile = (kmax - kmin) / FA_KT + 1, per = (ntile + Z - 1) / Z;
        int ka = kmin + z * per * FA_KT, kb = min(kmax + 1, ka + per * FA_KT);
        bool mine[2] = {sl[0] == slot, sl[1] == slot};
        float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
        float O[HD / 8][4];
#pragma unroll
        for (int d = 0; d < HD / 8; d++) O[d][0] = O[d][1] = O[d][2] = O[d][3] = 0.f;
        const int8_t* kh = ck + (size_t)slot * len * KROW;
        const int8_t* vh = cv + (size_t)slot * len * KROW;
        // stage keys k0 .. k0 + 63 into buffer b (keys outside [ka, kb) zero)
        auto fetch = [&](int b, int k0) {
            for (int c = threadIdx.x; c < FA_KT * 8; c += 32 * GROUP) {
                int key = c / 8, ch = c % 8, kp = k0 + key;
                bool ok = kp >= ka && kp < kb;
                size_t r = (size_t)((ok ? kp : ka) % len) * KROW;
                cp_async16(&Kr[b][key][16 * ch], kh + r + kv * HD + 16 * ch, ok);
                cp_async16(&Vr[b][key][16 * ch], vh + r + kv * HD + 16 * ch, ok);
            }
            for (int key = threadIdx.x; key < FA_KT; key += 32 * GROUP) {
                int kp = k0 + key;
                bool ok = kp >= ka && kp < kb;
                size_t r = (size_t)((ok ? kp : ka) % len) * KROW;
                cp_async4(&ksc[b][key], kh + r + KVD + 4 * kv, ok);
                cp_async4(&vsc[b][key], vh + r + KVD + 4 * kv, ok);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };
        __syncthreads();  // (the previous pass's stages read)
        if (ka < kb) fetch(0, ka);
        int b = 0;
        for (int k0 = ka; k0 < kb; k0 += FA_KT, b ^= 1) {
            if (k0 + FA_KT < kb) {
                fetch(b ^ 1, k0 + FA_KT);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();
            if (!__all_sync(0xffffffff, !mine[0] && !mine[1])) {
                float S[FA_KT / 8][4];
#pragma unroll
                for (int j = 0; j < FA_KT / 8; j++) {
                    S[j][0] = S[j][1] = S[j][2] = S[j][3] = 0.f;
                    // key 8 j + g, dims 32 qq .. 32 qq + 31: product d's 4 of them
                    const uint4* kr = (const uint4*)&Kr[b][8 * j + g][32 * qq];
                    uint4 k0v = kr[0], k1v = kr[1];
                    uint32_t kw[8] = {k0v.x, k0v.y, k0v.z, k0v.w, k1v.x, k1v.y, k1v.z, k1v.w};
#pragma unroll
                    for (int d = 0; d < HD / 16; d++) mma_f16(S[j], qf[d], i8_h2(kw[d], 0, 0x5410), i8_h2(kw[d], 0, 0x5432));
                }
                float tm[2] = {-INFINITY, -INFINITY};
                // a tile inside every row's range (all its keys visible, none in the relative bias's reach): no masks
                // (rows of other slots get scores too: never written)
                bool inner = k0 >= ka && k0 + FA_KT <= kb;
#pragma unroll
                for (int r = 0; r < 2; r++)
                    inner = inner && (!mine[r] || (k0 >= lo[r] && k0 + FA_KT - 1 <= p[r] - (relb ? REL : 0)));
                if (__all_sync(0xffffffff, inner)) {
#pragma unroll
                    for (int j = 0; j < FA_KT / 8; j++)
#pragma unroll
                        for (int c = 0; c < 4; c++) {
                            float sc = S[j][c] * ksc[b][8 * j + 2 * qq + (c & 1)] * scale;
                            S[j][c] = sc;
                            tm[c >> 1] = fmaxf(tm[c >> 1], sc);
                        }
                } else {
#pragma unroll
                for (int j = 0; j < FA_KT / 8; j++)
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        int r = c >> 1, kk = 8 * j + 2 * qq + (c & 1), key = k0 + kk, dist = p[r] - key;
                        float sc = -INFINITY;
                        if (mine[r] && key >= ka && key < kb && key <= p[r] && key >= lo[r]) {
                            sc = S[j][c] * ksc[b][kk] * scale;
                            if (relb && dist < REL) sc += relb[((size_t)row[r] * NH + h) * REL + dist];
                        }
                        S[j][c] = sc;
                        tm[r] = fmaxf(tm[r], sc);
                    }
                }
                float f[2];
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    tm[r] = fmaxf(tm[r], __shfl_xor_sync(0xffffffff, tm[r], 1));
                    tm[r] = fmaxf(tm[r], __shfl_xor_sync(0xffffffff, tm[r], 2));
                    float mn = fmaxf(m[r], tm[r]);
                    f[r] = mn == -INFINITY ? 1.f : expf(m[r] - mn);
                    m[r] = mn;
                }
                float ps2[2] = {0.f, 0.f};
#pragma unroll
                for (int j = 0; j < FA_KT / 8; j++)
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        int r = c >> 1, kk = 8 * j + 2 * qq + (c & 1);
                        float e = S[j][c] == -INFINITY ? 0.f : expf(S[j][c] - m[r]);
                        ps2[r] += e;
                        S[j][c] = e * vsc[b][kk];  // the value's scale into its weight
                    }
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    ps2[r] += __shfl_xor_sync(0xffffffff, ps2[r], 1);
                    ps2[r] += __shfl_xor_sync(0xffffffff, ps2[r], 2);
                    l[r] = l[r] * f[r] + ps2[r];
                }
#pragma unroll
                for (int d = 0; d < HD / 8; d++) O[d][0] *= f[0], O[d][1] *= f[0], O[d][2] *= f[1], O[d][3] *= f[1];
#pragma unroll
                for (int s2 = 0; s2 < FA_KT / 16; s2++) {
                    uint4 pa = make_uint4(pack_h2(S[2 * s2][0], S[2 * s2][1]), pack_h2(S[2 * s2][2], S[2 * s2][3]),
                                          pack_h2(S[2 * s2 + 1][0], S[2 * s2 + 1][1]),
                                          pack_h2(S[2 * s2 + 1][2], S[2 * s2 + 1][3]));
                    // the values' dims permuted: product d's column n is dim 16 n + d, so that a lane's (n = g) dims
                    // over all d are 16 bytes of a key's row; its outputs (n = 2 qq, 2 qq + 1) dims 32 qq + d, + 16
                    int k1 = 16 * s2 + 2 * qq;
                    uint4 v0 = *(const uint4*)&Vr[b][k1][16 * g], v1 = *(const uint4*)&Vr[b][k1 + 1][16 * g];
                    uint4 v8 = *(const uint4*)&Vr[b][k1 + 8][16 * g], v9 = *(const uint4*)&Vr[b][k1 + 9][16 * g];
                    uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w}, w1[4] = {v1.x, v1.y, v1.z, v1.w};
                    uint32_t w8[4] = {v8.x, v8.y, v8.z, v8.w}, w9[4] = {v9.x, v9.y, v9.z, v9.w};
#pragma unroll
                    for (int d = 0; d < HD / 8; d++) {
                        // byte d % 4 of word d / 4 of each row: (row k1, row k1 + 1) as a pair
                        const uint32_t sel = (d % 4) | ((d % 4 + 4) << 4);
                        uint32_t b0 = i8_h2(w0[d / 4], w1[d / 4], sel), b1 = i8_h2(w8[d / 4], w9[d / 4], sel);
                        mma_f16(O[d], pa, b0, b1);
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            if (!mine[r]) continue;
            size_t rh = (size_t)row[r] * NH + h;
            if (Z == 1) {
                float tot = l[r] + expf(sink[rh] - m[r]);
                float* o = out + rh * HD + 32 * qq;
#pragma unroll
                for (int d = 0; d < HD / 8; d++) o[d] = O[d][2 * r] / tot, o[16 + d] = O[d][2 * r + 1] / tot;
            } else {
                float* pp = part + (rh * Z + z) * (HD + 2);
                if (qq == 0) pp[0] = m[r], pp[1] = l[r];
#pragma unroll
                for (int d = 0; d < HD / 8; d++) pp[2 + 32 * qq + d] = O[d][2 * r], pp[2 + 32 * qq + 16 + d] = O[d][2 * r + 1];
            }
        }
    }
}
// fa16: fa8's design for the sliding layers' f16 rings: 32-key stages of raw halves (cp.async, two in flight), the
// head's dims permuted alike in Q and K and for V's columns, the window's masks
#define FA16_KT 32
#define FA16_P (HD + 8)
extern "C" __global__ void __launch_bounds__(32 * GROUP) fa16(const float* q, const int8_t* ck, const int8_t* cv, int len,
                                                             int sliding, const float* relb, const float* sink,
                                                             float* out, float* part, const int* tok_slot,
                                                             const int* tok_pos, int n) {
    __shared__ __align__(16) __half Kr[2][FA16_KT][FA16_P];
    __shared__ __align__(16) __half Vr[2][FA16_KT][FA16_P];
    __shared__ int pass_slot[16], pass_any;
    int t0 = blockIdx.x * 16, kv = blockIdx.y, z = blockIdx.z, Z = gridDim.z;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, qq = lane & 3, h = kv * GROUP + warp;
    int row[2] = {t0 + g, t0 + g + 8}, p[2], sl[2], lo[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        bool ok = row[j] < n;
        p[j] = ok ? tok_pos[row[j]] : -1;
        sl[j] = ok ? tok_slot[row[j]] : -1;
        lo[j] = max(0, p[j] - WIN + 1);
    }
    if (threadIdx.x == 0) {
        int k = 0, last = -2;
        for (int i = 0; i < 16; i++) {
            int s_ = t0 + i < n ? tok_slot[t0 + i] : -1;
            if (s_ >= 0 && s_ != last) pass_slot[k++] = s_, last = s_;
        }
        for (; k < 16; k++) pass_slot[k] = -1;
        // whether split z has keys in any pass (else its partial rows say so, and the block is done)
        int any = 0;
        for (int ps = 0; ps < 16 && pass_slot[ps] >= 0; ps++) {
            int kmin = 0x7fffffff, kmax = -1;
            for (int i = 0; i < 16; i++) {
                int t = t0 + i;
                if (t < n && tok_slot[t] == pass_slot[ps]) {
                    int pp = tok_pos[t];
                    kmin = min(kmin, max(0, pp - WIN + 1)), kmax = max(kmax, pp);
                }
            }
            kmin &= ~(FA16_KT - 1);
            int ntile = (kmax - kmin) / FA16_KT + 1, per = (ntile + Z - 1) / Z;
            any |= z * per < ntile;
        }
        pass_any = any;
    }
    __syncthreads();
    if (!pass_any) {
#pragma unroll
        for (int r = 0; r < 2; r++)
            if (p[r] >= 0 && qq == 0) {
                float* pp = part + (((size_t)row[r] * NH + h) * Z + z) * (HD + 2);
                pp[0] = -INFINITY, pp[1] = 0.f;
            }
        return;
    }
    // Q as A fragments, the head's dims permuted alike in Q and K (a dot sums them in any order): k index kk of
    // product d is dim 32 (kk % 8 / 2) + 4 d + 2 (kk / 8) + kk % 2, so that a lane's dims over all d are 32 bytes of
    // a key's row
    uint4 qf[HD / 16];
#pragma unroll
    for (int d = 0; d < HD / 16; d++) {
        uint32_t a[2][2];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float2 x = make_float2(0.f, 0.f), y = x;
            if (p[j] >= 0) {
                const float* qr = q + ((size_t)row[j] * NH + h) * HD + 32 * qq + 4 * d;
                x = *(const float2*)qr, y = *(const float2*)(qr + 2);
            }
            a[j][0] = pack_h2(x.x, x.y), a[j][1] = pack_h2(y.x, y.y);
        }
        qf[d] = make_uint4(a[0][0], a[1][0], a[0][1], a[1][1]);
    }
    const float scale = rsqrtf((float)HD);
    for (int ps = 0; ps < 16; ps++) {
        int slot = pass_slot[ps];
        if (slot < 0) break;
        int kmin = 0x7fffffff, kmax = -1;
        for (int i = 0; i < 16; i++) {
            int t = t0 + i;
            if (t < n && tok_slot[t] == slot) {
                int pp = tok_pos[t];
                kmin = min(kmin, max(0, pp - WIN + 1)), kmax = max(kmax, pp);
            }
        }
        kmin &= ~(FA16_KT - 1);
        int ntile = (kmax - kmin) / FA16_KT + 1, per = (ntile + Z - 1) / Z;
        int ka = kmin + z * per * FA16_KT, kb = min(kmax + 1, ka + per * FA16_KT);
        bool mine[2] = {sl[0] == slot, sl[1] == slot};
        float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
        float O[HD / 8][4];
#pragma unroll
        for (int d = 0; d < HD / 8; d++) O[d][0] = O[d][1] = O[d][2] = O[d][3] = 0.f;
        const int8_t* kh = ck + (size_t)slot * len * KROW16;
        const int8_t* vh = cv + (size_t)slot * len * KROW16;
        // stage keys k0 .. k0 + 63 into buffer b (keys outside [ka, kb) zero)
        auto fetch = [&](int b, int k0) {
            // a key's head: 256 bytes of K and of V, 16 copies each
            for (int c = threadIdx.x; c < FA16_KT * 16; c += 32 * GROUP) {
                int key = c / 16, ch = c % 16, kp = k0 + key;
                bool ok = kp >= ka && kp < kb;
                size_t r = (size_t)((ok ? kp : ka) % len) * KROW16 + 2 * kv * HD + 16 * ch;
                cp_async16((int8_t*)&Kr[b][key][0] + 16 * ch, kh + r, ok);
                cp_async16((int8_t*)&Vr[b][key][0] + 16 * ch, vh + r, ok);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };
        __syncthreads();  // (the previous pass's stages read)
        if (ka < kb) fetch(0, ka);
        int b = 0;
        for (int k0 = ka; k0 < kb; k0 += FA16_KT, b ^= 1) {
            if (k0 + FA16_KT < kb) {
                fetch(b ^ 1, k0 + FA16_KT);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();
            if (!__all_sync(0xffffffff, !mine[0] && !mine[1])) {
                float S[FA16_KT / 8][4];
#pragma unroll
                for (int j = 0; j < FA16_KT / 8; j++) {
                    S[j][0] = S[j][1] = S[j][2] = S[j][3] = 0.f;
                    // key 8 j + g, dims 32 qq .. 32 qq + 31 (64 bytes): product d's 4 of them as 2 words
                    const uint4* kr = (const uint4*)&Kr[b][8 * j + g][32 * qq];
                    uint4 kv0 = kr[0], kv1 = kr[1], kv2 = kr[2], kv3 = kr[3];
                    uint32_t kw[16] = {kv0.x, kv0.y, kv0.z, kv0.w, kv1.x, kv1.y, kv1.z, kv1.w,
                                       kv2.x, kv2.y, kv2.z, kv2.w, kv3.x, kv3.y, kv3.z, kv3.w};
#pragma unroll
                    for (int d = 0; d < HD / 16; d++) mma_f16(S[j], qf[d], kw[2 * d], kw[2 * d + 1]);
                }
                float tm[2] = {-INFINITY, -INFINITY};
#pragma unroll
                for (int j = 0; j < FA16_KT / 8; j++)
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        int r = c >> 1, kk = 8 * j + 2 * qq + (c & 1), key = k0 + kk, dist = p[r] - key;
                        float sc = -INFINITY;
                        if (mine[r] && key >= ka && key < kb && key <= p[r] && key >= lo[r]) {
                            sc = S[j][c] * scale;
                            if (relb && dist < REL) sc += relb[((size_t)row[r] * NH + h) * REL + dist];
                        }
                        S[j][c] = sc;
                        tm[r] = fmaxf(tm[r], sc);
                    }
                float f[2];
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    tm[r] = fmaxf(tm[r], __shfl_xor_sync(0xffffffff, tm[r], 1));
                    tm[r] = fmaxf(tm[r], __shfl_xor_sync(0xffffffff, tm[r], 2));
                    float mn = fmaxf(m[r], tm[r]);
                    f[r] = mn == -INFINITY ? 1.f : expf(m[r] - mn);
                    m[r] = mn;
                }
                float ps2[2] = {0.f, 0.f};
#pragma unroll
                for (int j = 0; j < FA16_KT / 8; j++)
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        int r = c >> 1;
                        float e = S[j][c] == -INFINITY ? 0.f : expf(S[j][c] - m[r]);
                        ps2[r] += e;
                        S[j][c] = e;
                    }
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    ps2[r] += __shfl_xor_sync(0xffffffff, ps2[r], 1);
                    ps2[r] += __shfl_xor_sync(0xffffffff, ps2[r], 2);
                    l[r] = l[r] * f[r] + ps2[r];
                }
#pragma unroll
                for (int d = 0; d < HD / 8; d++) O[d][0] *= f[0], O[d][1] *= f[0], O[d][2] *= f[1], O[d][3] *= f[1];
#pragma unroll
                for (int s2 = 0; s2 < FA16_KT / 16; s2++) {
                    uint4 pa = make_uint4(pack_h2(S[2 * s2][0], S[2 * s2][1]), pack_h2(S[2 * s2][2], S[2 * s2][3]),
                                          pack_h2(S[2 * s2 + 1][0], S[2 * s2 + 1][1]),
                                          pack_h2(S[2 * s2 + 1][2], S[2 * s2 + 1][3]));
                    // the values' dims permuted as fa8's: lane g's dims 16 g .. 16 g + 15 (32 bytes) of each key
                    int k1 = 16 * s2 + 2 * qq;
                    const uint4* r0 = (const uint4*)&Vr[b][k1][16 * g];
                    const uint4* r1 = (const uint4*)&Vr[b][k1 + 1][16 * g];
                    const uint4* r8 = (const uint4*)&Vr[b][k1 + 8][16 * g];
                    const uint4* r9 = (const uint4*)&Vr[b][k1 + 9][16 * g];
                    uint4 a0 = r0[0], a1 = r0[1], c0 = r1[0], c1 = r1[1], e0 = r8[0], e1 = r8[1], f0 = r9[0], f1 = r9[1];
                    uint32_t w0[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    uint32_t w1[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
                    uint32_t w8[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
                    uint32_t w9[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
#pragma unroll
                    for (int d = 0; d < HD / 8; d++) {
                        const uint32_t sel = d % 2 ? 0x7632 : 0x5410;
                        uint32_t b0 = __byte_perm(w0[d / 2], w1[d / 2], sel), b1 = __byte_perm(w8[d / 2], w9[d / 2], sel);
                        mma_f16(O[d], pa, b0, b1);
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            if (!mine[r]) continue;
            size_t rh = (size_t)row[r] * NH + h;
            if (Z == 1) {
                float tot = l[r] + expf(sink[rh] - m[r]);
                float* o = out + rh * HD + 32 * qq;
#pragma unroll
                for (int d = 0; d < HD / 8; d++) o[d] = O[d][2 * r] / tot, o[16 + d] = O[d][2 * r + 1] / tot;
            } else {
                float* pp = part + (rh * Z + z) * (HD + 2);
                if (qq == 0) pp[0] = m[r], pp[1] = l[r];
#pragma unroll
                for (int d = 0; d < HD / 8; d++) pp[2 + 32 * qq + d] = O[d][2 * r], pp[2 + 32 * qq + 16 + d] = O[d][2 * r + 1];
            }
        }
    }
}
// The drafter's full layer: fa8's splits over its context cache (rows at position P - 1: the context before the
// block, no relative bias) merged with the block's own 8 keys (k, v [B*8][NKV][HD], all 8 visible, no sink), as
// ds_attn. grid (rows, NH), HD threads
extern "C" __global__ void __launch_bounds__(HD) ds_fa_combine(const float* part, int Z, const float* q, const float* k,
                                                               const float* v, float* out) {
    __shared__ float sc[DS_BLOCK], red[HD / 32][DS_BLOCK];
    int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x, b = r / DS_BLOCK, kv = h / GROUP, warp = d / 32, lane = d % 32;
    size_t rh = (size_t)r * NH + h;
    float qd = q[rh * HD + d];
#pragma unroll
    for (int j = 0; j < DS_BLOCK; j++) {
        float x = warp_sum(qd * k[((size_t)(b * DS_BLOCK + j) * NKV + kv) * HD + d]);
        if (lane == 0) red[warp][j] = x;
    }
    __syncthreads();
    if (d < DS_BLOCK) {
        float x = 0.f;
        for (int w = 0; w < HD / 32; w++) x += red[w][d];
        sc[d] = x * rsqrtf((float)HD);
    }
    __syncthreads();
    // fa8's dims of its partials are permuted: dim 32 qq + d' (+ 16) at 2 + 32 qq + d' (+ 16): the same places
    const float* pp = part + rh * Z * (HD + 2);
    float M = -INFINITY;
    for (int z = 0; z < Z; z++) M = fmaxf(M, pp[z * (HD + 2)]);
    for (int j = 0; j < DS_BLOCK; j++) M = fmaxf(M, sc[j]);
    float tot = 0.f, a = 0.f;
    for (int z = 0; z < Z; z++) {
        float mz = pp[z * (HD + 2)];
        if (mz == -INFINITY) continue;
        float c = expf(mz - M);
        tot += pp[z * (HD + 2) + 1] * c, a += pp[z * (HD + 2) + 2 + d] * c;
    }
    for (int j = 0; j < DS_BLOCK; j++) {
        float e = expf(sc[j] - M);
        tot += e, a += e * v[((size_t)(b * DS_BLOCK + j) * NKV + kv) * HD + d];
    }
    out[rh * HD + d] = a / tot;
}

// fa's splits merged: out[i][h] = sum_z e^(m_z - M) O_z / (sum_z e^(m_z - M) l_z + e^(sink - M)), times sigmoid(g)
// when g (the gated output projection's input). grid (n, NH), HD threads
extern "C" __global__ void __launch_bounds__(HD) fa_combine(const float* part, int Z, const float* sink, const float* g,
                                                            float* out) {
    int i = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    size_t rh = (size_t)i * NH + h;
    const float* pp = part + rh * Z * (HD + 2);
    float M = sink[rh];
    for (int z = 0; z < Z; z++) M = fmaxf(M, pp[z * (HD + 2)]);
    float tot = expf(sink[rh] - M), a = 0.f;
    for (int z = 0; z < Z; z++) {
        float mz = pp[z * (HD + 2)];
        if (mz == -INFINITY) continue;
        float c = expf(mz - M);
        tot += pp[z * (HD + 2) + 1] * c, a += pp[z * (HD + 2) + 2 + d] * c;
    }
    float v = a / tot;
    if (g) v *= 1.f / (1.f + expf(-g[rh * HD + d]));
    out[rh * HD + d] = v;
}

// out[t] = sum over the token's 8 pairs of y[slot of the pair] times its routing weight (in expert order, as moe_sum),
// [N][H]. grid (n), 256 threads.
extern "C" __global__ void grp_sum(const float* y, const int* idx, const float* wt, const int* slot, float* out) {
    int t = blockIdx.x;
    int order[TOPK];
    for (int k = 0; k < TOPK; k++) order[k] = k;
    for (int a = 1; a < TOPK; a++)
        for (int b = a; b > 0 && idx[t * TOPK + order[b]] < idx[t * TOPK + order[b - 1]]; b--) {
            int tmp = order[b];
            order[b] = order[b - 1];
            order[b - 1] = tmp;
        }
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        float s = 0.f;
        for (int k = 0; k < TOPK; k++) {
            int p = t * TOPK + order[k];
            s += y[(size_t)slot[p] * H + c] * wt[p];
        }
        out[(size_t)t * H + c] = s;
    }
}

// =================================================================================================================
// Split per-token kernels: a token's row of H spread over NSB one-warp blocks of SB columns (a lane's 4), grid (NSB, n),
// instead of one block a token (latency-bound on n SMs). Reductions over the row go through per-block partials in
// global memory and a barrier among the token's NSB blocks (all of a grid's at most NSB x DEC_TOK warps are resident at
// once; the kernels of a stream run one after another). Each block then sums the partials in the same order.
#define SB 128
#define NSB (H / SB)
static_assert(H % SB == 0, "H in warps of 128 columns");

// a sense-reversing barrier of the token's NSB blocks: bar[0] the arrivals, bar[1] the sense (zeroed once)
__device__ __forceinline__ void tok_barrier(unsigned* bar) {
    __threadfence();
    __syncwarp();
    if (threadIdx.x == 0) {
        volatile unsigned* sense = bar + 1;
        unsigned s = *sense;
        __threadfence();
        if (atomicAdd(bar, 1u) == NSB - 1) {
            atomicExch(bar, 0u);
            __threadfence();
            atomicExch(bar + 1, s ^ 1u);
        } else {
            while (*sense == s) {
            }
        }
        __threadfence();
    }
    __syncwarp();
}

__device__ __forceinline__ float4 ld4(const float* p) { return *(const float4*)p; }
__device__ __forceinline__ void st4(float* p, float4 v) { *(float4*)p = v; }
__device__ __forceinline__ float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
__device__ __forceinline__ float4 bf4(const uint16_t* w) {
    uint2 u = *(const uint2*)w;
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16),
                       __uint_as_float(u.y & 0xffff0000u));
}

// the token's sums over its row of up to 32 per-lane values v (lane k < nv: the row's sum of value k). A kernel's
// reductions alternate between two regions of `part` (seq counts them): a block writes a region again only after the
// barrier of the reduction in between, which every block passes after reading it. part [2][3 DEC_TOK][NSB][32].
#define PART_REGION (3 * DEC_TOK * NSB * 32)
__device__ __forceinline__ float row_sums(float (&v)[32], int nv, float* part, unsigned* bar, int t, int& seq) {
    int lane = threadIdx.x % 32;
    float* p = part + (seq++ & 1) * PART_REGION;
    float mine = warp_sum32(v);
    if (lane < nv) p[((size_t)t * NSB + blockIdx.x) * 32 + lane] = mine;
    tok_barrier(bar + 2 * t);
    float s = 0.f;
    if (lane < nv)
        for (int j = 0; j < NSB; j++) s += __ldcg(p + ((size_t)t * NSB + j) * 32 + lane);
    return s;
}

// An edit of what a visit writes into the residual (an abliteration: `qwenny abliterate`), a LoRA on the write
// itself: v += scale B (A v), A [R][H], B [H][R] (f32), for the tokens whose slot has it on (on[slot] != 0). For a
// lane's 4 columns c of token t, the row's R dots through the token's barrier; the same for all of its NSB warps.
struct Edit {
    const float* a;
    const float* b;
    int r;
    float scale;
    const float* on;
};
__device__ __forceinline__ void edit_w(float4& v, int c, int t, int slot, const Edit& ed, float* part, unsigned* bar,
                                       int& seq) {
    if (!ed.a || ed.on[slot] == 0.f) return;
    float d[32];
#pragma unroll
    for (int k = 0; k < 32; k++) d[k] = k < ed.r ? dot4(ld4(ed.a + (size_t)k * H + c), v) : 0.f;
    float tot = row_sums(d, ed.r, part, bar, t, seq);
    float x[4] = {v.x, v.y, v.z, v.w};
    for (int k = 0; k < ed.r; k++) {
        float dk = __shfl_sync(0xffffffff, tot, k) * ed.scale;
#pragma unroll
        for (int e = 0; e < 4; e++) x[e] = fmaf(ed.b[(size_t)(c + e) * ed.r + k], dk, x[e]);
    }
    v = make_float4(x[0], x[1], x[2], x[3]);
}

// edit_w for a prompt step's rows v [n][H] in place: block (token), 256 threads
extern "C" __global__ void __launch_bounds__(256) edit_rows(float* v, Edit ed, const int* tok_slot) {
    __shared__ float red[8][32];
    __shared__ float dk[32];
    int t = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (ed.on[tok_slot[t]] == 0.f) return;
    float* row = v + (size_t)t * H;
    for (int k = 0; k < ed.r; k++) {
        float a = 0.f;
        for (int c = threadIdx.x; c < H; c += 256) a += ed.a[(size_t)k * H + c] * row[c];
        a = warp_sum(a);
        if (lane == 0) red[warp][k] = a;
    }
    __syncthreads();
    if (threadIdx.x < ed.r) {
        float a = 0.f;
        for (int w = 0; w < 8; w++) a += red[w][threadIdx.x];
        dk[threadIdx.x] = a * ed.scale;
    }
    __syncthreads();
    for (int c = threadIdx.x; c < H; c += 256) {
        float x = row[c];
        for (int k = 0; k < ed.r; k++) x = fmaf(ed.b[(size_t)c * ed.r + k], dk[k], x);
        row[c] = x;
    }
}

// The attention residual over [the nb finished blocks of src, cur] for nq queries (as attn_res: per query a softmax
// over the sources' RMS-normed dots), for a lane's 4 columns c of token t (cur: this lane's columns of the partial
// block); outs[q] + c, normed with nw[q] when nw; part [2][DEC_TOK][NSB][32] scratch. Returns the first output.
__device__ float4 res_mix_w(const float* src, int nb, size_t stride, float4 cur, const float* query, int nq,
                            float* const* outs, const uint16_t* const* nw, int t, int c, float* part, unsigned* bar,
                            int& seq, const Edit& rd, int slot) {
    int ns = nb + 1;
    float4 xs[MAXSRC];
#pragma unroll
    for (int b = 0; b < MAXSRC; b++)
        xs[b] = b < nb ? ld4(src + b * stride + (size_t)t * H + c) : b == nb ? cur : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 qv[4];
#pragma unroll
    for (int qi = 0; qi < 4; qi++) qv[qi] = qi < nq ? ld4(query + (size_t)qi * H + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    float v[32];
#pragma unroll
    for (int k = 0; k < 32; k++) v[k] = 0.f;
#pragma unroll
    for (int b = 0; b < MAXSRC; b++) {
        v[b * 5] = dot4(xs[b], xs[b]);
#pragma unroll
        for (int qi = 0; qi < 4; qi++) v[b * 5 + 1 + qi] = dot4(qv[qi], xs[b]);
    }
    float tot = row_sums(v, MAXSRC * 5, part, bar, t, seq);
    float inv[MAXSRC];
#pragma unroll
    for (int b = 0; b < MAXSRC; b++) inv[b] = rsqrtf(__shfl_sync(0xffffffff, tot, b * 5) / H + EPS);
    float4 a[4];
    float sq[32];
#pragma unroll
    for (int k = 0; k < 32; k++) sq[k] = 0.f;
#pragma unroll
    for (int qi = 0; qi < 4; qi++) {
        a[qi] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (qi >= nq) continue;
        float lg[MAXSRC], mx = -INFINITY;
#pragma unroll
        for (int b = 0; b < MAXSRC; b++) {
            float d = __shfl_sync(0xffffffff, tot, b * 5 + 1 + qi);
            lg[b] = b < ns ? d * inv[b] * rsqrtf((float)H) : -INFINITY;
            mx = fmaxf(mx, lg[b]);
        }
        float sum = 0.f;
#pragma unroll
        for (int b = 0; b < MAXSRC; b++) sum += lg[b] = b < ns ? expf(lg[b] - mx) : 0.f;
#pragma unroll
        for (int b = 0; b < MAXSRC; b++) {
            if (b < ns) {
                float pr = lg[b] / sum, w = pr * inv[b];
                a[qi].x += w * xs[b].x, a[qi].y += w * xs[b].y, a[qi].z += w * xs[b].z, a[qi].w += w * xs[b].w;
            }
        }
        sq[qi] = dot4(a[qi], a[qi]);
    }
    // an edit of what the layer reads (the mixes, before their norms)
    if (rd.a && rd.on[slot] != 0.f)
        for (int qi = 0; qi < nq; qi++) edit_w(a[qi], c, t, slot, rd, part, bar, seq), sq[qi] = dot4(a[qi], a[qi]);
    if (!nw) {
        for (int qi = 0; qi < nq; qi++) st4(outs[qi] + c, a[qi]);
        return a[0];
    }
    float tq = row_sums(sq, 4, part, bar, t, seq);
    float4 first = a[0];
#pragma unroll
    for (int qi = 0; qi < 4; qi++) {
        if (qi >= nq) continue;
        float r = rsqrtf(__shfl_sync(0xffffffff, tq, qi) / H + EPS);
        float* o = outs[qi] + c;
        float4 y = a[qi];
        if (nw[qi]) {
            float4 w = bf4(nw[qi] + c);
            y = make_float4(w.x * (a[qi].x * r), w.y * (a[qi].y * r), w.z * (a[qi].z * r), w.w * (a[qi].w * r));
        }
        st4(o, y);
        if (qi == 0) first = y;
    }
    return first;
}

// The router's logits of token t from its MLP input (this lane's columns x): each warp's 128 columns against the 128
// experts' rows (bf16 [NE][H]), the partials of the token's NSB warps summed in order; rl [t][NE]. rpart
// [DEC_TOK][NSB][NE] scratch.
// Called by all 4 warps of the block (blockDim 128) after warp 0 made x (xs: its lanes' x in shared memory); warp w
// takes experts 32 w .. 32 w + 31.
__device__ void router_w(const float4* xs, int t, const uint16_t* __restrict__ rw, float* rpart, float* rl,
                         unsigned* bar) {
    int lane = threadIdx.x % 32, w = threadIdx.x / 32, c = blockIdx.x * SB + lane * 4;
    float4 x = xs[lane];
    float v[32];
#pragma unroll
    for (int l = 0; l < 32; l++) v[l] = dot4(bf4(rw + (size_t)(w * 32 + l) * H + c), x);
    rpart[((size_t)t * NSB + blockIdx.x) * NE + w * 32 + lane] = warp_sum32(v);
    __syncthreads();
    if (w == 0) tok_barrier(bar + 2 * t);
    __syncthreads();
    constexpr int PER = (NE + NSB - 1) / NSB;
    int e = blockIdx.x * PER + threadIdx.x;
    if (threadIdx.x < PER && e < NE) {
        float s = 0.f;
        for (int j = 0; j < NSB; j++) s += __ldcg(rpart + ((size_t)t * NSB + j) * NE + e);
        rl[(size_t)t * NE + e] = s;
    }
}

// A decode visit's attention inputs per token: the attention residual of the finished blocks and h with the layer's
// nq queries (layer 0: h itself), each normed with n0..n2 (null: unnormed, for the message gates); outputs
// [3][DEC_TOK][H]. grid (NSB, n), 32 threads
extern "C" __global__ void __launch_bounds__(32) sp_pre(const float* src, int nb, size_t stride, const float* h,
                                                        const float* query, int nq, const uint16_t* n0,
                                                        const uint16_t* n1, const uint16_t* n2, float* xo, int n,
                                                        Edit rd, const int* tok_slot, float* part, unsigned* bar) {
    int t = blockIdx.y, c = blockIdx.x * SB + (threadIdx.x % 32) * 4, seq = 0;
    float* outs[3] = {xo + (size_t)t * H, xo + ((size_t)DEC_TOK + t) * H, xo + (2 * (size_t)DEC_TOK + t) * H};
    const uint16_t* nw[3] = {n0, n1, n2};
    float4 x = ld4(h + (size_t)t * H + c);
    if (!query) {
        float v[32];
#pragma unroll
        for (int k = 0; k < 32; k++) v[k] = 0.f;
        v[0] = dot4(x, x);
        float tot = row_sums(v, 1, part, bar, t, seq);
        float r = rsqrtf(__shfl_sync(0xffffffff, tot, 0) / H + EPS);
        float4 w = bf4(n0 + c);
        st4(outs[0] + c, make_float4(w.x * (x.x * r), w.y * (x.y * r), w.z * (x.z * r), w.w * (x.w * r)));
        return;
    }
    res_mix_w(src, nb, stride, x, query, nq, outs, n0 ? nw : nullptr, t, c, part, bar, seq, rd, tok_slot[t]);
}

// After the output projection, per token: the post-attention convolution (and its state), the partial block (at a
// block boundary h joins the finished blocks and the attention's output starts the new one; else h + it) into res, the
// MLP input's attention residual and its norm (post_norm; null: unnormed in m_in for the message gate), and with
// `router` the router's logits. grid (NSB, n), 128 threads (the router's 4 warps; warp 0 the rest)
extern "C" __global__ void __launch_bounds__(128) sp_post_attn(const float* o, const uint16_t* cw, float* state,
                                                              float* h, float* blocks, int nb, size_t stride,
                                                              int boundary, float* res, const float* mlp_q,
                                                              const uint16_t* post_norm, float* m_in,
                                                              const int* tok_slot, const int* tok_pos, int n,
                                                              const uint16_t* router, float* rpart, float* rl,
                                                              Edit ed, Edit rd, float* part, unsigned* bar) {
    int i = blockIdx.y, slot = tok_slot[i], p = tok_pos[i], lane = threadIdx.x % 32, c = blockIdx.x * SB + lane * 4;
    size_t row = (size_t)i * H;
    __shared__ float4 xs[32];
    // warp 0 the convolution, residual and mix; all warps the router
    if (threadIdx.x < 32) {
    int seq = 0;
    __shared__ const float* rows[CONVK];
    if (lane == 0) lag_rows(o, state, tok_slot, tok_pos, i, H, rows);
    __syncwarp();
    float av[4];
    float4 ov = ld4(o + row + c);
    float oo[4] = {ov.x, ov.y, ov.z, ov.w};
#pragma unroll
    for (int e = 0; e < 4; e++) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < CONVK; j++) {
            const float* r = rows[CONVK - 1 - j];
            s += bf(cw[(c + e) * CONVK + j]) * (r ? r[c + e] : 0.f);
        }
        av[e] = (s + oo[e]) / sqrtf((float)(CONVK + 1));
    }
    {
        float4 w = make_float4(av[0], av[1], av[2], av[3]);
        edit_w(w, c, i, slot, ed, part, bar, seq);
        av[0] = w.x, av[1] = w.y, av[2] = w.z, av[3] = w.w;
    }
    float4 hv = ld4(h + row + c), rv;
    if (boundary) {
        st4(blocks + nb * stride + row + c, hv);
        rv = make_float4(av[0], av[1], av[2], av[3]);
    } else {
        rv = make_float4(hv.x + av[0], hv.y + av[1], hv.z + av[2], hv.w + av[3]);
    }
    st4(res + row + c, rv);
    st4(state + ((size_t)slot * CONV_RING + p % CONV_RING) * H + c, ov);
    int nbs = nb + (boundary ? 1 : 0);
    float* outs[1] = {m_in + row};
    const uint16_t* nw[1] = {post_norm};
    xs[lane] = res_mix_w(blocks, nbs, stride, rv, mlp_q, 1, outs, post_norm ? nw : nullptr, i, c, part, bar, seq, rd,
                         slot);
    }
    __syncthreads();
    if (router) router_w(xs, i, router, rpart, rl, bar);
}

// After the experts, for a lane's 4 columns of a token (a block of one warp): the experts' sum (its pairs in expert
// order), the post-MLP convolution (and its state), the residual h = res + conv; h's new columns, also returned
__device__ float4 mlp_out_w(const float* y, const int* idx, const uint16_t* cw, float* state, float* mo,
                            const float* res, float* h, const int* tok_slot, const int* tok_pos, const Edit& ed,
                            float* part, unsigned* bar) {
    __shared__ int order[CONVK][TOPK], src[CONVK];
    __shared__ const float* srow[CONVK];
    int i = blockIdx.y, slot = tok_slot[i], p = tok_pos[i], lane = threadIdx.x % 32, c = blockIdx.x * SB + lane * 4;
    if (lane < CONVK) {
        int l = lane, q = p - l;
        src[l] = -1, srow[l] = nullptr;
        if (q >= 0) {
            if (i - l >= 0 && tok_slot[i - l] == slot && tok_pos[i - l] == q) src[l] = i - l;
            else srow[l] = state + ((size_t)slot * CONV_RING + q % CONV_RING) * H;
        }
        if (src[l] >= 0) {
            int t = src[l];
            for (int k = 0; k < TOPK; k++) order[l][k] = k;
            for (int a = 1; a < TOPK; a++)
                for (int b = a; b > 0 && idx[t * TOPK + order[l][b]] < idx[t * TOPK + order[l][b - 1]]; b--) {
                    int tmp = order[l][b];
                    order[l][b] = order[l][b - 1];
                    order[l][b - 1] = tmp;
                }
        }
    }
    __syncwarp();
    size_t row = (size_t)i * H;
    float4 v[CONVK];
#pragma unroll
    for (int l = 0; l < CONVK; l++) {
        if (src[l] >= 0) {
            float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = 0; k < TOPK; k++) {
                float4 u = ld4(y + ((size_t)src[l] * TOPK + order[l][k]) * H + c);
                s.x += u.x, s.y += u.y, s.z += u.z, s.w += u.w;
            }
            v[l] = s;
        } else {
            v[l] = srow[l] ? ld4(srow[l] + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    float4 rv = ld4(res + row + c);
    float out[4], rr[4] = {rv.x, rv.y, rv.z, rv.w};
#pragma unroll
    for (int e = 0; e < 4; e++) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < CONVK; j++) {
            float4 w = v[CONVK - 1 - j];
            float x = e == 0 ? w.x : e == 1 ? w.y : e == 2 ? w.z : w.w;
            s += bf(cw[(c + e) * CONVK + j]) * x;
        }
        float x0 = e == 0 ? v[0].x : e == 1 ? v[0].y : e == 2 ? v[0].z : v[0].w;
        out[e] = (s + x0) / sqrtf((float)(CONVK + 1));
    }
    float4 w = make_float4(out[0], out[1], out[2], out[3]);
    int seq = 0;
    edit_w(w, c, i, slot, ed, part, bar, seq);
    float4 hv = make_float4(rr[0] + w.x, rr[1] + w.y, rr[2] + w.z, rr[3] + w.w);
    st4(h + row + c, hv);
    st4(state + ((size_t)slot * CONV_RING + p % CONV_RING) * H + c, v[0]);
    st4(mo + row + c, v[0]);
    return hv;
}

// mlp_out_w for each token: grid (NSB, n), 32 threads
extern "C" __global__ void __launch_bounds__(32) sp_mlp_out(const float* y, const int* idx, const uint16_t* cw,
                                                            float* state, float* mo, const float* res, float* h,
                                                            const int* tok_slot, const int* tok_pos, Edit ed,
                                                            float* part, unsigned* bar) {
    mlp_out_w(y, idx, cw, state, mo, res, h, tok_slot, tok_pos, ed, part, bar);
}

// The four messages of a loop layer in the passes after the first, per token: the attention residual of the previous
// pass's last block and its output with the layer's 4 queries; msg [4][n][H]. grid (NSB, n), 32 threads
extern "C" __global__ void __launch_bounds__(32) sp_msgs(const float* src, const float* cur, const float* query,
                                                         float* msg, int n, float* part, unsigned* bar) {
    int t = blockIdx.y, c = blockIdx.x * SB + (threadIdx.x % 32) * 4;
    float* outs[4] = {msg + (size_t)t * H, msg + ((size_t)n + t) * H, msg + (2 * (size_t)n + t) * H,
                      msg + (3 * (size_t)n + t) * H};
    int seq = 0;
    const Edit none = {nullptr, nullptr, 0, 0.f, nullptr};
    res_mix_w(src, 1, 0, ld4(cur + (size_t)t * H + c), query, 4, outs, nullptr, t, c, part, bar, seq, none, 0);
}

// The message gates of a decode visit in one kernel (sp_gate_in, the down, forget and gain products and sp_gate_mix):
// per gate i and token t, gin = [hs[i] / rms; ms[i] / rms], d = down . gin ([64][2H] row-major bf16), f = forget . d,
// g = gain . d ([H][64]), x[i] = norm_i((1 - tanh f) hs[i] + tanh(g) ms[i]) (nw null: unnormed) into xo [g][DEC_TOK][H];
// with `router` (the MLP's gate, g = 1) the router's logits too. f32 products (the summation order differs from the
// tensor-core ones'). grid (NSB, n, g), 128 threads: warp 0 the gate, all four the router.
struct GateW {
    const uint16_t* down[3];
    const uint16_t* forget[3];
    const uint16_t* gain[3];
};
// gpart [3 DEC_TOK][NSB][GP]: each block's partial sums of the down products (h and m parts apart: the norms are
// scalars, d = down_h . h / rms(h) + down_m . m / rms(m)) and of |h|^2, |m|^2, reduced through one barrier
#define GP (2 * GATE_RANK + 2)
extern "C" __global__ void __launch_bounds__(128) sp_gates(const float* hs, size_t hstride, const float* ms,
                                                          size_t mstride, GateW gw, const uint16_t* n0,
                                                          const uint16_t* n1, const uint16_t* n2, float* xo, int n,
                                                          const uint16_t* router, float* rpart, float* rl,
                                                          float* gpart, float* part, unsigned* bar) {
    int t = blockIdx.y, g = blockIdx.z, warp = threadIdx.x / 32, lane = threadIdx.x % 32, c = blockIdx.x * SB + lane * 4;
    int seq = 0, grp = g * DEC_TOK + t;
    __shared__ float4 xs[32];
    __shared__ float tot[GP], sf[4][32], sg[4][32];
    float4 h = ld4(hs + g * hstride + (size_t)t * H + c), m = ld4(ms + g * mstride + (size_t)t * H + c);
    float* gp = gpart + ((size_t)grp * NSB + blockIdx.x) * GP;
    {
        // warp w: down rows 16 w .. 16 w + 15 over the block's columns, h's part and m's
        const uint16_t* dw = gw.down[g];
        float v[32];
#pragma unroll
        for (int k = 0; k < 16; k++) {
            const uint16_t* row = dw + (size_t)(16 * warp + k) * (2 * H);
            v[k] = dot4(bf4(row + c), h);
            v[16 + k] = dot4(bf4(row + H + c), m);
        }
        float mine = warp_sum32(v);
        gp[lane < 16 ? 16 * warp + lane : GATE_RANK + 16 * warp + lane - 16] = mine;
        if (warp == 0) {
            float a = warp_sum(dot4(h, h)), b = warp_sum(dot4(m, m));
            if (lane == 0) gp[2 * GATE_RANK] = a, gp[2 * GATE_RANK + 1] = b;
        }
    }
    __syncthreads();
    if (warp == 0) tok_barrier(bar + 2 * grp);
    __syncthreads();
    for (int k = threadIdx.x; k < GP; k += 128) {
        float a = 0.f;
        for (int j = 0; j < NSB; j++) a += __ldcg(gpart + ((size_t)grp * NSB + j) * GP + k);
        tot[k] = a;
    }
    __syncthreads();
    float ra = rsqrtf(tot[2 * GATE_RANK] / H + EPS), rb = rsqrtf(tot[2 * GATE_RANK + 1] / H + EPS);
    // f and g of column c + warp of each lane
    {
        const uint4* fr = (const uint4*)(gw.forget[g] + (size_t)(c + warp) * GATE_RANK);
        const uint4* gr = (const uint4*)(gw.gain[g] + (size_t)(c + warp) * GATE_RANK);
        float f = 0.f, gg = 0.f;
#pragma unroll
        for (int k8 = 0; k8 < GATE_RANK / 8; k8++) {
            uint4 wf = __ldg(fr + k8), wg = __ldg(gr + k8);
            uint32_t uf[4] = {wf.x, wf.y, wf.z, wf.w}, ug[4] = {wg.x, wg.y, wg.z, wg.w};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int k = 8 * k8 + 2 * j;
                float d0 = tot[k] * ra + tot[GATE_RANK + k] * rb, d1 = tot[k + 1] * ra + tot[GATE_RANK + k + 1] * rb;
                f = fmaf(__uint_as_float(uf[j] << 16), d0, f);
                f = fmaf(__uint_as_float(uf[j] & 0xffff0000u), d1, f);
                gg = fmaf(__uint_as_float(ug[j] << 16), d0, gg);
                gg = fmaf(__uint_as_float(ug[j] & 0xffff0000u), d1, gg);
            }
        }
        sf[warp][lane] = f, sg[warp][lane] = gg;
    }
    __syncthreads();
    if (warp == 0) {
        float hh[4] = {h.x, h.y, h.z, h.w}, mm[4] = {m.x, m.y, m.z, m.w}, yy[4];
#pragma unroll
        for (int e = 0; e < 4; e++) yy[e] = (1.f - tanhf(sf[e][lane])) * hh[e] + tanhf(sg[e][lane]) * mm[e];
        float4 y = make_float4(yy[0], yy[1], yy[2], yy[3]);
        float* o = xo + ((size_t)g * DEC_TOK + t) * H + c;
        const uint16_t* nw = g == 0 ? n0 : g == 1 ? n1 : n2;
        if (!nw) {
            st4(o, y);
        } else {
            float v[32];
#pragma unroll
            for (int k = 0; k < 32; k++) v[k] = 0.f;
            v[0] = dot4(y, y);
            float tt = row_sums(v, 1, part, bar, grp, seq);
            float r = rsqrtf(__shfl_sync(0xffffffff, tt, 0) / H + EPS);
            float4 w = bf4(nw + c);
            float4 x = make_float4(w.x * (y.x * r), w.y * (y.y * r), w.z * (y.z * r), w.w * (y.w * r));
            st4(o, x);
            xs[lane] = x;
        }
    }
    if (!router) return;
    __syncthreads();
    router_w(xs, t, router, rpart, rl, bar);
}

// After the q/k/v/r products of a decode visit, by key/value head: block (token i, head kv) of 128 threads does the
// query and relative-state norms (log scaling in full layers; the normed relative states back into rel) of the
// GROUP query heads of kv, and the key and value convolutions, norms and cache writes of kv's HD columns (all per
// head: no reduction across heads). grid (n, NKV).
extern "C" __global__ void __launch_bounds__(128) dec_qkv_h(float* q, const uint16_t* qscale, float* rel,
                                                            const uint16_t* relscale, const float* kraw,
                                                            const float* vraw, const float* dyn, const uint16_t* kw,
                                                            const uint16_t* vw, float* kstate, float* vstate, int8_t* ck,
                                                            int8_t* cv, int len, int full, const int* tok_slot,
                                                            const int* tok_pos, const uint16_t* proj, float* relb,
                                                            int ring8) {
    int i = blockIdx.x, kv = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ float srel[GROUP][DREL];
    int p = tok_pos[i], slot = tok_slot[i];
    float ls = full ? 1.f + LOG_ALPHA * logf(fmaxf((float)(p + 1) / LOG_FLOOR, 1.f)) : 1.f;
    __shared__ const float* krows[CONVK];
    __shared__ const float* vrows[CONVK];
    __shared__ float red[2][4];
    if (threadIdx.x == 0) lag_rows(kraw, kstate, tok_slot, tok_pos, i, KVD, krows);
    if (threadIdx.x == 32) lag_rows(vraw, vstate, tok_slot, tok_pos, i, KVD, vrows);
    // warps 0 .. GROUP - 1: query head kv * GROUP + warp, and its relative state
    if (warp < GROUP) {
        int hh = kv * GROUP + warp;
        float* x = q + ((size_t)i * NH + hh) * HD;
        float v[4], ss = 0.f;
        for (int j = 0; j < 4; j++) v[j] = x[lane + 32 * j] * bf(qscale[hh * HD + lane + 32 * j]), ss += v[j] * v[j];
        float m = fminf(QK_CLIP / (sqrtf(warp_sum(ss)) + 1e-6f), 1.f);
        for (int j = 0; j < 4; j++) x[lane + 32 * j] = full ? (v[j] * m) * ls : v[j] * m;
        float* r = rel + ((size_t)i * NH + hh) * DREL;
        float rv = lane < DREL ? r[lane] * bf(relscale[hh * DREL + lane]) : 0.f;
        float rm = fminf(REL_CLIP / (sqrtf(warp_sum(rv * rv)) + 1e-6f), 1.f);
        if (lane < DREL) r[lane] = srel[warp][lane] = full ? (rv * rm) * ls : rv * rm;
    }
    __syncthreads();
    // the GROUP heads' relative biases for every distance (attn_relb's): relb [n][NH][REL]
    if (relb)
        for (int d = threadIdx.x; d < REL; d += 128) {
            float pj[DREL];
#pragma unroll
            for (int j = 0; j < DREL; j++) pj[j] = bf(proj[j * REL + d]);
#pragma unroll
            for (int w = 0; w < GROUP; w++) {
                float b = 0.f;
#pragma unroll
                for (int j = 0; j < DREL; j++) b += srel[w][j] * pj[j];
                relb[((size_t)i * NH + kv * GROUP + w) * REL + d] = b;
            }
        }
    // the key and value column c of head kv
    int c = kv * HD + threadIdx.x;
    float sk = 0.f, sv = 0.f;
#pragma unroll
    for (int l = 0; l < CONVK; l++) {
        float xk = krows[l] ? krows[l][c] : 0.f;
        float xv = vrows[l] ? vrows[l][c] : 0.f;
        if (full) {
            sk += xk * (bf(kw[l * KVD + c]) + dyn[(size_t)i * 2 * NKV * CONVK + kv * CONVK + l]);
            sv += xv * (bf(vw[l * KVD + c]) + dyn[(size_t)i * 2 * NKV * CONVK + NKV * CONVK + kv * CONVK + l]);
        } else {
            sk += bf(kw[c * CONVK + CONVK - 1 - l]) * xk;
            sv += bf(vw[c * CONVK + CONVK - 1 - l]) * xv;
        }
    }
    float d = sqrtf((float)(full ? 2 * CONVK + 1 : CONVK + 1));
    float kr = kraw[(size_t)i * KVD + c], vr = vraw[(size_t)i * KVD + c];
    float kc = (sk + kr) / d, vc = (sv + vr) / d;
    float a = warp_sum(kc * kc), b = warp_sum(vc * vc);
    if (lane == 0) red[0][warp] = a, red[1][warp] = b;
    __syncthreads();
    float ks = red[0][0] + red[0][1] + red[0][2] + red[0][3], vs = red[1][0] + red[1][1] + red[1][2] + red[1][3];
    float km = fminf(QK_CLIP / (sqrtf(ks) + 1e-6f), 1.f), vm = rsqrtf(vs / HD + EPS);
    // into the cache: a sliding layer's f16, or a full one's int8 with the head's scales (kv_put's)
    float kq = kc * km, vq = vc * vm;
    if (full || ring8) {
        // the head's largest |value| (the block is the head)
        __shared__ float mxr[2][4];
        float a = warp_max(fabsf(kq)), b = warp_max(fabsf(vq));
        if (lane == 0) mxr[0][warp] = a, mxr[1][warp] = b;
        __syncthreads();
        float kmx = fmaxf(fmaxf(mxr[0][0], mxr[0][1]), fmaxf(mxr[0][2], mxr[0][3]));
        float vmx = fmaxf(fmaxf(mxr[1][0], mxr[1][1]), fmaxf(mxr[1][2], mxr[1][3]));
        size_t o = ((size_t)slot * len + p % len) * KROW;
        ck[o + c] = kv_q8(kq, kmx);
        cv[o + c] = kv_q8(vq, vmx);
        if (threadIdx.x == 0) *(float*)(ck + o + KVD + 4 * kv) = kmx / 127.f, *(float*)(cv + o + KVD + 4 * kv) = vmx / 127.f;
    } else {
        size_t o16 = ((size_t)slot * len + p % len) * KROW16;
        ((__half*)(ck + o16))[c] = __float2half_rn(kq);
        ((__half*)(cv + o16))[c] = __float2half_rn(vq);
    }
    // the states keep this token's inputs (no token of a decode step reads this entry)
    size_t so = ((size_t)slot * CONV_RING + p % CONV_RING) * KVD + c;
    kstate[so] = kr;
    vstate[so] = vr;
}
