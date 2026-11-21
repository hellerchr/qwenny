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
extern "C" __global__ void __launch_bounds__(256) embed(const int* ids, const uint16_t* emb, const uint16_t* w, float* y) {
    __shared__ float sh[32];
    int t = blockIdx.x;
    const uint16_t* e = emb + (size_t)ids[t] * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += 256) ss += bf(e[i]) * bf(e[i]);
    float r = rsqrtf(block_sum(ss, sh) / H + EPS);
    for (int i = threadIdx.x; i < H; i += 256) y[(size_t)t * H + i] = bf(w[i]) * (bf(e[i]) * r);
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
// KV cache: per visit of an attention layer [slots][len][KVD] f32 keys and values; full layers len = the context,
// sliding layers a ring of len positions (pos % len). grid (n), 256 threads.
extern "C" __global__ void kv_put(const float* k, const float* v, float* ck, float* cv, int len, const int* tok_slot,
                                  const int* tok_pos) {
    int i = blockIdx.x;
    size_t o = ((size_t)tok_slot[i] * len + tok_pos[i] % len) * KVD;
    for (int c = threadIdx.x; c < KVD; c += blockDim.x) {
        ck[o + c] = k[(size_t)i * KVD + c];
        cv[o + c] = v[(size_t)i * KVD + c];
    }
}

// Attention of token i, head h (grid (n, NH), 128 threads): keys of its slot at positions [lo, p] (lo = 0, or p - WIN + 1
// in the sliding layers) from the cache, logits q.k / sqrt(HD) + the relative bias (rel[i][h] . proj[:, p - kp] for
// distances below REL), softmax with the per-token sink logit (a key without value), out[i][h * HD ..].
extern "C" __global__ void __launch_bounds__(128) attention(const float* q, const float* ck, const float* cv, int len,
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
        size_t o = ((size_t)slot * len + kp % len) * KVD + kv * HD + lane * 4;
        float4 kk = *(const float4*)(ck + o);
        float s = warp_sum(qv.x * kk.x + qv.y * kk.y + qv.z * kk.z + qv.w * kk.w) * scale;
        int dist = p - kp;
        if (dist < REL) s += bias[dist];
        float mn = fmaxf(m, s), c = expf(m - mn), e = expf(s - mn);
        float4 vv = *(const float4*)(cv + o);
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

// Row r of expert e of a packed projection (K columns) dotted with x (in shared memory), by one warp.
// NVFP4: w [NE][rows][K / 2] two E2M1 codes per byte (even element low), scale [NE][rows][K / 16] E4M3, a factor per
// expert (amax / denominator). MXFP8: w [NE][rows][K] E4M3, scale [NE][rows][K / 32] E8M0 (2^(s - 127)). Each block's
// products are summed before its scale (the same values as Transformers' dequantized weights, summed in another
// order).
template <bool FP4>
__device__ __forceinline__ float expert_row(const uint8_t* w, const uint8_t* sc, float factor, int rows, int K, int e,
                                            int r, const float* xs, int lane) {
    float acc = 0.f;
    if (FP4) {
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
        const uint8_t* sr = sc + ((size_t)e * rows + r) * (K / 32);
        for (int b = lane; b < K / 32; b += 32) {
            float bs = exp2f((float)__ldg(sr + b) - 127.f) * 256.f;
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
                    float2 a = fp8x2(vv[j] & 0xffff), c = fp8x2(vv[j] >> 16);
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
template <bool FP4>
__device__ void moe_up(const float* x, const int* idx, const uint8_t* w, const uint8_t* sc, const float* factor,
                       float* act) {
    __shared__ __align__(16) float xs[H];
    int pair = blockIdx.y, t = pair / TOPK, e = idx[pair];
    for (int c = threadIdx.x; c < H; c += 256) xs[c] = x[(size_t)t * H + c];
    __syncthreads();
    int u = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    float f = FP4 ? factor[e] : 1.f;
    float g = expert_row<FP4>(w, sc, f, 2 * FF, H, e, 2 * u, xs, lane);
    float up = expert_row<FP4>(w, sc, f, 2 * FF, H, e, 2 * u + 1, xs, lane);
    if (lane == 0) {
        float a = tanhf(g / GATE_SOFTCAP) * GATE_SOFTCAP * (1.f / (1.f + expf(-g))) * (tanhf(up / UP_SOFTCAP) * UP_SOFTCAP);
        act[(size_t)pair * FF + u] = a;
    }
}
extern "C" __global__ void __launch_bounds__(256) moe_up_fp4(const float* x, const int* idx, const uint8_t* w,
                                                             const uint8_t* sc, const float* factor, float* act) {
    moe_up<true>(x, idx, w, sc, factor, act);
}
extern "C" __global__ void __launch_bounds__(256) moe_up_fp8(const float* x, const int* idx, const uint8_t* w,
                                                             const uint8_t* sc, const float* factor, float* act) {
    moe_up<false>(x, idx, w, sc, factor, act);
}

// y[pair][H] = down rows of expert idx[pair] . act[pair], times the pair's routing weight. grid (H / 8, n * TOPK)
template <bool FP4>
__device__ void moe_down(const float* act, const int* idx, const float* wt, const uint8_t* w, const uint8_t* sc,
                         const float* factor, float* y) {
    __shared__ __align__(16) float xs[FF];
    int pair = blockIdx.y, e = idx[pair];
    for (int c = threadIdx.x; c < FF; c += 256) xs[c] = act[(size_t)pair * FF + c];
    __syncthreads();
    int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    float v = expert_row<FP4>(w, sc, FP4 ? factor[e] : 1.f, H, FF, e, r, xs, lane);
    if (lane == 0) y[(size_t)pair * H + r] = v * wt[pair];
}
extern "C" __global__ void __launch_bounds__(256) moe_down_fp4(const float* act, const int* idx, const float* wt,
                                                               const uint8_t* w, const uint8_t* sc,
                                                               const float* factor, float* y) {
    moe_down<true>(act, idx, wt, w, sc, factor, y);
}
extern "C" __global__ void __launch_bounds__(256) moe_down_fp8(const float* act, const int* idx, const float* wt,
                                                               const uint8_t* w, const uint8_t* sc,
                                                               const float* factor, float* y) {
    moe_down<false>(act, idx, wt, w, sc, factor, y);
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
extern "C" __global__ void __launch_bounds__(128) dec_attn(const float* q, const float* ck, const float* cv, int len,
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
        size_t o = ((size_t)slot * len + kp % len) * KVD + kv * HD + lane * 4;
        float4 kk = *(const float4*)(ck + o), vv = *(const float4*)(cv + o);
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
extern "C" __global__ void __launch_bounds__(256) ds_ctx_kv(float* k, const float* v, const uint16_t* knorm, float* ck,
                                                            float* cv, int len, const int* slot, const int* pos) {
    int t = blockIdx.x, hh = threadIdx.x / 32, lane = threadIdx.x % 32;
    float* kr = k + (size_t)t * KVD + hh * HD;
    head_rms_rope(kr, knorm, pos[t], true, lane);
    size_t o = ((size_t)slot[t] * len + pos[t] % len) * KVD + hh * HD;
    for (int j = 0; j < 4; j++) {
        int d = lane + 32 * j;
        ck[o + d] = kr[d];
        cv[o + d] = v[(size_t)t * KVD + hh * HD + d];
    }
}

// The block's inputs, DS_BLOCK rows per drafted sequence b: row 0 the anchor's normed embedding (the target's),
// rows 1.. the mask embedding. grid (B * DS_BLOCK), 256 threads.
extern "C" __global__ void __launch_bounds__(256) ds_block_in(const int* anchor, const uint16_t* emb,
                                                              const uint16_t* emb_norm, const uint16_t* mask, float* x) {
    __shared__ float sh[32];
    int r = blockIdx.x, b = r / DS_BLOCK, i = r % DS_BLOCK;
    float* y = x + (size_t)r * H;
    if (i > 0) {
        for (int c = threadIdx.x; c < H; c += 256) y[c] = bf(mask[c]);
        return;
    }
    const uint16_t* e = emb + (size_t)anchor[b] * H;
    float ss = 0.f;
    for (int c = threadIdx.x; c < H; c += 256) ss += bf(e[c]) * bf(e[c]);
    float rr = rsqrtf(block_sum(ss, sh) / H + EPS);
    for (int c = threadIdx.x; c < H; c += 256) y[c] = bf(emb_norm[c]) * (bf(e[c]) * rr);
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
                                                          const float* ck, const float* cv, int len, int sliding,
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
            size_t o = ((size_t)sl * len + kp % len) * KVD + kv * HD + lane * 4;
            kk = *(const float4*)(ck + o), vv = *(const float4*)(cv + o);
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
template <bool FP4, int K, int R, int NT>
__device__ __forceinline__ void exp_rows(const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc, int rows, int e,
                                         int r0, const float* const* xs, int c, int lane, float (&acc)[R][NT]) {
#pragma unroll
    for (int j = 0; j < R; j++)
#pragma unroll
        for (int t = 0; t < NT; t++) acc[j][t] = 0.f;
    constexpr int VB = FP4 ? 16 : 32;  // values per scale block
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
            if (FP4) {
                uint2 q = __ldg((const uint2*)(w + row * (K / 2) + b * 8));
                bs = e4m3(__ldg(sc + row * NB + b)) * 16384.f;
                fp4x8(q.x, wv), fp4x8(q.y, wv + 8);
            } else {
                const uint4* qp = (const uint4*)(w + row * K + b * 32);
                bs = exp2f((float)__ldg(sc + row * NB + b) - 127.f) * 256.f;
#pragma unroll
                for (int u = 0; u < 2; u++) {
                    uint4 q = __ldg(qp + u);
                    uint32_t qq[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                    for (int i = 0; i < 4; i++) fp8x4(qq[i], wv + u * 16 + 4 * i);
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
template <bool FP4, int NT, int R = EXP_R(NT)>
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
    float f = FP4 ? factor[e] : 1.f;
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
template <bool FP4, int NT, int R = EXP_R(NT)>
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
    float f = FP4 ? factor[e] : 1.f;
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

#define EXP(NT)                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                               \
        exp_up_fp4_t##NT(const float* x, const int* uexp, const int* ustart, const int* upair, const int* nu,       \
                         const uint8_t* w, const uint8_t* sc, const float* factor, float* act) {                    \
        exp_up<true, NT>(x, uexp, ustart, upair, nu, w, sc, factor, act);                                           \
    }                                                                                                                \
    extern "C" __global__ void __launch_bounds__(256)                                                               \
        exp_up_fp8_t##NT(const float* x, const int* uexp, const int* ustart, const int* upair, const int* nu,       \
                         const uint8_t* w, const uint8_t* sc, const float* factor, float* act) {                    \
        exp_up<false, NT>(x, uexp, ustart, upair, nu, w, sc, factor, act);                                          \
    }                                                                                                                \
    extern "C" __global__ void __launch_bounds__(256)                                                               \
        exp_down_fp4_t##NT(const float* act, const float* wt, const int* uexp, const int* ustart, const int* upair, \
                           const int* nu, const uint8_t* w, const uint8_t* sc, const float* factor, float* y) {     \
        exp_down<true, NT>(act, wt, uexp, ustart, upair, nu, w, sc, factor, y);                                     \
    }                                                                                                                \
    extern "C" __global__ void __launch_bounds__(256)                                                               \
        exp_down_fp8_t##NT(const float* act, const float* wt, const int* uexp, const int* ustart, const int* upair, \
                           const int* nu, const uint8_t* w, const uint8_t* sc, const float* factor, float* y) {     \
        exp_down<false, NT>(act, wt, uexp, ustart, upair, nu, w, sc, factor, y);                                    \
    }
EXP(1)

// exp_rows over virtual rows of 2 physical rows (2 NB scale blocks a lane strides over: no lane idles while another
// does a third pass over a row of 72 blocks); acc[j][t] for physical rows r0 .. r0 + R (R even)
template <bool FP4, int K, int R, int NT>
__device__ __forceinline__ void exp_rows_v(const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc, int rows,
                                           int e, int r0, const float* const* xs, int c, int lane,
                                           float (&acc)[R][NT]) {
    static_assert(FP4, "NVFP4 only");
#pragma unroll
    for (int j = 0; j < R; j++)
#pragma unroll
        for (int t = 0; t < NT; t++) acc[j][t] = 0.f;
    constexpr int NB = K / 16, NV = 2 * NB, IT = (NV + 31) / 32;
#pragma unroll 1
    for (int it = 0; it < IT; it++) {
        int q = lane + 32 * it;
        if (q >= NV) break;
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
template <bool FP4, int R, int NT>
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
    if constexpr (FP4) exp_rows_v<true, H, R, NT>(w, sc, 2 * FF, e, r0, xs, c, lane, acc);
    else exp_rows<FP4, H, R, NT>(w, sc, 2 * FF, e, r0, xs, c, lane, acc);
    float f = FP4 ? factor[e] : 1.f;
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
template <bool FP4, int R, int NT>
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
    if constexpr (FP4) exp_rows_v<true, FF, R, NT>(w, sc, H, e, r0, xs, c, lane, acc);
    else exp_rows<FP4, FF, R, NT>(w, sc, H, e, r0, xs, c, lane, acc);
    float f = FP4 ? factor[e] : 1.f;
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
        item_up<FP4, ITEM_R, 2>(x, iexp, ip0, ic, ni, upair, w, sc, factor, act);                                   \
    }                                                                                                                \
    extern "C" __global__ void __launch_bounds__(256, ITEM_MINB)                                                    \
        item_down_##F(const float* act, const float* wt, const int* iexp, const int* ip0, const int* ic,            \
                      const int* ni, const int* upair, const uint8_t* w, const uint8_t* sc, const float* factor,    \
                      float* y) {                                                                                    \
        item_down<FP4, ITEM_R, 2>(act, wt, iexp, ip0, ic, ni, upair, w, sc, factor, y);                             \
    }
ITEMS(fp4, true)
ITEMS(fp8, false)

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

template <int R, int KS, int SPLIT>
__device__ __forceinline__ void tc_gemv(const float* __restrict__ x, int xstride, const uint4* __restrict__ P,
                                        float* __restrict__ y, int ystride, int n, int M, int K, int add, int rt0) {
    __shared__ float red[KS][R][16][8];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, q = lane & 3;
    int NKT = K / 16, kper = (NKT + KS - 1) / KS, k0 = warp * kper, k1 = min(NKT, k0 + kper);
    float c[R][4];
#pragma unroll
    for (int j = 0; j < R; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
    const float* xr = x + (size_t)g * xstride;
    bool has = g < n;
    for (int kt = k0; kt < k1; kt++) {
        // B: token g, k = 16 kt + 2q + {0, 1} and + 8, split into SPLIT bf16 parts
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        if (has) {
            float2 a = *(const float2*)(xr + kt * 16 + 2 * q), b = *(const float2*)(xr + kt * 16 + 2 * q + 8);
            v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y;
        }
        uint32_t b0[SPLIT], b1[SPLIT];
#pragma unroll
        for (int s = 0; s < SPLIT; s++) {
            float h[4];
#pragma unroll
            for (int i = 0; i < 4; i++) h[i] = __bfloat162float(__float2bfloat16_rn(v[i]));
            b0[s] = pack_bf2(h[0], h[1]);
            b1[s] = pack_bf2(h[2], h[3]);
#pragma unroll
            for (int i = 0; i < 4; i++) v[i] -= h[i];
        }
#pragma unroll
        for (int j = 0; j < R; j++) {
            uint4 a = __ldg(P + ((size_t)(rt0 + j) * NKT + kt) * 32 + lane);
            // each 16-wide slice in a fresh accumulator (the tensor cores' own sums truncate), the slices summed in f32;
            // the small parts first
            float t[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int s = SPLIT - 1; s >= 0; s--) mma_bf16(t, a, b0[s], b1[s]);
#pragma unroll
            for (int i = 0; i < 4; i++) c[j][i] += t[i];
        }
    }
    // C: rows g and g + 8 of each tile, tokens 2q and 2q + 1; the K slices summed
#pragma unroll
    for (int j = 0; j < R; j++) {
        red[warp][j][g][2 * q] = c[j][0], red[warp][j][g][2 * q + 1] = c[j][1];
        red[warp][j][g + 8][2 * q] = c[j][2], red[warp][j][g + 8][2 * q + 1] = c[j][3];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < R * 16 * 8; e += 32 * KS) {
        int j = e / 128, r = (e / 8) % 16, t = e % 8, row = (rt0 + j) * 16 + r;
        if (t >= n || row >= M) continue;
        float s = 0.f;
        for (int w = 0; w < KS; w++) s += red[w][j][r][t];
        float* p = y + (size_t)t * ystride + row;
        *p = add ? *p + s : s;
    }
}
// The products of one matrix for n tokens in 8-token slices (grid y), and of a list of them (Segs, w = the packed
// tiles, block0 in row tiles): the engine's dense products, decode steps and prompt chunks alike
#define TC(R, KS)                                                                                                    \
    extern "C" __global__ void __launch_bounds__(32 * KS)                                                           \
        tc_r##R##_k##KS(const float* x, const uint4* P, float* y, int n, int M, int K, int add) {                   \
        int c = blockIdx.y * 8;                                                                                      \
        tc_gemv<R, KS, 3>(x + (size_t)c * K, K, P, y + (size_t)c * M, M, min(8, n - c), M, K, add, blockIdx.x * R);  \
    }                                                                                                                \
    extern "C" __global__ void __launch_bounds__(32 * KS) tc_seg_r##R##_k##KS(const Segs* segs, int n) {            \
        int b = blockIdx.x, i = 0, c = blockIdx.y * 8;                                                               \
        while (i + 1 < segs->count && segs->s[i + 1].block0 <= b) i++;                                               \
        const Seg& g = segs->s[i];                                                                                   \
        tc_gemv<R, KS, 3>(g.x + (size_t)c * g.xstride, g.xstride, (const uint4*)g.w, g.y + (size_t)c * g.ystride,   \
                          g.ystride, min(8, n - c), g.rows, g.K, g.add, (b - g.block0) * R);                         \
    }
TC(1, 4)
TC(1, 8)
TC(1, 16)
TC(1, 32)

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

// the token's sums over its row of up to 32 per-lane values v (lane k < nv: the row's sum of value k)
__device__ __forceinline__ float row_sums(float (&v)[32], int nv, float* part, unsigned* bar, int t) {
    int lane = threadIdx.x % 32;
    float mine = warp_sum32(v);
    if (lane < nv) part[((size_t)t * NSB + blockIdx.x) * 32 + lane] = mine;
    tok_barrier(bar + 2 * t);
    float s = 0.f;
    if (lane < nv)
        for (int j = 0; j < NSB; j++) s += __ldcg(part + ((size_t)t * NSB + j) * 32 + lane);
    return s;
}

// The attention residual over [the nb finished blocks of src, cur] for nq queries (as attn_res: per query a softmax
// over the sources' RMS-normed dots), for a lane's 4 columns c of token t (cur: this lane's columns of the partial
// block); outs[q] + c, normed with nw[q] when nw; part [2][DEC_TOK][NSB][32] scratch. Returns the first output.
__device__ float4 res_mix_w(const float* src, int nb, size_t stride, float4 cur, const float* query, int nq,
                            float* const* outs, const uint16_t* const* nw, int t, int c, float* part, unsigned* bar) {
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
    float tot = row_sums(v, MAXSRC * 5, part, bar, t);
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
    if (!nw) {
        for (int qi = 0; qi < nq; qi++) st4(outs[qi] + c, a[qi]);
        return a[0];
    }
    float tq = row_sums(sq, 4, part + DEC_TOK * NSB * 32, bar, t);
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
                                                        float* part, unsigned* bar) {
    int t = blockIdx.y, c = blockIdx.x * SB + (threadIdx.x % 32) * 4;
    float* outs[3] = {xo + (size_t)t * H, xo + ((size_t)DEC_TOK + t) * H, xo + (2 * (size_t)DEC_TOK + t) * H};
    const uint16_t* nw[3] = {n0, n1, n2};
    float4 x = ld4(h + (size_t)t * H + c);
    if (!query) {
        float v[32];
#pragma unroll
        for (int k = 0; k < 32; k++) v[k] = 0.f;
        v[0] = dot4(x, x);
        float tot = row_sums(v, 1, part, bar, t);
        float r = rsqrtf(__shfl_sync(0xffffffff, tot, 0) / H + EPS);
        float4 w = bf4(n0 + c);
        st4(outs[0] + c, make_float4(w.x * (x.x * r), w.y * (x.y * r), w.z * (x.z * r), w.w * (x.w * r)));
        return;
    }
    res_mix_w(src, nb, stride, x, query, nq, outs, n0 ? nw : nullptr, t, c, part, bar);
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
                                                              float* part, unsigned* bar) {
    int i = blockIdx.y, slot = tok_slot[i], p = tok_pos[i], lane = threadIdx.x % 32, c = blockIdx.x * SB + lane * 4;
    size_t row = (size_t)i * H;
    __shared__ float4 xs[32];
    // warp 0 the convolution, residual and mix; all warps the router
    if (threadIdx.x < 32) {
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
    xs[lane] = res_mix_w(blocks, nbs, stride, rv, mlp_q, 1, outs, post_norm ? nw : nullptr, i, c, part, bar);
    }
    __syncthreads();
    if (router) router_w(xs, i, router, rpart, rl, bar);
}

// After the experts, for a lane's 4 columns of a token (a block of one warp): the experts' sum (its pairs in expert
// order), the post-MLP convolution (and its state), the residual h = res + conv; h's new columns, also returned
__device__ float4 mlp_out_w(const float* y, const int* idx, const uint16_t* cw, float* state, float* mo,
                            const float* res, float* h, const int* tok_slot, const int* tok_pos) {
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
        out[e] = rr[e] + (s + x0) / sqrtf((float)(CONVK + 1));
    }
    float4 hv = make_float4(out[0], out[1], out[2], out[3]);
    st4(h + row + c, hv);
    st4(state + ((size_t)slot * CONV_RING + p % CONV_RING) * H + c, v[0]);
    st4(mo + row + c, v[0]);
    return hv;
}

// mlp_out_w for each token: grid (NSB, n), 32 threads
extern "C" __global__ void __launch_bounds__(32) sp_mlp_out(const float* y, const int* idx, const uint16_t* cw,
                                                            float* state, float* mo, const float* res, float* h,
                                                            const int* tok_slot, const int* tok_pos) {
    mlp_out_w(y, idx, cw, state, mo, res, h, tok_slot, tok_pos);
}

// The four messages of a loop layer in the passes after the first, per token: the attention residual of the previous
// pass's last block and its output with the layer's 4 queries; msg [4][n][H]. grid (NSB, n), 32 threads
extern "C" __global__ void __launch_bounds__(32) sp_msgs(const float* src, const float* cur, const float* query,
                                                         float* msg, int n, float* part, unsigned* bar) {
    int t = blockIdx.y, c = blockIdx.x * SB + (threadIdx.x % 32) * 4;
    float* outs[4] = {msg + (size_t)t * H, msg + ((size_t)n + t) * H, msg + (2 * (size_t)n + t) * H,
                      msg + (3 * (size_t)n + t) * H};
    res_mix_w(src, 1, 0, ld4(cur + (size_t)t * H + c), query, 4, outs, nullptr, t, c, part, bar);
}

// The message gates' inputs for g gates at once: gin[i][t] = [hs[i] / rms; ms[i] / rms] ([g][DEC_TOK][2H]); hs[i] the
// mixes (hstride 0: one shared), ms[i] the messages. grid (NSB, n, g), 32 threads; the row groups g * DEC_TOK + t
extern "C" __global__ void __launch_bounds__(32) sp_gate_in(const float* hs, size_t hstride, const float* ms,
                                                            size_t mstride, float* gin, int n, float* part,
                                                            unsigned* bar) {
    int t = blockIdx.y, g = blockIdx.z, c = blockIdx.x * SB + (threadIdx.x % 32) * 4;
    float4 a = ld4(hs + g * hstride + (size_t)t * H + c), b = ld4(ms + g * mstride + (size_t)t * H + c);
    float v[32];
#pragma unroll
    for (int k = 0; k < 32; k++) v[k] = 0.f;
    v[0] = dot4(a, a), v[1] = dot4(b, b);
    float tot = row_sums(v, 2, part, bar, g * DEC_TOK + t);
    float ra = rsqrtf(__shfl_sync(0xffffffff, tot, 0) / H + EPS), rb = rsqrtf(__shfl_sync(0xffffffff, tot, 1) / H + EPS);
    float* y = gin + ((size_t)g * DEC_TOK + t) * 2 * H;
    st4(y + c, make_float4(a.x * ra, a.y * ra, a.z * ra, a.w * ra));
    st4(y + H + c, make_float4(b.x * rb, b.y * rb, b.z * rb, b.w * rb));
}

// The gates' mix and the following norm: x[i] = norm_i((1 - tanh(f)) h + tanh(g) m) (nw null: unnormed), f and g
// [gi][2][DEC_TOK][H] after the gate products; outputs [g][DEC_TOK][H]; with `router` (the MLP's gate, g = 1) the
// router's logits too. grid (NSB, n, g), 32 threads (with the router: 128)
extern "C" __global__ void __launch_bounds__(128) sp_gate_mix(const float* hs, size_t hstride, const float* ms,
                                                             size_t mstride, const float* fg, const uint16_t* n0,
                                                             const uint16_t* n1, const uint16_t* n2, float* xo, int n,
                                                             const uint16_t* router, float* rpart, float* rl,
                                                             float* part, unsigned* bar) {
    int t = blockIdx.y, g = blockIdx.z, c = blockIdx.x * SB + (threadIdx.x % 32) * 4;
    __shared__ float4 xs[32];
    if (threadIdx.x < 32) {
    float4 h = ld4(hs + g * hstride + (size_t)t * H + c), m = ld4(ms + g * mstride + (size_t)t * H + c);
    float4 f = ld4(fg + ((size_t)(2 * g) * DEC_TOK + t) * H + c), gg = ld4(fg + ((size_t)(2 * g + 1) * DEC_TOK + t) * H + c);
    float4 y = make_float4((1.f - tanhf(f.x)) * h.x + tanhf(gg.x) * m.x, (1.f - tanhf(f.y)) * h.y + tanhf(gg.y) * m.y,
                           (1.f - tanhf(f.z)) * h.z + tanhf(gg.z) * m.z, (1.f - tanhf(f.w)) * h.w + tanhf(gg.w) * m.w);
    float* o = xo + ((size_t)g * DEC_TOK + t) * H + c;
    const uint16_t* nw = g == 0 ? n0 : g == 1 ? n1 : n2;
    if (!nw) {
        st4(o, y);
        return;  // (no router: a block of one warp)
    }
    float v[32];
#pragma unroll
    for (int k = 0; k < 32; k++) v[k] = 0.f;
    v[0] = dot4(y, y);
    float tot = row_sums(v, 1, part, bar, g * DEC_TOK + t);
    float r = rsqrtf(__shfl_sync(0xffffffff, tot, 0) / H + EPS);
    float4 w = bf4(nw + c);
    float4 x = make_float4(w.x * (y.x * r), w.y * (y.y * r), w.z * (y.z * r), w.w * (y.w * r));
    st4(o, x);
    xs[threadIdx.x % 32] = x;
    }
    if (!router) return;  // a block of one warp
    __syncthreads();
    router_w(xs, t, router, rpart, rl, bar);  // the MLP's gate: g 0 of one
}

// After the q/k/v/r products of a decode visit, by key/value head: block (token i, head kv) of 128 threads does the
// query and relative-state norms (log scaling in full layers; the normed relative states back into rel) of the
// GROUP query heads of kv, and the key and value convolutions, norms and cache writes of kv's HD columns (all per
// head: no reduction across heads). grid (n, NKV).
extern "C" __global__ void __launch_bounds__(128) dec_qkv_h(float* q, const uint16_t* qscale, float* rel,
                                                            const uint16_t* relscale, const float* kraw,
                                                            const float* vraw, const float* dyn, const uint16_t* kw,
                                                            const uint16_t* vw, float* kstate, float* vstate, float* ck,
                                                            float* cv, int len, int full, const int* tok_slot,
                                                            const int* tok_pos) {
    int i = blockIdx.x, kv = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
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
        if (lane < DREL) r[lane] = full ? (rv * rm) * ls : rv * rm;
    }
    __syncthreads();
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
    size_t o = ((size_t)slot * len + p % len) * KVD + c;
    ck[o] = kc * km;
    cv[o] = vc * vm;
    // the states keep this token's inputs (no token of a decode step reads this entry)
    size_t so = ((size_t)slot * CONV_RING + p % CONV_RING) * KVD + c;
    kstate[so] = kr;
    vstate[so] = vr;
}
