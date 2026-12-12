// DFlash 2, Qwen4-35B-A3B's block drafter (RadixArk/Qwen4-35B-A3B-Dflash2; as sglang's DFlash2DraftModel and
// FreeToken's models/dflash): five causal layers over a block of 8 positions (the anchor, the token the target chose
// last, and 7 masks) that attend to context keys and values made from the target's features at each committed
// position (the mixers' inputs of five layers through fc and a norm) in a sliding window, with a grouped 2-tap
// convolution along the block before and after the attention and the MLP. The target's output layer gives 16
// candidates per drafted position and a low-rank selector walks one path through them. Activations f32, the context
// ring f16. The drafts only propose: the target checks each one.
#define DF_L 5
#define DF_NH 16
#define DF_NKV 2
#define DF_GQ (DF_NH / DF_NKV)
#define DF_HD 128
#define DF_QW (DF_NH * DF_HD)
#define DF_KVW (DF_NKV * DF_HD)
#define DF_QKV (DF_QW + 2 * DF_KVW)
#define DF_FF 6144
#define DF_BLOCK 8
#define DF_DRAFTS (DF_BLOCK - 1)
#define DF_WIN 2048
#define DF_RING (DF_WIN + 64)   // context positions a slot keeps (position p at p % DF_RING)
#define DF_TAPS 2
#define DF_GS 16                // channels a conv group
#define DF_NG (H / DF_GS)
#define DF_COEF (2 * DF_TAPS * DF_NG)
#define DF_TOPK 16
#define DF_RANK 256
#define DF_THETA 1e7f
static_assert(DF_COEF == 512 && DF_QW == H, "the drafter's shapes");

__device__ __forceinline__ float df_bf16(uint16_t v) { return __uint_as_float((unsigned)v << 16); }

// dst[i] = src[i], i < n
extern "C" __global__ void df_copy(const float* src, float* dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}

// y[j] = x[rows[j]] ([*][w]); rows null: y[j] = x[first + j]. grid j
extern "C" __global__ void df_gather(const float* x, const int* rows, int first, float* y, int w) {
    int j = blockIdx.x;
    const float* s = x + (size_t)(rows ? rows[j] : first + j) * w;
    for (int c = threadIdx.x; c < w; c += blockDim.x) y[(size_t)j * w + c] = s[c];
}

// RMSNorm with the residual fused: r = x (+ res when add), written back to res when there is one; y = w r / rms(r).
// grid n, 256 threads
extern "C" __global__ void __launch_bounds__(256) df_norm(const float* x, float* res, const float* w, float* y,
                                                          int add) {
    __shared__ float sh[32];
    size_t o = (size_t)blockIdx.x * H;
    float v[HPT];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < HPT; i++) {
        int c = threadIdx.x + 256 * i;
        v[i] = x[o + c];
        if (res) {
            if (add) v[i] += res[o + c];
            res[o + c] = v[i];
        }
        ss += v[i] * v[i];
    }
    float r = rsqrtf(block_sum(ss, sh) / H + EPS);
#pragma unroll
    for (int i = 0; i < HPT; i++) {
        int c = threadIdx.x + 256 * i;
        y[o + c] = w[c] * (v[i] * r);
    }
}

// The grouped dynamic convolution along the block: y[n][h] = sum over taps t of (base[t][h] + coef[n][t][h / 16])
// x[n - t][h], rows before the block's first giving nothing. coef [n][2][DF_TAPS][DF_NG] (which: the half before or
// after the wrapped product), base [2][DF_TAPS][H]. grid n, 256 threads
extern "C" __global__ void __launch_bounds__(256) df_conv(const float* x, const float* coef, const float* base,
                                                          float* y, int which) {
    int n = blockIdx.x, first = n % DF_BLOCK;
    const float* cf = coef + (size_t)n * DF_COEF + which * DF_TAPS * DF_NG;
    const float* bs = base + which * DF_TAPS * H;
    for (int h = threadIdx.x; h < H; h += 256) {
        float acc = 0.f;
#pragma unroll
        for (int t = 0; t < DF_TAPS; t++)
            if (first >= t) acc += (bs[t * H + h] + cf[t * DF_NG + h / DF_GS]) * x[(size_t)(n - t) * H + h];
        y[(size_t)n * H + h] = acc;
    }
}

// A head's RMSNorm and rotation (NeoX halves, every dimension) at position pos: thread d holds dims d and d + 64.
// 64 threads.
__device__ __forceinline__ void df_norm_rope(float& x1, float& x2, const float* w, int pos, float* sh) {
    int d = threadIdx.x;
    float r = rsqrtf(block_sum(x1 * x1 + x2 * x2, sh) / DF_HD + EPS);
    x1 *= r * w[d];
    x2 *= r * w[DF_HD / 2 + d];
    float inv = 1.f / powf(DF_THETA, (float)d / (DF_HD / 2));
    float sn, cs;
    sincosf((float)pos * inv, &sn, &cs);
    float a = x1 * cs - x2 * sn, b = x2 * cs + x1 * sn;
    x1 = a, x2 = b;
}

// The context's keys and values into the rings: kv [n][DF_L][k | v] (2 DF_KVW a layer), each key head normed (the
// layer's k_norm) and rotated at its position; V is position-major, K transposed by half2 for coalesced reads. grid (n, DF_L * 4),
// 64 threads
extern "C" __global__ void __launch_bounds__(64) df_ctx_kv(const float* kv, const float* kn, const int* slot,
                                                           const int* pos, __half* rk, __half* rv) {
    __shared__ float sh[32];
    int n = blockIdx.x, l = blockIdx.y / 4, hh = blockIdx.y % 4, d = threadIdx.x;
    const float* src = kv + (size_t)n * DF_L * 2 * DF_KVW + l * 2 * DF_KVW + hh * DF_HD;
    float x1 = src[d], x2 = src[DF_HD / 2 + d];
    int p = pos[n];
    size_t base = ((size_t)slot[n] * DF_L + l) * DF_RING * DF_KVW;
    int r = p % DF_RING;
    if (hh < DF_NKV) {
        df_norm_rope(x1, x2, kn + l * DF_HD, p, sh);
        // Adjacent lanes hold the two halves of one half2. Store the same pairs the dot product reads.
        __half2* dst = (__half2*)(rk + base) + (hh * (DF_HD / 2) + d / 2) * DF_RING + r;
        float y1 = __shfl_xor_sync(0xffffffff, x1, 1), y2 = __shfl_xor_sync(0xffffffff, x2, 1);
        if (!(d & 1)) {
            dst[0] = __floats2half2_rn(x1, y1);
            dst[(DF_HD / 4) * DF_RING] = __floats2half2_rn(x2, y2);
        }
    } else {
        __half* dst = rv + base + r * DF_KVW + (hh - DF_NKV) * DF_HD;
        dst[d] = __float2half_rn(x1);
        dst[DF_HD / 2 + d] = __float2half_rn(x2);
    }
}

// The block's queries, keys and values from its [q | k | v] product [n][DF_QKV]: queries and keys normed and rotated
// at pos[n]. grid (n, DF_NH + 2 DF_NKV), 64 threads
extern "C" __global__ void __launch_bounds__(64) df_qk(const float* qkv, const float* qn, const float* kn,
                                                       const int* pos, float* q, float* k, float* v) {
    __shared__ float sh[32];
    int n = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* src = qkv + (size_t)n * DF_QKV + h * DF_HD;
    float x1 = src[d], x2 = src[DF_HD / 2 + d];
    float* dst;
    if (h < DF_NH) {
        df_norm_rope(x1, x2, qn, pos[n], sh);
        dst = q + ((size_t)n * DF_NH + h) * DF_HD;
    } else if (h < DF_NH + DF_NKV) {
        df_norm_rope(x1, x2, kn, pos[n], sh);
        dst = k + ((size_t)n * DF_NKV + h - DF_NH) * DF_HD;
    } else {
        dst = v + ((size_t)n * DF_NKV + h - DF_NH - DF_NKV) * DF_HD;
    }
    dst[d] = x1;
    dst[DF_HD / 2 + d] = x2;
}

// Attention of block row n (sequence b = n / 8, row j = n % 8, at position start[b] + j) and head h: over the ring's
// context positions [max(start + j - DF_WIN + 1, lo[b]), start) and the block's own rows 0 .. j. out [n][DF_NH][DF_HD].
// grid (n, DF_NH), 128 threads
extern "C" __global__ void __launch_bounds__(128) df_attn(const float* q, const float* k, const float* v,
                                                          const __half* rk, const __half* rv, const int* bslot,
                                                          const int* bstart, const int* blo, int layer, float* out) {
    __shared__ float sc[DF_WIN + DF_BLOCK];
    __shared__ float qs[DF_HD];
    __shared__ float sh[32];
    int n = blockIdx.x, h = blockIdx.y, b = n / DF_BLOCK, j = n % DF_BLOCK, kvh = h / DF_GQ, t = threadIdx.x;
    int start = bstart[b];
    int lo = max(max(start + j - DF_WIN + 1, blo[b]), 0);
    int nc = max(start - lo, 0), nk = nc + j + 1;
    qs[t] = q[((size_t)n * DF_NH + h) * DF_HD + t];
    __syncthreads();
    const __half* ring_k = rk + ((size_t)bslot[b] * DF_L + layer) * DF_RING * DF_KVW + kvh * DF_HD * DF_RING;
    const __half* ring_v = rv + ((size_t)bslot[b] * DF_L + layer) * DF_RING * DF_KVW + kvh * DF_HD;
    const float* blk_k = k + ((size_t)b * DF_BLOCK * DF_NKV + kvh) * DF_HD;
    const float* blk_v = v + ((size_t)b * DF_BLOCK * DF_NKV + kvh) * DF_HD;
    const float scale = rsqrtf((float)DF_HD);
    float mx = -1e30f;
    for (int i = t; i < nk; i += 128) {
        float s = 0.f;
        if (i < nc) {
            const __half2* kp = (const __half2*)ring_k + (lo + i) % DF_RING;
            for (int d = 0; d < DF_HD / 2; d++) {
                float2 kk = __half22float2(kp[d * DF_RING]);
                s += qs[2 * d] * kk.x + qs[2 * d + 1] * kk.y;
            }
        } else {
            const float* kp = blk_k + (size_t)(i - nc) * DF_KVW;
            for (int d = 0; d < DF_HD; d++) s += qs[d] * kp[d];
        }
        s *= scale;
        sc[i] = s;
        mx = fmaxf(mx, s);
    }
    mx = warp_max(mx);
    if ((t & 31) == 0) sh[t >> 5] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
    __syncthreads();
    float sum = 0.f;
    for (int i = t; i < nk; i += 128) {
        float p = __expf(sc[i] - mx);
        sc[i] = p;
        sum += p;
    }
    sum = block_sum(sum, sh);
    float acc = 0.f;
#pragma unroll 16
    for (int i = 0; i < nc; i++) acc += sc[i] * __half2float(ring_v[(size_t)((lo + i) % DF_RING) * DF_KVW + t]);
    for (int i = nc; i < nk; i++) acc += sc[i] * blk_v[(size_t)(i - nc) * DF_KVW + t];
    out[((size_t)n * DF_NH + h) * DF_HD + t] = acc / sum;
}

// The MLP's SwiGLU: gu [n][2 DF_FF] (gate, then up) -> a [n][DF_FF]
extern "C" __global__ void df_swiglu(const float* gu, float* a, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * DF_FF; i += gridDim.x * blockDim.x) {
        int t = i / DF_FF, u = i % DF_FF;
        float g = gu[(size_t)t * 2 * DF_FF + u];
        a[i] = g * sigm(g) * gu[(size_t)t * 2 * DF_FF + DF_FF + u];
    }
}

// The DF_TOPK largest of each row's `cols` logits, best first (of equal ones the lower column first): ids
// [rows][DF_TOPK] (the columns' tokens: tok[column], or the columns themselves without tok) and their logits. Every
// thread keeps the best of its share sorted, then DF_TOPK rounds take the block's best. grid rows, 1024 threads
extern "C" __global__ void __launch_bounds__(1024) df_topk(const float* logits, int cols, const int* tok, int* ids,
                                                           float* vals) {
    __shared__ unsigned long long best[32];
    __shared__ unsigned long long win;
    const float* L = logits + (size_t)blockIdx.x * cols;
    unsigned long long loc[DF_TOPK];
#pragma unroll
    for (int i = 0; i < DF_TOPK; i++) loc[i] = 0;
    for (int v = threadIdx.x; v < cols; v += 1024) {
        unsigned long long key = ((unsigned long long)ordered(L[v]) << 32) | (unsigned)(~v);
        if (key > loc[DF_TOPK - 1]) {
            int i = DF_TOPK - 1;
            for (; i > 0 && loc[i - 1] < key; i--) loc[i] = loc[i - 1];
            loc[i] = key;
        }
    }
    int head = 0;
    for (int r = 0; r < DF_TOPK; r++) {
        unsigned long long mine = head < DF_TOPK ? loc[head] : 0, kmax = mine;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            unsigned long long other = __shfl_xor_sync(0xffffffff, kmax, o);
            kmax = other > kmax ? other : kmax;
        }
        if ((threadIdx.x & 31) == 0) best[threadIdx.x >> 5] = kmax;
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned long long w = 0;
            for (int i = 0; i < 32; i++) w = best[i] > w ? best[i] : w;
            win = w;
            int id = (int)~(unsigned)(w & 0xffffffffu);
            ids[blockIdx.x * DF_TOPK + r] = tok ? tok[id] : id;
            vals[blockIdx.x * DF_TOPK + r] = L[id];
        }
        __syncthreads();
        if (mine == win && mine != 0) head++;
        __syncthreads();
    }
}

// The selector's walk through the candidates of a sequence's DF_DRAFTS positions: at each one the candidate with the
// largest logit + <pre[prev] * state, suc[candidate]> (the first of equal ones), prev the token chosen before (the
// anchor at first). tok [b][DF_DRAFTS], prob: the choice's softmax probability among the candidates. state
// [b][DF_DRAFTS][DF_RANK]; pre, suc bf16 [VOCAB][DF_RANK]. grid b, DF_RANK threads
extern "C" __global__ void __launch_bounds__(DF_RANK) df_select(const int* ids, const float* unary,
                                                                const float* state, const int* anchor,
                                                                const uint16_t* pre, const uint16_t* suc, int* tok,
                                                                float* prob) {
    __shared__ float sh[32];
    __shared__ float score[DF_TOPK];
    __shared__ int chosen;
    int b = blockIdx.x, r = threadIdx.x;
    int prev = anchor[b];
    for (int e = 0; e < DF_DRAFTS; e++) {
        size_t row = (size_t)b * DF_DRAFTS + e;
        float w = df_bf16(pre[(size_t)prev * DF_RANK + r]) * state[row * DF_RANK + r];
        for (int c = 0; c < DF_TOPK; c++) {
            int cand = ids[row * DF_TOPK + c];
            float s = block_sum(df_bf16(suc[(size_t)cand * DF_RANK + r]) * w, sh);
            if (r == 0) score[c] = unary[row * DF_TOPK + c] + s;
        }
        __syncthreads();
        if (r == 0) {
            int bi = 0;
            for (int c = 1; c < DF_TOPK; c++)
                if (score[c] > score[bi]) bi = c;
            float sum = 0.f;
            for (int c = 0; c < DF_TOPK; c++) sum += __expf(score[c] - score[bi]);
            chosen = ids[row * DF_TOPK + bi];
            tok[row] = chosen;
            prob[row] = 1.f / sum;
        }
        __syncthreads();
        prev = chosen;
        __syncthreads();
    }
}
