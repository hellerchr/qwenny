// Qwen4-35B-A3B (model_type qwen4_moe; llama.cpp's qwen4exp) on CUDA, activations f32. The residual stream is four
// hyper-connection streams [n][HC][H]. A layer: (layer 1) the n-gram PLE added to the streams; the mixer's
// hyper-connection mix (the streams' grouped RMSNorm, low-rank sigmoid gates, their mean) into the mixer (Gated
// DeltaNet with a sigmoid output gate, qwen_deltanet.cuh; every 4th layer gated attention, attn.cuh), whose output is
// added to each stream times 2 sigmoid(.); the same around the MoE (256 experts, top 16 scaled by top-8 mass, a
// shared expert with a sigmoid gate). The final mix of the streams is the output norm. Weights as a GGUF stores
// them: Q8_0 and bf16 dense matrices (qwen4_mm.cuh), Q4_K experts (grp_*_q4k here), f32 router and norms (norms as
// 1 + w, folded by the converter).
#define XIN_F32
#include "common.cuh"

#define H 2048
#define HC 4                 // hyper-connection streams
#define HCW (HC * H)         // the residual stream's width
#define HC_LR 256            // the gates' bottleneck
#define NH 16
#define NKV 2
#define HD 256
#define GROUP (NH / NKV)
#define ROT 64
#define QG_ROWS (2 * NH * HD)
#define ATTN_IN (QG_ROWS + 2 * NKV * HD)
#define LK_HEADS 16
#define LKD 128
#define LVD 128
#define LV_HEADS 32
#define LQKV (2 * LK_HEADS * LKD + LV_HEADS * LVD)
#define DELTA_IN (LQKV + LV_HEADS * LVD)
#define CONV_K 4
#define MIX (NH * HD)
#define VOCAB 248320
#define EPS 1e-6f
#define NE 256
#define TRAIN_TOPK 8
#define TOPK 16
#define FF 512               // expert (and shared expert) intermediate size
#define PLE_K 4              // PLE conv taps
#define PLE_DIL 3            // ... dilation (the n-gram size)
#define PLE_CR 32            // PLE conv ring positions per slot (>= rollback reach + (PLE_K - 1) PLE_DIL)
#define DELTA_GATE(z) (1.f / (1.f + expf(-(z))))
#define DELTA_KHEAD(h) ((h) % LK_HEADS)  // value heads tiled over the key heads (llama.cpp's GGUF order)
#define DELTA_KWRITER(h) ((h) < LK_HEADS)
static_assert(MIX == LV_HEADS * LVD, "both mixers write MIX columns");

#include "qwen4_mm.cuh"
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// QSA: attention of a query past SEL_GROUPS complete groups of 4 keys over the groups an indexer selects (kernels
// below: qsa_*), and its incomplete tail
#define ATTN_SEL
#define SEL_GROUPS 512
#include "attn.cuh"
#include "sampling.cuh"
#include "qwen_deltanet.cuh"

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }

// ---------------------------------------------------------------------------------------------------------------
// Embedding: h[t] = the Q8_0 row of ids[t] (H / 32 blocks of an f16 scale and 32 int8; the table in host memory
// mapped for the device, read 16 bytes at a time), in each of `copies` streams ([n][copies][H]). One block per token.
#define EROW (H / 32 * 34)
static_assert(EROW % 16 == 0, "embedding rows in 16-byte units");
extern "C" __global__ void __launch_bounds__(256) embed(const uint8_t* E, const int* ids, float* h, int copies) {
    __shared__ __align__(16) uint8_t row[EROW];
    const uint4* src = (const uint4*)(E + (size_t)ids[blockIdx.x] * EROW);
    for (int i = threadIdx.x; i < EROW / 16; i += 256) ((uint4*)row)[i] = src[i];
    __syncthreads();
    float* o = h + (size_t)blockIdx.x * copies * H;
    for (int c = threadIdx.x; c < H; c += 256) {
        const uint8_t* b = row + (c / 32) * 34;
        float v = __half2float(*(const __half*)b) * (float)(int8_t)b[2 + c % 32];
        for (int s = 0; s < copies; s++) o[s * H + c] = v;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Hyper-connections. hc_norm: with `out`, first x[t][s] += inj[t][s] * out[t] (a block's output into each stream,
// written back); then (w non-null) y[t][s] = w[s] * x[t][s] / rms(x[t][s]) per stream. grid (HC, n), 256 threads.
#define HPT (H / 256)
extern "C" __global__ void __launch_bounds__(256) hc_norm(float* x, const float* out, const float* inj,
                                                          const float* w, float* y) {
    __shared__ float sh[32];
    int s = blockIdx.x, t = blockIdx.y;
    float* xr = x + (size_t)t * HCW + s * H;
    float v[HPT];
    float a = out ? inj[t * HC + s] : 0.f;
#pragma unroll
    for (int i = 0; i < HPT; i++) v[i] = xr[threadIdx.x + 256 * i];
    if (out) {
#pragma unroll
        for (int i = 0; i < HPT; i++) {
            int c = threadIdx.x + 256 * i;
            v[i] += a * out[(size_t)t * H + c];
            xr[c] = v[i];
        }
    }
    if (!w) return;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < HPT; i++) ss += v[i] * v[i];
    float r = rsqrtf(block_sum(ss, sh) / H + EPS);
#pragma unroll
    for (int i = 0; i < HPT; i++) {
        int c = threadIdx.x + 256 * i;
        y[(size_t)t * HCW + s * H + c] = w[s * H + c] * (v[i] * r);
    }
}

// After the gates' down product p [n][ld] (ld = HC_LR, or HC_LR + HC with the inject rows): lo[t] = silu(p / HC), the
// up product's input; with inj: inj[t][s] = 2 sigmoid(p[HC_LR + s] / HC). p: np partial products (stride ps), summed
// in order. grid n, HC_LR threads.
extern "C" __global__ void __launch_bounds__(HC_LR) hc_lo(const float* p, int ld, float* lo, float* inj, int np,
                                                          int ps) {
    int t = blockIdx.x, c = threadIdx.x;
    float v = 0.f, w = 0.f;
    for (int z = 0; z < np; z++) {
        v += p[(size_t)z * ps + (size_t)t * ld + c];
        if (inj && c < HC) w += p[(size_t)z * ps + (size_t)t * ld + HC_LR + c];
    }
    v /= HC;
    lo[(size_t)t * HC_LR + c] = v * sigm(v);
    if (inj && c < HC) inj[t * HC + c] = 2.f * sigm(w / HC);
}

// The block's input: x[t] = the mean over the streams of y[t][s] * sigmoid(g[t][s]) (y: hc_norm's, g: the up
// product's). grid (H / 256, n), 256 threads.
extern "C" __global__ void __launch_bounds__(256) hc_mix(const float* y, const float* g, float* x) {
    int t = blockIdx.y;
    {
        int c = blockIdx.x * 256 + threadIdx.x;
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < HC; k++) {
            size_t o = (size_t)t * HCW + k * H + c;
            s += y[o] * sigm(g[o]);
        }
        x[(size_t)t * H + c] = s * (1.f / HC);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// PLE (before layer 1's mixer). The n-gram embedding e [n][H] (gathered on the host) gives the key and the value
// kv [n][HCW + H] (one product: [ple_key; ple_value]); per stream s: gate = sigmoid(ssqrt(<rms(k_s) wk_s, rms(h_s) wq_s> / sqrt(H))), gv_s =
// gate v, gn_s = rms(gv_s) wc_s (the conv's input). ssqrt: sign(x) sqrt(max(|x|, 1e-6)). One block per token.
#define PKV (HCW + H)
extern "C" __global__ void __launch_bounds__(256) ple_gate(const float* kv, const float* h,
                                                           const float* wk, const float* wq, const float* wc,
                                                           float* gv, float* gn) {
    __shared__ float sh[32];
    int t = blockIdx.x;
    float vv[HPT];
#pragma unroll
    for (int i = 0; i < HPT; i++) vv[i] = kv[(size_t)t * PKV + HCW + threadIdx.x + 256 * i];
    for (int s = 0; s < HC; s++) {
        float kk[HPT], hh[HPT], sk = 0.f, sq = 0.f;
#pragma unroll
        for (int i = 0; i < HPT; i++) {
            size_t o = (size_t)t * HCW + s * H + threadIdx.x + 256 * i;
            kk[i] = kv[(size_t)t * PKV + s * H + threadIdx.x + 256 * i];
            hh[i] = h[o];
            sk += kk[i] * kk[i];
            sq += hh[i] * hh[i];
        }
        float rk = rsqrtf(block_sum(sk, sh) / H + EPS), rq = rsqrtf(block_sum(sq, sh) / H + EPS), d = 0.f;
#pragma unroll
        for (int i = 0; i < HPT; i++) {
            int c = s * H + threadIdx.x + 256 * i;
            d += (wk[c] * (kk[i] * rk)) * (wq[c] * (hh[i] * rq));
        }
        float g = block_sum(d, sh) / sqrtf((float)H);
        float m = sqrtf(fmaxf(fabsf(g), 1e-6f));
        float gate = sigm(g > 0.f ? m : g < 0.f ? -m : 0.f), sg = 0.f;
#pragma unroll
        for (int i = 0; i < HPT; i++) sg += (gate * vv[i]) * (gate * vv[i]);
        float rg = rsqrtf(block_sum(sg, sh) / H + EPS);
#pragma unroll
        for (int i = 0; i < HPT; i++) {
            int c = s * H + threadIdx.x + 256 * i;
            size_t o = (size_t)t * HCW + c;
            gv[o] = gate * vv[i];
            gn[o] = wc[c] * ((gate * vv[i]) * rg);
        }
    }
}

// h += gv + silu(the depthwise causal conv of gn over the slot's positions: taps w [HCW][PLE_K], dilation PLE_DIL).
// Inputs before the step come from the slot's ring [slot][PLE_CR][HCW] (ple_keep writes it afterwards). grid
// (HCW / 256, n), 256 threads.
extern "C" __global__ void __launch_bounds__(256) ple_conv(const float* gn, const float* gv, const float* w,
                                                           const float* ring, float* h, const int* tok_slot,
                                                           const int* tok_pos) {
    int t = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x, slot = tok_slot[t], pos = tok_pos[t];
    float y = 0.f;
#pragma unroll
    for (int j = 0; j < PLE_K; j++) {
        int back = (PLE_K - 1 - j) * PLE_DIL, q = pos - back, tt = t - back;
        float x = 0.f;
        if (q >= 0) {
            if (tt >= 0 && tok_slot[tt] == slot) x = gn[(size_t)tt * HCW + c];  // the same segment
            else x = ring[((size_t)slot * PLE_CR + (q & (PLE_CR - 1))) * HCW + c];
        }
        y += w[c * PLE_K + j] * x;
    }
    size_t o = (size_t)t * HCW + c;
    h[o] += gv[o] + silu(y);
}

// The ring: gn of each segment's last PLE_CR tokens at their positions (after ple_conv has read it). grid
// (HCW / 256, segments), 256 threads.
extern "C" __global__ void __launch_bounds__(256) ple_keep(const float* gn, float* ring, const int* seg_start,
                                                           const int* seg_len, const int* seg_slot,
                                                           const int* seg_pos0) {
    int sg = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    int t0 = seg_start[sg], len = seg_len[sg], slot = seg_slot[sg], p0 = seg_pos0[sg];
    for (int i = max(0, len - PLE_CR); i < len; i++)
        ring[((size_t)slot * PLE_CR + ((p0 + i) & (PLE_CR - 1))) * HCW + c] = gn[(size_t)(t0 + i) * HCW + c];
}

// ---------------------------------------------------------------------------------------------------------------
// MoE routing. router: logits l[t][e] = x[t] . w[e] (f32 [NE][H]); grid (NE / warps, n): a warp per expert.
extern "C" __global__ void __launch_bounds__(256) router(const float* x, const float* w, float* l) {
    __shared__ __align__(16) float xs[H];
    int t = blockIdx.y;
    for (int c = threadIdx.x; c < H / 4; c += blockDim.x) ((float4*)xs)[c] = ((const float4*)(x + (size_t)t * H))[c];
    __syncthreads();
    int e = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    const float4* wr = (const float4*)(w + (size_t)e * H);
    float s = 0.f;
    for (int i = lane; i < H / 4; i += 32) {
        float4 a = __ldg(wr + i), b = ((const float4*)xs)[i];
        s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    s = warp_sum(s);
    if (lane == 0) l[(size_t)t * NE + e] = s;
}

// Prompt routing: a warp reuses each float4 across 8 tokens or 4 experts. Keep the decode
// kernel's lane ownership, float4 expression and reduction order, including for the last tile.
extern "C" __global__ void __launch_bounds__(128) router_tile(const float* __restrict__ x,
                                                               const float* __restrict__ w, float* l, int n) {
    constexpr int T = 8, E = 4;
    int t0 = blockIdx.y * T, e0 = (blockIdx.x * 4 + threadIdx.x / 32) * E, lane = threadIdx.x % 32;
    float acc[T][E] = {};
#pragma unroll 1
    for (int i = lane; i < H / 4; i += 32) {
        float4 a[E];
#pragma unroll
        for (int e = 0; e < E; e++) a[e] = ((const float4*)w)[(e0 + e) * (H / 4) + i];
#pragma unroll
        for (int t = 0; t < T; t++) {
            float4 b = ((const float4*)x)[min(t0 + t, n - 1) * (H / 4) + i];
#pragma unroll
            for (int e = 0; e < E; e++)
                acc[t][e] += a[e].x * b.x + a[e].y * b.y + a[e].z * b.z + a[e].w * b.w;
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
#pragma unroll
        for (int e = 0; e < E; e++) {
            float s = warp_sum(acc[t][e]);
            if (lane == 0 && t0 + t < n) l[(t0 + t) * NE + e0 + e] = s;
        }
    }
}

// The softmax of a token's router logits, its TOPK most probable experts (ties: the lower index) and their
// weights: idx, wt [n][TOPK]. One block of NE threads per token.
extern "C" __global__ void __launch_bounds__(NE) topk(const float* l, int* idx, float* wt) {
    __shared__ float sh[32];
    __shared__ unsigned long long best[NE / 32];
    __shared__ int sel[TOPK];
    __shared__ float selp[TOPK];
    int t = blockIdx.x, e = threadIdx.x, lane = e % 32, w = e / 32;
    float v = l[(size_t)t * NE + e];
    float m = warp_max(v);
    if (lane == 0) sh[w] = m;
    __syncthreads();
    m = sh[0];
    for (int i = 1; i < NE / 32; i++) m = fmaxf(m, sh[i]);
    __syncthreads();
    float p = expf(v - m);
    p = p / block_sum(p, sh);
    unsigned long long key = ((unsigned long long)ordered(p) << 32) | (unsigned)(~e);
    for (int k = 0; k < TOPK; k++) {
        unsigned long long b = key;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            unsigned long long x = __shfl_xor_sync(0xffffffff, b, o);
            b = x > b ? x : b;
        }
        if (lane == 0) best[w] = b;
        __syncthreads();
        if (e == 0) {
            unsigned long long bb = best[0];
            for (int i = 1; i < NE / 32; i++) bb = best[i] > bb ? best[i] : bb;
            sel[k] = (int)(~(unsigned)bb);
        }
        __syncthreads();
        if (sel[k] == e) {
            selp[k] = p;
            key = 0;
        }
        __syncthreads();
    }
    if (e < TOPK) {
        float s = 0.f;
        // Eq. 4 (token alpha): normalizing by mass16 then scaling by mass16/mass8 cancels mass16.
        for (int k = 0; k < TRAIN_TOPK; k++) s += selp[k];
        idx[t * TOPK + e] = sel[e];
        wt[t * TOPK + e] = selp[e] / s;
    }
}

// The step's (token, k) pairs grouped by expert: each expert's pairs take consecutive slots in tiles of 8 (padding
// slots: pair -1), its tiles in items of at most GT8 tiles. Out: slot[pair], pair[slot], the items (expert, first
// tile, tiles), their count ni[0] and the tiles' count ni[1]. One block of 1024 threads over n * TOPK pairs.
#define GT8 8
extern "C" __global__ void __launch_bounds__(1024) moe_plan(const int* idx, int n, int* slot, int* pair, int* iexp,
                                                            int* it0, int* itn, int* ni) {
    __shared__ int cnt[NE], tile0[NE], fill[NE], item0[NE];
    int np = n * TOPK, tid = threadIdx.x;
    for (int e = tid; e < NE; e += 1024) cnt[e] = fill[e] = 0;
    __syncthreads();
    for (int p = tid; p < np; p += 1024) atomicAdd(&cnt[idx[p]], 1);
    __syncthreads();
    if (tid == 0) {
        int tt = 0, it = 0;
        for (int e = 0; e < NE; e++) {
            int nt = (cnt[e] + 7) / 8;
            tile0[e] = tt;
            item0[e] = it;
            tt += nt;
            it += (nt + GT8 - 1) / GT8;
        }
        ni[0] = it;
        ni[1] = tt;
    }
    __syncthreads();
    for (int p = tid; p < np; p += 1024) {
        int e = idx[p], s = tile0[e] * 8 + atomicAdd(&fill[e], 1);
        slot[p] = s;
        pair[s] = p;
    }
    for (int e = tid; e < NE; e += 1024) {
        int nt = (cnt[e] + 7) / 8;
        for (int s = tile0[e] * 8 + cnt[e]; s < (tile0[e] + nt) * 8; s++) pair[s] = -1;
        for (int i = 0; i * GT8 < nt; i++) {
            iexp[item0[e] + i] = e;
            it0[item0[e] + i] = tile0[e] + i * GT8;
            itn[item0[e] + i] = min(GT8, nt - i * GT8);
        }
    }
}

// The slots' inputs as f16 B fragments in tiles of 8 slots: out[tile][K / 16][32] (lane (g, q): slot 8 tile + g at
// columns 16 kt + 2q, +1, +8, +9); padding slots zero. A slot's row: x[pair / TOPK] (by_slot 0: the token's input,
// stride K) or x[slot] (by_slot 1: the act of the slot). grid (most tiles), 256 threads; tiles past ni[1] return.
extern "C" __global__ void __launch_bounds__(256) grp_pack(const float* x, int K, int by_slot, const int* pair,
                                                           const int* ni, uint2* out) {
    int tile = blockIdx.x;
    if (tile >= ni[1]) return;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, q = lane & 3, s = tile * 8 + g, p = pair[s];
    const float* xr = p < 0 ? nullptr : x + (size_t)(by_slot ? s : p / TOPK) * K;
    for (int kt = warp; kt < K / 16; kt += 8) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        if (xr) {
            float2 a = *(const float2*)(xr + kt * 16 + 2 * q), b = *(const float2*)(xr + kt * 16 + 2 * q + 8);
            v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y;
        }
        out[((size_t)tile * (K / 16) + kt) * 32 + lane] = make_uint2(pack_h2(v[0], v[1]), pack_h2(v[2], v[3]));
    }
}

// Q4_K (a GGUF's): blocks of 256 values in 144 bytes: f16 d, f16 dmin, 12 bytes of the 8 sub-blocks' 6-bit scales
// and mins, then 128 bytes of 4-bit codes (byte 32 c + i: value 64 c + i in its low nibble, value 64 c + 32 + i in
// its high one); value = d sc[j] q - dmin m[j] in sub-block j (of 32 values).
#define Q4K 144
__device__ __forceinline__ void q4k_sm(const uint8_t* s, int j, int& sc, int& m) {
    if (j < 4) {
        sc = s[j] & 63;
        m = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

// The grouped expert products on the tensor cores: block (row block, item) of 4 warps, warp w a tile of 16 rows of
// expert iexp[item] (rows row0(w) ..) against the item's tiles of 8 slots (B fragments from grp_pack), K in Q4_K
// blocks of 256 staged in shared memory (cp.async, two stages); a lane dequantizes its A fragment's 8 values per k16
// to f16. acc[j][4]: the C fragments of token tile j.
#define GRP_W 4
template <int K, bool IQ3>
__device__ __forceinline__ void grp_q4k_mm(const uint8_t* __restrict__ W, int rows_e, int e, const int* rows0,
                                           const uint2* __restrict__ xp, int t0, int tn, float (&acc)[GT8][4]) {
    constexpr int NSB = K / 256, NKT16 = K / 16;
    __shared__ __align__(16) uint8_t ws[2][GRP_W * 16][Q4K];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int j = 0; j < GT8; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    // stage superblock sb of the block's 64 rows: 64 x 9 chunks of 16 bytes
    auto stage = [&](int b, int sb) {
        for (int c = threadIdx.x; c < GRP_W * 16 * (Q4K / 16); c += 32 * GRP_W) {
            int r = c / (Q4K / 16), o = c % (Q4K / 16), row = rows0[r / 16] + r % 16;
            cp_async16(&ws[b][r][16 * o], W + (((size_t)e * rows_e + row) * NSB + sb) * Q4K + 16 * o);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    stage(0, 0);
    for (int sb = 0; sb < NSB; sb++) {
        int b = sb & 1;
        if (sb + 1 < NSB) {
            stage(b ^ 1, sb + 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        // this lane's rows g, g + 8 of the warp's tile: scales and mins of the 8 sub-blocks
        const uint8_t* ra = ws[b][warp * 16 + g];
        const uint8_t* rb = ws[b][warp * 16 + g + 8];
        float da = __half2float(*(const __half*)ra), ma = __half2float(*(const __half*)(ra + 2));
        float db = __half2float(*(const __half*)rb), mb = __half2float(*(const __half*)(rb + 2));
#pragma unroll
        for (int jj = 0; jj < 8; jj++) {
            int sa, na, sbb, nb;
            if (IQ3) {
                sa = 2 * ra[2 + jj]; na = 15 * ra[2 + jj]; ma = da;
                sbb = 2 * rb[2 + jj]; nb = 15 * rb[2 + jj]; mb = db;
            } else {
                q4k_sm(ra + 4, jj, sa, na);
                q4k_sm(rb + 4, jj, sbb, nb);
            }
            float A0 = da * sa, B0 = ma * na, A1 = db * sbb, B1 = mb * nb;
#pragma unroll
            for (int h2 = 0; h2 < 2; h2++) {
                int kk = 2 * jj + h2;  // k16 step in the superblock
                int off = 16 + 32 * (jj / 2) + 16 * h2 + 2 * q, sh = (jj & 1) * 4;
                uint32_t a01 = *(const uint16_t*)(ra + off), a89 = *(const uint16_t*)(ra + off + 8);
                uint32_t b01 = *(const uint16_t*)(rb + off), b89 = *(const uint16_t*)(rb + off + 8);
                auto v = [&](uint32_t w2, int i, float A, float B) { return A * (float)((w2 >> (8 * i + sh)) & 15) - B; };
                uint4 af = make_uint4(pack_h2(v(a01, 0, A0, B0), v(a01, 1, A0, B0)),
                                      pack_h2(v(b01, 0, A1, B1), v(b01, 1, A1, B1)),
                                      pack_h2(v(a89, 0, A0, B0), v(a89, 1, A0, B0)),
                                      pack_h2(v(b89, 0, A1, B1), v(b89, 1, A1, B1)));
                const uint2* xk = xp + ((size_t)t0 * NKT16 + sb * 16 + kk) * 32 + lane;
#pragma unroll
                for (int j = 0; j < GT8; j++) {
                    if (j < tn) {
                        uint2 bf = __ldg(xk + (size_t)j * NKT16 * 32);
                        mma_f16(acc[j], af, bf.x, bf.y);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Gate and up of the experts with SwiGLU: block (64 units, item), warp w units u0 + 16 w (its gate rows, then its
// up rows); act[slot][FF] = silu(gate) up. wg, wu: Q4_K rows [NE][FF][H]. grid (FF / 64, most items), 128 threads.
template<bool IQ3>
__device__ __forceinline__ void grp_up_q4k_impl(const uint8_t* wg, const uint8_t* wu,
                                                                    const uint2* xp, const int* iexp, const int* it0,
                                                                    const int* itn, const int* ni, float* act) {
    int item = blockIdx.y;
    if (item >= ni[0]) return;
    int e = iexp[item], t0 = it0[item], tn = itn[item], u0 = blockIdx.x * 64;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, q = lane & 3;
    __shared__ int rows0[GRP_W];
    if (threadIdx.x < GRP_W) rows0[threadIdx.x] = u0 + 16 * threadIdx.x;
    __syncthreads();
    float accg[GT8][4], accu[GT8][4];
    grp_q4k_mm<H, IQ3>(wg, FF, e, rows0, xp, t0, tn, accg);
    grp_q4k_mm<H, IQ3>(wu, FF, e, rows0, xp, t0, tn, accu);
#pragma unroll
    for (int j = 0; j < GT8; j++) {
        if (j >= tn) break;
#pragma unroll
        for (int z = 0; z < 4; z++) {
            int u = u0 + warp * 16 + g + 8 * (z >> 1), s = (t0 + j) * 8 + 2 * q + (z & 1);
            float gv = accg[j][z];
            act[(size_t)s * FF + u] = gv * sigm(gv) * accu[j][z];
        }
    }
}

extern "C" __global__ void __launch_bounds__(32 * GRP_W) grp_up_q4k(const uint8_t* wg, const uint8_t* wu,
                                                                    const uint2* xp, const int* iexp, const int* it0,
                                                                    const int* itn, const int* ni, float* act) {
    grp_up_q4k_impl<false>(wg, wu, xp, iexp, it0, itn, ni, act);
}

extern "C" __global__ void __launch_bounds__(32 * GRP_W) grp_up_iq3(const uint8_t* wg, const uint8_t* wu,
                                                                    const uint2* xp, const int* iexp, const int* it0,
                                                                    const int* itn, const int* ni, float* act) {
    grp_up_q4k_impl<true>(wg, wu, xp, iexp, it0, itn, ni, act);
}


// The down products: y[slot][H] = W2[e] . act[slot] (Q4_K rows [NE][H][FF]): block (64 rows, item), warp w rows
// r0 + 16 w. grid (H / 64, most items), 128 threads.
template<bool IQ3>
__device__ __forceinline__ void grp_down_q4k_impl(const uint8_t* wd, const uint2* xp,
                                                                      const int* iexp, const int* it0,
                                                                      const int* itn, const int* ni, float* y) {
    int item = blockIdx.y;
    if (item >= ni[0]) return;
    int e = iexp[item], t0 = it0[item], tn = itn[item];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, q = lane & 3;
    __shared__ int rows0[GRP_W];
    if (threadIdx.x < GRP_W) rows0[threadIdx.x] = blockIdx.x * 64 + 16 * threadIdx.x;
    __syncthreads();
    float acc[GT8][4];
    grp_q4k_mm<FF, IQ3>(wd, H, e, rows0, xp, t0, tn, acc);
#pragma unroll
    for (int j = 0; j < GT8; j++) {
        if (j >= tn) break;
#pragma unroll
        for (int z = 0; z < 4; z++) {
            int row = blockIdx.x * 64 + warp * 16 + g + 8 * (z >> 1), s = (t0 + j) * 8 + 2 * q + (z & 1);
            y[(size_t)s * H + row] = acc[j][z];
        }
    }
}

extern "C" __global__ void __launch_bounds__(32 * GRP_W) grp_down_q4k(const uint8_t* wd, const uint2* xp,
                                                                      const int* iexp, const int* it0,
                                                                      const int* itn, const int* ni, float* y) {
    grp_down_q4k_impl<false>(wd, xp, iexp, it0, itn, ni, y);
}

extern "C" __global__ void __launch_bounds__(32 * GRP_W) grp_down_iq3(const uint8_t* wd, const uint2* xp,
                                                                      const int* iexp, const int* it0,
                                                                      const int* itn, const int* ni, float* y) {
    grp_down_q4k_impl<true>(wd, xp, iexp, it0, itn, ni, y);
}


// The shared expert's SwiGLU: gu [n][2 FF] (gate, then up) -> a [n][FF]
extern "C" __global__ void swiglu(const float* gu, float* a, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * FF; i += gridDim.x * blockDim.x) {
        int t = i / FF, u = i % FF;
        float g = gu[(size_t)t * 2 * FF + u];
        a[i] = g * sigm(g) * gu[(size_t)t * 2 * FF + FF + u];
    }
}

// The MoE's output: out[t] = sum over k of wt[t][k] y[slot[t][k]] (in k order) + sigmoid(x[t] . wsg) sh[t] (the
// shared expert, its gate wsg f32 [H]). One block of 256 threads per token.
extern "C" __global__ void __launch_bounds__(256) moe_sum(const float* y, const int* slot, const float* wt,
                                                          const float* sh_out, const float* x, const float* wsg,
                                                          float* out) {
    __shared__ float sh[32];
    int t = blockIdx.x;
    float d = 0.f;
    for (int c = threadIdx.x; c < H; c += 256) d += x[(size_t)t * H + c] * wsg[c];
    float sg = sigm(block_sum(d, sh));
    for (int c = threadIdx.x; c < H; c += 256) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; k++) s += wt[t * TOPK + k] * y[(size_t)slot[t * TOPK + k] * H + c];
        out[(size_t)t * H + c] = s + sg * sh_out[(size_t)t * H + c];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Attention: q, k, v of every token from the in-projection [n][ATTN_IN] (q_proj per head [q; gate], then k_proj, v_proj)
// as Qwen3.5's (kernels/qwen.cu attn_prep, the same code): warps 0..NH-1 query head w (RMSNorm, RoPE on ROT dims, times
// qscale) -> q [t][NH][HD], its sigmoid gate -> out [t][MIX]; then the key heads (norm, RoPE) and the value heads into
// the cache.
#define PREP_WARPS (NH + 2 * NKV)
static_assert(HD == 256 && ROT == 64, "attn_prep's lanes assume head dim 256 and 64 rotary dims");
extern "C" __global__ void __launch_bounds__(32 * PREP_WARPS)
    attn_prep(const float* part, int splits, int n, const float* q_norm, const float* k_norm, const float* inv_freq,
              float qscale, float* q, float* out, int8_t* kc, int8_t* vc, float* ks, float* vs, const int* tok_slot,
              const int* tok_pos, int cap) {
    int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31, pos = tok_pos[t];
    int col;
    const float* nw;
    if (w < NH) { col = w * 2 * HD; nw = q_norm; }
    else if (w < NH + NKV) { col = QG_ROWS + (w - NH) * HD; nw = k_norm; }
    else { col = QG_ROWS + NKV * HD + (w - NH - NKV) * HD; nw = nullptr; }
    float v[HD / 32], gl[HD / 32];
#pragma unroll
    for (int j = 0; j < HD / 32; j++) v[j] = gl[j] = 0.f;
    for (int sp = 0; sp < splits; sp++) {
        const float* p = part + ((size_t)sp * n + t) * ATTN_IN + col + lane;
#pragma unroll
        for (int j = 0; j < HD / 32; j++) v[j] += p[32 * j];
        if (w < NH)
#pragma unroll
            for (int j = 0; j < HD / 32; j++) gl[j] += p[HD + 32 * j];
    }
    if (nw) {
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < HD / 32; j++) ss += v[j] * v[j];
        float r = rsqrtf(warp_sum(ss) / HD + EPS);
#pragma unroll
        for (int j = 0; j < HD / 32; j++) v[j] = nw[lane + 32 * j] * (v[j] * r);
        float sn, cs;
        sincosf((float)pos * inv_freq[lane], &sn, &cs);
        float a = v[0], b = v[1];
        v[0] = a * cs - b * sn;
        v[1] = b * cs + a * sn;
    }
    if (w < NH) {
        float* qo = q + ((size_t)t * NH + w) * HD;
        float* go = out + (size_t)t * MIX + w * HD;
#pragma unroll
        for (int j = 0; j < HD / 32; j++) {
            qo[lane + 32 * j] = v[j] * qscale;
            go[lane + 32 * j] = 1.f / (1.f + expf(-gl[j]));
        }
    } else {
        kv_store(v, w < NH + NKV, kc, vc, ks, vs, lane, tok_slot[t], (w - NH) % NKV, pos, cap);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The output rows: y[j] = x[rows[j]] ([n_out][ld] of [n][ld]); clears the argmax keys. grid n_out.
extern "C" __global__ void gather_rows(const float* x, int ld, const int* rows, float* y, unsigned long long* keys) {
    int j = blockIdx.x;
    if (threadIdx.x == 0) keys[j] = 0;
    for (int c = threadIdx.x; c < ld; c += blockDim.x) y[(size_t)j * ld + c] = x[(size_t)rows[j] * ld + c];
}

// The argmax key of each logits row (ordered logit << 32 | ~index, as the sampler expects): grid (n_out, LK_BLOCKS)
#define LK_BLOCKS 97
extern "C" __global__ void __launch_bounds__(256) logit_keys(const float* logits, unsigned long long* keys) {
    __shared__ unsigned long long best[8];
    int j = blockIdx.x;
    const float* L = logits + (size_t)j * VOCAB;
    unsigned long long k = 0;
    for (int v = blockIdx.y * 256 + threadIdx.x; v < VOCAB; v += LK_BLOCKS * 256) {
        unsigned long long kv = ((unsigned long long)ordered(L[v]) << 32) | (unsigned)(~v);
        k = kv > k ? kv : k;
    }
#pragma unroll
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

// ---------------------------------------------------------------------------------------------------------------
// MTP input: en[t] = enorm e[t] / rms(e[t]); per stream s, hn[t][s] = hnorm_s h_s / rms(h_s), h the residual
// streams of row rows[t] of src ([*][HCW]). eh_proj's two halves take them (its output: E en + Hh hn_s per stream).
// One block per token.
extern "C" __global__ void __launch_bounds__(256) mtp_in(const float* e, const float* src, const int* rows,
                                                         const float* enorm, const float* hnorm, float* en,
                                                         float* hn) {
    __shared__ float sh[32];
    int t = blockIdx.x;
    float ev[HPT], se = 0.f;
#pragma unroll
    for (int i = 0; i < HPT; i++) {
        ev[i] = e[(size_t)t * H + threadIdx.x + 256 * i];
        se += ev[i] * ev[i];
    }
    float re = rsqrtf(block_sum(se, sh) / H + EPS);
#pragma unroll
    for (int i = 0; i < HPT; i++) {
        int c = threadIdx.x + 256 * i;
        en[(size_t)t * H + c] = enorm[c] * (ev[i] * re);
    }
    const float* hr = src + (size_t)rows[t] * HCW;
    for (int s = 0; s < HC; s++) {
        float hv[HPT], ss = 0.f;
#pragma unroll
        for (int i = 0; i < HPT; i++) {
            hv[i] = hr[s * H + threadIdx.x + 256 * i];
            ss += hv[i] * hv[i];
        }
        float rh = rsqrtf(block_sum(ss, sh) / H + EPS);
#pragma unroll
        for (int i = 0; i < HPT; i++) {
            int c = threadIdx.x + 256 * i;
            hn[(size_t)t * HCW + s * H + c] = hnorm[s * H + c] * (hv[i] * rh);
        }
    }
}

// x[t][s] += e[t] for every stream (grid n, 256 threads)
extern "C" __global__ void __launch_bounds__(256) bcast_add(float* x, const float* e) {
    int t = blockIdx.x;
    for (int c = threadIdx.x; c < H; c += 256) {
        float v = e[(size_t)t * H + c];
#pragma unroll
        for (int s = 0; s < HC; s++) x[(size_t)t * HCW + s * H + c] += v;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// QSA's indexer (per attention layer). Its product iq [n][QI] (q of QSA_H heads, then the raw key) gives per token the
// queries qi [n][QSA_H][QSA_D] (RMSNorm, RoPE at the token's position) and per complete group of 4 positions its pooled
// key: RMSNorm of the mean of the 4 raw keys, RoPE at the group's first position, kept as f16 per slot and group
// (pk: [slot][capg][QSA_D]). Raw keys of a slot's last positions wait in a ring [slot][QSA_RING][QSA_D] for their group.
#define QSA_H 4
#define QSA_D 128
#define QI (QSA_H * QSA_D + QSA_D)
#define QSA_RING 32
#define QSA_SELW_MAX 4096  // words of a token's selection at most: 524288 positions of context
static_assert(ROT == 64, "the indexer's RoPE: 64 dims, lanes 0..31 pair d with d + 32");

// RMSNorm (w) and RoPE (inv_freq, position pos) of a head of QSA_D values held 4 a lane (lane + 32 j)
__device__ __forceinline__ void qsa_norm_rope(float (&v)[4], const float* w, const float* inv_freq, int pos) {
    int lane = threadIdx.x % 32;
    float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    float r = rsqrtf(warp_sum(ss) / QSA_D + EPS);
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = w[lane + 32 * j] * (v[j] * r);
    float sn, cs;
    sincosf((float)pos * inv_freq[lane], &sn, &cs);
    float a = v[0], b = v[1];
    v[0] = a * cs - b * sn;
    v[1] = b * cs + a * sn;
}

// grid n, QSA_H warps: warp h the query head h of token t
extern "C" __global__ void __launch_bounds__(32 * QSA_H) qsa_q(const float* iq, const float* qnorm,
                                                               const float* inv_freq, const int* tok_pos, float* qi) {
    int t = blockIdx.x, h = threadIdx.x / 32, lane = threadIdx.x % 32;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = iq[(size_t)t * QI + h * QSA_D + lane + 32 * j];
    qsa_norm_rope(v, qnorm, inv_freq, tok_pos[t]);
#pragma unroll
    for (int j = 0; j < 4; j++) qi[((size_t)t * QSA_H + h) * QSA_D + lane + 32 * j] = v[j];
}

// The pooled key of each group a token completes (position % 4 == 3): its members' raw keys from the step (the same
// segment) or the ring. grid n, 32 threads.
extern "C" __global__ void __launch_bounds__(32) qsa_pool(const float* iq, const float* ring, const float* knorm,
                                                          const float* inv_freq, const int* tok_slot,
                                                          const int* tok_pos, int capg, __half* pk) {
    int t = blockIdx.x, lane = threadIdx.x, pos = tok_pos[t], slot = tok_slot[t];
    if (pos % 4 != 3) return;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int m = 0; m < 4; m++) {
        int q = pos - 3 + m, tt = t - (3 - m);
        const float* src = tt >= 0 && tok_slot[tt] == slot ? iq + (size_t)tt * QI + QSA_H * QSA_D
                                                           : ring + ((size_t)slot * QSA_RING + (q & (QSA_RING - 1))) * QSA_D;
#pragma unroll
        for (int j = 0; j < 4; j++) v[j] += src[lane + 32 * j];
    }
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] *= 0.25f;
    qsa_norm_rope(v, knorm, inv_freq, pos - 3);
    __half* o = pk + ((size_t)slot * capg + pos / 4) * QSA_D;
#pragma unroll
    for (int j = 0; j < 4; j++) o[lane + 32 * j] = __float2half_rn(v[j]);
}

// The raw keys of each segment's last QSA_RING tokens into the ring (after qsa_pool). grid segments, QSA_D threads.
extern "C" __global__ void __launch_bounds__(QSA_D) qsa_keep(const float* iq, float* ring, const int* seg_start,
                                                          const int* seg_len, const int* seg_slot,
                                                          const int* seg_pos0) {
    int sg = blockIdx.x, c = threadIdx.x;
    int t0 = seg_start[sg], len = seg_len[sg], slot = seg_slot[sg], p0 = seg_pos0[sg];
    for (int i = max(0, len - QSA_RING); i < len; i++)
        ring[((size_t)slot * QSA_RING + ((p0 + i) & (QSA_RING - 1))) * QSA_D + c] = iq[(size_t)(t0 + i) * QI + QSA_H * QSA_D + c];
}

// Scores of the complete groups g < C = (pos + 1) / 4 for tokens t0 .. t0 + nt with C > SEL_GROUPS:
// sc[t - t0][g] = sum over heads of relu(qi[t][h] . pk[g]) / sqrt(QSA_D). grid (blocks, nt), 256 threads: a warp per
// group at a time, lane holding 4 dims of each head's query.
extern "C" __global__ void __launch_bounds__(256) qsa_score(const float* qi, const __half* pk, const int* tok_slot,
                                                            const int* tok_pos, int t0, int capg, int scw,
                                                            float* sc) {
    int tt = blockIdx.y, t = t0 + tt, C = (tok_pos[t] + 1) / 4;
    if (C <= SEL_GROUPS) return;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float q[QSA_H][4];
#pragma unroll
    for (int h = 0; h < QSA_H; h++)
#pragma unroll
        for (int j = 0; j < 4; j++) q[h][j] = qi[((size_t)t * QSA_H + h) * QSA_D + 4 * lane + j];
    const __half* kb = pk + (size_t)tok_slot[t] * capg * QSA_D;
    float* o = sc + (size_t)tt * scw;
    for (int g = blockIdx.x * 8 + warp; g < C; g += gridDim.x * 8) {
        uint2 u = *(const uint2*)(kb + (size_t)g * QSA_D + 4 * lane);
        float2 a = __half22float2(*(__half2*)&u.x), b = __half22float2(*(__half2*)&u.y);
        float d[QSA_H];
#pragma unroll
        for (int h = 0; h < QSA_H; h++) d[h] = q[h][0] * a.x + q[h][1] * a.y + q[h][2] * b.x + q[h][3] * b.y;
#pragma unroll
        for (int o2 = 16; o2 > 0; o2 >>= 1)
#pragma unroll
            for (int h = 0; h < QSA_H; h++) d[h] += __shfl_xor_sync(0xffffffff, d[h], o2);
        if (lane == 0) {
            float sum = 0.f;
#pragma unroll
            for (int h = 0; h < QSA_H; h++) sum += fmaxf(d[h], 0.f);
            o[g] = sum * rsqrtf((float)QSA_D);
        }
    }
}

// The SEL_GROUPS best groups of each such token (ties: the lower group) as bits of its row of sel [t][selw], by a
// radix select over the scores' bits (scores >= 0: their bits order as they do). grid nt, 1024 threads.
extern "C" __global__ void __launch_bounds__(1024) qsa_select(const float* sc, const int* tok_pos, int t0, int scw,
                                                              int selw, unsigned* sel) {
    __shared__ unsigned hist[256], bits[QSA_SELW_MAX];
    __shared__ unsigned prefix, want, take_eq;
    __shared__ int scan[1024 / 32 + 1];
    int tt = blockIdx.x, t = t0 + tt, C = (tok_pos[t] + 1) / 4, tid = threadIdx.x;
    if (C <= SEL_GROUPS) return;
    const unsigned* key = (const unsigned*)(sc + (size_t)tt * scw);
    if (tid == 0) prefix = 0, want = SEL_GROUPS;
    for (int w = tid; w < selw; w += 1024) bits[w] = 0;
    // 4 passes of 8 bits from the top: the digit where the count above reaches `want`
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += 1024) hist[i] = 0;
        __syncthreads();
        unsigned hi_mask = shift == 24 ? 0u : 0xFFFFFFFFu << (shift + 8);
        for (int g = tid; g < C; g += 1024) {
            unsigned k = key[g];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned acc = 0;
            int d = 255;
            for (; d > 0; d--) {
                if (acc + hist[d] >= want) break;
                acc += hist[d];
            }
            prefix |= (unsigned)d << shift;
            want -= acc;
        }
        __syncthreads();
    }
    // prefix: the threshold key; want: how many equal to it are taken (the lowest groups)
    if (tid == 0) take_eq = want;
    __syncthreads();
    unsigned T = prefix;
    int lane = tid % 32, warp = tid / 32;
    unsigned base = 0;  // equal keys before this chunk
    for (int g0 = 0; g0 < C; g0 += 1024) {
        int g = g0 + tid;
        unsigned k = g < C ? key[g] : 0;
        bool gt = g < C && k > T, eq = g < C && k == T;
        unsigned m = __ballot_sync(0xffffffff, eq);
        if (lane == 0) scan[warp] = __popc(m);
        __syncthreads();
        if (tid == 0) {
            int a = 0;
            for (int w = 0; w < 32; w++) {
                int c = scan[w];
                scan[w] = a;
                a += c;
            }
            scan[32] = a;
        }
        __syncthreads();
        unsigned rank = base + scan[warp] + __popc(m & ((1u << lane) - 1));
        if (gt || (eq && rank < take_eq)) atomicOr(&bits[g >> 5], 1u << (g & 31));
        base += scan[32];
        __syncthreads();
    }
    for (int w = tid; w < selw; w += 1024) sel[(size_t)t * selw + w] = bits[w];
}

// ---------------------------------------------------------------------------------------------------------------
// MoE of small steps (decode): every (token, k) pair reads its expert's rows itself (no grouping), Q4_K dot products
// on the CUDA cores. A lane takes 32 code bytes of a superblock (sb, part = lane / 4, lane % 4 for K = 2048): values
// 64 part + i (low nibbles, sub-block 2 part) and 64 part + 32 + i (high, 2 part + 1) of the superblock, i < 32; the
// input in shared memory transposed (xt[i][lane]) so a warp's lanes read consecutive words.

// One lane's part of a Q4_K row's dot: codes q (32 bytes), the superblock's header hdr (d, dmin, 12 scale bytes), its
// sub-blocks j0 = 2 part, j0 + 1; xl, xh: the lane's inputs (stride `st` floats), sl, shh: their sums.
template<bool IQ3>
__device__ __forceinline__ float q4k_lane_dot(const uint4 (&q)[2], const uint8_t* hdr, int part, const float* xl,
                                              const float* xh, int st, float sl, float shh) {
    float dl = 0.f, dh = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) {
        uint32_t word = w < 4 ? (&q[0].x)[w] : (&q[1].x)[w - 4];
#pragma unroll
        for (int b = 0; b < 4; b++) {
            int i = 4 * w + b;
            uint32_t byte = (word >> (8 * b)) & 255;
            dl += (float)(byte & 15) * xl[i * st];
            dh += (float)(byte >> 4) * xh[i * st];
        }
    }
    if (IQ3) {
        float d = __half2float(*(const __half*)hdr);
        return d * (hdr[2 + 2 * part] * (2.f * dl - 15.f * sl) + hdr[3 + 2 * part] * (2.f * dh - 15.f * shh));
    }
    int s0, m0, s1, m1;
    q4k_sm(hdr + 4, 2 * part, s0, m0);
    q4k_sm(hdr + 4, 2 * part + 1, s1, m1);
    float d = __half2float(*(const __half*)hdr), dmin = __half2float(*(const __half*)(hdr + 2));
    return d * (s0 * dl + s1 * dh) - dmin * (m0 * sl + m1 * shh);
}

// Gate and up of each pair's expert, SwiGLU: act[pair][FF]; also (block 0 of a token's first pair) the shared
// expert's gate sg[t] = sigmoid(x[t] . wsg). grid (FF / 16, n * TOPK), 256 threads: warp w units 16 bx + 2 w, + 1.
#define DEC_UNITS 16
template<bool IQ3>
__device__ __forceinline__ void moe_dec_up_impl(const uint8_t* wg, const uint8_t* wu, const float* x,
                                                             const int* idx, const float* wsg, float* sg, float* act) {
    // Odd pitches avoid bank conflicts when the block transposes a row.
    __shared__ float xt[64][33];
    __shared__ float sh[32];
    int pair = blockIdx.y, t = pair / TOPK, e = idx[pair];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, part = lane % 4;
    const float* xr = x + (size_t)t * H;
    for (int c = threadIdx.x; c < H; c += 256) xt[c % 64][c / 64] = xr[c];
    if (blockIdx.x == 0 && pair % TOPK == 0) {  // block-uniform
        float d = 0.f;
        for (int c = threadIdx.x; c < H; c += 256) d += xr[c] * wsg[c];
        d = block_sum(d, sh);
        if (threadIdx.x == 0) sg[t] = sigm(d);
    }
    __syncthreads();
    float sl = 0.f, shh = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i++) sl += xt[i][lane], shh += xt[32 + i][lane];
    constexpr int RB = H / 256 * Q4K;  // bytes of a row
    int u0 = blockIdx.x * DEC_UNITS + 2 * warp;
    float r[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const uint8_t* W = j < 2 ? wg : wu;
        const uint8_t* sb = W + ((size_t)e * FF + u0 + (j & 1)) * RB + (lane / 4) * Q4K;
        uint4 q[2];
        q[0] = __ldg((const uint4*)(sb + 16 + 32 * part));
        q[1] = __ldg((const uint4*)(sb + 32 + 32 * part));
        r[j] = q4k_lane_dot<IQ3>(q, sb, part, &xt[0][lane], &xt[32][lane], 33, sl, shh);
    }
#pragma unroll
    for (int j = 0; j < 4; j++) r[j] = warp_sum(r[j]);
    if (lane < 2) {
        float g = lane ? r[1] : r[0], u = lane ? r[3] : r[2];
        act[(size_t)pair * FF + u0 + lane] = g * sigm(g) * u;
    }
}

extern "C" __global__ void __launch_bounds__(256) moe_dec_up(const uint8_t* wg, const uint8_t* wu, const float* x,
                                                             const int* idx, const float* wsg, float* sg, float* act) {
    moe_dec_up_impl<false>(wg, wu, x, idx, wsg, sg, act);
}

extern "C" __global__ void __launch_bounds__(256) up_IQ3_S(const uint8_t* wg, const uint8_t* wu, const float* x,
                                                             const int* idx, const float* wsg, float* sg, float* act) {
    moe_dec_up_impl<true>(wg, wu, x, idx, wsg, sg, act);
}


// Down of each pair's expert, weighted, plus the gated shared expert: out[t][row] = sum_k wt[t][k] (W2[e_k] .
// act[t k]) + sg[t] sh[t][row]. grid (H / 16, n), 128 threads: warp w rows 16 bx + 4 w .. + 3, lane (row r, sb, part)
// = (lane / 8, lane / 4 % 2, lane % 4).
template<bool IQ3>
__device__ __forceinline__ void moe_dec_down_impl(const uint8_t* wd, const float* act, const int* idx,
                                                               const float* wt, const float* sg, const float* sh_out,
                                                               float* out) {
    __shared__ float at[TOPK][64][9];
    __shared__ float sums[TOPK][8][2];
    int t = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32, part = lane % 4, col = lane % 8;
    for (int c = threadIdx.x; c < TOPK * FF; c += 128) {
        int k = c / FF, v = c % FF;
        at[k][v % 64][v / 64] = act[((size_t)t * TOPK + k) * FF + v];
    }
    __syncthreads();
    if (threadIdx.x < TOPK * 8) {
        int k = threadIdx.x / 8, c = threadIdx.x % 8;
        float a = 0.f, b = 0.f;
        for (int i = 0; i < 32; i++) a += at[k][i][c], b += at[k][32 + i][c];
        sums[k][c][0] = a, sums[k][c][1] = b;
    }
    __syncthreads();
    constexpr int RB = FF / 256 * Q4K;
    int row = blockIdx.x * 16 + 4 * warp + lane / 8;
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
        int e = idx[t * TOPK + k];
        const uint8_t* sb = wd + ((size_t)e * H + row) * RB + (col / 4) * Q4K;
        uint4 q[2];
        q[0] = __ldg((const uint4*)(sb + 16 + 32 * part));
        q[1] = __ldg((const uint4*)(sb + 32 + 32 * part));
        float d = q4k_lane_dot<IQ3>(q, sb, part, &at[k][0][col], &at[k][32][col], 9, sums[k][col][0], sums[k][col][1]);
        acc += wt[t * TOPK + k] * d;
    }
    acc += __shfl_xor_sync(0xffffffff, acc, 1);
    acc += __shfl_xor_sync(0xffffffff, acc, 2);
    acc += __shfl_xor_sync(0xffffffff, acc, 4);
    if (lane % 8 == 0) out[(size_t)t * H + row] = acc + sg[t] * sh_out[(size_t)t * H + row];
}

extern "C" __global__ void __launch_bounds__(128) moe_dec_down(const uint8_t* wd, const float* act, const int* idx,
                                                               const float* wt, const float* sg, const float* sh_out,
                                                               float* out) {
    moe_dec_down_impl<false>(wd, act, idx, wt, sg, sh_out, out);
}

extern "C" __global__ void __launch_bounds__(128) down_IQ3_S(const uint8_t* wd, const float* act, const int* idx,
                                                               const float* wt, const float* sg, const float* sh_out,
                                                               float* out) {
    moe_dec_down_impl<true>(wd, act, idx, wt, sg, sh_out, out);
}


#include "qwen4_dflash.cuh"

#include "qwen4_iq.cuh"
