//! DSpark, Inkling 2 Mini's drafter (`mtp.safetensors`): three layers over a block of 8 positions (the anchor, the
//! token the target sampled, and 7 masks), attending to context keys and values that each committed position's target
//! features give (the partial block entering visits 5, 23 and 41 and the final norm's output, mixed per layer); then a
//! recurrent head drafts the 7 tokens one after another (`markov_head`, rnn_hidden), its logits the target's
//! unembedding of the block's states plus a folded correction. As vLLM's and llama.cpp's DSpark (see the kernels'
//! `ds_*`). Drafts are greedy; the target checks each, so what the drafter proposes never changes the output.
use super::{A, DEC_TOK, H, HD, KROW, KVD, MAX_TOK, Model, NH, P, QW, Tc, VOCAB, Weights};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, CudaStream};
use std::{path::Path, sync::Arc};

pub const DRAFTS: usize = 7;
/// Drafts a step by default (--drafts) and the chain probability a draft needs (cum): the best of those measured on
/// the 3090 with tools/decode_bench.py greedy, the GGUF (cum 0.2 / 0.35 / 0.5 / 0.65 / 0.8: geomean 174 / 181 / 184 /
/// 184 / 182 tok/s, code 188 / 193 / 197 / 200 / 205): a verified draft costs its experts' reads (~1 ms a token).
/// 7 drafts at most (the cut decides): two streams 213 -> 240 tok/s against 6, one stream the same
pub const DEFAULT_DRAFTS: usize = 7;
const CUM: f32 = 0.65;
const BLOCK: usize = 8;
const FF: usize = 9216;
const R: usize = 256;
pub const WIN: usize = 1024;
/// rows of markov_w1 (the padded vocabulary)
const VOCAB_PAD: usize = 201024;

struct DLayer {
    in_norm: CudaSlice<u16>,
    post_norm: CudaSlice<u16>,
    ctx_norm: CudaSlice<u16>,
    wq: Tc,
    wk: Tc,
    wv: Tc,
    wkc: CudaSlice<u16>,
    wvc: CudaSlice<u16>,
    qn: CudaSlice<u16>,
    kn: CudaSlice<u16>,
    knc: CudaSlice<u16>,
    wo: Tc,
    gate: Tc,
    up: Tc,
    down: Tc,
    /// context keys and values [slots][len][KVD] (len: the context, or a ring of WIN in the sliding layers 0 and 2)
    /// context caches as bytes: the full layer's int8 rows (KROW), the sliding rings' f32
    ck: CudaSlice<u8>,
    cv: CudaSlice<u8>,
    len: usize,
}

pub struct DSpark {
    fuse: CudaSlice<u16>,
    mask: CudaSlice<u16>,
    norm: CudaSlice<u16>,
    head_norm: CudaSlice<u16>,
    layers: Vec<DLayer>,
    w1: W1,
    /// rnn_proj split: the [state | w1] columns [768][512], the [h | f] columns [768][4608], the bias
    wsp: CudaSlice<u16>,
    whf: CudaSlice<u16>,
    rbias: CudaSlice<u16>,
    /// lm_head . hidden_out [VOCAB][256] (bf16) and lm_head . hidden_out's bias
    wf: CudaSlice<u16>,
    bf: CudaSlice<f32>,
    /// the target's features of its last step [4][MAX_TOK][H] (visits 5, 23, 41 entering; the final norm)
    pub feat: CudaSlice<f32>,
    /// per drafted sequence: f_rnn [B][H]
    frnn: CudaSlice<f32>,
    // scratch
    mixed: CudaSlice<f32>,
    kraw: CudaSlice<f32>,
    vraw: CudaSlice<f32>,
    x: CudaSlice<f32>,
    xn: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    att: CudaSlice<f32>,
    g: CudaSlice<f32>,
    u: CudaSlice<f32>,
    rows: CudaSlice<f32>,
    base: CudaSlice<f32>,
    hf: CudaSlice<f32>,
    zhf: CudaSlice<f32>,
    state: CudaSlice<f32>,
    lat: CudaSlice<f32>,
    /// the head step's [state | w1[prev]] and its product with the state columns
    hj: CudaSlice<f32>,
    zj: CudaSlice<f32>,
    keys: CudaSlice<u64>,
    /// per sequence the head's softmax sums; per draft its probability
    sums: CudaSlice<f32>,
    probs: CudaSlice<f32>,
    /// a chain ends at the first draft whose chain probability (the product of the drafter's probabilities so far)
    /// is below this: a verified token costs about a quarter of what an accepted one saves (QWENNY_DRAFT_CUM)
    cum: f32,
    /// per dt entry: target row, slot, position; per drafted sequence: anchor, P, slot, prev; drafts [B][7]
    ctx_rows: CudaSlice<i32>,
    ctx_slot: CudaSlice<i32>,
    ctx_pos: CudaSlice<i32>,
    anchor: CudaSlice<i32>,
    p0: CudaSlice<i32>,
    bslot: CudaSlice<i32>,
    /// per block row its slot and P - 1, and fa8's split partials (the full layer)
    rslot: CudaSlice<i32>,
    rpos: CudaSlice<i32>,
    fpart: CudaSlice<f32>,
    prev: CudaSlice<i32>,
    drafts: CudaSlice<i32>,
    /// most sequences drafted at once
    pub bmax: usize,
}

/// markov_w1's rows: on the device, or in host memory mapped for it
enum W1 {
    Dev(CudaSlice<u16>),
    Host(crate::cuda::vmm::HostMapped),
}

/// fa8's key splits for the full layer's context
const DS_SPLITS: usize = 32;

impl DSpark {
    /// The drafter in `dir`/mtp.safetensors for `slots` sequences (its caches later: alloc_caches)
    pub fn load(m: &Model, dir: &Path, slots: usize) -> Result<Self> {
        let s = &m.s;
        let w = Weights::open(&dir.join("mtp.safetensors"))?;
        let b = |n: &str, shape: &[usize]| w.bf16(s, n, shape);
        // the block's products on the tensor cores, as the target's; beside a GGUF target as Q8_0 (rounded from the
        // bf16 weights: the drafts only propose, the target verifies them exactly; half the memory for its context)
        let t = |n: &str, rows: usize, cols: usize| -> Result<Tc> {
            if m.embed_q8 {
                return Tc::q8(s, &super::q8_0_quantize(&w.bf16_host(n, &[rows, cols])?), rows, cols);
            }
            Tc::pack(s, &m.k["tc_pack"], &b(n, &[rows, cols])?, rows, cols)
        };
        let mut layers = Vec::new();
        for l in 0..3 {
            let p = |n: &str| format!("layers.{l}.{n}");
            layers.push(DLayer {
                in_norm: b(&p("input_layernorm.weight"), &[H])?,
                post_norm: b(&p("post_attention_layernorm.weight"), &[H])?,
                ctx_norm: b(&p("dflare_norm.weight"), &[H])?,
                wq: t(&p("self_attn.q_proj.weight"), QW, H)?,
                wk: t(&p("self_attn.k_proj.weight"), KVD, H)?,
                wv: t(&p("self_attn.v_proj.weight"), KVD, H)?,
                wkc: b(&p("self_attn.k_proj_ctx.weight"), &[KVD, H])?,
                wvc: b(&p("self_attn.v_proj_ctx.weight"), &[KVD, H])?,
                qn: b(&p("self_attn.q_norm.weight"), &[HD])?,
                kn: b(&p("self_attn.k_norm.weight"), &[HD])?,
                knc: b(&p("self_attn.k_norm_ctx.weight"), &[HD])?,
                wo: t(&p("self_attn.o_proj.weight"), H, QW)?,
                gate: t(&p("mlp.gate_proj.weight"), FF, H)?,
                up: t(&p("mlp.up_proj.weight"), FF, H)?,
                down: t(&p("mlp.down_proj.weight"), H, FF)?,
                ck: s.alloc_zeros(1)?,
                cv: s.alloc_zeros(1)?,
                len: 0,
            });
        }
        // rnn_proj [768][5120]: columns [state 256 | w1 256 | h 2304 | f 2304]
        let (dt, sh, data) = w.get("markov_head.rnn_proj.weight")?;
        ensure!(dt == safetensors::Dtype::BF16 && sh == [3 * R, 2 * R + 2 * H], "rnn_proj {dt:?} {sh:?}");
        let all: Vec<u16> = data.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
        let cols = 2 * R + 2 * H;
        let (mut sp, mut hf) = (Vec::with_capacity(3 * R * 2 * R), Vec::with_capacity(3 * R * 2 * H));
        for r in 0..3 * R {
            sp.extend_from_slice(&all[r * cols..r * cols + 2 * R]);
            hf.extend_from_slice(&all[r * cols + 2 * R..(r + 1) * cols]);
        }
        // the head's output folded into the unembedding (f32 products on the device, stored bf16): wf = lm . W_out
        let (_, osh, odata) = w.get("markov_head.hidden_out.weight")?;
        ensure!(osh == [H, R], "hidden_out {osh:?}");
        let ow: Vec<f32> =
            odata.as_chunks::<2>().0.iter().map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16)).collect();
        let mut ot = vec![0f32; R * H];
        for c in 0..H {
            for r in 0..R {
                ot[r * H + c] = ow[c * R + r];
            }
        }
        let (_, _, bdata) = w.get("markov_head.hidden_out.bias")?;
        let ob: Vec<f32> =
            bdata.as_chunks::<2>().0.iter().map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16)).collect();
        let ot = s.clone_htod(&ot)?;
        // over the draft vocabulary's rows only, when there is one
        let (un, nv) = match &m.draft_unembed {
            Some((t, _)) => (t, t.rows),
            None => (&m.unembed, VOCAB),
        };
        let wft: CudaSlice<f32> = s.alloc_zeros(R * nv)?;
        m.mm(P::of(s, &ot), un, P::of(s, &wft), R, nv, H, false)?;
        let wf: CudaSlice<u16> = s.alloc_zeros(nv * R)?;
        m.go(
            "ds_transpose_bf16",
            ((R * nv).div_ceil(256), 1, 1),
            256,
            &[A::P(P::of(s, &wft)), A::P(P::of(s, &wf)), A::I(R as i32), A::I(nv as i32)],
        )?;
        let obd = s.clone_htod(&ob)?;
        let bfv: CudaSlice<f32> = s.alloc_zeros(nv)?;
        m.mm(P::of(s, &obd), un, P::of(s, &bfv), 1, nv, H, false)?;
        s.synchronize()?;
        drop(wft);
        let bmax = slots.min(DEC_TOK);
        let z = |n: usize| -> Result<CudaSlice<f32>> { Ok(s.alloc_zeros::<f32>(n)?) };
        let zi = |n: usize| -> Result<CudaSlice<i32>> { Ok(s.alloc_zeros::<i32>(n)?) };
        let rows = bmax * BLOCK;
        Ok(DSpark {
            fuse: b("fuse_weight", &[4, 4])?,
            mask: b("mask_embed", &[H])?,
            norm: b("norm.weight", &[H])?,
            head_norm: b("markov_head.dflare_norm.weight", &[H])?,
            layers,
            w1: match m.embed_q8 {
                // beside a GGUF target in host memory mapped for the device: a draft step reads a row (512 bytes)
                true => {
                    let v = w.bf16_host("markov_head.markov_w1.weight", &[VOCAB_PAD, R])?;
                    W1::Host(crate::cuda::vmm::HostMapped::new(
                        s,
                        &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
                    )?)
                }
                false => W1::Dev(b("markov_head.markov_w1.weight", &[VOCAB_PAD, R])?),
            },
            wsp: s.clone_htod(&sp)?,
            whf: s.clone_htod(&hf)?,
            rbias: b("markov_head.rnn_proj.bias", &[3 * R])?,
            wf,
            bf: bfv,
            feat: z(4 * MAX_TOK * H)?,
            frnn: z(bmax * H)?,
            mixed: z(4 * MAX_TOK * H)?,
            kraw: z(MAX_TOK * KVD)?,
            vraw: z(MAX_TOK * KVD)?,
            x: z(rows * H)?,
            xn: z(rows * H)?,
            q: z(rows * QW)?,
            k: z(rows * KVD)?,
            v: z(rows * KVD)?,
            att: z(rows * QW)?,
            g: z(rows * FF)?,
            u: z(rows * FF)?,
            rows: z(bmax * DRAFTS * H)?,
            base: z(bmax * DRAFTS * VOCAB)?,
            hf: z(bmax * DRAFTS * 2 * H)?,
            zhf: z(bmax * DRAFTS * 3 * R)?,
            state: z(bmax * R)?,
            lat: z(bmax * R)?,
            hj: z(bmax * 2 * R)?,
            zj: z(bmax * 3 * R)?,
            keys: s.alloc_zeros::<u64>(bmax)?,
            sums: z(bmax)?,
            probs: z(bmax * DRAFTS)?,
            cum: std::env::var("QWENNY_DRAFT_CUM").ok().and_then(|v| v.parse().ok()).unwrap_or(CUM),
            ctx_rows: zi(MAX_TOK)?,
            ctx_slot: zi(MAX_TOK)?,
            ctx_pos: zi(MAX_TOK)?,
            anchor: zi(bmax)?,
            p0: zi(bmax)?,
            bslot: zi(bmax)?,
            rslot: zi(rows)?,
            rpos: zi(rows)?,
            fpart: z(rows * NH * DS_SPLITS * (HD + 2))?,
            prev: zi(bmax)?,
            drafts: zi(bmax * DRAFTS)?,
            bmax,
        })
    }

    /// The layers' context caches for `slots` sequences of `ctx` positions (the sliding layers a ring of WIN)
    pub fn alloc_caches(&mut self, s: &Arc<CudaStream>, slots: usize, ctx: usize) -> Result<()> {
        for (l, dl) in self.layers.iter_mut().enumerate() {
            dl.len = if l == 1 { ctx } else { WIN };
            let row = if l == 1 { KROW } else { KVD * 4 };
            dl.ck = s.alloc_zeros(slots * dl.len * row)?;
            dl.cv = s.alloc_zeros(slots * dl.len * row)?;
        }
        Ok(())
    }

    /// The layers' context caches (keys, values, positions a slot): the full layer's first, then the sliding rings'
    pub fn caches(&self) -> Vec<(&CudaSlice<u8>, &CudaSlice<u8>, usize)> {
        [1, 0, 2].into_iter().filter_map(|l| self.layers.get(l)).map(|d| (&d.ck, &d.cv, d.len)).collect()
    }

    /// The step's committed positions `ctx` (target row, slot, position) into the drafter's caches, then 7 greedy
    /// drafts for each sequence `seqs` (the target row of its last committed position, slot, anchor token, its
    /// position)
    pub fn run(
        &self,
        m: &Model,
        ctx: &[(usize, u32, u32)],
        seqs: &[(usize, u32, u32, u32)],
        want: usize,
    ) -> Result<Vec<Vec<u32>>> {
        let want = want.clamp(1, DRAFTS);
        let s: &Arc<CudaStream> = &m.s;
        let p = |x: &CudaSlice<f32>| P::of(s, x);
        let w = |x: &CudaSlice<u16>| P::of(s, x);
        let pi = |x: &CudaSlice<i32>| P::of(s, x);
        let n = ctx.len();
        ensure!(n <= MAX_TOK && seqs.len() <= self.bmax, "{n} positions, {} sequences to draft", seqs.len());
        let feat = p(&self.feat);
        let fstride = (MAX_TOK * H) as u64;
        let mstride = (MAX_TOK * H) as u64;
        let mixed = p(&self.mixed);
        // the context: mixed features per layer and the head, the layers' context keys and values
        if n > 0 {
            put(s, &ctx.iter().map(|c| c.0 as i32).collect::<Vec<_>>(), &self.ctx_rows)?;
            put(s, &ctx.iter().map(|c| c.1 as i32).collect::<Vec<_>>(), &self.ctx_slot)?;
            put(s, &ctx.iter().map(|c| c.2 as i32).collect::<Vec<_>>(), &self.ctx_pos)?;
            let l = &self.layers;
            m.go(
                "ds_mix",
                (n, 4, 1),
                256,
                &[
                    A::P(feat),
                    A::U(fstride),
                    A::P(pi(&self.ctx_rows)),
                    A::P(w(&self.fuse)),
                    A::P(w(&l[0].ctx_norm)),
                    A::P(w(&l[1].ctx_norm)),
                    A::P(w(&l[2].ctx_norm)),
                    A::P(w(&self.head_norm)),
                    A::P(mixed),
                    A::U(mstride),
                ],
            )?;
            for (i, dl) in l.iter().enumerate() {
                let c = mixed.f(i * MAX_TOK * H);
                m.mm_rm(c, &dl.wkc, p(&self.kraw), n, KVD, H, false)?;
                m.mm_rm(c, &dl.wvc, p(&self.vraw), n, KVD, H, false)?;
                m.go(
                    "ds_ctx_kv",
                    (n, 1, 1),
                    256,
                    &[
                        A::P(p(&self.kraw)),
                        A::P(p(&self.vraw)),
                        A::P(w(&dl.knc)),
                        A::P(P::of(s, &dl.ck)),
                        A::P(P::of(s, &dl.cv)),
                        A::I(dl.len as i32),
                        A::I((i == 1) as i32),
                        A::P(pi(&self.ctx_slot)),
                        A::P(pi(&self.ctx_pos)),
                    ],
                )?;
            }
        }
        let nb = seqs.len();
        if nb == 0 {
            return Ok(Vec::new());
        }
        // f_rnn of each sequence: the head's mix of its last committed position (an index into ctx)
        put(s, &seqs.iter().map(|q| q.0 as i32).collect::<Vec<_>>(), &self.prev)?;
        m.go(
            "ds_gather",
            (nb, 1, 1),
            256,
            &[A::P(mixed.f(3 * MAX_TOK * H)), A::P(pi(&self.prev)), A::P(p(&self.frnn)), A::I(H as i32)],
        )?;
        put(s, &seqs.iter().map(|q| q.2 as i32).collect::<Vec<_>>(), &self.anchor)?;
        put(s, &seqs.iter().map(|q| q.3 as i32).collect::<Vec<_>>(), &self.p0)?;
        put(s, &seqs.iter().map(|q| q.1 as i32).collect::<Vec<_>>(), &self.bslot)?;
        // per block row: its sequence's slot and P - 1 (fa8's rows see the context before the block)
        put(s, &seqs.iter().flat_map(|q| [q.1 as i32; BLOCK]).collect::<Vec<_>>(), &self.rslot)?;
        put(s, &seqs.iter().flat_map(|q| [q.3 as i32 - 1; BLOCK]).collect::<Vec<_>>(), &self.rpos)?;
        put(s, &seqs.iter().map(|q| q.2 as i32).collect::<Vec<_>>(), &self.prev)?;
        let rows = nb * BLOCK;
        let (x, xn) = (p(&self.x), p(&self.xn));
        m.go(
            "ds_block_in",
            (rows, 1, 1),
            256,
            &[
                A::P(pi(&self.anchor)),
                A::P(m.embed_p()),
                A::I(m.embed_q8 as i32),
                A::P(w(&m.embed_norm)),
                A::P(w(&self.mask)),
                A::P(x),
            ],
        )?;
        let (q, k, v, att, g, u) = (p(&self.q), p(&self.k), p(&self.v), p(&self.att), p(&self.g), p(&self.u));
        for (i, dl) in self.layers.iter().enumerate() {
            m.rmsnorm(x, Some(&dl.in_norm), xn, rows)?;
            m.mm(xn, &dl.wq, q, rows, QW, H, false)?;
            m.mm(xn, &dl.wk, k, rows, KVD, H, false)?;
            m.mm(xn, &dl.wv, v, rows, KVD, H, false)?;
            m.go(
                "ds_block_qk",
                (rows, 1, 1),
                256,
                &[A::P(q), A::P(k), A::P(w(&dl.qn)), A::P(w(&dl.kn)), A::P(pi(&self.p0))],
            )?;
            if i == 1 && std::env::var_os("QWENNY_DS_ATTN").is_none() {
                // the full layer over a long context: flash attention over its cache in DS_SPLITS splits (rows at
                // P - 1), merged with the block's own keys
                let fargs = [
                    A::P(q),
                    A::P(P::of(s, &dl.ck)),
                    A::P(P::of(s, &dl.cv)),
                    A::I(dl.len as i32),
                    A::I(0),
                    A::P(P(0)),
                    A::P(P(0)),
                    A::P(P(0)),
                    A::P(p(&self.fpart)),
                    A::P(pi(&self.rslot)),
                    A::P(pi(&self.rpos)),
                    A::I(rows as i32),
                ];
                m.go("fa8", (rows.div_ceil(16), super::NKV, DS_SPLITS), 32 * super::GROUP, &fargs)?;
                m.go(
                    "ds_fa_combine",
                    (rows, NH, 1),
                    HD,
                    &[A::P(p(&self.fpart)), A::I(DS_SPLITS as i32), A::P(q), A::P(k), A::P(v), A::P(att)],
                )?;
            } else {
                m.go(
                    "ds_attn",
                    (rows, NH, 1),
                    128,
                    &[
                        A::P(q),
                        A::P(k),
                        A::P(v),
                        A::P(P::of(s, &dl.ck)),
                        A::P(P::of(s, &dl.cv)),
                        A::I(dl.len as i32),
                        A::I((i != 1) as i32),
                        A::P(pi(&self.bslot)),
                        A::P(pi(&self.p0)),
                        A::P(att),
                    ],
                )?;
            }
            m.mm(att, &dl.wo, x, rows, H, QW, true)?;
            m.rmsnorm(x, Some(&dl.post_norm), xn, rows)?;
            m.mm(xn, &dl.gate, g, rows, FF, H, false)?;
            m.mm(xn, &dl.up, u, rows, FF, H, false)?;
            m.go("ds_swiglu", ((rows * FF).div_ceil(256), 1, 1), 256, &[A::P(g), A::P(u), A::I(rows as i32)])?;
            m.mm(g, &dl.down, x, rows, H, FF, true)?;
        }
        // the block's final states (rows 1 .. 7 of each), their base logits, the head's [h | f] products
        m.rmsnorm(x, Some(&self.norm), xn, rows)?;
        let hrows: Vec<i32> = (0..nb).flat_map(|b| (1..BLOCK).map(move |i| (b * BLOCK + i) as i32)).collect();
        put(s, &hrows, &self.drafts)?;
        let (hr, base, hf, zhf) = (p(&self.rows), p(&self.base), p(&self.hf), p(&self.zhf));
        m.go("ds_gather", (nb * DRAFTS, 1, 1), 256, &[A::P(xn), A::P(pi(&self.drafts)), A::P(hr), A::I(H as i32)])?;
        let (un, nv, ids) = match &m.draft_unembed {
            Some((t, ids)) => (t, t.rows, P::of(s, ids)),
            None => (&m.unembed, VOCAB, P(0)),
        };
        // the real vocabulary's rows (the padding's are not candidates)
        let real = if ids.0 == 0 { super::VOCAB_REAL } else { nv };
        m.mm(hr, un, base, nb * DRAFTS, nv, H, false)?;
        m.go("ds_hf_cat", (nb * DRAFTS, 1, 1), 256, &[A::P(xn), A::P(p(&self.frnn)), A::P(hf)])?;
        m.mm_rm(hf, &self.whf, zhf, nb * DRAFTS, 3 * R, 2 * H, false)?;
        // the head, draft by draft
        let (sp, _) = cudarc::driver::DevicePtr::device_ptr(&self.state, s);
        unsafe { cudarc::driver::result::memset_d8_async(sp, 0, nb * R * 4, s.cu_stream()) }?;
        let (st, lat) = (p(&self.state), p(&self.lat));
        // the head only for the drafts asked for (each one a sequential step over the folded unembedding)
        for i in 0..want {
            let (hj, zj) = (p(&self.hj), p(&self.zj));
            let w1 = match &self.w1 {
                W1::Dev(d) => w(d),
                W1::Host(h) => P(h.ptr()),
            };
            m.go("ds_head_j", (nb, 1, 1), 256, &[A::P(st), A::P(pi(&self.prev)), A::P(w1), A::P(hj)])?;
            m.mm_rm(hj, &self.wsp, zj, nb, 3 * R, 2 * R, false)?;
            m.go(
                "ds_head_update",
                (nb, 1, 1),
                256,
                &[A::P(st), A::P(zj), A::P(zhf), A::P(w(&self.rbias)), A::I(i as i32), A::P(lat)],
            )?;
            m.go(
                "ds_head_logits",
                (256, nb, 1),
                256,
                &[
                    A::P(base),
                    A::I(i as i32),
                    A::P(w(&self.wf)),
                    A::P(p(&self.bf)),
                    A::P(lat),
                    A::P(P::of(s, &self.keys)),
                    A::P(p(&self.sums)),
                    A::I(real as i32),
                    A::I(nv as i32),
                ],
            )?;
            m.go(
                "ds_head_take",
                (1, 1, 1),
                32,
                &[
                    A::P(P::of(s, &self.keys)),
                    A::P(p(&self.sums)),
                    A::P(pi(&self.prev)),
                    A::P(pi(&self.drafts)),
                    A::P(p(&self.probs)),
                    A::I(i as i32),
                    A::I(nb as i32),
                    A::P(ids),
                ],
            )?;
        }
        let d = s.clone_dtoh(&self.drafts.slice(0..nb * DRAFTS))?;
        let pr = s.clone_dtoh(&self.probs.slice(0..nb * DRAFTS))?;
        // each chain up to its first unlikely draft (the first draft always goes)
        Ok(d.chunks(DRAFTS)
            .zip(pr.chunks(DRAFTS))
            .map(|(c, q)| {
                let mut chain = q[0];
                let keep = 1 + q[1..want]
                    .iter()
                    .take_while(|&&x| {
                        chain *= x;
                        chain >= self.cum
                    })
                    .count();
                c[..keep].iter().map(|&t| t as u32).collect()
            })
            .collect())
    }
}

/// `v` to the front of `d`
fn put(s: &Arc<CudaStream>, v: &[i32], d: &CudaSlice<i32>) -> Result<()> {
    if v.is_empty() {
        return Ok(());
    }
    let (ptr, _) = cudarc::driver::DevicePtr::device_ptr(d, s);
    unsafe { cudarc::driver::result::memcpy_htod_async(ptr, v, s.cu_stream()) }.context("an upload")?;
    Ok(())
}
