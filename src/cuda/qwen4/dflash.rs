//! DFlash 2, Qwen4-35B-A3B's block drafter (`dflash2/model.safetensors` and `config.json` in the model directory:
//! RadixArk/Qwen4-35B-A3B-Dflash2), used instead of the MTP layer when it is there. Five causal layers over a block of
//! 8 positions (the anchor, the token the target chose last, and 7 masks) attend to context keys and values that each
//! committed position's target features give: the mixers' inputs of the layers after the configured ones (the streams'
//! learned mix), through `fc` and a norm, in a sliding window of 2,048 positions (a ring per slot). The target's
//! output layer gives 16 candidates per drafted position and a low-rank selector walks one path through them. As
//! sglang's DFlash2DraftModel and FreeToken's models/dflash (kernels: kernels/qwen4_dflash.cuh). Drafts are greedy;
//! the target checks each, so what the drafter proposes never changes the output.
use super::{A, H, Model, P, Q8B, Tc, VOCAB, q8_pack};
use crate::draft_vocab::{Adaptive, MAX_ROWS};
use crate::gguf::{Gguf, Ty};
use crate::cuda::core::MAX_TOK;
use crate::cuda::vmm::HostMapped;
use crate::engine::Tok;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::{cell::RefCell, fs, path::Path, path::PathBuf, sync::Arc};

const L: usize = 5;
const NH: usize = 16;
const NKV: usize = 2;
const HD: usize = 128;
const QW: usize = NH * HD;
const KVW: usize = NKV * HD;
const QKV: usize = QW + 2 * KVW;
const FF: usize = 6144;
const BLOCK: usize = 8;
pub const DRAFTS: usize = BLOCK - 1;
const WIN: usize = 2048;
const RING: usize = WIN + 64;
const COEF: usize = 512;
const TOPK: usize = 16;
const RANK: usize = 256;

/// The drafter's files in a model directory, if it has them
pub fn files(dir: &Path) -> Option<(PathBuf, PathBuf)> {
    let d = dir.join("dflash2");
    let (c, w) = (d.join("config.json"), d.join("model.safetensors"));
    (c.is_file() && w.is_file()).then_some((c, w))
}

/// The checkpoint's tensors (bf16)
struct St {
    mmap: Mmap,
    header: usize,
    meta: safetensors::tensor::Metadata,
}

impl St {
    fn open(path: &Path) -> Result<Self> {
        let file = fs::File::open(path).with_context(|| path.display().to_string())?;
        let mmap = unsafe { Mmap::map(&file)? };
        let (header, meta) = SafeTensors::read_metadata(&mmap).with_context(|| path.display().to_string())?;
        Ok(St { mmap, header, meta })
    }

    fn bytes(&self, name: &str, shape: &[usize]) -> Result<&[u8]> {
        let info = self.meta.info(name).with_context(|| format!("no tensor {name}"))?;
        ensure!(info.dtype == Dtype::BF16 && info.shape == shape, "{name}: {:?} {:?}, expected bf16 {shape:?}", info.dtype, info.shape);
        let (a, b) = info.data_offsets;
        Ok(&self.mmap[8 + self.header + a..8 + self.header + b])
    }

    fn bf16(&self, name: &str, shape: &[usize]) -> Result<Vec<u16>> {
        Ok(self.bytes(name, shape)?.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect())
    }

    fn f32s(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        Ok(self.bf16(name, shape)?.into_iter().map(|v| f32::from_bits((v as u32) << 16)).collect())
    }
}

/// The draft head: the output layer's rows of part of the vocabulary (Q8_0 as stored, in tiles of 16 rows), a
/// fraction of its bytes per draft. The candidates come from those rows only; the target still checks every draft
/// against the whole vocabulary. Which tokens have rows, and how that changes as a server runs: draft_vocab.rs; it
/// starts from `dflash2/draft_vocab_ids.json` (a list of token ids, most frequent first) and what a server of this
/// model learned before. Without either (or with QWENNY_DFLASH_FULL_HEAD) the candidates come from the whole output
/// layer.
struct Head {
    tc: Tc,
    /// the token of each row on the device
    ids: CudaSlice<i32>,
    vocab: Adaptive,
}

/// Bytes of a Q8_0 row of H columns, and of a head tile (16 rows)
const QROW: usize = H / 32 * 34;
const TILE: usize = H / 32 * Q8B;

impl Head {
    fn load(s: &Arc<CudaStream>, g: &Gguf, dir: &Path) -> Result<Option<Self>> {
        if std::env::var_os("QWENNY_DFLASH_FULL_HEAD").is_some() {
            return Ok(None);
        }
        let seed: Vec<u32> = match fs::read_to_string(dir.join("dflash2/draft_vocab_ids.json")) {
            Ok(t) => serde_json::from_str(&t).context("dflash2/draft_vocab_ids.json")?,
            Err(_) => Vec::new(),
        };
        let Ok(vocab) = Adaptive::load(dir, VOCAB, &seed) else { return Ok(None) };
        let n = vocab.ids().len();
        let rows = output_rows(g, vocab.ids())?;
        let mut p: CudaSlice<u8> = s.alloc_zeros(MAX_ROWS / 16 * TILE)?;
        s.memcpy_htod(&q8_pack(&rows, n, H)?, &mut p.slice_mut(0..n / 16 * TILE))?;
        let mut ids = s.alloc_zeros(MAX_ROWS)?;
        s.memcpy_htod(&vocab.ids().iter().map(|&t| t as i32).collect::<Vec<_>>(), &mut ids.slice_mut(0..n))?;
        eprintln!("qwen4: draft head of {n} tokens (at most {MAX_ROWS})");
        Ok(Some(Head { tc: Tc { p, rows: n, cols: H, q8: true }, ids, vocab }))
    }

    fn learn(&mut self, s: &Arc<CudaStream>, g: &Gguf, toks: &[u32]) -> Result<()> {
        let Head { tc, ids, vocab } = self;
        vocab.learn(toks, |rows, tiles| {
            for &t in tiles {
                let tile = &rows[16 * t..16 * t + 16];
                let data = output_rows(g, tile)?;
                s.memcpy_htod(&q8_pack(&data, 16, H)?, &mut tc.p.slice_mut(t * TILE..(t + 1) * TILE))?;
                s.memcpy_htod(&tile.iter().map(|&t| t as i32).collect::<Vec<_>>(), &mut ids.slice_mut(16 * t..16 * t + 16))?;
            }
            Ok(())
        })?;
        tc.rows = vocab.ids().len();
        Ok(())
    }
}

/// bf16 values as GGUF Q8_0: per 32 values an f16 scale (the largest magnitude / 127) and 32 int8
fn q8_rows(v: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() / 32 * 34);
    for blk in v.chunks(32) {
        let x: Vec<f32> = blk.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        let scale = half::f16::from_f32(x.iter().fold(0f32, |m, a| m.max(a.abs())) / 127.0);
        let inv = if scale.to_f32() > 0.0 { 1.0 / scale.to_f32() } else { 0.0 };
        out.extend(scale.to_bits().to_le_bytes());
        out.extend(x.iter().map(|a| (a * inv).round().clamp(-127.0, 127.0) as i8 as u8));
    }
    out
}

/// Only the speculative head uses Q8 copies; the target verifies with the full output matrix.
fn output_rows(g: &Gguf, ids: &[u32]) -> Result<Vec<u8>> {
    let (t, d, data) = g.get("output.weight")?;
    ensure!(matches!(t, Ty::Q8_0 | Ty::Q6_K) && d == [H, VOCAB], "output: {t:?} {d:?}");
    let rb = H / t.block().0 * t.block().1;
    let mut out = Vec::with_capacity(ids.len() * QROW);
    let mut bf = Vec::with_capacity(H);
    for &id in ids {
        ensure!((id as usize) < VOCAB, "bad draft id {id}");
        let row = &data[id as usize * rb..(id as usize + 1) * rb];
        if t == Ty::Q8_0 {
            out.extend_from_slice(row);
        } else {
            bf.clear();
            super::gsq::dense(t, row, &mut bf)?;
            out.extend(q8_rows(&bf));
        }
    }
    Ok(out)
}

struct DLayer {
    in_norm: CudaSlice<f32>,
    post_norm: CudaSlice<f32>,
    /// the convs' kernel projections [COEF][H] and base kernels [2][2][H]
    aconv: Tc,
    abase: CudaSlice<f32>,
    mconv: Tc,
    mbase: CudaSlice<f32>,
    /// [q; k; v] [QKV][H]
    qkv: Tc,
    qn: CudaSlice<f32>,
    o: Tc,
    /// [gate; up] [2 FF][H], down [H][FF]
    gu: Tc,
    down: Tc,
}

pub struct DFlash {
    /// the target layers whose mixer input is a feature (the configured layers' successors)
    taps: [usize; L],
    mask: u32,
    /// fc's columns per feature, [H][H] each
    fc: Vec<Tc>,
    hidden_norm: CudaSlice<f32>,
    /// every layer's [k; v] [L][2 KVW][H] (the context's keys and values) and k_norm [L][HD]
    kv_all: Tc,
    kn: CudaSlice<f32>,
    layers: Vec<DLayer>,
    norm: CudaSlice<f32>,
    /// the selector: hidden_projection [RANK][H]; the codebooks [VOCAB][RANK] bf16 in host memory mapped for the
    /// device (a draft reads 1 + 16 rows of 512 bytes per position)
    sel: Tc,
    head: RefCell<Option<Head>>,
    pre: HostMapped,
    suc: HostMapped,
    /// the context rings [slots][L][RING][NKV][HD] f16, and per slot the positions [lo, hi) they hold
    rk: CudaSlice<u16>,
    rv: CudaSlice<u16>,
    held: RefCell<Vec<(usize, usize)>>,
    /// the target's features of its last step [L][MAX_TOK][H]
    pub feat: CudaSlice<f32>,
    // the context's scratch: a gathered feature, fc's sum and its norm [n][H], the keys and values [n][L][2 KVW]
    fx: CudaSlice<f32>,
    ctx: CudaSlice<f32>,
    ctxn: CudaSlice<f32>,
    kv: CudaSlice<f32>,
    crow: CudaSlice<i32>,
    cslot: CudaSlice<i32>,
    cpos: CudaSlice<i32>,
    // the block's scratch
    ids: CudaSlice<i32>,
    x: CudaSlice<f32>,
    res: CudaSlice<f32>,
    xn: CudaSlice<f32>,
    xc: CudaSlice<f32>,
    coef: CudaSlice<f32>,
    qkvb: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    att: CudaSlice<f32>,
    ob: CudaSlice<f32>,
    gub: CudaSlice<f32>,
    act: CudaSlice<f32>,
    rpos: CudaSlice<i32>,
    bslot: CudaSlice<i32>,
    bstart: CudaSlice<i32>,
    blo: CudaSlice<i32>,
    anchor: CudaSlice<i32>,
    hrow: CudaSlice<i32>,
    hr: CudaSlice<f32>,
    lg: CudaSlice<f32>,
    cids: CudaSlice<i32>,
    cun: CudaSlice<f32>,
    state: CudaSlice<f32>,
    toks: CudaSlice<i32>,
    probs: CudaSlice<f32>,
    /// a chain ends at the first draft whose chain probability (the product of the selector's probabilities so far)
    /// is below this (QWENNY_DRAFT_CUM)
    cum: f32,
    /// the time a draft adds to a step, in steps of one token (QWENNY_DRAFT_COST; 0: every draft goes)
    cost: f32,
    /// most sequences drafted at once
    pub bmax: usize,
    /// QWENNY_DFLASH_DUMP=<dir>: every call's features, positions and results written there (tools/dflash_ref.py)
    dump: Option<(PathBuf, RefCell<usize>)>,
}

fn off(p: P, floats: usize) -> P {
    P(p.0 + 4 * floats as u64)
}

impl DFlash {
    pub fn load(s: &Arc<CudaStream>, pack: &CudaFunction, g: &Gguf, dir: &Path, slots: usize, layers: usize) -> Result<Self> {
        let (cfg, weights) = files(dir).context("no dflash2/ in the model directory")?;
        let c: serde_json::Value = serde_json::from_str(&fs::read_to_string(&cfg)?).with_context(|| cfg.display().to_string())?;
        let dc = &c["dflash_config"];
        let int = |v: &serde_json::Value, n: &str| v[n].as_u64().map(|x| x as usize).with_context(|| format!("{}: no {n}", cfg.display()));
        for (v, n, want) in [
            (&c, "hidden_size", H),
            (&c, "vocab_size", VOCAB),
            (&c, "num_hidden_layers", L),
            (&c, "num_attention_heads", NH),
            (&c, "num_key_value_heads", NKV),
            (&c, "head_dim", HD),
            (&c, "intermediate_size", FF),
            (&c, "sliding_window", WIN),
            (dc, "block_size", BLOCK),
            (dc, "selector_top_k", TOPK),
            (dc, "selector_rank", RANK),
            (dc, "conv_kernel_size", 2),
            (dc, "conv_group_size", 16),
        ] {
            ensure!(int(v, n)? == want, "{}: {n} = {}, this engine runs {want}", cfg.display(), int(v, n)?);
        }
        ensure!(c["is_causal"] == true && c["architectures"][0] == "DFlash2DraftModel", "{}: a causal DFlash2DraftModel", cfg.display());
        let ids: Vec<usize> = dc["target_layer_ids"].as_array().context("target_layer_ids")?.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect();
        ensure!(ids.len() == L && ids.iter().all(|&i| i + 1 < layers), "features of target layers {ids:?}");
        let taps: [usize; L] = std::array::from_fn(|j| ids[j] + 1);
        let mask = int(dc, "mask_token_id")? as u32;
        ensure!((mask as usize) < VOCAB, "mask token {mask}");
        let w = St::open(&weights)?;
        let dev = |n: &str, shape: &[usize]| -> Result<CudaSlice<f32>> { Ok(s.clone_htod(&w.f32s(n, shape)?)?) };
        // the matrices in 8 bits (Q8_0, half the bytes; the target checks every draft, so only fewer may be
        // accepted) unless QWENNY_DFLASH_BF16 keeps them as stored
        let wide = std::env::var_os("QWENNY_DFLASH_BF16").is_some();
        let make = |v: &[u16], rows: usize, cols: usize| -> Result<Tc> {
            if wide { Tc::pack(s, pack, v, rows, cols) } else { Tc::q8(s, &q8_rows(v), rows, cols) }
        };
        let tc = |names: &[String], rows: &[usize], cols: usize| -> Result<Tc> {
            let mut v = Vec::with_capacity(rows.iter().sum::<usize>() * cols);
            for (n, &r) in names.iter().zip(rows) {
                v.extend(w.bf16(n, &[r, cols])?);
            }
            make(&v, rows.iter().sum(), cols)
        };
        let fcw = w.bf16("fc.weight", &[H, L * H])?;
        let fc = (0..L)
            .map(|j| {
                let part: Vec<u16> = (0..H).flat_map(|r| fcw[r * L * H + j * H..r * L * H + (j + 1) * H].iter().copied()).collect();
                make(&part, H, H)
            })
            .collect::<Result<Vec<_>>>()?;
        let (mut kvn, mut kn) = (Vec::new(), Vec::new());
        let mut dl = Vec::new();
        for l in 0..L {
            let p = |n: &str| format!("layers.{l}.{n}");
            kvn.extend([p("self_attn.k_proj.weight"), p("self_attn.v_proj.weight")]);
            kn.extend(w.f32s(&p("self_attn.k_norm.weight"), &[HD])?);
            dl.push(DLayer {
                in_norm: dev(&p("input_layernorm.weight"), &[H])?,
                post_norm: dev(&p("post_attention_layernorm.weight"), &[H])?,
                aconv: tc(&[p("attention_conv.kernel_projection.weight")], &[COEF], H)?,
                abase: dev(&p("attention_conv.base_kernel"), &[2, 2, H])?,
                mconv: tc(&[p("mlp_conv.kernel_projection.weight")], &[COEF], H)?,
                mbase: dev(&p("mlp_conv.base_kernel"), &[2, 2, H])?,
                qkv: tc(&[p("self_attn.q_proj.weight"), p("self_attn.k_proj.weight"), p("self_attn.v_proj.weight")], &[QW, KVW, KVW], H)?,
                qn: dev(&p("self_attn.q_norm.weight"), &[HD])?,
                o: tc(&[p("self_attn.o_proj.weight")], &[H], QW)?,
                gu: tc(&[p("mlp.gate_proj.weight"), p("mlp.up_proj.weight")], &[FF, FF], H)?,
                down: tc(&[p("mlp.down_proj.weight")], &[H], FF)?,
            });
        }
        let bmax = slots.min(4);
        let rows = bmax * BLOCK;
        let z = |n: usize| -> Result<CudaSlice<f32>> { Ok(s.alloc_zeros::<f32>(n)?) };
        let zi = |n: usize| -> Result<CudaSlice<i32>> { Ok(s.alloc_zeros::<i32>(n)?) };
        let d = DFlash {
            taps,
            mask,
            fc,
            hidden_norm: dev("hidden_norm.weight", &[H])?,
            kv_all: tc(&kvn, &[KVW; 2 * L], H)?,
            kn: s.clone_htod(&kn)?,
            layers: dl,
            norm: dev("norm.weight", &[H])?,
            sel: tc(&["candidate_selector.hidden_projection.weight".to_string()], &[RANK], H)?,
            head: RefCell::new(Head::load(s, g, dir)?),
            pre: HostMapped::new(s, w.bytes("candidate_selector.predecessor_codebook", &[VOCAB, RANK])?)?,
            suc: HostMapped::new(s, w.bytes("candidate_selector.successor_codebook", &[VOCAB, RANK])?)?,
            rk: s.alloc_zeros(slots * L * RING * KVW)?,
            rv: s.alloc_zeros(slots * L * RING * KVW)?,
            held: RefCell::new(vec![(0, 0); slots]),
            feat: z(L * MAX_TOK * H)?,
            fx: z(MAX_TOK * H)?,
            ctx: z(MAX_TOK * H)?,
            ctxn: z(MAX_TOK * H)?,
            kv: z(MAX_TOK * L * 2 * KVW)?,
            crow: zi(MAX_TOK)?,
            cslot: zi(MAX_TOK)?,
            cpos: zi(MAX_TOK)?,
            ids: zi(rows)?,
            x: z(rows * H)?,
            res: z(rows * H)?,
            xn: z(rows * H)?,
            xc: z(rows * H)?,
            coef: z(rows * COEF)?,
            qkvb: z(rows * QKV)?,
            q: z(rows * QW)?,
            k: z(rows * KVW)?,
            v: z(rows * KVW)?,
            att: z(rows * QW)?,
            ob: z(rows * H)?,
            gub: z(rows * 2 * FF)?,
            act: z(rows * FF)?,
            rpos: zi(rows)?,
            bslot: zi(bmax)?,
            bstart: zi(bmax)?,
            blo: zi(bmax)?,
            anchor: zi(bmax)?,
            hrow: zi(bmax * DRAFTS)?,
            hr: z(bmax * DRAFTS * H)?,
            lg: z(bmax * DRAFTS * VOCAB)?,
            cids: zi(bmax * DRAFTS * TOPK)?,
            cun: z(bmax * DRAFTS * TOPK)?,
            state: z(bmax * DRAFTS * RANK)?,
            toks: zi(bmax * DRAFTS)?,
            probs: z(bmax * DRAFTS)?,
            cum: std::env::var("QWENNY_DRAFT_CUM").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5),
            cost: std::env::var("QWENNY_DRAFT_COST").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
            bmax,
            dump: std::env::var_os("QWENNY_DFLASH_DUMP").map(|d| (PathBuf::from(d), RefCell::new(0))),
        };
        s.synchronize()?;
        eprintln!("qwen4: DFlash 2 drafter, features entering layers {taps:?}, {DRAFTS} drafts a step");
        Ok(d)
    }

    /// Where the mixer input of target layer `layer` goes, if it is a feature
    pub fn tap(&self, s: &CudaStream, layer: usize) -> Option<P> {
        let j = self.taps.iter().position(|&t| t == layer)?;
        Some(off(P::of(s, &self.feat), j * MAX_TOK * H))
    }

    /// The tokens a step commits, for the draft head's rows
    pub fn learn(&self, s: &Arc<CudaStream>, g: &Gguf, toks: &[u32]) -> Result<()> {
        match self.head.borrow_mut().as_mut() {
            Some(h) => h.learn(s, g, toks),
            None => Ok(()),
        }
    }

    /// Slot `slot` holds no context any more; its sequence goes on at `pos`
    pub fn reset(&self, slot: usize, pos: usize) {
        self.held.borrow_mut()[slot] = (pos, pos);
    }

    /// The step's committed positions (`toks[i]` followed the step's token at `rows[i]`, at that token's position)
    /// into the rings, then up to `k` drafts after each `out` (indices into `toks`)
    pub fn run(&self, m: &Model, toks: &[Tok], rows: &[usize], out: &[usize], k: usize, inject: bool) -> Result<Vec<Vec<u32>>> {
        let s = &m.s;
        let p = |x: &CudaSlice<f32>| P::of(s, x);
        let pi = |x: &CudaSlice<i32>| P::of(s, x);
        let n = if inject { toks.len() } else { 0 };
        ensure!(toks.len() == rows.len() && n <= MAX_TOK && out.len() <= self.bmax, "{n} positions, {} sequences to draft", out.len());
        let call = self.dump.as_ref().map(|(_, c)| c.replace_with(|c| *c + 1));
        if n > 0 {
            {
                let mut held = self.held.borrow_mut();
                for t in toks {
                    let (h, pos) = (&mut held[t.slot as usize], t.pos as usize);
                    // the next position extends what the ring holds, one it holds already ends it there, any other
                    // starts anew
                    *h = if pos >= h.0 && pos <= h.1 { (h.0.max((pos + 1).saturating_sub(RING)), pos + 1) } else { (pos, pos + 1) };
                }
            }
            put(s, &rows.iter().map(|&r| r as i32).collect::<Vec<_>>(), &self.crow)?;
            put(s, &toks.iter().map(|t| t.slot as i32).collect::<Vec<_>>(), &self.cslot)?;
            put(s, &toks.iter().map(|t| t.pos as i32).collect::<Vec<_>>(), &self.cpos)?;
            for (j, fc) in self.fc.iter().enumerate() {
                let src = off(p(&self.feat), j * MAX_TOK * H);
                m.go("df_gather", (n, 1, 1), 256, &[A::P(src), A::P(pi(&self.crow)), A::I(0), A::P(p(&self.fx)), A::I(H as i32)])?;
                if let Some(c) = call {
                    self.write(s, &format!("c{c}_feat{j}"), &self.fx, n * H)?;
                }
                m.mm(p(&self.fx), fc, p(&self.ctx), n, H, H, j > 0)?;
            }
            m.go("df_norm", (n, 1, 1), 256, &[A::P(p(&self.ctx)), A::P(P(0)), A::P(p(&self.hidden_norm)), A::P(p(&self.ctxn)), A::I(0)])?;
            m.mm(p(&self.ctxn), &self.kv_all, p(&self.kv), n, L * 2 * KVW, H, false)?;
            m.go(
                "df_ctx_kv",
                (n, L * 4, 1),
                64,
                &[A::P(p(&self.kv)), A::P(p(&self.kn)), A::P(pi(&self.cslot)), A::P(pi(&self.cpos)), A::P(P::of(s, &self.rk)), A::P(P::of(s, &self.rv))],
            )?;
        }
        let nb = out.len();
        if nb == 0 || k == 0 {
            if let Some(c) = call {
                self.note(c, toks, &[], &[], &[])?;
            }
            return Ok(vec![Vec::new(); nb]);
        }
        let k = k.min(DRAFTS);
        // per sequence: slot, anchor, the block's first position, the lowest context position it may read
        let seqs: Vec<(usize, u32, usize, usize)> = {
            let held = self.held.borrow();
            out.iter()
                .map(|&o| {
                    let (slot, start) = (toks[o].slot as usize, toks[o].pos as usize + 1);
                    let (lo, hi) = held[slot];
                    (slot, toks[o].id, start, if hi == start { lo } else { start })
                })
                .collect()
        };
        let rows = nb * BLOCK;
        put(s, &seqs.iter().flat_map(|q| std::iter::once(q.1 as i32).chain([self.mask as i32; DRAFTS])).collect::<Vec<_>>(), &self.ids)?;
        put(s, &seqs.iter().flat_map(|q| (0..BLOCK).map(move |j| (q.2 + j) as i32)).collect::<Vec<_>>(), &self.rpos)?;
        put(s, &seqs.iter().map(|q| q.0 as i32).collect::<Vec<_>>(), &self.bslot)?;
        put(s, &seqs.iter().map(|q| q.1 as i32).collect::<Vec<_>>(), &self.anchor)?;
        put(s, &seqs.iter().map(|q| q.2 as i32).collect::<Vec<_>>(), &self.bstart)?;
        put(s, &seqs.iter().map(|q| q.3 as i32).collect::<Vec<_>>(), &self.blo)?;
        put(s, &(0..nb).flat_map(|b| (1..BLOCK).map(move |j| (b * BLOCK + j) as i32)).collect::<Vec<_>>(), &self.hrow)?;
        let (x, res, xn, xc, coef) = (p(&self.x), p(&self.res), p(&self.xn), p(&self.xc), p(&self.coef));
        let (q, kk, v, att, ob) = (p(&self.q), p(&self.k), p(&self.v), p(&self.att), p(&self.ob));
        m.go(m.embed_kernel, (rows, 1, 1), 256, &[A::P(P(m.embed.ptr())), A::P(pi(&self.ids)), A::P(x), A::I(1)])?;
        if let Some(c) = call {
            self.write(s, &format!("c{c}_x0"), &self.x, rows * H)?;
        }
        let norm = |x: P, w: &CudaSlice<f32>, add: bool| m.go("df_norm", (rows, 1, 1), 256, &[A::P(x), A::P(res), A::P(p(w)), A::P(xn), A::I(add as i32)]);
        let conv = |x: P, base: &CudaSlice<f32>, y: P, which: i32| m.go("df_conv", (rows, 1, 1), 256, &[A::P(x), A::P(coef), A::P(p(base)), A::P(y), A::I(which)]);
        for (l, dl) in self.layers.iter().enumerate() {
            norm(x, &dl.in_norm, l > 0)?;
            m.mm(xn, &dl.aconv, coef, rows, COEF, H, false)?;
            conv(xn, &dl.abase, xc, 0)?;
            m.mm(xc, &dl.qkv, p(&self.qkvb), rows, QKV, H, false)?;
            m.go(
                "df_qk",
                (rows, NH + 2 * NKV, 1),
                64,
                &[A::P(p(&self.qkvb)), A::P(p(&dl.qn)), A::P(off(p(&self.kn), l * HD)), A::P(pi(&self.rpos)), A::P(q), A::P(kk), A::P(v)],
            )?;
            m.go(
                "df_attn",
                (rows, NH, 1),
                128,
                &[
                    A::P(q),
                    A::P(kk),
                    A::P(v),
                    A::P(P::of(s, &self.rk)),
                    A::P(P::of(s, &self.rv)),
                    A::P(pi(&self.bslot)),
                    A::P(pi(&self.bstart)),
                    A::P(pi(&self.blo)),
                    A::I(l as i32),
                    A::P(att),
                ],
            )?;
            m.mm(att, &dl.o, ob, rows, H, QW, false)?;
            conv(ob, &dl.abase, xc, 1)?;
            norm(xc, &dl.post_norm, true)?;
            m.mm(xn, &dl.mconv, coef, rows, COEF, H, false)?;
            conv(xn, &dl.mbase, xc, 0)?;
            m.mm(xc, &dl.gu, p(&self.gub), rows, 2 * FF, H, false)?;
            m.go("df_swiglu", ((rows * FF).div_ceil(256), 1, 1), 256, &[A::P(p(&self.gub)), A::P(p(&self.act)), A::I(rows as i32)])?;
            m.mm(p(&self.act), &dl.down, ob, rows, H, FF, false)?;
            conv(ob, &dl.mbase, x, 1)?;
        }
        norm(x, &self.norm, true)?;
        // the drafted positions' states (rows 1 .. 7 of each block), their candidates and the selector's path
        let nd = nb * DRAFTS;
        m.go("df_gather", (nd, 1, 1), 256, &[A::P(xn), A::P(pi(&self.hrow)), A::I(0), A::P(p(&self.hr)), A::I(H as i32)])?;
        let head = self.head.borrow();
        let (out, cols, tok) = match head.as_ref() {
            Some(h) => (&h.tc, h.tc.rows, P::of(s, &h.ids)),
            None => (&m.output, VOCAB, P(0)),
        };
        m.mm(p(&self.hr), out, p(&self.lg), nd, cols, H, false)?;
        m.go("df_topk", (nd, 1, 1), 1024, &[A::P(p(&self.lg)), A::I(cols as i32), A::P(tok), A::P(pi(&self.cids)), A::P(p(&self.cun))])?;
        m.mm(p(&self.hr), &self.sel, p(&self.state), nd, RANK, H, false)?;
        m.go(
            "df_select",
            (nb, 1, 1),
            RANK,
            &[
                A::P(pi(&self.cids)),
                A::P(p(&self.cun)),
                A::P(p(&self.state)),
                A::P(pi(&self.anchor)),
                A::P(P(self.pre.ptr())),
                A::P(P(self.suc.ptr())),
                A::P(pi(&self.toks)),
                A::P(p(&self.probs)),
            ],
        )?;
        let d = s.clone_dtoh(&self.toks.slice(0..nd))?;
        let pr = s.clone_dtoh(&self.probs.slice(0..nd))?;
        if let Some(c) = call {
            self.write(s, &format!("c{c}_xn"), &self.xn, rows * H)?;
            self.write(s, &format!("c{c}_lg"), &self.lg, nd * cols)?;
            self.write(s, &format!("c{c}_cun"), &self.cun, nd * TOPK)?;
            let cids = s.clone_dtoh(&self.cids.slice(0..nd * TOPK))?;
            self.note(c, toks, &seqs, &d, &cids)?;
        }
        // each chain up to its first unlikely draft (the first draft always goes)
        Ok(d.chunks(DRAFTS)
            .zip(pr.chunks(DRAFTS))
            .map(|(c, q)| {
                // a draft more goes while it raises the expected tokens per time: it is right with the chain's
                // probability, and costs `cost` of a step's time (the step of one token: 1)
                let (mut chain, mut expect, mut time) = (q[0], 1.0 + q[0], 1.0 + self.cost);
                let keep = 1 + q[1..k]
                    .iter()
                    .take_while(|&&x| {
                        chain *= x;
                        let go = chain >= self.cum && chain * time > self.cost * expect;
                        expect += chain;
                        time += self.cost;
                        go
                    })
                    .count();
                c[..keep].iter().map(|&t| t as u32).collect()
            })
            .collect())
    }

    /// QWENNY_DFLASH_DUMP: `len` floats of `b` as `name`.bin
    fn write(&self, s: &Arc<CudaStream>, name: &str, b: &CudaSlice<f32>, len: usize) -> Result<()> {
        let Some((dir, _)) = &self.dump else { return Ok(()) };
        let v = s.clone_dtoh(&b.slice(0..len))?;
        fs::write(dir.join(format!("{name}.bin")), v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())?;
        Ok(())
    }

    /// QWENNY_DFLASH_DUMP: a line of calls.jsonl for call `c`
    fn note(&self, c: usize, toks: &[Tok], seqs: &[(usize, u32, usize, usize)], drafts: &[i32], cids: &[i32]) -> Result<()> {
        use std::io::Write;
        let Some((dir, _)) = &self.dump else { return Ok(()) };
        let line = serde_json::json!({
            "call": c,
            "slot": toks.iter().map(|t| t.slot).collect::<Vec<_>>(),
            "pos": toks.iter().map(|t| t.pos).collect::<Vec<_>>(),
            "next": toks.iter().map(|t| t.id).collect::<Vec<_>>(),
            "seqs": seqs.iter().map(|q| [q.0, q.1 as usize, q.2, q.3]).collect::<Vec<_>>(),
            "drafts": drafts,
            "cands": cids,
        });
        let mut f = fs::OpenOptions::new().create(true).append(true).open(dir.join("calls.jsonl"))?;
        writeln!(f, "{line}")?;
        Ok(())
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
