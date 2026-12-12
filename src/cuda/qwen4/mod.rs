//! Qwen4-35B-A3B (Hugging Face model_type qwen4_moe; llama.cpp's GGUF architecture qwen4exp) on one CUDA GPU, from
//! llama.cpp's GGUF files in the model directory (e.g. ggml-org's Q4_K_M: Q4_K experts, Q8_0 and bf16 dense matrices,
//! split over files) and its MTP sidecar (mtp-*.gguf) as the draft layer. Kernels: kernels/qwen4.cu.
//!
//! The residual stream is HC = 4 hyper-connection streams [n][HC][H] (4 copies of the embedding at first). Before each
//! block (mixer, MoE) a mix: the streams' grouped RMSNorm xn, low-rank gates sigmoid(up(silu(down(xn) / HC))), the
//! block's input the mean of the gated streams; its output joins each stream s times 2 sigmoid(inject_s / HC) (the
//! next hc_norm adds it). Mixers: Gated DeltaNet (deltanet.rs) in 3 of every 4 layers, gated attention (attn.rs) in
//! every 4th. The MoE: 256 experts, top 16 scaled by top-8 mass, a shared expert with a sigmoid gate. Layer 1
//! first adds the PLE: n-gram hash embeddings (gathered on the host from the GGUF's IQ4_NL table) through a gated
//! key / value and a dilated causal conv. The final mix is the output norm. The MTP layer drafts from the residual
//! streams before it.
mod attn;
mod deltanet;
mod dflash;
mod gsq;

use super::core::{self, Graphs, MAX_OUT, MAX_TOK, SPEC_TOK, Step, cfg};
use crate::cuda::vmm::{HostMapped, Pool};
use crate::engine::{DraftSampling, Engine, Tok};
use crate::gguf::{Gguf, IQ4NL_VALUES, Ty};
use crate::hostmem::HostBuf;
use anyhow::{Context, Result, bail, ensure};
use attn::Attn;
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, DevicePtr, PushKernelArg};
use deltanet::DeltaNet;
use std::{collections::HashMap, fs, path::Path, sync::Arc};

const H: usize = 2048;
const HC: usize = 4;
const HCW: usize = HC * H;
const HC_LR: usize = 256;
const NH: usize = 16;
const NKV: usize = 2;
const HD: usize = 256;
const ROT: usize = 64;
const LK_HEADS: usize = 16;
const LKD: usize = 128;
const LVD: usize = 128;
const LV_HEADS: usize = 32;
pub const CONV_K: usize = 4;
const LQKV: usize = 2 * LK_HEADS * LKD + LV_HEADS * LVD;
const DELTA_IN: usize = LQKV + LV_HEADS * LVD;
const ATTN_IN: usize = 2 * NH * HD + 2 * NKV * HD;
const MIX: usize = NH * HD;
pub const VOCAB: usize = 248320;
const NE: usize = 256;
const TRAIN_TOPK: usize = 8;
const TOPK: usize = 16;
const FF: usize = 512;
const LAYERS: usize = 40;
/// the layer the PLE joins (0-based), its heads (8 bigram, 8 trigram), their rows' width, the conv's history
const PLE_LAYER: usize = 1;
const PLE_HEADS: usize = 16;
const PLE_DIM: usize = 128;
const PLE_CR: usize = 32;
const PLE_HIST: usize = 9;
/// a position whose token the host does not know (it reads as EOS: the n-gram's start)
const MISSING: u32 = u32::MAX;
/// tiles of 8 slots per expert work item (GT8 in the kernels)
const GT8: usize = 8;
const Q4K: usize = 144;
const Q8B: usize = 544;
/// Device memory left to other allocations (CUDA graphs, the driver) when the per-slot caches take the rest
const PAGE_RESERVE: usize = 512 << 20;
/// Most tokens of the MTP's eh_proj products at once: its tokens times the streams
const ROWS: usize = MAX_TOK * HC;
/// The argmax keys' blocks per logits row (LK_BLOCKS in the kernels)
const LK_BLOCKS: usize = 97;

/// The step's (token, expert) pairs in tiles of 8 slots (moe_plan): at most one tile per 8 pairs and one more per expert
fn max_tiles(n: usize) -> usize {
    (n * TOPK).div_ceil(8) + (n * TOPK).min(NE)
}
/// ... and work items of at most GT8 tiles
fn max_items(n: usize) -> usize {
    (n * TOPK).min(NE) + max_tiles(n).div_ceil(GT8)
}

/// A device pointer (event tracking is off and everything runs on one stream)
#[derive(Clone, Copy)]
struct P(u64);

impl P {
    fn of<T>(s: &CudaStream, b: &CudaSlice<T>) -> P {
        P(b.device_ptr(s).0)
    }
}

#[derive(Clone, Copy)]
enum A {
    P(P),
    I(i32),
}

fn iq_kernels(t: Ty) -> Option<(&'static str, &'static str)> {
    match t {
        Ty::IQ3_S => Some(("up_IQ3_S", "down_IQ3_S")),
        Ty::IQ3_XXS => Some(("up_IQ3_XXS", "down_IQ3_XXS")),
        Ty::IQ2_S => Some(("up_IQ2_S", "down_IQ2_S")),
        Ty::IQ2_XS => Some(("up_IQ2_XS", "down_IQ2_XS")),
        Ty::IQ2_XXS => Some(("up_IQ2_XXS", "down_IQ2_XXS")),
        Ty::IQ1_M => Some(("up_IQ1_M", "down_IQ1_M")),
        _ => None,
    }
}

const KERNELS: &[&str] = &[
    "up_IQ3_S", "down_IQ3_S", "pack_iq3", "grp_up_iq3", "grp_down_iq3",
    "up_IQ3_XXS", "down_IQ3_XXS",
    "up_IQ2_S", "down_IQ2_S",
    "up_IQ2_XS", "down_IQ2_XS",
    "up_IQ2_XXS", "down_IQ2_XXS",
    "up_IQ1_M", "down_IQ1_M",
    "tc_pack", "tc_r1_k4", "tc_r1_k8", "tc_r1_k16", "tc_r1_k32", "tc_r1_k4_t2", "tc_r1_k8_t2", "tc_r1_k16_t2",
    "tcg_pack", "tcg_mm", "tcg_mm_q8", "tcg2_q8", "embed", "embed_bf", "moe_dec_up", "moe_dec_down", "hc_norm", "hc_lo", "hc_mix", "ple_gate", "ple_conv",
    "ple_keep", "router", "router_tile", "topk", "moe_plan", "grp_pack", "grp_up_q4k", "grp_down_q4k", "swiglu", "moe_sum",
    "gather_rows", "logit_keys", "mtp_in", "bcast_add",
    "df_copy", "df_gather", "df_norm", "df_conv", "df_ctx_kv", "df_qk", "df_attn", "df_swiglu", "df_topk", "df_select",
];

/// A dense matrix [rows][cols] for the tensor-core products (kernels/qwen4_mm.cuh): a GGUF's Q8_0 rows in Q8B blocks,
/// or bf16 tiles (tc_pack)
pub struct Tc {
    p: CudaSlice<u8>,
    rows: usize,
    cols: usize,
    q8: bool,
}

impl Tc {
    /// bf16 [rows][cols] packed on the device
    fn pack(s: &Arc<CudaStream>, f: &CudaFunction, rm: &[u16], rows: usize, cols: usize) -> Result<Self> {
        ensure!(cols.is_multiple_of(16) && rm.len() == rows * cols, "a bf16 matrix of {rows} x {cols}");
        let rm = s.clone_htod(rm)?;
        let tiles = rows.div_ceil(16) * (cols / 16);
        let p: CudaSlice<u8> = s.alloc_zeros(tiles * 512)?;
        let (src, dst, (r, c)) = (P::of(s, &rm), P::of(s, &p), (rows as i32, cols as i32));
        let mut l = s.launch_builder(f);
        l.arg(&src.0).arg(&dst.0).arg(&r).arg(&c);
        unsafe { l.launch(cfg((tiles, 1, 1), 32)) }?;
        s.synchronize()?;
        Ok(Tc { p, rows, cols, q8: false })
    }

    /// GGUF Q8_0 rows (`cols / 32` blocks of 34 bytes each: an f16 scale, 32 int8) in Q8B blocks: per 16 rows and 32
    /// columns the lanes' A fragments of the two 16 x 16 tiles, then the 16 rows' scales (Inkling's Tc::q8)
    fn q8(s: &Arc<CudaStream>, data: &[u8], rows: usize, cols: usize) -> Result<Self> {
        Ok(Tc { p: s.clone_htod(&q8_pack(data, rows, cols)?)?, rows, cols, q8: true })
    }
}

/// GGUF Q8_0 rows in Tc::q8's layout: per 16 rows `cols / 32` blocks of Q8B bytes
fn q8_pack(data: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>> {
    {
        ensure!(cols.is_multiple_of(32) && data.len() >= rows * cols / 32 * 34, "a Q8_0 matrix of {rows} x {cols}");
        let (nkb, rb) = (cols / 32, cols / 32 * 34);
        let mut out = vec![0u8; rows.div_ceil(16) * nkb * Q8B];
        for (rt, tile) in out.chunks_mut(nkb * Q8B).enumerate() {
            for kb in 0..nkb {
                let o = &mut tile[kb * Q8B..(kb + 1) * Q8B];
                for r in 0..16 {
                    let row = rt * 16 + r;
                    if row >= rows {
                        continue;
                    }
                    let blk = &data[row * rb + kb * 34..row * rb + kb * 34 + 34];
                    o[512 + 2 * r..514 + 2 * r].copy_from_slice(&blk[..2]);
                    for (c, &v) in blk[2..].iter().enumerate() {
                        let (t, cc) = (c / 16, c % 16);
                        let lane = (r % 8) * 4 + (cc % 8) / 2;
                        let byte = 8 * t + 2 * usize::from(r >= 8) + 4 * usize::from(cc >= 8) + cc % 2;
                        o[lane * 16 + byte] = v;
                    }
                }
            }
        }
        Ok(out)
    }
}

/// The GGUF's tensors and what loading them needs
struct W<'a> {
    g: &'a Gguf,
    s: &'a Arc<CudaStream>,
    pack: &'a CudaFunction,
    pack_iq3: &'a CudaFunction,
}

fn bf16_bits(f: f32) -> u16 {
    half::bf16::from_f32(f).to_bits()
}

impl W<'_> {
    /// A float tensor (F32, F16 or BF16) as f32 values, checking the count
    fn floats(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let (t, _, data) = self.g.get(name)?;
        let v: Vec<f32> = match t {
            Ty::F32 => data.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
            Ty::BF16 => data.as_chunks::<2>().0.iter().map(|c| half::bf16::from_le_bytes(*c).to_f32()).collect(),
            Ty::F16 => data.as_chunks::<2>().0.iter().map(|c| half::f16::from_le_bytes(*c).to_f32()).collect(),
            _ => bail!("{name}: {t:?}, expected a float tensor"),
        };
        ensure!(v.len() == len, "{name}: {} values, expected {len}", v.len());
        Ok(v)
    }

    fn dev(&self, name: &str, len: usize) -> Result<CudaSlice<f32>> {
        Ok(self.s.clone_htod(&self.floats(name, len)?)?)
    }

    /// The matrices `names` (each [rows_i][cols]) stacked by rows as one product's matrix; all Q8_0 or all of float
    /// types (as bf16)
    fn tc(&self, names: &[String], cols: usize) -> Result<Tc> {
        let parts = names.iter().map(|n| self.g.get(n).with_context(|| n.clone())).collect::<Result<Vec<_>>>()?;
        let mut rows = 0;
        for ((_, d, _), n) in parts.iter().zip(names) {
            ensure!(d.len() == 2 && d[0] == cols, "{n}: dims {d:?}, expected {cols} columns");

            rows += d[1];
        }
        if parts.iter().all(|p| p.0 == Ty::Q8_0) {
            if parts.len() == 1 {
                return Tc::q8(self.s, parts[0].2, rows, cols);
            }
            let data: Vec<u8> = parts.iter().flat_map(|p| p.2.iter().copied()).collect();
            return Tc::q8(self.s, &data, rows, cols);
        }
        let mut v = Vec::with_capacity(rows * cols);
        for (n, (t, d, data)) in names.iter().zip(&parts) {
            match t {
                Ty::BF16 | Ty::F16 | Ty::F32 => v.extend(self.floats(n, d[0] * d[1])?.into_iter().map(bf16_bits)),
                _ => gsq::dense(*t, data, &mut v).with_context(|| n.clone())?,
            }
        }
        Tc::pack(self.s, self.pack, &v, rows, cols)
    }

    fn tc1(&self, name: &str, cols: usize) -> Result<Tc> {
        self.tc(&[name.to_string()], cols)
    }

    /// Columns [c0, c0 + nc) of a Q8_0 matrix of `cols` columns
    fn tc_cols(&self, name: &str, cols: usize, c0: usize, nc: usize) -> Result<Tc> {
        let (t, d, data) = self.g.get(name)?;
        ensure!(t == Ty::Q8_0 && d.len() == 2 && d[0] == cols && c0 % 32 == 0 && nc % 32 == 0, "{name}: {t:?} {d:?}");
        let (rows, rb) = (d[1], cols / 32 * 34);
        let mut v = Vec::with_capacity(rows * nc / 32 * 34);
        for r in 0..rows {
            v.extend_from_slice(&data[r * rb + c0 / 32 * 34..r * rb + (c0 + nc) / 32 * 34]);
        }
        Tc::q8(self.s, &v, rows, nc)
    }

    /// An expert tensor [NE][rows][cols] as Q4_K rows on the device (a Q8_0 one requantized: the MTP's)
    fn experts(&self, name: &str, rows: usize, cols: usize) -> Result<CudaSlice<u8>> {
        let (t, d, data) = self.g.get(name)?;
        ensure!(d == [cols, rows, NE], "{name}: dims {d:?}, expected [{cols}, {rows}, {NE}]");
        match t {
            Ty::IQ3_S => {
                let blocks = NE * rows * cols / 256;
                ensure!(blocks.is_multiple_of(8) && data.len() == blocks * 110, "{name}: invalid IQ3_S shape");
                let raw = self.s.clone_htod(data)?;
                let p = self.s.alloc_zeros::<u8>(blocks * Q4K)?;
                let (src, dst) = (P::of(self.s, &raw), P::of(self.s, &p));
                let mut launch = self.s.launch_builder(self.pack_iq3);
                launch.arg(&src.0).arg(&dst.0);
                unsafe { launch.launch(cfg((blocks / 8, 1, 1), 256)) }?;
                self.s.synchronize()?;
                Ok(p)
            }
            Ty::Q4_K | Ty::IQ3_XXS | Ty::IQ2_S | Ty::IQ2_XS | Ty::IQ2_XXS | Ty::IQ1_M => Ok(self.s.clone_htod(data)?),
            Ty::Q8_0 => Ok(self.s.clone_htod(&q8_to_q4k(data, NE * rows, cols))?),
            _ => bail!("{name}: {t:?} experts"),
        }
    }
}

/// Q8_0 rows requantized to Q4_K (per sub-block of 32 its range in 15 steps, the 6-bit scales and mins of a block
/// relative to their largest): for the MTP's experts, whose drafts the model checks
fn q8_to_q4k(data: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let (rb, ob) = (cols / 32 * 34, cols / 256 * Q4K);
    let mut out = vec![0u8; rows * ob];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let per = rows.div_ceil(threads);
    std::thread::scope(|sc| {
        for (i, chunk) in out.chunks_mut(per * ob).enumerate() {
            sc.spawn(move || {
                let mut x = [0f32; 256];
                for (j, orow) in chunk.chunks_mut(ob).enumerate() {
                    let row = &data[(i * per + j) * rb..(i * per + j + 1) * rb];
                    for (b, blk) in orow.chunks_mut(Q4K).enumerate() {
                        for (k, q) in row[b * 8 * 34..(b + 1) * 8 * 34].chunks(34).enumerate() {
                            let d = half::f16::from_le_bytes([q[0], q[1]]).to_f32();
                            for c in 0..32 {
                                x[32 * k + c] = q[2 + c] as i8 as f32 * d;
                            }
                        }
                        q4k_block(&x, blk);
                    }
                }
            });
        }
    });
    out
}

fn q4k_block(x: &[f32; 256], out: &mut [u8]) {
    let (mut sc, mut mn) = ([0f32; 8], [0f32; 8]);
    for j in 0..8 {
        let s = &x[32 * j..32 * j + 32];
        let lo = s.iter().fold(0f32, |a, &v| a.min(v));
        let hi = s.iter().fold(lo, |a, &v| a.max(v));
        (sc[j], mn[j]) = ((hi - lo) / 15.0, -lo);
    }
    let d = sc.iter().fold(0f32, |a, &v| a.max(v)) / 63.0;
    let dmin = mn.iter().fold(0f32, |a, &v| a.max(v)) / 63.0;
    let (dh, mh) = (half::f16::from_f32(d), half::f16::from_f32(dmin));
    let (df, mf) = (dh.to_f32(), mh.to_f32());
    let q6 = |v: f32, by: f32| if by > 0.0 { (v / by).round().clamp(0.0, 63.0) as u8 } else { 0 };
    let (is, im): (Vec<u8>, Vec<u8>) = (0..8).map(|j| (q6(sc[j], df), q6(mn[j], mf))).unzip();
    out.fill(0);
    out[0..2].copy_from_slice(&dh.to_le_bytes());
    out[2..4].copy_from_slice(&mh.to_le_bytes());
    let s = &mut out[4..16];
    for j in 0..8 {
        if j < 4 {
            s[j] = is[j] & 63;
            s[j + 4] = im[j] & 63;
        } else {
            s[j + 4] = (is[j] & 0xF) | ((im[j] & 0xF) << 4);
            s[j - 4] |= (is[j] >> 4) << 6;
            s[j] |= (im[j] >> 4) << 6;
        }
    }
    for j in 0..8 {
        let (dl, ml) = (df * is[j] as f32, mf * im[j] as f32);
        for i in 0..32 {
            let q = if dl > 0.0 { ((x[32 * j + i] + ml) / dl).round().clamp(0.0, 15.0) as u8 } else { 0 };
            let byte = 16 + 32 * (j / 2) + i;
            out[byte] |= if j % 2 == 0 { q } else { q << 4 };
        }
    }
}

/// A hyper-connection mix's weights: the streams' norm [HC][H] (1 + w), [down; inject] (HC_LR + HC rows, or HC_LR:
/// the final mix) and up [HCW][HC_LR]
struct Hc {
    norm: CudaSlice<f32>,
    down: Tc,
    up: Tc,
}

impl Hc {
    fn load(w: &W, norm: &str, down: &str, up: &str) -> Result<Self> {
        let down = w.tc1(down, HCW)?;
        ensure!(down.rows == HC_LR || down.rows == HC_LR + HC, "{norm}: a mix of {} rows", down.rows);
        Ok(Hc { norm: w.dev(norm, HCW)?, down, up: w.tc1(up, HC_LR)? })
    }
}

enum Mixer {
    Delta(DeltaNet),
    Attn(Attn),
}

struct Ple {
    /// [ple_key; ple_value]: [HCW + H][H]
    kv: Tc,
    norm_key: CudaSlice<f32>,
    norm_query: CudaSlice<f32>,
    norm_conv: CudaSlice<f32>,
    /// [HCW][4]
    conv: CudaSlice<f32>,
}

struct Layer {
    mixer: Mixer,
    hc_attn: Hc,
    hc_ffn: Hc,
    /// [attn_qkv_gate] (DeltaNet: qkv, then z) or [attn_q; attn_k; attn_v]
    in_proj: Tc,
    /// DeltaNet: [beta; alpha]; attention: QSA's indexer [q (4 heads); k] [QI][H]
    ba: Option<Tc>,
    out_proj: Tc,
    /// f32 [NE][H]
    router: CudaSlice<f32>,
    // Kernel names for raw IQ rows. None selects the Q4_K path.
    iq: Option<(&'static str, &'static str)>,
    /// Q4_K or IQ: gate, up [NE][FF][H]; down [NE][H][FF]
    gate: CudaSlice<u8>,
    up: CudaSlice<u8>,
    down: CudaSlice<u8>,
    /// the shared expert: [gate; up] [2 FF][H], down [H][FF], its gate f32 [H]
    sh_gu: Tc,
    sh_down: Tc,
    sh_gate: CudaSlice<f32>,
    ple: Option<Ple>,
}

impl Layer {
    fn load(w: &W, pool: &Arc<Pool>, i: usize, slots: usize, max_ctx: usize) -> Result<Self> {
        let n = |x: &str| format!("blk.{i}.{x}");
        let attn = w.g.has(&n("attn_q.weight"));
        let (mixer, in_proj, ba, out_proj) = if attn {
            let a = Attn::new(
                w.s,
                pool,
                w.floats(&n("attn_q_norm.weight"), HD)?,
                w.floats(&n("attn_k_norm.weight"), HD)?,
                w.floats(&n("indexer.q_norm.weight"), 128)?,
                w.floats(&n("indexer.k_norm.weight"), 128)?,
                slots,
                max_ctx,
            )?;
            let inp = w.tc(&[n("attn_q.weight"), n("attn_k.weight"), n("attn_v.weight")], H)?;
            ensure!(inp.rows == ATTN_IN, "blk.{i}: attention in-projection of {} rows", inp.rows);
            let idx = w.tc(&[n("indexer.q_proj.weight"), n("indexer.k_proj.weight")], H)?;
            ensure!(idx.rows == attn::QI, "blk.{i}: indexer of {} rows", idx.rows);
            (Mixer::Attn(a), inp, Some(idx), w.tc1(&n("attn_output.weight"), MIX)?)
        } else {
            // A = -exp(A_log) as stored; the kernels take A_log
            let a: Vec<f32> = w.floats(&n("ssm_a"), LV_HEADS)?.iter().map(|a| (-a).ln()).collect();
            let d = DeltaNet::new(
                w.s,
                pool,
                (
                    w.floats(&n("ssm_conv1d.weight"), LQKV * CONV_K)?,
                    a,
                    w.floats(&n("ssm_dt.bias"), LV_HEADS)?,
                    w.floats(&n("ssm_norm.weight"), LVD)?,
                ),
                slots,
            )?;
            let inp = w.tc1(&n("attn_qkv_gate.weight"), H)?;
            ensure!(inp.rows == DELTA_IN, "blk.{i}: DeltaNet in-projection of {} rows", inp.rows);
            let ba = w.tc1(&n("ssm_beta_alpha.weight"), H)?;
            ensure!(ba.rows == 2 * LV_HEADS, "blk.{i}: beta / alpha of {} rows", ba.rows);
            (Mixer::Delta(d), inp, Some(ba), w.tc1(&n("ssm_out.weight"), MIX)?)
        };
        let hc = |p: &str| {
            Hc::load(w, &n(&format!("hc_{p}_norm.weight")), &n(&format!("hc_{p}_down_inject.weight")), &n(&format!("hc_{p}_up.weight")))
        };
        let ple = match w.g.has(&n("ple_key.weight")) {
            true => Some(Ple {
                kv: w.tc(&[n("ple_key.weight"), n("ple_value.weight")], H)?,
                norm_key: w.dev(&n("ple_norm_key.weight"), HCW)?,
                norm_query: w.dev(&n("ple_norm_query.weight"), HCW)?,
                norm_conv: w.dev(&n("ple_norm_conv.weight"), HCW)?,
                conv: w.dev(&n("ple_conv1d.weight"), HCW * 4)?,
            }),
            false => None,
        };
        let gate_ty = w.g.get(&n("ffn_gate_exps.weight"))?.0;
        let up_ty = w.g.get(&n("ffn_up_exps.weight"))?.0;
        let down_ty = w.g.get(&n("ffn_down_exps.weight"))?.0;
        ensure!(gate_ty == up_ty, "layer {i}: different gate and up formats");
        let iq = match (iq_kernels(gate_ty), iq_kernels(down_ty)) {
            (None, None) => None,
            (Some((up, _)), Some((_, down))) => Some((up, down)),
            _ => bail!("layer {i}: incompatible experts {gate_ty:?}/{down_ty:?}"),
        };
        Ok(Layer {
            iq,
            mixer,
            hc_attn: hc("attn")?,
            hc_ffn: hc("ffn")?,
            in_proj,
            ba,
            out_proj,
            router: w.dev(&n("ffn_gate_inp.weight"), NE * H)?,
            gate: w.experts(&n("ffn_gate_exps.weight"), FF, H)?,
            up: w.experts(&n("ffn_up_exps.weight"), FF, H)?,
            down: w.experts(&n("ffn_down_exps.weight"), H, FF)?,
            sh_gu: w.tc(&[n("ffn_gate_shexp.weight"), n("ffn_up_shexp.weight")], H)?,
            sh_down: w.tc1(&n("ffn_down_shexp.weight"), FF)?,
            sh_gate: w.dev(&n("ffn_gate_inp_shexp.weight"), H)?,
            ple,
        })
    }
}

/// Step activations and scratch, sized for MAX_TOK tokens (the MTP's eh_proj for ROWS)
pub struct Bufs {
    /// the residual streams [n][HC][H]
    res: CudaSlice<f32>,
    /// the streams normed [n][HCW] (and the MTP's normed hidden states)
    xn: CudaSlice<f32>,
    /// the gates' up products [n][HCW]
    g: CudaSlice<f32>,
    /// [down; inject] products [n][HC_LR + HC], silu(down / HC) [n][HC_LR], 2 sigmoid(inject / HC) [n][HC]
    p: CudaSlice<f32>,
    lo: CudaSlice<f32>,
    inj: CudaSlice<f32>,
    /// a block's input [n][H] and output [n][H]
    x: CudaSlice<f32>,
    out: CudaSlice<f32>,
    /// the mixers' in-projection [n][DELTA_IN] (one split), DeltaNet's [beta; alpha] [n][2 LV_HEADS]
    pub part: CudaSlice<f32>,
    pub ba: CudaSlice<f32>,
    /// the shared expert's gates of a small step's MoE [n]
    pub sg: CudaSlice<f32>,
    /// QSA's indexer product [n][QI]
    pub iq: CudaSlice<f32>,
    /// the mixer's raw output and DeltaNet's normed one [n][MIX]
    pub o: CudaSlice<f32>,
    pub mix: CudaSlice<f32>,
    pub attn: attn::Scratch,
    pub cv: CudaSlice<f32>,
    /// MoE: router logits [n][NE], the pairs' experts and weights [n][TOPK], their slots, the slots' pairs, the work
    /// items (expert, first tile, tiles), their count and the tiles'
    rl: CudaSlice<f32>,
    idx: CudaSlice<i32>,
    wt: CudaSlice<f32>,
    slot: CudaSlice<i32>,
    pair: CudaSlice<i32>,
    iexp: CudaSlice<i32>,
    it0: CudaSlice<i32>,
    itn: CudaSlice<i32>,
    ni: CudaSlice<i32>,
    /// B fragments (grp_pack, tcg_pack), the experts' SwiGLU [slot][FF] and outputs [slot][H]
    xp: CudaSlice<u8>,
    act: CudaSlice<f32>,
    ey: CudaSlice<f32>,
    /// the shared expert: [gate; up] [n][2 FF], SwiGLU [n][FF], output [n][H]
    gu: CudaSlice<f32>,
    sa: CudaSlice<f32>,
    sh: CudaSlice<f32>,
    /// PLE: the n-gram embeddings [n][H] (from the host), [key; value] [n][HCW + H], the gated value and the conv's
    /// input [n][HCW], the conv's inputs per slot at the last PLE_CR positions [slot][PLE_CR][HCW]
    ple_emb: CudaSlice<f32>,
    pkv: CudaSlice<f32>,
    gv: CudaSlice<f32>,
    gn: CudaSlice<f32>,
    ring: CudaSlice<f32>,
    /// the output rows' normed streams [MAX_OUT][HCW]
    xo: CudaSlice<f32>,
}

/// The mixers' kernels
pub struct MixKernels {
    attn: attn::Kernels,
    delta: deltanet::Kernels,
}

/// What a mixer reads besides its own weights and state
pub struct Ctx<'a> {
    s: &'a Arc<CudaStream>,
    st: &'a Step,
    b: &'a Bufs,
    k: &'a MixKernels,
}

/// The MTP layer (multi-token prediction; the draft model): res = eh_proj([enorm e(t_{q+1}); hnorm_s h_q,s]) per stream,
/// one attention + MoE layer over the MTP's own positions (its own KV cache), its final mix, the model's output layer.
/// h_q: the model's residual streams before its final mix, or for further drafts the MTP's own.
struct Mtp {
    layer: Layer,
    /// eh_proj's columns for the embedding and for a stream's hidden state, [H][H] each
    eh_e: Tc,
    eh_h: Tc,
    enorm: CudaSlice<f32>,
    hnorm: CudaSlice<f32>,
    head: Hc,
    /// per MTP token: the row of the residual streams (of the step before) its hidden state comes from
    rows: CudaSlice<i32>,
}

/// The PLE's n-gram hash (llama.cpp's llm_graph_input_qwen4exp_ple): per n-gram size n = 2, 3 the tokens' products
/// with the multipliers xor'ed, its heads' rows `mixed % vocab + offset`
struct PleHash {
    mult: Vec<u64>,
    offs: Vec<u64>,
    vocab: Vec<u64>,
    eos: u32,
}

impl PleHash {
    fn rows(&self, ctx: [u32; 3]) -> [u64; PLE_HEADS] {
        let mut r = [0u64; PLE_HEADS];
        for n in 2..=3 {
            let mut m = (ctx[0] as u64).wrapping_mul(self.mult[0]);
            for j in 1..n {
                m ^= (ctx[j] as u64).wrapping_mul(self.mult[j]);
            }
            for g in 0..PLE_HEADS / 2 {
                let h = (n - 2) * PLE_HEADS / 2 + g;
                r[h] = m % self.vocab[h] + self.offs[h];
            }
        }
        r
    }
}

/// CUDA graph key: the step's shape, the attention's key splits, and for an MTP step whether its hidden states are its
/// own (None: a step of the model)
type GraphKey = ([usize; 6], (usize, usize, usize, usize, bool), Option<bool>);

pub struct Model {
    s: Arc<CudaStream>,
    k: HashMap<&'static str, CudaFunction>,
    mk: MixKernels,
    pool: Arc<Pool>,
    st: Step,
    b: Bufs,
    layers: Vec<Layer>,
    /// token_embd (Q8_0 rows) in host memory mapped for the device
    embed: HostMapped,
    embed_kernel: &'static str,
    head: Hc,
    output: Tc,
    mtp: Option<Mtp>,
    /// the DFlash 2 drafter (dflash2/ in the model directory), used instead of the MTP layer
    df: Option<dflash::DFlash>,
    graphs: Graphs<GraphKey>,
    /// the model's files (the PLE table is read from them per step)
    g: Gguf,
    hash: PleHash,
    /// per slot: its tokens by position (MISSING where unknown), for the PLE's n-grams
    hist: Vec<Vec<u32>>,
    /// the PLE's embeddings of the last step (host scratch)
    ple_host: Vec<f32>,
    /// QWENNY_QWEN4_DUMP: steps run without graphs, printing the residual streams after each layer (as llama.cpp's
    /// llama-eval-callback names them: l_last-i) and the logits' first values
    dump: bool,
    /// QWENNY_PROF=1: every kernel timed with events (graphs off), per step size (as Inkling's)
    prof: Option<crate::cuda::inkling::Prof>,
}

/// The GGUF files of `dir`: the model's first (or only) file and the MTP sidecar (mtp-*.gguf)
fn gguf_files(dir: &Path) -> Result<(std::path::PathBuf, Option<std::path::PathBuf>)> {
    let mut names: Vec<_> = fs::read_dir(dir)?.filter_map(|e| e.ok().map(|e| e.path())).collect();
    names.sort();
    let is = |p: &std::path::PathBuf, mtp: bool| {
        let n = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        n.ends_with(".gguf") && n.starts_with("mtp-") == mtp && (mtp || !n.contains("-of-") || n.contains("-00001-of-"))
    };
    let main = names.iter().find(|p| is(p, false)).with_context(|| format!("{}: no GGUF file", dir.display()))?;
    Ok((main.clone(), names.iter().find(|p| is(p, true)).cloned()))
}

impl Model {
    pub fn load(dir: &Path, max_ctx: usize, slots: usize) -> Result<Self> {
        ensure!(max_ctx.is_multiple_of(64) && max_ctx > 0, "context {max_ctx}: a multiple of 64");
        let (main, mtp_file) = gguf_files(dir)?;
        let g = Gguf::open(&main)?;
        let arch = match g.meta.get("general.architecture") {
            Some(crate::gguf::Value::Str(a)) => a.clone(),
            other => bail!("{}: architecture {other:?}", main.display()),
        };
        ensure!(arch == "qwen4exp", "{}: a {arch} GGUF, expected qwen4exp", main.display());
        for (key, want) in [
            ("block_count", LAYERS + match g.meta.get("qwen4exp.nextn_predict_layers") {
                Some(crate::gguf::Value::Int(1)) => 1, // embedded MTP, not part of the target
                _ => 0,
            }),
            ("embedding_length", H),
            ("attention.head_count", NH),
            ("attention.head_count_kv", NKV),
            ("attention.key_length", HD),
            ("expert_count", NE),
            ("expert_used_count", TRAIN_TOPK),
            ("expert_feed_forward_length", FF),
            ("hyper_connection.count", HC),
            ("hyper_connection.low_rank", HC_LR),
            ("rope.dimension_count", ROT),
            ("ssm.state_size", LKD),
            ("ssm.group_count", LK_HEADS),
            ("ssm.time_step_rank", LV_HEADS),
        ] {
            let v = g.ints(&format!("qwen4exp.{key}"))?;
            ensure!(v == [want as i64], "qwen4exp.{key} = {v:?}, this engine runs {want}");
        }
        let hash = PleHash {
            mult: g.ints("qwen4exp.ple.layer_multipliers")?.iter().map(|&v| v as u64).collect(),
            offs: g.ints("qwen4exp.ple.head_offsets")?.iter().map(|&v| v as u64).collect(),
            vocab: g.ints("qwen4exp.ple.head_vocab_sizes")?.iter().map(|&v| v as u64).collect(),
            eos: g.ints("qwen4exp.ple.eos_token_id")?[0] as u32,
        };
        ensure!(
            hash.mult.len() == 3 && hash.offs.len() == PLE_HEADS && hash.vocab.len() == PLE_HEADS,
            "PLE: {} multipliers, {} heads",
            hash.mult.len(),
            hash.offs.len()
        );
        ensure!(g.ints("qwen4exp.ple.layers")? == [PLE_LAYER as i64], "PLE layers");
        let (s, m) = core::open(include_str!(concat!(env!("OUT_DIR"), "/qwen4.ptx")))?;
        let mut k = HashMap::new();
        for &n in KERNELS {
            k.insert(n, m.load_function(n).with_context(|| format!("kernel {n}"))?);
        }
        let mk = MixKernels { attn: attn::Kernels::load(&m)?, delta: deltanet::Kernels::load(&m)? };
        let pool = Pool::new(&s)?;
        if std::env::var_os("QWENNY_MEM").is_some() { s.synchronize()?; eprintln!("qwen4: {} MiB of device memory free ({})", cudarc::driver::result::mem_get_info()?.0 >> 20, "before the weights"); }
        let w = W { g: &g, s: &s, pack: &k["tc_pack"], pack_iq3: &k["pack_iq3"] };
        let t0 = std::time::Instant::now();
        let layers = (0..LAYERS)
            .map(|i| Layer::load(&w, &pool, i, slots, max_ctx).with_context(|| format!("layer {i}")))
            .collect::<Result<Vec<_>>>()?;
        ensure!(layers[PLE_LAYER].ple.is_some(), "no PLE weights in layer {PLE_LAYER}");
        let (t, d, data) = g.get("token_embd.weight")?;
        ensure!(matches!(t, Ty::Q8_0 | Ty::BF16) && d == [H, VOCAB], "token_embd: {t:?} {d:?}");
        let embed_kernel = if t == Ty::BF16 { "embed_bf" } else { "embed" };
        let embed = HostMapped::new(&s, data)?;
        let head = Hc::load(&w, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight")?;
        let output = w.tc1("output.weight", H)?;
        ensure!(output.rows == VOCAB, "output: {} rows", output.rows);
        let (t, d, _) = g.get("per_layer_token_embd.weight")?;
        ensure!(matches!(t, Ty::IQ4_NL | Ty::Q8_0) && d.len() == 2 && d[0] == PLE_DIM, "per_layer_token_embd: {t:?} {d:?}");
        let (ple_rows, end) = (d[1] as u64, hash.offs.iter().zip(&hash.vocab).map(|(o, v)| o + v).max().unwrap());
        ensure!(end <= ple_rows, "PLE rows up to {end} of a table of {ple_rows}");
        // the table is read a few rows a token: no read-ahead
        if let Ok((mm, off, len)) = g.span("per_layer_token_embd.weight") {
            let _ = mm.advise_range(memmap2::Advice::Random, off, len);
        }
        // the DFlash 2 drafter takes the MTP layer's place (QWENNY_QWEN4_DRAFT=mtp keeps the MTP layer)
        let use_df = dflash::files(dir).is_some() && std::env::var("QWENNY_QWEN4_DRAFT").as_deref() != Ok("mtp");
        let mtp = match &mtp_file {
            Some(f) if !use_df => {
                let mg = Gguf::open(f)?;
                let mw = W { g: &mg, s: &s, pack: &k["tc_pack"], pack_iq3: &k["pack_iq3"] };
                let i = LAYERS;
                let n = |x: &str| format!("blk.{i}.{x}");
                Some(Mtp {
                    layer: Layer::load(&mw, &pool, i, slots, max_ctx).context("the MTP layer")?,
                    eh_e: mw.tc_cols(&n("nextn.eh_proj.weight"), 2 * H, 0, H)?,
                    eh_h: mw.tc_cols(&n("nextn.eh_proj.weight"), 2 * H, H, H)?,
                    enorm: mw.dev(&n("nextn.enorm.weight"), H)?,
                    hnorm: mw.dev(&n("nextn.hnorm.weight"), HCW)?,
                    head: Hc::load(
                        &mw,
                        &n("nextn.hc_head_norm.weight"),
                        &n("nextn.hc_head_down.weight"),
                        &n("nextn.hc_head_up.weight"),
                    )?,
                    rows: s.alloc_zeros(MAX_TOK)?,
                })
            }
            _ => None,
        };
        let df = match use_df {
            true => Some(dflash::DFlash::load(&s, &k["tc_pack"], &g, dir, slots, LAYERS).context("the DFlash 2 drafter")?),
            false => None,
        };
        eprintln!("qwen4: weights loaded in {:.1} s", t0.elapsed().as_secs_f64());
        if std::env::var_os("QWENNY_MEM").is_some() { s.synchronize()?; eprintln!("qwen4: {} MiB of device memory free ({})", cudarc::driver::result::mem_get_info()?.0 >> 20, "after the weights and the drafter"); }
        let z = |n: usize| s.alloc_zeros::<f32>(n);
        let zi = |n: usize| s.alloc_zeros::<i32>(n);
        let (mt, mi) = (max_tiles(MAX_TOK), max_items(MAX_TOK));
        let b = Bufs {
            res: z(MAX_TOK * HCW)?,
            xn: z(MAX_TOK * HCW)?,
            g: z(MAX_TOK * HCW)?,
            p: z((MAX_TOK * (HC_LR + HC)).max(HC_Z_TOK * HC_Z_MAX * (HC_LR + HC)))?,
            lo: z(MAX_TOK * HC_LR)?,
            inj: z(MAX_TOK * HC)?,
            x: z(MAX_TOK * H)?,
            out: z(ROWS.max(MAX_TOK) * H)?,
            part: z(MAX_TOK * DELTA_IN.max(ATTN_IN))?,
            ba: z(MAX_TOK * 2 * LV_HEADS)?,
            iq: z(MAX_TOK * attn::QI)?,
            sg: z(MAX_TOK)?,
            o: z(MAX_TOK * MIX)?,
            mix: z(MAX_TOK * MIX)?,
            attn: attn::Scratch::new(&s, max_ctx)?,
            cv: z(MAX_TOK * deltanet::cv_width())?,
            rl: z(MAX_TOK * NE)?,
            idx: zi(MAX_TOK * TOPK)?,
            wt: z(MAX_TOK * TOPK)?,
            slot: zi(MAX_TOK * TOPK)?,
            pair: zi(mt * 8)?,
            iexp: zi(mi)?,
            it0: zi(mi)?,
            itn: zi(mi)?,
            ni: zi(2)?,
            // grp_pack's tiles of H columns; tcg_pack's of HCW columns for MAX_TOK tokens (the same for ROWS of H)
            xp: s.alloc_zeros((mt * (H / 16) * 32 * 8).max(MAX_TOK / 8 * (HCW / 16) * 32 * 8))?,
            act: z(mt * 8 * FF)?,
            ey: z(mt * 8 * H)?,
            gu: z(MAX_TOK * 2 * FF)?,
            sa: z(MAX_TOK * FF)?,
            sh: z(MAX_TOK * H)?,
            ple_emb: z(MAX_TOK * H)?,
            pkv: z(MAX_TOK * (HCW + H))?,
            gv: z(MAX_TOK * HCW)?,
            gn: z(MAX_TOK * HCW)?,
            ring: z(slots * PLE_CR * HCW)?,
            xo: z(MAX_OUT * HCW)?,
        };
        let st = Step::new(&s, &m, slots, max_ctx, VOCAB, attn::segments(NH / NKV))?;
        let graphs = Graphs::new(Some(pool.clone()));
        let model = Model {
            k,
            mk,
            st,
            b,
            layers,
            embed,
            embed_kernel,
            head,
            output,
            mtp,
            df,
            graphs,
            hash,
            hist: vec![Vec::new(); slots],
            ple_host: Vec::new(),
            dump: std::env::var_os("QWENNY_QWEN4_DUMP").is_some(),
            prof: std::env::var_os("QWENNY_PROF").map(|_| Default::default()),
            g,
            pool,
            s,
        };
        model.s.synchronize()?;
        let (free, _) = cudarc::driver::result::mem_get_info()?;
        if std::env::var_os("QWENNY_MEM").is_some() { eprintln!("qwen4: {} MiB of device memory free (after the work buffers)", free >> 20); }
        let room = free.saturating_sub(PAGE_RESERVE);
        model.pool.set_budget(room / model.pool.page() + model.pool.usage().0);
        model.pool.fill()?;
        let (page, (_, budget)) = (model.pool.page(), model.pool.usage());
        eprintln!(
            "cache: {:.1} GiB of device memory for the slots' KV and DeltaNet states ({} tokens of KV)",
            (budget * page) as f64 / 1073741824.0,
            budget * page / model.kv_bytes_per_token()
        );
        Ok(model)
    }

    fn p<T>(&self, b: &CudaSlice<T>) -> P {
        P::of(&self.s, b)
    }

    /// `f`'s launches timed as one entry `name` (QWENNY_PROF)
    fn timed(&self, name: &str, f: impl FnOnce() -> Result<()>) -> Result<()> {
        let Some(p) = &self.prof else { return f() };
        let ev = || self.s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT));
        let a = ev()?;
        f()?;
        p.pending.borrow_mut().push((name.to_string(), a, ev()?));
        Ok(())
    }

    fn go(&self, name: &str, grid: (usize, usize, usize), block: usize, args: &[A]) -> Result<()> {
        self.timed(name, || self.launch(name, grid, block, args))
    }

    fn launch(&self, name: &str, grid: (usize, usize, usize), block: usize, args: &[A]) -> Result<()> {
        let f = self.k.get(name).with_context(|| format!("kernel {name}"))?;
        let mut l = self.s.launch_builder(f);
        for a in args {
            match a {
                A::P(p) => l.arg(&p.0),
                A::I(v) => l.arg(v),
            };
        }
        unsafe { l.launch(cfg(grid, block)) }?;
        Ok(())
    }

    /// y[n][rows] (+)= x[n][cols] . w^T
    #[allow(clippy::too_many_arguments)]
    fn mm(&self, x: P, w: &Tc, y: P, n: usize, rows: usize, cols: usize, add: bool) -> Result<()> {
        ensure!(w.rows == rows && w.cols == cols, "a product of {rows} x {cols} with a {} x {} matrix", w.rows, w.cols);
        let pw = self.p(&w.p);
        if n >= 64 && std::env::var_os("QWENNY_TCG_OFF").is_none() {
            let xp = self.p(&self.b.xp);
            ensure!(n.div_ceil(8) * (cols / 16) <= MAX_TOK / 8 * (HCW / 16), "a product of {n} x {cols} inputs");
            self.go("tcg_pack", (n.div_ceil(8), 1, 1), 256, &[A::P(x), A::I(cols as i32), A::I(n as i32), A::I(cols as i32), A::P(xp)])?;
            let args =
                [A::P(xp), A::P(pw), A::P(y), A::I(n as i32), A::I(rows as i32), A::I(cols as i32), A::I(add as i32)];
            if w.q8 {
                return self.go("tcg2_q8", (rows.div_ceil(128), n.div_ceil(64), 1), 256, &args);
            }
            return self.go("tcg_mm", (rows.div_ceil(16), n.div_ceil(64), 1), 256, &args);
        }
        // add: bit 0 accumulate, bit 1 a Q8_0 matrix
        let flags = add as i32 | if w.q8 { 2 } else { 0 };
        let args = [A::P(x), A::P(pw), A::P(y), A::I(n as i32), A::I(rows as i32), A::I(cols as i32), A::I(flags)];
        let tiles = rows.div_ceil(16);
        let ks = k_split(tiles, cols);
        let (sfx, per) = if n > 8 && ks < 32 { ("_t2", 16) } else { ("", 8) };
        let name = format!("tc_r1_k{ks}{sfx}");
        let label = format!("{name} {rows}x{cols}{}", if w.q8 { " q8" } else { "" });
        self.timed(&label, || self.launch(&name, (tiles, n.div_ceil(per), 1), 32 * ks, &args))
    }

    /// y[z][n][rows] = the z partial products of x[n][cols] . w^T over K in z parts (decode-sized steps: n <= 8),
    /// ks warps a block
    #[allow(clippy::too_many_arguments)]
    fn mm_z(&self, x: P, w: &Tc, y: P, n: usize, rows: usize, cols: usize, ks: usize, z: usize) -> Result<()> {
        ensure!(w.rows == rows && w.cols == cols && n <= 8, "a split product of {n} x {rows} x {cols}");
        let flags = if w.q8 { 2 } else { 0 };
        let args = [A::P(x), A::P(self.p(&w.p)), A::P(y), A::I(n as i32), A::I(rows as i32), A::I(cols as i32), A::I(flags)];
        let name = format!("tc_r1_k{ks}");
        let label = format!("{name} {rows}x{cols}{} z{z}", if w.q8 { " q8" } else { "" });
        self.timed(&label, || self.launch(&name, (rows.div_ceil(16), 1, z), 32 * ks, &args))
    }

    /// A hyper-connection mix of the residual streams into the block input `x` (with `combine`, the last block's output
    /// joins the streams first), its inject weights to `inj`
    fn hc_pre(&self, hc: &Hc, n: usize, combine: bool) -> Result<()> {
        let b = &self.b;
        let out = if combine { self.p(&b.out) } else { P(0) };
        self.go("hc_norm", (HC, n, 1), 256, &[A::P(self.p(&b.res)), A::P(out), A::P(self.p(&b.inj)), A::P(self.p(&hc.norm)), A::P(self.p(&b.xn))])?;
        self.hc_gates(hc, self.p(&b.xn), n)
    }

    /// The gates of a mix on normed streams `xn` [n][HCW] and the block input from them into `x`
    fn hc_gates(&self, hc: &Hc, xn: P, n: usize) -> Result<()> {
        let b = &self.b;
        let rows = hc.down.rows;
        // small steps: the down product's K over z blocks too (its few row tiles would leave most SMs idle), the
        // partial products summed by hc_lo
        let (ks, z) = if n <= HC_Z_TOK { hc_split() } else { (0, 1) };
        if z > 1 {
            self.mm_z(xn, &hc.down, self.p(&b.p), n, rows, HCW, ks, z)?;
        } else {
            self.mm(xn, &hc.down, self.p(&b.p), n, rows, HCW, false)?;
        }
        let inj = if rows > HC_LR { self.p(&b.inj) } else { P(0) };
        let args = [A::P(self.p(&b.p)), A::I(rows as i32), A::P(self.p(&b.lo)), A::P(inj), A::I(z as i32), A::I((n * rows) as i32)];
        self.go("hc_lo", (n, 1, 1), HC_LR, &args)?;
        self.mm(self.p(&b.lo), &hc.up, self.p(&b.g), n, HCW, HC_LR, false)?;
        self.go("hc_mix", (H / 256, n, 1), 256, &[A::P(xn), A::P(self.p(&b.g)), A::P(self.p(&b.x))])
    }

    /// The mixer of layer `l` on `x`, its output to `out`
    fn mixer(&self, l: &Layer, n: usize) -> Result<()> {
        let b = &self.b;
        let c = Ctx { s: &self.s, st: &self.st, b, k: &self.mk };
        let x = self.p(&b.x);
        match &l.mixer {
            Mixer::Delta(d) => {
                self.mm(x, &l.in_proj, self.p(&b.part), n, DELTA_IN, H, false)?;
                self.mm(x, l.ba.as_ref().context("DeltaNet without beta / alpha")?, self.p(&b.ba), n, 2 * LV_HEADS, H, false)?;
                self.timed("deltanet", || d.run(&c, 1, 1))?;
                self.mm(self.p(&b.mix), &l.out_proj, self.p(&b.out), n, H, MIX, false)
            }
            Mixer::Attn(a) => {
                self.mm(x, &l.in_proj, self.p(&b.part), n, ATTN_IN, H, false)?;
                self.mm(x, l.ba.as_ref().context("attention without an indexer")?, self.p(&b.iq), n, attn::QI, H, false)?;
                self.timed("attention", || a.run(&c, 1))?;
                self.mm(self.p(&b.o), &l.out_proj, self.p(&b.out), n, H, MIX, false)
            }
        }
    }

    /// The MoE of layer `l` on `x`, its output to `out`
    fn moe(&self, l: &Layer, n: usize) -> Result<()> {
        let b = &self.b;
        let pp = |x: &CudaSlice<i32>| A::P(self.p(x));
        let (x, ni) = (self.p(&b.x), n as i32);
        let args = [A::P(x), A::P(self.p(&l.router)), A::P(self.p(&b.rl)), A::I(ni)];
        if n >= 64 {
            self.go("router_tile", (NE / 16, n.div_ceil(8), 1), 128, &args)?;
        } else {
            self.go("router", (NE / 2, n, 1), 64, &args[..3])?;
        }
        self.go("topk", (n, 1, 1), NE, &[A::P(self.p(&b.rl)), pp(&b.idx), A::P(self.p(&b.wt))])?;
        let grouped_iq3 = matches!(l.iq, Some(("up_IQ3_S", "down_IQ3_S")));
        if (l.iq.is_some() && !grouped_iq3) || n <= dec_moe_max() {
            let (up, down) = l.iq.unwrap_or(("moe_dec_up", "moe_dec_down"));
            // small steps: each pair its expert's rows, the sum and the shared expert in the down kernel
            let (sg, act) = (A::P(self.p(&b.sg)), A::P(self.p(&b.act)));
            self.go(up, (FF / 16, n * TOPK, 1), 256, &[A::P(self.p(&l.gate)), A::P(self.p(&l.up)), A::P(x), pp(&b.idx), A::P(self.p(&l.sh_gate)), sg, act])?;
            self.mm(x, &l.sh_gu, self.p(&b.gu), n, 2 * FF, H, false)?;
            self.go("swiglu", ((n * FF).div_ceil(256).min(1024), 1, 1), 256, &[A::P(self.p(&b.gu)), A::P(self.p(&b.sa)), A::I(ni)])?;
            self.mm(self.p(&b.sa), &l.sh_down, self.p(&b.sh), n, H, FF, false)?;
            let (sg, act) = (A::P(self.p(&b.sg)), A::P(self.p(&b.act)));
            return self.go(down, (H / 16, n, 1), 128, &[A::P(self.p(&l.down)), act, pp(&b.idx), A::P(self.p(&b.wt)), sg, A::P(self.p(&b.sh)), A::P(self.p(&b.out))]);
        }
        self.go("moe_plan", (1, 1, 1), 1024, &[pp(&b.idx), A::I(ni), pp(&b.slot), pp(&b.pair), pp(&b.iexp), pp(&b.it0), pp(&b.itn), pp(&b.ni)])?;
        let (mt, mi) = (max_tiles(n), max_items(n));
        let xp = A::P(self.p(&b.xp));
        self.go("grp_pack", (mt, 1, 1), 256, &[A::P(x), A::I(H as i32), A::I(0), pp(&b.pair), pp(&b.ni), xp])?;
        let items = [pp(&b.iexp), pp(&b.it0), pp(&b.itn), pp(&b.ni)];
        let mut a = vec![A::P(self.p(&l.gate)), A::P(self.p(&l.up)), xp];
        a.extend(items);
        a.push(A::P(self.p(&b.act)));
        self.go(if grouped_iq3 { "grp_up_iq3" } else { "grp_up_q4k" }, (FF / 64, mi, 1), 128, &a)?;
        self.go("grp_pack", (mt, 1, 1), 256, &[A::P(self.p(&b.act)), A::I(FF as i32), A::I(1), pp(&b.pair), pp(&b.ni), xp])?;
        let mut a = vec![A::P(self.p(&l.down)), xp];
        a.extend(items);
        a.push(A::P(self.p(&b.ey)));
        self.go(if grouped_iq3 { "grp_down_iq3" } else { "grp_down_q4k" }, (H / 64, mi, 1), 128, &a)?;
        // the shared expert
        self.mm(x, &l.sh_gu, self.p(&b.gu), n, 2 * FF, H, false)?;
        self.go("swiglu", ((n * FF).div_ceil(256).min(1024), 1, 1), 256, &[A::P(self.p(&b.gu)), A::P(self.p(&b.sa)), A::I(ni)])?;
        self.mm(self.p(&b.sa), &l.sh_down, self.p(&b.sh), n, H, FF, false)?;
        self.go(
            "moe_sum",
            (n, 1, 1),
            256,
            &[A::P(self.p(&b.ey)), pp(&b.slot), A::P(self.p(&b.wt)), A::P(self.p(&b.sh)), A::P(x), A::P(self.p(&l.sh_gate)), A::P(self.p(&b.out))],
        )
    }

    /// The PLE into the residual streams (the step's n-gram embeddings uploaded to ple_emb)
    fn ple(&self, p: &Ple, n: usize) -> Result<()> {
        let (b, st) = (&self.b, &self.st);
        self.mm(self.p(&b.ple_emb), &p.kv, self.p(&b.pkv), n, HCW + H, H, false)?;
        self.go(
            "ple_gate",
            (n, 1, 1),
            256,
            &[A::P(self.p(&b.pkv)), A::P(self.p(&b.res)), A::P(self.p(&p.norm_key)), A::P(self.p(&p.norm_query)), A::P(self.p(&p.norm_conv)), A::P(self.p(&b.gv)), A::P(self.p(&b.gn))],
        )?;
        self.go(
            "ple_conv",
            (HCW / 256, n, 1),
            256,
            &[A::P(self.p(&b.gn)), A::P(self.p(&b.gv)), A::P(self.p(&p.conv)), A::P(self.p(&b.ring)), A::P(self.p(&b.res)), A::P(self.p(&st.tok_slot)), A::P(self.p(&st.tok_pos))],
        )?;
        self.go(
            "ple_keep",
            (HCW / 256, st.segs, 1),
            256,
            &[A::P(self.p(&b.gn)), A::P(self.p(&b.ring)), A::P(self.p(&st.seg_start)), A::P(self.p(&st.seg_len)), A::P(self.p(&st.seg_slot)), A::P(self.p(&st.seg_pos0))],
        )
    }

    /// Attention + MoE of a layer on the residual streams (`combine`: the block before's output joins them first)
    fn layer(&self, l: &Layer, n: usize, combine: bool, tap: Option<P>) -> Result<()> {
        let mut combine = combine;
        if let Some(p) = &l.ple {
            if combine {
                let b = &self.b;
                self.go("hc_norm", (HC, n, 1), 256, &[A::P(self.p(&b.res)), A::P(self.p(&b.out)), A::P(self.p(&b.inj)), A::P(P(0)), A::P(P(0))])?;
                combine = false;
            }
            self.ple(p, n)?;
        }
        self.hc_pre(&l.hc_attn, n, combine)?;
        if let Some(dst) = tap {
            // the drafter's feature: the mixer's input
            let grid = ((n * H).div_ceil(256).min(1024), 1, 1);
            self.go("df_copy", grid, 256, &[A::P(self.p(&self.b.x)), A::P(dst), A::I((n * H) as i32)])?;
        }
        self.mixer(l, n)?;
        self.hc_pre(&l.hc_ffn, n, true)?;
        self.moe(l, n)
    }

    /// The last block's output into the streams, the final mix (`head`) of the output rows and their logits
    fn finish(&self, head: &Hc, n: usize) -> Result<()> {
        let (b, st) = (&self.b, &self.st);
        self.go("hc_norm", (HC, n, 1), 256, &[A::P(self.p(&b.res)), A::P(self.p(&b.out)), A::P(self.p(&b.inj)), A::P(self.p(&head.norm)), A::P(self.p(&b.xn))])?;
        let no = st.n_out;
        if no == 0 {
            return Ok(());
        }
        self.go("gather_rows", (no, 1, 1), 256, &[A::P(self.p(&b.xn)), A::I(HCW as i32), A::P(self.p(&st.out_rows)), A::P(self.p(&b.xo)), A::P(self.p(&st.keys))])?;
        self.hc_gates(head, self.p(&b.xo), no)?;
        self.mm(self.p(&b.x), &self.output, self.p(&st.logits), no, VOCAB, H, false)?;
        self.go("logit_keys", (no, LK_BLOCKS, 1), 256, &[A::P(self.p(&st.logits)), A::P(self.p(&st.keys))])
    }

    /// The kernels of one step over the uploaded tokens (and their n-gram embeddings)
    fn launch_step(&self) -> Result<()> {
        let (st, b) = (&self.st, &self.b);
        st.mark_seen(&self.s)?;
        let n = st.n;
        self.go(self.embed_kernel, (n, 1, 1), 256, &[A::P(P(self.embed.ptr())), A::P(self.p(&st.ids)), A::P(self.p(&b.res)), A::I(HC as i32)])?;
        for (i, l) in self.layers.iter().enumerate() {
            let tap = self.df.as_ref().and_then(|d| d.tap(&self.s, i));
            if self.dump {
                // each layer's output joined to the streams before the next (the same sums, earlier)
                if i > 0 {
                    self.go("hc_norm", (HC, n, 1), 256, &[A::P(self.p(&b.res)), A::P(self.p(&b.out)), A::P(self.p(&b.inj)), A::P(P(0)), A::P(P(0))])?;
                    self.show(&format!("l_last-{}", i - 1), &b.res, n, HCW)?;
                }
                self.layer(l, n, false, tap)?;
                continue;
            }
            self.layer(l, n, i > 0, tap)?;
        }
        self.finish(&self.head, n)?;
        if self.dump {
            self.show("h_nextn", &b.res, n, HCW)?;
            if st.n_out > 0 {
                self.show("result_output", &st.logits, st.n_out, VOCAB)?;
            }
        }
        Ok(())
    }

    /// QWENNY_QWEN4_DUMP: a tensor of n rows of `w` values: its sum, its first values, its last row's first values
    fn show(&self, name: &str, b: &CudaSlice<f32>, n: usize, w: usize) -> Result<()> {
        let v = self.s.clone_dtoh(&b.slice(0..n * w))?;
        let sum: f64 = v.iter().map(|&x| x as f64).sum();
        let f = |r: &[f32]| r.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(" ");
        eprintln!("dump {name}: sum {sum:.4}, first [{}], last row [{}]", f(&v[..4]), f(&v[(n - 1) * w..(n - 1) * w + 4]));
        Ok(())
    }

    /// The kernels of one MTP step over the uploaded tokens, their hidden states at `m.rows` of the residual streams
    fn launch_mtp(&self, m: &Mtp) -> Result<()> {
        let (st, b) = (&self.st, &self.b);
        let n = st.n;
        // the tokens' embeddings (into `out`, scratch here), the eh_proj inputs (x, xn), the streams from eh_proj
        self.go(self.embed_kernel, (n, 1, 1), 256, &[A::P(P(self.embed.ptr())), A::P(self.p(&st.ids)), A::P(self.p(&b.out)), A::I(1)])?;
        self.go(
            "mtp_in",
            (n, 1, 1),
            256,
            &[A::P(self.p(&b.out)), A::P(self.p(&b.res)), A::P(self.p(&m.rows)), A::P(self.p(&m.enorm)), A::P(self.p(&m.hnorm)), A::P(self.p(&b.x)), A::P(self.p(&b.xn))],
        )?;
        self.mm(self.p(&b.xn), &m.eh_h, self.p(&b.res), n * HC, H, H, false)?;
        self.mm(self.p(&b.x), &m.eh_e, self.p(&b.out), n, H, H, false)?;
        self.go("bcast_add", (n, 1, 1), 256, &[A::P(self.p(&b.res)), A::P(self.p(&b.out))])?;
        self.layer(&m.layer, n, false, None)?;
        self.finish(&m.head, n)
    }

    /// Bytes of KV cache per position of a slot (keys, values and their scales, every attention layer)
    fn kv_bytes_per_token(&self) -> usize {
        // keys, values, their scales; the indexer's pooled key (f16, per 4 positions)
        self.all_layers().filter(|l| matches!(l.mixer, Mixer::Attn(_))).count() * (NKV * (2 * HD + 8) + 64)
    }

    fn all_layers(&self) -> impl Iterator<Item = &Layer> {
        self.layers.iter().chain(self.mtp.as_ref().map(|m| &m.layer))
    }

    fn all_mixers(&mut self) -> impl Iterator<Item = &mut Mixer> {
        self.layers.iter_mut().chain(self.mtp.as_mut().map(|m| &mut m.layer)).map(|l| &mut l.mixer)
    }

    /// Map the per-slot memory a step over `toks` writes: DeltaNet states and KV up to each segment's last position
    fn map_step(&mut self, toks: &[Tok]) -> Result<()> {
        let mut end: Vec<(usize, usize)> = Vec::new();
        for t in toks {
            match end.iter_mut().find(|e| e.0 == t.slot as usize) {
                Some(e) => e.1 = e.1.max(t.pos as usize + 1),
                None => end.push((t.slot as usize, t.pos as usize + 1)),
            }
        }
        let pool = self.pool.clone();
        for mx in self.all_mixers() {
            for &(slot, len) in &end {
                let ok = match mx {
                    Mixer::Attn(a) => a.map(slot, len)?,
                    Mixer::Delta(d) => d.map(slot)?,
                };
                let (used, budget) = pool.usage();
                ensure!(ok, "the cache is full: {used} of {budget} pages of {} MiB in use (slot {slot} at {len})", pool.page() >> 20);
            }
        }
        Ok(())
    }

    /// The step's tokens into the slots' histories and their n-gram embeddings (the PLE table's rows) to the device
    fn ple_upload(&mut self, toks: &[Tok]) -> Result<()> {
        for t in toks {
            let h = &mut self.hist[t.slot as usize];
            let pos = t.pos as usize;
            h.resize(pos, MISSING);
            h.push(t.id);
        }
        let eos = self.hash.eos;
        let rows: Vec<[u64; PLE_HEADS]> = toks
            .iter()
            .map(|t| {
                let (h, pos) = (&self.hist[t.slot as usize], t.pos as usize);
                let mut c = [t.id, eos, eos];
                let mut cut = false;
                for s in 1..3 {
                    let p = if pos >= s { h[pos - s] } else { MISSING };
                    cut = cut || p == MISSING || p == eos;
                    c[s] = if cut { eos } else { p };
                }
                self.hash.rows(c)
            })
            .collect();
        let (ty, _, table) = self.g.get("per_layer_token_embd.weight")?;
        let bs = ty.block().1;
        let rb = PLE_DIM / 32 * bs;
        // the rows' pages read ahead all at once: a row not in the page cache costs a disk read (the table is larger
        // than the host's memory), and one after the other they would add up
        if rows.len() < 64 {
            let (mm, off, _) = self.g.span("per_layer_token_embd.weight")?;
            for &row in rows.iter().flatten() {
                let at = off + row as usize * rb;
                let _ = mm.advise_range(memmap2::Advice::WillNeed, at & !4095, (at & 4095) + rb);
            }
        }
        let n = toks.len();
        let mut out = std::mem::take(&mut self.ple_host);
        out.resize(n * H, 0.0);
        let gather = |rows: &[[u64; PLE_HEADS]], out: &mut [f32]| {
            for (r, o) in rows.iter().zip(out.chunks_mut(H)) {
                for (h, &row) in r.iter().enumerate() {
                    let src = &table[row as usize * rb..(row as usize + 1) * rb];
                    for (blk, dst) in src.chunks(bs).zip(o[h * PLE_DIM..(h + 1) * PLE_DIM].chunks_mut(32)) {
                        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                        if ty == Ty::Q8_0 {
                            for j in 0..32 { dst[j] = d * blk[2+j] as i8 as f32; }
                            continue;
                        }
                        for j in 0..16 {
                            dst[j] = d * IQ4NL_VALUES[(blk[2 + j] & 15) as usize] as f32;
                            dst[j + 16] = d * IQ4NL_VALUES[(blk[2 + j] >> 4) as usize] as f32;
                        }
                    }
                }
            }
        };
        if n >= 64 {
            let per = n.div_ceil(8);
            std::thread::scope(|sc| {
                for (r, o) in rows.chunks(per).zip(out.chunks_mut(per * H)) {
                    sc.spawn(|| gather(r, o));
                }
            });
        } else {
            gather(&rows, &mut out);
        }
        self.s.memcpy_htod(&out, &mut self.b.ple_emb.slice_mut(0..n * H))?;
        self.ple_host = out;
        Ok(())
    }

    /// One MTP step: tokens `toks`, their hidden states at `rows` of the step before, logits at `out`; `device_ids`:
    /// its tokens are the last draft_sample's
    fn mtp_launch(&mut self, toks: &[Tok], rows: &[usize], out: &[usize], own: bool, device_ids: bool) -> Result<()> {
        self.map_step(toks)?;
        let r: Vec<i32> = rows.iter().map(|&r| r as i32).collect();
        let m = self.mtp.as_mut().context("no MTP layer in this model")?;
        self.s.memcpy_htod(&r, &mut m.rows.slice_mut(0..r.len()))?;
        self.st.upload(&self.s, toks, out, None)?;
        if device_ids {
            self.st.ids_from_drafts(&self.s)?;
        }
        let key = (self.st.shape(), Attn::graph_key(&self.st), Some(own));
        let m = self.mtp.as_ref().unwrap();
        self.graphs.run(&self.s, self.st.n, key, || self.launch_mtp(m))
    }

    /// draft_sample over the last MTP step's rows; `t`: the drafts' index in their chains
    fn launch_drafts(&mut self, sampling: &[Option<DraftSampling>], t: usize) -> Result<()> {
        let params: Vec<[f32; 8]> = sampling
            .iter()
            .map(|s| match s {
                Some(s) => {
                    let mut r = s.row;
                    (r[4], r[5]) = (s.u.get(t).copied().unwrap_or(0.5), t as f32);
                    r
                }
                None => crate::sample::argmax_draft_row(t),
            })
            .collect();
        self.st.draft_sample(&self.s, VOCAB, VOCAB, None, &params)
    }

    fn draft_chains(
        &mut self,
        toks: &[Tok],
        rows: &[usize],
        out: &[usize],
        k: usize,
        sampling: &[Option<DraftSampling>],
    ) -> Result<Vec<Vec<u32>>> {
        if k == 0 || out.is_empty() {
            self.mtp_launch(toks, rows, &[], false, false)?;
            return Ok(vec![Vec::new(); out.len()]);
        }
        self.mtp_launch(toks, rows, out, false, false)?;
        self.launch_drafts(sampling, 0)?;
        let mut cur: Vec<Tok> = out.iter().map(|&o| toks[o]).collect();
        let mut at: Vec<usize> = out.to_vec();
        let all: Vec<usize> = (0..cur.len()).collect();
        for t in 1..k {
            for c in cur.iter_mut() {
                *c = Tok { id: 0, slot: c.slot, pos: c.pos + 1 };
            }
            self.mtp_launch(&cur, &at, &all, true, true)?;
            self.launch_drafts(sampling, t)?;
            at = all.clone();
        }
        let slots: Vec<u32> = cur.iter().map(|c| c.slot).collect();
        self.st.chain_drafts(&self.s, &slots, k)
    }

    /// Bytes of a slot's PLE state in an image: the conv's inputs at the last PLE_HIST positions, the last 2 tokens
    fn ple_bytes() -> usize {
        PLE_HIST * HCW * 4 + 8
    }
}

/// Warps a tensor-core product's block takes (Inkling's k_split): K split so that its 16-row tiles give a few hundred
/// warps, 16 for long rows, at most the columns' 16-wide tiles
const KS_WARPS: usize = 512;
/// The HC down products' split over blocks (mm_z) for steps of at most HC_Z_TOK tokens: (warps a block, blocks a row
/// tile); QWENNY_HCZ=ks,z overrides
const HC_Z_TOK: usize = 8;
const HC_Z_MAX: usize = 32;
fn hc_split() -> (usize, usize) {
    static V: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let v = std::env::var("QWENNY_HCZ").ok();
        let mut it = v.iter().flat_map(|v| v.split(',')).filter_map(|x| x.parse().ok());
        match (it.next(), it.next()) {
            (Some(ks), Some(z)) if [4, 8, 16, 32].contains(&ks) && (1..=HC_Z_MAX).contains(&z) => (ks, z),
            _ => (8, 8),
        }
    })
}

/// Steps of at most this many tokens take the MoE's decode kernels (QWENNY_DEC_MOE overrides)
fn dec_moe_max() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("QWENNY_DEC_MOE").ok().and_then(|v| v.parse().ok()).unwrap_or(8))
}

fn k_split(tiles: usize, cols: usize) -> usize {
    let kt = cols / 16;
    [4, 8, 16, 32]
        .into_iter()
        .find(|&k| tiles * k >= KS_WARPS || k * 2 > kt)
        .unwrap_or(32)
        .max(if cols >= 3072 { 16 } else { 4 })
        .min(kt.next_power_of_two().max(4))
}

impl Engine for Model {
    fn slots(&self) -> usize {
        self.st.slots
    }

    fn can_save(&self) -> bool {
        true
    }

    fn cache_room(&self) -> Option<usize> {
        Some(self.pool.available() * self.pool.page())
    }

    fn save_state(&mut self, slot: u32) -> Result<HostBuf> {
        let (s, slot) = (self.s.clone(), slot as usize);
        s.synchronize()?;
        let mut data = HostBuf::alloc(self.image_bytes(0))?;
        let (mut at, mut off) = (None, 0);
        for mx in self.all_mixers() {
            if let Mixer::Delta(d) = mx {
                let p = d.save(&s, slot, &mut data, off)?;
                ensure!(at.is_none_or(|a| a == p), "slot {slot}: DeltaNet layers at {at:?} and {p}");
                at = Some(p);
                off += d.saved_bytes();
            }
        }
        let at = at.unwrap_or(0) as i64;
        // the PLE: the conv's inputs before `at`, the tokens at at - 2, at - 1
        for j in 0..PLE_HIST {
            let q = at - PLE_HIST as i64 + j as i64;
            let o = off + j * HCW * 4;
            if q >= 0 {
                let r = (slot * PLE_CR + (q as usize & (PLE_CR - 1))) * HCW;
                let v = s.clone_dtoh(&self.b.ring.slice(r..r + HCW))?;
                data.write(o, &v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>());
            } else {
                data.zero(o, HCW * 4);
            }
        }
        off += PLE_HIST * HCW * 4;
        let h = &self.hist[slot];
        let tok = |q: i64| if q >= 0 && (q as usize) < h.len() { h[q as usize] } else { MISSING };
        data.write(off, &[tok(at - 2).to_le_bytes(), tok(at - 1).to_le_bytes()].concat());
        off += 8;
        for l in self.layers.iter().chain(self.mtp.as_ref().map(|m| &m.layer)) {
            if let Mixer::Attn(a) = &l.mixer {
                a.save_state(&s, slot, at as usize, &mut data, off)?;
                off += a.state_bytes();
            }
        }
        let seen: Vec<u8> = self.st.seen(&s, slot)?.iter().flat_map(|w| w.to_le_bytes()).collect();
        ensure!(off + seen.len() == data.len(), "a state of {} bytes, not {}", off + seen.len(), data.len());
        data.write(off, &seen);
        s.synchronize()?;
        Ok(data)
    }

    fn load_state(&mut self, slot: u32, data: &HostBuf, pos: usize) -> Result<bool> {
        let (s, slot) = (self.s.clone(), slot as usize);
        let mut o = 0;
        for mx in self.all_mixers() {
            if let Mixer::Delta(d) = mx {
                let n = d.saved_bytes();
                ensure!(data.len() >= o + n, "slot {slot}: a state of {} bytes", data.len());
                if !d.map(slot)? {
                    s.synchronize()?;
                    return Ok(false);
                }
                d.load(&s, slot, data, o, pos as i32)?;
                o += n;
            }
        }
        ensure!(data.len() >= o + Self::ple_bytes(), "slot {slot}: a state of {} bytes", data.len());
        for j in 0..PLE_HIST {
            let q = pos as i64 - PLE_HIST as i64 + j as i64;
            if q >= 0 {
                let r = (slot * PLE_CR + (q as usize & (PLE_CR - 1))) * HCW;
                let bytes = data.read(o + j * HCW * 4, HCW * 4);
                let v: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
                s.memcpy_htod(&v, &mut self.b.ring.slice_mut(r..r + HCW))?;
            }
        }
        o += PLE_HIST * HCW * 4;
        let t = data.read(o, 8);
        let h = &mut self.hist[slot];
        h.clear();
        h.resize(pos, MISSING);
        for (i, c) in t.as_chunks::<4>().0.iter().enumerate() {
            let q = pos as i64 - 2 + i as i64;
            if q >= 0 {
                h[q as usize] = u32::from_le_bytes(*c);
            }
        }
        o += 8;
        for mx in self.all_mixers() {
            if let Mixer::Attn(a) = mx {
                a.load_state(&s, slot, pos, data, o)?;
                o += a.state_bytes();
            }
        }
        let rest = data.read(o, data.len() - o);
        let words: Vec<u32> = rest.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        self.st.set_seen(&s, slot, &words)?;
        // the drafter's context is not part of a state yet: it fills again from here
        if let Some(df) = &self.df {
            df.reset(slot, pos);
        }
        s.synchronize()?;
        Ok(true)
    }

    fn save_kv(&mut self, slot: u32, from: usize, to: usize) -> Result<HostBuf> {
        self.s.synchronize()?;
        let attn: Vec<&Attn> = self
            .all_layers()
            .filter_map(|l| match &l.mixer {
                Mixer::Attn(a) => Some(a),
                Mixer::Delta(_) => None,
            })
            .collect();
        let n = attn.first().map_or(0, |a| a.saved_bytes(from, to));
        let mut data = HostBuf::alloc(attn.len() * n)?;
        for (i, a) in attn.iter().enumerate() {
            a.save(slot as usize, from, to, &mut data, i * n)?;
        }
        self.s.synchronize()?;
        Ok(data)
    }

    fn load_kv(&mut self, slot: u32, from: usize, to: usize, data: &HostBuf) -> Result<bool> {
        let mut o = 0;
        let mut ok = true;
        for mx in self.all_mixers() {
            if let Mixer::Attn(a) = mx {
                match a.load(slot as usize, from, to, data, o)? {
                    Some(n) => o += n,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
        }
        self.s.synchronize()?;
        ensure!(!ok || o == data.len(), "a KV cache of {} bytes too many", data.len() - o);
        Ok(ok)
    }

    fn pin_host(&self, bytes: usize) -> Result<Arc<crate::hostmem::Pool>> {
        crate::cuda::vmm::pinned_pool(&self.s, bytes)
    }

    fn image_bytes(&self, len: usize) -> usize {
        self.all_layers()
            .map(|l| match &l.mixer {
                Mixer::Attn(a) => a.saved_bytes(0, len) + a.state_bytes(),
                Mixer::Delta(d) => d.saved_bytes(),
            })
            .sum::<usize>()
            + Self::ple_bytes()
            + self.st.vocab / 8
    }

    fn truncate(&mut self, slot: u32, from: usize) -> Result<()> {
        for mx in self.all_mixers() {
            if let Mixer::Attn(a) = mx {
                a.unmap(slot as usize, from)?;
            }
        }
        Ok(())
    }

    fn slot_bytes(&self, len: usize) -> usize {
        self.all_layers()
            .map(|l| match &l.mixer {
                Mixer::Attn(a) => a.slot_bytes(len),
                Mixer::Delta(d) => d.slot_bytes(),
            })
            .sum::<usize>()
    }

    fn release(&mut self, slot: u32) -> Result<()> {
        for mx in self.all_mixers() {
            match mx {
                Mixer::Attn(a) => a.unmap(slot as usize, 0)?,
                Mixer::Delta(d) => d.unmap(slot as usize)?,
            }
        }
        self.hist[slot as usize].clear();
        if let Some(df) = &self.df {
            df.reset(slot as usize, 0);
        }
        Ok(())
    }

    fn max_ctx(&self) -> usize {
        self.st.max_ctx
    }

    fn limit_ctx(&mut self, ctx: usize) {
        self.st.max_ctx = self.st.max_ctx.min(ctx.max(64));
    }

    fn max_tok(&self) -> usize {
        MAX_TOK
    }

    fn max_out(&self) -> usize {
        MAX_OUT
    }

    fn spec_tok(&self) -> usize {
        SPEC_TOK
    }

    fn vocab(&self) -> usize {
        VOCAB
    }

    fn step(&mut self, toks: &[Tok], out: &[usize], marks: Option<&[Vec<u32>]>) -> Result<()> {
        self.map_step(toks)?;
        // the drafter's head takes in the tokens committed since the last step (the drafts are not)
        if let Some(df) = &self.df {
            let ids: Vec<u32> = match marks {
                Some(mk) => mk.concat(),
                None => toks.iter().map(|t| t.id).collect(),
            };
            df.learn(&self.s, &self.g, &ids).context("the draft head")?;
        }
        self.ple_upload(toks)?;
        self.st.upload(&self.s, toks, out, marks)?;
        if self.dump {
            return self.launch_step();
        }
        if let Some(p) = &self.prof {
            self.launch_step()?;
            return p.collect(&self.s, format!("step of {:4} tokens", self.st.n));
        }
        let key = (self.st.shape(), Attn::graph_key(&self.st), None);
        self.graphs.run(&self.s, self.st.n, key, || self.launch_step())
    }

    fn logits(&self) -> Result<Vec<f32>> {
        self.st.logits(&self.s)
    }

    fn logits_row(&self, j: usize) -> Result<Vec<f32>> {
        self.st.logits_row(&self.s, j)
    }

    fn argmax(&self) -> Result<Vec<u32>> {
        self.st.argmax(&self.s)
    }

    fn sample(&mut self, params: &[[f32; 8]]) -> Result<Vec<(u32, bool)>> {
        self.st.sample(&self.s, params)
    }

    fn set_outputs(&mut self, slot: u32, words: &[u32]) -> Result<()> {
        self.st.set_outputs(&self.s, slot as usize, words)
    }

    fn sync(&self) -> Result<()> {
        Ok(self.s.synchronize()?)
    }

    fn draft_q(&self, slot: u32, t: usize) -> Result<(Vec<(u32, f32)>, u32)> {
        self.st.draft_q(&self.s, slot as usize, t)
    }

    fn has_draft(&self) -> bool {
        self.mtp.is_some() || self.df.is_some()
    }

    /// DFlash 2's drafts are greedy: the sampler checks them as plain drafts (exact for sampled requests too)
    fn samples_drafts(&self) -> bool {
        self.df.is_none()
    }

    /// The MTP layer: 1, measured best on the 3090 (each draft runs the full vocabulary head; 2 and 3 drafts serve
    /// slower). DFlash 2: its whole block
    fn draft_tokens(&self) -> usize {
        if self.df.is_some() { dflash::DRAFTS } else { 1 }
    }

    fn draft_capacity(&self) -> usize {
        if self.df.is_some() { dflash::DRAFTS } else { 4 }
    }

    fn draft(
        &mut self,
        toks: &[Tok],
        rows: &[usize],
        out: &[usize],
        k: usize,
        sampling: &[Option<DraftSampling>],
    ) -> Result<Vec<Vec<u32>>> {
        if let Some(df) = &self.df {
            // as many sequences at once as the drafter's buffers hold; the context goes in with the first group
            let mut all = Vec::with_capacity(out.len());
            let groups: Vec<&[usize]> = if out.is_empty() { vec![&[][..]] } else { out.chunks(df.bmax).collect() };
            for (gi, g) in groups.into_iter().enumerate() {
                all.extend(df.run(self, toks, rows, g, k, gi == 0)?);
            }
            if let Some(p) = &self.prof {
                p.collect(&self.s, format!("draft {k}, {:4} positions", toks.len()))?;
            }
            return Ok(all);
        }
        ensure!(sampling.is_empty() || sampling.len() == out.len(), "{} draft samplings for {} rows", sampling.len(), out.len());
        let argmax = vec![None; out.len()];
        self.draft_chains(toks, rows, out, k, if sampling.is_empty() { &argmax } else { sampling })
    }
}
