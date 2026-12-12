//! Inkling 2 Mini (Thinking Machines, `model_type` inkling2_loop) on CUDA: a looped MoE transformer of 24 layers whose
//! middle twelve (6-17) run three passes per token, 48 layer visits in all. The kernels are kernels/inkling.cu; this
//! file loads the checkpoint (the text model: bf16 dense weights, NVFP4 experts in layers 0-19 and MXFP8 in 20-23; not
//! the vision tower or the DSpark drafter) and runs a step's tokens through the visits.
//!
//! What a layer does (Transformers' modeling_inkling2_loop, PR #51050):
//! - Block attention residuals: the stream between layers is a partial block `h` beside the finished blocks `B` (the
//!   inputs of layers 0, 6, 12, 18 as they are reached). A layer's attention input (and its MLP input) is a learned
//!   query's softmax mix over the RMS-normed [B..., h]; full layers have three queries (q, k, v inputs).
//! - Attention: no rotary; L2-clipped queries and keys (the full layers' queries log-scaled past position 8191), keys
//!   and values through short causal convolutions (static in sliding layers, per-token taps in full ones), a
//!   per-token relative bias over the last 1,024 positions, a per-token sink logit, an output gate. Sliding layers see
//!   the last 1,024 positions; 4 of the 24 layers (5, 11, 17, 23) see all.
//! - A short convolution after the attention and after the MoE (128 experts, top 8, sigmoid router with a bias).
//! - Passes 2 and 3 over the loop layers restart from the pre-loop state and take four messages per layer (attention
//!   over the previous pass's last block and output), mixed into the q, k, v and MLP inputs by gates.
//! - Each visit has its own KV cache and convolution states.
//!
//! This first version computes everything in f32 (the dense weights widened from bf16, the experts dequantized in the
//! products) for exactness against Transformers' float32 reference; the KV cache is f32.
//!
//! Saved sessions (Engine::save_kv, save_state): a slot's caches are fixed arrays, so a session is the full layers' keys
//! and values per position (8 visits, and the drafter's full layer) and, as its recurrent state, what the sliding
//! layers see from its end (their last WIN positions), the convolution states and the drafter's rings.
mod dspark;

use crate::cuda::core::{Graphs, MAX_OUT, SPEC_TOK, Segments, Step, cfg};
use crate::engine::{Engine, Tok};
use crate::hostmem::HostBuf;
use crate::lora::Adapter;
use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, PushKernelArg, sys};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value as Json;
use std::{cell::RefCell, collections::HashMap, fs, path::Path, sync::Arc};

const H: usize = 2304;
const NH: usize = 24;
pub const NKV: usize = 8;
const HD: usize = 128;
const KVD: usize = NKV * HD;
const QW: usize = NH * HD;
const DREL: usize = 16;
const NE: usize = 128;
const TOPK: usize = 8;
const FF: usize = 1152;
const CONVK: usize = 4;
const GATE_RANK: usize = 64;
/// The query and key L2 clip, sqrt(512) (qk_l2_clip_threshold) as f32
const QK_CLIP: f32 = 22.627_417;
/// unembedding rows computed: the real vocabulary (200,058) rounded up to a multiple of 32 (the sampler's bit sets)
pub const VOCAB: usize = 200064;
pub const VOCAB_REAL: usize = 200058;
const LAYERS: usize = 24;
const LOOP: (usize, usize) = (6, 18);
const PASSES: usize = 3;
const BLOCK: usize = 6;
const WIN: usize = 1024;
/// Most tokens per step (prompt chunks): the sliding layers' KV ring holds WIN + MAX_TOK positions
const MAX_TOK: usize = 512;
const RING: usize = WIN + MAX_TOK;
/// Positions of inputs a convolution state keeps per slot (pos % CONV_RING): the taps read 3 back; re-feeding up to
/// CONV_RING - 3 positions after rejected drafts stays exact
const CONV_RING: usize = 32;
/// Device memory left free beside the caches for the step's buffers' growth, cuBLAS-free kernels' local memory and
/// the driver
const RESERVE: usize = 192 << 20;
/// Most tiles of 8 slots the grouped experts of a prompt step of `n` tokens take (kernels/inkling.cu grp_plan: each
/// expert's pairs padded to whole tiles) and most items (an expert and at most GRP_T8 = 4 of its tiles)
/// 16-row tiles a warp of the grouped expert products takes (GRP_R in the kernels)
const GRP_R: usize = 1;
fn grp_tiles(n: usize) -> usize {
    n + NE
}
fn grp_items(n: usize) -> usize {
    grp_tiles(n) / 4 + NE
}
/// Steps of at most this many tokens take the decode path (kernels/inkling.cu DEC_TOK): fused kernels, products a
/// warp per row; its multi-output buffers hold DEC_TOK rows each
const DEC_TOK: usize = 16;
/// The split per-token kernels' warps a token (NSB in the kernels: H / 128)
const NSB: usize = H / 128;
/// Rows a warp of the single-token expert kernels takes (EXP_R1 in the kernels)
const EXP_R1: usize = 8;
/// Decode attention's key splits (ASPLIT in the kernels)
const ASPLIT: usize = 16;
/// Decode steps' flash attention (kernels/inkling.cu fa): key splits of a full visit, of a sliding one
const FA_SPLITS: usize = 64;
const FA_SPLITS_RING: usize = 8;
/// Query heads a key/value head serves
pub const GROUP: usize = NH / NKV;
/// Finished blocks between layers at most (inputs of layers 0, 6, 12, 18) plus the previous pass's messages' sources
const MAXB: usize = 6;

/// A device pointer (event tracking is off and everything runs on one stream: no guards needed)
#[derive(Clone, Copy)]
struct P(u64);

impl P {
    fn of<T>(s: &CudaStream, b: &CudaSlice<T>) -> P {
        P(b.device_ptr(s).0)
    }
    /// `n` elements of 4 bytes further
    fn f(self, n: usize) -> P {
        P(self.0 + 4 * n as u64)
    }
}

#[derive(Clone, Copy)]
enum A {
    P(P),
    I(i32),
    F(f32),
    U(u64),
    E(EditArg),
    G(GateArg),
}

/// The edits of a visit an adapter may hold, in the engine's order
pub const EDITS: [&str; 4] = ["attn_write", "mlp_write", "attn_read", "mlp_read"];

/// An edit of what a visit writes or reads (kernels/inkling.cu Edit): A [r][H], B [H][r] f32, its scale, the slots' on flags
/// (f32 [slots]); a null A: none
#[repr(C)]
#[derive(Clone, Copy)]
struct EditArg {
    a: u64,
    b: u64,
    r: i32,
    scale: f32,
    on: u64,
}
unsafe impl cudarc::driver::DeviceRepr for EditArg {}

/// How a vendor tensor comes out of the GGUF one it maps to
#[derive(Clone, Copy, PartialEq)]
enum Xf {
    /// the same values in the same order
    Same,
    /// the full layers' static conv taps: vendor [4][C] (lag l) = GGUF [C][4] at tap 3 - l
    LagFlip,
    /// vendor [16][1024] = GGUF [1024][16] transposed (the relative logits' projection)
    Transpose,
}

/// The GGUF name (Unsloth's Inkling 2 Mini) of a vendor checkpoint tensor `model.llm.*`, and how its values map
fn gguf_name(name: &str) -> Option<(String, Xf)> {
    let n = name.strip_prefix("model.llm.")?;
    let top = |g: &str| Some((g.to_string(), Xf::Same));
    match n {
        "embed.weight" => return top("token_embd.weight"),
        "unembed.weight" => return top("output.weight"),
        "embed_norm.weight" => return top("token_embd_norm.weight"),
        "norm.weight" => return top("output_norm.weight"),
        "attn_res.output_query" => return top("output_res_query.weight"),
        "middle_cycle_cross_pass_queries" => return top("loop_res_query.weight"),
        "middle_cycle_cross_pass_kv_queries" => return top("loop_kv_res_query.weight"),
        _ => {}
    }
    // attn_res.attn_queries.{i - 1} belongs to layer i
    if let Some(i) = n.strip_prefix("attn_res.attn_queries.") {
        return Some((format!("blk.{}.attn_res_query.weight", i.parse::<usize>().ok()? + 1), Xf::Same));
    }
    if let Some(i) = n.strip_prefix("attn_res.mlp_queries.") {
        return Some((format!("blk.{i}.ffn_res_query.weight"), Xf::Same));
    }
    let rest = n.strip_prefix("layers.")?;
    let (i, t) = rest.split_once('.')?;
    let (g, xf) = match t {
        "q_input_norm.weight" => ("attn_q_inp_norm.weight".into(), Xf::Same),
        "k_input_norm.weight" => ("attn_k_inp_norm.weight".into(), Xf::Same),
        "v_input_norm.weight" => ("attn_v_inp_norm.weight".into(), Xf::Same),
        "attn_norm.weight" => ("attn_norm.weight".into(), Xf::Same),
        "mlp_norm.weight" => ("ffn_norm.weight".into(), Xf::Same),
        "attn.wq_du.weight" => ("attn_q.weight".into(), Xf::Same),
        "attn.wk_dv.weight" => ("attn_k.weight".into(), Xf::Same),
        "attn.wv_dv.weight" => ("attn_v.weight".into(), Xf::Same),
        "attn.wr_du.weight" => ("attn_rel.weight".into(), Xf::Same),
        "attn.wo_ud.weight" => ("attn_output.weight".into(), Xf::Same),
        "attn.gate_attn.weight" => ("attn_gate.weight".into(), Xf::Same),
        "attn.attn_sink_proj.weight" => ("attn_sink_proj.weight".into(), Xf::Same),
        "attn.q_l2_clip.scale" => ("attn_q_clip.weight".into(), Xf::Same),
        "attn.rel_l2_clip.scale" => ("attn_rel_clip.weight".into(), Xf::Same),
        "attn.rel_logits_proj.proj" => ("attn_rel_bias.weight".into(), Xf::Transpose),
        "attn.k_sconv.static_w" => ("attn_k_conv.weight".into(), Xf::LagFlip),
        "attn.v_sconv.static_w" => ("attn_v_conv.weight".into(), Xf::LagFlip),
        "attn.k_sconv.weight" => ("attn_k_conv.weight".into(), Xf::Same),
        "attn.v_sconv.weight" => ("attn_v_conv.weight".into(), Xf::Same),
        "attn.k_sconv.weight_proj" => ("attn_k_conv_proj.weight".into(), Xf::Same),
        "attn.v_sconv.weight_proj" => ("attn_v_conv_proj.weight".into(), Xf::Same),
        "attn_sconv.weight" => ("attn_post_conv.weight".into(), Xf::Same),
        "mlp_sconv.weight" => ("ffn_post_conv.weight".into(), Xf::Same),
        "mlp.gate.weight" => ("ffn_gate_inp.weight".into(), Xf::Same),
        "mlp.gate.bias" => ("exp_probs_b.bias".into(), Xf::Same),
        _ => {
            // controllers.{attn, k, v, mlp}.{down, forget, gain}_weight
            let c = t.strip_prefix("controllers.")?;
            let (which, w) = c.split_once('.')?;
            (format!("loop_{which}_{}.weight", w.strip_suffix("_weight")?), Xf::Same)
        }
    };
    Some((format!("blk.{i}.{g}"), xf))
}

/// The checkpoint's tensors as stored: the vendor's safetensors file, or a GGUF (Unsloth's, read through the vendor's
/// names: gguf_name)
struct Weights {
    st: Option<(Mmap, usize, safetensors::tensor::Metadata)>,
    gg: Option<crate::gguf::Gguf>,
}

impl Weights {
    fn open(path: &Path) -> Result<Self> {
        if path.extension().is_some_and(|e| e == "gguf") {
            return Ok(Weights { st: None, gg: Some(crate::gguf::Gguf::open(path)?) });
        }
        let file = fs::File::open(path).with_context(|| path.display().to_string())?;
        let mmap = unsafe { Mmap::map(&file)? };
        let (header, meta) = SafeTensors::read_metadata(&mmap).with_context(|| path.display().to_string())?;
        Ok(Weights { st: Some((mmap, header, meta)), gg: None })
    }

    /// A safetensors tensor's dtype, shape and bytes
    fn get(&self, name: &str) -> Result<(Dtype, &[usize], &[u8])> {
        let (mmap, header, meta) = self.st.as_ref().context("not a safetensors checkpoint")?;
        let info = meta.info(name).with_context(|| format!("no tensor {name}"))?;
        let (a, b) = info.data_offsets;
        Ok((info.dtype, &info.shape, &mmap[8 + header + a..8 + header + b]))
    }

    fn has(&self, name: &str) -> bool {
        match (&self.st, &self.gg) {
            (Some((_, _, meta)), _) => meta.info(name).is_some(),
            (_, Some(g)) => gguf_name(name).is_some_and(|(n, _)| g.has(&n)),
            _ => false,
        }
    }

    /// A GGUF tensor of a vendor name: (type, dims fastest first, bytes, transform)
    fn gg(&self, name: &str) -> Result<(crate::gguf::Ty, &[usize], &[u8], Xf)> {
        let g = self.gg.as_ref().context("not a GGUF")?;
        let (n, xf) = gguf_name(name).with_context(|| format!("{name}: no GGUF counterpart"))?;
        let (t, d, b) = g.get(&n)?;
        Ok((t, d, b, xf))
    }

    /// A bf16 tensor's bits (a GGUF's f32 ones must be bf16 values: the vendor's), checking the size
    fn bf16_host(&self, name: &str, shape: &[usize]) -> Result<Vec<u16>> {
        let len: usize = shape.iter().product();
        if self.gg.is_none() {
            let (dt, sh, data) = self.get(name)?;
            ensure!(dt == Dtype::BF16, "{name}: {dt:?}, expected bf16");
            ensure!(sh == shape, "{name}: shape {sh:?}, expected {shape:?}");
            return Ok(data.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect());
        }
        use crate::gguf::Ty;
        let (t, _, data, xf) = self.gg(name)?;
        let v: Vec<u16> = match t {
            Ty::BF16 => data.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect(),
            Ty::F32 => {
                let f: Vec<f32> = data.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
                ensure!(f.iter().all(|x| x.to_bits() & 0xffff == 0), "{name}: f32 values that bf16 does not hold");
                f.iter().map(|x| (x.to_bits() >> 16) as u16).collect()
            }
            _ => bail!("{name}: GGUF type {t:?}, expected bf16 or f32"),
        };
        ensure!(v.len() == len, "{name}: {} values, expected {shape:?}", v.len());
        Ok(match xf {
            Xf::Same => v,
            // vendor [4][C] at (l, c) = GGUF [C][4] at (c, 3 - l)
            Xf::LagFlip => {
                let c = len / CONVK;
                (0..len).map(|i| v[(i % c) * CONVK + CONVK - 1 - i / c]).collect()
            }
            // vendor [a][b] = GGUF [b][a]
            Xf::Transpose => {
                let (a, b) = (shape[0], shape[1]);
                (0..len).map(|i| v[(i % b) * a + i / b]).collect()
            }
        })
    }

    /// A bf16 tensor's bits on the device, checking the shape
    fn bf16(&self, s: &Arc<CudaStream>, name: &str, shape: &[usize]) -> Result<CudaSlice<u16>> {
        Ok(s.clone_htod(&self.bf16_host(name, shape)?)?)
    }

    /// The first `rows` rows of a bf16 matrix of `cols` columns
    fn bf16_rows(&self, s: &Arc<CudaStream>, name: &str, rows: usize, cols: usize) -> Result<CudaSlice<u16>> {
        let (dt, sh, data) = self.get(name)?;
        ensure!(dt == Dtype::BF16 && sh.len() == 2 && sh[1] == cols && sh[0] >= rows, "{name}: {dt:?} {sh:?}");
        let v: Vec<u16> = data[..rows * cols * 2].as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
        Ok(s.clone_htod(&v)?)
    }

    /// A dense matrix for the products: a GGUF's Q8_0 one as it is (Tc::q8), else its bf16 values packed
    fn tc(&self, s: &Arc<CudaStream>, pack: &CudaFunction, name: &str, rows: usize, cols: usize) -> Result<Tc> {
        if self.gg.is_some() {
            let (t, d, data, _) = self.gg(name)?;
            if t == crate::gguf::Ty::Q8_0 {
                ensure!(d.len() == 2 && d[0] == cols && d[1] >= rows, "{name}: dims {d:?}, expected {rows} x {cols}");
                return Tc::q8(s, data, rows, cols);
            }
        }
        Tc::pack(s, pack, &self.bf16(s, name, &[rows, cols])?, rows, cols)
    }

    fn f32(&self, s: &Arc<CudaStream>, name: &str, len: usize) -> Result<CudaSlice<f32>> {
        Ok(s.clone_htod(&self.f32_host(name, len)?)?)
    }

    fn f32_host(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let data = if self.gg.is_some() {
            let (t, _, data, xf) = self.gg(name)?;
            ensure!(t == crate::gguf::Ty::F32 && xf == Xf::Same, "{name}: GGUF {t:?}, expected f32");
            data
        } else {
            let (dt, _, data) = self.get(name)?;
            ensure!(dt == Dtype::F32, "{name}: {dt:?}, expected f32");
            data
        };
        ensure!(data.len() == 4 * len, "{name}: {} bytes, expected {len} f32", data.len());
        Ok(data.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }

    /// A tensor's bytes as stored (packed experts)
    fn bytes(&self, s: &Arc<CudaStream>, name: &str, dtype: Dtype, shape: &[usize]) -> Result<CudaSlice<u8>> {
        let (dt, sh, data) = self.get(name)?;
        ensure!(dt == dtype && sh == shape, "{name}: {dt:?} {sh:?}, expected {dtype:?} {shape:?}");
        Ok(s.clone_htod(data)?)
    }
}

/// A dense matrix [rows][cols] packed for the tensor-core products (kernels/inkling.cu tc_pack: 16 x 16 tiles in mma
/// A-fragment order, rows padded to 16)
pub struct Tc {
    p: CudaSlice<u8>,
    rows: usize,
    cols: usize,
    /// a Q8_0 matrix (GGUF) in Q8B blocks (kernels/inkling.cu tc_gemv_q8), else bf16 tiles
    q8: bool,
}

impl Tc {
    /// The bf16 [rows][cols] matrix `rm` on the device, packed there (rm can go afterwards)
    fn pack(s: &Arc<CudaStream>, f: &CudaFunction, rm: &CudaSlice<u16>, rows: usize, cols: usize) -> Result<Self> {
        ensure!(cols.is_multiple_of(16), "a matrix of {cols} columns");
        let tiles = rows.div_ceil(16) * (cols / 16);
        let p: CudaSlice<u8> = s.alloc_zeros(tiles * 512)?;
        let (src, dst, (r, c)) = (P::of(s, rm), P::of(s, &p), (rows as i32, cols as i32));
        let mut l = s.launch_builder(f);
        l.arg(&src.0).arg(&dst.0).arg(&r).arg(&c);
        unsafe { l.launch(cfg((tiles, 1, 1), 32)) }?;
        Ok(Tc { p, rows, cols, q8: false })
    }
}

/// Bytes of a Q8_0 block of the products: 16 rows x 32 columns of int8, then the rows' f16 scales
const Q8B: usize = 544;

impl Tc {
    /// A GGUF Q8_0 matrix (`rows` rows of `cols / 32` blocks of 34 bytes: an f16 scale, 32 int8) in Q8B blocks: per
    /// 16 rows and 32 columns the 32 lanes' A fragments of the two 16 x 16 tiles (as tc_pack orders bf16 ones), then
    /// the 16 rows' scales; rows past `rows` zero. The same values, reordered.
    fn q8(s: &Arc<CudaStream>, data: &[u8], rows: usize, cols: usize) -> Result<Self> {
        ensure!(cols.is_multiple_of(32) && data.len() >= rows * cols / 32 * 34, "a Q8_0 matrix of {rows} x {cols}");
        let (nkb, rb) = (cols / 32, cols / 32 * 34);
        let mut out = vec![0u8; rows.div_ceil(16) * nkb * Q8B];
        for rt in 0..rows.div_ceil(16) {
            for kb in 0..nkb {
                let o = &mut out[(rt * nkb + kb) * Q8B..(rt * nkb + kb + 1) * Q8B];
                for r in 0..16 {
                    let row = rt * 16 + r;
                    if row >= rows {
                        continue;
                    }
                    let blk = &data[row * rb + kb * 34..row * rb + kb * 34 + 34];
                    o[512 + 2 * r..514 + 2 * r].copy_from_slice(&blk[..2]);
                    let q = &blk[2..];
                    // lane (g, qq) = (r % 8, c / 2 % 4); byte 8 t + 2 (r >= 8) + 4 (c % 16 >= 8) + c % 2
                    for (c, &v) in q.iter().enumerate() {
                        let (t, cc) = (c / 16, c % 16);
                        let lane = (r % 8) * 4 + (cc % 8) / 2;
                        let byte = 8 * t + 2 * usize::from(r >= 8) + 4 * usize::from(cc >= 8) + cc % 2;
                        o[lane * 16 + byte] = v;
                    }
                }
            }
        }
        Ok(Tc { p: s.clone_htod(&out)?, rows, cols, q8: true })
    }
}

/// A bf16 matrix [rows][cols] as GGUF Q8_0 blocks (per 32 values of a row: d = max |x| / 127 as f16, q = round(x / d)):
/// llama.cpp's quantize_row_q8_0
fn q8_0_quantize(v: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() / 32 * 34);
    for blk in v.as_chunks::<32>().0 {
        let x: Vec<f32> = blk.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend(half::f16::from_f32(d).to_le_bytes());
        out.extend(x.iter().map(|v| (v * id).round() as i8 as u8));
    }
    out
}

/// One packed projection of all experts
struct Packed {
    w: CudaSlice<u8>,
    s: CudaSlice<u8>,
    /// NVFP4: per expert amax / outer_scale_denominator (MXFP8: unused ones)
    f: CudaSlice<f32>,
}

struct Experts {
    /// the kernels' suffix: "fp4" (NVFP4), "fp8" (MXFP8) or "q8" (a GGUF's Q8_0: int8, an f16 scale per 32)
    fmt: &'static str,
    w13: Packed,
    w2: Packed,
}

impl Experts {
    fn load(s: &Arc<CudaStream>, w: &Weights, p: &str) -> Result<Self> {
        if let Some(g) = &w.gg {
            return Self::load_gguf(s, g, p);
        }
        let fp4 = w.has(&format!("{p}.w13_weight_amax"));
        let proj = |name: &str, rows: usize, cols: usize| -> Result<Packed> {
            let base = format!("{p}.{name}_weight");
            let (w_, s_) = if fp4 {
                (
                    w.bytes(s, &base, Dtype::U8, &[NE, rows, cols / 2])?,
                    w.bytes(s, &format!("{base}_scale"), Dtype::F8_E4M3, &[NE, rows, cols / 16])?,
                )
            } else {
                (
                    w.bytes(s, &base, Dtype::F8_E4M3, &[NE, rows, cols])?,
                    w.bytes(s, &format!("{base}_scale"), Dtype::U8, &[NE, rows, cols / 32])?,
                )
            };
            let f = if fp4 {
                let amax = w.f32_host(&format!("{base}_amax"), NE)?;
                let den = w.f32_host(&format!("{base}_outer_scale_denominator"), 1)?[0];
                // f32 division, as Transformers' amax.float() / denominator.float()
                amax.iter().map(|a| a / den).collect()
            } else {
                vec![1f32; NE]
            };
            Ok(Packed { w: w_, s: s_, f: s.clone_htod(&f)? })
        };
        Ok(Experts { fmt: if fp4 { "fp4" } else { "fp8" }, w13: proj("w13", 2 * FF, H)?, w2: proj("w2", H, FF)? })
    }

    /// A GGUF's experts of layer `p` (model.llm.layers.L.mlp.experts): blk.L.ffn_gate_up_exps (gate rows, then up rows)
    /// and ffn_down_exps, NVFP4 with a factor per expert (.scale) or Q8_0, into the vendor's layouts: rows interleaved
    /// (2i gate i, 2i + 1 up i), NVFP4's codes and scales apart (gguf::nvfp4_row), Q8_0's int8 values and f16 scales
    /// apart. The same values.
    fn load_gguf(s: &Arc<CudaStream>, g: &crate::gguf::Gguf, p: &str) -> Result<Self> {
        use crate::gguf::Ty;
        let l: usize = p.split('.').nth(3).context("layer")?.parse()?;
        let proj = |name: &str, rows: usize, cols: usize, interleave: bool| -> Result<(Ty, Packed)> {
            let (t, d, data) = g.get(&format!("blk.{l}.{name}.weight"))?;
            ensure!(d == [cols, rows, NE], "blk.{l}.{name}: dims {d:?}");
            let (per, bytes) = t.block();
            let rb = cols / per * bytes;
            // vendor row r of an expert = GGUF row src(r)
            let src = |r: usize| if interleave { if r.is_multiple_of(2) { r / 2 } else { FF + r / 2 } } else { r };
            match t {
                Ty::NVFP4 => {
                    let (mut w_, mut s_) = (vec![0u8; NE * rows * cols / 2], vec![0u8; NE * rows * cols / 16]);
                    for e in 0..NE {
                        for r in 0..rows {
                            let o = e * rows + r;
                            let at = (e * rows + src(r)) * rb;
                            crate::gguf::nvfp4_row(
                                &data[at..at + rb],
                                cols,
                                &mut w_[o * cols / 2..(o + 1) * cols / 2],
                                &mut s_[o * cols / 16..(o + 1) * cols / 16],
                            );
                        }
                    }
                    let f = g.get(&format!("blk.{l}.{name}.scale"))?;
                    ensure!(f.0 == Ty::F32 && f.2.len() == 4 * NE, "blk.{l}.{name}.scale: {:?}", f.0);
                    let f: Vec<f32> = f.2.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
                    Ok((t, Packed { w: s.clone_htod(&w_)?, s: s.clone_htod(&s_)?, f: s.clone_htod(&f)? }))
                }
                Ty::Q8_0 => {
                    let (mut w_, mut s_) = (vec![0u8; NE * rows * cols], vec![0u8; NE * rows * cols / 32 * 2]);
                    for e in 0..NE {
                        for r in 0..rows {
                            let o = e * rows + r;
                            let at = (e * rows + src(r)) * rb;
                            for (b, blk) in data[at..at + rb].as_chunks::<34>().0.iter().enumerate() {
                                let sb = (o * cols / 32 + b) * 2;
                                s_[sb..sb + 2].copy_from_slice(&blk[..2]);
                                w_[o * cols + b * 32..o * cols + b * 32 + 32].copy_from_slice(&blk[2..]);
                            }
                        }
                    }
                    let f = vec![1f32; NE];
                    Ok((t, Packed { w: s.clone_htod(&w_)?, s: s.clone_htod(&s_)?, f: s.clone_htod(&f)? }))
                }
                _ => bail!("blk.{l}.{name}: experts as {t:?}"),
            }
        };
        let (t13, w13) = proj("ffn_gate_up_exps", 2 * FF, H, true)?;
        let (t2, w2) = proj("ffn_down_exps", H, FF, false)?;
        ensure!(t13 == t2, "layer {l}: experts in {t13:?} and {t2:?}");
        Ok(Experts { fmt: if t13 == Ty::NVFP4 { "fp4" } else { "q8" }, w13, w2 })
    }
}

/// A message gate of a loop layer (controllers.{attn, k, v, mlp}): down [64][2H], forget and gain [H][64]
struct Gate {
    down: Tc,
    forget: Tc,
    gain: Tc,
    /// the same row-major (bf16) for the decode path's fused gates (kernels/inkling.cu sp_gates)
    rm: [CudaSlice<u16>; 3],
}

/// kernels/inkling.cu GateW: per gate of a sp_gates launch its down, forget and gain matrices (row-major bf16)
#[repr(C)]
#[derive(Clone, Copy)]
struct GateArg {
    down: [u64; 3],
    forget: [u64; 3],
    gain: [u64; 3],
}
unsafe impl cudarc::driver::DeviceRepr for GateArg {}

/// A key or value projection's short convolution: static taps [C][1][4], or the full layers' static [4][C] plus the
/// per-token taps' projection [NKV * 4][H]
enum Conv {
    Static(CudaSlice<u16>),
    Dynamic(CudaSlice<u16>, Tc),
}

struct Layer {
    full: bool,
    /// the attention input's queries [nq][H] (none in layer 0), the MLP input's [H]
    attn_q: Option<CudaSlice<f32>>,
    mlp_q: CudaSlice<f32>,
    /// the input norms: q, k, v (a sliding layer's one norm three times)
    in_norm: [CudaSlice<u16>; 3],
    post_norm: CudaSlice<u16>,
    wq: Tc,
    wk: Tc,
    wv: Tc,
    wr: Tc,
    wo: Tc,
    wg: Tc,
    wsink: Tc,
    qscale: CudaSlice<u16>,
    relscale: CudaSlice<u16>,
    relproj: CudaSlice<u16>,
    kconv: Conv,
    vconv: Conv,
    attn_conv: CudaSlice<u16>,
    mlp_conv: CudaSlice<u16>,
    router: Tc,
    /// the router row-major (bf16 [NE][H]) for the decode path's fused logits (kernels/inkling.cu router_w)
    router_rm: CudaSlice<u16>,
    bias: CudaSlice<f32>,
    ex: Experts,
    /// loop layers: the q, k, v and MLP message gates
    gates: Option<[Gate; 4]>,
}

impl Layer {
    fn load(s: &Arc<CudaStream>, w: &Weights, i: usize, pack: &CudaFunction) -> Result<Self> {
        let p = format!("model.llm.layers.{i}");
        let full = (i + 1).is_multiple_of(BLOCK);
        let b = |n: &str, shape: &[usize]| w.bf16(s, &format!("{p}.{n}"), shape);
        // a matrix for the products: packed on the device
        let t = |n: &str, rows: usize, cols: usize| -> Result<Tc> { w.tc(s, pack, &format!("{p}.{n}"), rows, cols) };
        // attn_res.attn_queries.{i - 1} belongs to layer i
        let attn_q = if i == 0 {
            None
        } else {
            Some(w.f32(s, &format!("model.llm.attn_res.attn_queries.{}", i - 1), if full { 3 * H } else { H })?)
        };
        let mlp_q = w.f32(s, &format!("model.llm.attn_res.mlp_queries.{i}"), H)?;
        let in_norm = if full {
            [b("q_input_norm.weight", &[H])?, b("k_input_norm.weight", &[H])?, b("v_input_norm.weight", &[H])?]
        } else {
            [b("attn_norm.weight", &[H])?, b("attn_norm.weight", &[H])?, b("attn_norm.weight", &[H])?]
        };
        let conv = |n: &str| -> Result<Conv> {
            Ok(if full {
                Conv::Dynamic(
                    b(&format!("attn.{n}.static_w"), &[CONVK, KVD])?,
                    t(&format!("attn.{n}.weight_proj"), NKV * CONVK, H)?,
                )
            } else {
                Conv::Static(b(&format!("attn.{n}.weight"), &[KVD, 1, CONVK])?)
            })
        };
        let gates = if (LOOP.0..LOOP.1).contains(&i) {
            let g = |n: &str| -> Result<Gate> {
                Ok(Gate {
                    down: t(&format!("controllers.{n}.down_weight"), GATE_RANK, 2 * H)?,
                    forget: t(&format!("controllers.{n}.forget_weight"), H, GATE_RANK)?,
                    gain: t(&format!("controllers.{n}.gain_weight"), H, GATE_RANK)?,
                    rm: [
                        b(&format!("controllers.{n}.down_weight"), &[GATE_RANK, 2 * H])?,
                        b(&format!("controllers.{n}.forget_weight"), &[H, GATE_RANK])?,
                        b(&format!("controllers.{n}.gain_weight"), &[H, GATE_RANK])?,
                    ],
                })
            };
            Some([g("attn")?, g("k")?, g("v")?, g("mlp")?])
        } else {
            None
        };
        Ok(Layer {
            full,
            attn_q,
            mlp_q,
            in_norm,
            post_norm: b("mlp_norm.weight", &[H])?,
            wq: t("attn.wq_du.weight", QW, H)?,
            wk: t("attn.wk_dv.weight", KVD, H)?,
            wv: t("attn.wv_dv.weight", KVD, H)?,
            wr: t("attn.wr_du.weight", NH * DREL, H)?,
            wo: t("attn.wo_ud.weight", H, QW)?,
            wg: t("attn.gate_attn.weight", QW, H)?,
            wsink: t("attn.attn_sink_proj.weight", NH, H)?,
            qscale: b("attn.q_l2_clip.scale", &[NH, HD])?,
            relscale: b("attn.rel_l2_clip.scale", &[NH, DREL])?,
            relproj: b("attn.rel_logits_proj.proj", &[DREL, 1024])?,
            kconv: conv("k_sconv")?,
            vconv: conv("v_sconv")?,
            attn_conv: b("attn_sconv.weight", &[H, 1, CONVK])?,
            mlp_conv: b("mlp_sconv.weight", &[H, 1, CONVK])?,
            router: t("mlp.gate.weight", NE, H)?,
            router_rm: b("mlp.gate.weight", &[NE, H])?,
            bias: w.f32(s, &format!("{p}.mlp.gate.bias"), NE)?,
            ex: Experts::load(s, w, &format!("{p}.mlp.experts"))?,
            gates,
        })
    }
}

/// Bytes of a position's keys (or values) in a visit's cache: KVD int8 and an f32 scale per head (KROW in the kernels)
const KROW: usize = KVD + 4 * NKV;
/// Bytes of a position's keys (or values) in a sliding visit's ring: KVD f16 (KROW16 in the kernels)
const KROW16: usize = 2 * KVD;
/// The caches of one layer visit: keys and values [slots][len][KROW] (len: the context, or the sliding ring) and the
/// convolution states [slots][CONV_RING][C] of the key, value, post-attention and post-MLP convolutions
struct Visit {
    layer: usize,
    len: usize,
    k: CudaSlice<i8>,
    v: CudaSlice<i8>,
    conv: [CudaSlice<f32>; 4],
    /// the decode path's product lists (tc_seg): q, r, sink, gate, k, v (and the per-token taps); with messages the
    /// q/k/v gates' down and forget/gain products, and the MLP gate's
    dec: Option<DecSegs>,
}

impl Visit {
    /// A full layer's visit: its cache holds every position (else the sliding ring)
    fn full(&self) -> bool {
        (self.layer + 1).is_multiple_of(BLOCK)
    }
}

/// A list of products for one tc_seg launch (kernels/inkling.cu Segs): its table, blocks and warps a block (the K
/// split)
struct SegList {
    table: CudaSlice<u8>,
    blocks: usize,
    ks: usize,
}

/// Warps a block of the tensor-core products: K split so that `tiles` 16-row tiles give enough warps (a few hundred),
/// 8 for long rows, at most the columns' 16-wide tiles
/// Warps a tensor-core product aims for at least (more k-splits until then)
const KS_WARPS: usize = 512;
fn k_split(tiles: usize, cols: usize) -> usize {
    let kt = cols / 16;
    [4, 8, 16, 32]
        .into_iter()
        .find(|&k| tiles * k >= KS_WARPS || k * 2 > kt)
        .unwrap_or(32)
        .max(if cols >= 3072 { 16 } else { 4 })
        .min(kt.next_power_of_two().max(4))
}

struct DecSegs {
    qkv: SegList,
}

/// One product of a SegList: (weight, its format flag: 2 for Q8_0), input, output (device pointers), rows, columns,
/// input and output row strides
struct SegDef((P, usize), P, P, usize, usize, usize, usize);

/// kernels/inkling.cu's `Segs`: MAXSEG entries of three pointers and six ints, then the count (584 bytes); a
/// product's blocks are its 16-row tiles (the tensor-core products, tc_seg)
fn seg_list(s: &Arc<CudaStream>, defs: &[SegDef]) -> Result<SegList> {
    const MAXSEG: usize = 12;
    ensure!(defs.len() <= MAXSEG, "{} products in one list", defs.len());
    let mut bytes = vec![0u8; MAXSEG * 48 + 8];
    let mut block0 = 0usize;
    for (i, d) in defs.iter().enumerate() {
        let o = i * 48;
        for (j, p) in [d.0.0, d.1, d.2].iter().enumerate() {
            bytes[o + 8 * j..o + 8 * j + 8].copy_from_slice(&p.0.to_le_bytes());
        }
        ensure!(d.4.is_multiple_of(16), "a product of {} columns", d.4);
        for (j, v) in [d.3, d.4, d.5, d.6, block0, d.0.1].iter().enumerate() {
            bytes[o + 24 + 4 * j..o + 28 + 4 * j].copy_from_slice(&(*v as i32).to_le_bytes());
        }
        block0 += d.3.div_ceil(16);
    }
    bytes[MAXSEG * 48..MAXSEG * 48 + 4].copy_from_slice(&(defs.len() as i32).to_le_bytes());
    let kmin = defs.iter().map(|d| d.4).min().unwrap_or(16);
    Ok(SegList { table: s.clone_htod(&bytes)?, blocks: block0, ks: k_split(block0, kmin) })
}

/// The step's activations, f32, for MAX_TOK tokens
struct Bufs {
    h: CudaSlice<f32>,
    /// finished blocks [MAXB][MAX_TOK][H]: 0-3 the blocks, 4 the previous pass's last block, 5 its output
    blocks: CudaSlice<f32>,
    pre_h: CudaSlice<f32>,
    /// attention inputs [3][N][H] (q, k, v) / messages [4][N][H]
    ain: CudaSlice<f32>,
    msg: CudaSlice<f32>,
    /// gated inputs [3][N][H], normed inputs [3][N][H]
    gated: CudaSlice<f32>,
    xn: CudaSlice<f32>,
    q: CudaSlice<f32>,
    kraw: CudaSlice<f32>,
    vraw: CudaSlice<f32>,
    kc: CudaSlice<f32>,
    vc: CudaSlice<f32>,
    dynk: CudaSlice<f32>,
    rel: CudaSlice<f32>,
    sink: CudaSlice<f32>,
    g: CudaSlice<f32>,
    att: CudaSlice<f32>,
    o: CudaSlice<f32>,
    a: CudaSlice<f32>,
    res: CudaSlice<f32>,
    min: CudaSlice<f32>,
    rl: CudaSlice<f32>,
    idx: CudaSlice<i32>,
    wt: CudaSlice<f32>,
    act: CudaSlice<f32>,
    y: CudaSlice<f32>,
    /// the prompt path's experts, grouped (grp_plan): the pairs' slots [n TOPK] and the slots' pairs [GRP_SLOTS], the
    /// items (expert, first tile, tiles) [GRP_ITEMS], their count and the tiles' count; the inputs' fragments
    /// (grp_pack: [tiles][H / 16][3][32] of 8 bytes) and the slots' sums [GRP_SLOTS][2 FF] (gate and up, then down)
    gslot: CudaSlice<i32>,
    gpair: CudaSlice<i32>,
    giexp: CudaSlice<i32>,
    git0: CudaSlice<i32>,
    gitn: CudaSlice<i32>,
    gni: CudaSlice<i32>,
    gntt: CudaSlice<i32>,
    gxp: CudaSlice<u64>,
    gy: CudaSlice<f32>,
    /// the prompt path's relative biases [n][NH][1024] (attn_relb)
    relb: CudaSlice<f32>,
    mo: CudaSlice<f32>,
    mc: CudaSlice<f32>,
    /// gate scratch: [N][2H], [N][64], [N][H] twice
    gin: CudaSlice<f32>,
    gd: CudaSlice<f32>,
    gf: CudaSlice<f32>,
    gg: CudaSlice<f32>,
    /// output rows [MAX_OUT][H]
    out: CudaSlice<f32>,
    outn: CudaSlice<f32>,
    /// the decode path: normed attention inputs [3][DEC_TOK][H], unnormed mixes [3][DEC_TOK][H], the gates'
    /// inputs [3][DEC_TOK][2H], downs [3][DEC_TOK][64], forget/gain [6][DEC_TOK][H], the per-token taps [DEC_TOK][64],
    /// the attention's split partials [DEC_TOK][NH][ASPLIT][HD + 2]
    dx: CudaSlice<f32>,
    dain: CudaSlice<f32>,
    ddyn: CudaSlice<f32>,
    dpart: CudaSlice<f32>,
    /// the split kernels' row partials [2][DEC_TOK][NSB][32] and their barriers [DEC_TOK][2] (u32, zeroed)
    sp_part: CudaSlice<f32>,
    sp_bar: CudaSlice<f32>,
    /// the fused router's partials [DEC_TOK][NSB][NE]
    rpart: CudaSlice<f32>,
    /// sp_gates' partial sums [3 DEC_TOK][NSB][2 GATE_RANK + 2]
    gpart: CudaSlice<f32>,
    /// a multi-token decode step's expert plan (dec_route): distinct experts, their first pairs, the pairs by
    /// expert, the count
    uexp: CudaSlice<i32>,
    ustart: CudaSlice<i32>,
    upair: CudaSlice<i32>,
    nu: CudaSlice<i32>,
    /// the plan as work items of at most 2 tokens (route_plan): expert, first pair, count; the count of items
    iexp: CudaSlice<i32>,
    ip0: CudaSlice<i32>,
    ic: CudaSlice<i32>,
    ni: CudaSlice<i32>,
}

pub struct Model {
    s: Arc<CudaStream>,
    _m: Arc<CudaModule>,
    k: HashMap<&'static str, CudaFunction>,
    st: Step,
    /// the embedding's rows as bytes: bf16 on the device, or (embed_q8) a GGUF's Q8_0 blocks in host memory mapped
    /// for the device (a step reads a row a token: 2.4 KB over PCIe for 0.46 GiB more context)
    embed: CudaSlice<u8>,
    embed_host: Option<crate::cuda::vmm::HostMapped>,
    embed_q8: bool,
    embed_norm: CudaSlice<u16>,
    final_q: CudaSlice<f32>,
    final_norm: CudaSlice<u16>,
    /// message queries [12][4][H]: q, k, v, mlp per loop layer
    msg_q: CudaSlice<f32>,
    unembed: Tc,
    /// the drafter's unembedding: the draft vocabulary's rows (mtp_draft_vocab_ids.pt; a multiple of 16) and their
    /// token ids. None: the whole vocabulary (QWENNY_FULL_DRAFT_VOCAB, or no such file)
    draft_unembed: Option<(Tc, CudaSlice<i32>)>,
    layers: Vec<Layer>,
    /// per visit the edits (an abliteration adapter: --adapter) of what its attention and MLP write, and of what they
    /// read (their input mixes, before the norms), their buffers, and per slot whether its tokens take them
    /// (Engine::set_adapter)
    edits: Vec<[EditArg; 4]>,
    edit_bufs: Vec<CudaSlice<f32>>,
    edit_on: CudaSlice<f32>,
    edit_flags: Vec<bool>,
    /// capture_forward's rows: the last k tokens' h after each visit
    cap: RefCell<Option<(usize, Vec<f32>)>>,
    visits: Vec<Visit>,
    /// per slot the position after its last step's last token: where its caches end (saved sessions, cache_room)
    end: Vec<usize>,
    /// the step's tokens are one slot's (the prompt path's tile attention takes 16 tokens of a slot a warp)
    one_slot: bool,
    /// the sliding rings int8 as the full layers' caches (rows of KROW bytes; else f16, KROW16)
    ring8: bool,
    b: Bufs,
    /// decode-sized steps replay as CUDA graphs, one per step shape (every buffer is fixed; positions are read on
    /// the device)
    graphs: Graphs<[usize; 6]>,
    /// the checkpoint's drafter (mtp.safetensors), when it has one
    ds: Option<dspark::DSpark>,
    /// QWENNY_PROF=1: every kernel timed with events (graphs off), per step size; printed when the model goes
    prof: Option<Prof>,
}

/// Kernel times per step size (QWENNY_PROF): launches of the step being timed, then the totals per (step kind, kernel)
#[derive(Default)]
pub(crate) struct Prof {
    pub(crate) pending: RefCell<Vec<(String, cudarc::driver::CudaEvent, cudarc::driver::CudaEvent)>>,
    totals: RefCell<HashMap<(String, String), (f64, usize)>>,
    steps: RefCell<HashMap<String, usize>>,
}

impl Prof {
    /// The pending launches' times, as one step of `kind`
    pub(crate) fn collect(&self, s: &CudaStream, kind: String) -> Result<()> {
        s.synchronize()?;
        let mut t = self.totals.borrow_mut();
        for (name, a, b) in self.pending.borrow_mut().drain(..) {
            let e = t.entry((kind.clone(), name)).or_insert((0.0, 0));
            e.0 += a.elapsed_ms(&b)? as f64;
            e.1 += 1;
        }
        drop(t);
        *self.steps.borrow_mut().entry(kind).or_insert(0) += 1;
        // a server is killed, not dropped: the table every 256 steps too
        if self.steps.borrow().values().sum::<usize>().is_multiple_of(256) {
            self.report();
        }
        Ok(())
    }

    pub(crate) fn report(&self) {
        let (t, steps) = (self.totals.borrow(), self.steps.borrow());
        let mut kinds: Vec<&String> = steps.keys().collect();
        kinds.sort();
        for kind in kinds {
            let n = steps[kind] as f64;
            let mut rows: Vec<(&String, &(f64, usize))> =
                t.iter().filter(|(k, _)| &k.0 == kind).map(|(k, v)| (&k.1, v)).collect();
            rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
            let total: f64 = rows.iter().map(|r| r.1.0).sum();
            eprintln!("prof {kind}: {} steps, {:.3} ms of kernels per step", steps[kind], total / n);
            for (name, (ms, c)) in rows {
                eprintln!("  {name:22} {:8.1} us/step {:6.1} launches/step", ms * 1000.0 / n, *c as f64 / n);
            }
        }
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        if let Some(p) = &self.prof {
            p.report();
        }
    }
}

const KERNELS: &[&str] = &[
    "mm_bf16",
    "tc_pack",
    "tc_r1_k4",
    "tc_r1_k8",
    "tc_r1_k16",
    "tc_r1_k32",
    "tc_seg_r1_k4",
    "tc_seg_r1_k8",
    "tc_seg_r1_k16",
    "tc_seg_r1_k32",
    "tc_r1_k4_t2",
    "tc_r1_k8_t2",
    "tc_r1_k16_t2",
    "tc_seg_r1_k4_t2",
    "tc_seg_r1_k8_t2",
    "tc_seg_r1_k16_t2",
    "gemv_t1",
    "gemv_t2",
    "gemv_t4",
    "gemv_t8",
    "gemv_t16",
    "dec_attn",
    "dec_attn_out",
    "fa",
    "fa8",
    "fa16",
    "fa_combine",
    "ds_fa_combine",
    "dec_route",
    "sp_pre",
    "sp_post_attn",
    "sp_mlp_out",
    "sp_msgs",
    "sp_gates",
    "edit_rows",
    "dec_qkv_h",
    "item_up_fp4",
    "item_up_fp8",
    "item_up_q8",
    "item_down_fp4",
    "item_down_fp8",
    "item_down_q8",
    "exp_up_fp4_t1",
    "exp_down_fp4_t1",
    "exp_up_fp8_t1",
    "exp_up_q8_t1",
    "exp_down_fp8_t1",
    "exp_down_q8_t1",
    "ds_mix",
    "ds_ctx_kv",
    "ds_block_in",
    "ds_block_qk",
    "ds_attn",
    "ds_swiglu",
    "ds_head_j",
    "ds_head_update",
    "ds_head_logits",
    "ds_head_take",
    "ds_gather",
    "ds_hf_cat",
    "ds_transpose_bf16",
    "embed",
    "rmsnorm",
    "head_norm",
    "conv_static",
    "conv_dynamic",
    "conv_keep",
    "kv_put",
    "attention",
    "gate_sigmoid",
    "attn_res",
    "gate_in",
    "gate_mix",
    "add",
    "route",
    "moe_up_fp4",
    "moe_up_fp8",
    "moe_up_q8",
    "moe_down_fp4",
    "moe_down_fp8",
    "moe_down_q8",
    "moe_sum",
    "grp_plan",
    "grp_pack_x",
    "grp_pack_act",
    "grp_up_fp4",
    "grp_up_fp8",
    "grp_up_q8",
    "grp_down_fp4",
    "grp2_up_fp4",
    "grp2_down_fp4",
    "grp_down_fp8",
    "grp2_up_fp8",
    "grp2_down_fp8",
    "grp_down_q8",
    "grp2_up_q8",
    "grp2_down_q8",
    "grp_sum",
    "tcg_pack",
    "tcg_mm",
    "tcg_mm_q8",
    "tcg2_q8",
    "attn_relb",
    "attn_tile",
    "gather_rows",
    "logits_final",
];

/// The (layer, pass) of each of the 48 visits in order
fn visit_order() -> Vec<(usize, usize)> {
    let mut v: Vec<(usize, usize)> = (0..LOOP.0).map(|l| (l, 0)).collect();
    for pass in 0..PASSES {
        v.extend((LOOP.0..LOOP.1).map(|l| (l, pass)));
    }
    v.extend((LOOP.1..LOOP.0 + LAYERS - LOOP.0).map(|l| (l, 0)));
    v
}

fn check_config(config: &Json) -> Result<()> {
    let t = &config["text_config"];
    let get = |k: &str| t[k].as_u64().map(|v| v as usize);
    let want = [
        ("hidden_size", H),
        ("num_hidden_layers", LAYERS),
        ("num_attention_heads", NH),
        ("num_key_value_heads", NKV),
        ("head_dim", HD),
        ("d_rel", DREL),
        ("rel_extent", 1024),
        ("sliding_window_size", WIN),
        ("sconv_kernel_size", CONVK),
        ("n_routed_experts", NE),
        ("num_experts_per_tok", TOPK),
        ("intermediate_size", FF),
        ("unpadded_vocab_size", VOCAB_REAL),
        ("n_layers_per_attn_res_block", BLOCK),
    ];
    for (k, v) in want {
        ensure!(get(k) == Some(v), "text_config.{k} = {}: the kernels are built for {v}", t[k]);
    }
    let lc = &t["loop_config"];
    ensure!(
        lc["core_start"] == LOOP.0
            && lc["core_end"] == LOOP.1
            && lc["num_passes"] == PASSES
            && lc["gate_rank"] == GATE_RANK,
        "loop_config {lc}: the engine runs layers 6-17 three times with gates of rank 64"
    );
    ensure!(lc["is_varloop"] != true, "the variable-loop variant is not supported");
    let locals: Vec<usize> = t["local_layer_ids"]
        .as_array()
        .context("local_layer_ids")?
        .iter()
        .filter_map(|v| v.as_u64().map(|v| v as usize))
        .collect();
    ensure!(locals == (0..LAYERS).filter(|i| (i + 1) % BLOCK != 0).collect::<Vec<_>>(), "local_layer_ids {locals:?}");
    Ok(())
}

impl Model {
    pub fn load(dir: &Path, max_ctx: usize, slots: usize, adapter: Option<&Adapter>) -> Result<Self> {
        let config: Json = serde_json::from_str(&fs::read_to_string(dir.join("config.json"))?)?;
        check_config(&config)?;
        let (s, m) = crate::cuda::core::open(include_str!(concat!(env!("OUT_DIR"), "/inkling.ptx")))?;
        let mut k = HashMap::new();
        for &n in KERNELS {
            k.insert(n, m.load_function(n).with_context(|| format!("kernel {n}"))?);
        }
        // a GGUF in the directory (Unsloth's), else the vendor's checkpoint
        let gguf = fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .find(|p| p.extension().is_some_and(|e| e == "gguf"));
        let w = Weights::open(&gguf.unwrap_or_else(|| dir.join("model-00001-of-00001.safetensors")))?;
        let memlog = |what: &str| {
            if std::env::var_os("QWENNY_MEMLOG").is_some() {
                let (free, total) = cudarc::driver::result::mem_get_info().unwrap_or((0, 0));
                eprintln!("mem: {what}: {:.3} GiB used", (total - free) as f64 / 1073741824.0);
            }
        };
        memlog("context");
        let layers = (0..LAYERS)
            .map(|i| Layer::load(&s, &w, i, &k["tc_pack"]).with_context(|| format!("layer {i}")))
            .collect::<Result<Vec<_>>>()?;
        // [24][H]: the query and MLP queries of the 12 loop layers; the key and value queries
        let mq = w.f32_host("model.llm.middle_cycle_cross_pass_queries", 24 * H)?;
        let mkv = w.f32_host("model.llm.middle_cycle_cross_pass_kv_queries", 24 * H)?;
        let mut msg_q = Vec::with_capacity(12 * 4 * H);
        for j in 0..12 {
            for (src, r) in [(&mq, 2 * j), (&mkv, 2 * j), (&mkv, 2 * j + 1), (&mq, 2 * j + 1)] {
                msg_q.extend_from_slice(&src[r * H..(r + 1) * H]);
            }
        }
        let (embed, embed_host, embed_q8) = match &w.gg {
            Some(_) => {
                let (t, d, data, _) = w.gg("model.llm.embed.weight")?;
                ensure!(t == crate::gguf::Ty::Q8_0 && d == [H, 201024], "token_embd: {t:?} {d:?}");
                (s.alloc_zeros(16)?, Some(crate::cuda::vmm::HostMapped::new(&s, data)?), true)
            }
            None => {
                let v = w.bf16_host("model.llm.embed.weight", &[201024, H])?;
                (s.clone_htod(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?, None, false)
            }
        };
        let embed_norm = w.bf16(&s, "model.llm.embed_norm.weight", &[H])?;
        let final_q = w.f32(&s, "model.llm.attn_res.output_query", H)?;
        let final_norm = w.bf16(&s, "model.llm.norm.weight", &[H])?;
        let unembed = match &w.gg {
            Some(_) => w.tc(&s, &k["tc_pack"], "model.llm.unembed.weight", VOCAB, H)?,
            None => Tc::pack(&s, &k["tc_pack"], &w.bf16_rows(&s, "model.llm.unembed.weight", VOCAB, H)?, VOCAB, H)?,
        };
        let msg_q = s.clone_htod(&msg_q)?;
        let draft_unembed = match crate::draft_vocab::draft_ids(dir, VOCAB_REAL)? {
            Some(ids) if std::env::var_os("QWENNY_FULL_DRAFT_VOCAB").is_none() => {
                let ids = &ids[..ids.len() / 16 * 16];
                let tc = if w.gg.is_some() {
                    // the draft vocabulary's Q8_0 rows
                    let (_, _, data, _) = w.gg("model.llm.unembed.weight")?;
                    let rb = H / 32 * 34;
                    let rows: Vec<u8> = ids
                        .iter()
                        .flat_map(|&t| data[t as usize * rb..(t as usize + 1) * rb].iter().copied())
                        .collect();
                    Tc::q8(&s, &rows, ids.len(), H)?
                } else {
                    let (dt, sh, data) = w.get("model.llm.unembed.weight")?;
                    ensure!(dt == Dtype::BF16 && sh.len() == 2 && sh[1] == H, "the unembedding: {dt:?} {sh:?}");
                    let mut rows = Vec::with_capacity(ids.len() * H);
                    for &t in ids {
                        let r = &data[t as usize * H * 2..(t as usize + 1) * H * 2];
                        rows.extend(r.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)));
                    }
                    Tc::pack(&s, &k["tc_pack"], &s.clone_htod(&rows)?, ids.len(), H)?
                };
                let ids: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
                Some((tc, s.clone_htod(&ids)?))
            }
            _ => None,
        };
        drop(w);
        memlog("weights");

        let z = |n: usize| -> Result<CudaSlice<f32>> { Ok(s.alloc_zeros::<f32>(n)?) };
        let n = MAX_TOK;
        let b = Bufs {
            h: z(n * H)?,
            blocks: z(MAXB * n * H)?,
            pre_h: z(n * H)?,
            ain: z(3 * n * H)?,
            msg: z(4 * n * H)?,
            gated: z(3 * n * H)?,
            xn: z(3 * n * H)?,
            q: z(n * QW)?,
            kraw: z(n * KVD)?,
            vraw: z(n * KVD)?,
            kc: z(n * KVD)?,
            vc: z(n * KVD)?,
            dynk: z(n * NKV * CONVK)?,
            rel: z(n * NH * DREL)?,
            sink: z(n * NH)?,
            g: z(n * QW)?,
            att: z(n * QW)?,
            o: z(n * H)?,
            a: z(n * H)?,
            res: z(n * H)?,
            min: z(n * H)?,
            rl: z(n * NE)?,
            idx: s.alloc_zeros::<i32>(n * TOPK)?,
            wt: z(n * TOPK)?,
            act: z(DEC_TOK * TOPK * FF)?,
            y: z(DEC_TOK * TOPK * H)?,
            gslot: s.alloc_zeros::<i32>(n * TOPK)?,
            gpair: s.alloc_zeros::<i32>(grp_tiles(n) * 8)?,
            giexp: s.alloc_zeros::<i32>(grp_items(n))?,
            git0: s.alloc_zeros::<i32>(grp_items(n))?,
            gitn: s.alloc_zeros::<i32>(grp_items(n))?,
            gni: s.alloc_zeros::<i32>(1)?,
            gntt: s.alloc_zeros::<i32>(1)?,
            gxp: s.alloc_zeros::<u64>(grp_tiles(n) * (H / 16) * 32)?,
            gy: z(grp_tiles(n) * 8 * 2 * FF)?,
            relb: z(n * NH * WIN)?,
            mo: z(n * H)?,
            mc: z(n * H)?,
            gin: z(n * 2 * H)?,
            gd: z(n * GATE_RANK)?,
            gf: z(n * H)?,
            gg: z(n * H)?,
            out: z(MAX_OUT * H)?,
            outn: z(MAX_OUT * H)?,
            dx: z(3 * DEC_TOK * H)?,
            dain: z(3 * DEC_TOK * H)?,
            ddyn: z(DEC_TOK * 2 * NKV * CONVK)?,
            dpart: z(DEC_TOK * NH * FA_SPLITS.max(ASPLIT) * (HD + 2))?,
            sp_part: z(2 * 3 * DEC_TOK * NSB * 32)?,
            sp_bar: z(2 * 3 * DEC_TOK)?,
            rpart: z(DEC_TOK * NSB * NE)?,
            gpart: z(3 * DEC_TOK * NSB * (2 * GATE_RANK + 2))?,
            uexp: s.alloc_zeros::<i32>(NE)?,
            ustart: s.alloc_zeros::<i32>(NE + 1)?,
            upair: s.alloc_zeros::<i32>(DEC_TOK * TOPK)?,
            nu: s.alloc_zeros::<i32>(1)?,
            iexp: s.alloc_zeros::<i32>(DEC_TOK * TOPK)?,
            ip0: s.alloc_zeros::<i32>(DEC_TOK * TOPK)?,
            ic: s.alloc_zeros::<i32>(DEC_TOK * TOPK)?,
            ni: s.alloc_zeros::<i32>(1)?,
        };
        let st = Step::new(
            &s,
            &m,
            slots,
            max_ctx,
            VOCAB,
            Segments { short: 0, max_dec: 0, ptile: MAX_TOK, cut: usize::MAX },
        )?;

        let edit_on = s.alloc_zeros::<f32>(slots)?;
        memlog("buffers");
        let mut model = Model {
            s,
            _m: m,
            k,
            st,
            embed,
            embed_host,
            embed_q8,
            embed_norm,
            final_q,
            final_norm,
            msg_q,
            unembed,
            draft_unembed,
            layers,
            edits: Vec::new(),
            edit_bufs: Vec::new(),
            edit_on,
            edit_flags: vec![false; slots],
            cap: RefCell::new(None),
            visits: Vec::new(),
            end: vec![0; slots],
            one_slot: false,
            ring8: false,
            b,
            graphs: Graphs::new(None),
            ds: None,
            prof: std::env::var_os("QWENNY_PROF").map(|_| Prof::default()),
        };
        // the drafter first (its weights and the head folded into the unembedding), then the caches in what is left
        if dir.join("mtp.safetensors").exists() && std::env::var_os("QWENNY_NO_DRAFTS").is_none() {
            model.ds = Some(dspark::DSpark::load(&model, dir, slots).context("the DSpark drafter")?);
        }
        memlog("drafter");
        let s = model.s.clone();
        let z = |n: usize| -> Result<CudaSlice<f32>> { Ok(s.alloc_zeros::<f32>(n)?) };
        // the caches: what fits of the context asked for
        let order = visit_order();
        let full_visits = order.iter().filter(|(l, _)| (l + 1).is_multiple_of(BLOCK)).count();
        let conv_bytes = order.len() * slots * CONV_RING * (2 * KVD + 2 * H) * 4;
        // the sliding rings f16, or int8 as the full layers when f16 ones leave less than the context asked for
        let rings = |row: usize| (order.len() - full_visits) * slots * RING * 2 * row;
        // the drafter: its full layer per position, its two sliding layers' rings
        let (ds_pos, ds_fixed) = match &model.ds {
            Some(_) => (slots * 2 * KROW, 2 * slots * dspark::WIN * 2 * KVD * 4),
            None => (0, 0),
        };
        let per_pos = full_visits * slots * 2 * KROW + ds_pos;
        let (free, _) = cudarc::driver::result::mem_get_info()?;
        let reserve =
            std::env::var("QWENNY_RESERVE_MB").ok().and_then(|v| v.parse::<usize>().ok()).map_or(RESERVE, |m| m << 20);
        let fit =
            |row: usize| (free.saturating_sub(reserve + conv_bytes + rings(row) + ds_fixed) / per_pos) / 256 * 256;
        model.ring8 = std::env::var_os("QWENNY_RING8").is_some()
            || (fit(KROW16) < max_ctx && std::env::var_os("QWENNY_RING16").is_none());
        let fits = fit(model.ring_row());
        if model.ring8 {
            eprintln!("inkling: int8 sliding rings (f16 ones leave {} positions a slot)", fit(KROW16));
        }
        ensure!(fits >= 1024, "the caches of {slots} slots do not fit: {:.1} GiB free", free as f64 / 1073741824.0);
        let ctx = max_ctx.min(fits);
        if ctx < max_ctx {
            eprintln!("inkling: a context of {ctx} tokens fits ({max_ctx} asked for)");
        }
        for &(layer, pass) in &order {
            let len = if (layer + 1).is_multiple_of(BLOCK) { ctx } else { RING };
            let dec = Some(Self::dec_segs(&s, &model.b, &model.layers[layer], pass > 0)?);
            model.visits.push(Visit {
                layer,
                len,
                k: s.alloc_zeros::<i8>(
                    slots * len * if (layer + 1).is_multiple_of(BLOCK) { KROW } else { model.ring_row() },
                )?,
                v: s.alloc_zeros::<i8>(
                    slots * len * if (layer + 1).is_multiple_of(BLOCK) { KROW } else { model.ring_row() },
                )?,
                conv: [
                    z(slots * CONV_RING * KVD)?,
                    z(slots * CONV_RING * KVD)?,
                    z(slots * CONV_RING * H)?,
                    z(slots * CONV_RING * H)?,
                ],
                dec,
            });
        }
        if let Some(ds) = model.ds.as_mut() {
            ds.alloc_caches(&s, slots, ctx)?;
        }
        model.load_edits(adapter)?;
        model.st.max_ctx = ctx;
        if let Some(p) = &model.prof {
            model.s.synchronize()?;
            p.pending.borrow_mut().clear();
        }
        Ok(model)
    }

    /// The adapter's edits of the visits' writes: tensors model.llm.visits.<v>.{attn,mlp}_write (lora::bake's form of
    /// an abliteration: a LoRA on the write itself); without an adapter every visit's edits are none
    fn load_edits(&mut self, adapter: Option<&Adapter>) -> Result<()> {
        let on = self.p(&self.edit_on).0;
        let none = EditArg { a: 0, b: 0, r: 0, scale: 0.0, on };
        self.edits = vec![[none; 4]; self.visits.len()];
        let Some(ad) = adapter else { return Ok(()) };
        for name in ad.names() {
            let parsed = name.strip_prefix("model.llm.visits.").and_then(|r| r.strip_suffix(".weight")).and_then(|r| {
                let (v, w) = r.split_once('.')?;
                Some((v.parse::<usize>().ok()?, EDITS.iter().position(|&x| x == w)?))
            });
            let Some((v, w)) = parsed.filter(|&(v, _)| v < self.visits.len()) else {
                bail!(
                    "{name}: Inkling 2 Mini serves edits of the visits' writes and reads only (model.llm.visits.\
                     <0-47>.{{attn,mlp}}_{{write,read}}: qwenny abliterate's), not a LoRA of its weights"
                );
            };
            let (a, b, r) = ad.get(name).context("an adapter tensor")?;
            ensure!(
                r <= 32 && a.len() == r * H && b.len() == H * r,
                "{name}: rank {r}, {} / {} values",
                a.len(),
                b.len()
            );
            let (da, db) = (self.s.clone_htod(a)?, self.s.clone_htod(b)?);
            self.edits[v][w] = EditArg { a: self.p(&da).0, b: self.p(&db).0, r: r as i32, scale: ad.scale(), on };
            self.edit_bufs.extend([da, db]);
        }
        Ok(())
    }

    /// The edit `w` of visit vi (EDITS) applied to a prompt step's rows v [n][H]
    fn edit_rows(&self, vi: usize, w: usize, v: P, n: usize) -> Result<()> {
        let e = self.edits[vi][w];
        if e.a == 0 {
            return Ok(());
        }
        let ts = self.tok().0;
        self.go("edit_rows", (n, 1, 1), 256, &[A::P(v), A::E(e), A::P(ts)])
    }

    /// capture_forward's hook after a visit: the last k tokens of h
    fn capture_after(&self) -> Result<()> {
        if let Some((k, rows)) = self.cap.borrow_mut().as_mut() {
            let n = self.st.n;
            rows.extend(self.s.clone_dtoh(&self.b.h.slice((n - *k) * H..n * H))?);
        }
        Ok(())
    }

    /// The decode path's product lists of a visit of `l` (`msgs`: a pass after the first over the loop layers)
    fn dec_segs(s: &Arc<CudaStream>, b: &Bufs, l: &Layer, msgs: bool) -> Result<DecSegs> {
        let p = |x: &CudaSlice<f32>| P::of(s, x);
        let w = |x: &Tc| (P::of(s, &x.p), if x.q8 { 2 } else { 0 });
        let dx = p(&b.dx);
        let nh = DEC_TOK * H;
        // the inputs of q (and r, sink, gate), k, v: one shared normed input in sliding layers without messages
        let (xq, xk, xv) = if l.full || msgs { (dx, dx.f(nh), dx.f(2 * nh)) } else { (dx, dx, dx) };
        let mut qkv = vec![
            SegDef(w(&l.wq), xq, p(&b.q), QW, H, H, QW),
            SegDef(w(&l.wr), xq, p(&b.rel), NH * DREL, H, H, NH * DREL),
            SegDef(w(&l.wsink), xq, p(&b.sink), NH, H, H, NH),
            SegDef(w(&l.wg), xq, p(&b.g), QW, H, H, QW),
            SegDef(w(&l.wk), xk, p(&b.kraw), KVD, H, H, KVD),
            SegDef(w(&l.wv), xv, p(&b.vraw), KVD, H, H, KVD),
        ];
        if let (Conv::Dynamic(_, kp), Conv::Dynamic(_, vp)) = (&l.kconv, &l.vconv) {
            let tw = 2 * NKV * CONVK;
            qkv.push(SegDef(w(kp), xk, p(&b.ddyn), NKV * CONVK, H, H, tw));
            qkv.push(SegDef(w(vp), xv, p(&b.ddyn).f(NKV * CONVK), NKV * CONVK, H, H, tw));
        }
        Ok(DecSegs { qkv: seg_list(s, &qkv)? })
    }

    fn gemv_seg(&self, l: &SegList, n: usize) -> Result<()> {
        let t = self.p(&l.table);
        // more than 8 tokens: 16 a block (the weights read once for them)
        let (sfx, per) = if n > 8 && l.ks < 32 { ("_t2", 16) } else { ("", 8) };
        self.go(
            &format!("tc_seg_r1_k{}{sfx}", l.ks),
            (l.blocks, n.div_ceil(per), 1),
            32 * l.ks,
            &[A::P(t), A::I(n as i32)],
        )
    }

    /// One visit on the decode path (n <= DEC_TOK): as `visit`, in fused kernels
    fn visit_dec(&self, vi: usize, mut nb: usize, msgs: bool, n: usize) -> Result<usize> {
        let (b, v) = (&self.b, &self.visits[vi]);
        let l = &self.layers[v.layer];
        let d = v.dec.as_ref().context("no decode tables")?;
        let (ts, tp) = self.tok();
        let (h, blocks, msg) = (self.p(&b.h), self.p(&b.blocks), self.p(&b.msg));
        let (dx, dain) = (self.p(&b.dx), self.p(&b.dain));
        let stride = (MAX_TOK * H) as u64;
        let (nh, dnh) = (n * H, DEC_TOK * H);
        let norms: Vec<P> = l.in_norm.iter().map(|x| self.p(x)).collect();
        // the attention inputs: the mixes (and, without messages, their norms)
        let mut pa = self.pre_args(vi, nb, msgs, n);
        pa.extend([A::E(self.edits[vi][2]), A::P(ts)]);
        self.split("sp_pre", 1, n, 32, &pa)?;
        if msgs {
            // the q/k/v gates (a sliding layer's three gates share its one mix) and the norms
            let hstride = if l.full { dnh as u64 } else { 0 };
            let ga = self.gate_arg(&l.gates.as_ref().context("messages without gates")?[..3]);
            self.split(
                "sp_gates",
                3,
                n,
                128,
                &[
                    A::P(dain),
                    A::U(hstride),
                    A::P(msg),
                    A::U(nh as u64),
                    A::G(ga),
                    A::P(norms[0]),
                    A::P(norms[1]),
                    A::P(norms[2]),
                    A::P(dx),
                    A::I(n as i32),
                    A::P(P(0)),
                    A::P(P(0)),
                    A::P(P(0)),
                    A::P(self.p(&b.gpart)),
                ],
            )?;
        }
        self.gemv_seg(&d.qkv, n)?;
        let (q, rel, kraw, vraw, ddyn) =
            (self.p(&b.q), self.p(&b.rel), self.p(&b.kraw), self.p(&b.vraw), self.p(&b.ddyn));
        let (kw, vw) = match (&l.kconv, &l.vconv) {
            (Conv::Static(k), Conv::Static(v)) | (Conv::Dynamic(k, _), Conv::Dynamic(v, _)) => (self.p(k), self.p(v)),
            _ => bail!("key and value convolutions of different kinds"),
        };
        let (ck, cv, len) = (self.p(&v.k), self.p(&v.v), v.len as i32);
        let (qs, rs, rp) = (self.p(&l.qscale), self.p(&l.relscale), self.p(&l.relproj));
        let (ks, vs) = (self.p(&v.conv[0]), self.p(&v.conv[1]));
        self.go(
            "dec_qkv_h",
            (n, NKV, 1),
            128,
            &[
                A::P(q),
                A::P(qs),
                A::P(rel),
                A::P(rs),
                A::P(kraw),
                A::P(vraw),
                A::P(ddyn),
                A::P(kw),
                A::P(vw),
                A::P(ks),
                A::P(vs),
                A::P(ck),
                A::P(cv),
                A::I(len),
                A::I(l.full as i32),
                A::P(ts),
                A::P(tp),
                A::P(rp),
                A::P(if std::env::var_os("QWENNY_DEC_ATTN").is_some() { P(0) } else { self.p(&b.relb) }),
                A::I(self.ring8 as i32),
            ],
        )?;
        let (part, sink, g, att, o) = (self.p(&b.dpart), self.p(&b.sink), self.p(&b.g), self.p(&b.att), self.p(&b.o));
        if std::env::var_os("QWENNY_DEC_ATTN").is_some() {
            let sp = ASPLIT;
            self.go(
                "dec_attn",
                (n, NKV, sp),
                128,
                &[
                    A::P(q),
                    A::P(ck),
                    A::P(cv),
                    A::I(len),
                    A::I(!l.full as i32),
                    A::P(rel),
                    A::P(rp),
                    A::P(part),
                    A::P(ts),
                    A::P(tp),
                ],
            )?;
            let sp = sp as i32;
            self.go("dec_attn_out", (n, NH, 1), HD, &[A::P(part), A::P(sink), A::P(g), A::P(att), A::I(sp)])?;
        } else {
            // flash attention over the cache, the keys split FA_SPLITS ways (fixed for the step's graph: the split's
            // key range comes from the positions), the splits merged with the sink and the output gate
            // (the relative biases from dec_qkv_h)
            let relb = self.p(&b.relb);
            let z = if l.full { FA_SPLITS } else { FA_SPLITS_RING };
            let args = [
                A::P(q),
                A::P(ck),
                A::P(cv),
                A::I(len),
                A::I(!l.full as i32),
                A::P(relb),
                A::P(sink),
                A::P(att),
                A::P(part),
                A::P(ts),
                A::P(tp),
                A::I(n as i32),
            ];
            self.go(if l.full || self.ring8 { "fa8" } else { "fa16" }, (n.div_ceil(16), NKV, z), 32 * GROUP, &args)?;
            self.go("fa_combine", (n, NH, 1), HD, &[A::P(part), A::I(z as i32), A::P(sink), A::P(g), A::P(att)])?;
        }
        self.mm(att, &l.wo, o, n, H, QW, false)?;
        let boundary = v.layer.is_multiple_of(BLOCK);
        ensure!(!boundary || nb < 4, "{nb} blocks before layer {}", v.layer);
        let (cw, st2, res, min, xn) =
            (self.p(&l.attn_conv), self.p(&v.conv[2]), self.p(&b.res), self.p(&b.min), self.p(&b.xn));
        let (mq, pn) = (self.p(&l.mlp_q), self.p(&l.post_norm));
        // with messages the MLP input stays unnormed for its gate
        let (norm, m_out) = if msgs { (P(0), min) } else { (pn, xn) };
        // the router's logits in the kernel that makes the MLP input (f32 products: kernels/inkling.cu router_w)
        let (rl, rpart, router) = (self.p(&b.rl), self.p(&b.rpart), self.p(&l.router_rm));
        self.split(
            "sp_post_attn",
            1,
            n,
            128,
            &[
                A::P(o),
                A::P(cw),
                A::P(st2),
                A::P(h),
                A::P(blocks),
                A::I(nb as i32),
                A::U(stride),
                A::I(boundary as i32),
                A::P(res),
                A::P(mq),
                A::P(norm),
                A::P(m_out),
                A::P(ts),
                A::P(tp),
                A::I(n as i32),
                A::P(if msgs { P(0) } else { router }),
                A::P(rpart),
                A::P(rl),
                A::E(self.edits[vi][0]),
                A::E(self.edits[vi][3]),
            ],
        )?;
        if boundary {
            nb += 1;
        }
        if msgs {
            let m3 = msg.f(3 * nh);
            let ga = self.gate_arg(&l.gates.as_ref().context("messages without gates")?[3..]);
            // with the router: 4 warps a block
            self.split(
                "sp_gates",
                1,
                n,
                128,
                &[
                    A::P(min),
                    A::U(0),
                    A::P(m3),
                    A::U(0),
                    A::G(ga),
                    A::P(pn),
                    A::P(P(0)),
                    A::P(P(0)),
                    A::P(xn),
                    A::I(n as i32),
                    A::P(router),
                    A::P(rpart),
                    A::P(rl),
                    A::P(self.p(&b.gpart)),
                ],
            )?;
        }
        // the MoE: router logits, the experts with the routing inside, their sum, the post-MLP convolution
        let (idx, wt, act, y, mo) = (self.p(&b.idx), self.p(&b.wt), self.p(&b.act), self.p(&b.y), self.p(&b.mo));
        let bias = self.p(&l.bias);
        let e = &l.ex;
        let (w13, s13, f13) = (self.p(&e.w13.w), self.p(&e.w13.s), self.p(&e.w13.f));
        let (w2, s2, f2) = (self.p(&e.w2.w), self.p(&e.w2.s), self.p(&e.w2.f));
        let fmt = e.fmt;
        // the step's distinct experts, each read once for all of its tokens (lane-major: kernels/inkling.cu exp_rows)
        let (ue, us, up, nu) = (self.p(&b.uexp), self.p(&b.ustart), self.p(&b.upair), self.p(&b.nu));
        self.go(
            "dec_route",
            (1, 1, 1),
            512,
            &[
                A::P(rl),
                A::P(bias),
                A::P(idx),
                A::P(wt),
                A::P(ue),
                A::P(us),
                A::P(up),
                A::P(nu),
                A::I(n as i32),
                A::P(self.p(&b.iexp)),
                A::P(self.p(&b.ip0)),
                A::P(self.p(&b.ic)),
                A::P(self.p(&b.ni)),
            ],
        )?;
        if n == 1 {
            // one token: its 8 experts, 16 rows a warp (EXP_R)
            self.go(
                &format!("exp_up_{fmt}_t1"),
                (2 * FF / (8 * EXP_R1), TOPK, 1),
                256,
                &[A::P(xn), A::P(ue), A::P(us), A::P(up), A::P(nu), A::P(w13), A::P(s13), A::P(f13), A::P(act)],
            )?;
            self.go(
                &format!("exp_down_{fmt}_t1"),
                (H / (8 * EXP_R1), TOPK, 1),
                256,
                &[A::P(act), A::P(wt), A::P(ue), A::P(us), A::P(up), A::P(nu), A::P(w2), A::P(s2), A::P(f2), A::P(y)],
            )?;
        } else {
            // work items of at most 2 tokens of an expert (ITEM_T; ITEM_R = 8 rows a warp)
            let (ie, i0, ic, ni) = (self.p(&b.iexp), self.p(&b.ip0), self.p(&b.ic), self.p(&b.ni));
            let run_up = |name: &str, items: usize| {
                self.go(
                    name,
                    (2 * FF / 64, items, 1),
                    256,
                    &[
                        A::P(xn),
                        A::P(ie),
                        A::P(i0),
                        A::P(ic),
                        A::P(ni),
                        A::P(up),
                        A::P(w13),
                        A::P(s13),
                        A::P(f13),
                        A::P(act),
                    ],
                )
            };
            run_up(&format!("item_up_{fmt}"), n * TOPK)?;
            let run_down = |name: &str, items: usize| {
                self.go(
                    name,
                    (H / 64, items, 1),
                    256,
                    &[
                        A::P(act),
                        A::P(wt),
                        A::P(ie),
                        A::P(i0),
                        A::P(ic),
                        A::P(ni),
                        A::P(up),
                        A::P(w2),
                        A::P(s2),
                        A::P(f2),
                        A::P(y),
                    ],
                )
            };
            run_down(&format!("item_down_{fmt}"), n * TOPK)?;
        }
        // the experts' sums, the post-MLP convolution, the residual in one
        let (mw, st3) = (self.p(&l.mlp_conv), self.p(&v.conv[3]));
        let args = [
            A::P(y),
            A::P(idx),
            A::P(mw),
            A::P(st3),
            A::P(mo),
            A::P(res),
            A::P(h),
            A::P(ts),
            A::P(tp),
            A::E(self.edits[vi][1]),
        ];
        self.split("sp_mlp_out", 1, n, 32, &args)?;
        Ok(nb)
    }

    /// sp_pre's arguments for visit vi after nb blocks (without the split kernels' scratch)
    fn pre_args(&self, vi: usize, nb: usize, msgs: bool, n: usize) -> Vec<A> {
        let (b, v) = (&self.b, &self.visits[vi]);
        let l = &self.layers[v.layer];
        let norms: Vec<P> = l.in_norm.iter().map(|x| self.p(x)).collect();
        let qp = l.attn_q.as_ref().map_or(P(0), |q| self.p(q));
        let nq = if l.full { 3 } else { 1 };
        let (n0, n1, n2, xo) = if msgs {
            (P(0), P(0), P(0), self.p(&b.dain))
        } else if l.full {
            (norms[0], norms[1], norms[2], self.p(&b.dx))
        } else {
            (norms[0], P(0), P(0), self.p(&b.dx))
        };
        vec![
            A::P(self.p(&b.blocks)),
            A::I(nb as i32),
            A::U((MAX_TOK * H) as u64),
            A::P(self.p(&b.h)),
            A::P(qp),
            A::I(nq),
            A::P(n0),
            A::P(n1),
            A::P(n2),
            A::P(xo),
            A::I(n as i32),
        ]
    }

    /// A split per-token kernel (kernels/inkling.cu: NSB warps a token) over g row groups of n tokens, grid
    /// (NSB, n, g), with its row partials' scratch
    fn split(&self, name: &str, g: usize, n: usize, threads: usize, args: &[A]) -> Result<()> {
        let mut a = args.to_vec();
        a.push(A::P(self.p(&self.b.sp_part)));
        a.push(A::P(self.p(&self.b.sp_bar)));
        self.go(name, (NSB, n, g), threads, &a)
    }

    /// sp_gates' matrices of `gates` (1 to 3)
    fn gate_arg(&self, gates: &[Gate]) -> GateArg {
        let mut a = GateArg { down: [0; 3], forget: [0; 3], gain: [0; 3] };
        for (i, g) in gates.iter().enumerate() {
            a.down[i] = self.p(&g.rm[0]).0;
            a.forget[i] = self.p(&g.rm[1]).0;
            a.gain[i] = self.p(&g.rm[2]).0;
        }
        a
    }

    /// Bytes of a position in a sliding ring
    fn ring_row(&self) -> usize {
        if self.ring8 { KROW } else { KROW16 }
    }

    /// The embedding table's device address (on the device or host memory mapped)
    fn embed_p(&self) -> P {
        match &self.embed_host {
            Some(h) => P(h.ptr()),
            None => self.p(&self.embed),
        }
    }

    fn p<T>(&self, b: &CudaSlice<T>) -> P {
        P::of(&self.s, b)
    }

    fn go(&self, name: &str, grid: (usize, usize, usize), block: usize, args: &[A]) -> Result<()> {
        let timed = match &self.prof {
            Some(_) => Some(self.s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?),
            None => None,
        };
        let r = self.launch(name, grid, block, args);
        if let (Some(p), Some(a)) = (&self.prof, timed) {
            let b = self.s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            p.pending.borrow_mut().push((name.to_string(), a, b));
        }
        r
    }

    fn launch(&self, name: &str, grid: (usize, usize, usize), block: usize, args: &[A]) -> Result<()> {
        let f = &self.k[name];
        let mut l = self.s.launch_builder(f);
        for a in args {
            match a {
                A::P(p) => l.arg(&p.0),
                A::I(v) => l.arg(v),
                A::F(v) => l.arg(v),
                A::U(v) => l.arg(v),
                A::E(v) => l.arg(v),
                A::G(v) => l.arg(v),
            };
        }
        unsafe { l.launch(cfg(grid, block)) }?;
        Ok(())
    }

    /// y[n][rows] (+)= x[n][cols] . w^T
    #[allow(clippy::too_many_arguments)] // a product: input, weight, output, shape, accumulate
    fn mm(&self, x: P, w: &Tc, y: P, n: usize, rows: usize, cols: usize, add: bool) -> Result<()> {
        ensure!(w.rows == rows && w.cols == cols, "a product of {rows} x {cols} with a {} x {} matrix", w.rows, w.cols);
        let pw = self.p(&w.p);
        // a prompt step: x as f16 fragments in tiles of 8 tokens, the matrix read once for TCG_T8 = 8 of them
        // (not the router's: its ties decide the experts, it keeps the three-part inputs)
        if n >= 64 && rows != NE && std::env::var_os("QWENNY_MM_SLICES").is_none() {
            let xp = self.p(&self.b.gxp);
            ensure!(n.div_ceil(8) * (cols / 16) <= grp_tiles(MAX_TOK) * (H / 16), "a product of {n} x {cols} inputs");
            self.go(
                "tcg_pack",
                (n.div_ceil(8), 1, 1),
                256,
                &[A::P(x), A::I(cols as i32), A::I(n as i32), A::I(cols as i32), A::P(xp)],
            )?;
            let args =
                [A::P(xp), A::P(pw), A::P(y), A::I(n as i32), A::I(rows as i32), A::I(cols as i32), A::I(add as i32)];
            if w.q8 && std::env::var_os("QWENNY_TCG1").is_none() {
                return self.go("tcg2_q8", (rows.div_ceil(128), n.div_ceil(64), 1), 256, &args);
            }
            let k = if w.q8 { "tcg_mm_q8" } else { "tcg_mm" };
            return self.go(k, (rows.div_ceil(16), n.div_ceil(64), 1), 256, &args);
        }
        // add: bit 0 accumulate, bit 1 a Q8_0 matrix
        let flags = add as i32 | if w.q8 { 2 } else { 0 };
        let args = [A::P(x), A::P(pw), A::P(y), A::I(n as i32), A::I(rows as i32), A::I(cols as i32), A::I(flags)];
        // tensor cores, 8 tokens a slice (grid y); K split over 4 to 32 warps: enough warps for small matrices (a few
        // hundred at least), 8 for the long rows, never more than the 16-column tiles
        let tiles = rows.div_ceil(16);
        let ks = k_split(tiles, cols);
        let (sfx, per) = if n > 8 && ks < 32 { ("_t2", 16) } else { ("", 8) };
        self.go(&format!("tc_r1_k{ks}{sfx}"), (tiles, n.div_ceil(per), 1), 32 * ks, &args)
    }

    /// The f32 products for row-major bf16 matrices (the drafter's context projections and head)
    #[allow(clippy::too_many_arguments)] // a product: input, weight, output, shape, accumulate
    fn mm_rm(&self, x: P, w: &CudaSlice<u16>, y: P, n: usize, rows: usize, cols: usize, add: bool) -> Result<()> {
        let w = self.p(w);
        let args = [A::P(x), A::P(w), A::P(y), A::I(n as i32), A::I(rows as i32), A::I(cols as i32), A::I(add as i32)];
        if let Some(nt) = [1, 2, 4, 8, 16].into_iter().find(|&t| n <= t) {
            return self.go(&format!("gemv_t{nt}"), (rows.div_ceil(8), 1, 1), 256, &args);
        }
        self.go("mm_bf16", (rows.div_ceil(64), n.div_ceil(64), 1), 256, &args)
    }

    /// `n` floats from src to dst
    fn copy(&self, src: P, dst: P, n: usize) -> Result<()> {
        unsafe { cudarc::driver::result::memcpy_dtod_async(dst.0, src.0, n * 4, self.s.cu_stream()) }?;
        Ok(())
    }

    fn rmsnorm(&self, x: P, w: Option<&CudaSlice<u16>>, y: P, n: usize) -> Result<()> {
        let w = w.map_or(P(0), |w| self.p(w));
        self.go("rmsnorm", (n, 1, 1), 256, &[A::P(x), A::P(w), A::P(y)])
    }

    fn tok(&self) -> (P, P) {
        (self.p(&self.st.tok_slot), self.p(&self.st.tok_pos))
    }

    /// The message gate `g`: (1 - tanh(F d)) h + tanh(G d) m, d = D [h / rms(h); m / rms(m)]
    fn gate(&self, g: &Gate, h: P, m: P, out: P, n: usize) -> Result<()> {
        let b = &self.b;
        let (gin, gd, gf, gg) = (self.p(&b.gin), self.p(&b.gd), self.p(&b.gf), self.p(&b.gg));
        self.go("gate_in", (n, 1, 1), 256, &[A::P(h), A::P(m), A::P(gin)])?;
        self.mm(gin, &g.down, gd, n, GATE_RANK, 2 * H, false)?;
        self.mm(gd, &g.forget, gf, n, H, GATE_RANK, false)?;
        self.mm(gd, &g.gain, gg, n, H, GATE_RANK, false)?;
        self.go(
            "gate_mix",
            ((n * H).div_ceil(256), 1, 1),
            256,
            &[A::P(h), A::P(m), A::P(gf), A::P(gg), A::P(out), A::I(n as i32)],
        )
    }

    /// A static short convolution over `c` channels (taps `w` [C][1][4]) with the slot states `state`, then the states
    /// keep the step's inputs
    fn conv(&self, x: P, w: &CudaSlice<u16>, state: &CudaSlice<f32>, y: P, c: usize, n: usize) -> Result<()> {
        let (ts, tp) = self.tok();
        let (w, stp) = (self.p(w), self.p(state));
        self.go(
            "conv_static",
            (n, 1, 1),
            256,
            &[A::P(x), A::P(stp), A::P(w), A::P(y), A::I(c as i32), A::P(ts), A::P(tp)],
        )?;
        self.keep(x, state, c, n)
    }

    fn keep(&self, x: P, state: &CudaSlice<f32>, c: usize, n: usize) -> Result<()> {
        let (ts, tp) = self.tok();
        let stp = self.p(state);
        self.go("conv_keep", (n, 1, 1), 256, &[A::P(x), A::P(stp), A::I(c as i32), A::P(ts), A::P(tp), A::I(n as i32)])
    }

    /// The attention of visit `vi` of layer `l`: queries from xq, keys from xk, values from xv ([N][H] each, normed);
    /// the output projection's result in b.o
    fn attention(&self, vi: usize, l: &Layer, xq: P, xk: P, xv: P, n: usize) -> Result<()> {
        let (b, v) = (&self.b, &self.visits[vi]);
        let (ts, tp) = self.tok();
        let (q, kraw, vraw, kc, vc) = (self.p(&b.q), self.p(&b.kraw), self.p(&b.vraw), self.p(&b.kc), self.p(&b.vc));
        let full = l.full as i32;
        self.mm(xq, &l.wq, q, n, QW, H, false)?;
        let qs = self.p(&l.qscale);
        self.go(
            "head_norm",
            (n, NH, 1),
            32,
            &[A::P(q), A::I(NH as i32), A::I(HD as i32), A::P(qs), A::I(0), A::F(QK_CLIP), A::I(full), A::P(tp)],
        )?;
        for (x, w, raw, out, conv, state) in
            [(xk, &l.wk, kraw, kc, &l.kconv, &v.conv[0]), (xv, &l.wv, vraw, vc, &l.vconv, &v.conv[1])]
        {
            self.mm(x, w, raw, n, KVD, H, false)?;
            let stp = self.p(state);
            match conv {
                Conv::Static(cw) => {
                    let cw = self.p(cw);
                    self.go(
                        "conv_static",
                        (n, 1, 1),
                        256,
                        &[A::P(raw), A::P(stp), A::P(cw), A::P(out), A::I(KVD as i32), A::P(ts), A::P(tp)],
                    )?;
                }
                Conv::Dynamic(sw, proj) => {
                    let dynk = self.p(&b.dynk);
                    self.mm(x, proj, dynk, n, NKV * CONVK, H, false)?;
                    let sw = self.p(sw);
                    self.go(
                        "conv_dynamic",
                        (n, 1, 1),
                        256,
                        &[A::P(raw), A::P(stp), A::P(sw), A::P(dynk), A::P(out), A::P(ts), A::P(tp)],
                    )?;
                }
            }
            self.keep(raw, state, KVD, n)?;
        }
        self.go(
            "head_norm",
            (n, NKV, 1),
            32,
            &[A::P(kc), A::I(NKV as i32), A::I(HD as i32), A::P(P(0)), A::I(0), A::F(QK_CLIP), A::I(0), A::P(tp)],
        )?;
        self.go(
            "head_norm",
            (n, NKV, 1),
            32,
            &[A::P(vc), A::I(NKV as i32), A::I(HD as i32), A::P(P(0)), A::I(1), A::F(0.0), A::I(0), A::P(tp)],
        )?;
        let (ck, cv) = (self.p(&v.k), self.p(&v.v));
        let len = v.len as i32;
        self.go(
            "kv_put",
            (n, 1, 1),
            256,
            &[
                A::P(kc),
                A::P(vc),
                A::P(ck),
                A::P(cv),
                A::I(len),
                A::I(i32::from(!l.full && !self.ring8)),
                A::P(ts),
                A::P(tp),
            ],
        )?;
        let (rel, sink, g, att, o) = (self.p(&b.rel), self.p(&b.sink), self.p(&b.g), self.p(&b.att), self.p(&b.o));
        self.mm(xq, &l.wr, rel, n, NH * DREL, H, false)?;
        let rs = self.p(&l.relscale);
        self.go(
            "head_norm",
            (n, NH, 1),
            32,
            &[A::P(rel), A::I(NH as i32), A::I(DREL as i32), A::P(rs), A::I(0), A::F(8.0), A::I(full), A::P(tp)],
        )?;
        self.mm(xq, &l.wsink, sink, n, NH, H, false)?;
        let rp = self.p(&l.relproj);
        if std::env::var_os("QWENNY_ATTN_KEYS").is_some() {
            let args = [
                A::P(q),
                A::P(ck),
                A::P(cv),
                A::I(len),
                A::I(1 - full),
                A::P(rel),
                A::P(rp),
                A::P(sink),
                A::P(att),
                A::P(ts),
                A::P(tp),
            ];
            self.go("attention", (n, NH, 1), 128, &args)?;
        } else {
            let relb = self.p(&b.relb);
            self.go("attn_relb", (n, NH, 1), 256, &[A::P(rel), A::P(rp), A::P(relb)])?;
            let args = [
                A::P(q),
                A::P(ck),
                A::P(cv),
                A::I(len),
                A::I(1 - full),
                A::P(relb),
                A::P(sink),
                A::P(att),
                A::P(P(0)),
                A::P(ts),
                A::P(tp),
                A::I(n as i32),
            ];
            self.go(if l.full || self.ring8 { "fa8" } else { "fa16" }, (n.div_ceil(16), NKV, 1), 32 * GROUP, &args)?;
        }
        self.mm(xq, &l.wg, g, n, QW, H, false)?;
        self.go("gate_sigmoid", (n, 1, 1), 256, &[A::P(att), A::P(g)])?;
        self.mm(att, &l.wo, o, n, H, QW, false)
    }

    /// The MoE of layer `l` on x [N][H] into out
    fn moe(&self, l: &Layer, x: P, out: P, n: usize) -> Result<()> {
        let b = &self.b;
        let (rl, idx, wt, act, y) = (self.p(&b.rl), self.p(&b.idx), self.p(&b.wt), self.p(&b.act), self.p(&b.y));
        self.mm(x, &l.router, rl, n, NE, H, false)?;
        let bias = self.p(&l.bias);
        self.go("route", (n, 1, 1), NE, &[A::P(rl), A::P(bias), A::P(idx), A::P(wt)])?;
        let e = &l.ex;
        let (w13, s13, f13) = (self.p(&e.w13.w), self.p(&e.w13.s), self.p(&e.w13.f));
        let (w2, s2, f2) = (self.p(&e.w2.w), self.p(&e.w2.s), self.p(&e.w2.f));
        if std::env::var_os("QWENNY_MOE_PAIRS").is_some() && n <= DEC_TOK {
            // (the products once per pair: the reference of the grouped ones)
            let (up, down) = (format!("moe_up_{}", e.fmt), format!("moe_down_{}", e.fmt));
            self.go(
                &up,
                (FF / 8, n * TOPK, 1),
                256,
                &[A::P(x), A::P(idx), A::P(w13), A::P(s13), A::P(f13), A::P(act)],
            )?;
            self.go(
                &down,
                (H / 8, n * TOPK, 1),
                256,
                &[A::P(act), A::P(idx), A::P(wt), A::P(w2), A::P(s2), A::P(f2), A::P(y)],
            )?;
            return self.go("moe_sum", (n, 1, 1), 256, &[A::P(y), A::P(idx), A::P(out)]);
        }
        // grouped by expert: the plan, the inputs' fragments, gate and up, the activations' fragments, down, the sum
        let (slot, pair) = (self.p(&b.gslot), self.p(&b.gpair));
        let (iexp, it0, itn, ni, ntt) =
            (self.p(&b.giexp), self.p(&b.git0), self.p(&b.gitn), self.p(&b.gni), self.p(&b.gntt));
        let (xp, gy) = (self.p(&b.gxp), self.p(&b.gy));
        let (tiles, items) = (grp_tiles(n), grp_items(n));
        let fmt = e.fmt;
        let plan =
            [A::P(idx), A::I(n as i32), A::P(slot), A::P(pair), A::P(iexp), A::P(it0), A::P(itn), A::P(ni), A::P(ntt)];
        self.go("grp_plan", (1, 1, 1), 1024, &plan)?;
        self.go("grp_pack_x", (tiles, 1, 1), 256, &[A::P(x), A::P(pair), A::P(ntt), A::P(xp)])?;
        let item = [A::P(xp), A::P(iexp), A::P(it0), A::P(itn), A::P(ni)];
        let up = [&item[..], &[A::P(w13), A::P(s13), A::P(f13), A::P(gy)]].concat();
        let g2 = if std::env::var_os("QWENNY_GRP1").is_some() { "grp" } else { "grp2" };
        self.go(&format!("{g2}_up_{fmt}"), (2 * FF / (128 * GRP_R), items, 1), 256, &up)?;
        self.go("grp_pack_act", (tiles, 1, 1), 256, &[A::P(gy), A::P(pair), A::P(ntt), A::P(xp)])?;
        let down = [&item[..], &[A::P(w2), A::P(s2), A::P(f2), A::P(gy)]].concat();
        self.go(&format!("{g2}_down_{fmt}"), (H / (128 * GRP_R), items, 1), 256, &down)?;
        self.go("grp_sum", (n, 1, 1), 256, &[A::P(gy), A::P(idx), A::P(wt), A::P(slot), A::P(out)])
    }

    /// One visit: b.h is the partial block, blocks[0..nb] the finished ones; `msgs`: the four messages [4][N][H] in
    /// b.msg (passes after the first). Leaves the layer's output in b.h; returns the new nb.
    fn visit(&self, vi: usize, nb: usize, msgs: bool, n: usize) -> Result<usize> {
        // the drafter's features: the partial block entering visits 5, 23 and 41
        if let Some(ds) = &self.ds
            && let Some(f) = [5, 23, 41].iter().position(|&v| v == vi)
        {
            self.copy(self.p(&self.b.h), self.p(&ds.feat).f(f * MAX_TOK * H), n * H)?;
        }
        let nb = if n <= DEC_TOK { self.visit_dec(vi, nb, msgs, n) } else { self.visit_prompt(vi, nb, msgs, n) }?;
        self.capture_after()?;
        Ok(nb)
    }

    /// One visit of a prompt-sized step
    fn visit_prompt(&self, vi: usize, mut nb: usize, msgs: bool, n: usize) -> Result<usize> {
        let (b, v) = (&self.b, &self.visits[vi]);
        let l = &self.layers[v.layer];
        let nh = n * H;
        let (h, blocks, ain, msg, gated, xn) =
            (self.p(&b.h), self.p(&b.blocks), self.p(&b.ain), self.p(&b.msg), self.p(&b.gated), self.p(&b.xn));
        let stride = (MAX_TOK * H) as u64;
        // attention inputs
        let nq = if l.full { 3 } else { 1 };
        let bases: [P; 3] = match &l.attn_q {
            None => [h; 3],
            Some(q) => {
                let qp = self.p(q);
                self.go(
                    "attn_res",
                    (n, 1, 1),
                    256,
                    &[
                        A::P(blocks),
                        A::I(nb as i32),
                        A::U(stride),
                        A::P(h),
                        A::P(qp),
                        A::I(nq),
                        A::P(ain),
                        A::I(n as i32),
                    ],
                )?;
                for i in 0..nq as usize {
                    self.edit_rows(vi, 2, ain.f(i * nh), n)?;
                }
                if l.full { [ain, ain.f(nh), ain.f(2 * nh)] } else { [ain; 3] }
            }
        };
        let mut x = [xn, xn.f(nh), xn.f(2 * nh)];
        if msgs {
            let gates = l.gates.as_ref().context("messages for a layer outside the loop")?;
            for i in 0..3 {
                self.gate(&gates[i], bases[i], msg.f(i * nh), gated.f(i * nh), n)?;
                self.rmsnorm(gated.f(i * nh), Some(&l.in_norm[i]), x[i], n)?;
            }
        } else if l.full {
            for i in 0..3 {
                self.rmsnorm(bases[i], Some(&l.in_norm[i]), x[i], n)?;
            }
        } else {
            self.rmsnorm(bases[0], Some(&l.in_norm[0]), x[0], n)?;
            x = [x[0]; 3];
        }
        self.attention(vi, l, x[0], x[1], x[2], n)?;
        let (o, a, res, min, mo, mc) =
            (self.p(&b.o), self.p(&b.a), self.p(&b.res), self.p(&b.min), self.p(&b.mo), self.p(&b.mc));
        self.conv(o, &l.attn_conv, &v.conv[2], a, H, n)?;
        self.edit_rows(vi, 0, a, n)?;
        let res = if v.layer.is_multiple_of(BLOCK) {
            // the partial block becomes a finished one; the new partial block is the attention's output
            ensure!(nb < 4, "{nb} blocks before layer {}", v.layer);
            self.copy(h, blocks.f(nb * MAX_TOK * H), nh)?;
            nb += 1;
            a
        } else {
            self.go("add", (nh.div_ceil(256), 1, 1), 256, &[A::P(h), A::P(a), A::P(res), A::I(n as i32)])?;
            res
        };
        let mq = self.p(&l.mlp_q);
        self.go(
            "attn_res",
            (n, 1, 1),
            256,
            &[A::P(blocks), A::I(nb as i32), A::U(stride), A::P(res), A::P(mq), A::I(1), A::P(min), A::I(n as i32)],
        )?;
        self.edit_rows(vi, 3, min, n)?;
        let mut m_in = min;
        if msgs {
            let g = &l.gates.as_ref().unwrap()[3];
            self.gate(g, min, msg.f(3 * nh), gated, n)?;
            m_in = gated;
        }
        self.rmsnorm(m_in, Some(&l.post_norm), xn, n)?;
        self.moe(l, xn, mo, n)?;
        self.conv(mo, &l.mlp_conv, &v.conv[3], mc, H, n)?;
        self.edit_rows(vi, 1, mc, n)?;
        self.go("add", (nh.div_ceil(256), 1, 1), 256, &[A::P(res), A::P(mc), A::P(h), A::I(n as i32)])?;
        Ok(nb)
    }

    fn launch_step(&self) -> Result<()> {
        let n = self.st.n;
        ensure!(n <= MAX_TOK, "a step of {n} tokens: at most {MAX_TOK}");
        self.st.mark_seen(&self.s)?;
        let nh = n * H;
        let b = &self.b;
        let (h, blocks) = (self.p(&b.h), self.p(&b.blocks));
        let (ids, emb, en) = (self.p(&self.st.ids), self.embed_p(), self.p(&self.embed_norm));
        self.go("embed", (n, 1, 1), 256, &[A::P(ids), A::P(emb), A::I(self.embed_q8 as i32), A::P(en), A::P(h)])?;
        let blk = |i: usize| blocks.f(i * MAX_TOK * H);
        let copy = |src: P, dst: P| self.copy(src, dst, nh);
        let mut vi = 0;
        let mut nb = 0;
        for _ in 0..LOOP.0 {
            nb = self.visit(vi, nb, false, n)?;
            vi += 1;
        }
        let pre_h = self.p(&b.pre_h);
        copy(h, pre_h)?;
        let pre_nb = nb;
        for _ in LOOP.0..LOOP.1 {
            nb = self.visit(vi, nb, false, n)?;
            vi += 1;
        }
        for _ in 1..PASSES {
            // the messages' sources: the previous pass's last block (after the pre-loop ones and the pass's first,
            // which is the pre-loop output again) and its output
            ensure!(nb == pre_nb + 2, "{nb} blocks after a pass");
            copy(blk(pre_nb + 1), blk(4))?;
            copy(h, blk(5))?;
            copy(pre_h, h)?;
            nb = pre_nb;
            for j in 0..LOOP.1 - LOOP.0 {
                let (mq, msg) = (self.p(&self.msg_q).f(j * 4 * H), self.p(&b.msg));
                if n <= DEC_TOK {
                    self.split(
                        "sp_msgs",
                        1,
                        n,
                        32,
                        &[A::P(blk(4)), A::P(blk(5)), A::P(mq), A::P(msg), A::I(n as i32)],
                    )?;
                } else {
                    self.go(
                        "attn_res",
                        (n, 1, 1),
                        256,
                        &[A::P(blk(4)), A::I(1), A::U(0), A::P(blk(5)), A::P(mq), A::I(4), A::P(msg), A::I(n as i32)],
                    )?;
                }
                nb = self.visit(vi, nb, true, n)?;
                vi += 1;
            }
        }
        for _ in LOOP.1..LAYERS {
            nb = self.visit(vi, nb, false, n)?;
            vi += 1;
        }
        ensure!(vi == self.visits.len());
        // the output rows: the final attention residual, the final norm, the unembedding, the softcap
        let no = self.st.n_out;
        if no == 0 && self.ds.is_none() {
            return Ok(());
        }
        let (fq, min, out, outn) = (self.p(&self.final_q), self.p(&b.min), self.p(&b.out), self.p(&b.outn));
        self.go(
            "attn_res",
            (n, 1, 1),
            256,
            &[
                A::P(blocks),
                A::I(nb as i32),
                A::U((MAX_TOK * H) as u64),
                A::P(h),
                A::P(fq),
                A::I(1),
                A::P(min),
                A::I(n as i32),
            ],
        )?;
        if let Some(ds) = &self.ds {
            // the drafter's last feature: every token's final norm
            self.rmsnorm(min, Some(&self.final_norm), self.p(&ds.feat).f(3 * MAX_TOK * H), n)?;
        }
        if no == 0 {
            return Ok(());
        }
        let (rows, keys) = (self.p(&self.st.out_rows), self.p(&self.st.keys));
        self.go("gather_rows", (no, 1, 1), 256, &[A::P(min), A::P(rows), A::P(out), A::P(keys)])?;
        self.rmsnorm(out, Some(&self.final_norm), outn, no)?;
        let logits = self.p(&self.st.logits);
        self.mm(outn, &self.unembed, logits, no, VOCAB, H, false)?;
        // (98 blocks of 256 a row: kernels/inkling.cu LF_BLOCKS)
        self.go("logits_final", (no, 98, 1), 256, &[A::P(logits), A::P(keys)])
    }
}

/// One part of a slot's saved state: device address, bytes, offset in the state
type Part = (u64, usize, usize);

impl Model {
    /// Bytes a position of a slot holds in the full layers' caches (keys and values of the 8 full visits and of the
    /// drafter's full layer)
    fn pos_bytes(&self) -> usize {
        (self.visits.iter().filter(|v| v.full()).count() + usize::from(self.ds.is_some())) * 2 * KROW
    }

    /// Bytes of a slot's recurrent state (state_parts), its seen set and its position
    fn state_bytes(&self) -> usize {
        let rings = self.visits.iter().filter(|v| !v.full()).count() * 2 * WIN * self.ring_row();
        let conv = self.visits.len() * CONV_RING * (2 * KVD + 2 * H) * 4;
        let ds = self.ds.as_ref().map_or(0, |d| d.caches().iter().skip(1).map(|c| 2 * c.2 * KVD * 4).sum());
        rings + conv + ds + VOCAB / 8 + 8
    }

    /// Slot `slot`'s recurrent state at position `end` as parts of device memory in the order saved, the bytes of
    /// the state no part covers (a sequence shorter than the window), and the bytes of it all: per sliding visit the
    /// keys and values of positions [end - WIN, end) in that order (what its attention sees from `end` on; the ring
    /// holds them at pos % RING), per visit its four convolution states as they are (pos % CONV_RING), the drafter's
    /// rings as they are (pos % WIN)
    fn state_parts(&self, slot: usize, end: usize) -> (Vec<Part>, Vec<(usize, usize)>, usize) {
        let (mut parts, mut gaps, mut off) = (Vec::new(), Vec::new(), 0);
        let row = self.ring_row();
        let (a, n) = (end.saturating_sub(WIN), end.min(WIN));
        for v in self.visits.iter().filter(|v| !v.full()) {
            for c in [&v.k, &v.v] {
                let base = self.p(c).0 + (slot * RING * row) as u64;
                let (r, j0) = (a % RING, WIN - n);
                let n1 = n.min(RING - r);
                if j0 > 0 {
                    gaps.push((off, j0 * row));
                }
                parts.push((base + (r * row) as u64, n1 * row, off + j0 * row));
                if n > n1 {
                    parts.push((base, (n - n1) * row, off + (j0 + n1) * row));
                }
                off += WIN * row;
            }
        }
        for v in &self.visits {
            for (c, w) in v.conv.iter().zip([KVD, KVD, H, H]) {
                let n = CONV_RING * w * 4;
                parts.push((self.p(c).0 + (slot * n) as u64, n, off));
                off += n;
            }
        }
        if let Some(ds) = &self.ds {
            for (k, v, len) in ds.caches().into_iter().skip(1) {
                for c in [k, v] {
                    let n = len * KVD * 4;
                    parts.push((self.p(c).0 + (slot * n) as u64, n, off));
                    off += n;
                }
            }
        }
        parts.retain(|p| p.1 > 0);
        (parts, gaps, off)
    }

    /// Slot `slot`'s positions [from, to) in the full layers' caches as parts of device memory in the order saved
    /// (offsets from 0)
    fn kv_parts(&self, slot: usize, from: usize, to: usize) -> Result<Vec<Part>> {
        ensure!(slot < self.end.len(), "slot {slot}");
        let (mut parts, mut off) = (Vec::new(), 0);
        // (keys, values, positions a slot, bytes a position): the full visits', then the drafter's full layer's
        let mut caches: Vec<(u64, u64, usize, usize)> =
            self.visits.iter().filter(|v| v.full()).map(|v| (self.p(&v.k).0, self.p(&v.v).0, v.len, KROW)).collect();
        if let Some((k, v, len)) = self.ds.as_ref().and_then(|d| d.caches().first().copied()) {
            caches.push((self.p(k).0, self.p(v).0, len, KROW));
        }
        for (k, v, len, row) in caches {
            ensure!(from <= to && to <= len, "slot {slot}: positions {from}..{to} of {len}");
            for c in [k, v] {
                parts.push((c + ((slot * len + from) * row) as u64, (to - from) * row, off));
                off += (to - from) * row;
            }
        }
        Ok(parts)
    }

    /// Queue copies of `parts` into `out` on the stream; the caller synchronizes before `out` is read or dropped
    fn to_host(&self, parts: &[Part], out: &mut HostBuf) -> Result<()> {
        for &(src, n, at) in parts {
            let mut a = src;
            for (dst, k) in out.parts_mut(at, n) {
                // SAFETY: the part lies in `out`, kept until the stream is synchronized
                let r = unsafe { sys::cuMemcpyDtoHAsync_v2(dst.cast(), a, k, self.s.cu_stream()) };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyDtoHAsync: {r:?}");
                a += k as u64;
            }
        }
        Ok(())
    }

    /// Queue copies of `data` into `parts` on the stream; the caller synchronizes before `data` changes or is dropped
    fn to_device(&self, parts: &[Part], data: &HostBuf) -> Result<()> {
        for &(dst, n, at) in parts {
            let mut a = dst;
            for (src, k) in data.parts(at, n) {
                // SAFETY: the part lies in `data`, kept unchanged until the stream is synchronized
                let r = unsafe { sys::cuMemcpyHtoDAsync_v2(a, src.cast(), k, self.s.cu_stream()) };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemcpyHtoDAsync: {r:?}");
                a += k as u64;
            }
        }
        Ok(())
    }
}

impl Engine for Model {
    fn slots(&self) -> usize {
        self.st.slots
    }

    fn can_save(&self) -> bool {
        true
    }

    fn fixed_slots(&self) -> bool {
        true
    }

    /// The slots' caches are fixed arrays of the context each: what they do not hold yet, so that the session cache
    /// counts as on the engines that map their caches (a session always fits its own slot)
    fn cache_room(&self) -> Option<usize> {
        Some(self.end.iter().map(|&e| self.slot_bytes(self.st.max_ctx.saturating_sub(e))).sum())
    }

    fn slot_bytes(&self, len: usize) -> usize {
        len * self.pos_bytes()
    }

    fn image_bytes(&self, len: usize) -> usize {
        len * self.pos_bytes() + self.state_bytes()
    }

    fn pin_host(&self, bytes: usize) -> Result<Arc<crate::hostmem::Pool>> {
        crate::cuda::vmm::pinned_pool(&self.s, bytes)
    }

    fn save_state(&mut self, slot: u32) -> Result<HostBuf> {
        let slot = slot as usize;
        ensure!(slot < self.end.len(), "slot {slot}");
        self.s.context().bind_to_thread()?;
        self.s.synchronize()?;
        let end = self.end[slot];
        let (parts, gaps, n) = self.state_parts(slot, end);
        let mut data = HostBuf::alloc(self.state_bytes())?;
        for (at, k) in gaps {
            data.zero(at, k);
        }
        self.to_host(&parts, &mut data)?;
        let seen: Vec<u8> = self.st.seen(&self.s, slot)?.iter().flat_map(|w| w.to_le_bytes()).collect();
        ensure!(n + seen.len() + 8 == data.len(), "a state of {} bytes, not {}", n + seen.len() + 8, data.len());
        data.write(n, &seen);
        data.write(n + seen.len(), &(end as u64).to_le_bytes());
        self.s.synchronize()?;
        Ok(data)
    }

    fn load_state(&mut self, slot: u32, data: &HostBuf, pos: usize) -> Result<bool> {
        let slot = slot as usize;
        ensure!(slot < self.end.len(), "slot {slot}");
        ensure!(data.len() == self.state_bytes(), "slot {slot}: a state of {} bytes", data.len());
        self.s.context().bind_to_thread()?;
        let (parts, _, n) = self.state_parts(slot, pos);
        let at = data.read(data.len() - 8, 8).iter().rev().fold(0usize, |a, &b| a << 8 | b as usize);
        ensure!(at == pos, "slot {slot}: a state saved at {at} loaded at {pos}");
        self.to_device(&parts, data)?;
        let rest = data.read(n, data.len() - 8 - n);
        let words: Vec<u32> = rest.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        self.st.set_seen(&self.s, slot, &words)?;
        // the copies landed before `data` may change or go
        self.s.synchronize()?;
        self.end[slot] = pos;
        Ok(true)
    }

    fn save_kv(&mut self, slot: u32, from: usize, to: usize) -> Result<HostBuf> {
        self.s.context().bind_to_thread()?;
        self.s.synchronize()?;
        let parts = self.kv_parts(slot as usize, from, to)?;
        let mut data = HostBuf::alloc((to - from) * self.pos_bytes())?;
        self.to_host(&parts, &mut data)?;
        self.s.synchronize()?;
        Ok(data)
    }

    fn load_kv(&mut self, slot: u32, from: usize, to: usize, data: &HostBuf) -> Result<bool> {
        self.s.context().bind_to_thread()?;
        let parts = self.kv_parts(slot as usize, from, to)?;
        let n = (to - from) * self.pos_bytes();
        ensure!(data.len() == n, "a KV cache of {} bytes for positions {from}..{to}, not {n}", data.len());
        self.to_device(&parts, data)?;
        // the copies queued landed before `data` may change or go
        self.s.synchronize()?;
        self.end[slot as usize] = self.end[slot as usize].max(to);
        Ok(true)
    }

    fn truncate(&mut self, slot: u32, from: usize) -> Result<()> {
        ensure!((slot as usize) < self.end.len(), "slot {slot}");
        self.end[slot as usize] = self.end[slot as usize].min(from);
        Ok(())
    }

    fn release(&mut self, slot: u32) -> Result<()> {
        ensure!((slot as usize) < self.end.len(), "slot {slot}");
        self.end[slot as usize] = 0;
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
        if toks.len() > MAX_TOK {
            bail!("a step of {} tokens: at most {MAX_TOK}", toks.len());
        }
        self.st.upload(&self.s, toks, out, marks)?;
        for t in toks {
            self.end[t.slot as usize] = t.pos as usize + 1;
        }
        self.one_slot = toks.iter().all(|t| t.slot == toks[0].slot);
        if let Some(p) = &self.prof {
            self.launch_step()?;
            return p.collect(&self.s, format!("step of {:4} tokens", self.st.n));
        }
        self.graphs.run(&self.s, self.st.n, self.st.shape(), || self.launch_step())?;
        Ok(())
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

    fn has_draft(&self) -> bool {
        self.ds.is_some()
    }

    fn has_adapter(&self) -> bool {
        !self.edit_bufs.is_empty()
    }

    /// Whether slot's tokens take the adapter's edits (read by the kernels from edit_on: the graphs stay valid)
    fn set_adapter(&mut self, slot: u32, on: bool) -> Result<()> {
        ensure!(self.has_adapter(), "no adapter loaded");
        let slot = slot as usize;
        ensure!(slot < self.edit_flags.len(), "slot {slot}");
        if self.edit_flags[slot] != on {
            self.edit_flags[slot] = on;
            self.s.memcpy_htod(&[if on { 1f32 } else { 0.0 }], &mut self.edit_on.slice_mut(slot..slot + 1))?;
        }
        Ok(())
    }

    fn capture_dims(&self) -> Option<(usize, usize)> {
        Some((self.visits.len(), H))
    }

    /// The prompt through the model outside the graphs (its slot's edits as set_adapter left them): h, the partial
    /// block, after each of the 48 visits at the last k tokens
    fn capture_forward(&mut self, toks: &[Tok], k: usize) -> Result<Vec<f32>> {
        ensure!(toks.len() <= MAX_TOK, "a prompt of {} tokens: at most {MAX_TOK}", toks.len());
        ensure!(k >= 1 && k <= toks.len(), "last={k} of a {}-token prompt", toks.len());
        self.st.upload(&self.s, toks, &[], None)?;
        *self.cap.borrow_mut() = Some((k, Vec::with_capacity(self.visits.len() * k * H)));
        let r = self.launch_step();
        let rows = self.cap.borrow_mut().take().map(|c| c.1).unwrap_or_default();
        r?;
        self.s.synchronize()?;
        Ok(rows)
    }

    fn draft_tokens(&self) -> usize {
        dspark::DEFAULT_DRAFTS
    }

    fn draft_capacity(&self) -> usize {
        dspark::DRAFTS
    }

    /// DSpark's drafts are greedy: the sampler checks them as plain drafts (exact for sampled requests too)
    fn samples_drafts(&self) -> bool {
        false
    }

    fn draft(
        &mut self,
        toks: &[Tok],
        rows: &[usize],
        out: &[usize],
        k: usize,
        _sampling: &[Option<crate::engine::DraftSampling>],
    ) -> Result<Vec<Vec<u32>>> {
        let ds = self.ds.as_ref().context("no drafter")?;
        ensure!(toks.len() == rows.len(), "{} draft tokens for {} rows", toks.len(), rows.len());
        let ctx: Vec<(usize, u32, u32)> = toks.iter().zip(rows).map(|(t, &r)| (r, t.slot, t.pos)).collect();
        let mut all = Vec::with_capacity(out.len());
        // as many sequences at once as the drafter's buffers hold; the context goes in with the first group
        let groups: Vec<&[usize]> = if out.is_empty() { vec![&[][..]] } else { out.chunks(ds.bmax).collect() };
        for (gi, g) in groups.into_iter().enumerate() {
            let seqs: Vec<(usize, u32, u32, u32)> =
                g.iter().map(|&o| (o, toks[o].slot, toks[o].id, toks[o].pos + 1)).collect();
            let c = if gi == 0 { &ctx[..] } else { &[][..] };
            for d in ds.run(self, c, &seqs, k)? {
                all.push(d);
            }
        }
        if let Some(p) = &self.prof {
            p.collect(&self.s, format!("draft {k}, {:4} positions", toks.len()))?;
        }
        Ok(all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visits_are_the_48_of_transformers() {
        let v = visit_order();
        assert_eq!(v.len(), 48);
        assert_eq!(&v[..7], &[(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0)]);
        assert_eq!(v[18], (6, 1));
        assert_eq!(v[41], (17, 2));
        assert_eq!(v[42], (18, 0));
        assert_eq!(v[47], (23, 0));
        assert_eq!(v.iter().filter(|(l, _)| (l + 1).is_multiple_of(BLOCK)).count(), 8);
    }
}
