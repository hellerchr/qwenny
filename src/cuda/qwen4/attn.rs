//! Full attention of Qwen4 (every 4th layer and the MTP's), as Qwen3.5's (qwen/attn.rs, the same code): q, k, v from
//! the in-projection, RoPE on the first ROT dims of each head, GQA over an int8 KV cache, a per-dim sigmoid output gate
//! on q, RMSNorm on q and k per head (the GGUF's weights hold 1 + w). Dense over all keys: Qwen4's QSA selection (the
//! QSA: a query with more than SEL_GROUPS complete groups of 4 keys (past position 2050) sees the SEL_GROUPS groups an
//! indexer scores best and its incomplete tail (kernels/qwen4.cu qsa_*; the attention kernels skip or mask the rest).
//! The indexer's pooled keys are kept per slot like the KV cache. Kernels: attn_prep and qsa_* in kernels/qwen4.cu, in
//! kernels/attn.cuh (ATTN_SEL) attn_mq1..4 + attn_combine and attn_prefill + attn_combine_tiles.
use super::{Ctx, HD, NH, NKV, ROT};
use crate::cuda::core::{MAX_TOK, Segments, Step, cfg};
use crate::cuda::vmm::{Pool, Region};
use crate::hostmem::HostBuf;
use anyhow::{Result, ensure};
use cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

/// Short segments (a decoding token and its drafts) use the decode attention, 64 tokens per step at most; longer ones the
/// prompt attention in tiles of 64 rows, `group` of them per token (one warp holds 16 query rows: mma m16).
pub fn segments(group: usize) -> Segments {
    Segments { short: 8, max_dec: 64, ptile: 64 / group, cut: DCUT }
}
/// RoPE base of the models here (Dims::of checks the config against it)
pub const THETA: f64 = 1e7;
/// Decode: keys per split at least (KPS in the kernels)
const KPS: usize = 32;
/// Key splits of every decode step (DSPLITS in the kernels): a token's splits depend on its keys alone (dchunk), so
/// drafts sum their attention as one token per step does; the split size changes at multiples of DCUT keys.
const DSPLITS: usize = 128;
const DCUT: usize = 16 * DSPLITS;
/// Most (decode token, split) pairs per step (the partial-result buffers)
const PAIRS: usize = 64 * DSPLITS;
/// Prompt tiles: most key splits per tile, most (tile, split) pairs per step (16 rows each, the same buffers), keys
/// per split at least per tile of the step (splits pay off when few tiles stream long contexts; with many tiles the
/// GPU is busy and merging costs bandwidth)
const TSPLITS: usize = 128;
const TPAIRS: usize = 256;
const TKPS: usize = 64;
/// attn_mq of `rt` row tiles (one warp each): dynamic shared memory for Q (rt * 16 rows of HD + 8 halves; K and V come
/// straight from the cache)
fn mq_smem(rt: usize) -> usize {
    rt * 16 * (HD + 8) * 2
}

/// QSA (kernels/qwen4.cu): groups a sparse query sees at most, keys a group, indexer heads and dims, raw-key ring
/// positions; tokens scored per launch (the score buffer's rows), blocks per token of a scoring launch
const SEL_GROUPS: usize = 512;
const QSA_H: usize = 4;
const QD: usize = 128;
pub const QI: usize = QSA_H * QD + QD;
const QSA_RING: usize = 32;
const QSA_CH: usize = 64;
const QSA_BLOCKS: usize = 64;
/// raw keys of a slot's partial group kept in a saved state (positions pos - 3 .. pos - 1)
const QSA_SAVED: usize = 3;

/// attn_prefill: a block per (tile of 64 / GROUP tokens, kv head) of 4 warps over the 64 (token, query head) rows;
/// dynamic shared memory: Q (64 rows of HD + 8 halves) and 2 stages of 64 int8 keys and values (PREFILL_SMEM)
const PREFILL_SMEM: usize = 64 * (HD + 8) * 2 + 2 * 2 * 64 * HD;

/// The attention kernels (from the model's module)
pub struct Kernels {
    prep: CudaFunction,
    /// attn_mq1..4: short segments of up to 16, 32, 48, 64 rows (tokens * query heads of a kv head)
    decode: [CudaFunction; 4],
    combine: CudaFunction,
    prefill: CudaFunction,
    combine_tiles: CudaFunction,
    qsa: [CudaFunction; 5],
}

impl Kernels {
    pub fn load(m: &Arc<CudaModule>) -> Result<Self> {
        let prefill = m.load_function("attn_prefill")?;
        prefill.set_attribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, PREFILL_SMEM as i32)?;
        let decode = [
            m.load_function("attn_mq1")?,
            m.load_function("attn_mq2")?,
            m.load_function("attn_mq3")?,
            m.load_function("attn_mq4")?,
        ];
        for (rt, f) in decode.iter().enumerate() {
            f.set_attribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, mq_smem(rt + 1) as i32)?;
        }
        Ok(Kernels {
            prep: m.load_function("attn_prep")?,
            decode,
            combine: m.load_function("attn_combine")?,
            prefill,
            combine_tiles: m.load_function("attn_combine_tiles")?,
            qsa: [
                m.load_function("qsa_q")?,
                m.load_function("qsa_pool")?,
                m.load_function("qsa_keep")?,
                m.load_function("qsa_score")?,
                m.load_function("qsa_select")?,
            ],
        })
    }
}

/// Per-step scratch the layers share: q [MAX_TOK][nh][hd], partial results per (decode token or tile row, head, split);
/// QSA's queries [MAX_TOK][QSA_H][QD], scores [QSA_CH][groups] and selections [MAX_TOK][selw]
pub struct Scratch {
    q: CudaSlice<f32>,
    ml: CudaSlice<f32>,
    acc: CudaSlice<f32>,
    qi: CudaSlice<f32>,
    sc: CudaSlice<f32>,
    sel: CudaSlice<u32>,
}

impl Scratch {
    /// `max_ctx`: the layers' context (their caches' capacity follows from it)
    pub fn new(s: &Arc<CudaStream>, max_ctx: usize) -> Result<Self> {
        let rows = PAIRS.max(TPAIRS * 16) * NH;
        let capg = cap_of(max_ctx) / 4;
        Ok(Scratch {
            q: s.alloc_zeros(MAX_TOK * NH * HD)?,
            ml: s.alloc_zeros(rows * 2)?,
            acc: s.alloc_zeros(rows * HD)?,
            qi: s.alloc_zeros(MAX_TOK * QSA_H * QD)?,
            sc: s.alloc_zeros(QSA_CH * capg)?,
            sel: s.alloc_zeros(MAX_TOK * capg / 32)?,
        })
    }
}

/// A layer's cache capacity for a context of max_ctx positions (CAP_ALIGN)
fn cap_of(max_ctx: usize) -> usize {
    max_ctx.div_ceil(CAP_ALIGN) * CAP_ALIGN
}

/// Positions a slot's part of the cache is reserved for, a multiple of CAP_ALIGN: then every slot's keys and values
/// of a head (cap * HD bytes) and its scales (NKV * cap floats) start on a page of 2 MiB and map on their own
const CAP_ALIGN: usize = 262144; // NKV (2) * cap * 4 bytes of scales: a whole number of 2 MiB pages

/// One full-attention layer: its norms, RoPE table and KV cache.
pub struct Attn {
    /// Qwen's q_norm and k_norm
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    inv_freq: CudaSlice<f32>,
    /// int8 [slot][nkv][cap][hd], an f32 scale per position: ks, vs [slot][nkv][cap]; mapped per slot for the
    /// positions it holds (`mapped`, a multiple of a page's positions), the scales of a slot as a whole
    kc: Region,
    vc: Region,
    ks: Region,
    vs: Region,
    mapped: Vec<usize>,
    cap: usize,
    /// QSA: the indexer's norms (1 + w), its raw keys' ring [slot][QSA_RING][QD], the pooled keys f16 [slot][cap / 4][QD]
    /// (mapped per slot with the KV)
    iq_norm: CudaSlice<f32>,
    ik_norm: CudaSlice<f32>,
    ring: CudaSlice<f32>,
    pk: Region,
}

impl Attn {
    /// `q_norm`, `k_norm`: the per-head norms' weights as they apply (1 + w); `iq_norm`, `ik_norm`: the indexer's
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        s: &Arc<CudaStream>,
        pool: &Arc<Pool>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        iq_norm: Vec<f32>,
        ik_norm: Vec<f32>,
        slots: usize,
        max_ctx: usize,
    ) -> Result<Self> {
        ensure!(q_norm.len() == HD && k_norm.len() == HD, "attention norms of {} and {}", q_norm.len(), k_norm.len());
        ensure!(iq_norm.len() == QD && ik_norm.len() == QD, "indexer norms of {} and {}", iq_norm.len(), ik_norm.len());
        let inv_freq: Vec<f32> = (0..ROT / 2).map(|i| THETA.powf(-2.0 * i as f64 / ROT as f64) as f32).collect();
        let cap = cap_of(max_ctx);
        ensure!(
            (NKV * cap * 4).is_multiple_of(pool.page()) && (cap * HD).is_multiple_of(pool.page()),
            "pages of {} bytes",
            pool.page()
        );
        let cache = slots * NKV * cap * HD;
        Ok(Attn {
            q_norm: s.clone_htod(&q_norm)?,
            k_norm: s.clone_htod(&k_norm)?,
            inv_freq: s.clone_htod(&inv_freq)?,
            kc: Region::reserve(s, pool, cache)?,
            vc: Region::reserve(s, pool, cache)?,
            ks: Region::reserve(s, pool, cache / HD * 4)?,
            vs: Region::reserve(s, pool, cache / HD * 4)?,
            mapped: vec![0; slots],
            cap,
            iq_norm: s.clone_htod(&iq_norm)?,
            ik_norm: s.clone_htod(&ik_norm)?,
            ring: s.alloc_zeros(slots * QSA_RING * QD)?,
            pk: Region::reserve(s, pool, slots * cap / 4 * QD * 2)?,
        })
    }

    /// Bytes of a slot's pooled keys (whole pages: cap is a multiple of CAP_ALIGN)
    fn pk_slot(&self) -> usize {
        self.cap / 4 * QD * 2
    }

    /// Bytes of the pooled keys of positions [0, len) in whole pages
    fn pk_len(&self, len: usize) -> usize {
        let page = self.pk.page_size();
        (len.min(self.cap).div_ceil(4) * QD * 2).div_ceil(page) * page
    }

    /// Positions per page of a head's keys (or values)
    fn page_pos(&self) -> usize {
        self.kc.page_size() / HD
    }

    /// `len` positions (at most the capacity) in whole pages of positions
    fn page_len(&self, len: usize) -> usize {
        len.min(self.cap).div_ceil(self.page_pos()) * self.page_pos()
    }

    /// Map slot `slot`'s cache for positions [0, len) (and its scales); false when the pages ran out
    pub fn map(&mut self, slot: usize, len: usize) -> Result<bool> {
        let len = self.page_len(len);
        if len <= self.mapped[slot] {
            return Ok(true);
        }
        let sc = slot * NKV * self.cap * 4;
        let scales = NKV * self.cap * 4;
        if self.mapped[slot] == 0 && !(self.ks.map(sc, sc + scales)? && self.vs.map(sc, sc + scales)?) {
            return Ok(false);
        }
        for g in 0..NKV {
            let at = (slot * NKV + g) * self.cap * HD;
            if !(self.kc.map(at, at + len * HD)? && self.vc.map(at, at + len * HD)?) {
                return Ok(false);
            }
        }
        let at = slot * self.pk_slot();
        if !self.pk.map(at, at + self.pk_len(len))? {
            return Ok(false);
        }
        self.mapped[slot] = len;
        Ok(true)
    }

    /// Device bytes slot `slot` maps holding `len` positions: whole pages of positions, the scales of the slot whole
    pub fn slot_bytes(&self, len: usize) -> usize {
        2 * NKV * (self.page_len(len) * HD + self.cap * 4) + self.pk_len(self.page_len(len))
    }

    /// A saved cache's layout for positions [from, to) (`from` a multiple of 16): per kv head its keys, values (in blocks
    /// of 16 positions) and their scales, each as (region, first byte, bytes)
    fn layout(&self, slot: usize, from: usize, to: usize) -> impl Iterator<Item = (&Region, usize, usize)> {
        let (n, vl) = (to - from, to.div_ceil(16) * 16 - from);
        // the pooled keys of the groups complete before `to`
        let pk = (&self.pk, slot * self.pk_slot() + from / 4 * QD * 2, (to / 4 - from / 4) * QD * 2);
        (0..NKV)
            .flat_map(move |g| {
                let p = (slot * NKV + g) * self.cap + from;
                [
                    (&self.kc, p * HD, n * HD),
                    (&self.vc, p * HD, vl * HD),
                    (&self.ks, p * 4, n * 4),
                    (&self.vs, p * 4, n * 4),
                ]
            })
            .chain(std::iter::once(pk))
    }

    /// Bytes of a slot's indexer state in a saved state (save_state): the raw keys of its partial group
    pub fn state_bytes(&self) -> usize {
        QSA_SAVED * QD * 4
    }

    /// The raw keys of positions pos - 3 .. pos - 1 (those before 0: zero) of slot `slot` into `out` at `off`
    pub fn save_state(&self, s: &Arc<CudaStream>, slot: usize, pos: usize, out: &mut HostBuf, off: usize) -> Result<()> {
        for j in 0..QSA_SAVED {
            let o = off + j * QD * 4;
            match (pos + j).checked_sub(QSA_SAVED) {
                Some(q) => {
                    let r = (slot * QSA_RING + q % QSA_RING) * QD;
                    let v = s.clone_dtoh(&self.ring.slice(r..r + QD))?;
                    out.write(o, &v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>());
                }
                None => out.zero(o, QD * 4),
            }
        }
        Ok(())
    }

    /// save_state's raw keys back into slot `slot`'s ring for a continuation at `pos`
    pub fn load_state(&mut self, s: &Arc<CudaStream>, slot: usize, pos: usize, data: &HostBuf, off: usize) -> Result<()> {
        for j in 0..QSA_SAVED {
            if let Some(q) = (pos + j).checked_sub(QSA_SAVED) {
                let r = (slot * QSA_RING + q % QSA_RING) * QD;
                let b = data.read(off + j * QD * 4, QD * 4);
                let v: Vec<f32> = b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
                s.memcpy_htod(&v, &mut self.ring.slice_mut(r..r + QD))?;
            }
        }
        Ok(())
    }

    /// Bytes of a slot's cache for positions [from, to) (save, load; see layout)
    pub fn saved_bytes(&self, from: usize, to: usize) -> usize {
        self.layout(0, from, to).map(|part| part.2).sum()
    }

    /// Queue slot `slot`'s cache for positions [from, to) (mapped) into bytes [off, off + saved_bytes) of `out` on the
    /// stream (the caller synchronizes before `out` is read or dropped)
    pub fn save(&self, slot: usize, from: usize, to: usize, out: &mut HostBuf, off: usize) -> Result<()> {
        ensure!(
            from.is_multiple_of(16) && from <= to && to <= self.mapped[slot],
            "slot {slot}: positions {from}..{to} of {}",
            self.mapped[slot]
        );
        ensure!(off + self.saved_bytes(from, to) <= out.len(), "{} bytes for positions {from}..{to}", out.len());
        let mut o = off;
        for (region, at, n) in self.layout(slot, from, to) {
            region.read_into(at, out, o, n)?;
            o += n;
        }
        Ok(())
    }

    /// Queue a cache from save for positions [from, to), bytes [off, ..) of `data`, into slot `slot` on the stream
    /// (the caller synchronizes before `data` changes or is dropped); the bytes it took; None when the pages ran out
    pub fn load(&mut self, slot: usize, from: usize, to: usize, data: &HostBuf, off: usize) -> Result<Option<usize>> {
        let nb = self.saved_bytes(from, to);
        ensure!(
            from.is_multiple_of(16) && data.len() >= off + nb,
            "a cache of {} bytes for positions {from}..{to}, not {nb}",
            data.len() - off.min(data.len())
        );
        if !self.map(slot, to)? {
            return Ok(None);
        }
        let mut o = off;
        for (region, at, n) in self.layout(slot, from, to) {
            region.write_out(at, data, o, n)?;
            o += n;
        }
        Ok(Some(nb))
    }

    /// Unmap slot `slot`'s cache from position `from` on (0: all of it, with its scales)
    pub fn unmap(&mut self, slot: usize, from: usize) -> Result<()> {
        let from = from.div_ceil(self.page_pos()) * self.page_pos();
        for g in 0..NKV {
            let at = (slot * NKV + g) * self.cap * HD;
            self.kc.unmap(at + from * HD, at + self.cap * HD)?;
            self.vc.unmap(at + from * HD, at + self.cap * HD)?;
        }
        let at = slot * self.pk_slot();
        self.pk.unmap(at + from / 4 * QD * 2, at + self.pk_slot())?;
        if from == 0 {
            let sc = slot * NKV * self.cap * 4;
            self.ks.unmap(sc, sc + NKV * self.cap * 4)?;
            self.vs.unmap(sc, sc + NKV * self.cap * 4)?;
        }
        self.mapped[slot] = self.mapped[slot].min(from);
        Ok(())
    }

    /// Key splits of the decode tokens (the grid's z): at least the most any token takes (nsplits in the kernels: chunks
    /// of at least KPS keys, at most DSPLITS of them), a power of two (few CUDA graphs). A token's splits never depend on
    /// the step, so drafts give the logits of one token per step.
    fn splits(st: &Step) -> usize {
        if st.ndec == 0 {
            return 0;
        }
        (st.dec_max_pos + 1).div_ceil(KPS).next_power_of_two().min(DSPLITS)
    }

    /// Key splits of the prompt tiles (the grid's z): enough splits of at least TKPS * ntile keys for the longest
    /// context, a power of two, at most TSPLITS and TPAIRS / ntile.
    fn tile_splits(st: &Step) -> usize {
        if st.ntile == 0 {
            return 0;
        }
        let most = 1 << TSPLITS.min(TPAIRS / st.ntile).max(1).ilog2();
        (st.tile_max_pos + 1).div_ceil(TKPS * st.ntile).next_power_of_two().min(most)
    }

    /// Whether a query of the step sees a selection: more than SEL_GROUPS complete groups (part of the graph key)
    fn sparse(st: &Step) -> bool {
        (st.dec_max_pos.max(st.tile_max_pos) + 1) / 4 > SEL_GROUPS
    }

    /// QSA's indexer on its product `b.iq` [n][QI]: the queries, the groups the step completes, the ring; with sparse
    /// queries their selections (`sc.sel`)
    fn index(&self, c: &Ctx) -> Result<()> {
        let (s, st, b, k, sc) = (c.s, c.st, c.b, &c.k.attn, &c.b.attn);
        let (capg, selw) = ((self.cap / 4) as i32, (self.cap / 128) as i32);
        let pk = self.pk.ptr();
        unsafe {
            s.launch_builder(&k.qsa[0])
                .arg(&b.iq)
                .arg(&self.iq_norm)
                .arg(&self.inv_freq)
                .arg(&st.tok_pos)
                .arg(&sc.qi)
                .launch(cfg((st.n, 1, 1), 32 * QSA_H))?;
            s.launch_builder(&k.qsa[1])
                .arg(&b.iq)
                .arg(&self.ring)
                .arg(&self.ik_norm)
                .arg(&self.inv_freq)
                .arg(&st.tok_slot)
                .arg(&st.tok_pos)
                .arg(&capg)
                .arg(&pk)
                .launch(cfg((st.n, 1, 1), 32))?;
            s.launch_builder(&k.qsa[2])
                .arg(&b.iq)
                .arg(&self.ring)
                .arg(&st.seg_start)
                .arg(&st.seg_len)
                .arg(&st.seg_slot)
                .arg(&st.seg_pos0)
                .launch(cfg((st.segs, 1, 1), QD))?;
            if !Self::sparse(st) {
                return Ok(());
            }
            for t0 in (0..st.n).step_by(QSA_CH) {
                let (nt, t0i) = ((st.n - t0).min(QSA_CH), t0 as i32);
                s.launch_builder(&k.qsa[3])
                    .arg(&sc.qi)
                    .arg(&pk)
                    .arg(&st.tok_slot)
                    .arg(&st.tok_pos)
                    .arg(&t0i)
                    .arg(&capg)
                    .arg(&capg)
                    .arg(&sc.sc)
                    .launch(cfg((QSA_BLOCKS, nt, 1), 256))?;
                s.launch_builder(&k.qsa[4])
                    .arg(&sc.sc)
                    .arg(&st.tok_pos)
                    .arg(&t0i)
                    .arg(&capg)
                    .arg(&selw)
                    .arg(&sc.sel)
                    .launch(cfg((nt, 1, 1), 1024))?;
            }
        }
        Ok(())
    }

    /// Read the in-projection's partial products `b.part` [split][n][attn_in] and the indexer's `b.iq`, write `b.o`
    /// [n][mix].
    pub fn run(&self, c: &Ctx, split: usize) -> Result<()> {
        self.index(c)?;
        let (s, st, b, k, sc) = (c.s, c.st, c.b, &c.k.attn, &c.b.attn);
        let (nh, group) = (NH, NH / NKV);
        let (sp, n, cap) = (split as i32, st.n as i32, self.cap as i32);
        let qscale = std::f32::consts::LOG2_E / 16.0; // scores in base 2, over sqrt(HD)
        let (kc, vc, ks, vs) = (self.kc.ptr(), self.vc.ptr(), self.ks.ptr(), self.vs.ptr());
        // the selections (none: every query sees all its keys)
        let (sel, selw) = match Self::sparse(st) {
            true => (sc.sel.device_ptr(s).0, (self.cap / 128) as i32),
            false => (0u64, 0i32),
        };
        unsafe {
            s.launch_builder(&k.prep)
                .arg(&b.part)
                .arg(&sp)
                .arg(&n)
                .arg(&self.q_norm)
                .arg(&self.k_norm)
                .arg(&self.inv_freq)
                .arg(&qscale)
                .arg(&sc.q)
                .arg(&b.o)
                .arg(&kc)
                .arg(&vc)
                .arg(&ks)
                .arg(&vs)
                .arg(&st.tok_slot)
                .arg(&st.tok_pos)
                .arg(&cap)
                .launch(cfg((st.n, 1, 1), 32 * (nh + 2 * NKV)))?;
            if st.ndec > 0 {
                let z = Self::splits(st);
                let zi = z as i32;
                // row tiles (attn_mq1..4) for the step's longest short segment
                let rt = (st.dmax * group).div_ceil(16);
                s.launch_builder(&k.decode[rt - 1])
                    .arg(&sc.q)
                    .arg(&kc)
                    .arg(&vc)
                    .arg(&ks)
                    .arg(&vs)
                    .arg(&st.dseg)
                    .arg(&st.dtok)
                    .arg(&st.tok_slot)
                    .arg(&st.tok_pos)
                    .arg(&cap)
                    .arg(&zi)
                    .arg(&sc.ml)
                    .arg(&sc.acc)
                    .arg(&b.o)
                    .arg(&sel)
                    .arg(&selw)
                    .launch(LaunchConfig {
                        shared_mem_bytes: mq_smem(rt) as u32,
                        ..cfg((st.ndseg, NKV, z), 32 * rt)
                    })?;
                if z > 1 {
                    s.launch_builder(&k.combine)
                        .arg(&sc.ml)
                        .arg(&sc.acc)
                        .arg(&st.dtok)
                        .arg(&st.dkeys)
                        .arg(&zi)
                        .arg(&b.o)
                        .launch(cfg((st.ndec, nh, 1), HD))?;
                }
            }
            if st.ntile > 0 {
                let z = Self::tile_splits(st);
                let (zi, kps) = (z as i32, (TKPS * st.ntile) as i32);
                let lc = LaunchConfig { shared_mem_bytes: PREFILL_SMEM as u32, ..cfg((st.ntile, NKV, z), 32 * 4) };
                s.launch_builder(&k.prefill)
                    .arg(&sc.q)
                    .arg(&kc)
                    .arg(&vc)
                    .arg(&ks)
                    .arg(&vs)
                    .arg(&st.ptile)
                    .arg(&st.tok_slot)
                    .arg(&st.tok_pos)
                    .arg(&cap)
                    .arg(&zi)
                    .arg(&kps)
                    .arg(&sc.ml)
                    .arg(&sc.acc)
                    .arg(&b.o)
                    .arg(&sel)
                    .arg(&selw)
                    .launch(lc)?;
                if z > 1 {
                    s.launch_builder(&k.combine_tiles)
                        .arg(&sc.ml)
                        .arg(&sc.acc)
                        .arg(&st.ptile)
                        .arg(&st.tok_pos)
                        .arg(&zi)
                        .arg(&kps)
                        .arg(&b.o)
                        .launch(cfg((st.ntile * (64 / group), nh, 1), HD))?;
                }
            }
        }
        Ok(())
    }

    /// Whatever about a step changes the launched kernels beyond its shape (part of the CUDA graph key): the key
    /// splits of the decode tokens and of the prompt tiles.
    pub fn graph_key(st: &Step) -> (usize, usize, usize, usize, bool) {
        (Self::splits(st), Self::tile_splits(st), st.ndseg, st.dmax, Self::sparse(st))
    }
}
