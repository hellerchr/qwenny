//! GGUF files (llama.cpp's format, version 3): the metadata and the tensor table, the data memory-mapped as stored.
//! Dims are fastest first, as GGUF has them: a matrix [rows][cols] is dims (cols, rows). A model split over files
//! (name-00001-of-0000N.gguf) opens as one from its first file.

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// The ggml tensor types the engine reads (named as ggml names them)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum Ty {
    F32,
    F16,
    BF16,
    /// 34 bytes a block of 32: an f16 scale, 32 int8
    Q8_0,
    /// 36 bytes a block of 64: 4 E4M3 scales (one a 16), then 4 x 8 bytes of E2M1 pairs (16 values: byte j's low
    /// nibble value j, its high nibble value j + 8)
    NVFP4,
    /// 144 bytes a block of 256: f16 d, f16 dmin, 12 bytes of 6-bit scales and mins of the 8 sub-blocks, 128 bytes of
    /// 4-bit codes (kernels/qwen4.cu)
    Q4_K,
    Q5_K,
    Q6_K,
    IQ2_XXS,
    IQ2_XS,
    IQ3_XXS,
    IQ3_S,
    IQ2_S,
    IQ4_XS,
    IQ1_M,
    /// 18 bytes a block of 32: an f16 scale, 16 bytes of 4-bit indices into IQ4NL_VALUES (byte j: value j in the
    /// low nibble, value j + 16 in the high one)
    IQ4_NL,
}

/// IQ4_NL's code book (ggml's kvalues_iq4nl)
pub const IQ4NL_VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

impl Ty {
    fn of(code: u32) -> Result<Self> {
        Ok(match code {
            0 => Ty::F32,
            1 => Ty::F16,
            8 => Ty::Q8_0,
            12 => Ty::Q4_K,
            13 => Ty::Q5_K,
            14 => Ty::Q6_K,
            16 => Ty::IQ2_XXS,
            17 => Ty::IQ2_XS,
            18 => Ty::IQ3_XXS,
            21 => Ty::IQ3_S,
            22 => Ty::IQ2_S,
            23 => Ty::IQ4_XS,
            29 => Ty::IQ1_M,
            20 => Ty::IQ4_NL,
            30 => Ty::BF16,
            40 => Ty::NVFP4,
            _ => bail!("ggml type {code} is not supported"),
        })
    }

    /// (values a block, bytes a block)
    pub fn block(self) -> (usize, usize) {
        match self {
            Ty::F32 => (1, 4),
            Ty::F16 | Ty::BF16 => (1, 2),
            Ty::Q8_0 => (32, 34),
            Ty::NVFP4 => (64, 36),
            Ty::Q4_K => (256, 144),
            Ty::Q5_K => (256, 176),
            Ty::Q6_K => (256, 210),
            Ty::IQ2_XXS => (256, 66),
            Ty::IQ2_XS => (256, 74),
            Ty::IQ3_XXS => (256, 98),
            Ty::IQ3_S => (256, 110),
            Ty::IQ2_S => (256, 82),
            Ty::IQ4_XS => (256, 136),
            Ty::IQ1_M => (256, 56),
            Ty::IQ4_NL => (32, 18),
        }
    }
}

/// A metadata value (arrays of integers as their values; other arrays only as their length and element type: the
/// tokenizer's are not read from here)
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Array(u32, u64),
    Ints(Vec<i64>),
}

pub struct Tensor {
    pub ty: Ty,
    pub dims: Vec<usize>,
    offset: usize,
    bytes: usize,
    /// the file of a split model holding it
    file: usize,
}

pub struct Gguf {
    mmap: Vec<Mmap>,
    /// the metadata (arrays as their type and length)
    #[allow(dead_code)]
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, Tensor>,
}

struct Rd<'a> {
    b: &'a [u8],
    at: usize,
}

impl Rd<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        ensure!(self.at + n <= self.b.len(), "GGUF header ends early at {}", self.at);
        self.at += n;
        Ok(&self.b[self.at - n..self.at])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn str(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    /// A value of GGUF type `t` (arrays skipped over)
    fn value(&mut self, t: u32) -> Result<Value> {
        let size = |t: u32| -> Result<usize> {
            Ok(match t {
                0 | 1 | 7 => 1,
                2 | 3 => 2,
                4..=6 => 4,
                10..=12 => 8,
                _ => bail!("GGUF value type {t}"),
            })
        };
        Ok(match t {
            0 => Value::Int(self.take(1)?[0] as i64),
            1 => Value::Int(self.take(1)?[0] as i8 as i64),
            2 => Value::Int(u16::from_le_bytes(self.take(2)?.try_into()?) as i64),
            3 => Value::Int(i16::from_le_bytes(self.take(2)?.try_into()?) as i64),
            4 => Value::Int(self.u32()? as i64),
            5 => Value::Int(self.u32()? as i32 as i64),
            6 => Value::Float(f32::from_le_bytes(self.take(4)?.try_into()?) as f64),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.str()?),
            9 => {
                let (et, n) = (self.u32()?, self.u64()?);
                if et == 8 {
                    for _ in 0..n {
                        self.str()?;
                    }
                } else if matches!(et, 0..=5 | 10 | 11) {
                    return Ok(Value::Ints((0..n).map(|_| self.value(et).map(|v| match v {
                        Value::Int(i) => i,
                        _ => 0,
                    })).collect::<Result<_>>()?));
                } else {
                    self.take(n as usize * size(et)?)?;
                }
                Value::Array(et, n)
            }
            10 => Value::Int(self.u64()? as i64),
            11 => Value::Int(self.u64()? as i64),
            12 => Value::Float(f64::from_le_bytes(self.take(8)?.try_into()?)),
            _ => bail!("GGUF value type {t}"),
        })
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let paths = split_files(path)?;
        let (mut mmaps, mut meta, mut tensors) = (Vec::new(), HashMap::new(), HashMap::new());
        for (i, p) in paths.iter().enumerate() {
            let file = fs::File::open(p).with_context(|| p.display().to_string())?;
            let mmap = unsafe { Mmap::map(&file)? };
            let (m, t) = Self::parse(&mmap).with_context(|| p.display().to_string())?;
            if i == 0 {
                meta = m;
            }
            for (name, mut tensor) in t {
                tensor.file = i;
                tensors.insert(name, tensor);
            }
            mmaps.push(mmap);
        }
        Ok(Gguf { mmap: mmaps, meta, tensors })
    }

    /// An integer metadata value, or an integer array's values
    pub fn ints(&self, key: &str) -> Result<Vec<i64>> {
        match self.meta.get(key) {
            Some(Value::Int(i)) => Ok(vec![*i]),
            Some(Value::Ints(v)) => Ok(v.clone()),
            other => bail!("GGUF key {key}: {other:?}, expected integers"),
        }
    }

    /// The memory map of a tensor's file and the tensor's byte range in it (to advise the kernel on access)
    pub fn span(&self, name: &str) -> Result<(&Mmap, usize, usize)> {
        let t = self.tensors.get(name).with_context(|| format!("no tensor {name} in the GGUF file"))?;
        Ok((&self.mmap[t.file], t.offset, t.bytes))
    }

    fn parse(b: &[u8]) -> Result<(HashMap<String, Value>, HashMap<String, Tensor>)> {
        let mut r = Rd { b, at: 0 };
        ensure!(r.take(4)? == b"GGUF", "not a GGUF file");
        let version = r.u32()?;
        ensure!(version == 3, "GGUF version {version}, not 3");
        let (nt, nk) = (r.u64()?, r.u64()?);
        let mut meta = HashMap::new();
        for _ in 0..nk {
            let k = r.str()?;
            let t = r.u32()?;
            meta.insert(k, r.value(t)?);
        }
        let align = match meta.get("general.alignment") {
            Some(Value::Int(a)) => *a as usize,
            _ => 32,
        };
        let mut list = Vec::new();
        for _ in 0..nt {
            let name = r.str()?;
            let nd = r.u32()? as usize;
            let dims = (0..nd).map(|_| r.u64().map(|d| d as usize)).collect::<Result<Vec<_>>>()?;
            let ty = Ty::of(r.u32()?).with_context(|| name.clone())?;
            let offset = r.u64()? as usize;
            let n: usize = dims.iter().product();
            let (per, bytes) = ty.block();
            ensure!(n.is_multiple_of(per), "{name}: {n} values, not whole blocks of {per}");
            list.push((name, Tensor { ty, dims, offset, bytes: n / per * bytes, file: 0 }));
        }
        let data = r.at.div_ceil(align) * align;
        let mut tensors = HashMap::new();
        for (name, mut t) in list {
            t.offset += data;
            ensure!(t.offset + t.bytes <= b.len(), "{name}: past the end of the file");
            tensors.insert(name, t);
        }
        Ok((meta, tensors))
    }

    /// A tensor's type, dims and bytes as stored
    pub fn get(&self, name: &str) -> Result<(Ty, &[usize], &[u8])> {
        let t = self.tensors.get(name).with_context(|| format!("no tensor {name} in the GGUF file"))?;
        Ok((t.ty, &t.dims, &self.mmap[t.file][t.offset..t.offset + t.bytes]))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
}

/// The files of a model split as name-00001-of-0000N.gguf, given its first (any other path: itself alone)
fn split_files(path: &Path) -> Result<Vec<std::path::PathBuf>> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let Some(stem) = name.strip_suffix(".gguf") else { return Ok(vec![path.to_path_buf()]) };
    let parts: Vec<&str> = stem.rsplitn(4, '-').collect();
    // [N, "of", 00001, base]
    if parts.len() != 4 || parts[1] != "of" || parts[2] != "00001" {
        return Ok(vec![path.to_path_buf()]);
    }
    let (count, width) = (parts[0].parse::<usize>().context("split count")?, parts[0].len());
    Ok((1..=count)
        .map(|i| path.with_file_name(format!("{}-{i:0width$}-of-{}.gguf", parts[3], parts[0])))
        .collect())
}

/// E2M1 code to value (as the kernels' fp4x2)
#[cfg(test)]
fn e2m1(c: u8) -> f32 {
    const V: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    if c & 8 != 0 { -V[(c & 7) as usize] } else { V[(c & 7) as usize] }
}

/// One row of GGUF NVFP4 blocks (`cols` values) as the vendor checkpoint's arrays: codes [cols / 2] (byte i: value 2i
/// in the low nibble, 2i + 1 in the high one) and E4M3 scales [cols / 16]. The same bits, reordered.
pub fn nvfp4_row(src: &[u8], cols: usize, codes: &mut [u8], scales: &mut [u8]) {
    for b in 0..cols / 64 {
        let blk = &src[b * 36..b * 36 + 36];
        for s in 0..4 {
            scales[4 * b + s] = blk[s];
            let qs = &blk[4 + 8 * s..12 + 8 * s];
            // values 16 s + j (low nibbles of qs[j]) and 16 s + j + 8 (high nibbles), j = 0 .. 7
            for i in 0..4 {
                codes[32 * b + 8 * s + i] = (qs[2 * i] & 15) | ((qs[2 * i + 1] & 15) << 4);
                codes[32 * b + 8 * s + 4 + i] = (qs[2 * i] >> 4) | (qs[2 * i + 1] & 0xf0);
            }
        }
    }
}

/// The values of a row of Q8_0 blocks as f32 (tests and references)
#[cfg(test)]
pub fn q8_0_values(src: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(src.len() / 34 * 32);
    for blk in src.chunks_exact(34) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        out.extend(blk[2..].iter().map(|&q| q as i8 as f32 * d));
    }
    out
}

/// The values of a row of GGUF NVFP4 blocks, without the tensor's scale (tests and references)
#[cfg(test)]
pub fn nvfp4_values(src: &[u8], e4m3: impl Fn(u8) -> f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(src.len() / 36 * 64);
    for blk in src.chunks_exact(36) {
        for s in 0..4 {
            let d = e4m3(blk[s]);
            let qs = &blk[4 + 8 * s..12 + 8 * s];
            out.extend(qs.iter().map(|&q| e2m1(q & 15) * d));
            out.extend(qs.iter().map(|&q| e2m1(q >> 4) * d));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvfp4_rows_keep_their_values() {
        // a row of 128 values with distinct codes and scales: the vendor layout gives the GGUF decoder's values
        let mut src = vec![0u8; 72];
        for (i, b) in src.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        let scale = |b: u8| (b as f32) / 16.0;
        let want = nvfp4_values(&src, scale);
        let (mut codes, mut scales) = (vec![0u8; 64], vec![0u8; 8]);
        nvfp4_row(&src, 128, &mut codes, &mut scales);
        for (v, w) in want.iter().enumerate() {
            let c = if v % 2 == 0 { codes[v / 2] & 15 } else { codes[v / 2] >> 4 };
            assert_eq!(e2m1(c) * scale(scales[v / 16]), *w, "value {v}");
        }
    }

    #[test]
    fn a_header_parses() {
        // GGUF v3, one tensor of 32 f32 values, one string key
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        let s = |b: &mut Vec<u8>, x: &str| {
            b.extend((x.len() as u64).to_le_bytes());
            b.extend(x.as_bytes());
        };
        s(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        s(&mut b, "inkling2");
        s(&mut b, "t");
        b.extend(1u32.to_le_bytes());
        b.extend(32u64.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        let at = b.len();
        b.extend((0..32).flat_map(|i| (i as f32).to_le_bytes()));
        let (meta, t) = Gguf::parse(&b).unwrap();
        assert_eq!(meta["general.architecture"], Value::Str("inkling2".into()));
        assert_eq!((t["t"].ty, t["t"].offset, t["t"].bytes), (Ty::F32, at, 128));
    }
}
