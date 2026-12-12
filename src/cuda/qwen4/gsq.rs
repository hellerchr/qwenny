//! GSQ-RCO dense weights: expand the stored codes once, not once per step.
//! Expert tensors stay on the GPU in their original IQ layout.
use super::{IQ4NL_VALUES, Ty, bf16_bits};
use anyhow::{Result, ensure};

pub fn dense(ty: Ty, data: &[u8], out: &mut Vec<u16>) -> Result<()> {
    let (_, bytes) = ty.block();
    ensure!(matches!(ty, Ty::Q4_K | Ty::Q5_K | Ty::Q6_K | Ty::IQ4_XS | Ty::Q8_0), "dense {ty:?}");
    ensure!(data.len().is_multiple_of(bytes), "partial {ty:?} block");
    for b in data.chunks_exact(bytes) {
        let half = |i: usize| half::f16::from_le_bytes([b[i], b[i+1]]).to_f32();
        match ty {
            Ty::Q6_K => {
                let d = half(208);
                for i in 0..256 {
                    let j = i % 128;
                    let lo = b[i / 128 * 64 + j % 64] >> (j / 64 * 4);
                    let hi = b[128 + i / 128 * 32 + j % 32] >> (j / 32 * 2);
                    let q = ((lo & 15) | ((hi & 3) << 4)) as i32 - 32;
                    out.push(bf16_bits(d * b[192 + i / 16] as i8 as f32 * q as f32));
                }
            }
            Ty::Q4_K | Ty::Q5_K => {
                let s = &b[4..16];
                let q5 = ty == Ty::Q5_K;
                for j in 0..8 {
                    let (a, m) = if j < 4 {
                        (s[j] & 63, s[j+4] & 63)
                    } else {
                        ((s[j+4] & 15) | ((s[j-4] >> 6) << 4), (s[j+4] >> 4) | ((s[j] >> 6) << 4))
                    };
                    let (d, min) = (half(0) * a as f32, half(2) * m as f32);
                    for i in 0..32 {
                        let lo = b[16 + 32 * (q5 as usize + j / 2) + i] >> (4 * (j % 2));
                        let hi = if q5 { ((b[16+i] >> j) & 1) << 4 } else { 0 };
                        out.push(bf16_bits(d * ((lo & 15) | hi) as f32 - min));
                    }
                }
            }
            Ty::IQ4_XS => {
                let high = u16::from_le_bytes([b[2], b[3]]);
                for j in 0..8 {
                    let low = (b[4 + j / 2] >> (j % 2 * 4)) & 15;
                    let scale = low | (((high >> (2*j)) as u8 & 3) << 4);
                    let d = half(0) * (scale as i32 - 32) as f32;
                    for i in 0..32 {
                        let q = (b[8 + 16*j + i%16] >> (4*(i/16))) & 15;
                        out.push(bf16_bits(d * IQ4NL_VALUES[q as usize] as f32));
                    }
                }
            }
            Ty::Q8_0 => out.extend(b[2..].iter().map(|&q| bf16_bits(half(0) * q as i8 as f32))),
            _ => unreachable!(),
        }
    }
    Ok(())
}
