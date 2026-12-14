use crate::{
    Error, Result, SparseIndexConfig, Weights,
    emeans::{Emeans, Vector},
    kv_cache::{B, allocate, region},
};
use half::f16;
use major_metal_core::{limits::*, *};
const WIDTH: usize = 128;
const SCALE_BOUND: f32 = 65504.;

fn wht(x: &mut Vector) {
    for stage in 0..7 {
        let n = 1 << stage;
        for group in x.chunks_exact_mut(2 * n) {
            let (lo, hi) = group.split_at_mut(n);
            for (a, b) in lo.iter_mut().zip(hi) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
    }
    for a in x {
        *a *= 1. / 128f32.sqrt()
    }
}
/// The WHT-KV4 payload is already in the transformed basis.
fn add(row: &[u8], sum: &mut Vector, mode: KvMode) -> Result<()> {
    match mode {
        KvMode::WhtKv4 => {
            let step = f32::from_le_bytes(row[64..].try_into().map_err(|_| Error::Corrupt)?);
            if !(0.0..=SCALE_BOUND).contains(&step) {
                return Err(Error::Corrupt);
            }
            for (a, b) in sum.as_chunks_mut::<2>().0.iter_mut().zip(row) {
                a[0] += (f32::from(b & 15) - 8.) * step;
                a[1] += (f32::from(b >> 4) - 8.) * step;
            }
        }
        KvMode::Kv8 => {
            for (a, b) in sum.iter_mut().zip(row) {
                *a += f32::from(i8::from_le_bytes([*b])) / 16.
            }
        }
        KvMode::Fp16 => {
            for (a, b) in sum.iter_mut().zip(row.as_chunks::<2>().0) {
                *a += f16::from_le_bytes(*b).to_f32();
                if !a.is_finite() {
                    return Err(Error::NonFinite);
                }
            }
        }
    }
    assert_eq!(row.len() as u64, mode.row_bytes());
    assert_eq!(sum.len(), WIDTH);
    Ok(())
}
fn quantize(x: &Vector, dst: &mut [u8]) -> f32 {
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / 128.).sqrt();
    let threshold = rms * 0.9816;
    for (byte, values) in dst.iter_mut().zip(x.as_chunks::<4>().0) {
        *byte = 0;
        for (i, &v) in values.iter().enumerate() {
            let code = if v < -threshold {
                0
            } else if v < 0. {
                1
            } else if v <= threshold {
                2
            } else {
                3
            };
            *byte |= code << (i * 2);
        }
    }
    assert_eq!(dst.len(), 32);
    assert!(rms.is_finite());
    rms
}
fn mean4(x: &Vector, dst: &mut [u8]) {
    let peak = x.iter().fold(0f32, |n, x| n.max(x.abs()));
    let step = if peak == 0. { 1. } else { peak / 7. };
    // Rounded values are saturated before the explicit nibble conversion.
    #[allow(clippy::cast_possible_truncation)]
    let nibble = |v: f32| ((v / step).round() + 8.).clamp(0., 15.) as u8;
    for (b, [lo, hi]) in dst.iter_mut().zip(x.as_chunks::<2>().0) {
        *b = nibble(*lo) | (nibble(*hi) << 4)
    }
    dst[64..].copy_from_slice(&step.to_le_bytes());
    assert_eq!(dst.len(), 68);
    assert!(step.is_finite());
}
/// One head and page during construction. Only compact planes are retained.
struct Card {
    points: [Vector; 8],
    codes: [u8; 256],
    scales: [u8; 32],
    means: [u8; 136],
}
fn summarize(data: &[u8], mode: KvMode, stream: usize, centroids: bool) -> Result<Card> {
    let width = usize::try_from(mode.row_bytes())?;
    if stream >= 128 || stream % 16 >= 8 || data.len() != 128 * 128 * width {
        return Err(Error::Corrupt);
    }
    let mut card = Card {
        points: [[0.; WIDTH]; 8],
        codes: [0; 256],
        scales: [0; 32],
        means: [0; 136],
    };
    let mut key = [0.; WIDTH];
    let mut value = [0.; WIDTH];
    for (t, token) in data.chunks_exact(128 * width).enumerate() {
        let row = |i: usize| &token[i * width..(i + 1) * width];
        add(row(stream), &mut card.points[t / 16], mode)?;
        if centroids {
            add(row(stream + 8), &mut value, mode)?
        }
    }
    for (i, x) in card.points.iter_mut().enumerate() {
        if mode != KvMode::WhtKv4 {
            wht(x)
        }
        for (k, v) in key.iter_mut().zip(x.iter_mut()) {
            *v /= 16.;
            *k += *v / 8.
        }
        let scale = quantize(x, &mut card.codes[32 * i..32 * i + 32]);
        card.scales[i * 4..i * 4 + 4].copy_from_slice(&scale.to_le_bytes());
    }
    if centroids {
        if mode != KvMode::WhtKv4 {
            wht(&mut value)
        }
        for x in &mut value {
            *x /= 128.
        }
        mean4(&key, &mut card.means[..68]);
        mean4(&value, &mut card.means[68..]);
    }
    assert_eq!(card.codes.len(), 8 * 32);
    assert!(stream + 8 < 128);
    Ok(card)
}

/// Split-SoA GPU planes are head-major within each scoring slot.
pub(crate) struct Cards {
    pub data: Vec<Option<B>>,
    pub training: Vec<Vec<Emeans>>,
    pub pages: u64,
    pub capacity: u64,
    pub cfg: SparseIndexConfig,
}
impl Cards {
    pub fn new(w: &Weights, cfg: SparseIndexConfig, capacity: u64) -> Result<Self> {
        cfg.validate()?;
        let mut data = Vec::new();
        let mut training = Vec::new();
        for slot in 0..8 {
            let leader = cfg.leader_mode.leader(LayerSlot(slot)) == Some(LayerSlot(slot));
            let bytes = cfg.bytes_per_stream(leader) * capacity * 8;
            let buf = if bytes > 0 {
                Some(allocate(w, bytes)?)
            } else {
                None
            };
            data.push(buf);
            let e = Emeans::new(
                cfg.ivf_clusters.unwrap_or(0),
                CONTEXT_TOKENS_MAX / SPARSE_PAGE_TOKENS,
            )?;
            training.push(if leader && cfg.ivf_clusters.is_some() {
                vec![e; 8]
            } else {
                vec![]
            });
        }
        assert_eq!(data.len(), 8);
        assert_eq!(training.len(), 8);
        Ok(Self {
            data,
            training,
            capacity,
            pages: 0,
            cfg,
        })
    }
    /// Only selected page IDs are shared. Each background uses its own slot's K and V.
    pub fn means(&self, slot: LayerSlot, fallback: &B) -> Result<B> {
        if self.capacity == 0 {
            return Ok(fallback.clone());
        }
        let leader = self
            .cfg
            .leader_mode
            .leader(slot)
            .ok_or(Error::InvalidConfig)?;
        let data = self.data[usize::from(slot.0)]
            .as_ref()
            .ok_or(Error::Missing)?;
        let rows = self.capacity * 8;
        let offset = if slot == leader {
            rows * card_bytes(false, false)
        } else {
            0
        };
        assert!(self.cfg.use_centroids);
        assert!(rows > 0);
        region(data, offset, rows * CENTROID_BYTES)
    }
    pub fn append(&mut self, w: &Weights, mode: KvMode, bytes: &[u8]) -> Result<()> {
        if self.pages >= self.capacity {
            return Err(Error::Limit);
        }
        let rows = self.capacity * 8;
        for (slot, buf) in self.data.iter().enumerate() {
            let Some(b) = buf else { continue };
            let layer = LayerSlot(u8::try_from(slot)?);
            let leader = self.cfg.leader_mode.leader(layer) == Some(layer);
            let write = |at, data: &[u8]| w.gpu.write_shared(&b.handle, Bytes(at), data);
            for head in 0..8 {
                let index = head as u64 * self.capacity + self.pages;
                let c = summarize(bytes, mode, slot * 16 + head, self.cfg.use_centroids)?;
                if !leader {
                    assert!(self.cfg.use_centroids);
                    write(index * CENTROID_BYTES, &c.means)?;
                    continue;
                }
                write(index * 256, &c.codes)?;
                write(rows * 256 + index * 32, &c.scales)?;
                let mut plane = 288;
                if self.cfg.use_centroids {
                    write(rows * plane + index * CENTROID_BYTES, &c.means)?;
                    plane += CENTROID_BYTES;
                }
                if self.cfg.ivf_clusters.is_some() {
                    let labels = self.training[slot][head].add(&c.points)?;
                    write(rows * plane + index * 16, &labels)?;
                }
            }
        }
        self.pages += 1;
        assert!(self.pages <= self.capacity);
        assert!(self.pages > 0);
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn known_basis() {
        let mut x = [0.; 128];
        x[1] = 1.;
        wht(&mut x);
        assert!(x[0] > 0.);
        assert_eq!(x[0], -x[1]);
        wht(&mut x);
        assert!((x[1] - 1.).abs() < 1e-6);
        assert!(x.iter().skip(2).all(|x| *x == 0.));
        let mut plane = [0; 32];
        let mut points = [0.; 128];
        points[..4].copy_from_slice(&[-2., -0.01, 0.01, 2.]);
        quantize(&points, &mut plane);
        assert_eq!(plane[0], 0b11100100);
    }
}
