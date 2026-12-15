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

#[derive(Clone)]
pub(crate) struct LeaderCard {
    codes: [u8; 256],
    scales: [u8; 32],
    means: [u8; 136],
    points: Option<Box<[Vector; 8]>>,
}
/// Compact CPU summary for one `(slot, head)` stream of a 128-token page.
#[derive(Clone)]
pub(crate) enum StreamCard {
    FollowerMeans([u8; 136]),
    Leader(Box<LeaderCard>),
}
/// Precomputed summary cards for all 64 `(slot, head)` streams of a 128-token page.
#[derive(Clone)]
pub(crate) struct PageCardData {
    streams: Box<[Option<StreamCard>; 64]>,
    bytes: u64,
}
impl AsRef<PageCardData> for PageCardData {
    fn as_ref(&self) -> &PageCardData {
        self
    }
}
impl PageCardData {
    pub(crate) fn compute(bytes: &[u8], mode: KvMode, cfg: SparseIndexConfig) -> Result<Self> {
        let mut streams = Vec::with_capacity(64);
        let need_points = cfg.ivf_clusters.is_some();
        let mut approx_bytes = 0u64;
        for slot in 0..8usize {
            let layer = LayerSlot(u8::try_from(slot)?);
            let leader = cfg.leader_mode.leader(layer) == Some(layer);
            if !leader && !cfg.use_centroids {
                for _ in 0..8 {
                    streams.push(None);
                }
                continue;
            }
            for head in 0..8usize {
                let c = summarize(bytes, mode, slot * 16 + head, cfg.use_centroids)?;
                if !leader {
                    streams.push(Some(StreamCard::FollowerMeans(c.means)));
                    approx_bytes += CENTROID_BYTES;
                } else {
                    let points = need_points.then(|| Box::new(c.points));
                    approx_bytes += 256
                        + 32
                        + if cfg.use_centroids { CENTROID_BYTES } else { 0 }
                        + if need_points { 8 * 128 * 4 } else { 0 };
                    streams.push(Some(StreamCard::Leader(Box::new(LeaderCard {
                        codes: c.codes,
                        scales: c.scales,
                        means: c.means,
                        points,
                    }))));
                }
            }
        }
        assert_eq!(streams.len(), 64);
        let streams: Box<[Option<StreamCard>; 64]> = streams
            .into_boxed_slice()
            .try_into()
            .map_err(|_| Error::Corrupt)?;
        Ok(Self {
            streams,
            bytes: approx_bytes.max(1),
        })
    }
    pub(crate) fn byte_size(&self) -> u64 {
        self.bytes
    }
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
    /// Upload a batch of precomputed page cards, assembling contiguous planes per slot.
    pub(crate) fn append_batch<P: AsRef<PageCardData>>(
        &mut self,
        w: &Weights,
        pages: &[P],
    ) -> Result<()> {
        let count = pages.len() as u64;
        if count == 0 {
            return Ok(());
        }
        let next_pages = self.pages.checked_add(count).ok_or(Error::Limit)?;
        if next_pages > self.capacity {
            return Err(Error::Limit);
        }
        let rows = self.capacity * 8;
        let cap = usize::try_from(self.capacity)?;
        let full_upload = self.pages == 0 && count == self.capacity;
        let cbytes = usize::try_from(CENTROID_BYTES)?;
        let ivf_plane_u64 = 288
            + if self.cfg.use_centroids {
                CENTROID_BYTES
            } else {
                0
            };
        let ivf_plane = usize::try_from(ivf_plane_u64)?;
        let rows_u = usize::try_from(rows)?;
        for (slot, buf) in self.data.iter().enumerate() {
            let Some(b) = buf else { continue };
            let layer = LayerSlot(u8::try_from(slot)?);
            let leader = self.cfg.leader_mode.leader(layer) == Some(layer);
            if full_upload {
                let mut plane = vec![0u8; usize::try_from(b.extent_bytes.0)?];
                for head in 0..8usize {
                    let stream = slot * 8 + head;
                    for (p, page) in pages.iter().enumerate() {
                        let idx = head * cap + p;
                        match &page.as_ref().streams[stream] {
                            Some(StreamCard::FollowerMeans(means)) if !leader => {
                                assert!(self.cfg.use_centroids);
                                plane[idx * cbytes..(idx + 1) * cbytes].copy_from_slice(means);
                            }
                            Some(StreamCard::Leader(card)) if leader => {
                                plane[idx * 256..(idx + 1) * 256].copy_from_slice(&card.codes);
                                let s_off = rows_u * 256 + idx * 32;
                                plane[s_off..s_off + 32].copy_from_slice(&card.scales);
                                if self.cfg.use_centroids {
                                    let m_off = rows_u * 288 + idx * cbytes;
                                    plane[m_off..m_off + cbytes].copy_from_slice(&card.means);
                                }
                                if self.cfg.ivf_clusters.is_some() {
                                    let pts = card.points.as_deref().ok_or(Error::Corrupt)?;
                                    let labels = self.training[slot][head].add(pts)?;
                                    let l_off = rows_u * ivf_plane + idx * 16;
                                    plane[l_off..l_off + 16].copy_from_slice(&labels);
                                }
                            }
                            _ => return Err(Error::Corrupt),
                        }
                    }
                }
                w.gpu.write_shared(&b.handle, Bytes(0), &plane)?;
                continue;
            }
            let n = pages.len();
            let write = |at, data: &[u8]| w.gpu.write_shared(&b.handle, Bytes(at), data);
            for head in 0..8usize {
                let stream = slot * 8 + head;
                let base_idx = head as u64 * self.capacity + self.pages;
                if !leader {
                    assert!(self.cfg.use_centroids);
                    let mut means_buf = Vec::with_capacity(n * cbytes);
                    for page in pages {
                        let Some(StreamCard::FollowerMeans(means)) = &page.as_ref().streams[stream]
                        else {
                            return Err(Error::Corrupt);
                        };
                        means_buf.extend_from_slice(means);
                    }
                    write(base_idx * CENTROID_BYTES, &means_buf)?;
                    continue;
                }
                let mut codes_buf = Vec::with_capacity(n * 256);
                let mut scales_buf = Vec::with_capacity(n * 32);
                let mut means_buf = if self.cfg.use_centroids {
                    Vec::with_capacity(n * cbytes)
                } else {
                    Vec::new()
                };
                let mut labels_buf = if self.cfg.ivf_clusters.is_some() {
                    Vec::with_capacity(n * 16)
                } else {
                    Vec::new()
                };
                for page in pages {
                    let Some(StreamCard::Leader(card)) = &page.as_ref().streams[stream] else {
                        return Err(Error::Corrupt);
                    };
                    codes_buf.extend_from_slice(&card.codes);
                    scales_buf.extend_from_slice(&card.scales);
                    if self.cfg.use_centroids {
                        means_buf.extend_from_slice(&card.means);
                    }
                    if self.cfg.ivf_clusters.is_some() {
                        let pts = card.points.as_deref().ok_or(Error::Corrupt)?;
                        let labels = self.training[slot][head].add(pts)?;
                        labels_buf.extend_from_slice(&labels);
                    }
                }
                write(base_idx * 256, &codes_buf)?;
                write(rows * 256 + base_idx * 32, &scales_buf)?;
                if self.cfg.use_centroids {
                    write(rows * 288 + base_idx * CENTROID_BYTES, &means_buf)?;
                }
                if self.cfg.ivf_clusters.is_some() {
                    write(rows * ivf_plane_u64 + base_idx * 16, &labels_buf)?;
                }
            }
        }
        self.pages = next_pages;
        assert!(self.pages <= self.capacity);
        assert!(self.pages > 0);
        Ok(())
    }
    pub fn append(&mut self, w: &Weights, mode: KvMode, bytes: &[u8]) -> Result<()> {
        if self.pages >= self.capacity {
            return Err(Error::Limit);
        }
        let card = PageCardData::compute(bytes, mode, self.cfg)?;
        self.append_batch(w, &[card])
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

    #[test]
    fn append_batch_matches_append_bit_for_bit() {
        #![allow(clippy::unwrap_used)]
        use crate::SparseLeaderMode;
        use major_metal_core::ports::*;
        use std::sync::{Arc, Mutex};

        struct MemFile(Vec<u8>);
        impl MappedFile for MemFile {
            fn len_bytes(&self) -> Bytes {
                Bytes(self.0.len() as u64)
            }
            fn as_slice(&self) -> &[u8] {
                &self.0
            }
            fn page_size_bytes(&self) -> u32 {
                4096
            }
        }
        #[derive(Default)]
        struct MemGpu;
        impl ComputeBackend for MemGpu {
            fn capability_tier(&self) -> MetalCapabilityTier {
                MetalCapabilityTier::Metal3Simdgroup
            }
            fn alloc_shared(&self, len: Bytes) -> std::result::Result<BufferHandle, BackendError> {
                Ok(BufferHandle(Arc::new(Mutex::new(vec![
                    0u8;
                    usize::try_from(
                        len.0
                    )
                    .unwrap()
                ]))))
            }
            fn read_shared(
                &self,
                h: &BufferHandle,
                at: Bytes,
                dst: &mut [u8],
            ) -> std::result::Result<(), BackendError> {
                let buf =
                    h.0.downcast_ref::<Mutex<Vec<u8>>>()
                        .unwrap()
                        .lock()
                        .unwrap();
                let r = at
                    .range(Bytes(dst.len() as u64), Bytes(buf.len() as u64))
                    .map_err(|_| BackendError::Bounds)?;
                dst.copy_from_slice(&buf[r]);
                Ok(())
            }
            fn write_shared(
                &self,
                h: &BufferHandle,
                at: Bytes,
                src: &[u8],
            ) -> std::result::Result<(), BackendError> {
                let mut buf =
                    h.0.downcast_ref::<Mutex<Vec<u8>>>()
                        .unwrap()
                        .lock()
                        .unwrap();
                let r = at
                    .range(Bytes(src.len() as u64), Bytes(buf.len() as u64))
                    .map_err(|_| BackendError::Bounds)?;
                buf[r].copy_from_slice(src);
                Ok(())
            }
            fn wrap_mmap_nocopy(
                &self,
                _: Arc<dyn MappedFile>,
            ) -> std::result::Result<BufferHandle, BackendError> {
                self.alloc_shared(Bytes(16))
            }
            fn begin_command_batch(&self) -> std::result::Result<CommandBatchId, BackendError> {
                Err(BackendError::Command)
            }
            fn encode_dispatch(
                &self,
                _: CommandBatchId,
                _: &KernelDispatchPlan,
                _: &[BufferBinding],
            ) -> std::result::Result<(), BackendError> {
                Err(BackendError::Command)
            }
            fn encode_barrier(&self, _: CommandBatchId) -> std::result::Result<(), BackendError> {
                Err(BackendError::Command)
            }
            fn commit_async(&self, _: CommandBatchId) -> std::result::Result<(), BackendError> {
                Err(BackendError::Command)
            }
            fn wait_batch(
                &self,
                _: CommandBatchId,
            ) -> std::result::Result<Milliseconds, BackendError> {
                Err(BackendError::Command)
            }
            fn commit_and_wait(
                &self,
                _: CommandBatchId,
            ) -> std::result::Result<Milliseconds, BackendError> {
                Err(BackendError::Command)
            }
            fn discard_uncommitted(
                &self,
                _: CommandBatchId,
            ) -> std::result::Result<(), BackendError> {
                Err(BackendError::Command)
            }
        }

        let gpu = Arc::new(MemGpu);
        let file = Arc::new(MemFile(vec![b'a'; 16]));
        let mut directory = major_metal_format::Directory::new();
        directory.insert(
            "t".into(),
            major_metal_format::Tensor {
                tag: 0,
                dims: vec![4],
                offset: 0,
                length: 16,
            },
        );
        let gguf = major_metal_format::Gguf {
            manifest: ModelManifest {
                id: ModelId::generate(&SystemIds),
                file_path: "mem".into(),
                file_size_bytes: Bytes(16),
                weight_family: WeightFamily::BlockQuant,
                bits_per_weight: 4.0,
                trellis_tensors: Default::default(),
                quant_tensors: Default::default(),
            },
            tokenizer: TokenizerData {
                vocab: TokenizerVocab {
                    id: TokenizerId::generate(&SystemIds),
                    vocab_size: 1,
                    bos_token_id: 0,
                    eos_token_id: 0,
                    eot_token_id: 0,
                    think_start_token_id: 0,
                    think_end_token_id: 0,
                    merge_count: 0,
                },
                tokens: vec![std::str::from_utf8(file.as_slice()).unwrap()],
                merges: vec![],
            },
            directory,
            layers: std::array::from_fn(|_| Default::default()),
        };
        let w = Weights::bind(gpu.clone(), file.clone(), gguf).unwrap();
        let cfg = SparseIndexConfig {
            enabled: true,
            leader_mode: SparseLeaderMode::CrossPass4,
            use_centroids: true,
            ivf_clusters: Some(8),
            ivf_nprobe: Some(2),
            ..Default::default()
        };
        let mut seq = Cards::new(&w, cfg, 3).unwrap();
        let mut batched = Cards::new(&w, cfg, 3).unwrap();
        let mut precomputed = Vec::new();
        for p in 0..3u8 {
            let mut page = vec![0u8; 128 * 128 * 128];
            for (i, b) in page.iter_mut().enumerate() {
                *b = u8::try_from((i.wrapping_mul(17) + usize::from(p) * 31) % 251).unwrap();
            }
            seq.append(&w, KvMode::Kv8, &page).unwrap();
            precomputed.push(Arc::new(
                PageCardData::compute(&page, KvMode::Kv8, cfg).unwrap(),
            ));
        }
        batched.append_batch(&w, &precomputed).unwrap();
        assert_eq!(seq.pages, batched.pages);
        for slot in 0..8 {
            let a = seq.data[slot].as_ref().unwrap();
            let b = batched.data[slot].as_ref().unwrap();
            assert_eq!(a.extent_bytes, b.extent_bytes);
            let mut ba = vec![0u8; usize::try_from(a.extent_bytes.0).unwrap()];
            let mut bb = vec![0u8; usize::try_from(b.extent_bytes.0).unwrap()];
            gpu.read_shared(&a.handle, Bytes(0), &mut ba).unwrap();
            gpu.read_shared(&b.handle, Bytes(0), &mut bb).unwrap();
            assert_eq!(ba, bb);
            assert_eq!(seq.training[slot].len(), batched.training[slot].len());
            for (ea, eb) in seq.training[slot].iter().zip(&batched.training[slot]) {
                let (mut ca, mut cb) = (Vec::new(), Vec::new());
                ea.encode(&mut ca);
                eb.encode(&mut cb);
                assert_eq!(ca, cb);
            }
        }
    }
}
