//! GPU page planning, bounded staging and attention over an ordered active set.
use crate::{
    cards::Cards,
    kv_cache::{B, allocate, region},
    sparse::Selection,
    *,
};
use major_metal_core::{abi::Args, limits::*, ports::SpillFile, *};
use std::sync::{Arc, Mutex, atomic::Ordering};
const HIT: u32 = 1 << 31;

#[derive(Default, Debug, Clone, Copy)]
pub struct SlabCacheStats {
    pub decode_slab_hits: u64,
    pub decode_slab_misses: u64,
    pub decode_hit_ratio: f64,
    pub prefill_hit_ratio: f64,
    pub fault_bytes_per_token: Bytes,
    pub active_kv_and_index_bytes: Bytes,
    pub nvme_cache_misses: u64,
}
#[derive(Default)]
struct Meter {
    hits: [u64; 2],
    misses: [u64; 2],
    pending: Vec<(bool, Args, B)>,
    steps: u64,
}
impl Meter {
    fn record(&mut self, words: &[[u8; 8]], a: Args, prefill: bool) -> Result<()> {
        let idx = usize::from(prefill);
        for pair in words {
            let (page, line) = pair
                .as_chunks::<4>()
                .0
                .split_first()
                .ok_or(Error::Corrupt)?;
            if u64::from(u32::from_le_bytes(*page)) * 128 >= a.offset {
                continue;
            }
            let entry = u32::from_le_bytes(line[0]);
            if entry & !HIT >= a.height {
                return Err(Error::Corrupt);
            }
            if entry & HIT != 0 {
                self.hits[idx] += 1
            } else {
                self.misses[idx] += 1
            }
        }
        if !prefill && a.experts == 0 {
            self.steps += 1
        }
        assert!(idx < 2);
        assert_eq!(words.len(), 8 * a.width as usize);
        Ok(())
    }
}
fn table_bytes(cap: u32) -> u64 {
    u64::from(cap) * 8 * 8
}
fn slot_bytes(mode: KvMode, pages: u32, u3: bool) -> u64 {
    let row = mode.row_bytes();
    8 * 128
        * (u64::from(SLAB_RESERVED_PAGES) * 2 * row
            + u64::from(pages) * (row + if u3 { U3_ROW_BYTES } else { row }))
}
pub fn slab_reservation(
    device: &AppleSiliconDevice,
    cfg: &ChunkPoolConfig,
    mode: KvMode,
) -> Result<Bytes> {
    if !(SLAB_PAGES_MIN..=SLAB_PAGES_MAX).contains(&cfg.slab_pages.0) {
        return Err(Error::Limit);
    }
    if !cfg.paged_slab_enabled {
        return Ok(Bytes(0));
    }
    Layout::pool(cfg, mode).reserve(device)
}
#[derive(Clone, Copy)]
struct Layout {
    mode: KvMode,
    slab_pages: Pages,
    far_v_u3: bool,
    preload_chunks: bool,
}
impl Layout {
    fn pool(c: &ChunkPoolConfig, mode: KvMode) -> Self {
        Self {
            mode,
            slab_pages: c.slab_pages,
            far_v_u3: c.far_v_u3,
            preload_chunks: c.preload_chunks,
        }
    }
    fn spill(sparse: SparseIndexConfig) -> Result<Self> {
        sparse.validate()?;
        if !sparse.enabled {
            return Err(Error::InvalidConfig);
        }
        Ok(Self {
            mode: KvMode::Fp16,
            slab_pages: Pages(sparse.top_k_pages.max(SLAB_PAGES_MIN)),
            far_v_u3: false,
            preload_chunks: false,
        })
    }
    fn reserve(self, device: &AppleSiliconDevice) -> Result<Bytes> {
        let cfg = self;
        let mode = cfg.mode;
        let cap = cfg.slab_pages.0 + SLAB_RESERVED_PAGES;
        let tags = device.rounded(Bytes(table_bytes(cap)))?.0;
        let slot = device
            .rounded(Bytes(slot_bytes(mode, cfg.slab_pages.0, cfg.far_v_u3)))?
            .0;
        assert!(tags >= table_bytes(cap));
        assert!(slot > tags);
        Ok(Bytes(
            8 * (tags + slot)
                + if cfg.preload_chunks {
                    0
                } else {
                    POOL_STAGING_RING_BYTES
                },
        ))
    }
}
pub fn spill_reservation(device: &AppleSiliconDevice, sparse: SparseIndexConfig) -> Result<Bytes> {
    Layout::spill(sparse)?.reserve(device)
}
enum Backing {
    Pool(ActiveSet),
    Spill(Box<dyn SpillFile>, std::sync::atomic::AtomicU64),
}
pub(crate) struct Slab {
    backing: Backing,
    layout: Layout,
    slots: Vec<(B, B)>,
    source: B,
    meter: Mutex<Meter>,
    bytes: Bytes,
}
impl Slab {
    pub(crate) fn validate(&self) -> Result<()> {
        if let Backing::Pool(active) = &self.backing {
            active.validate()?
        }
        Ok(())
    }
    pub(crate) fn spill(&mut self, at: Bytes, page: &[u8]) -> Result<()> {
        let Backing::Spill(file, _) = &mut self.backing else {
            return Err(Error::InvalidConfig);
        };
        if page.len() as u64 != SPARSE_PAGE_TOKENS * 128 * self.layout.mode.row_bytes() {
            return Err(Error::Corrupt);
        }
        file.append(at, page)?;
        assert_eq!(file.len_bytes().0, at.0 + page.len() as u64);
        assert_eq!(self.layout.mode, KvMode::Fp16);
        Ok(())
    }
    pub(crate) fn rows(&self, first: u64, out: &mut [u8]) -> Result<()> {
        match &self.backing {
            Backing::Pool(active) => active.rows(first, out),
            Backing::Spill(file, misses) => {
                let offset = first
                    .checked_mul(128 * self.layout.mode.row_bytes())
                    .ok_or(Error::Limit)?;
                file.read_slice_uncached(Bytes(offset), out)?;
                misses.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        }
    }
    fn new(w: &Weights, backing: Backing, cfg: Layout, full: B, index: u64) -> Result<Self> {
        let row = cfg.mode;
        let tags = table_bytes(cfg.slab_pages.0 + SLAB_RESERVED_PAGES);
        let size = slot_bytes(row, cfg.slab_pages.0, cfg.far_v_u3);
        let mut slots = Vec::new();
        for _ in 0..GLOBAL_SLOTS {
            let t = allocate(w, tags)?;
            w.gpu
                .write_shared(&t.handle, Bytes(0), &vec![0; usize::try_from(tags)?])?;
            slots.push((allocate(w, size)?, t));
        }
        let source = if cfg.preload_chunks {
            full
        } else {
            allocate(w, POOL_STAGING_RING_BYTES)?
        };
        let bytes = Bytes(8 * (size + tags) + source.extent_bytes.0 + index);
        assert_eq!(slots.len(), 8);
        assert!(bytes.0 >= 8 * size);
        Ok(Self {
            backing,
            layout: cfg,
            slots,
            source,
            meter: Default::default(),
            bytes,
        })
    }
    fn plan(w: &Weights, b: &B, a: Args) -> Result<Vec<[u8; 8]>> {
        let mut bytes = vec![0; 64 * a.width as usize];
        w.gpu.read_shared(&b.handle, b.offset_bytes, &mut bytes)?;
        assert!(bytes.len() as u64 <= b.extent_bytes.0);
        assert!(bytes.len().is_multiple_of(8));
        Ok(bytes.as_chunks::<8>().0.to_vec())
    }
    pub(crate) fn collect(&self, w: &Weights) -> Result<()> {
        let mut m = self.meter.lock().map_err(|_| Error::Busy)?;
        for (prefill, a, b) in std::mem::take(&mut m.pending) {
            m.record(&Self::plan(w, &b, a)?, a, prefill)?;
        }
        Ok(())
    }
    fn stats(&self, w: &Weights) -> Result<SlabCacheStats> {
        self.collect(w)?;
        let m = self.meter.lock().map_err(|_| Error::Busy)?;
        let ratio = |i: usize| m.hits[i] as f64 / (m.hits[i] + m.misses[i]).max(1) as f64;
        let fault = m.misses[0] * 2 * 128 * self.layout.mode.row_bytes() / m.steps.max(1);
        assert!(ratio(0) <= 1.);
        assert!(ratio(1) <= 1.);
        Ok(SlabCacheStats {
            decode_slab_hits: m.hits[0],
            decode_slab_misses: m.misses[0],
            decode_hit_ratio: ratio(0),
            prefill_hit_ratio: ratio(1),
            fault_bytes_per_token: Bytes(fault),
            active_kv_and_index_bytes: self.bytes,
            nvme_cache_misses: match &self.backing {
                Backing::Pool(active) => active.misses.load(Ordering::Relaxed),
                Backing::Spill(_, misses) => misses.load(Ordering::Relaxed),
            },
        })
    }
    pub(crate) fn attend(
        &self,
        c: &mut Commands<'_>,
        kv: Args,
        input: [B; 5],
        cache: &B,
        selected: Option<Selection>,
        prefill: bool,
    ) -> Result<B> {
        let [q, r, bias, sink, fallback] = input;
        let (ids, n, bg, flags) = if let Some(p) = selected {
            (p.ids, p.height, p.background, 1)
        } else {
            (
                fallback.clone(),
                u32::try_from((kv.offset + kv.length).div_ceil(128))?,
                None,
                0,
            )
        };
        let cfg = self.layout;
        let (slab, tags) = &self.slots[kv.experts as usize];
        let a = Args {
            batch: 1,
            width: n,
            height: cfg.slab_pages.0 + SLAB_RESERVED_PAGES,
            tag: kv.tag,
            experts: kv.experts,
            offset: kv.offset,
            length: kv.offset + kv.length,
            flags: flags + 2 * u32::from(cfg.far_v_u3) + 4 * u32::from(bg.is_some()),
            ..Default::default()
        };
        let plan = c.op("k_slab_plan", a, &[ids, tags.clone()])?;
        if cfg.preload_chunks {
            c.encode_into(
                "k_slab_gather_wht4",
                a,
                &[plan.clone(), self.source.clone()],
                slab.clone(),
            )?;
            self.meter
                .lock()
                .map_err(|_| Error::Busy)?
                .pending
                .push((prefill, a, plan.clone()));
        } else {
            self.faults(c, a, &plan, slab, prefill)?;
        }
        c.copy(
            &region(&plan, 64 * u64::from(n), tags.extent_bytes.0)?,
            tags.clone(),
        )?;
        c.op(
            "k_attn_sparse_paged",
            a,
            &[
                q,
                r,
                bias,
                sink,
                cache.clone(),
                plan,
                slab.clone(),
                bg.unwrap_or(fallback),
            ],
        )
    }
    fn faults(
        &self,
        c: &mut Commands<'_>,
        a: Args,
        plan: &B,
        slab: &B,
        prefill: bool,
    ) -> Result<()> {
        c.checkpoint()?;
        let words = Self::plan(c.model, plan, a)?;
        self.meter
            .lock()
            .map_err(|_| Error::Busy)?
            .record(&words, a, prefill)?;
        let stride = 2 * 128 * u64::from(a.tag) * u64::from(a.width);
        let group = usize::try_from((POOL_STAGING_RING_BYTES / stride).min(8))?;
        if group == 0 {
            return Err(Error::Limit);
        }
        for start in (0..8).step_by(group) {
            let n = (8 - start).min(group);
            let mut missing = std::collections::BTreeMap::<u32, Vec<(usize, usize)>>::new();
            for head in 0..n {
                for i in 0..a.width as usize {
                    let pair = words[(head + start) * a.width as usize + i];
                    let pair = pair.as_chunks::<4>().0;
                    let line = u32::from_le_bytes(pair[1]);
                    if line & HIT == 0 {
                        missing
                            .entry(u32::from_le_bytes(pair[0]))
                            .or_default()
                            .push((head, i));
                    }
                }
            }
            if missing.is_empty() {
                continue;
            }
            self.stage(c.model, a, start, n, missing)?;
            let upload = Args {
                param: [u32::try_from(n)?, u32::try_from(start)?, 0, 0],
                ..a
            };
            c.encode_into(
                "k_slab_gather_wht4",
                upload,
                &[plan.clone(), self.source.clone()],
                slab.clone(),
            )?;
            // This staging slice must no longer be visible to a kernel before the next write.
            c.checkpoint()?;
        }
        Ok(())
    }
    fn stage(
        &self,
        w: &Weights,
        a: Args,
        start: usize,
        n: usize,
        missing: std::collections::BTreeMap<u32, Vec<(usize, usize)>>,
    ) -> Result<()> {
        let row = a.tag as usize;
        let stride = 128 * row;
        let mut scratch = vec![0; 128 * stride];
        let mut staged = vec![0; n * a.width as usize * 256 * row];
        for (page, positions) in missing {
            let first = u64::from(page) * 128;
            if first >= a.offset {
                return Err(Error::Corrupt);
            }
            let count = usize::try_from((a.offset - first).min(128))?;
            self.rows(first, &mut scratch[..count * stride])?;
            for (head, i) in positions {
                let src = (a.experts as usize * 16 + start + head) * row;
                let dst = (head * a.width as usize + i) * 256 * row;
                for t in 0..count {
                    for j in 0..2 {
                        let from = src + t * stride + j * 8 * row;
                        let to = dst + (2 * t + j) * row;
                        staged[to..to + row].copy_from_slice(&scratch[from..from + row]);
                    }
                }
            }
        }
        assert!(staged.len() as u64 <= POOL_STAGING_RING_BYTES);
        assert!(start + n <= 8);
        Ok(w.gpu.write_shared(&self.source.handle, Bytes(0), &staged)?)
    }
}
impl ActiveSet {
    /// Keep the admitted active-token ceiling in force for later lane continuations.
    pub(crate) fn mount_config(&self, mut config: KvCacheConfig) -> Result<KvCacheConfig> {
        config.validate()?;
        let cap = self.pool.config.max_active_tokens;
        config.max_context_tokens = config.max_context_tokens.min(cap);
        if config.kv_disk_spill || config.kv_mode != self.pool.mode {
            return Err(Error::InvalidConfig);
        }
        if self.count >= config.max_context_tokens.0 {
            return Err(Error::Context);
        }
        assert!(config.max_context_tokens <= cap);
        assert!(config.max_context_tokens.0 > self.count);
        Ok(config)
    }
    /// Index the concatenated logical stream once. A cold prefix retains only
    /// cards, boundary state and the bounded per-slot slab.
    pub fn mount(self, w: &Weights, config: KvCacheConfig) -> Result<KvCache> {
        let config = self.mount_config(config)?;
        self.validate()?;
        let mode = self.pool.mode;
        if w.fingerprint() != self.pool.source {
            return Err(Error::Provenance);
        }
        let cfg = &self.pool.config;
        let stride = 128 * mode.row_bytes();
        let resident = !cfg.paged_slab_enabled || cfg.preload_chunks;
        let full = allocate(w, if resident { self.count * stride } else { 4 })?;
        let npages = if self.pool.sparse.enabled {
            self.count / 128
        } else {
            0
        };
        let mut cards = Cards::new(w, self.pool.sparse, npages)?;
        let mut rem = Vec::new();
        for i in (0..self.count).step_by(128) {
            let mut page = vec![0; usize::try_from((self.count - i).min(128) * stride)?];
            self.rows(i, &mut page)?;
            if resident {
                w.gpu.write_shared(&full.handle, Bytes(i * stride), &page)?
            }
            if i + 128 <= self.count {
                if self.pool.sparse.enabled {
                    cards.append(w, mode, &page)?
                }
            } else {
                rem = page
            }
        }
        let (swa_bytes, history) = self.tail()?;
        let swa = allocate(w, (swa_bytes.len() as u64).max(4))?;
        if !swa_bytes.is_empty() {
            w.gpu.write_shared(&swa.handle, Bytes(0), &swa_bytes)?
        }
        let index = cards
            .data
            .iter()
            .flatten()
            .try_fold(swa.extent_bytes.0, |n, card| {
                n.checked_add(card.extent_bytes.0).ok_or(Error::Limit)
            })?;
        let p = SharedPrefix {
            full: full.clone(),
            swa,
            count: self.count,
            tail: swa_bytes.len() as u64 / (5 * stride),
            history: history.into(),
            mode,
            owner: w.manifest.id,
        };
        let mut kv = KvCache::new(w, config)?;
        kv.attach(w, &p)?;
        if self.pool.sparse.enabled {
            let front = PrefixCards {
                inner: Arc::new(cards),
                rem: rem.into(),
                owner: p.owner,
                instance: p.full.handle.clone(),
            };
            kv.enable_sparse(w, self.pool.sparse, Some(front))?;
        }
        if cfg.paged_slab_enabled {
            let layout = Layout::pool(cfg, mode);
            kv.slab = Some(Slab::new(w, Backing::Pool(self), layout, full, index)?)
        }
        Ok(kv)
    }
}
impl KvCache {
    /// Completed FP16 pages move to a lane-private file. Local pages and
    /// sparse far pages are faulted through the same slab as cold cartridges.
    pub fn with_spill(
        w: &Weights,
        config: KvCacheConfig,
        sparse: SparseIndexConfig,
        file: Box<dyn SpillFile>,
    ) -> Result<Self> {
        if !config.kv_disk_spill || file.len_bytes() != Bytes(0) {
            return Err(Error::InvalidConfig);
        }
        let layout = Layout::spill(sparse)?;
        let mut kv = Self::allocate_cache(w, config)?;
        kv.enable_sparse(w, sparse, None)?;
        let backing = Backing::Spill(file, Default::default());
        kv.slab = Some(Slab::new(w, backing, layout, kv.full.clone(), 0)?);
        assert!(kv.sparse.is_some());
        assert_eq!(config.kv_mode, KvMode::Fp16);
        Ok(kv)
    }
    pub fn slab_stats(&self, model: &Weights) -> Result<Option<SlabCacheStats>> {
        self.slab.as_ref().map(|s| s.stats(model)).transpose()
    }
}
