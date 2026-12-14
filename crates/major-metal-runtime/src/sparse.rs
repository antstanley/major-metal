use crate::{cards::Cards, kv_cache::B, *};
use major_metal_core::{abi::Args, limits::*, *};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseIndexConfig {
    pub enabled: bool,
    pub top_k_pages: u32,
    pub leader_mode: SparseLeaderMode,
    pub use_centroids: bool,
    pub ivf_clusters: Option<u32>,
    pub ivf_nprobe: Option<u32>,
}
impl Default for SparseIndexConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            top_k_pages: SPARSE_TOP_K_PAGES_DEFAULT,
            leader_mode: Default::default(),
            use_centroids: false,
            ivf_clusters: None,
            ivf_nprobe: None,
        }
    }
}
impl SparseIndexConfig {
    pub const PAGE_TOKENS: u64 = SPARSE_PAGE_TOKENS;
    pub const LOCAL_WINDOW_TOKENS: u64 = KV_SWA_WINDOW_TOKENS;
    pub const PIN_HEADER_PAGES: u32 = SPARSE_PIN_HEADER_PAGES;
    pub fn validate(self) -> Result<()> {
        if !(1..=SPARSE_TOP_K_PAGES_MAX).contains(&self.top_k_pages) {
            return Err(Error::InvalidConfig);
        }
        match (self.ivf_clusters, self.ivf_nprobe) {
            (None, None) => {}
            (Some(k), Some(p))
                if self.enabled
                    && (1..=EMEANS_CLUSTERS_MAX).contains(&k)
                    && (1..=k.min(EMEANS_NPROBE_MAX)).contains(&p) => {}
            _ => return Err(Error::InvalidConfig),
        }
        assert_eq!(self.ivf_clusters.is_some(), self.ivf_nprobe.is_some());
        assert!(self.top_k_pages > 0);
        Ok(())
    }
    pub(crate) fn bytes_per_stream(self, leader: bool) -> u64 {
        if leader {
            card_bytes(self.use_centroids, self.ivf_clusters.is_some())
        } else if self.use_centroids {
            CENTROID_BYTES
        } else {
            0
        }
    }
    pub fn reservations(
        self,
        device: &AppleSiliconDevice,
        context: Tokens,
        prefix: Tokens,
        lanes: u8,
    ) -> Result<(Bytes, Bytes)> {
        self.validate()?;
        if prefix > context
            || context.0 > CONTEXT_TOKENS_MAX
            || !(1..=BATCH_LANES_MAX).contains(&lanes)
        {
            return Err(Error::Context);
        }
        if !self.enabled {
            return Ok((Bytes(0), Bytes(0)));
        }
        let front = prefix.0 / 128;
        let local = context.0 / 128 - front;
        let stride = self.bytes_per_stream(true) * 8;
        let n = u64::from(lanes);
        let leaders = if self.leader_mode == SparseLeaderMode::Full8 {
            8
        } else {
            4
        };
        let centers = device
            .rounded(Bytes(u64::from(self.ivf_clusters.unwrap_or(0)) * 4096))?
            .0;
        let planes = |stride| -> Result<u64> {
            Ok(device.rounded(Bytes(front * stride))?.0
                + n * device.rounded(Bytes(local * stride))?.0)
        };
        let gpu = leaders * n * centers
            + leaders * planes(stride)?
            + (8 - leaders) * planes(self.bytes_per_stream(false) * 8)?;
        let host =
            (n + 1) * (leaders * 8 * u64::from(self.ivf_clusters.unwrap_or(0)) * 1024 + 8 * MIB);
        assert!(gpu >= leaders * stride * (front + local));
        assert!(host > 0);
        Ok((Bytes(gpu), Bytes(host)))
    }
}

#[derive(Clone)]
pub struct PrefixCards {
    pub(crate) inner: Arc<Cards>,
    pub(crate) rem: Arc<[u8]>,
    pub(crate) owner: ModelId,
    pub(crate) instance: major_metal_core::ports::BufferHandle,
}
impl PrefixCards {
    pub fn build(w: &Weights, p: &SharedPrefix, cfg: SparseIndexConfig) -> Result<Self> {
        let mut cards = Cards::new(w, cfg, p.count / 128)?;
        let stride = 128 * p.mode.row_bytes();
        let mut page = vec![0; usize::try_from(128 * stride)?];
        for i in 0..cards.capacity {
            w.gpu.read_shared(
                &p.full.handle,
                Bytes(p.full.offset_bytes.0 + i * 128 * stride),
                &mut page,
            )?;
            cards.append(w, p.mode, &page)?;
        }
        page.truncate(usize::try_from((p.count % 128) * stride)?);
        if !page.is_empty() {
            let offset = p.full.offset_bytes.0 + cards.pages * 128 * stride;
            w.gpu
                .read_shared(&p.full.handle, Bytes(offset), &mut page)?;
        }
        assert_eq!(cards.capacity, cards.pages);
        assert!(cards.pages * 128 <= p.count);
        Ok(Self {
            inner: Arc::new(cards),
            rem: page.into(),
            owner: p.owner,
            instance: p.full.handle.clone(),
        })
    }
}
pub(crate) struct Sparse {
    cfg: SparseIndexConfig,
    prefix: Option<PrefixCards>,
    tail: Cards,
    centers: [Option<B>; 8],
}
impl KvCache {
    pub fn enable_sparse(
        &mut self,
        w: &Weights,
        cfg: SparseIndexConfig,
        prefix: Option<PrefixCards>,
    ) -> Result<()> {
        cfg.validate()?;
        if !cfg.enabled
            || !self.tokens.is_empty()
            || self.sparse.is_some()
            || self.prefix.is_some() != prefix.is_some()
        {
            return Err(Error::InvalidConfig);
        }
        let mut tail = Cards::new(
            w,
            cfg,
            self.config.max_context_tokens.0 / 128 - self.len() / 128,
        )?;
        if let Some(p) = &prefix {
            if !self
                .prefix
                .as_ref()
                .is_some_and(|x| Arc::ptr_eq(&x.full.handle.0, &p.instance.0))
                || p.owner != w.manifest.id
                || p.inner.pages != self.len() / 128
                || p.inner.cfg != cfg
            {
                return Err(Error::Provenance);
            }
            tail.training.clone_from(&p.inner.training);
        }
        let mut index = Sparse {
            cfg,
            prefix,
            tail,
            centers: Default::default(),
        };
        index.refresh(w)?;
        self.sparse = Some(index);
        assert!(self.tokens.is_empty());
        assert!(self.sparse.is_some());
        Ok(())
    }
    pub(crate) fn index_completed(&mut self, w: &Weights) -> Result<()> {
        let count = self.len();
        let Some(index) = &mut self.sparse else {
            return Ok(());
        };
        let pages = index.prefix.as_ref().map_or(0, |p| p.inner.pages);
        if count / 128 == pages + index.tail.pages {
            return Ok(());
        }
        let stride = 128 * self.config.kv_mode.row_bytes();
        let mut page = vec![0; usize::try_from(128 * stride)?];
        let mut start = 0;
        let mut offset = 0;
        if let Some(front) = &index.prefix {
            if index.tail.pages == 0 {
                start = front.rem.len();
                page[..start].copy_from_slice(&front.rem)
            } else {
                offset = front.rem.len() as u64
            }
        }
        let at = index.tail.pages * 128 * stride - offset;
        w.gpu.read_shared(
            &self.full.handle,
            Bytes(if self.config.kv_disk_spill { 0 } else { at }),
            &mut page[start..],
        )?;
        if self.config.kv_disk_spill {
            self.slab
                .as_mut()
                .ok_or(Error::Missing)?
                .spill(Bytes(at), &page)?;
        }
        index.tail.append(w, self.config.kv_mode, &page)?;
        index.refresh(w)?;
        assert_eq!(pages + index.tail.pages, count / 128);
        assert!(start < page.len());
        Ok(())
    }
}

pub(crate) struct Selection {
    pub ids: B,
    pub height: u32,
    pub background: Option<B>,
}
impl Sparse {
    // Each completed page initializes eight centers until K is reached. Zero-filled
    // capacity must never outrank a trained centroid with a negative dot product.
    fn trained(&self) -> Result<u32> {
        let prefix = self.prefix.as_ref().map_or(0, |p| p.inner.pages);
        let points = u32::try_from((prefix + self.tail.pages) * 8)?;
        let clusters = points.min(self.cfg.ivf_clusters.unwrap_or(0));
        assert!(clusters <= EMEANS_CLUSTERS_MAX);
        assert!(clusters <= points);
        Ok(clusters)
    }
    fn refresh(&mut self, w: &Weights) -> Result<()> {
        let Some(k) = self.cfg.ivf_clusters else {
            return Ok(());
        };
        let trained = self.trained()?;
        if trained == 0 {
            return Ok(());
        }
        let size = u64::from(k) * 4096;
        for (slot, streams) in self.tail.training.iter().enumerate() {
            if streams.is_empty() {
                continue;
            }
            let mut encoded = Vec::with_capacity(usize::try_from(size)?);
            for e in streams {
                e.encode(&mut encoded)
            }
            if self.centers[slot].is_none() {
                self.centers[slot] = Some(crate::kv_cache::allocate(w, size)?)
            }
            let buf = self.centers[slot].as_ref().ok_or(Error::Missing)?;
            assert_eq!(u64::from(trained) * 4096, encoded.len() as u64);
            assert!(buf.extent_bytes.0 >= encoded.len() as u64);
            assert_eq!(streams.len(), 8);
            w.gpu.write_shared(&buf.handle, Bytes(0), &encoded)?;
        }
        Ok(())
    }
    fn args(&self, count: u64) -> Result<Option<Args>> {
        let end = count.saturating_sub(KV_SWA_WINDOW_TOKENS) / SPARSE_PAGE_TOKENS;
        let k = self.cfg.top_k_pages;
        if end <= u64::from(k + SPARSE_PIN_HEADER_PAGES) {
            return Ok(None);
        }
        let prefix = self.prefix.as_ref().map_or(0, |p| p.inner.pages);
        if prefix + self.tail.pages < end {
            return Err(Error::Context);
        }
        let height = u32::try_from(count.div_ceil(128) - end)? + k + 2;
        let clusters = self.trained()?;
        assert!(height <= k + 11);
        assert!(end <= 8192);
        Ok(Some(Args {
            width: u32::try_from(end)?,
            height,
            batch: 1,
            experts: k,
            parts: u32::try_from(prefix)?,
            block: u32::try_from(self.tail.capacity)?,
            length: count,
            flags: u32::from(self.cfg.use_centroids),
            param: [
                clusters,
                self.cfg.ivf_nprobe.unwrap_or(0).min(clusters),
                0,
                0,
            ],
            ..Default::default()
        }))
    }
    fn pick(
        &self,
        c: &mut Commands<'_>,
        args: Args,
        slot: usize,
        q: &B,
        front: &B,
        tail: &B,
    ) -> Result<B> {
        let mask = if self.cfg.ivf_clusters.is_some() {
            let data = self.centers[slot].clone().ok_or(Error::Missing)?;
            c.op("k_emeans_ivf", args, &[q.clone(), data])?
        } else {
            q.clone()
        };
        let scores = c.op(
            "k_sparse_score_pages",
            args,
            &[q.clone(), front.clone(), tail.clone(), mask],
        )?;
        let partial = c.op("k_sparse_split", args, &[scores])?;
        c.op("k_sparse_top", args, &[partial])
    }
    pub(crate) fn select(
        &self,
        c: &mut Commands<'_>,
        count: u64,
        l: Layer,
        q: &B,
        sink: &B,
    ) -> Result<Option<Selection>> {
        let Some(args) = self.args(count)? else {
            return Ok(None);
        };
        let leader = self
            .cfg
            .leader_mode
            .leader(l.slot)
            .ok_or(Error::InvalidConfig)?;
        let slot = usize::from(leader.0);
        let front = self
            .prefix
            .as_ref()
            .and_then(|p| p.inner.data[slot].as_ref())
            .unwrap_or(q);
        let tail = self.tail.data[slot].as_ref().unwrap_or(q);
        if leader == l.slot {
            c.selections[slot] = Some(self.pick(c, args, slot, q, front, tail)?);
        }
        let ids = c.selections[slot].clone().ok_or(Error::Missing)?;
        let background = if self.cfg.use_centroids {
            let front = match &self.prefix {
                Some(prefix) => prefix.inner.means(l.slot, q)?,
                None => q.clone(),
            };
            let tail = self.tail.means(l.slot, q)?;
            Some(c.op(
                "k_sparse_background",
                args,
                &[q.clone(), front, tail, ids.clone(), sink.clone()],
            )?)
        } else {
            None
        };
        assert!(l.global);
        assert_eq!(ids.extent_bytes.0, 32 * u64::from(args.height));
        Ok(Some(Selection {
            ids,
            height: args.height,
            background,
        }))
    }
}

#[test]
fn warmup_excludes_dormant_ivf_centers() {
    use crate::emeans::Emeans;
    let mut e = Emeans::new(128, 16).unwrap();
    let cfg = SparseIndexConfig {
        enabled: true,
        top_k_pages: 1,
        ivf_clusters: Some(128),
        ivf_nprobe: Some(128),
        ..Default::default()
    };
    let mut sparse = Sparse {
        cfg,
        prefix: None,
        centers: Default::default(),
        tail: Cards {
            cfg,
            capacity: 16,
            data: vec![],
            training: vec![],
            pages: 0,
        },
    };
    for pages in 1..=16 {
        sparse.tail.pages = pages;
        e.add(&[[-1.; 128]; 8]).unwrap();
        let mut centers = Vec::new();
        e.encode(&mut centers);
        assert_eq!(centers.len() as u64, pages * 8 * 512);
        if let Some(a) = sparse.args(pages * 128 + 1).unwrap() {
            assert_eq!(a.param[0], a.param[1]);
            let signature = a.signature("k_emeans_ivf").unwrap();
            assert_eq!(signature.bytes[2], 8 * centers.len() as u64);
        }
    }
}
