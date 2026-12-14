//! Verified readers and a bounded host LRU. Every lookup checks the original
//! file instance, even if all requested bytes are already in the RAM cache.
use crate::{ikv::*, irx::Chunk, *};
use major_metal_core::{limits::*, ports::*, *};
use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};
const BLOCK_BYTES: u64 = MIB;
const READERS_MAX: usize = 128;
#[derive(Debug, Clone)]
pub struct ChunkPoolConfig {
    pub ikv_dir: String,
    pub router_index_path: String,
    pub anchor_chunk_label: Option<String>,
    pub top_chunks: u32,
    pub max_active_tokens: Tokens,
    pub ram_budget_bytes: Bytes,
    pub paged_slab_enabled: bool,
    pub slab_pages: Pages,
    pub far_v_u3: bool,
    pub preload_chunks: bool,
}
impl ChunkPoolConfig {
    pub fn validate(&self, mode: KvMode, sparse: SparseIndexConfig) -> Result<()> {
        sparse.validate()?;
        if self.ikv_dir.trim().is_empty()
            || self.router_index_path.trim().is_empty()
            || self
                .anchor_chunk_label
                .as_ref()
                .is_some_and(|s| s.trim().is_empty())
            || !(1..=ROUTER_TOP_CHUNKS_MAX).contains(&self.top_chunks)
            || !(1..=CONTEXT_TOKENS_MAX).contains(&self.max_active_tokens.0)
            || !(SLAB_PAGES_MIN..=SLAB_PAGES_MAX).contains(&self.slab_pages.0)
            || self.paged_slab_enabled
                && (!sparse.enabled || self.slab_pages.0 < sparse.top_k_pages)
            || self.far_v_u3 && (!self.paged_slab_enabled || mode != KvMode::WhtKv4)
        {
            return Err(Error::InvalidConfig);
        }
        assert!(self.top_chunks < SLAB_ACTIVE_CHUNKS_MAX);
        assert!(self.max_active_tokens.0 > 0);
        Ok(())
    }
}
struct Loaded {
    reader: Box<dyn CartridgeReader>,
    layout: Ikv,
}
impl Loaded {
    fn verify(
        reader: Box<dyn CartridgeReader>,
        c: &Chunk,
        source: &[u8; 32],
        mode: KvMode,
    ) -> Result<Self> {
        let mut data = vec![0; usize::try_from(BLOCK_BYTES)?];
        reader.read_slice_uncached(Bytes(0), &mut data[..HEADER_SIZE])?;
        let size = reader.len_bytes();
        let mut verifier = IkvVerifier::start(&data[..HEADER_SIZE], size, source)?;
        for pos in (IKV_HEADER_BYTES..size.0).step_by(data.len()) {
            let slice = &mut data[..usize::try_from(BLOCK_BYTES.min(size.0 - pos))?];
            reader.read_slice_uncached(Bytes(pos), slice)?;
            verifier.update(slice)?;
        }
        let layout = verifier.finish(Some(c.digest))?;
        if layout.header().label != c.label || layout.header().kv_mode != mode {
            return Err(Error::Provenance);
        }
        assert_eq!(layout.file_size(), size);
        assert_eq!(layout.header().label, c.label);
        Ok(Self { layout, reader })
    }
    fn check(&self) -> Result<()> {
        Ok(self.reader.read_slice_uncached(Bytes(0), &mut [])?)
    }
}
struct Block {
    id: CartridgeId,
    pos: u64,
    bytes: Vec<u8>,
}
#[derive(Default)]
struct Inner {
    files: HashMap<String, Arc<Loaded>>,
    lru: VecDeque<Block>,
    used: u64,
}
impl Inner {
    fn evict(&mut self) {
        if let Some(b) = self.lru.pop_front() {
            assert!(self.used >= b.bytes.len() as u64);
            assert!(!b.bytes.is_empty());
            self.used -= b.bytes.len() as u64;
        }
    }
    fn forget(&mut self, id: CartridgeId) {
        self.lru.retain(|b| b.id != id);
        self.used = self.lru.iter().map(|x| x.bytes.len() as u64).sum();
        self.files.retain(|_, v| v.layout.header().id != id);
    }
    fn fetch(&mut self, f: &Loaded, pos: u64, budget: u64, misses: &AtomicU64) -> Result<()> {
        let id = f.layout.header().id;
        if let Some(i) = self.lru.iter().position(|b| b.id == id && b.pos == pos) {
            let block = self.lru.remove(i).ok_or(Error::Corrupt)?;
            self.lru.push_back(block);
            return Ok(());
        }
        let len = BLOCK_BYTES.min(f.reader.len_bytes().0 - pos);
        if len > budget {
            return Err(Error::Limit);
        }
        for _ in 0..self.lru.len() {
            if self.used <= budget - len {
                break;
            }
            self.evict();
        }
        let mut bytes = vec![0; usize::try_from(len)?];
        f.reader.read_slice_uncached(Bytes(pos), &mut bytes)?;
        misses.fetch_add(1, Ordering::Relaxed);
        self.lru.push_back(Block { id, pos, bytes });
        self.used += len;
        assert!(self.used <= budget);
        assert!(!self.lru.is_empty());
        Ok(())
    }
}
pub struct CartridgePool {
    pub config: ChunkPoolConfig,
    pub router: Router,
    store: Arc<dyn CartridgeStore>,
    inner: Mutex<Inner>,
    scoring: Mutex<()>,
    pub(crate) source: [u8; 32],
    pub(crate) mode: KvMode,
    pub(crate) sparse: SparseIndexConfig,
}
impl CartridgePool {
    pub fn new(
        config: ChunkPoolConfig,
        router: Router,
        store: Arc<dyn CartridgeStore>,
        source: [u8; 32],
        mode: KvMode,
        sparse: SparseIndexConfig,
    ) -> Result<Arc<Self>> {
        config.validate(mode, sparse)?;
        let anchor = config.anchor_chunk_label.as_deref();
        if anchor.is_some_and(|label| !router.chunks().iter().any(|c| c.label == label))
            || router.chunks().len() <= usize::from(anchor.is_some())
        {
            return Err(Error::Missing);
        }
        let pool = Arc::new(Self {
            config,
            router,
            store,
            source,
            mode,
            sparse,
            inner: Default::default(),
            scoring: Mutex::new(()),
        });
        if pool.config.preload_chunks {
            pool.preload()?
        }
        assert!(!pool.router.chunks().is_empty());
        assert!(pool.config.top_chunks > 0);
        Ok(pool)
    }
    fn preload(&self) -> Result<()> {
        let budget = self.config.ram_budget_bytes.0;
        if budget < BLOCK_BYTES {
            return Ok(());
        }
        let misses = AtomicU64::new(0);
        for chunk in self.router.chunks().iter().take(READERS_MAX) {
            let f = self.load(chunk)?;
            let mut inner = self.inner.lock().map_err(|_| Error::Busy)?;
            let step = usize::try_from(BLOCK_BYTES)?;
            for pos in (0..f.reader.len_bytes().0).step_by(step) {
                if budget - inner.used < BLOCK_BYTES {
                    return Ok(());
                }
                inner.fetch(&f, pos, budget, &misses)?;
            }
        }
        Ok(())
    }
    pub fn shed(&self) -> Result<Bytes> {
        let mut inner = self.inner.lock().map_err(|_| Error::Busy)?;
        let before = inner.used;
        inner.lru.clear();
        inner.used = 0;
        inner.files.retain(|_, v| Arc::strong_count(v) > 1);
        assert!(inner.lru.is_empty());
        assert!(before <= self.config.ram_budget_bytes.0);
        Ok(Bytes(before))
    }
    fn load(&self, c: &Chunk) -> Result<Arc<Loaded>> {
        let mut guard = self.inner.lock().map_err(|_| Error::Busy)?;
        if let Some(f) = guard.files.get(&c.file).cloned() {
            if f.check().is_ok() {
                return Ok(f);
            }
            guard.forget(f.layout.header().id);
        }
        if guard.files.len() >= READERS_MAX {
            let id = guard
                .files
                .values()
                .find(|v| Arc::strong_count(v) == 1)
                .ok_or(Error::Busy)?
                .layout
                .header()
                .id;
            guard.forget(id);
        }
        let reader = self.store.open(&c.file)?;
        let f = Arc::new(Loaded::verify(reader, c, &self.source, self.mode)?);
        guard.files.insert(c.file.clone(), f.clone());
        assert!(guard.files.len() <= READERS_MAX);
        assert!(Arc::strong_count(&f) >= 2);
        Ok(f)
    }
    fn read(&self, f: &Loaded, offset: u64, mut dst: &mut [u8], misses: &AtomicU64) -> Result<()> {
        let end = f.reader.len_bytes();
        Bytes(offset).range(Bytes(dst.len() as u64), end)?;
        let budget = self.config.ram_budget_bytes.0;
        if budget < BLOCK_BYTES {
            for (i, part) in dst
                .chunks_mut(usize::try_from(POOL_STAGING_RING_BYTES)?)
                .enumerate()
            {
                f.reader.read_slice_uncached(
                    Bytes(offset + i as u64 * POOL_STAGING_RING_BYTES),
                    part,
                )?;
                misses.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(());
        }
        let mut inner = self.inner.lock().map_err(|_| Error::Busy)?;
        if let Err(e) = f.check() {
            inner.forget(f.layout.header().id);
            return Err(e);
        }
        let mut at = offset;
        for _ in 0..=dst.len() as u64 / BLOCK_BYTES + 1 {
            if dst.is_empty() {
                break;
            }
            let base = at / BLOCK_BYTES * BLOCK_BYTES;
            inner.fetch(f, base, budget, misses)?;
            let b = inner.lru.back().ok_or(Error::Missing)?;
            let src = &b.bytes[usize::try_from(at - base)?..];
            let n = src.len().min(dst.len());
            dst[..n].copy_from_slice(&src[..n]);
            dst = &mut dst[n..];
            at += n as u64;
        }
        assert!(dst.is_empty());
        assert!(at <= end.0);
        f.check()
    }
    pub fn select(self: &Arc<Self>, query: &str, request: Tokens) -> Result<ActiveSet> {
        let anchor = self.config.anchor_chunk_label.as_deref();
        // Admission reserves a single postings workspace shared by all incoming requests.
        let route = {
            let _guard = self.scoring.lock().map_err(|_| Error::Busy)?;
            self.router.route(query, self.config.top_chunks, anchor)?
        };
        let mut entries = Vec::new();
        let mut count = 0u64;
        for label in anchor
            .into_iter()
            .chain(route.selected_chunks.iter().map(String::as_str))
        {
            let chunk = self
                .router
                .chunks()
                .iter()
                .find(|c| c.label == label)
                .ok_or(Error::Missing)?;
            let file = self.load(chunk)?;
            let start = count;
            count = count
                .checked_add(file.layout.header().n_tokens.0)
                .ok_or(Error::Limit)?;
            if count
                .checked_add(request.0)
                .is_none_or(|n| n > self.config.max_active_tokens.0)
            {
                return Err(Error::Context);
            }
            entries.push(Entry { start, file });
        }
        assert!(entries.len() <= 13);
        assert!(count > 0);
        Ok(ActiveSet {
            entries,
            count,
            route,
            pool: self.clone(),
            misses: AtomicU64::new(0),
        })
    }
}
struct Entry {
    start: u64,
    file: Arc<Loaded>,
}
pub struct ActiveSet {
    entries: Vec<Entry>,
    pub(crate) count: u64,
    pub route: RouteDecision,
    pub(crate) pool: Arc<CartridgePool>,
    pub(crate) misses: AtomicU64,
}
impl ActiveSet {
    pub fn prefix_tokens(&self) -> Tokens {
        Tokens(self.count)
    }
    pub(crate) fn validate(&self) -> Result<()> {
        for e in &self.entries {
            e.file.check()?
        }
        Ok(())
    }
    /// Copy a logical token interval even when a page straddles two chunks.
    pub(crate) fn rows(&self, first: u64, out: &mut [u8]) -> Result<()> {
        let stride = 128 * self.pool.mode.row_bytes();
        let n = out.len() as u64;
        if !n.is_multiple_of(stride) || first > self.count || n / stride > self.count - first {
            return Err(Error::Context);
        }
        let end = first + n / stride;
        let mut written = 0;
        for e in &self.entries {
            let h = e.file.layout.header();
            let start = first.max(e.start);
            let stop = end.min(e.start + h.n_tokens.0);
            if start >= stop {
                continue;
            }
            let offset = h.kv_full_off.0 + (start - e.start) * stride;
            let len = usize::try_from((stop - start) * stride)?;
            self.pool.read(
                &e.file,
                offset,
                &mut out[written..written + len],
                &self.misses,
            )?;
            written += len;
        }
        assert_eq!(written, out.len());
        assert!(end <= self.count);
        Ok(())
    }
    pub(crate) fn tail(&self) -> Result<(Vec<u8>, Vec<u8>)> {
        let stride = 40 * 16 * self.pool.mode.row_bytes();
        let mut swa = vec![0; usize::try_from(self.count.min(1024) * stride)?];
        let mut cs = vec![0; usize::try_from(3 * CONV_FRAME_BYTES)?];
        let (mut rows, mut frames) = (swa.len(), cs.len());
        for e in self.entries.iter().rev() {
            let h = e.file.layout.header();
            let available = usize::try_from(h.swa_len.0 * stride)?;
            let n = rows.min(available);
            if n > 0 {
                let at = h.kv_swa_off.0 + (available - n) as u64;
                self.pool
                    .read(&e.file, at, &mut swa[rows - n..rows], &self.misses)?;
                rows -= n;
            }
            let n = frames.min(usize::try_from(h.n_tokens.0.min(3) * CONV_FRAME_BYTES)?);
            if n > 0 {
                let at = h.cs_off.0 + (cs.len() - n) as u64;
                self.pool
                    .read(&e.file, at, &mut cs[frames - n..frames], &self.misses)?;
                frames -= n;
            }
            if rows == 0 && frames == 0 {
                break;
            }
            if h.swa_len < h.n_tokens && rows != 0 {
                return Err(Error::Corrupt);
            }
        }
        swa.drain(..rows);
        assert_eq!(cs.len() as u64, 3 * CONV_FRAME_BYTES);
        assert!((swa.len() as u64).is_multiple_of(stride));
        Ok((swa, cs))
    }
}
#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use std::sync::atomic::AtomicBool;
    struct Store {
        bytes: Vec<Arc<[u8]>>,
        valid: Arc<AtomicBool>,
    }
    struct Reader {
        data: Arc<[u8]>,
        valid: Arc<AtomicBool>,
    }
    impl CartridgeStore for Store {
        fn open(&self, name: &str) -> std::result::Result<Box<dyn CartridgeReader>, StoreError> {
            let i = usize::from(name == "b.ikv");
            Ok(Box::new(Reader {
                data: self.bytes[i].clone(),
                valid: self.valid.clone(),
            }))
        }
    }
    impl CartridgeReader for Reader {
        fn len_bytes(&self) -> Bytes {
            Bytes(self.data.len() as u64)
        }
        fn read_slice_uncached(
            &self,
            at: Bytes,
            out: &mut [u8],
        ) -> std::result::Result<(), StoreError> {
            if !self.valid.load(Ordering::Relaxed) {
                return Err(StoreError::Changed);
            }
            let r = at
                .range(Bytes(out.len() as u64), self.len_bytes())
                .map_err(|_| StoreError::Bounds)?;
            out.copy_from_slice(&self.data[r]);
            Ok(())
        }
    }
    fn setup(corrupt: bool) -> (Arc<CartridgePool>, Arc<AtomicBool>) {
        let mut chunks = vec![];
        let mut notes = vec![];
        let mut bytes = vec![];
        let valid = Arc::new(AtomicBool::new(true));
        for (name, index) in [("a", 0u8), ("b", 1)] {
            let layout = Ikv::new(KvMode::WhtKv4, Tokens(1), Tokens(1), 0, name, [1; 32]).unwrap();
            let mut f = std::io::Cursor::new(Vec::new());
            layout
                .write(&mut f, |s, _, data| {
                    data.fill(if s == Section::Full { index + 1 } else { 0 });
                    Ok(())
                })
                .unwrap();
            let mut data = f.into_inner();
            chunks.push(Chunk {
                file: format!("{name}.ikv"),
                label: name.into(),
                digest: digest(&data),
            });
            if corrupt {
                data[HEADER_SIZE] ^= 1
            }
            bytes.push(Arc::from(data));
            notes.push(irx::Note {
                filename: format!("{name}.md"),
                chunk: u32::from(index),
            });
        }
        let mut builder = IndexBuilder::new(chunks, notes).unwrap();
        builder.add(0, "First").unwrap();
        builder.add(1, "Second").unwrap();
        let router = Router::load(&builder.finish("example").unwrap()).unwrap();
        let cfg = ChunkPoolConfig {
            ikv_dir: "dir".into(),
            router_index_path: "idx".into(),
            anchor_chunk_label: Some("a".into()),
            top_chunks: 1,
            max_active_tokens: Tokens(4),
            ram_budget_bytes: Bytes(MIB),
            paged_slab_enabled: true,
            slab_pages: Pages(64),
            far_v_u3: true,
            preload_chunks: false,
        };
        let store = Arc::new(Store {
            bytes,
            valid: valid.clone(),
        });
        let sparse = SparseIndexConfig {
            enabled: true,
            ..Default::default()
        };
        (
            CartridgePool::new(cfg, router, store, [1; 32], KvMode::WhtKv4, sparse).unwrap(),
            valid,
        )
    }
    #[test]
    fn boundary_and_eviction() {
        let (pool, valid) = setup(false);
        assert!(pool.select("second", Tokens(3)).is_err());
        let set = pool.select("second", Tokens(2)).unwrap();
        assert_eq!(set.prefix_tokens(), Tokens(2));
        assert_eq!(set.route.selected_chunks, ["b"]);
        let config = |max| {
            set.mount_config(KvCacheConfig {
                kv_mode: KvMode::WhtKv4,
                max_context_tokens: Tokens(max),
                kv_disk_spill: false,
            })
        };
        assert!(matches!(config(2), Err(Error::Context)));
        for n in 3..=5 {
            assert_eq!(config(n).unwrap().max_context_tokens, Tokens(n.min(4)));
        }
        let mut data = vec![0; 2 * 8704];
        set.rows(0, &mut data).unwrap();
        assert_eq!(data[8703], 1);
        assert_eq!(data[8704], 2);
        assert_eq!(pool.shed().unwrap(), Bytes(MIB));
        set.rows(0, &mut data).unwrap();
        valid.store(false, Ordering::Relaxed);
        assert!(set.rows(1, &mut data[8704..]).is_err());
        assert!(pool.select("second", Tokens(2)).is_err());
        assert!(setup(true).0.select("second", Tokens(2)).is_err());
    }
}
