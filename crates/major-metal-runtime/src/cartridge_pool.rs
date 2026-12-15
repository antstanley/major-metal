//! Verified readers and a bounded host LRU. Every lookup checks the original
//! file instance, even if all requested bytes are already in the RAM cache.
use crate::{cards::PageCardData, ikv::*, irx::Chunk, paged_slab::SlabBuffers, *};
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
const CARD_CACHE_BYTES_MAX: u64 = 64 * MIB;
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
struct LruNode {
    id: CartridgeId,
    pos: u64,
    bytes: Arc<Vec<u8>>,
    prev: Option<usize>,
    next: Option<usize>,
}
/// O(1) indexed doubly-linked LRU arena with exact byte-budget accounting.
#[derive(Default)]
struct LruCache {
    nodes: Vec<Option<LruNode>>,
    free: Vec<usize>,
    map: HashMap<(CartridgeId, u64), usize>,
    head: Option<usize>,
    tail: Option<usize>,
    used: u64,
}
impl LruCache {
    fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
    fn unlink(&mut self, idx: usize) {
        let Some(node) = self.nodes.get_mut(idx).and_then(Option::as_mut) else {
            return;
        };
        let prev = node.prev.take();
        let next = node.next.take();
        if let Some(p) = prev {
            if let Some(pn) = self.nodes.get_mut(p).and_then(Option::as_mut) {
                pn.next = next;
            }
        } else {
            self.head = next;
        }
        if let Some(n) = next {
            if let Some(nn) = self.nodes.get_mut(n).and_then(Option::as_mut) {
                nn.prev = prev;
            }
        } else {
            self.tail = prev;
        }
    }
    fn push_tail(&mut self, idx: usize) {
        let old_tail = self.tail;
        if let Some(node) = self.nodes.get_mut(idx).and_then(Option::as_mut) {
            node.prev = old_tail;
            node.next = None;
        }
        if let Some(t) = old_tail {
            if let Some(tn) = self.nodes.get_mut(t).and_then(Option::as_mut) {
                tn.next = Some(idx);
            }
        } else {
            self.head = Some(idx);
        }
        self.tail = Some(idx);
    }
    fn get(&mut self, id: CartridgeId, pos: u64) -> Option<Arc<Vec<u8>>> {
        let &idx = self.map.get(&(id, pos))?;
        self.unlink(idx);
        self.push_tail(idx);
        self.nodes
            .get(idx)
            .and_then(Option::as_ref)
            .map(|n| n.bytes.clone())
    }
    fn evict(&mut self) -> bool {
        let Some(idx) = self.head else {
            return false;
        };
        self.unlink(idx);
        let Some(node) = self.nodes.get_mut(idx).and_then(Option::take) else {
            return false;
        };
        self.free.push(idx);
        self.map.remove(&(node.id, node.pos));
        let len = node.bytes.len() as u64;
        assert!(self.used >= len);
        assert!(!node.bytes.is_empty());
        self.used -= len;
        true
    }
    fn insert(
        &mut self,
        id: CartridgeId,
        pos: u64,
        bytes: Arc<Vec<u8>>,
        budget: u64,
    ) -> Result<Arc<Vec<u8>>> {
        if let Some(existing) = self.get(id, pos) {
            return Ok(existing);
        }
        let len = bytes.len() as u64;
        if len == 0 || len > budget {
            return Err(Error::Limit);
        }
        let limit = self.map.len();
        for _ in 0..limit {
            if self.used <= budget - len {
                break;
            }
            if !self.evict() {
                break;
            }
        }
        let node = LruNode {
            id,
            pos,
            bytes: bytes.clone(),
            prev: None,
            next: None,
        };
        let idx = if let Some(slot) = self.free.pop() {
            self.nodes[slot] = Some(node);
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(Some(node));
            slot
        };
        self.map.insert((id, pos), idx);
        self.push_tail(idx);
        self.used += len;
        assert!(self.used <= budget);
        assert!(!self.is_empty());
        Ok(bytes)
    }
    fn forget(&mut self, id: CartridgeId) {
        let mut cur = self.head;
        let limit = self.map.len();
        for _ in 0..limit {
            let Some(idx) = cur else { break };
            let Some((node_id, next)) = self
                .nodes
                .get(idx)
                .and_then(Option::as_ref)
                .map(|n| (n.id, n.next))
            else {
                break;
            };
            if node_id == id {
                self.unlink(idx);
                if let Some(node) = self.nodes.get_mut(idx).and_then(Option::take) {
                    self.free.push(idx);
                    self.map.remove(&(node.id, node.pos));
                    let len = node.bytes.len() as u64;
                    assert!(self.used >= len);
                    self.used -= len;
                }
            }
            cur = next;
        }
    }
    fn clear(&mut self) -> u64 {
        let before = self.used;
        self.nodes.clear();
        self.free.clear();
        self.map.clear();
        self.head = None;
        self.tail = None;
        self.used = 0;
        before
    }
}
type CardKey = (CartridgeId, [u8; 32], u64);
#[derive(Default)]
struct CardCache {
    map: HashMap<CardKey, Arc<PageCardData>>,
    order: VecDeque<CardKey>,
    bytes: u64,
}
impl CardCache {
    fn get(&self, key: &CardKey) -> Option<Arc<PageCardData>> {
        self.map.get(key).cloned()
    }
    fn insert(&mut self, key: CardKey, card: Arc<PageCardData>) {
        if self.map.contains_key(&key) {
            return;
        }
        let size = card.byte_size();
        if size > CARD_CACHE_BYTES_MAX {
            return;
        }
        let limit = self.order.len();
        for _ in 0..limit {
            if self.bytes <= CARD_CACHE_BYTES_MAX - size {
                break;
            }
            let Some(old) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.map.remove(&old) {
                self.bytes = self.bytes.saturating_sub(removed.byte_size());
            }
        }
        self.bytes += size;
        self.map.insert(key, card);
        self.order.push_back(key);
        assert!(self.bytes <= CARD_CACHE_BYTES_MAX);
    }
    fn forget(&mut self, id: CartridgeId) {
        self.order.retain(|k| k.0 != id);
        self.map.retain(|k, v| {
            if k.0 == id {
                self.bytes = self.bytes.saturating_sub(v.byte_size());
                false
            } else {
                true
            }
        });
    }
    fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
        self.bytes = 0;
    }
}
#[derive(Default)]
struct Inner {
    files: HashMap<String, (Arc<Loaded>, u64)>,
    file_seq: u64,
    shed_gen: u64,
    cache_gen: u64,
    lru: LruCache,
    cards: CardCache,
    slabs: Vec<SlabBuffers>,
}
impl Inner {
    fn next_seq(&mut self) -> u64 {
        self.file_seq = self.file_seq.wrapping_add(1);
        self.file_seq
    }
    fn forget(&mut self, id: CartridgeId) {
        self.cache_gen = self.cache_gen.wrapping_add(1);
        self.lru.forget(id);
        self.cards.forget(id);
        self.files.retain(|_, (v, _)| v.layout.header().id != id);
    }
}
pub struct CartridgePool {
    pub config: ChunkPoolConfig,
    pub router: Router,
    store: Arc<dyn CartridgeStore>,
    inner: Mutex<Inner>,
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
            let step = usize::try_from(BLOCK_BYTES)?;
            for pos in (0..f.reader.len_bytes().0).step_by(step) {
                let used = self.inner.lock().map_err(|_| Error::Busy)?.lru.used;
                if budget.saturating_sub(used) < BLOCK_BYTES {
                    return Ok(());
                }
                self.fetch_block(&f, pos, budget, &misses)?;
            }
        }
        Ok(())
    }
    pub fn shed(&self) -> Result<Bytes> {
        let mut inner = self.inner.lock().map_err(|_| Error::Busy)?;
        inner.shed_gen = inner.shed_gen.wrapping_add(1);
        inner.cache_gen = inner.cache_gen.wrapping_add(1);
        let before = inner.lru.clear();
        inner.cards.clear();
        inner.slabs.clear();
        inner.files.retain(|_, (v, _)| Arc::strong_count(v) > 1);
        assert!(inner.lru.is_empty());
        assert!(before <= self.config.ram_budget_bytes.0);
        Ok(Bytes(before))
    }
    pub(crate) fn cached_card(
        &self,
        id: CartridgeId,
        digest: [u8; 32],
        local_offset: u64,
    ) -> (Option<Arc<PageCardData>>, u64) {
        let Ok(inner) = self.inner.lock() else {
            return (None, 0);
        };
        (
            inner.cards.get(&(id, digest, local_offset)),
            inner.cache_gen,
        )
    }
    pub(crate) fn cache_card(
        &self,
        id: CartridgeId,
        digest: [u8; 32],
        local_offset: u64,
        card: Arc<PageCardData>,
        expected_gen: u64,
    ) {
        if let Ok(mut inner) = self.inner.lock()
            && inner.cache_gen == expected_gen
        {
            inner.cards.insert((id, digest, local_offset), card);
        }
    }
    pub(crate) fn take_slab(&self, owner: ModelId) -> (Option<SlabBuffers>, u64) {
        let Ok(mut inner) = self.inner.lock() else {
            return (None, 0);
        };
        let shed_gen = inner.shed_gen;
        let bufs = inner
            .slabs
            .iter()
            .position(|b| b.owner == owner)
            .map(|idx| inner.slabs.swap_remove(idx));
        (bufs, shed_gen)
    }
    pub(crate) fn return_slab(&self, bufs: SlabBuffers, expected_shed_gen: u64) {
        if let Ok(mut inner) = self.inner.lock()
            && inner.shed_gen == expected_shed_gen
            && inner.slabs.len() < BATCH_LANES_MAX as usize
        {
            inner.slabs.push(bufs);
        }
    }
    fn load(&self, c: &Chunk) -> Result<Arc<Loaded>> {
        let cached = {
            let mut guard = self.inner.lock().map_err(|_| Error::Busy)?;
            let seq = guard.next_seq();
            guard.files.get_mut(&c.file).map(|(f, last)| {
                *last = seq;
                f.clone()
            })
        };
        if let Some(f) = cached {
            if f.check().is_ok() {
                return Ok(f);
            }
            let mut guard = self.inner.lock().map_err(|_| Error::Busy)?;
            guard.forget(f.layout.header().id);
        }
        // Open and verify outside the pool lock so concurrent requests never stall on I/O or hashing.
        let reader = self.store.open(&c.file)?;
        let f = Arc::new(Loaded::verify(reader, c, &self.source, self.mode)?);
        let mut guard = self.inner.lock().map_err(|_| Error::Busy)?;
        let seq = guard.next_seq();
        if let Some((existing, last)) = guard.files.get_mut(&c.file) {
            *last = seq;
            return Ok(existing.clone());
        }
        if guard.files.len() >= READERS_MAX {
            let evict = guard
                .files
                .iter()
                .filter(|(_, (v, _))| Arc::strong_count(v) == 1)
                .min_by_key(|(_, (_, last))| *last)
                .map(|(k, _)| k.clone());
            if let Some(key) = evict {
                // Evict only the idle reader handle; cached RAM blocks and cards remain valid.
                guard.files.remove(&key);
            } else {
                // All cached readers are actively held; return this reader uncached instead of failing.
                assert!(guard.files.len() <= READERS_MAX);
                return Ok(f);
            }
        }
        guard.files.insert(c.file.clone(), (f.clone(), seq));
        assert!(guard.files.len() <= READERS_MAX);
        assert!(Arc::strong_count(&f) >= 2);
        Ok(f)
    }
    fn fetch_block(
        &self,
        f: &Loaded,
        pos: u64,
        budget: u64,
        misses: &AtomicU64,
    ) -> Result<Arc<Vec<u8>>> {
        let id = f.layout.header().id;
        let epoch = {
            let mut inner = self.inner.lock().map_err(|_| Error::Busy)?;
            if let Some(block) = inner.lru.get(id, pos) {
                return Ok(block);
            }
            inner.cache_gen
        };
        let len = BLOCK_BYTES.min(f.reader.len_bytes().0 - pos);
        if len > budget {
            return Err(Error::Limit);
        }
        let mut bytes = vec![0; usize::try_from(len)?];
        if let Err(e) = f.reader.read_slice_uncached(Bytes(pos), &mut bytes) {
            if let Ok(mut inner) = self.inner.lock() {
                inner.forget(id);
            }
            return Err(e.into());
        }
        misses.fetch_add(1, Ordering::Relaxed);
        let block = Arc::new(bytes);
        let mut inner = self.inner.lock().map_err(|_| Error::Busy)?;
        if inner.cache_gen != epoch {
            return Ok(block);
        }
        inner.lru.insert(id, pos, block, budget)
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
        if let Err(e) = f.check() {
            let mut inner = self.inner.lock().map_err(|_| Error::Busy)?;
            inner.forget(f.layout.header().id);
            return Err(e);
        }
        let mut at = offset;
        for _ in 0..=dst.len() as u64 / BLOCK_BYTES + 1 {
            if dst.is_empty() {
                break;
            }
            let base = at / BLOCK_BYTES * BLOCK_BYTES;
            let block = self.fetch_block(f, base, budget, misses)?;
            let src = &block[usize::try_from(at - base)?..];
            let n = src.len().min(dst.len());
            dst[..n].copy_from_slice(&src[..n]);
            dst = &mut dst[n..];
            at += n as u64;
        }
        assert!(dst.is_empty());
        assert!(at <= end.0);
        if let Err(e) = f.check() {
            let mut inner = self.inner.lock().map_err(|_| Error::Busy)?;
            inner.forget(f.layout.header().id);
            return Err(e);
        }
        Ok(())
    }
    pub fn select(self: &Arc<Self>, query: &str, request: Tokens) -> Result<ActiveSet> {
        let anchor = self.config.anchor_chunk_label.as_deref();
        let route = self.router.route(query, self.config.top_chunks, anchor)?;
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
            entries.push(Entry {
                start,
                digest: chunk.digest,
                file,
            });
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
    digest: [u8; 32],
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
    /// Return `(cartridge_id, digest, local_token_offset)` when a 128-token logical page
    /// falls wholly inside one chunk so its summary card can be reused across requests.
    pub(crate) fn single_chunk_page(&self, first: u64) -> Option<(CartridgeId, [u8; 32], u64)> {
        let end = first.checked_add(SPARSE_PAGE_TOKENS)?;
        for e in &self.entries {
            let h = e.file.layout.header();
            let stop = e.start + h.n_tokens.0;
            if first >= e.start && end <= stop {
                return Some((h.id, e.digest, first - e.start));
            }
        }
        None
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

    #[test]
    fn o1_lru_eviction_order() {
        let mut lru = LruCache::default();
        let a = CartridgeId::generate(&SystemIds);
        let b = CartridgeId::generate(&SystemIds);
        let c = CartridgeId::generate(&SystemIds);
        let budget = 200u64;
        lru.insert(a, 0, Arc::new(vec![1; 100]), budget).unwrap();
        lru.insert(b, 0, Arc::new(vec![2; 100]), budget).unwrap();
        assert_eq!(lru.used, 200);
        // Touch `a` so `b` becomes the least-recently-used entry.
        assert_eq!(lru.get(a, 0).unwrap()[0], 1);
        lru.insert(c, 0, Arc::new(vec![3; 100]), budget).unwrap();
        assert_eq!(lru.used, 200);
        assert!(lru.get(b, 0).is_none());
        assert_eq!(lru.get(a, 0).unwrap()[0], 1);
        assert_eq!(lru.get(c, 0).unwrap()[0], 3);
        // Forgetting `a` removes only `a`'s blocks and updates byte usage.
        lru.forget(a);
        assert_eq!(lru.used, 100);
        assert!(lru.get(a, 0).is_none());
        assert_eq!(lru.get(c, 0).unwrap()[0], 3);
        assert_eq!(lru.clear(), 100);
        assert!(lru.is_empty());
        assert_eq!(lru.used, 0);
    }

    struct MapStore(HashMap<String, Arc<[u8]>>);
    impl CartridgeStore for MapStore {
        fn open(&self, name: &str) -> std::result::Result<Box<dyn CartridgeReader>, StoreError> {
            let data = self.0.get(name).ok_or(StoreError::Bounds)?.clone();
            Ok(Box::new(Reader {
                data,
                valid: Arc::new(AtomicBool::new(true)),
            }))
        }
    }

    #[test]
    fn more_than_readers_max_active_does_not_fail_with_busy() {
        let total = READERS_MAX + 5;
        let mut chunks = Vec::with_capacity(total);
        let mut notes = Vec::with_capacity(total);
        let mut files = HashMap::with_capacity(total);
        for i in 0..total {
            let name = format!("chunk{i:03}");
            let layout = Ikv::new(KvMode::WhtKv4, Tokens(1), Tokens(1), 0, &name, [2; 32]).unwrap();
            let mut f = std::io::Cursor::new(Vec::new());
            let fill = u8::try_from((i % 250) + 1).unwrap();
            layout
                .write(&mut f, |s, _, data| {
                    data.fill(if s == Section::Full { fill } else { 0 });
                    Ok(())
                })
                .unwrap();
            let data = f.into_inner();
            let file = format!("{name}.ikv");
            chunks.push(Chunk {
                file: file.clone(),
                label: name.clone(),
                digest: digest(&data),
            });
            notes.push(irx::Note {
                filename: format!("{name}.md"),
                chunk: u32::try_from(i).unwrap(),
            });
            files.insert(file, Arc::from(data));
        }
        let mut builder = IndexBuilder::new(chunks, notes).unwrap();
        for i in 0..total {
            builder
                .add(u32::try_from(i).unwrap(), &format!("uniquekey{i:03}"))
                .unwrap();
        }
        let router = Router::load(&builder.finish("many").unwrap()).unwrap();
        let cfg = ChunkPoolConfig {
            ikv_dir: "dir".into(),
            router_index_path: "idx".into(),
            anchor_chunk_label: None,
            top_chunks: 1,
            max_active_tokens: Tokens(4),
            ram_budget_bytes: Bytes(2 * MIB),
            paged_slab_enabled: true,
            slab_pages: Pages(64),
            far_v_u3: true,
            preload_chunks: false,
        };
        let sparse = SparseIndexConfig {
            enabled: true,
            ..Default::default()
        };
        let pool = CartridgePool::new(
            cfg,
            router,
            Arc::new(MapStore(files)),
            [2; 32],
            KvMode::WhtKv4,
            sparse,
        )
        .unwrap();

        // Hold > READERS_MAX active sets simultaneously; none may fail with Error::Busy.
        let mut held = Vec::with_capacity(total);
        for i in 0..total {
            let set = pool.select(&format!("uniquekey{i:03}"), Tokens(1)).unwrap();
            held.push(set);
        }
        assert_eq!(held.len(), total);
        let mut row = vec![0u8; 8704];
        held[total - 1].rows(0, &mut row).unwrap();
        assert_eq!(row[0], u8::try_from(((total - 1) % 250) + 1).unwrap());
        // Cache block reads before dropping idle readers; evicting an idle reader must keep RAM blocks.
        let used_before = pool.inner.lock().unwrap().lru.used;
        assert!(used_before > 0);
        held.truncate(total - 5);
        let _ = pool.select("uniquekey132", Tokens(1)).unwrap();
        assert!(pool.inner.lock().unwrap().lru.used >= used_before);
    }

    #[test]
    fn chunk_pool_config_rejects_slab_smaller_than_top_k() {
        let cfg = ChunkPoolConfig {
            ikv_dir: "dir".into(),
            router_index_path: "idx".into(),
            anchor_chunk_label: None,
            top_chunks: 1,
            max_active_tokens: Tokens(4096),
            ram_budget_bytes: Bytes(MIB),
            paged_slab_enabled: true,
            slab_pages: Pages(64),
            far_v_u3: true,
            preload_chunks: false,
        };
        let sparse = SparseIndexConfig {
            enabled: true,
            top_k_pages: 128,
            ..Default::default()
        };
        assert_eq!(
            cfg.validate(KvMode::WhtKv4, sparse),
            Err(Error::InvalidConfig)
        );
    }

    #[test]
    fn shed_clears_cached_cards_and_slabs() {
        let (pool, _) = setup(false);
        let id = CartridgeId::generate(&SystemIds);
        let page = vec![0u8; 128 * 128 * 68];
        let card = Arc::new(PageCardData::compute(&page, KvMode::WhtKv4, pool.sparse).unwrap());
        let (_, epoch) = pool.cached_card(id, [7; 32], 0);
        pool.cache_card(id, [7; 32], 0, card.clone(), epoch);
        assert!(pool.cached_card(id, [7; 32], 0).0.is_some());

        let owner = ModelId::generate(&SystemIds);
        let (_, shed_epoch) = pool.take_slab(owner);
        pool.return_slab(
            SlabBuffers {
                owner,
                slots: Vec::new(),
                staging: None,
                scratch: vec![1; 16],
                staged: vec![2; 16],
            },
            shed_epoch,
        );
        assert!(pool.take_slab(owner).0.is_some());
        pool.return_slab(
            SlabBuffers {
                owner,
                slots: Vec::new(),
                staging: None,
                scratch: vec![1; 16],
                staged: vec![2; 16],
            },
            shed_epoch,
        );

        assert_eq!(pool.shed().unwrap(), Bytes(0));
        assert!(pool.cached_card(id, [7; 32], 0).0.is_none());
        assert!(pool.take_slab(owner).0.is_none());

        // Pre-shed generations must not re-populate cards or slabs after shed().
        pool.cache_card(id, [7; 32], 0, card, epoch);
        assert!(pool.cached_card(id, [7; 32], 0).0.is_none());
        pool.return_slab(
            SlabBuffers {
                owner,
                slots: Vec::new(),
                staging: None,
                scratch: vec![1; 16],
                staged: vec![2; 16],
            },
            shed_epoch,
        );
        assert!(pool.take_slab(owner).0.is_none());
    }

    #[test]
    fn concurrent_shed_blocks_stale_block_reinsertion() {
        use std::sync::Barrier;

        struct BlockingReader {
            data: Arc<[u8]>,
            entered: Arc<Barrier>,
            release: Arc<Barrier>,
            armed: Arc<AtomicBool>,
        }
        impl CartridgeReader for BlockingReader {
            fn len_bytes(&self) -> Bytes {
                Bytes(self.data.len() as u64)
            }
            fn read_slice_uncached(
                &self,
                at: Bytes,
                out: &mut [u8],
            ) -> std::result::Result<(), StoreError> {
                if !out.is_empty() && self.armed.swap(false, Ordering::AcqRel) {
                    self.entered.wait();
                    self.release.wait();
                }
                let r = at
                    .range(Bytes(out.len() as u64), self.len_bytes())
                    .map_err(|_| StoreError::Bounds)?;
                out.copy_from_slice(&self.data[r]);
                Ok(())
            }
        }
        struct BlockingStore {
            data: Arc<[u8]>,
            entered: Arc<Barrier>,
            release: Arc<Barrier>,
            armed: Arc<AtomicBool>,
        }
        impl CartridgeStore for BlockingStore {
            fn open(&self, _: &str) -> std::result::Result<Box<dyn CartridgeReader>, StoreError> {
                Ok(Box::new(BlockingReader {
                    data: self.data.clone(),
                    entered: self.entered.clone(),
                    release: self.release.clone(),
                    armed: self.armed.clone(),
                }))
            }
        }

        let layout = Ikv::new(KvMode::WhtKv4, Tokens(1), Tokens(1), 0, "a", [3; 32]).unwrap();
        let mut f = std::io::Cursor::new(Vec::new());
        layout
            .write(&mut f, |s, _, data| {
                data.fill(if s == Section::Full { 9 } else { 0 });
                Ok(())
            })
            .unwrap();
        let data: Arc<[u8]> = Arc::from(f.into_inner());
        let chunks = vec![Chunk {
            file: "a.ikv".into(),
            label: "a".into(),
            digest: digest(&data),
        }];
        let notes = vec![irx::Note {
            filename: "a.md".into(),
            chunk: 0,
        }];
        let mut builder = IndexBuilder::new(chunks, notes).unwrap();
        builder.add(0, "alpha").unwrap();
        let router = Router::load(&builder.finish("shed").unwrap()).unwrap();
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let armed = Arc::new(AtomicBool::new(false));
        let store = Arc::new(BlockingStore {
            data,
            entered: entered.clone(),
            release: release.clone(),
            armed: armed.clone(),
        });
        let cfg = ChunkPoolConfig {
            ikv_dir: "dir".into(),
            router_index_path: "idx".into(),
            anchor_chunk_label: None,
            top_chunks: 1,
            max_active_tokens: Tokens(4),
            ram_budget_bytes: Bytes(2 * MIB),
            paged_slab_enabled: true,
            slab_pages: Pages(64),
            far_v_u3: true,
            preload_chunks: false,
        };
        let sparse = SparseIndexConfig {
            enabled: true,
            ..Default::default()
        };
        let pool = CartridgePool::new(cfg, router, store, [3; 32], KvMode::WhtKv4, sparse).unwrap();
        let set = pool.select("alpha", Tokens(1)).unwrap();
        armed.store(true, Ordering::Release);

        let reader_thread = std::thread::spawn(move || {
            let mut row = vec![0u8; 8704];
            set.rows(0, &mut row).unwrap();
            row[0]
        });
        entered.wait();
        assert_eq!(pool.shed().unwrap(), Bytes(0));
        release.wait();
        assert_eq!(reader_thread.join().unwrap(), 9);
        // The block whose read started before shed() must not be re-inserted into LRU after shed().
        assert_eq!(pool.inner.lock().unwrap().lru.used, 0);
    }
}
