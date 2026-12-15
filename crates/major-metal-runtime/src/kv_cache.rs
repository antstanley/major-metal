use crate::{Commands, Error, Layer, Result, Weights};
use major_metal_core::{abi::Args, limits::*, ports::*, *};
pub(crate) type B = BufferBinding;
const CHANNELS: u64 = CONV_CHANNELS;
pub const CONV_BYTES: u64 = 4 * CONV_FRAME_BYTES;
pub const COPY_BYTES: u64 = 4 * MIB;

/// Upper context includes the mounted prefix. Only FP16 rows support disk spill.
#[derive(Debug, Clone, Copy)]
pub struct KvCacheConfig {
    pub kv_mode: KvMode,
    pub max_context_tokens: Tokens,
    pub kv_disk_spill: bool,
}
impl KvCacheConfig {
    pub const GROW_STEP_TOKENS: u64 = KV_GROW_STEP_TOKENS;
    pub fn validate(self) -> Result<()> {
        if !(1..=CONTEXT_TOKENS_MAX).contains(&self.max_context_tokens.0)
            || (self.kv_disk_spill && self.kv_mode != KvMode::Fp16)
        {
            return Err(Error::InvalidConfig);
        }
        assert!(self.max_context_tokens.0 > 0);
        assert!(self.kv_mode.row_bytes() <= 256);
        Ok(())
    }
    /// Reserve the previous buffers too, since growth must finish copying before release.
    pub fn reservation(self) -> Result<Bytes> {
        self.validate()?;
        let n = self
            .max_context_tokens
            .0
            .next_multiple_of(KV_GROW_STEP_TOKENS);
        let full = if self.kv_disk_spill {
            n.min(SPARSE_PAGE_TOKENS)
        } else {
            n
        };
        let slots =
            full * u64::from(GLOBAL_SLOTS) + n.min(KV_SWA_WINDOW_TOKENS) * u64::from(SWA_SLOTS);
        let bytes = slots * 16 * self.kv_mode.row_bytes();
        assert!(slots >= full);
        assert!(bytes > 0);
        Ok(Bytes(2 * bytes + CONV_BYTES))
    }
}
pub(crate) fn region(b: &B, start: u64, len: u64) -> Result<B> {
    Bytes(start).range(Bytes(len), b.extent_bytes)?;
    let offset = b.offset_bytes.0.checked_add(start).ok_or(Error::Limit)?;
    if !offset.is_multiple_of(16) {
        return Err(Error::InvalidConfig);
    }
    assert!(len <= b.extent_bytes.0);
    assert!(offset >= start);
    Ok(B {
        handle: b.handle.clone(),
        offset_bytes: Bytes(offset),
        extent_bytes: Bytes(len),
    })
}
pub(crate) fn allocate(model: &Weights, n: u64) -> Result<B> {
    Ok(B {
        handle: model.gpu.alloc_shared(Bytes(n))?,
        offset_bytes: Bytes(0),
        extent_bytes: Bytes(n),
    })
}
/// Token-major rows. Each execution uses one physical stream, even on repeated passes.
pub struct KvCache {
    pub(crate) owner: ModelId,
    pub(crate) config: KvCacheConfig,
    pub(crate) conv: B,
    pub(crate) full: B,
    pub(crate) swa: B,
    pub(crate) prefix: Option<SharedPrefix>,
    pub(crate) tile_offset: u64,
    pub(crate) tokens: Vec<u32>,
    pub(crate) slab: Option<crate::paged_slab::Slab>,
    pub(crate) sparse: Option<crate::sparse::Sparse>,
}
/// Immutable device views can be cloned across lanes without duplicating the prefix.
#[derive(Clone)]
pub struct SharedPrefix {
    pub(crate) full: B,
    pub(crate) swa: B,
    pub(crate) count: u64,
    pub(crate) tail: u64,
    pub(crate) history: std::sync::Arc<[u8]>,
    pub(crate) mode: KvMode,
    pub(crate) owner: ModelId,
}
impl KvCache {
    pub fn new(model: &Weights, config: KvCacheConfig) -> Result<Self> {
        if config.kv_disk_spill {
            return Err(Error::InvalidConfig);
        }
        Self::allocate_cache(model, config)
    }
    pub(crate) fn allocate_cache(model: &Weights, config: KvCacheConfig) -> Result<Self> {
        config.validate()?;
        let group = KV_GROW_STEP_TOKENS * 16 * config.kv_mode.row_bytes();
        let conv = allocate(model, CONV_BYTES)?;
        model.gpu.write_shared(
            &conv.handle,
            Bytes(0),
            &vec![0; usize::try_from(CONV_BYTES)?],
        )?;
        Ok(Self {
            owner: model.manifest.id,
            config,
            conv,
            full: allocate(model, group * 8)?,
            swa: allocate(model, group * 40)?,
            tokens: Vec::new(),
            tile_offset: 0,
            slab: None,
            sparse: None,
            prefix: None,
        })
    }
    #[must_use]
    pub fn len(&self) -> u64 {
        self.tokens.len() as u64 + self.tile_offset + self.prefix.as_ref().map_or(0, |p| p.count)
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub(crate) fn grow(&mut self, c: &mut Commands<'_>) -> Result<()> {
        if self.len() >= self.config.max_context_tokens.0 {
            return Err(Error::Context);
        }
        if let Some(s) = &self.slab {
            s.collect(c.model)?;
            s.validate()?
        }
        self.index_completed(c.model)?;
        let needed_tokens = (self.tokens.len() as u64 + 1).next_multiple_of(KV_GROW_STEP_TOKENS);
        let prefix_tokens = self.prefix.as_ref().map_or(0, |p| p.count);
        let max_cap = self
            .config
            .max_context_tokens
            .0
            .saturating_sub(prefix_tokens)
            .next_multiple_of(KV_GROW_STEP_TOKENS);
        assert!(max_cap >= needed_tokens);
        let max_swa_tokens = max_cap.min(KV_SWA_WINDOW_TOKENS);
        let max_full_tokens = if self.config.kv_disk_spill {
            max_cap.min(SPARSE_PAGE_TOKENS)
        } else {
            max_cap
        };
        let bytes = 16 * self.config.kv_mode.row_bytes();
        let swa_row = bytes * u64::from(SWA_SLOTS);
        let full_row = bytes * u64::from(GLOBAL_SLOTS);
        let step = usize::try_from(COPY_BYTES)?;
        for (buffer, row_bytes, needed_cap, max_tokens) in [
            (
                &mut self.swa,
                swa_row,
                needed_tokens.min(max_swa_tokens),
                max_swa_tokens,
            ),
            (
                &mut self.full,
                full_row,
                needed_tokens.min(max_full_tokens),
                max_full_tokens,
            ),
        ] {
            let cur_tokens = buffer.extent_bytes.0 / row_bytes;
            if needed_cap <= cur_tokens {
                continue;
            }
            let target_tokens = cur_tokens
                .saturating_mul(2)
                .max(needed_cap)
                .min(max_tokens)
                .next_multiple_of(KV_GROW_STEP_TOKENS)
                .min(max_tokens);
            let target_bytes = target_tokens * row_bytes;
            assert!(target_bytes > buffer.extent_bytes.0);
            assert!(target_tokens <= max_tokens);
            let next = allocate(c.model, target_bytes)?;
            for at in (0..buffer.extent_bytes.0).step_by(step) {
                let len = COPY_BYTES.min(buffer.extent_bytes.0 - at);
                assert!(len > 0);
                assert!(len.is_multiple_of(4));
                c.copy(&region(buffer, at, len)?, region(&next, at, len)?)?;
            }
            c.flush()?;
            *buffer = next;
        }
        Ok(())
    }
    pub(crate) fn convolve(
        &self,
        c: &mut Commands<'_>,
        layer: Layer,
        kind: u32,
        x: &B,
        extra: Option<&B>,
    ) -> Result<B> {
        let (start, width, key) = match kind {
            0 => (0, 1024, "attn_k_conv"),
            1 => (1024, 1024, "attn_v_conv"),
            2 => (2048, 2304, "attn_post_conv"),
            3 => (4352, 2304, "ffn_post_conv"),
            _ => return Err(Error::InvalidConfig),
        };
        let view = |delay: u64| {
            let slot = (self.len() + 4 - delay) % 4;
            let index = slot * u64::from(EXECUTIONS) + u64::from(layer.execution);
            region(&self.conv, 4 * (index * CHANNELS + start), 4 * width)
        };
        let name = format!("blk.{}.{key}.weight", layer.physical);
        let args = Args {
            batch: 1,
            width: u32::try_from(width)?,
            flags: u32::from(extra.is_some()),
            ..Args::default()
        };
        let y = c.op(
            "k_conv4_kv_clip",
            args,
            &[
                x.clone(),
                c.model.tensor(&name)?,
                view(1)?,
                view(2)?,
                view(3)?,
                extra.unwrap_or(x).clone(),
            ],
        )?;
        c.copy(x, view(0)?)?;
        Ok(y)
    }
    fn position(&self, global: bool, pos: u64) -> (&B, u64, u64, u64) {
        assert!(pos < self.config.max_context_tokens.0);
        assert_eq!(pos, self.tokens.len() as u64 + self.tile_offset);
        if global {
            let at = if self.config.kv_disk_spill {
                pos % SPARSE_PAGE_TOKENS
            } else {
                pos
            };
            (&self.full, 8, at + 1, at)
        } else {
            (
                &self.swa,
                40,
                (pos + 1).min(KV_SWA_WINDOW_TOKENS),
                pos % KV_SWA_WINDOW_TOKENS,
            )
        }
    }
    pub(crate) fn attention(
        &self,
        c: &mut Commands<'_>,
        layer: Layer,
        input: [B; 5],
        kv: [B; 2],
        prefill: bool,
    ) -> Result<B> {
        let pos = self.tokens.len() as u64 + self.tile_offset;
        let (cache, slots, count, index) = self.position(layer.global, pos);
        let slot = u64::from(layer.slot.0);
        let row = self.config.kv_mode.row_bytes();
        let dest = region(cache, (index * slots + slot) * 16 * row, 16 * row)?;
        let (prefix, n) = match &self.prefix {
            Some(p) if layer.global => (&p.full, p.count),
            Some(p) => (&p.swa, p.tail),
            None if layer.global => (cache, pos + 1 - count),
            None => (cache, 0),
        };
        let args = Args {
            batch: 1,
            tag: u32::try_from(row)?,
            width: u32::try_from(count)?,
            length: if layer.global { count } else { pos + 1 },
            parts: u32::try_from(slots)?,
            experts: u32::try_from(slot)?,
            offset: n,
            ..Args::default()
        };
        c.encode_into("k_kv_wht4_pack", args, &kv, dest)?;
        let op = attention_kernel(prefill, layer.global);
        let selected = match &self.sparse {
            Some(s) if layer.global => s.select(c, self.len() + 1, layer, &input[0], &input[3])?,
            _ => None,
        };
        if layer.global
            && n > 0
            && let Some(s) = &self.slab
        {
            return s.attend(c, args, input, cache, selected, prefill);
        }
        let [q, r, bias, sink, placeholder] = input;
        if let Some(p) = selected {
            let mut inputs = vec![q, r, bias, sink, cache.clone(), prefix.clone(), p.ids];
            let flags = if let Some(bg) = p.background {
                inputs.push(bg);
                2
            } else {
                1
            };
            let name = if flags == 2 { "k_attn_sparse" } else { op };
            return c.op(
                name,
                Args {
                    flags,
                    height: p.height,
                    ..args
                },
                &inputs,
            );
        }
        c.op(
            op,
            args,
            &[q, r, bias, sink, cache.clone(), prefix.clone(), placeholder],
        )
    }
}
fn attention_kernel(prefill: bool, global: bool) -> &'static str {
    match (prefill, global) {
        (true, _) => "k_attn_prefill",
        (false, true) => "k_attn_full_dec",
        (false, false) => "k_attn_swa_dec",
    }
}
impl Commands<'_> {
    pub(crate) fn copy(&mut self, x: &B, dst: B) -> Result<()> {
        let args = Args {
            batch: 1,
            width: u32::try_from(dst.extent_bytes.0 / 4)?,
            ..Args::default()
        };
        self.encode_into("k_copy", args, std::slice::from_ref(x), dst)
    }
}
#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use crate::Lane;
    use std::{
        collections::HashMap,
        sync::{
            Arc, Mutex,
            atomic::{AtomicU64, Ordering},
        },
    };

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
    struct CountingGpu {
        allocs: AtomicU64,
        batches: Mutex<HashMap<CommandBatchId, Vec<(BufferBinding, BufferBinding)>>>,
        serial: AtomicU64,
    }
    impl ComputeBackend for CountingGpu {
        fn capability_tier(&self) -> MetalCapabilityTier {
            MetalCapabilityTier::Metal3Simdgroup
        }
        fn alloc_shared(&self, len: Bytes) -> std::result::Result<BufferHandle, BackendError> {
            self.allocs.fetch_add(1, Ordering::Relaxed);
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
            let id = CommandBatchId(self.serial.fetch_add(1, Ordering::Relaxed) + 1);
            self.batches.lock().unwrap().insert(id, Vec::new());
            Ok(id)
        }
        fn encode_dispatch(
            &self,
            id: CommandBatchId,
            plan: &KernelDispatchPlan,
            b: &[BufferBinding],
        ) -> std::result::Result<(), BackendError> {
            if plan.kernel_name != "k_copy" || b.len() != 3 {
                return Err(BackendError::Binding);
            }
            self.batches
                .lock()
                .unwrap()
                .get_mut(&id)
                .ok_or(BackendError::Command)?
                .push((b[0].clone(), b[1].clone()));
            Ok(())
        }
        fn encode_barrier(&self, _: CommandBatchId) -> std::result::Result<(), BackendError> {
            Ok(())
        }
        fn commit_async(&self, _: CommandBatchId) -> std::result::Result<(), BackendError> {
            Ok(())
        }
        fn wait_batch(
            &self,
            id: CommandBatchId,
        ) -> std::result::Result<Milliseconds, BackendError> {
            let copies = self
                .batches
                .lock()
                .unwrap()
                .remove(&id)
                .ok_or(BackendError::Command)?;
            for (dst, src) in copies {
                let mut data = vec![0u8; usize::try_from(src.extent_bytes.0).unwrap()];
                self.read_shared(&src.handle, src.offset_bytes, &mut data)?;
                self.write_shared(&dst.handle, dst.offset_bytes, &data)?;
            }
            Ok(Milliseconds(1.))
        }
        fn commit_and_wait(
            &self,
            id: CommandBatchId,
        ) -> std::result::Result<Milliseconds, BackendError> {
            self.commit_async(id)?;
            self.wait_batch(id)
        }
        fn discard_uncommitted(&self, id: CommandBatchId) -> std::result::Result<(), BackendError> {
            self.batches.lock().unwrap().remove(&id);
            Ok(())
        }
    }

    fn bind_weights(gpu: Arc<CountingGpu>, id: ModelId) -> Weights {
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
                id,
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
        Weights::bind(gpu, file.clone(), gguf).unwrap()
    }

    #[test]
    fn geometric_growth_and_model_provenance() {
        let gpu = Arc::new(CountingGpu::default());
        let w1 = bind_weights(gpu.clone(), ModelId::generate(&SystemIds));
        let w2 = bind_weights(gpu.clone(), ModelId::generate(&SystemIds));
        let cfg = KvCacheConfig {
            kv_mode: KvMode::WhtKv4,
            max_context_tokens: Tokens(512),
            kv_disk_spill: false,
        };
        let mut kv = KvCache::new(&w1, cfg).unwrap();
        let mut c = Commands::new(&w1).unwrap();
        let allocs_before = gpu.allocs.load(Ordering::Relaxed);
        let row_full = 8 * 16 * KvMode::WhtKv4.row_bytes();
        // Crossing 64, 128, 256, 384 with geometric growth doubles 64 -> 128 -> 256 -> 512 (3 steps, not 7).
        for step in (64..=448).step_by(64) {
            kv.tokens.resize(step, 1);
            kv.grow(&mut c).unwrap();
        }
        let allocs_after = gpu.allocs.load(Ordering::Relaxed);
        // 3 doublings * 2 buffers (swa + full) = 6 allocations (linear +64 would allocate 14).
        assert_eq!(allocs_after - allocs_before, 6);
        assert_eq!(kv.full.extent_bytes.0, 512 * row_full);

        // ModelId provenance must reject pack() and Lane::new() against a different Weights instance.
        let mut out = std::io::Cursor::new(Vec::new());
        assert_eq!(kv.pack(&w2, 0, "wrong", &mut out), Err(Error::Provenance));
        let fresh = KvCache::new(&w1, cfg).unwrap();
        assert!(matches!(
            Lane::new(&w2, fresh, Tokens(64)),
            Err(Error::Provenance)
        ));
    }

    #[test]
    fn geometric_growth_respects_attached_prefix_suffix_cap() {
        let gpu = Arc::new(CountingGpu::default());
        let w = bind_weights(gpu.clone(), ModelId::generate(&SystemIds));
        let cfg = KvCacheConfig {
            kv_mode: KvMode::WhtKv4,
            max_context_tokens: Tokens(4096),
            kv_disk_spill: false,
        };
        let mut kv = KvCache::new(&w, cfg).unwrap();
        let dummy = allocate(&w, 16).unwrap();
        let prefix = SharedPrefix {
            full: dummy.clone(),
            swa: dummy,
            count: 3520, // Remaining suffix capacity is exactly 576 tokens (9 * 64).
            tail: 1024,
            history: vec![0u8; usize::try_from(3 * CONV_FRAME_BYTES).unwrap()].into(),
            mode: KvMode::WhtKv4,
            owner: w.manifest.id,
        };
        kv.attach(&w, &prefix).unwrap();

        let mut c = Commands::new(&w).unwrap();
        for step in [64, 128, 256, 512] {
            kv.tokens.resize(step, 1);
            kv.grow(&mut c).unwrap();
        }
        let row_full = 8 * 16 * KvMode::WhtKv4.row_bytes();
        let row_swa = 40 * 16 * KvMode::WhtKv4.row_bytes();
        // Crossing 512 must cap at the remaining suffix budget (576), never doubling to 1024.
        assert_eq!(kv.full.extent_bytes.0, 576 * row_full);
        assert_eq!(kv.swa.extent_bytes.0, 576 * row_swa);
    }
}
