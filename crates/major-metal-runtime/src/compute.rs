use crate::{Directory, Error, Gguf, Result};
use major_metal_core::{abi::*, limits::*, ports::*, *};
use std::sync::Arc;

/// Resident model. A mapped weight handle belongs to exactly one device.
pub struct Weights {
    pub(crate) gpu: Arc<dyn ComputeBackend>,
    pub(crate) handle: BufferHandle,
    pub(crate) batcher: crate::batching::Batcher,
    file: Arc<dyn MappedFile>,
    source: std::sync::OnceLock<[u8; 32]>,
    submit_guard: std::sync::Mutex<()>,
    pub directory: Directory,
    pub manifest: ModelManifest,
}
impl Weights {
    /// Fingerprint includes the tokenizer and all weights. Cache only for this immutable mapping.
    pub fn fingerprint(&self) -> [u8; 32] {
        *self
            .source
            .get_or_init(|| major_metal_format::ikv::digest(self.file.as_slice()))
    }
    /// Bind a complete mapping. Verify that metadata was borrowed from this exact instance.
    pub fn bind(
        gpu: Arc<dyn ComputeBackend>,
        file: Arc<dyn MappedFile>,
        model: Gguf<'_>,
    ) -> Result<Self> {
        let token = model.tokenizer.tokens.first().ok_or(Error::Missing)?;
        let span = file.as_slice().as_ptr_range();
        if !span.contains(&token.as_ptr()) || model.manifest.file_size_bytes != file.len_bytes() {
            return Err(Error::Provenance);
        }
        let mut starts: Vec<_> = model.directory.values().map(|t| t.offset).collect();
        starts.sort_unstable();
        let handle = gpu.wrap_mmap_tensors(file.clone(), &starts)?;
        assert!(!model.directory.is_empty());
        assert!(model.manifest.file_size_bytes.0 > 0);
        Ok(Self {
            gpu,
            handle,
            file,
            batcher: Default::default(),
            source: Default::default(),
            submit_guard: std::sync::Mutex::new(()),
            directory: model.directory,
            manifest: model.manifest,
        })
    }
    pub(crate) fn tensor(&self, name: &str) -> Result<BufferBinding> {
        let t = self.directory.get(name).ok_or(Error::Missing)?;
        assert!(t.length > 0);
        assert!(t.offset <= self.manifest.file_size_bytes.0);
        Ok(BufferBinding {
            handle: self.handle.clone(),
            offset_bytes: Bytes(t.offset),
            extent_bytes: Bytes(t.length),
        })
    }
}
/// Commands share one bounded arena, one CPU upload and one uniform array.
/// Uploads happen before encoding, so even disjoint GPU ranges cannot race CPU writes.
pub struct Commands<'a> {
    pub(crate) model: &'a Weights,
    pub(crate) selections: [Option<BufferBinding>; 8],
    arena: BufferHandle,
    upload: BufferHandle,
    uniforms: BufferHandle,
    pub(crate) cursor: u64,
    data: Vec<u8>,
    params: Vec<u8>,
    ops: Vec<(KernelDispatchPlan, Vec<BufferBinding>)>,
    size: u64,
}
const OPS_MAX: usize = 8192;
pub const UNIFORM_BYTES: u64 = OPS_MAX as u64 * ARG_BYTES;
pub const INPUT_BYTES: u64 = 4 * MIB;
pub const ARENA_BYTES: u64 = 64 * MIB;
impl<'a> Commands<'a> {
    /// Allocate one lane after reservation. Scratch is recycled only after a drain.
    pub fn new(model: &'a Weights) -> Result<Self> {
        let gpu = &model.gpu;
        Ok(Self {
            model,
            selections: Default::default(),
            arena: gpu.alloc_shared(Bytes(ARENA_BYTES))?,
            upload: gpu.alloc_shared(Bytes(INPUT_BYTES))?,
            uniforms: gpu.alloc_shared(Bytes(UNIFORM_BYTES))?,
            cursor: 0,
            size: ARENA_BYTES,
            data: Vec::new(),
            params: Vec::new(),
            ops: Vec::new(),
        })
    }
    pub fn upload(&mut self, data: &[u8]) -> Result<BufferBinding> {
        let start = self.data.len().next_multiple_of(16);
        let end = start.checked_add(data.len()).ok_or(Error::Limit)?;
        if end as u64 > INPUT_BYTES || data.is_empty() {
            return Err(Error::Limit);
        }
        self.data.resize(start, 0);
        self.data.extend_from_slice(data);
        assert_eq!(self.data.len(), end);
        assert!(start.is_multiple_of(16));
        Ok(BufferBinding {
            handle: self.upload.clone(),
            offset_bytes: Bytes(start as u64),
            extent_bytes: Bytes(data.len() as u64),
        })
    }
    pub fn floats(&mut self, v: &[f32]) -> Result<BufferBinding> {
        if v.len() as u64 > INPUT_BYTES / 4 {
            return Err(Error::Limit);
        }
        self.upload(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
    }
    pub(crate) fn scratch(&mut self, len: u64) -> Result<BufferBinding> {
        let start = self
            .cursor
            .checked_next_multiple_of(16)
            .ok_or(Error::Limit)?;
        let end = start.checked_add(len).ok_or(Error::Limit)?;
        if len == 0 || end > self.size {
            return Err(Error::Limit);
        }
        self.cursor = end;
        assert!(start.is_multiple_of(16));
        assert!(self.cursor > start);
        Ok(BufferBinding {
            handle: self.arena.clone(),
            offset_bytes: Bytes(start),
            extent_bytes: Bytes(len),
        })
    }
    pub(crate) fn op(
        &mut self,
        name: &str,
        args: Args,
        inputs: &[BufferBinding],
    ) -> Result<BufferBinding> {
        let signature = args.signature(name)?;
        if self.ops.len() >= OPS_MAX {
            return Err(Error::Limit);
        }
        let output = self.scratch(signature.bytes[0])?;
        self.record_op(name, args, signature, inputs, output.clone())?;
        Ok(output)
    }
    pub(crate) fn encode_into(
        &mut self,
        name: &str,
        args: Args,
        inputs: &[BufferBinding],
        output: BufferBinding,
    ) -> Result<()> {
        if self.ops.len() >= OPS_MAX {
            return Err(Error::Limit);
        }
        let signature = args.signature(name)?;
        self.record_op(name, args, signature, inputs, output)
    }
    fn record_op(
        &mut self,
        name: &str,
        args: Args,
        signature: Signature,
        inputs: &[BufferBinding],
        output: BufferBinding,
    ) -> Result<()> {
        let mut bindings = Vec::with_capacity(inputs.len() + 2);
        bindings.push(output);
        bindings.extend_from_slice(inputs);
        bindings.push(BufferBinding {
            handle: self.uniforms.clone(),
            offset_bytes: Bytes(self.params.len() as u64),
            extent_bytes: Bytes(ARG_BYTES),
        });
        if bindings.len() != signature.bytes.len()
            || bindings
                .iter()
                .zip(&signature.bytes)
                .any(|(b, n)| b.extent_bytes.0 < *n)
        {
            return Err(Error::Backend(BackendError::Bounds));
        }
        self.params.extend_from_slice(&args.bytes());
        let plan = KernelDispatchPlan {
            id: DispatchId::generate(&SystemIds),
            kernel_name: name.to_string(),
            grid_size: signature.grid,
            threadgroup_size: signature.threads,
            threadgroup_memory_bytes: Bytes(0),
            buffer_binding_count: u32::try_from(bindings.len())?,
        };
        self.ops.push((plan, bindings));
        assert!(self.params.len() as u64 <= UNIFORM_BYTES);
        assert!(self.cursor <= self.size);
        Ok(())
    }
    /// Allow several tiled layers in flight while leaving room for the next one.
    pub(crate) fn layer_fits(&self, rows: usize) -> bool {
        // Per row, at most four control stacks plus attention, experts and
        // seven history copies. Matrix dispatches are shared across rows.
        const ROW_OPS: usize = 128;
        const SHARED_OPS: usize = 64;
        assert!((1..=BATCH_LANES_MAX as usize).contains(&rows));
        assert!(self.ops.len() <= OPS_MAX);
        OPS_MAX - self.ops.len() >= rows * ROW_OPS + SHARED_OPS
    }
    fn enqueue(&self, range: std::ops::Range<usize>) -> Result<CommandBatchId> {
        let gpu = &self.model.gpu;
        let batch = gpu.begin_command_batch()?;
        for (p, b) in &self.ops[range] {
            if let Err(err) = gpu.encode_dispatch(batch, p, b) {
                gpu.discard_uncommitted(batch)?;
                return Err(err.into());
            }
        }
        if let Err(err) = gpu.commit_async(batch) {
            gpu.discard_uncommitted(batch)?;
            return Err(err.into());
        }
        Ok(batch)
    }
    fn submit(&self, split: bool) -> Result<Milliseconds> {
        let gpu = &self.model.gpu;
        if self.ops.is_empty() || (split && self.ops.len() < 2) {
            return Err(Error::InvalidConfig);
        }
        if !self.data.is_empty() {
            gpu.write_shared(&self.upload, Bytes(0), &self.data)?;
        }
        gpu.write_shared(&self.uniforms, Bytes(0), &self.params)?;
        // Only the submit/drain interval is exclusive. Other lanes may record concurrently.
        let _lock = self.model.submit_guard.lock().map_err(|_| Error::Busy)?;
        let end = self.ops.len();
        if !split {
            return Ok(gpu.wait_batch(self.enqueue(0..end)?)?);
        }
        // Ordered on the same queue. Never enqueue a token beyond unobserved EOS.
        let first = self.enqueue(0..end / 2)?;
        let second = self.enqueue(end / 2..end);
        let initial = gpu.wait_batch(first);
        let last = gpu.wait_batch(second?);
        initial?;
        Ok(last?)
    }
    pub(crate) fn greedy(&mut self, logits: BufferBinding) -> Result<u32> {
        let result = self.scratch(4)?;
        if self.ops.len() >= OPS_MAX || logits.extent_bytes.0 < u64::from(VOCAB) * 4 {
            return Err(Error::Limit);
        }
        let plan = KernelDispatchPlan {
            id: DispatchId::generate(&SystemIds),
            kernel_name: "k_argmax".into(),
            grid_size: [32, 1, 1],
            threadgroup_size: [32, 1, 1],
            threadgroup_memory_bytes: Bytes(0),
            buffer_binding_count: 2,
        };
        self.ops.push((plan, vec![result.clone(), logits]));
        self.drain(true)?;
        let mut bytes = [0; 4];
        self.model
            .gpu
            .read_shared(&result.handle, result.offset_bytes, &mut bytes)?;
        let id = u32::from_le_bytes(bytes);
        if id >= VOCAB {
            return Err(Error::NonFinite);
        }
        assert!(self.ops.is_empty());
        assert!(id < PADDED_VOCAB);
        Ok(id)
    }
    /// Storage faults need a completion point without recycling any live activations.
    pub(crate) fn checkpoint(&mut self) -> Result<()> {
        self.submit(false)?;
        self.ops.clear();
        self.params.clear();
        assert!(self.cursor <= self.size);
        assert!(self.data.len() as u64 <= INPUT_BYTES);
        Ok(())
    }
    /// Drain before reading. Scratch bindings are invalidated by the next recording.
    pub fn flush(&mut self) -> Result<Milliseconds> {
        self.drain(false)
    }
    fn drain(&mut self, split: bool) -> Result<Milliseconds> {
        let result = self.submit(split);
        self.ops.clear();
        self.data.clear();
        self.params.clear();
        self.cursor = 0;
        result
    }
    /// Read a completed activation and reject any nonfinite value.
    pub fn read(&self, b: &BufferBinding) -> Result<Vec<f32>> {
        if !self.ops.is_empty() {
            return Err(Error::Busy);
        }
        if b.extent_bytes.0 > self.size || !b.extent_bytes.0.is_multiple_of(4) {
            return Err(Error::Limit);
        }
        let mut data = vec![0; usize::try_from(b.extent_bytes.0)?];
        self.model
            .gpu
            .read_shared(&b.handle, b.offset_bytes, &mut data)?;
        let values: Vec<_> = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect();
        if !values.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }
        assert_eq!(4 * values.len(), data.len());
        assert!(b.extent_bytes.0 <= self.size);
        Ok(values)
    }
}

#[cfg(test)]
#[path = "mock.rs"]
mod mock;
