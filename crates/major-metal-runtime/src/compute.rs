use crate::{Directory, Error, Fv51, Gguf, Result};
use major_metal_core::{abi::*, limits::*, ports::*, *};
use std::sync::Arc;

pub(crate) struct QuantWeight {
    pub binding: BufferBinding,
    pub width: u32,
    pub height: u32,
    pub experts: u32,
    pub tag: u32,
    pub length: u64,
    pub is_output: bool,
}

pub(crate) struct TrellisWeight {
    pub codes: BufferBinding,
    pub desc: BufferBinding,
    pub signs: BufferBinding,
    pub scales: BufferBinding,
    pub gamma: BufferBinding,
    pub scale: BufferBinding,
    pub lut: BufferBinding,
    pub rbs: BufferBinding,
    pub args: Args,
    pub rot_out: u32,
    pub moe: bool,
    pub is_attn_output: bool,
    pub is_grouped: bool,
}

pub(crate) enum ProjWeight {
    Trellis(Box<TrellisWeight>),
    Quant(QuantWeight),
    Fv51(Box<crate::fv51_ops::Fv51Weight>),
}

#[derive(Default)]
pub(crate) struct LayerWeights {
    pub attn_res_query: Option<BufferBinding>,
    pub attn_norm: Option<BufferBinding>,
    pub attn_inp_norm: [Option<BufferBinding>; 3],
    pub attn_q_clip: Option<BufferBinding>,
    pub attn_rel_clip: Option<BufferBinding>,
    pub attn_rel_bias: Option<BufferBinding>,
    pub exp_probs_b: Option<BufferBinding>,
    pub loop_msg_query: Option<BufferBinding>,
    pub ffn_res_query: Option<BufferBinding>,
    pub ffn_norm: Option<BufferBinding>,
    pub attn_sink_proj: Option<QuantWeight>,
    pub ffn_gate_inp: Option<QuantWeight>,
    pub loop_ctrl: [[Option<QuantWeight>; 3]; 4],
    pub attn_q: Option<ProjWeight>,
    pub attn_k: Option<ProjWeight>,
    pub attn_v: Option<ProjWeight>,
    pub attn_gate: Option<ProjWeight>,
    pub attn_rel: Option<ProjWeight>,
    pub attn_output: Option<ProjWeight>,
    pub attn_k_conv_proj: Option<ProjWeight>,
    pub attn_v_conv_proj: Option<ProjWeight>,
    pub ffn_gate_up_exps: Option<ProjWeight>,
    pub ffn_down_exps: Option<ProjWeight>,
}

#[derive(Default)]
pub(crate) struct ResolvedWeights {
    pub layers: Vec<LayerWeights>,
    pub token_embd_norm: Option<BufferBinding>,
    pub output_res_query: Option<BufferBinding>,
    pub output_norm: Option<BufferBinding>,
    pub token_embd_quant: Option<QuantWeight>,
    pub token_embd_trellis: Option<[BufferBinding; 6]>,
    pub output_quant: Option<QuantWeight>,
    pub output_trellis_groups: [Option<TrellisWeight>; 3],
    pub output_trellis_head: Option<[BufferBinding; 3]>,
    pub fv51: Option<crate::fv51_ops::Fv51Globals>,
}

impl ResolvedWeights {
    fn resolve(model: &Weights) -> Self {
        let mut layers = Vec::with_capacity(LAYERS as usize);
        for i in 0..LAYERS {
            let p = format!("blk.{i}");
            let proj = |name: &str| match model.manifest.weight_family {
                WeightFamily::Trellis => model
                    .resolve_trellis(&format!("{p}.{name}"), None)
                    .ok()
                    .map(|w| ProjWeight::Trellis(Box::new(w))),
                WeightFamily::BlockQuant => model
                    .resolve_quant(&format!("{p}.{name}.weight"))
                    .ok()
                    .map(ProjWeight::Quant),
                WeightFamily::Fv51 => model.resolve_fv51(i, name).ok(),
            };
            let axes = ["q", "k", "v", "ffn"];
            let slots = ["down", "forget", "gain"];
            let loop_ctrl = std::array::from_fn(|a| {
                std::array::from_fn(|s| {
                    model
                        .resolve_quant(&format!("{p}.loop_{}_ctrl_{}.weight", axes[a], slots[s]))
                        .ok()
                })
            });
            layers.push(LayerWeights {
                attn_res_query: model.tensor(&format!("{p}.attn_res_query.weight")).ok(),
                attn_norm: model.tensor(&format!("{p}.attn_norm.weight")).ok(),
                attn_inp_norm: [
                    model.tensor(&format!("{p}.attn_q_inp_norm.weight")).ok(),
                    model.tensor(&format!("{p}.attn_k_inp_norm.weight")).ok(),
                    model.tensor(&format!("{p}.attn_v_inp_norm.weight")).ok(),
                ],
                attn_q_clip: model.tensor(&format!("{p}.attn_q_clip.weight")).ok(),
                attn_rel_clip: model.tensor(&format!("{p}.attn_rel_clip.weight")).ok(),
                attn_rel_bias: model.tensor(&format!("{p}.attn_rel_bias.weight")).ok(),
                exp_probs_b: model.tensor(&format!("{p}.exp_probs_b.bias")).ok(),
                loop_msg_query: model.tensor(&format!("{p}.loop_msg_query.weight")).ok(),
                ffn_res_query: model.tensor(&format!("{p}.ffn_res_query.weight")).ok(),
                ffn_norm: model.tensor(&format!("{p}.ffn_norm.weight")).ok(),
                attn_sink_proj: model
                    .resolve_quant(&format!("{p}.attn_sink_proj.weight"))
                    .ok(),
                ffn_gate_inp: model
                    .resolve_quant(&format!("{p}.ffn_gate_inp.weight"))
                    .ok(),
                loop_ctrl,
                attn_q: proj("attn_q"),
                attn_k: proj("attn_k"),
                attn_v: proj("attn_v"),
                attn_gate: proj("attn_gate"),
                attn_rel: proj("attn_rel"),
                attn_output: proj("attn_output"),
                attn_k_conv_proj: proj("attn_k_conv_proj"),
                attn_v_conv_proj: proj("attn_v_conv_proj"),
                ffn_gate_up_exps: proj("ffn_gate_up_exps"),
                ffn_down_exps: proj("ffn_down_exps"),
            });
        }
        let token_embd_trellis = (|| -> Result<[BufferBinding; 6]> {
            Ok([
                model.tensor("token_embd.trellis_codes")?,
                model.tensor("token_embd.trellis_rows")?,
                model.tensor("token_embd.trellis_desc")?,
                model.tensor("token_embd.trellis_scale")?,
                model.tensor("token_embd.trellis_signs")?,
                model.tensor("token_embd.trellis_lut")?,
            ])
        })()
        .ok();
        let output_trellis_head = (|| -> Result<[BufferBinding; 3]> {
            Ok([
                model.tensor("output.trellis_dense")?,
                model.tensor("output.trellis_rs")?,
                model.tensor("output.trellis_idx")?,
            ])
        })()
        .ok();
        Self {
            layers,
            token_embd_norm: model.tensor("token_embd_norm.weight").ok(),
            output_res_query: model.tensor("output_res_query.weight").ok(),
            output_norm: model.tensor("output_norm.weight").ok(),
            token_embd_quant: model.resolve_quant("token_embd.weight").ok(),
            token_embd_trellis,
            output_quant: model.resolve_quant("output.weight").ok(),
            output_trellis_groups: [
                model.resolve_trellis("output", Some(0)).ok(),
                model.resolve_trellis("output", Some(1)).ok(),
                model.resolve_trellis("output", Some(2)).ok(),
            ],
            output_trellis_head,
            fv51: model.resolve_fv51_globals().ok(),
        }
    }
}

/// State that only a model without embedded metadata has.
pub(crate) struct Companion {
    /// Controls that were reordered at load, and their offsets in that buffer.
    pub converted: BufferHandle,
    pub directory: Directory,
    /// BLAKE3 digest of the separate vocabulary file.
    pub vocabulary: [u8; 32],
}

/// Resident model. A mapped weight handle belongs to exactly one device.
pub struct Weights {
    pub(crate) gpu: Arc<dyn ComputeBackend>,
    pub(crate) handle: BufferHandle,
    pub(crate) batcher: crate::batching::Batcher,
    pub(crate) resolved: ResolvedWeights,
    file: Arc<dyn MappedFile>,
    companion: Option<Companion>,
    source: std::sync::OnceLock<[u8; 32]>,
    submit_guard: std::sync::Mutex<()>,
    pub directory: Directory,
    pub manifest: ModelManifest,
}
impl Weights {
    /// Fingerprint includes the tokenizer and all weights. Cache only for this immutable mapping.
    pub fn fingerprint(&self) -> [u8; 32] {
        let vocabulary = self.companion.as_ref().map(|c| &c.vocabulary);
        *self.source.get_or_init(|| {
            major_metal_format::ikv::source_digest(self.file.as_slice(), vocabulary)
        })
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
        Self::map(gpu, file, model.directory, model.manifest, None)
    }
    /// Bind a Neutrino-2 mapping. `vocabulary` is the BLAKE3 digest of its `tokenizer.json`.
    pub fn bind_fv51(
        gpu: Arc<dyn ComputeBackend>,
        file: Arc<dyn MappedFile>,
        model: Fv51<'_>,
        vocabulary: [u8; 32],
    ) -> Result<Self> {
        if !std::ptr::eq(model.bytes, file.as_slice())
            || model.manifest.file_size_bytes != file.len_bytes()
        {
            return Err(Error::Provenance);
        }
        let converted = gpu.alloc_shared(Bytes(FV51_CONVERTED_BYTES))?;
        gpu.write_shared(&converted, Bytes(0), &model.converted)?;
        assert_eq!(model.converted.len() as u64, FV51_CONVERTED_BYTES);
        assert_eq!(model.manifest.weight_family, WeightFamily::Fv51);
        let companion = Companion {
            converted,
            directory: model.converted_directory,
            vocabulary,
        };
        Self::map(gpu, file, model.directory, model.manifest, Some(companion))
    }
    fn map(
        gpu: Arc<dyn ComputeBackend>,
        file: Arc<dyn MappedFile>,
        directory: Directory,
        manifest: ModelManifest,
        companion: Option<Companion>,
    ) -> Result<Self> {
        let mut starts: Vec<_> = directory.values().map(|t| t.offset).collect();
        starts.sort_unstable();
        let handle = gpu.wrap_mmap_tensors(file.clone(), &starts)?;
        assert!(!directory.is_empty());
        assert!(manifest.file_size_bytes.0 > 0);
        let mut weights = Self {
            gpu,
            handle,
            file,
            companion,
            batcher: Default::default(),
            resolved: ResolvedWeights::default(),
            source: Default::default(),
            submit_guard: std::sync::Mutex::new(()),
            directory,
            manifest,
        };
        weights.resolved = ResolvedWeights::resolve(&weights);
        assert_eq!(weights.resolved.layers.len(), LAYERS as usize);
        Ok(weights)
    }
    pub(crate) fn layer_weights(&self, physical: u8) -> Result<&LayerWeights> {
        self.resolved
            .layers
            .get(usize::from(physical))
            .ok_or(Error::Missing)
    }
    pub(crate) fn tensor(&self, name: &str) -> Result<BufferBinding> {
        let (handle, t, limit) = self.locate(name)?;
        assert!(t.length > 0);
        assert!(t.offset <= limit);
        Ok(BufferBinding {
            handle: handle.clone(),
            offset_bytes: Bytes(t.offset),
            extent_bytes: Bytes(t.length),
        })
    }
    /// Find the buffer that holds a tensor: the file mapping or the converted controls.
    pub(crate) fn locate(&self, name: &str) -> Result<(&BufferHandle, &crate::Tensor, u64)> {
        if let Some(t) = self.directory.get(name) {
            return Ok((&self.handle, t, self.manifest.file_size_bytes.0));
        }
        let companion = self.companion.as_ref().ok_or(Error::Missing)?;
        let t = companion.directory.get(name).ok_or(Error::Missing)?;
        Ok((&companion.converted, t, FV51_CONVERTED_BYTES))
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
        let byte_len = v.len().checked_mul(4).ok_or(Error::Limit)?;
        let start = self.data.len().next_multiple_of(16);
        let end = start.checked_add(byte_len).ok_or(Error::Limit)?;
        if end as u64 > INPUT_BYTES || v.is_empty() {
            return Err(Error::Limit);
        }
        self.data.resize(start, 0);
        self.data.reserve(byte_len);
        for x in v {
            self.data.extend_from_slice(&x.to_le_bytes());
        }
        assert_eq!(self.data.len(), end);
        assert!(start.is_multiple_of(16));
        Ok(BufferBinding {
            handle: self.upload.clone(),
            offset_bytes: Bytes(start as u64),
            extent_bytes: Bytes(byte_len as u64),
        })
    }
    pub(crate) fn upload_u32s(&mut self, v: &[u32]) -> Result<BufferBinding> {
        let byte_len = v.len().checked_mul(4).ok_or(Error::Limit)?;
        let start = self.data.len().next_multiple_of(16);
        let end = start.checked_add(byte_len).ok_or(Error::Limit)?;
        if end as u64 > INPUT_BYTES || v.is_empty() {
            return Err(Error::Limit);
        }
        self.data.resize(start, 0);
        self.data.reserve(byte_len);
        for x in v {
            self.data.extend_from_slice(&x.to_le_bytes());
        }
        assert_eq!(self.data.len(), end);
        assert!(start.is_multiple_of(16));
        Ok(BufferBinding {
            handle: self.upload.clone(),
            offset_bytes: Bytes(start as u64),
            extent_bytes: Bytes(byte_len as u64),
        })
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
            id: DispatchId::next_fast(),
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
        // Per row, at most four control stacks plus causal convolutions, attention,
        // sparse/slab planning and seven history copies. Elementwise & matrix ops are batched.
        const ROW_OPS: usize = 80;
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
            id: DispatchId::next_fast(),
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
    /// Discard uncommitted commands, uploads, scratch cursor and cached sparse selections.
    pub(crate) fn abort_recording(&mut self) {
        self.ops.clear();
        self.data.clear();
        self.params.clear();
        self.cursor = 0;
        self.selections = Default::default();
    }
    /// Storage faults need a completion point without recycling any live activations.
    pub(crate) fn checkpoint(&mut self) -> Result<()> {
        let result = self.submit(false);
        self.ops.clear();
        self.params.clear();
        assert!(self.cursor <= self.size);
        assert!(self.data.len() as u64 <= INPUT_BYTES);
        result.map(|_| ())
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
        self.selections = Default::default();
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
