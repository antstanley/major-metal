use crate::{Metal, Object, Result};
use major_metal_core::{Milliseconds, limits::*, ports::*};
use objc2_metal::*;
use std::{sync::Arc, time::Instant};
const DISPATCHES_MAX: usize = 65536;

pub(crate) struct Batch {
    command: Object<dyn MTLCommandBuffer>,
    encoder: Option<Object<dyn MTLComputeCommandEncoder>>,
    handles: Vec<BufferHandle>,
    started: Option<Instant>,
    dispatches: usize,
}
// SAFETY: No encoder or command escapes Batch. The device mutex serializes every
// encoder call, submission and wait. Metal command buffers have no thread affinity.
unsafe impl Send for Batch {}
impl Batch {
    pub fn new(command: Object<dyn MTLCommandBuffer>) -> Result<Self> {
        let encoder = command
            .computeCommandEncoder()
            .ok_or(BackendError::Command)?;
        Ok(Self {
            command,
            encoder: Some(encoder),
            handles: Vec::new(),
            started: None,
            dispatches: 0,
        })
    }
    pub fn contains(&self, h: &BufferHandle) -> bool {
        self.handles.iter().any(|item| Arc::ptr_eq(&h.0, &item.0))
    }
    pub fn submitted(&self) -> bool {
        self.started.is_some()
    }
    pub fn barrier(&self) -> Result<()> {
        self.encoder
            .as_ref()
            .ok_or(BackendError::Command)?
            .memoryBarrierWithScope(MTLBarrierScope::Buffers);
        Ok(())
    }
    pub fn commit(&mut self) -> Result<()> {
        self.encoder
            .take()
            .ok_or(BackendError::Command)?
            .endEncoding();
        self.started = Some(Instant::now());
        self.command.commit();
        Ok(())
    }
    pub fn drain(&mut self) -> Result<Milliseconds> {
        let start = self.started.take().ok_or(BackendError::Command)?;
        self.command.waitUntilCompleted();
        if self.command.status() != MTLCommandBufferStatus::Completed
            || self.command.error().is_some()
        {
            return Err(BackendError::Command);
        }
        assert!(self.encoder.is_none());
        assert!(self.started.is_none());
        Ok(Milliseconds(start.elapsed().as_secs_f64() * 1000.))
    }
}
impl Drop for Batch {
    fn drop(&mut self) {
        if let Some(enc) = self.encoder.take() {
            enc.endEncoding();
        }
        if self.started.is_some() {
            self.command.waitUntilCompleted();
        }
    }
}

fn size(d: [u32; 3]) -> MTLSize {
    MTLSize {
        width: d[0] as usize,
        height: d[1] as usize,
        depth: d[2] as usize,
    }
}
fn validate(p: &KernelDispatchPlan, bindings: &[BufferBinding]) -> Result<()> {
    if p.buffer_binding_count > METAL_BUFFER_BINDINGS_MAX
        || p.buffer_binding_count as usize != bindings.len()
    {
        return Err(BackendError::Binding);
    }
    let required: &[u64] = match p.kernel_name.as_str() {
        "k_argmax" => &[4, 4 * VOCAB as u64],
        _ => return Err(BackendError::Binding),
    };
    if bindings.len() != required.len() {
        return Err(BackendError::Binding);
    }
    for (binding, &n) in bindings.iter().zip(required) {
        if binding.extent_bytes.0 < n || !binding.offset_bytes.0.is_multiple_of(16) {
            return Err(BackendError::Bounds);
        }
    }
    if p.grid_size != [32, 1, 1]
        || p.threadgroup_size != [32, 1, 1]
        || p.threadgroup_memory_bytes.0 != 0
    {
        return Err(BackendError::Grid);
    }
    assert_eq!(bindings.len(), required.len());
    assert!(!bindings.is_empty());
    Ok(())
}
impl Metal {
    pub(crate) fn encode(
        &self,
        batch: &mut Batch,
        p: &KernelDispatchPlan,
        b: &[BufferBinding],
    ) -> Result<()> {
        validate(p, b)?;
        if batch.dispatches >= DISPATCHES_MAX {
            return Err(BackendError::Busy);
        }
        let pipeline = self
            .pipelines
            .get(p.kernel_name.as_str())
            .ok_or(BackendError::Binding)?;
        let enc = batch.encoder.as_ref().ok_or(BackendError::Command)?;
        let threads = size(p.threadgroup_size);
        let limits = self.gpu.maxThreadsPerThreadgroup();
        let memory = pipeline.staticThreadgroupMemoryLength() as u64;
        let max = self
            .device
            .max_threadgroup_memory_bytes
            .0
            .min(METAL_THREADGROUP_BYTES_MAX);
        if threads.width > limits.width
            || threads.height > limits.height
            || threads.depth > limits.depth
            || threads.width * threads.height * threads.depth
                > pipeline.maxTotalThreadsPerThreadgroup()
            || memory
                .checked_add(p.threadgroup_memory_bytes.0)
                .is_none_or(|n| n > max)
        {
            return Err(BackendError::Grid);
        }
        for (i, slot) in b.iter().enumerate() {
            let a = self.allocation(&slot.handle)?;
            slot.offset_bytes
                .range(slot.extent_bytes, a.logical)
                .map_err(|_| BackendError::Bounds)?;
            if i == 0 && a.mapping.is_some() {
                return Err(BackendError::Binding);
            }
            if i > 0 && Arc::ptr_eq(&b[0].handle.0, &slot.handle.0) {
                let output = &b[0];
                if output.offset_bytes.0 < slot.offset_bytes.0 + slot.extent_bytes.0
                    && slot.offset_bytes.0 < output.offset_bytes.0 + output.extent_bytes.0
                {
                    return Err(BackendError::Binding);
                }
            }
        }
        assert!(!p.grid_size.contains(&0));
        assert!(memory <= max);
        enc.setComputePipelineState(pipeline);
        for (i, slot) in b.iter().enumerate() {
            let a = self.allocation(&slot.handle)?;
            let start = usize::try_from(slot.offset_bytes.0).map_err(|_| BackendError::Bounds)?;
            assert!(start < a.raw.length());
            assert!(i < METAL_BUFFER_BINDINGS_MAX as usize);
            batch.handles.push(slot.handle.clone());
            // SAFETY: All slots have validated signature, ownership, range, rights and alignment.
            // The registry retains every resource until discard or command completion.
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&a.raw), start, i);
            }
        }
        enc.dispatchThreads_threadsPerThreadgroup(size(p.grid_size), threads);
        batch.dispatches += 1;
        Ok(())
    }
}
