use crate::{Metal, Object, Result, buffer::Allocation, compiler::PipelineInfo};
use major_metal_core::{
    Milliseconds,
    abi::{ARG_BYTES, Args, Signature},
    limits::*,
    ports::*,
};
use objc2::rc::autoreleasepool;
use objc2_metal::*;
use std::{
    io::Write,
    sync::{Arc, atomic::Ordering},
    time::Instant,
};

const DISPATCHES_MAX: usize = 65536;
const SLOTS_MAX: usize = METAL_BUFFER_BINDINGS_MAX as usize;
const OUTPUT: u64 = 1;
const UNIFORM: u64 = 2;

type ResolvedSlots<'a> = [Option<(&'a Object<dyn MTLBuffer>, usize)>; SLOTS_MAX];

pub(crate) struct Batch {
    command: Object<dyn MTLCommandBuffer>,
    encoder: Option<Object<dyn MTLComputeCommandEncoder>>,
    handles: Vec<BufferHandle>,
    started: Option<Instant>,
    draining: bool,
    dispatches: usize,
}
// SAFETY: No encoder or command escapes Batch except `command` cloned for unlocked
// waitUntilCompleted while `draining` prevents concurrent drains. Metal command buffers
// have no thread affinity.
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
            draining: false,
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
    pub fn begin_drain(&mut self) -> Result<(Object<dyn MTLCommandBuffer>, Instant)> {
        if self.draining {
            return Err(BackendError::Command);
        }
        let started = self.started.ok_or(BackendError::Command)?;
        assert!(self.encoder.is_none());
        assert!(!self.draining);
        self.draining = true;
        Ok((self.command.clone(), started))
    }
    pub fn cancel_drain(&mut self) {
        self.draining = false;
    }
    pub fn finish_drain(&mut self, started: Instant) -> Result<Milliseconds> {
        assert!(self.draining);
        assert!(self.encoder.is_none());
        self.started = None;
        if self.command.status() != MTLCommandBufferStatus::Completed
            || self.command.error().is_some()
        {
            // Ignore stderr write errors because a closed pipe must never panic
            // after GPU completion or poison the device batch registry.
            let _ = writeln!(
                std::io::stderr(),
                "Metal command failure {:?}",
                self.command.error()
            );
            return Err(BackendError::Command);
        }
        assert!(self.started.is_none());
        Ok(Milliseconds(started.elapsed().as_secs_f64() * 1000.))
    }
}
impl Drop for Batch {
    fn drop(&mut self) {
        autoreleasepool(|_| {
            if let Some(enc) = self.encoder.take() {
                enc.endEncoding();
            }
            // Wait whenever `finish_drain` has not cleared `started`, even if
            // `draining` was set before an unwind or poisoned re-lock.
            if self.started.is_some() {
                self.command.waitUntilCompleted();
            }
        });
    }
}

fn size(d: [u32; 3]) -> MTLSize {
    MTLSize {
        width: d[0] as usize,
        height: d[1] as usize,
        depth: d[2] as usize,
    }
}

impl Metal {
    fn signature<'a>(
        &self,
        p: &KernelDispatchPlan,
        b: &'a [BufferBinding],
    ) -> Result<(Signature, Option<&'a Allocation>)> {
        if p.kernel_name == "k_argmax" {
            return Ok((
                Signature {
                    grid: [32, 1, 1],
                    threads: [32, 1, 1],
                    bytes: vec![4, 4 * VOCAB as u64],
                },
                None,
            ));
        }
        let last = b.last().ok_or(BackendError::Binding)?;
        let a = self.allocation(&last.handle)?;
        // A uniform allocation can never have been a GPU destination. CPU writes
        // are excluded by the registry until all referencing commands complete.
        if a.access.load(Ordering::Relaxed) == OUTPUT
            || a.mapping.is_some()
            || last.extent_bytes.0 != ARG_BYTES
        {
            return Err(BackendError::Binding);
        }
        let range = last
            .offset_bytes
            .range(last.extent_bytes, a.logical)
            .map_err(|_| BackendError::Bounds)?;
        assert_eq!(range.len(), 64);
        assert!(range.end <= a.raw.length());
        // SAFETY: The lock excludes all writers, and the complete uniform allocation
        // is CPU-owned, initialized, bounds checked and permanently GPU read-only.
        let bytes = unsafe {
            a.raw
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(range.start)
                .cast::<[u8; 64]>()
                .read_unaligned()
        };
        let sig = Args::read(&bytes).signature(&p.kernel_name)?;
        Ok((sig, Some(a)))
    }
    fn validate<'a>(
        &self,
        p: &KernelDispatchPlan,
        b: &'a [BufferBinding],
    ) -> Result<Option<&'a Allocation>> {
        if p.buffer_binding_count > METAL_BUFFER_BINDINGS_MAX
            || p.buffer_binding_count as usize != b.len()
        {
            return Err(BackendError::Binding);
        }
        let (shape, uniform) = self.signature(p, b)?;
        if b.len() != shape.bytes.len() {
            return Err(BackendError::Binding);
        }
        for (slot, n) in b.iter().zip(shape.bytes) {
            if slot.extent_bytes.0 < n || !slot.offset_bytes.0.is_multiple_of(16) {
                return Err(BackendError::Bounds);
            }
        }
        if p.grid_size != shape.grid
            || p.threadgroup_size != shape.threads
            || p.threadgroup_memory_bytes.0 != 0
        {
            return Err(BackendError::Grid);
        }
        assert!(!b.is_empty());
        assert!(!p.threadgroup_size.contains(&0));
        Ok(uniform)
    }
    fn check_grid_limits(
        &self,
        pipeline: &PipelineInfo,
        p: &KernelDispatchPlan,
    ) -> Result<MTLSize> {
        let threads = size(p.threadgroup_size);
        let limits = self.max_threads_per_tg;
        let total_threads = threads
            .width
            .checked_mul(threads.height)
            .and_then(|v| v.checked_mul(threads.depth))
            .ok_or(BackendError::Grid)?;
        let max_mem = self
            .device
            .max_threadgroup_memory_bytes
            .0
            .min(METAL_THREADGROUP_BYTES_MAX);
        if threads.width > limits.width
            || threads.height > limits.height
            || threads.depth > limits.depth
            || total_threads > pipeline.max_total_threads
            || pipeline
                .static_tg_mem_bytes
                .checked_add(p.threadgroup_memory_bytes.0)
                .is_none_or(|n| n > max_mem)
        {
            return Err(BackendError::Grid);
        }
        assert!(!p.grid_size.contains(&0));
        assert!(pipeline.static_tg_mem_bytes <= max_mem);
        Ok(threads)
    }
    fn resolve_slots<'a>(
        &self,
        b: &'a [BufferBinding],
        has_uniform: bool,
    ) -> Result<(ResolvedSlots<'a>, &'a Allocation)> {
        assert!(!b.is_empty());
        assert!(b.len() <= SLOTS_MAX);
        if has_uniform && Arc::ptr_eq(&b[0].handle.0, &b[b.len() - 1].handle.0) {
            return Err(BackendError::Binding);
        }
        let mut resolved: ResolvedSlots<'a> = [None; SLOTS_MAX];
        let output = &b[0];
        let output_alloc = self.allocation(&output.handle)?;
        let output_range = output
            .offset_bytes
            .range(output.extent_bytes, output_alloc.logical)
            .map_err(|_| BackendError::Bounds)?;
        for (i, slot) in b.iter().enumerate() {
            let a = self.allocation(&slot.handle)?;
            let range = slot
                .offset_bytes
                .range(slot.extent_bytes, a.logical)
                .map_err(|_| BackendError::Bounds)?;
            if i == 0 && (a.mapping.is_some() || a.access.load(Ordering::Relaxed) == UNIFORM) {
                return Err(BackendError::Binding);
            }
            if i > 0
                && Arc::ptr_eq(&output.handle.0, &slot.handle.0)
                && output_range.start < range.end
                && range.start < output_range.end
            {
                return Err(BackendError::Binding);
            }
            let (view, start) = a.resolve(slot)?;
            assert!(start < view.length());
            resolved[i] = Some((view, start));
        }
        Ok((resolved, output_alloc))
    }
    pub(crate) fn encode(
        &self,
        batch: &mut Batch,
        p: &KernelDispatchPlan,
        b: &[BufferBinding],
    ) -> Result<()> {
        let uniform = self.validate(p, b)?;
        if batch.dispatches >= DISPATCHES_MAX {
            return Err(BackendError::Busy);
        }
        let pipeline = self
            .pipelines
            .get(p.kernel_name.as_str())
            .ok_or(BackendError::Binding)?;
        let enc = batch.encoder.as_ref().ok_or(BackendError::Command)?;
        let threads = self.check_grid_limits(pipeline, p)?;
        let (resolved, output_alloc) = self.resolve_slots(b, uniform.is_some())?;
        // All validation and resolution succeeded; commit access tags and Metal state infallibly.
        output_alloc.access.store(OUTPUT, Ordering::Relaxed);
        if let Some(uniform_alloc) = uniform {
            uniform_alloc.access.store(UNIFORM, Ordering::Relaxed);
        }
        enc.setComputePipelineState(&pipeline.state);
        for (i, slot) in resolved.iter().take(b.len()).enumerate() {
            let Some((view, start)) = *slot else {
                unreachable!("all validated bindings are resolved before encoding");
            };
            assert!(start < view.length());
            assert!(i < SLOTS_MAX);
            // SAFETY: All slots have validated signature, ownership, range, rights and alignment.
            // The registry retains every resource until discard or command completion.
            unsafe {
                enc.setBuffer_offset_atIndex(Some(view), start, i);
            }
        }
        enc.dispatchThreads_threadsPerThreadgroup(size(p.grid_size), threads);
        for slot in b {
            if !batch.contains(&slot.handle) {
                batch.handles.push(slot.handle.clone());
            }
        }
        batch.dispatches += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    #[ignore = "requires Apple Silicon and Metal"]
    fn batch_cancel_drain_and_drop_waits_for_committed_command() {
        autoreleasepool(|_| {
            let gpu = MTLCreateSystemDefaultDevice().unwrap();
            let queue = gpu.newCommandQueue().unwrap();
            let cmd = queue.commandBuffer().unwrap();
            let mut batch = Batch::new(cmd).unwrap();
            batch.commit().unwrap();
            let (_cmd, _started) = batch.begin_drain().unwrap();
            assert_eq!(batch.begin_drain().err(), Some(BackendError::Command));
            batch.cancel_drain();
            let (cmd_handle, _started) = batch.begin_drain().unwrap();
            // Dropping a batch while `draining == true` and `started.is_some()` must still
            // synchronize completion before releasing resources.
            drop(batch);
            assert_eq!(cmd_handle.status(), MTLCommandBufferStatus::Completed);
        });
    }
}
