use crate::{
    MemoryProbe, Object, Result,
    buffer::Transfer,
    compiler::{self, Pipelines},
    dispatch::Batch,
};
use major_metal_core::{limits::*, ports::*, *};
use objc2::rc::autoreleasepool;
use objc2_metal::*;
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering},
    },
};

type Batches = HashMap<CommandBatchId, Batch>;
static SERIAL: AtomicU64 = AtomicU64::new(1);
const BATCHES_MAX: usize = BATCH_LANES_MAX as usize * METAL_INFLIGHT_CMDBUFS_MAX as usize;

/// One serial command queue with bounded batch lifetimes and an allocation ledger.
pub struct Metal {
    pub(crate) gpu: Object<dyn MTLDevice>,
    queue: Object<dyn MTLCommandQueue>,
    pub(crate) device: AppleSiliconDevice,
    pub(crate) pipelines: Pipelines,
    pub(crate) max_threads_per_tg: MTLSize,
    tier: MetalCapabilityTier,
    pub(crate) owner: u64,
    pub(crate) cap: u64,
    pub(crate) live: Arc<AtomicU64>,
    batches: Mutex<Batches>,
}
impl Metal {
    /// Initialize after host admission. Enforce the smaller of current limits and reservation.
    pub fn new(cap: Bytes) -> Result<Self> {
        autoreleasepool(|_| {
            let device = MemoryProbe
                .probe_device()
                .map_err(|_| BackendError::Device)?;
            let budget = MemoryBudget::admit(
                &device,
                Bytes(0),
                WeightFamily::Trellis,
                &Reservations::default(),
                &SystemIds,
            )
            .map_err(|_| BackendError::Allocation)?;
            if cap.0 == 0 || cap > budget.effective_wired_cap_bytes {
                return Err(BackendError::Allocation);
            }
            let gpu = MTLCreateSystemDefaultDevice().ok_or(BackendError::Device)?;
            let queue = gpu.newCommandQueue().ok_or(BackendError::Device)?;
            let max_threads_per_tg = gpu.maxThreadsPerThreadgroup();
            let (tier, pipelines) = compiler::build(&gpu, device.supports_metal4)?;
            let owner = SERIAL.fetch_add(1, Ordering::Relaxed);
            assert_ne!(owner, 0);
            assert!(cap.0 > 0);
            assert!(max_threads_per_tg.width > 0);
            Ok(Self {
                gpu,
                device,
                queue,
                tier,
                pipelines,
                max_threads_per_tg,
                owner,
                cap: cap.0,
                live: Arc::new(AtomicU64::new(0)),
                batches: Mutex::new(HashMap::new()),
            })
        })
    }
    pub(crate) fn lock(&self) -> Result<MutexGuard<'_, Batches>> {
        self.batches.lock().map_err(|_| BackendError::Command)
    }
}
impl ComputeBackend for Metal {
    fn capability_tier(&self) -> MetalCapabilityTier {
        self.tier
    }
    fn alloc_shared(&self, len: Bytes) -> Result<BufferHandle> {
        self.shared(len)
    }
    fn write_shared(&self, h: &BufferHandle, offset: Bytes, src: &[u8]) -> Result<()> {
        self.transfer(h, offset, Transfer::Write(src))
    }
    fn read_shared(&self, h: &BufferHandle, offset: Bytes, dst: &mut [u8]) -> Result<()> {
        self.transfer(h, offset, Transfer::Read(dst))
    }
    fn wrap_mmap_nocopy(&self, file: Arc<dyn MappedFile>) -> Result<BufferHandle> {
        self.wrap(file, &[])
    }
    fn wrap_mmap_tensors(&self, file: Arc<dyn MappedFile>, starts: &[u64]) -> Result<BufferHandle> {
        self.wrap(file, starts)
    }
    fn begin_command_batch(&self) -> Result<CommandBatchId> {
        autoreleasepool(|_| {
            let mut batches = self.lock()?;
            if batches.len() >= BATCHES_MAX {
                return Err(BackendError::Busy);
            }
            let id = CommandBatchId(SERIAL.fetch_add(1, Ordering::Relaxed));
            let b = Batch::new(self.queue.commandBuffer().ok_or(BackendError::Command)?)?;
            assert!(batches.insert(id, b).is_none());
            assert!(batches.len() <= BATCHES_MAX);
            Ok(id)
        })
    }
    fn encode_dispatch(
        &self,
        id: CommandBatchId,
        p: &KernelDispatchPlan,
        b: &[BufferBinding],
    ) -> Result<()> {
        autoreleasepool(|_| {
            let mut batches = self.lock()?;
            self.encode(batches.get_mut(&id).ok_or(BackendError::Command)?, p, b)
        })
    }
    fn encode_barrier(&self, id: CommandBatchId) -> Result<()> {
        autoreleasepool(|_| {
            self.lock()?
                .get_mut(&id)
                .ok_or(BackendError::Command)?
                .barrier()
        })
    }
    fn commit_async(&self, id: CommandBatchId) -> Result<()> {
        autoreleasepool(|_| {
            let mut batches = self.lock()?;
            if batches.values().filter(|x| x.submitted()).count()
                >= METAL_INFLIGHT_CMDBUFS_MAX as usize
            {
                return Err(BackendError::Busy);
            }
            batches.get_mut(&id).ok_or(BackendError::Command)?.commit()
        })
    }
    fn wait_batch(&self, id: CommandBatchId) -> Result<Milliseconds> {
        struct DrainGuard<'a> {
            metal: &'a Metal,
            id: CommandBatchId,
            active: bool,
        }
        impl Drop for DrainGuard<'_> {
            fn drop(&mut self) {
                if self.active
                    && let Ok(mut batches) = self.metal.batches.lock()
                    && let Some(batch) = batches.get_mut(&self.id)
                {
                    batch.cancel_drain();
                }
            }
        }
        autoreleasepool(|_| {
            let (command, started) = {
                let mut batches = self.lock()?;
                batches
                    .get_mut(&id)
                    .ok_or(BackendError::Command)?
                    .begin_drain()?
            };
            let mut guard = DrainGuard {
                metal: self,
                id,
                active: true,
            };
            // Release the registry lock while blocking on GPU completion so independent
            // threads can make progress; the batch stays registered to guard its buffers.
            command.waitUntilCompleted();
            let mut batch = {
                let mut batches = self.lock()?;
                let removed = batches.remove(&id).ok_or(BackendError::Command)?;
                guard.active = false;
                removed
            };
            batch.finish_drain(started)
        })
    }
    fn commit_and_wait(&self, id: CommandBatchId) -> Result<Milliseconds> {
        self.commit_async(id)?;
        self.wait_batch(id)
    }
    fn discard_uncommitted(&self, id: CommandBatchId) -> Result<()> {
        autoreleasepool(|_| {
            let mut batches = self.lock()?;
            if batches.get(&id).is_none_or(Batch::submitted) {
                return Err(BackendError::Command);
            }
            batches.remove(&id);
            Ok(())
        })
    }
}
