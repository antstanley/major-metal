//! Safe adapter interfaces. Buffer ownership and batch lifetimes stay with the backend.
use crate::*;
use std::any::Any;
use std::sync::Arc;
/// A device-specific allocation. The backend must validate ownership on each use.
#[derive(Clone)]
pub struct BufferHandle(pub Arc<dyn Any + Send + Sync>);
/// A unique batch within the issuing backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CommandBatchId(pub u64);
/// Optional acceleration is advertised only after all pipeline probes pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalCapabilityTier {
    Metal3Simdgroup,
    Metal4TensorOps,
}
/// A checked launch. Buffer positions are part of each kernel's signature.
#[derive(Debug, Clone)]
pub struct KernelDispatchPlan {
    pub id: DispatchId,
    pub kernel_name: String,
    pub grid_size: [u32; 3],
    pub threadgroup_size: [u32; 3],
    pub threadgroup_memory_bytes: Bytes,
    pub buffer_binding_count: u32,
}
/// Portable failure reasons without any Objective-C handles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendError {
    Device,
    Compilation(String),
    Allocation,
    Mapping,
    Bounds,
    Binding,
    Grid,
    Busy,
    Command,
    NonFinite,
}
/// Storage failure. Changed instances must be re-opened and re-verified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreError {
    InvalidName,
    Io,
    Changed,
    Bounds,
}
/// Instantaneous pressure. Critical admission remains latched until rechecked on normal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPressureState {
    Normal,
    Warning,
    Critical,
}
/// A logical file view. Implementing this trait confers no DMA guarantees.
pub trait MappedFile: std::any::Any + Send + Sync {
    fn len_bytes(&self) -> Bytes;
    fn as_slice(&self) -> &[u8];
    fn page_size_bytes(&self) -> u32;
}

/// Immutable snapshot of hardware limits.
pub trait SystemMemoryProbe: Send + Sync {
    fn probe_device(&self) -> Result<AppleSiliconDevice, CoreError>;
}

/// All commands retain their resources until discard or completion.
pub trait ComputeBackend: Send + Sync {
    fn capability_tier(&self) -> MetalCapabilityTier;
    fn alloc_shared(&self, len: Bytes) -> Result<BufferHandle, BackendError>;
    fn write_shared(
        &self,
        dst: &BufferHandle,
        offset: Bytes,
        src: &[u8],
    ) -> Result<(), BackendError>;
    fn read_shared(
        &self,
        src: &BufferHandle,
        offset: Bytes,
        dst: &mut [u8],
    ) -> Result<(), BackendError>;
    fn wrap_mmap_nocopy(
        &self,
        file: std::sync::Arc<dyn MappedFile>,
    ) -> Result<BufferHandle, BackendError>;
    /// Supply tensor boundaries so devices can split a large mapping without
    /// crossing a matrix. Backends without a per-view size limit need no split.
    fn wrap_mmap_tensors(
        &self,
        file: Arc<dyn MappedFile>,
        _starts: &[u64],
    ) -> Result<BufferHandle, BackendError> {
        self.wrap_mmap_nocopy(file)
    }
    fn begin_command_batch(&self) -> Result<CommandBatchId, BackendError>;
    fn encode_dispatch(
        &self,
        batch: CommandBatchId,
        plan: &KernelDispatchPlan,
        bindings: &[BufferBinding],
    ) -> Result<(), BackendError>;
    fn encode_barrier(&self, batch: CommandBatchId) -> Result<(), BackendError>;
    fn commit_async(&self, batch: CommandBatchId) -> Result<(), BackendError>;
    fn wait_batch(&self, batch: CommandBatchId) -> Result<Milliseconds, BackendError>;
    fn commit_and_wait(&self, batch: CommandBatchId) -> Result<Milliseconds, BackendError>;
    fn discard_uncommitted(&self, batch: CommandBatchId) -> Result<(), BackendError>;
}

#[derive(Clone)]
pub struct BufferBinding {
    pub handle: BufferHandle,
    pub offset_bytes: Bytes,
    pub extent_bytes: Bytes,
}

/// Opens an immutable instance by relative name.
pub trait CartridgeStore: Send + Sync {
    fn open(&self, chunk_name: &str) -> Result<Box<dyn CartridgeReader>, StoreError>;
}

/// Exact uncached reads with invalidation on mutation.
pub trait CartridgeReader: Send + Sync {
    fn len_bytes(&self) -> Bytes;
    fn read_slice_uncached(&self, offset: Bytes, out: &mut [u8]) -> Result<(), StoreError>;
}

/// Private append-only storage for complete FP16 pages in a single lane.
pub trait SpillFile: CartridgeReader {
    fn append(&mut self, offset: Bytes, page: &[u8]) -> Result<(), StoreError>;
}

/// The first serialized callback reports the current state.
pub trait MemoryPressureObserver: Send + Sync {
    fn current_state(&self) -> MemoryPressureState;
    fn subscribe(
        &self,
        on_change: Box<dyn Fn(MemoryPressureState) + Send + Sync>,
    ) -> Result<(), CoreError>;
}
