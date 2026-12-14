use crate::{Object, Result, device::Metal, mmap::Mapping};
use major_metal_core::{Bytes, ports::*};
use objc2_metal::*;
use std::{
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

pub(crate) struct Allocation {
    pub raw: Object<dyn MTLBuffer>,
    pub mapping: Option<Arc<dyn MappedFile>>,
    pub logical: Bytes,
    pub owner: u64,
    charge: Charge,
}
struct Charge {
    live: Arc<AtomicU64>,
    bytes: u64,
}
impl Drop for Charge {
    fn drop(&mut self) {
        let old = self.live.fetch_sub(self.bytes, Ordering::AcqRel);
        assert!(old >= self.bytes);
        assert!(self.bytes > 0);
    }
}
impl Metal {
    fn reserve(&self, len: Bytes) -> Result<Charge> {
        let n = self
            .device
            .rounded(len)
            .map_err(|_| BackendError::Bounds)?
            .0;
        if n == 0 || n > self.gpu.maxBufferLength() as u64 {
            return Err(BackendError::Allocation);
        }
        self.live
            .try_update(Ordering::AcqRel, Ordering::Acquire, |old| {
                old.checked_add(n).filter(|v| *v <= self.cap)
            })
            .map_err(|_| BackendError::Allocation)?;
        assert!(n >= len.0);
        assert!(n <= self.cap);
        Ok(Charge {
            bytes: n,
            live: self.live.clone(),
        })
    }
    pub fn allocation_bytes(&self) -> Bytes {
        Bytes(self.live.load(Ordering::Acquire))
    }
    pub(crate) fn shared(&self, logical: Bytes) -> Result<BufferHandle> {
        let charge = self.reserve(logical)?;
        let len = usize::try_from(charge.bytes).map_err(|_| BackendError::Bounds)?;
        let raw = self
            .gpu
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or(BackendError::Allocation)?;
        assert_eq!(raw.length(), len);
        assert!(logical.0 <= charge.bytes);
        Ok(BufferHandle(Arc::new(Allocation {
            raw,
            mapping: None,
            logical,
            owner: self.owner,
            charge,
        })))
    }
    pub(crate) fn wrap(&self, file: Arc<dyn MappedFile>) -> Result<BufferHandle> {
        let backing = (&*file as &dyn std::any::Any)
            .downcast_ref::<Mapping>()
            .ok_or(BackendError::Mapping)?;
        let logical = backing.len_bytes();
        let charge = self.reserve(logical)?;
        let page = self.device.page_size_bytes;
        let len = usize::try_from(charge.bytes).map_err(|_| BackendError::Bounds)?;
        let ptr = NonNull::new(backing.data.as_ptr().cast_mut()).ok_or(BackendError::Mapping)?;
        if page != backing.page_size_bytes()
            || !ptr.addr().get().is_multiple_of(page as usize)
            || !len.is_multiple_of(page as usize)
        {
            return Err(BackendError::Mapping);
        }
        assert!(len >= backing.data.len());
        assert!(len - backing.data.len() < page as usize);
        // SAFETY: Only our unlinked read-only mmap qualifies. Darwin backs the partial
        // last page, but all CPU and shader spans are restricted to logical bytes.
        // Allocation drops the Metal buffer before its mapping. Batches retain both.
        let raw = unsafe {
            self.gpu
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    ptr.cast(),
                    len,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }
        .ok_or(BackendError::Mapping)?;
        Ok(BufferHandle(Arc::new(Allocation {
            raw,
            mapping: Some(file),
            logical,
            owner: self.owner,
            charge,
        })))
    }
    pub(crate) fn allocation<'a>(&self, h: &'a BufferHandle) -> Result<&'a Allocation> {
        let a =
            h.0.downcast_ref::<Allocation>()
                .ok_or(BackendError::Binding)?;
        if a.owner != self.owner {
            return Err(BackendError::Binding);
        }
        assert!(a.logical.0 <= a.charge.bytes);
        assert_eq!(a.charge.bytes, a.raw.length() as u64);
        Ok(a)
    }
    pub(crate) fn transfer(
        &self,
        h: &BufferHandle,
        offset: Bytes,
        transfer: Transfer<'_>,
    ) -> Result<()> {
        let batches = self.lock()?;
        if batches.values().any(|batch| batch.contains(h)) {
            return Err(BackendError::Busy);
        }
        let a = self.allocation(h)?;
        let n = match &transfer {
            Transfer::Write(s) => s.len(),
            Transfer::Read(s) => s.len(),
        };
        let range = offset
            .range(Bytes(n as u64), a.logical)
            .map_err(|_| BackendError::Bounds)?;
        if a.mapping.is_some() && matches!(transfer, Transfer::Write(_)) {
            return Err(BackendError::Binding);
        }
        assert!(range.end <= a.raw.length());
        assert_eq!(range.len(), n);
        // SAFETY: The device lock excludes CPU access and new encodes, and the allocation
        // is absent from every pending batch. External slices cannot alias our private
        // shared buffer. Mapped inputs are only copied out, never mutated.
        unsafe {
            let p = a.raw.contents().as_ptr().cast::<u8>().add(range.start);
            match transfer {
                Transfer::Read(dst) => std::ptr::copy(p, dst.as_mut_ptr(), n),
                Transfer::Write(src) => std::ptr::copy_nonoverlapping(src.as_ptr(), p, n),
            }
        }
        Ok(())
    }
}
pub(crate) enum Transfer<'a> {
    Read(&'a mut [u8]),
    Write(&'a [u8]),
}

// SAFETY: Metal resources support cross-thread retain/release. The only access
// to the allocation's contents is serialized by its issuing device registry.
unsafe impl Send for Allocation {}
// SAFETY: Allocation never exposes the buffer or contents to callers. The device
// rejects foreign handles and checks for GPU conflicts under the same lock.
unsafe impl Sync for Allocation {}
