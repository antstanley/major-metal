use crate::{Object, Result, device::Metal, mmap::Mapping};
use block2::RcBlock;
use major_metal_core::{Bytes, ports::*};
use objc2::rc::autoreleasepool;
use objc2_metal::*;
use std::{
    ffi::c_void,
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

pub(crate) struct Allocation {
    pub raw: Object<dyn MTLBuffer>,
    windows: Vec<(usize, Object<dyn MTLBuffer>)>,
    pub mapping: Option<Arc<dyn MappedFile>>,
    pub logical: Bytes,
    pub owner: u64,
    pub access: AtomicU64,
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
        if n == 0 {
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
        autoreleasepool(|_| {
            if logical.0 > self.gpu.maxBufferLength() as u64 {
                return Err(BackendError::Allocation);
            }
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
                windows: Vec::new(),
                logical,
                owner: self.owner,
                access: AtomicU64::new(0),
                charge,
            })))
        })
    }
    pub(crate) fn wrap(&self, file: Arc<dyn MappedFile>, starts: &[u64]) -> Result<BufferHandle> {
        autoreleasepool(|_| {
            let backing = (&*file as &dyn std::any::Any)
                .downcast_ref::<Mapping>()
                .ok_or(BackendError::Mapping)?;
            let logical = backing.len_bytes();
            let charge = self.reserve(logical)?;
            let page = self.device.page_size_bytes;
            let len = usize::try_from(charge.bytes).map_err(|_| BackendError::Bounds)?;
            let ptr =
                NonNull::new(backing.data.as_ptr().cast_mut()).ok_or(BackendError::Mapping)?;
            if page != backing.page_size_bytes()
                || !ptr.addr().get().is_multiple_of(page as usize)
                || !len.is_multiple_of(page as usize)
            {
                return Err(BackendError::Mapping);
            }
            assert!(len >= backing.data.len());
            assert!(len - backing.data.len() < page as usize);
            let max = self.gpu.maxBufferLength();
            let page = page as usize;
            let ranges = segments(starts, max, len, page)?;
            // Capture a cloned Arc<dyn MappedFile> inside the Metal deallocator block so
            // the backing mmap stays alive until Metal releases every no-copy MTLBuffer.
            let hold = file.clone();
            let dealloc = RcBlock::new(move |_ptr: NonNull<c_void>, _len: usize| {
                let _keep = &hold;
            });
            let view = |start: usize, size: usize| -> Result<Object<dyn MTLBuffer>> {
                assert!(start.is_multiple_of(page));
                assert!(size <= len - start);
                // SAFETY: Darwin backs each page of this private, unlinked APFS clone.
                // The last view may include page padding excluded by logical bounds.
                // Metal copies and retains `dealloc`, which owns a Send + Sync Arc to
                // the mapping until every no-copy buffer has been deallocated.
                unsafe {
                    self.gpu
                        .newBufferWithBytesNoCopy_length_options_deallocator(
                            ptr.add(start).cast(),
                            size,
                            MTLResourceOptions::StorageModeShared,
                            Some(&dealloc),
                        )
                }
                .ok_or(BackendError::Mapping)
            };
            let raw = view(0, ranges[0].1)?;
            let mut windows = Vec::new();
            for &(start, n) in &ranges[1..] {
                windows.push((start, view(start, n)?));
            }
            Ok(BufferHandle(Arc::new(Allocation {
                raw,
                mapping: Some(file),
                windows,
                logical,
                owner: self.owner,
                access: AtomicU64::new(0),
                charge,
            })))
        })
    }
    pub(crate) fn allocation<'a>(&self, h: &'a BufferHandle) -> Result<&'a Allocation> {
        let a =
            h.0.downcast_ref::<Allocation>()
                .ok_or(BackendError::Binding)?;
        if a.owner != self.owner {
            return Err(BackendError::Binding);
        }
        assert!(a.logical.0 <= a.charge.bytes);
        assert!(a.charge.bytes >= a.raw.length() as u64);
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
        if let Some(file) = &a.mapping {
            if let Transfer::Read(dst) = transfer {
                // Mapped files are immutable and unlinked, so concurrent GPU reads are
                // safe once the conflict check passes; release the lock before copying.
                drop(batches);
                assert_eq!(range.len(), dst.len());
                assert!(range.end <= file.as_slice().len());
                dst.copy_from_slice(&file.as_slice()[range]);
                return Ok(());
            }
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

impl Allocation {
    pub(crate) fn resolve(&self, slot: &BufferBinding) -> Result<(&Object<dyn MTLBuffer>, usize)> {
        let r = slot
            .offset_bytes
            .range(slot.extent_bytes, self.logical)
            .map_err(|_| BackendError::Bounds)?;
        if r.end <= self.raw.length() {
            return Ok((&self.raw, r.start));
        }
        for (base, view) in &self.windows {
            if r.start >= *base && r.end - base <= view.length() {
                assert!(r.start - base < view.length());
                assert!(self.mapping.is_some());
                return Ok((view, r.start - base));
            }
        }
        Err(BackendError::Bounds)
    }
}

/// GPU views overlap by at most one read-only page at a tensor boundary.
/// Account for physical pages once even though the device has two addresses.
fn segments(starts: &[u64], max: usize, len: usize, page: usize) -> Result<Vec<(usize, usize)>> {
    if max < page || !max.is_multiple_of(page) || starts.len() > 8192 || !starts.is_sorted() {
        return Err(BackendError::Bounds);
    }
    let mut pieces = Vec::new();
    let mut start = 0;
    while len - start > max {
        let end = start + max;
        let split = starts.partition_point(|n| *n <= end as u64);
        let boundary = if starts.is_empty() {
            end
        } else {
            let i = split.checked_sub(1).ok_or(BackendError::Bounds)?;
            usize::try_from(starts[i]).map_err(|_| BackendError::Bounds)?
        };
        let next = boundary / page * page;
        if next <= start || pieces.len() >= 8192 {
            return Err(BackendError::Bounds);
        }
        assert!(boundary <= end);
        assert!(next > start);
        pieces.push((start, boundary.next_multiple_of(page) - start));
        start = next;
    }
    pieces.push((start, len - start));
    Ok(pieces)
}
