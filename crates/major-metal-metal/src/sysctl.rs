use major_metal_core::{ports::*, *};
use objc2_metal::*;
use std::ffi::CStr;

pub(crate) fn number(key: &CStr) -> std::result::Result<u64, CoreError> {
    let mut value = 0u64;
    let mut size = size_of::<u64>();
    assert_eq!(size, 8);
    assert!(!key.is_empty());
    // SAFETY: key is NUL-terminated. The initialized, aligned output has eight writable
    // bytes. The kernel updates size. No replacement value is provided.
    let rc = unsafe {
        libc::sysctlbyname(
            key.as_ptr(),
            (&raw mut value).cast(),
            &raw mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || !matches!(size, 4 | 8) {
        return Err(CoreError::InvalidDevice);
    }
    Ok(value)
}
/// Read-only host probe. The optional tier is confirmed separately by compiling pipelines.
pub struct MemoryProbe;
impl SystemMemoryProbe for MemoryProbe {
    fn probe_device(&self) -> std::result::Result<AppleSiliconDevice, CoreError> {
        let gpu = MTLCreateSystemDefaultDevice().ok_or(CoreError::InvalidDevice)?;
        if !gpu.hasUnifiedMemory() || !gpu.supportsFamily(MTLGPUFamily::Metal3) {
            return Err(CoreError::InvalidDevice);
        }
        let physical = number(c"hw.memsize")?;
        let wired = number(c"iogpu.wired_limit_mb")?
            .checked_mul(limits::MIB)
            .ok_or(CoreError::InvalidDevice)?;
        let recommended = gpu.recommendedMaxWorkingSetSize();
        let max = gpu.maxThreadgroupMemoryLength();
        if recommended == 0 || physical == 0 || max == 0 {
            return Err(CoreError::InvalidDevice);
        }
        assert!(max > 0);
        assert!(recommended > 0);
        Ok(AppleSiliconDevice {
            id: DeviceId::generate(&SystemIds),
            name: gpu.name().to_string(),
            unified_memory_bytes: Bytes(physical),
            recommended_working_set_bytes: Bytes(recommended),
            wired_limit_override_bytes: Bytes(wired),
            max_threadgroup_memory_bytes: Bytes(max as u64),
            page_size_bytes: crate::mmap::page_size().map_err(|_| CoreError::InvalidDevice)?,
            supports_metal4: gpu.supportsFamily(MTLGPUFamily::Apple10)
                && gpu.supportsFamily(MTLGPUFamily::Metal4),
        })
    }
}
