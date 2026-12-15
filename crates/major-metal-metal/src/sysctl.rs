use major_metal_core::{ports::*, *};
use objc2::rc::autoreleasepool;
use objc2_metal::*;
use std::ffi::CStr;

const SYSCTL_BUFFER_BYTES: usize = 8;

fn decode_sysctl_number(bytes: &[u8; SYSCTL_BUFFER_BYTES], size: usize) -> Option<u64> {
    assert_eq!(bytes.len(), SYSCTL_BUFFER_BYTES);
    match size {
        4 => {
            let raw = [bytes[0], bytes[1], bytes[2], bytes[3]];
            Some(u64::from(u32::from_ne_bytes(raw)))
        }
        8 => Some(u64::from_ne_bytes(*bytes)),
        _ => None,
    }
}

fn read_sysctl(key: &CStr) -> std::io::Result<u64> {
    let mut bytes = [0u8; SYSCTL_BUFFER_BYTES];
    let mut size = bytes.len();
    assert_eq!(size, SYSCTL_BUFFER_BYTES);
    assert!(!key.is_empty());
    // SAFETY: key is NUL-terminated. `bytes` has eight writable bytes and the
    // kernel updates `size` to the written byte count. No replacement value is provided.
    let rc = unsafe {
        libc::sysctlbyname(
            key.as_ptr(),
            bytes.as_mut_ptr().cast(),
            &raw mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    decode_sysctl_number(&bytes, size)
        .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::InvalidData))
}

pub(crate) fn number(key: &CStr) -> std::result::Result<u64, CoreError> {
    read_sysctl(key).map_err(|_| CoreError::InvalidDevice)
}

/// Read-only host probe. The optional tier is confirmed separately by compiling pipelines.
pub struct MemoryProbe;
impl SystemMemoryProbe for MemoryProbe {
    fn probe_device(&self) -> std::result::Result<AppleSiliconDevice, CoreError> {
        autoreleasepool(|_| {
            let gpu = MTLCreateSystemDefaultDevice().ok_or(CoreError::InvalidDevice)?;
            if !gpu.hasUnifiedMemory() || !gpu.supportsFamily(MTLGPUFamily::Metal3) {
                return Err(CoreError::InvalidDevice);
            }
            let physical = number(c"hw.memsize")?;
            let wired_mb = match read_sysctl(c"iogpu.wired_limit_mb") {
                Ok(mb) => mb,
                // Absent override key means macOS uses its default GPU wired limit.
                Err(err) if err.raw_os_error() == Some(libc::ENOENT) => 0,
                Err(_) => return Err(CoreError::InvalidDevice),
            };
            let wired = wired_mb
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
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_sysctl_number_handles_4_and_8_byte_values() {
        let mut buf4 = [0xAAu8; SYSCTL_BUFFER_BYTES];
        buf4[..4].copy_from_slice(&0x1234_5678u32.to_ne_bytes());
        assert_eq!(decode_sysctl_number(&buf4, 4), Some(0x1234_5678));

        let buf8 = 0x0123_4567_89AB_CDEFu64.to_ne_bytes();
        assert_eq!(decode_sysctl_number(&buf8, 8), Some(0x0123_4567_89AB_CDEF));
        assert_eq!(
            decode_sysctl_number(&u64::MAX.to_ne_bytes(), 8),
            Some(u64::MAX)
        );
    }

    #[test]
    fn decode_sysctl_number_rejects_unexpected_sizes() {
        let buf = [0u8; SYSCTL_BUFFER_BYTES];
        for size in [0usize, 1, 2, 3, 5, 6, 7, 9, 16] {
            assert_eq!(decode_sysctl_number(&buf, size), None);
        }
    }
}
