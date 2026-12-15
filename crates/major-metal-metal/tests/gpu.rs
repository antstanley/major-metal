#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used)]
use major_metal_core::{limits::*, ports::*, *};
use major_metal_metal::{MemoryProbe, Metal, open_mmap};
fn binding(handle: &BufferHandle, n: u64) -> BufferBinding {
    BufferBinding {
        handle: handle.clone(),
        offset_bytes: Bytes(0),
        extent_bytes: Bytes(n),
    }
}
#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn gpu_argmax_and_hazards() {
    let d = MemoryProbe.probe_device().unwrap();
    eprintln!("{d:?}");
    let gpu = Metal::new(Bytes(4 * MIB)).unwrap();
    let out = gpu.alloc_shared(Bytes(4)).unwrap();
    let len = u64::from(VOCAB) * 4;
    let input = gpu.alloc_shared(Bytes(len)).unwrap();
    let mut data = vec![0f32; VOCAB as usize];
    data[40] = 3.;
    data[72] = 3.;
    let bytes: Vec<u8> = data.into_iter().flat_map(f32::to_le_bytes).collect();
    gpu.write_shared(&input, Bytes(0), &bytes).unwrap();
    let mut bindings = [binding(&out, 4), binding(&input, len)];
    let plan = KernelDispatchPlan {
        id: DispatchId::generate(&SystemIds),
        kernel_name: "k_argmax".into(),
        grid_size: [32, 1, 1],
        threadgroup_size: [32, 1, 1],
        threadgroup_memory_bytes: Bytes(0),
        buffer_binding_count: 2,
    };
    let b = gpu.begin_command_batch().unwrap();
    bindings[1].extent_bytes = Bytes(len - 1);
    assert!(gpu.encode_dispatch(b, &plan, &bindings).is_err());
    bindings[1].extent_bytes = Bytes(len);
    gpu.encode_dispatch(b, &plan, &bindings).unwrap();
    gpu.encode_barrier(b).unwrap();
    assert_eq!(
        gpu.write_shared(&input, Bytes(0), &bytes),
        Err(BackendError::Busy)
    );
    gpu.commit_async(b).unwrap();
    assert!(gpu.discard_uncommitted(b).is_err());
    gpu.wait_batch(b).unwrap();
    let mut result = [0; 4];
    gpu.read_shared(&out, Bytes(0), &mut result).unwrap();
    assert_eq!(u32::from_le_bytes(result), 40);
    assert!(gpu.read_shared(&out, Bytes(1), &mut result).is_err());
    let b = gpu.begin_command_batch().unwrap();
    gpu.discard_uncommitted(b).unwrap();
    assert!(gpu.commit_async(b).is_err());
    assert!(gpu.alloc_shared(Bytes(4 * MIB)).is_err());
}
#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn no_copy_read_only() {
    let gpu = Metal::new(Bytes(MIB)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("data");
    std::fs::write(&path, b"123").unwrap();
    let file = open_mmap(path).unwrap();
    let h = gpu.wrap_mmap_nocopy(file).unwrap();
    assert!(gpu.write_shared(&h, Bytes(0), b"321").is_err());
    let mut out = [0; 3];
    gpu.read_shared(&h, Bytes(0), &mut out).unwrap();
    assert_eq!(&out, b"123");
    assert!(gpu.read_shared(&h, Bytes(1), &mut out).is_err());
    drop(h);
    assert_eq!(gpu.allocation_bytes(), Bytes(0));
}
