#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used)] // Test fixture setup uses externally supplied files.
use major_metal_core::{limits::*, ports::*, *};
use major_metal_metal::{MemoryProbe, Metal, open_mmap};
use major_metal_runtime::*;
use std::sync::Arc;

fn trace(index: u32) -> Vec<u8> {
    let path = std::path::PathBuf::from(std::env::var_os("MAJOR_METAL_TRACE").unwrap());
    std::fs::read(path.join(index.to_string())).unwrap()
}
fn close(actual: &[f32], index: u32) {
    let expected = trace(index);
    assert_eq!(expected.len(), 4 * actual.len());
    let max = actual
        .iter()
        .zip(expected.as_chunks::<4>().0)
        .map(|(x, y)| (x - f32::from_le_bytes(*y)).abs())
        .fold(0f32, f32::max);
    eprintln!("row {index} error {max} actual {:?}", &actual[..3]);
    assert!(max < 0.005);
}
fn load() -> Weights {
    let path = std::env::var_os("MAJOR_METAL_MODEL").unwrap();
    let file = open_mmap(path).unwrap();
    let g = parse_gguf(file.as_slice()).unwrap();
    let d = MemoryProbe.probe_device().unwrap();
    let budget = MemoryBudget::plan(
        &d,
        &g.manifest,
        &Reservations {
            host_bytes: Bytes(256 * MIB),
            prefill_scratch_bytes: Bytes(ARENA_BYTES + INPUT_BYTES + UNIFORM_BYTES),
            ..Default::default()
        },
    )
    .unwrap();
    let gpu = Metal::new(budget.effective_wired_cap_bytes).unwrap();
    Weights::bind(Arc::new(gpu), file.clone(), g).unwrap()
}
#[test]
#[ignore = "requires a Majorana-1S GGUF and CPU reference tensors for Hello"]
fn live_trellis_projections() {
    let w = load();
    let mut c = Commands::new(&w).unwrap();
    let emb = c.trellis_embed(&[32269]).unwrap();
    let ids = c.upload(&trace(115)).unwrap();
    let x = c.upload(&trace(25)).unwrap();
    let k = c.trellis("blk.0.attn_k", &x, &ids, 1, None).unwrap();
    let rel = c.trellis("blk.0.attn_rel", &x, &ids, 1, None).unwrap();
    let x = c.upload(&trace(109).repeat(16)).unwrap();
    let gate = c
        .trellis("blk.0.ffn_gate_up_exps", &x, &ids, 8, None)
        .unwrap();
    let x = c.upload(&trace(135)).unwrap();
    let down = c.trellis("blk.0.ffn_down_exps", &x, &ids, 8, None).unwrap();
    let x = c.upload(&trace(10462)).unwrap();
    let head: Vec<_> = (0..3)
        .map(|i| c.trellis("output", &x, &ids, 1, Some(i)).unwrap())
        .collect();
    c.flush().unwrap();
    for (b, n) in [
        (&emb, 0),
        (&k, 26),
        (&rel, 54),
        (&gate, 124),
        (&down, 136),
        (&head[0], 10463),
        (&head[1], 10464),
        (&head[2], 10466),
    ] {
        close(&c.read(b).unwrap(), n);
    }
}
#[test]
#[ignore = "requires a Majorana-1S GGUF and CPU reference tensors for Hello"]
fn live_forward() {
    let w = load();
    let mut c = Commands::new(&w).unwrap();
    let mut kv = KvCache::new(
        &w,
        KvCacheConfig {
            kv_mode: KvMode::Fp16,
            max_context_tokens: Tokens(64),
            kv_disk_spill: false,
        },
    )
    .unwrap();
    let y = c.forward(&mut kv, 32269, false, 0.).unwrap();
    let mut report = ParityReport::new(ReferenceEngine::LlamaCppMach, &SystemIds);
    let reference: Vec<_> = trace(10480)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|a| f32::from_le_bytes(*a))
        .collect();
    report.compare(&reference, &y, 0.01).unwrap();
    eprintln!(
        "CPU {}, Metal {}, {report:?}",
        argmax(&reference).unwrap(),
        argmax(&y).unwrap()
    );
    assert!(report.passed);
}

#[test]
#[ignore = "requires MAJOR_METAL_DUMP containing teacher-forced CPU logits"]
fn live_prefix() {
    let w = load();
    let mut cache = KvCache::new(
        &w,
        KvCacheConfig {
            kv_mode: KvMode::Fp16,
            max_context_tokens: Tokens(64),
            kv_disk_spill: false,
        },
    )
    .unwrap();
    let dump = std::fs::File::open(std::env::var_os("MAJOR_METAL_DUMP").unwrap()).unwrap();
    let report = check_dump(&w, &mut cache, dump, ReferenceEngine::LlamaCppMach, 0.01).unwrap();
    eprintln!("{report:?}");
    assert!(report.passed);
}
