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

#[test]
#[ignore = "requires a local GGUF, Metal and APFS"]
fn live_mount() {
    let w = load();
    let config = KvCacheConfig {
        kv_mode: KvMode::WhtKv4,
        max_context_tokens: Tokens(64),
        kv_disk_spill: false,
    };
    let mut original = KvCache::new(&w, config).unwrap();
    let mut commands = Commands::new(&w).unwrap();
    for id in [32269, 11] {
        commands.prefill_token(&mut original, id).unwrap()
    }
    let mut f = tempfile::NamedTempFile::new().unwrap();
    original.pack(&w, 0, "hello", &mut f).unwrap();
    let file = open_mmap(f.path()).unwrap();
    let mount = SharedPrefixMount::open(&w, file, 2, config).unwrap();
    drop(f);
    let mut restored = KvCache::new(&w, config).unwrap();
    restored.attach(&w, &mount.prefix).unwrap();
    assert!(restored.attach(&w, &mount.prefix).is_err());
    drop(mount);
    let a = commands.forward(&mut original, 150770, false, 0.).unwrap();
    let b = commands.forward(&mut restored, 150770, false, 0.).unwrap();
    assert_eq!(a, b);
}

#[test]
#[ignore = "requires a local GGUF, APFS and Metal"]
fn live_paged() {
    let w = load();
    let config = KvCacheConfig {
        kv_mode: KvMode::WhtKv4,
        max_context_tokens: Tokens(64),
        kv_disk_spill: false,
    };
    let mut original = KvCache::new(&w, config).unwrap();
    let mut commands = Commands::new(&w).unwrap();
    for id in [32269, 11] {
        commands.prefill_token(&mut original, id).unwrap()
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.ikv");
    let mut file = std::fs::File::create(&path).unwrap();
    original.pack(&w, 0, "demo", &mut file).unwrap();
    drop(file);
    let digest = ikv::digest(&std::fs::read(path).unwrap());
    let data = test_index(digest);
    let a = commands.forward(&mut original, 150770, false, 0.).unwrap();
    let b = commands.forward(&mut original, 0, false, 0.).unwrap();
    for pre in [false, true] {
        let cfg = ChunkPoolConfig {
            ikv_dir: ".".into(),
            router_index_path: "router.idx".into(),
            anchor_chunk_label: None,
            top_chunks: 1,
            max_active_tokens: Tokens(64),
            ram_budget_bytes: Bytes(8 * MIB),
            paged_slab_enabled: true,
            slab_pages: Pages(64),
            far_v_u3: true,
            preload_chunks: pre,
        };
        let store = major_metal_metal::ApfsStore(dir.path().into());
        let pool = CartridgePool::new(
            cfg,
            Router::load(&data).unwrap(),
            Arc::new(store),
            w.fingerprint(),
            KvMode::WhtKv4,
            SparseIndexConfig {
                enabled: true,
                ..Default::default()
            },
        )
        .unwrap();
        let mut cache = pool
            .select("foo", Tokens(2))
            .unwrap()
            .mount(&w, config)
            .unwrap();
        let x = commands.forward(&mut cache, 150770, false, 0.).unwrap();
        assert!(a == x, "first step, preload={pre}");
        let y = commands.forward(&mut cache, 0, false, 0.).unwrap();
        assert!(b == y, "second step, preload={pre}");
        let stats = cache.slab_stats(&w).unwrap().unwrap();
        assert_eq!(stats.decode_slab_hits, 64);
        assert_eq!(stats.decode_slab_misses, 64);
    }
}

fn test_index(digest: [u8; 32]) -> Vec<u8> {
    let chunk = irx::Chunk {
        label: "demo".into(),
        file: "a.ikv".into(),
        digest,
    };
    let note = irx::Note {
        filename: "test.md".into(),
        chunk: 0,
    };
    let mut builder = IndexBuilder::new(vec![chunk], vec![note]).unwrap();
    builder.add(0, "foo").unwrap();
    builder.finish("example").unwrap()
}

#[test]
#[ignore = "requires Majorana-1S and Apple Silicon"]
fn live_batch() {
    let w = load();
    let config = KvCacheConfig {
        kv_mode: KvMode::Fp16,
        max_context_tokens: Tokens(64),
        kv_disk_spill: false,
    };
    let mut c = Commands::new(&w).unwrap();
    for n in [2, 16] {
        let mut a = KvCache::new(&w, config).unwrap();
        let mut b = KvCache::new(&w, config).unwrap();
        let ids = vec![32269; n];
        assert_eq!(c.prefill(&mut a, &ids).unwrap(), n);
        let tiled = c.forward(&mut a, 11, true, 0.).unwrap();
        for &id in &ids {
            c.prefill_token(&mut b, id).unwrap()
        }
        let scalar = c.forward(&mut b, 11, true, 0.).unwrap();
        let mut report = ParityReport::new(ReferenceEngine::LlamaCppMach, &SystemIds);
        report.compare(&scalar, &tiled, 0.01).unwrap();
        eprintln!("batch {n} {report:?}");
        assert!(report.passed);
    }
}

#[test]
#[ignore = "requires a local GGUF and Apple Silicon"]
fn live_lanes() {
    let w = load();
    let run = |id: u32, barrier: Option<&std::sync::Barrier>| {
        let kv = KvCache::new(
            &w,
            KvCacheConfig {
                kv_mode: KvMode::Kv8,
                max_context_tokens: Tokens(64),
                kv_disk_spill: false,
            },
        )
        .unwrap();
        let mut lane = Lane::new(&w, kv, Tokens(32)).unwrap();
        let request = Request {
            prompt: &[id],
            sampling: SamplingParams {
                temperature: 0.,
                ..Default::default()
            },
            stops: &[],
            max_tokens: Tokens(3),
        };
        if let Some(b) = barrier {
            b.wait();
        }
        let mut ids = vec![];
        lane.generate(request, |event| {
            ids.extend(event);
            true
        })
        .unwrap();
        assert_eq!(lane.context().len(), 3);
        ids
    };
    let first = run(32269, None);
    let second = run(150770, None);
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let other = scope.spawn(|| run(150770, Some(&barrier)));
        assert_eq!(run(32269, Some(&barrier)), first);
        assert_eq!(other.join().unwrap(), second);
    });
}
