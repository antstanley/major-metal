//! Deterministic test adapter for transfer, growth, and command lifetime checks.
#![allow(clippy::unwrap_used)]
use super::*;
use crate::{KvCache, KvCacheConfig, SharedPrefixMount};
use std::{
    collections::HashMap,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};
type DeviceResult<T> = std::result::Result<T, BackendError>;
struct File(Vec<u8>);
impl MappedFile for File {
    fn len_bytes(&self) -> Bytes {
        Bytes(self.0.len() as u64)
    }
    fn as_slice(&self) -> &[u8] {
        &self.0
    }
    fn page_size_bytes(&self) -> u32 {
        4096
    }
}
#[derive(Default)]
struct Batch {
    submitted: bool,
    copies: Vec<(BufferBinding, BufferBinding)>,
}
#[derive(Default)]
struct Mock {
    batches: Mutex<HashMap<CommandBatchId, Batch>>,
    serial: AtomicU64,
    reject: AtomicU64,
}
fn storage(h: &BufferHandle) -> DeviceResult<&Mutex<Vec<u8>>> {
    h.0.downcast_ref().ok_or(BackendError::Binding)
}
fn bytes(b: &BufferBinding) -> DeviceResult<std::ops::Range<usize>> {
    let n = storage(&b.handle)?.lock().unwrap().len();
    b.offset_bytes
        .range(b.extent_bytes, Bytes(n as u64))
        .map_err(|_| BackendError::Bounds)
}
impl ComputeBackend for Mock {
    fn capability_tier(&self) -> MetalCapabilityTier {
        MetalCapabilityTier::Metal3Simdgroup
    }
    fn alloc_shared(&self, len: Bytes) -> DeviceResult<BufferHandle> {
        if len.0 > ARENA_BYTES || len.0 == 0 {
            return Err(BackendError::Allocation);
        }
        Ok(BufferHandle(Arc::new(Mutex::new(vec![
            0u8;
            usize::try_from(
                len.0
            )
            .unwrap()
        ]))))
    }
    fn read_shared(&self, h: &BufferHandle, at: Bytes, dst: &mut [u8]) -> DeviceResult<()> {
        let buf = storage(h)?.lock().unwrap();
        let r = at
            .range(Bytes(dst.len() as u64), Bytes(buf.len() as u64))
            .map_err(|_| BackendError::Bounds)?;
        dst.copy_from_slice(&buf[r]);
        Ok(())
    }
    fn write_shared(&self, h: &BufferHandle, at: Bytes, src: &[u8]) -> DeviceResult<()> {
        let mut buf = storage(h)?.lock().unwrap();
        let r = at
            .range(Bytes(src.len() as u64), Bytes(buf.len() as u64))
            .map_err(|_| BackendError::Bounds)?;
        buf[r].copy_from_slice(src);
        Ok(())
    }
    fn wrap_mmap_nocopy(&self, _: Arc<dyn MappedFile>) -> DeviceResult<BufferHandle> {
        Err(BackendError::Mapping)
    }
    fn begin_command_batch(&self) -> DeviceResult<CommandBatchId> {
        let id = CommandBatchId(self.serial.fetch_add(1, Ordering::Relaxed) + 1);
        self.batches.lock().unwrap().insert(id, Batch::default());
        Ok(id)
    }
    fn encode_dispatch(
        &self,
        id: CommandBatchId,
        plan: &KernelDispatchPlan,
        b: &[BufferBinding],
    ) -> DeviceResult<()> {
        let mut batches = self.batches.lock().unwrap();
        let batch = batches.get_mut(&id).ok_or(BackendError::Command)?;
        if batch.submitted || plan.kernel_name != "k_copy" || b.len() != 3 {
            return Err(BackendError::Binding);
        }
        if bytes(&b[0])?.len() != bytes(&b[1])?.len() {
            return Err(BackendError::Bounds);
        }
        batch.copies.push((b[0].clone(), b[1].clone()));
        Ok(())
    }
    fn encode_barrier(&self, id: CommandBatchId) -> DeviceResult<()> {
        if !self.batches.lock().unwrap().contains_key(&id) {
            return Err(BackendError::Command);
        }
        Ok(())
    }
    fn commit_async(&self, id: CommandBatchId) -> DeviceResult<()> {
        let mut batches = self.batches.lock().unwrap();
        let batch = batches.get_mut(&id).ok_or(BackendError::Command)?;
        if batch.submitted || id.0 == self.reject.load(Ordering::Relaxed) {
            return Err(BackendError::Busy);
        }
        batch.submitted = true;
        Ok(())
    }
    fn wait_batch(&self, id: CommandBatchId) -> DeviceResult<Milliseconds> {
        let batch = self
            .batches
            .lock()
            .unwrap()
            .remove(&id)
            .ok_or(BackendError::Command)?;
        if !batch.submitted {
            return Err(BackendError::Command);
        }
        for (dst, src) in batch.copies {
            let r = bytes(&src)?;
            let data = storage(&src.handle)?.lock().unwrap()[r].to_vec();
            self.write_shared(&dst.handle, dst.offset_bytes, &data)?;
        }
        Ok(Milliseconds(1.))
    }
    fn commit_and_wait(&self, id: CommandBatchId) -> DeviceResult<Milliseconds> {
        self.commit_async(id)?;
        self.wait_batch(id)
    }
    fn discard_uncommitted(&self, id: CommandBatchId) -> DeviceResult<()> {
        let mut batches = self.batches.lock().unwrap();
        if batches.get(&id).is_none_or(|b| b.submitted) {
            return Err(BackendError::Command);
        }
        batches.remove(&id);
        Ok(())
    }
}
fn weights(gpu: Arc<Mock>) -> Weights {
    Weights {
        handle: gpu.alloc_shared(Bytes(1)).unwrap(),
        gpu,
        file: Arc::new(File(vec![1])),
        companion: None,
        batcher: Default::default(),
        resolved: Default::default(),
        source: Default::default(),
        submit_guard: Default::default(),
        directory: Default::default(),
        manifest: ModelManifest {
            id: ModelId::generate(&SystemIds),
            file_path: "memory".into(),
            file_size_bytes: Bytes(1),
            weight_family: WeightFamily::Trellis,
            bits_per_weight: 1.5,
            trellis_tensors: Default::default(),
            quant_tensors: Default::default(),
        },
    }
}
fn control(tag: u32, dims: [u64; 2], offset: u64) -> crate::Tensor {
    let width = if tag == 1 { 2 } else { 4 };
    crate::Tensor {
        tag,
        dims: dims.to_vec(),
        offset,
        length: dims[0] * dims[1] * width,
    }
}
fn neutrino(gpu: Arc<Mock>, vocabulary: [u8; 32]) -> Weights {
    let mut w = weights(gpu.clone());
    w.manifest.weight_family = WeightFamily::Fv51;
    w.manifest.file_size_bytes = Bytes(MIB);
    w.handle = gpu.alloc_shared(Bytes(MIB)).unwrap();
    w.directory
        .insert("mapped".into(), control(1, [2304, 128], 16));
    w.companion = Some(Companion {
        converted: gpu.alloc_shared(Bytes(FV51_CONVERTED_BYTES)).unwrap(),
        directory: [("moved".to_string(), control(0, [16, 1024], 65_536))].into(),
        vocabulary,
    });
    w
}
#[test]
fn companion_tensors_use_their_own_buffer_and_bound() {
    let w = neutrino(Arc::default(), [1; 32]);
    let mapped = w.tensor("mapped").unwrap();
    let moved = w.tensor("moved").unwrap();
    let converted = &w.companion.as_ref().unwrap().converted;
    assert!(Arc::ptr_eq(&mapped.handle.0, &w.handle.0));
    assert!(Arc::ptr_eq(&moved.handle.0, &converted.0));
    assert_eq!(
        (moved.offset_bytes.0, moved.extent_bytes.0),
        (65_536, 65_536)
    );
    assert_eq!(w.tensor("absent").err(), Some(Error::Missing));
    // A cartridge records this value, so another vocabulary cannot mount it.
    let other = neutrino(Arc::default(), [2; 32]);
    assert_ne!(w.fingerprint(), other.fingerprint());
    assert_eq!(
        w.fingerprint(),
        major_metal_format::ikv::source_digest(&[1], Some(&[1; 32]))
    );
}
#[test]
fn neutrino_controls_never_use_the_half_precision_tile() {
    let gpu = Arc::new(Mock::default());
    for family in [WeightFamily::Fv51, WeightFamily::BlockQuant] {
        let mut w = neutrino(gpu.clone(), [0; 32]);
        w.manifest.weight_family = family;
        let mut c = Commands::new(&w).unwrap();
        let x = c.scratch(4 * 2304 * 16).unwrap();
        c.quant("mapped", &x, &x, 16).unwrap();
        let kernel = c.ops.last().unwrap().0.kernel_name.clone();
        let exact = kernel == "k_q4k_mm_dec";
        assert_eq!(exact, family == WeightFamily::Fv51, "{kernel}");
    }
}
/// Bind the tensors of layer 6 and the global tables, each at its own offset.
fn wired(gpu: Arc<Mock>) -> Weights {
    let mut w = neutrino(gpu, [0; 32]);
    w.manifest.file_size_bytes = Bytes(64 * MIB * 1024);
    let [n4, n3, tail, plain] = FV51_EMBED_ROWS.map(u64::from);
    let [h4, h3, ht, h0] = FV51_HEAD_ROWS.map(u64::from);
    let vocab = u64::from(VOCAB);
    let sizes = [
        ("L06.attn.q.pay", 0, 2304 * 3072 / 8, 1),
        ("L06.attn.q.sc", 1, 2304 * 3072 / 128, 1),
        ("L06.attn.q.eora_B", 1, 2304, 32),
        ("L06.attn.q.eora_A", 1, 32, 3072),
        ("L06.sg.attn_in", 0, 2304, 1),
        ("L06.Q.attn_in", 0, 9, 9),
        ("L06.moe.gu_pay", 0, 128 * 165_888, 1),
        ("L06.moe.gu_al", 1, 2304, 128),
        ("L06.moe.dn_pay", 0, 128 * 82_944, 1),
        ("L06.moe.dn_al", 1, 2304, 128),
        ("L06.moe.meta", 0, 4, 128),
        ("L06.sg.gu", 0, 2304, 1),
        ("L06.Q.gu", 0, 9, 9),
        ("L06.sg.dn", 0, 1152, 1),
        ("L06.Q.dn", 0, 9, 9),
        ("exp_lut_i8", 0, 1024, 1),
        ("vocab_lut_i8", 0, 1024, 1),
        ("embed.tier_of_tok", 0, vocab, 1),
        ("embed.row_of_tok", 0, vocab, 1),
        ("embed.q4_q", 0, 288, n4),
        ("embed.q4_sc", 1, 18, n4),
        ("embed.q3_q", 0, 216, n3),
        ("embed.q3_sc", 1, 18, n3),
        ("embed.tail_p", 0, 126, tail),
        ("embed.tail_al", 1, tail, 1),
        ("embed.t0_w", 0, 2304, plain),
        ("embed.sg", 0, 2304, 1),
        ("embed.Q", 0, 9, 9),
        ("head.t1_pay", 0, 288, h4),
        ("head.t1_sc", 1, 18, h4),
        ("head.t2_pay", 0, 216, h3),
        ("head.t2_sc", 1, 18, h3),
        ("head.t3_pay", 0, 144, ht),
        ("head.t3_al", 1, ht, 1),
        ("head.t0_w", 1, 2304, h0),
        ("head.sg", 0, 2304, 1),
        ("head.Q", 0, 9, 9),
        ("head.inv_perm", 0, vocab, 1),
    ];
    let mut at = 4096;
    for (name, tag, width, height) in sizes {
        let t = control(tag, [width, height], at);
        at = (at + t.length).next_multiple_of(4096);
        w.directory.insert(name.into(), t);
    }
    w
}
/// Kernel names and bindings recorded since `from`. The last binding holds the arguments.
fn recorded(c: &Commands<'_>, from: usize) -> Vec<(String, Vec<BufferBinding>)> {
    let ops = c.ops[from..].iter();
    ops.map(|(plan, b)| (plan.kernel_name.clone(), b[..b.len() - 1].to_vec()))
        .collect()
}
fn same(a: &BufferBinding, b: &BufferBinding) -> bool {
    Arc::ptr_eq(&a.handle.0, &b.handle.0)
        && a.offset_bytes == b.offset_bytes
        && a.extent_bytes == b.extent_bytes
}
fn assert_inputs(found: &[BufferBinding], expected: &[&BufferBinding]) {
    assert_eq!(found.len(), expected.len());
    for (i, (a, b)) in found.iter().zip(expected).enumerate() {
        assert!(same(a, b), "input {i}");
    }
}
#[test]
fn neutrino_projection_corrects_the_unrotated_input() {
    let w = wired(Arc::default());
    let t = |name: &str| w.tensor(name).unwrap();
    let ProjWeight::Fv51(q) = w.resolve_fv51(6, "attn_q").unwrap() else {
        panic!("expected an FV51 weight")
    };
    let mut c = Commands::new(&w).unwrap();
    for (batch, kernel) in [(1, "k_fv51_mm_b1"), (2, "k_fv51_mm_tiled")] {
        let x = c.scratch(u64::from(batch) * 2304 * 4).unwrap();
        let from = c.ops.len();
        let y = c.fv51_resolved(&q, &x, &x, batch).unwrap();
        let ops = recorded(&c, from);
        let names: Vec<_> = ops.iter().map(|(name, _)| name.as_str()).collect();
        let quant = "k_q4k_mm_dec";
        assert_eq!(names, ["k_fv51_rot", kernel, quant, quant, "k_sum"]);
        let out = |i: usize| &ops[i].1[0];
        let (signs, mix) = (t("L06.sg.attn_in"), t("L06.Q.attn_in"));
        assert_inputs(&ops[0].1[1..], &[&x, &signs, &mix]);
        let (codes, scales) = (t("L06.attn.q.pay"), t("L06.attn.q.sc"));
        let lut = t("exp_lut_i8");
        assert_inputs(&ops[1].1[1..], &[out(0), &codes, &scales, &lut]);
        // The correction is A(Bx), and x is the input before rotation.
        let (down, up) = (t("L06.attn.q.eora_B"), t("L06.attn.q.eora_A"));
        assert_inputs(&ops[2].1[1..], &[&x, &down, &x]);
        assert_inputs(&ops[3].1[1..], &[out(2), &up, out(2)]);
        assert_inputs(&ops[4].1[1..], &[out(1), out(3)]);
        assert!(same(&y, out(4)));
    }
}
#[test]
fn neutrino_experts_rotate_each_distinct_input_once() {
    let w = wired(Arc::default());
    let t = |name: &str| w.tensor(name).unwrap();
    let mut c = Commands::new(&w).unwrap();
    // Two tokens have two gate inputs, but 16 separate down inputs.
    for (stem, key, width, rows) in [
        ("ffn_gate_up_exps", "gu", 2304, 2),
        ("ffn_down_exps", "dn", 1152, 16),
    ] {
        let ProjWeight::Fv51(experts) = w.resolve_fv51(6, stem).unwrap() else {
            panic!("expected an FV51 weight")
        };
        let x = c.scratch(rows * width * 4).unwrap();
        let ids = c.scratch(16 * 4).unwrap();
        let from = c.ops.len();
        c.fv51_resolved(&experts, &x, &ids, 16).unwrap();
        let ops = recorded(&c, from);
        assert_eq!(ops.len(), 2);
        assert_eq!(ops[0].0, "k_fv51_rot");
        assert_eq!(ops[0].1[0].extent_bytes.0, rows * width * 4);
        assert_eq!(ops[1].0, "k_fv51_moe");
        let codes = t(&format!("L06.moe.{key}_pay"));
        let scales = t(&format!("L06.moe.{key}_al"));
        let (meta, lut) = (t("L06.moe.meta"), t("exp_lut_i8"));
        let rotated = &ops[0].1[0];
        assert_inputs(
            &ops[1].1[1..],
            &[rotated, &codes, &scales, &meta, &lut, &ids],
        );
    }
}
#[test]
fn neutrino_embedding_and_head_bind_every_table() {
    let mut w = wired(Arc::default());
    w.resolved.fv51 = Some(w.resolve_fv51_globals().unwrap());
    let t = |name: &str| w.tensor(name).unwrap();
    let mut c = Commands::new(&w).unwrap();
    assert!(c.fv51_embed(&[]).is_err());
    assert!(c.fv51_embed(&[VOCAB]).is_err());
    c.fv51_embed(&[0, VOCAB - 1]).unwrap();
    let ops = recorded(&c, 0);
    assert_eq!(ops[0].0, "k_fv51_embed");
    let names = "tier_of_tok row_of_tok q4_q q4_sc q3_q q3_sc tail_p tail_al t0_w";
    let mut tables: Vec<_> = names
        .split(' ')
        .map(|name| t(&format!("embed.{name}")))
        .collect();
    tables.extend([t("vocab_lut_i8"), t("embed.sg"), t("embed.Q")]);
    assert_inputs(&ops[0].1[2..], &tables.iter().collect::<Vec<_>>());

    let x = c.scratch(2304 * 4).unwrap();
    let from = c.ops.len();
    c.fv51_head(&x).unwrap();
    let ops = recorded(&c, from);
    assert_inputs(&ops[0].1[1..], &[&x, &t("head.sg"), &t("head.Q")]);
    let base = ops[1].1[0].offset_bytes.0;
    let packed = [
        ("t1_pay", "t1_sc"),
        ("t2_pay", "t2_sc"),
        ("t3_pay", "t3_al"),
    ];
    let starts = [0, 32_768, 98_304, 200_000, 200_058u64];
    for (i, (codes, scales)) in packed.into_iter().enumerate() {
        let (name, b) = &ops[i + 1];
        assert_eq!(name, "k_fv51_mm_b1");
        let codes = t(&format!("head.{codes}"));
        let scales = t(&format!("head.{scales}"));
        assert_inputs(
            &b[1..],
            &[&ops[0].1[0], &codes, &scales, &t("vocab_lut_i8")],
        );
    }
    // The plain rows use the input before rotation.
    assert_eq!(ops[4].0, "k_q4k_mm_dec");
    assert_inputs(&ops[4].1[1..], &[&x, &t("head.t0_w"), &x]);
    for (op, edge) in ops[1..5].iter().zip(starts.windows(2)) {
        assert_eq!(op.1[0].offset_bytes.0, base + 4 * edge[0]);
        assert_eq!(op.1[0].extent_bytes.0, 4 * (edge[1] - edge[0]));
    }
    assert_eq!(ops[5].0, "k_fv51_gather");
    assert_eq!(ops[5].1[1].offset_bytes.0, base);
    assert!(same(&ops[5].1[2], &t("head.inv_perm")));
}
#[test]
fn neutrino_binding_requires_the_parsed_mapping() {
    let gpu = Arc::new(Mock::default());
    let file = Arc::new(File(vec![3; 64]));
    let copy = file.0.clone();
    let bind = |bytes: &[u8]| {
        let mut manifest = weights(gpu.clone()).manifest;
        manifest.weight_family = WeightFamily::Fv51;
        manifest.file_size_bytes = Bytes(64);
        let model = Fv51 {
            bytes,
            manifest,
            directory: [("t".to_string(), control(0, [4, 4], 0))].into(),
            converted: vec![0; usize::try_from(FV51_CONVERTED_BYTES).unwrap()],
            converted_directory: Default::default(),
        };
        Weights::bind_fv51(gpu.clone(), file.clone(), model, [0; 32]).err()
    };
    assert_eq!(bind(&copy), Some(Error::Provenance));
    assert_eq!(bind(&file.0[..32]), Some(Error::Provenance));
    // The exact slice passes the check. This mock cannot map files.
    assert_eq!(bind(&file.0), Some(Error::Backend(BackendError::Mapping)));
}
#[test]
fn failed_second_commit_drains_first() {
    let gpu = Arc::new(Mock::default());
    let w = weights(gpu.clone());
    let mut c = Commands::new(&w).unwrap();
    let src = c.upload(&[5; 16]).unwrap();
    let dst = c.scratch(16).unwrap();
    for _ in 0..2 {
        c.copy(&src, dst.clone()).unwrap()
    }
    gpu.reject.store(2, Ordering::Relaxed);
    assert_eq!(c.drain(true), Err(Error::Backend(BackendError::Busy)));
    assert!(gpu.batches.lock().unwrap().is_empty());
    assert!(c.ops.is_empty());
    let mut value = [0; 16];
    gpu.read_shared(&dst.handle, dst.offset_bytes, &mut value)
        .unwrap();
    assert_eq!(value, [5; 16]);
}
#[test]
fn grow_pack_strip_and_restore() {
    let gpu = Arc::new(Mock::default());
    let w = weights(gpu.clone());
    let cfg = KvCacheConfig {
        kv_mode: KvMode::WhtKv4,
        max_context_tokens: Tokens(128),
        kv_disk_spill: false,
    };
    let mut kv = KvCache::new(&w, cfg).unwrap();
    let mut c = Commands::new(&w).unwrap();
    kv.tokens = vec![8; 64];
    let start = Bytes(8 * 16 * 8 * 68);
    gpu.write_shared(&kv.full.handle, start, &[9; 16]).unwrap();
    kv.grow(&mut c).unwrap();
    kv.tokens.push(2);
    let mut out = std::io::Cursor::new(Vec::new());
    kv.pack(&w, 8, "chunk", &mut out).unwrap();
    let file = Arc::new(File(out.into_inner()));
    let mount = SharedPrefixMount::open(&w, file, 2, cfg).unwrap();
    let mut lane = KvCache::new(&w, cfg).unwrap();
    lane.attach(&w, &mount.prefix).unwrap();
    let mut indexed = KvCache::new(&w, cfg).unwrap();
    let sparse = crate::SparseIndexConfig {
        enabled: true,
        ..Default::default()
    };
    indexed.enable_sparse(&w, sparse, None).unwrap();
    assert_eq!(indexed.attach(&w, &mount.prefix), Err(Error::InvalidConfig));
    assert_eq!(lane.len(), 57);
    let b = &lane.prefix.unwrap().full;
    let mut data = [0; 16];
    gpu.read_shared(&b.handle, b.offset_bytes, &mut data)
        .unwrap();
    assert_eq!(data, [9; 16]);
    assert_eq!(b.extent_bytes.0, 57 * 16 * 8 * 68);
}

#[test]
fn sparse_followers_retain_their_own_means_only() {
    use crate::{SparseIndexConfig, SparseLeaderMode, cards::Cards};
    let gpu = Arc::new(Mock::default());
    let w = weights(gpu.clone());
    let cfg = SparseIndexConfig {
        enabled: true,
        leader_mode: SparseLeaderMode::CrossPass4,
        use_centroids: true,
        ivf_clusters: Some(8),
        ivf_nprobe: Some(1),
        ..Default::default()
    };
    let mut cards = Cards::new(&w, cfg, 1).unwrap();
    let mut page = vec![0; 128 * 128 * 128];
    for t in page.as_chunks_mut::<{ 128 * 128 }>().0 {
        for (i, slot) in t.as_chunks_mut::<{ 16 * 128 }>().0.iter_mut().enumerate() {
            slot.fill(u8::try_from(i + 1).unwrap());
        }
    }
    cards.append(&w, KvMode::Kv8, &page).unwrap();
    for slot in 0..8u8 {
        let leader = cfg.leader_mode.leader(LayerSlot(slot)) == Some(LayerSlot(slot));
        let plane = cards.data[usize::from(slot)].as_ref().unwrap();
        let means = cards.means(LayerSlot(slot), plane).unwrap();
        assert_eq!(means.extent_bytes.0, 8 * CENTROID_BYTES);
        assert_eq!(plane.extent_bytes.0 > means.extent_bytes.0, leader);
        let mut bytes = [0; 4];
        gpu.read_shared(&means.handle, Bytes(means.offset_bytes.0 + 132), &mut bytes)
            .unwrap();
        let expected = f32::from(slot + 1) * 128f32.sqrt() / (16. * 7.);
        assert!((f32::from_le_bytes(bytes) - expected).abs() < 1e-5);
    }
}

#[test]
fn stripped_history_only_contains_retained_tokens() {
    let gpu = Arc::new(Mock::default());
    let w = weights(gpu.clone());
    let cfg = KvCacheConfig {
        kv_mode: KvMode::WhtKv4,
        max_context_tokens: Tokens(64),
        kv_disk_spill: false,
    };
    let mut kv = KvCache::new(&w, cfg).unwrap();
    let frame = usize::try_from(CONV_FRAME_BYTES).unwrap();
    for i in 0..4u8 {
        gpu.write_shared(
            &kv.conv.handle,
            Bytes(u64::from(i) * CONV_FRAME_BYTES),
            &vec![i + 1; frame],
        )
        .unwrap();
    }
    for n in 1..=4 {
        kv.tokens.resize(8 + n, 1);
        let mut out = std::io::Cursor::new(Vec::new());
        kv.pack(&w, 8, "short", &mut out).unwrap();
        let file = Arc::new(File(out.into_inner()));
        let mount = SharedPrefixMount::open(&w, file, 1, cfg).unwrap();
        for (i, bytes) in mount.prefix.history.chunks_exact(frame).enumerate() {
            let expected = u8::try_from((n + i).saturating_sub(2)).unwrap();
            assert!(bytes.iter().all(|b| *b == expected));
        }
    }
}

struct Disk(Vec<u8>);
impl CartridgeReader for Disk {
    fn len_bytes(&self) -> Bytes {
        Bytes(self.0.len() as u64)
    }
    fn read_slice_uncached(
        &self,
        at: Bytes,
        dst: &mut [u8],
    ) -> std::result::Result<(), StoreError> {
        let r = at
            .range(Bytes(dst.len() as u64), self.len_bytes())
            .map_err(|_| StoreError::Bounds)?;
        dst.copy_from_slice(&self.0[r]);
        Ok(())
    }
}
impl SpillFile for Disk {
    fn append(&mut self, at: Bytes, page: &[u8]) -> std::result::Result<(), StoreError> {
        assert_eq!(self.len_bytes(), at);
        self.0.extend_from_slice(page);
        Ok(())
    }
}
#[test]
fn spilled_global_pages_survive_reuse() {
    let gpu = Arc::new(Mock::default());
    let w = weights(gpu.clone());
    let cfg = KvCacheConfig {
        kv_mode: KvMode::Fp16,
        max_context_tokens: Tokens(257),
        kv_disk_spill: true,
    };
    assert!(KvCache::new(&w, cfg).is_err());
    let sparse = crate::SparseIndexConfig {
        enabled: true,
        ..Default::default()
    };
    let mut kv = KvCache::with_spill(&w, cfg, sparse, Box::new(Disk(vec![]))).unwrap();
    let mut c = Commands::new(&w).unwrap();
    kv.tokens.resize(64, 1);
    kv.grow(&mut c).unwrap();
    for p in 1..=2u8 {
        kv.tokens.resize(128 * usize::from(p), 1);
        gpu.write_shared(&kv.full.handle, Bytes(0), &[p; 16])
            .unwrap();
        kv.grow(&mut c).unwrap();
        assert_eq!(kv.full.extent_bytes, Bytes(4 * MIB));
        assert!(kv.swa.extent_bytes.0 > kv.full.extent_bytes.0);
    }
    let slab = kv.slab.as_ref().unwrap();
    let mut dst = [0; 16];
    for p in 1..=2u8 {
        slab.rows(128 * u64::from(p - 1), &mut dst).unwrap();
        assert_eq!(dst, [p; 16]);
    }
    assert!(slab.rows(256, &mut dst).is_err());
}

#[test]
fn drain_clears_selections_and_checkpoint_clears_on_error() {
    let gpu = Arc::new(Mock::default());
    let w = weights(gpu.clone());
    let mut c = Commands::new(&w).unwrap();
    let src = c.upload(&[7; 16]).unwrap();
    let dst = c.scratch(16).unwrap();
    c.selections[0] = Some(dst.clone());
    c.copy(&src, dst.clone()).unwrap();
    c.flush().unwrap();
    assert!(c.selections.iter().all(Option::is_none));
    assert!(c.ops.is_empty());
    assert_eq!(c.cursor, 0);

    // Failed checkpoint must clear queued ops and params while preserving live cursor.
    let src2 = c.upload(&[3; 16]).unwrap();
    let dst2 = c.scratch(16).unwrap();
    let cursor_before = c.cursor;
    c.copy(&src2, dst2).unwrap();
    gpu.reject.store(2, Ordering::Relaxed);
    assert_eq!(c.checkpoint(), Err(Error::Backend(BackendError::Busy)));
    assert!(c.ops.is_empty());
    assert!(c.params.is_empty());
    assert_eq!(c.cursor, cursor_before);

    // abort_recording resets everything cleanly.
    c.selections[3] = Some(src2);
    c.abort_recording();
    assert!(c.ops.is_empty());
    assert!(c.data.is_empty());
    assert!(c.params.is_empty());
    assert_eq!(c.cursor, 0);
    assert!(c.selections.iter().all(Option::is_none));
}

#[test]
fn prefill_aborts_recording_if_grow_fails() {
    let gpu = Arc::new(Mock::default());
    let w = weights(gpu.clone());
    let cfg = KvCacheConfig {
        kv_mode: KvMode::WhtKv4,
        max_context_tokens: Tokens(256),
        kv_disk_spill: false,
    };
    let mut kv = KvCache::new(&w, cfg).unwrap();
    let mut c = Commands::new(&w).unwrap();
    // Fill to the 64-token grow boundary so prefill() triggers kv.grow().
    kv.tokens.resize(64, 1);
    // Stage a pending upload, scratch cursor, op, and selection, then force kv.grow() to fail
    // during its buffer copy before flush (hitting OPS_MAX).
    let src = c.upload(&[9; 16]).unwrap();
    let dst = c.scratch(16).unwrap();
    c.selections[0] = Some(dst.clone());
    for _ in 0..OPS_MAX {
        c.copy(&src, dst.clone()).unwrap();
    }
    assert_eq!(c.prefill(&mut kv, &[1, 2]), Err(Error::Limit));
    assert!(c.ops.is_empty());
    assert!(c.data.is_empty());
    assert!(c.params.is_empty());
    assert_eq!(c.cursor, 0);
    assert!(c.selections.iter().all(Option::is_none));
    assert_eq!(kv.tokens.len(), 64);
}
