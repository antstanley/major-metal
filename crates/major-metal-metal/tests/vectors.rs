#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used)]
use major_metal_core::{abi::Args, limits::*, ports::*, *};
use major_metal_metal::Metal;

fn buf(g: &Metal, bytes: &[u8]) -> BufferBinding {
    let len = Bytes(bytes.len() as u64);
    let handle = g.alloc_shared(len).unwrap();
    g.write_shared(&handle, Bytes(0), bytes).unwrap();
    BufferBinding {
        handle,
        offset_bytes: Bytes(0),
        extent_bytes: len,
    }
}
fn launch(g: &Metal, name: &str, args: Args, inputs: &[BufferBinding]) -> BufferBinding {
    let sig = args.signature(name).unwrap();
    let len = Bytes(sig.bytes[0]);
    let out = BufferBinding {
        handle: g.alloc_shared(len).unwrap(),
        offset_bytes: Bytes(0),
        extent_bytes: len,
    };
    let mut bindings = vec![out.clone()];
    bindings.extend_from_slice(inputs);
    bindings.push(buf(g, &args.bytes()));
    let p = KernelDispatchPlan {
        id: DispatchId::generate(&SystemIds),
        kernel_name: name.into(),
        grid_size: sig.grid,
        threadgroup_size: sig.threads,
        threadgroup_memory_bytes: Bytes(0),
        buffer_binding_count: u32::try_from(bindings.len()).unwrap(),
    };
    let batch = g.begin_command_batch().unwrap();
    g.encode_dispatch(batch, &p, &bindings).unwrap();
    g.commit_and_wait(batch).unwrap();
    out
}
fn words(g: &Metal, b: BufferBinding) -> Vec<u32> {
    let mut v = vec![0; usize::try_from(b.extent_bytes.0).unwrap()];
    g.read_shared(&b.handle, Bytes(0), &mut v).unwrap();
    v.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}
#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn split_top_k_exact_with_pins_and_partial_tail() {
    let g = Metal::new(Bytes(8 * MIB)).unwrap();
    for end in [7u32, 33, 35, 257, 2050] {
        let a = Args {
            batch: 1,
            width: end,
            height: 15,
            experts: 4,
            parts: end,
            length: u64::from(end) * 128 + 1025,
            ..Default::default()
        };
        let scores: Vec<_> = (0..end * 8).map(|i| ((i % end) % 6) as f32).collect();
        let data = buf(
            &g,
            &scores
                .iter()
                .copied()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        let splits = launch(&g, "k_sparse_split", a, &[data]);
        let ids = words(&g, launch(&g, "k_sparse_top", a, &[splits]));
        let mut pages: Vec<_> = (2..end).collect();
        pages.sort_by_key(|p| (5 - p % 6, *p));
        let expected: Vec<_> = [0, 1]
            .into_iter()
            .chain(pages[..4].iter().copied())
            .chain(end..end + 9)
            .collect();
        assert_eq!(ids, expected.repeat(8));
        assert!(Args { height: 16, ..a }.signature("k_sparse_top").is_err());
    }
}
#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn slab_gather_partial_page_and_reuse() {
    let g = Metal::new(Bytes(48 * MIB)).unwrap();
    let a = Args {
        batch: 1,
        width: 1,
        height: 75,
        tag: 128,
        length: 2,
        offset: 1,
        ..Default::default()
    };
    let zero = buf(&g, &vec![0; 12288]);
    let p = launch(&g, "k_slab_plan", a, &[zero.clone(), zero.clone()]);
    let output = words(&g, p.clone());
    assert_eq!(output[..16], [0; 16]);
    let mut data = vec![0; 128 * 128];
    data[8 * 128..16 * 128].fill(32);
    let slab = launch(&g, "k_slab_gather_wht4", a, &[p.clone(), buf(&g, &data)]);
    let out = launch(
        &g,
        "k_attn_sparse_paged",
        a,
        &[
            zero.clone(),
            zero.clone(),
            buf(&g, &vec![0; 65536]),
            zero.clone(),
            buf(&g, &vec![0; 128 * 128]),
            p,
            slab,
            zero.clone(),
        ],
    );
    for value in words(&g, out) {
        assert!((f32::from_bits(value) - 2. / 3.).abs() < 1e-5);
    }
    let tags = buf(
        &g,
        &output[16..]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let p = launch(&g, "k_slab_plan", Args { length: 3, ..a }, &[zero, tags]);
    let words = words(&g, p);
    assert_eq!(words[1], 1 << 31);
}
#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn prefill_tiles() {
    let g = Metal::new(Bytes(8 * MIB)).unwrap();
    let args = Args {
        batch: 16,
        width: 32,
        height: 16,
        tag: 0,
        experts: 1,
        parts: 1,
        length: 128,
        ..Default::default()
    };
    let x: Vec<_> = (0..16 * 32).map(|i| (i % 7) as f32 - 3.).collect();
    let weights: Vec<_> = (0..16 * 32).map(|i| (i % 5) as f32 - 2.).collect();
    let f = |v: &[f32]| {
        buf(
            &g,
            &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        )
    };
    let ids = buf(&g, &[0; 64]);
    let inputs = [f(&x), f(&weights), ids];
    let scalar = words(&g, launch(&g, "k_q4k_mm_dec", args, &inputs));
    let tiled = words(&g, launch(&g, "k_q4k_gemm_prefill", args, &inputs));
    assert_eq!(scalar, tiled);
    let half = buf(&g, &[0u8, 60].repeat(16 * 32));
    let z = words(&g, launch(&g, "k_trellis_gemm_f16", args, &[f(&x), half]));
    for (row, x) in z.as_chunks::<16>().0.iter().zip(x.as_chunks::<32>().0) {
        assert!(
            row.iter()
                .all(|y| f32::from_bits(*y) == x.iter().sum::<f32>())
        );
    }
}
