#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used)]
use major_metal_core::{abi::Args, limits::*, ports::*, *};
use major_metal_metal::Metal;

#[path = "vectors/attention.rs"]
mod attention;
#[path = "vectors/fv51.rs"]
mod fv51;
#[path = "vectors/routing.rs"]
mod routing;
#[path = "vectors/trellis.rs"]
mod trellis;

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
fn ivf_negative_scores_use_each_heads_compact_center_table() {
    let g = Metal::new(Bytes(8 * MIB)).unwrap();
    let a = Args {
        batch: 1,
        width: 4,
        height: 12,
        experts: 1,
        parts: 12,
        length: 12 * 128 + 1,
        param: [96, 1, 0, 0],
        ..Default::default()
    };
    // The WHT of an all-ones query only has a positive first coordinate.
    let q = buf(&g, &1f32.to_le_bytes().repeat(24 * 128));
    let mut centers = Vec::new();
    let mut expected = Vec::new();
    for head in 0..8 {
        for id in 0..96 {
            let best = id == 95 - head;
            let score = if best { -1f32 } else { -2f32 };
            centers.extend(score.to_le_bytes().repeat(128));
            expected.push(u32::from(best));
        }
    }
    let probes = launch(&g, "k_emeans_ivf", a, &[q, buf(&g, &centers)]);
    assert_eq!(words(&g, probes), expected);
}

#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn sparse_background_consumes_one_compact_mean_plane() {
    let g = Metal::new(Bytes(8 * MIB)).unwrap();
    let a = Args {
        batch: 1,
        width: 4,
        height: 12,
        experts: 1,
        parts: 4,
        length: 12 * 128 + 1,
        flags: 1,
        ..Default::default()
    };
    let zero = buf(&g, &vec![0; 12288]);
    let mut means = vec![0u8; 8 * 4 * 136];
    for h in 0..8 {
        // Only page three is omitted. Its value has one positive WHT coefficient.
        let at = (h * 4 + 3) * 136 + 68;
        means[at..at + 64].fill(0x88);
        means[at] = 0x89;
        means[at + 64..at + 68].copy_from_slice(&(h as f32 + 1.).to_le_bytes());
    }
    let ids = [0u32, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        .repeat(8)
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    let inputs = [
        zero.clone(),
        buf(&g, &means),
        zero.clone(),
        buf(&g, &ids),
        zero,
    ];
    let dst = words(&g, launch(&g, "k_sparse_background", a, &inputs));
    for (head, row) in dst.as_chunks::<130>().0.iter().enumerate() {
        let expected = ((head / 3) as f32 + 1.) / 128f32.sqrt();
        assert!(
            row[..128]
                .iter()
                .all(|v| (f32::from_bits(*v) - expected).abs() < 1e-5)
        );
        assert!((f32::from_bits(row[128]) - 128f32.ln()).abs() < 1e-5);
        assert!((f32::from_bits(row[129]) - 1. - 1. / 128.).abs() < 1e-5);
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

#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn ggml_block_quant_vectors() {
    let g = Metal::new(Bytes(8 * MIB)).unwrap();
    // Force both high scale fields and alternate nibbles in the two halves.
    let mut q4 = [0x42; 144];
    q4[..4].copy_from_slice(&[0, 0x38, 0, 0x34]);
    q4[4..8].fill(0x41);
    q4[8..12].fill(0x83);
    q4[12..16].fill(0x32);
    let mut q6 = [0x52; 210];
    q6[128..192].fill(0xe4);
    q6[192..208].fill(0xfe);
    q6[208..].copy_from_slice(&[0, 0x38]);
    let mut src = vec![0u8; 8 * 256 * 4];
    for i in 0..8 {
        let index = (256 + 32) * i * 4;
        src[index..index + 4].copy_from_slice(&1f32.to_le_bytes());
    }
    let x = buf(&g, &src);
    let ids = buf(&g, &[0; 32]);
    for (name, tag, weight, expected) in [
        (
            "k_q4k_mm_dec",
            12,
            q4.as_slice(),
            [0.25, 1.25, 0.25, 1.25, 9.25, 27.25, 9.25, 27.25],
        ),
        (
            "k_q6k_head",
            14,
            q6.as_slice(),
            [30., 14., -5., -21., 30., 14., -5., -21.],
        ),
    ] {
        let args = Args {
            width: 256,
            height: 1,
            experts: 1,
            batch: 8,
            tag,
            length: weight.len() as u64,
            ..Default::default()
        };
        let dst = launch(&g, name, args, &[x.clone(), buf(&g, weight), ids.clone()]);
        let got: Vec<_> = words(&g, dst).into_iter().map(f32::from_bits).collect();
        assert_eq!(got, expected);
        assert!(Args { width: 255, ..args }.signature(name).is_err());
    }
}
#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn paley_rotation_preserves_basis_norm() {
    let g = Metal::new(Bytes(8 * MIB)).unwrap();
    for width in [320u32, 640, 1280, 2560] {
        let args = Args {
            width,
            height: 32,
            experts: 1,
            parts: 1,
            block: width,
            batch: 1,
            ..Default::default()
        };
        let mut src = vec![0; 4 * width as usize];
        src[..4].copy_from_slice(&1f32.to_le_bytes());
        let zero = buf(&g, &[0; 32]);
        let dst = launch(
            &g,
            "k_trellis_rot_in",
            args,
            &[
                buf(&g, &src),
                buf(&g, &[0xff; 324]),
                zero.clone(),
                zero.clone(),
                zero,
            ],
        );
        let expected = 1. / (width as f32).sqrt();
        for v in words(&g, dst) {
            assert!((f32::from_bits(v) - expected).abs() < 1e-6);
        }
    }
}
