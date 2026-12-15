//! Analytical attention checks with one non-zero coordinate per key and value.
use super::{Args, BufferBinding, Bytes, MIB, Metal, buf, launch, words};

fn coordinate(pos: u32, kv: u32, value: bool) -> u32 {
    let stride = if value { 7 } else { 3 };
    (stride * pos + 17 * kv) % 128
}

fn basis(row: &mut [u8], index: u32) {
    match row.len() {
        256 => row[2 * index as usize + 1] = 0x3c,
        128 => row[index as usize] = 16,
        68 => {
            // Column of the normalized Walsh matrix, packed as signed nibbles.
            for i in 0..128u32 {
                let q = if (i & index).count_ones().is_multiple_of(2) {
                    9
                } else {
                    7
                };
                row[i as usize / 2] |= q << (4 * (i % 2));
            }
            row[64..].copy_from_slice(&128f32.sqrt().recip().to_le_bytes());
        }
        _ => unreachable!(),
    }
}

fn cache(g: &Metal, a: Args, prefix: bool) -> BufferBinding {
    let offset = u32::try_from(a.offset).unwrap();
    let length = u32::try_from(a.length).unwrap();
    let width = if prefix { offset } else { a.width };
    let mut data = vec![0; (width * a.parts * 16 * a.tag) as usize];
    for i in 0..width {
        let pos = if prefix { i } else { i + offset };
        let slot = if prefix { i } else { (length + i) % width };
        let base = (slot * a.parts + a.experts) * 16;
        for j in 0..16 {
            let at = ((base + j) * a.tag) as usize;
            basis(
                &mut data[at..at + a.tag as usize],
                coordinate(pos, j % 8, j >= 8),
            );
        }
    }
    buf(g, &data)
}

fn query(head: u32, i: u32) -> f32 {
    ((head * 5 + i) % 31) as f32 - 15.
}

fn bias(distance: u32) -> f32 {
    if distance >= 1024 {
        0.
    } else {
        (distance % 17) as f32 / 8.
    }
}

fn reference(a: Args, head: u32) -> [f32; 128] {
    let count = a.width + u32::try_from(a.offset).unwrap();
    let begin = if a.parts == 40 {
        count.saturating_sub(1024)
    } else {
        0
    };
    let mut total = 1f64;
    let mut row = [0f64; 128];
    for pos in begin..count {
        let k = coordinate(pos, head / 3, false);
        let v = coordinate(pos, head / 3, true);
        let score = query(head, k) / 128f32.sqrt() + bias(count - 1 - pos) - (head % 7) as f32;
        let p = f64::from(score).exp();
        total += p;
        row[v as usize] += p;
    }
    // Reference softmax accumulates in f64 before rounding back to f32 for comparison.
    #[allow(clippy::cast_possible_truncation)]
    row.map(|x| (x / total) as f32)
}

#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn partitioned_attention_matches_softmax_across_prefix_and_ring() {
    let g = Metal::new(Bytes(80 * MIB)).unwrap();
    let floats = |data: Vec<f32>| {
        buf(
            &g,
            &data
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
    };
    let q = floats((0..3072).map(|i| query(i / 128, i % 128)).collect());
    let r = floats(vec![1.; 24 * 16]);
    let b = floats(
        (0..1024 * 16)
            .map(|i| if i % 16 == 0 { bias(i / 16) } else { 0. })
            .collect(),
    );
    let sink = floats((0..24).map(|i| (i % 7) as f32).collect());
    for (parts, tag) in [(8, 256), (8, 128), (8, 68), (40, 68)] {
        let (width, length, name) = if parts == 40 {
            (1024, 1037, "k_attn_swa_dec")
        } else {
            (130, 130, "k_attn_full_dec")
        };
        let a = Args {
            batch: 1,
            width,
            length,
            offset: 7,
            parts,
            experts: 3,
            tag,
            ..Default::default()
        };
        let inputs = [
            q.clone(),
            r.clone(),
            b.clone(),
            sink.clone(),
            cache(&g, a, false),
            cache(&g, a, true),
            sink.clone(),
        ];
        for op in [name, "k_attn_prefill"] {
            assert_eq!(a.signature(op).unwrap().threads[0], 256);
            let result = words(&g, launch(&g, op, a, &inputs));
            assert_eq!(result.len(), 3072);
            for (h, row) in result.as_chunks::<128>().0.iter().enumerate() {
                for (actual, want) in row.iter().zip(reference(a, u32::try_from(h).unwrap())) {
                    let error = (f32::from_bits(*actual) - want).abs();
                    assert!(error < 1e-5, "{op} tag {tag}, head {h}, error {error}");
                }
            }
        }
    }
}
