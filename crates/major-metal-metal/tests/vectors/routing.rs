//! Check SIMD top-k ties, unbiased weights, and partially filled expert tiles.
use super::{Args, BufferBinding, Bytes, MIB, Metal, buf, launch, words};

fn floats(g: &Metal, data: impl IntoIterator<Item = f32>) -> BufferBinding {
    buf(
        g,
        &data
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )
}

#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn expert_ties_and_unbiased_weights() {
    let g = Metal::new(Bytes(8 * MIB)).unwrap();
    let a = Args {
        batch: 1,
        ..Default::default()
    };
    let zeros = floats(&g, [0.; 128]);
    let run = |logits, bias| words(&g, launch(&g, "k_situ_moe_route", a, &[logits, bias]));
    let tied = run(zeros.clone(), zeros);
    assert_eq!(tied[..8], [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(tied[8..], [1f32.to_bits(); 8]);
    let winners = [127usize, 95, 63, 31, 0, 32, 64, 96];
    let mut bias = [0f32; 128];
    let mut logits = [0f32; 128];
    for (i, &id) in winners.iter().enumerate() {
        bias[id] = (8 - i) as f32;
        logits[id] = i as f32 - 3.;
    }
    let result = run(floats(&g, logits), floats(&g, bias));
    assert_eq!(result[..8], winners.map(|i| u32::try_from(i).unwrap()));
    let weights = winners.map(|i| 1. / (1. + (-logits[i]).exp()));
    let sum = weights.iter().sum::<f32>();
    for (p, &got) in weights.iter().zip(&result[8..]) {
        assert!((f32::from_bits(got) - 8. * p / sum).abs() < 1e-5);
    }
}

#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn expert_tiles_cover_cross_lane_matches_and_singletons() {
    let g = Metal::new(Bytes(8 * MIB)).unwrap();
    // Nine occurrences of expert 127, separated across three SIMD groups.
    let ids: Vec<u32> = (0..70)
        .map(|i| if i % 8 == 0 { 127 } else { i % 5 })
        .collect();
    let a = Args {
        batch: 70,
        width: 16,
        height: 16,
        parts: 2,
        experts: 128,
        length: 128,
        ..Default::default()
    };
    let descriptors: Vec<u8> = (0..256)
        .flat_map(|m| {
            let kind = if m % 2 == 0 { 3u32 } else { 0 };
            [kind, 4, 0, 0, 11, 13, 0, 0]
        })
        .flat_map(u32::to_le_bytes)
        .collect();
    let ones = buf(&g, &0x3c00u16.to_le_bytes().repeat(1272));
    let gains = floats(&g, (1..=256).map(|m| m as f32));
    let x = floats(&g, (0..140 * 16).map(|j| (j / 16 + 1) as f32));
    let inputs = [
        x,
        buf(&g, &[0; 128]),
        buf(&g, &descriptors),
        ones.clone(),
        gains,
        ones,
        buf(&g, &[0; 4]),
        buf(
            &g,
            &ids.iter()
                .flat_map(|id| id.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
    ];
    let output = words(&g, launch(&g, "k_trellis_mm_moe_tiled", a, &inputs));
    assert_eq!(output.len(), 140 * 16);
    for (i, row) in output.as_chunks::<16>().0.iter().enumerate() {
        let gain = 2 * ids[i / 2] + u32::try_from(i % 2).unwrap() + 1;
        let expected = 16. * (i + 1) as f32 * gain as f32;
        assert_eq!(*row, [expected.to_bits(); 16], "row {i}");
    }
}
