//! Compare the GPU's four-column paths with a bit-at-a-time circular reader.
use super::{Args, BufferBinding, Bytes, MIB, Metal, buf, launch, words};

const HEIGHT: u32 = 32;
const MULT: [u32; 2] = [0x85eb_ca6b, 0xc2b2_ae35];

fn index(tile: &[u16], k: usize, bits: usize, vector: bool) -> u16 {
    let start = (if vector { k / 4 } else { k }) * bits;
    let mut state = 0u32;
    for i in start..start + 16 {
        let word = tile[i / 16 % tile.len()];
        state = (state << 1) | u32::from((word >> (15 - i % 16)) & 1);
    }
    let products = MULT.map(|m| state.wrapping_mul(m));
    if vector {
        let bytes = products[k % 4 / 2].to_le_bytes();
        u16::from(bytes[2 + k % 2])
    } else {
        products.map(|p| ((p >> 10) & 63) as u16).iter().sum()
    }
}

// All fixture values are signed halves in [1, 2) in magnitude. The sums are
// exactly representable even if the shader changes the order of reduction.
fn expected(a: Args, d: [u32; 8], codes: &[u16]) -> Vec<u16> {
    let columns = a.width / 16;
    let vector = d[0] == 3;
    let count = d[1] * if vector { 4 } else { 16 };
    let mut weights = Vec::new();
    for row in 0..HEIGHT {
        for col in 0..a.width {
            if d[0] == 2 {
                weights.push([0x3c00, 0xbe00, 0x3e00, 0xbc00][col as usize % 4]);
                continue;
            }
            let (x, y) = (col / 16, row / 16);
            let base = (y * columns + x) * count + d[2];
            let tile = &codes[base as usize..(base + count) as usize];
            let k = (row % 16) * 16 + col % 16;
            let idx = index(tile, k as usize, d[1] as usize, vector);
            let wave = columns + HEIGHT / 16 - 1 - x - y - u32::from(x + y >= columns);
            let scale = if d[6] == 1 { x } else { wave };
            let block = a.flags == 2 && (row + col / 256) % 2 == 1;
            let sign = if (scale % 2 == 1) ^ block { 0x8000 } else { 0 };
            weights.push(sign | (0x3c00 + u16::try_from(d[3]).unwrap() + idx));
        }
    }
    weights
}

fn fixture(kind: u32, bits: u32, head: bool) -> (Args, [u32; 8], Vec<u16>) {
    let width = if head { 512 } else { 144 };
    let n = width * HEIGHT;
    let mut codes = vec![0xdead];
    if kind == 2 {
        // NV4 nibbles for 1, -1.5, 1.5, -1, followed by unit block scales.
        codes.extend(vec![0xa3b2; n as usize / 4]);
        codes.extend(vec![0x3838; n as usize / 32]);
    } else {
        let count = n * bits / if kind == 3 { 64 } else { 16 };
        codes.extend((0..count).map(|i| (i.wrapping_mul(0x9e37_79b9) >> 16) as u16));
    }
    let d = [kind, bits, 1, 19, MULT[0], MULT[1], u32::from(head), 0];
    let a = Args {
        batch: 1,
        width,
        height: HEIGHT,
        parts: 1,
        experts: 1,
        length: 2 * codes.len() as u64,
        flags: 2 * u32::from(head),
        ..Default::default()
    };
    (a, d, codes)
}

fn project(weights: &[u16], x: &[f32]) -> Vec<f32> {
    weights
        .chunks_exact(x.len())
        .map(|row| {
            row.iter()
                .zip(x)
                .map(|(&w, v)| {
                    let value = 1. + f32::from(w & 1023) / 1024.;
                    if w & 0x8000 == 0 {
                        v * value
                    } else {
                        -v * value
                    }
                })
                .sum()
        })
        .collect()
}

fn check(g: &Metal, kind: u32, bits: u32, head: bool) {
    let (a, d, codes) = fixture(kind, bits, head);
    let weights = expected(a, d, &codes);
    let x: Vec<_> = (0..a.width).map(|i| (i % 7) as f32 - 3.).collect();
    let f = |v: &[f32]| {
        buf(
            g,
            &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        )
    };
    let h = |v: &[u16]| {
        buf(
            g,
            &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        )
    };
    let gamma: Vec<_> = (0..(a.width + HEIGHT) / 16)
        .map(|i| if i % 2 == 0 { 0x3c00 } else { 0xbc00 })
        .collect();
    let blocks: Vec<_> = (0..HEIGHT)
        .flat_map(|i| if i % 2 == 0 { [1., -1.] } else { [-1., 1.] })
        .collect();
    let inputs: [BufferBinding; 8] = [
        f(&x),
        h(&codes),
        buf(
            g,
            &d.repeat(128)
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        ),
        h(&gamma.repeat(128)),
        f(&[1.; 128]),
        h(&(0x3c00..0x3c00 + 1272).collect::<Vec<_>>()),
        f(&blocks),
        buf(g, &127u32.to_le_bytes()),
    ];
    let decoded = words(g, launch(g, "k_trellis_wdec_fp16", a, &inputs[1..7]));
    let packed = weights
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| u32::from(p[0]) | u32::from(p[1]) << 16);
    assert_eq!(decoded.len(), packed.len());
    for (i, (got, want)) in decoded.iter().zip(packed).enumerate() {
        assert_eq!(*got, want, "kind {kind} bits {bits} pair {i}");
    }
    let expected = project(&weights, &x);
    if kind == 0 && bits == 4 {
        check_shared(g, a, &inputs, &x, &weights);
    }
    let routed = Args { experts: 128, ..a };
    for (name, args) in [
        ("k_trellis_mm_head_b1", a),
        ("k_trellis_mm_moe_tiled", routed),
    ] {
        let actual: Vec<_> = words(g, launch(g, name, args, &inputs))
            .into_iter()
            .map(f32::from_bits)
            .collect();
        assert_eq!(actual, expected, "{name} kind {kind} bits {bits}");
    }
}

fn check_shared(g: &Metal, a: Args, inputs: &[BufferBinding; 8], x: &[f32], weights: &[u16]) {
    let mut buffers = inputs.clone();
    for batch in [2, 3, 4, 5, 7, 8] {
        let mut sequence = Vec::new();
        let mut want = Vec::new();
        for i in 0..batch {
            let mut input = x.to_vec();
            input.rotate_left(i as usize);
            sequence.extend(input.iter().flat_map(|x| x.to_le_bytes()));
            want.extend(project(weights, &input));
        }
        buffers[0] = buf(g, &sequence);
        buffers[7] = buf(g, &vec![0; 4 * batch as usize]);
        let result = launch(g, "k_trellis_mm_dec_grp", Args { batch, ..a }, &buffers);
        let actual: Vec<_> = words(g, result).into_iter().map(f32::from_bits).collect();
        assert_eq!(actual, want, "batch {batch}");
    }
}

#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn circular_codes_all_rates_and_nv4() {
    let g = Metal::new(Bytes(8 * MIB)).unwrap();
    for bits in 1..=4 {
        check(&g, 0, bits, true);
    }
    for bits in 2..=10 {
        check(&g, 3, bits, false);
    }
    check(&g, 2, 0, false);
}
