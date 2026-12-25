//! Neutrino-2 kernels against an FP64 reference that addresses each code from the layout in
//! the specification. Codes, scales, rotations and lookup tables are generated here.
// The generators round FP64 values to FP32 inputs once.
#![allow(clippy::cast_possible_truncation)]
use super::*;

const LEVELS_3: [f64; 4] = [0.2451, 0.7560, 1.3439, 2.1519];
// One level is close to the golden ratio by chance.
#[allow(clippy::approx_constant)]
const LEVELS_4: [f64; 8] = [
    0.1284, 0.3880, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326,
];
const LEVELS_5: [f64; 16] = [
    0.0659, 0.1981, 0.3314, 0.4667, 0.6049, 0.7471, 0.8946, 1.0488, 1.2118, 1.3863, 1.5762, 1.7872,
    2.0287, 2.3177, 2.6911, 3.2607,
];
const TILE: usize = 32;
const EDGE: usize = EMBEDDING as usize;

struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next().to_le_bytes()[3]).collect()
    }
    fn floats(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| f32::from(self.next().to_le_bytes()[5]) / 64. - 2.)
            .collect()
    }
    fn signs(&mut self, n: usize) -> Vec<f32> {
        let sign = |x: u64| if x & 64 == 0 { 1. } else { -1. };
        (0..n).map(|_| sign(self.next())).collect()
    }
    /// Normal half-precision values in 2^-4..2.
    fn halves(&mut self, n: usize) -> Vec<u16> {
        (0..n)
            .map(|_| {
                let [a, b, c, ..] = self.next().to_le_bytes();
                (u16::from(a % 5) + 11) << 10 | u16::from(b) << 2 | u16::from(c & 3)
            })
            .collect()
    }
    /// Product of plane rotations, so the matrix is orthogonal to FP32 precision.
    fn orthogonal(&mut self, n: usize) -> Vec<f32> {
        let mut m = vec![0f64; n * n];
        (0..n).for_each(|i| m[i * n + i] = 1.);
        for i in 0..n {
            for j in i + 1..n {
                let (s, c) = f64::from(self.floats(1)[0]).sin_cos();
                for k in 0..n {
                    let (a, b) = (m[i * n + k], m[j * n + k]);
                    m[i * n + k] = c * a - s * b;
                    m[j * n + k] = s * a + c * b;
                }
            }
        }
        m.iter().map(|x| *x as f32).collect()
    }
}
fn half(bits: u16) -> f64 {
    let exponent = i32::from(bits >> 10 & 31) - 15;
    (1. + f64::from(bits & 1023) / 1024.) * f64::from(exponent).exp2()
}
fn f32s(g: &Metal, v: &[f32]) -> BufferBinding {
    let bytes: Vec<_> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    buf(g, &bytes)
}
fn f16s(g: &Metal, v: &[u16]) -> BufferBinding {
    let bytes: Vec<_> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    buf(g, &bytes)
}
fn u32s(g: &Metal, v: &[u32]) -> BufferBinding {
    let bytes: Vec<_> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    buf(g, &bytes)
}
fn region(g: &Metal, len: usize) -> BufferBinding {
    let extent_bytes = Bytes(len as u64);
    BufferBinding {
        handle: g.alloc_shared(extent_bytes).unwrap(),
        offset_bytes: Bytes(0),
        extent_bytes,
    }
}
fn put(g: &Metal, b: &BufferBinding, at: usize, bytes: &[u8]) {
    g.write_shared(&b.handle, Bytes(at as u64), bytes).unwrap();
}
fn reals(g: &Metal, b: BufferBinding) -> Vec<f32> {
    words(g, b).into_iter().map(f32::from_bits).collect()
}
fn close(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    let size = expected.iter().fold(0f64, |m, x| m.max(x.abs()));
    assert!(size > 0.1);
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!((f64::from(*a) - e).abs() < 1e-5 * size, "{i}: {a} {e}");
    }
}

/// `(Q x H)(s * x)` from the definition of the Sylvester matrix.
fn rotated(x: &[f32], signs: &[f32], mix: &[f32], order: usize) -> Vec<f64> {
    let block = x.len() / order;
    let scale = (block as f64).sqrt();
    let mut inner = vec![0f64; x.len()];
    for (i, out) in inner.iter_mut().enumerate() {
        let (b, j) = (i / block, i % block);
        for k in 0..block {
            let sign = if (j & k).count_ones() % 2 == 0 {
                1.
            } else {
                -1.
            };
            *out += sign * f64::from(signs[b * block + k] * x[b * block + k]) / scale;
        }
    }
    (0..x.len())
        .map(|i| {
            (0..order)
                .map(|b| f64::from(mix[i / block * order + b]) * inner[b * block + i % block])
                .sum()
        })
        .collect()
}
fn level(bits: usize, code: usize) -> f64 {
    let table: &[f64] = match bits {
        3 => &LEVELS_3,
        4 => &LEVELS_4,
        _ => &LEVELS_5,
    };
    if code < table.len() {
        -table[table.len() - 1 - code]
    } else {
        table[code - table.len()]
    }
}
fn scalar(codes: &[u8], width: usize, bits: usize, row: usize, col: usize) -> f64 {
    let (chunk, bytes, low) = match bits {
        3 => (128, 1536, 2),
        4 => (32, 512, 4),
        _ => (64, 1280, 4),
    };
    let base = (row / TILE * (width / chunk) + col / chunk) * bytes;
    let (lane, at) = (row % TILE, col % chunk);
    let block = 128 / low;
    let plane = &codes[base + at / block * 512 + lane * 16..];
    let bit = at % block * low;
    let mut code = usize::from(plane[bit / 8] >> (bit % 8)) & ((1 << low) - 1);
    if bits != 4 {
        let high = &codes[base + 1024 + lane * chunk / 8..];
        code |= usize::from(high[at / 8] >> (at % 8) & 1) << low;
    }
    level(bits, code)
}
/// Weights of one cyclic 576-weight block, given its `144 * rate` bits.
fn decode(stream: &[bool], rate: usize, lut: &[u8]) -> Vec<f64> {
    assert_eq!(stream.len(), 144 * rate);
    let mut out = Vec::with_capacity(576);
    for t in 0..144 {
        let end = rate * (t + 1) + stream.len();
        let state = (end - 16..end).fold(0u32, |s, i| s << 1 | u32::from(stream[i % stream.len()]));
        let mut h = state ^ state >> 8;
        h = (h * 0x88b5) & 0xffff;
        h ^= h >> 7;
        h = (h * 0xdb2d) & 0xffff;
        h ^= h >> 9;
        for d in 0..4 {
            let at = (h as usize & 1023) * 4 + ((d + (h >> 14) as usize) & 3);
            let value = f64::from(i8::from_le_bytes([lut[at]])) / 36.;
            out.push(if h >> (10 + d) & 1 == 0 {
                value
            } else {
                -value
            });
        }
    }
    out
}
fn bits(units: impl IntoIterator<Item = u16>) -> Vec<bool> {
    let one = |u: u16| (0..16).rev().map(move |i| u >> i & 1 == 1);
    units.into_iter().flat_map(one).collect()
}
/// Undo the tiled order of an expert or output row and decode it.
fn trellis(payload: &[u8], width: usize, rate: usize, row: usize, lut: &[u8]) -> Vec<f64> {
    let mut units = Vec::new();
    for chunk in 0..width / 64 {
        let mut at = (row / TILE * (width / 64) + chunk) * TILE * rate * 2;
        for part in [8, 4, 2, 1].into_iter().filter(|p| rate & p != 0) {
            let own = &payload[at + row % TILE * part * 2..][..part * 2];
            let own = own.as_chunks::<2>().0.iter();
            let own: Vec<_> = own.map(|b| u16::from_le_bytes(*b)).collect();
            for i in 0..part {
                // The high half of a little-endian word is its second unit.
                units.push(own[if part == 1 { 0 } else { i ^ 1 }]);
            }
            at += TILE * part * 2;
        }
    }
    let stream = bits(units);
    let blocks = stream.chunks_exact(144 * rate);
    blocks.flat_map(|b| decode(b, rate, lut)).collect()
}
fn dot(weights: &[f64], x: &[f32]) -> f64 {
    assert_eq!(weights.len(), x.len());
    weights.iter().zip(x).map(|(w, x)| w * f64::from(*x)).sum()
}

#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn fv51_rotation_matches_its_definition() {
    let g = Metal::new(Bytes(8 * MIB)).unwrap();
    let mut r = Random(7);
    for (order, block) in [(9u32, 256u32), (9, 128), (3, 1024)] {
        let n = (order * block) as usize;
        let (signs, mix) = (r.signs(n), r.orthogonal(order as usize));
        for batch in [1u32, 3] {
            let x = r.floats(n * batch as usize);
            let args = Args {
                width: order * block,
                height: order,
                block,
                batch,
                ..Default::default()
            };
            let inputs = [f32s(&g, &x), f32s(&g, &signs), f32s(&g, &mix)];
            let y = reals(&g, launch(&g, "k_fv51_rot", args, &inputs));
            for (y, x) in y.chunks_exact(n).zip(x.chunks_exact(n)) {
                close(y, &rotated(x, &signs, &mix, order as usize));
            }
        }
    }
}

/// Every batch size must reproduce the single-row bits, because prefill and decode share KV.
fn batches(g: &Metal, args: Args, x: &[f32], inputs: &[BufferBinding]) -> Vec<f32> {
    let (w, h) = (args.width as usize, args.height as usize);
    let mut single = Vec::new();
    for row in x.chunks_exact(w) {
        let mut all = vec![f32s(g, row)];
        all.extend_from_slice(inputs);
        single.extend(reals(g, launch(g, "k_fv51_mm_b1", args, &all)));
    }
    for batch in [1usize, 2, 8, 9, 16] {
        let mut all = vec![f32s(g, &x[..batch * w])];
        all.extend_from_slice(inputs);
        let args = Args {
            batch: u32::try_from(batch).unwrap(),
            ..args
        };
        let tiled = reals(g, launch(g, "k_fv51_mm_tiled", args, &all));
        let same = tiled.iter().zip(&single[..batch * h]);
        assert!(same.into_iter().all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    single
}

#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn fv51_scalar_codes_match_fp64_at_every_batch() {
    let g = Metal::new(Bytes(64 * MIB)).unwrap();
    let mut r = Random(11);
    let lut = buf(&g, &r.bytes(4096));
    for (tag, group, width) in [(3u32, 128, 2304u32), (4, 128, 3072), (5, 64, 2304)] {
        let (w, h, bits) = (width as usize, 64, tag as usize);
        let codes = r.bytes(w * h * bits / 8);
        let scales = r.halves(w * h / group);
        let x = r.floats(16 * w);
        let args = Args {
            width,
            height: 64,
            batch: 1,
            tag,
            ..Default::default()
        };
        let inputs = [buf(&g, &codes), f16s(&g, &scales), lut.clone()];
        let y = batches(&g, args, &x, &inputs);
        for (y, x) in y.chunks_exact(h).zip(x.chunks_exact(w)).step_by(5) {
            let row = |i: usize| -> Vec<f64> {
                let scale = |c: usize| (i / TILE * (w / group) + c / group) * TILE + i % TILE;
                (0..w)
                    .map(|c| scalar(&codes, w, bits, i, c) * half(scales[scale(c)]))
                    .collect()
            };
            let expected: Vec<_> = (0..h).map(|i| dot(&row(i), x)).collect();
            close(y, &expected);
        }
    }
}

#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn fv51_output_trellis_matches_fp64_at_every_batch() {
    let g = Metal::new(Bytes(64 * MIB)).unwrap();
    let mut r = Random(13);
    let (w, h) = (EDGE, 64);
    let table = r.bytes(4096);
    let codes = r.bytes(w * h / 4);
    let gains = r.halves(h);
    let x = r.floats(16 * w);
    let args = Args {
        width: EMBEDDING,
        height: 64,
        batch: 1,
        tag: 8,
        ..Default::default()
    };
    let inputs = [buf(&g, &codes), f16s(&g, &gains), buf(&g, &table)];
    let y = batches(&g, args, &x, &inputs);
    let rows: Vec<_> = (0..h).map(|i| trellis(&codes, w, 8, i, &table)).collect();
    for (y, x) in y.chunks_exact(h).zip(x.chunks_exact(w)).step_by(5) {
        let expected = rows.iter().zip(&gains);
        let expected: Vec<_> = expected.map(|(w, s)| dot(w, x) * half(*s)).collect();
        close(y, &expected);
    }
}

/// Expert records for one stage, and its payload size. Other experts keep the lowest rate.
fn expert_table(routed: &[(u32, u32)], stage: u32, width: u32) -> (Vec<u32>, u32) {
    let mut meta = Vec::new();
    let mut total = 0;
    for id in 0..EXPERTS {
        let rate = routed.iter().find(|(e, _)| *e == id).map_or(4, |(_, r)| *r);
        // Each stage reads its own pair of columns.
        let pair = |v: u32, other: u32| if stage == 0 { [v, other] } else { [other, v] };
        meta.extend(pair(rate, 0).into_iter().chain(pair(total, 1)));
        total += EMBEDDING * width * rate / 32;
    }
    (meta, total)
}

#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn fv51_experts_match_fp64_for_every_rate() {
    let g = Metal::new(Bytes(256 * MIB)).unwrap();
    let mut r = Random(17);
    let table = r.bytes(4096);
    // Routed experts and their rates. The others keep the lowest rate and are never read.
    let routed = [(0u32, 5u32), (3, 8), (64, 4), (99, 7), (127, 6)];
    // Three tokens, so that each one must read its own shared input row.
    let mut slots = vec![127u32, 3, 0, 99, 64, 3, 128, u32::MAX];
    slots.extend([3, 0, 127, 127, 99, 64, 0, 3, 64, 99, 128, 0, 3, 127, 99, 64]);
    let count = slots.len();
    for (stage, width) in [(0u32, EMBEDDING), (1, EXPERT_DIM)] {
        let w = width as usize;
        let (meta, total) = expert_table(&routed, stage, width);
        let codes = region(&g, total as usize);
        let gains = r.halves(EXPERTS as usize * EDGE);
        let mut payloads = std::collections::HashMap::new();
        for (id, rate) in routed {
            let payload = r.bytes(EDGE * w * rate as usize / 32);
            let at = meta[id as usize * 4 + 2 + stage as usize] as usize;
            put(&g, &codes, at, &payload);
            payloads.insert(id, (rate as usize, payload));
        }
        let shared = stage == 0;
        let share = if shared { ACTIVE_EXPERTS as usize } else { 1 };
        let x = r.floats(count / share * w);
        let mut args = Args {
            width,
            height: EMBEDDING,
            batch: u32::try_from(count).unwrap(),
            experts: EXPERTS,
            flags: u32::from(shared),
            length: u64::from(total),
            ..Default::default()
        };
        args.param[0] = stage;
        let inputs = [
            f32s(&g, &x),
            codes,
            f16s(&g, &gains),
            u32s(&g, &meta),
            buf(&g, &table),
            u32s(&g, &slots),
        ];
        let y = reals(&g, launch(&g, "k_fv51_moe", args, &inputs));
        for (slot, (id, y)) in slots.iter().zip(y.as_chunks::<EDGE>().0.iter()).enumerate() {
            let Some((rate, payload)) = payloads.get(id) else {
                assert!(y.iter().all(|v| *v == 0.));
                continue;
            };
            let x = &x[slot / share * w..][..w];
            let rows: Vec<_> = (0..33).chain(1140..1164).chain(2270..EDGE).collect();
            let expected: Vec<_> = rows
                .iter()
                .map(|i| {
                    let gain = half(gains[*id as usize * EDGE + i]);
                    dot(&trellis(payload, w, *rate, *i, &table), x) * gain
                })
                .collect();
            let actual: Vec<_> = rows.iter().map(|i| y[*i]).collect();
            close(&actual, &expected);
        }
    }
}

/// Tier and row of every token. Tokens outside the cases use the first row.
fn token_tables(cases: &[(u32, u8, u32)]) -> (Vec<u8>, Vec<u32>) {
    let mut tiers = vec![0u8; VOCAB as usize];
    let mut rows = vec![0u32; VOCAB as usize];
    for (id, tier, row) in cases.iter().filter(|(id, ..)| *id < VOCAB) {
        tiers[*id as usize] = *tier;
        rows[*id as usize] = *row;
    }
    (tiers, rows)
}

/// Decode one packed row and undo its rotation.
fn embedding_row(
    tier: usize,
    codes: &[u8],
    scales: &[u16],
    table: &[u8],
    signs: &[f32],
    mix: &[f32],
) -> Vec<f64> {
    let width = 4 - tier.min(1);
    let weight = |c: usize| {
        let at = c * width;
        let next = codes.get(at / 8 + 1).copied().unwrap_or(0);
        let pair = u16::from_le_bytes([codes[at / 8], next]) >> (at % 8);
        level(width, usize::from(pair) & ((1 << width) - 1)) * half(scales[c / 128])
    };
    let values: Vec<f64> = if tier < 2 {
        (0..EDGE).map(weight).collect()
    } else {
        let unit = |p: &[u8; 2]| u16::from_be_bytes(*p);
        let blocks = codes.as_chunks::<126>().0.iter();
        blocks
            .flat_map(|b| decode(&bits(b.as_chunks::<2>().0.iter().map(unit)), 7, table))
            .map(|w| w * half(scales[0]))
            .collect()
    };
    // The inverse rotation applies the transposed mixing matrix, then the signs.
    let turned: Vec<f32> = (0..81).map(|i| mix[i % 9 * 9 + i / 9]).collect();
    let values: Vec<_> = values.into_iter().map(|x| x as f32).collect();
    let out = rotated(&values, &vec![1.; EDGE], &turned, 9);
    out.iter()
        .zip(signs)
        .map(|(x, s)| x * f64::from(*s))
        .collect()
}

#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn fv51_embedding_reads_all_four_tables() {
    let g = Metal::new(Bytes(256 * MIB)).unwrap();
    let mut r = Random(19);
    let table = r.bytes(4096);
    // Token, tier and row. The last three entries must produce zeros.
    let cases = [
        (0u32, 0u8, 16_383u32),
        (7, 1, 32_767),
        (99, 2, 150_847),
        (200_057, 3, 57),
        (5, 0, 0),
        (6, 4, 0),
        (8, 2, 150_848),
        (VOCAB, 0, 0),
    ];
    let (tiers, rows) = token_tables(&cases);
    // Rows, code bytes per row and scales per row of the packed tables.
    let [n4, n3, tail, _] = FV51_EMBED_ROWS.map(|n| n as usize);
    let sizes = [(n4, 1152, 18), (n3, 864, 18), (tail, 504, 1)];
    let packed =
        sizes.map(|(n, bytes, scales)| (region(&g, n * bytes), region(&g, n * scales * 2)));
    let plain = region(&g, 58 * EDGE * 4);
    let mut expected = Vec::new();
    let (signs, mix) = (r.signs(EDGE), r.orthogonal(9));
    for (id, tier, row) in cases {
        let (tier, row) = (usize::from(tier), row as usize);
        if id >= VOCAB || tier > 3 || tier < 3 && row >= sizes[tier].0 {
            expected.push(None);
            continue;
        }
        if tier == 3 {
            let values = r.floats(EDGE);
            let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            put(&g, &plain, row * bytes.len(), &bytes);
            expected.push(Some(values.into_iter().map(f64::from).collect::<Vec<_>>()));
            continue;
        }
        let (_, bytes, count) = sizes[tier];
        let (codes, scales) = (r.bytes(bytes), r.halves(count));
        let raw: Vec<_> = scales.iter().flat_map(|x| x.to_le_bytes()).collect();
        put(&g, &packed[tier].0, row * bytes, &codes);
        put(&g, &packed[tier].1, row * raw.len(), &raw);
        expected.push(Some(embedding_row(
            tier, &codes, &scales, &table, &signs, &mix,
        )));
    }
    let ids: Vec<_> = cases.iter().map(|c| c.0).collect();
    let mut inputs = vec![u32s(&g, &ids), buf(&g, &tiers), u32s(&g, &rows)];
    inputs.extend(
        packed
            .into_iter()
            .flat_map(|(codes, scales)| [codes, scales]),
    );
    inputs.extend([plain, buf(&g, &table), f32s(&g, &signs), f32s(&g, &mix)]);
    let args = Args {
        batch: u32::try_from(cases.len()).unwrap(),
        ..Default::default()
    };
    let y = reals(&g, launch(&g, "k_fv51_embed", args, &inputs));
    for (y, expected) in y.as_chunks::<EDGE>().0.iter().zip(&expected) {
        match expected {
            Some(values) => close(y, values),
            None => assert!(y.iter().all(|v| *v == 0.)),
        }
    }
}

#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn fv51_gather_orders_and_caps_every_token() {
    let g = Metal::new(Bytes(16 * MIB)).unwrap();
    let mut r = Random(23);
    let x: Vec<_> = r.floats(VOCAB as usize).iter().map(|x| x * 40.).collect();
    // 7919 is coprime to the vocabulary size, so this visits every row once.
    let mut rows: Vec<_> = (0..u64::from(VOCAB))
        .map(|i| u32::try_from(i * 7919 % u64::from(VOCAB)).unwrap())
        .collect();
    let args = Args {
        batch: 1,
        ..Default::default()
    };
    let expected: Vec<_> = rows
        .iter()
        .map(|i| 30. * (f64::from(x[*i as usize]) / 30.).tanh())
        .collect();
    let data = f32s(&g, &x);
    let y = launch(&g, "k_fv51_gather", args, &[data.clone(), u32s(&g, &rows)]);
    close(&reals(&g, y), &expected);
    rows[1] = VOCAB;
    let y = launch(&g, "k_fv51_gather", args, &[data, u32s(&g, &rows)]);
    assert_eq!(reals(&g, y)[1], 0.);
}

#[test]
#[ignore = "requires Apple Silicon and Metal"]
fn half_precision_controls_match_a_single_row() {
    let g = Metal::new(Bytes(16 * MIB)).unwrap();
    let mut r = Random(29);
    let (w, h) = (EDGE, 32);
    let weights = f16s(&g, &r.halves(w * h));
    let x = r.floats(16 * w);
    let args = Args {
        width: EMBEDDING,
        height: 32,
        parts: 1,
        tag: 1,
        experts: 1,
        length: u64::from(EMBEDDING) * 2,
        ..Default::default()
    };
    let run = |x: &[f32], batch: u32| {
        let ids = u32s(&g, &vec![0; batch as usize]);
        let inputs = [f32s(&g, x), weights.clone(), ids];
        words(
            &g,
            launch(&g, "k_q4k_mm_dec", Args { batch, ..args }, &inputs),
        )
    };
    let single: Vec<_> = x.chunks_exact(w).flat_map(|x| run(x, 1)).collect();
    assert_eq!(run(&x, 16), single);
}
