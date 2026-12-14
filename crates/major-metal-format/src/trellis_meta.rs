use crate::{Error, Result, cursor::Cursor, gguf::*, metadata::Metadata};
use major_metal_core::{limits::*, *};
use std::collections::HashMap;

/// A descriptor encodes scalar states or four-wide vector states. The latter advance
/// by an integral number of bits per vector, not necessarily per weight.
#[derive(Clone, Copy, Debug)]
pub struct TrellisTile {
    pub kind: TrellisKind,
    pub bits: u32,
    pub word: u32,
    pub lookup: u32,
    pub multipliers: [u32; 2],
}
impl TrellisTile {
    /// Parse exactly one I32[8] descriptor before using its code stream.
    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut c = Cursor { at: 0, data };
        let kind = match c.u32()? {
            0 => TrellisKind::Hash,
            2 => TrellisKind::Nvfp4,
            3 => TrellisKind::Vhash,
            _ => return Err(Error::Trellis),
        };
        let bits = c.u32()?;
        let valid = match kind {
            TrellisKind::Hash => (1..=4).contains(&bits),
            TrellisKind::Vhash => (2..=10).contains(&bits),
            TrellisKind::Nvfp4 => bits == 0,
        };
        if !valid {
            return Err(Error::Rate);
        }
        // NVFP4 uses a zero sentinel. Each 16 nibbles have one scale byte.
        let bits = if kind == TrellisKind::Nvfp4 { 4 } else { bits };
        let tile = Self {
            kind,
            bits,
            word: c.u32()?,
            lookup: c.u32()?,
            multipliers: [c.u32()?, c.u32()?],
        };
        c.take(8)?;
        if data.len() != 32 {
            return Err(Error::Shape);
        }
        assert_eq!(c.at, 32);
        assert!(tile.bits > 0);
        Ok(tile)
    }
    fn width(self) -> u32 {
        if self.kind == TrellisKind::Vhash {
            4
        } else {
            1
        }
    }
}

fn typed<'a>(dir: &'a Directory, key: &str, tag: u32, dims: &[u64]) -> Result<&'a Tensor> {
    let t = shape(dir, key, dims)?;
    if t.tag != tag {
        return Err(Error::Trellis);
    }
    assert_eq!(t.dims, dims);
    assert_eq!(t.tag, tag);
    Ok(t)
}
struct Matrix<'a> {
    stem: &'a str,
    suffix: &'a str,
    input: u64,
    output: u64,
    count: u64,
    rot_in: u32,
    rot_out: u32,
}
impl Matrix<'_> {
    fn rates(&self, stream: &[u8], codes: &Tensor) -> Result<(TrellisKind, u8, u8)> {
        let (w, h) = (self.input, self.output);
        let mut words = 0u64;
        let mut min = TRELLIS_BIT_RATE_MAX;
        let mut max = TRELLIS_BIT_RATE_MIN;
        let mut first = None;
        for bytes in stream.as_chunks::<32>().0 {
            let tile = TrellisTile::parse(bytes)?;
            let lookup_end = match tile.kind {
                TrellisKind::Hash => tile.lookup.checked_add(127),
                TrellisKind::Vhash => tile.lookup.checked_add(256),
                TrellisKind::Nvfp4 => Some(0),
            };
            if lookup_end.is_none_or(|end| end > 1272) {
                return Err(Error::Trellis);
            }
            if u64::from(tile.word) != words {
                return Err(Error::Trellis);
            }
            first.get_or_insert(tile.kind);
            let rate = u8::try_from(tile.bits.div_ceil(tile.width()))?;
            min = min.min(rate);
            max = max.max(rate);
            let bits = w
                .checked_mul(h)
                .and_then(|s| s.checked_mul(u64::from(tile.bits)))
                .ok_or(Error::Overflow)?;
            let payload = if tile.kind == TrellisKind::Nvfp4 {
                bits / 16 + bits / 128
            } else {
                bits / u64::from(tile.width()) / 16
            };
            words = words.checked_add(payload).ok_or(Error::Overflow)?;
        }
        if words != codes.dims[0] {
            return Err(Error::Trellis);
        }

        assert!(min <= max);
        assert!(words > 0);
        Ok((first.ok_or(Error::Missing)?, min, max))
    }

    fn check(&self, dir: &Directory, data: &[u8]) -> Result<TrellisTensorDesc> {
        let name = |kind: &str| format!("{}.trellis_{kind}{}", self.stem, self.suffix);
        let (w, h, n) = (self.input, self.output, self.count);
        if !matches!(self.rot_in, 256 | 384 | 768 | 3072)
            || !matches!(self.rot_out, 1 | 32 | 384 | 768 | 1024 | 3072)
            || !w.is_multiple_of(u64::from(self.rot_in))
            || !h.is_multiple_of(u64::from(self.rot_out))
        {
            return Err(Error::Trellis);
        }
        let desc = typed(dir, &name("desc"), 26, &[8, n])?;
        let gamma = typed(dir, &name("gamma"), 1, &[(w + h) / 16, n])?;
        let signs = typed(dir, &name("signs"), 24, &[(w + h) / 8, n])?;
        let scale = typed(dir, &name("scale"), 0, &[n])?;
        let codes = dir.get(&name("codes")).ok_or(Error::Missing)?;
        if codes.tag != 25 || codes.dims.len() != 1 {
            return Err(Error::Trellis);
        }
        let (kind, min, max) = self.rates(desc.data(data)?, codes)?;
        let rbs = if self.suffix.is_empty() {
            0
        } else {
            typed(dir, &name("rbs"), 0, &[w / 256, h])?.offset
        };
        if dir.contains_key(&name("io_scale")) {
            typed(dir, &name("io_scale"), 0, &[w + h])?;
        }
        assert!(min <= max);
        assert!(max <= TRELLIS_BIT_RATE_MAX);
        Ok(TrellisTensorDesc {
            weight_name: format!("{}.weight", self.stem),
            rot_in: self.rot_in,
            rot_out: self.rot_out,
            codes_offset_bytes: Bytes(codes.offset),
            codes_bytes: Bytes(codes.length),
            desc_offset_bytes: Bytes(desc.offset),
            gamma_offset_bytes: Bytes(gamma.offset),
            signs_offset_bytes: Bytes(signs.offset),
            scale_offset_bytes: Bytes(scale.offset),
            rbs_offset_bytes: Bytes(rbs),
            kind,
            bit_rate_min: min,
            bit_rate_max: max,
        })
    }
}

type Layers = [HashMap<String, String>; LAYERS as usize];
pub fn validate(
    meta: &mut Metadata<'_>,
    dir: &Directory,
    data: &[u8],
    layers: &mut Layers,
) -> Result<HashMap<String, TrellisTensorDesc>> {
    let names = meta.strings("trellis.weight_names")?;
    let input = meta.uints("trellis.rot_in")?;
    let output = meta.uints("trellis.rot_out")?;
    if names.len() != TRELLIS_WEIGHTS as usize
        || input.len() != names.len()
        || output.len() != names.len()
    {
        return Err(Error::Trellis);
    }
    let mut result = HashMap::new();
    for ((name, &rot_in), &rot_out) in names.into_iter().zip(input).zip(output) {
        let stem = name.strip_suffix(".weight").ok_or(Error::Trellis)?;
        let desc = if stem == "output" {
            head(dir, data, rot_in, rot_out)?
        } else {
            let (index, slot) = stem
                .strip_prefix("blk.")
                .and_then(|s| s.split_once('.'))
                .ok_or(Error::Trellis)?;
            let i = index.parse::<usize>().map_err(|_| Error::Trellis)?;
            let layer = layers.get_mut(i).ok_or(Error::Trellis)?;
            if index != i.to_string() || (slot.ends_with("conv_proj") && i % 6 != 5) {
                return Err(Error::Trellis);
            }
            let &(_, w, h) = MATRICES
                .iter()
                .find(|(s, _, _)| *s == slot)
                .ok_or(Error::Trellis)?;
            let count = match slot {
                "ffn_down_exps" => 128,
                "ffn_gate_up_exps" => 256,
                _ => 1,
            };
            layer.insert(slot.into(), name.into());
            Matrix {
                stem,
                suffix: "",
                input: w,
                output: h,
                count,
                rot_in,
                rot_out,
            }
            .check(dir, data)?
        };
        if result.insert(name.into(), desc).is_some() {
            return Err(Error::Duplicate);
        }
    }
    embedding(dir, data)?;
    assert!(result.contains_key("output.weight"));
    assert_eq!(result.len(), TRELLIS_WEIGHTS as usize);
    Ok(result)
}

fn embedding(dir: &Directory, data: &[u8]) -> Result<()> {
    let table = typed(dir, "token_embd.trellis_desc", 26, &[8, 4])?;
    let rows = typed(dir, "token_embd.trellis_rows", 26, &[2, 201024])?;
    typed(dir, "token_embd.trellis_scale", 1, &[201024])?;
    typed(dir, "token_embd.trellis_signs", 24, &[288])?;
    typed(dir, "token_embd.trellis_lut", 1, &[508])?;
    let codes = dir.get("token_embd.trellis_codes").ok_or(Error::Missing)?;
    if codes.tag != 25 || codes.dims.len() != 1 {
        return Err(Error::Trellis);
    }
    for (i, bytes) in table.data(data)?.as_chunks::<32>().0.iter().enumerate() {
        let t = TrellisTile::parse(bytes)?;
        if t.kind != TrellisKind::Hash
            || t.bits != u32::try_from(i + 1)?
            || t.lookup != 127 * u32::try_from(i)?
        {
            return Err(Error::Trellis);
        }
    }
    let mut c = Cursor {
        data: rows.data(data)?,
        at: 0,
    };
    for _ in 0..PADDED_VOCAB {
        let word = u64::from(c.u32()?);
        let group = u64::from(c.u32()?);
        if group >= 4 || word + 144 * (group + 1) > codes.dims[0] {
            return Err(Error::Trellis);
        }
    }
    assert_eq!(c.at, rows.length);
    assert_eq!(table.length, 128);
    Ok(())
}

fn head(dir: &Directory, data: &[u8], rot_in: u32, rot_out: u32) -> Result<TrellisTensorDesc> {
    const HEIGHTS: [u64; 3] = [138224, 32544, 29232];
    typed(dir, "output.trellis_lut", 1, &[1272])?;
    typed(dir, "output.trellis_dense", 0, &[2304, 58])?;
    typed(dir, "output.trellis_rs", 0, &[200000])?;
    let index = typed(dir, "output.trellis_idx", 26, &[201024])?;
    let mut rows = Cursor {
        data: index.data(data)?,
        at: 0,
    };
    let mut seen = vec![false; VOCAB as usize];
    for token in 0..PADDED_VOCAB {
        let idx = rows.u32()?;
        if token < VOCAB {
            let used = seen.get_mut(idx as usize).ok_or(Error::Trellis)?;
            if *used {
                return Err(Error::Duplicate);
            }
            *used = true;
        } else if idx != VOCAB {
            return Err(Error::Trellis);
        }
    }
    let mut groups = Vec::new();
    for (i, output) in HEIGHTS.into_iter().enumerate() {
        let m = Matrix {
            stem: "output",
            suffix: &format!("_{i}"),
            input: 2304,
            output,
            count: 1,
            rot_in,
            rot_out,
        };
        groups.push(m.check(dir, data)?);
    }
    assert_eq!(groups.len(), 3);
    assert_eq!(rows.at, index.length);
    let mut group = groups.remove(0);
    for g in groups {
        group.bit_rate_min = group.bit_rate_min.min(g.bit_rate_min);
        group.bit_rate_max = group.bit_rate_max.max(g.bit_rate_max);
    }
    Ok(group)
}
