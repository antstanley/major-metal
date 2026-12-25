use crate::{
    Error, Result,
    cursor::{Cursor, align},
    metadata::Metadata,
    trellis_meta,
};
use major_metal_core::{limits::*, *};
use std::collections::HashMap;

/// Exact GGML payload, including internal integer streams hidden by logical trellis descriptors.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub tag: u32,
    pub dims: Vec<u64>,
    pub offset: u64,
    pub length: u64,
}
impl Tensor {
    /// Return the logical bytes after checking the backing slice again.
    pub fn data<'a>(&self, bytes: &'a [u8]) -> Result<&'a [u8]> {
        let range = Bytes(self.offset)
            .range(Bytes(self.length), Bytes(u64::try_from(bytes.len())?))
            .map_err(|_| Error::Truncated)?;
        assert!(range.end <= bytes.len());
        assert_eq!(range.len(), usize::try_from(self.length)?);
        Ok(&bytes[range])
    }
}
/// Immutable by convention once bound. The directory also indexes auxiliary scales.
pub type Directory = HashMap<String, Tensor>;
/// One fully validated GGUF with metadata borrowing the input bytes.
pub struct Gguf<'a> {
    pub manifest: ModelManifest,
    pub tokenizer: TokenizerData<'a>,
    pub directory: Directory,
    pub layers: [HashMap<String, String>; LAYERS as usize],
}
/// GGML contiguous row size, in bytes. Blocks never straddle rows.
pub fn row_bytes(tag: u32, width: u64) -> Result<u64> {
    let (block, bytes) = match tag {
        0 | 26 => (1, 4),
        1 | 25 | 30 => (1, 2),
        24 => (1, 1),
        6 => (32, 22),
        8 => (32, 34),
        12 => (256, 144),
        14 => (256, 210),
        _ => return Err(Error::Type),
    };
    if width == 0 || !width.is_multiple_of(block) {
        return Err(Error::Shape);
    }
    assert!(block > 0);
    assert!(bytes > 0);
    (width / block).checked_mul(bytes).ok_or(Error::Overflow)
}

fn tensor(c: &mut Cursor<'_>) -> Result<Tensor> {
    let rank = c.u32()?;
    if !(1..=4).contains(&rank) {
        return Err(Error::Shape);
    }
    let mut dims = Vec::new();
    for _ in 0..rank {
        let d = c.u64()?;
        if d == 0 {
            return Err(Error::Shape);
        }
        dims.push(d);
    }
    let tag = c.u32()?;
    let offset = c.u64()?;
    let mut length = row_bytes(tag, dims[0])?;
    for d in &dims[1..] {
        length = length.checked_mul(*d).ok_or(Error::Overflow)?;
    }
    assert!(length > 0);
    assert_eq!(dims.len(), rank as usize);
    Ok(Tensor {
        tag,
        dims,
        offset,
        length,
    })
}
fn directory(c: &mut Cursor<'_>, count: u64, alignment: u64) -> Result<Directory> {
    if alignment < 16 || !alignment.is_multiple_of(16) {
        return Err(Error::Alignment);
    }
    let mut tensors = HashMap::new();
    for _ in 0..count {
        let name = c.string()?;
        if name.trim().is_empty() || name.len() > 64 {
            return Err(Error::Encoding);
        }
        let t = tensor(c)?;
        if tensors.insert(name.to_owned(), t).is_some() {
            return Err(Error::Duplicate);
        }
    }
    let base = align(c.at, alignment)?;
    let mut ranges = Vec::with_capacity(tensors.len());
    for t in tensors.values_mut() {
        if !t.offset.is_multiple_of(alignment) {
            return Err(Error::Alignment);
        }
        t.offset = base.checked_add(t.offset).ok_or(Error::Overflow)?;
        t.data(c.data)?;
        ranges.push((
            t.offset,
            t.offset.checked_add(t.length).ok_or(Error::Overflow)?,
        ));
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
        return Err(Error::Overlap);
    }
    assert_eq!(ranges.len(), tensors.len());
    assert_eq!(ranges.len(), usize::try_from(count)?);
    Ok(tensors)
}

pub(crate) fn quant(name: &str, t: &Tensor) -> Result<QuantTensorDesc> {
    use QuantFormat::*;
    let ggml_type = match t.tag {
        0 => F32,
        1 => F16,
        6 => Q5_0,
        8 => Q8_0,
        12 => Q4K,
        14 => Q6K,
        30 => Bf16,
        _ => return Err(Error::Type),
    };
    assert!(t.offset > 0);
    assert!(t.length > 0);
    Ok(QuantTensorDesc {
        name: name.into(),
        ggml_type,
        dims: t.dims.clone(),
        data_offset_bytes: Bytes(t.offset),
        byte_length: Bytes(t.length),
    })
}
/// Parse a complete logical file, including all model-specific descriptor tables.
pub fn parse_gguf(bytes: &[u8]) -> Result<Gguf<'_>> {
    parse_named(bytes, "<memory>")
}
/// Parse an immutable mapping. The path is diagnostic metadata only.
pub fn parse_named<'a>(bytes: &'a [u8], path: &str) -> Result<Gguf<'a>> {
    if path.trim().is_empty() {
        return Err(Error::Encoding);
    }
    let mut c = Cursor { data: bytes, at: 0 };
    if c.take(4)? != b"GGUF" {
        return Err(Error::Magic);
    }
    if c.u32()? != GGUF_VERSION_REQUIRED {
        return Err(Error::Version);
    }
    let count = c.u64()?;
    if count == 0 || count > u64::from(GGUF_TENSORS_MAX) {
        return Err(Error::Limit);
    }
    let pairs = c.u64()?;
    let mut meta = Metadata::parse(&mut c, pairs)?;
    let alignment = u64::from(meta.uint("general.alignment", Some(32))?);
    let dir = directory(&mut c, count, alignment)?;
    meta.geometry()?;
    let tokenizer = meta.tokenizer()?;
    let is_trellis = meta.trellis();
    let mut layers = std::array::from_fn(|_| HashMap::new());
    let mut quant_tensors = HashMap::new();
    for (name, t) in &dir {
        if name.contains(".trellis_") {
            if !is_trellis {
                return Err(Error::Trellis);
            }
        } else {
            quant_tensors.insert(name.clone(), quant(name, t)?);
        }
    }
    let (weight_family, trellis_tensors, bits_per_weight) = if is_trellis {
        let desc = trellis_meta::validate(&mut meta, &dir, bytes, &mut layers)?;
        let codes = dir.get("token_embd.trellis_codes").ok_or(Error::Missing)?;
        let bpw = match codes.length {
            86_389_344 => 1.500,
            115_336_800 => 1.716,
            _ => return Err(Error::Trellis),
        };
        (WeightFamily::Trellis, desc, bpw)
    } else {
        validate_block(&dir)?;
        (
            WeightFamily::BlockQuant,
            HashMap::new(),
            bytes.len() as f64 * 8.0 / 26_070_742_528.0,
        )
    };
    validate_controls(&dir)?;
    assert!(!quant_tensors.is_empty());
    assert!(bits_per_weight.is_finite());
    Ok(Gguf {
        manifest: ModelManifest {
            id: ModelId::generate(&SystemIds),
            file_path: path.into(),
            file_size_bytes: Bytes(u64::try_from(bytes.len())?),
            weight_family,
            bits_per_weight,
            quant_tensors,
            trellis_tensors,
        },
        tokenizer,
        directory: dir,
        layers,
    })
}

pub(crate) fn shape<'a>(dir: &'a Directory, name: &str, dims: &[u64]) -> Result<&'a Tensor> {
    let t = dir.get(name).ok_or(Error::Missing)?;
    if t.dims != dims {
        return Err(Error::Shape);
    }
    assert!(t.length > 0);
    assert!(!dims.is_empty());
    Ok(t)
}
pub(crate) const MATRICES: [(&str, u64, u64); 10] = [
    ("attn_gate", 2304, 3072),
    ("attn_k", 2304, 1024),
    ("attn_q", 2304, 3072),
    ("attn_v", 2304, 1024),
    ("attn_output", 3072, 2304),
    ("attn_rel", 2304, 384),
    ("ffn_gate_up_exps", 2304, 1152),
    ("ffn_down_exps", 1152, 2304),
    ("attn_k_conv_proj", 2304, 32),
    ("attn_v_conv_proj", 2304, 32),
];
fn validate_block(dir: &Directory) -> Result<()> {
    for name in ["output.weight", "token_embd.weight"] {
        shape(dir, name, &[2304, 201024])?;
    }
    if !dir.values().any(|t| matches!(t.tag, 12 | 14)) {
        return Err(Error::Type);
    }
    for i in 0..LAYERS {
        for (slot, w, h) in MATRICES {
            if i % 6 != 5 && slot.ends_with("conv_proj") {
                continue;
            }
            let mut dims = vec![w, h];
            if slot.ends_with("exps") {
                if slot == "ffn_gate_up_exps" {
                    dims[1] *= 2;
                }
                dims.push(128);
            }
            shape(dir, &format!("blk.{i}.{slot}.weight"), &dims)?;
        }
    }
    assert!(dir.contains_key("token_embd.weight"));
    assert!(dir.contains_key("output.weight"));
    Ok(())
}
/// Elementwise kernels load direct controls as f32. Only matrix projections
/// pass through the GGML dequantizer and can accept a mixed-precision row.
fn control(dir: &Directory, name: &str, dims: &[u64], projection: bool) -> Result<()> {
    let t = shape(dir, name, dims)?;
    if !projection && t.tag != 0 {
        return Err(Error::Type);
    }
    assert_eq!(t.dims, dims);
    assert!(projection || t.length == 4 * dims.iter().product::<u64>());
    Ok(())
}
pub(crate) fn validate_controls(dir: &Directory) -> Result<()> {
    for name in ["output_res_query", "token_embd_norm", "output_norm"] {
        control(dir, &format!("{name}.weight"), &[2304], false)?;
    }
    for i in 0..LAYERS {
        let check = |slot: &str, dims: &[u64]| -> Result<()> {
            let matrix =
                matches!(slot, "ffn_gate_inp" | "attn_sink_proj") || slot.contains("_ctrl_");
            control(dir, &format!("blk.{i}.{slot}.weight"), dims, matrix)
        };
        check("ffn_res_query", &[2304])?;
        check("attn_sink_proj", &[2304, 24])?;
        for slot in ["attn_k_conv", "attn_v_conv"] {
            check(slot, &[4, 1024])?;
        }
        check("attn_q_clip", &[128, 24])?;
        check("attn_rel_clip", &[16, 24])?;
        check("attn_rel_bias", &[16, 1024])?;
        for slot in ["attn_post_conv", "ffn_post_conv"] {
            check(slot, &[4, 2304])?;
        }
        check("ffn_gate_inp", &[2304, 128])?;
        check("ffn_norm", &[2304])?;
        control(dir, &format!("blk.{i}.exp_probs_b.bias"), &[128], false)?;
        if i % 6 == 5 {
            check("attn_res_query", &[2304, 3])?;
            for axis in ["q", "k", "v"] {
                check(&format!("attn_{axis}_inp_norm"), &[2304])?;
            }
        } else {
            check("attn_norm", &[2304])?;
            if i != 0 {
                check("attn_res_query", &[2304])?;
            }
        }
        if (6..18).contains(&i) {
            check("loop_msg_query", &[2304, 4])?;
            for axis in ["q", "k", "v", "ffn"] {
                check(&format!("loop_{axis}_ctrl_down"), &[4608, 64])?;
                for gate in ["forget", "gain"] {
                    check(&format!("loop_{axis}_ctrl_{gate}"), &[64, 2304])?;
                }
            }
        }
    }
    assert!(dir.contains_key("output_norm.weight"));
    assert!(dir.len() >= LAYERS as usize);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn file(align: u32, offsets: &[u64], payload: usize) -> Vec<u8> {
        let mut data = Vec::new();
        for (i, off) in offsets.iter().enumerate() {
            data.extend(1u64.to_le_bytes());
            data.push(b'a' + u8::try_from(i).unwrap());
            data.extend(1u32.to_le_bytes());
            data.extend(6u64.to_le_bytes());
            data.extend(0u32.to_le_bytes());
            data.extend(off.to_le_bytes());
        }
        data.resize(data.len().next_multiple_of(align as usize) + payload, 0);
        data
    }
    #[test]
    fn controls_require_the_kernel_element_width() {
        let t = Tensor {
            tag: 1,
            dims: vec![128],
            offset: 32,
            length: 256,
        };
        let d = Directory::from([("control".into(), t)]);
        assert_eq!(control(&d, "control", &[128], false), Err(Error::Type));
        assert!(control(&d, "control", &[128], true).is_ok());
    }
    #[test]
    fn directory_guards() {
        let parse = |d: &[u8], a| directory(&mut Cursor { data: d, at: 0 }, 2, a);
        let ok = file(32, &[0, 32], 56);
        assert_eq!(parse(&ok, 32).unwrap()["b"].offset, 128);
        assert_eq!(parse(&ok, 0).err(), Some(Error::Alignment));
        assert_eq!(parse(&ok, 7).err(), Some(Error::Alignment));
        assert_eq!(parse(&ok, 8).err(), Some(Error::Alignment));
        assert_eq!(parse(&ok, 24).err(), Some(Error::Alignment));
        assert_eq!(parse(&ok[..ok.len() - 1], 32).err(), Some(Error::Truncated));
        assert_eq!(
            parse(&file(32, &[0, 31], 56), 32).err(),
            Some(Error::Alignment)
        );
        assert_eq!(
            parse(&file(16, &[0, 16], 48), 16).err(),
            Some(Error::Overlap)
        );
        assert_eq!(
            parse(&file(16, &[0, u64::MAX - 15], 48), 16).err(),
            Some(Error::Overflow)
        );
    }
    proptest::proptest! {
     #[test]
     fn round_trip_rows(pages in 1u32..100){
      let alignment=pages*16;
      let stride=24u64.next_multiple_of(u64::from(alignment));
      let data=file(alignment,&[0,stride],usize::try_from(stride).unwrap()+24);
      let d=directory(&mut Cursor{data:&data,at:0},2,u64::from(alignment)).unwrap();
      assert_eq!(d["b"].offset-d["a"].offset,stride);
      assert_eq!(d["b"].data(&data).unwrap(),&[0u8;24]);
     }
    }
}
