//! Checked `FV51MAC1` container used by Neutrino-2. The loader accepts one exact set of
//! tensors, renames the controls to their GGUF names and checks every value that a shader
//! uses as an index or a selector.
use crate::{
    Directory, Error, Result, Tensor,
    cursor::Cursor,
    gguf::{quant, validate_controls},
};
use layout::{Expected, Target, expected};
use major_metal_core::{limits::*, *};
use serde_json::Value;
use std::collections::HashMap;

mod layout;

const MAGIC: &[u8; 8] = b"FV51MAC1";
const SERVER_MAGIC: &[u8; 8] = b"FERMV510";
const FORMAT: &str = "fermion_v51_mac_v1";
/// Logical parameter count shared by every model of this topology.
const PARAMETERS: f64 = 26_070_742_528.0;
const F32: u32 = 0;
const F16: u32 = 1;
const SIGNED: u32 = 24;
const U32: u32 = 26;
/// Unsigned bytes, which have no GGML type number.
const BYTE: u32 = 256;

/// Attention projections: name, input width, output height and input rotation.
pub const FV51_ATTENTION: [(&str, u64, u64, &str); 6] = [
    ("q", 2304, 3072, "attn_in"),
    ("k", 2304, 1024, "attn_in"),
    ("v", 2304, 1024, "attn_in"),
    ("o", 3072, 2304, "o_in"),
    ("og", 2304, 3072, "attn_in"),
    ("rel", 2304, 384, "attn_in"),
];
/// Input rotations of a layer: name, orthogonal order and Hadamard block.
pub const FV51_ROTATIONS: [(&str, u64, u64); 4] = [
    ("attn_in", 9, 256),
    ("o_in", 3, 1024),
    ("gu", 9, 256),
    ("dn", 9, 128),
];

/// One validated model. Offsets in `directory` refer to the file and offsets in
/// `converted_directory` refer to `converted`.
pub struct Fv51<'a> {
    pub bytes: &'a [u8],
    pub manifest: ModelManifest,
    pub directory: Directory,
    pub converted: Vec<u8>,
    pub converted_directory: Directory,
}

/// Bits per weight of an attention projection. The looped layers keep finer keys and values.
#[must_use]
pub fn fv51_attention_bits(layer: u32, name: &str) -> u32 {
    assert!(layer < LAYERS);
    assert!(!name.is_empty());
    if (6..18).contains(&layer) && matches!(name, "k" | "v") {
        5
    } else {
        4
    }
}

/// Report whether a file is a Neutrino-2 container, including one for another device.
#[must_use]
pub fn is_fv51(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC) || is_fv51_server(bytes)
}

/// Report whether a file is the Neutrino-2 container for another device.
#[must_use]
pub fn is_fv51_server(bytes: &[u8]) -> bool {
    bytes.starts_with(SERVER_MAGIC)
}

/// Parse an immutable mapping. The path is diagnostic metadata only.
pub fn parse_fv51<'a>(bytes: &'a [u8], path: &str) -> Result<Fv51<'a>> {
    if path.trim().is_empty() {
        return Err(Error::Encoding);
    }
    let header = header(bytes)?;
    configuration(&header)?;
    let mut source = table(&header, bytes)?;
    let mut directory = Directory::new();
    let mut moved = Vec::new();
    for item in expected() {
        let Some(t) = source.remove(&item.source) else {
            if matches!(item.target, Target::Skip) {
                continue;
            }
            return Err(Error::Missing);
        };
        if t.tag != item.tag {
            return Err(Error::Type);
        }
        // Expert payload sizes follow their rates, which `experts` checks.
        let sized = matches!(item.target, Target::Payload);
        if (sized && t.dims.len() != 1) || (!sized && t.dims != item.dims) {
            return Err(Error::Shape);
        }
        place(&mut directory, &mut moved, item, t)?;
    }
    if !source.is_empty() {
        return Err(Error::Geometry);
    }
    values(bytes, &directory)?;
    let (converted, converted_directory) = convert(bytes, &moved)?;
    let mut controls = directory.clone();
    controls.extend(converted_directory.clone());
    validate_controls(&controls)?;
    // The manifest lists every control. Converted ones keep their source offsets.
    let mut quant_tensors = HashMap::new();
    let stored = directory.iter().filter(|(name, _)| is_control(name));
    for (name, t) in stored.chain(moved.iter().map(|(name, t)| (name, t))) {
        quant_tensors.insert(name.clone(), quant(name, t)?);
    }
    assert!(!quant_tensors.is_empty());
    assert_eq!(converted.len() as u64, FV51_CONVERTED_BYTES);
    Ok(Fv51 {
        bytes,
        manifest: ModelManifest {
            id: ModelId::generate(&SystemIds),
            file_path: path.into(),
            file_size_bytes: Bytes(u64::try_from(bytes.len())?),
            weight_family: WeightFamily::Fv51,
            bits_per_weight: bytes.len() as f64 * 8.0 / PARAMETERS,
            quant_tensors,
            trellis_tensors: HashMap::new(),
        },
        directory,
        converted,
        converted_directory,
    })
}

/// Controls carry GGUF names. Packed tensors keep their source names.
fn is_control(name: &str) -> bool {
    name.starts_with("blk.") || name.ends_with(".weight")
}

fn header(bytes: &[u8]) -> Result<Value> {
    let mut c = Cursor { data: bytes, at: 0 };
    let magic = c.bytes::<8>()?;
    if &magic == SERVER_MAGIC {
        return Err(Error::Unsupported);
    }
    if &magic != MAGIC {
        return Err(Error::Magic);
    }
    let length = c.u64()?;
    if !(1..=FV51_HEADER_BYTES_MAX).contains(&length) {
        return Err(Error::Limit);
    }
    let text = c.take(length)?;
    assert!(c.at <= FV51_DATA_OFFSET_BYTES);
    assert_eq!(text.len() as u64, length);
    serde_json::from_slice(text).map_err(|_| Error::Encoding)
}

/// Read one required header value.
fn field<'a>(v: &'a Value, key: &str) -> Result<&'a Value> {
    let group = v.as_object().ok_or(Error::Encoding)?;
    group.get(key).ok_or(Error::Missing)
}
fn number(v: &Value, key: &str) -> Result<u64> {
    field(v, key)?.as_u64().ok_or(Error::Encoding)
}
fn text<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    field(v, key)?.as_str().ok_or(Error::Encoding)
}
fn exact(group: &Value, fields: &[(&str, u64)]) -> Result<()> {
    for (key, value) in fields {
        if number(group, key)? != *value {
            return Err(Error::Geometry);
        }
    }
    assert!(!fields.is_empty());
    assert!(group.is_object());
    Ok(())
}

/// Compare the declared geometry with the only topology that the engine schedules.
fn configuration(header: &Value) -> Result<()> {
    if text(header, "format")? != FORMAT {
        return Err(Error::Version);
    }
    let config = field(header, "config")?;
    if text(config, "model_type")? != ModelManifest::ARCHITECTURE {
        return Err(Error::Geometry);
    }
    let model = field(config, "text_config")?;
    let geometry = [
        ("num_hidden_layers", LAYERS),
        ("hidden_size", EMBEDDING),
        ("num_attention_heads", HEADS),
        ("num_key_value_heads", KV_HEADS),
        ("head_dim", HEAD_DIM),
        ("n_routed_experts", EXPERTS),
        ("num_experts_per_tok", ACTIVE_EXPERTS),
        ("intermediate_size", EXPERT_DIM),
        ("vocab_size", PADDED_VOCAB),
        ("unpadded_vocab_size", VOCAB),
        ("sliding_window_size", 1024),
        ("sconv_kernel_size", 4),
        ("d_rel", 16),
        ("rel_extent", 1024),
        ("n_layers_per_attn_res_block", 6),
        ("log_scaling_n_floor", 8192),
    ];
    exact(model, &geometry.map(|(key, n)| (key, u64::from(n))))?;
    let loops = [
        ("core_start", ModelManifest::LOOP_START),
        ("core_end", ModelManifest::LOOP_END),
        ("num_passes", ModelManifest::LOOP_COUNT),
        ("gate_rank", 64),
    ];
    let loops = loops.map(|(key, n)| (key, u64::from(n)));
    exact(field(model, "loop_config")?, &loops)?;
    activations(model)?;
    assert!(model.is_object());
    packing(header)
}

/// Check the constants that the shaders fix, and the sliding-window layers.
fn activations(model: &Value) -> Result<()> {
    for (key, value) in [
        ("final_logit_softcapping", 30.0),
        ("mlp_gate_softcap", 4.0),
        ("mlp_up_softcap", 25.0),
        ("route_scale", 8.0),
        ("log_scaling_alpha", 0.1),
    ] {
        let declared = field(model, key)?.as_f64().ok_or(Error::Encoding)?;
        if (declared - value).abs() > f64::EPSILON {
            return Err(Error::Geometry);
        }
    }
    let local = field(model, "local_layer_ids")?;
    let local = local.as_array().ok_or(Error::Encoding)?;
    let sliding = (0..u64::from(LAYERS)).filter(|i| i % 6 != 5);
    if !local.iter().map(Value::as_u64).eq(sliding.map(Some)) {
        return Err(Error::Geometry);
    }
    assert_eq!(local.len(), 20);
    assert!(model.is_object());
    Ok(())
}

/// Check the fields that select a payload layout.
fn packing(header: &Value) -> Result<()> {
    let [n4, n3, nt, n0] = FV51_HEAD_ROWS.map(u64::from);
    let head = [("n4", n4), ("n3", n3), ("nt", nt), ("n0", n0)];
    exact(field(header, "head_meta")?, &head)?;
    let embed = [("tail_r", 7), ("q4_g", 128), ("q3_g", 128)];
    exact(field(header, "embed_meta")?, &embed)?;
    let bits = field(header, "attn_bits")?;
    let count = bits.as_object().ok_or(Error::Encoding)?.len();
    for i in 0..LAYERS {
        for (name, ..) in FV51_ATTENTION {
            let expected = u64::from(fv51_attention_bits(i, name));
            if number(bits, &format!("L{i:02}.{name}"))? != expected {
                return Err(Error::Geometry);
            }
        }
    }
    if count != LAYERS as usize * FV51_ATTENTION.len() {
        return Err(Error::Geometry);
    }
    assert_eq!(FV51_HEAD_ROWS.iter().sum::<u32>(), VOCAB);
    assert_eq!(FV51_EMBED_ROWS.iter().sum::<u32>(), VOCAB);
    Ok(())
}

fn entry(v: &Value) -> Result<(&str, Tensor)> {
    let name = text(v, "name")?;
    if name.is_empty() || name.len() > FV51_NAME_BYTES_MAX as usize {
        return Err(Error::Limit);
    }
    let (tag, width) = match text(v, "dtype")? {
        "<f4" => (F32, 4),
        "<f2" => (F16, 2),
        "<u4" => (U32, 4),
        "|u1" => (BYTE, 1),
        "|i1" => (SIGNED, 1),
        _ => return Err(Error::Type),
    };
    let shape = field(v, "shape")?.as_array().ok_or(Error::Encoding)?;
    if !(1..=4).contains(&shape.len()) {
        return Err(Error::Shape);
    }
    let mut length: u64 = width;
    let mut dims = Vec::with_capacity(shape.len());
    for d in shape.iter().rev() {
        let d = d.as_u64().ok_or(Error::Encoding)?;
        if d == 0 {
            return Err(Error::Shape);
        }
        length = length.checked_mul(d).ok_or(Error::Overflow)?;
        dims.push(d);
    }
    if number(v, "nbytes")? != length {
        return Err(Error::Shape);
    }
    let offset = number(v, "offset")?;
    assert!(length >= width);
    assert_eq!(dims.len(), shape.len());
    Ok((
        name,
        Tensor {
            tag,
            dims,
            offset,
            length,
        },
    ))
}

/// Read the tensor table. Dimensions are reversed so that the contiguous one comes first.
fn table(header: &Value, bytes: &[u8]) -> Result<Directory> {
    let entries = field(header, "entries")?;
    let entries = entries.as_array().ok_or(Error::Encoding)?;
    if entries.is_empty() || entries.len() > FV51_ENTRIES_MAX as usize {
        return Err(Error::Limit);
    }
    let mut dir = Directory::new();
    let mut ranges = Vec::with_capacity(entries.len());
    for v in entries {
        let (name, t) = entry(v)?;
        if t.offset < FV51_DATA_OFFSET_BYTES || !t.offset.is_multiple_of(16) {
            return Err(Error::Alignment);
        }
        t.data(bytes)?;
        let end = t.offset.checked_add(t.length).ok_or(Error::Overflow)?;
        ranges.push((t.offset, end));
        if dir.insert(name.to_owned(), t).is_some() {
            return Err(Error::Duplicate);
        }
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
        return Err(Error::Overlap);
    }
    assert_eq!(ranges.len(), dir.len());
    assert_eq!(dir.len(), entries.len());
    Ok(dir)
}

/// File one checked tensor under its engine name.
fn place(
    dir: &mut Directory,
    moved: &mut Vec<(String, Tensor)>,
    item: Expected,
    mut t: Tensor,
) -> Result<()> {
    let before = dir.len() + moved.len();
    match item.target {
        Target::Skip => return Ok(()),
        Target::Keep | Target::Payload => {
            dir.insert(item.source, t);
        }
        Target::Rename(name) => {
            // GGUF omits the unit channel of a depthwise filter.
            t.dims.retain(|d| *d != 1);
            dir.insert(name, t);
        }
        Target::Convert(name) => moved.push((name, t)),
        Target::Split(names) => {
            let count = t.dims.pop().ok_or(Error::Shape)?;
            if count != u64::try_from(names.len())? {
                return Err(Error::Shape);
            }
            t.length /= count;
            for name in names {
                dir.insert(name, t.clone());
                t.offset = t.offset.checked_add(t.length).ok_or(Error::Overflow)?;
            }
        }
    }
    assert!(dir.len() + moved.len() > before);
    assert!(before < FV51_ENTRIES_MAX as usize);
    Ok(())
}

fn words<const N: usize>(bytes: &[u8]) -> Result<&[[u8; N]]> {
    let (chunks, rest) = bytes.as_chunks::<N>();
    if chunks.is_empty() || !rest.is_empty() {
        return Err(Error::Shape);
    }
    assert!(N > 0);
    assert_eq!(chunks.len() * N, bytes.len());
    Ok(chunks)
}

fn payload<'a>(bytes: &'a [u8], dir: &Directory, name: &str) -> Result<&'a [u8]> {
    dir.get(name).ok_or(Error::Missing)?.data(bytes)
}

/// Check each stored value that a shader uses as an index or a selector.
fn values(bytes: &[u8], dir: &Directory) -> Result<()> {
    lookups(
        payload(bytes, dir, "embed.tier_of_tok")?,
        payload(bytes, dir, "embed.row_of_tok")?,
    )?;
    permutation(payload(bytes, dir, "head.inv_perm")?)?;
    for name in ["embed", "head"] {
        signs(payload(bytes, dir, &format!("{name}.sg"))?)?;
        orthogonal(payload(bytes, dir, &format!("{name}.Q"))?, 9)?;
    }
    for i in 0..LAYERS {
        for (name, order, _) in FV51_ROTATIONS {
            signs(payload(bytes, dir, &format!("L{i:02}.sg.{name}"))?)?;
            let q = payload(bytes, dir, &format!("L{i:02}.Q.{name}"))?;
            orthogonal(q, usize::try_from(order)?)?;
        }
        let sizes = [("gu", 2304u64), ("dn", 1152)].map(|(stage, width)| {
            let t = dir.get(&format!("L{i:02}.moe.{stage}_pay"));
            t.map(|t| (width, t.length)).ok_or(Error::Missing)
        });
        let [gu, dn] = sizes;
        let meta = payload(bytes, dir, &format!("L{i:02}.moe.meta"))?;
        experts(meta, [gu?, dn?])?;
    }
    assert!(dir.contains_key("head.inv_perm"));
    assert!(dir.len() > LAYERS as usize);
    Ok(())
}

/// Every token selects a row inside its embedding table.
fn lookups(tiers: &[u8], rows: &[u8]) -> Result<()> {
    let rows = words::<4>(rows)?;
    if rows.len() != tiers.len() {
        return Err(Error::Shape);
    }
    for (tier, row) in tiers.iter().zip(rows) {
        let count = FV51_EMBED_ROWS.get(usize::from(*tier));
        if u32::from_le_bytes(*row) >= *count.ok_or(Error::Integrity)? {
            return Err(Error::Integrity);
        }
    }
    assert!(!tiers.is_empty());
    assert_eq!(rows.len(), tiers.len());
    Ok(())
}

fn permutation(rows: &[u8]) -> Result<()> {
    let rows = words::<4>(rows)?;
    let mut seen = vec![false; rows.len()];
    for row in rows {
        let row = usize::try_from(u32::from_le_bytes(*row))?;
        let slot = seen.get_mut(row).ok_or(Error::Integrity)?;
        if std::mem::replace(slot, true) {
            return Err(Error::Integrity);
        }
    }
    assert!(seen.iter().all(|s| *s));
    assert!(!seen.is_empty());
    Ok(())
}

fn signs(values: &[u8]) -> Result<()> {
    let values = words::<4>(values)?;
    let sign = |v: &[u8; 4]| matches!(f32::from_le_bytes(*v), 1.0 | -1.0);
    if !values.iter().all(sign) {
        return Err(Error::Integrity);
    }
    assert!(!values.is_empty());
    assert!(values.len() <= 3072);
    Ok(())
}

fn orthogonal(matrix: &[u8], order: usize) -> Result<()> {
    let q: Vec<f64> = words::<4>(matrix)?
        .iter()
        .map(|v| f64::from(f32::from_le_bytes(*v)))
        .collect();
    if order == 0 || q.len() != order * order {
        return Err(Error::Shape);
    }
    for (i, a) in q.chunks_exact(order).enumerate() {
        for (j, b) in q.chunks_exact(order).enumerate() {
            let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            let error = (dot - f64::from(u8::from(i == j))).abs();
            // A NaN fails this comparison too.
            if !matches!(
                error.partial_cmp(&FV51_ORTHOGONALITY_MAX),
                Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
            ) {
                return Err(Error::Integrity);
            }
        }
    }
    assert!(order <= 9);
    assert!(q.iter().all(|v| v.is_finite()));
    Ok(())
}

/// Expert payloads follow each other in expert order and fill both stages exactly.
fn experts(meta: &[u8], stages: [(u64, u64); 2]) -> Result<()> {
    let records = words::<16>(meta)?;
    if records.len() != EXPERTS as usize {
        return Err(Error::Shape);
    }
    let mut next = [0u64; 2];
    for record in records {
        let field = words::<4>(record)?;
        for (stage, (width, _)) in stages.iter().enumerate() {
            let rate = u32::from_le_bytes(field[stage]);
            let offset = u32::from_le_bytes(field[2 + stage]);
            if !(FV51_RATE_MIN..=FV51_RATE_MAX).contains(&rate) {
                return Err(Error::Rate);
            }
            if u64::from(offset) != next[stage] {
                return Err(Error::Integrity);
            }
            next[stage] += u64::from(EMBEDDING) * width * u64::from(rate) / 32;
        }
    }
    if next
        .iter()
        .zip(&stages)
        .any(|(end, (_, length))| end != length)
    {
        return Err(Error::Integrity);
    }
    assert!(next.iter().all(|n| *n > 0));
    assert!(next.iter().all(|n| n.is_multiple_of(4)));
    Ok(())
}

/// Copy the controls whose stored order differs from the order that the kernels read.
fn convert(bytes: &[u8], moved: &[(String, Tensor)]) -> Result<(Vec<u8>, Directory)> {
    let mut data = Vec::with_capacity(usize::try_from(FV51_CONVERTED_BYTES)?);
    let mut dir = Directory::new();
    for (name, t) in moved {
        let [width, height] = t.dims[..] else {
            return Err(Error::Shape);
        };
        let source = words::<4>(t.data(bytes)?)?;
        let offset = u64::try_from(data.len())?;
        // Causal filter taps are stored newest first, but the kernel reads oldest first.
        let reverse = name.contains("_conv.");
        transpose(&mut data, source, usize::try_from(width)?, reverse)?;
        let t = Tensor {
            tag: t.tag,
            dims: vec![height, width],
            offset,
            length: t.length,
        };
        if dir.insert(name.clone(), t).is_some() {
            return Err(Error::Duplicate);
        }
    }
    if data.len() as u64 != FV51_CONVERTED_BYTES {
        return Err(Error::Shape);
    }
    assert_eq!(dir.len(), moved.len());
    assert!(dir.values().all(|t| t.offset.is_multiple_of(16)));
    Ok((data, dir))
}

/// Append the transpose of a row-major matrix, optionally with its rows in reverse order.
fn transpose(out: &mut Vec<u8>, source: &[[u8; 4]], width: usize, reverse: bool) -> Result<()> {
    if width == 0 || source.is_empty() || !source.len().is_multiple_of(width) {
        return Err(Error::Shape);
    }
    let before = out.len();
    let height = source.len() / width;
    for column in 0..width {
        for row in 0..height {
            let row = if reverse { height - 1 - row } else { row };
            out.extend_from_slice(&source[row * width + column]);
        }
    }
    assert_eq!(out.len() - before, 4 * source.len());
    assert!(height > 0);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn config() -> Value {
        let local: Vec<u32> = (0..24).filter(|i| i % 6 != 5).collect();
        let mut bits = serde_json::Map::new();
        for i in 0..LAYERS {
            for (name, ..) in FV51_ATTENTION {
                bits.insert(
                    format!("L{i:02}.{name}"),
                    json!(fv51_attention_bits(i, name)),
                );
            }
        }
        json!({
            "format": FORMAT,
            "config": {"model_type": "inkling2_loop", "text_config": {
                "num_hidden_layers": 24, "hidden_size": 2304, "num_attention_heads": 24,
                "num_key_value_heads": 8, "head_dim": 128, "swa_num_attention_heads": 24,
                "swa_num_key_value_heads": 8, "swa_head_dim": 128, "n_routed_experts": 128,
                "num_experts_per_tok": 8, "n_shared_experts": 0, "intermediate_size": 1152,
                "vocab_size": 201_024, "unpadded_vocab_size": 200_058,
                "sliding_window_size": 1024, "sconv_kernel_size": 4, "d_rel": 16,
                "rel_extent": 1024, "n_layers_per_attn_res_block": 6, "local_layer_ids": local,
                "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1,
                "final_logit_softcapping": 30.0, "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0, "route_scale": 8.0,
                "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3,
                    "gate_rank": 64}}},
            "head_meta": {"n4": 32_768, "n3": 65_536, "nt": 101_696, "n0": 58},
            "embed_meta": {"tail_r": 7, "q4_g": 128, "q3_g": 128},
            "attn_bits": bits,
        })
    }
    fn container(header: &Value) -> Vec<u8> {
        let text = serde_json::to_vec(header).unwrap();
        let mut data = MAGIC.to_vec();
        data.extend((text.len() as u64).to_le_bytes());
        data.extend(text);
        data
    }
    fn tensor(name: &str, offset: u64, shape: &[u64]) -> Value {
        let nbytes = 4 * shape.iter().product::<u64>();
        json!({"name": name, "offset": offset, "nbytes": nbytes, "dtype": "<f4", "shape": shape})
    }
    fn floats(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
    fn ints(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn header_guards() {
        let good = container(&config());
        assert!(configuration(&header(&good).unwrap()).is_ok());
        assert!(is_fv51(&good));
        assert!(is_fv51(b"FERMV510rest"));
        assert!(!is_fv51(b"GGUF"));
        assert_eq!(header(b"FERMV510").err(), Some(Error::Unsupported));
        assert_eq!(header(b"GGUFGGUF").err(), Some(Error::Magic));
        assert_eq!(header(b"FV51").err(), Some(Error::Truncated));
        assert_eq!(
            header(&good[..good.len() - 1]).err(),
            Some(Error::Truncated)
        );
        for length in [0, FV51_HEADER_BYTES_MAX + 1, u64::MAX] {
            let mut bad = good.clone();
            bad[8..16].copy_from_slice(&length.to_le_bytes());
            assert_eq!(header(&bad).err(), Some(Error::Limit));
        }
        let mut bad = good.clone();
        bad[16] = b'}';
        assert_eq!(header(&bad).err(), Some(Error::Encoding));
        assert_eq!(parse_fv51(&good, " ").err(), Some(Error::Encoding));
        assert_eq!(parse_fv51(&good, "x").err(), Some(Error::Missing));
    }
    #[test]
    fn configuration_guards() {
        for (pointer, value, error) in [
            ("/format", json!("fermion_v51_mac_v2"), Error::Version),
            ("/config/model_type", json!("other"), Error::Geometry),
            (
                "/config/text_config/hidden_size",
                json!(2305),
                Error::Geometry,
            ),
            (
                "/config/text_config/hidden_size",
                json!("2304"),
                Error::Encoding,
            ),
            (
                "/config/text_config/loop_config/num_passes",
                json!(4),
                Error::Geometry,
            ),
            (
                "/config/text_config/local_layer_ids/4",
                json!(5),
                Error::Geometry,
            ),
            (
                "/config/text_config/local_layer_ids",
                json!([0]),
                Error::Geometry,
            ),
            ("/head_meta/n3", json!(65_535), Error::Geometry),
            ("/embed_meta/tail_r", json!(8), Error::Geometry),
            ("/attn_bits/L06.k", json!(4), Error::Geometry),
            ("/attn_bits/L05.k", json!(5), Error::Geometry),
            ("/attn_bits", json!({}), Error::Missing),
            ("/attn_bits", json!([]), Error::Encoding),
            (
                "/config/text_config/route_scale",
                json!(7.5),
                Error::Geometry,
            ),
            ("/config/text_config", json!({}), Error::Missing),
            ("/config", json!(5), Error::Encoding),
            ("/head_meta", json!([]), Error::Encoding),
        ] {
            let mut bad = config();
            *bad.pointer_mut(pointer).unwrap() = value;
            assert_eq!(configuration(&bad).err(), Some(error), "{pointer}");
        }
    }
    #[test]
    fn table_guards() {
        let start = FV51_DATA_OFFSET_BYTES;
        let file = vec![0u8; usize::try_from(start).unwrap() + 64];
        let parse = |entries: Vec<Value>| table(&json!({ "entries": entries }), &file);
        let dir = parse(vec![
            tensor("a", start, &[2, 4]),
            tensor("b", start + 32, &[8]),
        ])
        .unwrap();
        assert_eq!(dir["a"].dims, [4, 2]);
        assert_eq!(dir["b"].length, 32);
        let with = |key: &str, value: Value| {
            let mut t = tensor("a", start, &[8]);
            t[key] = value;
            parse(vec![t]).err()
        };
        assert_eq!(with("offset", json!(start - 16)), Some(Error::Alignment));
        assert_eq!(with("offset", json!(start + 8)), Some(Error::Alignment));
        assert_eq!(with("offset", json!(start + 48)), Some(Error::Truncated));
        assert_eq!(with("offset", json!(u64::MAX - 15)), Some(Error::Truncated));
        assert_eq!(with("offset", json!(-16)), Some(Error::Encoding));
        assert_eq!(with("nbytes", json!(31)), Some(Error::Shape));
        assert_eq!(with("dtype", json!("<f8")), Some(Error::Type));
        assert_eq!(with("shape", json!([])), Some(Error::Shape));
        assert_eq!(with("shape", json!([8, 0])), Some(Error::Shape));
        assert_eq!(with("shape", json!([1, 1, 1, 1, 8])), Some(Error::Shape));
        assert_eq!(with("shape", json!([u64::MAX, 8])), Some(Error::Overflow));
        assert_eq!(with("name", json!("")), Some(Error::Limit));
        assert_eq!(with("name", json!("a".repeat(97))), Some(Error::Limit));
        let twice = vec![tensor("a", start, &[4]), tensor("a", start + 16, &[4])];
        assert_eq!(parse(twice).err(), Some(Error::Duplicate));
        let overlap = vec![tensor("a", start, &[8]), tensor("b", start + 16, &[4])];
        assert_eq!(parse(overlap).err(), Some(Error::Overlap));
        assert_eq!(parse(vec![]).err(), Some(Error::Limit));
        let many = vec![tensor("a", start, &[4]); FV51_ENTRIES_MAX as usize + 1];
        assert_eq!(parse(many).err(), Some(Error::Limit));
    }
    #[test]
    fn the_layout_covers_each_engine_control_once() {
        let all = expected();
        // The published file has 1149 entries.
        assert_eq!(all.len(), 1149);
        let mut dir = Directory::new();
        let mut moved = Vec::new();
        for item in all {
            let t = Tensor {
                tag: item.tag,
                dims: item.dims.clone(),
                offset: FV51_DATA_OFFSET_BYTES,
                length: item.dims.iter().product::<u64>() * if item.tag == F16 { 2 } else { 4 },
            };
            place(&mut dir, &mut moved, item, t).unwrap();
        }
        assert_eq!(moved.len(), 24 + 8);
        for (name, t) in moved {
            let dims = t.dims.iter().rev().copied().collect();
            assert!(dir.insert(name, Tensor { dims, ..t }).is_none());
        }
        assert_eq!(validate_controls(&dir), Ok(()));
        let second = &dir["blk.1.exp_probs_b.bias"];
        assert_eq!(
            (second.offset, second.length),
            (FV51_DATA_OFFSET_BYTES + 512, 512)
        );
        assert_eq!(dir["blk.7.loop_msg_query.weight"].dims, [2304, 4]);
        assert!(!dir.contains_key("exp_cb128k"));
    }
    #[test]
    fn selector_guards() {
        assert!(lookups(&[0, 3], &ints(&[16_383, 57])).is_ok());
        assert_eq!(lookups(&[4], &ints(&[0])).err(), Some(Error::Integrity));
        for (tier, rows) in FV51_EMBED_ROWS.iter().enumerate() {
            let row = ints(&[*rows]);
            let tier = u8::try_from(tier).unwrap();
            assert_eq!(lookups(&[tier], &row).err(), Some(Error::Integrity));
        }
        assert_eq!(lookups(&[0, 0], &ints(&[0])).err(), Some(Error::Shape));
        assert!(permutation(&ints(&[2, 0, 1])).is_ok());
        assert_eq!(permutation(&ints(&[1, 1, 0])).err(), Some(Error::Integrity));
        assert_eq!(permutation(&ints(&[0, 3, 1])).err(), Some(Error::Integrity));
        assert!(signs(&floats(&[1.0, -1.0])).is_ok());
        for bad in [0.0, 0.5, f32::NAN] {
            assert_eq!(signs(&floats(&[1.0, bad])).err(), Some(Error::Integrity));
        }
        assert!(orthogonal(&floats(&[0.6, 0.8, -0.8, 0.6]), 2).is_ok());
        for bad in [[0.6, 0.8, 0.8, 0.6], [1.0, 0.0, 0.0, f32::NAN]] {
            assert_eq!(orthogonal(&floats(&bad), 2).err(), Some(Error::Integrity));
        }
        assert_eq!(orthogonal(&floats(&[1.0]), 2).err(), Some(Error::Shape));
    }
    #[test]
    fn expert_guards() {
        let unit = [165_888u32, 82_944];
        let build = |rates: &[[u32; 2]]| {
            let mut next = [0u32; 2];
            let mut records = Vec::new();
            for r in rates {
                records.extend([r[0], r[1], next[0], next[1]]);
                next = [next[0] + unit[0] * r[0], next[1] + unit[1] * r[1]];
            }
            (records, next.map(u64::from))
        };
        let mut rates = vec![[4, 8]; 128];
        rates[1] = [8, 4];
        let (good, size) = build(&rates);
        let check = |records: &[u32], size: [u64; 2]| {
            experts(&ints(records), [(2304, size[0]), (1152, size[1])]).err()
        };
        assert_eq!(check(&good, size), None);
        assert_eq!(check(&good, [size[0] + 4, size[1]]), Some(Error::Integrity));
        assert_eq!(check(&good, [size[0], size[1] - 4]), Some(Error::Integrity));
        assert_eq!(check(&good[4..], size), Some(Error::Shape));
        for (stage, rate) in [(4, 3), (4, 9), (5, 3), (5, 9)] {
            let mut bad = good.clone();
            bad[stage] = rate;
            assert_eq!(check(&bad, size), Some(Error::Rate));
        }
        let mut bad = good.clone();
        bad[6] += 4;
        assert_eq!(check(&bad, size), Some(Error::Integrity));
    }
    #[test]
    fn conversion_reorders_controls() {
        let source: Vec<_> = (0..8u32).map(u32::to_le_bytes).collect();
        let read = |out: &[u8]| -> Vec<u32> {
            out.as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect()
        };
        let mut out = Vec::new();
        transpose(&mut out, &source, 4, false).unwrap();
        assert_eq!(read(&out), [0, 4, 1, 5, 2, 6, 3, 7]);
        out.clear();
        transpose(&mut out, &source, 4, true).unwrap();
        assert_eq!(read(&out), [4, 0, 5, 1, 6, 2, 7, 3]);
        assert_eq!(transpose(&mut out, &source, 3, false), Err(Error::Shape));
        assert_eq!(convert(&[], &[]).err(), Some(Error::Shape));
    }
    /// A complete container with the smallest payloads. Untouched pages stay unallocated.
    struct Sample {
        data: Vec<u8>,
        entries: Vec<Value>,
        offsets: HashMap<String, usize>,
    }
    impl Sample {
        fn new() -> Self {
            let mut end = FV51_DATA_OFFSET_BYTES;
            let mut entries = Vec::new();
            let mut offsets = HashMap::new();
            for item in expected() {
                let mut shape: Vec<_> = item.dims.iter().rev().copied().collect();
                if matches!(item.target, Target::Payload) {
                    let width = if item.source.contains("gu") {
                        2304
                    } else {
                        1152
                    };
                    shape = vec![128 * 2304 * width * u64::from(FV51_RATE_MIN) / 32];
                }
                let (dtype, width) = match item.tag {
                    F32 => ("<f4", 4),
                    F16 => ("<f2", 2),
                    U32 => ("<u4", 4),
                    BYTE => ("|u1", 1),
                    _ => ("|i1", 1),
                };
                let nbytes = width * shape.iter().product::<u64>();
                offsets.insert(item.source.clone(), usize::try_from(end).unwrap());
                entries.push(json!({"name": item.source, "offset": end, "nbytes": nbytes,
                    "dtype": dtype, "shape": shape}));
                end = (end + nbytes).next_multiple_of(16);
            }
            let mut sample = Self {
                data: vec![0; usize::try_from(end).unwrap()],
                entries,
                offsets,
            };
            sample.fill();
            sample
        }
        /// Write the values that the loader checks. Zero is valid for the others.
        fn fill(&mut self) {
            let rows: Vec<_> = (0..VOCAB).collect();
            self.put("head.inv_perm", 0, &ints(&rows));
            for name in self.offsets.keys().cloned().collect::<Vec<_>>() {
                if name.contains("sg") {
                    let count = if name.contains("o_in") { 3072 } else { 2304 };
                    let count = if name.contains("dn") { 1152 } else { count };
                    self.put(&name, 0, &floats(&vec![1.0; count]));
                } else if name.contains("Q") {
                    let order = if name.contains("o_in") { 3 } else { 9 };
                    for i in 0..order {
                        self.put(&name, 4 * (order + 1) * i, &floats(&[1.0]));
                    }
                } else if name.ends_with("moe.meta") {
                    let unit = [165_888 * FV51_RATE_MIN, 82_944 * FV51_RATE_MIN];
                    let record = |i| [FV51_RATE_MIN, FV51_RATE_MIN, i * unit[0], i * unit[1]];
                    let records: Vec<_> = (0..EXPERTS).flat_map(record).collect();
                    self.put(&name, 0, &ints(&records));
                }
            }
        }
        fn put(&mut self, name: &str, at: usize, bytes: &[u8]) {
            let start = self.offsets[name] + at;
            self.data[start..start + bytes.len()].copy_from_slice(bytes);
        }
        /// Parse with the given entries and return the error.
        fn parse(&mut self, entries: &[Value]) -> Option<Error> {
            let mut fields = config();
            fields["entries"] = json!(entries);
            let head = container(&fields);
            assert!(head.len() as u64 <= FV51_DATA_OFFSET_BYTES);
            self.data[..head.len()].copy_from_slice(&head);
            parse_fv51(&self.data, "x").err()
        }
    }
    #[test]
    fn a_complete_container_is_checked_tensor_by_tensor() {
        let mut sample = Sample::new();
        let entries = sample.entries.clone();
        assert_eq!(sample.parse(&entries), None);
        // Only the two expanded lookup tables are optional.
        for (at, entry) in entries.iter().enumerate().step_by(97) {
            let mut fewer = entries.clone();
            fewer.remove(at);
            assert!(!entry["name"].as_str().unwrap().contains("cb128k"));
            assert_eq!(sample.parse(&fewer), Some(Error::Missing), "{entry}");
        }
        let expanded = |v: &&Value| !v["name"].as_str().unwrap().contains("cb128k");
        let fewer: Vec<_> = entries.iter().filter(expanded).cloned().collect();
        assert_eq!(fewer.len(), entries.len() - 2);
        assert_eq!(sample.parse(&fewer), None);
        let find = |name: &str| entries.iter().position(|v| v["name"] == name).unwrap();
        for (name, key, value, error) in [
            ("exp_lut_i8", "dtype", json!("|u1"), Error::Type),
            ("embed.tier_of_tok", "dtype", json!("|i1"), Error::Type),
            ("head.inv_perm", "dtype", json!("<f4"), Error::Type),
            ("L00.moe.gu_al", "shape", json!([2304, 128]), Error::Shape),
            ("embed.sg", "shape", json!([1, 2304]), Error::Shape),
            ("exp_cb128k", "name", json!("exp_cb"), Error::Geometry),
        ] {
            let mut bad = entries.clone();
            bad[find(name)][key] = value;
            assert_eq!(sample.parse(&bad), Some(error), "{name} {key}");
        }
    }
    #[test]
    fn a_complete_container_has_checked_values() {
        let mut sample = Sample::new();
        let entries = sample.entries.clone();
        assert_eq!(sample.parse(&entries), None);
        // Tensor, byte offset, bad value and the error. Each check runs through the parser.
        for (name, at, bad, error) in [
            ("embed.tier_of_tok", 200_057, vec![4], Error::Integrity),
            ("embed.row_of_tok", 40, ints(&[16_384]), Error::Integrity),
            ("head.inv_perm", 0, ints(&[1]), Error::Integrity),
            ("embed.sg", 0, floats(&[0.5]), Error::Integrity),
            ("head.Q", 0, floats(&[1.1]), Error::Integrity),
            ("L23.sg.dn", 4604, floats(&[0.0]), Error::Integrity),
            ("L11.Q.o_in", 0, floats(&[f32::NAN]), Error::Integrity),
            ("L07.moe.meta", 0, ints(&[9]), Error::Rate),
            ("L07.moe.meta", 28, ints(&[4]), Error::Integrity),
        ] {
            let start = sample.offsets[name] + at;
            let good = sample.data[start..start + bad.len()].to_vec();
            sample.put(name, at, &bad);
            assert_eq!(sample.parse(&entries), Some(error), "{name}");
            sample.put(name, at, &good);
        }
        assert_eq!(sample.parse(&entries), None);
    }
    #[test]
    fn converted_controls_are_transposed_and_filters_reversed() {
        let mut sample = Sample::new();
        let entries = sample.entries.clone();
        let mut sources = Vec::new();
        for i in 0..LAYERS {
            let p = format!("side.layers.{i}.self_attn");
            let bias = format!("{p}.relative_position_bias.proj");
            sources.push((bias, format!("blk.{i}.attn_rel_bias.weight"), 16, 1024));
            for axis in ["k", "v"].into_iter().filter(|_| i % 6 == 5) {
                let filter = format!("{p}.{axis}_proj.sconv.static_weight");
                sources.push((filter, format!("blk.{i}.attn_{axis}_conv.weight"), 4, 1024));
            }
        }
        assert_eq!(sources.len(), 32);
        // Each source value names its tensor, row and column.
        let value = |k: usize, row: usize, col: usize| (k * 20_000 + row * 1024 + col) as f32;
        for (k, (source, _, rows, cols)) in sources.iter().enumerate() {
            let values: Vec<_> = (0..rows * cols)
                .map(|i| value(k, i / cols, i % cols))
                .collect();
            sample.put(source, 0, &floats(&values));
        }
        assert_eq!(sample.parse(&entries), None);
        let model = parse_fv51(&sample.data, "x").unwrap();
        for (k, (_, name, rows, cols)) in sources.iter().enumerate() {
            let t = &model.converted_directory[name];
            assert_eq!(t.dims, [*rows as u64, *cols as u64]);
            let newest_first = name.contains("_conv");
            let expected: Vec<_> = (0..rows * cols)
                .map(|i| {
                    let row = i % rows;
                    let row = if newest_first { rows - 1 - row } else { row };
                    value(k, row, i / rows)
                })
                .collect();
            assert!(
                t.data(&model.converted).unwrap() == floats(&expected),
                "{name}"
            );
        }
    }
    #[test]
    fn limits_accept_their_exact_bounds() {
        let mut full = container(&config());
        let size = usize::try_from(FV51_HEADER_BYTES_MAX).unwrap();
        full.resize(16 + size, b' ');
        full[8..16].copy_from_slice(&FV51_HEADER_BYTES_MAX.to_le_bytes());
        assert!(header(&full).is_ok());
        let start = FV51_DATA_OFFSET_BYTES;
        let count = u64::from(FV51_ENTRIES_MAX);
        let file = vec![0u8; usize::try_from(start + 16 * count).unwrap()];
        let long = |i: u64| format!("{i:0>width$}", width = FV51_NAME_BYTES_MAX as usize);
        let entries: Vec<_> = (0..count)
            .map(|i| tensor(&long(i), start + 16 * i, &[4]))
            .collect();
        assert!(table(&json!({ "entries": entries }), &file).is_ok());
        let square = |error: f32| orthogonal(&floats(&[(1.0 + error).sqrt()]), 1);
        assert!((FV51_ORTHOGONALITY_MAX - 0.001).abs() < f64::EPSILON);
        for sign in [1.0, -1.0] {
            assert!(square(sign * 0.000_999).is_ok());
            assert_eq!(square(sign * 0.001_001).err(), Some(Error::Integrity));
        }
    }
    proptest::proptest! {
        #[test]
        fn truncation_and_noise_never_panic(cut in 0usize..4096, at in 0usize..4096, b: u8) {
            let mut data = container(&config());
            let at = at % data.len();
            data[at] = b;
            data.truncate(cut.min(data.len()));
            proptest::prop_assert!(parse_fv51(&data, "x").is_err());
        }
    }
}
