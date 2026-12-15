use crate::{Error, Result, cursor::Cursor};
use major_metal_core::{limits::*, *};
use std::collections::HashMap;

const ARRAY: u32 = 9;
const STRING: u32 = 8;
const UINT: u32 = 4;
const BOOL: u32 = 7;
const METADATA_BYTES_MAX: u64 = 64 * MIB;
const METADATA_VALUES_MAX: u64 = 2 * 1024 * 1024;
enum Value<'a> {
    String(&'a str),
    Uint(u32),
    Strings(Vec<&'a str>),
    Uints(Vec<u32>),
    Other,
}
pub struct Metadata<'a>(HashMap<&'a str, Value<'a>>);

fn scalar_width(tag: u32) -> Result<u64> {
    let n = match tag {
        0 | 1 | BOOL => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return Err(Error::Type),
    };
    assert!(n > 0);
    assert!(n <= 8);
    Ok(n)
}

fn scalar<'a>(c: &mut Cursor<'a>, tag: u32) -> Result<Value<'a>> {
    if tag == STRING {
        return Ok(Value::String(c.string()?));
    }
    if tag == UINT {
        return Ok(Value::Uint(c.u32()?));
    }
    let n = scalar_width(tag)?;
    let data = c.take(n)?;
    if tag == BOOL && data[0] > 1 {
        return Err(Error::Encoding);
    }
    assert!(n > 0);
    assert!(n <= 8);
    Ok(Value::Other)
}

fn array_header(c: &mut Cursor<'_>, left: &mut u64) -> Result<(u32, u64)> {
    if c.at > METADATA_BYTES_MAX {
        return Err(Error::Limit);
    }
    let tag = c.u32()?;
    let count = c.u64()?;
    let min = match tag {
        ARRAY => 12,
        STRING => 8,
        _ => scalar_width(tag)?,
    };
    if count > u64::from(GGUF_ARRAY_ITEMS_MAX) {
        return Err(Error::Limit);
    }
    *left = left.checked_sub(count).ok_or(Error::Limit)?;
    let data_len = u64::try_from(c.data.len())?;
    let file_rem = data_len.saturating_sub(c.at);
    if count > file_rem / min {
        return Err(Error::Truncated);
    }
    let bounded_rem = METADATA_BYTES_MAX.min(data_len).saturating_sub(c.at);
    if count > bounded_rem / min {
        return Err(Error::Limit);
    }
    assert!(count <= METADATA_VALUES_MAX);
    assert!(min > 0);
    Ok((tag, count))
}

// Only flat arrays participate in binding. Skip nested arrays with a bounded stack.
fn array<'a>(c: &mut Cursor<'a>, left: &mut u64) -> Result<Value<'a>> {
    let (tag, n) = array_header(c, left)?;
    if tag == STRING {
        let mut items = Vec::with_capacity(usize::try_from(n)?);
        for _ in 0..n {
            items.push(c.string()?);
            if c.at > METADATA_BYTES_MAX {
                return Err(Error::Limit);
            }
        }
        assert_eq!(items.len(), usize::try_from(n)?);
        return Ok(Value::Strings(items));
    }
    if matches!(tag, UINT | 5 | BOOL) {
        let mut items = Vec::with_capacity(usize::try_from(n)?);
        for _ in 0..n {
            let item = if tag != BOOL {
                c.u32()?
            } else {
                u32::from(c.bytes::<1>()?[0])
            };
            if tag == BOOL && item > 1 {
                return Err(Error::Encoding);
            }
            items.push(item)
        }
        assert_eq!(items.len(), usize::try_from(n)?);
        return Ok(Value::Uints(items));
    }
    let mut stack = vec![(tag, n)];
    while let Some((kind, count)) = stack.pop() {
        assert!(stack.len() < GGUF_ARRAY_DEPTH_MAX as usize);
        assert!(*left <= METADATA_VALUES_MAX);
        if count == 0 {
            continue;
        }
        if kind == ARRAY {
            stack.push((kind, count - 1));
            if stack.len() >= GGUF_ARRAY_DEPTH_MAX as usize {
                return Err(Error::Limit);
            }
            stack.push(array_header(c, left)?);
        } else if kind == STRING {
            for _ in 0..count {
                c.string()?;
                if c.at > METADATA_BYTES_MAX {
                    return Err(Error::Limit);
                }
            }
        } else {
            let span = count
                .checked_mul(scalar_width(kind)?)
                .ok_or(Error::Overflow)?;
            if c.at.checked_add(span).ok_or(Error::Overflow)? > METADATA_BYTES_MAX {
                return Err(Error::Limit);
            }
            c.take(span)?;
        }
    }
    Ok(Value::Other)
}

impl<'a> Metadata<'a> {
    pub fn parse(c: &mut Cursor<'a>, count: u64) -> Result<Self> {
        let mut left = METADATA_VALUES_MAX;
        let mut map = HashMap::new();
        if count > u64::from(GGUF_KV_PAIRS_MAX) {
            return Err(Error::Limit);
        }
        for _ in 0..count {
            let key = c.string()?;
            if key.trim().is_empty() {
                return Err(Error::Encoding);
            }
            let tag = c.u32()?;
            let v = if tag == ARRAY {
                array(c, &mut left)?
            } else {
                scalar(c, tag)?
            };
            if c.at > METADATA_BYTES_MAX {
                return Err(Error::Limit);
            }
            if map.insert(key, v).is_some() {
                return Err(Error::Duplicate);
            }
        }
        assert_eq!(map.len(), usize::try_from(count)?);
        assert!(left <= METADATA_VALUES_MAX);
        Ok(Self(map))
    }
    pub fn trellis(&self) -> bool {
        self.0.keys().any(|k| k.starts_with("trellis."))
    }
    pub fn uint(&self, k: &str, default: Option<u32>) -> Result<u32> {
        match self.0.get(k) {
            Some(Value::Uint(n)) => Ok(*n),
            None => default.ok_or(Error::Missing),
            _ => Err(Error::Type),
        }
    }
    fn string(&self, k: &str) -> Result<&'a str> {
        match self.0.get(k) {
            Some(Value::String(s)) => Ok(s),
            _ => Err(Error::Missing),
        }
    }
    pub fn strings(&mut self, k: &str) -> Result<Vec<&'a str>> {
        match self.0.remove(k) {
            Some(Value::Strings(s)) => Ok(s),
            _ => Err(Error::Missing),
        }
    }
    pub fn uints(&self, k: &str) -> Result<&[u32]> {
        match self.0.get(k) {
            Some(Value::Uints(v)) => Ok(v),
            _ => Err(Error::Missing),
        }
    }
    pub fn geometry(&self) -> Result<()> {
        if self.string("general.architecture")? != ModelManifest::ARCHITECTURE {
            return Err(Error::Geometry);
        }
        let fields = [
            ("block_count", LAYERS),
            ("embedding_length", EMBEDDING),
            ("expert_count", EXPERTS),
            ("expert_used_count", ACTIVE_EXPERTS),
            ("expert_feed_forward_length", EXPERT_DIM),
            ("attention.key_length", HEAD_DIM),
            ("attention.value_length", HEAD_DIM),
            ("loop.start", 6),
            ("loop.end", 18),
            ("loop.count", 3),
            ("loop.gate_rank", 64),
            ("vocab_size", PADDED_VOCAB),
            ("vocab_size_unpadded", VOCAB),
            ("attention.sliding_window", 1024),
            ("shortconv.l_cache", 4),
            ("attention.relative_length", 16),
        ];
        for (name, n) in fields {
            if self.uint(&format!("inkling2_loop.{name}"), None)? != n {
                return Err(Error::Geometry);
            }
        }
        for (field, n) in [("head_count", HEADS), ("head_count_kv", KV_HEADS)] {
            let key = format!("inkling2_loop.attention.{field}");
            if self.uint(&key, None) != Ok(n) && self.uints(&key)? != [n; LAYERS as usize] {
                return Err(Error::Geometry);
            }
        }
        let mask = self.uints("inkling2_loop.attention.sliding_window_pattern")?;
        if mask.len() != LAYERS as usize
            || mask
                .iter()
                .enumerate()
                .any(|(i, v)| *v != u32::from(i % 6 != 5))
        {
            return Err(Error::Geometry);
        }
        assert_eq!(mask.iter().sum::<u32>(), 20);
        assert_eq!(mask.len(), 24);
        Ok(())
    }
    pub fn tokenizer(&mut self) -> Result<TokenizerData<'a>> {
        if self.string("tokenizer.ggml.pre")? != "inkling2"
            || self.string("tokenizer.ggml.model")? != "gpt2"
        {
            return Err(Error::Tokenizer);
        }
        let tokens = self.strings("tokenizer.ggml.tokens")?;
        let merges = self.strings("tokenizer.ggml.merges")?;
        if tokens.len() != VOCAB as usize
            || merges.is_empty()
            || tokens
                .iter()
                .any(|t| t.is_empty() || t.len() as u64 > BPE_TOKEN_BYTES_MAX)
        {
            return Err(Error::Tokenizer);
        }
        let lookup = |s: &str| -> Result<u32> {
            Ok(u32::try_from(
                tokens
                    .iter()
                    .position(|t| *t == s)
                    .ok_or(Error::Tokenizer)?,
            )?)
        };
        let bos = self.uint(
            "tokenizer.ggml.bos_token_id",
            Some(lookup("<|begin_of_text|>")?),
        )?;
        let eos = self.uint("tokenizer.ggml.eos_token_id", None)?;
        let eot = self.uint("tokenizer.ggml.eot_token_id", Some(eos))?;
        if [bos, eos, eot].iter().any(|n| *n >= VOCAB) {
            return Err(Error::Tokenizer);
        }
        let vocab = TokenizerVocab {
            id: TokenizerId::generate(&SystemIds),
            vocab_size: VOCAB,
            bos_token_id: bos,
            eos_token_id: eos,
            eot_token_id: eot,
            merge_count: u32::try_from(merges.len())?,
            think_start_token_id: lookup("<|content_thinking|>")?,
            think_end_token_id: lookup("<|end_message|>")?,
        };
        assert!(vocab.think_start_token_id < VOCAB);
        assert!(vocab.think_end_token_id < VOCAB);
        Ok(TokenizerData {
            vocab,
            tokens,
            merges,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn string_array_cannot_scan_past_metadata_bytes_max() {
        // Construct a single STRING array whose strings total > METADATA_BYTES_MAX (64 MiB),
        // followed by extra payload so the file is not truncated.
        let count = 70u64;
        let item_len = usize::try_from(GGUF_STRING_BYTES_MAX).unwrap();
        let mut data =
            Vec::with_capacity(usize::try_from(METADATA_BYTES_MAX).unwrap() + 8 * 1024 * 1024);
        push_str(&mut data, "big");
        data.extend_from_slice(&ARRAY.to_le_bytes());
        data.extend_from_slice(&STRING.to_le_bytes());
        data.extend_from_slice(&count.to_le_bytes());
        let chunk = vec![b'a'; item_len];
        for _ in 0..count {
            data.extend_from_slice(&(item_len as u64).to_le_bytes());
            data.extend_from_slice(&chunk);
        }
        let mut cursor = Cursor { data: &data, at: 0 };
        assert_eq!(Metadata::parse(&mut cursor, 1).err(), Some(Error::Limit));
        // Must have stopped as soon as cursor crossed METADATA_BYTES_MAX, not at EOF.
        assert!(cursor.at < (data.len() as u64));
        assert!(cursor.at <= METADATA_BYTES_MAX + GGUF_STRING_BYTES_MAX + 8);
    }

    #[test]
    fn array_header_bounds_against_metadata_bytes_max() {
        // File exceeds 64 MiB and cursor is just below METADATA_BYTES_MAX,
        // while the array claims 1000 u64s (8000 bytes).
        let mut data = vec![0u8; usize::try_from(METADATA_BYTES_MAX).unwrap() + 65536];
        let at = usize::try_from(METADATA_BYTES_MAX).unwrap() - 64;
        data[at..at + 4].copy_from_slice(&10u32.to_le_bytes()); // U64 tag
        data[at + 4..at + 12].copy_from_slice(&1000u64.to_le_bytes());
        let mut cursor = Cursor {
            data: &data,
            at: at as u64,
        };
        let mut left = METADATA_VALUES_MAX;
        assert_eq!(array_header(&mut cursor, &mut left), Err(Error::Limit));
    }
}
