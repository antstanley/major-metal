use crate::{Error, Result};
use fancy_regex::Regex;
use major_metal_core::{TokenizerData, TokenizerVocab, limits::*};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

const CONTRACTION: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?";
const PREFIX: &str = r"[^\r\n\p{L}\p{N}]?";
const UPPER: &str = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]";
const LOWER: &str = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]";
const REST: &str = r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const PIECE_BYTES_MAX: usize = 2 * BPE_MERGE_STEPS_MAX as usize;
const BACKTRACK_STEPS_MAX: usize = 4 * PIECE_BYTES_MAX;

/// GPT-4o byte remapping keeps whitespace out of the serialized merge pairs.
fn byte_table() -> HashMap<char, u8> {
    let mut next = 256;
    let mut table = HashMap::new();
    for b in 0..=u8::MAX {
        let value = match b {
            33..=126 | 161..=172 | 174..=255 => u32::from(b),
            _ => {
                next += 1;
                next - 1
            }
        };
        if let Some(c) = char::from_u32(value) {
            table.insert(c, b);
        }
    }
    assert_eq!(table.len(), 256);
    assert!(!table.contains_key(&' '));
    table
}

type Pairs = HashMap<(u32, u32), (u32, u32)>;
type Candidates = BinaryHeap<Reverse<(u32, usize, usize, u32)>>;

/// Byte tokens can split a Unicode scalar. Decode a sequence or buffer incomplete scalars.
pub struct Tokenizer {
    pub vocab: TokenizerVocab,
    pieces: Vec<Vec<u8>>,
    singles: [u32; 256],
    pairs: Pairs,
    controls: HashMap<String, u32>,
    pattern: Regex,
}
impl Tokenizer {
    /// Reject duplicate tokens, invalid control IDs, and merges without an output.
    pub fn from_gguf(data: &TokenizerData<'_>) -> Result<Self> {
        let v = &data.vocab;
        if v.vocab_size as usize != data.tokens.len()
            || v.vocab_size > VOCAB
            || v.merge_count as usize != data.merges.len()
            || v.merge_count > GGUF_ARRAY_ITEMS_MAX
        {
            return Err(Error::Vocabulary);
        }
        for id in [
            v.bos_token_id,
            v.eos_token_id,
            v.eot_token_id,
            v.think_start_token_id,
            v.think_end_token_id,
        ] {
            if id >= v.vocab_size {
                return Err(Error::Control);
            }
        }
        let table = byte_table();
        let mut ids = HashMap::with_capacity(data.tokens.len());
        let mut pieces = Vec::with_capacity(data.tokens.len());
        let mut singles = [u32::MAX; 256];
        let mut controls = HashMap::new();
        for (i, &s) in data.tokens.iter().enumerate() {
            let id = u32::try_from(i).map_err(|_| Error::Limit)?;
            if s.is_empty() || s.len() as u64 > BPE_TOKEN_BYTES_MAX || ids.insert(s, id).is_some() {
                return Err(Error::Vocabulary);
            }
            let bytes = if s.starts_with("<|") && s.ends_with("|>") {
                controls.insert(s.to_owned(), id);
                s.as_bytes().to_vec()
            } else {
                s.chars()
                    .map(|ch| table.get(&ch).copied().ok_or(Error::Vocabulary))
                    .collect::<Result<Vec<_>>>()?
            };
            if let [b] = bytes[..] {
                singles[usize::from(b)] = id;
            }
            pieces.push(bytes);
        }
        if singles.contains(&u32::MAX) {
            return Err(Error::Vocabulary);
        }
        let pairs = merge_ranks(&data.merges, &ids)?;
        let pattern = format!(
            "{PREFIX}{UPPER}*{LOWER}+{CONTRACTION}|{PREFIX}{UPPER}+{LOWER}*{CONTRACTION}|{REST}"
        );
        let pattern = fancy_regex::RegexBuilder::new(&pattern)
            .backtrack_limit(BACKTRACK_STEPS_MAX)
            .build()
            .map_err(|_| Error::Unicode)?;
        assert_eq!(ids.len(), pieces.len());
        assert_eq!(pairs.len(), data.merges.len());
        Ok(Self {
            vocab: v.clone(),
            pieces,
            singles,
            pairs,
            controls,
            pattern,
        })
    }
    /// Encode literal user text. Control tokens are emitted only by the chat codec.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        if text.len() as u64 > CLI_PROMPT_FILE_BYTES_MAX {
            return Err(Error::Limit);
        }
        let mut result = Vec::new();
        let mut last = 0;
        for piece in self.pattern.find_iter(text) {
            let p = piece.map_err(|_| Error::Limit)?;
            if p.start() != last || p.as_str().is_empty() {
                return Err(Error::Unicode);
            }
            self.merge(p.as_str().as_bytes(), &mut result)?;
            last = p.end();
        }
        if last != text.len() {
            return Err(Error::Unicode);
        }
        assert!(result.len() <= text.len());
        assert_eq!(text.is_empty(), result.is_empty());
        Ok(result)
    }

    fn offer(&self, nodes: &[Node], i: usize, heap: &mut Candidates) {
        if let Some(left) = nodes.get(i)
            && let Some(right) = nodes.get(left.next)
            && let Some(&(rank, id)) = self.pairs.get(&(left.id, right.id))
        {
            assert!(i < left.next);
            assert!(id < self.vocab.vocab_size);
            heap.push(Reverse((rank, i, left.next, id)));
        }
    }

    fn merge(&self, bytes: &[u8], out: &mut Vec<u32>) -> Result<()> {
        if bytes.len() > PIECE_BYTES_MAX {
            return Err(Error::Limit);
        }
        let mut nodes: Vec<_> = bytes
            .iter()
            .enumerate()
            .map(|(i, b)| Node {
                id: self.singles[usize::from(*b)],
                prev: i.checked_sub(1).unwrap_or(bytes.len()),
                next: i + 1,
            })
            .collect();
        let mut heap = BinaryHeap::new();
        for i in 0..nodes.len() {
            self.offer(&nodes, i, &mut heap);
        }
        let mut steps = 0;
        // Each merge removes a node and contributes at most two new adjacent candidates.
        while let Some(Reverse((rank, i, j, id))) = heap.pop() {
            assert!(heap.len() <= 3 * bytes.len());
            if nodes[i].next != j
                || self.pairs.get(&(nodes[i].id, nodes[j].id)) != Some(&(rank, id))
            {
                continue;
            }
            if steps == BPE_MERGE_STEPS_MAX {
                return Err(Error::Limit);
            }
            steps += 1;
            let next = nodes[j].next;
            nodes[j].next = nodes.len();
            nodes[j].id = u32::MAX;
            nodes[i].id = id;
            nodes[i].next = next;
            if let Some(node) = nodes.get_mut(next) {
                node.prev = i;
            }
            self.offer(&nodes, nodes[i].prev, &mut heap);
            self.offer(&nodes, i, &mut heap);
        }
        assert!(steps as usize <= bytes.len());
        out.extend(nodes.iter().filter(|n| n.id != u32::MAX).map(|n| n.id));
        Ok(())
    }
    /// Resolve a model delimiter independently of ordinary BPE.
    pub fn control(&self, s: &str) -> Result<u32> {
        self.controls.get(s).copied().ok_or(Error::Control)
    }
    /// Return the raw bytes for one usable token.
    pub fn piece(&self, id: u32) -> Result<&[u8]> {
        self.pieces
            .get(id as usize)
            .map(Vec::as_slice)
            .ok_or(Error::Token)
    }
    /// Decode complete UTF-8, rejecting padded IDs and oversized output.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            let piece = self.piece(id)?;
            if piece.len() as u64 + bytes.len() as u64 > CLI_PROMPT_FILE_BYTES_MAX {
                return Err(Error::Limit);
            }
            bytes.extend_from_slice(piece);
        }
        assert_eq!(bytes.is_empty(), ids.is_empty());
        assert!(bytes.len() >= ids.len());
        String::from_utf8(bytes).map_err(|_| Error::Unicode)
    }
}
struct Node {
    id: u32,
    prev: usize,
    next: usize,
}
fn merge_ranks(merges: &[&str], ids: &HashMap<&str, u32>) -> Result<Pairs> {
    let get = |s: &str| ids.get(s).copied().ok_or(Error::Merge);
    let mut pairs = HashMap::with_capacity(merges.len());
    for (index, &m) in merges.iter().enumerate() {
        if m.len() as u64 > BPE_TOKEN_BYTES_MAX + 1 {
            return Err(Error::Limit);
        }
        let (a, b) = m.split_once(' ').ok_or(Error::Merge)?;
        let pair = (get(a)?, get(b)?);
        let result = get(&format!("{a}{b}"))?;
        let rank = u32::try_from(index).map_err(|_| Error::Limit)?;
        if pairs.insert(pair, (rank, result)).is_some() {
            return Err(Error::Merge);
        }
    }
    assert_eq!(pairs.len(), merges.len());
    assert!(pairs.len() <= GGUF_ARRAY_ITEMS_MAX as usize);
    Ok(pairs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use major_metal_core::{IdSource, TokenizerId};
    use std::sync::LazyLock;
    struct Fixed;
    impl IdSource for Fixed {
        fn unix_ms(&self) -> u64 {
            1
        }
        fn entropy(&self) -> u64 {
            2
        }
    }
    fn sample(merges: &[&str]) -> Result<Tokenizer> {
        let mut bytes: Vec<_> = byte_table().into_iter().collect();
        bytes.sort_by_key(|(_, b)| *b);
        let mut strings: Vec<_> = bytes.iter().map(|(c, _)| c.to_string()).collect();
        strings.extend(["aa".to_string(), "aaa".to_string()]);
        Tokenizer::from_gguf(&TokenizerData {
            tokens: strings.iter().map(String::as_str).collect(),
            merges: merges.to_vec(),
            vocab: TokenizerVocab {
                id: TokenizerId::generate(&Fixed),
                vocab_size: 258,
                merge_count: u32::try_from(merges.len()).unwrap(),
                bos_token_id: 0,
                eos_token_id: 1,
                eot_token_id: 1,
                think_start_token_id: 2,
                think_end_token_id: 3,
            },
        })
    }
    static TOK: LazyLock<Tokenizer> = LazyLock::new(|| sample(&["a a", "aa a"]).unwrap());
    #[test]
    fn merges_and_bounds() {
        assert_eq!(TOK.encode("aaaaa").unwrap(), [256, 257]);
        assert!(matches!(sample(&["a b"]), Err(Error::Merge)));
        assert!(matches!(sample(&["a a", "a a"]), Err(Error::Merge)));
        assert_eq!(TOK.decode(&[258]), Err(Error::Token));
        assert_eq!(
            TOK.encode(&"a".repeat(PIECE_BYTES_MAX + 1)),
            Err(Error::Limit)
        );
    }
    proptest::proptest! {
     #[test]
     fn unicode_round_trip(input in ".{0,90}"){
      let ids=TOK.encode(&input).unwrap();
      assert_eq!(TOK.decode(&ids).unwrap(),input);
     }
    }
}
