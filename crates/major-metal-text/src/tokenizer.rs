use crate::{ChatProfile, Error, Result};
use major_metal_core::{TokenizerData, TokenizerVocab, limits::*};
use regex_automata::{Anchored, Input, meta::Regex};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

const CONTRACTION: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?";
const PREFIX: &str = r"[^\r\n\p{L}\p{N}]?";
const UPPER: &str = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]";
const LOWER: &str = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]";
const REST_MAIN: &str = r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+";
const TRAILING_WS: &str = r"\s+";
/// Whitespace before a word leaves its last scalar to that word.
const LOOKAHEAD_WS: &str = r"\s+(?!\S)";
const PIECE_BYTES_MAX: usize = 2 * BPE_MERGE_STEPS_MAX as usize;
const CONTROL_TOKEN_LEN_MIN: usize = 4;

fn main_pattern() -> String {
    format!(
        "{PREFIX}{UPPER}*{LOWER}+{CONTRACTION}|\
         {PREFIX}{UPPER}+{LOWER}*{CONTRACTION}|{REST_MAIN}"
    )
}
/// The complete expression as `tokenizer.json` declares it.
pub(crate) fn published_pattern() -> String {
    format!("{}|{LOOKAHEAD_WS}|{TRAILING_WS}", main_pattern())
}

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

/// Incremental UTF-8 decoder that buffers only trailing incomplete scalars (1..=3 bytes)
/// and replaces invalid sequences with U+FFFD without dropping following valid text.
#[derive(Debug, Default, Clone)]
pub struct Utf8Stream {
    pending: Vec<u8>,
    invalid: bool,
}
impl Utf8Stream {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    /// Feed raw token bytes and drain all complete UTF-8 prefixes and invalid spans.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        assert!(self.pending.len() < 4);
        if bytes.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        let mut start = 0;
        let limit = self.pending.len();
        for _ in 0..=limit {
            if start >= self.pending.len() {
                break;
            }
            match std::str::from_utf8(&self.pending[start..]) {
                Ok(valid) => {
                    out.push_str(valid);
                    start = self.pending.len();
                    break;
                }
                Err(err) => {
                    let valid_len = err.valid_up_to();
                    if valid_len > 0 {
                        if let Ok(valid) =
                            std::str::from_utf8(&self.pending[start..start + valid_len])
                        {
                            assert_eq!(valid.len(), valid_len);
                            out.push_str(valid);
                        }
                        start += valid_len;
                    }
                    if let Some(bad_len) = err.error_len() {
                        assert!(bad_len > 0);
                        self.invalid = true;
                        out.push('\u{FFFD}');
                        start += bad_len;
                    } else {
                        break;
                    }
                }
            }
        }
        if start > 0 {
            self.pending.drain(..start);
        }
        assert!(self.pending.len() < 4);
        out
    }
    /// Flush any trailing incomplete UTF-8 scalar as U+FFFD.
    pub fn finish(&mut self) -> String {
        assert!(self.pending.len() < 4);
        if self.pending.is_empty() {
            return String::new();
        }
        debug_assert_eq!(String::from_utf8_lossy(&self.pending), "\u{FFFD}");
        self.invalid = true;
        self.pending.clear();
        assert!(self.pending.is_empty());
        "\u{FFFD}".to_owned()
    }
    /// Reports whether any invalid or truncated UTF-8 sequence was replaced.
    #[must_use]
    pub fn had_invalid(&self) -> bool {
        self.invalid
    }
    /// Reports whether no incomplete trailing bytes remain buffered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}

type Pairs = HashMap<(u32, u32), (u32, u32)>;
type Candidates = BinaryHeap<Reverse<(u32, usize, usize, u32)>>;

pub(crate) fn is_control_literal(s: &str) -> bool {
    s.len() >= CONTROL_TOKEN_LEN_MIN && s.starts_with("<|") && s.ends_with("|>")
}

struct ParsedVocab<'a> {
    pieces: Vec<Vec<u8>>,
    singles: [u32; 256],
    controls: HashMap<String, u32>,
    control_ids: Vec<u32>,
    merge_ids: HashMap<&'a str, u32>,
}

fn parse_vocab<'a>(tokens: &[&'a str]) -> Result<ParsedVocab<'a>> {
    let table = byte_table();
    let mut seen = HashSet::with_capacity(tokens.len());
    let mut merge_ids = HashMap::with_capacity(tokens.len());
    let mut pieces = Vec::with_capacity(tokens.len());
    let mut singles = [u32::MAX; 256];
    let mut controls = HashMap::new();
    let mut control_ids = Vec::new();
    for (i, &s) in tokens.iter().enumerate() {
        let id = u32::try_from(i).map_err(|_| Error::Limit)?;
        if s.is_empty() || s.len() as u64 > BPE_TOKEN_BYTES_MAX || !seen.insert(s) {
            return Err(Error::Vocabulary);
        }
        let bytes = if is_control_literal(s) {
            controls.insert(s.to_owned(), id);
            control_ids.push(id);
            s.as_bytes().to_vec()
        } else {
            merge_ids.insert(s, id);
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
    assert_eq!(seen.len(), pieces.len());
    assert_eq!(merge_ids.len() + controls.len(), pieces.len());
    Ok(ParsedVocab {
        pieces,
        singles,
        controls,
        control_ids,
        merge_ids,
    })
}

/// Byte tokens can split a Unicode scalar. Decode a sequence or buffer incomplete scalars.
pub struct Tokenizer {
    pub vocab: TokenizerVocab,
    pieces: Vec<Vec<u8>>,
    singles: [u32; 256],
    pairs: Pairs,
    controls: HashMap<String, u32>,
    control_ids: Vec<u32>,
    /// Pieces that encode to one token before any merge. Empty for GGUF vocabularies.
    whole: HashMap<Vec<u8>, u32>,
    pattern: Regex,
    pub(crate) profile: ChatProfile,
}
impl Tokenizer {
    /// Reject duplicate tokens, invalid control IDs, and merges referencing control tokens.
    pub fn from_gguf(data: &TokenizerData<'_>) -> Result<Self> {
        Self::build(data, ChatProfile::Inkling, false)
    }
    /// `whole_pieces` lets a complete piece match a token that merges cannot produce.
    pub(crate) fn build(
        data: &TokenizerData<'_>,
        profile: ChatProfile,
        whole_pieces: bool,
    ) -> Result<Self> {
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
        let parsed = parse_vocab(&data.tokens)?;
        let pairs = merge_ranks(&data.merges, &parsed.merge_ids)?;
        let pattern =
            Regex::new_many(&[main_pattern().as_str(), TRAILING_WS]).map_err(|_| Error::Unicode)?;
        let whole = if whole_pieces {
            let ordinary = parsed.merge_ids.values().copied();
            ordinary
                .map(|id| (parsed.pieces[id as usize].clone(), id))
                .collect()
        } else {
            HashMap::new()
        };
        assert_eq!(parsed.control_ids.len(), parsed.controls.len());
        assert_eq!(pairs.len(), data.merges.len());
        Ok(Self {
            vocab: v.clone(),
            pieces: parsed.pieces,
            singles: parsed.singles,
            pairs,
            controls: parsed.controls,
            control_ids: parsed.control_ids,
            whole,
            pattern,
            profile,
        })
    }

    fn next_piece<'a>(&self, text: &'a str, pos: usize) -> Result<(&'a str, usize)> {
        assert!(pos < text.len());
        let input = Input::new(text)
            .span(pos..text.len())
            .anchored(Anchored::Yes);
        let matched = self.pattern.find(input).ok_or(Error::Unicode)?;
        if matched.start() != pos || matched.is_empty() {
            return Err(Error::Unicode);
        }
        let mut end = matched.end();
        // Emulate `\s+(?!\S)|\s+` in O(1) without backtracking: if greedy `\s+` is
        // followed by a non-whitespace char and spans >1 scalar, leave the final
        // whitespace scalar so the next iteration's prefix branches can match it.
        if matched.pattern().as_usize() == 1
            && end < text.len()
            && let Some((last_rel, _)) = text[pos..end].char_indices().next_back()
            && last_rel > 0
        {
            end = pos + last_rel;
        }
        assert!(end > pos);
        assert!(end <= text.len());
        Ok((&text[pos..end], end))
    }

    /// Encode literal user text. Control tokens are emitted only by the chat codec.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let cap = usize::try_from(CLI_PROMPT_FILE_BYTES_MAX).unwrap_or(usize::MAX);
        self.encode_bounded(text, cap)
    }

    /// Encode literal text, failing immediately with `Error::Limit` once `max_tokens` is exceeded.
    pub fn encode_bounded(&self, text: &str, max_tokens: usize) -> Result<Vec<u32>> {
        if text.len() as u64 > CLI_PROMPT_FILE_BYTES_MAX {
            return Err(Error::Limit);
        }
        let mut result = Vec::new();
        let mut nodes = Vec::new();
        let mut heap = BinaryHeap::new();
        let mut pos = 0;
        let max_steps = text.len();
        for _ in 0..=max_steps {
            if pos >= text.len() {
                break;
            }
            let (piece, next_pos) = self.next_piece(text, pos)?;
            pos = next_pos;
            if let Some(id) = self.whole.get(piece.as_bytes()) {
                if result.len() >= max_tokens {
                    return Err(Error::Limit);
                }
                result.push(*id);
                continue;
            }
            self.merge(
                piece.as_bytes(),
                &mut result,
                &mut nodes,
                &mut heap,
                max_tokens,
            )?;
        }
        if pos != text.len() {
            return Err(Error::Unicode);
        }
        assert!(result.len() <= max_tokens);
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

    fn merge(
        &self,
        bytes: &[u8],
        out: &mut Vec<u32>,
        nodes: &mut Vec<Node>,
        heap: &mut Candidates,
        max_tokens: usize,
    ) -> Result<()> {
        if bytes.len() > PIECE_BYTES_MAX {
            return Err(Error::Limit);
        }
        if let [b] = *bytes {
            if out.len() >= max_tokens {
                return Err(Error::Limit);
            }
            out.push(self.singles[usize::from(b)]);
            return Ok(());
        }
        nodes.clear();
        heap.clear();
        nodes.extend(bytes.iter().enumerate().map(|(i, b)| Node {
            id: self.singles[usize::from(*b)],
            prev: i.checked_sub(1).unwrap_or(bytes.len()),
            next: i + 1,
        }));
        for i in 0..nodes.len() {
            self.offer(nodes, i, heap);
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
            self.offer(nodes, nodes[i].prev, heap);
            self.offer(nodes, i, heap);
        }
        assert!(steps as usize <= bytes.len());
        for node in nodes.iter().filter(|n| n.id != u32::MAX) {
            if out.len() >= max_tokens {
                return Err(Error::Limit);
            }
            out.push(node.id);
        }
        Ok(())
    }

    /// Resolve a model delimiter independently of ordinary BPE.
    pub fn control(&self, s: &str) -> Result<u32> {
        self.controls.get(s).copied().ok_or(Error::Control)
    }
    /// Reports whether `id` is a reserved control token (`<|...|>`).
    #[must_use]
    pub fn is_control(&self, id: u32) -> bool {
        self.control_ids.binary_search(&id).is_ok()
    }
    /// Return the raw bytes for one usable token.
    pub fn piece(&self, id: u32) -> Result<&[u8]> {
        self.pieces
            .get(id as usize)
            .map(Vec::as_slice)
            .ok_or(Error::Token)
    }
    fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>> {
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
        Ok(bytes)
    }
    /// Decode complete UTF-8, rejecting padded IDs and oversized output.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        String::from_utf8(self.decode_bytes(ids)?).map_err(|_| Error::Unicode)
    }
    /// Decode tokens with lossy UTF-8 replacement, still enforcing ID and size bounds.
    pub fn decode_lossy(&self, ids: &[u32]) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(ids)?).into_owned())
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

/// Serialized names of the 256 byte tokens, in byte order.
#[cfg(test)]
pub(crate) fn byte_names() -> Vec<String> {
    let mut bytes: Vec<_> = byte_table().into_iter().collect();
    bytes.sort_by_key(|(_, b)| *b);
    bytes.iter().map(|(c, _)| c.to_string()).collect()
}

#[cfg(test)]
mod tests {
    use super::byte_names as base_tokens;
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
        let mut strings = base_tokens();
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

    fn split_pieces<'a>(tok: &Tokenizer, text: &'a str) -> Vec<&'a str> {
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < text.len() {
            let (piece, next) = tok.next_piece(text, pos).unwrap();
            out.push(piece);
            pos = next;
        }
        out
    }

    #[test]
    fn merges_and_bounds() {
        assert_eq!(TOK.encode("aaaaa").unwrap(), [256, 257]);
        assert_eq!(TOK.encode_bounded("aaaaa", 2).unwrap(), [256, 257]);
        assert_eq!(TOK.encode_bounded("aaaaa", 1), Err(Error::Limit));
        assert_eq!(TOK.encode_bounded("", 0).unwrap(), Vec::<u32>::new());
        assert_eq!(TOK.encode_bounded("a", 0), Err(Error::Limit));
        assert!(matches!(sample(&["a b"]), Err(Error::Merge)));
        assert!(matches!(sample(&["a a", "a a"]), Err(Error::Merge)));
        assert_eq!(TOK.decode(&[258]), Err(Error::Token));
        assert_eq!(TOK.decode_lossy(&[258]), Err(Error::Token));
        assert_eq!(
            TOK.encode(&"a".repeat(PIECE_BYTES_MAX + 1)),
            Err(Error::Limit)
        );
    }

    #[test]
    fn pretokenizer_matches_o200k_whitespace_lookahead() {
        assert_eq!(split_pieces(&TOK, "   hello"), vec!["  ", " hello"]);
        assert_eq!(split_pieces(&TOK, "  123"), vec![" ", " ", "123"]);
        assert_eq!(split_pieces(&TOK, "    123"), vec!["   ", " ", "123"]);
        assert_eq!(split_pieces(&TOK, " hello"), vec![" hello"]);
        assert_eq!(split_pieces(&TOK, " 123"), vec![" ", "123"]);
        assert_eq!(split_pieces(&TOK, "   "), vec!["   "]);
        assert_eq!(
            split_pieces(&TOK, "  \n  hello"),
            vec!["  \n", " ", " hello"]
        );
        assert_eq!(split_pieces(&TOK, "  !hello"), vec![" ", " !", "hello"]);
        assert_eq!(split_pieces(&TOK, "a   b"), vec!["a", "  ", " b"]);
        assert_eq!(
            split_pieces(&TOK, "\u{00A0}\u{00A0}a"),
            vec!["\u{00A0}", "\u{00A0}a"]
        );
        // Linear time on huge whitespace runs without backtracking stack blowup.
        let huge = " ".repeat(200_000);
        assert_eq!(split_pieces(&TOK, &huge), vec![huge.as_str()]);
        assert_eq!(TOK.encode(&huge), Err(Error::Limit));
        let large_ok = " ".repeat(100_000);
        assert_eq!(TOK.encode(&large_ok).unwrap().len(), 100_000);
    }

    #[test]
    fn control_tokens_require_len_ge_4_and_are_excluded_from_merges() {
        let mut strings = base_tokens();
        strings.extend([
            "<|>".to_string(),
            "<|a|>".to_string(),
            "<|".to_string(),
            "a|>".to_string(),
        ]);
        let tok = Tokenizer::from_gguf(&TokenizerData {
            tokens: strings.iter().map(String::as_str).collect(),
            merges: vec![],
            vocab: TokenizerVocab {
                id: TokenizerId::generate(&Fixed),
                vocab_size: u32::try_from(strings.len()).unwrap(),
                merge_count: 0,
                bos_token_id: 257,
                eos_token_id: 257,
                eot_token_id: 257,
                think_start_token_id: 257,
                think_end_token_id: 257,
            },
        })
        .unwrap();
        assert!(!tok.is_control(256));
        assert!(tok.control("<|>").is_err());
        assert!(tok.is_control(257));
        assert_eq!(tok.control("<|a|>").unwrap(), 257);

        // Merging into or from a control token must be rejected.
        let bad = Tokenizer::from_gguf(&TokenizerData {
            tokens: strings.iter().map(String::as_str).collect(),
            merges: vec!["<| a|>"],
            vocab: TokenizerVocab {
                id: TokenizerId::generate(&Fixed),
                vocab_size: u32::try_from(strings.len()).unwrap(),
                merge_count: 1,
                bos_token_id: 257,
                eos_token_id: 257,
                eot_token_id: 257,
                think_start_token_id: 257,
                think_end_token_id: 257,
            },
        });
        assert_eq!(bad.err(), Some(Error::Merge));
    }

    #[test]
    fn utf8_stream_and_decode_lossy_handle_split_and_invalid_bytes() {
        let mut stream = Utf8Stream::new();
        let crab = "🦀".as_bytes();
        assert_eq!(stream.push(&crab[..2]), "");
        assert!(!stream.is_empty());
        assert_eq!(stream.push(&crab[2..]), "🦀");
        assert!(stream.is_empty());
        assert!(!stream.had_invalid());

        // Invalid byte in middle does not drop subsequent valid text.
        assert_eq!(stream.push(b"hi\xffok"), "hi\u{FFFD}ok");
        assert!(stream.had_invalid());

        // Trailing truncated scalar flushes to U+FFFD on finish.
        let mut trunc = Utf8Stream::new();
        assert_eq!(trunc.push(&crab[..3]), "");
        assert_eq!(trunc.finish(), "\u{FFFD}");
        assert!(trunc.is_empty());
        assert!(trunc.had_invalid());

        // decode_lossy replaces truncated multi-byte token sequence.
        let crab_ids: Vec<u32> = crab[..2].iter().map(|&b| u32::from(b)).collect();
        assert_eq!(TOK.decode(&crab_ids), Err(Error::Unicode));
        assert_eq!(TOK.decode_lossy(&crab_ids).unwrap(), "\u{FFFD}");
    }

    proptest::proptest! {
     #[test]
     fn unicode_round_trip(input in ".{0,90}"){
      let ids=TOK.encode(&input).unwrap();
      assert_eq!(TOK.decode(&ids).unwrap(),input);
     }
    }
}
