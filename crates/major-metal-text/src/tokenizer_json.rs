//! Bounded `tokenizer.json` loader for models whose weights file has no vocabulary.
//! Typed collections stop at the first limit, so a hostile file cannot build a value tree.
use crate::{ChatProfile, Error, Result, Tokenizer, tokenizer};
use major_metal_core::{SystemIds, TokenizerData, TokenizerId, TokenizerVocab, limits::*};
use serde::{
    Deserialize, Deserializer,
    de::{IgnoredAny, MapAccess, SeqAccess, Visitor},
};
use std::{borrow::Cow, fmt, marker::PhantomData};

const STEPS_MAX: usize = 2;
const ITEMS_MAX: usize = GGUF_ARRAY_ITEMS_MAX as usize;

/// Borrow a string unless it holds an escape.
#[derive(Deserialize)]
struct Text<'a>(#[serde(borrow)] Cow<'a, str>);

/// JSON array with at most `N` items.
struct List<T, const N: usize>(Vec<T>);
impl<'de, T: Deserialize<'de>, const N: usize> Deserialize<'de> for List<T, N> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Items<T, const N: usize>(PhantomData<T>);
        impl<'de, T: Deserialize<'de>, const N: usize> Visitor<'de> for Items<T, N> {
            type Value = List<T, N>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "at most {N} items")
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element()? {
                    if items.len() == N {
                        return Err(serde::de::Error::invalid_length(N + 1, &self));
                    }
                    items.push(item);
                }
                Ok(List(items))
            }
        }
        d.deserialize_seq(Items(PhantomData))
    }
}

/// Vocabulary object in file order. Duplicate text is rejected with the other tokens.
struct Entries<'a>(Vec<(Cow<'a, str>, u32)>);
impl<'de: 'a, 'a> Deserialize<'de> for Entries<'a> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Map;
        impl<'de> Visitor<'de> for Map {
            type Value = Entries<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "at most {VOCAB} tokens")
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut items = Vec::new();
                while let Some((Text(text), id)) = map.next_entry::<Text<'de>, u32>()? {
                    if items.len() == VOCAB as usize {
                        return Err(serde::de::Error::invalid_length(items.len() + 1, &self));
                    }
                    items.push((text, id));
                }
                Ok(Entries(items))
            }
        }
        d.deserialize_map(Map)
    }
}

/// One merge, stored as a pair or as a string with a single space.
struct Merge(String);
impl<'de> Deserialize<'de> for Merge {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Pair;
        impl<'de> Visitor<'de> for Pair {
            type Value = Merge;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a pair of tokens")
            }
            fn visit_str<E>(self, v: &str) -> std::result::Result<Merge, E> {
                Ok(Merge(v.to_owned()))
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Merge, A::Error> {
                let first: Option<Text<'de>> = seq.next_element()?;
                let second: Option<Text<'de>> = seq.next_element()?;
                let end: Option<IgnoredAny> = seq.next_element()?;
                match (first, second, end) {
                    (Some(Text(a)), Some(Text(b)), None) => Ok(Merge(format!("{a} {b}"))),
                    _ => Err(serde::de::Error::invalid_length(2, &self)),
                }
            }
        }
        d.deserialize_any(Pair)
    }
}

#[derive(Deserialize)]
struct Added<'a> {
    id: u32,
    #[serde(borrow)]
    content: Text<'a>,
}
#[derive(Deserialize)]
struct Pattern<'a> {
    #[serde(borrow, rename = "Regex")]
    regex: Text<'a>,
}
#[derive(Deserialize)]
struct Step<'a> {
    #[serde(borrow, rename = "type")]
    kind: Text<'a>,
    #[serde(borrow)]
    pattern: Option<Pattern<'a>>,
    #[serde(borrow)]
    behavior: Option<Text<'a>>,
    invert: Option<bool>,
    add_prefix_space: Option<bool>,
    use_regex: Option<bool>,
}
#[derive(Deserialize)]
struct Sequence<'a> {
    #[serde(borrow, rename = "type")]
    kind: Text<'a>,
    #[serde(borrow)]
    pretokenizers: List<Step<'a>, STEPS_MAX>,
}
#[derive(Deserialize)]
struct Model<'a> {
    #[serde(borrow, rename = "type")]
    kind: Text<'a>,
    dropout: Option<IgnoredAny>,
    unk_token: Option<IgnoredAny>,
    continuing_subword_prefix: Option<IgnoredAny>,
    end_of_word_suffix: Option<IgnoredAny>,
    #[serde(default)]
    ignore_merges: bool,
    #[serde(borrow)]
    vocab: Entries<'a>,
    merges: List<Merge, ITEMS_MAX>,
}
#[derive(Deserialize)]
struct File<'a> {
    normalizer: Option<IgnoredAny>,
    #[serde(borrow)]
    pre_tokenizer: Sequence<'a>,
    #[serde(borrow)]
    added_tokens: List<Added<'a>, { VOCAB as usize }>,
    #[serde(borrow)]
    model: Model<'a>,
}

impl File<'_> {
    /// Accept only the settings that the encoder implements.
    fn supported(&self) -> bool {
        let m = &self.model;
        let plain = self.normalizer.is_none()
            && m.kind.0 == "BPE"
            && m.dropout.is_none()
            && m.unk_token.is_none()
            && m.continuing_subword_prefix.is_none()
            && m.end_of_word_suffix.is_none();
        let [split, bytes] = &self.pre_tokenizer.pretokenizers.0[..] else {
            return false;
        };
        let expression = split.pattern.as_ref().map(|p| p.regex.0.as_ref());
        plain
            && self.pre_tokenizer.kind.0 == "Sequence"
            && split.kind.0 == "Split"
            && expression == Some(tokenizer::published_pattern().as_str())
            && split.behavior.as_ref().is_some_and(|b| b.0 == "Isolated")
            && split.invert == Some(false)
            && bytes.kind.0 == "ByteLevel"
            && bytes.add_prefix_space == Some(false)
            && bytes.use_regex == Some(false)
    }
    /// Order all tokens by ID. Every ID must occur exactly once.
    fn tokens(&self, size: u32) -> Result<Vec<&str>> {
        let mut slots = vec![None; size as usize];
        let ordinary = self.model.vocab.0.iter();
        let ordinary = ordinary.map(|(text, id)| (text.as_ref(), *id, false));
        let added = self.added_tokens.0.iter();
        let added = added.map(|t| (t.content.0.as_ref(), t.id, true));
        for (text, id, control) in ordinary.chain(added) {
            let slot = slots.get_mut(id as usize).ok_or(Error::Vocabulary)?;
            if tokenizer::is_control_literal(text) != control || slot.replace(text).is_some() {
                return Err(Error::Vocabulary);
            }
        }
        let tokens: Option<Vec<_>> = slots.into_iter().collect();
        let tokens = tokens.ok_or(Error::Vocabulary)?;
        assert_eq!(tokens.len(), size as usize);
        assert!(size > 0);
        Ok(tokens)
    }
}

impl Tokenizer {
    /// Load the Neutrino-2 vocabulary. The result owns its data, so the file can be released.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        Self::from_json_sized(bytes, VOCAB)
    }
    fn from_json_sized(bytes: &[u8], size: u32) -> Result<Self> {
        if bytes.is_empty() || bytes.len() as u64 > TOKENIZER_JSON_BYTES_MAX {
            return Err(Error::Limit);
        }
        let file: File<'_> = serde_json::from_slice(bytes).map_err(|_| Error::Vocabulary)?;
        if !file.supported() || file.model.merges.0.is_empty() {
            return Err(Error::Vocabulary);
        }
        let tokens = file.tokens(size)?;
        let control = |literal: &str| -> Result<u32> {
            let found = file.added_tokens.0.iter().find(|t| t.content.0 == literal);
            found.map(|t| t.id).ok_or(Error::Control)
        };
        let end = control("<|content_model_end_sampling|>")?;
        let merges: Vec<_> = file.model.merges.0.iter().map(|m| m.0.as_str()).collect();
        let vocab = TokenizerVocab {
            id: TokenizerId::generate(&SystemIds),
            vocab_size: size,
            bos_token_id: control("<|begin_of_text|>")?,
            eos_token_id: end,
            eot_token_id: end,
            think_start_token_id: control("<|content_thinking|>")?,
            think_end_token_id: control("<|end_message|>")?,
            merge_count: u32::try_from(merges.len()).map_err(|_| Error::Limit)?,
        };
        let data = TokenizerData {
            vocab,
            tokens,
            merges,
        };
        let result = Self::build(&data, ChatProfile::Neutrino2, file.model.ignore_merges)?;
        assert_eq!(result.vocab.vocab_size, size);
        assert!(result.vocab.eos_token_id < size);
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    const CONTROLS: [&str; 4] = [
        "<|begin_of_text|>",
        "<|content_model_end_sampling|>",
        "<|content_thinking|>",
        "<|end_message|>",
    ];
    /// 256 byte tokens, `aa`, `aab`, `kw` (which no merge produces) and the controls.
    fn sample() -> (Value, u32) {
        let mut vocab = serde_json::Map::new();
        let mut names = tokenizer::byte_names();
        names.extend(["aa", "aab", "kw"].map(String::from));
        for (id, name) in names.iter().enumerate() {
            vocab.insert(name.clone(), json!(id));
        }
        let added: Vec<_> = CONTROLS
            .iter()
            .enumerate()
            .map(|(i, c)| json!({"id": names.len() + i, "content": c, "special": true}))
            .collect();
        let size = u32::try_from(names.len() + CONTROLS.len()).unwrap();
        let file = json!({
            "version": "1.0", "normalizer": null, "added_tokens": added,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": tokenizer::published_pattern()},
                    "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}]},
            "model": {"type": "BPE", "unk_token": null, "ignore_merges": true, "vocab": vocab,
                "merges": [["a", "a"], "aa b"]},
        });
        (file, size)
    }
    fn load(file: &Value, size: u32) -> Result<Tokenizer> {
        Tokenizer::from_json_sized(&serde_json::to_vec(file).unwrap(), size)
    }

    #[test]
    fn accepts_both_merge_forms_and_whole_pieces() {
        let (mut file, size) = sample();
        let tok = load(&file, size).unwrap();
        assert_eq!(tok.vocab.bos_token_id, 259);
        assert_eq!((tok.vocab.eos_token_id, tok.vocab.eot_token_id), (260, 260));
        assert_eq!(
            (tok.vocab.think_start_token_id, tok.vocab.think_end_token_id),
            (261, 262)
        );
        assert_eq!(tok.encode("aab").unwrap(), [257]);
        assert_eq!(tok.encode("kw").unwrap(), [258]);
        // Only a complete piece matches. A longer piece still uses the merges.
        assert_eq!(tok.encode("kwaa").unwrap().len(), 3);
        assert_eq!(tok.encode_bounded("kw", 0).err(), Some(Error::Limit));
        assert_eq!(tok.encode("<|end_message|>").unwrap().len(), 15);
        file["model"]["ignore_merges"] = json!(false);
        assert_eq!(load(&file, size).unwrap().encode("kw").unwrap().len(), 2);
    }
    #[test]
    fn rejects_unsupported_settings() {
        for (pointer, value) in [
            ("/normalizer", json!({"type": "NFC"})),
            ("/model/type", json!("WordPiece")),
            ("/model/unk_token", json!("a")),
            ("/model/merges", json!([])),
            ("/model/merges/0", json!(["a"])),
            ("/model/merges/0", json!(["a", "a", "a"])),
            ("/model/merges/0", json!(7)),
            ("/model/vocab/a", json!(0)),
            ("/model/vocab/a", json!(-1)),
            ("/model/vocab/a", json!(900)),
            ("/added_tokens/0/id", json!(3)),
            ("/added_tokens/0/content", json!("plain")),
            ("/pre_tokenizer/type", json!("Split")),
            ("/pre_tokenizer/pretokenizers", json!([])),
            (
                "/pre_tokenizer/pretokenizers/0/pattern/Regex",
                json!("\\s+"),
            ),
            ("/pre_tokenizer/pretokenizers/0/behavior", json!("Removed")),
            ("/pre_tokenizer/pretokenizers/0/invert", json!(true)),
            (
                "/pre_tokenizer/pretokenizers/1/add_prefix_space",
                json!(true),
            ),
            ("/pre_tokenizer/pretokenizers/1/use_regex", json!(true)),
        ] {
            let (mut file, size) = sample();
            *file.pointer_mut(pointer).unwrap() = value;
            assert_eq!(
                load(&file, size).err(),
                Some(Error::Vocabulary),
                "{pointer}"
            );
        }
        let (mut file, size) = sample();
        file["model"]["merges"][0] = json!(["a", "zz"]);
        assert_eq!(load(&file, size).err(), Some(Error::Merge));
        let (mut file, size) = sample();
        file["added_tokens"][3]["content"] = json!("<|other|>");
        assert_eq!(load(&file, size).err(), Some(Error::Control));
        file["model"]["dropout"] = json!(0.1);
        assert_eq!(load(&file, size).err(), Some(Error::Vocabulary));
        // The published size is not negotiable through the public entry point.
        let (file, _) = sample();
        let bytes = serde_json::to_vec(&file).unwrap();
        assert_eq!(Tokenizer::from_json(&bytes).err(), Some(Error::Vocabulary));
    }
    #[test]
    fn rejects_hostile_input() {
        assert_eq!(Tokenizer::from_json(b"").err(), Some(Error::Limit));
        let oversized = vec![b' '; usize::try_from(TOKENIZER_JSON_BYTES_MAX).unwrap() + 1];
        assert_eq!(Tokenizer::from_json(&oversized).err(), Some(Error::Limit));
        let deep = "[".repeat(100_000);
        for prefix in ["", "{\"normalizer\":", "{\"other\":"] {
            let text = format!("{prefix}{deep}");
            assert_eq!(
                Tokenizer::from_json(text.as_bytes()).err(),
                Some(Error::Vocabulary)
            );
        }
        assert!(serde_json::from_str::<List<u8, 2>>("[1,2]").is_ok());
        assert!(serde_json::from_str::<List<u8, 2>>("[1,2,3]").is_err());
    }
    #[test]
    fn duplicate_token_text_is_rejected() {
        let (file, size) = sample();
        let text = serde_json::to_string(&file).unwrap();
        // The second entry repeats the text of token `aa` with the ID of `aab`.
        let text = text.replacen("\"aab\":257", "\"aa\":257", 1);
        let result = Tokenizer::from_json_sized(text.as_bytes(), size);
        assert_eq!(result.err(), Some(Error::Vocabulary));
    }
}
