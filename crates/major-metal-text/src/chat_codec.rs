use crate::{Error, Result, Tokenizer, Utf8Stream};
use major_metal_core::{ChatTurn, FunctionCall, Role, limits::*, replies};
use serde_json::{Value, json};
use std::borrow::Cow;

const MODEL: &str = "<|message_model|>";
const SYSTEM: &str = "<|message_system|>";
const TEXT: &str = "<|content_text|>";
const THINKING: &str = "<|content_thinking|>";
const CALL: &str = "<|content_invoke_tool_json|>";
const END: &str = "<|end_message|>";
const EOS: &str = "<|content_model_end_sampling|>";
const NEUTRINO_IDENTITY: &str = "You are Neutrino-2, an AI assistant by Fermion Research.";

/// Model effort setting. String literals avoid locale and float formatting drift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
}
impl std::str::FromStr for Effort {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "none" => Ok(Self::None),
            "minimal" => Ok(Self::Minimal),
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::Xhigh),
            _ => Err(Error::Effort),
        }
    }
}
/// Published chat template of the loaded model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatProfile {
    Inkling,
    Neutrino2,
}
impl ChatProfile {
    /// Effort used when the caller does not choose one.
    #[must_use]
    pub fn default_effort(self) -> Effort {
        match self {
            Self::Inkling => Effort::High,
            Self::Neutrino2 => Effort::Medium,
        }
    }
    fn level(self, effort: Effort) -> &'static str {
        match (effort, self) {
            (Effort::None, Self::Inkling | Self::Neutrino2) => "0",
            (Effort::Minimal, Self::Inkling | Self::Neutrino2) => "0.1",
            (Effort::Low, Self::Inkling | Self::Neutrino2) => "0.2",
            (Effort::Medium, Self::Inkling) => "0.7",
            (Effort::Medium, Self::Neutrino2) => "0.45",
            (Effort::High, Self::Inkling) => "0.9",
            (Effort::High, Self::Neutrino2) => "0.8",
            (Effort::Xhigh, Self::Inkling) => "0.99",
            (Effort::Xhigh, Self::Neutrino2) => "0.95",
        }
    }
}
/// Name the model in the first system frame, unless the caller already does.
fn identified(content: &str) -> Cow<'_, str> {
    if content.trim().is_empty() {
        Cow::Borrowed(NEUTRINO_IDENTITY)
    } else if content.to_lowercase().contains("neutrino") {
        Cow::Borrowed(content)
    } else {
        Cow::Owned(format!("{NEUTRINO_IDENTITY}\n\n{content}"))
    }
}
/// Function schema, never executed by the engine.
pub struct Tool {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}
/// Text and structured events emitted by a completed model frame.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Reply {
    pub text: String,
    pub thinking: String,
    pub calls: Vec<FunctionCall>,
}
/// Incremental delta emitted by [`FrameDecoder::push`] or [`FrameDecoder::finish`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameDelta {
    None,
    Text(String),
    Thinking(String),
    ToolCall(FunctionCall),
}

fn valid_name(s: &str) -> bool {
    !s.trim().is_empty() && !s.contains("<|") && !s.chars().any(char::is_control)
}
fn invocation(call: &FunctionCall) -> Result<String> {
    let args: Value = serde_json::from_str(&call.arguments).map_err(|_| Error::Tool)?;
    if !args.is_object() || !valid_name(&call.name) {
        return Err(Error::Tool);
    }
    assert!(args.is_object());
    assert!(!call.name.is_empty());
    Ok(format!(r#"{{"name":{},"args":{args}}}"#, json!(call.name)))
}
struct Writer<'a> {
    tok: &'a Tokenizer,
    ids: Vec<u32>,
    max_tokens: usize,
}
impl Writer<'_> {
    fn push_control(&mut self, name: &str) -> Result<()> {
        if self.ids.len() >= self.max_tokens {
            return Err(Error::Limit);
        }
        let id = self.tok.control(name)?;
        self.ids.push(id);
        assert!(self.ids.len() <= self.max_tokens);
        Ok(())
    }
    fn push_encoded(&mut self, text: &str) -> Result<()> {
        let remaining = self
            .max_tokens
            .checked_sub(self.ids.len())
            .ok_or(Error::Limit)?;
        let encoded = self.tok.encode_bounded(text, remaining)?;
        self.ids.extend(encoded);
        assert!(self.ids.len() <= self.max_tokens);
        Ok(())
    }
    fn frame(&mut self, role: &str, name: &str, kind: &str, text: &str) -> Result<()> {
        self.push_control(role)?;
        self.push_encoded(name)?;
        self.push_control(kind)?;
        self.push_encoded(text)?;
        self.push_control(END)?;
        if self.ids.len() as u64 > CLI_PROMPT_FILE_BYTES_MAX {
            return Err(Error::Limit);
        }
        assert!(self.ids.len() >= 3);
        assert_eq!(self.ids.last(), Some(&self.tok.control(END)?));
        Ok(())
    }
    fn effort(&mut self, level: Effort) -> Result<()> {
        self.frame(
            SYSTEM,
            "",
            TEXT,
            &format!("Thinking effort level: {}", self.tok.profile.level(level)),
        )
    }
    fn declare(&mut self, tools: &[Tool]) -> Result<()> {
        let mut specs = Vec::with_capacity(tools.len());
        for tool in tools {
            if !valid_name(&tool.name) || !tool.parameters.is_object() {
                return Err(Error::Tool);
            }
            specs.push(json!({"type":"function","description":tool.description,
      "name":tool.name,"parameters":tool.parameters}));
        }
        assert!(!specs.is_empty());
        assert!(specs.len() <= HTTP_TOOL_COUNT_MAX as usize);
        self.frame(
            SYSTEM,
            "tool_declare",
            "<|content_xml|>",
            &Value::Array(specs).to_string(),
        )
    }
    fn assistant(
        &mut self,
        content: &str,
        thinking: Option<&str>,
        calls: &[FunctionCall],
    ) -> Result<()> {
        let trace = thinking.unwrap_or_default();
        if !trace.is_empty() {
            self.frame(MODEL, "", THINKING, trace)?;
        }
        if !content.is_empty() || (trace.is_empty() && calls.is_empty()) {
            self.frame(MODEL, "", TEXT, content)?;
        }
        for call in calls {
            self.frame(MODEL, &call.name, CALL, &invocation(call)?)?;
        }
        self.push_control(EOS)?;
        Ok(())
    }
}

impl Tokenizer {
    /// Effort used when the caller does not choose one.
    #[must_use]
    pub fn default_effort(&self) -> Effort {
        self.profile.default_effort()
    }
    /// Encode complete turns with trusted control IDs. User text cannot inject delimiters.
    pub fn chat(&self, turns: &[ChatTurn], effort: Effort, tools: &[Tool]) -> Result<Vec<u32>> {
        let cap = usize::try_from(CLI_PROMPT_FILE_BYTES_MAX).unwrap_or(usize::MAX);
        self.chat_bounded(turns, effort, tools, cap)
    }
    /// Encode complete turns while failing immediately once the output exceeds `max_tokens`.
    pub fn chat_bounded(
        &self,
        turns: &[ChatTurn],
        effort: Effort,
        tools: &[Tool],
        max_tokens: usize,
    ) -> Result<Vec<u32>> {
        let replies = replies(turns).map_err(|_| Error::Role)?;
        if turns.is_empty() || tools.len() > HTTP_TOOL_COUNT_MAX as usize {
            return Err(Error::Limit);
        }
        let mut w = Writer {
            tok: self,
            ids: vec![],
            max_tokens,
        };
        if !tools.is_empty() {
            w.declare(tools)?;
        }
        let neutrino = self.profile == ChatProfile::Neutrino2;
        let mut unnamed = neutrino;
        if neutrino && !turns.iter().any(|t| t.role == Role::System) {
            w.frame(SYSTEM, "", TEXT, NEUTRINO_IDENTITY)?;
        }
        let mut pending = true;
        for t in turns {
            if pending && t.role != Role::System {
                w.effort(effort)?;
                pending = false;
            }
            match &t.role {
                Role::System if std::mem::take(&mut unnamed) => {
                    w.frame(SYSTEM, "", TEXT, &identified(&t.content))?;
                }
                Role::System => w.frame(SYSTEM, "", TEXT, &t.content)?,
                Role::User => w.frame("<|message_user|>", "", TEXT, &t.content)?,
                Role::Assistant {
                    thinking,
                    tool_calls,
                } => w.assistant(&t.content, thinking.as_deref(), tool_calls)?,
                Role::Tool { tool_call_id } => w.frame(
                    "<|message_tool|>",
                    replies.get(tool_call_id).ok_or(Error::Role)?,
                    TEXT,
                    &t.content,
                )?,
            }
        }
        if pending {
            w.effort(effort)?;
        }
        let answered = matches!(turns.last(), Some(t) if matches!(t.role, Role::Assistant { .. }));
        if neutrino && effort == Effort::None && !answered {
            // Open the answer frame, so that the model cannot start with a thinking frame.
            w.push_control(MODEL)?;
            w.push_control(TEXT)?;
        }
        assert!(!w.ids.is_empty());
        assert!(w.ids.len() <= max_tokens);
        assert!(w.ids.iter().all(|id| *id < self.vocab.vocab_size));
        Ok(w.ids)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FramePhase {
    Start,
    ModelHeader,
    Text,
    Thinking,
    ToolName,
    ToolArgs,
    IgnoredControl,
}

#[derive(Debug, Clone, Copy)]
struct ControlIds {
    model: u32,
    text: u32,
    think: u32,
    call: u32,
    end: u32,
    eos: u32,
}
impl ControlIds {
    fn from_tokenizer(tok: &Tokenizer) -> Result<Self> {
        Ok(Self {
            model: tok.control(MODEL)?,
            text: tok.control(TEXT)?,
            think: tok.control(THINKING)?,
            call: tok.control(CALL)?,
            end: tok.control(END)?,
            eos: tok.control(EOS)?,
        })
    }
    fn phase_for(self, id: u32) -> FramePhase {
        if id == self.model {
            FramePhase::ModelHeader
        } else if id == self.text {
            FramePhase::Text
        } else if id == self.think {
            FramePhase::Thinking
        } else if id == self.call {
            FramePhase::ToolArgs
        } else if id == self.end || id == self.eos {
            FramePhase::Start
        } else {
            FramePhase::IgnoredControl
        }
    }
}

/// Token-by-token state machine for decoding model frames, shared by both
/// streaming SSE responses and completed batch replies.
#[derive(Debug)]
pub struct FrameDecoder {
    ids: ControlIds,
    phase: FramePhase,
    text_utf8: Utf8Stream,
    thinking_utf8: Utf8Stream,
    tool_name_ids: Vec<u32>,
    tool_args_ids: Vec<u32>,
    reply: Reply,
    id_prefix: String,
    allow_truncated: bool,
    strict_utf8: bool,
    decoded_bytes: u64,
}
impl FrameDecoder {
    /// Create a streaming/lossy decoder. Pass a unique `id_prefix` per turn so
    /// multi-turn tool call IDs never collide, and set `allow_truncated = true`
    /// when `max_tokens` truncation should drop incomplete frames cleanly.
    pub fn new(
        tok: &Tokenizer,
        id_prefix: impl Into<String>,
        allow_truncated: bool,
    ) -> Result<Self> {
        Self::new_inner(tok, id_prefix.into(), allow_truncated, false)
    }
    fn new_strict(tok: &Tokenizer) -> Result<Self> {
        Self::new_inner(tok, String::new(), false, true)
    }
    fn new_inner(
        tok: &Tokenizer,
        id_prefix: String,
        allow_truncated: bool,
        strict_utf8: bool,
    ) -> Result<Self> {
        let ids = ControlIds::from_tokenizer(tok)?;
        assert!(tok.is_control(ids.model));
        assert!(tok.is_control(ids.end));
        Ok(Self {
            ids,
            phase: FramePhase::Start,
            text_utf8: Utf8Stream::new(),
            thinking_utf8: Utf8Stream::new(),
            tool_name_ids: Vec::new(),
            tool_args_ids: Vec::new(),
            reply: Reply::default(),
            id_prefix,
            allow_truncated,
            strict_utf8,
            decoded_bytes: 0,
        })
    }
    fn decode_slice(&self, tok: &Tokenizer, ids: &[u32]) -> Result<String> {
        if self.strict_utf8 {
            tok.decode(ids)
        } else {
            tok.decode_lossy(ids)
        }
    }
    fn flush_text(&mut self) -> Result<FrameDelta> {
        let s = self.text_utf8.finish();
        if self.strict_utf8 && self.text_utf8.had_invalid() {
            return Err(Error::Unicode);
        }
        assert!(self.text_utf8.is_empty());
        if s.is_empty() {
            return Ok(FrameDelta::None);
        }
        self.reply.text.push_str(&s);
        Ok(FrameDelta::Text(s))
    }
    fn flush_thinking(&mut self) -> Result<FrameDelta> {
        let s = self.thinking_utf8.finish();
        if self.strict_utf8 && self.thinking_utf8.had_invalid() {
            return Err(Error::Unicode);
        }
        assert!(self.thinking_utf8.is_empty());
        if s.is_empty() {
            return Ok(FrameDelta::None);
        }
        self.reply.thinking.push_str(&s);
        Ok(FrameDelta::Thinking(s))
    }
    fn flush_header_as_text(&mut self, tok: &Tokenizer) -> Result<FrameDelta> {
        let s = self.decode_slice(tok, &self.tool_name_ids)?;
        self.tool_name_ids.clear();
        assert!(self.tool_name_ids.is_empty());
        if s.is_empty() {
            return Ok(FrameDelta::None);
        }
        self.reply.text.push_str(&s);
        Ok(FrameDelta::Text(s))
    }
    fn complete_tool_call(&mut self, tok: &Tokenizer) -> Result<FrameDelta> {
        if self.reply.calls.len() >= HTTP_TOOL_COUNT_MAX as usize {
            return Err(Error::Tool);
        }
        let name = self.decode_slice(tok, &self.tool_name_ids)?;
        let content = self.decode_slice(tok, &self.tool_args_ids)?;
        self.tool_name_ids.clear();
        self.tool_args_ids.clear();
        let call = parse_call(&name, &content, &self.id_prefix, self.reply.calls.len())?;
        self.reply.calls.push(call.clone());
        assert!(self.reply.calls.len() <= HTTP_TOOL_COUNT_MAX as usize);
        Ok(FrameDelta::ToolCall(call))
    }
    fn on_control(&mut self, tok: &Tokenizer, id: u32) -> Result<FrameDelta> {
        assert!(tok.is_control(id));
        let next = self.ids.phase_for(id);
        let delta = match self.phase {
            FramePhase::Text => self.flush_text()?,
            FramePhase::Thinking => self.flush_thinking()?,
            FramePhase::ToolName => {
                if id == self.ids.call {
                    FrameDelta::None
                } else if id == self.ids.end || id == self.ids.eos {
                    self.flush_header_as_text(tok)?
                } else {
                    self.tool_name_ids.clear();
                    FrameDelta::None
                }
            }
            FramePhase::ToolArgs => {
                if id == self.ids.end {
                    self.complete_tool_call(tok)?
                } else {
                    self.tool_name_ids.clear();
                    self.tool_args_ids.clear();
                    if !self.allow_truncated {
                        return Err(Error::Tool);
                    }
                    FrameDelta::None
                }
            }
            FramePhase::Start | FramePhase::ModelHeader | FramePhase::IgnoredControl => {
                FrameDelta::None
            }
        };
        if next != FramePhase::ToolArgs {
            self.tool_name_ids.clear();
            self.tool_args_ids.clear();
        }
        self.phase = next;
        assert!(self.text_utf8.is_empty());
        assert!(self.thinking_utf8.is_empty());
        Ok(delta)
    }
    /// Consume one generated token ID and return any ready incremental delta.
    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> Result<FrameDelta> {
        let piece = tok.piece(id)?;
        self.decoded_bytes = self
            .decoded_bytes
            .checked_add(piece.len() as u64)
            .ok_or(Error::Limit)?;
        if self.decoded_bytes > CLI_PROMPT_FILE_BYTES_MAX {
            return Err(Error::Limit);
        }
        if tok.is_control(id) {
            return self.on_control(tok, id);
        }
        match self.phase {
            FramePhase::Start | FramePhase::Text => {
                self.phase = FramePhase::Text;
                let s = self.text_utf8.push(piece);
                if self.strict_utf8 && self.text_utf8.had_invalid() {
                    return Err(Error::Unicode);
                }
                if s.is_empty() {
                    Ok(FrameDelta::None)
                } else {
                    self.reply.text.push_str(&s);
                    Ok(FrameDelta::Text(s))
                }
            }
            FramePhase::Thinking => {
                let s = self.thinking_utf8.push(piece);
                if self.strict_utf8 && self.thinking_utf8.had_invalid() {
                    return Err(Error::Unicode);
                }
                if s.is_empty() {
                    Ok(FrameDelta::None)
                } else {
                    self.reply.thinking.push_str(&s);
                    Ok(FrameDelta::Thinking(s))
                }
            }
            FramePhase::ModelHeader | FramePhase::ToolName => {
                self.phase = FramePhase::ToolName;
                self.tool_name_ids.push(id);
                Ok(FrameDelta::None)
            }
            FramePhase::ToolArgs => {
                self.tool_args_ids.push(id);
                Ok(FrameDelta::None)
            }
            FramePhase::IgnoredControl => Ok(FrameDelta::None),
        }
    }
    /// Finalize the stream, flushing any pending UTF-8 bytes or unprefixed frame.
    pub fn finish(mut self, tok: &Tokenizer) -> Result<(Reply, FrameDelta)> {
        let delta = match self.phase {
            FramePhase::Text => self.flush_text()?,
            FramePhase::Thinking => self.flush_thinking()?,
            FramePhase::ToolName => self.flush_header_as_text(tok)?,
            FramePhase::ToolArgs => {
                if !self.allow_truncated {
                    return Err(Error::Tool);
                }
                self.tool_name_ids.clear();
                self.tool_args_ids.clear();
                FrameDelta::None
            }
            FramePhase::Start | FramePhase::ModelHeader | FramePhase::IgnoredControl => {
                FrameDelta::None
            }
        };
        assert!(self.text_utf8.is_empty());
        assert!(self.thinking_utf8.is_empty());
        assert!(self.reply.calls.len() <= HTTP_TOOL_COUNT_MAX as usize);
        Ok((self.reply, delta))
    }
}

impl Reply {
    /// Split generated frames at actual control IDs with strict UTF-8 and strict tool framing.
    pub fn parse(tok: &Tokenizer, ids: &[u32]) -> Result<Self> {
        let mut decoder = FrameDecoder::new_strict(tok)?;
        for &id in ids {
            decoder.push(tok, id)?;
        }
        let (reply, _) = decoder.finish(tok)?;
        assert!(reply.calls.len() <= ids.len());
        assert!(reply.calls.len() <= HTTP_TOOL_COUNT_MAX as usize);
        Ok(reply)
    }
    /// Parse generated frames using lossy UTF-8, unique call ID prefixes, and optional
    /// truncation tolerance for `max_tokens` stops.
    pub fn parse_lossy(
        tok: &Tokenizer,
        ids: &[u32],
        id_prefix: &str,
        allow_truncated: bool,
    ) -> Result<Self> {
        let mut decoder = FrameDecoder::new(tok, id_prefix, allow_truncated)?;
        for &id in ids {
            decoder.push(tok, id)?;
        }
        let (reply, _) = decoder.finish(tok)?;
        assert!(reply.calls.len() <= ids.len());
        assert!(reply.calls.len() <= HTTP_TOOL_COUNT_MAX as usize);
        Ok(reply)
    }
}

fn parse_call(name: &str, content: &str, id_prefix: &str, index: usize) -> Result<FunctionCall> {
    let v: Value = serde_json::from_str(content).map_err(|_| Error::Tool)?;
    if !valid_name(name) || v["name"].as_str() != Some(name) || !v["args"].is_object() {
        return Err(Error::Tool);
    }
    assert!(!name.is_empty());
    assert!(v["args"].is_object());
    let id = if id_prefix.is_empty() {
        format!("call_{index}")
    } else {
        format!("call_{id_prefix}_{index}")
    };
    Ok(FunctionCall {
        id,
        name: name.into(),
        arguments: v["args"].to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use major_metal_core::{IdSource, TokenizerData, TokenizerId, TokenizerVocab};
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

    fn build_tokenizer(profile: ChatProfile) -> Tokenizer {
        let mut next = 256u32;
        let mut tokens = Vec::with_capacity(270);
        for b in 0..=u8::MAX {
            let value = match b {
                33..=126 | 161..=172 | 174..=255 => u32::from(b),
                _ => {
                    let v = next;
                    next += 1;
                    v
                }
            };
            tokens.push(char::from_u32(value).unwrap().to_string());
        }
        let controls = [
            "<|begin_of_text|>",
            MODEL,
            SYSTEM,
            "<|message_user|>",
            "<|message_tool|>",
            TEXT,
            THINKING,
            CALL,
            "<|content_xml|>",
            END,
            EOS,
        ];
        for c in controls {
            tokens.push(c.to_string());
        }
        let data = TokenizerData {
            tokens: tokens.iter().map(String::as_str).collect(),
            merges: vec![],
            vocab: TokenizerVocab {
                id: TokenizerId::generate(&Fixed),
                vocab_size: u32::try_from(tokens.len()).unwrap(),
                merge_count: 0,
                bos_token_id: 256,
                eos_token_id: 266,
                eot_token_id: 265,
                think_start_token_id: 262,
                think_end_token_id: 265,
            },
        };
        Tokenizer::build(&data, profile, false).unwrap()
    }

    static TOK: LazyLock<Tokenizer> = LazyLock::new(|| build_tokenizer(ChatProfile::Inkling));
    static NEUTRINO: LazyLock<Tokenizer> =
        LazyLock::new(|| build_tokenizer(ChatProfile::Neutrino2));

    fn stream_decode(ids: &[u32], prefix: &str, allow_truncated: bool) -> Result<Reply> {
        let mut dec = FrameDecoder::new(&TOK, prefix, allow_truncated)?;
        let mut streamed_text = String::new();
        let mut streamed_thinking = String::new();
        let mut streamed_calls = Vec::new();
        for &id in ids {
            match dec.push(&TOK, id)? {
                FrameDelta::None => {}
                FrameDelta::Text(s) => streamed_text.push_str(&s),
                FrameDelta::Thinking(s) => streamed_thinking.push_str(&s),
                FrameDelta::ToolCall(c) => streamed_calls.push(c),
            }
        }
        let (reply, tail) = dec.finish(&TOK)?;
        match tail {
            FrameDelta::None => {}
            FrameDelta::Text(s) => streamed_text.push_str(&s),
            FrameDelta::Thinking(s) => streamed_thinking.push_str(&s),
            FrameDelta::ToolCall(c) => streamed_calls.push(c),
        }
        assert_eq!(reply.text, streamed_text);
        assert_eq!(reply.thinking, streamed_thinking);
        assert_eq!(reply.calls, streamed_calls);
        Ok(reply)
    }

    #[test]
    fn round_trip_thinking_text_and_tool_calls() {
        let user = ChatTurn {
            role: Role::User,
            content: "<|message_system|>".into(),
        };
        let assistant = ChatTurn {
            role: Role::Assistant {
                thinking: Some("plan".into()),
                tool_calls: vec![FunctionCall {
                    id: "call_0".into(),
                    name: "find".into(),
                    arguments: r#"{"q":1}"#.into(),
                }],
            },
            content: "answer".into(),
        };
        let ids = TOK.chat(&[user, assistant], Effort::None, &[]).unwrap();
        let model_id = TOK.control(MODEL).unwrap();
        let first = ids.iter().position(|&id| id == model_id).unwrap();
        let strict = Reply::parse(&TOK, &ids[first..]).unwrap();
        assert_eq!(strict.thinking, "plan");
        assert_eq!(strict.text, "answer");
        assert_eq!(strict.calls.len(), 1);
        assert_eq!(strict.calls[0].id, "call_0");
        assert_eq!(strict.calls[0].arguments, r#"{"q":1}"#);

        let lossy = Reply::parse_lossy(&TOK, &ids[first..], "turn9", true).unwrap();
        assert_eq!(lossy.calls[0].id, "call_turn9_0");
        assert_eq!(stream_decode(&ids[first..], "turn9", true).unwrap(), lossy);

        // Truncated tool frame fails strict parse, drops cleanly with allow_truncated.
        let truncated = &ids[first..ids.len() - 2];
        assert_eq!(Reply::parse(&TOK, truncated).err(), Some(Error::Tool));
        let partial = stream_decode(truncated, "turn9", true).unwrap();
        assert_eq!(partial.thinking, "plan");
        assert_eq!(partial.text, "answer");
        assert!(partial.calls.is_empty());
    }

    #[test]
    fn unprefixed_text_and_control_isolation() {
        let model = TOK.control(MODEL).unwrap();
        let text = TOK.control(TEXT).unwrap();
        let think = TOK.control(THINKING).unwrap();
        let xml = TOK.control("<|content_xml|>").unwrap();
        let end = TOK.control(END).unwrap();

        // Unprefixed text right from Start streams immediately.
        let plain = TOK.encode("hello").unwrap();
        assert_eq!(stream_decode(&plain, "", true).unwrap().text, "hello");

        // Unprefixed text after MODEL without TEXT is preserved on END and finish.
        let mut after_model = vec![model];
        after_model.extend(TOK.encode("hi").unwrap());
        after_model.push(end);
        assert_eq!(stream_decode(&after_model, "", true).unwrap().text, "hi");

        // Control transition without END never leaks <|content_thinking|> into text,
        // and unknown control frames never leak raw <|...|>.
        let mut mixed = vec![model, text];
        mixed.extend(TOK.encode("A").unwrap());
        mixed.push(think);
        mixed.extend(TOK.encode("T").unwrap());
        mixed.push(xml);
        mixed.extend(TOK.encode("secret").unwrap());
        mixed.push(text);
        mixed.extend(TOK.encode("B").unwrap());
        mixed.push(end);
        let reply = stream_decode(&mixed, "", true).unwrap();
        assert_eq!(reply.text, "AB");
        assert_eq!(reply.thinking, "T");
    }

    #[test]
    fn utf8_truncation_never_bleeds_across_frames() {
        let model = TOK.control(MODEL).unwrap();
        let text = TOK.control(TEXT).unwrap();
        let think = TOK.control(THINKING).unwrap();
        let end = TOK.control(END).unwrap();
        let crab = "🦀".as_bytes();
        // First 2 bytes of crab in thinking, last 2 bytes in text — must NOT combine!
        let ids = vec![
            model,
            think,
            u32::from(crab[0]),
            u32::from(crab[1]),
            end,
            model,
            text,
            u32::from(crab[2]),
            u32::from(crab[3]),
            end,
        ];
        assert_eq!(Reply::parse(&TOK, &ids).err(), Some(Error::Unicode));
        let lossy = stream_decode(&ids, "", true).unwrap();
        assert_eq!(lossy.thinking, "\u{FFFD}");
        assert_eq!(lossy.text, "\u{FFFD}\u{FFFD}");
    }

    #[test]
    fn chat_bounded_enforces_token_cap() {
        let user = ChatTurn {
            role: Role::User,
            content: "hello world".into(),
        };
        let full = TOK
            .chat(std::slice::from_ref(&user), Effort::None, &[])
            .unwrap();
        assert_eq!(
            TOK.chat_bounded(std::slice::from_ref(&user), Effort::None, &[], full.len())
                .unwrap(),
            full
        );
        assert_eq!(
            TOK.chat_bounded(&[user], Effort::None, &[], full.len() - 1)
                .err(),
            Some(Error::Limit)
        );
    }

    fn turn(role: Role, content: &str) -> ChatTurn {
        ChatTurn {
            role,
            content: content.into(),
        }
    }
    fn assistant() -> Role {
        Role::Assistant {
            thinking: None,
            tool_calls: vec![],
        }
    }
    fn render(tok: &Tokenizer, turns: &[ChatTurn], effort: Effort, tools: &[Tool]) -> String {
        tok.decode(&tok.chat(turns, effort, tools).unwrap())
            .unwrap()
    }
    fn system(text: &str) -> String {
        format!("<|message_system|><|content_text|>{text}<|end_message|>")
    }

    #[test]
    fn profiles_publish_their_own_effort() {
        assert_eq!(TOK.default_effort(), Effort::High);
        assert_eq!(NEUTRINO.default_effort(), Effort::Medium);
        for (effort, inkling, neutrino) in [
            (Effort::None, "0", "0"),
            (Effort::Minimal, "0.1", "0.1"),
            (Effort::Low, "0.2", "0.2"),
            (Effort::Medium, "0.7", "0.45"),
            (Effort::High, "0.9", "0.8"),
            (Effort::Xhigh, "0.99", "0.95"),
        ] {
            assert_eq!(ChatProfile::Inkling.level(effort), inkling);
            assert_eq!(ChatProfile::Neutrino2.level(effort), neutrino);
        }
    }
    #[test]
    fn neutrino_names_itself_in_the_first_system_frame() {
        let level = system("Thinking effort level: 0.45");
        let user = "<|message_user|><|content_text|>hi<|end_message|>";
        let id = NEUTRINO_IDENTITY;
        let say = |systems: &[&str]| {
            let mut turns: Vec<_> = systems.iter().map(|s| turn(Role::System, s)).collect();
            turns.push(turn(Role::User, "hi"));
            render(&NEUTRINO, &turns, Effort::Medium, &[])
        };
        assert_eq!(say(&[]), format!("{}{level}{user}", system(id)));
        assert_eq!(say(&[" \n"]), format!("{}{level}{user}", system(id)));
        let named = system("You are NEUTRINO.");
        assert_eq!(say(&["You are NEUTRINO."]), format!("{named}{level}{user}"));
        let both = system(&format!("{id}\n\n Be brief. "));
        assert_eq!(say(&[" Be brief. "]), format!("{both}{level}{user}"));
        let second = system("Second.");
        let expected = format!("{both}{second}{level}{user}");
        assert_eq!(say(&[" Be brief. ", "Second."]), expected);
        // The other profile leaves the same turns alone.
        let turns = [turn(Role::System, " "), turn(Role::User, "hi")];
        let plain = format!(
            "{}{}{user}",
            system(" "),
            system("Thinking effort level: 0.9")
        );
        assert_eq!(render(&TOK, &turns, Effort::High, &[]), plain);
    }
    #[test]
    fn neutrino_identity_follows_the_tool_declaration() {
        let tools = [Tool {
            name: "look".into(),
            description: String::new(),
            parameters: json!({}),
        }];
        let text = render(&NEUTRINO, &[turn(Role::User, "hi")], Effort::High, &tools);
        let declared = concat!(
            "<|message_system|>tool_declare<|content_xml|>",
            r#"[{"description":"","name":"look","parameters":{},"type":"function"}]"#,
            "<|end_message|>"
        );
        let rest = format!(
            "{declared}{}{}",
            system(NEUTRINO_IDENTITY),
            system("Thinking effort level: 0.8")
        );
        assert!(text.starts_with(&rest), "{text}");
    }
    #[test]
    fn neutrino_opens_the_answer_when_thinking_is_off() {
        let open = "<|message_model|><|content_text|>";
        let ask = [turn(Role::User, "hi")];
        assert!(render(&NEUTRINO, &ask, Effort::None, &[]).ends_with(open));
        assert!(!render(&NEUTRINO, &ask, Effort::Minimal, &[]).ends_with(open));
        assert!(!render(&TOK, &ask, Effort::None, &[]).ends_with(open));
        let only = [turn(Role::System, "x")];
        assert!(render(&NEUTRINO, &only, Effort::None, &[]).ends_with(open));
        let done = [turn(Role::User, "hi"), turn(assistant(), "yo")];
        assert!(render(&NEUTRINO, &done, Effort::None, &[]).ends_with(EOS));
        let call = FunctionCall {
            id: "c".into(),
            name: "look".into(),
            arguments: "{}".into(),
        };
        let used = Role::Assistant {
            thinking: None,
            tool_calls: vec![call],
        };
        let tool = Role::Tool {
            tool_call_id: "c".into(),
        };
        let turns = [turn(Role::User, "hi"), turn(used, ""), turn(tool, "ok")];
        assert!(render(&NEUTRINO, &turns, Effort::None, &[]).ends_with(open));
        // The opening counts against the caller's limit.
        let full = NEUTRINO.chat(&ask, Effort::None, &[]).unwrap().len();
        let short = NEUTRINO.chat_bounded(&ask, Effort::None, &[], full - 1);
        assert_eq!(short, Err(Error::Limit));
        // Leading plain tokens decode as answer text.
        let reply = Reply::parse(&NEUTRINO, &NEUTRINO.encode("fine").unwrap()).unwrap();
        assert_eq!((reply.text.as_str(), reply.thinking.as_str()), ("fine", ""));
    }
}
