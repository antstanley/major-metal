use crate::{Error, Result, Tokenizer};
use major_metal_core::{ChatTurn, FunctionCall, Role, limits::*, replies};
use serde_json::{Value, json};

const MODEL: &str = "<|message_model|>";
const SYSTEM: &str = "<|message_system|>";
const TEXT: &str = "<|content_text|>";
const THINKING: &str = "<|content_thinking|>";
const CALL: &str = "<|content_invoke_tool_json|>";
const END: &str = "<|end_message|>";
const EOS: &str = "<|content_model_end_sampling|>";

/// Model effort setting. String literals avoid locale and float formatting drift.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    None,
    Minimal,
    Low,
    Medium,
    #[default]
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
impl Effort {
    fn level(self) -> &'static str {
        match self {
            Self::None => "0",
            Self::Minimal => "0.1",
            Self::Low => "0.2",
            Self::Medium => "0.7",
            Self::High => "0.9",
            Self::Xhigh => "0.99",
        }
    }
}
/// Function schema, never executed by the engine.
pub struct Tool {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}
/// Text and structured events emitted by a completed model frame.
#[derive(Debug, Default)]
pub struct Reply {
    pub text: String,
    pub thinking: String,
    pub calls: Vec<FunctionCall>,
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
}
impl Writer<'_> {
    fn frame(&mut self, role: &str, name: &str, kind: &str, text: &str) -> Result<()> {
        self.ids.push(self.tok.control(role)?);
        self.ids.extend(self.tok.encode(name)?);
        self.ids.push(self.tok.control(kind)?);
        self.ids.extend(self.tok.encode(text)?);
        self.ids.push(self.tok.control(END)?);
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
            &format!("Thinking effort level: {}", level.level()),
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
        self.ids.push(self.tok.control(EOS)?);
        Ok(())
    }
}

impl Tokenizer {
    /// Encode complete turns with trusted control IDs. User text cannot inject delimiters.
    pub fn chat(&self, turns: &[ChatTurn], effort: Effort, tools: &[Tool]) -> Result<Vec<u32>> {
        let replies = replies(turns).map_err(|_| Error::Role)?;
        if turns.is_empty() || tools.len() > HTTP_TOOL_COUNT_MAX as usize {
            return Err(Error::Limit);
        }
        let mut w = Writer {
            tok: self,
            ids: vec![],
        };
        if !tools.is_empty() {
            let mut specs = Vec::new();
            for tool in tools {
                if !valid_name(&tool.name) || !tool.parameters.is_object() {
                    return Err(Error::Tool);
                }
                specs.push(json!({"type":"function","description":tool.description,
      "name":tool.name,"parameters":tool.parameters}));
            }
            w.frame(
                SYSTEM,
                "tool_declare",
                "<|content_xml|>",
                &Value::Array(specs).to_string(),
            )?;
        }
        let mut pending = true;
        for t in turns {
            if pending && t.role != Role::System {
                w.effort(effort)?;
                pending = false;
            }
            match &t.role {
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
        assert!(!w.ids.is_empty());
        assert!(w.ids.iter().all(|id| *id < self.vocab.vocab_size));
        Ok(w.ids)
    }
}

impl Reply {
    /// Split generated frames at actual control IDs. A partial tool frame is never exposed.
    pub fn parse(tok: &Tokenizer, ids: &[u32]) -> Result<Self> {
        let mut reply = Self::default();
        let (model, text, think, call, end, eos) = (
            tok.control(MODEL)?,
            tok.control(TEXT)?,
            tok.control(THINKING)?,
            tok.control(CALL)?,
            tok.control(END)?,
            tok.control(EOS)?,
        );
        for frame in ids.split_inclusive(|id| *id == end) {
            let closed = frame.last() == Some(&end);
            let mut body = frame.strip_suffix(&[end]).unwrap_or(frame);
            body = body.strip_suffix(&[eos]).unwrap_or(body);
            if body.is_empty() {
                continue;
            }
            let body = body.strip_prefix(&[model]).unwrap_or(body);
            if let Some(i) = body.iter().position(|id| *id == call) {
                if !closed || reply.calls.len() >= HTTP_TOOL_COUNT_MAX as usize {
                    return Err(Error::Tool);
                }
                let name = tok.decode(&body[..i])?;
                let content = tok.decode(&body[i + 1..])?;
                reply
                    .calls
                    .push(parse_call(&name, &content, reply.calls.len())?);
            } else if let Some(trace) = body.strip_prefix(&[think]) {
                reply.thinking.push_str(&tok.decode(trace)?);
            } else {
                reply
                    .text
                    .push_str(&tok.decode(body.strip_prefix(&[text]).unwrap_or(body))?);
            }
        }
        assert!(reply.calls.len() <= ids.len());
        assert!(reply.calls.len() <= HTTP_TOOL_COUNT_MAX as usize);
        Ok(reply)
    }
}
fn parse_call(name: &str, content: &str, index: usize) -> Result<FunctionCall> {
    let v: Value = serde_json::from_str(content).map_err(|_| Error::Tool)?;
    if !valid_name(name) || v["name"].as_str() != Some(name) || !v["args"].is_object() {
        return Err(Error::Tool);
    }
    assert!(!name.is_empty());
    assert!(v["args"].is_object());
    Ok(FunctionCall {
        id: format!("call_{index}"),
        name: name.into(),
        arguments: v["args"].to_string(),
    })
}
