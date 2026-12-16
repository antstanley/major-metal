//! Boundary validation. No model or memory admission happens during JSON parsing.
use crate::{
    admission::Lease,
    http::{Failure, Http, Server},
};
use major_metal_core::{limits::*, *};
use major_metal_runtime::{ActiveSet, SamplingParams};
use major_metal_text::{Effort, Tokenizer, Tool};
use serde_json::{Value, json};
use std::collections::HashSet;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Chat,
    Completion,
    Native,
}
pub struct PreparedJob {
    kind: Kind,
    stream: bool,
    mounted: bool,
    query: String,
    prompt: Vec<u32>,
    sampling: SamplingParams,
    requested_max: Option<u64>,
    tools: Vec<Tool>,
}
pub struct Job {
    pub kind: Kind,
    pub stream: bool,
    pub mounted: bool,
    pub active: Option<ActiveSet>,
    pub prompt: Vec<u32>,
    pub sampling: SamplingParams,
    pub max: Tokens,
    pub tools: Vec<Tool>,
    pub prefix: Tokens,
}
fn fields(v: &Value, allowed: &[&str]) -> Http<()> {
    let m = v.as_object().ok_or(Failure::Bad)?;
    if m.keys().any(|k| !allowed.contains(&k.as_str())) {
        return Err(Failure::Bad);
    }
    assert!(v.is_object());
    assert!(m.len() <= allowed.len());
    Ok(())
}
fn nonempty(v: &Value) -> Http<&str> {
    v.as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or(Failure::Bad)
}
fn group<'a>(v: &'a Value, key: &str) -> Http<&'a [Value]> {
    let Some(xs) = v.get(key) else { return Ok(&[]) };
    let values = xs.as_array().ok_or(Failure::Bad)?;
    if values.is_empty() || values.len() > HTTP_TOOL_COUNT_MAX as usize {
        return Err(Failure::Bad);
    }
    Ok(values)
}
fn function(v: &Value, call: bool) -> Http<&Value> {
    if v["type"] != "function" {
        return Err(Failure::Bad);
    }
    let f = &v["function"];
    if call {
        fields(v, &["type", "id", "function"])?;
        fields(f, &["name", "arguments"])?;
    } else {
        fields(v, &["type", "function"])?;
        fields(f, &["name", "description", "parameters"])?;
    }
    let name = nonempty(&f["name"])?;
    if name.contains("<|") || name.chars().any(char::is_control) {
        return Err(Failure::Bad);
    }
    Ok(f)
}
fn tools(v: &Value) -> Http<Vec<Tool>> {
    let mut names = HashSet::new();
    let mut out = Vec::new();
    for entry in group(v, "tools")? {
        let f = function(entry, false)?;
        let name = nonempty(&f["name"])?;
        let parameters = f.get("parameters").cloned().unwrap_or_else(|| json!({}));
        if !names.insert(name) || !parameters.is_object() {
            return Err(Failure::Bad);
        }
        let description = match f.get("description") {
            None => "",
            Some(d) => d.as_str().ok_or(Failure::Bad)?,
        };
        out.push(Tool {
            name: name.into(),
            description: description.into(),
            parameters,
        })
    }
    Ok(out)
}
fn message(v: &Value) -> Http<ChatTurn> {
    fields(v, &["role", "content", "tool_calls", "tool_call_id"])?;
    let role = nonempty(&v["role"])?;
    if (role == "tool") != v.get("tool_call_id").is_some()
        || (role != "assistant" && v.get("tool_calls").is_some())
    {
        return Err(Failure::Bad);
    }
    let mut calls = Vec::new();
    for call in group(v, "tool_calls")? {
        let f = function(call, true)?;
        let args = f["arguments"].as_str().ok_or(Failure::Bad)?;
        // The outer JSON charge treats arguments as a single string.
        // Their nested DOM is reserved in prepare before decoding here.
        if !serde_json::from_str::<Value>(args).is_ok_and(|a| a.is_object()) {
            return Err(Failure::Bad);
        }
        calls.push(FunctionCall {
            id: nonempty(&call["id"])?.into(),
            name: nonempty(&f["name"])?.into(),
            arguments: args.into(),
        })
    }
    let content = match &v["content"] {
        Value::String(s) => s.clone(),
        Value::Null if !calls.is_empty() => String::new(),
        _ => return Err(Failure::Bad),
    };
    let role = match role {
        "system" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant {
            thinking: None,
            tool_calls: calls,
        },
        "tool" => Role::Tool {
            tool_call_id: nonempty(&v["tool_call_id"])?.into(),
        },
        _ => return Err(Failure::Bad),
    };
    Ok(ChatTurn { role, content })
}
/// Count structure before building the DOM. The JSON decoder separately validates grammar.
pub fn json_cost(body: &[u8]) -> Http<u64> {
    let (mut level, mut quoted, mut escape, mut nodes) = (0u32, false, false, 1u64);
    for &c in body {
        if escape {
            escape = false;
            continue;
        }
        if quoted && c == b'\\' {
            escape = true;
            continue;
        }
        if c == b'"' {
            quoted = !quoted;
            continue;
        }
        if quoted {
            continue;
        }
        match c {
            b'[' | b'{' => {
                level += 1;
                nodes += 1
            }
            b']' | b'}' => level = level.checked_sub(1).ok_or(Failure::Bad)?,
            b',' | b':' => nodes += 1,
            _ => {}
        }
        if level > HTTP_JSON_DEPTH_MAX {
            return Err(Failure::Bad);
        }
    }
    if level != 0 || quoted {
        return Err(Failure::Bad);
    }
    assert!(nodes >= 1);
    assert!(!escape);
    Ok(nodes * 384 + body.len() as u64 * 12)
}
fn flag(v: &Value, key: &str, default: bool) -> Http<bool> {
    match v.get(key) {
        Some(x) => x.as_bool().ok_or(Failure::Bad),
        None => Ok(default),
    }
}
fn parse_number(key: &str, v: &Value) -> Http<f32> {
    let n = v.as_f64().ok_or(Failure::Bad)?;
    if n < 0.0 || n > f64::from(f32::MAX) || key == "top_p" && n > 1.0 {
        return Err(Failure::Bad);
    }
    let value = n.to_string().parse::<f32>().map_err(|_| Failure::Bad)?;
    if value == 0.0 && n != 0.0 {
        return Err(Failure::Bad);
    }
    Ok(value)
}
fn sampling(v: &Value, kind: Kind, model: &str) -> Http<SamplingParams> {
    match kind {
        Kind::Native => {
            fields(
                v,
                &[
                    "prompt",
                    "max_tokens",
                    "temperature",
                    "top_p",
                    "top_k",
                    "effort",
                    "use_prefix",
                    "stream",
                ],
            )?;
            let _ = flag(v, "stream", false)?;
            if !v["max_tokens"].is_u64() || !v["temperature"].is_number() {
                return Err(Failure::Bad);
            }
        }
        Kind::Chat => fields(
            v,
            &[
                "model",
                "messages",
                "max_tokens",
                "temperature",
                "top_p",
                "stream",
                "tools",
            ],
        )?,
        Kind::Completion => fields(
            v,
            &[
                "model",
                "prompt",
                "max_tokens",
                "temperature",
                "top_p",
                "stream",
            ],
        )?,
    }
    if kind != Kind::Native && nonempty(&v["model"])? != model {
        return Err(Failure::Model);
    }
    let number = |k: &str| match v.get(k) {
        None => Ok(1f32),
        Some(x) => parse_number(k, x),
    };
    let top_k = match v.get("top_k") {
        Some(x) => u32::try_from(x.as_u64().ok_or(Failure::Bad)?).map_err(|_| Failure::Bad)?,
        None => 0,
    };
    let params = SamplingParams {
        temperature: number("temperature")?,
        top_p: number("top_p")?,
        top_k,
        seed: SystemIds.entropy(),
        ..Default::default()
    };
    params.validate().map_err(|_| Failure::Bad)?;
    Ok(params)
}
fn tokenize_input(
    v: &Value,
    kind: Kind,
    tok: &Tokenizer,
    tools: &[Tool],
    max_ctx: usize,
) -> Http<(Vec<u32>, String)> {
    if kind != Kind::Chat {
        let prompt = nonempty(&v["prompt"])?;
        if kind == Kind::Completion {
            return Ok((
                tok.encode_bounded(prompt, max_ctx)
                    .map_err(|_| Failure::Bad)?,
                prompt.into(),
            ));
        }
        let level = match v.get("effort") {
            Some(x) => nonempty(x)?.parse().map_err(|_| Failure::Bad)?,
            None => Effort::default(),
        };
        let turn = ChatTurn {
            role: Role::User,
            content: prompt.into(),
        };
        return Ok((
            tok.chat_bounded(&[turn], level, tools, max_ctx)
                .map_err(|_| Failure::Bad)?,
            prompt.into(),
        ));
    }
    let msgs = v["messages"].as_array().ok_or(Failure::Bad)?;
    if msgs.is_empty() {
        return Err(Failure::Bad);
    }
    let turns = msgs.iter().map(message).collect::<Http<Vec<_>>>()?;
    let query = turns
        .iter()
        .rev()
        .find(|t| t.role == Role::User)
        .unwrap_or(&turns[0])
        .content
        .clone();
    let tokens = tok
        .chat_bounded(&turns, Effort::default(), tools, max_ctx)
        .map_err(|_| Failure::Bad)?;
    Ok((tokens, query))
}
fn argument_cost(v: &Value) -> Http<u64> {
    let mut total = 0u64;
    for message in v["messages"].as_array().into_iter().flatten() {
        for call in group(message, "tool_calls")? {
            let raw = call["function"]["arguments"].as_str().ok_or(Failure::Bad)?;
            total = total
                .checked_add(json_cost(raw.as_bytes())?)
                .ok_or(Failure::Capacity)?;
        }
    }
    Ok(total)
}
pub fn prepare(s: &Server, kind: Kind, body: &[u8], lease: &mut Lease) -> Http<PreparedJob> {
    s.gate.check_ready()?;
    let parse_cost = json_cost(body)?;
    lease.charge(parse_cost)?;
    let v: Value = serde_json::from_slice(body).map_err(|_| Failure::Bad)?;
    let sampling = sampling(&v, kind, &s.model)?;
    let stream = flag(&v, "stream", false)?;
    let mounted = flag(&v, "use_prefix", true)?;
    if mounted && s.pool.is_none() && s.app.mount.is_none() && v.get("use_prefix").is_some() {
        return Err(Failure::Bad);
    }
    let mut temp_cost = parse_cost;
    if kind == Kind::Chat {
        let arg_cost = argument_cost(&v)?;
        lease.charge(arg_cost)?;
        temp_cost = temp_cost.checked_add(arg_cost).ok_or(Failure::Capacity)?;
    }
    let tools = tools(&v)?;
    let max_ctx =
        usize::try_from(s.app.config.max_context_tokens.0).map_err(|_| Failure::Internal)?;
    let (prompt, mut query) = tokenize_input(&v, kind, &s.app.tokenizer, &tools, max_ctx)?;
    let requested_max = match v.get("max_tokens") {
        None => None,
        Some(x) => Some(
            x.as_u64()
                .filter(|n| (1..=GENERATE_MAX_TOKENS_CAP).contains(n))
                .ok_or(Failure::Bad)?,
        ),
    };
    drop(v);
    lease.release(temp_cost);

    let n = prompt.len() as u64;
    if prompt.is_empty() {
        return Err(Failure::Bad);
    }
    let mut remaining = s
        .app
        .config
        .max_context_tokens
        .0
        .checked_sub(n)
        .ok_or(Failure::Bad)?;
    if mounted && let Some(pool) = &s.pool {
        let pool_rem = pool
            .config
            .max_active_tokens
            .0
            .checked_sub(n)
            .ok_or(Failure::Bad)?;
        remaining = remaining.min(pool_rem);
    } else {
        query.clear();
        query.shrink_to_fit();
        if mounted && let Some(mount) = &s.app.mount {
            remaining = remaining
                .checked_sub(mount.prefix_tokens.0)
                .ok_or(Failure::Bad)?;
        }
    }
    let min_needed = requested_max.unwrap_or(1);
    if min_needed == 0 || min_needed > remaining {
        return Err(Failure::Bad);
    }
    let query_bytes = query.len() as u64;
    lease.charge(8 * n + query_bytes)?;
    assert!(n > 0);
    assert!(min_needed <= remaining);
    Ok(PreparedJob {
        kind,
        stream,
        mounted,
        query,
        prompt,
        sampling,
        requested_max,
        tools,
    })
}
pub fn finalize(s: &Server, job: PreparedJob, lease: &mut Lease) -> Http<Job> {
    let n = job.prompt.len() as u64;
    let requested = Tokens(n + job.requested_max.unwrap_or(1));
    let mut remaining = s
        .app
        .config
        .max_context_tokens
        .0
        .checked_sub(n)
        .ok_or(Failure::Bad)?;
    let mut prefix = Tokens(0);
    let mut active = None;
    if job.mounted
        && let Some(pool) = &s.pool
    {
        let query_bytes = job.query.len() as u64;
        let selected = pool.select(&job.query, requested).map_err(Failure::runtime);
        drop(job.query);
        lease.release(query_bytes);
        let set = selected?;
        prefix = set.prefix_tokens();
        let pool_rem = pool
            .config
            .max_active_tokens
            .0
            .checked_sub(n.checked_add(prefix.0).ok_or(Failure::Bad)?)
            .ok_or(Failure::Bad)?;
        remaining = remaining.min(pool_rem);
        active = Some(set);
    } else if job.mounted
        && let Some(mount) = &s.app.mount
    {
        prefix = mount.prefix_tokens;
        remaining = remaining.checked_sub(prefix.0).ok_or(Failure::Bad)?;
    }
    let max = Tokens(
        job.requested_max
            .unwrap_or(remaining.min(GENERATE_MAX_TOKENS_CAP)),
    );
    if max.0 == 0 || max.0 > remaining || job.prompt.is_empty() {
        return Err(Failure::Bad);
    }
    lease.charge(8 * max.0)?;
    assert!(max.0 <= remaining);
    assert!(n > 0);
    Ok(Job {
        kind: job.kind,
        stream: job.stream,
        mounted: job.mounted,
        active,
        prompt: job.prompt,
        sampling: job.sampling,
        max,
        tools: job.tools,
        prefix,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn test_tokenizer() -> Tokenizer {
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
            "<|message_model|>",
            "<|message_system|>",
            "<|message_user|>",
            "<|message_tool|>",
            "<|content_text|>",
            "<|content_thinking|>",
            "<|content_invoke_tool_json|>",
            "<|content_xml|>",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
        ];
        for c in controls {
            tokens.push(c.to_string());
        }
        Tokenizer::from_gguf(&TokenizerData {
            tokens: tokens.iter().map(String::as_str).collect(),
            merges: vec![],
            vocab: TokenizerVocab {
                id: TokenizerId::generate(&SystemIds),
                vocab_size: u32::try_from(tokens.len()).unwrap(),
                merge_count: 0,
                bos_token_id: 256,
                eos_token_id: 266,
                eot_token_id: 265,
                think_start_token_id: 262,
                think_end_token_id: 265,
            },
        })
        .unwrap()
    }
    #[test]
    fn json_and_sampling() {
        for n in [63, 64, 65] {
            let raw = format!(r#"{}"[]\"[]"{}"#, "[".repeat(n), "]".repeat(n));
            assert_eq!(json_cost(raw.as_bytes()).is_ok(), n <= 64);
        }
        let ok = json!({"model":"m","messages":[]});
        let p = sampling(&ok, Kind::Chat, "m").unwrap();
        assert_eq!(p.temperature, 1.);
        assert_eq!(p.top_p, 1.);
        assert!(sampling(&ok, Kind::Chat, "other").is_err());
        let native_stream = json!({"prompt":"x","max_tokens":1,"temperature":0,"stream":true});
        assert!(sampling(&native_stream, Kind::Native, "m").is_ok());
        for v in [
            json!({"prompt":"x"}),
            json!({"prompt":"x","max_tokens":1,"temperature":0,"stream":"yes"}),
            json!({"prompt":"x","top_k":1025,"max_tokens":1,"temperature":1}),
            json!({"prompt":"x","max_tokens":1,"temperature":0,"top_p":1.00000001}),
        ] {
            assert!(sampling(&v, Kind::Native, "m").is_err());
        }
    }
    #[test]
    fn sampling_uses_fresh_entropy_seeds() {
        let req = json!({"model":"m","messages":[]});
        let seeds: HashSet<u64> = (0..8)
            .map(|_| sampling(&req, Kind::Chat, "m").unwrap().seed)
            .collect();
        assert!(seeds.len() > 1, "expected fresh seeds, got {seeds:?}");
    }
    #[test]
    fn max_context_bounds_tokenization() {
        let tok = test_tokenizer();
        let long = "a".repeat(256);
        let comp = json!({"model":"m","prompt":long});
        assert!(tokenize_input(&comp, Kind::Completion, &tok, &[], 256).is_ok());
        assert_eq!(
            tokenize_input(&comp, Kind::Completion, &tok, &[], 32),
            Err(Failure::Bad)
        );
        let chat = json!({"model":"m","messages":[{"role":"user","content":"hello world"}]});
        let full = tokenize_input(&chat, Kind::Chat, &tok, &[], 512)
            .unwrap()
            .0
            .len();
        assert!(tokenize_input(&chat, Kind::Chat, &tok, &[], full).is_ok());
        assert_eq!(
            tokenize_input(&chat, Kind::Chat, &tok, &[], full - 1),
            Err(Failure::Bad)
        );
    }
    #[test]
    fn strict_tools() {
        let call = json!({"type":"function","id":"a","function":{"name":"add","arguments":"{}"}});
        let cost = argument_cost(&json!({"messages":[{"tool_calls":[call]}]})).unwrap();
        assert_eq!(cost, json_cost(b"{}").unwrap());
        let answer =
            message(&json!({"role":"assistant","tool_calls":[call],"content":null})).unwrap();
        let tool = message(&json!({"role":"tool","tool_call_id":"a","content":"ok"})).unwrap();
        assert!(replies(&[answer, tool.clone()]).is_ok());
        assert!(replies(&[tool]).is_err());
        for v in [
            json!({"role":"assistant","content":null}),
            json!({"role":"tool","content":"x"}),
            json!({"role":"user","content":[]}),
            json!({"role":"tool","content":"ok","tool_calls":[call],"tool_call_id":"a"}),
            json!({"role":"user","content":"hi","extra":true}),
        ] {
            assert!(message(&v).is_err());
        }
        let t = json!({"type":"function","function":{"name":"add"}});
        assert_eq!(tools(&json!({"tools":[t]})).unwrap().len(), 1);
        assert!(tools(&json!({"tools":[t,t]})).is_err());
    }
}
