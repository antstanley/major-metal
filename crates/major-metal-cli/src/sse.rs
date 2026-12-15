use crate::{
    admission::{Lease, POLL},
    handlers::{Job, Kind},
    http::{Failure, Http, Responder, Server},
};
use major_metal_core::{limits::*, *};
use major_metal_runtime::{ActiveSet, Generation, Request};
use major_metal_text::{FrameDecoder, FrameDelta, Reply, Tokenizer, Tool, Utf8Stream};
use serde_json::{Value, json};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError, SyncSender},
    },
    time::Instant,
};

const CHARGE_BATCH_BYTES: u64 = 4096;

struct Response {
    kind: Kind,
    id: String,
    model: String,
    created: u64,
}
impl Response {
    fn new(kind: Kind, model: &str) -> Self {
        let id = if kind == Kind::Chat {
            ChatId::generate(&SystemIds).to_string()
        } else {
            GenerationId::generate(&SystemIds).to_string()
        };
        Self {
            id,
            model: model.into(),
            kind,
            created: SystemIds.unix_ms() / 1000,
        }
    }
    fn versioned(&self, delta: Value, reason: Option<&str>, stream: bool) -> Value {
        let (object, choice) = if self.kind == Kind::Chat {
            let mut c = json!({"index":0,"finish_reason":reason});
            c[if stream { "delta" } else { "message" }] = delta;
            (
                if stream {
                    "chat.completion.chunk"
                } else {
                    "chat.completion"
                },
                c,
            )
        } else {
            (
                "text_completion",
                json!({"index":0,"text":delta,"logprobs":null,"finish_reason":reason}),
            )
        };
        json!({"id":self.id,"object":object,"model":self.model,"created":self.created,
      "choices":[choice]})
    }
    fn tool_calls(&self, j: &Job, reply: &Reply) -> Http<Vec<Value>> {
        let mut calls = Vec::with_capacity(reply.calls.len());
        for call in &reply.calls {
            if !j.tools.iter().any(|t| t.name == call.name) {
                return Err(Failure::Internal);
            }
            calls.push(json!({
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.arguments,
                }
            }));
        }
        Ok(calls)
    }
    fn terminal(&self, client: &mut impl Responder, calls: Vec<Value>, reason: &str) -> Http<()> {
        for (i, mut call) in calls.into_iter().enumerate() {
            call["index"] = json!(i);
            let arguments = call["function"]["arguments"].take();
            call["function"]["arguments"] = json!("");
            client.send_event(&self.versioned(json!({"tool_calls":[call]}), None, true))?;
            let delta = json!({"tool_calls":[{"index":i,"function":{"arguments":arguments}}]});
            client.send_event(&self.versioned(delta, None, true))?;
        }
        let last = if self.kind == Kind::Chat {
            json!({})
        } else {
            json!("")
        };
        client.send_event(&self.versioned(last, Some(reason), true))?;
        client.send_sse_raw(b"data: [DONE]\n\n")?;
        client.finish_sse()
    }
}

enum Event {
    Token(u32),
    End(Http<Generation>),
}
fn produce(
    s: &Server,
    j: &Job,
    active: Option<ActiveSet>,
    tx: &SyncSender<Event>,
    cancel: &AtomicBool,
) -> Http<Generation> {
    let mut lane = s
        .app
        .request_lane(j.mounted, active)
        .map_err(|_| Failure::Capacity)?;
    let r = Request {
        prompt: &j.prompt,
        max_tokens: j.max,
        sampling: j.sampling,
        stops: &s.app.stops(),
    };
    let g = lane
        .generate(r, |id| {
            !cancel.load(Ordering::Acquire) && id.is_none_or(|v| tx.send(Event::Token(v)).is_ok())
        })
        .map_err(Failure::runtime)?;
    if let Some(stats) = lane.slab_stats().map_err(Failure::runtime)? {
        eprintln!(
            "{}",
            json!({"event":"slab","decode_slab_hits":stats.decode_slab_hits,
      "decode_slab_misses":stats.decode_slab_misses,"decode_hit_ratio":stats.decode_hit_ratio,
      "prefill_hit_ratio":stats.prefill_hit_ratio,
        "fault_bytes_per_token":stats.fault_bytes_per_token.0,
      "active_kv_and_index_bytes":stats.active_kv_and_index_bytes.0,
      "nvme_cache_misses":stats.nvme_cache_misses})
        );
    }
    Ok(g)
}

enum Decoder {
    ChatStream(Box<FrameDecoder>),
    CompletionStream(Utf8Stream),
    NativeStream(Box<FrameDecoder>),
    Buffered(Vec<u32>),
}

#[derive(Debug, PartialEq, Eq)]
enum StreamDelta {
    ChatText(String),
    CompletionText(String),
    NativeText(String),
    NativeThinking(String),
}

/// Streaming responses decode incrementally via `FrameDecoder` / `Utf8Stream`, while
/// non-streaming responses buffer raw token IDs to avoid redundant UTF-8 work.
struct Output {
    decoder: Decoder,
    bytes: u64,
    pending_charge: u64,
}
impl Output {
    fn new(kind: Kind, stream: bool, tok: &Tokenizer, id: &str) -> Http<Self> {
        let decoder = match (kind, stream) {
            (Kind::Chat, true) => {
                let dec = FrameDecoder::new(tok, id, true).map_err(|_| Failure::Internal)?;
                Decoder::ChatStream(Box::new(dec))
            }
            (Kind::Completion, true) => Decoder::CompletionStream(Utf8Stream::new()),
            (Kind::Native, true) => {
                let dec = FrameDecoder::new(tok, id, true).map_err(|_| Failure::Internal)?;
                Decoder::NativeStream(Box::new(dec))
            }
            _ => Decoder::Buffered(Vec::new()),
        };
        Ok(Self {
            decoder,
            bytes: 0,
            pending_charge: 0,
        })
    }
    fn push(
        &mut self,
        tok: &Tokenizer,
        tools: &[Tool],
        id: u32,
        lease: &mut Lease,
    ) -> Http<Option<StreamDelta>> {
        let piece = tok.piece(id).map_err(|_| Failure::Internal)?;
        let piece_len = piece.len() as u64;
        self.bytes = self.bytes.checked_add(piece_len).ok_or(Failure::Internal)?;
        if self.bytes > HTTP_OUTPUT_BYTES_MAX {
            return Err(Failure::Internal);
        }
        self.pending_charge = self
            .pending_charge
            .checked_add(12 * piece_len)
            .ok_or(Failure::Internal)?;
        if self.pending_charge >= CHARGE_BATCH_BYTES {
            let amount = self.pending_charge;
            lease.charge(amount)?;
            self.pending_charge = 0;
        }
        match &mut self.decoder {
            Decoder::ChatStream(dec) => match dec.push(tok, id).map_err(|_| Failure::Internal)? {
                FrameDelta::Text(text) => Ok(Some(StreamDelta::ChatText(text))),
                FrameDelta::ToolCall(call) => {
                    if !tools.iter().any(|t| t.name == call.name) {
                        return Err(Failure::Internal);
                    }
                    Ok(None)
                }
                FrameDelta::None | FrameDelta::Thinking(_) => Ok(None),
            },
            Decoder::CompletionStream(utf8) => {
                let text = utf8.push(piece);
                Ok((!text.is_empty()).then_some(StreamDelta::CompletionText(text)))
            }
            Decoder::NativeStream(dec) => {
                match dec.push(tok, id).map_err(|_| Failure::Internal)? {
                    FrameDelta::Text(text) => Ok(Some(StreamDelta::NativeText(text))),
                    FrameDelta::Thinking(think) => Ok(Some(StreamDelta::NativeThinking(think))),
                    FrameDelta::ToolCall(_) => Err(Failure::Internal),
                    FrameDelta::None => Ok(None),
                }
            }
            Decoder::Buffered(ids) => {
                ids.push(id);
                Ok(None)
            }
        }
    }
    fn flush_charge(&mut self, lease: &mut Lease) -> Http<()> {
        if self.pending_charge > 0 {
            let amount = self.pending_charge;
            lease.charge(amount)?;
            self.pending_charge = 0;
        }
        Ok(())
    }
    fn finish(
        self,
        response: &Response,
        client: &mut impl Responder,
        tok: &Tokenizer,
        j: &Job,
        g: Generation,
    ) -> Http<()> {
        let mut reason = if g.stopped { "stop" } else { "length" };
        match self.decoder {
            Decoder::CompletionStream(mut utf8) => {
                let tail = utf8.finish();
                if !tail.is_empty() {
                    client.send_event(&response.versioned(json!(tail), None, true))?;
                }
                response.terminal(client, vec![], reason)
            }
            Decoder::ChatStream(dec) => {
                let (reply, tail) = dec.finish(tok).map_err(|_| Failure::Internal)?;
                if let FrameDelta::Text(text) = tail {
                    client.send_event(&response.versioned(json!({"content": text}), None, true))?;
                }
                let calls = response.tool_calls(j, &reply)?;
                if !calls.is_empty() {
                    reason = "tool_calls";
                }
                response.terminal(client, calls, reason)
            }
            Decoder::NativeStream(dec) => {
                let (reply, tail) = dec.finish(tok).map_err(|_| Failure::Internal)?;
                match tail {
                    FrameDelta::Text(text) => {
                        client.send_event(&json!({"id": response.id, "text": text}))?;
                    }
                    FrameDelta::Thinking(think) => {
                        client.send_event(&json!({"id": response.id, "thinking": think}))?;
                    }
                    FrameDelta::ToolCall(_) => return Err(Failure::Internal),
                    FrameDelta::None => {}
                }
                if !reply.calls.is_empty() {
                    return Err(Failure::Internal);
                }
                let summary = json!({
                    "id": response.id,
                    "finish_reason": reason,
                    "prompt_tokens": g.prefill.prompt_tokens.0 + j.prefix.0,
                    "completion_tokens": g.decode.generated_tokens.0,
                    "prefill_ms": g.prefill.prefill_ms.0,
                    "decode_tok_s": g.decode.decode_tok_s
                });
                client.send_event(&summary)?;
                client.send_sse_raw(b"data: [DONE]\n\n")?;
                client.finish_sse()
            }
            Decoder::Buffered(ids) => {
                if j.kind == Kind::Completion {
                    let text = tok.decode_lossy(&ids).map_err(|_| Failure::Internal)?;
                    return client.send_json(
                        200,
                        "OK",
                        &response.versioned(json!(text), Some(reason), false),
                    );
                }
                let reply = Reply::parse_lossy(tok, &ids, &response.id, !g.stopped)
                    .map_err(|_| Failure::Internal)?;
                if j.kind == Kind::Native {
                    if !reply.calls.is_empty() {
                        return Err(Failure::Internal);
                    }
                    let v = json!({"id":response.id,"text":reply.text,"thinking":reply.thinking,
                      "prompt_tokens":g.prefill.prompt_tokens.0+j.prefix.0,
                      "completion_tokens":g.decode.generated_tokens.0,"prefill_ms":g.prefill.prefill_ms.0,
                      "decode_tok_s":g.decode.decode_tok_s});
                    return client.send_json(200, "OK", &v);
                }
                let calls = response.tool_calls(j, &reply)?;
                if !calls.is_empty() {
                    reason = "tool_calls";
                }
                let mut message = json!({"role":"assistant","content":reply.text});
                if !calls.is_empty() {
                    message["tool_calls"] = Value::Array(calls);
                }
                client.send_json(200, "OK", &response.versioned(message, Some(reason), false))
            }
        }
    }
}
fn emit_delta(client: &mut impl Responder, response: &Response, delta: StreamDelta) -> Http<()> {
    let payload = match delta {
        StreamDelta::ChatText(text) => response.versioned(json!({"content": text}), None, true),
        StreamDelta::CompletionText(text) => response.versioned(json!(text), None, true),
        StreamDelta::NativeText(text) => json!({"id": response.id, "text": text}),
        StreamDelta::NativeThinking(think) => json!({"id": response.id, "thinking": think}),
    };
    client.send_event(&payload)
}
fn consume(
    client: &mut impl Responder,
    s: &Server,
    j: &Job,
    rx: mpsc::Receiver<Event>,
    lease: &mut Lease,
) -> Http<()> {
    let tok = &s.app.tokenizer;
    let response = Response::new(j.kind, &s.model);
    let mut out = Output::new(j.kind, j.stream, tok, &response.id)?;
    if j.stream {
        client.begin_sse()?;
        if j.kind == Kind::Chat {
            client.send_event(&response.versioned(json!({"role":"assistant"}), None, true))?
        }
    }
    let mut last_write = Instant::now();
    let mut last_liveness = Instant::now();
    loop {
        let mut wrote = false;
        match rx.recv_timeout(POLL) {
            Ok(Event::Token(id)) => {
                if let Some(delta) = out.push(tok, &j.tools, id, lease)? {
                    emit_delta(client, &response, delta)?;
                    wrote = true;
                    last_write = Instant::now();
                }
            }
            Ok(Event::End(result)) => {
                let g = result?;
                out.flush_charge(lease)?;
                return out.finish(&response, client, tok, j, g);
            }
            Err(RecvTimeoutError::Disconnected) => return Err(Failure::Internal),
            Err(RecvTimeoutError::Timeout) => {
                if !client.connected() {
                    return Err(Failure::Disconnected);
                }
                last_liveness = Instant::now();
            }
        }
        if !wrote && last_liveness.elapsed() >= POLL {
            if !client.connected() {
                return Err(Failure::Disconnected);
            }
            last_liveness = Instant::now();
        }
        if j.stream && last_write.elapsed().as_millis() >= u128::from(HTTP_SSE_KEEPALIVE_MS) {
            client.send_sse_raw(b": keep-alive\n\n")?;
            last_write = Instant::now();
        }
    }
}
pub fn respond(client: &mut impl Responder, s: &Server, mut j: Job, lease: &mut Lease) -> Http<()> {
    const OUTPUT_QUEUE_TOKENS: usize = 8;
    let cancel = AtomicBool::new(false);
    let active = j.active.take();
    let (tx, rx) = mpsc::sync_channel(OUTPUT_QUEUE_TOKENS);
    let job = &j;
    let stopped = &cancel;
    std::thread::scope(|scope| {
        let worker = scope.spawn(move || {
            let result = produce(s, job, active, &tx, stopped);
            if tx.send(Event::End(result)).is_err() {
                stopped.store(true, Ordering::Release)
            }
        });
        let result = consume(client, s, job, rx, lease);
        cancel.store(true, Ordering::Release);
        worker.join().map_err(|_| Failure::Internal)?;
        result
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{admission::Gate, http::Client};
    use major_metal_core::ports::MemoryPressureState as Pressure;
    use major_metal_runtime::{DecodeStepStats, PrefillStats, SamplingParams};
    use major_metal_text::Tool;
    use std::{
        io::Read,
        net::{TcpListener, TcpStream},
    };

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
        for c in [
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
        ] {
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

    fn socket_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let reader = TcpStream::connect(addr).unwrap();
        let (writer, _) = listener.accept().unwrap();
        (writer, reader)
    }

    fn dummy_generation(stopped: bool) -> Generation {
        Generation {
            prefill: PrefillStats {
                prompt_tokens: Tokens(1),
                chunk_tokens: Tokens(32),
                prefill_ms: Milliseconds(1.0),
                prefill_tok_s: 1000.0,
            },
            decode: DecodeStepStats::measured(Tokens(1), 1, Milliseconds(1.0)).unwrap(),
            stopped,
        }
    }

    #[test]
    fn terminal_tool_call_delta_includes_empty_arguments_string() {
        let (writer, mut reader) = socket_pair();
        let mut client = Client::new(writer);
        let response = Response {
            kind: Kind::Chat,
            id: "chat_1".into(),
            model: "m".into(),
            created: 1,
        };
        let call = json!({
            "id": "call_chat_1_0",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{\"q\":1}"}
        });
        response
            .terminal(&mut client, vec![call], "tool_calls")
            .unwrap();
        drop(client);
        let mut raw = String::new();
        reader.read_to_string(&mut raw).unwrap();
        let events: Vec<Value> = raw
            .lines()
            .filter_map(|l| l.strip_prefix("data: {"))
            .map(|body| serde_json::from_str(&format!("{{{body}")).unwrap())
            .collect();
        assert_eq!(events.len(), 3);
        assert_eq!(
            events[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"],
            ""
        );
        assert_eq!(
            events[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"],
            "{\"q\":1}"
        );
        assert_eq!(events[2]["choices"][0]["finish_reason"], "tool_calls");
        assert!(raw.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn streaming_chat_survives_max_tokens_truncation_mid_utf8_and_tool_call() {
        let tok = test_tokenizer();
        let gate = std::sync::Arc::new(Gate::new(1));
        gate.update(Pressure::Normal, true);
        let mut lease = gate.lease();
        lease.admit(|| true).unwrap();

        let (writer, mut reader) = socket_pair();
        let mut client = Client::new(writer);
        let response = Response {
            kind: Kind::Chat,
            id: "chat_trunc".into(),
            model: "m".into(),
            created: 1,
        };
        let mut out = Output::new(Kind::Chat, true, &tok, &response.id).unwrap();
        let model = tok.control("<|message_model|>").unwrap();
        let think = tok.control("<|content_thinking|>").unwrap();
        let text = tok.control("<|content_text|>").unwrap();
        let call = tok.control("<|content_invoke_tool_json|>").unwrap();
        let end = tok.control("<|end_message|>").unwrap();
        let crab = "🦀".as_bytes();
        // Thinking (hidden), then visible text ending in half a 4-byte emoji, then truncated tool call.
        let mut ids = vec![model, think];
        ids.extend(tok.encode("secret").unwrap());
        ids.push(end);
        ids.extend([model, text]);
        ids.extend(tok.encode("hi").unwrap());
        ids.extend([u32::from(crab[0]), u32::from(crab[1])]);
        ids.extend([model]);
        ids.extend(tok.encode("add").unwrap());
        ids.push(call);
        ids.extend(tok.encode("{\"name\":\"add\",\"args\":{").unwrap());

        let mut streamed = String::new();
        let tools = vec![Tool {
            name: "add".into(),
            description: String::new(),
            parameters: json!({}),
        }];
        for id in ids {
            if let Some(StreamDelta::ChatText(chunk)) =
                out.push(&tok, &tools, id, &mut lease).unwrap()
            {
                streamed.push_str(&chunk);
            }
        }
        assert_eq!(streamed, "hi\u{FFFD}");
        out.flush_charge(&mut lease).unwrap();
        let job = Job {
            kind: Kind::Chat,
            stream: true,
            mounted: false,
            active: None,
            prompt: vec![1],
            sampling: SamplingParams::default(),
            max: Tokens(32),
            tools,
            prefix: Tokens(0),
        };
        out.finish(&response, &mut client, &tok, &job, dummy_generation(false))
            .unwrap();
        drop(client);
        let mut raw = String::new();
        reader.read_to_string(&mut raw).unwrap();
        assert!(raw.contains("\"finish_reason\":\"length\""), "{raw}");
        assert!(raw.ends_with("data: [DONE]\n\n"), "{raw}");
        assert!(!raw.contains("secret"), "{raw}");
    }

    #[test]
    fn streaming_chat_rejects_undeclared_tool_call_immediately() {
        let tok = test_tokenizer();
        let gate = std::sync::Arc::new(Gate::new(1));
        gate.update(Pressure::Normal, true);
        let mut lease = gate.lease();
        lease.admit(|| true).unwrap();

        let mut out = Output::new(Kind::Chat, true, &tok, "chat_bad_tool").unwrap();
        let model = tok.control("<|message_model|>").unwrap();
        let call = tok.control("<|content_invoke_tool_json|>").unwrap();
        let end = tok.control("<|end_message|>").unwrap();
        let text = tok.control("<|content_text|>").unwrap();

        let mut ids = vec![model];
        ids.extend(tok.encode("undeclared").unwrap());
        ids.push(call);
        ids.extend(tok.encode(r#"{"name":"undeclared","args":{}}"#).unwrap());
        ids.push(end);
        let end_idx = ids.len() - 1;
        ids.extend([model, text]);
        ids.extend(tok.encode("should never stream").unwrap());

        let declared = vec![Tool {
            name: "allowed".into(),
            description: String::new(),
            parameters: json!({}),
        }];
        for (i, id) in ids.into_iter().enumerate() {
            let res = out.push(&tok, &declared, id, &mut lease);
            if i == end_idx {
                assert_eq!(res, Err(Failure::Internal));
                return;
            }
            assert_eq!(res, Ok(None));
        }
        panic!("expected immediate rejection on undeclared tool call completion");
    }

    #[test]
    fn streaming_and_buffered_chat_emit_matching_text_and_tool_calls() {
        let tok = test_tokenizer();
        let gate = std::sync::Arc::new(Gate::new(2));
        gate.update(Pressure::Normal, true);
        let model = tok.control("<|message_model|>").unwrap();
        let think = tok.control("<|content_thinking|>").unwrap();
        let text = tok.control("<|content_text|>").unwrap();
        let call = tok.control("<|content_invoke_tool_json|>").unwrap();
        let end = tok.control("<|end_message|>").unwrap();

        let mut ids = vec![model, think];
        ids.extend(tok.encode("plan").unwrap());
        ids.push(end);
        ids.extend([model, text]);
        ids.extend(tok.encode("hello 🦀").unwrap());
        ids.push(end);
        ids.push(model);
        ids.extend(tok.encode("add").unwrap());
        ids.push(call);
        ids.extend(tok.encode(r#"{"name":"add","args":{"a":1}}"#).unwrap());
        ids.push(end);

        let make_job = |stream: bool| Job {
            kind: Kind::Chat,
            stream,
            mounted: false,
            active: None,
            prompt: vec![1],
            sampling: SamplingParams::default(),
            max: Tokens(64),
            tools: vec![Tool {
                name: "add".into(),
                description: String::new(),
                parameters: json!({}),
            }],
            prefix: Tokens(0),
        };

        let response = Response {
            kind: Kind::Chat,
            id: "chat_eq".into(),
            model: "m".into(),
            created: 1,
        };

        // Streaming path.
        let mut s_lease = gate.lease();
        s_lease.admit(|| true).unwrap();
        let s_job = make_job(true);
        let mut s_out = Output::new(Kind::Chat, true, &tok, &response.id).unwrap();
        let mut streamed_text = String::new();
        for &id in &ids {
            if let Some(StreamDelta::ChatText(chunk)) =
                s_out.push(&tok, &s_job.tools, id, &mut s_lease).unwrap()
            {
                streamed_text.push_str(&chunk);
            }
        }
        s_out.flush_charge(&mut s_lease).unwrap();
        let (writer, mut reader) = socket_pair();
        let mut client = Client::new(writer);
        s_out
            .finish(&response, &mut client, &tok, &s_job, dummy_generation(true))
            .unwrap();
        drop(client);
        let mut s_raw = String::new();
        reader.read_to_string(&mut s_raw).unwrap();
        let events: Vec<Value> = s_raw
            .lines()
            .filter_map(|l| l.strip_prefix("data: {"))
            .map(|body| serde_json::from_str(&format!("{{{body}")).unwrap())
            .collect();
        assert_eq!(streamed_text, "hello 🦀");
        assert_eq!(events.len(), 3);
        let s_call_name = events[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"]
            .as_str()
            .unwrap();
        let s_call_id = events[0]["choices"][0]["delta"]["tool_calls"][0]["id"]
            .as_str()
            .unwrap();
        let s_call_args =
            events[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap();
        assert_eq!(events[2]["choices"][0]["finish_reason"], "tool_calls");

        // Non-streaming path.
        let mut b_lease = gate.lease();
        b_lease.admit(|| true).unwrap();
        let b_job = make_job(false);
        let mut b_out = Output::new(Kind::Chat, false, &tok, &response.id).unwrap();
        for &id in &ids {
            assert_eq!(b_out.push(&tok, &b_job.tools, id, &mut b_lease), Ok(None));
        }
        b_out.flush_charge(&mut b_lease).unwrap();
        let (writer, mut reader) = socket_pair();
        let mut client = Client::new(writer);
        b_out
            .finish(&response, &mut client, &tok, &b_job, dummy_generation(true))
            .unwrap();
        drop(client);
        let mut b_raw = String::new();
        reader.read_to_string(&mut b_raw).unwrap();
        let body = b_raw.split_once("\r\n\r\n").unwrap().1;
        let parsed: Value = serde_json::from_str(body).unwrap();
        assert_eq!(parsed["choices"][0]["message"]["content"], streamed_text);
        assert_eq!(parsed["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            parsed["choices"][0]["message"]["tool_calls"][0]["id"],
            s_call_id
        );
        assert_eq!(
            parsed["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            s_call_name
        );
        assert_eq!(
            parsed["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
            s_call_args
        );
    }

    #[test]
    fn streaming_native_generate_emits_thinking_text_telemetry_and_done() {
        let tok = test_tokenizer();
        let gate = std::sync::Arc::new(Gate::new(1));
        gate.update(Pressure::Normal, true);
        let mut lease = gate.lease();
        lease.admit(|| true).unwrap();

        let model = tok.control("<|message_model|>").unwrap();
        let think = tok.control("<|content_thinking|>").unwrap();
        let text = tok.control("<|content_text|>").unwrap();
        let end = tok.control("<|end_message|>").unwrap();

        let mut ids = vec![model, think];
        ids.extend(tok.encode("plan").unwrap());
        ids.push(end);
        ids.extend([model, text]);
        ids.extend(tok.encode("ok 🦀").unwrap());
        ids.push(end);

        let response = Response {
            kind: Kind::Native,
            id: "gen_stream".into(),
            model: "m".into(),
            created: 1,
        };
        let mut out = Output::new(Kind::Native, true, &tok, &response.id).unwrap();
        let (writer, mut reader) = socket_pair();
        let mut client = Client::new(writer);
        client.begin_sse().unwrap();
        for id in ids {
            if let Some(delta) = out.push(&tok, &[], id, &mut lease).unwrap() {
                emit_delta(&mut client, &response, delta).unwrap();
            }
        }
        out.flush_charge(&mut lease).unwrap();
        let job = Job {
            kind: Kind::Native,
            stream: true,
            mounted: false,
            active: None,
            prompt: vec![1],
            sampling: SamplingParams::default(),
            max: Tokens(32),
            tools: vec![],
            prefix: Tokens(4),
        };
        out.finish(&response, &mut client, &tok, &job, dummy_generation(true))
            .unwrap();
        drop(client);

        let mut raw = String::new();
        reader.read_to_string(&mut raw).unwrap();
        assert!(raw.starts_with("HTTP/1.1 200 OK\r\n"), "{raw}");
        assert!(raw.ends_with("data: [DONE]\n\n"), "{raw}");
        let events: Vec<Value> = raw
            .lines()
            .filter_map(|l| l.strip_prefix("data: {"))
            .map(|body| serde_json::from_str(&format!("{{{body}")).unwrap())
            .collect();
        let thinking: String = events
            .iter()
            .filter_map(|e| e.get("thinking").and_then(Value::as_str))
            .collect();
        let text_out: String = events
            .iter()
            .filter_map(|e| e.get("text").and_then(Value::as_str))
            .collect();
        assert_eq!(thinking, "plan");
        assert_eq!(text_out, "ok 🦀");
        let last = events.last().unwrap();
        assert_eq!(last["id"], "gen_stream");
        assert_eq!(last["finish_reason"], "stop");
        assert_eq!(last["prompt_tokens"], 5);
        assert_eq!(last["completion_tokens"], 1);
        assert!(last["prefill_ms"].is_number());
        assert!(last["decode_tok_s"].is_number());
    }
}
