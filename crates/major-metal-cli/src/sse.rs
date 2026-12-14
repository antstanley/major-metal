use crate::{
    admission::{Lease, POLL},
    handlers::{Job, Kind},
    http::{Client, Failure, Http, Server},
};
use major_metal_core::{limits::*, *};
use major_metal_runtime::{ActiveSet, Generation, Request};
use major_metal_text::{Reply, Tokenizer};
use serde_json::{Value, json};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError, SyncSender},
    },
    time::Instant,
};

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
    fn terminal(&self, client: &mut Client, calls: Vec<Value>, reason: &str) -> Http<()> {
        for (i, mut call) in calls.into_iter().enumerate() {
            call["index"] = json!(i);
            let arguments = call["function"]["arguments"].take();
            if let Some(f) = call["function"].as_object_mut() {
                f.remove("arguments");
            }
            client.event(&self.versioned(json!({"tool_calls":[call]}), None, true))?;
            let delta = json!({"tool_calls":[{"index":i,"function":{"arguments":arguments}}]});
            client.event(&self.versioned(delta, None, true))?;
        }
        let last = if self.kind == Kind::Chat {
            json!({})
        } else {
            json!("")
        };
        client.event(&self.versioned(last, Some(reason), true))?;
        client.write(b"data: [DONE]\n\n")
    }
    fn finish(
        &self,
        client: &mut Client,
        tok: &Tokenizer,
        j: &Job,
        g: Generation,
        ids: &[u32],
    ) -> Http<()> {
        let mut reason = if g.stopped { "stop" } else { "length" };
        if self.kind == Kind::Completion {
            if j.stream {
                return self.terminal(client, vec![], reason);
            }
            let text = tok.decode(ids).map_err(|_| Failure::Internal)?;
            return client.json("200 OK", &self.versioned(json!(text), Some(reason), false));
        }
        let reply = Reply::parse(tok, ids).map_err(|_| Failure::Internal)?;
        if self.kind == Kind::Native {
            if !reply.calls.is_empty() {
                return Err(Failure::Internal);
            }
            let v = json!({"id":self.id,"text":reply.text,"thinking":reply.thinking,
      "prompt_tokens":g.prefill.prompt_tokens.0+j.prefix.0,
      "completion_tokens":g.decode.generated_tokens.0,"prefill_ms":g.prefill.prefill_ms.0,
      "decode_tok_s":g.decode.decode_tok_s});
            return client.json("200 OK", &v);
        }
        let mut calls = vec![];
        for (i, call) in reply.calls.iter().enumerate() {
            if !j.tools.iter().any(|t| t.name == call.name) {
                return Err(Failure::Internal);
            }
            calls.push(
                json!({"id":format!("call_{}_{i}",self.id),"type":"function",
       "function":{"name":call.name,"arguments":call.arguments}}),
            );
        }
        if !calls.is_empty() {
            reason = "tool_calls"
        }
        if j.stream {
            return self.terminal(client, calls, reason);
        }
        let mut message = json!({"role":"assistant","content":reply.text});
        if !calls.is_empty() {
            message["tool_calls"] = Value::Array(calls)
        }
        client.json("200 OK", &self.versioned(message, Some(reason), false))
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
/// Text is emitted only once it forms valid UTF-8. Chat role, tool names and
/// thinking frames stay private until the complete response validates.
struct Output {
    ids: Vec<u32>,
    pending: Vec<u8>,
    visible: bool,
    bytes: u64,
}
impl Output {
    fn push(
        &mut self,
        tok: &Tokenizer,
        id: u32,
        kind: Kind,
        lease: &mut Lease<'_>,
    ) -> Http<Option<String>> {
        let piece = tok.piece(id).map_err(|_| Failure::Internal)?;
        self.bytes += piece.len() as u64;
        if self.bytes > HTTP_OUTPUT_BYTES_MAX {
            return Err(Failure::Internal);
        }
        lease.charge(12 * piece.len() as u64)?;
        self.ids.push(id);
        if kind == Kind::Chat {
            let token = |name| tok.control(name).map_err(|_| Failure::Internal);
            if id == token("<|content_text|>")? {
                self.visible = true;
                return Ok(None);
            }
            if [
                token("<|message_model|>")?,
                token("<|content_thinking|>")?,
                token("<|content_invoke_tool_json|>")?,
                token("<|end_message|>")?,
            ]
            .contains(&id)
            {
                self.visible = false;
                return Ok(None);
            }
        }
        if !self.visible {
            return Ok(None);
        }
        self.pending.extend_from_slice(piece);
        match str::from_utf8(&self.pending) {
            Ok(s) => {
                let text = s.to_string();
                self.pending.clear();
                Ok(Some(text))
            }
            Err(e) if e.error_len().is_none() => Ok(None),
            _ => Err(Failure::Internal),
        }
    }
}
fn consume(
    client: &mut Client,
    s: &Server,
    j: &Job,
    rx: mpsc::Receiver<Event>,
    lease: &mut Lease<'_>,
) -> Http<()> {
    let mut out = Output {
        ids: vec![],
        pending: vec![],
        visible: j.kind == Kind::Completion,
        bytes: 0,
    };
    let response = Response::new(j.kind, &s.model);
    if j.stream {
        client.begin()?;
        if j.kind == Kind::Chat {
            client.event(&response.versioned(json!({"role":"assistant"}), None, true))?
        }
    }
    let tok = &s.app.tokenizer;
    let mut last = Instant::now();
    loop {
        match rx.recv_timeout(POLL) {
            Ok(Event::Token(id)) => {
                if let Some(text) = out.push(tok, id, j.kind, lease)?
                    && j.stream
                {
                    let data = if j.kind == Kind::Chat {
                        json!({"content":text})
                    } else {
                        json!(text)
                    };
                    client.event(&response.versioned(data, None, true))?;
                    last = Instant::now();
                }
            }
            Ok(Event::End(result)) => {
                if !out.pending.is_empty() {
                    return Err(Failure::Internal);
                }
                return response.finish(client, tok, j, result?, &out.ids);
            }
            Err(RecvTimeoutError::Disconnected) => return Err(Failure::Internal),
            Err(RecvTimeoutError::Timeout) => {
                if !client.connected() {
                    return Err(Failure::Disconnected);
                }
            }
        }
        if j.stream && last.elapsed().as_millis() >= u128::from(HTTP_SSE_KEEPALIVE_MS) {
            client.write(b": keep-alive\n\n")?;
            last = Instant::now();
        }
    }
}
pub fn respond(client: &mut Client, s: &Server, mut j: Job, lease: &mut Lease<'_>) -> Http<()> {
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
