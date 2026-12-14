# 06 — CLI and OpenAI-Compatible HTTP Server

**Status:** Draft · **Date:** 2026-12-14 · **Owner:** antstanley · **Scope:** crates/*

**Implementation:** Not started. This page is the design contract for code that is not yet on the branch. The [scope summary](00-overview.md#scope-summary) tracks implementation status.

**Read first:** Global rules live in [`.specs/architecture-principles.md`](../../architecture-principles.md) and [`.specs/development-guidelines.md`](../../development-guidelines.md). Domain entities live in [`01-domain-model.md`](01-domain-model.md), Metal runtime in [`03-metal-trellis-runtime.md`](03-metal-trellis-runtime.md), and Macro-RAG pool in [`05-macro-rag-and-router.md`](05-macro-rag-and-router.md).

This page defines the `major-metal-cli` composition root (`#![forbid(unsafe_code)]`): CLI subcommands, HTTP/SSE endpoints, explicit network and payload bounds, and macOS memory-pressure response.

---

## Responsibilities

1. Parse and validate CLI subcommands (`CliSubcommand`: `run`, `chat`, `bench`, `pack`, `check`, `serve`, `serve_pool`) and map flags to typed core configuration structs.
2. Expose a bounded HTTP/1.1 + SSE server compatible with OpenAI chat/completion clients and `major-metal` diagnostic probes.
3. Translate crate errors into stable shared `ErrorEnvelope` records with `code` and `message`. Include `details` only when safe for clients.
4. Subscribe to macOS memory-pressure events (`MemoryPressureState`) via the `MemoryPressureObserver` port implemented in `major-metal-metal`, shedding cold RAM chunks on `warning` and returning `503` backpressure on `critical`.

This component does **not** own: tokenization ([`02-gguf-and-tokenizer.md`](02-gguf-and-tokenizer.md)), GPU kernel scheduling ([`03-metal-trellis-runtime.md`](03-metal-trellis-runtime.md)), or chunk routing math ([`05-macro-rag-and-router.md`](05-macro-rag-and-router.md)).

---

## Contract and limits

### Named limits (`major-metal-core::limits`)

| Constant | Value | Domain bounded |
|---|---|---|
| `HTTP_HEADER_BYTES_MAX` | `65_536` (`64 KiB`) | Maximum HTTP request header block size |
| `HTTP_BODY_BYTES_MAX` | `16_777_216` (`16 MiB`) | Maximum HTTP JSON request body (`413 Payload Too Large` above cap) |
| `HTTP_CONNS_MAX` | `64` | Maximum concurrent open TCP connections (`503` above cap) |
| `HTTP_QUEUE_DEPTH_MAX` | `32` | Maximum queued inference requests awaiting a free batch lane (`429` above cap) |
| `HTTP_READ_TIMEOUT_MS` | `30_000` | Socket header/body read timeout |
| `HTTP_SSE_KEEPALIVE_MS` | `15_000` | SSE comment heartbeat interval during long prefills |
| `CLI_PROMPT_FILE_BYTES_MAX` | `67_108_864` (`64 MiB`) | Maximum local `-f` prompt file size |
| `GENERATE_MAX_TOKENS_CAP` | `65_536` | Hard upper bound on requested `max_tokens` per request |
| `HTTP_WRITE_TIMEOUT_MS` | `30_000` | Maximum wait for a blocked write |
| `HTTP_QUEUE_TIMEOUT_MS` | `30_000` | Maximum wait for a lane |
| `HTTP_JSON_DEPTH_MAX` | `64` | Maximum JSON nesting depth |
| `HTTP_TOOL_COUNT_MAX` | `128` | Maximum function definitions per request |
| `HTTP_OUTPUT_BYTES_MAX` | `16_777_216` | Maximum buffered JSON response or individual SSE event |

Charge live bodies, parsed data, queued requests and output buffers to the host budget as they grow. Reject work before exceeding the aggregate budget even when a per-request limit allows it. Admission checks the connection cap first, then headers, body size, JSON, model, sampling options and total context including any mounted prefix. Queue only validated work. A peer disconnect or timeout cancels queued work and drains active buffers before reuse.

### CLI subcommands (`CliSubcommand`)

| Subcommand | Purpose | Key flags |
|---|---|---|
| `run` | Single-shot generation from `-p` or `-f` | `-m`, `--kv4`, `--kv8`, `--sparse`, `--effort`, `--greedy`, `--temp`, `--loopcd` |
| `chat` | Interactive multi-turn REPL preserving KV cache | `-m`, `-c`, `--kv4`, `--system`, `--hide-thinking` |
| `bench` | Cold load, prefill, single-stream, and multi-lane throughput benchmark | `-m`, `-n`, `--lanes`, `--kv4`, `--sparse`, `--json` |
| `pack` | Offline BOS-stripped `IKV1` cartridge compiler | `-m`, `-f`, `-o`, `--kv4`, `--bos-strip`, `--label` |
| `check` | Numerical parity verifier against `llama.cpp-mach` / `llama.cpp` reference dumps | `-m`, `--ref`, `--max-kl` |
| `serve` | Single-model or `SharedPrefix` OpenAI-compatible HTTP/SSE server | `-m`, `--bind`, `--lanes`, `--ikv`, `--kv4`, `--sparse` |
| `serve_pool` (`serve-pool`) | Stacked `Router v2` + Paged-KV Macro-RAG server over chunked `.ikv` pool | `-m`, `--ikv-dir`, `--router-index`, `--ram-budget-gib`, `--slab-pages`, `--far-v-u3`, `--sparse-leaders` |

The command spelling `serve-pool` maps to `CliSubcommand.serve_pool`. Both servers accept `--bind`, `--allow-remote` and `--lanes`. Reject conflicting KV modes, a nonpositive context, lane counts outside `1..=16` and simultaneous file and inline prompts. Map `--sparse-leaders 8` to `full_8`, `4` to `basin_4` and `cross_pass_4` to the cross-pass schedule. A parity override may tighten the required KL threshold.

### Boundary port and response IDs

```rust
pub trait MemoryPressureObserver: Send + Sync {
    fn current_state(&self) -> MemoryPressureState;
    fn subscribe(
        &self, on_change: Box<dyn Fn(MemoryPressureState) + Send + Sync>,
    ) -> Result<(), CoreError>;
}
```

The `MemoryPressureObserver` port belongs to `major-metal-core`. Subscription atomically registers the observer, delivers the current state as its first event and serializes subsequent events. The CLI waits for that first event before admitting work. All GCD calls stay in `major-metal-metal`.

`GenerateResponse`, `CompletionResponse` and `CompletionChunk` share the generation prefix `gen_`. `ChatCompletionResponse` and `ChatCompletionChunk` share the chat prefix `chk_`. Each response and its stream events identify one generation using a stable typed UUIDv7. Model IDs use the manifest prefix `mdl_`.

### HTTP routes

| Method | Path | Request / Response schema | Purpose |
|---|---|---|---|
| `POST` | `/v1/chat/completions` | `ChatCompletionRequest` → `ChatCompletionResponse` or SSE `ChatCompletionChunk` | Text chat and function calls |
| `POST` | `/v1/completions` | `CompletionRequest` → `CompletionResponse` or SSE `CompletionChunk` | Single text prompt |
| `POST` | `/generate` | `GenerateRequest` → `GenerateResponse` | Native JSON with token counts and throughput |
| `GET` | `/v1/models` | `ModelList` | Loaded model and weight family |
| `GET` | `/info` | `ServerInfo` | Device name, selected tier, model and budget summary |
| `GET` | `/health` | `ServerHealth` | Readiness, active lanes, queue depth and pressure |

The supported subset follows the public [chat](https://developers.openai.com/api/reference/resources/chat), [text completion](https://developers.openai.com/api/reference/resources/completions) and [model list](https://developers.openai.com/api/reference/resources/models/methods/list) contracts. Each versioned completion request selects one loaded model and returns one choice with index zero. Reject unsupported fields and unknown models. The default is non-streaming.

For versioned completion requests with omitted sampling controls, use temperature `1` and `top_p = 1`. Omitted output length is bounded by the remaining context and the generation cap.

`ChatMessage` supports text turns and assistant function calls. Each `FunctionTool` describes a function. An assistant turn carries at most 128 calls, indexed from 0 to 127 in the stream. Each `FunctionCall` has an ID, name and arguments encoded as a JSON string. Normalize absent or null assistant content to empty text only with calls. Check reply IDs against outstanding calls. Validate names and arguments before handing them to clients. The server does not execute tools.

Chat JSON uses `choices[0].message`. Chat SSE uses `choices[0].delta`, including indexed function argument fragments. Text completions use `choices[0].text`. Keep `id`, `model` and `created` (Unix seconds) fixed throughout a generation.

Stream UTF-8 `text/event-stream` events as `data: <JSON>` followed by a blank line. Intermediate choices have null `finish_reason`. Emit one terminal choice, then `data: [DONE]` and a blank line. Heartbeats are SSE comments.

Before committing headers, use `400` for invalid inputs, `413` for oversized bodies, `431` for oversized headers, `429` for a full or expired queue, `503` for unavailable capacity and `500` for internal errors. Native endpoints return `ErrorEnvelope` directly. Versioned endpoints wrap it as `ApiError.error`. After streaming starts, report failures in a final `ApiError` data event when writable, then close without a success marker.

`/generate` requires a nonempty prompt, `temperature` and `max_tokens`. It returns JSON only and rejects `stream: true`. The `prompt_tokens`, `completion_tokens`, `prefill_ms` and `decode_tok_s` fields are top-level telemetry. `ServerInfo` omits local paths and tensor descriptors. `ServerHealth` requires `active_lanes <= max_lanes`. Readiness remains observable during overload.

Default bind address is `127.0.0.1:8080`. Binding to non-loopback addresses (`0.0.0.0`) logs an explicit security notice and requires `--allow-remote`.

---

## Lifecycle: macOS memory-pressure guard

```text
normal <--> warning
   |           |
   +----+------+
        v
     critical --NORMAL--> normal
```

- **`normal`**: full operation within `MemoryBudget`.
- **`warning`**: `cartridge_pool` immediately drops unpinned cold `.ikv` chunks from unified RAM and logs a structured warning event; in-flight decode continues uninterrupted.
- **`critical`** closes admission for inference immediately and rejects queued requests with `503`. An example native error is `{"code":"memory_pressure_critical","message":"Inference paused under memory pressure"}`. Evict unpinned buffers. Allow active work to drain within its reservation. Keep health probes available, with `status = overloaded`. Reopen only after a normal notification and successful budget check. An intervening warning cannot clear this latch.

---

## Implementation layout

```text
crates/major-metal-core/src/ports.rs
crates/major-metal-cli/src/{main.rs, cli.rs, http.rs, sse.rs, handlers.rs, telemetry.rs}
crates/major-metal-metal/src/{pressure.rs}
```

---

## Assumptions and open questions

**Assumptions**
- Local desktop clients (OpenAI SDKs, Claude Code / coding agents, curl) speak HTTP/1.1 with SSE streaming (`text/event-stream`).
- macOS delivers `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` notifications on `aarch64-apple-darwin` without elevated privileges.

**Decisions**
- *Loopback-only default bind (`127.0.0.1:8080`) with explicit `--allow-remote` gate.* **Prevents accidental LAN exposure of a local unauthenticated inference server.**
- *Generation and API requests.* **Give each endpoint its own boundary types.** This keeps diagnostic telemetry separate from the versioned response formats.

**Open questions**
- *CLI parser crate.* Should `major-metal-cli` use a zero-dependency hand-written argument parser (strictly matching `inky-lambda`'s tiny compile footprint) or `clap` with derive macros?
- *Optional bearer token auth.* If `--allow-remote` is passed, should `--api-key-env` be required so remote binds never run unauthenticated?
