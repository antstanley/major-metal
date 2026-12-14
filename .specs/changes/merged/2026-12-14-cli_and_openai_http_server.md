# Change: CLI Surface, OpenAI-Compatible HTTP/SSE Server, and macOS Memory-Pressure Guard

**Status:** Merged · **Date:** 2026-12-14 · **Merged:** 2026-12-14 · **Owner:** antstanley · **Target:** crates/*

**Merge note:** Merged into the canonical engine pages ahead of implementation by owner decision. No code has shipped. The `Scope summary` replacement rows that read "Implemented in …" and the global-page blocks that remove "absent from this branch" statements were not applied; they take effect when the code lands. The `development-guidelines.md` → Limits and bounds block was applied.

Introduce the `major-metal-cli` composition root binary covering interactive CLI subcommands (`run`, `chat`, `bench`, `pack`, `check`, `serve`, `serve-pool`), the bounded OpenAI-compatible HTTP/1.1 + Server-Sent Events (SSE) server, structured diagnostics, and macOS Grand Central Dispatch memory-pressure protection (`06-cli-and-http-server.md`).

---

## Motivation

`major-metal-cli` is the sole user-facing and network-facing boundary of the engine. Under Tiger Style rules, it holds zero inference, quantization, or routing business logic — its job is to validate every CLI argument and HTTP request against explicit bounds, translate domain errors into stable `ErrorEnvelope` responses, and wire `major-metal-metal` into `major-metal-runtime`.

On macOS laptops (especially `8 GB`–`16 GB` machines running concurrent desktop apps), sudden system memory pressure can trigger kernel jetsam termination unless the server listens to `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` notifications and sheds cold `.ikv` chunk buffers or returns `503` backpressure proactively.

---

## Affected spec pages

| Canonical page | Nature of change |
|---|---|
| Adds `.specs/engine/specs/06-cli-and-http-server.md` | Create CLI subcommand contract, OpenAI HTTP/SSE route table, bounded limits, and macOS memory-pressure lifecycle spec |
| [`.specs/engine/specs/00-overview.md`](../../engine/specs/00-overview.md) | Update `Detail pages` and `Scope summary` to list `06-cli-and-http-server.md` |
| [`.specs/architecture-principles.md`](../../architecture-principles.md) | Remove the statement that binaries are absent from the branch |
| [`.specs/development-guidelines.md`](../../development-guidelines.md) | Remove the pointer that places engine limit values under `.specs/changes/` |
| [`.specs/engine/specs/canonical-types.schema.json`](../../engine/specs/canonical-types.schema.json) | Add `$defs` for `CliSubcommand`, `MemoryPressureState`, `GenerateRequest`, `GenerateResponse`, `ChatCompletionRequest`, `ChatCompletionChunk`, `ServerHealth`, `FunctionTool`, `FunctionCall`, `ChatMessage`, `CompletionRequest`, `ChatCompletionResponse`, `CompletionChunk`, `CompletionResponse`, `ModelList`, `ServerInfo`, `ApiError` |

---

## Proposed changes

Merge after the domain, runtime and retrieval proposals (pages 01–05). Paths for new pages are relative to `.specs/engine/specs/`. Links below resolve from this proposal until the merge step rebases them.

### `.specs/engine/specs/06-cli-and-http-server.md` (Add — New Page)

> # 06 — CLI and OpenAI-Compatible HTTP Server
>
> **Status:** Draft · **Date:** 2026-12-14 · **Owner:** antstanley · **Scope:** crates/*
>
> **Read first:** Global rules live in [`.specs/architecture-principles.md`](../../architecture-principles.md) and [`.specs/development-guidelines.md`](../../development-guidelines.md). Domain entities live in `01-domain-model.md`, Metal runtime in `03-metal-trellis-runtime.md`, and Macro-RAG pool in `05-macro-rag-and-router.md`.
>
> This page defines the `major-metal-cli` composition root (`#![forbid(unsafe_code)]`): CLI subcommands, HTTP/SSE endpoints, explicit network and payload bounds, and macOS memory-pressure response.
>
> ---
>
> ## Responsibilities
>
> 1. Parse and validate CLI subcommands (`CliSubcommand`: `run`, `chat`, `bench`, `pack`, `check`, `serve`, `serve_pool`) and map flags to typed core configuration structs.
> 2. Expose a bounded HTTP/1.1 + SSE server compatible with OpenAI chat/completion clients and `major-metal` diagnostic probes.
> 3. Translate crate errors into stable shared `ErrorEnvelope` records with `code` and `message`. Include `details` only when safe for clients.
> 4. Subscribe to macOS memory-pressure events (`MemoryPressureState`) via the `MemoryPressureObserver` port implemented in `major-metal-metal`, shedding cold RAM chunks on `warning` and returning `503` backpressure on `critical`.
>
> This component does **not** own: tokenization (`02-gguf-and-tokenizer.md`), GPU kernel scheduling (`03-metal-trellis-runtime.md`), or chunk routing math (`05-macro-rag-and-router.md`).
>
> ---
>
> ## Contract and limits
>
> ### Named limits (`major-metal-core::limits`)
>
> | Constant | Value | Domain bounded |
> |---|---|---|
> | `HTTP_HEADER_BYTES_MAX` | `65_536` (`64 KiB`) | Maximum HTTP request header block size |
> | `HTTP_BODY_BYTES_MAX` | `16_777_216` (`16 MiB`) | Maximum HTTP JSON request body (`413 Payload Too Large` above cap) |
> | `HTTP_CONNS_MAX` | `64` | Maximum concurrent open TCP connections (`503` above cap) |
> | `HTTP_QUEUE_DEPTH_MAX` | `32` | Maximum queued inference requests awaiting a free batch lane (`429` above cap) |
> | `HTTP_READ_TIMEOUT_MS` | `30_000` | Socket header/body read timeout |
> | `HTTP_SSE_KEEPALIVE_MS` | `15_000` | SSE comment heartbeat interval during long prefills |
> | `CLI_PROMPT_FILE_BYTES_MAX` | `67_108_864` (`64 MiB`) | Maximum local `-f` prompt file size |
> | `GENERATE_MAX_TOKENS_CAP` | `65_536` | Hard upper bound on requested `max_tokens` per request |
> | `HTTP_WRITE_TIMEOUT_MS` | `30_000` | Maximum wait for a blocked write |
> | `HTTP_QUEUE_TIMEOUT_MS` | `30_000` | Maximum wait for a lane |
> | `HTTP_JSON_DEPTH_MAX` | `64` | Maximum JSON nesting depth |
> | `HTTP_TOOL_COUNT_MAX` | `128` | Maximum function definitions per request |
> | `HTTP_OUTPUT_BYTES_MAX` | `16_777_216` | Maximum buffered JSON response or individual SSE event |
>
> Charge live bodies, parsed data, queued requests and output buffers to the host budget as they grow. Reject work before exceeding the aggregate budget even when a per-request limit allows it. Admission checks the connection cap first, then headers, body size, JSON, model, sampling options and total context including any mounted prefix. Queue only validated work. A peer disconnect or timeout cancels queued work and drains active buffers before reuse.
>
> ### CLI subcommands (`CliSubcommand`)
>
> | Subcommand | Purpose | Key flags |
> |---|---|---|
> | `run` | Single-shot generation from `-p` or `-f` | `-m`, `--kv4`, `--kv8`, `--sparse`, `--effort`, `--greedy`, `--temp`, `--loopcd` |
> | `chat` | Interactive multi-turn REPL preserving KV cache | `-m`, `-c`, `--kv4`, `--system`, `--hide-thinking` |
> | `bench` | Cold load, prefill, single-stream, and multi-lane throughput benchmark | `-m`, `-n`, `--lanes`, `--kv4`, `--sparse`, `--json` |
> | `pack` | Offline BOS-stripped `IKV1` cartridge compiler | `-m`, `-f`, `-o`, `--kv4`, `--bos-strip`, `--label` |
> | `check` | Numerical parity verifier against `llama.cpp-mach` / `llama.cpp` reference dumps | `-m`, `--ref`, `--max-kl` |
> | `serve` | Single-model or `SharedPrefix` OpenAI-compatible HTTP/SSE server | `-m`, `--bind`, `--lanes`, `--ikv`, `--kv4`, `--sparse` |
> | `serve_pool` (`serve-pool`) | Stacked `Router v2` + Paged-KV Macro-RAG server over chunked `.ikv` pool | `-m`, `--ikv-dir`, `--router-index`, `--ram-budget-gib`, `--slab-pages`, `--far-v-u3`, `--sparse-leaders` |
>
> The command spelling `serve-pool` maps to `CliSubcommand.serve_pool`. Both servers accept `--bind`, `--allow-remote` and `--lanes`. Reject conflicting KV modes, a nonpositive context, lane counts outside `1..=16` and simultaneous file and inline prompts. Map `--sparse-leaders 8` to `full_8`, `4` to `basin_4` and `cross_pass_4` to the cross-pass schedule. A parity override may tighten the required KL threshold.
>
> ### Boundary port and response IDs
>
> ```rust
> pub trait MemoryPressureObserver: Send + Sync {
>     fn current_state(&self) -> MemoryPressureState;
>     fn subscribe(
>         &self, on_change: Box<dyn Fn(MemoryPressureState) + Send + Sync>,
>     ) -> Result<(), CoreError>;
> }
> ```
>
> The `MemoryPressureObserver` port belongs to `major-metal-core`. Subscription atomically registers the observer, delivers the current state as its first event and serializes subsequent events. The CLI waits for that first event before admitting work. All GCD calls stay in `major-metal-metal`.
>
> `GenerateResponse`, `CompletionResponse` and `CompletionChunk` share the generation prefix `gen_`. `ChatCompletionResponse` and `ChatCompletionChunk` share the chat prefix `chk_`. Each response and its stream events identify one generation using a stable typed UUIDv7. Model IDs use the manifest prefix `mdl_`.
>
> ### HTTP routes
>
> | Method | Path | Request / Response schema | Purpose |
> |---|---|---|---|
> | `POST` | `/v1/chat/completions` | `ChatCompletionRequest` → `ChatCompletionResponse` or SSE `ChatCompletionChunk` | Text chat and function calls |
> | `POST` | `/v1/completions` | `CompletionRequest` → `CompletionResponse` or SSE `CompletionChunk` | Single text prompt |
> | `POST` | `/generate` | `GenerateRequest` → `GenerateResponse` | Native JSON with token counts and throughput |
> | `GET` | `/v1/models` | `ModelList` | Loaded model and weight family |
> | `GET` | `/info` | `ServerInfo` | Device name, selected tier, model and budget summary |
> | `GET` | `/health` | `ServerHealth` | Readiness, active lanes, queue depth and pressure |
>
> The supported subset follows the public [chat](https://developers.openai.com/api/reference/resources/chat), [text completion](https://developers.openai.com/api/reference/resources/completions) and [model list](https://developers.openai.com/api/reference/resources/models/methods/list) contracts. Each versioned completion request selects one loaded model and returns one choice with index zero. Reject unsupported fields and unknown models. The default is non-streaming.
>
> For versioned completion requests with omitted sampling controls, use temperature `1` and `top_p = 1`. Omitted output length is bounded by the remaining context and the generation cap.
>
> `ChatMessage` supports text turns and assistant function calls. Each `FunctionTool` describes a function. An assistant turn carries at most 128 calls, indexed from 0 to 127 in the stream. Each `FunctionCall` has an ID, name and arguments encoded as a JSON string. Normalize absent or null assistant content to empty text only with calls. Check reply IDs against outstanding calls. Validate names and arguments before handing them to clients. The server does not execute tools.
>
> Chat JSON uses `choices[0].message`. Chat SSE uses `choices[0].delta`, including indexed function argument fragments. Text completions use `choices[0].text`. Keep `id`, `model` and `created` (Unix seconds) fixed throughout a generation.
>
> Stream UTF-8 `text/event-stream` events as `data: <JSON>` followed by a blank line. Intermediate choices have null `finish_reason`. Emit one terminal choice, then `data: [DONE]` and a blank line. Heartbeats are SSE comments.
>
> Before committing headers, use `400` for invalid inputs, `413` for oversized bodies, `431` for oversized headers, `429` for a full or expired queue, `503` for unavailable capacity and `500` for internal errors. Native endpoints return `ErrorEnvelope` directly. Versioned endpoints wrap it as `ApiError.error`. After streaming starts, report failures in a final `ApiError` data event when writable, then close without a success marker.
>
> `/generate` requires a nonempty prompt, `temperature` and `max_tokens`. It returns JSON only and rejects `stream: true`. The `prompt_tokens`, `completion_tokens`, `prefill_ms` and `decode_tok_s` fields are top-level telemetry. `ServerInfo` omits local paths and tensor descriptors. `ServerHealth` requires `active_lanes <= max_lanes`. Readiness remains observable during overload.
>
> Default bind address is `127.0.0.1:8080`. Binding to non-loopback addresses (`0.0.0.0`) logs an explicit security notice and requires `--allow-remote`.
>
> ---
>
> ## Lifecycle: macOS memory-pressure guard
>
> ```text
> normal <--> warning
>    |           |
>    +----+------+
>         v
>      critical --NORMAL--> normal
> ```
>
> - **`normal`**: full operation within `MemoryBudget`.
> - **`warning`**: `cartridge_pool` immediately drops unpinned cold `.ikv` chunks from unified RAM and logs a structured warning event; in-flight decode continues uninterrupted.
> - **`critical`** closes admission for inference immediately and rejects queued requests with `503`. An example native error is `{"code":"memory_pressure_critical","message":"Inference paused under memory pressure"}`. Evict unpinned buffers. Allow active work to drain within its reservation. Keep health probes available, with `status = overloaded`. Reopen only after a normal notification and successful budget check. An intervening warning cannot clear this latch.
>
> ---
>
> ## Implementation layout
>
> ```text
> crates/major-metal-core/src/ports.rs
> crates/major-metal-cli/src/{main.rs, cli.rs, http.rs, sse.rs, handlers.rs, telemetry.rs}
> crates/major-metal-metal/src/{pressure.rs}
> ```
>
> ---
>
> ## Assumptions and open questions
>
> **Assumptions**
> - Local desktop clients (OpenAI SDKs, Claude Code / coding agents, curl) speak HTTP/1.1 with SSE streaming (`text/event-stream`).
> - macOS delivers `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` notifications on `aarch64-apple-darwin` without elevated privileges.
>
> **Decisions**
> - *Loopback-only default bind (`127.0.0.1:8080`) with explicit `--allow-remote` gate.* **Prevents accidental LAN exposure of a local unauthenticated inference server.**
> - *Generation and API requests.* **Give each endpoint its own boundary types.** This keeps diagnostic telemetry separate from the versioned response formats.
>
> **Open questions**
> - *CLI parser crate.* Should `major-metal-cli` use a zero-dependency hand-written argument parser (strictly matching `inky-lambda`'s tiny compile footprint) or `clap` with derive macros?
> - *Optional bearer token auth.* If `--allow-remote` is passed, should `--api-key-env` be required so remote binds never run unauthenticated?

### `.specs/engine/specs/00-overview.md` → Detail pages (Modify)

Replace the row for `2026-12-14-cli_and_openai_http_server.md` with the following.

> | `06-cli-and-http-server.md` | Canonical (Draft) | CLI, HTTP/SSE and pressure handling |

### `.specs/engine/specs/00-overview.md` → Scope summary (Modify)

Replace the row for `2026-12-14-cli_and_openai_http_server.md` with the following.

> | CLI subcommands, OpenAI HTTP/SSE server, macOS memory-pressure guard | Implemented in `major-metal-cli`, `major-metal-core` and `major-metal-metal` | `06-cli-and-http-server.md` |

### `.specs/architecture-principles.md` → opening paragraph (Remove)

Remove `binaries` from the sentence listing the components absent from the branch. After the pages 01–05 merge no component remains, so delete the following sentence and keep the rest of the paragraph.

> The binaries are absent from this branch.

### `.specs/development-guidelines.md` → Limits and bounds (Modify)

Remove the parenthetical `(proposed under .specs/changes/)` from the sentence that locates concrete limit values. The sentence then reads as follows.

> The *existence* of a limit is non-negotiable; concrete values are engine concerns and live in the engine specification pages, not here.

### `.specs/engine/specs/canonical-types.schema.json` → `$defs` (Add)

> Add the 17 definitions in `Type changes` to the engine schema. Preserve existing definitions.

---

## Type changes

The fragment uses Draft 2020-12. Structural validation precedes the semantic checks in the proposed contracts. Trait signatures and internal GPU handles are Rust interfaces outside the JSON schema.

```json
{
  "$comment": "Draft 2020-12. Fold into .specs/engine/specs/canonical-types.schema.json on merge.",
  "$defs": {
    "CliSubcommand": { "type": "string", "enum": ["run", "chat", "bench", "pack", "check", "serve", "serve_pool"] },
    "MemoryPressureState": { "type": "string", "enum": ["normal", "warning", "critical"] },
    "GenerateRequest": {
      "type": "object",
      "required": ["prompt", "max_tokens", "temperature"],
      "additionalProperties": false,
      "properties": {
        "prompt": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "max_tokens": { "type": "integer", "minimum": 1, "maximum": 65536 },
        "temperature": { "type": "number", "minimum": 0.0 },
        "top_p": { "type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0 },
        "top_k": { "type": "integer", "minimum": 0, "maximum": 1024 },
        "effort": { "type": "string", "enum": ["none", "minimal", "low", "medium", "high", "xhigh"] },
        "use_prefix": { "type": "boolean" },
        "stream": { "const": false }
      }
    },
    "GenerateResponse": {
      "type": "object",
      "required": ["id", "text", "thinking", "prompt_tokens", "completion_tokens", "prefill_ms", "decode_tok_s"],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id", "pattern": "^gen_" },
        "text": { "type": "string" },
        "thinking": { "type": "string" },
        "prompt_tokens": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens" },
        "completion_tokens": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens" },
        "prefill_ms": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Milliseconds" },
        "decode_tok_s": { "type": "number", "minimum": 0.0 }
      }
    },
    "ChatCompletionRequest": {
      "type": "object",
      "required": ["model", "messages"],
      "additionalProperties": false,
      "properties": {
        "model": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "messages": { "type": "array", "minItems": 1, "items": {"$ref": "#/$defs/ChatMessage"} },
        "max_tokens": { "type": "integer", "minimum": 1, "maximum": 65536 },
        "temperature": { "type": "number", "minimum": 0.0 },
        "top_p": { "type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0 },
        "stream": { "type": "boolean" },
        "tools": { "type": "array", "minItems": 1, "maxItems": 128, "items": {"$ref": "#/$defs/FunctionTool"} }
      }
    },
    "ChatCompletionChunk": {
      "type": "object",
      "required": ["id", "object", "model", "created", "choices"],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id", "pattern": "^chk_" },
        "object": { "const": "chat.completion.chunk" },
        "model": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "created": { "type": "integer", "minimum": 0, "maximum": 18446744073709551615 },
        "choices": {
          "type": "array",
          "minItems": 1,
          "maxItems": 1,
          "items": {
            "type": "object",
            "required": ["index", "delta", "finish_reason"],
            "additionalProperties": false,
            "properties": {
              "index": { "const": 0 },
              "delta": {
                "type": "object",
                "required": [],
                "additionalProperties": false,
                "properties": {
                  "role": { "const": "assistant" },
                  "content": { "type": ["string", "null"] },
                  "tool_calls": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 128,
                    "items": {
                      "type": "object",
                      "required": ["index"],
                      "additionalProperties": false,
                      "properties": {
                        "index": { "type": "integer", "minimum": 0, "maximum": 127 },
                        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
                        "type": { "const": "function" },
                        "function": {
                          "type": "object",
                          "required": [],
                          "additionalProperties": false,
                          "properties": {
                            "name": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
                            "arguments": { "type": "string" }
                          },
                          "minProperties": 1
                        }
                      },
                      "minProperties": 2
                    }
                  }
                }
              },
              "finish_reason": { "enum": ["stop", "length", "tool_calls", null] },
              "logprobs": { "type": "null" }
            }
          }
        }
      }
    },
    "ServerHealth": {
      "type": "object",
      "required": ["status", "active_lanes", "max_lanes", "queued_requests", "memory_pressure", "wired_memory_bytes"],
      "additionalProperties": false,
      "properties": {
        "status": { "type": "string", "enum": ["ready", "degraded", "overloaded"] },
        "active_lanes": { "type": "integer", "minimum": 0, "maximum": 16 },
        "max_lanes": { "type": "integer", "minimum": 1, "maximum": 16 },
        "queued_requests": { "type": "integer", "minimum": 0, "maximum": 32 },
        "memory_pressure": { "$ref": "#/$defs/MemoryPressureState" },
        "wired_memory_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" }
      },
      "if": { "properties": {"memory_pressure": {"const": "critical"}} },
      "then": { "properties": {"status": {"const": "overloaded"}} }
    },
    "FunctionTool": {
      "type": "object",
      "required": ["type", "function"],
      "additionalProperties": false,
      "properties": {
        "type": { "const": "function" },
        "function": {
          "type": "object",
          "required": ["name"],
          "additionalProperties": false,
          "properties": {
            "name": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
            "description": { "type": "string" },
            "parameters": {
              "type": "object"
            }
          }
        }
      }
    },
    "FunctionCall": {
      "type": "object",
      "required": ["id", "type", "function"],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "type": { "const": "function" },
        "function": {
          "type": "object",
          "required": ["name", "arguments"],
          "additionalProperties": false,
          "properties": {
            "name": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
            "arguments": { "type": "string" }
          }
        }
      }
    },
    "ChatMessage": {
      "type": "object",
      "required": ["role"],
      "additionalProperties": false,
      "properties": {
        "role": { "enum": ["system", "user", "assistant", "tool"] },
        "content": { "type": ["string", "null"] },
        "tool_calls": { "type": "array", "minItems": 1, "maxItems": 128, "items": {"$ref": "#/$defs/FunctionCall"} },
        "tool_call_id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" }
      },
      "allOf": [
        { "if": {"properties": {"role": {"const": "assistant"}}}, "else": {"properties": {"tool_calls": false}} },
        {
          "if": { "properties": {"role": {"const": "tool"}} },
          "then": { "required": ["tool_call_id"] },
          "else": { "properties": {"tool_call_id": false} }
        },
        {
          "if": { "required": ["tool_calls"] },
          "else": { "required": ["content"], "properties": {"content": {"type": "string"}} }
        }
      ]
    },
    "CompletionRequest": {
      "type": "object",
      "required": ["model", "prompt"],
      "additionalProperties": false,
      "properties": {
        "model": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "prompt": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "max_tokens": { "type": "integer", "minimum": 1, "maximum": 65536 },
        "temperature": { "type": "number", "minimum": 0.0 },
        "top_p": { "type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0 },
        "stream": { "type": "boolean" }
      }
    },
    "ChatCompletionResponse": {
      "type": "object",
      "required": ["id", "object", "model", "created", "choices"],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id", "pattern": "^chk_" },
        "object": { "const": "chat.completion" },
        "model": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "created": { "type": "integer", "minimum": 0, "maximum": 18446744073709551615 },
        "choices": {
          "type": "array",
          "minItems": 1,
          "maxItems": 1,
          "items": {
            "type": "object",
            "required": ["index", "message", "finish_reason"],
            "additionalProperties": false,
            "properties": {
              "index": { "const": 0 },
              "message": { "$ref": "#/$defs/ChatMessage", "properties": {"role": {"const": "assistant"}} },
              "finish_reason": { "enum": ["stop", "length", "tool_calls"] },
              "logprobs": { "type": "null" }
            },
            "if": { "properties": {"finish_reason": {"const": "tool_calls"}} },
            "then": { "properties": {"message": {"required": ["tool_calls"]}} },
            "else": { "properties": {"message": {"properties": {"tool_calls": false}}} }
          }
        }
      }
    },
    "CompletionChunk": {
      "type": "object",
      "required": ["id", "object", "model", "created", "choices"],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id", "pattern": "^gen_" },
        "object": { "const": "text_completion" },
        "model": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "created": { "type": "integer", "minimum": 0, "maximum": 18446744073709551615 },
        "choices": {
          "type": "array",
          "minItems": 1,
          "maxItems": 1,
          "items": {
            "type": "object",
            "required": ["index", "text", "finish_reason", "logprobs"],
            "additionalProperties": false,
            "properties": {
              "index": { "const": 0 },
              "text": { "type": "string" },
              "finish_reason": { "enum": ["stop", "length", null] },
              "logprobs": { "type": "null" }
            }
          }
        }
      }
    },
    "CompletionResponse": {
      "type": "object",
      "required": ["id", "object", "model", "created", "choices"],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id", "pattern": "^gen_" },
        "object": { "const": "text_completion" },
        "model": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "created": { "type": "integer", "minimum": 0, "maximum": 18446744073709551615 },
        "choices": {
          "type": "array",
          "minItems": 1,
          "maxItems": 1,
          "items": {
            "type": "object",
            "required": ["index", "text", "finish_reason", "logprobs"],
            "additionalProperties": false,
            "properties": {
              "index": { "const": 0 },
              "text": { "type": "string" },
              "finish_reason": { "enum": ["stop", "length"] },
              "logprobs": { "type": "null" }
            }
          }
        }
      }
    },
    "ModelList": {
      "type": "object",
      "required": ["object", "data"],
      "additionalProperties": false,
      "properties": {
        "object": { "const": "list" },
        "data": {
          "type": "array",
          "minItems": 1,
          "maxItems": 1,
          "items": {
            "type": "object",
            "required": ["id", "object", "created", "owned_by", "weight_family"],
            "additionalProperties": false,
            "properties": {
              "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id", "pattern": "^mdl_" },
              "object": { "const": "model" },
              "created": { "type": "integer", "minimum": 0, "maximum": 18446744073709551615 },
              "owned_by": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
              "weight_family": { "enum": ["trellis", "block_quant"] }
            }
          }
        }
      }
    },
    "ServerInfo": {
      "type": "object",
      "required": ["device_name", "tier", "model_id", "weight_family", "effective_wired_cap_bytes", "headroom_bytes"],
      "additionalProperties": false,
      "properties": {
        "device_name": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "tier": { "enum": ["metal3_simdgroup", "metal4_tensor_ops"] },
        "model_id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id", "pattern": "^mdl_" },
        "weight_family": { "enum": ["trellis", "block_quant"] },
        "effective_wired_cap_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "headroom_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" }
      }
    },
    "ApiError": {
      "type": "object",
      "required": ["error"],
      "additionalProperties": false,
      "properties": { "error": {"$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/ErrorEnvelope"} }
    }
  }
}
```

---

## Implementation notes

```text
1. Implement crates/major-metal-metal/src/pressure.rs wrapping DISPATCH_SOURCE_TYPE_MEMORYPRESSURE behind a safe callback/channel port.
2. Implement crates/major-metal-cli (#![forbid(unsafe_code)]):
   - cli.rs: typed argument parser enforcing CLI_PROMPT_FILE_BYTES_MAX and valid enum options.
   - http.rs + sse.rs: bounded HTTP/1.1 parser enforcing HTTP_HEADER_BYTES_MAX, HTTP_BODY_BYTES_MAX, HTTP_CONNS_MAX, HTTP_QUEUE_DEPTH_MAX, and HTTP_READ_TIMEOUT_MS.
   - handlers.rs: validate request shapes and route errors before headers or as terminal stream events.
3. Add negative-space HTTP integration tests using mock ComputeBackend:
   - Oversized header (>64 KiB -> 431), oversized body (>16 MiB -> 413), queue overflow (>32 -> 429), simulated memory pressure critical (-> 503).
   - Verify normal and tool-call JSON, SSE reconstruction, stable IDs, one terminal marker, peer disconnect, queue timeout, post-header failure and pressure recovery.
```

---

## Merge plan

1. After implementation verification and `Implemented` status, create the declared new pages from their quoted blocks. Remove quote markers, stamp the merge date and rebase global links from `../` to `../../`. Rebase the engine schema to its local filename. Link only existing sibling pages and retain later page names as plain text until those pages exist.
2. Apply both replacement rows to `00-overview.md`. Link each new filename to its sibling page and stamp the merge date. Add those pages to the engine index and the global index under the engine package. Apply the global-page blocks and stamp those pages with the merge date.
3. Fold the fragment into the engine schema's `$defs` without overwrites. Validate all references, constraints and examples against the shared and combined schemas.
4. Set this proposal to `Merged`, add `**Merged:** YYYY-MM-DD` and move it to `.specs/changes/merged/`. Rebase its relative links one directory deeper. Replace the pending index row with a history link.
5. Check all links, package status rows and the dependency references of remaining proposals.

## Assumptions and open questions

**Assumptions**

- `major-metal-cli` runs as a single local process per model instance on macOS.

**Decisions**

- *Pressure backpressure.* **Reject queued and incoming inference on critical pressure.** This frees shared memory while protecting active lanes.
- *Request limits.* **Bound HTTP bodies at 16 MiB and local prompt files at 64 MiB.** Network clients compete for memory across concurrent connections.

**Open questions**

- *Structured log format.* Should `telemetry.rs` emit human-readable lines to `stderr` by default with an opt-in `--log-json` flag, or always emit NDJSON when running `serve` and `serve-pool`?
