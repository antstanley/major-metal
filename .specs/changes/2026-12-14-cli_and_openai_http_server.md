# Change: CLI Surface, OpenAI-Compatible HTTP/SSE Server, and macOS Memory-Pressure Guard

**Status:** Proposed · **Date:** 2026-12-14 · **Owner:** antstanley · **Target:** crates/*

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
| [`.specs/engine/specs/00-overview.md`](../engine/specs/00-overview.md) | Update `Detail pages` and `Scope summary` to list `06-cli-and-http-server.md` |
| [`.specs/engine/specs/canonical-types.schema.json`](../engine/specs/canonical-types.schema.json) | Add `$defs` for `CliSubcommand`, `GenerateRequest`, `GenerateResponse`, `ChatCompletionRequest`, `ChatCompletionChunk`, `ServerHealth`, and `MemoryPressureState` |

---

## Proposed changes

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
> 3. Translate every crate error into a stable `ErrorEnvelope` JSON body with explicit HTTP status codes (`400`, `413`, `429`, `431`, `500`, `503`).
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
> ### Boundary port and response IDs
>
> ```rust
> pub trait MemoryPressureObserver: Send + Sync {
>     fn current_state(&self) -> MemoryPressureState;
>     fn subscribe(&self, on_change: Box<dyn Fn(MemoryPressureState) + Send + Sync>) -> Result<(), CoreError>;
> }
> ```
>
> `GenerateResponse` carries a `gen_<uuid7>` identifier and `ChatCompletionChunk` carries a `chk_<uuid7>` identifier matching global `$defs/Id`.
>
> ### HTTP routes
>
> | Method | Path | Request / Response schema | Purpose |
> |---|---|---|---|
> | `POST` | `/v1/chat/completions` | `ChatCompletionRequest` -> JSON or SSE `ChatCompletionChunk` | OpenAI-compatible chat and tool-use endpoint |
> | `POST` | `/v1/completions` | `GenerateRequest` -> `GenerateResponse` or SSE | OpenAI-compatible raw completion endpoint |
> | `POST` | `/generate` | `GenerateRequest` -> `GenerateResponse` | Direct engine generation with full `inky_stats` telemetry |
> | `GET` | `/v1/models` | OpenAI model list JSON | Exposes loaded `ModelManifest` ID and weight family |
> | `GET` | `/info` | `AppleSiliconDevice` + `MemoryBudget` + `ModelManifest` summary | Machine-readable capability and memory-budget probe |
> | `GET` | `/health` | `ServerHealth` | Readiness, active lanes, queue depth, and `MemoryPressureState` |
>
> Default bind address is `127.0.0.1:8080`. Binding to non-loopback addresses (`0.0.0.0`) logs an explicit security notice and requires `--allow-remote`.
>
> ---
>
> ## Lifecycle: macOS memory-pressure guard
>
> ```text
>   [normal] ──(GCD WARN)──> [warning] ──(GCD CRITICAL)──> [critical]
>      ^                        │  evict cold RAM chunks       │  reject new HTTP (503)
>      │                        │  keep active lanes alive     │  evict all non-pinned chunks
>      +────(GCD NORMAL)────────┴──────────────────────────────+
> ```
>
> - **`normal`**: full operation within `MemoryBudget`.
> - **`warning`**: `cartridge_pool` immediately drops unpinned cold `.ikv` chunks from unified RAM and logs a structured warning event; in-flight decode continues uninterrupted.
> - **`critical`**: HTTP server returns `503 Service Unavailable` (`ErrorEnvelope { code: "memory_pressure_critical" }`) for new requests, evicts all non-active chunks, and resumes admitting traffic once macOS signals `normal`.
>
> ---
>
> ## Implementation layout
>
> ```text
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
> - *Separate `GenerateRequest` and `ChatCompletionRequest` boundary types.* **Keeps OpenAI wire compatibility decoupled from direct benchmark/diagnostic telemetry (`/generate`).**
>
> **Open questions**
> - *CLI parser crate.* Should `major-metal-cli` use a zero-dependency hand-written argument parser (strictly matching `inky-lambda`'s tiny compile footprint) or `clap` with derive macros?
> - *Optional bearer token auth.* If `--allow-remote` is passed, should `--api-key-env` be required so remote binds never run unauthenticated?

### `.specs/engine/specs/00-overview.md` → Detail pages (Modify)

> Replace the `2026-12-14-cli_and_openai_http_server.md` row in `Detail pages` with a direct link to [`06-cli-and-http-server.md`](06-cli-and-http-server.md).

### `.specs/engine/specs/00-overview.md` → Scope summary (Modify)

> Update the `CLI subcommands, OpenAI HTTP/SSE server, macOS memory-pressure guard` row in `Scope summary` from `Not yet implemented` to `Implemented in major-metal-cli and major-metal-metal`.

### `.specs/engine/specs/canonical-types.schema.json` → `$defs` (Add)

> Fold the seven `$defs` from `Type changes` below into `.specs/engine/specs/canonical-types.schema.json`.

---

## Type changes

```json
{
  "$comment": "Fragment for 2026-12-14-cli_and_openai_http_server. Folds into .specs/engine/specs/canonical-types.schema.json on merge.",
  "$defs": {
    "CliSubcommand": {
      "type": "string",
      "enum": ["run", "chat", "bench", "pack", "check", "serve", "serve_pool"]
    },
    "MemoryPressureState": {
      "type": "string",
      "enum": ["normal", "warning", "critical"]
    },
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
        "stream": { "type": "boolean" }
      }
    },
    "GenerateResponse": {
      "type": "object",
      "required": ["id", "text", "thinking", "prompt_tokens", "completion_tokens", "prefill_ms", "decode_tok_s"],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id" },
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
        "messages": {
          "type": "array",
          "minItems": 1,
          "items": {
            "type": "object",
            "required": ["role", "content"],
            "additionalProperties": true,
            "properties": {
              "role": { "type": "string", "enum": ["system", "user", "assistant", "tool"] },
              "content": { "type": "string" }
            }
          }
        },
        "max_tokens": { "type": "integer", "minimum": 1, "maximum": 65536 },
        "temperature": { "type": "number", "minimum": 0.0 },
        "top_p": { "type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0 },
        "stream": { "type": "boolean" }
      }
    },
    "ChatCompletionChunk": {
      "type": "object",
      "required": ["id", "model", "created_at", "delta_content", "finish_reason"],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id" },
        "model": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "created_at": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Timestamp" },
        "delta_content": { "type": "string" },
        "delta_thinking": { "type": "string" },
        "finish_reason": { "type": ["string", "null"], "enum": ["stop", "length", "tool_calls", null] }
      }
    },
    "ServerHealth": {
      "type": "object",
      "required": [
        "status",
        "active_lanes",
        "max_lanes",
        "queued_requests",
        "memory_pressure",
        "wired_memory_bytes"
      ],
      "additionalProperties": false,
      "properties": {
        "status": { "type": "string", "enum": ["ready", "degraded", "overloaded"] },
        "active_lanes": { "type": "integer", "minimum": 0, "maximum": 16 },
        "max_lanes": { "type": "integer", "minimum": 1, "maximum": 16 },
        "queued_requests": { "type": "integer", "minimum": 0, "maximum": 32 },
        "memory_pressure": { "$ref": "#/$defs/MemoryPressureState" },
        "wired_memory_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" }
      }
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
   - handlers.rs: thin route dispatchers returning typed ErrorEnvelope JSON on every failure path.
3. Add negative-space HTTP integration tests using mock ComputeBackend:
   - Oversized header (>64 KiB -> 431), oversized body (>16 MiB -> 413), queue overflow (>32 -> 429), simulated memory pressure critical (-> 503).
```

---

## Merge plan

1. Create `.specs/engine/specs/06-cli-and-http-server.md` from the `Proposed changes` block above.
2. Apply the `Detail pages` and `Scope summary` modifications to `.specs/engine/specs/00-overview.md` and bump its `**Date:**`.
3. Fold all seven `$defs` from `Type changes` into `.specs/engine/specs/canonical-types.schema.json`.
4. Update `.specs/engine/README.md` to list `06-cli-and-http-server.md` (and append `gen_` and `chk_` to `01-domain-model.md`'s ID prefix table once merged).
5. Flip this file's `**Status:**` to `Merged`, stamp `**Merged:** YYYY-MM-DD`, move it to `.specs/changes/merged/`, and update `.specs/README.md`.

---

## Assumptions and open questions

**Assumptions**

- `major-metal-cli` runs as a single local process per model instance on macOS.

**Decisions**

- *Explicit `503` backpressure on macOS `critical` memory pressure.* **Protects interactive desktop stability and active decode lanes on `8 GB` Macs rather than allowing macOS jetsam to terminate the process.**
- *Strict `16 MiB` HTTP body cap vs. `64 MiB` local `-f` file cap.* **Prevents unbounded heap spikes from untrusted HTTP payloads while still supporting multi-million-token local NIAH benchmark files.**

**Open questions**

- *Structured log format.* Should `telemetry.rs` emit human-readable lines to `stderr` by default with an opt-in `--log-json` flag, or always emit NDJSON when running `serve` and `serve-pool`?
