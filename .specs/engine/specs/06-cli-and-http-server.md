# 06 — CLI and OpenAI-Compatible HTTP Server

**Status:** Draft · **Date:** 2026-12-25 · **Owner:** antstanley · **Scope:** crates/*

**Implementation:** The CLI provides all nine commands (`init`, `update`/`upgrade`, `run`, `chat`, `bench`, `pack`, `check`, `serve`, `serve-pool`). The loopback integration test exercises the six HTTP routes. The [scope summary](00-overview.md#scope-summary) tracks implementation status.

**Read first:** Global rules live in [`.specs/architecture-principles.md`](../../architecture-principles.md) and [`.specs/development-guidelines.md`](../../development-guidelines.md). Domain entities live in [`01-domain-model.md`](01-domain-model.md), Metal runtime in [`03-metal-trellis-runtime.md`](03-metal-trellis-runtime.md), and Macro-RAG pool in [`05-macro-rag-and-router.md`](05-macro-rag-and-router.md).

This page defines the `major-metal-cli` composition root (`#![forbid(unsafe_code)]`): CLI subcommands, HTTP/SSE endpoints, explicit network and payload bounds, and macOS memory-pressure response.

---

## Responsibilities

1. Parse and validate CLI subcommands (`CliSubcommand`: `init`, `update`, `run`, `chat`, `bench`, `pack`, `check`, `serve`, `serve_pool`) and map flags to typed core configuration structs.
2. Expose a bounded HTTP/1.1, HTTP/2, and HTTP/3 (QUIC) server with optional TLS 1.3 and SSE streaming compatible with OpenAI chat/completion clients and `major-metal` diagnostic probes.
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
| `HTTP_CONNS_MAX` | `64` | Maximum concurrent open TCP and QUIC connections. Above the cap, a plain-TCP-only listener answers `503`, a TLS-enabled TCP listener drops the connection, and QUIC refuses it |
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
| `HTTP2_MAX_CONCURRENT_STREAMS` | `8` | Maximum concurrent HTTP/2 request streams per TCP connection |
| `HTTP3_MAX_CONCURRENT_STREAMS` | `8` | Maximum concurrent bidirectional HTTP/3 request streams per QUIC connection |
| `HTTP3_IDLE_TIMEOUT_MS` | `30_000` | QUIC transport idle timeout and maximum time an HTTP/3 connection may stay open with no active request (`HTTP_READ_TIMEOUT_MS`). The server sends QUIC keep-alive pings every third of this value |
| `TLS_PEM_BYTES_MAX` | `1_048_576` (`1 MiB`) | Maximum TLS PEM certificate or private key file size |
| `UPDATE_METADATA_BYTES_MAX` | `1_048_576` (`1 MiB`) | Maximum GitHub release metadata JSON payload read by `update` |
| `UPDATE_CHECKSUM_BYTES_MAX` | `4_096` (`4 KiB`) | Maximum BLAKE3 checksum sidecar file size read by `update` |
| `UPDATE_BINARY_BYTES_MAX` | `134_217_728` (`128 MiB`) | Maximum release binary size downloaded by `update` |
| `UPDATE_ASSETS_MAX` | `64` | Maximum release assets scanned in one GitHub release response |

Charge live bodies, parsed data, queued requests and output buffers to the host budget as they grow. Reject work before exceeding the aggregate budget even when a per-request limit allows it. Admission checks the connection cap first, then headers, body size, JSON, model, sampling options and total context including any mounted prefix. Queue only validated work. A peer disconnect or timeout cancels queued work and drains active buffers before reuse.

### CLI subcommands (`CliSubcommand`)

| Subcommand | Purpose | Key flags |
|---|---|---|
| `init` | Interactive memory check, verified model download, and server config setup | `--config` |
| `update` (`upgrade`) | Check GitHub Releases and replace the Apple Silicon binary after confirmation | `--check`, `-y`/`--yes` |
| `run` | Single-shot generation from `-p` or `-f` | `-m`, `--kv4`, `--kv8`, `--sparse`, `--effort`, `--greedy`, `--temp`, `--loopcd` |
| `chat` | Interactive multi-turn REPL preserving KV cache | `-m`, `-c`, `--kv4`, `--system`, `--hide-thinking`, `--effort` |
| `bench` | Cold load, prefill, single-stream, and multi-lane throughput benchmark | `-m`, `-n`, `--lanes`, `--kv4`, `--sparse`, `--json` |
| `pack` | Offline BOS-stripped `IKV1` cartridge compiler | `-m`, `-f`, `-o`, `--kv4`, `--bos-strip`, `--label` |
| `check` | Numerical parity verifier against `llama.cpp-mach` / `llama.cpp` reference dumps (GGUF families only) | `-m`, `--ref`, `--max-kl` |
| `serve` | Single-model or `SharedPrefix` OpenAI-compatible HTTP/SSE server | `-m`, `--bind`, `--lanes`, `--ikv`, `--kv4`, `--sparse` |
| `serve_pool` (`serve-pool`) | Stacked `Router v2` + Paged-KV Macro-RAG server over chunked `.ikv` pool | `-m`, `--ikv-dir`, `--router-index`, `--ram-budget-gib`, `--slab-pages`, `--far-v-u3`, `--sparse-leaders` |

The command spelling `serve-pool` maps to `CliSubcommand.serve_pool`, and `upgrade` is a visible alias for `update`. Both servers accept `--bind`, `--allow-remote`, `--lanes`, `--http2`, `--http3`, `--tls-cert`, `--tls-key`, and `--tls-self-signed`. Reject conflicting KV modes, conflicting TLS modes (`--tls-self-signed` with `--tls-cert`/`--tls-key`), `--http3` without TLS, `--tls-self-signed` on non-loopback binds, a nonpositive context, lane counts outside `1..=16` and simultaneous file and inline prompts. Map `--sparse-leaders 8` to `full_8`, `4` to `basin_4` and `cross_pass_4` to the cross-pass schedule. A parity override may tighten the required KL threshold.

`update` rejects `--check` combined with `-y`/`--yes`. It queries the official GitHub Releases API over HTTPS only, rejects draft or prerelease tags, validates that asset URLs belong to `antstanley/major-metal` for the resolved tag, prompts for confirmation unless `--yes` is passed, stages the download beside the canonicalized executable path (preserving symlinks such as `mm -> major-metal`), verifies size, BLAKE3 digest (`.blake3` sidecar), and `--version` output before atomically replacing the binary, and maps failures to `ErrorEnvelope` code `update_failed`. Releases also continue publishing `.sha256` for the shell `install.sh` script.

**Neutrino-2 in `init`.** The catalog lists Neutrino-2 as download `4`, after the unrestricted models, followed by the local file (`5`, the default) and settings (`6`) options. The entry pins these files from the Hugging Face repository `FermionResearch/Neutrino-2` at revision `8b242b071c7ff77d34a57c42deb4450d36ce7c27`:

| File | Bytes | SHA-256 |
|---|---:|---|
| `tokenizer.json` | 26,178,678 | `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6` |
| `neutrino-2-mac.weights` | 4,841,920,896 | `08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2` |

- `init` stores both files in `models/Neutrino-2/`. It downloads and verifies them in the order shown, each through its own temporary file. It reuses a verified file and never overwrites a file that fails verification.
- If a download fails, `init` keeps any file that it already verified, removes the directory if it is empty and leaves the config unchanged. The next run continues with the missing file.
- The menu shows the sum of both sizes as the download size. The memory estimate uses the weights file and `FV51_CONVERTED_BYTES`.
- `init` never marks a model with restricted terms as `Recommended`. The recommendation is the largest unrestricted model that fits.
- Before it downloads a restricted model, `init` prints the licence summary and link and asks for confirmation. The default answer is no, which returns to the menu. This question comes after the over-budget question, if both apply. `init` skips it when both verified files already exist.
- The local file option accepts a GGUF or `neutrino-2-mac.weights`. For a path that ends in `.weights`, `init` reminds the user to place `tokenizer.json` beside it if that file is absent.

**Effort.** `chat --effort` and `/generate` use the default of the loaded chat profile when the caller sets no effort. `/v1/chat/completions` always uses that default. `run` without `--effort` still means raw continuation.

**`check`.** After the command validates its flags, it reads only the magic of the model file. It rejects an `fv51` file with `invalid_argument` and the message `check has no reference engine for Neutrino-2.` It does this before it opens the reference file, loads the model or creates a Metal device.

`/info` and `/v1/models` report `weight_family = "fv51"`.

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
| `POST` | `/generate` | `GenerateRequest` → `GenerateResponse` or SSE events | Native JSON or SSE stream with thinking, text, and telemetry |
| `GET` | `/v1/models` | `ModelList` | Loaded model and weight family |
| `GET` | `/info` | `ServerInfo` | Device name, selected tier, model and budget summary |
| `GET` | `/health` | `ServerHealth` | Readiness, active lanes, queue depth and pressure |

The supported subset follows the public [chat](https://developers.openai.com/api/reference/resources/chat), [text completion](https://developers.openai.com/api/reference/resources/completions) and [model list](https://developers.openai.com/api/reference/resources/models/methods/list) contracts. Each versioned completion request selects one loaded model and returns one choice with index zero. Reject unsupported fields and unknown models. The default is non-streaming.

For versioned completion requests with omitted sampling controls, use temperature `1` and `top_p = 1`. Omitted output length is bounded by the remaining context and the generation cap.

`ChatMessage` supports text turns and assistant function calls. Each `FunctionTool` describes a function. An assistant turn carries at most 128 calls, indexed from 0 to 127 in the stream. Each `FunctionCall` has an ID, name and arguments encoded as a JSON string. Normalize absent or null assistant content to empty text only with calls. Check reply IDs against outstanding calls. Validate names and arguments before handing them to clients. The server does not execute tools.

Chat JSON uses `choices[0].message`. Chat SSE uses `choices[0].delta`, including indexed function argument fragments. Text completions use `choices[0].text`. Keep `id`, `model` and `created` (Unix seconds) fixed throughout a generation.

Stream UTF-8 `text/event-stream` events as `data: <JSON>` followed by a blank line. Intermediate choices have null `finish_reason`. Emit one terminal choice, then `data: [DONE]` and a blank line. Heartbeats are SSE comments.

Before committing headers, use `400` for invalid inputs, `413` for oversized bodies, `431` for oversized headers, `429` for a full or expired queue, `503` for unavailable capacity and `500` for internal errors. Native endpoints return `ErrorEnvelope` directly. Versioned endpoints wrap it as `ApiError.error`. After streaming starts, report failures in a final data event matching the route's error shape (`ApiError` for `/v1/*`, `ErrorEnvelope` for `/generate`) when writable, then close without a success marker.

`/generate` requires a nonempty prompt, `temperature` and `max_tokens`. It returns JSON by default and supports SSE streaming when `stream: true`. Native SSE streams emit `{"id","thinking"}` and `{"id","text"}` delta events, one terminal telemetry event (`id`, `finish_reason`, `prompt_tokens`, `completion_tokens`, `prefill_ms`, `decode_tok_s`), and `data: [DONE]`. `ServerInfo` omits local paths and tensor descriptors. `ServerHealth` requires `active_lanes <= max_lanes`. Readiness remains observable during overload.

Default bind address is `127.0.0.1:8080`. Binding to non-loopback addresses (`0.0.0.0`) logs an explicit security notice and requires `--allow-remote`.

### Transport protocols and TLS 1.3

- **HTTP/1.1 (default):** Runs over plain TCP on `--bind`. When TLS is configured, also serves HTTPS HTTP/1.1 via ALPN `http/1.1`.
- **HTTP/2 (`--http2`):** Served over TLS 1.3 via ALPN `h2` when TLS is configured, and via cleartext prior-knowledge `h2c` on plain TCP or loopback binds. Bounded by `HTTP2_MAX_CONCURRENT_STREAMS` (`8`) and `HTTP_HEADER_BYTES_MAX` (`64 KiB`).
- **HTTP/3 (`--http3`):** Served over QUIC/UDP on the exact same resolved `--bind` port alongside TCP. Requires TLS 1.3 (`--tls-cert` + `--tls-key`, or `--tls-self-signed` on loopback). Advertises `Alt-Svc: h3=":<port>"; ma=86400` on HTTP/1.1 and HTTP/2 responses. Bounded by `HTTP3_MAX_CONCURRENT_STREAMS` (`8`), `HTTP3_IDLE_TIMEOUT_MS` (`30_000`), and `HTTP_HEADER_BYTES_MAX`.
- **Connection lifetime:** A queued or generating request keeps its connection open even when no bytes flow. QUIC keep-alive pings prevent a transport idle timeout during silent generations. HTTP/2 and HTTP/3 connections close after one full idle period (`HTTP_READ_TIMEOUT_MS` / `HTTP3_IDLE_TIMEOUT_MS`) with no active or just-finished request, so keep-alive pings cannot pin an `HTTP_CONNS_MAX` slot.
- **Disconnect detection:** HTTP/1.1 treats TCP EOF and, over TLS, a `close_notify` alert as a peer disconnect. HTTP/2 treats `RST_STREAM` or connection loss as a disconnect. HTTP/3 treats connection loss as a disconnect. A single HTTP/3 stream cancellation (`STOP_SENDING`) is observed only at the next response write, because `h3` does not expose it earlier, so a cancelled non-streaming HTTP/3 request runs to completion.
- **TLS 1.3 security:** Disables 0-RTT early data (`max_early_data_size = 0`) to prevent POST replay. On non-loopback binds with TLS configured, TCP drops cleartext connections. On loopback binds, TCP multiplexes TLS and cleartext so local HTTP/1.1, `h2c`, HTTPS HTTP/1.1, HTTPS HTTP/2, and HTTP/3 share one port cleanly. `--tls-self-signed` is rejected on non-loopback binds and logs its leaf certificate SHA-256 hex fingerprint.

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
crates/major-metal-cli/src/{main.rs, cli.rs, init.rs, init/, update.rs, update/, http.rs, http2.rs, http3.rs, tls.rs, sse.rs, handlers.rs, source.rs, telemetry.rs}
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

- *Neutrino-2 menu position.* **List it last and never recommend it automatically.** Its licence limits commercial use, so the user must choose it knowingly.
- *Neutrino-2 context.* **Keep the engine context limit.** The publisher states support for 131,072 tokens, while the file header declares 1,048,576. The [validation notes](../../../docs/validation.md) give the tested value.

**Open questions**
- *CLI parser crate.* The CLI uses `clap` derive for typed values and flag conflicts.
- *Optional bearer token auth.* If `--allow-remote` is passed, should `--api-key-env` be required so remote binds never run unauthenticated?
