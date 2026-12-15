# Server Configuration & HTTP API

`major-metal serve` and `major-metal serve-pool` run an HTTP/1.1 server with Server-Sent Events (SSE) streaming, OpenAI-compatible completion routes, a native `/generate` route with telemetry, and diagnostics endpoints.

> **Security notice:** The server has **no authentication and no TLS**. By default it binds only to loopback (`127.0.0.1:8080`). Non-loopback binds (e.g., `0.0.0.0:8080`, `[::]:8080`) are rejected unless `--allow-remote` is passed explicitly on the command line. Keep remote listeners on a trusted private network or behind an authenticating reverse proxy.

---

## TOML Configuration (`server.toml` / `config.toml`)

Server settings can be stored in a flat TOML file up to **64 KiB**.

```toml
# ~/.config/major-metal/config.toml (or ./server.toml)
model = "/Users/you/.local/share/major-metal/models/Majorana-1-1.5bpw.gguf"
context = 4096
kv4 = true
lanes = 1
bind = "127.0.0.1:8080"
```

### Rules
- **Key names:** Use the long CLI flag name with underscores instead of hyphens (for example, `top_k_pages = 64`, `sparse_leaders = "cross_pass_4"`, `ikv_dir = ".local/chunks"`, `router_index = ".local/router.idx"`, `max_active_tokens = 1024`).
- **Types:** Booleans for switches (`kv4 = true`), integers for counts (`context = 4096`), strings for paths, `bind`, `sparse_leaders`, and `anchor_chunk_label`.
- **Relative paths:** Paths inside a config file are resolved relative to the **config file's directory**. Paths passed as CLI flags are resolved relative to your **current working directory**.
- **Precedence:** Explicit CLI flags override settings in the TOML file, including conflicting KV cache switches (for example, `mm serve --sparse --kv-disk-spill` overrides `kv4 = true` in the config file).
- **Discovery (`serve` only):** When neither `--config` nor `--model` is supplied, `serve` checks `./server.toml` first and then `~/.config/major-metal/config.toml`. Passing `-m`/`--model` without `--config` skips automatic discovery. `serve-pool` requires `--config FILE` explicitly if you want TOML configuration.
- **Forbidden keys:** `allow_remote`, `config`, `help`, and `version` are rejected in TOML files. Remote access can only be enabled on the command line via `--allow-remote`.

See the **[Configuration File Reference](config-reference.md)** for every supported TOML key, type, valid range, conflict matrix, and annotated `serve` / `serve-pool` examples.

---

## Diagnostics & Discovery Endpoints

All `GET` endpoints return `200 OK` with `Content-Type: application/json`.

### `GET /health`

Reports server readiness, lane utilization, queue depth, macOS memory pressure state, and live Metal wired memory.

```sh
curl -fsS http://127.0.0.1:8080/health
```

```json
{
  "status": "ready",
  "active_lanes": 0,
  "max_lanes": 1,
  "queued_requests": 0,
  "memory_pressure": "normal",
  "wired_memory_bytes": 5192482816
}
```

- `status`: `"ready"` (normal), `"degraded"` (`memory_pressure == "warning"`), or `"overloaded"` (admission closed under `critical` pressure or budget recheck failure).
- `memory_pressure`: `"normal"`, `"warning"`, or `"critical"`.

### `GET /info`

Reports Apple Silicon device name, active Metal tier (`metal3_simdgroup` or `metal4_tensor_ops`), loaded model ID, weight family (`trellis` or `block_quant`), wired memory cap, and headroom.

```sh
curl -fsS http://127.0.0.1:8080/info
```

### `GET /v1/models`

OpenAI-compatible model listing returning the exact `id` string required by `/v1/chat/completions` and `/v1/completions`.

```sh
curl -fsS http://127.0.0.1:8080/v1/models
```

```json
{
  "object": "list",
  "data": [
    {
      "object": "model",
      "id": "mdl_...",
      "created": 1765800000,
      "owned_by": "local",
      "weight_family": "trellis"
    }
  ]
}
```

---

## Inference Endpoints

All `POST` endpoints expect `Content-Type: application/json`, a valid `Content-Length` header (chunked `Transfer-Encoding` and `Content-Encoding` are rejected), and unknown JSON fields are rejected with `400 Bad Request`.

When `temperature > 0` (the default `1.0`), each request is seeded from fresh system entropy; pass `"temperature": 0` for deterministic greedy decoding.

### `POST /v1/chat/completions`

OpenAI-compatible chat completions with optional SSE streaming and function tool calling.

**Accepted JSON fields:**
- `model` *(string, required)* — Must match the `id` returned by `GET /v1/models`.
- `messages` *(array, required, non-empty)* — Objects with `role` (`"system"`, `"user"`, `"assistant"`, `"tool"`), `content` (string, or `null` on an assistant message that carries `tool_calls`), optional `tool_calls` (on `"assistant"`), and required `tool_call_id` (on `"tool"`).
- `max_tokens` *(integer `1..=65536`, optional)* — Defaults to remaining context (capped at `65536`).
- `temperature` *(number `>= 0`, optional, default `1.0`)*
- `top_p` *(number `(0, 1]`, optional, default `1.0`)*
- `stream` *(boolean, optional, default `false`)* — When `true`, responds with `text/event-stream` SSE deltas ending in `data: [DONE]`.
- `tools` *(array, optional, max `128`)* — OpenAI function tool declarations (`{"type":"function","function":{"name":"...","description":"...","parameters":{...}}}`). Callers execute tools locally and send results back as a `role: "tool"` message with the matching `tool_call_id`.

**Example (streaming):**

```sh
ID=$(curl -fsS http://127.0.0.1:8080/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')

curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"$ID\",
    \"messages\": [
      {\"role\": \"system\", \"content\": \"Be brief.\"},
      {\"role\": \"user\", \"content\": \"What is APFS copy-on-write?\"}
    ],
    \"max_tokens\": 128,
    \"temperature\": 0.7,
    \"stream\": true
  }"
```

**Using with the OpenAI Python SDK:**

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
model_id = client.models.list().data[0].id

resp = client.chat.completions.create(
    model=model_id,
    messages=[{"role": "user", "content": "Hello from Python!"}],
    max_tokens=64,
    temperature=0,
)
print(resp.choices[0].message.content)
```

---

### `POST /v1/completions`

OpenAI-compatible raw text completions (no chat template wrapping).

**Accepted JSON fields:** `model` *(required)*, `prompt` *(non-empty string, required)*, `max_tokens`, `temperature`, `top_p`, `stream`.

```sh
curl -N http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$ID\",\"prompt\":\"Hello\",\"max_tokens\":16,\"temperature\":0,\"stream\":true}"
```

---

### `POST /generate`

Native single-response JSON endpoint returning both `text`, `thinking`, and prefill/decode telemetry.

**Accepted JSON fields:**
- `prompt` *(non-empty string, required)*
- `max_tokens` *(integer `1..=65536`, required)*
- `temperature` *(number `>= 0`, required)*
- `top_p` *(number `(0, 1]`, optional, default `1.0`)*
- `top_k` *(integer `0..=1024`, optional, default `0`)*
- `effort` *(string, optional, default `"high"`)* — `"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"`, or `"xhigh"`.
- `use_prefix` *(boolean, optional, default `true`)* — Whether to mount the configured `--ikv` or `serve-pool` routed prefix for this request.
- `stream` *(boolean, optional, must be `false` if present)*

**Example:**

```sh
curl -fsS http://127.0.0.1:8080/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","max_tokens":32,"temperature":0,"effort":"none"}'
```

```json
{
  "id": "gen_...",
  "text": "...",
  "thinking": "",
  "prompt_tokens": 18,
  "completion_tokens": 32,
  "prefill_ms": 112.4,
  "decode_tok_s": 9.4
}
```

---

## Limits & Error Responses

### Built-in Server Limits

| Limit | Value |
| --- | --- |
| Max concurrent TCP connections | `64` |
| Max queued inference requests | `32` |
| Max request header block | `64 KiB` (`128` headers) |
| Max request JSON body | `16 MiB` (max JSON depth `64`) |
| Max response / SSE event size | `16 MiB` |
| Max `max_tokens` per request | `65,536` |
| Max function tools per request | `128` |
| Read / write / queue timeouts | `30 s` (`5 s` per-read idle timeout) |
| SSE heartbeat interval | `15 s` (`: keep-alive`) |

### Error Envelopes

Versioned routes (`/v1/*`) wrap errors in `{"error":{"code":"...","message":"..."}}`; native routes (`/generate`, `/health`, `/info`) return `{"code":"...","message":"..."}`.

| HTTP Status | `code` | Meaning |
| --- | --- | --- |
| `400 Bad Request` | `invalid_request` | Malformed JSON, unknown field, invalid parameter range, or prompt + `max_tokens` exceeds context. |
| `400 Bad Request` | `unknown_model` | `model` field does not match the loaded model ID from `/v1/models`. |
| `413 Payload Too Large` | `body_too_large` | `Content-Length` exceeds `16 MiB`. |
| `429 Too Many Requests` | `queue_full` | All lanes are busy and the 32-slot queue is full or timed out after `30 s`. |
| `431 Request Header Fields Too Large` | `header_too_large` | Header block exceeds `64 KiB` or `128` headers. |
| `503 Service Unavailable` | `memory_pressure_critical` | macOS reported critical memory pressure; inference admission is paused until pressure returns to normal. |
| `503 Service Unavailable` | `capacity` | Connection cap (`64`), request-memory budget, or GPU allocation capacity reached. |
| `500 Internal Server Error` | `internal` | Unexpected runtime or generation failure. |
