# Server & HTTP API

Use this guide to connect apps, scripts, and OpenAI SDKs to `major-metal serve` and `major-metal serve-pool`.

The server speaks HTTP/1.1 with **Server-Sent Events (SSE)** for token-by-token streaming.

> **Security notice:** The server has **no authentication and no TLS encryption**. By default it listens only on your Mac's loopback address (`127.0.0.1:8080`), which other computers cannot reach. To listen on another address, pass `--allow-remote` explicitly on the command line and stay on a trusted private network or behind an authenticating reverse proxy.

---

## Configuring the Server

`mm serve` loads settings from a flat TOML file (up to 64 KiB):

```toml
model = "/Users/you/.local/share/major-metal/models/Majorana-1-1.5bpw.gguf"
context = 4096
kv4 = true
lanes = 1
bind = "127.0.0.1:8080"
```

- Without `--config` or `--model`, `mm serve` reads `./server.toml` first and then `~/.config/major-metal/config.toml`.
- Flags passed on the command line override the file.
- `allow_remote` is forbidden in config files and must be passed on the command line.

See the **[Configuration File Reference](config-reference.md)** for all 24 TOML keys, path rules, CLI override rules, and complete `serve` / `serve-pool` examples.

---

## Health, Device Info & Model Discovery (`GET`)

All `GET` endpoints return `200 OK` with `Content-Type: application/json`.

### `GET /health`

Check whether the server can accept inference requests right now, how many lanes are busy, and whether macOS is under memory pressure:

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

- `status`: `"ready"` (normal), `"degraded"` (macOS memory warning), or `"overloaded"` (inference paused during critical memory pressure).
- `memory_pressure`: `"normal"`, `"warning"`, or `"critical"`.

### `GET /info`

Inspect your Apple Silicon GPU name, active Metal tier (`metal3_simdgroup` or `metal4_tensor_ops`), loaded model ID, weight format (`trellis` or `block_quant`), wired memory cap, and remaining headroom:

```sh
curl -fsS http://127.0.0.1:8080/info
```

### `GET /v1/models`

Retrieve the exact `id` string required in the `"model"` field of `/v1/chat/completions` and `/v1/completions`:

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

## Generating Text (`POST`)

Rules shared by all `POST` endpoints:
- Send `Content-Type: application/json` and an exact `Content-Length` header (chunked `Transfer-Encoding` and compressed `Content-Encoding` are rejected).
- Send only the documented JSON fields; unknown fields return `400 Bad Request`.
- When `temperature > 0` (the default `1.0`), each request draws fresh random entropy. Pass `"temperature": 0` for deterministic output.

### `POST /v1/chat/completions`

OpenAI-compatible chat endpoint supporting SSE streaming and function tool calling.

| Field | Required | Default | Description |
| --- | --- | --- | --- |
| `model` | Yes | — | Exact `id` from `GET /v1/models`. |
| `messages` | Yes | — | Non-empty array of message objects with `role` (`"system"`, `"user"`, `"assistant"`, or `"tool"`), `content` (string, or `null` when an `"assistant"` message has `tool_calls`), optional `tool_calls` (on `"assistant"`), and required `tool_call_id` (on `"tool"`). |
| `max_tokens` | No | Remaining context (up to `65536`) | Maximum tokens to generate (`1..=65536`). |
| `temperature` | No | `1.0` | Sampling temperature (`>= 0.0`; `0` is deterministic). |
| `top_p` | No | `1.0` | Nucleus sampling threshold (`(0.0, 1.0]`). |
| `stream` | No | `false` | When `true`, streams SSE `data: {...}` chunks ending in `data: [DONE]`. |
| `tools` | No | `[]` | Up to `128` OpenAI function definitions (`{"type":"function","function":{"name":"...","description":"...","parameters":{...}}}`). Execute any returned `tool_calls` in your app and send results back as `role: "tool"` with the matching `tool_call_id`. |

**Streaming `curl` example:**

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

**OpenAI Python SDK example:**

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
model_id = client.models.list().data[0].id

response = client.chat.completions.create(
    model=model_id,
    messages=[{"role": "user", "content": "Hello from Python!"}],
    max_tokens=64,
    temperature=0,
)
print(response.choices[0].message.content)
```

---

### `POST /v1/completions`

OpenAI-compatible raw text continuation (sends your prompt without chat formatting).

| Field | Required | Default | Description |
| --- | --- | --- | --- |
| `model` | Yes | — | Exact `id` from `GET /v1/models`. |
| `prompt` | Yes | — | Non-empty prompt string. |
| `max_tokens` | No | Remaining context (up to `65536`) | Maximum tokens to generate (`1..=65536`). |
| `temperature` | No | `1.0` | Sampling temperature (`>= 0.0`). |
| `top_p` | No | `1.0` | Nucleus sampling threshold (`(0.0, 1.0]`). |
| `stream` | No | `false` | Stream SSE chunks when `true`. |

```sh
curl -N http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$ID\",\"prompt\":\"Hello\",\"max_tokens\":16,\"temperature\":0,\"stream\":true}"
```

---

### `POST /generate`

Single-response native endpoint that returns the final `text`, separate `thinking` trace, and timing metrics in one JSON object.

| Field | Required | Default | Description |
| --- | --- | --- | --- |
| `prompt` | Yes | — | Non-empty prompt string. |
| `max_tokens` | Yes | — | Maximum tokens to generate (`1..=65536`). |
| `temperature` | Yes | — | Sampling temperature (`>= 0.0`). |
| `top_p` | No | `1.0` | Nucleus sampling threshold (`(0.0, 1.0]`). |
| `top_k` | No | `0` | Top-K candidate cutoff (`0..=1024`; `0` disables). |
| `effort` | No | `"high"` | Inkling reasoning effort (`"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"`, or `"xhigh"`). |
| `use_prefix` | No | `true` | Uses the mounted `--ikv` or routed `serve-pool` prefix when `true`. |
| `stream` | No | `false` | Must be `false` if provided (`/generate` returns one JSON response). |

```sh
curl -fsS http://127.0.0.1:8080/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","max_tokens":32,"temperature":0,"effort":"none"}'
```

Example response:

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

## Built-in Server Limits

| Limit | Value |
| --- | --- |
| Concurrent open TCP connections | `64` |
| Queued inference requests | `32` |
| Request header block | `64 KiB` (`128` headers) |
| Request JSON body | `16 MiB` (max JSON depth `64`) |
| Response or single SSE event | `16 MiB` |
| `max_tokens` per request | `65,536` |
| Function tools per request | `128` |
| Read, write, and queue timeouts | `30 s` (`5 s` per-read idle timeout) |
| SSE keep-alive heartbeat | `15 s` (`: keep-alive`) |

---

## Error Responses

Versioned routes (`/v1/*`) return `{"error":{"code":"...","message":"..."}}`. Native routes (`/generate`, `/health`, `/info`) return `{"code":"...","message":"..."}`.

| HTTP Status | `code` | What Happened | What to Do |
| --- | --- | --- | --- |
| `400 Bad Request` | `invalid_request` | Invalid JSON, unknown field, out-of-range value, or input exceeds context. | Fix the request payload or shorten the prompt / `max_tokens`. |
| `400 Bad Request` | `unknown_model` | `"model"` does not match the loaded model ID. | Fetch the current `id` from `GET /v1/models`. |
| `413 Payload Too Large` | `body_too_large` | `Content-Length` exceeds `16 MiB`. | Send a smaller request body. |
| `429 Too Many Requests` | `queue_full` | All lanes and all `32` queue slots are full, or the request waited over `30 s`. | Back off and retry, or increase `--lanes`. |
| `431 Request Header Fields Too Large` | `header_too_large` | Headers exceed `64 KiB` or `128` entries. | Trim unnecessary HTTP headers. |
| `503 Service Unavailable` | `memory_pressure_critical` | macOS reported critical memory pressure and paused new requests. | Free system memory and wait for `/health` to return `"ready"`. |
| `503 Service Unavailable` | `capacity` | Connection limit (`64`), request memory budget, or GPU memory cap reached. | Retry shortly or reduce concurrency/context. |
| `500 Internal Server Error` | `internal` | Unexpected runtime error during generation. | Check server terminal logs and retry. |
