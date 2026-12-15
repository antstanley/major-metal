# major-metal Documentation

User documentation for running Inkling and Majorana models locally on Apple Silicon with `major-metal` (`mm`).

## User Guides & References

| Guide | What It Covers |
| --- | --- |
| **[Getting Started](getting-started.md)** | System requirements, installation (`install.sh` or source build), running `mm init`, first `chat` and `run`, and starting your first local HTTP server. |
| **[CLI Command Reference](cli-reference.md)** | Full reference for every subcommand (`init`, `run`, `chat`, `serve`, `serve-pool`, `bench`, `pack`, `check`), every flag, default, valid range, conflict rule, and environment variable. |
| **[Configuration File Reference](config-reference.md)** | Complete TOML key reference for `server.toml` / `~/.config/major-metal/config.toml` (`serve` and `serve-pool`), types, defaults, path resolution, CLI override conflict matrix, forbidden keys, and annotated examples. |
| **[Server Configuration & HTTP API](server-and-api.md)** | Overview of server setup plus full OpenAI-compatible HTTP routes (`/v1/chat/completions`, `/v1/completions`, `/v1/models`), `/generate`, diagnostics (`/health`, `/info`), SSE streaming, function tools, limits, and error responses. |
| **[Memory, Sparse Attention & Cartridges](memory-and-cartridges.md)** | Unified memory budgeting on Apple Silicon, choosing between FP16 / KV8 / KV4 / disk spill, long-context sparse attention, precomputing `.ikv` prefix cartridges (`pack`), routed macro-RAG pools (`serve-pool`), and troubleshooting common errors. |

## Verification & Contributor Docs

- **[Validation & Parity](validation.md)** — Running portable tests, Apple Silicon GPU vector tests, and reference CPU oracle parity checks.
- **[AGENTS.md](../AGENTS.md)** — Contributor and AI-agent orientation, linking directly to the [`.specs/`](../.specs/README.md) engineering policies, architecture principles, and engine specifications.
