# major-metal Documentation

Use these guides to install `major-metal` (`mm`), run models in your terminal, configure the local HTTP server, and manage memory on Apple Silicon.

## Choose a Guide

| If you want to… | Read this guide |
| --- | --- |
| Install `major-metal`, download a model, and run your first prompt | **[Getting Started](getting-started.md)** |
| Look up any command, flag, default value, valid range, or CLI error | **[CLI Command Reference](cli-reference.md)** |
| Configure `server.toml` or `~/.config/major-metal/config.toml` | **[Configuration File Reference](config-reference.md)** |
| Call the OpenAI-compatible HTTP API, stream replies, or use tool calls | **[Server & HTTP API](server-and-api.md)** |
| Fit larger models/contexts in RAM, pack `.ikv` prefixes, or run `serve-pool` | **[Memory, Sparse Attention & Cartridges](memory-and-cartridges.md)** |

## Testing & Contributing

- **[Validation & Parity](validation.md)** — Run portable tests, Apple Silicon GPU tests, and CPU reference parity checks.
- **[AGENTS.md](../AGENTS.md)** — Contributor and AI-agent rules, linking to the canonical specifications in [`.specs/`](../.specs/README.md).
