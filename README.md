# major-metal

Run Inkling and Majorana text models locally on Apple Silicon. `major-metal` loads a GGUF directly into Metal GPU memory, runs the 48-step looped inference engine, and provides both an interactive CLI (`major-metal` / `mm`) and an OpenAI-compatible HTTP/1.1 + SSE server. You can also precompute long prefixes into verified `.ikv` cartridges and route queries across cartridge pools.

## Requirements

- **Apple Silicon Mac** (`arm64` macOS, native terminal — not Rosetta)
- **Writable APFS volume** for models and cartridges (the loader creates private copy-on-write clones before mapping weights into Metal)
- **Unified memory** sized for your chosen model (8 GB+ for Majorana-1S with KV4; 24 GB+ for Inkling 2 Mini Q4_K_M)

## Quick Start

### 1. Install

Run the installer in a native macOS terminal:

```sh
curl -fsSL https://github.com/antstanley/major-metal/releases/latest/download/install.sh | sh
```

The [installer](install.sh) verifies the release SHA-256 checksum, installs `major-metal` into `~/.local/bin` without `sudo`, links `mm` as a shortcut (unless you already have an `mm` command), adds `~/.local/bin` to your shell `PATH` (`zsh`, Bash, `fish`, `sh`, `ksh`), and launches interactive setup (`mm init`).

Open a new terminal after setup finishes, or activate your `PATH` immediately in `zsh`/Bash:

```sh
export PATH="$HOME/.local/bin:$PATH"
```

### 2. Choose a Model and Save Server Settings

Setup runs automatically during installation, and you can re-run it any time to switch models or tune context/lanes:

```sh
mm init
```

Setup probes your Mac's unified memory and Metal wired limit, estimates peak GPU memory for each model, downloads and SHA-256-verifies your choice into `~/.local/share/major-metal/models/`, and writes `~/.config/major-metal/config.toml`.

| Model | Download Size | Estimated Peak GPU Memory (default settings) |
| --- | ---: | ---: |
| [Majorana-1S, 1.5 bpw](https://huggingface.co/SyzygyResearch/Majorana-1-GGUF/blob/02b7b792000daff55d82dafaa359967c0b7a7050/Majorana-1-1.5bpw.gguf) | 5.01 GB | 4.89 GiB |
| [Majorana-1, 1.716 bpw](https://huggingface.co/SyzygyResearch/Majorana-1-GGUF/blob/2571fe62b846fa58c0d61df7ea818ecced2479bf/Majorana-1.gguf) | 5.71 GB | 5.54 GiB |
| [Inkling 2 Mini, Q4_K_M](https://huggingface.co/lmstudio-community/Inkling-2-Mini-GGUF/blob/23c938b028945d4b0fa9f71fb603b5cd1a683e71/Inkling-2-Mini-Q4_K_M.gguf) | 17.48 GB | 16.50 GiB |

*(Default settings: `127.0.0.1:8080`, 4,096-token context, 1 lane, `--kv4`. Choose **4** in `mm init` to point at an existing local GGUF, or **5** to change settings and recalculate.)*

### 3. Start the Server

```sh
mm serve
```

In a second terminal, check readiness and send a request:

```sh
URL=http://127.0.0.1:8080
curl -fsS "$URL/health"
ID=$(curl -fsS "$URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
curl -N "$URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$ID\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"max_tokens\":64,\"stream\":true}"
```

The server binds to `127.0.0.1:8080` by default and has no authentication or TLS. Binding to a non-loopback address requires passing `--allow-remote` explicitly on the command line (never via a config file).

### 4. Or Use the CLI Directly

`run` and `chat` operate directly on a GGUF file without starting the server:

```sh
MODEL="$HOME/.local/share/major-metal/models/Majorana-1-1.5bpw.gguf"

# Interactive multi-turn chat (type /exit to quit)
mm chat -m "$MODEL" -c 4096 --kv4 --effort none

# One-shot continuation
mm run -m "$MODEL" -c 4096 --kv4 --greedy -p "Hello" -n 32

# One-shot chat answer with Inkling reasoning effort
mm run -m "$MODEL" -c 4096 --kv4 --effort low -p "Explain APFS copy-on-write in two sentences." -n 128
```

## Build from Source

Requires Rust 1.100.1 on Apple Silicon macOS (Metal compiles embedded shaders at runtime; no Xcode `MetalToolchain` CLI needed):

```sh
cargo build --release --locked
./target/release/major-metal --version
```

To run against the included [server.toml](server.toml), place a GGUF at `.local/1s.gguf` and run `./target/release/major-metal serve`.

## Documentation

Full end-user guides and references live in [`docs/`](docs/README.md):

- **[Getting Started](docs/getting-started.md)** — Installation, `mm init`, first chat/run, and first server call.
- **[CLI Command Reference](docs/cli-reference.md)** — Complete reference for `init`, `run`, `chat`, `serve`, `serve-pool`, `bench`, `pack`, and `check`, including every flag, default, range, conflict rule, and environment variable.
- **[Configuration File Reference](docs/config-reference.md)** — Complete reference for `server.toml` / `~/.config/major-metal/config.toml` keys, types, path resolution, CLI override rules, and annotated `serve` / `serve-pool` examples.
- **[Server Configuration & HTTP API](docs/server-and-api.md)** — OpenAI-compatible endpoints (`/v1/chat/completions`, `/v1/completions`, `/v1/models`), `/generate`, `/health`, `/info`, SSE streaming, tool calling, limits, and error codes.
- **[Memory, Sparse Attention & Cartridges](docs/memory-and-cartridges.md)** — Fitting models in unified memory, KV4/KV8/FP16/disk-spill modes, sparse attention, packing `.ikv` prefixes, running routed `serve-pool` macro-RAG, and troubleshooting.
- **[Validation & Parity Testing](docs/validation.md)** — Portable tests, Apple Silicon GPU tests, and CPU oracle parity checks.

For contributors and AI coding agents, see **[AGENTS.md](AGENTS.md)** and the canonical specs in **[`.specs/`](.specs/README.md)**.

## License

Dual-licensed under **Apache-2.0 OR MIT**. See the [clean-room licensing boundary](.specs/architecture-principles.md#clean-room-licensing-boundary). Model files and external reference tools have their own terms.
