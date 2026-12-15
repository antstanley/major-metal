# Getting Started

This guide walks you from a clean Apple Silicon Mac to running interactive chat, one-shot CLI generation, and a local OpenAI-compatible HTTP server with `major-metal`.

## Prerequisites

- **Hardware:** Apple Silicon Mac (`arm64` — M1, M2, M3, M4, M5, etc.). Run commands in a native `arm64` terminal (not under Rosetta).
- **Filesystem:** A writable APFS volume for your GGUF models and `.ikv` cartridges. Before binding weights into Metal, `major-metal` creates a private copy-on-write clone (`fclonefileat`) and immediately unlinks it so external file edits cannot crash the GPU.
- **Memory:** Apple Silicon shares unified RAM between macOS, host processes, and Metal. Before allocating buffers, `major-metal` checks your Mac's working set, wired limit, and physical memory and rejects plans that will not fit safely.

## Installation

### Option A: Prebuilt Release Installer (Recommended)

Run the piped installer in an interactive macOS terminal:

```sh
curl -fsSL https://github.com/antstanley/major-metal/releases/latest/download/install.sh | sh
```

What the installer does:
1. Verifies you are on native `Darwin/arm64` with an interactive terminal.
2. Downloads the latest `aarch64-apple-darwin` binary and verifies its SHA-256 checksum before replacing anything.
3. Installs the binary to `~/.local/bin/major-metal` (no `sudo` required).
4. Creates `~/.local/bin/mm` as a relative symlink shortcut — unless you already have an `mm` command on your system, in which case your existing `mm` is left untouched and you can invoke `major-metal` directly.
5. Adds `~/.local/bin` to your login shell configuration (`zsh`, Bash, `fish`, `sh`, or `ksh`).
6. Launches `major-metal init` to select/download a model and generate your server config.

After installation finishes, open a new terminal or run the activation command printed by the installer:

```sh
# zsh / Bash
export PATH="$HOME/.local/bin:$PATH"

# fish
fish_add_path "$HOME/.local/bin"
```

Verify the install:

```sh
mm --version
```

### Option B: Build from Source

Requires Rust 1.100.1 on Apple Silicon macOS (shaders are embedded and compiled by Metal at runtime):

```sh
git clone https://github.com/antstanley/major-metal.git
cd major-metal
cargo build --release --locked
./target/release/major-metal --version
```

## Choosing a Model (`mm init`)

Run setup any time to pick a model, switch models, or recalculate memory fit for different context sizes or lane counts:

```sh
mm init
```

During setup:
- Press **Enter** to accept the default server settings: `127.0.0.1:8080`, `4096` context tokens, `1` lane, and `KV4`.
- `mm init` probes your Mac's GPU budget and recommends the largest pinned model that fits:
  1. **Majorana-1S (1.5 bpw)** — 5.01 GB download, ~4.89 GiB estimated peak GPU memory at default settings.
  2. **Majorana-1 (1.716 bpw)** — 5.71 GB download, ~5.54 GiB estimated peak GPU memory.
  3. **Inkling 2 Mini (Q4_K_M)** — 17.48 GB download, ~16.50 GiB estimated peak GPU memory.
  4. **Local GGUF** — Point at a GGUF file you already have (or will place later).
  5. **Change settings** — Adjust bind address, context size, KV format, or lanes and recalculate estimates.

Downloaded models are saved to `~/.local/share/major-metal/models/` after verifying both exact byte length and SHA-256 checksum. Re-running `mm init` reuses an already-verified file without re-downloading.

Configuration is written to `~/.config/major-metal/config.toml` (or another file via `mm init --config work.toml`).

## Your First CLI Session

`chat` and `run` work directly on a GGUF file and ignore the server config:

```sh
MODEL="$HOME/.local/share/major-metal/models/Majorana-1-1.5bpw.gguf"
```

### Interactive Chat

```sh
mm chat -m "$MODEL" -c 4096 --kv4 --effort low --hide-thinking
```

- Enter a prompt on each line to continue the conversation while keeping KV context across turns.
- Pass `--system "You are a concise assistant."` to set a system prompt.
- Choose `--effort none|minimal|low|medium|high|xhigh` to control Inkling reasoning depth (`high` is the default in `chat`).
- Add `--hide-thinking` to suppress reasoning traces in terminal output.
- Type `/exit` (or press Ctrl-D) to quit.

### One-Shot Generation

Raw text continuation:

```sh
mm run -m "$MODEL" -c 4096 --kv4 --greedy -p "The capital of France is" -n 32
```

Chat-formatted single answer (add `--effort`):

```sh
mm run -m "$MODEL" -c 4096 --kv4 --effort none -p "Give three tips for fast Rust builds." -n 128
```

Read a prompt from a UTF-8 file (up to 64 MiB):

```sh
mm run -m "$MODEL" -c 4096 --kv4 -f prompt.txt -n 128
```

## Starting the Local HTTP Server

Start the server using your saved config:

```sh
mm serve
```

> **Note on config discovery:** When neither `--model` nor `--config` is passed, `mm serve` checks `./server.toml` in your current working directory first, then `~/.config/major-metal/config.toml`. To always use your user config regardless of working directory, run:
>
> ```sh
> mm serve --config "$HOME/.config/major-metal/config.toml"
> ```

Test the server from a second terminal:

```sh
URL=http://127.0.0.1:8080

# Health check
curl -fsS "$URL/health"

# Device and memory budget info
curl -fsS "$URL/info"

# Discover the loaded model ID
ID=$(curl -fsS "$URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')

# Streaming chat completion (OpenAI-compatible SSE)
curl -N "$URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$ID\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello in one sentence.\"}],\"max_tokens\":64,\"stream\":true}"
```

Press **Ctrl-C** to stop the server.

## Benchmarking Your Mac

Measure cold model load, prefill speed, and single/multi-lane decode throughput:

```sh
mm bench -m "$MODEL" -c 1024 --kv4 --lanes 2 -n 32 --json
```

## Next Steps

- Look up every subcommand, flag, default, and conflict in the **[CLI Command Reference](cli-reference.md)**.
- Connect OpenAI SDKs, configure `server.toml`, or use tool calling with **[Server Configuration & HTTP API](server-and-api.md)**.
- Scale to long contexts, sparse attention, `.ikv` cartridges, and multi-document retrieval pools in **[Memory, Sparse Attention & Cartridges](memory-and-cartridges.md)**.
