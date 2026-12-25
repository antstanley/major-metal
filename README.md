# major-metal

Run Inkling, Majorana and Neutrino language models locally on your Apple Silicon Mac.

`major-metal` runs models directly on Apple Metal GPU memory. You can chat in your terminal, run one-shot prompts, or start a local OpenAI-compatible HTTP/1.1, HTTP/2, and HTTP/3 server with Server-Sent Events (SSE) streaming. You can also save long background documents as reusable prefix files so the server does not re-read them on every request.

## What You Need

- **An Apple Silicon Mac** (`arm64` macOS) running a native terminal (not Rosetta).
- **An APFS drive with free space** for your model files.
- **Enough unified memory** for your chosen model (8 GB or more for Majorana-1S or Neutrino-2; 24 GB or more for Inkling 2 Mini).

## Install and Start in 3 Steps

### Step 1: Install the CLI

Run this command in a native macOS terminal:

```sh
curl -fsSL https://github.com/antstanley/major-metal/releases/latest/download/install.sh | sh
```

The [installer](install.sh):
1. Checks the release SHA-256 checksum.
2. Installs `major-metal` to `~/.local/bin` without `sudo`.
3. Links `mm` as a short alias (unless you already have a command named `mm`).
4. Adds `~/.local/bin` to your shell `PATH` (`zsh`, Bash, `fish`, `sh`, or `ksh`).
5. Launches `mm init` to help you pick a model and save your server settings.

When setup finishes, open a new terminal, or activate `PATH` in your current `zsh` or Bash shell:

```sh
export PATH="$HOME/.local/bin:$PATH"
```

Later, update to the latest GitHub release any time with:

```sh
mm update
```

You can also run `mm upgrade`, `mm update --check` to check without installing, or `mm update --yes` to skip the confirmation prompt.

### Step 2: Pick a Model

Setup runs automatically at the end of installation. You can run it again any time to switch models or change settings:

```sh
mm init
```

`mm init` checks your Mac's available GPU memory and recommends the largest model that fits. It never recommends Neutrino-2, because that model has its own license terms. Press **Enter** to accept the defaults (`127.0.0.1:8080`, 4,096-token context, 1 lane, and compressed 4-bit KV cache).

| Model | Download Size | Estimated Peak GPU Memory (default settings) |
| --- | ---: | ---: |
| [Majorana-1S, 1.5 bpw](https://huggingface.co/SyzygyResearch/Majorana-1-GGUF/blob/02b7b792000daff55d82dafaa359967c0b7a7050/Majorana-1-1.5bpw.gguf) | 5.01 GB | 4.89 GiB |
| [Majorana-1, 1.716 bpw](https://huggingface.co/SyzygyResearch/Majorana-1-GGUF/blob/2571fe62b846fa58c0d61df7ea818ecced2479bf/Majorana-1.gguf) | 5.71 GB | 5.54 GiB |
| [Inkling 2 Mini, Q4_K_M](https://huggingface.co/lmstudio-community/Inkling-2-Mini-GGUF/blob/23c938b028945d4b0fa9f71fb603b5cd1a683e71/Inkling-2-Mini-Q4_K_M.gguf) | 17.48 GB | 16.50 GiB |
| [Neutrino-2, 1.49 bpw](https://huggingface.co/FermionResearch/Neutrino-2/blob/8b242b071c7ff77d34a57c42deb4450d36ce7c27/neutrino-2-mac.weights) (own license, see below) | 4.87 GB | 4.73 GiB |

Downloaded models are verified by size and SHA-256 and stored in `~/.local/share/major-metal/models/`. Your server settings are saved to `~/.config/major-metal/config.toml`.

#### Check the Neutrino-2 License First

Neutrino-2 is made by Fermion Research. It uses the [Fermion Community License 1.1](https://huggingface.co/FermionResearch/Neutrino-2/blob/8b242b071c7ff77d34a57c42deb4450d36ce7c27/LICENSE.md), not the license of this project. You accept that license when you download or use the model.

- **Free:** Personal non-commercial use, research and education.
- **Free after registration:** Commercial use by an organization with less than US$1 million in yearly revenue and less than US$1 million in total funding. [Register](https://fermionresearch.com/phonon/register) before you start.
- **Paid license needed:** Other organizations. They can evaluate the model for up to 30 days.
- **Attribution:** A product that uses the model must display "Powered by Neutrino, Fermion Research".

This is a summary. Read the full license before you use the model.

### Step 3: Start the Server or Chat in Your Terminal

#### Start the Local Server

```sh
mm serve
```

In a second terminal, check that the server is ready and send a streaming chat request:

```sh
URL=http://127.0.0.1:8080
curl -fsS "$URL/health"
ID=$(curl -fsS "$URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
curl -N "$URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$ID\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"max_tokens\":64,\"stream\":true}"
```

> **Security note:** The server has no login. By default it uses plain HTTP/1.1 and listens only on your Mac (`127.0.0.1:8080`). Add `--http2`, `--http3`, and `--tls-cert`/`--tls-key` (or `--tls-self-signed` on loopback) for TLS 1.3 encryption and newer HTTP protocols. To listen on another network address, pass `--allow-remote` on the command line and use a trusted network.

#### Or Use the CLI Directly

`chat` and `run` load a model file directly without starting the server:

```sh
MODEL="$HOME/.local/share/major-metal/models/Majorana-1-1.5bpw.gguf"

# Interactive multi-turn chat (type /exit to quit)
mm chat -m "$MODEL" -c 4096 --kv4 --effort none

# One-shot text continuation
mm run -m "$MODEL" -c 4096 --kv4 --greedy -p "Hello" -n 32

# One-shot chat answer with low reasoning effort
mm run -m "$MODEL" -c 4096 --kv4 --effort low -p "Explain copy-on-write in two sentences." -n 128
```

## Build from Source

To build locally on Apple Silicon macOS with Rust 1.100.1:

```sh
cargo build --release --locked
./target/release/major-metal --version
```

Metal compiles the embedded shaders at runtime, so you do not need the Xcode `MetalToolchain` CLI.

## Documentation

Read the full user documentation in [`docs/`](docs/README.md):

- **[Getting Started](docs/getting-started.md)** — Install, choose a model, run your first chat, and call the local server.
- **[CLI Command Reference](docs/cli-reference.md)** — Every subcommand, flag, default, range, conflict rule, and error code.
- **[Configuration File Reference](docs/config-reference.md)** — Every TOML key for `server.toml` and `config.toml`, path rules, CLI overrides, and examples.
- **[Server & HTTP API](docs/server-and-api.md)** — OpenAI-compatible endpoints, `/generate`, streaming, function tools, limits, and error codes.
- **[Memory, Sparse Attention & Cartridges](docs/memory-and-cartridges.md)** — Fit models into unified memory, use long contexts, pack `.ikv` prefixes, run routed pools, and troubleshoot errors.
- **[Validation & Parity](docs/validation.md)** — Run portable tests, Apple Silicon GPU tests, and reference parity checks.

Contributors and AI coding agents should read **[AGENTS.md](AGENTS.md)** and the canonical specs in **[`.specs/`](.specs/README.md)**.

## License

Dual-licensed under **Apache-2.0 OR MIT**. See the [clean-room licensing boundary](.specs/architecture-principles.md#clean-room-licensing-boundary). Model files and external reference tools have their own terms.
