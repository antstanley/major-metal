# Getting Started

Use this guide to install `major-metal` on an Apple Silicon Mac, download a verified model, run your first terminal chat, and send your first request to the local HTTP server.

## Before You Start

Check that your Mac meets these three requirements:

- **Apple Silicon Mac (`arm64` macOS):** Run commands in a native macOS terminal, not under Rosetta.
- **Writable APFS drive:** Store your model files on an APFS volume. Most models are GGUF files (single-file bundles that contain model weights and tokenizer data). Neutrino-2 has two files: `neutrino-2-mac.weights` and `tokenizer.json`. Before loading weights onto the GPU, `major-metal` makes a private copy-on-write clone (an instant APFS snapshot that shares disk blocks) and unlinks it so changes to the original file cannot interrupt the GPU.
- **Available unified memory:** Apple Silicon shares RAM between macOS, apps, and Metal GPU buffers. `major-metal` checks available memory before starting and tells you if a model or context size will not fit.

---

## 1. Install `major-metal`

### Option A: Use the Prebuilt Installer (Recommended)

Run this command in an interactive macOS terminal:

```sh
curl -fsSL https://github.com/antstanley/major-metal/releases/latest/download/install.sh | sh
```

The installer:
1. Checks that you are running native `arm64` macOS in an interactive terminal.
2. Downloads the release binary and checks its SHA-256 checksum.
3. Saves the binary to `~/.local/bin/major-metal` without `sudo`.
4. Creates `~/.local/bin/mm` as a shortcut, unless you already have an `mm` command (in that case your existing `mm` stays untouched and you can run `major-metal`).
5. Adds `~/.local/bin` to your shell `PATH` (`zsh`, Bash, `fish`, `sh`, or `ksh`).
6. Starts `mm init` so you can pick a model right away.

After setup finishes, open a new terminal, or activate `PATH` in your current shell:

```sh
# zsh or Bash
export PATH="$HOME/.local/bin:$PATH"

# fish
fish_add_path "$HOME/.local/bin"
```

Confirm the binary works:

```sh
mm --version
```

Expected output looks like `major-metal 0.1.5`.

To update `major-metal` later, run `mm update` (or `mm upgrade`). It checks GitHub Releases, asks for confirmation, verifies the BLAKE3 checksum (a cryptographic file fingerprint), and replaces the binary in place while keeping your `mm` shortcut and config files intact. Pass `--check` to check without installing.

### Option B: Build from Source

Requires Rust 1.100.1 on Apple Silicon macOS (Metal compiles the embedded GPU shaders automatically at startup):

```sh
git clone https://github.com/antstanley/major-metal.git
cd major-metal
cargo build --release --locked
./target/release/major-metal --version
```

---

## 2. Choose a Model and Save Server Settings

Run setup any time to download a model, switch models, or test different context sizes:

```sh
mm init
```

Follow the prompts:
1. Review the default settings (`127.0.0.1:8080`, 4,096-token context, 1 concurrent lane, and compressed 4-bit KV cache `--kv4`).
2. Pick a model from the menu. `mm init` probes your Mac's GPU budget and highlights the largest unrestricted model that fits:
   - **1. Majorana-1S (1.5 bpw):** 5.01 GB download (~4.89 GiB peak GPU memory).
   - **2. Majorana-1 (1.716 bpw):** 5.71 GB download (~5.54 GiB peak GPU memory).
   - **3. Inkling 2 Mini (Q4_K_M):** 17.48 GB download (~16.50 GiB peak GPU memory).
   - **4. Neutrino-2 (1.49 bpw):** 4.87 GB download (~4.73 GiB peak GPU memory). `mm init` shows the license terms and downloads the model only if you accept them.
   - **5. Local model:** Use a GGUF file or `neutrino-2-mac.weights` that you already have on disk.
   - **6. Change settings:** Edit the address, context length, KV cache mode, or lane count and recalculate fit.
3. Confirm saving your config to `~/.config/major-metal/config.toml` (or pass `--config work.toml` to keep a separate profile).

Downloaded models are verified by exact file size and SHA-256 checksum and saved in `~/.local/share/major-metal/models/`. If a verified file is already there, `mm init` reuses it without downloading again.

### Use Neutrino-2

Neutrino-2 has its own license, the [Fermion Community License 1.1](https://huggingface.co/FermionResearch/Neutrino-2/blob/8b242b071c7ff77d34a57c42deb4450d36ce7c27/LICENSE.md). It is free for personal non-commercial use, research and education. Read the [license summary](../README.md#check-the-neutrino-2-license-first) before you use it for work.

Keep both files in the same directory. `major-metal` reads the vocabulary from `tokenizer.json`, because the weights file does not contain one. `mm init` saves them in `~/.local/share/major-metal/models/Neutrino-2/`. To use the model in the terminal, set `MODEL` to the weights file:

```sh
MODEL="$HOME/.local/share/major-metal/models/Neutrino-2/neutrino-2-mac.weights"
mm chat -m "$MODEL" -c 4096 --kv4
```

If you download the files yourself, choose `neutrino-2-mac.weights`. The `neutrino-2-server.weights` file is for NVIDIA GPUs and does not work here.

---

## 3. Run Your First Prompt in the Terminal

`chat` and `run` load a model file directly and do not use your server config. Set `MODEL` to your downloaded file:

```sh
MODEL="$HOME/.local/share/major-metal/models/Majorana-1-1.5bpw.gguf"
```

### Start an Interactive Chat

```sh
mm chat -m "$MODEL" -c 4096 --kv4 --effort low --hide-thinking
```

- Type a message and press **Enter** to reply. Your conversation history stays in memory across turns.
- Add `--system "Be brief."` to set a system instruction.
- Adjust `--effort` (`none`, `minimal`, `low`, `medium`, `high`, or `xhigh`) to control how much reasoning the model does before answering.
- Remove `--hide-thinking` if you want to see the model's reasoning trace.
- Type `/exit` (or press **Ctrl-D**) to quit.

### Run a Single Prompt

For a raw text continuation:

```sh
mm run -m "$MODEL" -c 4096 --kv4 --greedy -p "The capital of France is" -n 32
```

For a single chat-formatted answer, add `--effort`:

```sh
mm run -m "$MODEL" -c 4096 --kv4 --effort none -p "List three benefits of local AI." -n 128
```

To read your prompt from a UTF-8 file (up to 64 MiB):

```sh
mm run -m "$MODEL" -c 4096 --kv4 -f prompt.txt -n 128
```

---

## 4. Start the Local HTTP Server

Start the server with your saved configuration:

```sh
mm serve
```

When you run `mm serve` with no `--model` or `--config`, it checks `./server.toml` in your current directory first, then `~/.config/major-metal/config.toml`. To always load your user config from any folder, run:

```sh
mm serve --config "$HOME/.config/major-metal/config.toml"
```

In a second terminal, check health and send a streaming chat request:

```sh
URL=http://127.0.0.1:8080

# 1. Check server status (expect "status":"ready")
curl -fsS "$URL/health"

# 2. Check GPU device and memory headroom
curl -fsS "$URL/info"

# 3. Get the loaded model ID
ID=$(curl -fsS "$URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')

# 4. Send a streaming chat request
curl -N "$URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$ID\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello in one sentence.\"}],\"max_tokens\":64,\"stream\":true}"
```

Press **Ctrl-C** in the server terminal to stop the server.

---

## 5. Benchmark Your Mac

Measure model load time, prompt processing (prefill), and token generation (decode) speed:

```sh
mm bench -m "$MODEL" -c 1024 --kv4 --lanes 2 -n 32 --json
```

---

## Next Steps

- **[CLI Command Reference](cli-reference.md)** — Look up every command, flag, default, and error code.
- **[Configuration File Reference](config-reference.md)** — Customize `server.toml` and `config.toml`.
- **[Server & HTTP API](server-and-api.md)** — Connect OpenAI SDKs, stream responses, and use function tools.
- **[Memory, Sparse Attention & Cartridges](memory-and-cartridges.md)** — Fit larger contexts, precompute reusable prefixes, and run routed document pools.
