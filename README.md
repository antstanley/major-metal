# major-metal

Run Inkling text models locally on Apple Silicon. The Rust workspace loads a GGUF,
runs the 48-step loop on Metal, and exposes a command line and an HTTP/1.1 server.
You can precompute a prefix once, share it between lanes, or route a query to a
small set of cartridges.

## Install on Apple Silicon

Run this in a native macOS terminal. You need a writable APFS directory for
the model and any cartridges. Metal compiles the embedded shaders at runtime.

```sh
curl -fsSL https://github.com/antstanley/major-metal/releases/latest/download/install.sh | sh
```

The [installer](install.sh) verifies the CLI against the release SHA-256 checksum
and installs it in `~/.local/bin` without sudo. It asks before downloading
[Majorana-1S](https://huggingface.co/SyzygyResearch/Majorana-1-GGUF/tree/1.5bpw)
(5.01 GB) and verifies the model against a pinned SHA-256 digest. You can
decline and enter a local GGUF path, or put the file in place later.

Press Enter at the settings prompts to use `127.0.0.1:8080`, 4,096 context
tokens, one lane and KV4. The installer writes `~/.config/major-metal/config.toml`.
Run it again to upgrade the CLI. It asks before replacing an existing config.

The installer links `mm` to `major-metal` in `~/.local/bin` and adds that directory
to your shell's PATH. It supports zsh, Bash, fish, sh and ksh. If you already
have an `mm` command, the installer keeps it and you can use `major-metal`.

Open a new terminal to pick up the change, or run the activation command
printed by the installer. For zsh and Bash, use

```sh
export PATH="$HOME/.local/bin:$PATH"
```

### Start the server

`mm serve` and `major-metal serve` start the same server.

```sh
mm serve
```

With the default port, check readiness from another terminal.

```sh
curl -fsS http://127.0.0.1:8080/health
```

Press Ctrl-C to stop. If your working directory contains `server.toml`, that
file takes precedence. To always use the installed config, run
`major-metal serve --config "$HOME/.config/major-metal/config.toml"`.

### Use the CLI directly

`run` and `chat` run locally and skip the server config. These examples use
the installer's defaults. For custom settings, use the commands printed
after setup.

```sh
MODEL="$HOME/.local/share/major-metal/models/Majorana-1-1.5bpw.gguf"
major-metal run -m "$MODEL" -c 4096 --kv4 --greedy -p "Hello" -n 16
major-metal chat -m "$MODEL" -c 4096 --kv4 --effort none
major-metal --help
```

## Build from source

Use Rust 1.100.1 on Apple Silicon. The loader takes a private copy-on-write
snapshot next to each file and unlinks it before binding its pages.

The short smoke test uses the [Majorana-1S GGUF](https://huggingface.co/SyzygyResearch/Majorana-1-GGUF/tree/1.5bpw).
Save the model as `.local/1s.gguf` to use the included server settings.

```sh
cargo build --release --locked
export MODEL="$PWD/.local/1s.gguf"
export MM="$PWD/target/release/major-metal"
"$MM" run -m "$MODEL" -c 64 --greedy -p Hello -n 4
"$MM" chat -m "$MODEL" -c 1024 --kv4 --effort none --hide-thinking
"$MM" bench -m "$MODEL" -c 64 --kv4 --lanes 2 -n 4 --json
```

`run` takes a raw continuation prompt from `-p` or a UTF-8 file from `-f`.
Add `--effort none|minimal|low|medium|high|xhigh` for Inkling chat formatting.
In `chat`, enter `/exit` to leave. Use `--help` on any subcommand for sampling,
LoopCD and memory options. The first prediction is timed with prefill.
Decode rates count subsequent predictions.

### Memory and context

The engine checks the device working set, wired limit, physical memory and
host reservations before allocating. A rejected plan reports the required
bytes and cap when available. Reduce context or lane count, or use `--kv4`.
The process never changes system settings. FP16 is the default. `--kv8` and
`--kv4` select the compressed formats.

- `-c` includes the prompt, the output allowance and any single mounted prefix.
- `--sparse` selects far pages per head while retaining the header and recent
  window. Set `--top-k-pages`, `--sparse-leaders 8|4|cross_pass_4` and optionally
  `--centroids` or both `--ivf-clusters` and `--ivf-nprobe`.
- For an unmounted sparse FP16 lane, `--kv-disk-spill` moves complete global
  pages to a private temporary file. Allow 32 KiB of disk space per token per
  lane. Admission includes the slab, index and staging memory.
- Metal 3 is available as a fallback. Set `MAJOR_METAL_TIER=metal3` to force it.
  The Metal 4 path requires an eligible device and successful pipeline probes.

## Serve

From the repository root, start the server with [server.toml](server.toml).
It uses `.local/1s.gguf`, a 4,096-token context, KV4, and one lane on
`127.0.0.1:8080`. Edit the file and restart to change these settings.

```sh
./target/release/major-metal serve
```

When you omit both `--model` and `--config`, `serve` looks for `./server.toml`
first and then `~/.config/major-metal/config.toml`. Use `--config FILE` to
select a different file. Explicit options override file
values. Passing `-m` or `--model` alone skips automatic discovery, so existing
commands keep their defaults.

```sh
"$MM" serve --config server.toml --bind 127.0.0.1:9090
"$MM" serve -m "$MODEL" -c 1024 --kv4 --bind 127.0.0.1:8080
```

Use a flat TOML file up to 64 KiB. Keys follow the long option names with
underscores, such as `top_k_pages = 64`. Use booleans for switches, integers for
counts, and strings for paths, `bind`, and `sparse_leaders`. Paths in the file
are relative to its directory. Paths passed as flags use the working directory.

In a second terminal, use the configured address to request a completion.

```sh
URL=http://127.0.0.1:8080
curl -fsS "$URL/health"
curl -fsS "$URL/info"
ID=$(curl -fsS "$URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
curl -N "$URL/v1/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$ID\",\"prompt\":\"Hello\",\"max_tokens\":4,\"temperature\":0,\"stream\":true}"
curl -fsS "$URL/generate" -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","max_tokens":8,"temperature":0,"effort":"none"}'
```

`/v1/chat/completions` accepts text messages and function tools. Callers
execute tools and return results with the matching `tool_call_id`. The two
versioned completion routes support SSE. `/generate` returns one JSON response
with telemetry. See the [wire contracts](.specs/engine/specs/06-cli-and-http-server.md).
The server has no authentication or TLS. A non-loopback bind requires
`--allow-remote` on the command line. A config file cannot enable remote access
on its own. Keep the server on a trusted network.

## Pack and route

For a single prefix, use the same GGUF and KV mode for packing and serving.
The default pack pass prepends eight BOS tokens and strips them from the
stored token sequence. The output path must be new.

```sh
mkdir -p .local/notes .local/chunks
printf 'The survey closed on Monday.\n' > .local/notes/survey.md
"$MM" pack -m "$MODEL" -c 256 --kv4 -f .local/notes/survey.md \
  -o .local/chunks/survey.ikv
"$MM" serve -m "$MODEL" -c 512 --kv4 --ikv .local/chunks/survey.ikv
```

For retrieval, stop the single-prefix server, add one matching Markdown file
for each cartridge basename, and build the index on first launch.

```sh
"$MM" serve-pool -m "$MODEL" -c 256 --kv4 --ikv-dir .local/chunks \
  --router-index .local/router.idx --build-index .local/notes \
  --max-active-tokens 1024 --slab-pages 64 --ram-budget-gib 0
```

`serve-pool` accepts `--config FILE` explicitly. Supply `model`, `ikv_dir`, and
`router_index` in that file or through their corresponding flags.

Omit `--build-index` to reuse the index. For a pool, `-c` limits live tokens and
`--max-active-tokens` limits the total with the routed prefix. A zero RAM cache
still requires staging memory. The loader checks whole-file digests, so
rebuild the index after replacing a cartridge. The local
[IKV1](.specs/engine/specs/04-kv-sparse-and-ikv.md) and
[IRX1](.specs/engine/specs/05-macro-rag-and-router.md) profiles require matching
provenance. Compatibility with other writers and cross-quantization reuse
remain unverified.

## CI and releases

[GitHub Actions](.github/workflows/ci.yml) checks formatting, Clippy, portable
tests, and the piped installer on Apple Silicon for PRs, pushes to `main` and
version tags. The workflow uploads a build artifact for each successful run.
GPU and full-model tests use local fixtures and run separately.

To publish a release, tag a tested commit with the CLI version prefixed by
`v` (for example, `v0.1.1`) and push the tag. After verifying the version and
checksums, CI publishes the `aarch64-apple-darwin` CLI, its SHA-256 file and
`install.sh` to [GitHub Releases](https://github.com/antstanley/major-metal/releases).
To test the release locally, run `sh scripts/package.sh` then
`python3 scripts/test-install.py`. The tests use a temporary home and simulated
downloads.

## Verification

See [validation and fixture instructions](docs/validation.md) and
[the spec index](.specs/README.md). The M2 checks use Majorana-1S.
Full-model parity for Majorana-1 at 1.716 bpw, Inkling 2 Mini Q4_K_M and
Metal 4 execution on M5 hardware remain open.

## License

Apache-2.0 OR MIT. The engine follows the
[clean-room development policy](.specs/architecture-principles.md#clean-room-licensing-boundary).
Model files and external reference programs have their own terms.
