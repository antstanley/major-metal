# CLI Command Reference

Use this page to look up every `major-metal` (`mm`) subcommand, flag, default value, valid range, conflict rule, environment variable, and error code.

```text
major-metal <COMMAND> [OPTIONS]
mm <COMMAND> [OPTIONS]
```

## Global Options

| Option | What It Does |
| --- | --- |
| `-h`, `--help` | Prints help for the CLI or any subcommand (for example, `mm serve --help`). |
| `-V`, `--version` | Prints the installed version (for example, `major-metal 0.1.5`). |

## Environment Variables

| Variable | Value | What It Does |
| --- | --- | --- |
| `MAJOR_METAL_TIER` | `metal3` | Forces the baseline Metal 3 compute path, even on Metal 4 Macs (M5 and newer). Leave unset to let `major-metal` choose automatically. |

---

## Subcommands at a Glance

| Command | Use It To… |
| --- | --- |
| [`init`](#init) | Check GPU memory, download a verified model, and save a server config file. |
| [`update` (`upgrade`)](#update) | Check GitHub Releases and update the `major-metal` binary in place. |
| [`run`](#run) | Generate one text continuation, or one chat reply when you pass `--effort`. |
| [`chat`](#chat) | Chat interactively in your terminal across multiple turns. |
| [`serve`](#serve) | Start the local HTTP/1.1, HTTP/2, and HTTP/3 server (OpenAI-compatible API, `/generate`, and diagnostics). |
| [`serve-pool`](#serve-pool) | Start the HTTP server backed by a routed collection of precomputed prefix files (`.ikv` cartridges). |
| [`bench`](#bench) | Measure cold model load time, prompt processing speed, and generation speed across one or more lanes. |
| [`pack`](#pack) | Precompute a document into a reusable, verified prefix file (`.ikv` cartridge). |
| [`check`](#check) | Compare GPU logits against a reference CPU dump for numerical parity testing. |

---

## Shared Option Groups

Several commands accept the same option groups. Check the exact defaults, ranges, and mutual-exclusion rules below.

### Model, Context & KV Cache Options
Accepted by: `run`, `chat`, `bench`, `pack`, `check`, `serve`, `serve-pool`.

A **KV cache** stores the model's key/value memory of earlier tokens so the GPU does not recompute them on every new word. Compressed KV modes (`--kv4` and `--kv8`) save unified RAM at a small precision trade-off.

| Flag | Type / Range | Default | Details & Conflicts |
| --- | --- | --- | --- |
| `-m`, `--model <MODEL>` | Path | *(required)* | Path to a GGUF v3 model file or to `neutrino-2-mac.weights`, on a writable APFS drive. Keep `tokenizer.json` in the same directory as `neutrino-2-mac.weights`. `serve` and `serve-pool` can read this from a config file instead. |
| `-c`, `--context <CONTEXT>` | Integer `1..=1048576` | `1024` | Maximum token budget. For `serve` and CLI commands, this covers your prompt, generated reply, and any mounted `--ikv` prefix. For `serve-pool`, `-c` limits live tokens while `--max-active-tokens` bounds live + routed prefix tokens. |
| `--kv4` | Switch | `false` | Uses 4-bit compressed KV cache (`WHT-KV4`, ~4× smaller than FP16). Conflicts with `--kv8` and `--kv-disk-spill`. |
| `--kv8` | Switch | `false` | Uses 8-bit compressed KV cache (~2× smaller than FP16). Conflicts with `--kv4` and `--kv-disk-spill`. |
| *(neither `--kv4` nor `--kv8`)* | — | FP16 | Uses uncompressed 16-bit floating-point KV cache. |
| `--kv-disk-spill` | Switch | `false` | Moves completed FP16 global pages into a private temporary file on disk (~32 KiB per token per lane). **Requires** `--sparse`. **Conflicts with** `--kv4`, `--kv8`, and `--ikv`. |
| `--ikv <IKV>` | Path | *(none)* | Mounts one precomputed `.ikv` prefix cartridge created with the exact same model files and KV mode. Conflicts with `--kv-disk-spill`. |

### Sparse Attention Options
Accepted by: `run`, `chat`, `bench`, `pack`, `check`, `serve`, `serve-pool`.

**Sparse attention** speeds up long contexts by attending only to the first 2 header pages (256 tokens), the most recent 1,024 tokens, and the most relevant far 128-token pages for each attention head.

| Flag | Type / Range | Default | Details & Requirements |
| --- | --- | --- | --- |
| `--sparse` | Switch | `false` | Turns on per-head sparse page selection on global attention layers. Turned on automatically by `serve-pool`. |
| `--sparse-leaders <MODE>` | `8` \| `4` \| `cross_pass_4` | `8` | Controls how the 8 global layers share page selections (`8` selects independently per layer; `4` and `cross_pass_4` share selections across paired layers). |
| `--top-k-pages <N>` | Integer `1..=256` | `64` | Number of far 128-token pages kept per head (`64` pages = 8,192 far tokens). Must be `<= --slab-pages` in `serve-pool`. |
| `--centroids` | Switch | `false` | Summarizes unselected far pages into a background average plane. **Requires** `--sparse`. |
| `--ivf-clusters <K>` | Integer `1..=1024` | *(none)* | Groups far pages into `K` coarse search clusters per head (`e-means` IVF). **Requires** `--ivf-nprobe`. |
| `--ivf-nprobe <P>` | Integer `1..=128` | *(none)* | Searches the `P` closest IVF clusters per step (`P <= K`). **Requires** `--ivf-clusters`. |

### Prompt Options
Accepted by: `run`, `bench`.

| Flag | Type / Range | Default | Details & Conflicts |
| --- | --- | --- | --- |
| `-p`, `--prompt <PROMPT>` | UTF-8 text | *(none)* | Passes prompt text directly on the command line. Conflicts with `-f`/`--file`. |
| `-f`, `--file <FILE>` | Path (max 64 MiB) | *(none)* | Reads UTF-8 prompt text from a file. Conflicts with `-p`/`--prompt`. |

For `run`, pass either `-p` or `-f`. For `bench`, omitting both uses a short built-in prompt.

### Sampling Options
Accepted by: `run`, `chat`.

| Flag | Type / Range | Default | Details & Conflicts |
| --- | --- | --- | --- |
| `-n`, `--max-tokens <N>` | Integer `1..=65536` | `128` | Maximum tokens to generate. |
| `--greedy` | Switch | `false` | Picks the single highest-scoring token at every step (`temperature = 0`). Conflicts with `--temp`. |
| `--temp <T>` | Float `>= 0.0` | `1.0` | Controls randomness (`0.0` matches `--greedy`; higher values increase variety). Conflicts with `--greedy`. |
| `--top-p <P>` | Float `(0.0, 1.0]` | `1.0` | Nucleus sampling cutoff: samples only from the top tokens whose probabilities sum to `P`. |
| `--top-k <K>` | Integer `0..=1024` | `0` | Samples only from the `K` highest-scoring tokens (`0` disables this filter). |
| `--seed <SEED>` | Unsigned 64-bit integer | `0` | Random number seed for repeatable CLI sampling (ignored with `--greedy`). |
| `--loopcd <OMEGA>` | Float `0.0..=2.0` | `0.0` | LoopCD contrastive decoding weight (`0.0` turns LoopCD off). |

### Network & Server Config Options
Accepted by: `serve`, `serve-pool`.

| Flag | Type / Range | Default | Details |
| --- | --- | --- | --- |
| `--config <FILE>` | Path (max 64 KiB) | *(auto for `serve`)* | Reads flat TOML settings from `FILE`. Flags you pass on the command line always override the file. |
| `--bind <ADDR:PORT>` | IP address + port | `127.0.0.1:8080` | Network interface and port to listen on. |
| `--allow-remote` | Switch | `false` | Required on the **command line** to bind to any non-loopback address (an address reachable from other machines, such as `0.0.0.0:8080`). Forbidden inside config files. |
| `--lanes <N>` | Integer `1..=16` | `1` | Maximum concurrent requests decoded together in continuous batching. |
| `--http2` | Switch | `false` | Enables HTTP/2 on `--bind` (ALPN `h2` over TLS 1.3, and cleartext prior-knowledge `h2c` on plain TCP or loopback). |
| `--http3` | Switch | `false` | Enables HTTP/3 over QUIC/UDP on the same `--bind` port alongside TCP, and sends `Alt-Svc: h3=":<port>"; ma=86400` on TCP responses. **Requires** TLS (`--tls-cert` + `--tls-key`, or `--tls-self-signed` on loopback). |
| `--tls-cert <FILE>` | Path (max 1 MiB) | *(none)* | PEM certificate chain for TLS 1.3 (HTTPS HTTP/1.1, HTTP/2, and HTTP/3). **Requires** `--tls-key`. **Conflicts with** `--tls-self-signed`. |
| `--tls-key <FILE>` | Path (max 1 MiB) | *(none)* | PEM private key matching `--tls-cert`. **Requires** `--tls-cert`. **Conflicts with** `--tls-self-signed`. |
| `--tls-self-signed` | Switch | `false` | Generates a temporary self-signed TLS 1.3 certificate for `localhost`, `127.0.0.1`, and `::1`, and prints its SHA-256 fingerprint. Allowed only on loopback binds. **Conflicts with** `--tls-cert` and `--tls-key`. |

---

## Subcommands

### `init`

Run interactive setup to probe your Mac's memory, download and verify a model, and write a server config file.

```sh
major-metal init [--config <FILE>]
```

| Flag | Default | What It Does |
| --- | --- | --- |
| `--config <FILE>` | `~/.config/major-metal/config.toml` | Saves settings to `FILE` instead of the default user config. Prompts before replacing an existing file. |

The menu has these choices:

| Choice | What It Does |
| --- | --- |
| `1`–`3` | Downloads and verifies a GGUF model. |
| `4` | Downloads and verifies both Neutrino-2 files. You must accept the license terms first. The default answer is no. |
| `5` *(default)* | Uses a local GGUF or `neutrino-2-mac.weights`, or skips the download. |
| `6` | Changes the settings and recalculates the memory estimates. |

`init` marks the largest model that fits as `Recommended`. It never recommends a model with license terms. If a Neutrino-2 download stops, run `init` again. It keeps the file that it already verified and fetches the other one.

**Examples:**

```sh
# Standard interactive setup
mm init

# Save a separate profile for another model or port
mm init --config work.toml
mm serve --config work.toml
```

---

### `update`

Check GitHub Releases for a newer Apple Silicon release of `major-metal` and replace the installed binary in place. You can also spell this command `upgrade`.

```sh
major-metal update [--check | -y | --yes]
major-metal upgrade [--check | -y | --yes]
```

| Flag | Default | What It Does |
| --- | --- | --- |
| `--check` | `false` | Checks GitHub Releases and prints whether a newer version is available without downloading or modifying your binary. Conflicts with `--yes`. |
| `-y`, `--yes` | `false` | Skips the confirmation prompt and installs the latest release immediately if it is newer. Conflicts with `--check`. |

Before replacing your binary, `update`:
1. Fetches the latest stable release from `antstanley/major-metal` over HTTPS and rejects draft or prerelease builds.
2. Compares the release version against your installed version and exits cleanly if you are already up to date.
3. Resolves symlinks (such as `~/.local/bin/mm -> major-metal`) so it updates the real binary and keeps your `mm` shortcut intact.
4. Prompts you to confirm unless you pass `-y` or `--yes`.
5. Downloads the release binary to a temporary file beside the installed binary, verifies its size and BLAKE3 checksum (a cryptographic fingerprint that detects tampered or incomplete downloads), and checks its `--version` output before swapping it into place. If any check fails, your existing binary stays untouched.

**Examples:**

```sh
# Check for an update and confirm before installing
mm update
mm upgrade

# Check only without installing
mm update --check

# Update without an interactive prompt
mm update --yes
```

---

### `run`

Generate a single text continuation, or a single chat answer when you include `--effort`.

```sh
major-metal run -m <MODEL> (-p <PROMPT> | -f <FILE>) [MODEL/SPARSE/SAMPLING OPTIONS] [--effort <LEVEL>]
```

| Additional Flag | Values | Default | What It Does |
| --- | --- | --- | --- |
| `--effort <LEVEL>` | `none` \| `minimal` \| `low` \| `medium` \| `high` \| `xhigh` | *(unset)* | Formats your prompt as a chat turn with the chosen [reasoning effort](#reasoning-effort). Omit `--effort` for raw text continuation. |

**Examples:**

```sh
# Deterministic text continuation
mm run -m "$MODEL" -c 4096 --kv4 --greedy -p "Hello" -n 32

# Chat-formatted answer from a file
mm run -m "$MODEL" -c 4096 --kv4 --effort low -f question.txt -n 256
```

---

### `chat`

Start an interactive multi-turn terminal chat that keeps conversation context between lines.

```sh
major-metal chat -m <MODEL> [MODEL/SPARSE/SAMPLING OPTIONS] [--system <TEXT>] [--hide-thinking] [--effort <LEVEL>]
```

| Additional Flag | Values | Default | What It Does |
| --- | --- | --- | --- |
| `--system <TEXT>` | UTF-8 text | *(none)* | Sets a system instruction at the start of the chat. |
| `--hide-thinking` | Switch | `false` | Hides the model's reasoning trace and prints only the final reply. |
| `--effort <LEVEL>` | `none` \| `minimal` \| `low` \| `medium` \| `high` \| `xhigh` | `medium` for Neutrino-2, `high` for other models | Sets the model's [reasoning effort](#reasoning-effort) level. |

Type `/exit` on a new line (or press **Ctrl-D**) to quit.

**Example:**

```sh
mm chat -m "$MODEL" -c 4096 --kv4 --effort low --hide-thinking \
  --system "Answer briefly in plain language."
```

---

### `serve`

Start the local HTTP/1.1, HTTP/2, and HTTP/3 + SSE server with OpenAI-compatible routes and diagnostics.

```sh
major-metal serve [MODEL/SPARSE OPTIONS] [NETWORK OPTIONS]
```

**How `serve` finds its config file:**
1. If you pass `--config <FILE>`, `serve` reads `<FILE>`.
2. If you pass neither `--config` nor `--model`, `serve` reads `./server.toml` if present, otherwise `~/.config/major-metal/config.toml`.
3. If you pass `-m`/`--model` without `--config`, `serve` skips automatic config lookup and uses CLI defaults.

Flags you pass on the command line always override the config file, including conflicting KV switches (for example, `--sparse --kv-disk-spill` overrides `kv4 = true`).

**Examples:**

```sh
# Use ./server.toml or ~/.config/major-metal/config.toml
mm serve

# Override port and lane count
mm serve --bind 127.0.0.1:9090 --lanes 2

# Serve with a single precomputed prefix cartridge
mm serve -m "$MODEL" -c 4096 --kv4 --ikv .local/chunks/survey.ikv

# Listen on your LAN (unauthenticated — use only on a trusted network)
mm serve --bind 0.0.0.0:8080 --allow-remote

# Enable HTTP/2 and HTTP/3 locally with a temporary self-signed TLS certificate
mm serve --http2 --http3 --tls-self-signed
```

See [Configuration File Reference](config-reference.md) for all TOML keys and [Server & HTTP API](server-and-api.md) for all HTTP endpoints.

---

### `serve-pool`

Start the HTTP/1.1, HTTP/2, and HTTP/3 server over a folder of `.ikv` cartridges. For each query, the built-in router selects the most relevant cartridges using an `IRX1` index and loads only needed pages into a bounded GPU slab cache. Sparse attention (`--sparse`) is turned on automatically.

```sh
major-metal serve-pool [MODEL/SPARSE OPTIONS] [NETWORK OPTIONS] [POOL OPTIONS]
```

| Pool Flag | Type / Range | Default | What It Does |
| --- | --- | --- | --- |
| `--ikv-dir <DIR>` | Directory path | *(required)* | Folder containing your `.ikv` cartridge files (can also be set in `--config`). |
| `--router-index <FILE>` | File path | *(required)* | Path to the `IRX1` binary router index to load or build (can also be set in `--config`). |
| `--ram-budget-gib <N>` | Integer GiB (`>= 0`) | `1` | Host RAM cache size for cartridge data blocks. `0` disables the block cache (staging memory is still reserved). |
| `--slab-pages <N>` | Integer `64..=1024` | `256` | Number of far-page cache slots per head in GPU memory. Must be `>= --top-k-pages`. |
| `--far-v-u3` | Switch | `false` | Compresses far-page Value rows in the GPU slab from 4-bit (68 B) to 3-bit (52 B). Requires `--kv4`. |
| `--preload-chunks` | Switch | `false` | Loads routed cartridge KV caches fully into memory instead of paging pages on demand. |
| `--anchor-chunk-label <LABEL>` | String | *(none)* | Always includes the named cartridge ahead of dynamically routed cartridges. |
| `--top-chunks <N>` | Integer `1..=12` | `2` | Maximum number of dynamic cartridges combined per query. |
| `--max-active-tokens <N>` | Integer `<= 1048576` | *(optional)* | Maximum combined tokens across routed cartridges plus live `-c` tokens. |
| `--build-index <NOTES_DIR>` | Directory path | *(none)* | Builds a fresh `IRX1` index at `--router-index` using one `<name>.md` file for each `<name>.ikv` file. Omit on later runs to reuse the saved index. |

`serve-pool` reads a TOML config only when you pass `--config <FILE>`.

**Example:**

```sh
# First run: build the router index and start serving
mm serve-pool -m "$MODEL" -c 256 --kv4 \
  --ikv-dir .local/chunks \
  --router-index .local/router.idx \
  --build-index .local/notes \
  --max-active-tokens 1024 \
  --slab-pages 64 \
  --ram-budget-gib 0

# Later runs: reuse the saved index
mm serve-pool -m "$MODEL" -c 256 --kv4 \
  --ikv-dir .local/chunks \
  --router-index .local/router.idx \
  --max-active-tokens 1024 \
  --slab-pages 64
```

---

### `bench`

Measure cold model load time, prompt processing (prefill), and generation speed (decode) across one or more lanes.

```sh
major-metal bench -m <MODEL> [MODEL/SPARSE OPTIONS] [-p <PROMPT> | -f <FILE>] [-n <MAX_TOKENS>] [--lanes <N>] [--json]
```

| Additional Flag | Type / Range | Default | What It Does |
| --- | --- | --- | --- |
| `-n`, `--max-tokens <N>` | Integer `1..=65536` | `16` | Number of tokens generated per lane. |
| `--lanes <N>` | Integer `1..=16` | `1` | When `> 1`, benchmarks both 1 lane and `N` concurrent lanes for comparison. |
| `--json` | Switch | `false` | Outputs results as JSON (`load_ms`, `single`, and `multi` timings/throughputs). |

The first generated token is timed with prefill; decode speed measures all subsequent tokens.

**Example:**

```sh
mm bench -m "$MODEL" -c 256 --kv4 --lanes 2 -n 16 --json
```

---

### `pack`

Precompute a UTF-8 text or Markdown file into a verified, read-only `IKV1` prefix cartridge (`.ikv`).

```sh
major-metal pack -m <MODEL> -f <FILE> -o <OUTPUT> [MODEL/SPARSE OPTIONS] [--bos-strip <N>] [--label <LABEL>]
```

| Additional Flag | Type / Range | Default | What It Does |
| --- | --- | --- | --- |
| `-f`, `--file <FILE>` | Path (max 64 MiB) | *(required)* | Input UTF-8 document to prefill. |
| `-o`, `--output <OUTPUT>` | New file path | *(required)* | Destination `.ikv` path. Must be a new file (`pack` never overwrites existing cartridges). |
| `--bos-strip <N>` | Integer `0..=64` | `8` | Prepends `N` beginning-of-sequence sink tokens during prefill and removes them from the stored sequence. |
| `--label <LABEL>` | UTF-8 string (max 256 B) | Output filename stem | Label stored inside the cartridge header (used by `--anchor-chunk-label` and routing). |

**Example:**

```sh
mm pack -m "$MODEL" -c 512 --kv4 -f notes/survey.md -o chunks/survey.ikv
```

---

### `check`

Compare teacher-forced Metal logits against a reference CPU dump to verify numerical accuracy. `check` works with GGUF models only, because Neutrino-2 has no reference engine.

```sh
major-metal check -m <MODEL> --ref <REFERENCE> [MODEL/SPARSE OPTIONS] [--max-kl <FLOAT>]
```

| Additional Flag | Type | Default | What It Does |
| --- | --- | --- | --- |
| `--ref <REFERENCE>` | Path | *(required)* | Reference teacher-forced logit dump to compare against. |
| `--max-kl <FLOAT>` | Float | `0.01` | Maximum allowed KL divergence before `check` exits with an error. |

See [Validation & Parity](validation.md) for instructions on producing reference dumps.

---

## Reasoning Effort

The effort level tells the model how much to reason before it answers. Each model family has its own scale:

| Level | Value sent to Inkling and Majorana | Value sent to Neutrino-2 |
| --- | ---: | ---: |
| `none` | 0 | 0 |
| `minimal` | 0.1 | 0.1 |
| `low` | 0.2 | 0.2 |
| `medium` | 0.7 | 0.45 *(default)* |
| `high` | 0.9 *(default)* | 0.8 |
| `xhigh` | 0.99 | 0.95 |

Neutrino-2 also has these chat rules:

- **Identity:** `major-metal` tells the model that it is Neutrino-2, as its publisher's template does. Your first system message follows that sentence. If your message already contains the word "Neutrino", it is sent unchanged.
- **No reasoning:** With `none`, the reply starts directly with the answer.

---

## CLI Error Codes

When a CLI command fails, `major-metal` prints a JSON error object with a stable `code` and a safe `message`:

| Code | What Happened | What to Do |
| --- | --- | --- |
| `memory_budget` | The model, KV cache, and scratch buffers exceed your Mac's GPU memory limit. | Enable `--kv4`, lower `-c`, lower `--lanes`, or switch to a smaller model. |
| `mapping_failed` | The file is missing, empty, or on a drive that does not support APFS copy-on-write cloning. | Check the file path and move the file onto a writable APFS drive. |
| `context_limit` | Your prompt, requested `-n`, and any mounted prefix exceed `-c`. | Increase `-c` (or `--max-active-tokens`) or shorten the prompt. |
| `invalid_argument` | Two flags conflict, a number is out of range, a TOML config entry is invalid, or `tokenizer.json` is missing beside the Neutrino-2 weights. | Check the error message against the tables above or run `mm <cmd> --help`. |
| `invalid_format` | A model, `.ikv`, or `.idx` file is corrupt, unsupported, or built for a different model/KV mode. | Re-verify the model. For Neutrino-2, use `neutrino-2-mac.weights`, not the server file. Rebuild the `.ikv` / `.idx` with the matching model and KV flags. |
| `invalid_text` | `tokenizer.json` is not the published file, or input is invalid UTF-8, exceeds tokenizer limits, or has an invalid chat/tool structure. | Save input as valid UTF-8 and check message/tool fields. For Neutrino-2, download the published `tokenizer.json` again. |
| `metal_compile` | Runtime Metal shader compilation failed. | Retry with `MAJOR_METAL_TIER=metal3`. |
| `capacity` | GPU allocation or concurrency capacity is temporarily full. | Retry shortly or lower `--lanes`. |
| `io_error` | File or network I/O failed (details redacted to `ErrorKind`). | Check file permissions, disk space, and bind port availability. |
| `update_failed` | Self-update could not check GitHub Releases, verify the download, or write the binary directory. | Check your internet connection and directory permissions, or pass `--yes` in non-interactive shells. Your existing binary is left unchanged. |
