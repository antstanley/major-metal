# CLI Command Reference

`major-metal` (also linked as `mm` by the installer) is a single Apple Silicon binary with eight subcommands.

```text
major-metal <COMMAND> [OPTIONS]
mm <COMMAND> [OPTIONS]
```

## Global Options

| Option | Description |
| --- | --- |
| `-h`, `--help` | Print help for the CLI or any subcommand (e.g. `mm serve --help`). |
| `-V`, `--version` | Print the installed version (e.g. `major-metal 0.1.3`). |

## Environment Variables

| Variable | Values | Effect |
| --- | --- | --- |
| `MAJOR_METAL_TIER` | `metal3` | Forces the Metal 3 `simdgroup_matrix` compute tier even on Metal 4-capable hardware (M5+). Unset (default) automatically selects Metal 4 when supported and falls back to Metal 3 otherwise. |

---

## Subcommands Overview

| Command | Purpose |
| --- | --- |
| [`init`](#init) | Interactive setup wizard: probes GPU memory, downloads/verifies a model, and writes a TOML server config. |
| [`run`](#run) | One-shot text continuation or Inkling chat answer (with `--effort`). |
| [`chat`](#chat) | Interactive multi-turn terminal chat retaining KV context across turns. |
| [`serve`](#serve) | Start the local HTTP/1.1 + SSE server (OpenAI-compatible routes + `/generate`, `/health`, `/info`). |
| [`serve-pool`](#serve-pool) | Start the HTTP/1.1 server backed by a routed pool of `.ikv` cartridges and a paged GPU LRU slab. |
| [`bench`](#bench) | Measure cold model load, prefill latency, and single-/multi-lane decode throughput. |
| [`pack`](#pack) | Precompute a prompt/document into a verified, immutable `IKV1` prefix cartridge (`.ikv`). |
| [`check`](#check) | Compare teacher-forced GPU logits against a reference CPU logit dump (`--ref`, `--max-kl`). |

---

## Shared Option Groups

Several subcommands share the same flag groups. Exact defaults, valid bounds, and conflict rules are listed below.

### Model, Context & KV Cache Options
Used by: `run`, `chat`, `bench`, `pack`, `check`, `serve`, `serve-pool`.

| Flag | Type / Range | Default | Notes & Conflicts |
| --- | --- | --- | --- |
| `-m`, `--model <MODEL>` | Path | *(required)* | Path to a GGUF v3 model file on a writable APFS volume. For `serve` / `serve-pool`, may come from `--config` or auto-discovered config. |
| `-c`, `--context <CONTEXT>` | Integer `1..=1048576` | `1024` | Total context budget in tokens (includes prompt, output allowance, and any single mounted `--ikv` prefix; for `serve-pool`, `-c` limits live tokens while `--max-active-tokens` bounds live + routed prefix). |
| `--kv4` | Switch | `false` | Use 4-bit Walsh-Hadamard compressed KV cache (`WHT-KV4`). Conflicts with `--kv8` and `--kv-disk-spill`. |
| `--kv8` | Switch | `false` | Use 8-bit compressed KV cache (`KV8`). Conflicts with `--kv4` and `--kv-disk-spill`. |
| *(neither `--kv4` nor `--kv8`)* | — | FP16 | Default uncompressed FP16 KV cache. |
| `--kv-disk-spill` | Switch | `false` | Spill complete FP16 global pages to a lane-private uncached anonymous file (~32 KiB disk/token/lane). **Requires** `--sparse`. **Conflicts with** `--kv4`, `--kv8`, and `--ikv`. |
| `--ikv <IKV>` | Path | *(none)* | Mount one immutable `.ikv` cartridge compiled under the exact same GGUF model and KV format. Conflicts with `--kv-disk-spill`. |

### Sparse Attention Options
Used by: `run`, `chat`, `bench`, `pack`, `check`, `serve`, `serve-pool`.

| Flag | Type / Range | Default | Notes & Dependencies |
| --- | --- | --- | --- |
| `--sparse` | Switch | `false` | Enable per-head far-page sparse attention (`KvPageWht2`) while keeping pinned header pages (first 2 pages / 256 tokens) and the recent 1,024-token local window. Automatically enabled by `serve-pool`. |
| `--sparse-leaders <MODE>` | `8` \| `4` \| `cross_pass_4` | `8` | Leader-sharing schedule across the 8 global attention layers (`8` = independent per slot; `4` / `cross_pass_4` = shared page selections across paired slots). |
| `--top-k-pages <N>` | Integer `1..=256` | `64` | Number of far 128-token pages attended per global head (`64` pages = 8,192 far tokens). Must be `<= --slab-pages` when using `serve-pool`. |
| `--centroids` | Switch | `false` | Include a background summary centroid plane for unselected far pages. **Requires** `--sparse`. |
| `--ivf-clusters <K>` | Integer `1..=1024` | *(none)* | Number of `e-means` IVF clusters per head for coarse page routing. **Requires** `--ivf-nprobe`. |
| `--ivf-nprobe <P>` | Integer `1..=128` | *(none)* | Number of IVF clusters probed per decode step (`<= ivf_clusters`). **Requires** `--ivf-clusters`. |

### Prompt Options
Used by: `run`, `bench`.

| Flag | Type / Range | Default | Notes & Conflicts |
| --- | --- | --- | --- |
| `-p`, `--prompt <PROMPT>` | UTF-8 string | *(none)* | Inline prompt text. Conflicts with `-f`/`--file`. |
| `-f`, `--file <FILE>` | Path (max 64 MiB) | *(none)* | Read UTF-8 prompt text from a file. Conflicts with `-p`/`--prompt`. |

*(For `run`, one of `-p` or `-f` is required. For `bench`, omitting both uses a built-in default prompt.)*

### Sampling Options
Used by: `run`, `chat`.

| Flag | Type / Range | Default | Notes & Conflicts |
| --- | --- | --- | --- |
| `-n`, `--max-tokens <N>` | Integer `1..=65536` | `128` | Maximum tokens to generate per turn / invocation. |
| `--greedy` | Switch | `false` | Deterministic argmax decoding (`temperature = 0`). Conflicts with `--temp`. |
| `--temp <T>` | Float `>= 0.0` | `1.0` | Sampling temperature (`0.0` is equivalent to `--greedy`). Conflicts with `--greedy`. |
| `--top-p <P>` | Float `(0.0, 1.0]` | `1.0` | Nucleus sampling cumulative probability threshold. |
| `--top-k <K>` | Integer `0..=1024` | `0` | Top-K candidate cutoff (`0` disables top-K filtering). |
| `--seed <SEED>` | Unsigned 64-bit integer | `0` | PRNG seed for CLI stochastic sampling (ignored when `--greedy`). |
| `--loopcd <OMEGA>` | Float `0.0..=2.0` | `0.0` | LoopCD contrastive decoding weight (`0.0` disables LoopCD). |

### Network & Server Config Options
Used by: `serve`, `serve-pool`.

| Flag | Type / Range | Default | Notes |
| --- | --- | --- | --- |
| `--config <FILE>` | Path (max 64 KiB) | *(auto for `serve`)* | Load flat TOML settings from `FILE`. Explicit CLI flags always override values in the file. |
| `--bind <ADDR:PORT>` | Socket address | `127.0.0.1:8080` | TCP listen address and port. |
| `--allow-remote` | Switch | `false` | Required on the **command line** to bind to any non-loopback IP (such as `0.0.0.0:8080` or `[::]:8080`). Forbidden inside TOML config files. |
| `--lanes <N>` | Integer `1..=16` | `1` | Maximum concurrent continuous-batching inference lanes. |

---

## Subcommand Details

### `init`

Choose a GGUF for this Mac, verify/download it, and generate a server TOML config.

```sh
major-metal init [--config <FILE>]
```

| Flag | Default | Description |
| --- | --- | --- |
| `--config <FILE>` | `~/.config/major-metal/config.toml` | Destination path for the generated TOML config. Prompts before overwriting an existing file. |

**Behavior:**
- Probes unified memory and Metal wired caps, displays peak memory estimates for Majorana-1S (`1.5 bpw`), Majorana-1 (`1.716 bpw`), and Inkling 2 Mini (`Q4_K_M`), and recommends the largest model that fits.
- Downloads pinned models via HTTPS `curl` into `~/.local/share/major-metal/models/` and verifies exact byte size and SHA-256 before moving into place (reusing already-verified files).
- Allows selecting option **4** to supply a local GGUF path or option **5** to adjust bind address, context, KV format, and lanes before recalculating.

**Examples:**

```sh
# Interactive setup writing ~/.config/major-metal/config.toml
mm init

# Create a separate named profile
mm init --config work.toml
mm serve --config work.toml
```

---

### `run`

Generate a single text continuation, or a single Inkling chat-formatted response when `--effort` is provided.

```sh
major-metal run -m <MODEL> (-p <PROMPT> | -f <FILE>) [MODEL/SPARSE/SAMPLING OPTIONS] [--effort <LEVEL>]
```

| Additional Flag | Values | Default | Description |
| --- | --- | --- | --- |
| `--effort <LEVEL>` | `none` \| `minimal` \| `low` \| `medium` \| `high` \| `xhigh` | *(unset)* | When set, wraps the prompt as an Inkling chat user turn with the given thinking effort level and parses the model's reply frames. When omitted, runs raw text continuation. |

**Examples:**

```sh
# Deterministic continuation
mm run -m "$MODEL" -c 4096 --kv4 --greedy -p "Hello" -n 32

# Chat answer with low thinking effort from a prompt file
mm run -m "$MODEL" -c 4096 --kv4 --effort low -f question.txt -n 256
```

---

### `chat`

Interactive multi-turn terminal chat preserving KV cache state across lines.

```sh
major-metal chat -m <MODEL> [MODEL/SPARSE/SAMPLING OPTIONS] [--system <TEXT>] [--hide-thinking] [--effort <LEVEL>]
```

| Additional Flag | Values | Default | Description |
| --- | --- | --- | --- |
| `--system <TEXT>` | UTF-8 string | *(none)* | Optional system instruction prepended to the conversation. |
| `--hide-thinking` | Switch | `false` | Hide `<|content_thinking|>` reasoning traces in terminal output. |
| `--effort <LEVEL>` | `none` \| `minimal` \| `low` \| `medium` \| `high` \| `xhigh` | `high` | Inkling reasoning effort level. |

Type `/exit` on a line by itself (or send EOF with Ctrl-D) to exit cleanly.

**Example:**

```sh
mm chat -m "$MODEL" -c 4096 --kv4 --effort low --hide-thinking \
  --system "Answer concisely in plain text."
```

---

### `serve`

Start the HTTP/1.1 + SSE inference server with OpenAI-compatible completion routes and diagnostics.

```sh
major-metal serve [MODEL/SPARSE OPTIONS] [NETWORK OPTIONS]
```

**Config Discovery Order:**
1. If `--config <FILE>` is passed, `serve` loads `FILE`.
2. If neither `--config` nor `--model` is passed, `serve` loads `./server.toml` if present in the current directory, otherwise `~/.config/major-metal/config.toml`.
3. If `--model` is passed without `--config`, automatic config discovery is skipped and CLI defaults apply.

Explicit CLI flags override settings from the config file, including conflicting KV cache flags (e.g., passing `--sparse --kv-disk-spill` overrides `kv4 = true` in a config file).

**Examples:**

```sh
# Start using ./server.toml or ~/.config/major-metal/config.toml
mm serve

# Override port and lanes from the command line
mm serve --bind 127.0.0.1:9090 --lanes 2

# Explicit standalone server with a precomputed prefix cartridge
mm serve -m "$MODEL" -c 4096 --kv4 --ikv .local/chunks/survey.ikv

# Expose on LAN (unauthenticated — trusted networks only)
mm serve --bind 0.0.0.0:8080 --allow-remote
```

See [Configuration File Reference](config-reference.md) for all TOML keys and [Server Configuration & HTTP API](server-and-api.md) for all HTTP endpoints.

---

### `serve-pool`

Start the HTTP/1.1 server over a directory of `.ikv` cartridges routed by an `IRX1` binary index with a bounded GPU LRU slab. Sparse attention (`--sparse`) is enabled automatically.

```sh
major-metal serve-pool [MODEL/SPARSE OPTIONS] [NETWORK OPTIONS] [POOL OPTIONS]
```

| Pool Flag | Type / Range | Default | Description |
| --- | --- | --- | --- |
| `--ikv-dir <DIR>` | Directory path | *(required)* | Directory containing `.ikv` cartridge files (may be supplied in `--config`). |
| `--router-index <FILE>` | File path | *(required)* | Path to the `IRX1` binary router index to load or create (may be supplied in `--config`). |
| `--ram-budget-gib <N>` | Integer GiB (`>= 0`) | `1` | Host RAM cache budget for cartridge blocks. `0` disables the block cache (staging memory is still reserved). |
| `--slab-pages <N>` | Integer `64..=1024` | `256` | Number of LRU far pages per head in the GPU slab. Must be `>= --top-k-pages`. |
| `--far-v-u3` | Switch | `false` | Compress far-page Value rows in the GPU slab from WHT-KV4 (68 B) to 3-bit (`U3`, 52 B). Requires `--kv4`. |
| `--preload-chunks` | Switch | `false` | Keep routed cartridge KV tensors resident in GPU/RAM instead of demand-paging cold chunks on faults. |
| `--anchor-chunk-label <LABEL>` | String | *(none)* | Always prepend the named cartridge label before dynamically routed chunks. |
| `--top-chunks <N>` | Integer `1..=12` | `2` | Maximum dynamic cartridges stitched per query. |
| `--max-active-tokens <N>` | Integer `<= 1048576` | *(optional)* | Maximum combined tokens (routed prefix + live `-c` context). |
| `--build-index <NOTES_DIR>` | Directory path | *(none)* | Build a fresh `IRX1` index at `--router-index` using one matching `<basename>.md` per `<basename>.ikv` before serving. Omit on subsequent runs to reuse the verified index. |

> Unlike `serve`, `serve-pool` does not auto-discover `./server.toml`; pass `--config <FILE>` explicitly if using a TOML config file.

**Example:**

```sh
# First run: build router index from Markdown sources and serve
mm serve-pool -m "$MODEL" -c 256 --kv4 \
  --ikv-dir .local/chunks \
  --router-index .local/router.idx \
  --build-index .local/notes \
  --max-active-tokens 1024 \
  --slab-pages 64 \
  --ram-budget-gib 0

# Subsequent runs: reuse the existing verified index
mm serve-pool -m "$MODEL" -c 256 --kv4 \
  --ikv-dir .local/chunks \
  --router-index .local/router.idx \
  --max-active-tokens 1024 \
  --slab-pages 64
```

---

### `bench`

Measure cold model load time, prefill throughput, and decode throughput across 1 or more lanes.

```sh
major-metal bench -m <MODEL> [MODEL/SPARSE OPTIONS] [-p <PROMPT> | -f <FILE>] [-n <MAX_TOKENS>] [--lanes <N>] [--json]
```

| Additional Flag | Type / Range | Default | Description |
| --- | --- | --- | --- |
| `-n`, `--max-tokens <N>` | Integer `1..=65536` | `16` | Tokens generated per lane during the benchmark. |
| `--lanes <N>` | Integer `1..=16` | `1` | When `> 1`, runs both a 1-lane baseline and an `N`-lane concurrent benchmark. |
| `--json` | Switch | `false` | Emit structured JSON telemetry (`load_ms`, `single`, and `multi` with `prefill_ms`, `prefill_tok_s`, `decode_ms`, `decode_tok_s`, `agg_decode_tok_s`, `wall_ms`). |

*(The first generated token is timed with prefill; decode throughput counts subsequent tokens.)*

**Example:**

```sh
mm bench -m "$MODEL" -c 256 --kv4 --lanes 2 -n 16 --json
```

---

### `pack`

Precompute a UTF-8 text/Markdown file into an immutable, BLAKE3/FNV-verified `IKV1` prefix cartridge.

```sh
major-metal pack -m <MODEL> -f <FILE> -o <OUTPUT> [MODEL/SPARSE OPTIONS] [--bos-strip <N>] [--label <LABEL>]
```

| Additional Flag | Type / Range | Default | Description |
| --- | --- | --- | --- |
| `-f`, `--file <FILE>` | Path (max 64 MiB) | *(required)* | Input UTF-8 document to prefill and store. |
| `-o`, `--output <OUTPUT>` | New file path | *(required)* | Output `.ikv` path. Must not already exist (atomic no-clobber write). |
| `--bos-strip <N>` | Integer `0..=64` | `8` | Prepends `N` BOS sink tokens during prefill and strips them from the stored cartridge sequence. |
| `--label <LABEL>` | UTF-8 string (max 256 B) | Output file stem | Cartridge label stored in the `IKV1` header (used for `--anchor-chunk-label` and routing). |

**Example:**

```sh
mm pack -m "$MODEL" -c 512 --kv4 -f notes/survey.md -o chunks/survey.ikv
```

---

### `check`

Compare teacher-forced Metal logits against a reference CPU logit dump for parity verification.

```sh
major-metal check -m <MODEL> --ref <REFERENCE> [MODEL/SPARSE OPTIONS] [--max-kl <FLOAT>]
```

| Additional Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `--ref <REFERENCE>` | Path | *(required)* | Reference teacher-forced logit dump directory/file. |
| `--max-kl <FLOAT>` | Float | `0.01` | Maximum tolerated KL divergence before exiting non-zero. |

See [Validation & Parity](validation.md) for how to generate reference dumps.

---

## CLI Error Codes

When a CLI command fails, `major-metal` prints a structured error envelope with a stable `code` and redacted `message`:

| Code | Common Cause & Fix |
| --- | --- |
| `memory_budget` | Model + KV + scratch exceeds Metal working set or wired limit. Reduce `-c`, reduce `--lanes`, enable `--kv4`, or switch to a smaller model. |
| `mapping_failed` | File missing, empty, non-regular, or not on a writable APFS volume (for copy-on-write snapshot cloning). |
| `context_limit` | Prompt + requested `max_tokens` (+ mounted prefix) exceeds `-c`. Increase `-c` or shorten the input. |
| `invalid_argument` | Conflicting or out-of-range CLI flags or malformed TOML config. |
| `invalid_format` | Corrupt/unsupported GGUF v3, `IKV1`, or `IRX1` file, or mismatched model/KV provenance. |
| `invalid_text` | Invalid UTF-8 input, tokenizer limit exceeded, or invalid chat turn/tool schema. |
| `metal_compile` | Runtime Metal shader compilation failed. Try `MAJOR_METAL_TIER=metal3`. |
| `capacity` | Backend allocation or concurrency capacity temporarily unavailable. |
| `io_error` | Filesystem or socket I/O error (redacted to `std::io::ErrorKind`). |
