# Memory, Sparse Attention & Cartridges

Use this guide to fit larger models and longer contexts into Apple Silicon unified memory, save reusable prompt prefixes into `.ikv` cartridges, serve routed document pools, and fix common memory errors.

---

## How Unified Memory Budgeting Works

On Apple Silicon, macOS, apps, and Metal GPU buffers share one pool of RAM. Before allocating GPU memory, `major-metal` checks your Mac's working set, wired memory cap, physical memory, and OS reserves. It never alters your system settings. If a plan will not fit, `major-metal` exits cleanly and prints both the required bytes and the available cap.

### Choose the Right KV Cache Mode

A **KV cache** stores the model's attention state for past tokens. Choosing a smaller KV format lets you run longer contexts or more concurrent lanes in the same RAM.

| Mode | Flag | When to Choose It | Memory Trade-Off |
| --- | --- | --- | --- |
| **WHT-KV4** | `--kv4` | Best default for everyday serving, 8–16 GB Macs, long contexts, and `.ikv` cartridges. | Smallest (~4× less RAM than FP16). |
| **KV8** | `--kv8` | When you want higher KV precision than KV4 while still saving memory. | Medium (~2× less RAM than FP16). |
| **FP16** | *(default)* | When you have plenty of RAM and want uncompressed KV precision. | Largest. |
| **FP16 + Disk Spill** | `--sparse --kv-disk-spill` | Long single-lane FP16 contexts without mounting `--ikv`. | Keeps only the recent window and GPU cache slab in RAM; stores completed pages in a private temp file (~32 KiB disk per token per lane). |

### Four Ways to Make a Workload Fit
1. Turn on `--kv4` (already enabled by `mm init` and `server.toml`).
2. Lower `-c` (context length). Remember `-c` covers your prompt, reply, and any mounted `--ikv` prefix.
3. Lower `--lanes` (each lane reserves its own KV cache).
4. Run `mm init` and choose option **6** to preview peak GPU memory across different settings before starting the server.

---

## Use Sparse Attention for Long Contexts

Add `--sparse` when working with long documents so global attention layers focus on the most relevant parts of the context instead of scanning every past token:

- Always keeps the **first 2 header pages** (256 tokens) and the **most recent 1,024 tokens**.
- Picks the top `--top-k-pages` far 128-token pages per attention head (default `64` pages = 8,192 far tokens; max `256`).
- Optional tuning:
  - `--sparse-leaders 8|4|cross_pass_4`: Share page selections across paired global layers (`4` or `cross_pass_4`) to cut selection work.
  - `--centroids`: Summarize unselected far pages into a background average plane so skipped pages still contribute context.
  - `--ivf-clusters <K> --ivf-nprobe <P>`: Add coarse cluster search (`K <= 1024`, `P <= 128`) for very long contexts.

**Example (long sparse context with KV4):**

```sh
mm serve -m "$MODEL" -c 32768 --kv4 --sparse --top-k-pages 64 --centroids
```

**Example (long sparse FP16 with disk spill):**

```sh
mm run -m "$MODEL" -c 16384 --sparse --kv-disk-spill -f long_doc.txt -n 128
```

---

## Reuse a Long Prompt with a Single Cartridge (`pack` + `serve --ikv`)

When many requests share the same long system prompt or reference document, precompute its KV cache once into an immutable `.ikv` file (**cartridge**). The server mounts the cartridge and skips re-processing that document on every request.

> **Important:** Always use the **exact same model files and KV mode** (`--kv4`, `--kv8`, or FP16) for `pack` and `serve`. Cartridges store whole-file fingerprints and fail closed if the model or KV format differs. For Neutrino-2, the fingerprint covers both the weights file and `tokenizer.json`.

### Step 1: Pack Your Document

```sh
mkdir -p .local/notes .local/chunks
printf 'The survey closed on Monday.\n' > .local/notes/survey.md

mm pack -m "$MODEL" -c 256 --kv4 \
  -f .local/notes/survey.md \
  -o .local/chunks/survey.ikv
```

- `--bos-strip` defaults to `8`, prepending 8 sink tokens during prefill and stripping them from the saved sequence.
- `-o` must point to a new file path (`pack` never overwrites an existing cartridge).

### Step 2: Start the Server with the Mounted Cartridge

```sh
mm serve -m "$MODEL" -c 512 --kv4 --ikv .local/chunks/survey.ikv
```

Every request on `/v1/chat/completions`, `/v1/completions`, and `/generate` now starts from that precomputed prefix. On `/generate`, pass `"use_prefix": false` to skip the prefix for a single request.

---

## Serve a Collection of Documents (`serve-pool`)

When you have many documents, pack each one into its own `.ikv` cartridge and serve them together with `serve-pool`. For each incoming query, the built-in router scores passages using a binary `IRX1` index, selects up to `--top-chunks` relevant cartridges, and pages needed KV data into a bounded GPU **slab** (a fixed-size GPU cache with least-recently-used eviction).

### Step 1: Pack One Cartridge per Markdown File

Give each Markdown file and its `.ikv` cartridge the same basename (for example, `notes/api.md` and `chunks/api.ikv`):

```sh
for md in .local/notes/*.md; do
  name=$(basename "$md" .md)
  mm pack -m "$MODEL" -c 4096 --kv4 -f "$md" -o ".local/chunks/$name.ikv"
done
```

### Step 2: Build the Router Index and Start `serve-pool`

```sh
mm serve-pool -m "$MODEL" -c 256 --kv4 \
  --ikv-dir .local/chunks \
  --router-index .local/router.idx \
  --build-index .local/notes \
  --max-active-tokens 1024 \
  --slab-pages 64 \
  --ram-budget-gib 0
```

- **First run:** `--build-index .local/notes` creates `.local/router.idx` and records every cartridge's digest.
- **Later runs:** Omit `--build-index` to start right away from `.local/router.idx`. Whenever you add or replace a `.ikv` file, re-run with `--build-index` so digests stay in sync.
- **Context split:** `-c` limits live tokens (prompt + reply), while `--max-active-tokens` limits total tokens across routed cartridges plus live tokens.

### Tuning Pool Memory & Speed

| Option | Effect |
| --- | --- |
| `--slab-pages <N>` (`64..=1024`, default `256`) | GPU slab cache capacity per head. Must be `>= --top-k-pages`. |
| `--far-v-u3` (with `--kv4`) | Compresses far-page Value rows in the GPU slab from 68 B to 52 B to save GPU RAM. |
| `--ram-budget-gib <N>` (default `1`) | Host RAM cache for cartridge blocks (`0` reads straight from disk through bounded staging memory). |
| `--preload-chunks` | Keeps routed cartridge KV data in memory instead of paging pages on cache misses. |
| `--anchor-chunk-label <LABEL>` | Always includes one pinned cartridge ahead of dynamically routed chunks. |

---

## Troubleshooting

| Problem or Error | Likely Cause | How to Fix It |
| --- | --- | --- |
| `memory_budget`: `Need ... bytes, cap is ... bytes` | Model + KV + scratch exceeds your Mac's GPU budget. | Add `--kv4`, lower `-c` or `--lanes`, or switch to a smaller model such as Majorana-1S (`1.5 bpw`). |
| `mapping_failed`: `Check the file and writable APFS parent directory` | File is missing, empty, or stored on a non-APFS drive (such as exFAT, FAT32, or SMB). | Move the model or `.ikv` file onto a writable APFS drive. |
| `context_limit`: `Increase -c or shorten input` | Prompt + `max_tokens` + mounted prefix exceeds `-c`. | Raise `-c` (or `--max-active-tokens`), shorten the prompt, or lower `max_tokens`. |
| `503 memory_pressure_critical` | macOS signaled critical RAM pressure; the server shed caches and paused new requests. | Close memory-heavy apps and wait until `GET /health` returns `"ready"`, or restart with smaller `-c`. |
| `metal_compile` or Metal 4 errors on M5+ | Metal 4 pipeline probe failed on this OS/device. | Run with `MAJOR_METAL_TIER=metal3` to use the universal Metal 3 path. |
| `mm` runs another program | The installer kept your existing `mm` command. | Run `major-metal` instead (identical binary). |
| `mm serve` loads the wrong model | Without `--config` or `-m`, `serve` reads `./server.toml` in your current folder before `~/.config/major-metal/config.toml`. | Run `mm serve --config "$HOME/.config/major-metal/config.toml"`. |
