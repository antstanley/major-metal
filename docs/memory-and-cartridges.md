# Memory, Sparse Attention & Cartridges

`major-metal` runs on Apple Silicon unified memory, where macOS, host processes, and Metal share the same physical RAM. This guide explains how to size context windows, choose KV cache formats, precompute `.ikv` prefixes, and run routed macro-RAG pools.

---

## Memory Budgeting & KV Cache Modes

Before allocating GPU buffers, `major-metal` checks your Mac's Metal working set, wired memory limit (`iogpu.wired_limit_mb`), physical RAM, and host reserves. The process **never** modifies system `sysctl` settings. If a plan does not fit, startup fails cleanly with the required bytes and cap.

### Choosing a KV Cache Format

| Mode | Flag | Best For | Memory Footprint |
| --- | --- | --- | --- |
| **WHT-KV4** | `--kv4` | Everyday serving, 8–16 GB Macs, long contexts, `.ikv` cartridges | Lowest (~4× smaller than FP16) |
| **KV8** | `--kv8` | Higher KV precision than KV4 with ~2× savings over FP16 | Medium |
| **FP16** | *(default)* | Highest KV precision or short contexts on Macs with ample RAM | Highest |
| **FP16 + Disk Spill** | `--sparse --kv-disk-spill` | Very long single-lane FP16 contexts without mounting `--ikv` | Keeps only recent window + GPU slab in RAM; uses ~32 KiB disk per token per lane in a private uncached temp file |

**Tips to fit a workload:**
1. Enable `--kv4` (already the default in `mm init` and `server.toml`).
2. Lower `-c` (context length) — remember `-c` includes prompt + output allowance + any single mounted `--ikv` prefix.
3. Lower `--lanes` (each lane reserves its own KV cache).
4. Use `mm init` (option **5**) to preview estimated peak GPU memory across different settings before starting the server.

---

## Long Contexts & Sparse Attention

Passing `--sparse` activates `KvPageWht2` per-head sparse page selection on the 8 global attention layers (the 40 sliding-window layers always attend over their fixed 1,024-token local window):

- Always attends to the **2 pinned header pages** (first 256 tokens) and the **1,024-token recent local window**.
- Selects the top `--top-k-pages` far 128-token pages per head (default `64` pages = 8,192 far tokens; max `256`).
- Optional tuning flags:
  - `--sparse-leaders 8|4|cross_pass_4` — Share page selections across paired global slots (`4` or `cross_pass_4`) to reduce selection overhead.
  - `--centroids` — Fold unselected far pages into a background summary plane.
  - `--ivf-clusters <K> --ivf-nprobe <P>` — Use `e-means` IVF coarse routing (`K <= 1024`, `P <= 128`) for very large page counts.

**Example (long sparse context with KV4):**

```sh
mm serve -m "$MODEL" -c 32768 --kv4 --sparse --top-k-pages 64 --centroids
```

**Example (unmounted sparse FP16 with disk spill):**

```sh
mm run -m "$MODEL" -c 16384 --sparse --kv-disk-spill -f long_doc.txt -n 128
```

---

## Single Precomputed Prefix Cartridges (`pack` + `serve --ikv`)

If many requests share the same long system prompt, codebase summary, or reference document, precompute its KV cache once into an immutable `IKV1` cartridge (`.ikv`) and mount it at serve time.

> **Provenance rule:** Always use the **exact same GGUF model and KV format** (`--kv4`, `--kv8`, or FP16) for `pack` and `serve`. Cartridges embed whole-file digests and fail closed on mismatch.

### 1. Pack a Document

```sh
mkdir -p .local/notes .local/chunks
printf 'The survey closed on Monday.\n' > .local/notes/survey.md

mm pack -m "$MODEL" -c 256 --kv4 \
  -f .local/notes/survey.md \
  -o .local/chunks/survey.ikv
```

- By default `--bos-strip 8` prepends 8 BOS sink tokens before prefill and strips them from the stored sequence.
- The `-o` output path must not already exist (atomic no-clobber write).

### 2. Serve with the Mounted Prefix

```sh
mm serve -m "$MODEL" -c 512 --kv4 --ikv .local/chunks/survey.ikv
```

Requests on `/v1/chat/completions`, `/v1/completions`, and `/generate` automatically reuse the precomputed prefix KV state without re-prefilling it (on `/generate`, you can pass `"use_prefix": false` to bypass it for a single call).

---

## Multi-Cartridge Macro-RAG Pools (`serve-pool`)

When you have a collection of documents, pack each one into its own `.ikv` cartridge and serve them with `serve-pool`. On each incoming query, `Router v2` scores passages using BM25 + Markdown hub links (`IRX1` binary index), selects up to `--top-chunks` cartridges (plus an optional always-on `--anchor-chunk-label`), and executes sparse attention through a bounded GPU LRU slab.

### 1. Pack Your Corpus

Keep one Markdown file per cartridge basename (e.g., `notes/api.md` ↔ `chunks/api.ikv`, `notes/survey.md` ↔ `chunks/survey.ikv`):

```sh
for md in .local/notes/*.md; do
  name=$(basename "$md" .md)
  mm pack -m "$MODEL" -c 4096 --kv4 -f "$md" -o ".local/chunks/$name.ikv"
done
```

### 2. Build the Router Index and Serve

```sh
mm serve-pool -m "$MODEL" -c 256 --kv4 \
  --ikv-dir .local/chunks \
  --router-index .local/router.idx \
  --build-index .local/notes \
  --max-active-tokens 1024 \
  --slab-pages 64 \
  --ram-budget-gib 0
```

- **First run:** `--build-index .local/notes` builds and verifies `.local/router.idx` from your Markdown files and cartridge digests.
- **Subsequent runs:** Omit `--build-index` to start immediately using the saved `.local/router.idx`. Whenever you add or replace a `.ikv` file, re-run with `--build-index` so whole-file digests stay in sync.
- **Context split:** `-c` limits live tokens (prompt + generation), while `--max-active-tokens` limits total tokens including the stitched routed cartridges.
- **Slab & RAM tuning:**
  - `--slab-pages` (`64..=1024`, default `256`) controls the GPU LRU slab capacity per head and must be `>= --top-k-pages`.
  - `--far-v-u3` (with `--kv4`) compresses far-page values in the slab from 68 B to 52 B per row to save GPU memory.
  - `--ram-budget-gib` controls the host RAM block cache for `.ikv` reads (`0` uses direct uncached NVMe reads with bounded staging memory).
  - `--preload-chunks` keeps routed chunks resident instead of demand-paging on misses.
  - `--anchor-chunk-label <NAME>` always includes one base cartridge ahead of dynamically routed chunks.

---

## Troubleshooting

| Symptom / Error | Cause & Resolution |
| --- | --- |
| `memory_budget`: `Need ... bytes, cap is ... bytes` | Workload exceeds your Mac's Metal working set or wired limit. Switch to `--kv4`, reduce `-c`, reduce `--lanes`, or choose Majorana-1S (`1.5 bpw`). |
| `mapping_failed`: `Check the file and writable APFS parent directory` | Model/cartridge path is missing, empty, or on a non-APFS volume (such as exFAT/FAT32/SMB) where APFS copy-on-write cloning (`fclonefileat`) is unsupported. Move the file onto an APFS volume. |
| `context_limit`: `Increase -c or shorten input` | Prompt tokens + `max_tokens` + mounted prefix exceeds `-c`. Increase `-c` (or `--max-active-tokens` for `serve-pool`) or lower `max_tokens`. |
| `503 memory_pressure_critical` | macOS signaled critical unified memory pressure. The server automatically sheds cartridge caches and pauses new inference until pressure returns to normal; close memory-heavy apps or restart with a smaller context/model. |
| `metal_compile` or Metal 4 issues on M5+ | Force the universal Metal 3 baseline with `MAJOR_METAL_TIER=metal3 mm serve`. |
| `mm` runs a different tool on your Mac | The installer preserves any pre-existing `mm` command. Use `major-metal` instead (both run the exact same binary). |
| `serve` picks up the wrong model | When run without `--config` or `-m`, `serve` reads `./server.toml` in your current directory before `~/.config/major-metal/config.toml`. Pass `--config "$HOME/.config/major-metal/config.toml"` to pin your user config. |
