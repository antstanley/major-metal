# Configuration File Reference

`major-metal serve` and `major-metal serve-pool` can load server settings from a flat TOML file (`server.toml` or `~/.config/major-metal/config.toml`). Local CLI commands (`run`, `chat`, `bench`, `pack`, `check`) do not read server config files.

---

## File Format & Limits

- **Format:** Flat TOML key-value pairs at the document root (no `[section]` tables).
- **Maximum size:** `64 KiB` (`65,536` bytes, inclusive). Larger files are rejected.
- **Encoding:** UTF-8.
- **Key names:** Exact `snake_case` equivalents of the long CLI flags (e.g., `--top-k-pages` → `top_k_pages`).
- **Strict validation:** Unknown keys, wrong value types, and forbidden keys are always rejected — even when the same setting is overridden on the command line.

---

## Discovery & Precedence Rules

### `major-metal serve`
1. If `--config <FILE>` is passed, `serve` reads `<FILE>`.
2. If **neither** `--config` **nor** `-m`/`--model` is passed:
   - `serve` checks `./server.toml` in your current working directory first. (If `./server.toml` exists — even as a broken symlink or unreadable file — its error is surfaced rather than silently falling back.)
   - If `./server.toml` does not exist and `$HOME` is an absolute path, `serve` reads `~/.config/major-metal/config.toml`.
3. If `-m`/`--model` is passed without `--config`, automatic config discovery is skipped and standard CLI defaults apply.

### `major-metal serve-pool`
- `serve-pool` **never** auto-discovers `./server.toml` or `~/.config/major-metal/config.toml`. Pass `--config <FILE>` explicitly to load a config file.
- Required settings (`model`, `ikv_dir`, `router_index`) may come from the config file, the command line, or a mix of both.

### Path Resolution
- **Inside a config file:** Relative paths (for `model`, `ikv`, `ikv_dir`, `router_index`, `build_index`) are resolved relative to the **config file's parent directory**. Absolute paths are used as-is.
- **On the command line:** Relative paths passed via CLI flags are resolved relative to your **current working directory**.
- Empty or whitespace-only path strings in TOML are rejected.

### CLI Override Precedence & Conflict Matrix
- Any flag passed explicitly on the command line overrides the corresponding key in the config file.
- Boolean switches set to `false` in TOML are omitted (equivalent to leaving the key unset).
- Passing a conflicting KV cache flag on the command line automatically suppresses the conflicting key from the config file:

| Key in Config File | Suppressed Automatically When CLI Explicitly Passes |
| --- | --- |
| `kv4 = true` | `--kv8` or `--kv-disk-spill` |
| `kv8 = true` | `--kv4` or `--kv-disk-spill` |
| `kv_disk_spill = true` | `--kv4`, `--kv8`, or `--ikv` |
| `ikv = "..."` | `--kv-disk-spill` |

*(To run default FP16 when a config file sets `kv4 = true`, either remove `kv4 = true` in a separate config file or pass `-m <MODEL>` without `--config`.)*

---

## Forbidden Keys

These keys are always rejected in TOML config files:

| Key | Reason |
| --- | --- |
| `allow_remote` | Remote non-loopback access requires passing `--allow-remote` explicitly on the command line. A config file cannot expose an unauthenticated server on its own. |
| `config` | Config files cannot include or chain other config files. |
| `help`, `version` | CLI meta-flags only. |
| Any `serve-pool`-only key in a `serve` config | Rejected as an unknown server setting when running `mm serve`. |

---

## Complete Key Reference

### Model, Context & KV Cache (`serve` and `serve-pool`)

| Key | TOML Type | Default | Valid Values / Constraints | CLI Equivalent |
| --- | --- | --- | --- | --- |
| `model` | String (path) | *(required)* | Non-empty path to a GGUF v3 file on a writable APFS volume. | `-m`, `--model` |
| `context` | Integer | `1024` | `1..=1048576` tokens. For `serve`, includes prompt + output + any `--ikv` prefix. For `serve-pool`, limits live tokens. | `-c`, `--context` |
| `kv4` | Boolean | `false` | Enables `WHT-KV4` 4-bit KV cache. Conflicts with `kv8` and `kv_disk_spill`. | `--kv4` |
| `kv8` | Boolean | `false` | Enables `KV8` 8-bit KV cache. Conflicts with `kv4` and `kv_disk_spill`. | `--kv8` |
| `kv_disk_spill` | Boolean | `false` | Spills complete FP16 global pages to a lane-private uncached temp file. **Requires** `sparse = true`. Conflicts with `kv4`, `kv8`, and `ikv`. | `--kv-disk-spill` |
| `ikv` | String (path) | *(unset)* | Path to a single verified `.ikv` prefix cartridge matching the same GGUF and KV mode. Conflicts with `kv_disk_spill`. | `--ikv` |

### Sparse Attention (`serve` and `serve-pool`)

| Key | TOML Type | Default | Valid Values / Constraints | CLI Equivalent |
| --- | --- | --- | --- | --- |
| `sparse` | Boolean | `false` (`true` for `serve-pool`) | Enables `KvPageWht2` per-head far-page sparse attention. Automatically enabled by `serve-pool`. | `--sparse` |
| `sparse_leaders` | String | `"8"` | `"8"`, `"4"`, or `"cross_pass_4"`. | `--sparse-leaders` |
| `top_k_pages` | Integer | `64` | `1..=256` far 128-token pages per head. Must be `<= slab_pages` in `serve-pool`. | `--top-k-pages` |
| `centroids` | Boolean | `false` | Adds a background centroid plane for unselected far pages. **Requires** `sparse = true`. | `--centroids` |
| `ivf_clusters` | Integer | *(unset)* | `1..=1024` `e-means` IVF clusters per head. **Requires** `ivf_nprobe`. | `--ivf-clusters` |
| `ivf_nprobe` | Integer | *(unset)* | `1..=128` IVF clusters probed per decode step (`<= ivf_clusters`). **Requires** `ivf_clusters`. | `--ivf-nprobe` |

### Network & Concurrency (`serve` and `serve-pool`)

| Key | TOML Type | Default | Valid Values / Constraints | CLI Equivalent |
| --- | --- | --- | --- | --- |
| `bind` | String (`SocketAddr`) | `"127.0.0.1:8080"` | IPv4 or IPv6 `ip:port` (e.g., `"127.0.0.1:8080"`, `"[::1]:8080"`). Non-loopback addresses require `--allow-remote` on the CLI. | `--bind` |
| `lanes` | Integer | `1` | `1..=16` concurrent continuous-batching inference lanes. | `--lanes` |

### Cartridge Pool (`serve-pool` only)

| Key | TOML Type | Default | Valid Values / Constraints | CLI Equivalent |
| --- | --- | --- | --- | --- |
| `ikv_dir` | String (path) | *(required)* | Directory containing `.ikv` cartridge files. | `--ikv-dir` |
| `router_index` | String (path) | *(required)* | Path to the `IRX1` binary router index file. | `--router-index` |
| `ram_budget_gib` | Integer | `1` | Non-negative integer GiB for the host RAM cartridge block cache (`0` disables block caching). | `--ram-budget-gib` |
| `slab_pages` | Integer | `256` | `64..=1024` GPU LRU slab pages per head. Must be `>= top_k_pages`. | `--slab-pages` |
| `far_v_u3` | Boolean | `false` | Compresses far-page Value rows in the GPU slab to 3-bit (`U3`, 52 B). Requires `kv4 = true`. | `--far-v-u3` |
| `preload_chunks` | Boolean | `false` | Keeps routed cartridge KV tensors resident instead of demand-paging cold chunks on misses. | `--preload-chunks` |
| `anchor_chunk_label` | String | *(unset)* | Cartridge label always prepended ahead of dynamically routed chunks. | `--anchor-chunk-label` |
| `top_chunks` | Integer | `2` | `1..=12` dynamic cartridges stitched per query. | `--top-chunks` |
| `max_active_tokens` | Integer | *(unset)* | `<= 1048576`; total token cap for routed prefix + live `context`. | `--max-active-tokens` |
| `build_index` | String (path) | *(unset)* | Directory of `.md` source files (one per `.ikv` basename) used to build a fresh `router_index` at startup. Omit on subsequent runs to reuse the index. | `--build-index` |

---

## Annotated Examples

### 1. Standard Local Server (`~/.config/major-metal/config.toml`)

Generated by `mm init`:

```toml
model = "/Users/you/.local/share/major-metal/models/Majorana-1-1.5bpw.gguf"
context = 4096
kv4 = true
lanes = 1
bind = "127.0.0.1:8080"
```

Start with:

```sh
mm serve
```

### 2. Long Sparse Context with a Precomputed Prefix (`prefix.toml`)

```toml
model = "../models/Majorana-1-1.5bpw.gguf"
ikv = "./chunks/handbook.ikv"
context = 16384
kv4 = true
sparse = true
sparse_leaders = "4"
top_k_pages = 64
centroids = true
lanes = 2
bind = "127.0.0.1:8080"
```

Start with:

```sh
mm serve --config prefix.toml
```

### 3. Routed Macro-RAG Cartridge Pool (`pool.toml`)

```toml
model = "../models/Majorana-1-1.5bpw.gguf"
context = 2048
kv4 = true
lanes = 2
bind = "127.0.0.1:8080"

# Sparse & slab settings
sparse = true
top_k_pages = 64
slab_pages = 128
far_v_u3 = true
centroids = true

# Cartridge pool & router settings
ikv_dir = "./chunks"
router_index = "./router.idx"
anchor_chunk_label = "overview"
top_chunks = 3
max_active_tokens = 16384
ram_budget_gib = 2
```

First launch (build the index from `./notes`):

```sh
mm serve-pool --config pool.toml --build-index ./notes
```

Subsequent launches (reuse `./router.idx`):

```sh
mm serve-pool --config pool.toml
```
