# Configuration File Reference

Use this page to write or edit TOML configuration files for `major-metal serve` and `major-metal serve-pool`.

Local one-off commands (`run`, `chat`, `bench`, `pack`, `check`) ignore server config files.

---

## Format Rules & Limits

- **Flat TOML only:** Put every `key = value` pair at the top level. Do not use `[section]` headers.
- **Size limit:** Up to `64 KiB` (`65,536` bytes, inclusive). Larger files are rejected.
- **Encoding:** UTF-8.
- **Key names:** Use the long CLI flag name with underscores instead of hyphens (for example, `--top-k-pages` becomes `top_k_pages`).
- **Strict checks:** Every key is checked for valid spelling and type before startup, even if you override that key on the command line.

---

## How Config Files Are Found & Applied

### `mm serve`
1. If you pass `--config <FILE>`, `serve` reads `<FILE>`.
2. If you pass **neither** `--config` **nor** `-m`/`--model`:
   - `serve` checks `./server.toml` in your current working directory first. If `./server.toml` exists — even as an unreadable file or broken symlink — `serve` reports that error instead of silently loading another model.
   - If `./server.toml` does not exist and `$HOME` is an absolute path, `serve` reads `~/.config/major-metal/config.toml`.
3. If you pass `-m`/`--model` without `--config`, `serve` skips automatic config lookup and uses CLI defaults.

### `mm serve-pool`
- `serve-pool` reads a config file **only** when you pass `--config <FILE>`.
- You can supply required settings (`model`, `ikv_dir`, `router_index`) in the file, on the command line, or split across both.

### How Relative Paths Are Resolved
- **In a config file:** Relative paths (`model`, `ikv`, `ikv_dir`, `router_index`, `build_index`, `tls_cert`, `tls_key`) are resolved relative to the **folder that holds the config file**. Absolute paths stay unchanged.
- **On the command line:** Relative paths are resolved relative to your **current working directory**.
- Empty or whitespace-only path values are rejected.

### How CLI Flags Override Config Keys
- Any flag you pass on the command line overrides the matching key in the config file.
- Boolean switches set to `false` in TOML act the same as omitting the key.
- When you pass a conflicting KV cache flag on the command line, `major-metal` automatically ignores the conflicting key from the config file:

| Key in Config File | Ignored Automatically When Your Command Includes |
| --- | --- |
| `kv4 = true` | `--kv8` or `--kv-disk-spill` |
| `kv8 = true` | `--kv4` or `--kv-disk-spill` |
| `kv_disk_spill = true` | `--kv4`, `--kv8`, or `--ikv` |
| `ikv = "..."` | `--kv-disk-spill` |
| `tls_cert = "..."` / `tls_key = "..."` | `--tls-self-signed` |
| `tls_self_signed = true` | `--tls-cert` or `--tls-key` |

To run uncompressed FP16 when your default config sets `kv4 = true`, either create a separate config without `kv4 = true` or pass `-m <MODEL>` without `--config`.

---

## Keys Not Allowed in Config Files

| Key | Why It Is Rejected |
| --- | --- |
| `allow_remote` | Exposing an unauthenticated server beyond loopback requires passing `--allow-remote` explicitly on the command line. |
| `config` | Config files cannot point to other config files. |
| `help`, `version` | CLI-only meta-flags. |
| Any `serve-pool`-only key when running `mm serve` | Rejected as an unknown setting. |

---

## Complete Key Reference

### Model, Context & KV Cache (`serve` and `serve-pool`)

| Key | TOML Type | Default | Valid Values & Rules | CLI Flag |
| --- | --- | --- | --- | --- |
| `model` | String (path) | *(required)* | Path to a GGUF v3 file or to `neutrino-2-mac.weights`, on a writable APFS drive. Neutrino-2 also needs `tokenizer.json` in the same directory. | `-m`, `--model` |
| `context` | Integer | `1024` | `1..=1048576` tokens. For `serve`, includes prompt + reply + any `ikv` prefix. For `serve-pool`, limits live tokens. | `-c`, `--context` |
| `kv4` | Boolean | `false` | Enables 4-bit compressed KV cache (`WHT-KV4`). Conflicts with `kv8` and `kv_disk_spill`. | `--kv4` |
| `kv8` | Boolean | `false` | Enables 8-bit compressed KV cache. Conflicts with `kv4` and `kv_disk_spill`. | `--kv8` |
| `kv_disk_spill` | Boolean | `false` | Spills complete FP16 global pages to a lane-private temp file. **Requires** `sparse = true`. Conflicts with `kv4`, `kv8`, and `ikv`. | `--kv-disk-spill` |
| `ikv` | String (path) | *(unset)* | Path to one verified `.ikv` prefix cartridge matching the same model files and KV mode. Conflicts with `kv_disk_spill`. | `--ikv` |

### Sparse Attention (`serve` and `serve-pool`)

| Key | TOML Type | Default | Valid Values & Rules | CLI Flag |
| --- | --- | --- | --- | --- |
| `sparse` | Boolean | `false` (`true` for `serve-pool`) | Turns on per-head sparse far-page selection. Always on for `serve-pool`. | `--sparse` |
| `sparse_leaders` | String | `"8"` | `"8"`, `"4"`, or `"cross_pass_4"`. | `--sparse-leaders` |
| `top_k_pages` | Integer | `64` | `1..=256` far 128-token pages per head. Must be `<= slab_pages` in `serve-pool`. | `--top-k-pages` |
| `centroids` | Boolean | `false` | Summarizes unselected far pages into a background plane. **Requires** `sparse = true`. | `--centroids` |
| `ivf_clusters` | Integer | *(unset)* | `1..=1024` IVF clusters per head. **Requires** `ivf_nprobe`. | `--ivf-clusters` |
| `ivf_nprobe` | Integer | *(unset)* | `1..=128` IVF clusters probed per step (`<= ivf_clusters`). **Requires** `ivf_clusters`. | `--ivf-nprobe` |

### Network & Concurrency (`serve` and `serve-pool`)

| Key | TOML Type | Default | Valid Values & Rules | CLI Flag |
| --- | --- | --- | --- | --- |
| `bind` | String (`ip:port`) | `"127.0.0.1:8080"` | IPv4 or IPv6 socket address (for example, `"127.0.0.1:8080"` or `"[::1]:8080"`). Non-loopback addresses require `--allow-remote` on the CLI. | `--bind` |
| `lanes` | Integer | `1` | `1..=16` concurrent inference lanes. | `--lanes` |
| `http2` | Boolean | `false` | Enables HTTP/2 on `bind` (ALPN `h2` over TLS 1.3; cleartext `h2c` on plain TCP or loopback). | `--http2` |
| `http3` | Boolean | `false` | Enables HTTP/3 over QUIC/UDP on `bind` alongside TCP. **Requires** `tls_cert` + `tls_key`, or `tls_self_signed = true` on loopback. | `--http3` |
| `tls_cert` | String (path) | *(unset)* | PEM certificate chain (max 1 MiB) for TLS 1.3. **Requires** `tls_key`. Conflicts with `tls_self_signed`. | `--tls-cert` |
| `tls_key` | String (path) | *(unset)* | PEM private key (max 1 MiB) matching `tls_cert`. **Requires** `tls_cert`. Conflicts with `tls_self_signed`. | `--tls-key` |
| `tls_self_signed` | Boolean | `false` | Generates a temporary self-signed TLS 1.3 certificate for loopback testing. Rejected on non-loopback `bind`. Conflicts with `tls_cert` and `tls_key`. | `--tls-self-signed` |

### Cartridge Pool (`serve-pool` only)

| Key | TOML Type | Default | Valid Values & Rules | CLI Flag |
| --- | --- | --- | --- | --- |
| `ikv_dir` | String (path) | *(required)* | Folder containing `.ikv` cartridge files. | `--ikv-dir` |
| `router_index` | String (path) | *(required)* | Path to the `IRX1` binary router index file. | `--router-index` |
| `ram_budget_gib` | Integer | `1` | Host RAM cache size in GiB (`0` disables the block cache). | `--ram-budget-gib` |
| `slab_pages` | Integer | `256` | `64..=1024` GPU LRU slab slots per head. Must be `>= top_k_pages`. | `--slab-pages` |
| `far_v_u3` | Boolean | `false` | Compresses far-page Value rows in the GPU slab to 3-bit (`U3`, 52 B). Requires `kv4 = true`. | `--far-v-u3` |
| `preload_chunks` | Boolean | `false` | Keeps routed cartridge KV tensors resident instead of paging pages on demand. | `--preload-chunks` |
| `anchor_chunk_label` | String | *(unset)* | Cartridge label always included ahead of dynamically routed cartridges. | `--anchor-chunk-label` |
| `top_chunks` | Integer | `2` | `1..=12` dynamic cartridges stitched per query. | `--top-chunks` |
| `max_active_tokens` | Integer | *(unset)* | `<= 1048576`; combined token limit for routed prefix + live `context`. | `--max-active-tokens` |
| `build_index` | String (path) | *(unset)* | Folder of `.md` source files (one per `.ikv` basename) used to build a fresh `router_index` at startup. Omit on later runs to reuse the saved index. | `--build-index` |

---

## Ready-to-Use Examples

### 1. Standard Local Server (`~/.config/major-metal/config.toml`)

This is the default layout created by `mm init`:

```toml
model = "/Users/you/.local/share/major-metal/models/Majorana-1-1.5bpw.gguf"
context = 4096
kv4 = true
lanes = 1
bind = "127.0.0.1:8080"
```

Start the server:

```sh
mm serve
```

### 2. Long Sparse Context with a Single Prefix Cartridge (`prefix.toml`)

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

Start the server:

```sh
mm serve --config prefix.toml
```

### 3. Routed Cartridge Pool (`pool.toml`)

```toml
model = "../models/Majorana-1-1.5bpw.gguf"
context = 2048
kv4 = true
lanes = 2
bind = "127.0.0.1:8080"

# Sparse attention and GPU slab settings
sparse = true
top_k_pages = 64
slab_pages = 128
far_v_u3 = true
centroids = true

# Cartridge pool and router settings
ikv_dir = "./chunks"
router_index = "./router.idx"
anchor_chunk_label = "overview"
top_chunks = 3
max_active_tokens = 16384
ram_budget_gib = 2
```

First launch (build the router index from `./notes`):

```sh
mm serve-pool --config pool.toml --build-index ./notes
```

Later launches (reuse `./router.idx`):

```sh
mm serve-pool --config pool.toml
```

### 4. Local HTTP/2 and HTTP/3 with TLS (`tls.toml`)

```toml
model = "../models/Majorana-1-1.5bpw.gguf"
context = 4096
kv4 = true
lanes = 2
bind = "127.0.0.1:8443"
http2 = true
http3 = true
tls_cert = "./certs/server.pem"
tls_key = "./certs/server.key"
```

Start the server:

```sh
mm serve --config tls.toml
```

To test locally without creating certificate files first, override TLS on the command line:

```sh
mm serve --config tls.toml --tls-self-signed
```
