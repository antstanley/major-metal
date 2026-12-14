# Validation

## Portable logic and local checks

Use Rust 1.100.1 with Clippy, rustfmt and cargo-nextest on Apple Silicon macOS.

```sh
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo nextest run
```

The default tests use generated input, small fixtures and an in-memory backend.
The ignored tests use the local GPU, OS notifications, loopback sockets or
operator-supplied files. Run those tests serially so multiple models do not
compete for the same physical memory.

```sh
cargo test -p major-metal-metal -- --ignored --test-threads=1 --skip tensor_pipelines
export MAJOR_METAL_MODEL="$MODEL"
cargo test -p major-metal-cli --test inkling -- --ignored --test-threads=1
cargo test -p major-metal-cli --test http -- --ignored --test-threads=1
```

The Metal 4 source test needs a system compiler that understands Metal 4.
Run `cargo test -p major-metal-metal tensor_pipelines -- --ignored` on M5
or newer. Compare both the default and forced Metal 3 tier on that host.

## Reproduce the short CPU oracle

The measured model is [Majorana-1S at 1.5 bpw](https://huggingface.co/SyzygyResearch/Majorana-1-GGUF/blob/1.5bpw/Majorana-1-1.5bpw.gguf)
(5,009,281,472 bytes). Use a separate CPU build of
[llama.cpp-mach at 1973ce5](https://github.com/SyzygyResearch/llama.cpp-mach/tree/1973ce52845b01bedf0d21e7c077dba7580daeba).
Set `ORACLE` to that checkout. Keep its libraries and generated dumps outside
the tracked source. The following optional test program calls its public API.
It is independent of the Rust workspace and is never linked into the engine.

```sh
mkdir -p .local/trace
cmake -S "$ORACLE" -B .local/oracle -DGGML_METAL=OFF -DGGML_NATIVE=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build .local/oracle --target llama --parallel 4
```

Save this test driver as `.local/reference.cpp`. With the additional argument
`trace`, it records contiguous intermediate tensors for the first token by
evaluation ordinal. The trace ordinals are specific to the pinned build.

```cpp
#include "llama.h"
#include <cstdio>
#include <vector>

static bool capture(ggml_tensor *t, bool ask, void *) {
    if (ask) return true;
    static unsigned ordinal = 0;
    unsigned index = ordinal++;
    size_t bytes = ggml_nbytes(t);
    if (!bytes || bytes > 2000000 || !ggml_is_contiguous(t)) return true;
    std::vector<char> data(bytes);
    ggml_backend_tensor_get(t, data.data(), 0, bytes);
    char path[80];
    std::snprintf(path, sizeof(path), ".local/trace/%u", index);
    FILE *f = std::fopen(path, "wb");
    if (!f) return false;
    bool ok = std::fwrite(data.data(), 1, bytes, f) == bytes;
    return std::fclose(f) == 0 && ok;
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) return 1;
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    auto model = llama_model_load_from_file(argv[1], params);
    if (!model) return 2;
    auto cfg = llama_context_default_params();
    cfg.n_ctx = 256;
    cfg.n_threads = cfg.n_threads_batch = 4;
    if (argc == 3) cfg.cb_eval = capture;
    auto ctx = llama_init_from_model(model, cfg);
    if (!ctx) return 3;
    llama_token input[] = {32269, 11, 150770};
    FILE *out = std::fopen(".local/ref.bin", "wb");
    if (!out) return 4;
    for (auto &id : input) {
        if (llama_decode(ctx, llama_batch_get_one(&id, 1))) return 5;
        auto logits = llama_get_logits_ith(ctx, -1);
        if (!logits || std::fwrite(&id, 4, 1, out) != 1) return 6;
        if (std::fwrite(logits, 4, 200058, out) != 200058) return 7;
        if (argc == 3) break;
    }
    llama_free(ctx);
    llama_model_free(model);
    return std::fclose(out) != 0;
}
```

```sh
clang++ -std=c++17 -I"$ORACLE/include" -I"$ORACLE/ggml/include" \
  .local/reference.cpp -L.local/oracle/bin -lllama -lggml-base \
  -Wl,-rpath,"$PWD/.local/oracle/bin" -o .local/reference
.local/reference "$MODEL" trace
.local/reference "$MODEL"
export MAJOR_METAL_TRACE="$PWD/.local/trace"
export MAJOR_METAL_DUMP="$PWD/.local/ref.bin"
export MAJOR_METAL_MODEL="$MODEL"
cargo test -p major-metal-cli --test reference -- --ignored --test-threads=1 --nocapture
cargo run --release -- check -m "$MODEL" -c 64 --ref "$MAJOR_METAL_DUMP"
```

The dump is a nonempty sequence of little-endian rows without a header.
Each contains one u32 input token followed by 200,058 f32 logits predicted
after consuming that token. Feed the same prefix at each step, without a
leading BOS or padded logits. Use llama.cpp for block-quantized weights.
A check requires every greedy ID to match, maximum absolute logit difference
at most 0.05, and KL from reference to candidate at most 0.01. `--max-kl`
can tighten this threshold.

## Observed results and remaining checks

On an 8 GB M2 with the default wired limit, the three prefixes of
`Hello, world` matched all greedy IDs. The largest absolute logit difference
was 0.00467 and the maximum KL was 8.01 × 10⁻⁸ or less. Two-row prefill
matched scalar execution exactly. The 16-row test measured 0.00688 or less
and KL below 4.73 × 10⁻⁷ against scalar execution. The two-lane test uses
different prompts and compares each result with its own isolated run.

Single-cartridge and cold and resident paged tests compare continuation logits
against uninterrupted WHT-KV4 inference. These tests use cartridges created
by this implementation. Independent IKV1 and IRX1 writer fixtures are still
needed. Treat the large-corpus profiles as sizing examples. Exercise long
contexts, larger weights and M5 tensor operations on appropriately sized
hardware before relying on those configurations. Q4_K and Q6_K have direct
GPU vector checks. End-to-end comparisons on a matching 24-physical-layer
Q4_K_M file and Majorana-1 at 1.716 bpw are still outstanding.
