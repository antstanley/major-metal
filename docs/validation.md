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

## Trellis projection benchmark

Build each revision in release mode. Run one process at a time on the
[1.5 bpw model](#reproduce-the-short-cpu-oracle) with the same context
capacity, prompt and output length.

```sh
cargo build --release --locked
target/release/major-metal bench -m "$MODEL" --kv4 -c 4096 -p Hello -n 18 --lanes 1 --json
```

On an 8 GB M2, the one-token prompt produced the first output during
prefill. The decode rate covers the next 17 tokens with a short history.
The 4,096-token setting reserves capacity.

| Measurement | Baseline `0cff0d6f` | Four-column decoder |
| --- | ---: | ---: |
| Decode with profiling enabled (tokens/s) | 1.81 | 7.22 |
| Median GPU time per step (ms) | 542 | 132 |
| Median wall time per step (ms) | 550 | 138 |

Both profiled release builds produced the same 18 greedy IDs. A temporary
probe timed the last 15 steps, measuring GPU time from the first command
buffer's GPU start to the second's GPU end. The standard release binaries
measured 1.28 and 7.28 tokens/s in a separate pair of runs. Memory pressure
caused multi-second stalls in some runs on this machine. The optimized
release still spent 14.49 seconds in prefill, so compare prefill and decode
separately.

For a longer prompt, the same optimized release decoded 6.92 tokens/s with
one lane and 5.58 tokens/s in aggregate with two lanes. On this machine
one lane gave the best throughput. This command uses the same 41-token input.

```sh
prompt="A small team wants to run a language model on a laptop with limited memory. "
prompt="${prompt}Explain how a key and value cache works during generation, why it grows, "
prompt="${prompt}and what changes when we quantize the cache."
target/release/major-metal bench -m "$MODEL" --kv4 -c 4096 -p "$prompt" -n 12 --lanes 2 --json
```

Each SIMD group still owns one output row during decode. Its lanes now
accumulate four-column FP32 dot products in steps of 128 columns before
the shared reduction. This changes floating-point rounding. The GPU test
`circular_codes_all_rates_and_nv4` checks the packed formats, dense weight
expansion and routed prefill against a bit-at-a-time reader. Use the CPU
reference above to check the effects of rounding on actual model output.

## Observed results and remaining checks

On an 8 GB M2 with the default wired limit, the three prefixes of
`Hello, world` matched all greedy IDs. The largest absolute logit difference
was 0.00465 and the maximum KL was below 7.93 × 10⁻⁸. Two-row prefill
matched scalar execution exactly. The 16-row test measured 0.00697 or less
and KL below 4.77 × 10⁻⁷ against scalar execution. The two-lane test uses
different prompts and compares each result with its own isolated run.

Single-cartridge and cold and resident paged tests compare continuation logits
against uninterrupted WHT-KV4 inference. These tests use cartridges created
by this implementation. Independent IKV1 and IRX1 writer fixtures are still
needed. Treat the large-corpus profiles as sizing examples. Exercise long
contexts, larger weights and M5 tensor operations on appropriately sized
hardware before relying on those configurations. Q4_K and Q6_K have direct
GPU vector checks. End-to-end comparisons on a matching 24-physical-layer
Q4_K_M file and Majorana-1 at 1.716 bpw are still outstanding.
