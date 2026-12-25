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

## Majorana-1S performance

These measurements use the [1.5 bpw GGUF](#reproduce-the-short-cpu-oracle),
an 8 GB M2, Metal 3 and WHT-KV4. Run the binaries one at a time. The
4,096-token setting reserves capacity. The longest prompt here has 164 tokens.

```sh
cargo build --release --locked
mm=target/release/major-metal
prompt="A small team wants to run a language model on a laptop with limited memory. "
prompt="${prompt}Explain how a key and value cache works during generation, why it grows, "
prompt="${prompt}and what changes when we quantize the cache."
"$mm" bench -m "$MODEL" --kv4 -c 4096 -p Hello -n 18 --lanes 1 --json
"$mm" bench -m "$MODEL" --kv4 -c 4096 -p "$prompt" -n 12 --lanes 2 --json
"$mm" bench -m "$MODEL" --kv4 -c 4096 -p "$prompt $prompt $prompt $prompt" -n 18 --lanes 1 --json
```

| Measurement | Four-column decoder `eceae555` | Engine tuning |
| --- | ---: | ---: |
| Decode, 1-token prompt (tokens/s) | 7.22 | 8.65 |
| Decode, 41-token prompt (tokens/s) | 6.92 | 8.36 |
| Decode, 41-token prompt, two lanes combined (tokens/s) | 5.58 | 8.32 |
| Decode, 164-token prompt (tokens/s) | 6.69 | 8.53 |
| Prefill, 164 tokens including first prediction (s) | 32.08 | 25.12 |
| GPU time during 164-token prefill (s) | 17.16 | 10.44 |
| Median GPU time per decode step after 164 tokens (ms) | 147 | 115 |

Each cell comes from one release run. The CLI times the first output under
prefill. With two lanes it measures one request first and then two simultaneous
requests against the same loaded weights. The 41-token results use the
standard binaries. For the other prompts a temporary probe recorded token
IDs and command buffer start and end timestamps. Both builds produced the
same 18 greedy IDs for each prompt. The medians cover the last 15 steps.
The original engine at `0cff0d6f` measured 1.81 tokens/s on the one-token
test before either optimization pass.

Memory pressure caused multi-second stalls on this machine. The first
prediction from `Hello` still took 14.50 seconds after model load. Reading
the entire file in parallel before dispatch increased total startup time.
Keep the process running to amortize the first use of the mapped weights.

### Where time went

- The 24 physical layers execute 48 times. Recording several layers per
  command buffer reduced submissions for the first 163 prompt tokens from
  532 to 76. The scheduler alternates hidden-state buffers and reserves
  space for the next layer before reusing the uniform array.
- All attention projections in this GGUF use four-bit scalar codes.
  Short batches reuse decoded weights for up to four inputs. Scalar and
  vector expert formats still come from the individual descriptors.
  One SIMD group ranks the 128 experts and resolves ties by ascending ID.
  A single routed row uses FP16 inputs and FP32 accumulation without
  padding to eight rows.
- Dense attention splits histories of at least 128 tokens across eight
  SIMD groups. They merge softmax sums in partition order with one sink.
  For WHT-KV4, orthogonality lets the shader transform each query once and
  invert the weighted sum once. Sparse attention retains its existing order.
  In an isolated 4,096-row KV4 kernel test, the median time fell from 5.24
  to 0.53 ms per dispatch. This measurement excludes the rest of the model.

The GPU vectors check all trellis bit rates, partial batches, routing ties,
a wrapped sliding window and a shared prefix. The attention reference uses
analytical keys and values with FP64 softmax accumulation. Use the CPU
oracle above to check rounding across the whole model.

## Neutrino-2

Use these steps to check [Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2)
by Fermion Research on your Mac. You need `neutrino-2-mac.weights` and
`tokenizer.json` in one directory, and the Majorana-1S GGUF for comparison.
The Fermion Community License covers the Neutrino-2 files.

```sh
export MAJOR_METAL_NEUTRINO2="$PWD/models/Neutrino-2/neutrino-2-mac.weights"
export MAJOR_METAL_MODEL="$MODEL"
cargo test --release -p major-metal-cli --test neutrino -- --ignored --test-threads=1 --nocapture
```

All four tests passed on an 8 GB M2 with Metal 3 and WHT-KV4:

| Test | Result |
| --- | --- |
| Six short factual questions, greedy | All six answers correct |
| Mean negative log-likelihood of a 953-token passage | Neutrino-2 2.489 nats, Majorana-1S 2.613 nats |
| 48-token prefill in 16-row tiles against scalar execution, then 16 decode steps | Largest logit difference 0 |
| Vocabulary and merges against the Majorana-1S GGUF | Equal |

The passage is a public domain text by Charles Darwin. Lower values are better.
One passage shows that the weights decode correctly. It does not rank the models.

Speed on the same Mac, from one `bench` run for each model with
`-c 2048 --kv4 -n 32` and a 481-token prompt:

| Measurement | Neutrino-2 | Majorana-1S |
| --- | ---: | ---: |
| Decode (tokens/s) | 8.82 | 9.02 |
| Prefill (tokens/s) | 10.35 | 12.21 |
| Load (ms) | 402 | 473 |

The GPU vectors compare every Neutrino-2 kernel with an FP64 calculation.
They cover each code width, each trellis rate, each embedding and output table,
and full and partial batches.

### Trellis scale

The file does not state the scale of its trellis codes. The engine divides each
table value by 36. That value reproduces the embedding rows of the base model
exactly (fitted gain 1.0000), but no direct check exists for the experts and
the output rows. To test them, we scored the same passage with other divisors:

| Divisor | Experts changed (nats) | Output rows changed (nats) |
| ---: | ---: | ---: |
| 35 | 2.4955 | 2.4902 |
| 36 | 2.4892 | 2.4892 |
| 37 | 2.4845 | 2.4889 |
| 38 | 2.5111 | 2.4893 |

We then applied the same relative change to the experts of Majorana-1S, whose
scale is known to be correct:

| Model and text | At 36 (nats) | As if 37 (nats) |
| --- | ---: | ---: |
| Majorana-1S, Darwin passage | 2.6126 | 2.6319 |
| Majorana-1S, project documentation | 1.5940 | 1.5802 |
| Neutrino-2, project documentation | 1.5933 | 1.5814 |

A correct model can also score better with a slightly wrong scale. This test
therefore cannot separate 36 from 37. It shows only that an error of this size
changes the likelihood by about 0.02 nats or less.

These checks are still outstanding for Neutrino-2:

- **Reference logits.** No independent engine supplies them, so `check` rejects
  this model. They would also settle the trellis scale.
- **Long contexts.** The longest tested input has 953 tokens.
- **Other hardware.** Only an 8 GB M2 has run the model.

## Observed results and remaining checks

On an 8 GB M2 with the default wired limit, the three prefixes of
`Hello, world` matched all greedy IDs. The largest absolute logit difference
was 0.00465 and the maximum KL was below 7.93 × 10⁻⁸. Two-row prefill
matched scalar execution exactly. The 16-row test measured 0.00668 or less
and KL below 4.10 × 10⁻⁷ against scalar execution. The two-lane test uses
different prompts and compares each result with its own isolated run.

Single-cartridge and cold and resident paged tests compare continuation logits
against uninterrupted WHT-KV4 inference. These tests use cartridges created
by this implementation. Independent IKV1 and IRX1 writer fixtures are still
needed. Treat the large-corpus profiles as sizing examples. Exercise long
contexts, larger weights and M5 tensor operations on appropriately sized
hardware before relying on those configurations. Q4_K and Q6_K have direct
GPU vector checks. End-to-end comparisons on a matching 24-physical-layer
Q4_K_M file and Majorana-1 at 1.716 bpw are still outstanding.
