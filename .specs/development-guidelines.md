# Development Guidelines

**Status:** Draft · **Date:** 2026-12-25 · **Owner:** antstanley · **Scope:** Repo-wide

These are the rules of the road for everyone — humans and AI agents — writing code in `major-metal`. The discipline rests on four pillars: **Tiger Style** defensive engineering (safety, performance, developer experience — in that order), **safe Rust** with `#![forbid(unsafe_code)]` outside the isolated Metal/OS adapter, **explicit bounds** on every resource and loop, and **jujutsu (`jj`)** version control.

These are adopted requirements for Rust and MSL code changes. The Cargo workspace and shaders use local verification. Local tool availability does not establish enforcement.

---

## Toolchain

| Tool | Version / channel | Notes |
|---|---|---|
| Rust | `1.100.1` stable | Installed locally |
| rustfmt | stable | Installed locally |
| clippy | stable | Installed locally |
| test runner | `cargo-nextest` | Installed locally |
| version control | `jj` (`0.48.0`, Git backend) | Sole VCS front end; remote `origin` points to `github.com/antstanley/major-metal.git` |
| coding style | Tiger Style | Adopted policy across Rust and Metal Shading Language |

---

## Tiger Style — the pervasive style

This project adopts **Tiger Style** as its pervasive coding style. This is not a recommendation; it is the default. Deviations require a written reason in the change description.

The short form: **be defensive and validate everything**. Assume any input you did not produce is wrong. Assume any invariant you did not assert can be violated. Make every limit explicit, every error handled, every assumption checked.

The design priorities — **safety, performance, developer experience, in that order** — apply throughout. When they conflict, safety wins.

Load-bearing principles:

- **Zero technical debt.** Do it right the first time. The "second time" often does not arrive; shipping a sound foundation is the only sustainable rate of progress.
- **Simple, explicit control flow.** No recursion (use iteration with an explicit bound). No clever combinators that hide branches. Linear flow over chains that hide a non-trivial control structure.
- **Limits on everything.** Every loop, queue, retry, cache, buffer, context window, and payload size has an explicit, declared upper bound. An unbounded loop is bounded by an assertion on an invariant in its body.
- **Assertions are first-class code.** They detect programmer errors. The only correct response to a violated assertion is to crash. Aim for an average of at least two assertions per function — preconditions, postconditions, invariants.
- **Always say *why*.** Comments and commit descriptions explain the rationale, not the action. The action is in the code.

---

## Defensive coding and assertions

### Where to validate

Validate at every boundary where data crosses from a place you do not control into one you do.

| Boundary | What to validate | How |
|---|---|---|
| External HTTP / CLI request → handler | JSON shape, token counts, prompt byte size, enum values, sampling ranges | Typed boundary parser validated against `canonical-types.schema.json` before `major-metal-runtime` sees the request |
| Disk / `mmap` GGUF, `FV51MAC1`, `IKV1`, `IRX1` read | Magic, format version, alignment, range overlap, checked offsets and format-specific integrity fields | Validate every read using checked slices in `major-metal-format`, including files produced locally |
| Disk `tokenizer.json` read | File size, entry counts, token length, contiguous IDs and the exact pre-tokenizer | Validate while deserializing into typed collections in `major-metal-text` |
| Core → `major-metal-metal` adapter | Buffer bounds, 16-byte / page alignment, grid dimensions, threadgroup memory cap, `MemoryBudget` headroom | Precondition assertions on Rust entry plus checked byte-range arithmetic before any `unsafe` FFI call |
| `major-metal-metal` adapter → core | Command buffer completion status, non-zero device limits, finite output logits | Inspect `MTLCommandBufferStatus` and `NSError`; return typed `BackendError` on failure |
| Core → GPU kernel arguments | Non-zero dimensions, tile bounds, valid quant/trellis bit-rate tags (`R in 1..=4`, or `4..=8` per four-weight step for `fv51`) | Compile-time struct size assertions (`size_of::<Args>()`) paired with runtime precondition checks before dispatch |

### Assertions in Rust

- Use `assert!`, `debug_assert!`, and `assert_eq!` liberally in core code. Production builds keep `assert!` enabled — no release-only omission for invariants.
- **Average two or more assertions per function** in cores: preconditions on entry, postconditions on exit, invariants in the middle. `assert!(true)` does not count.
- **Pair assertions.** Check header alignment and the specified cartridge checksum on write and read. Verify BLAKE3 digests wherever the index format requires them.
- **Assert positive and negative space** — what you expect, and what you do not. The boundary between the two is where overflow and off-by-one bugs live.
- **Compile-time assertions** for ABI and layout invariants shared with Metal shaders: `const _: () = assert!(std::mem::size_of::<TrellisMmArgs>() == 64);`.
- **Split compound assertions.** Write `assert!(a); assert!(b);` over `assert!(a && b);` so a failure points directly at the broken condition.
- **No `unwrap()` or `expect()` in production paths.** Tests and one-off dev tools may use them; startup-only `expect()` is disallowed in library crates and requires an explicit error return instead.
- **No `panic!` for control flow or untrusted input.** Untrusted files, malformed prompts, and Metal OOMs return typed `Result::Err`; panics signal violated internal programmer invariants only.

### Assertions and defensive guards in Metal Shading Language (MSL)

Because MSL compute shaders cannot panic cleanly without faulting the GPU command buffer, defensive discipline applies through **host-verified preconditions plus shader-side bounds guards**:

- **Host-side pre-dispatch proof.** Every dispatch site in `major-metal-metal` asserts that `grid`, `threadgroup_size`, `threadgroup_memory_bytes <= max_threadgroup_memory_length`, and every buffer offset + extent fit inside the bound `MTLBuffer::length()`.
- **Shader-side bounds guards.** Guard each access and bound tile loops. A lane may return early only when no collective or barrier still requires its participation. Mask inactive lanes, supply neutral inputs and keep barrier order uniform on partial tiles.
- **Explicit fixed-width types.** Use `uint32_t`, `uint64_t`, `int32_t`, `half`, and `float` in every shared argument struct (`#[repr(C)]` in Rust mirrored byte-for-byte in MSL). Never use `size_t` or `long` in host-GPU ABI structs.
- **Compile-time ABI parity.** Every `#[repr(C)]` kernel argument struct has a Rust compile-time `size_of` and `offset_of!` assertion matched by `static_assert(sizeof(...))` in MSL.
- **Zero uninitialized threadgroup memory.** Zero-fill shared threadgroup accumulators explicitly and pair every write-before-read with `threadgroup_barrier(mem_flags::mem_threadgroup)`.

### Errors are data, not exceptions

- Every error is a value with a typed reason. Boundary layers translate crate errors into stable `ErrorEnvelope` codes that survive client upgrades.
- **Every error is handled or explicitly propagated.** Swallowing an error (`let _ = ...` on a `Result`) is a bug unless accompanied by an explicit comment explaining why failure is safe to ignore.
- **Retry policies are explicit and bounded** — max attempts, backoff schedule, and jitter declared as named constants.
- **Never log credentials or secrets.** Exclude raw prompts from diagnostics. Explicit debug tracing must preserve credential redaction.

### Make invalid states unrepresentable

- Use the Rust type system. Newtypes (`Bytes(u64)`, `Tokens(u64)`, `Pages(u32)`, `LayerSlot(u8)`, `LaneId(u8)`) catch unit and index mix-ups at compile time.
- Model states with enums and tagged unions (`QuantFormat`, `KvMode`, `SparseLeaderMode`, `MetalCapabilityTier`, `SessionPhase`), never free strings; match exhaustively with no wildcard fallthrough on domain enums.
- Use non-empty types and validated wrappers (`ValidatedModelPath`, `NonEmptyPrompt`, `AlignedPageSlice`) so core functions receive already-checked invariants.

---

## Limits and bounds

Every limit is **declared as a named constant**, named with its units, and referenced everywhere it applies. No magic numbers.

The *existence* of a limit is non-negotiable; concrete values are engine concerns and live in the engine specification pages, not here. Each limit names the domain it bounds — maximum GGUF tensor count, maximum prompt byte size, maximum context tokens, maximum concurrent HTTP connections, maximum concurrent batch lanes, maximum Metal threadgroup memory bytes, maximum prefill chunk tokens, maximum KV cache wired bytes, maximum router posting depth, and maximum retry count.

Reaching a limit is an **observable event**: log it in structured form, increment a diagnostic counter, and emit an explicit warning or typed error. Reaching a hard limit either rejects the input or backpressures the producer; it never silently truncates or drops data.

---

## Version control: jujutsu

### Shared core

- **Commits are small and well-described.** One coherent change per commit. Squash noise before pushing.
- **Empty commit descriptions are not accepted.** Describe the *why* before pushing.
- **Conventional Commits** for the subject line: `type(scope): subject`, with types from the standard set (`feat`, `fix`, `docs`, `chore`, `refactor`, `test`, `build`, `ci`, `perf`, `style`).
- **Branch model.** The integration bookmark (`main`) stays releasable. Feature work happens on named bookmarks; pull requests target `main`.
- **Do not rewrite published history** unless the change is yours and unmerged. If a force-push is required, call it out explicitly.
- **Destructive operations need explicit confirmation** — history rewrites, bookmark deletion, hard resets, force-fetches — even when they look like the cleanest path.

### Jujutsu workflow

- **`jj` is the sole version-control front end.** Do not run `git commit`, `git add`, or `git status` against a `jj` working copy — the index/working-copy mismatch is what `jj` removes.
- **Describe before pushing.** `jj describe` sets the *why*; an empty description blocks pushing.
- **Feature work happens on named bookmarks** (`jj bookmark create feat/x`); pushes use `jj git push`.
- **Resolve conflicts in `jj`** (`jj resolve`), not by editing plain-text conflict markers directly.
- **Destructive `jj` operations need explicit confirmation** — `jj abandon`, `jj op restore`, force-fetches, bookmark deletion — even when they look like the cleanest path.
- The `.jj/` directory is local and never committed.

---

## Rust conventions

### Formatting and linting

- `cargo fmt --all -- --check` passes cleanly before push.
- `cargo clippy --all-targets --all-features -- -D warnings` passes cleanly before push.
- Require `unsafe_code = "forbid"` in every non-adapter crate. The Metal adapter declares its own lint table without inheriting that prohibition. Use `deny(unsafe_code)` there with narrow, documented allowances for audited FFI modules. Each unsafe block requires a `// SAFETY:` proof.
- Pedantic-adjacent lints (`clippy::pedantic` minus explicit documented opt-outs, `clippy::unwrap_used`, `clippy::expect_used`, `clippy::cast_possible_truncation`, `clippy::indexing_slicing`) are adopted as policy; wiring them into `Cargo.toml` and `clippy.toml` is tracked in Open questions.

### Code style

- **Hard limit: 70 lines per function.** If a function is longer, split it — extract pure helpers and centralize control flow in the parent ("push `if`s up, push `for`s down").
- **Hard limit of 100 columns per line.** Check and shorten lines that rustfmt leaves above the limit.
- **Modules over monolithic files.** Prefer small, single-responsibility modules; a 1,000-line `.rs` file is a smell (explicitly avoiding the monolithic `engine.rs` files of `erisinky` and `inky-lambda`).
- **No business logic in `main.rs` or HTTP handlers.** Handlers parse, validate, call a core function, and serialize the result.
- **No recursion.** Use bounded iteration and explicit depth limits for nested input.
- **Explicit fixed-width integers** (`u32`, `u64`, `i32`, `i64`) for domain values and serialized or GPU-shared structures. Avoid `usize`/`isize` across file, wire, or GPU ABI boundaries.
- **Checked arithmetic for offsets and sizes.** Use `checked_add`, `checked_mul`, and `try_from` when computing byte offsets, buffer lengths, and memory budgets.
- **Errors are `Result`** with one `Error` enum per crate; `From` impls translate every vendor or OS error at adapter boundaries. The core never sees a third-party error type.
- **Simpler return types win:** `()` > `bool` > integer > `Option<T>` > `Result<T, E>`. Chains of `.map().and_then().ok_or()` that hide branches are smells; prefer explicit `match` for non-trivial control flow.
- **Pass large structs by reference** (`> 16` bytes and not moved -> take `&T`).
- **Calculate variables close to their use;** no dead bindings, no hidden aliasing — mutable state has one owner.
- **State invariants positively:** write `if index < length` over `if index >= length` when expressing the holding case.
- **No `unsafe`** outside `major-metal-metal`; every `unsafe` block inside `major-metal-metal` carries a `// SAFETY:` comment proving every memory, alignment, lifetime, and FFI invariant it relies on.
- **`#[must_use]`** on all `Result` types, builders, and pure validation functions.
- **Comments explain *why*,** in full sentences — a non-obvious hardware constraint, an algorithm invariant, or an ABI requirement a future reader would miss.

### Naming

- `snake_case` for functions, variables, modules, and files; `CamelCase` for types and traits.
- **Acronyms in proper case** in `CamelCase` types: `HttpServer`, `GgufHeader`, `IkvCartridge`, `MslSource`, not `HTTPServer` or `GGUFHeader`.
- **Units last in identifiers**, descending significance: `wired_limit_bytes_max`, `prefill_latency_ms`, `context_tokens_max`, not `max_wired_limit_bytes`.
- **Same-length names for related variables** where reasonable: `source` / `target`, `offset` / `length`.
- **Helpers prefix with the parent name** to show call history; callbacks go last in parameter lists.
- **No abbreviations** beyond ecosystem-standard short names (`ctx`, `cfg`, `id`, `kv`, `wht`, `msl`, loop counters).

### Testing

- `cargo nextest run` is the adopted test runner.
- **Test pyramid.**
  1. In-module unit tests for pure math, binary decoders, memory budgeting, and state machines.
  2. Integration tests in each crate's `tests/` exercising `major-metal-runtime` against a deterministic safe-Rust in-memory mock `ComputeBackend`.
  3. Live Apple Silicon Metal tests and `llama.cpp-mach` / `erisinky` logit-parity tests, marked `#[ignore]` and run explicitly on Apple Silicon hardware.
- **Positive and negative space.** Every parser and validator test exercises both valid inputs and malformed inputs (truncated headers, corrupt BLAKE3 digests, `u64` overflow, out-of-range bit rates, OOM budget rejection).
- **Test the validity boundary** — one below a limit, at the limit, and one above the limit.
- **Property tests** (`proptest`) for binary format round-trips (`GGUF`, `IKV1`, `IRX1`), BPE tokenization, FWHT-256 / `WHT-KV4` quantization invariants, and LRU slab eviction invariants.
- **Determinism.** Use clock and ID-generator traits in core tests; no wall-clock `Instant::now()` or unseeded randomness in deterministic test bodies.
- **No flaky tests.** A flaky test is a bug to fix immediately.

### Documentation

- Public items in library crates carry doc comments stating preconditions, invariants, and error conditions.
- Each crate's `lib.rs` documents what the crate owns, what ports it depends on, and the surface it exposes.
- No bare `// TODO` without an owner and a tracking reference.

---

## Metal Shading Language (MSL) conventions

> Written from Tiger Style core principles by analogy (no built-in MSL template exists in `development-guidelines`; noted in Open questions).

### Formatting and organization

- **100-column line limit**, 4-space indentation, explicit braces on all multi-line branches.
- **One kernel family per `.metal` file** under `shaders/` (for example, `common_abi.h`, `fwht.metal`, `trellis_decode.metal`, `trellis_prefill.metal`, `quant_q4k.metal`, `attn_decode.metal`, `attn_prefill.metal`, `kv_wht4.metal`, `sparse_wht2.metal`, `emeans_ivf.metal`, `slab_lru.metal`).
- **No single-file mega-shaders.** Shared headers contain only `#[repr(C)]`-mirrored ABI structs, named constants, and small `static inline` math primitives.

### Code style and safety

- **Hard limit: 70 lines per kernel entry point.** Extract tile-decode, FWHT butterfly, and reduction helpers into small `static inline` functions.
- **Explicit address spaces everywhere:** every pointer parameter and local pointer declares `device`, `constant`, `threadgroup`, or `thread` explicitly.
- **Explicit `static_assert` ABI checks** on every `constant` argument struct passed from Rust (`static_assert(sizeof(TrellisMmArgs) == 64, "ABI mismatch");`).
- **Bounded loops and explicit threadgroup memory budgets.** The sum of static and dynamic threadgroup memory must fit both the named kernel limit and the device capability.
- **Metal 3 vs. Metal 4 compile-time gating.** Metal 4 neural-accelerator paths (`<metal_tensor>`, `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`) are gated strictly behind `#if defined(MAJOR_METAL_V4)` so every shader compiles cleanly under Metal 3.1/3.2 on M1–M4.
- **Deterministic numerical parity.** Fast-math (`MTLMathMode::Fast`) is permitted only where validated against reference FP32/FP16 parity tolerances; reduction order in `wo` and attention softmax is documented and invariant per device tier.

### Naming

- `k_<domain>_<op>_<variant>` for `kernel void` entry points (for example, `k_trellis_mm_moe_b1`, `k_kv_wht4_pack`, `k_sparse_score_pages`).
- `snake_case` with trailing units for locals and uniforms (`row_count`, `tile_bytes`, `page_count_max`).
- `UPPER_SNAKE_CASE` with `MM_` prefix for compile-time preprocessor constants (`MM_EMBED_DIM`, `MM_PAGE_TOKENS`).

### Testing

- Every new MSL kernel ships with a golden-vector GPU unit test comparing kernel output against a pure safe-Rust FP64/FP32 reference implementation within an explicit ULP / KL tolerance constant.

---

## Repository hygiene

- **`.specs/`** is the canonical home for policies, architecture contracts, and design change specs.
- **Local, untracked operator data** (`.gguf` models, `.ikv` cartridges, `router.idx`, `.local/` scratch) is gitignored in `.gitignore`; never commit model weights, secrets, or machine-specific paths.
- **Generated files** require checked-in, searchable output and a reproducible regeneration script. CI must check regeneration when these files are introduced.

---

## Guidelines for AI agents

1. **The pervasive style applies to you too.** Defensive validation, safe Rust, and explicit limits are mandatory even on small changes.
2. **Add assertions as you go.** Every core function you touch leaves with at least two meaningful assertions. Asserting a constant truth does not count.
3. **Never introduce `unsafe` outside `major-metal-metal`.** If a core module appears to need `unsafe`, stop and define a safe port trait instead.
4. **No silent error swallowing.** Every `Result` is handled or propagated; every domain `enum` match is exhaustive.
5. **Respect the 70-line function limit.** Split long Rust functions and long MSL kernels before committing.
6. **Do not invent fields** absent from `canonical-types.schema.json` or an accepted change spec. Update the spec first.
7. **Tests run before claiming complete.** "Compiles" is not "works". Run `cargo nextest run` and report actual output.
8. **Test positive and negative space together.** Every parser, validator, and memory-budget guard ships with tests for what it accepts and what it rejects.
9. **Limits are explicit.** Every new loop, queue, cache, buffer, or retry ships with a named unit-suffixed constant in the same change.
10. **Use `jj` exclusively.** Never run `git add`, `git commit`, or `git status` inside the `major-metal` working copy.
11. **Do not run destructive `jj` operations without explicit confirmation.**
12. **No comments that paraphrase the code.** Comments explain *why*, in full sentences.

---

## Definition of done

A code change is done when:

- The behavior is exercised by tests (unit, mock-backend integration, and GPU parity test where applicable).
- The change includes **negative-space tests** for every new validation or boundary path.
- Every new or touched core function has at least two meaningful assertions and stays within 70 lines.
- Every new bound is a named constant with units in the relevant module.
- Every `unsafe` block (confined to `major-metal-metal`) carries a `// SAFETY:` comment and host-side bounds assertions.
- `cargo fmt --all -- --check`, `cargo clippy --all-targets --all-features -- -D warnings`, and `cargo nextest run` all pass locally.
- If domain types changed, `canonical-types.schema.json` (or the active change spec) is updated in sync.
- The `jj` change description follows Conventional Commits and states the *why*.

---

## Assumptions and open questions

**Assumptions**

- Contributors work on Apple Silicon macOS with `rustc` (`1.100+`), `cargo-nextest`, and `jj` (`0.48+`) installed.
- GitHub (`github.com/antstanley/major-metal`) is the Git remote backed by `jj git push`.

**Decisions**

- *Coding style.* **Tiger Style.** Inference engines manipulate gigabytes of mmapped binary weights, bit-packed trellis codes, and tight unified-memory GPU budgets where silent truncation or out-of-bounds GPU reads cause hard crashes or silent logit corruption; safety-first assertions and explicit bounds directly prevent both.
- *Safe Rust boundary.* **`#![forbid(unsafe_code)]` across all non-adapter crates.** Eliminates entire classes of memory bugs in parsers, schedulers, routers, and HTTP code while confining FFI audits to one small adapter crate.
- *Version control.* **Jujutsu (`jj`) over a Git backend.** Selected by repository owner for cheap branching, clean conflict resolution, and explicit change descriptions without Git staging-area friction.
- *Test runner.* **`cargo-nextest`.** Already installed on the target development machine; provides process-per-test isolation critical for GPU memory tests and faster parallel execution.

**Open questions**

- *Toolchain configuration.* The workspace declares Rust 1.100 and uses a 100-column rustfmt limit. Should a toolchain file pin an exact patch version?
- *Enforcement wiring (hooks and CI).* Neither pre-push hooks (`fmt`, `clippy`, `nextest`, Conventional Commits check) nor GitHub Actions workflows (macOS Apple Silicon runner) are wired yet — which runner tier and hook mechanism (for example, a `jj` push wrapper or Git pre-push hook) should enforce them for this workspace?
- *MSL verification.* The MSL rules apply Tiger Style by analogy because the guidelines skill has no MSL template. Which CI hosts should verify runtime compilation with `MTLDevice::newLibraryWithSource` and run GPU parity tests?
- *Clippy strictness opt-outs.* Which pedantic clippy lints (such as `cast_precision_loss` in FP32/FP16 inference math) should be explicitly allowed in `clippy.toml`?
