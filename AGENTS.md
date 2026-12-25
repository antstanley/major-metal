# AGENTS.md

Guidance for AI coding agents and contributors working in `major-metal`.

Before making design, architectural, or code changes, read the canonical specifications under [`.specs/`](.specs/README.md). The specifications are the source of truth for crate boundaries, safety invariants, wire contracts, and engineering workflow.

## Canonical Specifications & Guidelines (`.specs/`)

### Repo-Wide Policies & Guidelines
- **[`.specs/README.md`](.specs/README.md)** — Master index of all global specs, package specs, and pending change specs.
- **[`.specs/development-guidelines.md`](.specs/development-guidelines.md)** — Mandatory coding and engineering rules:
  - **Tiger Style** (safety → performance → developer experience), explicit bounds on every loop/queue/buffer, >= 2 assertions per core function, split compound assertions, no `unwrap()`/`expect()` in production, explicit rationale on any ignored `Result`.
  - Safe Rust + Metal Shading Language (MSL) defensive guards and compile-time ABI parity (`size_of` / `offset_of!` / `static_assert`).
  - **Jujutsu (`jj`)** version-control workflow, Conventional Commits, named bookmarks, and Definition of Done.
- **[`.specs/architecture-principles.md`](.specs/architecture-principles.md)** — Hexagonal crate layout, strict downward dependency graph, `#![forbid(unsafe_code)]` quarantine (only `major-metal-metal` may contain `unsafe`), Apple Silicon Metal 3 / Metal 4 tiering policy, and the clean-room Apache-2.0 OR MIT licensing boundary.
- **[`.specs/canonical-types.schema.json`](.specs/canonical-types.schema.json)** — Shared JSON Schema (Draft 2020-12) for UUIDv7 IDs, UTC timestamps, unit newtypes (`Bytes`, `Tokens`, `Milliseconds`), `Blake3Hex`, and `ErrorEnvelope`.
- **Design guidelines**: This repository is currently a CLI and HTTP/1.1, HTTP/2, and HTTP/3 inference engine without a graphical frontend; interface, wire, and interaction design contracts live in the engine specs below (especially [`06-cli-and-http-server.md`](.specs/engine/specs/06-cli-and-http-server.md)). If a repo-wide `.specs/design-guidelines.md` is added for UI/UX surfaces, follow it alongside the global specs above.

### Engine Design Specifications (`.specs/engine/`)
- **[`.specs/engine/README.md`](.specs/engine/README.md)** — Engine specification index and scope summary.
- **[`00-overview.md`](.specs/engine/specs/00-overview.md)** — System shape, goals, and implementation status.
- **[`01-domain-model.md`](.specs/engine/specs/01-domain-model.md)** — Domain entities, typed IDs, and session lifecycle.
- **[`02-gguf-and-tokenizer.md`](.specs/engine/specs/02-gguf-and-tokenizer.md)** — GGUF v3 / Trellis metadata and `FV51MAC1` loaders, `MemoryBudget` planner, GPT-4o byte-level BPE tokenizer, and Inkling and Neutrino-2 chat/tool codec.
- **[`03-metal-trellis-runtime.md`](.specs/engine/specs/03-metal-trellis-runtime.md)** — Metal 3 / Metal 4 backend, Trellis, `Q4_K` & FV51 compute kernels, 48-step `inkling2_loop` schedule, sampler, and parity harness.
- **[`04-kv-sparse-and-ikv.md`](.specs/engine/specs/04-kv-sparse-and-ikv.md)** — `WHT-KV4` / `KV8` / `FP16` caches, sparse page selection (`KvPageWht2`, `e-means` IVF), disk spill, and `IKV1` cartridges.
- **[`05-macro-rag-and-router.md`](.specs/engine/specs/05-macro-rag-and-router.md)** — `IRX1` binary index, `Router v2` retrieval, `CartridgePool`, and paged GPU LRU slab execution.
- **[`06-cli-and-http-server.md`](.specs/engine/specs/06-cli-and-http-server.md)** — CLI subcommands, TOML configuration, OpenAI-compatible HTTP/1.1, HTTP/2, and HTTP/3 + SSE server, and macOS memory-pressure guards.
- **[`canonical-types.schema.json`](.specs/engine/specs/canonical-types.schema.json)** — Engine entity JSON Schema for pages `01`–`06`.

## Non-Negotiable Rules

1. **Use `jj`, never `git commit` / `git add` / `git status` for authoring.** Work on named bookmarks (`jj bookmark create <type>/<name>`), describe changes with Conventional Commits (`jj describe`), and push via `jj git push`. Ask before destructive operations (`jj abandon`, `jj op restore`, force-pushes, bookmark deletion).
2. **Respect the `unsafe` quarantine.** Keep `#![forbid(unsafe_code)]` in `major-metal-{core,format,text,runtime,cli}`. Only `major-metal-metal` may isolate `unsafe` behind validated safe traits with explicit `// SAFETY:` proofs.
3. **Preserve workspace lints and overflow checks.** Do not weaken `unwrap_used = "deny"`, `expect_used = "deny"`, `cast_possible_truncation = "deny"`, or `[profile.release] overflow-checks = true`.
4. **Preserve the clean-room licensing boundary.** Never copy source files, shader kernels, or fragments from GPL-licensed repositories; derive implementations solely from published specs and black-box numerical verification.
5. **Keep documentation in sync with every feature and behavior change.** Any PR that adds, changes, or removes a feature, CLI subcommand/flag, config key, HTTP endpoint, limit, error code, default, or user-visible behavior **must** update the relevant user documentation (`README.md` and [`docs/`](docs/README.md)) and canonical `.specs/` pages in the same PR. Do not leave documentation updates for follow-up PRs.
6. **Follow ISO 24495-1:2023 (Plain language) in all documentation.** Write user documentation so readers can get what they need, find it quickly, understand it on the first read, and act on it immediately:
   - **Relevant:** State who the page is for and what it helps them do at the top. Put the most important information first and omit internal implementation detail that does not help the reader's task.
   - **Findable:** Use clear, task-oriented headings, scannable tables, bullet lists, and consistent terminology across all docs.
   - **Understandable:** Use short, active-voice sentences, direct second-person address ("you"), common words over jargon, and positive phrasing. Define unavoidable technical terms briefly on first use (for example, GGUF, KV cache, loopback, APFS copy-on-write, SSE). Keep one main idea per sentence.
   - **Usable:** Present procedures as numbered steps in logical order with copy-pasteable commands, clear prerequisites, expected outcomes, and concrete recovery actions for errors.

## Required Verification Before Opening a PR

Run the same checks as [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

```sh
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo nextest run --locked --workspace --all-features
cargo test --locked --workspace --all-features --doc
```

When modifying `install.sh`, packaging, Metal shaders, or GPU adapters, also run:

```sh
sh scripts/package.sh
python3 scripts/test-install.py
cargo test --locked -p major-metal-metal -- --ignored --test-threads=1 --skip tensor_pipelines
```

When modifying documentation, verify that every local Markdown link resolves cleanly and that examples match current CLI flags, config keys, and HTTP schemas. See [`docs/validation.md`](docs/validation.md) for full hardware and reference-oracle validation procedures.
