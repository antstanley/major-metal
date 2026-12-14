# Engine Specifications (`.specs/engine/`)

Read the repo-wide global specifications first:

- [`.specs/architecture-principles.md`](../architecture-principles.md) — Hexagonal crate layout, `#![forbid(unsafe_code)]`, Metal 3/4 tiers, clean-room licensing.
- [`.specs/development-guidelines.md`](../development-guidelines.md) — Tiger Style, safe Rust and MSL conventions, `jj` workflow, Definition of Done.
- [`.specs/canonical-types.schema.json`](../canonical-types.schema.json) — Repo-wide shared primitive types.

## Engine Spec Set

| File | Description |
|---|---|
| [`specs/00-overview.md`](specs/00-overview.md) | Engine overview, problem statement, system shape, and scope summary |
| [`specs/01-domain-model.md`](specs/01-domain-model.md) | Domain entities, ID scheme, relationships and session lifecycle |
| [`specs/02-gguf-and-tokenizer.md`](specs/02-gguf-and-tokenizer.md) | GGUF v3 / trellis loader, `MemoryBudget` planner, BPE tokenizer and Inkling chat/tool codec |
| [`specs/03-metal-trellis-runtime.md`](specs/03-metal-trellis-runtime.md) | Metal 3 / Metal 4 adapter, trellis and `Q4_K` kernels, `inkling2_loop` scheduler, sampler and parity harness |
| [`specs/04-kv-sparse-and-ikv.md`](specs/04-kv-sparse-and-ikv.md) | `WHT-KV4`, sparse attention and `IKV1` cartridge mounts |
| [`specs/05-macro-rag-and-router.md`](specs/05-macro-rag-and-router.md) | `Router v2` routing and paged retrieval |
| [`specs/06-cli-and-http-server.md`](specs/06-cli-and-http-server.md) | CLI subcommands, OpenAI HTTP/SSE server and memory-pressure guard |
| [`specs/canonical-types.schema.json`](specs/canonical-types.schema.json) | Engine entity JSON Schema for pages 01–06 |

Pages 01–06 are design contracts; no implementing code is on the branch. The change specs that introduced them are archived under [`.specs/changes/merged/`](../README.md#change-specs).
