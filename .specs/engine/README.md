# Engine Specifications (`.specs/engine/`)

Read the repo-wide global specifications first:

- [`.specs/architecture-principles.md`](../architecture-principles.md) — Hexagonal crate layout, `#![forbid(unsafe_code)]`, Metal 3/4 tiers, clean-room licensing.
- [`.specs/development-guidelines.md`](../development-guidelines.md) — Tiger Style, safe Rust and MSL conventions, `jj` workflow, Definition of Done.
- [`.specs/canonical-types.schema.json`](../canonical-types.schema.json) — Repo-wide shared primitive types.

## Engine Spec Set

| File | Description |
|---|---|
| [`specs/00-overview.md`](specs/00-overview.md) | Engine overview, problem statement, system shape, and scope summary |
| [`specs/canonical-types.schema.json`](specs/canonical-types.schema.json) | Engine-specific domain entity JSON Schema (populated as change specs merge) |

Pending engine design change specs live in [`.specs/changes/`](../README.md#change-specs).
