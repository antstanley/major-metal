# Specifications Index (`.specs/`)

Canonical design specifications, repo-wide policies, and change specs for `major-metal`.

## Global Specs (Repo-Wide)

| File | Description |
|---|---|
| [`architecture-principles.md`](architecture-principles.md) | Hexagonal crate layout, `#![forbid(unsafe_code)]` quarantine, Metal 3/4 hardware tiers, clean-room Apache-2.0 / MIT boundary |
| [`development-guidelines.md`](development-guidelines.md) | Tiger Style discipline, safe Rust + MSL conventions, explicit bounds, `jj` workflow, testing pyramid, Definition of Done |
| [`canonical-types.schema.json`](canonical-types.schema.json) | Shared Draft 2020-12 contracts for typed UUIDv7 `Id`, UTC `Timestamp`, `NonEmptyString`, `Bytes`, `Tokens`, `Milliseconds`, `Blake3Hex` and `ErrorEnvelope` |

Schema consumers enable `date-time` format validation and preserve unsigned integers through `2^64 − 1`. The schema IDs identify local resources. Resolve references against the two checked-in sidecars.

## Per-Package Specs

| Package | Index | Overview |
|---|---|---|
| `engine` (`crates/*`) | [`engine/README.md`](engine/README.md) | [`engine/specs/00-overview.md`](engine/specs/00-overview.md) · pages `01`–`06` · [Engine schema](engine/specs/canonical-types.schema.json) |

## Change Specs

A proposed design delta is a single document under `changes/`, indexed here until it is merged into the canonical pages. A merged change spec moves to `changes/merged/`, where it stays as dated history.

| Change spec | Status | Summary |
|---|---|---|
| [`2026-12-25-add_neutrino_2_support.md`](changes/merged/2026-12-25-add_neutrino_2_support.md) | Merged | Load and run Neutrino-2 from `neutrino-2-mac.weights` through the `fv51` weight family |
