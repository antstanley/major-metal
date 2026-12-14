# major-metal

A clean-room, safe-Rust and Apple Metal inference engine specification for **Syzygy Research Majorana-1 (`1.716 bpw`)**, **Majorana-1S (`1.500 bpw`)**, and **Thinking Machines Inkling 2 Mini (`inkling2_loop`, `Q4_K_M`)** on Apple Silicon (`M1` through `M5+`, `8 GB` to `192 GB` unified memory).

This repository uses a strict **spec-first** workflow governed by `.specs/`:

- Start at [`.specs/README.md`](.specs/README.md) for the complete index of canonical policies, engine design pages and merged change specs.
- Read [`.specs/engine/specs/00-overview.md`](.specs/engine/specs/00-overview.md) for the problem statement, architecture shape, and current repository scope.
- Read [`.specs/architecture-principles.md`](.specs/architecture-principles.md) and [`.specs/development-guidelines.md`](.specs/development-guidelines.md) for the hexagonal safe-Rust architecture and Tiger Style discipline.

## License

Dual-licensed under **Apache-2.0 OR MIT**. This specification and any resulting implementation are clean-room designs inspired by published research and open systems (`Eriskii/erisinky`, `antstanley/inky-lambda`, `inkling-llama-hive`, and `SyzygyResearch/llama.cpp-mach`), containing zero copied GPL source code.
