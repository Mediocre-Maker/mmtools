# mmtools

Public MIT open-source monorepo for Mediocre Maker's **software tools, AI utilities, and interactive web demos** (`Mediocre-Maker/mmtools`, Issues-only).
Physical hardware prototypes, parametric CAD assemblies, `gadget.toml` manifests, and 3D-printable mechanisms belong in [`Mediocre-Maker/mmgadget`](https://github.com/Mediocre-Maker/mmgadget), not here.

## Directory Convention

- Place every self-contained tool under `tools/<name>/` with its own documentation (`DESIGN.md`, `ROADMAP.md`, `README.md`) and source code.
- Current tools:
  - `tools/voice-clone/`: Zero-shot TTS voice cloning web demo (planned in Rust + Burn `v0.22` with WebGPU + CPU fallback).

## Core Policies

- **English-Primary Public Documentation**: Author all primary public docs (`README.md`, `CLAUDE.md`, `tools/<name>/DESIGN.md`, `tools/<name>/ROADMAP.md`) in English, with optional concise Korean companion docs (`README.ko.md` linked from `README.md`, and an English-first bilingual `CONTRIBUTING.md`).
- **Permissive Dependencies & Two-Tier License Policy**:
  - Shipped web demos (e.g., for `mediocremaker.org`) MUST strictly use permissive open-license code dependencies, models, and weights (**MIT / Apache 2.0**) with no commercial or redistribution restrictions.
  - Models with restrictive licenses (e.g., Open RAIL-M, non-commercial / NC) are permitted strictly for local experiments, benchmarks, and comparison videos—never bundled or deployed to public web demos.
- **Web-First Local Execution**: Prefer local in-browser execution via WebGPU (with a CPU fallback) and Web Workers for interactive AI/web tools, hosting large model weights externally rather than committing binaries to Git.
- **Open-Source & Issues-Only Policy**: Public MIT repository ([`LICENSE`](./LICENSE)); accept bug reports, ideas, and feedback via GitHub Issues only, and do not accept external Pull Requests ([`CONTRIBUTING.md`](./CONTRIBUTING.md)).
- **Strict Public Hygiene**: NEVER mention or commit private/internal repository names, local home directory paths, machine hostnames, personal names or personal emails, secrets/tokens, or internal operational details in code, docs, or commit metadata.

## Public Ecosystem

- [`Mediocre-Maker/mmcad`](https://github.com/Mediocre-Maker/mmcad) — Lightweight pure-Rust 3D/CAD engine & DFM gate
- [`Mediocre-Maker/mmsim`](https://github.com/Mediocre-Maker/mmsim) — Pure-Rust physics simulation & physically-derived acoustics
- [`Mediocre-Maker/mmgadget`](https://github.com/Mediocre-Maker/mmgadget) — Physical hardware prototypes, `gadget.toml` & 3D-printable builds
- [`Mediocre-Maker/mmtools`](https://github.com/Mediocre-Maker/mmtools) — Software tools, AI utilities & interactive web demos (this repository)
