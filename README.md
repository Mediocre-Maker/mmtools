# mmtools

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Contributions: Issues Only](https://img.shields.io/badge/Contributions-Issues%20Only-informational.svg)](./CONTRIBUTING.md)

[한국어 (Korean)](README.ko.md)

Mediocre Maker's public MIT open-source monorepo for **software tools, AI utilities, and interactive web demos**.
Physical hardware prototypes, parametric CAD assemblies, and 3D-printable mechanisms live separately in [`Mediocre-Maker/mmgadget`](https://github.com/Mediocre-Maker/mmgadget).

Browser-ready demos are published on [mediocremaker.org](https://mediocremaker.org), while engineering deep dives, model comparisons, and optimization results are shared on Mediocre Maker YouTube.

## Public Ecosystem

| Repository | Focus |
| --- | --- |
| [`Mediocre-Maker/mmcad`](https://github.com/Mediocre-Maker/mmcad) | Lightweight pure-Rust 3D/CAD engine & DFM gate |
| [`Mediocre-Maker/mmsim`](https://github.com/Mediocre-Maker/mmsim) | Pure-Rust physics simulation & physically-derived acoustics |
| [`Mediocre-Maker/mmgadget`](https://github.com/Mediocre-Maker/mmgadget) | Physical hardware prototypes, `gadget.toml` & 3D-printable builds |
| **[`Mediocre-Maker/mmtools`](https://github.com/Mediocre-Maker/mmtools)** | **Software tools, AI utilities & interactive web demos (`voice-clone`, `wordart-forge`)** |

## Tools

| # | Tool | Status | Stack | Docs |
| --- | --- | --- | --- | --- |
| 1 | [`tools/voice-clone/`](./tools/voice-clone/) | Concept / Design | Rust + Burn `v0.22` (WebGPU + CPU fallback), `voice-ko-g2p` (pure-Rust Korean G2P), WASM, Vite + TypeScript | [DESIGN.md](./tools/voice-clone/DESIGN.md) · [ROADMAP.md](./tools/voice-clone/ROADMAP.md) |
| 2 | [`tools/wordart-forge/`](./tools/wordart-forge/) | Built (Phase 1) | Pure TypeScript SVG engine, Node CLI (`@resvg/resvg-js` MPL-2.0), offline Vite + TypeScript web studio (`< 2 MiB`) | [README.md](./tools/wordart-forge/README.md) · [README.ko.md](./tools/wordart-forge/README.ko.md) |

- **`tools/voice-clone/`**: In-browser voice cloning TTS web demo planned in Rust + Burn `v0.22` (WebGPU + CPU fallback) around a permissive 3-model roster — `M5-TTS-50M` (ultra-light CPU streaming) and `Qwen3-TTS-0.6B` (WebGPU quality) sharing a single cached 12Hz audio codec, plus `GPT-SoVITS v2ProPlus` (zero-shot & 1-minute few-shot checkpoint support) paired with a clean-room MIT pure-Rust Korean G2P crate (`voice-ko-g2p`). Users record a short Korean or English prompt in the browser, clone their voice locally, and synthesize arbitrary target sentences.
- **`tools/wordart-forge/`**: Deterministic scrapbook SVG WordArt engine with 15 art styles, 12 color palettes, 8 multilingual display font family slots (KO / EN / JA / ZH), neighbor contrast rules, an agent-friendly Node CLI (`schema`, `styles`, `palettes`, `render` SVG/PNG via MPL-2.0 `@resvg/resvg-js`), and a 100% offline self-contained Vite + TypeScript web studio with Web <-> CLI JSON recipe round-tripping and `2400px` PNG export.

## Repository Structure

```text
mmtools/
├── LICENSE
├── .gitignore
├── CONTRIBUTING.md
├── CLAUDE.md
├── README.md
├── README.ko.md
└── tools/
    ├── voice-clone/   # Tool #1: Zero-shot TTS voice cloning web demo (Rust + Burn v0.22)
    │   ├── DESIGN.md
    │   └── ROADMAP.md
    └── wordart-forge/ # Tool #2: Deterministic SVG WordArt engine, CLI & offline web studio
        ├── README.md
        ├── README.ko.md
        └── THIRD_PARTY_NOTICES.md
```

## Principles & Two-Tier License Policy

- **Web-First Local Execution**: Interactive web tools target direct in-browser execution via WebGPU (with a CPU fallback) so users can run demos privately on their own devices.
- **Two-Tier Model & Asset License Policy**:
  - **Shipped Web Demos (`mediocremaker.org`)**: Strictly use permissive open-license models, weights, and dependencies without commercial or redistribution restrictions (e.g., **Apache 2.0 / MIT**).
  - **Local Benchmarks & Comparison Videos**: Models with restrictive licenses (e.g., Open RAIL-M or non-commercial terms) are never shipped in web demos and are used strictly for local comparisons and benchmark videos.

## Contributing

Bug reports, tool ideas, and feedback are welcome via **GitHub Issues**.
To keep maintenance simple and focused, **external Pull Requests are not accepted**. See [CONTRIBUTING.md](./CONTRIBUTING.md) for details.

## License

Source code and documentation in this repository are licensed under the [MIT License](./LICENSE).
External AI/TTS model weights and third-party assets referenced by tools remain subject to their respective upstream licenses.
