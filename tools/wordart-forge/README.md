# wordart-forge

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../../LICENSE)

[한국어 (Korean)](README.ko.md)

Deterministic scrapbook SVG WordArt engine, agent-friendly Node CLI, and 100% offline self-contained static web studio. Every letter is rendered as crisp layered vector paths drawn from **15 art styles**, **12 color palettes**, and **8 multilingual display font family slots** (KO / EN / JA / ZH), with strict neighbor contrast rules so adjacent letters never share a group, font family, or palette.

## Architecture

```text
tools/wordart-forge/
├── src/
│   ├── core/          # Pure TypeScript engine (zero DOM / Node globals)
│   │   ├── index.ts   # compose(), toSvg(), shuffleColors(), shuffleStyles(), detectLang()
│   │   ├── styles.ts  # All 15 SVG style drawers (Groups A, B, C, D)
│   │   ├── tokens.ts  # 15 styles, 12 palettes, 8 font slots, rhythm tokens, EN/KO labels
│   │   ├── baked.ts   # Baked vector glyph table reader
│   │   ├── glyphs.json
│   │   ├── contour.ts # Shared Marching Squares + Douglas-Peucker + pixel-grid tracer
│   │   └── recipe.ts  # Strict validation & Web <-> CLI JSON recipe serialization
│   ├── browser/
│   │   └── trace.ts   # HTML5 Canvas tracer over local bundled WOFF2 fonts
│   └── cli/
│       ├── bin.ts     # Executable entry point (wordart-forge)
│       ├── run.ts     # Command parser, --json contract, stdin/stdout, exit codes
│       ├── schema.ts  # Self-describing schema --json metadata
│       ├── node-glyphs.ts
│       └── raster.ts  # PNG rasterization via @resvg/resvg-js (MPL-2.0)
├── web/               # Self-contained Vite + TypeScript static app (base: './', < 2 MiB)
├── assets/fonts/      # Subsetted TTF display fonts for headless Node CLI + font licenses
├── scripts/
│   ├── wordart-glyphs.py     # Optional glyph outline baking script
│   └── build-font-subsets.py # Reproducible WOFF2 + TTF subset builder (RFN-compliant)
└── tests/             # Unit, 3,000-seed adjacency, CLI contract, and browser E2E checks
```

## Art Styles (15)

All 15 distinct styles are grouped into 4 structural families (`A`, `B`, `C`, `D`):

| Group | ID | Label (EN) | Label (KO) | Default Face | Palettes |
| --- | --- | --- | --- | --- | --- |
| A — Solid 3D | `extrude3d` | 3D block | 압출 3D | `heavy` | `acid`, `cherry`, `fire`, `violet`, `ice` |
| A — Solid 3D | `chrome80s` | Chrome | 크롬 | `slash` | `sunset`, `gold`, `ice` |
| A — Solid 3D | `gelBalloon` | Gel balloon | 젤 벌룬 | `bubble` | `ice`, `cherry`, `pink`, `rainbow`, `acid` |
| A — Solid 3D | `baroqueGold` | Baroque gold | 바로크 골드 | `serif` | `gold`, `violet` |
| A — Solid 3D | `graffitiSlash` | Graffiti | 그래피티 | `brush` | `fire`, `acid`, `pink` |
| A — Solid 3D | `speedWing` | Speed wing | 스피드 윙 | `italic` | `pink`, `violet`, `sunset` |
| B — Lines of light | `neonTube` | Neon tube | 네온관 | `sign` | `pink`, `acid`, `ice`, `fire` |
| B — Lines of light | `glassArrow` | Glass arrow | 유리 화살표 | `slash` | `ice`, `crt`, `pink` |
| C — Objects | `arcadeButton` | Arcade button | 오락실 버튼 | `pixel` | `pink`, `acid`, `ice`, `jelly` |
| C — Objects | `plushStar` | Plush star | 별 쿠션 | `bubble` | `jelly`, `pink`, `ice` |
| C — Objects | `joystickProp` | Joystick | 조이스틱 | `sign` | `cherry`, `acid`, `violet` |
| C — Objects | `boltProp` | Bolt | 번개 | `slash` | `ice`, `cherry`, `jelly` |
| C — Objects | `enamelBadge` | Enamel pin | 에나멜 배지 | `sign` | `cherry`, `violet`, `acid`, `ice`, `pink` |
| D — Cutout & pixel | `ransomCutout` | Cutout | 오려낸 활자 | `serif` | `press`, `jelly`, `ice`, `pink` |
| D — Cutout & pixel | `pixelMosaic` | Pixel mosaic | 픽셀 모자이크 | `pixel` | `crt`, `rainbow`, `violet`, `fire` |

> Upright single-stroke glyphs (`I`, `l`, `1`, `|`, `ㅣ`, `!`) transform into prop objects (`joystickProp`, `glassArrow`, `boltProp`); `이` pairs an enameled ring with the prop.

## Color Palettes (12)

`sunset` · `acid` · `cherry` · `jelly` · `gold` · `fire` · `pink` · `ice` · `violet` · `press` · `rainbow` · `crt`

## Multilingual Display Font Slots (8)

| Slot | Korean | English (Latin) | Japanese | Chinese (Simplified) |
| --- | --- | --- | --- | --- |
| `bubble` | Bagel Fat One | Modak | Mochiy Pop One | ZCOOL KuaiLe |
| `heavy` | Gasoek One | Archivo Black | Dela Gothic One | Noto Sans SC 900 |
| `brush` | East Sea Dokdo | Permanent Marker (Apache-2.0) | Yuji Boku | Ma Shan Zheng |
| `slash` | Black Han Sans | Bangers | Reggae One | ZCOOL QingKe HuangYou |
| `serif` | Hahmlet 900 | Cinzel Decorative 900 | Kaisei Opti 700 | Noto Serif SC 900 |
| `italic` | Song Myung | Playfair Display Italic 900 | Potta One | ZCOOL XiaoWei |
| `sign` | Jua | Righteous | Mochiy Pop One | ZCOOL KuaiLe |
| `pixel` | Galmuri11 Bold | Press Start 2P | DotGothic16 | DotGothic16 |

`Permanent Marker` is Apache-2.0; all other 28 display fonts (including `Galmuri11 Bold`) are SIL OFL-1.1. Subsetted fonts are renamed (`WF <Face> <Script>`) to respect Reserved Font Names. See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).

## Adjacency Contrast Rules

When dealing unpinned letters deterministically from `seed`:
- Neighboring letters never share a **group** (`A`–`D`), **font family slot**, or **palette**.
- Least-used styles and palettes are selected first for visual variety.
- `!` always prefers `boltProp`; joining words (`join: true`) prefer `enamelBadge`.

## CLI Reference (`wordart-forge`)

Build first:

```bash
cd tools/wordart-forge
npm install
npm run build
```

### Commands

```bash
node dist/cli/bin.js --help
node dist/cli/bin.js schema --json
node dist/cli/bin.js styles --json
node dist/cli/bin.js palettes --json
node dist/cli/bin.js render \
  --text <text|-> \
  [--seed <n>] \
  [--lang ko|en|ja|zh|auto] \
  [--picks <json|path|->] \
  [--format svg|png] \
  [--width <px>] \
  [--bg transparent|cobalt|#hex] \
  [--out <path|->] \
  [--json]
```

### Deterministic Exit Codes

| Exit Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | Runtime or render error (e.g., filesystem write failure or rasterization error) |
| `2` | Input or usage error (unknown command/flag, missing value, invalid JSON/recipe/range) |

### Machine-Friendly I/O Contract

- **`--json`**: `stdout` is always **exactly one compact valid JSON object** on both success and error. Diagnostic messages go to `stderr`.
- **`--text -`**: reads UTF-8 text from `stdin`.
- **`--out -` (or omitted)**: writes raw SVG or PNG bytes to `stdout`; when combined with `--json`, SVG is embedded in `"svg"` and PNG in `"pngBase64"`.
- **`--picks <json|path|->`**: accepts three formats:
  1. Direct override array: `[{"style":"neonTube","palette":"pink","tilt":-4,"scale":1.1}]`
  2. Index-keyed override map: `{"0":{"style":"chrome80s","tone":"sunset"}}`
  3. Full Web UI JSON recipe (`wordart-forge.recipe.v1`) exported directly from the web studio.
- **PNG rasterization**: uses `@resvg/resvg-js` (`MPL-2.0`, zero GPL/LGPL/AGPL dependencies) with bundled local `.ttf` fonts. Width range: `64..8192` px (default `2400`).

### Web <-> CLI Round-Trip Example

```bash
# 1. Export recipe.json from the Web UI "CLI-compatible JSON recipe" panel.
# 2. Render identical SVG or 2400px PNG from the CLI:
node dist/cli/bin.js render --picks recipe.json --format png --width 2400 --bg cobalt --out wordart.png --json

# Pipe text via stdin and embed SVG metadata in compact JSON:
printf 'FORGE!' | node dist/cli/bin.js render --text - --seed 7 --format svg --out - --json
```

## Offline Static Web Demo (`web/`)

The Vite + TypeScript static app builds with `base: './'`, zero runtime npm dependencies, zero external CDN or Google Fonts requests, and a total bundle well under `2 MiB`.

Features:
- English default UI with 1-click toggle to Korean (`EN` / `KO`).
- URL query restoration (`?text=...&seed=...`).
- 6 one-click presets covering EN, KO, JA, and ZH.
- **Shuffle All**, **Shuffle Colors** (keeps styles/geometry), and **Shuffle Styles** (keeps colors/geometry).
- Click any letter tile or canvas glyph to edit its **style (15)**, **palette (12)**, **tilt**, and **scale**.
- **Copy SVG**, **Download SVG**, and **Download 2400px PNG** with `transparent` / `cobalt` background toggle.
- **CLI Recipe JSON** live preview, copy, paste-load, and `.json` file import.

```bash
cd tools/wordart-forge
npm run typecheck
npm run build:web
# Static output: web/dist/
```

## Verification

```bash
cd tools/wordart-forge
npm run typecheck   # tsc --noEmit (0 errors, 0 warnings)
npm test            # unit tests, 3,000-seed adjacency test, CLI contract tests
npm run build       # CLI + self-contained static web bundle
```

## License

Source code and documentation in `tools/wordart-forge/` are released under the [MIT License](../../LICENSE). Bundled font subsets and dependencies remain under their respective permissive upstream licenses documented in [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
