# Third-Party Notices

This directory (`tools/wordart-forge/`) is released under the repository's [MIT License](../../LICENSE). This document records attribution and license notices for bundled display font subsets and software dependencies.

## 1. Bundled Display Font Subsets

Twenty-nine unique open display fonts power the 8 multilingual face slots (32 slot mappings minus 3 shared fonts: `Mochiy Pop One`, `ZCOOL KuaiLe`, and `DotGothic16`).
- **Modified subsetted fonts** under `web/src/fonts/wf-*.woff2` and `assets/fonts/wf-*.ttf` are renamed to internal families (`WF <Face> <Script>`) in compliance with SIL OFL-1.1 Reserved Font Name (RFN) terms.
- **`mm-galmuri11-bold.woff2` and `mm-galmuri11-ko.woff2`** are unmodified pixel font subsets from `Galmuri11 Bold` (`https://github.com/quiple/galmuri`), accompanied by `assets/fonts/mm-galmuri11-LICENSE.md`.
- **1 font** (`Permanent Marker`) is licensed under **Apache License 2.0**.
- **28 fonts** (including `Galmuri11 Bold`) are licensed under **SIL Open Font License 1.1**.

| Font Slot(s) | Upstream Font | Internal Subset Family | License | Copyright / Upstream Source |
| --- | --- | --- | --- | --- |
| `bubble` (KO) | Bagel Fat One | `WF Bubble KO` | SIL OFL-1.1 | Copyright 2022 The Bagel Fat Project Authors (<https://github.com/JAMO-TYPEFACE/BagelFat>) |
| `bubble` (EN) | Modak | `WF Bubble EN` | SIL OFL-1.1 | Copyright (c) 2014, Ek Type (<https://github.com/google/fonts/tree/main/ofl/modak>) |
| `bubble`, `sign` (JA) | Mochiy Pop One | `WF Mochiy JA` | SIL OFL-1.1 | Copyright 2020 The MochiyPop Project Authors (<https://github.com/fontdasu/Mochiypop>) |
| `bubble`, `sign` (ZH) | ZCOOL KuaiLe | `WF KuaiLe ZH` | SIL OFL-1.1 | Copyright 2018 The ZCOOL KuaiLe Project Authors (<https://github.com/googlefonts/zcool-kuaile>) |
| `heavy` (KO) | Gasoek One | `WF Heavy KO` | SIL OFL-1.1 | Copyright 2022 The Gasoek Project Authors (<https://github.com/JAMO-TYPEFACE/Gasoek>) |
| `heavy` (EN) | Archivo Black | `WF Heavy EN` | SIL OFL-1.1 | Copyright 2017 The Archivo Black Project Authors (<https://github.com/Omnibus-Type/ArchivoBlack>) |
| `heavy` (JA) | Dela Gothic One | `WF Heavy JA` | SIL OFL-1.1 | Copyright 2020 The Dela Gothic Project Authors (<https://github.com/syakuzen/DelaGothic>) |
| `heavy` (ZH) | Noto Sans SC 900 | `WF Heavy ZH` | SIL OFL-1.1 | (c) 2014-2021 Adobe, RFN `Source` renamed (<https://github.com/google/fonts/tree/main/ofl/notosanssc>) |
| `brush` (KO) | East Sea Dokdo | `WF Brush KO` | SIL OFL-1.1 | Copyright (c) YoonDesign Inc. (<https://github.com/google/fonts/tree/main/ofl/eastseadokdo>) |
| `brush` (EN) | Permanent Marker | `WF Brush EN` | Apache-2.0 | Copyright (c) 2010 by Font Diner, Inc. (<https://github.com/google/fonts/tree/main/apache/permanentmarker>) |
| `brush` (JA) | Yuji Boku | `WF Brush JA` | SIL OFL-1.1 | Copyright 2021 The Yuji Project Authors (<https://github.com/Kinutafontfactory/Yuji>) |
| `brush` (ZH) | Ma Shan Zheng | `WF Brush ZH` | SIL OFL-1.1 | Copyright 2018 The MaShanZheng Project Authors (<https://github.com/googlefonts/mashanzheng>) |
| `slash` (KO) | Black Han Sans | `WF Slash KO` | SIL OFL-1.1 | Copyright 2015 The Black Han Sans Project Authors (<https://github.com/zesstype/Black-Han-Sans>) |
| `slash` (EN) | Bangers | `WF Slash EN` | SIL OFL-1.1 | Copyright 2010 The Bangers Project Authors (<https://github.com/googlefonts/bangers>) |
| `slash` (JA) | Reggae One | `WF Slash JA` | SIL OFL-1.1 | Copyright 2020 The Reggae Project Authors (<https://github.com/fontworks-fonts/Reggae>) |
| `slash` (ZH) | ZCOOL QingKe HuangYou | `WF Slash ZH` | SIL OFL-1.1 | Copyright 2018 The ZCOOL QingKe HuangYou Project Authors (<https://github.com/googlefonts/zcool-qingke-huangyou>) |
| `serif` (KO) | Hahmlet 900 | `WF Serif KO` | SIL OFL-1.1 | Copyright 2020 The Hahmlet Project Authors (<https://github.com/hyper-type/hahmlet>) |
| `serif` (EN) | Cinzel Decorative 900 | `WF Serif EN` | SIL OFL-1.1 | Copyright 2012 Natanael Gama, RFN `Cinzel` renamed (<https://github.com/google/fonts/tree/main/ofl/cinzeldecorative>) |
| `serif` (JA) | Kaisei Opti 700 | `WF Serif JA` | SIL OFL-1.1 | Copyright 2020 The Kaisei Project Authors (<https://github.com/Font-Kai/Kaisei>) |
| `serif` (ZH) | Noto Serif SC 900 | `WF Serif ZH` | SIL OFL-1.1 | (c) 2017-2024 Adobe (<https://github.com/google/fonts/tree/main/ofl/notoserifsc>) |
| `italic` (KO) | Song Myung | `WF Italic KO` | SIL OFL-1.1 | Copyright 2018 The Song Myung Project Authors (<https://github.com/google/fonts/tree/main/ofl/songmyung>) |
| `italic` (EN) | Playfair Display Italic 900 | `WF Italic EN` | SIL OFL-1.1 | Copyright 2017 The Playfair Display Project Authors, RFN `Playfair Display` renamed (<https://github.com/clauseggers/Playfair-Display>) |
| `italic` (JA) | Potta One | `WF Italic JA` | SIL OFL-1.1 | Copyright 2020 The Potta Project Authors (<https://github.com/go108go/Potta>) |
| `italic` (ZH) | ZCOOL XiaoWei | `WF Italic ZH` | SIL OFL-1.1 | Copyright 2018 The ZCOOL XiaoWei Project Authors (<https://github.com/googlefonts/xiaowei>) |
| `sign` (KO) | Jua | `WF Sign KO` | SIL OFL-1.1 | Copyright 2018 The BM JUA Project Authors (<https://github.com/google/fonts/tree/main/ofl/jua>) |
| `sign` (EN) | Righteous | `WF Sign EN` | SIL OFL-1.1 | Copyright (c) 2011 Brian J. Bonislawsky DBA Astigmatic (AOETI), RFN `Righteous` renamed (<https://github.com/google/fonts/tree/main/ofl/righteous>) |
| `pixel` (KO) | Galmuri11 Bold | `WF Pixel KO` / `MM Galmuri` | SIL OFL-1.1 | Copyright (c) 2019-2025 Lee Minseo (<https://github.com/quiple/galmuri>) |
| `pixel` (EN) | Press Start 2P | `WF Pixel EN` | SIL OFL-1.1 | Copyright 2012 The Press Start 2P Project Authors, RFN `Press Start 2P` renamed (<https://github.com/google/fonts/tree/main/ofl/pressstart2p>) |
| `pixel` (JA, ZH) | DotGothic16 | `WF Pixel JAZH` | SIL OFL-1.1 | Copyright 2020 The DotGothic16 Project Authors (<https://github.com/fontworks-fonts/DotGothic16>) |

## 2. Software Dependencies

All direct and transitive npm dependencies in `package-lock.json` are permissive or weak-copyleft (`MPL-2.0` / `MIT` / `Apache-2.0` / `ISC` / `BSD`), with **`0` GPL/LGPL/AGPL** packages:

- **Runtime**:
  - `@resvg/resvg-js` (`MPL-2.0`) — SVG-to-PNG rasterizer and glyph bitmap renderer for the Node CLI.
  - Platform native binary `@resvg/resvg-js-*` (`MPL-2.0`).
- **Build & Test (devDependencies only, not bundled in runtime or web demo)**:
  - `typescript` (`Apache-2.0`)
  - `vite` (`MIT`) and transitive packages (`rollup`, `esbuild`, `postcss`, `nanoid`, `picocolors`, `source-map-js`, `@esbuild/*`, `@rollup/*` — all `MIT` / `ISC` / `BSD`)
  - `playwright-core` (`Apache-2.0`)
  - `@types/node` (`MIT`)
- **Web Demo (`web/dist/`)**: Zero runtime npm dependencies.

## 3. License Texts

- **SIL Open Font License 1.1**: Full license text is bundled at [`assets/fonts/mm-galmuri11-LICENSE.md`](./assets/fonts/mm-galmuri11-LICENSE.md) and available at <https://openfontlicense.org>.
- **Apache License 2.0**: Applies to `Permanent Marker`, `typescript`, and `playwright-core`. Full text available at <https://www.apache.org/licenses/LICENSE-2.0>.
- **Mozilla Public License 2.0**: Applies to `@resvg/resvg-js`. Full text available at <https://www.mozilla.org/en-US/MPL/2.0/>.
