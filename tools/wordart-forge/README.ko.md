# wordart-forge

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../../LICENSE)

[English](README.md)

결정론적 스크랩북 SVG 워드아트 엔진, 에이전트 친화적 Node CLI, 그리고 **100% 오프라인 자체 완결형 정적 웹 스튜디오**입니다. 모든 글자는 **15개 아트 스타일**, **12개 컬러 팔레트**, **8개 다국어 표시 서체 슬롯(KO / EN / JA / ZH)**과 인접 대비 규칙을 사용해 순수 벡터 경로로 렌더링됩니다.

## 구조

- `src/core/`: DOM/Node 전역 의존성이 없는 순수 TypeScript 코어 (`compose`, `toSvg`, 15개 스타일 드로어, 12개 팔레트, 8개 폰트 슬롯, 구운 글리프, 공유 윤곽 추출기 `contour.ts`, 레시피 검증기 `recipe.ts`).
- `src/browser/trace.ts`: 로컬 번들 WOFF2 폰트를 사용해 미베이킹 글자를 브라우저 캔버스에서 추출.
- `src/cli/`: `wordart-forge` 실행 CLI (`--help`, `schema --json`, `styles --json`, `palettes --json`, `render`) 및 `@resvg/resvg-js`(`MPL-2.0`) 기반 PNG 래스터화.
- `web/`: `base: './'`, 외부 CDN/폰트 요청 0건, 전체 번들 `< 2 MiB`의 Vite + TypeScript 정적 웹 앱.
- `assets/fonts/`: 헤드리스 Node CLI용 로컬 TTF 서브셋 폰트 및 라이선스 파일.

## 핵심 사양

- **15개 스타일 (그룹 A/B/C/D)**:
  - **A (프레임 없는 입체)**: `extrude3d`, `chrome80s`, `gelBalloon`, `baroqueGold`, `graffitiSlash`, `speedWing`
  - **B (발광선)**: `neonTube`, `glassArrow`
  - **C (오브젝트)**: `arcadeButton`, `plushStar`, `joystickProp`, `boltProp`, `enamelBadge`
  - **D (콜라주와 픽셀)**: `ransomCutout`, `pixelMosaic`
- **12개 팔레트**: `sunset`, `acid`, `cherry`, `jelly`, `gold`, `fire`, `pink`, `ice`, `violet`, `press`, `rainbow`, `crt`
- **8개 다국어 표시 서체 슬롯**: `bubble`, `heavy`, `brush`, `slash`, `serif`, `italic`, `sign`, `pixel` (`Permanent Marker`는 Apache-2.0, `Galmuri11 Bold` 포함 나머지 28종은 SIL OFL-1.1). 자세한 고지는 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)를 참고하세요.
- **인접 대비 규칙**: 이웃한 글자는 동일한 그룹(`A`–`D`), 폰트 슬롯, 팔레트를 공유하지 않습니다.

## CLI 사용법 및 종료 코드

```bash
cd tools/wordart-forge
npm install
npm run build

node dist/cli/bin.js --help
node dist/cli/bin.js schema --json
node dist/cli/bin.js styles --json
node dist/cli/bin.js palettes --json
node dist/cli/bin.js render --text "게임과로봇!" --seed 7 --lang ko --format png --width 2400 --bg cobalt --out out.png --json
```

### 결정론적 종료 코드

| 종료 코드 | 의미 |
| --- | --- |
| `0` | 성공 |
| `1` | 런타임 또는 렌더링 오류 (파일 쓰기 실패, 래스터화 오류 등) |
| `2` | 입력 또는 사용법 오류 (알 수 없는 명령/플래그, 필수 값 누락, 잘못된 JSON/레시피/범위) |

### 입출력 및 Web <-> CLI 라운드트립

- `--json` 사용 시 성공과 오류 모두 **`stdout`에 정확히 하나의 압축된 유효 JSON 객체**를 출력하며, 로그는 `stderr`로 보냅니다.
- `--text -`는 표준 입력에서 텍스트를 읽고, `--out -`(또는 생략)는 표준 출력으로 내보냅니다 (`--json`과 함께 쓰면 `"svg"` 또는 `"pngBase64"` 필드에 포함).
- `--picks <json|path|->`는 직접 재정의 배열(`Pick[]`), 인덱스 맵(`{"0": {...}}`), 그리고 웹 스튜디오에서 내보낸 전체 JSON 레시피(`wordart-forge.recipe.v1`)를 모두 지원합니다.
- PNG 렌더링은 GPL/LGPL/AGPL이 없는 `@resvg/resvg-js`(`MPL-2.0`)를 사용합니다.

## 오프라인 웹 데모 (`web/`)

- 기본 언어 `EN` 및 1클릭 `KO` 전환 토글.
- `?text=...&seed=...` URL 쿼리 복원 및 동기화.
- EN / KO / JA / ZH 1클릭 프리셋 6종.
- 전체 섞기 / 색상만 섞기 / 스타일만 섞기.
- 글자 타일 또는 캔버스 글자 클릭으로 스타일(15), 팔레트(12), 기울기, 크기 편집.
- SVG 복사/저장, `2400px` PNG 저장(`transparent` / `cobalt` 배경 선택).
- CLI 호환 JSON 레시피 복사·붙여넣기 로드·`.json` 파일 가져오기.

## 검증 명령

```bash
cd tools/wordart-forge
npm run typecheck
npm test
npm run build
```

## 라이선스

소스 코드와 문서는 저장소 루트 [MIT License](../../LICENSE)를 따르며, 번들 서체 및 의존성 라이선스는 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)에 명시되어 있습니다.
