# mmtools

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Contributions: Issues Only](https://img.shields.io/badge/Contributions-Issues%20Only-informational.svg)](./CONTRIBUTING.md)

[English](README.md)

Mediocre Maker의 **소프트웨어 도구, AI 유틸리티, 인터랙티브 웹 데모**를 모아 두는 공개 MIT 오픈소스 모노레포입니다.
실물 하드웨어 프로토타입, 파라메트릭 CAD 어셈블리, 3D 프린팅 기구물은 별도 저장소인 [`Mediocre-Maker/mmgadget`](https://github.com/Mediocre-Maker/mmgadget)에서 관리합니다.

브라우저에서 바로 실행되는 데모는 [mediocremaker.org](https://mediocremaker.org)에 게시하고, 개발 과정·모델 비교·최적화 결과는 Mediocre Maker YouTube 콘텐츠로 공유합니다.

## 공개 생태계

| 저장소 | 역할 |
| --- | --- |
| [`Mediocre-Maker/mmcad`](https://github.com/Mediocre-Maker/mmcad) | 경량 순수 Rust 3D/CAD 엔진 및 DFM 자동 검증 게이트 |
| [`Mediocre-Maker/mmsim`](https://github.com/Mediocre-Maker/mmsim) | 순수 Rust 물리 시뮬레이션 및 물리 기반 음향 합성 |
| [`Mediocre-Maker/mmgadget`](https://github.com/Mediocre-Maker/mmgadget) | 실물 하드웨어 프로토타입, `gadget.toml` 및 3D 프린팅 산출물 |
| **[`Mediocre-Maker/mmtools`](https://github.com/Mediocre-Maker/mmtools)** | **소프트웨어 도구, AI 유틸리티 및 인터랙티브 웹 데모 (`voice-clone`, `wordart-forge`)** |

## 도구 목록

| # | 도구 | 상태 | 기술 스택 | 문서 |
| --- | --- | --- | --- | --- |
| 1 | [`tools/voice-clone/`](./tools/voice-clone/) | 설계 (Concept) | Rust + Burn `v0.22` (WebGPU + CPU fallback), `voice-ko-g2p` (순수 Rust 한국어 G2P), WASM, Vite + TypeScript | [DESIGN.md](./tools/voice-clone/DESIGN.md) · [ROADMAP.md](./tools/voice-clone/ROADMAP.md) |
| 2 | [`tools/wordart-forge/`](./tools/wordart-forge/) | 구현 완료 (Phase 1) | 순수 TypeScript SVG 엔진, Node CLI (`@resvg/resvg-js` MPL-2.0), 오프라인 Vite + TypeScript 웹 스튜디오 (`< 2 MiB`) | [README.md](./tools/wordart-forge/README.md) · [README.ko.md](./tools/wordart-forge/README.ko.md) |

- **`tools/voice-clone/`**: Rust + Burn `v0.22`(WebGPU 가속 및 CPU fallback) 기반으로 설계 중인 허용적 오픈 라이선스 3종 모델 구성의 브라우저 보이스 클로닝 TTS 웹 데모입니다. 단일 12Hz 오디오 코덱 캐시를 공유하는 `M5-TTS-50M`(초경량 CPU 스트리밍)과 `Qwen3-TTS-0.6B`(고품질 WebGPU), 그리고 클린룸 MIT 순수 Rust 한국어 G2P 크레이트(`voice-ko-g2p`)와 결합된 `GPT-SoVITS v2ProPlus`(제로샷 및 1분 파인튜닝 체크포인트 지원)를 통해 짧은 한국어·영어 예문 녹음만으로 로컬 브라우저에서 목소리를 복제하고 임의의 문장을 직접 합성합니다.
- **`tools/wordart-forge/`**: 15개 아트 스타일, 12개 컬러 팔레트, 8개 다국어 표시 서체 슬롯(KO / EN / JA / ZH), 인접 대비 규칙을 갖춘 결정론적 스크랩북 SVG 워드아트 엔진입니다. 에이전트 친화적 Node CLI(`schema`, `styles`, `palettes`, `render`, MPL-2.0 `@resvg/resvg-js` PNG 래스터화)와 외부 요청 없는 오프라인 정적 웹 스튜디오(Web <-> CLI JSON 레시피 왕복 호환 및 `2400px` PNG 내보내기)를 포함합니다.

## 저장소 구조

```text
mmtools/
├── LICENSE
├── .gitignore
├── CONTRIBUTING.md
├── CLAUDE.md
├── README.md
├── README.ko.md
└── tools/
    ├── voice-clone/   # 1차 도구: Zero-shot TTS 보이스 클로닝 웹 데모 (Rust + Burn v0.22)
    │   ├── DESIGN.md
    │   └── ROADMAP.md
    └── wordart-forge/ # 2차 도구: 결정론적 SVG 워드아트 엔진, CLI 및 오프라인 웹 스튜디오
        ├── README.md
        ├── README.ko.md
        └── THIRD_PARTY_NOTICES.md
```

## 원칙 및 라이선스 2단 정책

- **웹 우선 로컬 실행**: 인터랙티브 웹 도구는 사용자의 기기에서 직접 동작하는 브라우저 WebGPU 실행(및 CPU fallback)을 우선 목표로 합니다.
- **모델·에셋 라이선스 2단 정책**:
  - **웹 데모 배포 (`mediocremaker.org`)**: 상업·재배포 제약이 없는 허용적 오픈 라이선스 모델·가중치·의존성(**Apache 2.0 / MIT** 등)만 엄격하게 사용합니다.
  - **로컬 벤치마크 및 비교 영상**: 라이선스 제약이 있는 모델(예: Open RAIL-M, 비상업적 라이선스 등)은 웹 데모에 포함하지 않으며, 로컬 성능 비교 및 벤치마크 영상 용도로만 활용합니다.

## 기여 정책 (Contributing)

버그 제보, 도구 아이디어 제안, 피드백은 **GitHub Issues**로 환영합니다.
저장소 유지보수 정책상 **외부 Pull Request는 받지 않습니다**. 자세한 내용은 [CONTRIBUTING.md](./CONTRIBUTING.md)를 참고해 주세요.

## 라이선스 (License)

이 저장소의 소스 코드와 문서는 [MIT License](./LICENSE)를 따릅니다.
각 도구에서 참조하는 외부 AI/TTS 모델 가중치와 서드파티 에셋은 해당 원저작자의 라이선스를 따릅니다.
