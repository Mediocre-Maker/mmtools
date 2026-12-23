# voice-clone Design Draft

A tool and in-browser web demo (WebGPU / CPU fallback) that records a user reading a short prompt, clones their voice with a Zero-shot TTS model, and synthesizes arbitrary target sentences directly in the browser.

## 1. Goals and Delivery Flow

1. **Record → Clone → Synthesize**: The user reads and records a short Korean or English prompt in the browser; that audio serves as the reference for Zero-shot TTS synthesis of arbitrary text.
2. **Maximum Optimization with Rust + Burn (`burn.dev`)**: A single Rust/Burn core powers both native execution (development, validation, benchmarking) and browser WASM (WebGPU + CPU fallback).
3. **Content & Deployment Integration**:
   - **Web deployment (`mediocremaker.org`)**: Embed/integrate as a static bundle (Vite + TS + WASM), with model weights hosted in external storage (Hugging Face Hub / R2, etc.) to keep the site lightweight.
   - **Video content (Mediocre Maker YouTube)**: Share model comparisons, Rust/Burn porting, Q4/Q8 quantization and WebGPU optimization work, and live demo results.

## 2. Model Candidates and License Policy

Rather than training a single model from scratch or relying on restrictive checkpoints, `voice-clone` finalizes a **permissive Core 3-Model Roster (Apache 2.0 / MIT)** covering ultra-lightweight CPU streaming, high-quality WebGPU synthesis, and zero-shot / 1-minute few-shot fine-tuning, while strictly separating secondary references and license-restricted local benchmarks under a two-tier license policy:

### 2.1 Finalized Core 3-Model Roster (Permissive Open-License — Apache 2.0 / MIT)

1. **`M5-TTS-50M-VoiceClone` — Ultra-Lightweight Browser CPU / Mobile / Low-Spec Streaming Tier**
   - **Upstream & License**: Apache 2.0 ([`ASLP-lab/M5-TTS-50M-VoiceClone`](https://huggingface.co/ASLP-lab/M5-TTS-50M-VoiceClone) + [`ASLP-lab/M5-TTS-Audio-Tokenizer`](https://huggingface.co/ASLP-lab/M5-TTS-Audio-Tokenizer); code [`ASLP-lab/M5-TTS`](https://github.com/ASLP-lab/M5-TTS)).
   - **Architecture & Footprint**: `50M` non-embedding LM (`30M` Llama temporal backbone + `20M` local multi-token prediction [MTP] decoder; `285.8 MiB` / `299.7 MB` BF16 `model.safetensors` [`299,714,216` bytes, `149.9M` total params including the `129,992`-token multilingual BPE embedding table, plus `16.7 MiB` `tokenizer.json`]) paired with the shared 12Hz (`12.5` frames/s, 16-codebook, 24 kHz) audio tokenizer (`650.7 MiB` / `682.3 MB` FP32 upstream `model.safetensors`, `~325.3 MiB` once downcast to FP16/BF16).
   - **Capabilities & Role**: 6 languages including Korean (Chinese, English, German, French, Japanese, Korean, plus Cantonese and Sichuanese dialects) with reference-based zero-shot voice cloning and stateful causal CPU streaming (upstream reports 4-core CPU streaming RTF `0.653` and `225 ms` warm first-chunk latency).

2. **`Qwen3-TTS-12Hz-0.6B-Base` — High-Quality Single-Backbone Browser WebGPU Tier**
   - **Upstream & License**: Apache 2.0 ([`Qwen/Qwen3-TTS-12Hz-0.6B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) + [`Qwen/Qwen3-TTS-Tokenizer-12Hz`](https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz); code [`QwenLM/Qwen3-TTS`](https://github.com/QwenLM/Qwen3-TTS)).
   - **Architecture & Footprint**: `0.6B` talker + 5-layer code predictor + speaker encoder (`1,744.6 MiB` / `1,829.3 MB` BF16 LM `model.safetensors` [`1,829,344,272` bytes, `914.6M` total params including text embeddings]) paired with the 12Hz (`12.5` Hz, 16-codebook, 24 kHz) non-DiT causal ConvNet audio tokenizer (`650.7 MiB` / `682.3 MB` FP32 `speech_tokenizer/model.safetensors`) — **`2,395.3 MiB` (`~2.34 GiB` binary / `~2.51 GB` decimal) combined upstream checkpoints** (`~2,069.9 MiB` / `~2.02 GiB` after FP32 → FP16/BF16 codec downcasting, prior to Q4/Q8 quantization).
   - **Capabilities & Role**: 10 languages including Korean, 3-second zero-shot cloning (x-vector speaker encoder + ICL reference audio/transcript), lightweight non-DiT 12.5 Hz causal ConvNet decoder, and proven Q4 browser WebGPU execution feasibility.
   - **Verified Byte-Identical Shared 12Hz Audio Tokenizer (`M5-TTS` ↔ `Qwen3-TTS`)**:
     - Live Hugging Face LFS metadata verification confirms that all three Apache 2.0 12Hz codec weight files are **100% byte-identical**:
       - `ASLP-lab/M5-TTS-Audio-Tokenizer/model.safetensors`
       - `Qwen/Qwen3-TTS-Tokenizer-12Hz/model.safetensors`
       - `Qwen/Qwen3-TTS-12Hz-0.6B-Base/speech_tokenizer/model.safetensors`
     - **Verified size & full SHA-256**: **`682,293,092` bytes (`650.69 MiB` / `~650.7 MiB` binary, `682.29 MB` decimal; 496 FP32 tensors, `170.6M` params)**, SHA-256 `836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258`.
     - **Companion config comparison**: All three companion JSON configuration files (`config.json` [`2,336` bytes, SHA-256 `ee65bb901c876664ab8707c487157aa1a6ee57c65969b28fb5ec9dc211e68167`, `Qwen3TTSTokenizerV2Model`, 24 kHz, 12.5 Hz, 16 active RVQ quantizers], `configuration.json` [`76` bytes, SHA-256 `6bc26d64eb5024b4d1dab5a52371958b429256d6c9d59787f1f5294a54e0cebd`], and `preprocessor_config.json` [`234` bytes, SHA-256 `fcb3805e597e786d4067706e602f6688524640f8d3396790e2e09b5942fcbdfb`]) are **also 100% byte-identical** across all three locations, and both `M5-TTS-50M-VoiceClone` (`use_codebooks: 16`) and `Qwen3-TTS-12Hz-0.6B-Base` (`num_code_groups: 16`) consume the exact same 16 codebooks.
     - **Architecture & UX payoff**: Port, downcast/quantize, Golden-test, host externally, and browser-cache (Cache API / IndexedDB) the 12Hz codec **once** inside `voice-core`, so toggling **Fast / CPU (`M5-TTS-50M`) ↔ Quality / WebGPU (`Qwen3-TTS-0.6B`)** reuses the cached codec with **zero re-download**.

3. **`GPT-SoVITS` — Multi-Stage Browser Port (`v2Pro` / `v2ProPlus`) & Few-Shot Quality-Ceiling Benchmark (`v4` / `v5`)**
   - **Upstream & License**: MIT code ([`bilibili/GPT-SoVITS`](https://github.com/bilibili/GPT-SoVITS)) and MIT checkpoints ([`lj1995/GPT-SoVITS`](https://huggingface.co/lj1995/GPT-SoVITS)); 5 languages including Korean cross-lingual cloning (Korean, English, Japanese, Cantonese, and Chinese), uniquely supporting **both 5-second zero-shot cloning and 1-minute few-shot fine-tuning**.
   - **Permissive upstream sub-models** (FP16 checkpoint sizes in `lj1995/GPT-SoVITS`, shown in binary MiB with decimal MB in parentheses): `TencentGameMate/chinese-hubert-base` (MIT, `180.1 MiB` / `188.8 MB` FP16; `360.1 MiB` FP32 upstream), `iic/speech_eres2netv2w24s4ep4_sv_zh-cn_16k-common` (Apache 2.0, `102.5 MiB` / `107.5 MB` FP16 `sv/pretrained_eres2netv2w24s4ep4.ckpt`; `204.7 MiB` FP32 upstream, used by `v2Pro`/`v2ProPlus`), and `hfl/chinese-roberta-wwm-ext-large` (Apache 2.0, `621.1 MiB` / `651.2 MB` FP16, used only by the Chinese text frontend and omitted for non-Chinese inference because `TextPreprocessor.get_bert_inf()` already substitutes zero tensors for Korean/English text).
   - **`v2Pro` / `v2ProPlus` — Finalized 3rd Rust + Burn Browser-Porting Target (`~585.5–621.6 MiB` / `~614–652 MB` FP16 non-ZH inference core)**:
     - Roughly **1/4 (`0.24x–0.26x`)** the upstream checkpoint footprint of `Qwen3-TTS-12Hz-0.6B-Base`'s `2,395.3 MiB` (`~2.34 GiB` / `~2.51 GB`) combined LM + 12Hz codec, pairing `CN-HuBERT` (`180.1 MiB`) + `ERes2NetV2` (`102.5 MiB`) + `T2S GPT` `s1v3.ckpt` (`148.1 MiB` / `155.3 MB`) + `SoVITS VITS` (`v2Pro/s2Gv2Pro.pth` `154.8 MiB` / `162.3 MB` or `v2Pro/s2Gv2ProPlus.pth` `190.9 MiB` / `200.1 MB`). Upstream reports `v2ProPlus` inference RTF of **`0.014` (RTX 4090)**, **`0.028` (RTX 4060 Ti)**, and **`0.526` (Apple M4 CPU)**.
     - **Clean-room MIT pure-Rust Korean G2P (`crates/voice-ko-g2p/`)**: Replaces the stock Python Korean frontend (`g2pk2`, `jamo`, `python-mecab-ko` + `python-mecab-ko-dic`, GPLv3+ `eunjeon` on Windows, and Wiktionary-derived `ko-pron`) with a lightweight pure-Rust WASM crate mapping Korean text directly to `symbols2` phoneme tokens (diff-tested against Python `g2pk2`). This eliminates third-party license and Python/MeCab WASM blockers at the source while enabling future browser loading of locally fine-tuned 1-minute custom `v2ProPlus` checkpoints.
   - **`v4` / `v5` — Local Desktop & Offline Narration Quality-Ceiling Benchmark (`~1.09 GiB` / `~1,114–1,117 MiB` / `~1.17 GB` FP16 non-ZH core)**:
     - Pairs `s1v3.ckpt` (`148.1 MiB`), CFM/DiT acoustic generator (`gsv-v4-pretrained/s2Gv4.pth` `733.4 MiB` / `769.0 MB` or `gsv-v5-pretrained/s2Gv5turbo.pth` / `s2Gv5dev.pth` `730.9 MiB` / `766.4 MB`), dedicated 48 kHz `vocoder.pth` (`55.1 MiB` / `57.8 MB`), and `chinese-hubert-base` (`180.1 MiB`). Retained as the local desktop and offline narration **5-second zero-shot vs. 1-minute few-shot fine-tuning** quality-ceiling benchmark (`v4` delivers native 48 kHz audio without `v3`'s 24 kHz non-integer upsampling artifacts; `v5` substantially improves zero-shot voice similarity without SoVITS fine-tuning, reduces high-frequency spectral mirroring/aliasing, and adds `cuda_graph` / `flash_attention` acceleration).

### 2.2 Secondary Reference & Optional Local Comparisons (Two-Tier License Policy)

- **Permissive Secondary References (Apache 2.0 / MIT — Optional Local Comparisons, Outside Core Browser Porting Roster)**
  - **`Fun-CosyVoice3-0.5B`** (Apache 2.0, `0.5B`, 9 languages including Korean): Low-latency bidirectional streaming with style and pronunciation control; optional local benchmark comparison.
  - **`Chatterbox Multilingual V3`** (MIT, `0.5B`, Korean supported): High speaker similarity and emotion intensity control; optional local benchmark comparison.
  - **`VoxCPM2`** (Apache 2.0, `2B`, 30 languages including Korean): 48 kHz high-quality tokenizer-free model; too heavy for browser execution, retained as an optional local high-quality baseline and comparison demo.
  - **`VoxMel` (`0.3B` / `0.6B`)** (Apache 2.0, English & Chinese only): Excluded from Korean synthesis due to lack of Korean support; kept for architectural reference (Haar wavelet Mel) and optional English comparisons.
- **Restricted-License Local Comparison / Offline Video Demo Only (Never Deployed to Web)**
  - **`Supertonic 3`** (`~66–99M`, Korean supported, Open RAIL-M weights): Ultra-fast on-device performance reference. Excluded from web deployment under the two-tier license policy unless redistribution and usage restriction terms are cleared; local outputs are used strictly for offline comparison and benchmark video demos.
  - The same rule applies to any non-commercial (NC) or redistribution-restricted models.

| Roster Tier | Model | License | Upstream Footprint / Params | Korean & Cloning Mode | Finalized Role |
| --- | --- | --- | --- | --- | --- |
| **Core #1 (Web CPU)** | `M5-TTS-50M-VoiceClone` | Apache 2.0 | `50M` LM (`285.8 MiB` BF16) + shared 12Hz codec (`650.7 MiB` FP32) | Korean (6 langs + dialects); zero-shot CPU streaming | Ultra-lightweight browser CPU / mobile / low-spec tier (shares cached 12Hz codec) |
| **Core #2 (WebGPU)** | `Qwen3-TTS-12Hz-0.6B-Base` | Apache 2.0 | `0.6B` LM (`1,744.6 MiB` BF16) + shared 12Hz codec (`650.7 MiB` FP32; `2,395.3 MiB` / `~2.34 GiB` / `~2.51 GB` combined) | Korean (10 langs); 3s zero-shot (x-vector + ICL) | High-quality single-backbone browser WebGPU tier (shares cached 12Hz codec) |
| **Core #3 (Web Multi-Stage / Few-Shot)** | `GPT-SoVITS` (`v2Pro` / `v2ProPlus`) | MIT (+ Apache 2.0 SV) | `~585.5–621.6 MiB` (`~614–652 MB`) FP16 non-ZH 4-module core | Korean (5 langs, cross-lingual); 5s zero-shot + 1m few-shot | 3rd Rust + Burn browser port + clean-room `voice-ko-g2p` + custom 1m checkpoint support |
| **Core #3 (Local Ceiling)** | `GPT-SoVITS` (`v4` / `v5`) | MIT | `~1.09 GiB` (`~1,114–1,117 MiB` / `~1.17 GB`) FP16 non-ZH core | Korean (5 langs, cross-lingual); 5s zero-shot + 1m few-shot, 48 kHz | Local desktop & offline narration 5s zero-shot vs. 1m few-shot quality-ceiling benchmark |
| Secondary (Permissive) | `Fun-CosyVoice3-0.5B` | Apache 2.0 | `0.5B` | Korean (9 langs); bidirectional streaming | Optional local comparison reference |
| Secondary (Permissive) | `Chatterbox Multilingual V3` | MIT | `0.5B` | Korean; zero-shot with emotion control | Optional local comparison reference |
| Secondary (Permissive) | `VoxCPM2` | Apache 2.0 | `2B` | Korean (30 langs); 48 kHz tokenizer-free | Optional local high-quality baseline & video demo |
| Secondary (Permissive) | `VoxMel` (`0.3B` / `0.6B`) | Apache 2.0 | `0.3B` / `0.6B` | No Korean (EN/ZH only) | Architecture reference & optional English comparison |
| Secondary (Restricted) | `Supertonic 3` | Open RAIL-M weights | `~66–99M` | Korean; ultra-fast on-device | Local comparison / offline video demo only |

## 3. Architecture (Model-Pluggable Rust + Burn Workspace)

- **Core engineering rationale**: Rather than training multi-speaker Korean zero-shot TTS weights from scratch (which requires thousands of hours of studio/multilingual speech corpora and heavy multi-GPU training), `voice-clone` **reuses permissive Apache 2.0 / MIT pretrained weights** (`M5-TTS-50M`, `Qwen3-TTS-0.6B`, and `GPT-SoVITS`) and **builds the inference runtime, clean-room Korean G2P (`voice-ko-g2p`), Q4/Q8 quantization, deduplicated codec caching, and WASM/WebGPU layers cleanly in Rust + Burn**.

During implementation, the following workspace structure will be created under `tools/voice-clone/`:

```text
tools/voice-clone/
├── crates/
│   ├── voice-core/     # Shared traits (VoiceCloner/TtsEngine), DSP/Mel, shared 12Hz audio codec, Burn (0.22) models (M5-TTS, Qwen3-TTS, GPT-SoVITS v2ProPlus)
│   ├── voice-ko-g2p/   # Clean-room MIT pure-Rust Korean G2P WASM crate -> GPT-SoVITS symbols2 mapping (diff-tested vs. Python g2pk2)
│   ├── voice-cli/      # Native execution, FP16/Q8/Q4 weight conversion, g2pk2 diff runner, and Python reference (Golden test) comparison
│   └── voice-wasm/     # wasm-bindgen + Web Worker inference bridge for Burn WebGPU/CPU and voice-ko-g2p
├── scripts/            # Python baseline benchmarks, g2pk2 diff corpus generator, weight conversion/verification scripts (uv)
└── web/                # Static web demo (Vite + TypeScript: prompt recording, 3-model tier switcher, synthesis, WebGPU/CPU status & RTF)
```

- **Shared 12Hz audio codec inside `voice-core`**: Implements `Qwen3TTSTokenizerV2Model` (24 kHz, 12.5 Hz frame rate, 16 RVQ codebooks) once as a reusable module consumed by both `M5-TTS-50M-VoiceClone` and `Qwen3-TTS-12Hz-0.6B-Base`.
- **Dual backends**: Built on `burn 0.22` with `burn-wgpu` (native GPU and browser WebGPU) as the primary accelerated backend and a Burn CPU backend (e.g., `burn-ndarray`) for CPU streaming (`M5-TTS-50M`) and fallback in environments without WebGPU.
- **Model abstraction**: Keep `SpeakerPrompt` extraction (recorded audio + optional prompt transcript) and `synthesize(text, prompt)` model-agnostic across all three models, with an optional weight-loader hook for user-supplied 1-minute fine-tuned `GPT-SoVITS v2ProPlus` checkpoints.

## 4. Key Web Optimization Strategies

1. **Shared 12Hz Codec Single-Download Browser Caching**: Because `M5-TTS-50M-VoiceClone` and `Qwen3-TTS-12Hz-0.6B-Base` share the exact same 12Hz audio tokenizer (`SHA-256: 836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258`), the converted/quantized codec artifact is hosted once and stored under a single deduplicated Cache API / IndexedDB key — enabling instant **Fast / CPU (`M5-TTS-50M`) ↔ Quality / WebGPU (`Qwen3-TTS-0.6B`)** toggling with **zero codec re-download**.
2. **Lightweight Pure-Rust WASM Korean G2P (`voice-ko-g2p`)**: A clean-room MIT pure-Rust Korean G2P crate converts Hangul text directly into `GPT-SoVITS` `symbols2` phoneme sequences and is diff-tested against Python `g2pk2`, eliminating GPLv3+ `eunjeon`, Wiktionary-derived `ko-pron` bundling concerns, and Python/MeCab C++ dictionary WASM blockers at the source.
3. **Quantization (Q4 / Q8), FP32 Codec Downcasting & Frontend Pruning**: Downcast the shared 12Hz codec from upstream FP32 (`650.7 MiB`) and apply Q4/Q8 quantization across `M5-TTS-50M`, `Qwen3-TTS-0.6B`, and `GPT-SoVITS v2ProPlus` to stay within WASM32 linear memory and browser WebGPU buffer limits, while omitting Chinese-only `hfl/chinese-roberta-wwm-ext-large` (`621.1 MiB` FP16) completely in the Rust/WASM `GPT-SoVITS v2ProPlus` pipeline.
4. **Chunked Streaming Download + Web Worker Isolation**: Stream model shards with progress reporting into Cache API / IndexedDB and run all weight initialization, G2P, and Burn inference inside a dedicated Web Worker so the main UI thread never freezes while reporting active backend, RTF, and memory metrics.
5. **Staged Voice Cloning & Custom Few-Shot Checkpoint Hook**:
   - Stage 1: Ship zero-shot browser E2E synthesis across the 3-model roster (`M5-TTS-50M` reference tokens, `Qwen3-TTS-0.6B` x-vector + ICL, and `GPT-SoVITS v2ProPlus` 4-module zero-shot).
   - Stage 2: Expose a local-file loader in `web/` allowing users to load their own locally fine-tuned 1-minute `GPT-SoVITS v2ProPlus` custom checkpoints directly in the browser.
6. **Numerical Equivalence Verification (Golden Tests)**: Compare stage-by-stage tensors (shared 12Hz codec encode/decode codes and waveforms, `voice-ko-g2p` vs. `g2pk2` phoneme outputs, LM/T2S logits, and VITS/vocoder waveforms) against official Python reference implementations during native bring-up and quantization.
