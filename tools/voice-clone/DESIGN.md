# voice-clone Design Draft

A tool and in-browser web demo (WebGPU / CPU fallback) that records a user reading a short prompt, clones their voice with a Zero-shot TTS model, and synthesizes arbitrary target sentences directly in the browser.

## 1. Goals and Delivery Flow

1. **Record → Clone → Synthesize**: The user reads and records a short Korean or English prompt in the browser; that audio serves as the reference for Zero-shot TTS synthesis of arbitrary text.
2. **Maximum Optimization with Rust + Burn (`burn.dev`)**: A single Rust/Burn core powers both native execution (development, validation, benchmarking) and browser WASM (WebGPU + CPU fallback).
3. **Content & Deployment Integration**:
   - **Web deployment (`mediocremaker.org`)**: Embed/integrate as a static bundle (Vite + TS + WASM), with model weights hosted in external storage (HF Hub / R2, etc.) to keep the site lightweight.
   - **Video content (Mediocre Maker YouTube)**: Share model comparisons, Rust/Burn porting, Q4/Q8 quantization and WebGPU optimization work, and live demo results.

## 2. Model Candidates and License Policy

Rather than locking into a single model, multiple Zero-shot TTS models will be benchmarked and compared, with usage scope strictly separated by license:

- **Web Deployment Candidates (Permissive Open-License Models — Apache 2.0 / MIT)**
  - **`Qwen3-TTS-12Hz-0.6B-Base`** (Apache 2.0, 0.6B, 10 languages including Korean): 3-second zero-shot cloning (x-vector + ICL), lightweight non-DiT 12.5 Hz ConvNet decoder, existing Q4 browser WebGPU execution examples. **Primary first-tier candidate.**
  - **`M5-TTS` (`M5-TTS-50M-VoiceClone`)** (Apache 2.0, ~50M, Korean supported): Ultra-lightweight real-time CPU streaming focus. **Key candidate for browser CPU / low-spec devices.**
  - **`Fun-CosyVoice3-0.5B`** (Apache 2.0, 0.5B, 9 languages including Korean): Low-latency bidirectional streaming with style and pronunciation control.
  - **`Chatterbox Multilingual V3`** (MIT, 0.5B, Korean supported): High speaker similarity and emotion intensity control.
  - **`GPT-SoVITS`** ([`bilibili/GPT-SoVITS`](https://github.com/bilibili/GPT-SoVITS) MIT code; Hugging Face [`lj1995/GPT-SoVITS`](https://huggingface.co/lj1995/GPT-SoVITS) MIT checkpoints; 5 languages with cross-lingual cloning — Korean, English, Japanese, Cantonese, and Chinese): Uniquely supports **both 5-second zero-shot cloning and 1-minute few-shot fine-tuning**.
    - **Permissive upstream sub-models** (sizes shown for the FP16 checkpoints bundled in `lj1995/GPT-SoVITS`, in binary MiB as displayed on Hugging Face, with decimal MB in parentheses): `TencentGameMate/chinese-hubert-base` (MIT, `180.1 MiB` / `188.8 MB` FP16; `360.1 MiB` FP32 upstream), `iic/speech_eres2netv2w24s4ep4_sv_zh-cn_16k-common` (Apache 2.0, `102.5 MiB` / `107.5 MB` FP16 `sv/pretrained_eres2netv2w24s4ep4.ckpt`; `204.7 MiB` FP32 upstream, used by `v2Pro`/`v2ProPlus`), `hfl/chinese-roberta-wwm-ext-large` (Apache 2.0, `621.1 MiB` / `651.2 MB` FP16; `1,246.0 MiB` FP32 upstream, used only by the Chinese text frontend), and `NVIDIA/BigVGAN` (`nvidia/bigvgan_v2_24khz_100band_256x`, MIT, `429.2 MiB` / `450.1 MB`, used by `v3`).
    - **`v2Pro` / `v2ProPlus` (fast / lower-footprint tier — `~585.5–621.6 MiB` / `~614–652 MB` FP16 non-ZH inference core)**: Pairs T2S GPT `s1v3.ckpt` (`148.1 MiB` / `155.3 MB`) with `v2Pro/s2Gv2Pro.pth` (`154.8 MiB` / `162.3 MB`) or `v2Pro/s2Gv2ProPlus.pth` (`190.9 MiB` / `200.1 MB`), `chinese-hubert-base` (`180.1 MiB`), and `sv/pretrained_eres2netv2w24s4ep4.ckpt` (`102.5 MiB`). Upstream reports `v2ProPlus` inference RTF of **`0.014` (RTX 4090)**, **`0.028` (RTX 4060 Ti)**, and **`0.526` (Apple M4 CPU)**, alongside upstream `onnx_export.py` and a growing community ONNX export and Rust ONNX Runtime (`ort`) inference ecosystem.
    - **`v4` / `v5` (high-similarity / native 48 kHz local tier — `~1.09 GiB` / `~1,114–1,117 MiB` / `~1.17 GB` FP16 non-ZH inference core)**: Pairs `s1v3.ckpt` (`148.1 MiB`) with CFM/DiT acoustic generator `gsv-v4-pretrained/s2Gv4.pth` (`733.4 MiB` / `769.0 MB`) or `gsv-v5-pretrained/s2Gv5turbo.pth` / `s2Gv5dev.pth` (`730.9 MiB` / `766.4 MB`), dedicated 48 kHz `vocoder.pth` (`55.1 MiB` / `57.8 MB`), and `chinese-hubert-base` (`180.1 MiB`). `v4` outputs **native 48 kHz** audio (eliminating `v3`'s 24 kHz non-integer upsampling artifacts), while `v5` substantially improves **zero-shot voice similarity without SoVITS fine-tuning**, updates the vocoder to reduce **high-frequency spectral mirroring and aliasing**, and adds **`cuda_graph` / `flash_attention`** inference acceleration.
    - **Multi-stage pipeline & Korean G2P porting trade-off**: Unlike single-backbone candidates (`Qwen3-TTS-12Hz-0.6B-Base`, `M5-TTS-50M-VoiceClone`), `GPT-SoVITS` runs a multi-stage pipeline (`G2P -> CN-HuBERT -> T2S GPT -> SoVITS (+ ERes2NetV2 SV in v2Pro/v2ProPlus, or CFM/DiT in v4/v5) -> Vocoder`), expanding the Rust/Burn porting, quantization, and stage-wise validation surface. Its Korean frontend (`GPT_SoVITS/text/korean.py`) also depends on Python and MeCab packages (`g2pk2` [Apache 2.0], `jamo` [Apache 2.0], `ko-pron` [MIT metadata on PyPI, ported from Wiktionary `Module:ko-pron`], and MeCab via `python-mecab-ko` [BSD-3-Clause] + `python-mecab-ko-dic` [Apache 2.0] on POSIX or `eunjeon` [GPLv3+] on Windows), requiring a pure-Rust/WASM permissive Korean G2P replacement for any browser Burn port.
    - **M0 evaluation role & redistribution audit**: Evaluated in M0 both as a **permissive web candidate (`v2Pro`/`v2ProPlus`)**—measuring Q4 quantized footprint, load-time omission of `hfl/chinese-roberta-wwm-ext-large` for Korean/English-only inference (since `TextPreprocessor.get_bert_inf()` already substitutes zero tensors for non-Chinese text, though stock startup still loads RoBERTa), and multi-stage Burn + pure-Rust G2P porting cost—and as the **primary 5-second zero-shot vs. 1-minute few-shot fine-tuning quality-ceiling benchmark (`v2ProPlus`/`v4`/`v5`)** for local desktop evaluation and offline video-narration comparisons. M0 must also verify Korean G2P dependency redistribution terms (`g2pk2`/MeCab/dictionary chain, excluding GPLv3+ `eunjeon` and auditing Wiktionary-derived `ko-pron` data) before any browser distribution.
  - **`VoxCPM2`** (Apache 2.0, 2B, 30 languages including Korean): 48 kHz high-quality tokenizer-free model. Too heavy for browsers, but useful as a local high-quality baseline and video comparison demo.
  - **`VoxMel` (`0.3B`/`0.6B`)** (Apache 2.0, English & Chinese only): Excluded from the Korean primary track due to lack of Korean support, but kept for architectural reference (Haar wavelet Mel) and English comparisons.
- **Local Comparison / Video Demo Only (License Restrictions or Additional Terms Requiring Review)**
  - **`Supertonic 3`** (~66–99M, Korean supported, Open RAIL-M weights): Ultra-fast on-device performance reference. Excluded from web deployment until redistribution and usage restriction terms are verified; if restricted, local outputs are used strictly for video comparison demos.
  - The same rule applies to any other non-commercial (NC) or redistribution-restricted models.

| Candidate | License | Footprint / Params | Korean & Cloning Mode | Target Scope & M0 Role |
| --- | --- | --- | --- | --- |
| `Qwen3-TTS-12Hz-0.6B-Base` | Apache 2.0 | `0.6B` | Korean (10 langs); 3s zero-shot (x-vector + ICL) | Primary first-tier web candidate (WebGPU) |
| `M5-TTS-50M-VoiceClone` | Apache 2.0 | `~50M` | Korean; real-time CPU zero-shot streaming | Key web CPU / low-spec candidate |
| `Fun-CosyVoice3-0.5B` | Apache 2.0 | `0.5B` | Korean (9 langs); bidirectional streaming | Web deployment candidate benchmark |
| `Chatterbox Multilingual V3` | MIT | `0.5B` | Korean; zero-shot with emotion control | Web deployment candidate benchmark |
| `GPT-SoVITS` (`v2Pro` / `v2ProPlus`) | MIT (+ Apache 2.0 SV) | `~585.5–621.6 MiB` (`~614–652 MB`) FP16 non-ZH core | Korean (5 langs, cross-lingual); 5s zero-shot + 1m few-shot | M0 permissive web candidate (Q4, RoBERTa omission, multi-stage Burn/G2P cost) & few-shot benchmark |
| `GPT-SoVITS` (`v4` / `v5`) | MIT | `~1.09 GiB` (`~1.17 GB`) FP16 non-ZH core | Korean (5 langs, cross-lingual); 5s zero-shot + 1m few-shot, 48 kHz | Primary local desktop & offline video-narration quality-ceiling benchmark |
| `VoxCPM2` | Apache 2.0 | `2B` | Korean (30 langs); 48 kHz tokenizer-free | Local high-quality baseline & video demo |
| `VoxMel` (`0.3B` / `0.6B`) | Apache 2.0 | `0.3B` / `0.6B` | No Korean (EN/ZH only) | Architecture reference & English comparison |
| `Supertonic 3` | Open RAIL-M weights | `~66–99M` | Korean; ultra-fast on-device | Local comparison / video demo only (review terms) |

## 3. Architecture (Model-Pluggable Rust + Burn Workspace)

During implementation, the following workspace structure will be created under `tools/voice-clone/`:

```text
tools/voice-clone/
├── crates/
│   ├── voice-core/   # Shared traits (VoiceCloner/TtsEngine), audio DSP/Mel, Burn (0.22) model implementations
│   ├── voice-cli/    # Native execution, weight conversion/quantization, Python reference (Golden test) comparison
│   └── voice-wasm/   # wasm-bindgen + Web Worker inference bridge for Burn WebGPU/CPU
├── scripts/          # Python baseline benchmarks, weight conversion/verification scripts (uv)
└── web/              # Static web demo (Vite + TypeScript: prompt recording, synthesis, WebGPU/CPU status & RTF)
```

- **Dual backends**: Built on `burn 0.22` with `burn-wgpu` (native GPU and browser WebGPU) as the default and a Burn CPU backend (e.g., `burn-ndarray`) as fallback for environments without WebGPU.
- **Model abstraction**: Keep `SpeakerPrompt` extraction (recorded audio + optional prompt transcript) and `synthesize(text, prompt)` model-agnostic so additional models can be plugged in and compared easily after the initial model implementation.

## 4. Key Web Optimization Strategies

1. **Quantization (Q4 / Q8) and Memory Budgeting**: Quantize weights to stay within WASM32 linear memory limits and browser WebGPU buffer limits, while minimizing KV-cache and intermediate tensor memory during inference. For multi-component candidates such as `GPT-SoVITS` (`v2Pro`/`v2ProPlus`), M0 also verifies load-time pruning of unused language frontends (omitting `hfl/chinese-roberta-wwm-ext-large` for Korean/English-only inference) and permissive G2P replacement/redistribution clearance (`g2pk2`/MeCab chain) prior to any browser packaging.
2. **Chunked Streaming Download + Browser Caching**: Fetch weights in chunks and cache them in the Cache API / IndexedDB for instant loads on repeat visits.
3. **Web Worker Isolation**: Run all model loading and inference inside a Web Worker to avoid freezing the main UI thread, reporting load progress, RTF (Real-Time Factor), and memory metrics.
4. **Staged Voice Cloning**:
   - Stage 1: Complete browser E2E first with lightweight speaker embeddings (e.g., x-vector / `speaker_encoder`).
   - Stage 2: Add ICL (In-Context Learning) using both reference audio and prompt transcript to improve timbre and prosody similarity.
5. **Numerical Equivalence Verification (Golden Tests)**: When porting each model, compare stage-by-stage tensors (features / embeddings / logits / waveforms) against the official Python reference implementation to catch bugs early.
