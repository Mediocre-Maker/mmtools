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
  - **`VoxCPM2`** (Apache 2.0, 2B, 30 languages including Korean): 48 kHz high-quality tokenizer-free model. Too heavy for browsers, but useful as a local high-quality baseline and video comparison demo.
  - **`VoxMel` (`0.3B`/`0.6B`)** (Apache 2.0, English & Chinese only): Excluded from the Korean primary track due to lack of Korean support, but kept for architectural reference (Haar wavelet Mel) and English comparisons.
- **Local Comparison / Video Demo Only (License Restrictions or Additional Terms Requiring Review)**
  - **`Supertonic 3`** (~66–99M, Korean supported, Open RAIL-M weights): Ultra-fast on-device performance reference. Excluded from web deployment until redistribution and usage restriction terms are verified; if restricted, local outputs are used strictly for video comparison demos.
  - The same rule applies to any other non-commercial (NC) or redistribution-restricted models.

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

1. **Quantization (Q4 / Q8) and Memory Budgeting**: Quantize weights to stay within WASM32 linear memory limits and browser WebGPU buffer limits, while minimizing KV-cache and intermediate tensor memory during inference.
2. **Chunked Streaming Download + Browser Caching**: Fetch weights in chunks and cache them in the Cache API / IndexedDB for instant loads on repeat visits.
3. **Web Worker Isolation**: Run all model loading and inference inside a Web Worker to avoid freezing the main UI thread, reporting load progress, RTF (Real-Time Factor), and memory metrics.
4. **Staged Voice Cloning**:
   - Stage 1: Complete browser E2E first with lightweight speaker embeddings (e.g., x-vector / `speaker_encoder`).
   - Stage 2: Add ICL (In-Context Learning) using both reference audio and prompt transcript to improve timbre and prosody similarity.
5. **Numerical Equivalence Verification (Golden Tests)**: When porting each model, compare stage-by-stage tensors (features / embeddings / logits / waveforms) against the official Python reference implementation to catch bugs early.
