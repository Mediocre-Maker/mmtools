# voice-clone Roadmap

Progress is driven by fast validation and measurable milestones centered on the finalized permissive **Core 3-Model Roster** (`M5-TTS-50M-VoiceClone`, `Qwen3-TTS-12Hz-0.6B-Base`, and `GPT-SoVITS v2ProPlus`, plus local `GPT-SoVITS v4`/`v5` few-shot quality-ceiling benchmarks).

## M0. Local Baseline Benchmarks & Reference Fixture Generation
- [ ] Prepare shared Korean/English 3–10s reading prompt fixtures, a 1-minute reference narration fixture (for `GPT-SoVITS` 5-second zero-shot vs. 1-minute few-shot fine-tuning evaluation), and a target evaluation sentence suite
- [ ] Benchmark the finalized Core 3-Model Roster in a local Python (`uv`) environment — `M5-TTS-50M-VoiceClone` (CPU streaming), `Qwen3-TTS-12Hz-0.6B-Base` (GPU quality), and `GPT-SoVITS` (`v2ProPlus` zero-shot/few-shot plus `v4`/`v5` 1-minute few-shot quality ceiling) — alongside optional secondary reference comparisons (`Fun-CosyVoice3-0.5B`, `Chatterbox Multilingual V3`, `VoxCPM2`, `Supertonic 3`) as needed
- [ ] Build a Python `g2pk2` Korean pronunciation and `GPT-SoVITS` `symbols2` reference diff corpus spanning hundreds of Korean sentences (covering liaison, nasalization, palatalization, tensification, and aspiration rules) to verify `voice-ko-g2p`
- [ ] Verify load-time omission of `hfl/chinese-roberta-wwm-ext-large` during Korean/English-only `GPT-SoVITS v2ProPlus` inference in Python (`uv`) with zero audio regression
- [ ] Export Golden Test fixtures: reference inputs, shared 12Hz audio codec encode/decode tensors (`M5-TTS-50M` & `Qwen3-TTS-0.6B`), `GPT-SoVITS v2ProPlus` 4-module intermediate tensors (`CN-HuBERT`, `ERes2NetV2`, `T2S GPT`, `SoVITS VITS`), and reference output WAVs

## M1. Rust/Burn Workspace Scaffolding & Native Inference Bring-up
- [ ] Scaffold the `tools/voice-clone` Cargo workspace (`voice-core`, `voice-ko-g2p`, `voice-cli`, `voice-wasm`) targeting `burn 0.22` (`burn-wgpu` + CPU fallback)
- [ ] Implement the clean-room MIT pure-Rust Korean G2P crate (`crates/voice-ko-g2p/`) with `symbols2` mapping and automated diff tests against the M0 Python `g2pk2` reference corpus
- [ ] Bring up the shared 12Hz audio codec (`Qwen3TTSTokenizerV2Model`) once inside `voice-core`, passing Golden Test encode/decode equivalence checks
- [ ] Bring up native Burn inference (`burn-wgpu` / CPU) and weight conversion for `M5-TTS-50M-VoiceClone` and `Qwen3-TTS-12Hz-0.6B-Base` atop the shared 12Hz codec, verifying Golden Test equivalence and native RTF
- [ ] Bring up native Burn inference for the 4-module `GPT-SoVITS v2ProPlus` pipeline (`CN-HuBERT` + `ERes2NetV2` + `T2S GPT` + `SoVITS VITS`) paired with `voice-ko-g2p`, verifying Golden Test equivalence and native RTF

## M2. Quantization, Shared Codec Caching & WASM Optimization
- [ ] Build `voice-wasm` (integrating `voice-core` and `voice-ko-g2p`) for `wasm32-unknown-unknown` via `wasm-pack`
- [ ] Downcast the shared 12Hz codec from upstream FP32 and apply Q4/Q8 quantization across `M5-TTS-50M`, `Qwen3-TTS-0.6B`, and `GPT-SoVITS v2ProPlus` to fit WASM32 linear memory and browser WebGPU buffer limits
- [ ] Implement chunked weight streaming and single-copy Cache API / IndexedDB deduplication for the shared 12Hz codec so toggling `M5-TTS-50M` (Fast / CPU) ↔ `Qwen3-TTS-0.6B` (Quality / WebGPU) requires zero codec re-download
- [ ] Benchmark browser WebGPU and CPU fallback execution across all 3 ported models, measuring peak memory, first-chunk latency, and RTF

## M3. Browser Web Demo (`web/`) Completion
- [ ] Build prompt display and microphone recording controls (Web Audio API resampling, silence trimming, and waveform preview)
- [ ] Implement Web Worker model loading progress, active backend telemetry (WebGPU/CPU), instant tier switching (`M5-TTS-50M` CPU ↔ `Qwen3-TTS-0.6B` WebGPU ↔ `GPT-SoVITS v2ProPlus` WASM), text synthesis, playback, and WAV export
- [ ] Add an optional browser file-loader hook for locally fine-tuned 1-minute custom `GPT-SoVITS v2ProPlus` checkpoints and verify end-to-end record → clone → synthesize flows across desktop browsers

## M4. Web Publishing (`mediocremaker.org`) & Video Showcase
- [ ] Publish quantized weights to external storage (deduplicating the shared 12Hz audio codec into a single hosted artifact) and embed the static web demo on `mediocremaker.org`
- [ ] Produce the web and YouTube showcase covering all 3 browser-ported models (`M5-TTS-50M`, `Qwen3-TTS-0.6B`, `GPT-SoVITS v2ProPlus`), the local desktop / offline narration `GPT-SoVITS v4`/`v5` 5-second zero-shot vs. 1-minute few-shot quality-ceiling comparison, and the Rust + Burn + `voice-ko-g2p` optimization story
