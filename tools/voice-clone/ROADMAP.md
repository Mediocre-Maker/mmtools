# voice-clone Roadmap

Progress is driven by fast validation and measurable milestones rather than heavy upfront design.

## M0. Local Baseline Benchmarks & First Porting Target Selection
- [ ] Prepare a shared Korean/English reading prompt set (3–10 seconds), a 1-minute reference narration recording set (for the `GPT-SoVITS` 5-second zero-shot vs. 1-minute few-shot fine-tuning comparison), and an evaluation sentence set
- [ ] Re-verify Korean voice-cloning quality, speed, memory footprint, and original license terms in a local Python (`uv`) environment for candidate models (`Qwen3-TTS-12Hz-0.6B-Base`, `M5-TTS-50M-VoiceClone`, `Fun-CosyVoice3-0.5B`, `GPT-SoVITS` (`v2ProPlus` and `v4`/`v5`), and as needed `Chatterbox`, `VoxCPM2`, `Supertonic 3`)
- [ ] Run the `GPT-SoVITS` (`v2ProPlus` and `v4`/`v5`) local Python (`uv`) benchmark and audit, explicitly verifying: (a) Korean 5-second zero-shot vs. 1-minute few-shot fine-tuning quality ceiling for local desktop and offline video-narration comparisons, (b) non-ZH component footprint (whether `hfl/chinese-roberta-wwm-ext-large` can be omitted at load time for Korean/English-only inference, plus `v2Pro`/`v2ProPlus` Q4 footprint and multi-stage Burn + pure-Rust Korean G2P porting complexity), and (c) upstream sub-model and Korean G2P (`g2pk2`/MeCab, excluding GPLv3+ `eunjeon` and auditing `ko-pron`) redistribution licenses
- [ ] Finalize the primary web-deployment porting target (e.g., high-quality single-backbone `Qwen3-TTS-0.6B`, ultra-lightweight `M5-TTS-50M`, or multi-stage `GPT-SoVITS v2Pro`/`v2ProPlus`) and the model roster for local quality-ceiling and video comparison demos
- [ ] Generate reference inputs, intermediate tensors, and output WAV fixtures for Golden tests

## M1. Rust/Burn Workspace Scaffolding & Native Inference Bring-up
- [ ] Set up the `tools/voice-clone` Cargo workspace (`voice-core`, `voice-cli`, `voice-wasm`) with `burn 0.22` defaults
- [ ] Implement the weight conversion pipeline and native inference (`burn-wgpu` / CPU) for the primary target model
- [ ] Pass numerical and audio equivalence checks against the M0 Golden tests and measure native RTF

## M2. Quantization & WASM (WebGPU / CPU Fallback) Optimization
- [ ] Configure `wasm-pack` and get `voice-wasm` building for `wasm32-unknown-unknown`
- [ ] Apply Q4/Q8 quantization and implement chunked weight loading + browser caching (Cache API / IndexedDB)
- [ ] Verify both the WebGPU acceleration path and the CPU fallback path, measuring peak memory and RTF

## M3. Browser Web Demo (`web/`) Completion
- [ ] Prompt display + microphone recording (Web Audio API with resampling, trimming, and waveform preview)
- [ ] Web Worker-based model loading progress, active backend display (WebGPU/CPU), text input → speech synthesis, playback, and WAV download
- [ ] End-to-end record → clone → synthesize verification in real desktop browsers

## M4. Web Publishing (`mediocremaker.org`) & Video Content
- [ ] Hook up external weight hosting and integrate the page/embed into `mediocremaker.org`
- [ ] Prepare model comparison audio samples, WebGPU vs. CPU benchmarks, and the Rust/Burn optimization story for Mediocre Maker YouTube
