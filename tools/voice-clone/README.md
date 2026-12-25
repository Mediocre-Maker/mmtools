# voice-clone

Clean-room MIT Rust + Burn `0.22.1` workspace for zero-shot TTS voice cloning (`M5-TTS-50M-VoiceClone` and `Qwen3-TTS-12Hz-0.6B-Base` at 24 kHz atop the shared 12Hz audio tokenizer, plus `GPT-SoVITS v2ProPlus` at 32 kHz with pure-Rust MIT Korean/English G2P). See [DESIGN.md](./DESIGN.md) and [ROADMAP.md](./ROADMAP.md) for the full 3-model architecture and milestone plan.

## Workspace Layout

- `crates/voice-core/`: Shared inference core (`codec_12hz`, `ecapa_tdnn`, `m5_tts`, `qwen3_tts`, staged `gpt_sovits` / `gsv_*`, pure-Rust `quant`, content-addressed chunked `package` loader with optional stage partitioning, DSP/STFT/Log-Mel `audio` metrics including native sample-rate `compare-wav`).
  - Default CPU backend: `burn-flex` (`0.22.1`, SIMD + native Rayon; `wasm32` uses SIMD without threads). Opt-in `ndarray` feature retained for benchmarking.
  - GPU backend: `burn-wgpu` (`DefaultDevice`, Vulkan/Metal/DX12/WebGPU).
- `crates/voice-ko-g2p/`: Pure-Rust MIT Korean/English G2P for `GPT-SoVITS v2ProPlus` (zero GPL/LGPL or morphological analyzer dependencies; English uses CMUdict-compatible lookup).
- `crates/voice-cli/`: Agent-friendly CLI (`schema --json`, `inspect`, `prep`, `synthesize`, `verify-golden`, `compare-wav`). Exit codes: `0` success/pass, `1` error, `2` golden gate failure.
- `crates/voice-wasm/`: Browser `wasm-bindgen` bindings for all three models (`M5-TTS-50M`, `Qwen3-TTS-0.6B` in `x-vector`/`ICL` modes, and staged `GPT-SoVITS v2ProPlus` at 32 kHz) — `burn-wgpu` WebGPU primary with `burn-flex` CPU fallback, GPU-resident token selection & batched `into_data_async()` readbacks, stage progress callbacks, cooperative cancellation, incremental `push_*_shard` / stage-scoped `gsv_*` loading, clean `unload_lm`/`unload_all` teardown, and `js/loader.js` Web Worker-friendly Cache API / IndexedDB deduplicating loader with R2 -> HF failover and shared 12Hz codec telemetry.
- `patches/gemm-f16/`: Clean-room MIT `gemm-f16 0.19.0` shim delegating to `gemm-f32`, avoiding missing `#[target_feature(enable = "fp16")]` annotations in upstream `gemm-common 0.19.0` on aarch64 under Rust 1.99+ without requiring global `+fp16`.
- `scripts/`: Clean-room MIT Python (`uv`) baseline, Golden Test fixture exporter, and zero-dependency `scripts/wasm-smoke/` browser E2E verification harness.
- `web/`: Embed-ready Vite + TypeScript + Web Worker demo laid out as three steps (**Voice -> Text -> Listen**) with a "Hear it first" strip that plays a real before/after pair without downloading a model, plus an **Advanced** drawer (Model, Generation, Storage, Telemetry) holding every engineering control: 3-model switcher (`M5-TTS-50M` 24 kHz, `Qwen3-TTS-0.6B` 24 kHz, `GPT-SoVITS v2ProPlus` 32 kHz), `x-vector` / `ICL`, backend, cache store, endpoints, sampling, reference URL and transcript, shared-codec status, and stage telemetry. English and Korean UI.

## Quantized Chunked Packaging (`schema_version = 2`)

`voice-cli prep` converts upstream `M5-TTS-50M-VoiceClone`, `Qwen3-TTS-12Hz-0.6B-Base`, and `GPT-SoVITS v2ProPlus` checkpoints (plus the shared 12Hz audio tokenizer for M5/Qwen3) into versioned, SHA-256 content-addressed **16–32 MiB binary shards** (`shards/<sha256>.bin`):

- Supported `--dtype` formats: `f32`, `f16` (default), `q8` (symmetric per-group `i8` + `f16` scale), and `q4` (zero-point-aligned affine-MSE `0..=15` packed nibbles + interleaved `f16` scale/min, keeping sensitive modules at `q8` — including Qwen3's ECAPA-TDNN speaker encoder, `text_projection`, `codec_head`, `code_predictor` heads/embeddings/attention, and Talker `k_proj`/`v_proj`, and GPT-SoVITS's `cnhubert` feature extractor/projection/attention, `sv` early/fuse layers, `t2s` embeddings/heads/self-attention, and sensitive `sovits` decoder/flow/RVQ layers while quantizing bulk `sv_emb.weight.part*`, flow conditioner, and low-rate resblocks to `q4`).
- **WebGPU & WASM32 buffer bounds**:
  - Host-sharded compressed embedding tables (M5 `text_embeddings` / `audio_embeddings` in `8,192`-row parts; Qwen3 `text_embedding` in `2,048`-row parts plus `codec_embedding` tables; `<= 16 MiB` F32 per part, zero persistent GPU storage buffer on CPU/WASM) with on-demand row dequantization.
  - Large `Conv1d` / `ConvTranspose1d` kernels are tiled along `out_channels` (and GPT-SoVITS `sv.layer3_ds.weight` / `sovits.sv_emb.weight` use 4-way splits) to stay well below WebGPU's `128 MiB` `maxStorageBufferBindingSize` (every GPT-SoVITS shard `<= 32 MiB`, max tensor buffer `<= 22.5 MiB`).
  - Incremental loaders (`M5PackageLoader::push_shard`, `Qwen3PackageLoader::push_shard`, `CodecPackageLoader::push_shard`, and stage-scoped `PackageTensorAccumulator::new_for_stage`) ingest and SHA-256 verify one shard at a time so callers can drop each shard buffer before fetching the next.
- **GPT-SoVITS v2ProPlus stage-by-stage `< 4 GiB` runtime**:
  - RoBERTa weights and `t2s.bert_proj.weight` are omitted (zero BERT feature path; `t2s.bert_proj.bias` is retained).
  - Manifests partition shards disjointly across four sequential execution stages (`cnhubert` -> `eres2netv2` -> `t2s` -> `sovits`). `sovits.ssl_proj.*` and the RVQ codebook are packed with `cnhubert` (codebook as `HostFloatVec`) so Stage 2a extracts `prompt_semantic` and immediately drops `CN-HuBERT` + `ssl_proj`; Stage 2b extracts `sv_emb` and drops `ERes2NetV2`; Stage 3 runs `T2S` AR decoding (pre-allocated KV cache + GPU-resident sampling / batched `mapAsync`) and drops `T2S` + KV cache; Stage 4 loads `SoVITS v2ProPlus` to synthesize 32 kHz PCM. Only one stage's tensors reside in WASM32 linear memory or WebGPU buffers at a time.
- **Zero-duplication shared 12Hz codec identity**: Every exported M5/Qwen3 bundle tags the codec package with `codec_id: "qwen3-tts-tokenizer-12hz-v2"`, upstream SHA-256 `836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258`, and a deterministic `cache_namespace` (`shared-codec-12hz/<sha256>/<dtype>-g<group>-v2`). `Qwen3-TTS-0.6B` `q4` bundles reuse the exact 6-shard `147.34 MiB` `q4` shared 12Hz codec byte-for-byte with `M5-TTS-50M` (`0 B` duplication), and `prep --codec-dir` accepts either a raw `model.safetensors` directory or an already-chunked `shared-codec-12hz` directory.

## Quickstart

```bash
cd tools/voice-clone

# Inspect CLI schema
cargo run --release -p voice-cli -- schema --json

# Export an M5-TTS-50M Q4 chunked bundle (16-32 MiB SHA-256 shards)
cargo run --release -p voice-cli -- prep \
  --model m5-tts-50m \
  --model-dir /path/to/M5-TTS-50M-VoiceClone \
  --codec-dir /path/to/M5-TTS-Audio-Tokenizer \
  --out-dir /path/to/m5-out-q4 \
  --dtype q4 \
  --chunked \
  --group-size 32 \
  --json

# Export a Qwen3-TTS-0.6B Q4 chunked bundle (reuses the exact 6-shard shared 12Hz codec)
cargo run --release -p voice-cli -- prep \
  --model qwen3-tts-0.6b \
  --model-dir /path/to/Qwen3-TTS-12Hz-0.6B-Base \
  --codec-dir /path/to/m5-out-q4/codec \
  --out-dir /path/to/qwen3-out-q4 \
  --dtype q4 \
  --chunked \
  --group-size 32 \
  --json

# Export a GPT-SoVITS v2ProPlus Q4 stage-partitioned chunked package (32 kHz, RoBERTa omitted)
cargo run --release -p voice-cli -- prep \
  --model gpt-sovits-v2proplus \
  --model-dir /path/to/gpt-sovits-folded-safetensors \
  --out-dir /path/to/gptsovits-out-q4 \
  --dtype q4 \
  --chunked \
  --group-size 32 \
  --json

# Synthesize from raw safetensors OR a chunked bundle directory (Qwen3 supports --mode xvector|icl)
cargo run --release -p voice-cli -- synthesize \
  --model qwen3-tts-0.6b \
  --mode icl \
  --model-dir /path/to/qwen3-out-q4 \
  --codec-dir /path/to/qwen3-out-q4 \
  --ref-audio /path/to/ref.wav \
  --ref-text "Exact reference transcript." \
  --text "Hello, today we are testing local voice cloning." \
  --lang en \
  --backend wgpu \
  --out /path/to/output.wav \
  --json

# Synthesize 32 kHz speech with staged GPT-SoVITS v2ProPlus (loads/unloads 1 stage at a time)
cargo run --release -p voice-cli -- synthesize \
  --model gpt-sovits-v2proplus \
  --model-dir /path/to/gptsovits-out-q4 \
  --ref-audio /path/to/ref.wav \
  --ref-text "Exact reference transcript." \
  --ref-lang ko \
  --text "안녕하세요. 로컬 음성 합성을 테스트합니다." \
  --lang ko \
  --backend wgpu \
  --out /path/to/output_32k.wav \
  --json

# Compare quantized output against FP32 reference
cargo run --release -p voice-cli -- compare-wav \
  --ref-wav /path/to/fp32.wav \
  --cand-wav /path/to/q4.wav \
  --json

# Verify Stage 1-4 Golden Test parity (CPU and wgpu)
cargo run --release -p voice-cli -- verify-golden \
  --model-dir /path/to/M5-TTS-50M-VoiceClone \
  --codec-dir /path/to/M5-TTS-Audio-Tokenizer \
  --fixtures-dir /path/to/fixtures \
  --backend cpu --strict --json
```

## Browser WASM Build & Smoke Harness

```bash
cd tools/voice-clone/crates/voice-wasm
# The remap keeps local home paths out of panic messages in the public binary.
RUSTFLAGS="--remap-path-prefix=$HOME=/build" wasm-pack build --target web --release

# Serve the built pkg/, JS streaming loader, exported Q4 bundle, and reference clips locally
python3 ../../scripts/wasm-smoke/server.py \
  --model-dir /path/to/out-q4 \
  --refs-dir /path/to/refs \
  --out-dir /path/to/browser-out \
  --port 8765
```

Open `http://127.0.0.1:8765/?backend=auto&storage=auto&lang=en&seed=42&autorun=1` (supports `backend=auto|webgpu|cpu`, `storage=auto|cache-api|indexeddb`, `clearCache=1`, `lang=en|ko`, `batchFrames=8`, `topK=10`, `temperature=0.9`, `maxFrames=400`, `cancelAfterFrames=16`, `saveWav=out.wav`, and `suite=[...]` JSON arrays for same-origin cold-to-warm reload checks). `crates/voice-wasm/js/loader.js` streams one shard at a time into `push_codec_shard` / `push_lm_shard` (for M5/Qwen3, keying shared 12Hz codec chunks under `shared_codec_12hz.cache_namespace` / `836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258` for cross-model `6/6` cache-hit reuse with zero re-download) or pre-caches and streams one execution stage at a time via `gsv_begin_stage` / `gsv_push_stage_shard` / `gsv_run_stage*` (for 32 kHz `gpt-sovits-v2proplus`), wiring stage progress (`encoding` -> `generating` -> `decoding`) and cooperative cancellation across all three models.

## Interactive Web Demo (`web/`)

`tools/voice-clone/web/` packages the browser voice-cloning studio as a static, embed-ready Vite + TypeScript app using a dedicated ES module Web Worker (`base: './'` by default, overridable via `VITE_BASE_PATH`).

```bash
# 1. Build the WebAssembly package (ignored by git)
cd tools/voice-clone/crates/voice-wasm
# The remap keeps local home paths out of panic messages in the public binary.
RUSTFLAGS="--remap-path-prefix=$HOME=/build" wasm-pack build --target web --release

# 2. Prepare a Q4 model bundle (e.g. served under /model/q4/)
cd ../..
cargo run --release -p voice-cli -- prep \
  --model-dir /path/to/M5-TTS-50M-VoiceClone \
  --codec-dir /path/to/M5-TTS-Audio-Tokenizer \
  --out-dir /path/to/models/q4 \
  --dtype q4 \
  --group-size 32 \
  --json

# 3. Install dependencies and run dev server or build static dist/
cd web
npm ci
VITE_MODEL_BASE_URL=http://127.0.0.1:8080/model npm run dev
# Or produce a production static bundle in web/dist/ (R2 primary + HF mirror failover)
VITE_MODEL_BASE_URL=https://models.mediocremaker.org/voice-clone \
VITE_MODEL_MIRROR_URL=https://huggingface.co/Mediocre-Maker/voice-clone-weights/resolve/main \
npm run build
```

Useful URL query overrides: `?model=m5-tts-50m|qwen3-tts-0.6b|gpt-sovits-v2proplus`, `?mode=xvector|icl`, `?modelBase=<url>`, `?modelMirror=<url>` (pass empty `?modelMirror=` to disable mirror failover), `?fetchTimeoutMs=<ms>`, `?variant=q4|q8|f16`, `?backend=auto|webgpu|cpu`, `?storage=auto|cache-api|indexeddb`, `?lang=en|ko`, `?sampleRefUrl=<url>&sampleTranscript=<text>`, and `?targetText=<text>`.

### How the demo behaves

- **Hear it first**: `web/public/samples/*-preview-*.mp3` (about 60-70 kB per language) hold the built-in reference and an M5-TTS-50M clone of it. No model, WASM, or microphone is needed to play them.
- **Transcripts follow the voice**: a recording takes the exact line shown on screen, an uploaded file starts with an empty transcript, and "I'm not sure what it says" switches to Qwen3 `x-vector`, which needs none. A voice never keeps another voice's words.
- **Downloads**: nothing is fetched until the user asks. The worker reports which shards are already saved (`probe_cache`), Cancel aborts the in-flight request and restarts the worker (`cancel_load`), and verified shards are kept so the next attempt resumes. On return visits, saved files are opened while the user writes.
- **Qwen3 on phones** is allowed after an inline notice about download size, memory (about 3.8 GB at peak), and time. The app never uses `alert`, `confirm`, or `window.open`, which sandboxed embeds block.
- **`auto` backend**: WebGPU first, then CPU. Firefox is the exception: M5-TTS-50M measured RTF 19.5-20.3x on Firefox WebGPU against 5.0x on Firefox CPU (separate sessions on one host), so `auto` picks CPU there. WebGPU can still be selected by hand.
- **Time estimates** come from this device's own past runs, kept in `localStorage`. Failures show a plain message; the raw error stays in Advanced -> Telemetry.

Run the web tests (no browser or weights needed) with `npm test` in `web/`.

### Sample Voice & Failover Publishing

- **Built-in sample voices**: Bundles trimmed CC-BY-4.0 English (`3.92 s`) and Korean (`4.68 s`) reference clips under `web/public/samples/`, so the whole flow works without microphone permissions. See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) for full attribution, transcripts, and SHA-256 digests.
- **R2 + Hugging Face failover**: `crates/voice-wasm/js/loader.js` automatically fails over from Primary (Cloudflare R2) to Mirror (Hugging Face Hub) on network errors, `AbortController` timeouts (`15 s` default), HTTP `403`/`408`/`429`/`5xx`, invalid manifests, or SHA-256 mismatches, while caching strictly by content hash. Both URLs can be overridden or reset to defaults in the UI under Advanced -> Storage.
- **Secret-free publishing & ops guide**: Use `scripts/publish_r2.py`, `scripts/publish_hf.py` (both support credential-free `--dry-run`), and `scripts/r2-cors.json` as documented in [DEPLOYMENT.md](./DEPLOYMENT.md).

## Build & Target Verification

```bash
RUSTFLAGS="-D warnings" cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cd crates/voice-wasm && RUSTFLAGS="--remap-path-prefix=$HOME=/build" wasm-pack build --target web --release
```

Model weights, binary shards, `pkg/`, `.wasm` outputs, and synthesized audio files are excluded by `.gitignore`. Only clone voices you own or have explicit permission to use.
