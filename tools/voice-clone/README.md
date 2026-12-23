# voice-clone

Clean-room MIT Rust + Burn `0.22.1` workspace for zero-shot TTS voice cloning (`M5-TTS-50M-VoiceClone` + shared 12Hz audio tokenizer). See [DESIGN.md](./DESIGN.md) and [ROADMAP.md](./ROADMAP.md) for the full 3-model architecture and milestone plan.

## Workspace Layout

- `crates/voice-core/`: Shared inference core (`codec_12hz`, `m5_tts`, pure-Rust `quant`, content-addressed chunked `package` loader, DSP/STFT/Log-Mel `audio` metrics).
  - Default CPU backend: `burn-flex` (`0.22.1`, SIMD + native Rayon; `wasm32` uses SIMD without threads). Opt-in `ndarray` feature retained for benchmarking.
  - GPU backend: `burn-wgpu` (`DefaultDevice`, Vulkan/Metal/DX12/WebGPU).
- `crates/voice-cli/`: Agent-friendly CLI (`schema --json`, `inspect`, `prep`, `synthesize`, `verify-golden`, `compare-wav`). Exit codes: `0` success/pass, `1` error, `2` golden gate failure.
- `crates/voice-wasm/`: WASM crate stub (browser `wasm-bindgen` / Web Worker integration follows in the next checkpoint).
- `patches/gemm-f16/`: Clean-room MIT `gemm-f16 0.19.0` shim delegating to `gemm-f32`, avoiding missing `#[target_feature(enable = "fp16")]` annotations in upstream `gemm-common 0.19.0` on aarch64 under Rust 1.99+ without requiring global `+fp16`.
- `scripts/`: Clean-room MIT Python (`uv`) baseline and Golden Test fixture exporter.

## Quantized Chunked Packaging (`schema_version = 2`)

`voice-cli prep` converts upstream `M5-TTS-50M-VoiceClone` and the shared 12Hz audio tokenizer into versioned, SHA-256 content-addressed **16–32 MiB binary shards** (`shards/<sha256>.bin`):

- Supported `--dtype` formats: `f32`, `f16` (default), `q8` (symmetric per-group `i8` + `f16` scale), and `q4` (zero-point-aligned affine-MSE `0..=15` packed nibbles + interleaved `f16` scale/min, keeping sensitive LM/codec layers at `q8`).
- **WebGPU & WASM32 buffer bounds**:
  - `text_embeddings` and `audio_embeddings` stay compressed in host-resident `8,192`-row shards (`<= 16 MiB` F32, `<= 2.25 MiB` Q4, zero persistent GPU storage buffer) with on-demand row dequantization.
  - Large `Conv1d` / `ConvTranspose1d` kernels are tiled along `out_channels` to stay `<= 18 MiB` FP32 per tensor/buffer (well below WebGPU's `128 MiB` `maxStorageBufferBindingSize`).
  - Incremental loaders (`M5PackageLoader::push_shard`, `CodecPackageLoader::push_shard`) ingest and SHA-256 verify one shard at a time so callers can drop each shard buffer before fetching the next.
- **Shared 12Hz codec identity**: Every exported bundle tags the codec package with upstream SHA-256 `836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258` and a deterministic `cache_namespace` (`shared-codec-12hz/<sha256>/<dtype>-g<group>-v2`) so future `Qwen3-TTS-12Hz-0.6B-Base` packages reuse the exact same cached chunks.

## Quickstart

```bash
cd tools/voice-clone

# Inspect CLI schema
cargo run --release -p voice-cli -- schema --json

# Export a Q4 chunked bundle (16-32 MiB SHA-256 shards)
cargo run --release -p voice-cli -- prep \
  --model-dir /path/to/M5-TTS-50M-VoiceClone \
  --codec-dir /path/to/M5-TTS-Audio-Tokenizer \
  --out-dir /path/to/out-q4 \
  --dtype q4 \
  --group-size 32 \
  --json

# Synthesize from raw safetensors OR a chunked bundle directory
cargo run --release -p voice-cli -- synthesize \
  --model-dir /path/to/out-q4 \
  --codec-dir /path/to/out-q4 \
  --ref-audio /path/to/ref.wav \
  --ref-text "Exact reference transcript." \
  --text "Hello, today we are testing local voice cloning." \
  --lang en \
  --backend cpu \
  --out /path/to/output.wav \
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

## Build & Target Verification

```bash
RUSTFLAGS="-D warnings" cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
RUSTFLAGS="-D warnings" cargo check -p voice-core --target wasm32-unknown-unknown
RUSTFLAGS="-D warnings" cargo check -p voice-wasm --target wasm32-unknown-unknown
```

Model weights, binary shards, `.wasm` outputs, and synthesized audio files are excluded by `.gitignore`. Only clone voices you own or have explicit permission to use.
