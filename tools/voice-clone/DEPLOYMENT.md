# Deployment Guide (`voice-clone`)

This guide covers hosting the coexisting quantized **`M5-TTS-50M-VoiceClone`** (`24 kHz`), **`Qwen3-TTS-12Hz-0.6B-Base`** (`24 kHz`), and **`GPT-SoVITS v2ProPlus`** (`32 kHz`, MIT, RoBERTa omitted) model bundles on **Cloudflare R2** (primary) with **Hugging Face Hub** (automatic failover mirror) sharing a single deduplicated 6-shard 12Hz audio codec for M5/Qwen3 (`0 B` duplication), and building the static web bundle (`web/dist/`).

## Architecture Overview

- **Static Web Bundle (`web/dist/`)**: Self-contained Vite + TypeScript + WebAssembly app (`base: './'`, ~30–31 MiB raw). Runs cleanly both standalone and inside an embedded iframe.
- **Primary Model Host (Cloudflare R2)**: Bucket `mm-models` served at `https://models.mediocremaker.org/voice-clone` (zero egress fees, immutable 1-year caching on content-addressed shards).
- **Mirror Fallback Host (Hugging Face Hub)**: Public repository `Mediocre-Maker/voice-clone-weights` served at `https://huggingface.co/Mediocre-Maker/voice-clone-weights/resolve/main`.
- **Automatic Client Failover (`crates/voice-wasm/js/loader.js`)**: Fails over automatically from Primary to Mirror on network/CORS errors, request timeout (`15 s` default), HTTP `403`/`408`/`429`/`5xx`, invalid manifest JSON, or SHA-256 mismatch on any manifest or shard. All shards are verified against their SHA-256 hash and cached strictly by content hash (never by origin URL) so failover never duplicates the shared 12Hz codec.

## 1. Export Reproducible `q4` Weights

```bash
cd tools/voice-clone
cargo run --release -p voice-cli -- prep \
  --model-dir /path/to/M5-TTS-50M-VoiceClone \
  --codec-dir /path/to/M5-TTS-Audio-Tokenizer \
  --out-dir /path/to/out-q4 \
  --dtype q4 \
  --group-size 32 \
  --json
```

Expected M5 output: `manifest.json`, `codec/` (`6` shards + `manifest.json` + `config.json`), and `lm/` (`5` shards + `manifest.json` + `config.json` + `conditioning.json` + `tokenizer/tokenizer.json`), ~`261 MiB` total shards.

### Coexisting 3-Model Layout (`M5-TTS-50M` + `Qwen3-TTS-0.6B` + `GPT-SoVITS v2ProPlus`)

Export Qwen3 reusing the exact `6`-shard `q4` codec from `out-q4/codec`, export `GPT-SoVITS v2ProPlus` (`32 kHz`, stage-partitioned, RoBERTa omitted), then stage all three models under one root directory so `codec/` is stored and uploaded **once** (`0 B` duplication) and `0` RoBERTa files are present:

```bash
cargo run --release -p voice-cli -- prep \
  --model qwen3-tts-0.6b \
  --model-dir /path/to/Qwen3-TTS-12Hz-0.6B-Base \
  --codec-dir /path/to/out-q4/codec \
  --out-dir /path/to/qwen3-q4 \
  --dtype q4 \
  --chunked \
  --group-size 32 \
  --json

cargo run --release -p voice-cli -- prep \
  --model gpt-sovits-v2proplus \
  --model-dir /path/to/gpt-sovits-folded-safetensors \
  --out-dir /path/to/gptsovits-q4 \
  --dtype q4 \
  --chunked \
  --group-size 32 \
  --json
```

Coexisting 3-model `weights/` layout (`48` unique shards, `1,109.35 MiB` total):

- `manifest.json` (root bundle manifest listing shared 12Hz codec, M5 `lm/`, `qwen3-tts-0.6b/lm/`, and `gpt-sovits-v2proplus/`)
- `codec/` (`6` shared shards, `147.34 MiB`, `codec_id: qwen3-tts-tokenizer-12hz-v2`, SHA-256 `836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258`)
- `lm/` (`5` M5-TTS-50M shards, `113.61 MiB`)
- `qwen3-tts-0.6b/lm/` (`27` Qwen3-TTS-0.6B shards, `619.00 MiB`) + `qwen3-tts-0.6b/manifest.json` (`codec.dir: "../codec"`)
- `gpt-sovits-v2proplus/` (`10` stage-partitioned Q4 shards, `229.39 MiB`: `cnhubert` 3, `eres2netv2` 1, `t2s` 3, `sovits` 3; `0` RoBERTa files, `t2s.bert_proj.bias` retained)

Both `publish_r2.py` and `publish_hf.py` accept either a pre-staged coexisting `--weights-dir` or separate `--weights-dir /path/to/out-q4 --qwen3-dir /path/to/qwen3-q4 --gptsovits-dir /path/to/gptsovits-q4`, verify byte-for-byte shared codec equality and RoBERTa omission, and assert `shared_codec_duplicate_uploads = 0` and `roberta_files = 0`.

## 2. Configure Cloudflare R2 (`mm-models`)

1. Create bucket `mm-models` in Cloudflare R2.
2. Under **Settings → Public access → Custom Domains**, connect `models.mediocremaker.org` (proxied through Cloudflare DNS so WAF and rate limiting apply).
3. Apply CORS from [`scripts/r2-cors.json`](./scripts/r2-cors.json):
   - **Dashboard**: **Settings → CORS Policy → JSON**, paste the contents of `scripts/r2-cors.json`.
   - **Script**: pass `--cors-file tools/voice-clone/scripts/r2-cors.json` to `scripts/publish_r2.py` during live upload.
   - **Wrangler CLI**: Wrangler expects a `{"rules": [{"allowed": {"origins": [...], "methods": [...], "headers": [...]}, "exposeHeaders": [...], "maxAgeSeconds": 86400}]}` wrapper around the same policy values.
   - **Additional embed origins**: `scripts/r2-cors.json` allows `https://mediocremaker.org`, `https://*.mediocremaker.org`, `http://localhost:*`, and `http://127.0.0.1:*`. If embedding the demo from a domain outside `*.mediocremaker.org`, add that exact `<PUBLIC_PLAY_ORIGIN>` to `AllowedOrigins` before applying.

## 3. Recommended Cloudflare WAF & Rate-Limiting Rules

1. **Hotlink / Origin Protection** (Custom WAF rule on `models.mediocremaker.org`):
   - Match requests to `/voice-clone/*` where `http.request.headers["origin"]` is present and does not match `https://mediocremaker.org`, `https://*.mediocremaker.org`, or your approved `<PUBLIC_PLAY_ORIGIN>` (and optionally allow empty `origin` only if direct curl/verification traffic is desired).
   - Action: `Block` (`HTTP 403`). Legitimate browsers from approved origins pass; blocked origins cleanly receive `403`.
2. **Rate Limiting** (Cloudflare WAF Rate Limiting rule on `models.mediocremaker.org`):
   - Example threshold: `60 requests / 10 seconds` per IP on `/voice-clone/*` (generous for cold loads of 11 shards + 5 metadata files while bounding abusive scraping).
   - Action: `Block` (`HTTP 429`). Any legitimate visitor hitting transient `429` or `5xx` automatically fails over to Hugging Face Hub.
3. **Edge Cache Rule**:
   - Respect origin `Cache-Control` headers so immutable shards (`public, max-age=31536000, immutable`) stay cached at the edge while manifests (`public, max-age=300`) refresh promptly.

## 4. Upload to Cloudflare R2 (Primary)

Always run `--dry-run` first (zero credentials, zero third-party packages required):

```bash
python3 tools/voice-clone/scripts/publish_r2.py \
  --dry-run \
  --weights-dir /path/to/out-q4 \
  --cors-file tools/voice-clone/scripts/r2-cors.json
```

When ready to publish live (requires `boto3` and environment variables; never commit secrets):

```bash
export R2_ACCOUNT_ID="<cloudflare-account-id>"
export R2_ACCESS_KEY_ID="<r2-access-key-id>"
export R2_SECRET_ACCESS_KEY="<r2-secret-access-key>"
export R2_BUCKET="mm-models"
export R2_PREFIX="voice-clone"

python3 tools/voice-clone/scripts/publish_r2.py \
  --weights-dir /path/to/out-q4 \
  --cors-file tools/voice-clone/scripts/r2-cors.json
```

Immutable shards (`codec/shards/*.bin`, `lm/shards/*.bin`) are uploaded first with `Cache-Control: public, max-age=31536000, immutable`, followed by companion configs and manifests with `Cache-Control: public, max-age=300`.

## 5. Mirror to Hugging Face Hub (Fallback)

Always run `--dry-run` first (zero credentials required; validates SHA-256 digests and previews the generated Apache-2.0 model card `README.md`):

```bash
python3 tools/voice-clone/scripts/publish_hf.py \
  --dry-run \
  --weights-dir /path/to/out-q4
```

When ready to publish live (requires `huggingface_hub` and `HF_TOKEN`):

```bash
export HF_TOKEN="<hf-write-token>"
export HF_REPO_ID="Mediocre-Maker/voice-clone-weights"

python3 tools/voice-clone/scripts/publish_hf.py \
  --weights-dir /path/to/out-q4
```

## 6. Build the Production Static Web Bundle

```bash
cd tools/voice-clone/crates/voice-wasm
# The remap keeps local home paths out of panic messages in the public binary.
RUSTFLAGS="--remap-path-prefix=$HOME=/build" wasm-pack build --target web --release

cd ../../web
npm ci
VITE_MODEL_BASE_URL=https://models.mediocremaker.org/voice-clone \
VITE_MODEL_MIRROR_URL=https://huggingface.co/Mediocre-Maker/voice-clone-weights/resolve/main \
npm run build
```

Verify `tools/voice-clone/web/dist/`:
- `index.html` sits at the root and references relative `./` URLs (`./assets/...`).
- Bundled CC-BY-4.0 sample WAVs sit at `samples/en-sample-ref.wav` and `samples/ko-sample-ref.wav`, with four `samples/*-preview-*.mp3` clips next to them.
- The heading font sits at `fonts/NeoDunggeunmoPro-Regular.woff2` and its license at `licenses.html`.
- Total size is ~`30–31 MiB` (well below `200 MiB`).
- No local path leaked into the binary: `grep -ac "$HOME" assets/*.wasm` prints `0`.
- Every file extension belongs to the standard static-host allowlist (`html`, `js`, `css`, `wasm`, `wav`, `mp3`, `woff2`).

## 7. Failover Verification Checklist

1. **Normal Primary Load & Shared Codec Switch**: Open the deployed page with default settings, load `M5-TTS-50M` (`net=11`: `5` LM + `6` codec), switch to `Qwen3-TTS-0.6B`, and confirm the UI displays `Shared 12Hz Codec: 6/6 Cached · 0 B re-downloaded` while fetching only the `27` Qwen3 LM shards (`codec_net=0`). Switch to `GPT-SoVITS v2ProPlus` (`?model=gpt-sovits-v2proplus`), confirm `10` Q4 shards load (`0` RoBERTa) and synthesize `32 kHz` EN/KO audio stage-by-stage (`cnhubert -> eres2netv2 -> t2s -> sovits`).
2. **Warm Reload Cache Check**: Switch back to `M5-TTS-50M` (or reload) and confirm telemetry shows `Shard Source: Browser Cache`, `0 net`, and `Shared 12Hz Codec: 6/6 Cached · 0 B re-downloaded`.
3. **Forced Mirror Failover Test**: Open with `?modelBase=https://invalid.example/voice-clone&fetchTimeoutMs=2000` (leaving mirror enabled) after clearing cache; confirm automatic failover to `Mirror (HF)`, SHA-256 verification passing, and clean synthesis on `M5-TTS-50M`, `Qwen3-TTS-0.6B`, and `GPT-SoVITS v2ProPlus`.
4. **Mirror-Disabled Test**: Pass explicit empty `?modelMirror=` to verify single-endpoint behavior when debugging primary CORS/WAF headers.
