# M5-TTS-50M Phase M0 Baseline (`uv`)

Clean-room MIT Python baseline, benchmarking suite, and deterministic Golden Test fixture exporter for `ASLP-lab/M5-TTS-50M-VoiceClone` (`Apache-2.0`) paired with `ASLP-lab/M5-TTS-Audio-Tokenizer` (`Apache-2.0`, byte-identical to `Qwen/Qwen3-TTS-Tokenizer-12Hz`).

## License Hygiene

- The upstream `ASLP-lab/M5-TTS` GitHub repository currently has no root `LICENSE` file (`license: null`). **No source code from that repository is copied or vendored here.**
- All architecture code in [`m5_tts_baseline.py`](./m5_tts_baseline.py) is written cleanly under MIT from the published Hugging Face `config.json`, `conditioning.json`, and `model.safetensors` tensor specifications.
- Only permissive dependencies (Apache-2.0 / MIT / BSD-3-Clause) are installed; unused `qwen-tts` transitive UI/audio packages (`gradio`, `librosa`/`soxr`, `sox`, `onnxruntime`) are pruned via `[tool.uv] override-dependencies`.

## Quickstart

Run single-utterance voice cloning with your own reference audio and transcript:

```bash
cd tools/voice-clone/scripts
uv run python m5_tts_baseline.py \
  --ref-audio /path/to/reference.wav \
  --ref-text "Exact transcript of the reference clip." \
  --text "Target sentence to synthesize." \
  --lang Korean \
  --device auto \
  --out-dir /tmp/voice-clone-m0-samples
```

Add `--greedy` for deterministic argmax decoding or `--export-golden /tmp/voice-clone-m0-fixtures` to emit Rust-readable `.safetensors` reference tensors and `manifest.json`.

### Key CLI Flags

- `--ref-audio`, `--ref-text`: Reference clip path (resampled to 24 kHz mono) and exact transcript.
- `--text`, `--lang`, `--accent`: Target text, language (`Korean`, `English`, `Chinese`, `Japanese`, `German`, `French`), and optional accent tag.
- `--device` (`auto`/`cpu`/`cuda`), `--dtype` (`auto`/`float32`/`bfloat16`), `--threads`: Execution target and precision.
- `--greedy` or `--temperature`, `--topk`, `--seed`: Deterministic argmax or seeded top-k sampling.
- `--min-frames`, `--max-frames`, `--no-trim-ref-silence`: Frame bounds (12.5 Hz) and optional reference silence trimming.
- `--out-dir`, `--out-wav`, `--export-golden`, `--export-model-specs`: Output paths for WAVs, Golden fixtures, and `model-specs.json`.

## Reproducible M0 Evaluation & Golden Fixtures

To download pinned `CC-BY-4.0` Korean/English reference clips (`Bingsu/zeroth-korean`, `hf-internal-testing/librispeech_asr_dummy`), benchmark CPU (`float32`) and CUDA (`bfloat16` LM / `float32` codec), and generate Golden Test fixtures outside Git:

```bash
cd tools/voice-clone/scripts
uv run python run_m0_eval.py
```

Outputs are written outside the repository:
- `/tmp/voice-clone-m0-samples/`: reference clips (`refs/`), `provenance.json`, synthesized KO/EN/cross-lingual 24 kHz WAVs, and `benchmark_results.json`.
- `/tmp/voice-clone-m0-fixtures/`: `model-specs.json`, `manifest.json`, and stage-by-stage `.safetensors` fixtures:
  - `stage1_bpe_tokenizer.safetensors` — exact Llama-3 conditioned prompt token IDs (`I64`)
  - `stage2_codec_encoder.safetensors` — 24 kHz waveform (`F32`), pre-quantizer latent (`F32`), and `[T_ref, 16]` codes (`I64`)
  - `stage3_m5_lm_greedy.safetensors` — prefill embeddings, step-0/step-1 backbone hidden states, codebook 0..15 logits/argmax, and full predicted sequence (`F32`/`I64`)
  - `stage4_codec_decoder.safetensors` — reference round-trip and generated quantizer latents and 24 kHz waveforms (`F32`/`I64`)

## Qwen3-TTS-12Hz-0.6B-Base Phase M0 Baseline (`uv`)

Clean-room MIT Python baseline, benchmarking suite (`xvector` and `icl` modes), and deterministic Stage 1–4 Golden Test fixture exporter for `Qwen/Qwen3-TTS-12Hz-0.6B-Base` (`Apache-2.0`, code `QwenLM/Qwen3-TTS` `Apache-2.0`) paired with the byte-identical shared 12Hz audio tokenizer (`SHA-256: 836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258`).

- Uses a pure-NumPy Slaney mel filterbank and `scipy.signal.resample_poly` so `librosa`, `soxr` (`LGPL-2.1+`), `gradio`, `sox`, and `onnxruntime` remain pruned.
- Single-utterance CLI:

```bash
cd tools/voice-clone/scripts
uv run python qwen3_tts_baseline.py \
  --ref-audio /path/to/reference.wav \
  --ref-text "Exact transcript of the reference clip." \
  --target-text "Target sentence to synthesize." \
  --language korean \
  --mode icl \
  --device auto \
  --out-dir /tmp/voice-clone-qwen3-m0-samples
```

- Reproducible M0 evaluation (reuses the pinned `CC-BY-4.0` reference clips from M5-TTS M0, exports `model-specs.json` + 4 FP32 greedy Golden fixture sets `en_xvector`/`en_icl`/`ko_xvector`/`ko_icl` with self-check verification, and benchmarks KO/EN/KO→EN/EN→KO × `xvector`/`icl` on CPU and CUDA):

```bash
cd tools/voice-clone/scripts
uv run python run_qwen3_m0_eval.py
```

Key outputs (written outside the repository):
- `/tmp/voice-clone-qwen3-m0-samples/`: `cpu_*.wav`, `cuda_*.wav`, `golden_*.wav`, and `benchmark.json`.
- `/tmp/voice-clone-qwen3-m0-fixtures/`: `model-specs.json`, `manifest.json`, and `{en_xvector,en_icl,ko_xvector,ko_icl}/stage{1,2a,2b,3,4}_*.safetensors`.

## GPT-SoVITS v2ProPlus Phase M0 Baseline (`uv`)

Clean-room MIT Python baseline, RoBERTa omission audit, pure-Rust `voice-ko-g2p` agreement evaluator, sequential CPU FP32 / CUDA FP16 benchmark runner, and Stage 1–4 Golden Test fixture exporter for `lj1995/GPT-SoVITS` `v2ProPlus` (`MIT`, 32 kHz native output) paired with `TencentGameMate/chinese-hubert-base` (`MIT`) and `ERes2NetV2` (`Apache-2.0`).

- Uses pure-PyTorch Kaldi 80-bin Povey fbank and `scipy.signal.resample_poly` with zero GPL/LGPL/AGPL dependencies (`eunjeon`, `librosa`, `soxr`, `torchaudio`, `ko-pron`, and GPL `distance`/`cmudict` are excluded).
- Each heavy stage runs sequentially in an isolated child subprocess so host RAM/VRAM returns cleanly between stages, and `hfl/chinese-roberta-wwm-ext-large` is loaded strictly during `--stage roberta-audit` before being omitted everywhere else.
- Reproducible M0 evaluation (reuses the pinned `CC-BY-4.0` KO/EN reference clips from M5-TTS M0):

```bash
cd tools/voice-clone/scripts
uv run python run_gptsovits_m0_eval.py --stage all
```

Key outputs (written outside the repository):
- `<samples-dir>/` (`GSV_M0_SAMPLES_DIR`): `license-audit.json`, `roberta-omission-proof.json`, `g2p-comparison.json`, `m0-benchmark.json`, `m0-report.md`, and 32 kHz `cpu_*.wav` / `cuda_*.wav` / `golden_*.wav`.
- `<fixtures-dir>/` (`GSV_M0_FIXTURES_DIR`): `model-specs.json`, `manifest.json`, and `{ko,en,cross_ko_to_en,cross_en_to_ko}/stage{1,2,3,4}_*.safetensors`.

### Offline Folded `.safetensors` Export (for Burn `0.22.1`)

Convert the 4 pinned checkpoints one module at a time into zero-pickle, BN2d/WeightNorm-folded `.safetensors` (`sv_emb.weight` 4-way split `<= 20 MiB` FP32 / `<= 10 MiB` FP16; `103` `enc_q.*` keys and unused `bert_proj.weight` dropped, `bert_proj.bias` preserved) with built-in numerical folding checks:

```bash
cd tools/voice-clone/scripts
uv run python export_gptsovits_safetensors.py --out-dir ./out/gptsovits-m1-safetensors --dtype fp32
```

## Notes

- Output model weights, audio clips, and large tensor fixtures are excluded by `.gitignore` and never committed.
- Only clone voices you own or have explicit permission to use.
