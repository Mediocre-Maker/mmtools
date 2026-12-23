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

## Notes

- Output model weights, audio clips, and large tensor fixtures are excluded by `.gitignore` and never committed.
- Only clone voices you own or have explicit permission to use.
