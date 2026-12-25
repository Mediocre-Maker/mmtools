# Third-Party Notices

This directory (`tools/voice-clone/`) is released under the repository's [MIT License](../../LICENSE). This document records attribution and license details for bundled sample audio clips, the bundled heading font, externally hosted pretrained model weights, and build dependencies.

## 1. Bundled Sample Reference Audio Clips

Two short, clean real-speech reference clips, and preview clips made from them, are bundled under `web/public/samples/` to power the one-click browser demo without requiring microphone access. Both clips are strictly permissive (`CC-BY-4.0`) and are unmodified in spoken content.

### `web/public/samples/en-sample-ref.wav`

- **Corpus**: LibriSpeech ASR Corpus (`dev-clean` subset, OpenSLR SLR12 — <https://www.openslr.org/12>)
- **Authors / Source**: Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur (corpus); underlying audiobook recording from LibriVox (Public Domain), speaker `1272`, chapter `128104`, utterance `1272-128104-0001`
- **Pinned Distribution URL**: <https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/resolve/5be91486e11a2d616f4ec5db8d3fd248585ac07a/clean/validation-00000-of-00001.parquet> (revision `5be91486e11a2d616f4ec5db8d3fd248585ac07a`, row `1`, utterance ID `1272-128104-0001`)
- **License**: Creative Commons Attribution 4.0 International (`CC-BY-4.0`, <https://creativecommons.org/licenses/by/4.0/>); underlying LibriVox audio in the Public Domain
- **Transcript**: `"Nor is Mister Quilter's manner less interesting than his matter."`
- **Modifications**: Polyphase resampled from `16,000 Hz` to `24,000 Hz` mono 16-bit PCM WAV and trimmed leading/trailing silence (`0.46 s`–`4.38 s`, `20 ms` RMS window, `RMS > 0.01`, `80 ms` pad)
- **File Details**: `3.92 s` (`94,080` samples, `24,000 Hz`, mono `PCM_16`), `188,204` bytes, RMS `-20.98 dBFS`, peak `-4.15 dBFS`, `0` clipping samples
- **SHA-256**: `37e48faa91dd98d8c28c93fc8cfba7ecac8120394d8d80bee6db70783e1099a0`

### `web/public/samples/ko-sample-ref.wav`

- **Corpus**: Zeroth-Korean ASR Corpus (`test` split, OpenSLR SLR40 — <https://www.openslr.org/40>)
- **Authors / Source**: Zeroth Project — Lucas Jo (Atlas Guide) and Mindslab Inc. (OpenSLR SLR40 Korean read-speech corpus)
- **Pinned Distribution URL**: <https://huggingface.co/datasets/Bingsu/zeroth-korean/resolve/bd173fe2c8ed0dccd47acb4eda77542593651622/data/test-00000-of-00001-a41b955a631e582e.parquet> (revision `bd173fe2c8ed0dccd47acb4eda77542593651622`, row `4`)
- **License**: Creative Commons Attribution 4.0 International (`CC-BY-4.0`, <https://creativecommons.org/licenses/by/4.0/>)
- **Transcript**: `"한 잔의 커피가 소비자에게 전해지기 위해선 여러 차례의 공정을 거쳐야 한다."`
- **Modifications**: Polyphase resampled from `16,000 Hz` to `24,000 Hz` mono 16-bit PCM WAV and trimmed leading/trailing silence (`0.76 s`–`5.44 s`, `20 ms` RMS window, `RMS > 0.01`, `80 ms` pad)
- **File Details**: `4.68 s` (`112,320` samples, `24,000 Hz`, mono `PCM_16`), `224,684` bytes, RMS `-17.83 dBFS`, peak `-0.05 dBFS`, `0` clipping samples
- **SHA-256**: `4f5cdc84a90451f22fed14be2b231482aa5168cda2d6325d5b4c9596d6df9d7f`

### `web/public/samples/{ko,en}-preview-{ref,clone}.mp3`

Compact clips for the "Hear it first" strip (mono, `24,000 Hz`, `64 kbps` MP3). Both derive from the two `CC-BY-4.0` references above and keep the same attribution.

| File | Content | Bytes | SHA-256 |
| --- | --- | --- | --- |
| `ko-preview-ref.mp3` | `ko-sample-ref.wav`, gain adjusted | `38,036` | `f97e502ff8d349baca98deb503116a91ee29ead63495a4965cf729155908c080` |
| `ko-preview-clone.mp3` | Synthetic speech: `"안녕하세요. 이 문장은 제가 직접 말한 적이 없어요."` (seed `42`) | `29,396` | `edf4ba97d7dc69f088a31e99c7b513cf8034cebd149f1f371786bb6e2be37dc6` |
| `en-preview-ref.mp3` | `en-sample-ref.wav`, gain adjusted | `32,084` | `ab52fa65a267087cf8f8ae1058b14b4ba6a6eeed01d6046bf4d74822c88c25da` |
| `en-preview-clone.mp3` | Synthetic speech: `"Hello. I have never actually said this sentence out loud."` (seed `7`) | `29,396` | `33d2a013d0400c4c7aacf50bbfb6aa2077c54a1b9800245c6f880518f68f1f39` |

The clone clips were generated with `voice-cli` and M5-TTS-50M Q4 (`Apache-2.0`) on CPU at temperature `0.9`, top-k `10`. The original speakers never said these sentences, and the UI labels the clips as newly made.

## 2. Externally Hosted Pretrained Model Weights & Tokenizer

No pretrained model weights are committed to Git. Converted/quantized shards are hosted externally and downloaded on demand by the browser with SHA-256 verification.

- **`ASLP-lab/M5-TTS-50M-VoiceClone`** (`Apache-2.0`, <https://huggingface.co/ASLP-lab/M5-TTS-50M-VoiceClone>)
  - Pinned revision: `22a225e506c7f107503103fd386092f76af5bc5b`
  - Upstream `model.safetensors` SHA-256: `6c1ac8578aafb07d444e284c76d16d6529e87e1971189c76ff1795bf1252d623`
  - Companion artifacts: `config.json`, `conditioning.json`, multilingual BPE `tokenizer/tokenizer.json`
  - Implementation note: The Rust + Burn (`0.22.1`) and Python baseline inference code in this repository are clean-room MIT implementations derived from the published weight format and configuration files; no code is copied or vendored from the unlicensed upstream `ASLP-lab/M5-TTS` GitHub repository.
- **`Qwen/Qwen3-TTS-12Hz-0.6B-Base`** (`Apache-2.0`, <https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base>)
  - Pinned revision: `5d83992436eae1d760afd27aff78a71d676296fc`
  - Upstream `model.safetensors` SHA-256: `180b3b10eb1c9f1b4db7806d5475bae3071c0243c299d49926bab1da3b6946f6`
  - Companion artifacts: `config.json`, `generation_config.json`, synthesized Qwen2 BPE `tokenizer/tokenizer.json` (built from `vocab.json`, `merges.txt`, and `tokenizer_config.json`)
  - Bundled `speech_tokenizer/model.safetensors` is 100% byte-identical to the shared 12Hz audio tokenizer below (`0 B` duplication across `M5-TTS-50M` and `Qwen3-TTS-0.6B`).
- **`ASLP-lab/M5-TTS-Audio-Tokenizer` / `Qwen/Qwen3-TTS-Tokenizer-12Hz`** (`Apache-2.0`)
  - Upstream repositories: <https://huggingface.co/ASLP-lab/M5-TTS-Audio-Tokenizer> (revision `1466860350eac199280b6eaa8e90e55dc5cf051e`) and <https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz> (revision `7dd38ad4e9bad454aae9cd937d0cd577604fe229`)
  - Byte-identical upstream `model.safetensors` SHA-256: `836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258`
- **`lj1995/GPT-SoVITS` (`v2ProPlus`)** (`MIT`, <https://huggingface.co/lj1995/GPT-SoVITS>)
  - Pinned revision: `8f8857563c040d542de108a2c18b0425abd6c9c5`
  - Code upstream: <https://github.com/RVC-Boss/GPT-SoVITS> (`MIT`)
  - Core non-Chinese FP16 components: `s1v3.ckpt` (`MIT`), `v2Pro/s2Gv2ProPlus.pth` (`MIT`), `chinese-hubert-base/pytorch_model.bin` (upstream `TencentGameMate/chinese-hubert-base`, `MIT`), and `sv/pretrained_eres2netv2w24s4ep4.ckpt` (upstream `iic/speech_eres2netv2w24s4ep4_sv_zh-cn_16k-common` / 3D-Speaker, `Apache-2.0`)
  - `hfl/chinese-roberta-wwm-ext-large` (`Apache-2.0`) is omitted for Korean/English inference because `TextPreprocessor.get_bert_inf()` substitutes zero tensors for non-Chinese text.

## 3. Software Dependencies & Bundled Data

- **NeoDunggeunmo Pro `v1.020` (`web/public/fonts/NeoDunggeunmoPro-Regular.woff2`)**: **SIL Open Font License 1.1**, Copyright (c) 2022, Eunbin Jeong (Dalgona.), Reserved Font Name "NeoDunggeunmo Pro". Unmodified file from <https://github.com/neodgm/neodgm-pro/releases/tag/v1.020> (`38,144` bytes, SHA-256 `b6b28ef07a91a889587b3f2485ad77d3cd116456f8bfbc50a271cbe90b39535d`). The full license text ships with the web bundle in `licenses.html`.
- **Rust workspace (`Cargo.lock`)**: Strictly permissive dependencies (MIT / Apache-2.0 / BSD / ISC / Unicode / MPL-2.0 dual-licensed where applicable); `0` GPL/LGPL/AGPL-only crates.
- **Bundled CMUdict lexicon (`crates/voice-ko-g2p/src/cmudict_lexicon.txt`)**: Compact lossless inflection-pruned subset of Carnegie Mellon University Pronouncing Dictionary (`cmudict-0.7b`, **BSD-2-Clause**, Copyright (C) 1993-2015 Carnegie Mellon University; full notice preserved in file header).
- **Web frontend (`web/package-lock.json`)**: Strictly permissive dependencies (`typescript` Apache-2.0, `vite` and transitive packages MIT / ISC / BSD-3-Clause); `0` GPL/LGPL/AGPL-only packages.
- **Publishing scripts (`scripts/publish_r2.py`, `scripts/publish_hf.py`)**: Python standard library for verification and `--dry-run`; optional live upload dependencies (`boto3` Apache-2.0, `huggingface_hub` Apache-2.0).
