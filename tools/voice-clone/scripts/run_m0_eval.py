"""End-to-end Phase M0 evaluation runner for M5-TTS-50M-VoiceClone.

Performs:
1. License-safe KO/EN reference clip extraction (pinned HF CC-BY-4.0 parquet shards).
2. Full model tensor inventory export (`model-specs.json`).
3. CPU (FP32) and CUDA GPU (BF16 LM / FP32 codec) synthesis & RTF benchmarking.
4. Deterministic CPU FP32 greedy Golden Test fixture export (`.safetensors` + `manifest.json`).
"""

from __future__ import annotations

import gc
import io
import json
import math
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.signal import resample_poly

from m5_tts_baseline import (
    DEFAULT_CODEC_REPO,
    DEFAULT_CODEC_REV,
    DEFAULT_LM_REPO,
    DEFAULT_LM_REV,
    HOP_LENGTH,
    SAMPLE_RATE,
    compute_wav_metrics,
    configure_cuda_safety,
    export_model_specs,
    load_models,
    load_reference_audio,
    peak_rss_mb,
    read_meminfo_mb,
    synthesize_one,
)

SAMPLES_DIR = Path("/tmp/voice-clone-m0-samples")
REFS_DIR = SAMPLES_DIR / "refs"
FIXTURES_DIR = Path("/tmp/voice-clone-m0-fixtures")

KO_EVAL_SENTENCES = [
    ("ko_eval_01", "안녕하세요. 오늘은 로컬 음성 복제 모델의 한국어 품질을 테스트하고 있습니다."),
    ("ko_eval_02", "짧은 음성 샘플만으로 자연스러운 억양과 발음을 재현할 수 있는지 확인합니다."),
    ("ko_eval_03", "맑은 날씨가 계속되고 있어서 산책하기 정말 좋은 오후입니다."),
]

EN_EVAL_SENTENCES = [
    ("en_eval_01", "Hello, today we are testing real time voice cloning quality on local hardware."),
    ("en_eval_02", "A short reference recording should preserve natural cadence and clear pronunciation."),
    ("en_eval_03", "The bright afternoon sun made the quiet walk through the park feel effortless."),
]

CROSS_LINGUAL_CASES = [
    ("cross_ko_ref_to_en", "ko", "English", "Hello, this sentence tests cross lingual cloning from a Korean reference voice."),
    ("cross_en_ref_to_ko", "en", "Korean", "안녕하세요. 이 문장은 영어 참고 음성으로 한국어를 합성하는 테스트입니다."),
]


def _extract_parquet_clip(
    dataset_repo: str,
    revision: str,
    filename: str,
    row_idx: int,
    text_field: str,
    normalized_transcript: str,
    license_id: str,
    source_note: str,
    out_wav: Path,
) -> dict[str, Any]:
    parquet_path = hf_hub_download(
        repo_id=dataset_repo,
        filename=filename,
        repo_type="dataset",
        revision=revision,
    )
    table = pq.read_table(parquet_path)
    row = {col: table[col][row_idx].as_py() for col in table.column_names}
    raw_audio = row["audio"]["bytes"]
    raw_transcript = str(row[text_field])
    wav, sr = sf.read(io.BytesIO(raw_audio), dtype="float32")
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    raw_dur = float(len(wav) / sr)

    g = math.gcd(int(sr), SAMPLE_RATE)
    wav_24k = resample_poly(wav, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), np.clip(wav_24k, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")

    trimmed_wav, trim_info = load_reference_audio(out_wav, trim_silence=True)
    return {
        "dataset_repo": dataset_repo,
        "dataset_revision": revision,
        "parquet_file": filename,
        "row_idx": row_idx,
        "url": f"https://huggingface.co/datasets/{dataset_repo}/resolve/{revision}/{filename}",
        "license": license_id,
        "source_note": source_note,
        "raw_transcript": raw_transcript,
        "used_transcript": normalized_transcript,
        "raw_sample_rate": int(sr),
        "raw_duration_s": round(raw_dur, 4),
        "saved_path": str(out_wav),
        "trimmed_duration_s": trim_info["final_duration_s"],
        "trim_info": trim_info,
        "wav_metrics": compute_wav_metrics(trimmed_wav),
    }


def prepare_reference_clips() -> dict[str, dict[str, Any]]:
    REFS_DIR.mkdir(parents=True, exist_ok=True)
    ko_meta = _extract_parquet_clip(
        dataset_repo="Bingsu/zeroth-korean",
        revision="bd173fe2c8ed0dccd47acb4eda77542593651622",
        filename="data/test-00000-of-00001-a41b955a631e582e.parquet",
        row_idx=4,
        text_field="text",
        normalized_transcript="한 잔의 커피가 소비자에게 전해지기 위해선 여러 차례의 공정을 거쳐야 한다.",
        license_id="CC-BY-4.0",
        source_note="Zeroth-Korean (OpenSLR SLR40) test split, redistributed as CC-BY-4.0",
        out_wav=REFS_DIR / "ko_ref.wav",
    )
    en_meta = _extract_parquet_clip(
        dataset_repo="hf-internal-testing/librispeech_asr_dummy",
        revision="5be91486e11a2d616f4ec5db8d3fd248585ac07a",
        filename="clean/validation-00000-of-00001.parquet",
        row_idx=5,
        text_field="text",
        normalized_transcript="It is obviously unnecessary for us to point out how luminous these criticisms are, how delicate in expression.",
        license_id="CC-BY-4.0",
        source_note="LibriSpeech dev-clean subset (OpenSLR SLR12, LibriVox public domain audio, CC-BY-4.0 corpus)",
        out_wav=REFS_DIR / "en_ref.wav",
    )
    provenance = {"ko": ko_meta, "en": en_meta}
    (REFS_DIR / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False))
    return provenance


def _summarize_safetensors_dir(fixture_dir: Path) -> list[dict[str, Any]]:
    inventory: list[dict[str, Any]] = []
    for p in sorted(fixture_dir.glob("stage*.safetensors")):
        tensors: list[dict[str, Any]] = []
        with safe_open(str(p), framework="pt", device="cpu") as f:
            for k in sorted(f.keys()):
                sl = f.get_slice(k)
                tensors.append(
                    {
                        "name": k,
                        "dtype": str(sl.get_dtype()),
                        "shape": list(sl.get_shape()),
                    }
                )
        inventory.append(
            {
                "file": p.name,
                "size_bytes": p.stat().st_size,
                "tensor_count": len(tensors),
                "tensors": tensors,
            }
        )
    return inventory


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)

    print("=== [1/4] Preparing verified CC-BY-4.0 reference clips ===")
    provenance = prepare_reference_clips()
    ko_ref_wav, ko_ref_info = load_reference_audio(REFS_DIR / "ko_ref.wav", trim_silence=True)
    en_ref_wav, en_ref_info = load_reference_audio(REFS_DIR / "en_ref.wav", trim_silence=True)
    print(f"KO ref: raw={provenance['ko']['raw_duration_s']}s trimmed={ko_ref_info['final_duration_s']}s")
    print(f"EN ref: raw={provenance['en']['raw_duration_s']}s trimmed={en_ref_info['final_duration_s']}s")

    print("=== [2/4] Loading models on CPU (FP32) & exporting model-specs.json ===")
    lm_cpu, codec_cpu, tokenizer, meta = load_models(device="cpu", lm_dtype=torch.float32)
    specs_path = FIXTURES_DIR / "model-specs.json"
    specs = export_model_specs(specs_path, meta)
    print(
        f"Exported {specs_path}: LM={specs['m5_tts_lm']['weights']['tensor_count']} tensors "
        f"({specs['m5_tts_lm']['transformer_only_params']} Transformer params / "
        f"{specs['m5_tts_lm']['weights']['total_elements']} total), "
        f"Codec={specs['qwen3_12hz_codec']['weights']['tensor_count']} tensors, "
        f"byte_identical_to_qwen12hz={specs['upstream_license_audit']['hf_m5_tts_audio_tokenizer']['byte_identical_to_qwen_12hz']}"
    )

    print("=== [3/4] Running CPU FP32 evaluation + exporting deterministic Golden fixtures ===")
    # Warm up CPU once
    _ = synthesize_one(
        lm_cpu, codec_cpu, tokenizer, en_ref_wav, provenance["en"]["used_transcript"],
        "Warmup.", "English", device="cpu", greedy=True, max_frames=20,
    )

    cpu_results: list[dict[str, Any]] = []
    golden_stage1: dict[str, torch.Tensor] = {}
    golden_stage2: dict[str, torch.Tensor] = {}
    golden_stage3: dict[str, torch.Tensor] = {}
    golden_stage4: dict[str, torch.Tensor] = {}
    golden_manifest_cases: dict[str, Any] = {}

    eval_jobs = (
        [(cid, "ko", "Korean", txt, False) for cid, txt in KO_EVAL_SENTENCES]
        + [(cid, "en", "English", txt, False) for cid, txt in EN_EVAL_SENTENCES]
        + [(cid, rtag, lang, txt, False) for cid, rtag, lang, txt in CROSS_LINGUAL_CASES]
        + [
            ("ko_eval_01_greedy", "ko", "Korean", KO_EVAL_SENTENCES[0][1], True),
            ("en_eval_01_greedy", "en", "English", EN_EVAL_SENTENCES[0][1], True),
        ]
    )

    for case_id, rtag, lang, target_text, is_greedy in eval_jobs:
        ref_wav = ko_ref_wav if rtag == "ko" else en_ref_wav
        ref_text = provenance[rtag]["used_transcript"]
        res = synthesize_one(
            lm=lm_cpu,
            codec=codec_cpu,
            tokenizer=tokenizer,
            ref_wav_24k=ref_wav,
            ref_text=ref_text,
            target_text=target_text,
            lang=lang,
            device="cpu",
            greedy=is_greedy,
            temperature=0.9,
            topk=10,
            seed=42,
            min_frames=6,
            max_frames=300,
            capture_golden=is_greedy,
        )
        wav_path = SAMPLES_DIR / f"{case_id}.wav"
        sf.write(str(wav_path), np.clip(res["wav"], -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
        row = {
            "case_id": case_id,
            "device": "cpu",
            "lm_dtype": "float32",
            "ref_lang": rtag,
            "target_lang": lang,
            "target_text": target_text,
            "decoding": "greedy" if is_greedy else "topk10_t0.9_seed42",
            "wav_path": str(wav_path),
            "ref_frames": res["ref_frames"],
            "gen_frames": res["gen_frames"],
            "eos_hit": res["eos_hit"],
            "ref_duration_s": res["ref_duration_s"],
            "out_duration_s": res["out_duration_s"],
            "timings_ms": res["timings_ms"],
            "rtf": res["rtf"],
            "wav_metrics": res["wav_metrics"],
        }
        cpu_results.append(row)
        print(
            f"  [CPU] {case_id:20s}: frames={res['gen_frames']:3d} eos={str(res['eos_hit']):5s} "
            f"dur={res['out_duration_s']:.2f}s total={res['timings_ms']['total_ms']:.0f}ms rtf={res['rtf']:.3f} "
            f"rms={res['wav_metrics']['rms']:.4f} peak={res['wav_metrics']['peak']:.4f}"
        )

        if is_greedy:
            g = res["golden"]
            tag = rtag
            rt_path = SAMPLES_DIR / f"{tag}_ref_roundtrip.wav"
            rt_np = g["ref_roundtrip_waveform_24k"].numpy()
            sf.write(str(rt_path), np.clip(rt_np, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
            golden_stage1[f"{tag}_prompt_ids"] = g["prompt_ids"]
            golden_stage2[f"{tag}_ref_waveform_24k"] = g["ref_waveform_24k"]
            golden_stage2[f"{tag}_ref_pre_quantizer_latent"] = g["ref_pre_quantizer_latent"]
            golden_stage2[f"{tag}_ref_codes"] = g["ref_codes"]
            for k, v in g["lm"].items():
                golden_stage3[f"{tag}_{k}"] = v
            golden_stage4[f"{tag}_ref_codes"] = g["ref_codes"].unsqueeze(0)
            golden_stage4[f"{tag}_ref_quantizer_decoded"] = g["ref_quantizer_decoded"]
            golden_stage4[f"{tag}_ref_roundtrip_waveform_24k"] = g["ref_roundtrip_waveform_24k"]
            golden_stage4[f"{tag}_gen_codes"] = g["lm"]["predicted_codec_codes"].unsqueeze(0)
            golden_stage4[f"{tag}_gen_quantizer_decoded"] = g["gen_quantizer_decoded"]
            golden_stage4[f"{tag}_gen_waveform_24k"] = g["gen_waveform_24k"]
            golden_manifest_cases[tag] = {
                "case_id": case_id,
                "lang": lang,
                "ref_text": ref_text,
                "target_text": target_text,
                "conditioned_prompt": res["conditioned_prompt"],
                "prompt_token_ids": res["prompt_token_ids"],
                "prompt_tokens": res["prompt_tokens"],
                "ref_frames": res["ref_frames"],
                "gen_frames": res["gen_frames"],
                "eos_hit": res["eos_hit"],
                "ref_roundtrip_wav": str(rt_path),
                "ref_roundtrip_metrics": compute_wav_metrics(rt_np),
                "gen_wav": str(wav_path),
                "gen_metrics": res["wav_metrics"],
            }

    save_file(golden_stage1, str(FIXTURES_DIR / "stage1_bpe_tokenizer.safetensors"))
    save_file(golden_stage2, str(FIXTURES_DIR / "stage2_codec_encoder.safetensors"))
    save_file(golden_stage3, str(FIXTURES_DIR / "stage3_m5_lm_greedy.safetensors"))
    save_file(golden_stage4, str(FIXTURES_DIR / "stage4_codec_decoder.safetensors"))

    fixture_manifest = {
        "schema_version": 1,
        "models": {
            "lm_repo": DEFAULT_LM_REPO,
            "lm_revision": DEFAULT_LM_REV,
            "lm_sha256": specs["m5_tts_lm"]["weights"]["sha256"],
            "codec_repo": DEFAULT_CODEC_REPO,
            "codec_revision": DEFAULT_CODEC_REV,
            "codec_sha256": specs["qwen3_12hz_codec"]["weights"]["sha256"],
        },
        "generation": {
            "device": "cpu",
            "lm_dtype": "float32",
            "codec_dtype": "float32",
            "greedy": True,
            "temperature": 0.0,
            "min_frames": 6,
            "max_frames": 300,
            "sample_rate": SAMPLE_RATE,
            "hop_length": HOP_LENGTH,
        },
        "reference_provenance": provenance,
        "cases": golden_manifest_cases,
        "files": _summarize_safetensors_dir(FIXTURES_DIR),
    }
    (FIXTURES_DIR / "manifest.json").write_text(json.dumps(fixture_manifest, indent=2, ensure_ascii=False))
    cpu_peak_rss_mb = peak_rss_mb()

    # Release CPU models before probing CUDA
    del lm_cpu, codec_cpu
    gc.collect()

    print("=== [4/4] Probing CUDA GPU (GB10 bounded allocation) and benchmarking ===")
    gpu_status: dict[str, Any] = {}
    gpu_results: list[dict[str, Any]] = []
    gpu_peak_alloc_mb: float | None = None
    gpu_peak_reserved_mb: float | None = None
    try:
        gpu_status = configure_cuda_safety(0.08)
        if gpu_status.get("cuda_available"):
            torch.cuda.reset_peak_memory_stats()
            lm_gpu, codec_gpu, _, _ = load_models(device="cuda", lm_dtype=torch.bfloat16)
            # Warmup run (excluded from timed benchmarks)
            _ = synthesize_one(
                lm_gpu, codec_gpu, tokenizer, en_ref_wav, provenance["en"]["used_transcript"],
                "Warmup.", "English", device="cuda", greedy=True, max_frames=20,
            )
            gpu_jobs = [
                ("ko_eval_01_gpu", "ko", "Korean", KO_EVAL_SENTENCES[0][1], False),
                ("ko_eval_02_gpu", "ko", "Korean", KO_EVAL_SENTENCES[1][1], False),
                ("en_eval_01_gpu", "en", "English", EN_EVAL_SENTENCES[0][1], False),
                ("en_eval_02_gpu", "en", "English", EN_EVAL_SENTENCES[1][1], False),
                ("ko_eval_01_greedy_gpu", "ko", "Korean", KO_EVAL_SENTENCES[0][1], True),
                ("en_eval_01_greedy_gpu", "en", "English", EN_EVAL_SENTENCES[0][1], True),
            ]
            for case_id, rtag, lang, target_text, is_greedy in gpu_jobs:
                ref_wav = ko_ref_wav if rtag == "ko" else en_ref_wav
                ref_text = provenance[rtag]["used_transcript"]
                res = synthesize_one(
                    lm=lm_gpu,
                    codec=codec_gpu,
                    tokenizer=tokenizer,
                    ref_wav_24k=ref_wav,
                    ref_text=ref_text,
                    target_text=target_text,
                    lang=lang,
                    device="cuda",
                    greedy=is_greedy,
                    temperature=0.9,
                    topk=10,
                    seed=42,
                    min_frames=6,
                    max_frames=300,
                )
                wav_path = SAMPLES_DIR / f"{case_id}.wav"
                sf.write(str(wav_path), np.clip(res["wav"], -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
                row = {
                    "case_id": case_id,
                    "device": "cuda",
                    "lm_dtype": "bfloat16",
                    "ref_lang": rtag,
                    "target_lang": lang,
                    "target_text": target_text,
                    "decoding": "greedy" if is_greedy else "topk10_t0.9_seed42",
                    "wav_path": str(wav_path),
                    "ref_frames": res["ref_frames"],
                    "gen_frames": res["gen_frames"],
                    "eos_hit": res["eos_hit"],
                    "ref_duration_s": res["ref_duration_s"],
                    "out_duration_s": res["out_duration_s"],
                    "timings_ms": res["timings_ms"],
                    "rtf": res["rtf"],
                    "wav_metrics": res["wav_metrics"],
                }
                gpu_results.append(row)
                print(
                    f"  [GPU] {case_id:22s}: frames={res['gen_frames']:3d} eos={str(res['eos_hit']):5s} "
                    f"dur={res['out_duration_s']:.2f}s total={res['timings_ms']['total_ms']:.0f}ms rtf={res['rtf']:.3f} "
                    f"rms={res['wav_metrics']['rms']:.4f} peak={res['wav_metrics']['peak']:.4f}"
                )
            gpu_peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
            gpu_peak_reserved_mb = round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2)
            del lm_gpu, codec_gpu
            torch.cuda.empty_cache()
    except Exception as exc:
        gpu_status["error"] = f"{type(exc).__name__}: {exc}"
        gpu_status["meminfo_after_error_mb"] = read_meminfo_mb()
        print(f"  [GPU] skipped/failed cleanly: {gpu_status['error']}")

    def _mean_rtf(rows: list[dict[str, Any]]) -> float | None:
        valid = [r["rtf"] for r in rows if r["out_duration_s"] > 0 and math.isfinite(r["rtf"])]
        return round(sum(valid) / len(valid), 4) if valid else None

    bench = {
        "host": {
            "arch": platform.machine(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cpu_threads": 8,
            "meminfo_final_mb": read_meminfo_mb(),
        },
        "cpu_summary": {
            "lm_dtype": "float32",
            "codec_dtype": "float32",
            "mean_rtf": _mean_rtf(cpu_results),
            "peak_rss_mb": cpu_peak_rss_mb,
            "num_runs": len(cpu_results),
        },
        "gpu_summary": {
            "status": gpu_status,
            "lm_dtype": "bfloat16",
            "codec_dtype": "float32",
            "mean_rtf": _mean_rtf(gpu_results),
            "peak_cuda_allocated_mb": gpu_peak_alloc_mb,
            "peak_cuda_reserved_mb": gpu_peak_reserved_mb,
            "overall_peak_rss_mb": peak_rss_mb(),
            "num_runs": len(gpu_results),
        },
        "cpu_runs": cpu_results,
        "gpu_runs": gpu_results,
    }
    bench_path = SAMPLES_DIR / "benchmark_results.json"
    bench_path.write_text(json.dumps(bench, indent=2, ensure_ascii=False))
    print(f"Done. Wrote {bench_path} and fixtures under {FIXTURES_DIR}")


if __name__ == "__main__":
    main()
