# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#     "torch>=2.6.0",
#     "transformers==4.57.3",
#     "qwen-tts==0.1.1",
#     "safetensors>=0.4.5",
#     "tokenizers>=0.20.0",
#     "huggingface-hub>=0.26.0",
#     "soundfile>=0.12.1",
#     "scipy>=1.13.0",
#     "numpy>=1.26.0",
#     "pyarrow>=17.0.0",
# ]
# [tool.uv]
# override-dependencies = [
#     "gradio ; sys_platform == 'none'",
#     "librosa ; sys_platform == 'none'",
#     "sox ; sys_platform == 'none'",
#     "onnxruntime ; sys_platform == 'none'",
#     "accelerate ; sys_platform == 'none'",
#     "einops ; sys_platform == 'none'",
# ]
# ///
"""End-to-end Phase M0 evaluation runner for Qwen3-TTS-12Hz-0.6B-Base.

Performs:
1. Reuses pinned CC-BY-4.0 KO/EN reference clips from M5-TTS M0 (recreating if absent).
2. Exports complete architecture specs & tensor inventory (`model-specs.json`) and verifies
   shared 12Hz codec SHA-256 + companion config diffs vs M5-TTS's audio tokenizer.
3. Exports deterministic CPU FP32 greedy Stage 1-4 Golden Test fixtures for all 4 cases
   (`en_xvector`, `en_icl`, `ko_xvector`, `ko_icl`), cross-checks Stage 2b codes vs M5-TTS,
   and runs a full reload/finite/shape/SHA-256 self-check.
4. Benchmarks all 4 language pairs x 2 modes (`xvector`, `icl`) on CPU (FP32) and CUDA (BF16
   LM/speaker encoder + FP32 12Hz codec) with bounded unified-memory allocation, saving WAVs
   and `benchmark.json` with an initial M5 vs Qwen3 comparison summary.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from scipy.signal import resample_poly

from qwen3_tts_baseline import (
    DEFAULT_QWEN3_REPO,
    DEFAULT_QWEN3_REV,
    HOP_LENGTH,
    SAMPLE_RATE,
    SHARED_CODEC_12HZ_SHA256,
    compute_wav_metrics,
    configure_cuda_safety,
    export_model_specs,
    load_qwen3_models,
    load_reference_audio,
    peak_rss_mb,
    read_meminfo_mb,
    save_golden_case_dir,
    sha256_file,
    synthesize_one,
)

KO_EVAL_01 = "안녕하세요. 오늘은 로컬 음성 복제 모델의 한국어 품질을 테스트하고 있습니다."
EN_EVAL_01 = "Hello, today we are testing real time voice cloning quality on local hardware."
CROSS_KO_TO_EN = "Hello, this sentence tests cross lingual cloning from a Korean reference voice."
CROSS_EN_TO_KO = "안녕하세요. 이 문장은 영어 참고 음성으로 한국어를 합성하는 테스트입니다."

KO_REF_TEXT = "한 잔의 커피가 소비자에게 전해지기 위해선 여러 차례의 공정을 거쳐야 한다."
EN_REF_TEXT = (
    "It is obviously unnecessary for us to point out how luminous these criticisms are, "
    "how delicate in expression."
)

GOLDEN_CASES = (
    ("en_xvector", "en", "english", "xvector", EN_EVAL_01),
    ("en_icl", "en", "english", "icl", EN_EVAL_01),
    ("ko_xvector", "ko", "korean", "xvector", KO_EVAL_01),
    ("ko_icl", "ko", "korean", "icl", KO_EVAL_01),
)

BENCH_PAIRS = (
    ("ko", "ko", "korean", KO_EVAL_01),
    ("en", "en", "english", EN_EVAL_01),
    ("cross_ko_to_en", "ko", "english", CROSS_KO_TO_EN),
    ("cross_en_to_ko", "en", "korean", CROSS_EN_TO_KO),
)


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
    wav, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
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
        "license": license_id,
        "source_note": source_note,
        "raw_transcript": str(row[text_field]),
        "used_transcript": normalized_transcript,
        "raw_sample_rate": int(sr),
        "raw_duration_s": round(raw_dur, 4),
        "saved_path": str(out_wav),
        "trimmed_duration_s": trim_info["final_duration_s"],
        "trim_info": trim_info,
        "wav_metrics": compute_wav_metrics(trimmed_wav),
    }


def ensure_reference_clips(refs_dir: Path) -> tuple[dict[str, Any], bool]:
    ko_path = refs_dir / "ko_ref.wav"
    en_path = refs_dir / "en_ref.wav"
    prov_path = refs_dir / "provenance.json"
    if ko_path.exists() and en_path.exists() and prov_path.exists():
        return json.loads(prov_path.read_text(encoding="utf-8")), True

    refs_dir.mkdir(parents=True, exist_ok=True)
    prov = {
        "ko": _extract_parquet_clip(
            dataset_repo="Bingsu/zeroth-korean",
            revision="bd173fe2c8ed0dccd47acb4eda77542593651622",
            filename="data/test-00000-of-00001-a41b955a631e582e.parquet",
            row_idx=4,
            text_field="text",
            normalized_transcript=KO_REF_TEXT,
            license_id="CC-BY-4.0",
            source_note="Zeroth-Korean (OpenSLR SLR40) test split, CC-BY-4.0",
            out_wav=ko_path,
        ),
        "en": _extract_parquet_clip(
            dataset_repo="hf-internal-testing/librispeech_asr_dummy",
            revision="5be91486e11a2d616f4ec5db8d3fd248585ac07a",
            filename="clean/validation-00000-of-00001.parquet",
            row_idx=5,
            text_field="text",
            normalized_transcript=EN_REF_TEXT,
            license_id="CC-BY-4.0",
            source_note="LibriSpeech dev-clean subset (OpenSLR SLR12, CC-BY-4.0)",
            out_wav=en_path,
        ),
    }
    prov_path.write_text(json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8")
    return prov, False


def verify_fixture_dir(case_dir: Path) -> dict[str, Any]:
    """Reload every safetensors file in `case_dir` and check SHA-256, shapes, dtypes, and finiteness."""
    manifest = json.loads((case_dir / "manifest.json").read_text(encoding="utf-8"))
    total_tensors = 0
    nan_count = 0
    inf_count = 0
    for fmeta in manifest["files"]:
        fpath = case_dir / fmeta["file"]
        actual_sha = sha256_file(fpath)
        if actual_sha != fmeta["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {fpath}: {actual_sha} != {fmeta['sha256']}")
        expected_map = {t["name"]: (t["dtype"], t["shape"]) for t in fmeta["tensors"]}
        with safe_open(str(fpath), framework="pt", device="cpu") as f:
            keys = sorted(f.keys())
            if keys != sorted(expected_map.keys()):
                raise RuntimeError(f"Tensor key mismatch in {fpath}")
            for k in keys:
                tensor = f.get_tensor(k)
                exp_dtype, exp_shape = expected_map[k]
                if str(tensor.dtype) != exp_dtype:
                    raise RuntimeError(f"Dtype mismatch for {fpath}:{k}: {tensor.dtype} != {exp_dtype}")
                if list(tensor.shape) != exp_shape:
                    raise RuntimeError(f"Shape mismatch for {fpath}:{k}: {list(tensor.shape)} != {exp_shape}")
                if tensor.is_floating_point():
                    nan_count += int(torch.isnan(tensor).sum().item())
                    inf_count += int(torch.isinf(tensor).sum().item())
                total_tensors += 1
    if nan_count != 0 or inf_count != 0:
        raise RuntimeError(f"Non-finite values in {case_dir}: nan={nan_count} inf={inf_count}")
    return {
        "case_id": manifest["case_id"],
        "files_verified": len(manifest["files"]),
        "tensors_verified": total_tensors,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "ok": True,
    }


def cross_check_stage2b_vs_m5(
    m5_fixtures_dir: Path,
    qwen3_fixtures_dir: Path,
) -> dict[str, Any]:
    m5_s2_path = m5_fixtures_dir / "stage2_codec_encoder.safetensors"
    if not m5_s2_path.exists():
        return {"available": False, "reason": f"{m5_s2_path} not found"}
    results: dict[str, Any] = {"available": True, "source": str(m5_s2_path), "languages": {}}
    with safe_open(str(m5_s2_path), framework="pt", device="cpu") as fm5:
        for lang, case_id in (("en", "en_icl"), ("ko", "ko_icl")):
            q_s2_path = qwen3_fixtures_dir / case_id / "stage2b_codec_encoder.safetensors"
            with safe_open(str(q_s2_path), framework="pt", device="cpu") as fq:
                m5_codes = fm5.get_tensor(f"{lang}_ref_codes")
                q_codes = fq.get_tensor("ref_codes")
                exact = bool(torch.equal(m5_codes, q_codes))
                diffs = (
                    int((m5_codes != q_codes).sum().item())
                    if m5_codes.shape == q_codes.shape
                    else -1
                )
                results["languages"][lang] = {
                    "m5_shape": list(m5_codes.shape),
                    "qwen3_shape": list(q_codes.shape),
                    "exact_match": exact,
                    "num_differences": diffs,
                }
    results["all_exact_match"] = all(v["exact_match"] for v in results["languages"].values())
    return results


def summarize_m5_comparison(m5_bench_path: Path, qwen_cpu: list[dict[str, Any]], qwen_gpu: list[dict[str, Any]]) -> dict[str, Any]:
    if not m5_bench_path.exists():
        return {"available": False}
    m5 = json.loads(m5_bench_path.read_text(encoding="utf-8"))

    def _mean_rtf(rows: list[dict[str, Any]]) -> float | None:
        vals = [r["rtf"] for r in rows if r["out_duration_s"] > 0 and math.isfinite(r["rtf"])]
        return round(sum(vals) / len(vals), 4) if vals else None

    return {
        "available": True,
        "m5_source": str(m5_bench_path),
        "m5_cpu_fp32_mean_rtf": m5["cpu_summary"]["mean_rtf"],
        "m5_cpu_peak_rss_mb": m5["cpu_summary"]["peak_rss_mb"],
        "m5_cuda_bf16_mean_rtf": m5["gpu_summary"]["mean_rtf"],
        "m5_cuda_peak_alloc_mb": m5["gpu_summary"]["peak_cuda_allocated_mb"],
        "qwen3_cpu_fp32_xvector_mean_rtf": _mean_rtf([r for r in qwen_cpu if r["mode"] == "xvector"]),
        "qwen3_cpu_fp32_icl_mean_rtf": _mean_rtf([r for r in qwen_cpu if r["mode"] == "icl"]),
        "qwen3_cpu_fp32_all_mean_rtf": _mean_rtf(qwen_cpu),
        "qwen3_cuda_bf16_xvector_mean_rtf": _mean_rtf([r for r in qwen_gpu if r["mode"] == "xvector"]),
        "qwen3_cuda_bf16_icl_mean_rtf": _mean_rtf([r for r in qwen_gpu if r["mode"] == "icl"]),
        "qwen3_cuda_bf16_all_mean_rtf": _mean_rtf(qwen_gpu),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Qwen3-TTS-12Hz-0.6B-Base Phase M0 evaluation.")
    p.add_argument("--samples-dir", type=Path, default=Path("/tmp/voice-clone-qwen3-m0-samples"))
    p.add_argument("--refs-dir", type=Path, default=Path("/tmp/voice-clone-m0-samples/refs"))
    p.add_argument("--fixtures-dir", type=Path, default=Path("/tmp/voice-clone-qwen3-m0-fixtures"))
    p.add_argument("--m5-fixtures-dir", type=Path, default=Path("/tmp/voice-clone-m0-fixtures"))
    p.add_argument(
        "--m5-benchmark-json",
        type=Path,
        default=Path("/tmp/voice-clone-m0-samples/benchmark_results.json"),
    )
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--cuda-memory-fraction", type=float, default=0.12)
    p.add_argument("--max-new-tokens", type=int, default=400)
    p.add_argument("--golden-max-new-tokens", type=int, default=160)
    p.add_argument("--golden-loop-cap", type=int, default=96)
    p.add_argument("--repetition-penalty", type=float, default=1.05)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.samples_dir.mkdir(parents=True, exist_ok=True)
    args.fixtures_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)

    print("=== [1/5] Preparing CC-BY-4.0 reference clips ===")
    provenance, reused_refs = ensure_reference_clips(args.refs_dir)
    ko_wav, ko_info = load_reference_audio(args.refs_dir / "ko_ref.wav", trim_silence=True)
    en_wav, en_info = load_reference_audio(args.refs_dir / "en_ref.wav", trim_silence=True)
    ref_map = {
        "ko": (ko_wav, provenance["ko"]["used_transcript"], ko_info),
        "en": (en_wav, provenance["en"]["used_transcript"], en_info),
    }
    print(f"Reused existing refs: {reused_refs}")
    print(f"  KO: trimmed={ko_info['final_duration_s']}s ({ko_info['num_samples_24k']} samples)")
    print(f"  EN: trimmed={en_info['final_duration_s']}s ({en_info['num_samples_24k']} samples)")

    print("=== [2/5] Loading CPU FP32 model & exporting model-specs.json ===")
    model_cpu, codec_cpu, tokenizer, meta = load_qwen3_models(
        device="cpu", model_dtype=torch.float32
    )
    specs_path = args.fixtures_dir / "model-specs.json"
    specs = export_model_specs(specs_path, meta, tokenizer)
    shared_info = specs["upstream_license_audit"]["shared_12hz_tokenizer"]
    print(
        f"Exported {specs_path}: "
        f"Qwen3={specs['qwen3_tts_0b6_base']['weights']['tensor_count']} tensors "
        f"({specs['qwen3_tts_0b6_base']['weights']['total_elements']} params), "
        f"Codec SHA-256 match={shared_info['sha256_matches_expected']} "
        f"({shared_info['qwen3_base_sha256']})"
    )

    print("=== [3/5] Exporting deterministic FP32 greedy Golden Test fixtures ===")
    golden_summaries: dict[str, Any] = {}
    self_checks: list[dict[str, Any]] = []
    for case_id, rtag, lang, mode, target_text in GOLDEN_CASES:
        ref_wav, ref_text, _ = ref_map[rtag]
        res = synthesize_one(
            model=model_cpu,
            codec=codec_cpu,
            tokenizer=tokenizer,
            ref_wav_24k=ref_wav,
            target_text=target_text,
            language=lang,
            mode=mode,
            ref_text=ref_text if mode == "icl" else None,
            device="cpu",
            do_sample=False,
            repetition_penalty=args.repetition_penalty,
            subtalker_dosample=False,
            min_new_tokens=2,
            max_new_tokens=args.golden_max_new_tokens,
            seed=args.seed,
            capture_golden=True,
        )
        max_used = args.golden_max_new_tokens
        if not res["eos_hit"] and res["gen_frames"] > args.golden_loop_cap:
            cap = args.golden_loop_cap
            print(
                f"  [GOLDEN] {case_id} did not hit EOS within {args.golden_max_new_tokens} frames; "
                f"capping fixture cleanly at {cap} frames and re-decoding Stage 4"
            )
            max_used = cap
            pred_capped = res["golden"]["stage3"]["generated_codec_ids"][:cap].contiguous().clone()
            res["golden"]["stage3"]["generated_codec_ids"] = pred_capped
            ref_codes_cpu = res["golden"]["stage2b"]["ref_codes"]
            if mode == "icl":
                decode_input = torch.cat([ref_codes_cpu, pred_capped], dim=0).unsqueeze(0)
            else:
                decode_input = pred_capped.unsqueeze(0)
            dec_quant_holder: list[torch.Tensor] = []
            handle = codec_cpu.decoder.pre_conv.register_forward_pre_hook(
                lambda _m, inp: dec_quant_holder.append(inp[0].detach().cpu().float().contiguous())
            )
            try:
                with torch.inference_mode():
                    dec_out = codec_cpu.decode(decode_input)
            finally:
                handle.remove()
            full_wav = dec_out.audio_values[0].detach().cpu().float().numpy()
            if mode == "icl":
                ref_len = int(ref_codes_cpu.shape[0])
                total_len = int(decode_input.shape[1])
                cut = int(ref_len / max(total_len, 1) * full_wav.shape[0])
                gen_wav = full_wav[cut:]
            else:
                gen_wav = full_wav
            res["gen_frames"] = cap
            res["wav"] = gen_wav
            res["out_duration_s"] = round(float(len(gen_wav) / SAMPLE_RATE), 4)
            res["wav_metrics"] = compute_wav_metrics(gen_wav)
            res["golden"]["stage4"] = {
                "decode_input_codes": decode_input.detach().cpu().to(torch.int64).contiguous().clone(),
                "gen_quantizer_decoded": dec_quant_holder[0],
                "decoded_full_waveform_24k": torch.from_numpy(full_wav).float().contiguous().clone(),
                "gen_waveform_24k": torch.from_numpy(gen_wav).float().contiguous().clone(),
            }

        wav_path = args.samples_dir / f"golden_{case_id}.wav"
        sf.write(str(wav_path), np.clip(res["wav"], -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
        manifest = save_golden_case_dir(
            case_dir=args.fixtures_dir / case_id,
            case_id=case_id,
            res=res,
            meta=meta,
            ref_text=ref_text if mode == "icl" else None,
            target_text=target_text,
            device="cpu",
            model_dtype=torch.float32,
            extra_meta={
                "max_new_tokens_used": max_used,
                "wav_path": str(wav_path),
            },
        )
        check = verify_fixture_dir(args.fixtures_dir / case_id)
        self_checks.append(check)
        golden_summaries[case_id] = {
            "case_id": case_id,
            "mode": mode,
            "language": lang,
            "ref_frames": manifest["ref_frames"],
            "gen_frames": manifest["gen_frames"],
            "eos_hit": manifest["eos_hit"],
            "max_new_tokens_used": max_used,
            "repetition_penalty": args.repetition_penalty,
            "out_duration_s": manifest["out_duration_s"],
            "wav_path": str(wav_path),
            "wav_metrics": manifest["wav_metrics"],
            "files": manifest["files"],
            "self_check": check,
        }
        print(
            f"  [GOLDEN] {case_id:12s}: ref={res['ref_frames']:3d}f gen={res['gen_frames']:3d}f "
            f"eos={str(res['eos_hit']):5s} dur={res['out_duration_s']:.2f}s "
            f"tensors={check['tensors_verified']} nan={check['nan_count']} inf={check['inf_count']}"
        )

    stage2b_vs_m5 = cross_check_stage2b_vs_m5(args.m5_fixtures_dir, args.fixtures_dir)
    print(f"  [Stage 2b vs M5] {json.dumps(stage2b_vs_m5)}")

    top_manifest = {
        "schema_version": 1,
        "model_repo": DEFAULT_QWEN3_REPO,
        "model_revision": DEFAULT_QWEN3_REV,
        "shared_codec_12hz_sha256": SHARED_CODEC_12HZ_SHA256,
        "shared_codec_sha256_verified": shared_info["sha256_matches_expected"],
        "stage2b_vs_m5_cross_check": stage2b_vs_m5,
        "reference_provenance": provenance,
        "generation": {
            "device": "cpu",
            "model_dtype": "torch.float32",
            "codec_dtype": "torch.float32",
            "do_sample": False,
            "subtalker_dosample": False,
            "repetition_penalty": args.repetition_penalty,
            "min_new_tokens": 2,
            "sample_rate": SAMPLE_RATE,
            "hop_length": HOP_LENGTH,
        },
        "cases": golden_summaries,
        "all_self_checks_passed": all(c["ok"] for c in self_checks),
    }
    (args.fixtures_dir / "manifest.json").write_text(
        json.dumps(top_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== [4/5] Benchmarking CPU (FP32, default sampling, seed=42) ===")
    _ = synthesize_one(
        model=model_cpu,
        codec=codec_cpu,
        tokenizer=tokenizer,
        ref_wav_24k=en_wav,
        target_text="Warmup.",
        language="english",
        mode="xvector",
        device="cpu",
        do_sample=True,
        repetition_penalty=args.repetition_penalty,
        max_new_tokens=16,
        seed=args.seed,
    )

    cpu_runs: list[dict[str, Any]] = []
    for pair_id, rtag, lang, target_text in BENCH_PAIRS:
        ref_wav, ref_text, _ = ref_map[rtag]
        for mode in ("xvector", "icl"):
            case_id = f"{pair_id}_{mode}"
            res = synthesize_one(
                model=model_cpu,
                codec=codec_cpu,
                tokenizer=tokenizer,
                ref_wav_24k=ref_wav,
                target_text=target_text,
                language=lang,
                mode=mode,
                ref_text=ref_text if mode == "icl" else None,
                device="cpu",
                do_sample=True,
                temperature=0.9,
                top_k=50,
                top_p=1.0,
                repetition_penalty=args.repetition_penalty,
                subtalker_dosample=True,
                subtalker_temperature=0.9,
                subtalker_top_k=50,
                subtalker_top_p=1.0,
                min_new_tokens=2,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed,
            )
            wav_path = args.samples_dir / f"cpu_{case_id}.wav"
            sf.write(str(wav_path), np.clip(res["wav"], -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
            row = {
                "case_id": case_id,
                "pair_id": pair_id,
                "device": "cpu",
                "model_dtype": "float32",
                "codec_dtype": "float32",
                "mode": mode,
                "ref_lang": rtag,
                "target_lang": lang,
                "target_text": target_text,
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
            cpu_runs.append(row)
            print(
                f"  [CPU] {case_id:24s}: frames={res['gen_frames']:3d} eos={str(res['eos_hit']):5s} "
                f"dur={res['out_duration_s']:.2f}s wall={res['timings_ms']['total_ms']:.0f}ms "
                f"rtf={res['rtf']:.3f} rms={res['wav_metrics']['rms_dbfs']}dBFS "
                f"peak={res['wav_metrics']['peak_dbfs']}dBFS clip={res['wav_metrics']['clipping_samples']}"
            )

    cpu_peak_rss_mb = peak_rss_mb()
    del model_cpu, codec_cpu
    gc.collect()

    print("=== [5/5] Benchmarking CUDA (BF16 model / FP32 codec, bounded memory) ===")
    gpu_status: dict[str, Any] = {}
    gpu_runs: list[dict[str, Any]] = []
    gpu_peak_alloc_mb: float | None = None
    gpu_peak_reserved_mb: float | None = None
    try:
        gpu_status = configure_cuda_safety(args.cuda_memory_fraction)
        if gpu_status.get("cuda_available"):
            torch.cuda.reset_peak_memory_stats()
            model_gpu, codec_gpu, _, _ = load_qwen3_models(
                device="cuda", model_dtype=torch.bfloat16
            )
            _ = synthesize_one(
                model=model_gpu,
                codec=codec_gpu,
                tokenizer=tokenizer,
                ref_wav_24k=en_wav,
                target_text="Warmup.",
                language="english",
                mode="xvector",
                device="cuda",
                do_sample=True,
                repetition_penalty=args.repetition_penalty,
                max_new_tokens=16,
                seed=args.seed,
            )
            for pair_id, rtag, lang, target_text in BENCH_PAIRS:
                ref_wav, ref_text, _ = ref_map[rtag]
                for mode in ("xvector", "icl"):
                    case_id = f"{pair_id}_{mode}"
                    res = synthesize_one(
                        model=model_gpu,
                        codec=codec_gpu,
                        tokenizer=tokenizer,
                        ref_wav_24k=ref_wav,
                        target_text=target_text,
                        language=lang,
                        mode=mode,
                        ref_text=ref_text if mode == "icl" else None,
                        device="cuda",
                        do_sample=True,
                        temperature=0.9,
                        top_k=50,
                        top_p=1.0,
                        repetition_penalty=args.repetition_penalty,
                        subtalker_dosample=True,
                        subtalker_temperature=0.9,
                        subtalker_top_k=50,
                        subtalker_top_p=1.0,
                        min_new_tokens=2,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                    )
                    wav_path = args.samples_dir / f"cuda_{case_id}.wav"
                    sf.write(str(wav_path), np.clip(res["wav"], -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
                    row = {
                        "case_id": case_id,
                        "pair_id": pair_id,
                        "device": "cuda",
                        "model_dtype": "bfloat16",
                        "codec_dtype": "float32",
                        "mode": mode,
                        "ref_lang": rtag,
                        "target_lang": lang,
                        "target_text": target_text,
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
                    gpu_runs.append(row)
                    print(
                        f"  [GPU] {case_id:24s}: frames={res['gen_frames']:3d} eos={str(res['eos_hit']):5s} "
                        f"dur={res['out_duration_s']:.2f}s wall={res['timings_ms']['total_ms']:.0f}ms "
                        f"rtf={res['rtf']:.3f} rms={res['wav_metrics']['rms_dbfs']}dBFS "
                        f"peak={res['wav_metrics']['peak_dbfs']}dBFS clip={res['wav_metrics']['clipping_samples']}"
                    )
            gpu_peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
            gpu_peak_reserved_mb = round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2)
            del model_gpu, codec_gpu
            gc.collect()
            torch.cuda.empty_cache()
    except Exception as exc:
        gpu_status["error"] = f"{type(exc).__name__}: {exc}"
        gpu_status["meminfo_after_error_mb"] = read_meminfo_mb()
        print(f"  [GPU] failed: {gpu_status['error']}")

    def _mean_rtf(rows: list[dict[str, Any]]) -> float | None:
        vals = [r["rtf"] for r in rows if r["out_duration_s"] > 0 and math.isfinite(r["rtf"])]
        return round(sum(vals) / len(vals), 4) if vals else None

    bench = {
        "schema_version": 1,
        "model_repo": DEFAULT_QWEN3_REPO,
        "model_revision": DEFAULT_QWEN3_REV,
        "sampling_config": {
            "do_sample": True,
            "repetition_penalty": args.repetition_penalty,
            "temperature": 0.9,
            "top_k": 50,
            "top_p": 1.0,
            "subtalker_dosample": True,
            "subtalker_temperature": 0.9,
            "subtalker_top_k": 50,
            "subtalker_top_p": 1.0,
            "min_new_tokens": 2,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
            "non_streaming_mode": False,
        },
        "host": {
            "arch": platform.machine(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cpu_threads": args.threads,
            "meminfo_final_mb": read_meminfo_mb(),
        },
        "cpu_summary": {
            "model_dtype": "float32",
            "codec_dtype": "float32",
            "mean_rtf_all": _mean_rtf(cpu_runs),
            "mean_rtf_xvector": _mean_rtf([r for r in cpu_runs if r["mode"] == "xvector"]),
            "mean_rtf_icl": _mean_rtf([r for r in cpu_runs if r["mode"] == "icl"]),
            "peak_rss_mb": cpu_peak_rss_mb,
            "num_runs": len(cpu_runs),
        },
        "gpu_summary": {
            "status": gpu_status,
            "model_dtype": "bfloat16",
            "codec_dtype": "float32",
            "mean_rtf_all": _mean_rtf(gpu_runs),
            "mean_rtf_xvector": _mean_rtf([r for r in gpu_runs if r["mode"] == "xvector"]),
            "mean_rtf_icl": _mean_rtf([r for r in gpu_runs if r["mode"] == "icl"]),
            "peak_cuda_allocated_mb": gpu_peak_alloc_mb,
            "peak_cuda_reserved_mb": gpu_peak_reserved_mb,
            "overall_peak_rss_mb": peak_rss_mb(),
            "num_runs": len(gpu_runs),
        },
        "m5_comparison": summarize_m5_comparison(args.m5_benchmark_json, cpu_runs, gpu_runs),
        "cpu_runs": cpu_runs,
        "gpu_runs": gpu_runs,
    }
    bench_path = args.samples_dir / "benchmark.json"
    bench_path.write_text(json.dumps(bench, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done. Wrote {bench_path}, {specs_path}, and fixtures under {args.fixtures_dir}")


if __name__ == "__main__":
    main()
