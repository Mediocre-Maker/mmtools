#!/usr/bin/env python3
"""Secret-free Hugging Face Hub mirror uploader for voice-clone bundles.

Verification, model card generation, and `--dry-run` use only the Python
standard library and require no credentials. Live uploads lazy-import
`huggingface_hub` and read `HF_TOKEN` strictly from environment variables:
  HF_TOKEN (required for live upload),
  HF_REPO_ID (default: Mediocre-Maker/voice-clone-weights).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

EXPECTED_SCHEMA_VERSION = 2
EXPECTED_SHARED_CODEC_SHA256 = (
    "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258"
)
EXPECTED_GSV_STAGES = ["cnhubert", "eres2netv2", "t2s", "sovits"]
DEFAULT_HF_REPO_ID = "Mediocre-Maker/voice-clone-weights"
MMTOOLS_REPO_URL = "https://github.com/Mediocre-Maker/mmtools"


def sha256_file(path: Path) -> tuple[str, int]:
    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
            total += len(chunk)
    return hasher.hexdigest(), total


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def collect_package_shards(
    pkg_root: Path,
    remote_prefix: str,
    pkg_label: str,
    seen: set[str],
    seen_codec_shas: dict[str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = load_json(pkg_root / "manifest.json")
    shard_list = manifest.get("shards")
    if not isinstance(shard_list, list) or not shard_list:
        raise ValueError(f"{remote_prefix}/manifest.json has no shards")
    out: list[dict[str, Any]] = []
    for shard in shard_list:
        rel_inner = str(shard.get("path", "")).lstrip("/")
        expected_bytes = int(shard.get("bytes", -1))
        expected_sha = str(shard.get("sha256", "")).lower()
        rel = f"{remote_prefix}/{rel_inner}"
        if rel in seen:
            raise ValueError(f"Duplicate shard path: {rel}")
        seen.add(rel)
        if pkg_label == "codec" and expected_sha in seen_codec_shas:
            raise ValueError(f"Duplicate shared 12Hz codec shard SHA-256: {expected_sha}")
        fpath = pkg_root / rel_inner
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing shard file: {fpath}")
        actual_sha, actual_bytes = sha256_file(fpath)
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Shard size mismatch for {rel}: expected {expected_bytes}, got {actual_bytes}"
            )
        if actual_sha != expected_sha:
            raise ValueError(
                f"Shard SHA-256 mismatch for {rel}: expected {expected_sha}, got {actual_sha}"
            )
        if pkg_label == "codec":
            seen_codec_shas[actual_sha] = rel
        out.append(
            {
                "path_in_repo": rel,
                "local_path": str(fpath),
                "bytes": actual_bytes,
                "sha256": actual_sha,
                "kind": "shard",
                "package": pkg_label,
            }
        )
    return manifest, out


def verify_codec_matches_shared(primary_codec_shards: list[dict[str, Any]], qwen_codec_root: Path) -> None:
    qwen_codec_manifest = load_json(qwen_codec_root / "manifest.json")
    shared = qwen_codec_manifest.get("shared_codec_12hz") or {}
    if shared.get("upstream_safetensors_sha256") != EXPECTED_SHARED_CODEC_SHA256:
        raise ValueError("Qwen3 codec manifest is missing verified shared 12Hz codec identity")
    primary_map = {s["sha256"]: s["bytes"] for s in primary_codec_shards}
    q_shards = qwen_codec_manifest.get("shards") or []
    if len(q_shards) != len(primary_codec_shards):
        raise ValueError(
            f"Shared 12Hz codec shard count mismatch: primary={len(primary_codec_shards)} vs qwen3={len(q_shards)}"
        )
    for shard in q_shards:
        rel_inner = str(shard.get("path", "")).lstrip("/")
        fpath = qwen_codec_root / rel_inner
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing Qwen3 codec shard: {fpath}")
        actual_sha, actual_bytes = sha256_file(fpath)
        if primary_map.get(actual_sha) != actual_bytes:
            raise ValueError(
                f"Qwen3 codec shard {rel_inner} ({actual_sha}) is not byte-identical to primary shared codec"
            )


def verify_and_validate_gsv(gsv_root: Path) -> tuple[dict[str, Any], dict[str, Any], int]:
    manifest = load_json(gsv_root / "manifest.json")
    cfg = load_json(gsv_root / "config.json")
    if manifest.get("schema_version") != EXPECTED_SCHEMA_VERSION:
        raise ValueError(
            f"GPT-SoVITS schema_version mismatch: {manifest.get('schema_version')} "
            f"(expected {EXPECTED_SCHEMA_VERSION})"
        )
    if manifest.get("package_kind") != "gpt-sovits-v2proplus":
        raise ValueError(
            f"Expected gpt-sovits-v2proplus package_kind in {gsv_root / 'manifest.json'}, "
            f"got {manifest.get('package_kind')}"
        )
    stage_names = [s.get("stage") for s in (manifest.get("stages") or [])]
    if stage_names != EXPECTED_GSV_STAGES:
        raise ValueError(
            f"GPT-SoVITS stages mismatch: {stage_names} (expected {EXPECTED_GSV_STAGES})"
        )
    if cfg.get("roberta_omitted") is not True:
        raise ValueError("GPT-SoVITS config.json must have roberta_omitted=true")
    tensor_names = [str(t.get("name", "")) for t in (manifest.get("tensors") or [])]
    bad_tensors = [
        n for n in tensor_names if "roberta" in n.lower() or "bert_proj.weight" in n.lower()
    ]
    if bad_tensors:
        raise ValueError(f"Forbidden RoBERTa tensors in GPT-SoVITS manifest: {bad_tensors[:5]}")
    if "t2s.bert_proj.bias" not in tensor_names:
        raise ValueError("GPT-SoVITS manifest is missing required t2s.bert_proj.bias")
    roberta_files = sum(1 for p in gsv_root.rglob("*") if p.is_file() and "roberta" in p.name.lower())
    if roberta_files != 0:
        raise ValueError(f"Forbidden RoBERTa files found under {gsv_root}")
    return manifest, cfg, roberta_files


def verify_bundle(
    weights_dir: Path, qwen3_dir: Path | None = None, gptsovits_dir: Path | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    root = weights_dir.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Weights directory does not exist: {root}")

    bundle_manifest = load_json(root / "manifest.json")
    if bundle_manifest.get("schema_version") != EXPECTED_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported bundle schema_version: {bundle_manifest.get('schema_version')} "
            f"(expected {EXPECTED_SCHEMA_VERSION})"
        )
    shared = bundle_manifest.get("shared_codec_12hz") or {}
    if shared.get("upstream_safetensors_sha256") != EXPECTED_SHARED_CODEC_SHA256:
        raise ValueError("Bundle shared_codec_12hz.upstream_safetensors_sha256 mismatch")

    seen: set[str] = set()
    seen_codec_shas: dict[str, str] = {}
    codec_manifest, codec_shards = collect_package_shards(
        root / "codec", "codec", "codec", seen, seen_codec_shas
    )
    codec_shared = codec_manifest.get("shared_codec_12hz") or {}
    if codec_shared.get("upstream_safetensors_sha256") != EXPECTED_SHARED_CODEC_SHA256:
        raise ValueError("Codec manifest is missing verified shared 12Hz codec identity")

    lm_manifest, lm_shards = collect_package_shards(
        root / "lm", "lm", "lm", seen, seen_codec_shas
    )
    files: list[dict[str, Any]] = list(codec_shards) + list(lm_shards)
    lm_kind = lm_manifest.get("package_kind", "m5-tts-lm")
    models: list[str] = ["qwen3-tts-0.6b" if lm_kind == "qwen3-tts-lm" else "m5-tts-50m"]
    lm_shard_counts: dict[str, int] = {models[0]: len(lm_shards)}

    metadata_specs: list[tuple[str, Path]] = [
        ("codec/config.json", root / "codec/config.json"),
        ("lm/config.json", root / "lm/config.json"),
        ("lm/tokenizer/tokenizer.json", root / "lm/tokenizer/tokenizer.json"),
        ("codec/manifest.json", root / "codec/manifest.json"),
        ("lm/manifest.json", root / "lm/manifest.json"),
        ("manifest.json", root / "manifest.json"),
    ]
    if lm_kind != "qwen3-tts-lm":
        metadata_specs.insert(2, ("lm/conditioning.json", root / "lm/conditioning.json"))
    elif (root / "lm/generation_config.json").is_file():
        metadata_specs.insert(2, ("lm/generation_config.json", root / "lm/generation_config.json"))

    qwen_lm_root: Path | None = None
    qwen_bundle_manifest_path: Path | None = None
    if qwen3_dir is not None:
        q_root = qwen3_dir.resolve()
        if not q_root.is_dir():
            raise FileNotFoundError(f"Qwen3 directory does not exist: {q_root}")
        verify_codec_matches_shared(codec_shards, q_root / "codec")
        qwen_lm_root = q_root / "lm"
        if (q_root / "manifest.json").is_file():
            qwen_bundle_manifest_path = q_root / "manifest.json"
    elif (root / "qwen3-tts-0.6b" / "lm" / "manifest.json").is_file():
        qwen_lm_root = root / "qwen3-tts-0.6b" / "lm"
        if (root / "qwen3-tts-0.6b" / "manifest.json").is_file():
            qwen_bundle_manifest_path = root / "qwen3-tts-0.6b" / "manifest.json"

    if qwen_lm_root is not None:
        q_manifest, q_shards = collect_package_shards(
            qwen_lm_root, "qwen3-tts-0.6b/lm", "qwen3-tts-0.6b-lm", seen, seen_codec_shas
        )
        if q_manifest.get("package_kind") != "qwen3-tts-lm":
            raise ValueError(
                f"Expected qwen3-tts-lm package_kind in {qwen_lm_root / 'manifest.json'}, got {q_manifest.get('package_kind')}"
            )
        files.extend(q_shards)
        if "qwen3-tts-0.6b" not in models:
            models.append("qwen3-tts-0.6b")
        lm_shard_counts["qwen3-tts-0.6b"] = len(q_shards)
        metadata_specs.extend(
            [
                ("qwen3-tts-0.6b/lm/config.json", qwen_lm_root / "config.json"),
                ("qwen3-tts-0.6b/lm/tokenizer/tokenizer.json", qwen_lm_root / "tokenizer/tokenizer.json"),
                ("qwen3-tts-0.6b/lm/manifest.json", qwen_lm_root / "manifest.json"),
            ]
        )
        if (qwen_lm_root / "generation_config.json").is_file():
            metadata_specs.append(
                ("qwen3-tts-0.6b/lm/generation_config.json", qwen_lm_root / "generation_config.json")
            )
        if qwen_bundle_manifest_path is not None:
            metadata_specs.append(("qwen3-tts-0.6b/manifest.json", qwen_bundle_manifest_path))

    gsv_root: Path | None = None
    if gptsovits_dir is not None:
        gsv_root = gptsovits_dir.resolve()
        if not gsv_root.is_dir():
            raise FileNotFoundError(f"GPT-SoVITS directory does not exist: {gsv_root}")
    elif (root / "gpt-sovits-v2proplus" / "manifest.json").is_file():
        gsv_root = root / "gpt-sovits-v2proplus"

    roberta_files = 0
    if gsv_root is not None:
        _, _, r_files = verify_and_validate_gsv(gsv_root)
        roberta_files += r_files
        _, gsv_shards = collect_package_shards(
            gsv_root, "gpt-sovits-v2proplus", "gpt-sovits-v2proplus", seen, seen_codec_shas
        )
        files.extend(gsv_shards)
        if "gpt-sovits-v2proplus" not in models:
            models.append("gpt-sovits-v2proplus")
        lm_shard_counts["gpt-sovits-v2proplus"] = len(gsv_shards)
        metadata_specs.extend(
            [
                ("gpt-sovits-v2proplus/config.json", gsv_root / "config.json"),
                ("gpt-sovits-v2proplus/manifest.json", gsv_root / "manifest.json"),
            ]
        )

    codec_paths = [f["path_in_repo"] for f in files if f.get("package") == "codec"]
    duplicate_codec_uploads = len(codec_paths) - len(set(codec_paths))
    if duplicate_codec_uploads != 0:
        raise ValueError(f"Detected {duplicate_codec_uploads} duplicate shared 12Hz codec uploads")

    for rel, fpath in metadata_specs:
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing required companion/manifest file: {fpath}")
        json.loads(fpath.read_text(encoding="utf-8"))
        digest, size = sha256_file(fpath)
        files.append(
            {
                "path_in_repo": rel,
                "local_path": str(fpath),
                "bytes": size,
                "sha256": digest,
                "kind": "manifest",
            }
        )

    summary = {
        "weights_dir": str(root),
        "schema_version": bundle_manifest["schema_version"],
        "dtype": bundle_manifest.get("dtype"),
        "group_size": bundle_manifest.get("group_size"),
        "models": models,
        "shared_codec_12hz_sha256": EXPECTED_SHARED_CODEC_SHA256,
        "codec_shard_count": len(codec_shards),
        "lm_shard_counts": lm_shard_counts,
        "shared_codec_duplicate_uploads": duplicate_codec_uploads,
        "roberta_files": roberta_files,
        "file_count": len(files),
        "total_bytes": sum(f["bytes"] for f in files),
        "shard_count": sum(1 for f in files if f["kind"] == "shard"),
    }
    return summary, files


def generate_model_card(
    repo_id: str,
    summary: dict[str, Any],
    files: list[dict[str, Any]],
) -> str:
    total_mib = summary["total_bytes"] / (1024 * 1024)
    has_qwen3 = "qwen3-tts-0.6b" in summary.get("models", [])
    has_gsv = "gpt-sovits-v2proplus" in summary.get("models", [])
    extra_base = ""
    if has_qwen3:
        extra_base += "\n  - Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    if has_gsv:
        extra_base += (
            "\n  - lj1995/GPT-SoVITS"
            "\n  - TencentGameMate/chinese-hubert-base"
            "\n  - iic/speech_eres2netv2w24s4ep4_sv_zh-cn_16k-common"
        )
    extra_lang = "\n  - ru\n  - pt\n  - es\n  - it" if has_qwen3 else ""
    extra_attr = (
        "\n  - [`Qwen/Qwen3-TTS-12Hz-0.6B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) "
        "(revision `5d83992436eae1d760afd27aff78a71d676296fc`, upstream `model.safetensors` SHA-256 "
        "`180b3b10eb1c9f1b4db7806d5475bae3071c0243c299d49926bab1da3b6946f6`)"
        if has_qwen3
        else ""
    )
    if has_gsv:
        extra_attr += (
            "\n  - [`lj1995/GPT-SoVITS`](https://huggingface.co/lj1995/GPT-SoVITS) `v2ProPlus` (`MIT`, `32 kHz`, "
            "RoBERTa omitted for non-Chinese KO/EN inference; `t2s.bert_proj.bias` retained) with "
            "[`TencentGameMate/chinese-hubert-base`](https://huggingface.co/TencentGameMate/chinese-hubert-base) (`MIT`) "
            "and [`iic/speech_eres2netv2w24s4ep4_sv_zh-cn_16k-common`](https://huggingface.co/iic/speech_eres2netv2w24s4ep4_sv_zh-cn_16k-common) (`Apache-2.0`)"
        )
    table_lines = [
        "| File | Bytes | SHA-256 |",
        "| --- | ---: | --- |",
    ]
    for item in files:
        table_lines.append(
            f"| `{item['path_in_repo']}` | `{item['bytes']}` | `{item['sha256']}` |"
        )
    table_md = "\n".join(table_lines)

    return f"""---
license: apache-2.0
library_name: burn
pipeline_tag: text-to-speech
language:
  - en
  - ko
  - zh
  - ja
  - de
  - fr{extra_lang}
tags:
  - tts
  - voice-cloning
  - webgpu
  - wasm
  - quantized
base_model:
  - ASLP-lab/M5-TTS-50M-VoiceClone
  - ASLP-lab/M5-TTS-Audio-Tokenizer
  - Qwen/Qwen3-TTS-Tokenizer-12Hz{extra_base}
---

# {repo_id}

Content-addressed quantized (`{summary['dtype']}`, group size `{summary['group_size']}`, schema `v{summary['schema_version']}`) mirror bundle for the clean-room MIT Rust + Burn (`0.22.1`) browser voice-cloning demo in [`Mediocre-Maker/mmtools`]({MMTOOLS_REPO_URL}).

- **Included Models**: `{', '.join(summary['models'])}`
- **Primary CDN**: `https://models.mediocremaker.org/voice-clone`
- **Mirror Fallback**: `https://huggingface.co/{repo_id}/resolve/main`
- **Total Size**: `{summary['total_bytes']}` bytes (`{total_mib:.2f} MiB` across `{summary['file_count']}` files, `{summary['shard_count']}` unique binary shards; `0` duplicated shared 12Hz codec shards)
- **Shared 12Hz Audio Tokenizer SHA-256**: `{summary['shared_codec_12hz_sha256']}`

## License & Attribution

- **Pretrained Model Weights & Tokenizer (`Apache-2.0`)**:
  - [`ASLP-lab/M5-TTS-50M-VoiceClone`](https://huggingface.co/ASLP-lab/M5-TTS-50M-VoiceClone) (revision `22a225e506c7f107503103fd386092f76af5bc5b`, upstream `model.safetensors` SHA-256 `6c1ac8578aafb07d444e284c76d16d6529e87e1971189c76ff1795bf1252d623`){extra_attr}
  - [`ASLP-lab/M5-TTS-Audio-Tokenizer`](https://huggingface.co/ASLP-lab/M5-TTS-Audio-Tokenizer) (revision `1466860350eac199280b6eaa8e90e55dc5cf051e`) / byte-identical [`Qwen/Qwen3-TTS-Tokenizer-12Hz`](https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz) (revision `7dd38ad4e9bad454aae9cd937d0cd577604fe229`)
- **Inference Runtime & Web Demo (`MIT`)**: [`Mediocre-Maker/mmtools`]({MMTOOLS_REPO_URL}) (`tools/voice-clone/`).

All weights in this mirror are derived via deterministic quantization (`voice-cli prep --dtype {summary['dtype']} --group-size {summary['group_size']}`) from the Apache-2.0 upstream checkpoints above.

## SHA-256 Verification Inventory

{table_md}
"""


def validate_model_card(card: str, has_qwen3: bool = False, has_gsv: bool = False) -> None:
    if not card.startswith("---\n") or "\n---\n" not in card[4:]:
        raise ValueError("Generated model card is missing valid YAML frontmatter fences")
    frontmatter = card[4:].split("\n---\n", 1)[0]
    required_list = [
        "license: apache-2.0",
        "pipeline_tag: text-to-speech",
        "base_model:",
        "ASLP-lab/M5-TTS-50M-VoiceClone",
        "ASLP-lab/M5-TTS-Audio-Tokenizer",
        "Qwen/Qwen3-TTS-Tokenizer-12Hz",
    ]
    if has_qwen3:
        required_list.append("Qwen/Qwen3-TTS-12Hz-0.6B-Base")
    if has_gsv:
        required_list.extend(
            [
                "lj1995/GPT-SoVITS",
                "TencentGameMate/chinese-hubert-base",
                "iic/speech_eres2netv2w24s4ep4_sv_zh-cn_16k-common",
            ]
        )
    for required in required_list:
        if required not in frontmatter:
            raise ValueError(f"Generated model card frontmatter missing: {required}")
    for required_body in (MMTOOLS_REPO_URL, EXPECTED_SHARED_CODEC_SHA256, "## SHA-256 Verification Inventory"):
        if required_body not in card:
            raise ValueError(f"Generated model card body missing: {required_body}")


def upload_to_hf(
    repo_id: str,
    revision: str,
    files: list[dict[str, Any]],
    card_bytes: bytes,
    summary: dict[str, Any],
) -> dict[str, Any]:
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit("ERROR: Set HF_TOKEN environment variable for live Hugging Face upload.")

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

    operations = [
        CommitOperationAdd(path_in_repo=item["path_in_repo"], path_or_fileobj=item["local_path"])
        for item in files
    ]
    operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card_bytes))

    commit_info = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        operations=operations,
        commit_message=(
            f"Mirror voice-clone {summary['dtype']} bundle "
            f"(schema v{summary['schema_version']}, {summary['shard_count']} shards)"
        ),
    )
    return {"repo_id": repo_id, "revision": revision, "commit_url": str(commit_info.commit_url)}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify and mirror a chunked voice-clone model bundle to Hugging Face Hub."
    )
    parser.add_argument("--weights-dir", required=True, help="Path to primary/coexisting voice-cli prep bundle dir")
    parser.add_argument(
        "--qwen3-dir",
        default=None,
        help="Optional Qwen3-TTS-0.6B prep bundle dir to coexist under qwen3-tts-0.6b/lm/ sharing codec/",
    )
    parser.add_argument(
        "--gptsovits-dir",
        default=None,
        help="Optional GPT-SoVITS v2ProPlus chunked prep dir to coexist under gpt-sovits-v2proplus/",
    )
    parser.add_argument(
        "--repo-id",
        default=os.environ.get("HF_REPO_ID", DEFAULT_HF_REPO_ID),
        help=f"Target HF model repo (default: $HF_REPO_ID or {DEFAULT_HF_REPO_ID})",
    )
    parser.add_argument("--revision", default="main", help="Target branch/revision (default: main)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify manifests/SHA-256 digests and preview generated model card without credentials",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = parser.parse_args()

    qwen3_dir = Path(args.qwen3_dir) if args.qwen3_dir else None
    gptsovits_dir = Path(args.gptsovits_dir) if args.gptsovits_dir else None
    summary, files = verify_bundle(
        Path(args.weights_dir), qwen3_dir=qwen3_dir, gptsovits_dir=gptsovits_dir
    )
    model_card = generate_model_card(args.repo_id, summary, files)
    validate_model_card(
        model_card,
        has_qwen3="qwen3-tts-0.6b" in summary.get("models", []),
        has_gsv="gpt-sovits-v2proplus" in summary.get("models", []),
    )
    card_bytes = model_card.encode("utf-8")
    card_sha = hashlib.sha256(card_bytes).hexdigest()

    planned_list = [
        {
            "path_in_repo": item["path_in_repo"],
            "bytes": item["bytes"],
            "sha256": item["sha256"],
            "kind": item["kind"],
        }
        for item in files
    ] + [
        {
            "path_in_repo": "README.md",
            "bytes": len(card_bytes),
            "sha256": card_sha,
            "kind": "model-card",
        }
    ]

    if args.dry_run:
        payload = {
            "ok": True,
            "mode": "dry-run",
            "repo_id": args.repo_id,
            "revision": args.revision,
            "summary": summary,
            "files": planned_list,
            "model_card_preview": model_card,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"[HF DRY-RUN] Verified {len(files)} bundle files + generated README.md "
                f"({len(planned_list)} total files, {summary['total_bytes'] + len(card_bytes)} bytes)"
            )
            print(f"Target HF repo: {args.repo_id}@{args.revision}")
            print("Planned upload file list:")
            for entry in planned_list:
                print(
                    f"  {entry['path_in_repo']} | {entry['bytes']} B | "
                    f"sha256={entry['sha256'][:16]}..."
                )
            print("\n--- MODEL CARD PREVIEW (README.md) ---")
            print(model_card.strip())
            print("--- END MODEL CARD PREVIEW ---")
        return 0

    result = upload_to_hf(args.repo_id, args.revision, files, card_bytes, summary)
    if args.json:
        print(json.dumps({"ok": True, "mode": "upload", "summary": summary, **result}, indent=2))
    else:
        print(f"[HF UPLOAD] Done: {result['commit_url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
