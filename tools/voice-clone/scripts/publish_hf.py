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


def verify_bundle(weights_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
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

    codec_manifest = load_json(root / "codec" / "manifest.json")
    lm_manifest = load_json(root / "lm" / "manifest.json")
    codec_shared = codec_manifest.get("shared_codec_12hz") or {}
    if codec_shared.get("upstream_safetensors_sha256") != EXPECTED_SHARED_CODEC_SHA256:
        raise ValueError("Codec manifest is missing verified shared 12Hz codec identity")

    files: list[dict[str, Any]] = []
    seen: set[str] = set()
    for pkg_name, pkg_manifest in (("codec", codec_manifest), ("lm", lm_manifest)):
        shard_list = pkg_manifest.get("shards")
        if not isinstance(shard_list, list) or not shard_list:
            raise ValueError(f"{pkg_name}/manifest.json has no shards")
        for shard in shard_list:
            rel_inner = str(shard.get("path", "")).lstrip("/")
            expected_bytes = int(shard.get("bytes", -1))
            expected_sha = str(shard.get("sha256", "")).lower()
            rel = f"{pkg_name}/{rel_inner}"
            if rel in seen:
                raise ValueError(f"Duplicate shard path: {rel}")
            seen.add(rel)
            fpath = root / rel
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
            files.append(
                {
                    "path_in_repo": rel,
                    "local_path": str(fpath),
                    "bytes": actual_bytes,
                    "sha256": actual_sha,
                    "kind": "shard",
                }
            )

    for rel in (
        "codec/config.json",
        "lm/config.json",
        "lm/conditioning.json",
        "lm/tokenizer/tokenizer.json",
        "codec/manifest.json",
        "lm/manifest.json",
        "manifest.json",
    ):
        fpath = root / rel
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
        "shared_codec_12hz_sha256": EXPECTED_SHARED_CODEC_SHA256,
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
  - fr
tags:
  - tts
  - voice-cloning
  - webgpu
  - wasm
  - quantized
base_model:
  - ASLP-lab/M5-TTS-50M-VoiceClone
  - ASLP-lab/M5-TTS-Audio-Tokenizer
  - Qwen/Qwen3-TTS-Tokenizer-12Hz
---

# {repo_id}

Content-addressed quantized (`{summary['dtype']}`, group size `{summary['group_size']}`, schema `v{summary['schema_version']}`) mirror bundle for the clean-room MIT Rust + Burn (`0.22.1`) browser voice-cloning demo in [`Mediocre-Maker/mmtools`]({MMTOOLS_REPO_URL}).

- **Primary CDN**: `https://models.mediocremaker.org/voice-clone`
- **Mirror Fallback**: `https://huggingface.co/{repo_id}/resolve/main`
- **Total Size**: `{summary['total_bytes']}` bytes (`{total_mib:.2f} MiB` across `{summary['file_count']}` files, `{summary['shard_count']}` binary shards)
- **Shared 12Hz Audio Tokenizer SHA-256**: `{summary['shared_codec_12hz_sha256']}`

## License & Attribution

- **Pretrained Model Weights & Tokenizer (`Apache-2.0`)**:
  - [`ASLP-lab/M5-TTS-50M-VoiceClone`](https://huggingface.co/ASLP-lab/M5-TTS-50M-VoiceClone) (revision `22a225e506c7f107503103fd386092f76af5bc5b`, upstream `model.safetensors` SHA-256 `6c1ac8578aafb07d444e284c76d16d6529e87e1971189c76ff1795bf1252d623`)
  - [`ASLP-lab/M5-TTS-Audio-Tokenizer`](https://huggingface.co/ASLP-lab/M5-TTS-Audio-Tokenizer) (revision `1466860350eac199280b6eaa8e90e55dc5cf051e`) / byte-identical [`Qwen/Qwen3-TTS-Tokenizer-12Hz`](https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz) (revision `7dd38ad4e9bad454aae9cd937d0cd577604fe229`)
- **Inference Runtime & Web Demo (`MIT`)**: [`Mediocre-Maker/mmtools`]({MMTOOLS_REPO_URL}) (`tools/voice-clone/`).

All weights in this mirror are derived via deterministic quantization (`voice-cli prep --dtype {summary['dtype']} --group-size {summary['group_size']}`) from the Apache-2.0 upstream checkpoints above.

## SHA-256 Verification Inventory

{table_md}
"""


def validate_model_card(card: str) -> None:
    if not card.startswith("---\n") or "\n---\n" not in card[4:]:
        raise ValueError("Generated model card is missing valid YAML frontmatter fences")
    frontmatter = card[4:].split("\n---\n", 1)[0]
    for required in (
        "license: apache-2.0",
        "pipeline_tag: text-to-speech",
        "base_model:",
        "ASLP-lab/M5-TTS-50M-VoiceClone",
        "ASLP-lab/M5-TTS-Audio-Tokenizer",
        "Qwen/Qwen3-TTS-Tokenizer-12Hz",
    ):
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
    parser.add_argument("--weights-dir", required=True, help="Path to voice-cli prep bundle dir")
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

    summary, files = verify_bundle(Path(args.weights_dir))
    model_card = generate_model_card(args.repo_id, summary, files)
    validate_model_card(model_card)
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
