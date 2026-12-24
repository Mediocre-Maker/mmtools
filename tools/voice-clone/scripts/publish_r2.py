#!/usr/bin/env python3
"""Secret-free Cloudflare R2 uploader for content-addressed voice-clone bundles.

Verification and `--dry-run` use only the Python standard library and require no
credentials. Live uploads lazy-import `boto3` / `botocore` and read credentials
strictly from environment variables:
  R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY,
  R2_BUCKET (default: mm-models), R2_PREFIX (default: voice-clone),
  R2_ENDPOINT_URL (optional override).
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
IMMUTABLE_CACHE_CONTROL = "public, max-age=31536000, immutable"
MANIFEST_CACHE_CONTROL = "public, max-age=300"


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
    seen_rel: set[str],
    seen_local_shas: dict[str, str],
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
        if not rel_inner or expected_bytes <= 0 or len(expected_sha) != 64:
            raise ValueError(f"Invalid shard entry in {remote_prefix}/manifest.json: {shard}")
        rel = f"{remote_prefix}/{rel_inner}"
        if rel in seen_rel:
            raise ValueError(f"Duplicate shard path in upload plan: {rel}")
        seen_rel.add(rel)
        if pkg_label == "codec" and expected_sha in seen_local_shas:
            raise ValueError(
                f"Duplicate shared 12Hz codec shard SHA-256 in upload plan: {expected_sha} "
                f"({seen_local_shas[expected_sha]} and {rel})"
            )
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
            seen_local_shas[actual_sha] = rel
        out.append(
            {
                "rel_path": rel,
                "local_path": str(fpath),
                "bytes": actual_bytes,
                "sha256": actual_sha,
                "content_type": "application/octet-stream",
                "cache_control": IMMUTABLE_CACHE_CONTROL,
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


def verify_and_plan_bundle(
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
        raise ValueError(
            "Bundle shared_codec_12hz.upstream_safetensors_sha256 mismatch: "
            f"got {shared.get('upstream_safetensors_sha256')}"
        )

    seen_rel: set[str] = set()
    seen_codec_shas: dict[str, str] = {}
    codec_manifest, codec_shards = collect_package_shards(
        root / "codec", "codec", "codec", seen_rel, seen_codec_shas
    )
    codec_shared = codec_manifest.get("shared_codec_12hz") or {}
    if codec_shared.get("upstream_safetensors_sha256") != EXPECTED_SHARED_CODEC_SHA256:
        raise ValueError("Codec manifest is missing verified shared 12Hz codec identity")

    lm_manifest, lm_shards = collect_package_shards(
        root / "lm", "lm", "lm", seen_rel, seen_codec_shas
    )
    shards: list[dict[str, Any]] = list(codec_shards) + list(lm_shards)
    models: list[str] = []
    lm_kind = lm_manifest.get("package_kind", "m5-tts-lm")
    models.append("qwen3-tts-0.6b" if lm_kind == "qwen3-tts-lm" else "m5-tts-50m")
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

    # Optional coexisting Qwen3-TTS-0.6B sub-bundle (either staged inside weights_dir or via --qwen3-dir).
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
            qwen_lm_root, "qwen3-tts-0.6b/lm", "qwen3-tts-0.6b-lm", seen_rel, seen_codec_shas
        )
        if q_manifest.get("package_kind") != "qwen3-tts-lm":
            raise ValueError(
                f"Expected qwen3-tts-lm package_kind in {qwen_lm_root / 'manifest.json'}, got {q_manifest.get('package_kind')}"
            )
        shards.extend(q_shards)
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

    # Optional coexisting GPT-SoVITS v2ProPlus sub-bundle (staged under gpt-sovits-v2proplus/ or via --gptsovits-dir).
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
            gsv_root, "gpt-sovits-v2proplus", "gpt-sovits-v2proplus", seen_rel, seen_codec_shas
        )
        shards.extend(gsv_shards)
        if "gpt-sovits-v2proplus" not in models:
            models.append("gpt-sovits-v2proplus")
        lm_shard_counts["gpt-sovits-v2proplus"] = len(gsv_shards)
        metadata_specs.extend(
            [
                ("gpt-sovits-v2proplus/config.json", gsv_root / "config.json"),
                ("gpt-sovits-v2proplus/manifest.json", gsv_root / "manifest.json"),
            ]
        )

    # Deduplicate safety assertion for shared 12Hz codec shards.
    codec_upload_paths = [item["rel_path"] for item in shards if item["package"] == "codec"]
    duplicate_codec_uploads = len(codec_upload_paths) - len(set(codec_upload_paths))
    if duplicate_codec_uploads != 0:
        raise ValueError(f"Detected {duplicate_codec_uploads} duplicate shared 12Hz codec uploads")

    metadata_files: list[dict[str, Any]] = []
    for rel, fpath in metadata_specs:
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing required companion/manifest file: {fpath}")
        json.loads(fpath.read_text(encoding="utf-8"))
        digest, size = sha256_file(fpath)
        metadata_files.append(
            {
                "rel_path": rel,
                "local_path": str(fpath),
                "bytes": size,
                "sha256": digest,
                "content_type": "application/json",
                "cache_control": MANIFEST_CACHE_CONTROL,
                "kind": "manifest",
            }
        )

    # Upload immutable shards FIRST, then manifests/configs LAST for atomic visibility.
    planned = shards + metadata_files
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
        "shard_count": len(shards),
        "metadata_count": len(metadata_files),
        "total_files": len(planned),
        "total_bytes": sum(item["bytes"] for item in planned),
        "shard_bytes": sum(item["bytes"] for item in shards),
        "metadata_bytes": sum(item["bytes"] for item in metadata_files),
    }
    return summary, planned


def load_and_validate_cors(cors_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(cors_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        rules = raw
    elif isinstance(raw, dict) and isinstance(raw.get("rules"), list):
        rules = raw["rules"]
    else:
        raise ValueError("CORS JSON must be a rule list or an object with a 'rules' array")
    if not rules:
        raise ValueError("CORS JSON contains no rules")
    normalized: list[dict[str, Any]] = []
    for rule in rules:
        if "AllowedOrigins" in rule:
            normalized.append(
                {
                    "AllowedOrigins": list(rule["AllowedOrigins"]),
                    "AllowedMethods": list(rule["AllowedMethods"]),
                    "AllowedHeaders": list(rule.get("AllowedHeaders", [])),
                    "ExposeHeaders": list(rule.get("ExposeHeaders", [])),
                    "MaxAgeSeconds": int(rule.get("MaxAgeSeconds", 86400)),
                }
            )
        elif isinstance(rule.get("allowed"), dict):
            allowed = rule["allowed"]
            normalized.append(
                {
                    "AllowedOrigins": list(allowed["origins"]),
                    "AllowedMethods": list(allowed["methods"]),
                    "AllowedHeaders": list(allowed.get("headers", [])),
                    "ExposeHeaders": list(rule.get("exposeHeaders", [])),
                    "MaxAgeSeconds": int(rule.get("maxAgeSeconds", 86400)),
                }
            )
        else:
            raise ValueError(f"Unrecognized CORS rule shape: {rule}")
    return normalized


def join_key(prefix: str, rel_path: str) -> str:
    clean_prefix = prefix.strip("/")
    clean_rel = rel_path.lstrip("/")
    return f"{clean_prefix}/{clean_rel}" if clean_prefix else clean_rel


def upload_to_r2(
    planned: list[dict[str, Any]],
    bucket: str,
    prefix: str,
    cors_rules: list[dict[str, Any]] | None,
    force: bool,
) -> dict[str, Any]:
    account_id = os.environ.get("R2_ACCOUNT_ID", "").strip()
    access_key = os.environ.get("R2_ACCESS_KEY_ID", "").strip()
    secret_key = os.environ.get("R2_SECRET_ACCESS_KEY", "").strip()
    endpoint_url = os.environ.get("R2_ENDPOINT_URL", "").strip()
    if not endpoint_url:
        if not account_id:
            raise SystemExit("ERROR: Set R2_ACCOUNT_ID or R2_ENDPOINT_URL for live upload.")
        endpoint_url = f"https://{account_id}.r2.cloudflarestorage.com"
    if not access_key or not secret_key:
        raise SystemExit(
            "ERROR: Set R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY for live upload."
        )

    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError

    client = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
        config=Config(signature_version="s3v4"),
    )

    if cors_rules is not None:
        client.put_bucket_cors(Bucket=bucket, CORSConfiguration={"CORSRules": cors_rules})

    uploaded = 0
    skipped = 0
    for item in planned:
        key = join_key(prefix, item["rel_path"])
        if item["kind"] == "shard" and not force:
            try:
                head = client.head_object(Bucket=bucket, Key=key)
                if int(head.get("ContentLength", -1)) == item["bytes"]:
                    meta = head.get("Metadata") or {}
                    if meta.get("sha256", "").lower() == item["sha256"]:
                        skipped += 1
                        continue
            except ClientError as exc:
                code = str(exc.response.get("Error", {}).get("Code", ""))
                if code not in ("404", "NoSuchKey", "NotFound"):
                    raise

        with open(item["local_path"], "rb") as body:
            client.put_object(
                Bucket=bucket,
                Key=key,
                Body=body,
                ContentType=item["content_type"],
                CacheControl=item["cache_control"],
                Metadata={"sha256": item["sha256"]},
            )
        uploaded += 1

    return {"uploaded": uploaded, "skipped": skipped, "bucket": bucket, "prefix": prefix}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify and upload a chunked voice-clone model bundle to Cloudflare R2."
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
        "--bucket",
        default=os.environ.get("R2_BUCKET", "mm-models"),
        help="Target R2 bucket name (default: $R2_BUCKET or mm-models)",
    )
    parser.add_argument(
        "--prefix",
        default=os.environ.get("R2_PREFIX", "voice-clone"),
        help="Target R2 key prefix (default: $R2_PREFIX or voice-clone)",
    )
    parser.add_argument(
        "--cors-file",
        default=None,
        help="Optional CORS JSON file to validate (dry-run) or apply (live upload)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-upload immutable shards even when matching SHA-256 metadata exists",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify manifests and shard SHA-256 digests on disk and print upload plan without credentials",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = parser.parse_args()

    qwen3_dir = Path(args.qwen3_dir) if args.qwen3_dir else None
    gptsovits_dir = Path(args.gptsovits_dir) if args.gptsovits_dir else None
    summary, planned = verify_and_plan_bundle(
        Path(args.weights_dir), qwen3_dir=qwen3_dir, gptsovits_dir=gptsovits_dir
    )
    cors_rules: list[dict[str, Any]] | None = None
    if args.cors_file:
        cors_rules = load_and_validate_cors(Path(args.cors_file))

    entries = [
        {
            "key": join_key(args.prefix, item["rel_path"]),
            "bytes": item["bytes"],
            "sha256": item["sha256"],
            "content_type": item["content_type"],
            "cache_control": item["cache_control"],
            "kind": item["kind"],
        }
        for item in planned
    ]

    if args.dry_run:
        payload = {
            "ok": True,
            "mode": "dry-run",
            "bucket": args.bucket,
            "prefix": args.prefix.strip("/"),
            "cors_rules_validated": len(cors_rules) if cors_rules is not None else 0,
            "summary": summary,
            "files": entries,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"[R2 DRY-RUN] Verified {summary['total_files']} files "
                f"({summary['shard_count']} shards, {summary['metadata_count']} metadata JSONs, "
                f"{summary['total_bytes']} bytes / {summary['total_bytes'] / (1024 * 1024):.2f} MiB)"
            )
            print(f"Target bucket: {args.bucket} | prefix: {args.prefix.strip('/')}")
            print(f"Shared 12Hz codec SHA-256: {summary['shared_codec_12hz_sha256']}")
            print(
                f"Models: {', '.join(summary['models'])} | "
                f"shared_codec_duplicate_uploads={summary['shared_codec_duplicate_uploads']} | "
                f"roberta_files={summary['roberta_files']}"
            )
            if cors_rules is not None:
                print(f"CORS rules validated: {len(cors_rules)}")
            print("Upload order (shards first, manifests last):")
            for entry in entries:
                print(
                    f"  {entry['key']} | {entry['bytes']} B | "
                    f"Content-Type: {entry['content_type']} | "
                    f"Cache-Control: {entry['cache_control']} | "
                    f"sha256={entry['sha256'][:16]}..."
                )
        return 0

    result = upload_to_r2(planned, args.bucket, args.prefix, cors_rules, args.force)
    if args.json:
        print(json.dumps({"ok": True, "mode": "upload", "summary": summary, **result}, indent=2))
    else:
        print(
            f"[R2 UPLOAD] Done: uploaded={result['uploaded']} skipped={result['skipped']} "
            f"bucket={result['bucket']} prefix={result['prefix']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
