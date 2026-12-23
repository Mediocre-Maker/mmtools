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


def verify_and_plan_bundle(weights_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    root = weights_dir.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Weights directory does not exist: {root}")

    bundle_manifest_path = root / "manifest.json"
    bundle_manifest = load_json(bundle_manifest_path)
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

    codec_manifest_path = root / "codec" / "manifest.json"
    lm_manifest_path = root / "lm" / "manifest.json"
    codec_manifest = load_json(codec_manifest_path)
    lm_manifest = load_json(lm_manifest_path)

    codec_shared = codec_manifest.get("shared_codec_12hz") or {}
    if codec_shared.get("upstream_safetensors_sha256") != EXPECTED_SHARED_CODEC_SHA256:
        raise ValueError("Codec manifest is missing verified shared 12Hz codec identity")

    shards: list[dict[str, Any]] = []
    seen_rel: set[str] = set()
    for pkg_name, pkg_manifest in (("codec", codec_manifest), ("lm", lm_manifest)):
        shard_list = pkg_manifest.get("shards")
        if not isinstance(shard_list, list) or not shard_list:
            raise ValueError(f"{pkg_name}/manifest.json has no shards")
        for shard in shard_list:
            rel_inner = str(shard.get("path", "")).lstrip("/")
            expected_bytes = int(shard.get("bytes", -1))
            expected_sha = str(shard.get("sha256", "")).lower()
            if not rel_inner or expected_bytes <= 0 or len(expected_sha) != 64:
                raise ValueError(f"Invalid shard entry in {pkg_name}/manifest.json: {shard}")
            rel = f"{pkg_name}/{rel_inner}"
            if rel in seen_rel:
                raise ValueError(f"Duplicate shard path in manifests: {rel}")
            seen_rel.add(rel)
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
            shards.append(
                {
                    "rel_path": rel,
                    "local_path": str(fpath),
                    "bytes": actual_bytes,
                    "sha256": actual_sha,
                    "content_type": "application/octet-stream",
                    "cache_control": IMMUTABLE_CACHE_CONTROL,
                    "kind": "shard",
                }
            )

    metadata_rels = [
        "codec/config.json",
        "lm/config.json",
        "lm/conditioning.json",
        "lm/tokenizer/tokenizer.json",
        "codec/manifest.json",
        "lm/manifest.json",
        "manifest.json",
    ]
    metadata_files: list[dict[str, Any]] = []
    for rel in metadata_rels:
        fpath = root / rel
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing required companion/manifest file: {fpath}")
        # Validate JSON syntax for all companion metadata and manifests.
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
        "shared_codec_12hz_sha256": EXPECTED_SHARED_CODEC_SHA256,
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
    parser.add_argument("--weights-dir", required=True, help="Path to voice-cli prep bundle dir")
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

    summary, planned = verify_and_plan_bundle(Path(args.weights_dir))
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
