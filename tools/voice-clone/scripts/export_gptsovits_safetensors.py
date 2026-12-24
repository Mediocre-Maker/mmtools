"""Offline folded `.safetensors` exporter for GPT-SoVITS v2ProPlus (32 kHz).

Converts the 4 pinned MIT/Apache-2.0 checkpoints from `lj1995/GPT-SoVITS`
(`chinese-hubert-base`, `pretrained_eres2netv2w24s4ep4`, `s1v3.ckpt`,
`v2Pro/s2Gv2ProPlus.pth`) ONE module at a time on CPU into zero-pickle,
folding-verified `.safetensors` files + `config.json` ready for pure-Rust
Burn `0.22.1` inference and `voice-cli prep --model gpt-sovits-v2proplus`.

Does NOT load `chinese-roberta-wwm-ext-large` (proven bit-exact omitted for
non-Chinese KO/EN inference in CP1 Audit #1).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.nn.utils import remove_weight_norm
from transformers import HubertModel

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gpt_sovits_baseline import (  # noqa: E402
    DEFAULT_GSV_REPO,
    DEFAULT_GSV_REV,
    MAX_TENSOR_BUFFER_BYTES,
    SAMPLE_RATE_SSL,
    SAMPLE_RATE_VITS,
    ERes2NetV2,
    SoVitsV2ProPlus,
    download_core_checkpoints,
    load_sovits_checkpoint,
    sha256_file,
)

SYMBOLS_V2_SHA256 = "219b5dcfad7416e15eba4ced0adbeabce276060e71ed06861c5442231a5dd98e"


def _fold_conv2d_bn2d(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold Conv2d + BatchNorm2d strictly in FP32 into bias-enabled Conv2d params."""
    w = conv.weight.detach().float()
    b = conv.bias.detach().float() if conv.bias is not None else torch.zeros(w.shape[0], dtype=torch.float32)
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    rm = bn.running_mean.detach().float()
    rv = bn.running_var.detach().float()
    scale = gamma / torch.sqrt(rv + float(bn.eps))
    w_fold = w * scale.view(-1, 1, 1, 1)
    b_fold = beta + (b - rm) * scale
    return w_fold.contiguous().clone(), b_fold.contiguous().clone()


def _cast_dict(tensors: dict[str, torch.Tensor], dtype: torch.dtype) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in sorted(tensors.items()):
        t = v.detach().cpu().contiguous()
        if t.is_floating_point():
            t = t.to(dtype=dtype)
        out[k] = t.clone()
    return out


def _save_and_record(
    tensors: dict[str, torch.Tensor],
    out_path: Path,
    dtype: torch.dtype,
) -> dict[str, Any]:
    clean = _cast_dict(tensors, dtype)
    save_file(clean, str(out_path))
    max_bytes = max((t.numel() * t.element_size() for t in clean.values()), default=0)
    return {
        "file": out_path.name,
        "size_bytes": out_path.stat().st_size,
        "size_mib": round(out_path.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(out_path),
        "tensor_count": len(clean),
        "max_tensor_bytes": max_bytes,
    }


def export_cnhubert(ckpt_paths: dict[str, Path], out_dir: Path, dtype: torch.dtype) -> tuple[dict[str, Any], dict[str, Any]]:
    hubert = HubertModel.from_pretrained(str(ckpt_paths["hubert_weights"].parent), local_files_only=True)
    hubert = hubert.eval().float()
    # Fold weight_norm on pos_conv_embed.conv in FP32
    pos_conv = hubert.encoder.pos_conv_embed.conv
    if hasattr(pos_conv, "parametrizations"):
        torch.nn.utils.parametrize.remove_parametrizations(pos_conv, "weight", leave_parametrized=True)
    elif hasattr(pos_conv, "weight_g"):
        remove_weight_norm(pos_conv)
    sd = hubert.state_dict()
    exported: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k == "masked_spec_embed":
            continue
        exported[k] = v.detach().cpu().float().contiguous().clone()

    cfg = json.loads(ckpt_paths["hubert_config"].read_text(encoding="utf-8"))
    meta = _save_and_record(exported, out_dir / "cnhubert.safetensors", dtype)
    del hubert, sd, exported
    gc.collect()
    return meta, cfg


def _eval_folded_eres2netv2(sd: dict[str, torch.Tensor], x_bmt: torch.Tensor) -> torch.Tensor:
    """Reference forward pass reading ONLY folded `eres2netv2.safetensors` tensors."""
    def conv2d_k(inp: torch.Tensor, prefix: str, stride: int = 1, padding: int = 0) -> torch.Tensor:
        w = sd[f"{prefix}.weight"]
        b = sd.get(f"{prefix}.bias")
        return F.conv2d(inp, w, b, stride=stride, padding=padding)

    def aff_k(xa_in: torch.Tensor, ds_y: torch.Tensor, prefix: str) -> torch.Tensor:
        cat = torch.cat((xa_in, ds_y), dim=1)
        h = F.silu(conv2d_k(cat, f"{prefix}.local_att.0"))
        att = 1.0 + torch.tanh(conv2d_k(h, f"{prefix}.local_att.3"))
        return xa_in * att + ds_y * (2.0 - att)

    def run_layer(inp: torch.Tensor, layer_idx: int, num_blocks: int, use_aff: bool) -> torch.Tensor:
        out = inp
        for bi in range(num_blocks):
            bp = f"layer{layer_idx}.{bi}"
            stride = 2 if (layer_idx >= 2 and bi == 0) else 1
            h = torch.clamp(conv2d_k(out, f"{bp}.conv1", stride=stride, padding=0), 0.0, 20.0)
            width = h.shape[1] // 4
            spx = torch.split(h, width, dim=1)
            acc = []
            sp = spx[0]
            for i in range(4):
                if i == 0:
                    sp = spx[0]
                elif use_aff:
                    sp = aff_k(sp, spx[i], f"{bp}.fuse_models.{i - 1}")
                else:
                    sp = sp + spx[i]
                sp = torch.clamp(conv2d_k(sp, f"{bp}.convs.{i}", stride=1, padding=1), 0.0, 20.0)
                acc.append(sp)
            merged = torch.cat(acc, dim=1)
            y = conv2d_k(merged, f"{bp}.conv3", stride=1, padding=0)
            sc = conv2d_k(out, f"{bp}.shortcut.0", stride=stride, padding=0) if f"{bp}.shortcut.0.weight" in sd else out
            out = torch.clamp(y + sc, 0.0, 20.0)
        return out

    x = x_bmt.permute(0, 2, 1).unsqueeze(1)
    out = F.relu(conv2d_k(x, "conv1", stride=1, padding=1))
    out = run_layer(out, 1, 3, False)
    out = run_layer(out, 2, 4, False)
    out3 = run_layer(out, 3, 6, True)
    out4 = run_layer(out3, 4, 3, True)
    out3_ds = torch.cat(
        [F.conv2d(out3, sd[f"layer3_ds.weight.part{pi}"], None, stride=2, padding=1) for pi in range(4)],
        dim=1,
    )
    fuse = aff_k(out4, out3_ds, "fuse34")
    return fuse.flatten(start_dim=1, end_dim=2).mean(-1)


def export_eres2netv2(ckpt_paths: dict[str, Path], out_dir: Path, dtype: torch.dtype) -> tuple[dict[str, Any], float]:
    sv_state = torch.load(str(ckpt_paths["sv_weights"]), map_location="cpu", weights_only=False)
    sv = ERes2NetV2(baseWidth=24, scale=4, expansion=4)
    sv.load_state_dict(sv_state, strict=True)
    sv = sv.eval().float()

    folded: dict[str, torch.Tensor] = {}

    def record_pair(prefix: str, conv: nn.Conv2d, bn: nn.BatchNorm2d) -> None:
        w, b = _fold_conv2d_bn2d(conv, bn)
        folded[f"{prefix}.weight"] = w
        folded[f"{prefix}.bias"] = b

    def record_aff(prefix: str, aff: nn.Module) -> None:
        record_pair(f"{prefix}.local_att.0", aff.local_att[0], aff.local_att[1])
        record_pair(f"{prefix}.local_att.3", aff.local_att[3], aff.local_att[4])

    record_pair("conv1", sv.conv1, sv.bn1)
    for li in (1, 2, 3, 4):
        seq = getattr(sv, f"layer{li}")
        for bi, blk in enumerate(seq):
            bp = f"layer{li}.{bi}"
            record_pair(f"{bp}.conv1", blk.conv1, blk.bn1)
            for ci in range(4):
                record_pair(f"{bp}.convs.{ci}", blk.convs[ci], blk.bns[ci])
            record_pair(f"{bp}.conv3", blk.conv3, blk.bn3)
            if len(blk.shortcut) > 0:
                record_pair(f"{bp}.shortcut.0", blk.shortcut[0], blk.shortcut[1])
            if hasattr(blk, "fuse_models"):
                for fi, aff in enumerate(blk.fuse_models):
                    record_aff(f"{bp}.fuse_models.{fi}", aff)

    # layer3_ds has NO BatchNorm2d and NO bias; split 4-way along out_channels (dim 0)
    # into [512, 1024, 3, 3] (18.0 MiB FP32 / 9.0 MiB FP16 each <= 32 MiB WebGPU cap).
    ds_w = sv.layer3_ds.weight.detach().cpu().float().contiguous()
    for pi, p in enumerate(torch.split(ds_w, 512, dim=0)):
        folded[f"layer3_ds.weight.part{pi}"] = p.contiguous().clone()
    record_aff("fuse34", sv.fuse34)

    # Self-check folded forward3 vs original ERes2NetV2.forward3
    torch.manual_seed(42)
    x_test = torch.randn(1, 100, 80, dtype=torch.float32)
    with torch.no_grad():
        ref_out = sv.forward3(x_test)
        fold_out = _eval_folded_eres2netv2(folded, x_test)
        max_err = float((ref_out - fold_out).abs().max().item())
    if max_err >= 1e-4:
        raise RuntimeError(f"ERes2NetV2 BN2d fold self-check failed: max_abs_err={max_err}")

    meta = _save_and_record(folded, out_dir / "eres2netv2.safetensors", dtype)
    del sv, sv_state, folded
    gc.collect()
    return meta, max_err


def export_t2s(ckpt_paths: dict[str, Path], out_dir: Path, dtype: torch.dtype) -> tuple[dict[str, Any], dict[str, Any], float]:
    dict_s1 = torch.load(str(ckpt_paths["t2s_weights"]), map_location="cpu", weights_only=False)
    s1_cfg = dict_s1["config"]
    exported: dict[str, torch.Tensor] = {}
    for k, v in dict_s1["weight"].items():
        if k.startswith("loss_fct.") or k.startswith("ar_accuracy_metric."):
            continue
        nk = k[6:] if k.startswith("model.") else k
        # Drop bert_proj.weight (multiplied strictly by zeros for non-Chinese); KEEP bert_proj.bias!
        if nk == "bert_proj.weight":
            continue
        exported[nk] = v.detach().cpu().float().contiguous().clone()

    if "bert_proj.bias" not in exported:
        raise RuntimeError("t2s export missing required bert_proj.bias!")
    bias_l2 = float(exported["bert_proj.bias"].norm().item())
    meta = _save_and_record(exported, out_dir / "t2s_s1v3.safetensors", dtype)
    del dict_s1, exported
    gc.collect()
    return meta, s1_cfg, bias_l2


def export_sovits(ckpt_paths: dict[str, Path], out_dir: Path, dtype: torch.dtype) -> tuple[dict[str, Any], dict[str, Any], float, int]:
    dict_s2 = load_sovits_checkpoint(ckpt_paths["vits_weights"])
    s2_cfg = dict_s2["config"]
    raw_keys = list(dict_s2["weight"].keys())
    dropped_enc_q = sum(1 for k in raw_keys if k.startswith("enc_q."))
    s2_infer = {k: v for k, v in dict_s2["weight"].items() if not k.startswith("enc_q.")}

    vits = SoVitsV2ProPlus(s2_cfg)
    missing, unexpected = vits.load_state_dict(s2_infer, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"SoVITS key mismatch: missing={missing}, unexpected={unexpected}")
    vits = vits.eval().float()

    # Self-check weight_norm folding + 4-way sv_emb split
    torch.manual_seed(42)
    z_test = torch.randn(1, 192, 16, dtype=torch.float32)
    ge_test = torch.randn(1, 1024, 1, dtype=torch.float32)
    sv_test = torch.randn(1, 20480, dtype=torch.float32)
    with torch.no_grad():
        dec_ref = vits.dec(z_test, ge_test)
        sv_ref = vits.sv_emb(sv_test)
        vits.remove_all_weight_norm()
        dec_fold = vits.dec(z_test, ge_test)
        wn_err = float((dec_ref - dec_fold).abs().max().item())

        w_sv = vits.sv_emb.weight.detach().float().contiguous()
        b_sv = vits.sv_emb.bias.detach().float().contiguous()
        parts = torch.split(w_sv, 5120, dim=1)
        if len(parts) != 4:
            raise RuntimeError(f"Expected 4 sv_emb splits, got {len(parts)}")
        sv_split = sum(F.linear(sv_test[:, i * 5120 : (i + 1) * 5120], p, None) for i, p in enumerate(parts)) + b_sv
        sv_err = float((sv_ref - sv_split).abs().max().item())

    sv_rel_err = sv_err / max(float(sv_ref.abs().max().item()), 1e-6)
    max_err = max(wn_err, sv_err)
    if wn_err >= 1e-5 or sv_rel_err >= 1e-5:
        raise RuntimeError(f"SoVITS fold/split self-check failed: wn_err={wn_err}, sv_err={sv_err}, sv_rel_err={sv_rel_err}")

    exported: dict[str, torch.Tensor] = {}
    for k, v in vits.state_dict().items():
        # Drop unused VQ EMA training buffers
        if k in {
            "quantizer.vq.layers.0._codebook.inited",
            "quantizer.vq.layers.0._codebook.cluster_size",
            "quantizer.vq.layers.0._codebook.embed_avg",
        }:
            continue
        if k == "sv_emb.weight":
            for i, p in enumerate(torch.split(v.detach().cpu().float(), 5120, dim=1)):
                exported[f"sv_emb.weight.part{i}"] = p.contiguous().clone()
            continue
        exported[k] = v.detach().cpu().float().contiguous().clone()

    meta = _save_and_record(exported, out_dir / "sovits_v2proplus.safetensors", dtype)
    if dtype == torch.float32 and meta["max_tensor_bytes"] > MAX_TENSOR_BUFFER_BYTES:
        raise RuntimeError(
            f"SoVITS max_tensor_bytes {meta['max_tensor_bytes']} exceeds {MAX_TENSOR_BUFFER_BYTES}"
        )
    del dict_s2, s2_infer, vits, exported
    gc.collect()
    return meta, s2_cfg, max_err, dropped_enc_q


def main() -> None:
    parser = argparse.ArgumentParser(description="Export folded GPT-SoVITS v2ProPlus safetensors for Burn 0.22.1")
    parser.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "gptsovits-m1-safetensors")
    parser.add_argument("--dtype", type=str, default="fp32", choices=["fp32", "fp16"])
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    dtype = torch.float32 if args.dtype == "fp32" else torch.float16

    ckpt_paths = download_core_checkpoints()
    hubert_meta, hubert_cfg = export_cnhubert(ckpt_paths, out_dir, dtype)
    sv_meta, sv_fold_err = export_eres2netv2(ckpt_paths, out_dir, dtype)
    t2s_meta, s1_cfg, bert_bias_l2 = export_t2s(ckpt_paths, out_dir, dtype)
    sovits_meta, s2_cfg, sovits_fold_err, dropped_enc_q = export_sovits(ckpt_paths, out_dir, dtype)

    total_bytes = sum(m["size_bytes"] for m in (hubert_meta, sv_meta, t2s_meta, sovits_meta))
    config_doc = {
        "schema_version": 1,
        "model_type": "gpt_sovits_v2proplus",
        "model_id": DEFAULT_GSV_REPO,
        "upstream_revision": DEFAULT_GSV_REV,
        "export_dtype": args.dtype,
        "native_sample_rate_hz": SAMPLE_RATE_VITS,
        "ssl_sample_rate_hz": SAMPLE_RATE_SSL,
        "semantic_frame_rate": "25hz",
        "symbols_v2_sha256": SYMBOLS_V2_SHA256,
        "roberta_omitted": True,
        "bert_proj_bias_l2": round(bert_bias_l2, 6),
        "sovits_dropped_enc_q_keys": dropped_enc_q,
        "max_tensor_bytes": max(m["max_tensor_bytes"] for m in (hubert_meta, sv_meta, t2s_meta, sovits_meta)),
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024 * 1024), 2),
        "folding_self_check": {
            "eres2netv2_bn2d_max_abs_err": sv_fold_err,
            "sovits_wn_and_sv_split_max_abs_err": sovits_fold_err,
            "ok": sv_fold_err < 1e-4 and sovits_fold_err < 1e-3,
        },
        "components": {
            "cnhubert": hubert_meta,
            "eres2netv2": sv_meta,
            "t2s_s1v3": t2s_meta,
            "sovits_v2proplus": sovits_meta,
        },
        "hubert": hubert_cfg,
        "eres2netv2": {
            "num_blocks": [3, 4, 6, 3],
            "m_channels": 64,
            "feat_dim": 80,
            "base_width": 24,
            "scale": 4,
            "expansion": 4,
        },
        "s1_t2s": s1_cfg,
        "s2_v2proplus": s2_cfg,
    }
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(config_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "out_dir": str(out_dir),
        "export_dtype": args.dtype,
        "total_mib": config_doc["total_mib"],
        "max_tensor_bytes": config_doc["max_tensor_bytes"],
        "bert_proj_bias_l2": config_doc["bert_proj_bias_l2"],
        "dropped_enc_q_keys": dropped_enc_q,
        "folding_self_check": config_doc["folding_self_check"],
        "components": {k: {"file": v["file"], "size_mib": v["size_mib"], "tensors": v["tensor_count"]} for k, v in config_doc["components"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
