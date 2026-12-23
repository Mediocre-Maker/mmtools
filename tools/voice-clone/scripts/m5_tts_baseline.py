"""Clean-room MIT PyTorch baseline for M5-TTS-50M-VoiceClone.

Loads Apache-2.0 weights from Hugging Face (`ASLP-lab/M5-TTS-50M-VoiceClone` and
`ASLP-lab/M5-TTS-Audio-Tokenizer`) using strictly permissive libraries. No code
is copied or vendored from the unlicensed `ASLP-lab/M5-TTS` GitHub repository.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from scipy.signal import resample_poly
from tokenizers import Tokenizer

DEFAULT_LM_REPO = "ASLP-lab/M5-TTS-50M-VoiceClone"
DEFAULT_LM_REV = "22a225e506c7f107503103fd386092f76af5bc5b"
DEFAULT_CODEC_REPO = "ASLP-lab/M5-TTS-Audio-Tokenizer"
DEFAULT_CODEC_REV = "1466860350eac199280b6eaa8e90e55dc5cf051e"
QWEN_UPSTREAM_CODEC_REPO = "Qwen/Qwen3-TTS-Tokenizer-12Hz"
QWEN_UPSTREAM_CODEC_REV = "7dd38ad4e9bad454aae9cd937d0cd577604fe229"

SAMPLE_RATE = 24_000
HOP_LENGTH = 1_920
AUDIO_FRAME_RATE = SAMPLE_RATE / HOP_LENGTH  # 12.5 Hz


@dataclass(frozen=True)
class TransformerFlavor:
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    norm_eps: float
    final_norm_eps: float
    rope_theta: float = 500_000.0
    rope_factor: float = 32.0
    rope_low_freq_factor: float = 1.0
    rope_high_freq_factor: float = 4.0
    rope_orig_max_pos: int = 2048


# Architecture specs derived from config.json and safetensors tensor shapes.
# `decoder.norm` uses eps=1e-6 matching the published Apache-2.0 ONNX graph.
FLAVOR_SPECS: dict[str, TransformerFlavor] = {
    "llama-30M": TransformerFlavor(
        num_layers=8,
        hidden_size=512,
        intermediate_size=2048,
        num_heads=8,
        num_kv_heads=2,
        head_dim=64,
        norm_eps=1e-5,
        final_norm_eps=1e-5,
    ),
    "llama-20M": TransformerFlavor(
        num_layers=5,
        hidden_size=512,
        intermediate_size=2048,
        num_heads=8,
        num_kv_heads=2,
        head_dim=64,
        norm_eps=1e-5,
        final_norm_eps=1e-6,
    ),
}


@dataclass(frozen=True)
class M5Config:
    backbone_flavor: str = "llama-30M"
    decoder_flavor: str = "llama-20M"
    text_vocab_size: int = 129_992
    audio_vocab_size: int = 2_051
    audio_num_codebooks: int = 16
    use_codebooks: int = 16


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class Llama3ScaledRoPE(nn.Module):
    """Llama-3 frequency-smoothed rotary position embedding (split-half layout)."""

    def __init__(self, flavor: TransformerFlavor) -> None:
        super().__init__()
        dim = flavor.head_dim
        inv_freq = 1.0 / (
            flavor.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )
        wavelen = 2.0 * math.pi / inv_freq
        low_wavelen = flavor.rope_orig_max_pos / flavor.rope_low_freq_factor
        high_wavelen = flavor.rope_orig_max_pos / flavor.rope_high_freq_factor

        inv_freq_llama = torch.where(wavelen > low_wavelen, inv_freq / flavor.rope_factor, inv_freq)
        smooth = (flavor.rope_orig_max_pos / wavelen - flavor.rope_low_freq_factor) / (
            flavor.rope_high_freq_factor - flavor.rope_low_freq_factor
        )
        smoothed = (1.0 - smooth) * (inv_freq / flavor.rope_factor) + smooth * inv_freq
        is_medium = (wavelen <= low_wavelen) & (wavelen >= high_wavelen)
        inv_freq_final = torch.where(is_medium, smoothed, inv_freq_llama)
        self.register_buffer("inv_freq", inv_freq_final, persistent=False)

    def cos_sin(
        self, positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions.float().unsqueeze(-1) * self.inv_freq.to(positions.device)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    cos_b = cos.unsqueeze(1)
    sin_b = sin.unsqueeze(1)
    q_rot = (q * cos_b) + (_rotate_half(q) * sin_b)
    k_rot = (k * cos_b) + (_rotate_half(k) * sin_b)
    return q_rot, k_rot


class KVCache:
    def __init__(self, num_layers: int) -> None:
        self.keys: list[torch.Tensor | None] = [None] * num_layers
        self.values: list[torch.Tensor | None] = [None] * num_layers

    def seq_len(self) -> int:
        first = self.keys[0]
        return 0 if first is None else int(first.shape[2])

    def append(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prev_k = self.keys[layer_idx]
        prev_v = self.values[layer_idx]
        if prev_k is None or prev_v is None:
            self.keys[layer_idx] = k
            self.values[layer_idx] = v
        else:
            self.keys[layer_idx] = torch.cat([prev_k, k], dim=2)
            self.values[layer_idx] = torch.cat([prev_v, v], dim=2)
        return self.keys[layer_idx], self.values[layer_idx]  # type: ignore[return-value]


class CausalGqaSelfAttention(nn.Module):
    def __init__(self, flavor: TransformerFlavor, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = flavor.num_heads
        self.num_kv_heads = flavor.num_kv_heads
        self.head_dim = flavor.head_dim
        self.kv_groups = self.num_heads // self.num_kv_heads
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(flavor.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(flavor.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(flavor.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, flavor.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: KVCache,
    ) -> torch.Tensor:
        bsz, q_len, _ = x.shape
        q = self.q_proj(x).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = _apply_rope(q, k, cos, sin)
        k_full, v_full = cache.append(self.layer_idx, k, v)
        kv_len = k_full.shape[2]

        if self.kv_groups > 1:
            k_rep = k_full.unsqueeze(2).expand(
                bsz, self.num_kv_heads, self.kv_groups, kv_len, self.head_dim
            ).reshape(bsz, self.num_heads, kv_len, self.head_dim)
            v_rep = v_full.unsqueeze(2).expand(
                bsz, self.num_kv_heads, self.kv_groups, kv_len, self.head_dim
            ).reshape(bsz, self.num_heads, kv_len, self.head_dim)
        else:
            k_rep, v_rep = k_full, v_full

        attn_scores = torch.matmul(q, k_rep.transpose(-2, -1)) * self.scale
        if q_len > 1:
            past_len = kv_len - q_len
            pos_q = torch.arange(past_len, kv_len, device=x.device).unsqueeze(1)
            pos_k = torch.arange(0, kv_len, device=x.device).unsqueeze(0)
            causal_mask = pos_k > pos_q
            attn_scores = attn_scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn_probs = torch.softmax(attn_scores.float(), dim=-1).to(x.dtype)
        out = torch.matmul(attn_probs, v_rep)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


class SwiGluMlp(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, flavor: TransformerFlavor, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(flavor.hidden_size, eps=flavor.norm_eps)
        self.self_attn = CausalGqaSelfAttention(flavor, layer_idx)
        self.post_attention_layernorm = RMSNorm(flavor.hidden_size, eps=flavor.norm_eps)
        self.mlp = SwiGluMlp(flavor.hidden_size, flavor.intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: KVCache,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class TransformerStack(nn.Module):
    def __init__(self, flavor: TransformerFlavor) -> None:
        super().__init__()
        self.flavor = flavor
        self.rope = Llama3ScaledRoPE(flavor)
        self.layers = nn.ModuleList(
            [TransformerBlock(flavor, i) for i in range(flavor.num_layers)]
        )
        self.norm = RMSNorm(flavor.hidden_size, eps=flavor.final_norm_eps)

    def new_cache(self) -> KVCache:
        return KVCache(self.flavor.num_layers)

    def forward(self, hidden: torch.Tensor, cache: KVCache) -> torch.Tensor:
        bsz, q_len, _ = hidden.shape
        past_len = cache.seq_len()
        positions = torch.arange(past_len, past_len + q_len, device=hidden.device).unsqueeze(0).expand(bsz, q_len)
        cos, sin = self.rope.cos_sin(positions, hidden.dtype)
        x = hidden
        for layer in self.layers:
            x = layer(x, cos, sin, cache)
        return self.norm(x)


class M5TtsModel(nn.Module):
    """Clean-room hierarchical temporal backbone + local MTP depth decoder."""

    def __init__(self, cfg: M5Config) -> None:
        super().__init__()
        self.cfg = cfg
        bb_flavor = FLAVOR_SPECS[cfg.backbone_flavor]
        dec_flavor = FLAVOR_SPECS[cfg.decoder_flavor]

        self.backbone = TransformerStack(bb_flavor)
        self.decoder = TransformerStack(dec_flavor)
        self.text_embeddings = nn.Embedding(cfg.text_vocab_size, bb_flavor.hidden_size)
        self.audio_embeddings = nn.Embedding(
            cfg.audio_vocab_size * cfg.audio_num_codebooks, bb_flavor.hidden_size
        )
        self.projection = nn.Linear(bb_flavor.hidden_size, dec_flavor.hidden_size, bias=False)
        self.codebook0_head = nn.Linear(bb_flavor.hidden_size, cfg.audio_vocab_size, bias=False)
        self.audio_head = nn.Parameter(
            torch.empty(cfg.audio_num_codebooks - 1, dec_flavor.hidden_size, cfg.audio_vocab_size)
        )

    def embed_audio_frame(self, codes_offset: torch.Tensor) -> torch.Tensor:
        """Sum codebook embeddings for shape `[..., num_codebooks]` offset codes."""
        offsets = torch.arange(
            self.cfg.audio_num_codebooks, device=codes_offset.device, dtype=torch.long
        ) * self.cfg.audio_vocab_size
        return self.audio_embeddings(codes_offset + offsets).sum(dim=-2)

    def embed_codebook_token(self, codebook_idx: int, token: torch.Tensor) -> torch.Tensor:
        return self.audio_embeddings(token + codebook_idx * self.cfg.audio_vocab_size)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_meminfo_mb() -> dict[str, float]:
    out: dict[str, float] = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] in ("MemTotal:", "MemFree:", "MemAvailable:", "Cached:"):
                out[parts[0].rstrip(":")] = round(int(parts[1]) / 1024.0, 1)
    return out


def peak_rss_mb() -> float:
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports ru_maxrss in KiB; macOS in bytes.
    return round(rss_kb / (1024.0 * 1024.0) if sys.platform == "darwin" else rss_kb / 1024.0, 2)


def load_qwen12hz_classes() -> tuple[type[Any], type[Any]]:
    """Load only tokenizer_12hz modules from Apache-2.0 qwen-tts without importing gradio/librosa."""
    dist = importlib.metadata.distribution("qwen-tts")
    cfg_path = Path(str(dist.locate_file("qwen_tts/core/tokenizer_12hz/configuration_qwen3_tts_tokenizer_v2.py")))
    mod_path = Path(str(dist.locate_file("qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py")))
    if not cfg_path.exists() or not mod_path.exists():
        raise FileNotFoundError(f"qwen-tts 12Hz codec modules not found at {cfg_path.parent}")

    pkg_name = "_mmtools_qwen_tts_12hz"
    if pkg_name not in sys.modules:
        import types

        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(cfg_path.parent)]
        sys.modules[pkg_name] = pkg

    def _load_sub(sub_name: str, file_path: Path) -> Any:
        full_name = f"{pkg_name}.{sub_name}"
        if full_name in sys.modules:
            return sys.modules[full_name]
        spec = importlib.util.spec_from_file_location(full_name, file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load module {full_name} from {file_path}")
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = pkg_name
        sys.modules[full_name] = mod
        spec.loader.exec_module(mod)
        return mod

    cfg_mod = _load_sub("configuration_qwen3_tts_tokenizer_v2", cfg_path)
    mdl_mod = _load_sub("modeling_qwen3_tts_tokenizer_v2", mod_path)
    return cfg_mod.Qwen3TTSTokenizerV2Config, mdl_mod.Qwen3TTSTokenizerV2Model


def resolve_device_and_dtype(device_arg: str, dtype_arg: str) -> tuple[str, torch.dtype]:
    if device_arg == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_arg

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

    if dtype_arg == "auto":
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
    elif dtype_arg == "bfloat16":
        dtype = torch.bfloat16
    elif dtype_arg == "float32":
        dtype = torch.float32
    else:
        raise ValueError(f"Unsupported dtype: {dtype_arg}")
    return device, dtype


def configure_cuda_safety(memory_fraction: float = 0.08) -> dict[str, Any]:
    """Bound PyTorch CUDA allocations on unified-memory hosts."""
    info: dict[str, Any] = {
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "meminfo_before_mb": read_meminfo_mb(),
    }
    if not torch.cuda.is_available():
        return info
    torch.cuda.set_per_process_memory_fraction(memory_fraction, 0)
    # Trigger lightweight context check with a tiny bounded tensor.
    probe = torch.zeros(1, device="cuda", dtype=torch.float32)
    del probe
    torch.cuda.synchronize()
    info["device_name"] = torch.cuda.get_device_name(0)
    info["compute_capability"] = list(torch.cuda.get_device_capability(0))
    info["memory_fraction_cap"] = memory_fraction
    return info


def load_models(
    device: str,
    lm_dtype: torch.dtype,
    lm_repo: str = DEFAULT_LM_REPO,
    lm_rev: str = DEFAULT_LM_REV,
    codec_repo: str = DEFAULT_CODEC_REPO,
    codec_rev: str = DEFAULT_CODEC_REV,
) -> tuple[M5TtsModel, Any, Tokenizer, dict[str, Any]]:
    cfg_path = Path(hf_hub_download(lm_repo, "config.json", revision=lm_rev))
    cond_path = Path(hf_hub_download(lm_repo, "conditioning.json", revision=lm_rev))
    tok_path = Path(hf_hub_download(lm_repo, "tokenizer/tokenizer.json", revision=lm_rev))
    lm_ckpt_path = Path(hf_hub_download(lm_repo, "model.safetensors", revision=lm_rev))
    codec_cfg_path = Path(hf_hub_download(codec_repo, "config.json", revision=codec_rev))
    codec_ckpt_path = Path(hf_hub_download(codec_repo, "model.safetensors", revision=codec_rev))
    codec_dir = codec_ckpt_path.parent

    raw_cfg = json.loads(cfg_path.read_text())
    conditioning = json.loads(cond_path.read_text())
    cfg = M5Config(
        backbone_flavor=raw_cfg["backbone_flavor"],
        decoder_flavor=raw_cfg["decoder_flavor"],
        text_vocab_size=conditioning["vocab_size"],
        audio_vocab_size=raw_cfg["audio_vocab_size"],
        audio_num_codebooks=raw_cfg["audio_num_codebooks"],
        use_codebooks=raw_cfg["use_codebooks"],
    )

    lm = M5TtsModel(cfg)
    sd = load_file(str(lm_ckpt_path))
    lm.load_state_dict(sd, strict=True)
    lm = lm.to(device=device, dtype=lm_dtype).eval()

    _, codec_cls = load_qwen12hz_classes()
    codec = codec_cls.from_pretrained(str(codec_dir), local_files_only=True)
    # Codec remains FP32 for numerical stability across both CPU and GPU.
    codec = codec.to(device=device, dtype=torch.float32).eval()

    tokenizer = Tokenizer.from_file(str(tok_path))
    meta = {
        "lm_repo": lm_repo,
        "lm_revision": lm_rev,
        "lm_config": raw_cfg,
        "conditioning": conditioning,
        "lm_safetensors_path": str(lm_ckpt_path),
        "lm_tokenizer_path": str(tok_path),
        "codec_repo": codec_repo,
        "codec_revision": codec_rev,
        "codec_config_path": str(codec_cfg_path),
        "codec_safetensors_path": str(codec_ckpt_path),
    }
    return lm, codec, tokenizer, meta


def export_model_specs(output_path: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """Export complete tensor inventory, hashes, and config summaries for Phase M1."""
    def _inspect_safetensors(path: Path) -> dict[str, Any]:
        tensors: list[dict[str, Any]] = []
        total_elems = 0
        total_bytes = 0
        with safe_open(str(path), framework="pt", device="cpu") as f:
            st_meta = f.metadata()
            for key in sorted(f.keys()):
                sl = f.get_slice(key)
                shape = list(sl.get_shape())
                dtype_str = str(sl.get_dtype())
                numel = math.prod(shape) if shape else 1
                itemsize = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "U8": 1, "BOOL": 1}.get(
                    dtype_str, 0
                )
                nbytes = numel * itemsize
                total_elems += numel
                total_bytes += nbytes
                tensors.append(
                    {
                        "name": key,
                        "dtype": dtype_str,
                        "shape": shape,
                        "numel": numel,
                        "bytes": nbytes,
                    }
                )
        return {
            "file_size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "metadata": st_meta,
            "tensor_count": len(tensors),
            "total_elements": total_elems,
            "total_tensor_bytes": total_bytes,
            "tensors": tensors,
        }

    lm_ckpt = Path(meta["lm_safetensors_path"])
    tok_path = Path(meta["lm_tokenizer_path"])
    codec_ckpt = Path(meta["codec_safetensors_path"])
    codec_cfg = json.loads(Path(meta["codec_config_path"]).read_text())

    lm_inv = _inspect_safetensors(lm_ckpt)
    codec_inv = _inspect_safetensors(codec_ckpt)

    # Parameter breakdown by component for M5-TTS
    breakdown: dict[str, int] = {}
    for t in lm_inv["tensors"]:
        prefix = t["name"].split(".")[0]
        breakdown[prefix] = breakdown.get(prefix, 0) + t["numel"]

    specs = {
        "schema_version": 1,
        "upstream_license_audit": {
            "github_aslp_m5_tts": {
                "repo": "ASLP-lab/M5-TTS",
                "head_commit": "7b82cece14214243c444ae857260b60f41c169b7",
                "github_api_license": None,
                "hazard": "No root LICENSE file. grpo/THIRD_PARTY_NOTICES.md states first-party license is pending selection by rights holders. Subdirectory m5/codec_qwen12hz/ is Apache-2.0 (from qwen-tts 0.1.1); grpo/ contains Apache-2.0 GLM-TTS adaptations.",
                "policy": "Clean-room MIT implementation only; no source copied or vendored.",
            },
            "hf_m5_tts_50m_voiceclone": {
                "repo": meta["lm_repo"],
                "resolved_commit": meta["lm_revision"],
                "license": "Apache-2.0",
            },
            "hf_m5_tts_audio_tokenizer": {
                "repo": meta["codec_repo"],
                "resolved_commit": meta["codec_revision"],
                "license": "Apache-2.0",
                "upstream_equivalent_repo": QWEN_UPSTREAM_CODEC_REPO,
                "upstream_equivalent_commit": QWEN_UPSTREAM_CODEC_REV,
                "upstream_equivalent_sha256": "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258",
                "byte_identical_to_qwen_12hz": codec_inv["sha256"]
                == "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258",
            },
        },
        "m5_tts_lm": {
            "config": meta["lm_config"],
            "conditioning": meta["conditioning"],
            "tokenizer_sha256": sha256_file(tok_path),
            "tokenizer_size_bytes": tok_path.stat().st_size,
            "param_breakdown": breakdown,
            "transformer_only_params": breakdown.get("backbone", 0) + breakdown.get("decoder", 0),
            "weights": lm_inv,
        },
        "qwen3_12hz_codec": {
            "config": codec_cfg,
            "weights": codec_inv,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(specs, indent=2, ensure_ascii=False))
    return specs


def load_reference_audio(
    wav_path: Path,
    trim_silence: bool = True,
    rms_thresh: float = 0.01,
    pad_ms: int = 80,
) -> tuple[np.ndarray, dict[str, Any]]:
    wav, sr = sf.read(str(wav_path), dtype="float32")
    raw_dur = float(len(wav) / sr)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = math.gcd(int(sr), SAMPLE_RATE)
        wav = resample_poly(wav, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)

    trimmed_info = {"trimmed": False, "start_s": 0.0, "end_s": float(len(wav) / SAMPLE_RATE)}
    if trim_silence and len(wav) > SAMPLE_RATE // 5:
        win = int(SAMPLE_RATE * 0.02)  # 20 ms
        n_frames = len(wav) // win
        if n_frames > 0:
            frames = wav[: n_frames * win].reshape(n_frames, win)
            rms = np.sqrt(np.mean(frames**2, axis=1))
            active = np.nonzero(rms > rms_thresh)[0]
            if len(active) > 0:
                pad_frames = max(1, int(round((pad_ms / 1000.0) / 0.02)))
                start = max(0, (int(active[0]) - pad_frames) * win)
                end = min(len(wav), (int(active[-1]) + 1 + pad_frames) * win)
                wav = wav[start:end].astype(np.float32)
                trimmed_info = {
                    "trimmed": True,
                    "start_s": round(start / SAMPLE_RATE, 4),
                    "end_s": round(end / SAMPLE_RATE, 4),
                }

    info = {
        "source_sample_rate": int(sr),
        "raw_duration_s": round(raw_dur, 4),
        "final_duration_s": round(len(wav) / SAMPLE_RATE, 4),
        "num_samples_24k": int(len(wav)),
        **trimmed_info,
    }
    return wav, info


def build_conditioned_prompt(
    ref_text: str,
    target_text: str,
    lang: str,
    accent: str = "",
    caption: str = "",
    speaker: str = "None",
) -> str:
    full_text = f"{ref_text.strip()} {target_text.strip()}".strip()
    return (
        f"<|caption_begin|>{caption}<|caption_end|>"
        f"<|accent_begin|>{accent}<|accent_end|>"
        f"<|speaker_start|>{speaker}<|speaker_end|>"
        f"<|lang_begin|>{lang}<|lang_end|>{full_text}"
    )


def sample_next_token(
    logits: torch.Tensor,
    greedy: bool,
    temperature: float,
    topk: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if greedy or temperature <= 0.0:
        return logits.argmax(dim=-1)
    scaled = logits.float() / float(temperature)
    k = max(1, min(int(topk), scaled.shape[-1]))
    top_vals, _ = torch.topk(scaled, k=k, dim=-1)
    cutoff = top_vals[..., -1:].expand_as(scaled)
    filtered = scaled.masked_fill(scaled < cutoff, float("-inf"))
    probs = torch.softmax(filtered, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def compute_wav_metrics(wav: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict[str, Any]:
    if wav.size == 0:
        return {"non_empty": False, "duration_s": 0.0}
    has_nan = bool(np.isnan(wav).any())
    has_inf = bool(np.isinf(wav).any())
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(wav)))
    clip_count = int(np.sum(np.abs(wav) >= 0.999))
    win = int(sample_rate * 0.02)
    n_frames = len(wav) // win
    if n_frames > 0:
        frame_rms = np.sqrt(np.mean(wav[: n_frames * win].reshape(n_frames, win) ** 2, axis=1))
        active_ratio = float(np.mean(frame_rms > 0.01))
    else:
        active_ratio = 0.0
    return {
        "non_empty": True,
        "non_nan": not has_nan,
        "non_inf": not has_inf,
        "non_silent": rms > 1e-4,
        "num_samples": int(wav.size),
        "sample_rate": sample_rate,
        "duration_s": round(float(wav.size) / sample_rate, 4),
        "rms": round(rms, 6),
        "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-12)), 2),
        "peak": round(peak, 6),
        "peak_dbfs": round(20.0 * math.log10(max(peak, 1e-12)), 2),
        "clipping_samples": clip_count,
        "active_frame_ratio": round(active_ratio, 4),
    }


def _sync_if_cuda(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def synthesize_one(
    lm: M5TtsModel,
    codec: Any,
    tokenizer: Tokenizer,
    ref_wav_24k: np.ndarray,
    ref_text: str,
    target_text: str,
    lang: str,
    device: str,
    accent: str = "",
    greedy: bool = False,
    temperature: float = 0.9,
    topk: int = 10,
    seed: int = 42,
    min_frames: int = 6,
    max_frames: int = 400,
    capture_golden: bool = False,
) -> dict[str, Any]:
    """Run full E2E encode -> LM AR loop -> decode for one utterance (batch=1)."""
    lm_dtype = next(lm.parameters()).dtype
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    conditioned_text = build_conditioned_prompt(
        ref_text=ref_text, target_text=target_text, lang=lang, accent=accent
    )
    prompt_enc = tokenizer.encode(conditioned_text)
    prompt_ids = torch.tensor(prompt_enc.ids, dtype=torch.long, device=device)

    wav_t = torch.from_numpy(ref_wav_24k).unsqueeze(0).to(device=device, dtype=torch.float32)
    pad_mask = torch.ones_like(wav_t, dtype=torch.long)

    pre_quant_holder: list[torch.Tensor] = []
    dec_quant_ref_holder: list[torch.Tensor] = []
    dec_quant_gen_holder: list[torch.Tensor] = []

    orig_enc_quant = codec.encoder.quantizer.encode
    if capture_golden:
        def _wrapped_enc_quant(hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            pre_quant_holder.append(hidden_states.detach().cpu().float().contiguous())
            return orig_enc_quant(hidden_states, *args, **kwargs)
        codec.encoder.quantizer.encode = _wrapped_enc_quant

    with torch.inference_mode():
        # Stage 2: Audio Encoder (12.5 Hz, 16 codebooks)
        _sync_if_cuda(device)
        t0 = time.perf_counter()
        try:
            enc_out = codec.encode(wav_t, padding_mask=pad_mask)
        finally:
            if capture_golden:
                codec.encoder.quantizer.encode = orig_enc_quant
        _sync_if_cuda(device)
        t_enc = time.perf_counter()
        ref_codes = enc_out.audio_codes[0].to(device=device, dtype=torch.long)  # [T_ref, 16]

        # Stage 3: M5-TTS LM Backbone + Local Depth Decoder (MTP)
        _sync_if_cuda(device)
        t_lm0 = time.perf_counter()
        ref_text_emb = lm.text_embeddings(prompt_ids)  # [L_text, 512]
        ref_audio_emb = lm.embed_audio_frame(ref_codes + 1)  # [T_ref, 512]
        prefill_emb = torch.cat([ref_text_emb, ref_audio_emb], dim=0).unsqueeze(0).to(lm_dtype)

        bb_cache = lm.backbone.new_cache()
        bb_out = lm.backbone(prefill_emb, bb_cache)
        last_h = bb_out[:, -1, :]  # [1, 512]

        golden_lm: dict[str, torch.Tensor] = {}
        if capture_golden:
            golden_lm["prefill_embeds"] = prefill_emb.detach().cpu().float().contiguous()

        frames: list[torch.Tensor] = []
        eos_hit = False
        for step in range(max_frames):
            c0_raw_logits = lm.codebook0_head(last_h).float()
            c0_masked_logits = c0_raw_logits.clone()
            if step < min_frames:
                c0_masked_logits[:, 0] = -1e5
            c0 = sample_next_token(c0_masked_logits, greedy=greedy, temperature=temperature, topk=topk, generator=gen)

            c0_emb = lm.embed_codebook_token(0, c0)  # [1, 512]
            dec_cache = lm.decoder.new_cache()
            dec_in = lm.projection(torch.stack([last_h, c0_emb], dim=1))  # [1, 2, 512]
            dec_h = lm.decoder(dec_in, dec_cache)[:, -1, :]  # [1, 512]

            frame_tokens = [c0]
            depth_h_list: list[torch.Tensor] = []
            depth_logits_list: list[torch.Tensor] = []
            for cb in range(1, lm.cfg.audio_num_codebooks):
                ci_logits = torch.matmul(dec_h, lm.audio_head[cb - 1]).float()
                if capture_golden and step == 0:
                    depth_h_list.append(dec_h.squeeze(0).detach().cpu().float())
                    depth_logits_list.append(ci_logits.squeeze(0).detach().cpu().float())
                ci = sample_next_token(ci_logits, greedy=greedy, temperature=temperature, topk=topk, generator=gen)
                frame_tokens.append(ci)
                if cb < lm.cfg.audio_num_codebooks - 1:
                    ci_emb = lm.projection(lm.embed_codebook_token(cb, ci)).unsqueeze(1)
                    dec_h = lm.decoder(ci_emb, dec_cache)[:, -1, :]

            frame = torch.stack(frame_tokens, dim=1)  # [1, 16]
            if capture_golden and step == 0:
                golden_lm["step0_backbone_hidden"] = last_h.detach().cpu().float().contiguous()
                golden_lm["step0_c0_raw_logits"] = c0_raw_logits.detach().cpu().float().contiguous()
                golden_lm["step0_c0_masked_logits"] = c0_masked_logits.detach().cpu().float().contiguous()
                golden_lm["step0_c0_argmax"] = c0.detach().cpu().to(torch.int64).contiguous()
                golden_lm["step0_depth_hidden"] = torch.stack(depth_h_list, dim=0).contiguous()
                golden_lm["step0_depth_logits_1_15"] = torch.stack(depth_logits_list, dim=0).contiguous()
                golden_lm["step0_depth_argmax_1_15"] = torch.cat(frame_tokens[1:], dim=0).detach().cpu().to(torch.int64).contiguous()
            elif capture_golden and step == 1:
                golden_lm["step1_backbone_hidden"] = last_h.detach().cpu().float().contiguous()
                golden_lm["step1_c0_masked_logits"] = c0_masked_logits.detach().cpu().float().contiguous()
                golden_lm["step1_frame_codes_offset"] = frame.squeeze(0).detach().cpu().to(torch.int64).contiguous()

            if int(c0.item()) == 0:
                eos_hit = True
                break

            frames.append(frame)
            next_emb = lm.embed_audio_frame(frame).unsqueeze(1).to(lm_dtype)  # [1, 1, 512]
            last_h = lm.backbone(next_emb, bb_cache)[:, -1, :]

        _sync_if_cuda(device)
        t_lm1 = time.perf_counter()

        if frames:
            pred_offset = torch.cat(frames, dim=0)  # [T_gen, 16]
            pred_codec = (pred_offset - 1).clamp(0, 2047)
        else:
            pred_offset = torch.zeros((1, 16), dtype=torch.long, device=device)
            pred_codec = torch.zeros((1, 16), dtype=torch.long, device=device)

        # Stage 4: Audio Decoder (12.5 Hz -> 24 kHz)
        def _capture_pre_conv(holder: list[torch.Tensor]) -> Any:
            def _hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
                holder.append(inputs[0].detach().cpu().float().contiguous())
            return _hook

        handle_gen = codec.decoder.pre_conv.register_forward_pre_hook(_capture_pre_conv(dec_quant_gen_holder)) if capture_golden else None
        _sync_if_cuda(device)
        t_dec0 = time.perf_counter()
        try:
            dec_out = codec.decode(pred_codec.unsqueeze(0))
        finally:
            if handle_gen is not None:
                handle_gen.remove()
        _sync_if_cuda(device)
        t_dec1 = time.perf_counter()
        gen_wav = dec_out.audio_values[0].detach().cpu().float().numpy()

        ref_roundtrip_wav: np.ndarray | None = None
        if capture_golden:
            handle_ref = codec.decoder.pre_conv.register_forward_pre_hook(_capture_pre_conv(dec_quant_ref_holder))
            try:
                rt_out = codec.decode(ref_codes.unsqueeze(0))
            finally:
                handle_ref.remove()
            ref_roundtrip_wav = rt_out.audio_values[0].detach().cpu().float().numpy()

    enc_ms = (t_enc - t0) * 1000.0
    lm_ms = (t_lm1 - t_lm0) * 1000.0
    dec_ms = (t_dec1 - t_dec0) * 1000.0
    total_ms = enc_ms + lm_ms + dec_ms
    out_dur_s = float(len(gen_wav) / SAMPLE_RATE)
    rtf = (total_ms / 1000.0) / out_dur_s if out_dur_s > 0 else float("inf")
    wav_metrics = compute_wav_metrics(gen_wav)

    result: dict[str, Any] = {
        "conditioned_prompt": conditioned_text,
        "prompt_token_ids": prompt_enc.ids,
        "prompt_tokens": prompt_enc.tokens,
        "ref_frames": int(ref_codes.shape[0]),
        "gen_frames": int(len(frames)),
        "eos_hit": eos_hit,
        "timings_ms": {
            "encoder_ms": round(enc_ms, 2),
            "lm_ms": round(lm_ms, 2),
            "decoder_ms": round(dec_ms, 2),
            "total_ms": round(total_ms, 2),
        },
        "ref_duration_s": round(float(len(ref_wav_24k) / SAMPLE_RATE), 4),
        "out_duration_s": round(out_dur_s, 4),
        "rtf": round(rtf, 4),
        "wav_metrics": wav_metrics,
        "wav": gen_wav,
    }
    if capture_golden:
        golden_lm["predicted_codes_offset"] = pred_offset.detach().cpu().to(torch.int64).contiguous()
        golden_lm["predicted_codec_codes"] = pred_codec.detach().cpu().to(torch.int64).contiguous()
        result["golden"] = {
            "prompt_ids": torch.tensor(prompt_enc.ids, dtype=torch.int64).contiguous(),
            "ref_waveform_24k": wav_t.detach().cpu().float().contiguous(),
            "ref_pre_quantizer_latent": pre_quant_holder[0] if pre_quant_holder else torch.empty(0),
            "ref_codes": ref_codes.detach().cpu().to(torch.int64).contiguous(),
            "lm": golden_lm,
            "ref_quantizer_decoded": dec_quant_ref_holder[0] if dec_quant_ref_holder else torch.empty(0),
            "ref_roundtrip_waveform_24k": torch.from_numpy(ref_roundtrip_wav).float().contiguous()
            if ref_roundtrip_wav is not None
            else torch.empty(0),
            "gen_quantizer_decoded": dec_quant_gen_holder[0] if dec_quant_gen_holder else torch.empty(0),
            "gen_waveform_24k": torch.from_numpy(gen_wav).float().contiguous(),
        }
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Clean-room MIT M5-TTS-50M-VoiceClone inference baseline and fixture exporter."
    )
    p.add_argument("--ref-audio", type=Path, required=True, help="Path to reference speech audio.")
    p.add_argument("--ref-text", type=str, required=True, help="Exact transcript of --ref-audio.")
    p.add_argument("--text", type=str, required=True, help="Target text to synthesize.")
    p.add_argument(
        "--lang",
        type=str,
        default="Korean",
        choices=["Korean", "English", "Chinese", "Japanese", "German", "French"],
        help="Target language conditioning tag.",
    )
    p.add_argument("--accent", type=str, default="", help="Optional accent tag (e.g. yue, chuan).")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--dtype", type=str, default="auto", choices=["auto", "float32", "bfloat16"])
    p.add_argument("--greedy", action="store_true", help="Use deterministic argmax decoding (temperature=0).")
    p.add_argument("--temperature", type=float, default=0.9, help="Sampling temperature (ignored if --greedy).")
    p.add_argument("--topk", type=int, default=10, help="Top-k sampling cutoff (ignored if --greedy).")
    p.add_argument("--seed", type=int, default=42, help="Random seed for sampling.")
    p.add_argument("--min-frames", type=int, default=6, help="Minimum generated frames before EOS is allowed.")
    p.add_argument("--max-frames", type=int, default=400, help="Maximum generated 12.5 Hz frames (400 = 32s).")
    p.add_argument("--no-trim-ref-silence", action="store_true", help="Disable RMS trimming on reference audio.")
    p.add_argument("--threads", type=int, default=8, help="PyTorch CPU intra-op threads.")
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/voice-clone-m0-samples"))
    p.add_argument("--out-wav", type=Path, default=None, help="Explicit output WAV path.")
    p.add_argument("--export-golden", type=Path, default=None, help="Directory to write golden .safetensors + manifest.json.")
    p.add_argument("--export-model-specs", type=Path, default=None, help="Write model-specs.json to this path.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    device, lm_dtype = resolve_device_and_dtype(args.device, args.dtype)
    if device == "cuda":
        configure_cuda_safety(0.08)

    lm, codec, tokenizer, meta = load_models(device=device, lm_dtype=lm_dtype)
    if args.export_model_specs is not None:
        export_model_specs(args.export_model_specs, meta)

    ref_wav, ref_info = load_reference_audio(
        args.ref_audio, trim_silence=not args.no_trim_ref_silence
    )
    res = synthesize_one(
        lm=lm,
        codec=codec,
        tokenizer=tokenizer,
        ref_wav_24k=ref_wav,
        ref_text=args.ref_text,
        target_text=args.text,
        lang=args.lang,
        device=device,
        accent=args.accent,
        greedy=args.greedy,
        temperature=args.temperature,
        topk=args.topk,
        seed=args.seed,
        min_frames=args.min_frames,
        max_frames=args.max_frames,
        capture_golden=args.export_golden is not None,
    )

    out_wav = args.out_wav or (args.out_dir / "output.wav")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), np.clip(res["wav"], -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")

    if args.export_golden is not None:
        gdir = args.export_golden
        gdir.mkdir(parents=True, exist_ok=True)
        g = res["golden"]
        tag = args.lang.lower()[:2]
        save_file({f"{tag}_prompt_ids": g["prompt_ids"]}, str(gdir / "stage1_bpe_tokenizer.safetensors"))
        save_file(
            {
                f"{tag}_ref_waveform_24k": g["ref_waveform_24k"],
                f"{tag}_ref_pre_quantizer_latent": g["ref_pre_quantizer_latent"],
                f"{tag}_ref_codes": g["ref_codes"],
            },
            str(gdir / "stage2_codec_encoder.safetensors"),
        )
        save_file({f"{tag}_{k}": v for k, v in g["lm"].items()}, str(gdir / "stage3_m5_lm_greedy.safetensors"))
        save_file(
            {
                f"{tag}_ref_codes": g["ref_codes"].unsqueeze(0),
                f"{tag}_ref_quantizer_decoded": g["ref_quantizer_decoded"],
                f"{tag}_ref_roundtrip_waveform_24k": g["ref_roundtrip_waveform_24k"],
                f"{tag}_gen_codes": g["lm"]["predicted_codec_codes"].unsqueeze(0),
                f"{tag}_gen_quantizer_decoded": g["gen_quantizer_decoded"],
                f"{tag}_gen_waveform_24k": g["gen_waveform_24k"],
            },
            str(gdir / "stage4_codec_decoder.safetensors"),
        )
        manifest = {
            "lm_repo": meta["lm_repo"],
            "lm_revision": meta["lm_revision"],
            "codec_repo": meta["codec_repo"],
            "codec_revision": meta["codec_revision"],
            "device": device,
            "lm_dtype": str(lm_dtype),
            "sample_rate": SAMPLE_RATE,
            "hop_length": HOP_LENGTH,
            "decoding": {
                "greedy": args.greedy,
                "temperature": 0.0 if args.greedy else args.temperature,
                "topk": args.topk,
                "seed": args.seed,
                "min_frames": args.min_frames,
                "max_frames": args.max_frames,
            },
            "ref_text": args.ref_text,
            "target_text": args.text,
            "lang": args.lang,
            "prompt_token_ids": res["prompt_token_ids"],
            "ref_audio_info": ref_info,
        }
        (gdir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    summary = {
        "device": device,
        "lm_dtype": str(lm_dtype),
        "platform": platform.machine(),
        "out_wav": str(out_wav),
        "ref_info": ref_info,
        "ref_frames": res["ref_frames"],
        "gen_frames": res["gen_frames"],
        "eos_hit": res["eos_hit"],
        "timings_ms": res["timings_ms"],
        "rtf": res["rtf"],
        "peak_rss_mb": peak_rss_mb(),
        "wav_metrics": res["wav_metrics"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
