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
"""Clean-room MIT PyTorch baseline for Qwen3-TTS-12Hz-0.6B-Base.

Loads Apache-2.0 weights from Hugging Face (`Qwen/Qwen3-TTS-12Hz-0.6B-Base`)
using strictly permissive dependencies (zero librosa/soxr/gradio/sox).
Supports both `xvector` and `icl` zero-shot voice cloning, CPU/CUDA
benchmarking, complete architecture spec export, and deterministic Stage 1-4
Golden Test fixture generation for Rust/Burn Bring-up.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import platform
import resource
import sys
import time
import types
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
from transformers import AutoTokenizer

DEFAULT_QWEN3_REPO = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
DEFAULT_QWEN3_REV = "5d83992436eae1d760afd27aff78a71d676296fc"
DEFAULT_QWEN3_GITHUB_REPO = "QwenLM/Qwen3-TTS"
DEFAULT_QWEN3_GITHUB_REV = "022e286b98fbec7e1e916cb940cdf532cd9f488e"

DEFAULT_M5_CODEC_REPO = "ASLP-lab/M5-TTS-Audio-Tokenizer"
DEFAULT_M5_CODEC_REV = "1466860350eac199280b6eaa8e90e55dc5cf051e"
QWEN_UPSTREAM_CODEC_REPO = "Qwen/Qwen3-TTS-Tokenizer-12Hz"
QWEN_UPSTREAM_CODEC_REV = "7dd38ad4e9bad454aae9cd937d0cd577604fe229"
SHARED_CODEC_12HZ_SHA256 = (
    "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258"
)

SAMPLE_RATE = 24_000
HOP_LENGTH = 1_920
AUDIO_FRAME_RATE = SAMPLE_RATE / HOP_LENGTH  # 12.5 Hz

MEL_N_FFT = 1_024
MEL_WIN_SIZE = 1_024
MEL_HOP_SIZE = 256
MEL_NUM_MELS = 128
MEL_FMIN = 0.0
MEL_FMAX = 12_000.0
MEL_LOG_CLIP = 1e-5
MEL_SPEC_EPS = 1e-9

QWEN3_MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors",
    "speech_tokenizer/config.json",
    "speech_tokenizer/configuration.json",
    "speech_tokenizer/preprocessor_config.json",
    "speech_tokenizer/model.safetensors",
)


# ---------------------------------------------------------------------------
# Pure-NumPy Slaney Mel Spectrogram (Zero librosa/soxr dependency)
# ---------------------------------------------------------------------------


def _hz_to_mel_slaney(freqs: np.ndarray | float) -> np.ndarray | float:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    is_scalar = np.ndim(freqs) == 0
    arr = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    mels = (arr - f_min) / f_sp
    log_mask = arr >= min_log_hz
    if np.any(log_mask):
        mels[log_mask] = min_log_mel + np.log(arr[log_mask] / min_log_hz) / logstep
    return float(mels[0]) if is_scalar else mels


def _mel_to_hz_slaney(mels: np.ndarray | float) -> np.ndarray | float:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    is_scalar = np.ndim(mels) == 0
    arr = np.atleast_1d(np.asarray(mels, dtype=np.float64))
    freqs = f_min + f_sp * arr
    log_mask = arr >= min_log_mel
    if np.any(log_mask):
        freqs[log_mask] = min_log_hz * np.exp(logstep * (arr[log_mask] - min_log_mel))
    return float(freqs[0]) if is_scalar else freqs


def slaney_mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = MEL_N_FFT,
    n_mels: int = MEL_NUM_MELS,
    fmin: float = MEL_FMIN,
    fmax: float | None = MEL_FMAX,
) -> np.ndarray:
    """Create Slaney-scale, area-normalized triangular mel filterbank `[n_mels, n_fft//2 + 1]`."""
    f_max = float(sr) / 2.0 if fmax is None else float(fmax)
    n_freqs = 1 + n_fft // 2
    fft_freqs = np.linspace(0.0, float(sr) / 2.0, n_freqs, dtype=np.float64)

    mel_min = _hz_to_mel_slaney(float(fmin))
    mel_max = _hz_to_mel_slaney(f_max)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    mel_freqs = _mel_to_hz_slaney(mel_pts)

    f_diff = np.diff(mel_freqs)
    ramps = mel_freqs[:, np.newaxis] - fft_freqs[np.newaxis, :]

    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / f_diff[i]
        upper = ramps[i + 2] / f_diff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    # Slaney area normalization: constant energy per channel
    enorm = 2.0 / (mel_freqs[2 : n_mels + 2] - mel_freqs[:n_mels])
    weights *= enorm[:, np.newaxis]
    return weights.astype(np.float32)


def compute_qwen3_mel_spectrogram(
    waveform_1d_or_2d: torch.Tensor,
    n_fft: int = MEL_N_FFT,
    num_mels: int = MEL_NUM_MELS,
    sampling_rate: int = SAMPLE_RATE,
    hop_size: int = MEL_HOP_SIZE,
    win_size: int = MEL_WIN_SIZE,
    fmin: float = MEL_FMIN,
    fmax: float = MEL_FMAX,
    center: bool = False,
) -> torch.Tensor:
    """Compute `[B, n_mels, T_mel]` log-mel spectrogram matching Qwen3-TTS speaker encoder."""
    y = waveform_1d_or_2d.float()
    if y.ndim == 1:
        y = y.unsqueeze(0)
    device = y.device
    mel_basis = torch.from_numpy(
        slaney_mel_filterbank(
            sr=sampling_rate,
            n_fft=n_fft,
            n_mels=num_mels,
            fmin=fmin,
            fmax=fmax,
        )
    ).to(device=device, dtype=torch.float32)
    hann_window = torch.hann_window(win_size, periodic=True, device=device, dtype=torch.float32)

    pad = (n_fft - hop_size) // 2  # 384
    y_pad = F.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    spec = torch.stft(
        y_pad,
        n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=hann_window,
        center=center,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    mag = torch.sqrt(torch.view_as_real(spec).pow(2).sum(dim=-1) + MEL_SPEC_EPS)
    mel_spec = torch.matmul(mel_basis, mag)
    return torch.log(torch.clamp(mel_spec, min=MEL_LOG_CLIP))


# ---------------------------------------------------------------------------
# Clean-Room ECAPA-TDNN Speaker Encoder (76 tensors, zero BatchNorm)
# ---------------------------------------------------------------------------


class TimeDelayNetBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.conv = nn.Conv1d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=pad,
            padding_mode="reflect",
            bias=True,
        )
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.conv(x))


class Res2NetBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, scale: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.scale = scale
        c_in = in_ch // scale
        c_hid = out_ch // scale
        self.blocks = nn.ModuleList(
            [
                TimeDelayNetBlock(c_in, c_hid, kernel_size=kernel_size, dilation=dilation)
                for _ in range(scale - 1)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        chunks = torch.chunk(x, self.scale, dim=1)
        outputs: list[torch.Tensor] = []
        prev: torch.Tensor | None = None
        for i, part in enumerate(chunks):
            if i == 0:
                out = part
            elif i == 1:
                out = self.blocks[i - 1](part)
            else:
                out = self.blocks[i - 1](part + prev)  # type: ignore[operator]
            prev = out
            outputs.append(out)
        return torch.cat(outputs, dim=1)


class SqueezeExcitationBlock(nn.Module):
    def __init__(self, in_ch: int, se_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, se_ch, kernel_size=1, padding=0, bias=True)
        self.conv2 = nn.Conv1d(se_ch, out_ch, kernel_size=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=2, keepdim=True)
        s = F.relu(self.conv1(s))
        s = torch.sigmoid(self.conv2(s))
        return x * s


class SeRes2NetBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        res2net_scale: int,
        se_ch: int,
        kernel_size: int,
        dilation: int,
    ) -> None:
        super().__init__()
        self.tdnn1 = TimeDelayNetBlock(in_ch, out_ch, kernel_size=1, dilation=1)
        self.res2net_block = Res2NetBlock(out_ch, out_ch, res2net_scale, kernel_size, dilation)
        self.tdnn2 = TimeDelayNetBlock(out_ch, out_ch, kernel_size=1, dilation=1)
        self.se_block = SqueezeExcitationBlock(out_ch, se_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tdnn1(x)
        h = self.res2net_block(h)
        h = self.tdnn2(h)
        h = self.se_block(h)
        return h + x


class AttentiveStatisticsPooling(nn.Module):
    def __init__(self, channels: int, attention_channels: int = 128) -> None:
        super().__init__()
        self.eps = 1e-12
        self.tdnn = TimeDelayNetBlock(channels * 3, attention_channels, kernel_size=1, dilation=1)
        self.conv = nn.Conv1d(attention_channels, channels, kernel_size=1, padding=0, bias=True)

    def _stats(self, x: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = (w * x).sum(dim=2)
        var = (w * (x - mean.unsqueeze(2)).pow(2)).sum(dim=2).clamp(min=self.eps)
        return mean, torch.sqrt(var)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[-1]
        uniform = torch.full(
            (x.shape[0], 1, seq_len), 1.0 / float(seq_len), device=x.device, dtype=x.dtype
        )
        mean, std = self._stats(x, uniform)
        ctx = torch.cat(
            [
                x,
                mean.unsqueeze(2).expand(-1, -1, seq_len),
                std.unsqueeze(2).expand(-1, -1, seq_len),
            ],
            dim=1,
        )
        # Note: self.tdnn applies ReLU before tanh.
        attn = self.conv(torch.tanh(self.tdnn(ctx)))
        alpha = F.softmax(attn, dim=2)
        w_mean, w_std = self._stats(x, alpha)
        return torch.cat([w_mean, w_std], dim=1).unsqueeze(2)


class EcapaTdnnSpeakerEncoder(nn.Module):
    """Clean-room ECAPA-TDNN matching Qwen3-TTS-12Hz-0.6B-Base speaker encoder."""

    def __init__(
        self,
        mel_dim: int = 128,
        enc_dim: int = 1024,
        enc_channels: tuple[int, ...] = (512, 512, 512, 512, 1536),
        enc_kernel_sizes: tuple[int, ...] = (5, 3, 3, 3, 1),
        enc_dilations: tuple[int, ...] = (1, 2, 3, 4, 1),
        enc_attention_channels: int = 128,
        enc_res2net_scale: int = 8,
        enc_se_channels: int = 128,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                TimeDelayNetBlock(
                    mel_dim, enc_channels[0], enc_kernel_sizes[0], enc_dilations[0]
                )
            ]
        )
        for i in range(1, len(enc_channels) - 1):
            self.blocks.append(
                SeRes2NetBlock(
                    enc_channels[i - 1],
                    enc_channels[i],
                    res2net_scale=enc_res2net_scale,
                    se_ch=enc_se_channels,
                    kernel_size=enc_kernel_sizes[i],
                    dilation=enc_dilations[i],
                )
            )
        self.mfa = TimeDelayNetBlock(
            enc_channels[-1], enc_channels[-1], enc_kernel_sizes[-1], enc_dilations[-1]
        )
        self.asp = AttentiveStatisticsPooling(enc_channels[-1], enc_attention_channels)
        self.fc = nn.Conv1d(enc_channels[-1] * 2, enc_dim, kernel_size=1, padding=0, bias=True)

    def forward(self, mel_b_t_m: torch.Tensor) -> torch.Tensor:
        # Input `[B, T_mel, 128]` -> transpose to `[B, 128, T_mel]`, output raw `[B, 1024]` (no L2 norm).
        h = mel_b_t_m.transpose(1, 2)
        outs: list[torch.Tensor] = []
        for blk in self.blocks:
            h = blk(h)
            outs.append(h)
        h = self.mfa(torch.cat(outs[1:], dim=1))
        h = self.asp(h)
        return self.fc(h).squeeze(-1)


# ---------------------------------------------------------------------------
# Clean-Room Qwen3-TTS Talker (28L) & Code Predictor (5L)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Qwen3TalkerConfig:
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_layers: int = 28
    num_heads: int = 16
    num_kv_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    text_vocab_size: int = 151_936
    text_hidden_size: int = 2048
    codec_vocab_size: int = 3072
    num_code_groups: int = 16
    cp_hidden_size: int = 1024
    cp_intermediate_size: int = 3072
    cp_num_layers: int = 5
    cp_num_heads: int = 16
    cp_num_kv_heads: int = 8
    cp_head_dim: int = 128
    cp_vocab_size: int = 2048
    cp_rms_norm_eps: float = 1e-6
    cp_rope_theta: float = 1_000_000.0
    im_start_token_id: int = 151_644
    im_end_token_id: int = 151_645
    tts_pad_token_id: int = 151_671
    tts_bos_token_id: int = 151_672
    tts_eos_token_id: int = 151_673
    codec_pad_id: int = 2148
    codec_bos_id: int = 2149
    codec_eos_token_id: int = 2150
    codec_think_id: int = 2154
    codec_nothink_id: int = 2155
    codec_think_bos_id: int = 2156
    codec_think_eos_id: int = 2157
    codec_language_id: dict[str, int] | None = None

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> "Qwen3TalkerConfig":
        tc = raw["talker_config"]
        cp = tc["code_predictor_config"]
        return cls(
            hidden_size=tc["hidden_size"],
            intermediate_size=tc["intermediate_size"],
            num_layers=tc["num_hidden_layers"],
            num_heads=tc["num_attention_heads"],
            num_kv_heads=tc["num_key_value_heads"],
            head_dim=tc["head_dim"],
            rms_norm_eps=tc["rms_norm_eps"],
            rope_theta=float(tc["rope_theta"]),
            text_vocab_size=tc["text_vocab_size"],
            text_hidden_size=tc["text_hidden_size"],
            codec_vocab_size=tc["vocab_size"],
            num_code_groups=tc["num_code_groups"],
            cp_hidden_size=cp["hidden_size"],
            cp_intermediate_size=cp["intermediate_size"],
            cp_num_layers=cp["num_hidden_layers"],
            cp_num_heads=cp["num_attention_heads"],
            cp_num_kv_heads=cp["num_key_value_heads"],
            cp_head_dim=cp["head_dim"],
            cp_vocab_size=cp["vocab_size"],
            cp_rms_norm_eps=cp["rms_norm_eps"],
            cp_rope_theta=float(cp["rope_theta"]),
            im_start_token_id=raw["im_start_token_id"],
            im_end_token_id=raw["im_end_token_id"],
            tts_pad_token_id=raw["tts_pad_token_id"],
            tts_bos_token_id=raw["tts_bos_token_id"],
            tts_eos_token_id=raw["tts_eos_token_id"],
            codec_pad_id=tc["codec_pad_id"],
            codec_bos_id=tc["codec_bos_id"],
            codec_eos_token_id=tc["codec_eos_token_id"],
            codec_think_id=tc["codec_think_id"],
            codec_nothink_id=tc["codec_nothink_id"],
            codec_think_bos_id=tc["codec_think_bos_id"],
            codec_think_eos_id=tc["codec_think_eos_id"],
            codec_language_id=dict(tc["codec_language_id"]),
        )


class Qwen3RmsNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * normed.to(x.dtype)


class Rotary1d(nn.Module):
    """Standard 1D split-half RoPE (mathematically identical to Qwen3-TTS 3D MRoPE with equal axes)."""

    def __init__(self, head_dim: int, theta: float) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def cos_sin(
        self, positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # positions: `[B, T]`
        inv = self.inv_freq.to(device=positions.device, dtype=torch.float32)
        freqs = positions.float().unsqueeze(-1) * inv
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
    return (q * cos_b) + (_rotate_half(q) * sin_b), (k * cos_b) + (_rotate_half(k) * sin_b)


class KvCache:
    def __init__(self, num_layers: int) -> None:
        self.keys: list[torch.Tensor | None] = [None] * num_layers
        self.values: list[torch.Tensor | None] = [None] * num_layers

    def seq_len(self) -> int:
        first = self.keys[0]
        return 0 if first is None else int(first.shape[2])

    def append(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pk = self.keys[layer_idx]
        pv = self.values[layer_idx]
        if pk is None or pv is None:
            self.keys[layer_idx] = k
            self.values[layer_idx] = v
        else:
            self.keys[layer_idx] = torch.cat([pk, k], dim=2)
            self.values[layer_idx] = torch.cat([pv, v], dim=2)
        return self.keys[layer_idx], self.values[layer_idx]  # type: ignore[return-value]


class Qwen3QkAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        layer_idx: int,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.kv_groups = num_heads // num_kv_heads
        self.scale = head_dim**-0.5

        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = Qwen3RmsNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = Qwen3RmsNorm(head_dim, eps=rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: KvCache,
    ) -> torch.Tensor:
        bsz, q_len, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(bsz, q_len, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(bsz, q_len, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = _apply_rope(q, k, cos, sin)
        k_full, v_full = cache.append(self.layer_idx, k, v)
        kv_len = k_full.shape[2]

        if self.kv_groups > 1:
            k_rep = (
                k_full.unsqueeze(2)
                .expand(bsz, self.num_kv_heads, self.kv_groups, kv_len, self.head_dim)
                .reshape(bsz, self.num_heads, kv_len, self.head_dim)
            )
            v_rep = (
                v_full.unsqueeze(2)
                .expand(bsz, self.num_kv_heads, self.kv_groups, kv_len, self.head_dim)
                .reshape(bsz, self.num_heads, kv_len, self.head_dim)
            )
        else:
            k_rep, v_rep = k_full, v_full

        scores = torch.matmul(q, k_rep.transpose(-2, -1)) * self.scale
        if q_len > 1:
            past_len = kv_len - q_len
            pos_q = torch.arange(past_len, kv_len, device=x.device).unsqueeze(1)
            pos_k = torch.arange(0, kv_len, device=x.device).unsqueeze(0)
            causal = pos_k > pos_q
            scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))

        probs = F.softmax(scores.float(), dim=-1).to(x.dtype)
        out = torch.matmul(probs, v_rep)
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


class Qwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        layer_idx: int,
    ) -> None:
        super().__init__()
        self.input_layernorm = Qwen3RmsNorm(hidden_size, eps=rms_norm_eps)
        self.self_attn = Qwen3QkAttention(
            hidden_size, num_heads, num_kv_heads, head_dim, rms_norm_eps, layer_idx
        )
        self.post_attention_layernorm = Qwen3RmsNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = SwiGluMlp(hidden_size, intermediate_size)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache: KvCache
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class ResizeMlp(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(in_dim, hidden_dim, bias=True)
        self.linear_fc2 = nn.Linear(hidden_dim, out_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(F.silu(self.linear_fc1(x)))


class Qwen3CodePredictorInner(nn.Module):
    def __init__(self, cfg: Qwen3TalkerConfig) -> None:
        super().__init__()
        self.codec_embedding = nn.ModuleList(
            [
                nn.Embedding(cfg.cp_vocab_size, cfg.hidden_size)
                for _ in range(cfg.num_code_groups - 1)
            ]
        )
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(
                    cfg.cp_hidden_size,
                    cfg.cp_intermediate_size,
                    cfg.cp_num_heads,
                    cfg.cp_num_kv_heads,
                    cfg.cp_head_dim,
                    cfg.cp_rms_norm_eps,
                    i,
                )
                for i in range(cfg.cp_num_layers)
            ]
        )
        self.norm = Qwen3RmsNorm(cfg.cp_hidden_size, eps=cfg.cp_rms_norm_eps)
        self.rope = Rotary1d(cfg.cp_head_dim, cfg.cp_rope_theta)

    def forward(self, embeds: torch.Tensor, cache: KvCache) -> torch.Tensor:
        bsz, q_len, _ = embeds.shape
        past = cache.seq_len()
        pos = torch.arange(past, past + q_len, device=embeds.device).unsqueeze(0).expand(bsz, q_len)
        cos, sin = self.rope.cos_sin(pos, embeds.dtype)
        h = embeds
        for layer in self.layers:
            h = layer(h, cos, sin, cache)
        return self.norm(h)


class Qwen3CodePredictor(nn.Module):
    def __init__(self, cfg: Qwen3TalkerConfig) -> None:
        super().__init__()
        self.model = Qwen3CodePredictorInner(cfg)
        self.lm_head = nn.ModuleList(
            [
                nn.Linear(cfg.cp_hidden_size, cfg.cp_vocab_size, bias=False)
                for _ in range(cfg.num_code_groups - 1)
            ]
        )


class Qwen3TalkerInner(nn.Module):
    def __init__(self, cfg: Qwen3TalkerConfig) -> None:
        super().__init__()
        self.codec_embedding = nn.Embedding(cfg.codec_vocab_size, cfg.hidden_size)
        self.text_embedding = nn.Embedding(cfg.text_vocab_size, cfg.text_hidden_size)
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    cfg.num_heads,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                    i,
                )
                for i in range(cfg.num_layers)
            ]
        )
        self.norm = Qwen3RmsNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.rope = Rotary1d(cfg.head_dim, cfg.rope_theta)

    def forward(self, embeds: torch.Tensor, cache: KvCache) -> torch.Tensor:
        bsz, q_len, _ = embeds.shape
        past = cache.seq_len()
        pos = torch.arange(past, past + q_len, device=embeds.device).unsqueeze(0).expand(bsz, q_len)
        cos, sin = self.rope.cos_sin(pos, embeds.dtype)
        h = embeds
        for layer in self.layers:
            h = layer(h, cos, sin, cache)
        return self.norm(h)


class Qwen3Talker(nn.Module):
    def __init__(self, cfg: Qwen3TalkerConfig) -> None:
        super().__init__()
        self.model = Qwen3TalkerInner(cfg)
        self.text_projection = ResizeMlp(
            cfg.text_hidden_size, cfg.text_hidden_size, cfg.hidden_size
        )
        self.codec_head = nn.Linear(cfg.hidden_size, cfg.codec_vocab_size, bias=False)
        self.code_predictor = Qwen3CodePredictor(cfg)


class Qwen3TtsBaselineModel(nn.Module):
    """Full clean-room Qwen3-TTS-12Hz-0.6B-Base (matches all 478 safetensors keys strictly)."""

    def __init__(self, cfg: Qwen3TalkerConfig, spk_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = cfg
        self.speaker_encoder = EcapaTdnnSpeakerEncoder(
            mel_dim=spk_cfg.get("mel_dim", 128),
            enc_dim=spk_cfg.get("enc_dim", 1024),
        )
        self.talker = Qwen3Talker(cfg)


# ---------------------------------------------------------------------------
# Helpers: Hashing, Memory Telemetry, Codec Loader, Audio Loading, Sampling
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
    return round(rss_kb / (1024.0 * 1024.0) if sys.platform == "darwin" else rss_kb / 1024.0, 2)


def configure_cuda_safety(memory_fraction: float = 0.12) -> dict[str, Any]:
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
    probe = torch.zeros(1, device="cuda", dtype=torch.float32)
    del probe
    torch.cuda.synchronize()
    info["device_name"] = torch.cuda.get_device_name(0)
    info["compute_capability"] = list(torch.cuda.get_device_capability(0))
    info["memory_fraction_cap"] = memory_fraction
    return info


def _sync_if_cuda(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def load_qwen12hz_classes() -> tuple[type[Any], type[Any]]:
    """Load only tokenizer_12hz modules from Apache-2.0 qwen-tts without importing gradio/librosa."""
    dist = importlib.metadata.distribution("qwen-tts")
    cfg_path = Path(
        str(dist.locate_file("qwen_tts/core/tokenizer_12hz/configuration_qwen3_tts_tokenizer_v2.py"))
    )
    mod_path = Path(
        str(dist.locate_file("qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py"))
    )
    if not cfg_path.exists() or not mod_path.exists():
        raise FileNotFoundError(f"qwen-tts 12Hz codec modules not found at {cfg_path.parent}")

    pkg_name = "_mmtools_qwen_tts_12hz"
    if pkg_name not in sys.modules:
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
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device_arg == "auto" else device_arg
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


def download_qwen3_snapshot(
    repo_id: str = DEFAULT_QWEN3_REPO,
    revision: str = DEFAULT_QWEN3_REV,
) -> Path:
    last_path: Path | None = None
    for filename in QWEN3_MODEL_FILES:
        last_path = Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision))
    assert last_path is not None
    # Locate repo snapshot root (parent of `config.json`)
    return last_path.parent.parent if last_path.parent.name == "speech_tokenizer" else last_path.parent


def load_qwen3_models(
    device: str,
    model_dtype: torch.dtype,
    repo_id: str = DEFAULT_QWEN3_REPO,
    revision: str = DEFAULT_QWEN3_REV,
) -> tuple[Qwen3TtsBaselineModel, Any, Any, dict[str, Any]]:
    model_dir = download_qwen3_snapshot(repo_id=repo_id, revision=revision)
    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    gen_cfg = json.loads((model_dir / "generation_config.json").read_text(encoding="utf-8"))
    cfg = Qwen3TalkerConfig.from_raw(raw_cfg)

    model = Qwen3TtsBaselineModel(cfg, raw_cfg.get("speaker_encoder_config", {}))
    sd = load_file(str(model_dir / "model.safetensors"))
    model.load_state_dict(sd, strict=True)
    del sd
    model = model.to(device=device, dtype=model_dtype).eval()

    codec_dir = model_dir / "speech_tokenizer"
    _, codec_cls = load_qwen12hz_classes()
    codec = codec_cls.from_pretrained(str(codec_dir), local_files_only=True)
    codec = codec.to(device=device, dtype=torch.float32).eval()

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=True, fix_mistral_regex=True
    )

    meta = {
        "repo_id": repo_id,
        "revision": revision,
        "model_dir": str(model_dir),
        "raw_config": raw_cfg,
        "generation_config": gen_cfg,
        "weights_path": str(model_dir / "model.safetensors"),
        "codec_dir": str(codec_dir),
        "codec_weights_path": str(codec_dir / "model.safetensors"),
        "codec_config_path": str(codec_dir / "config.json"),
    }
    return model, codec, tokenizer, meta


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
        win = int(SAMPLE_RATE * 0.02)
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


def apply_repetition_penalty(
    logits: torch.Tensor, history: list[int], penalty: float
) -> torch.Tensor:
    if penalty == 1.0 or not history:
        return logits
    out = logits.clone()
    ids = torch.tensor(sorted(set(history)), dtype=torch.long, device=out.device)
    vals = out[:, ids]
    out[:, ids] = torch.where(vals < 0.0, vals * penalty, vals / penalty)
    return out


def sample_token(
    logits: torch.Tensor,
    do_sample: bool,
    temperature: float,
    top_k: int,
    top_p: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if not do_sample or temperature <= 0.0:
        return logits.argmax(dim=-1)
    scores = logits.float() / float(temperature)
    if top_k > 0:
        k = min(int(top_k), scores.shape[-1])
        top_vals, _ = torch.topk(scores, k=k, dim=-1)
        cutoff = top_vals[..., -1:].expand_as(scores)
        scores = scores.masked_fill(scores < cutoff, float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_scores, sorted_indices = torch.sort(scores, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_scores, dim=-1), dim=-1)
        remove_mask = cumulative_probs > float(top_p)
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False
        scatter_mask = torch.zeros_like(scores, dtype=torch.bool).scatter(
            dim=-1, index=sorted_indices, src=remove_mask
        )
        scores = scores.masked_fill(scatter_mask, float("-inf"))
    probs = F.softmax(scores, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def normalize_language_name(lang: str) -> str:
    alias = {
        "auto": "auto",
        "en": "english",
        "english": "english",
        "ko": "korean",
        "korean": "korean",
        "zh": "chinese",
        "chinese": "chinese",
        "ja": "japanese",
        "japanese": "japanese",
        "de": "german",
        "german": "german",
        "fr": "french",
        "french": "french",
        "ru": "russian",
        "russian": "russian",
        "pt": "portuguese",
        "portuguese": "portuguese",
        "es": "spanish",
        "spanish": "spanish",
        "it": "italian",
        "italian": "italian",
    }
    key = lang.strip().lower()
    if key not in alias:
        raise ValueError(f"Unsupported language `{lang}`")
    return alias[key]


def build_assistant_text(target_text: str) -> str:
    return f"<|im_start|>assistant\n{target_text}<|im_end|>\n<|im_start|>assistant\n"


def build_ref_text(ref_text: str) -> str:
    return f"<|im_start|>assistant\n{ref_text}<|im_end|>\n"


# ---------------------------------------------------------------------------
# Model Specs Export (`model-specs.json`)
# ---------------------------------------------------------------------------


def _inspect_safetensors(path: Path) -> dict[str, Any]:
    tensors: list[dict[str, Any]] = []
    total_elems = 0
    total_bytes = 0
    itemsize_map = {
        "BF16": 2,
        "F16": 2,
        "F32": 4,
        "F64": 8,
        "I64": 8,
        "I32": 4,
        "U8": 1,
        "BOOL": 1,
    }
    with safe_open(str(path), framework="pt", device="cpu") as f:
        st_meta = f.metadata()
        for key in sorted(f.keys()):
            sl = f.get_slice(key)
            shape = list(sl.get_shape())
            dtype_str = str(sl.get_dtype())
            numel = math.prod(shape) if shape else 1
            nbytes = numel * itemsize_map.get(dtype_str, 0)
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


def _diff_json_objects(a: Any, b: Any, prefix: str = "") -> list[dict[str, Any]]:
    diffs: list[dict[str, Any]] = []
    if type(a) is not type(b):
        diffs.append({"path": prefix or "/", "qwen3": a, "m5": b})
        return diffs
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            p = f"{prefix}.{k}" if prefix else k
            if k not in a:
                diffs.append({"path": p, "qwen3": None, "m5": b[k]})
            elif k not in b:
                diffs.append({"path": p, "qwen3": a[k], "m5": None})
            else:
                diffs.extend(_diff_json_objects(a[k], b[k], p))
    elif isinstance(a, list):
        if a != b:
            diffs.append({"path": prefix or "/", "qwen3": a, "m5": b})
    elif a != b:
        diffs.append({"path": prefix or "/", "qwen3": a, "m5": b})
    return diffs


def export_model_specs(output_path: Path, meta: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    raw_cfg = meta["raw_config"]
    gen_cfg = meta["generation_config"]
    tc = raw_cfg["talker_config"]
    cp = tc["code_predictor_config"]
    weights_path = Path(meta["weights_path"])
    codec_dir = Path(meta["codec_dir"])
    codec_weights_path = Path(meta["codec_weights_path"])

    qwen_inv = _inspect_safetensors(weights_path)
    codec_inv = _inspect_safetensors(codec_weights_path)

    # Compare speech_tokenizer companion JSON files against ASLP-lab/M5-TTS-Audio-Tokenizer
    companion_comparison: dict[str, Any] = {}
    for fname in ("config.json", "configuration.json", "preprocessor_config.json"):
        q_path = codec_dir / fname
        m5_path = Path(
            hf_hub_download(
                repo_id=DEFAULT_M5_CODEC_REPO,
                filename=fname,
                revision=DEFAULT_M5_CODEC_REV,
            )
        )
        q_bytes = q_path.read_bytes()
        m5_bytes = m5_path.read_bytes()
        entry: dict[str, Any] = {
            "qwen3_size_bytes": len(q_bytes),
            "m5_size_bytes": len(m5_bytes),
            "qwen3_sha256": sha256_bytes(q_bytes),
            "m5_sha256": sha256_bytes(m5_bytes),
            "byte_identical": q_bytes == m5_bytes,
            "json_diffs": _diff_json_objects(json.loads(q_bytes), json.loads(m5_bytes)),
        }
        companion_comparison[fname] = entry

    breakdown: dict[str, int] = {}
    for t in qwen_inv["tensors"]:
        parts = t["name"].split(".")
        key = ".".join(parts[:2]) if parts[0] == "talker" else parts[0]
        breakdown[key] = breakdown.get(key, 0) + t["numel"]

    backend_tok_json = tokenizer.backend_tokenizer.to_str().encode("utf-8")
    specs = {
        "schema_version": 1,
        "upstream_license_audit": {
            "hf_qwen3_tts_0b6_base": {
                "repo": meta["repo_id"],
                "resolved_commit": meta["revision"],
                "license": "Apache-2.0",
            },
            "github_qwenlm_qwen3_tts": {
                "repo": DEFAULT_QWEN3_GITHUB_REPO,
                "resolved_commit": DEFAULT_QWEN3_GITHUB_REV,
                "license": "Apache-2.0",
            },
            "pypi_qwen_tts": {
                "version": importlib.metadata.version("qwen-tts"),
                "license": "Apache-2.0",
            },
            "shared_12hz_tokenizer": {
                "qwen3_base_subpath": "speech_tokenizer/model.safetensors",
                "qwen3_base_sha256": codec_inv["sha256"],
                "m5_codec_repo": DEFAULT_M5_CODEC_REPO,
                "m5_codec_revision": DEFAULT_M5_CODEC_REV,
                "qwen_standalone_codec_repo": QWEN_UPSTREAM_CODEC_REPO,
                "qwen_standalone_codec_revision": QWEN_UPSTREAM_CODEC_REV,
                "expected_shared_sha256": SHARED_CODEC_12HZ_SHA256,
                "sha256_matches_expected": codec_inv["sha256"] == SHARED_CODEC_12HZ_SHA256,
                "companion_configs": companion_comparison,
            },
        },
        "architecture_spec": {
            "bpe_tokenizer": {
                "tokenizer_class": "Qwen2TokenizerFast (built from vocab.json + merges.txt + tokenizer_config.json)",
                "vocab_size_config": tc["text_vocab_size"],
                "serialized_backend_tokenizer_bytes": len(backend_tok_json),
                "serialized_backend_tokenizer_sha256": sha256_bytes(backend_tok_json),
                "special_token_ids": {
                    "<|endoftext|>": 151643,
                    "<|im_start|>": raw_cfg["im_start_token_id"],
                    "<|im_end|>": raw_cfg["im_end_token_id"],
                    "assistant": raw_cfg["assistant_token_id"],
                    "newline": 198,
                    "<tts_pad>": raw_cfg["tts_pad_token_id"],
                    "<tts_text_bos>": raw_cfg["tts_bos_token_id"],
                    "<tts_text_eod>": raw_cfg["tts_eos_token_id"],
                    "<tts_text_bos_single>": 151674,
                    "<|audio_pad|>": 151675,
                },
                "prompt_templates": {
                    "target_text": "<|im_start|>assistant\\n{target_text}<|im_end|>\\n<|im_start|>assistant\\n",
                    "target_role_prefix_slice": "input_id[:, :3] == [151644, 77091, 198]",
                    "target_body_slice": "input_id[:, 3:-5]",
                    "target_stripped_suffix_slice": "input_id[:, -5:] == [151645, 198, 151644, 77091, 198]",
                    "ref_text_icl": "<|im_start|>assistant\\n{ref_text}<|im_end|>\\n",
                    "ref_body_slice": "ref_id[:, 3:-2]",
                },
            },
            "speaker_encoder_ecapa_tdnn": {
                "mel_spectrogram": {
                    "sample_rate": SAMPLE_RATE,
                    "n_fft": MEL_N_FFT,
                    "hop_length": MEL_HOP_SIZE,
                    "win_length": MEL_WIN_SIZE,
                    "n_mels": MEL_NUM_MELS,
                    "fmin": MEL_FMIN,
                    "fmax": MEL_FMAX,
                    "window": "hann (periodic=True)",
                    "center": False,
                    "external_pad": "(n_fft - hop_length) // 2 = 384 on each side, mode='reflect'",
                    "magnitude_formula": "sqrt(re^2 + im^2 + 1e-9)",
                    "power_or_magnitude": "magnitude (power=1.0)",
                    "mel_scale": "slaney",
                    "mel_norm": "slaney (2.0 / (mel_f[2:130] - mel_f[:128]))",
                    "log_compression": "ln(clamp(mel_basis @ mag, min=1e-5))",
                    "layout_into_encoder": "compute [B, 128, T_mel], transpose to [B, T_mel, 128], encoder transposes back to [B, 128, T_mel]",
                },
                "layers": {
                    "normalization": "NONE (zero BatchNorm layers)",
                    "conv_padding": "padding='same', padding_mode='reflect', bias=True on all Conv1d layers",
                    "enc_channels": [512, 512, 512, 512, 1536],
                    "enc_kernel_sizes": [5, 3, 3, 3, 1],
                    "enc_dilations": [1, 2, 3, 4, 1],
                    "enc_res2net_scale": 8,
                    "enc_se_channels": 128,
                    "enc_attention_channels": 128,
                    "enc_dim": 1024,
                    "mfa_input": "cat([blocks[1], blocks[2], blocks[3]], dim=1) (1536 ch; blocks[0] excluded)",
                    "asp_note": "asp.tdnn is a TimeDelayNetBlock (Conv1d + ReLU), so activation order is conv -> ReLU -> tanh -> conv -> softmax; variance uses population formula clamped at 1e-12 before sqrt",
                    "l2_normalized": False,
                },
            },
            "talker_lm": {
                "hidden_size": tc["hidden_size"],
                "intermediate_size": tc["intermediate_size"],
                "num_hidden_layers": tc["num_hidden_layers"],
                "num_attention_heads": tc["num_attention_heads"],
                "num_key_value_heads": tc["num_key_value_heads"],
                "head_dim": tc["head_dim"],
                "attention_bias": tc["attention_bias"],
                "rms_norm_eps": tc["rms_norm_eps"],
                "qk_norm": "per-head Qwen3RMSNorm(128, eps=1e-6) applied to q and k BEFORE RoPE",
                "rope_theta": tc["rope_theta"],
                "rope_scaling": tc["rope_scaling"],
                "mrope_equivalence": "Because Qwen3-TTS expands identical temporal/height/width position IDs across all 3 axes, interleaved 3D MRoPE [24, 20, 20] reduces identically to standard 1D split-half RoPE (head_dim=128, theta=1e6).",
                "text_embedding_shape": [tc["text_vocab_size"], tc["text_hidden_size"]],
                "text_projection": "Linear(2048->2048, bias=True) -> SiLU -> Linear(2048->1024, bias=True)",
                "codec_embedding_shape": [tc["vocab_size"], tc["hidden_size"]],
                "codec_head_shape": [tc["vocab_size"], tc["hidden_size"]],
                "codec_special_ids": {
                    "codec_pad_id": tc["codec_pad_id"],
                    "codec_bos_id": tc["codec_bos_id"],
                    "codec_eos_token_id": tc["codec_eos_token_id"],
                    "codec_think_id": tc["codec_think_id"],
                    "codec_nothink_id": tc["codec_nothink_id"],
                    "codec_think_bos_id": tc["codec_think_bos_id"],
                    "codec_think_eos_id": tc["codec_think_eos_id"],
                },
                "codec_language_id": tc["codec_language_id"],
                "prefill_and_trailing_fusion": {
                    "non_streaming_mode_default": False,
                    "role_embed": "text_proj(text_emb([151644, 77091, 198])) -> [1, 3, 1024]",
                    "codec_prefix_explicit_lang": "[think(2154), think_bos(2156), lang_id, think_eos(2157), xvec, pad(2148), bos(2149)] (len 7)",
                    "codec_prefix_auto_lang": "[nothink(2155), think_bos(2156), think_eos(2157), xvec, pad(2148), bos(2149)] (len 6)",
                    "header_embed": "cat([tts_pad * (len-2), tts_bos]) + codec_prefix[:-1]; prefix = cat([role_embed, header_embed]) (len 9 for explicit lang)",
                    "xvector_mode_non_streaming_false": "prefill = cat([prefix, text_proj(target[0:1]) + codec_emb(bos)]); trailing = cat([text_proj(target[1:]), tts_eos])",
                    "icl_mode_non_streaming_false": "text_e = cat([text_proj(cat([ref_body, target_body])), tts_eos]) (T1); codec_e = cat([codec_emb(bos), sum_g0..15(ref_code)]) (T2 = 1 + T_ref); if T1 > T2: icl_e = text_e[:T2] + codec_e, trailing = text_e[T2:]; else: icl_e = cat([text_e, tts_pad*(T2-T1)]) + codec_e, trailing = tts_pad; prefill = cat([prefix, icl_e])",
                    "per_step_talker_input": "sum(codec_emb(c0), cp.codec_embedding[0..14](c1..c15)) + (trailing[step] if step < len(trailing) else tts_pad)",
                },
            },
            "code_predictor": {
                "num_hidden_layers": cp["num_hidden_layers"],
                "hidden_size": cp["hidden_size"],
                "intermediate_size": cp["intermediate_size"],
                "num_attention_heads": cp["num_attention_heads"],
                "num_key_value_heads": cp["num_key_value_heads"],
                "head_dim": cp["head_dim"],
                "rms_norm_eps": cp["rms_norm_eps"],
                "qk_norm": "per-head Qwen3RMSNorm(128, eps=1e-6) before RoPE",
                "rope_theta": cp["rope_theta"],
                "rope_type": "1D split-half RoPE (no MRoPE)",
                "small_to_mtp_projection": "Identity (hidden_size == talker.hidden_size == 1024)",
                "num_code_groups": cp["num_code_groups"],
                "codec_embeddings_count": cp["num_code_groups"] - 1,
                "codec_embedding_shape": [cp["vocab_size"], tc["hidden_size"]],
                "lm_head_count": cp["num_code_groups"] - 1,
                "lm_head_shape": [cp["vocab_size"], cp["hidden_size"]],
                "step_0_input": "cat([past_hidden(1,1,1024), talker.codec_embedding(c0)(1,1,1024)], dim=1) -> pos [0, 1] -> lm_head[0](h[:, -1]) -> c1",
                "step_g_1_to_14_input": "cp.codec_embedding[g-1](c_g)(1,1,1024) -> pos [g+1] -> lm_head[g](h[:, -1]) -> c_{g+1}",
                "kv_cache": "Fresh cache per Talker frame (max seq len 16)",
            },
            "logits_processing_and_generation": {
                "talker_suppress_tokens": "[2048..3072) excluding codec_eos_token_id (2150)",
                "talker_min_new_tokens": 2,
                "talker_repetition_penalty_scope": "Applied to unique previously generated c0 token IDs (logit < 0 ? logit * penalty : logit / penalty) before min_new_tokens/suppress masking",
                "code_predictor_repetition_penalty": 1.0,
                "generation_config_defaults": gen_cfg,
                "icl_stage4_decode_note": "Concatenate [ref_codes, generated_codes] -> Codec12Hz::decode -> slice [cut:] where cut = int(T_ref / max(T_ref + T_gen, 1) * len(full_wav)) (== T_ref * 1920)",
            },
        },
        "qwen3_tts_0b6_base": {
            "config": raw_cfg,
            "generation_config": gen_cfg,
            "param_breakdown": breakdown,
            "weights": qwen_inv,
        },
        "shared_qwen3_12hz_codec": {
            "weights": codec_inv,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(specs, indent=2, ensure_ascii=False), encoding="utf-8")
    return specs


# ---------------------------------------------------------------------------
# End-to-End Synthesis Pipeline (x-vector & ICL, optional Golden capture)
# ---------------------------------------------------------------------------


def synthesize_one(
    model: Qwen3TtsBaselineModel,
    codec: Any,
    tokenizer: Any,
    ref_wav_24k: np.ndarray,
    target_text: str,
    language: str,
    mode: str = "xvector",
    ref_text: str | None = None,
    device: str = "cpu",
    do_sample: bool = True,
    temperature: float = 0.9,
    top_k: int = 50,
    top_p: float = 1.0,
    repetition_penalty: float = 1.05,
    subtalker_dosample: bool = True,
    subtalker_temperature: float = 0.9,
    subtalker_top_k: int = 50,
    subtalker_top_p: float = 1.0,
    non_streaming_mode: bool = False,
    min_new_tokens: int = 2,
    max_new_tokens: int = 400,
    seed: int = 42,
    capture_golden: bool = False,
) -> dict[str, Any]:
    if mode not in ("xvector", "icl"):
        raise ValueError(f"Unsupported mode `{mode}` (expected xvector|icl)")
    if mode == "icl" and (ref_text is None or ref_text == ""):
        raise ValueError("ref_text is required in icl mode")

    lang_norm = normalize_language_name(language)
    cfg = model.cfg
    model_dtype = next(model.parameters()).dtype
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # Stage 1: Tokenize prompts
    target_prompt_str = build_assistant_text(target_text)
    input_ids = tokenizer(target_prompt_str, return_tensors="pt")["input_ids"].to(device=device)
    role_prefix_ids = input_ids[:, :3]
    target_body_ids = input_ids[:, 3:-5]

    ref_prompt_str: str | None = None
    ref_full_ids: torch.Tensor | None = None
    ref_body_ids: torch.Tensor | None = None
    if mode == "icl":
        ref_prompt_str = build_ref_text(ref_text or "")
        ref_full_ids = tokenizer(ref_prompt_str, return_tensors="pt")["input_ids"].to(device=device)
        ref_body_ids = ref_full_ids[:, 3:-2]

    lang_id: int | None = None
    if lang_norm != "auto":
        assert cfg.codec_language_id is not None
        if lang_norm not in cfg.codec_language_id:
            raise ValueError(f"Language `{lang_norm}` not in codec_language_id")
        lang_id = int(cfg.codec_language_id[lang_norm])

    wav_t = torch.from_numpy(ref_wav_24k).unsqueeze(0).to(device=device, dtype=torch.float32)
    pad_mask = torch.ones_like(wav_t, dtype=torch.long)

    pre_quant_holder: list[torch.Tensor] = []
    dec_quant_holder: list[torch.Tensor] = []
    orig_enc_quant = codec.encoder.quantizer.encode
    if capture_golden:
        def _wrap_enc_quant(hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            pre_quant_holder.append(hidden_states.detach().cpu().float().contiguous())
            return orig_enc_quant(hidden_states, *args, **kwargs)
        codec.encoder.quantizer.encode = _wrap_enc_quant

    with torch.inference_mode():
        # Stage 2a: Speaker Encoder (Slaney mel -> ECAPA-TDNN -> raw 1024-dim x-vector)
        _sync_if_cuda(device)
        t0 = time.perf_counter()
        mel_spec = compute_qwen3_mel_spectrogram(wav_t)  # [1, 128, T_mel]
        spk_emb = model.speaker_encoder(mel_spec.transpose(1, 2).to(device=device, dtype=model_dtype))[0]
        _sync_if_cuda(device)
        t_spk = time.perf_counter()

        # Stage 2b: Shared 12Hz Codec Encoder (only needed for ICL, always captured for Golden)
        ref_codes: torch.Tensor | None = None
        if mode == "icl" or capture_golden:
            try:
                enc_out = codec.encode(wav_t, padding_mask=pad_mask)
            finally:
                if capture_golden:
                    codec.encoder.quantizer.encode = orig_enc_quant
            ref_codes = enc_out.audio_codes[0].to(device=device, dtype=torch.long)  # [T_ref, 16]
        _sync_if_cuda(device)
        t_enc = time.perf_counter()

        # Stage 3: Build Talker Prefill & Trailing Text Hidden
        t_lm0 = time.perf_counter()
        talker = model.talker
        text_emb_fn = talker.model.text_embedding
        codec_emb_fn = talker.model.codec_embedding
        tproj = talker.text_projection
        cp = talker.code_predictor

        tts_bos_e, tts_eos_e, tts_pad_e = tproj(
            text_emb_fn(
                torch.tensor(
                    [[cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id]],
                    device=device,
                    dtype=torch.long,
                )
            )
        ).chunk(3, dim=1)

        if lang_id is None:
            codec_prefix_ids = [[cfg.codec_nothink_id, cfg.codec_think_bos_id, cfg.codec_think_eos_id]]
        else:
            codec_prefix_ids = [
                [cfg.codec_think_id, cfg.codec_think_bos_id, lang_id, cfg.codec_think_eos_id]
            ]
        codec_emb_0 = codec_emb_fn(torch.tensor(codec_prefix_ids, device=device, dtype=torch.long))
        codec_emb_1 = codec_emb_fn(
            torch.tensor([[cfg.codec_pad_id, cfg.codec_bos_id]], device=device, dtype=torch.long)
        )
        codec_in = torch.cat([codec_emb_0, spk_emb.view(1, 1, -1).to(model_dtype), codec_emb_1], dim=1)

        role_embed = tproj(text_emb_fn(role_prefix_ids))
        header_embed = (
            torch.cat(
                [tts_pad_e.expand(1, codec_in.shape[1] - 2, -1), tts_bos_e],
                dim=1,
            )
            + codec_in[:, :-1]
        )
        prefix_embed = torch.cat([role_embed, header_embed], dim=1)

        if mode == "icl":
            assert ref_body_ids is not None and ref_codes is not None
            text_embed = torch.cat(
                [
                    tproj(text_emb_fn(torch.cat([ref_body_ids, target_body_ids], dim=-1))),
                    tts_eos_e,
                ],
                dim=1,
            )
            ref_frame_parts = [codec_emb_fn(ref_codes[:, :1])]
            for g in range(1, cfg.num_code_groups):
                ref_frame_parts.append(cp.model.codec_embedding[g - 1](ref_codes[:, g : g + 1]))
            ref_frames_embed = torch.cat(ref_frame_parts, dim=1).sum(dim=1).unsqueeze(0)
            codec_embed = torch.cat(
                [
                    codec_emb_fn(torch.tensor([[cfg.codec_bos_id]], device=device, dtype=torch.long)),
                    ref_frames_embed,
                ],
                dim=1,
            )
            t1 = text_embed.shape[1]
            t2 = codec_embed.shape[1]
            if non_streaming_mode:
                pad_toks = codec_emb_fn(
                    torch.full((1, t1), cfg.codec_pad_id, device=device, dtype=torch.long)
                )
                icl_embed = torch.cat([text_embed + pad_toks, codec_embed + tts_pad_e], dim=1)
                trailing_text_hidden = tts_pad_e
            else:
                if t1 > t2:
                    icl_embed = text_embed[:, :t2] + codec_embed
                    trailing_text_hidden = text_embed[:, t2:]
                else:
                    pad_tail = tts_pad_e.expand(1, t2 - t1, -1)
                    icl_embed = torch.cat([text_embed, pad_tail], dim=1) + codec_embed
                    trailing_text_hidden = tts_pad_e
            prefill_embed = torch.cat([prefix_embed, icl_embed], dim=1)
        else:
            if non_streaming_mode:
                body_and_eos = torch.cat([tproj(text_emb_fn(target_body_ids)), tts_eos_e], dim=1)
                pad_toks = codec_emb_fn(
                    torch.full((1, body_and_eos.shape[1]), cfg.codec_pad_id, device=device, dtype=torch.long)
                )
                bos_tok = tts_pad_e + codec_emb_fn(
                    torch.tensor([[cfg.codec_bos_id]], device=device, dtype=torch.long)
                )
                prefill_embed = torch.cat([prefix_embed, body_and_eos + pad_toks, bos_tok], dim=1)
                trailing_text_hidden = tts_pad_e
            else:
                first_tok_e = tproj(text_emb_fn(target_body_ids[:, :1])) + codec_in[:, -1:]
                prefill_embed = torch.cat([prefix_embed, first_tok_e], dim=1)
                trailing_text_hidden = torch.cat(
                    [tproj(text_emb_fn(target_body_ids[:, 1:])), tts_eos_e], dim=1
                )

        talker_cache = KvCache(cfg.num_layers)
        hidden_states = talker.model(prefill_embed, talker_cache)
        past_hidden = hidden_states[:, -1:, :]  # [1, 1, 1024]

        suppress_ids = torch.tensor(
            [
                i
                for i in range(cfg.codec_vocab_size - 1024, cfg.codec_vocab_size)
                if i != cfg.codec_eos_token_id
            ],
            dtype=torch.long,
            device=device,
        )

        golden_lm: dict[str, torch.Tensor] = {}
        if capture_golden:
            golden_lm["prefill_embeds"] = prefill_embed.detach().cpu().float().contiguous()
            golden_lm["trailing_text_hidden"] = trailing_text_hidden.detach().cpu().float().contiguous()
            golden_lm["tts_pad_embed"] = tts_pad_e.detach().cpu().float().contiguous()

        c0_history: list[int] = []
        frames: list[torch.Tensor] = []
        eos_hit = False

        for step in range(max_new_tokens):
            raw_logits = talker.codec_head(past_hidden[:, -1, :]).float()  # [1, 3072]
            proc_logits = apply_repetition_penalty(raw_logits, c0_history, repetition_penalty)

            if capture_golden and step == 2:
                # Save finite logits for active codec tokens [0..2047] + EOS [2150] (post rep_penalty).
                eos_col = proc_logits[:, cfg.codec_eos_token_id : cfg.codec_eos_token_id + 1]
                golden_lm["step2_c0_active_and_eos_logits"] = (
                    torch.cat([proc_logits[:, :2048], eos_col], dim=-1).detach().cpu().float().contiguous()
                )

            masked_logits = proc_logits.clone()
            masked_logits[:, suppress_ids] = float("-inf")
            if step < min_new_tokens:
                masked_logits[:, cfg.codec_eos_token_id] = float("-inf")

            c0 = sample_token(
                masked_logits,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=gen,
            )  # [1]
            c0_int = int(c0.item())

            if capture_golden and step == 0:
                golden_lm["step0_talker_hidden"] = past_hidden.squeeze(1).detach().cpu().float().contiguous()
                golden_lm["step0_c0_raw_logits"] = raw_logits.detach().cpu().float().contiguous()
                golden_lm["step0_c0_active_logits"] = raw_logits[:, :2048].detach().cpu().float().contiguous()
                golden_lm["step0_c0_argmax"] = c0.detach().cpu().to(torch.int64).contiguous()
            elif capture_golden and step == 1:
                golden_lm["step1_talker_hidden"] = past_hidden.squeeze(1).detach().cpu().float().contiguous()
                golden_lm["step1_c0_raw_logits"] = raw_logits.detach().cpu().float().contiguous()
                golden_lm["step1_c0_active_logits"] = proc_logits[:, :2048].detach().cpu().float().contiguous()

            if c0_int == cfg.codec_eos_token_id:
                eos_hit = True
                break

            c0_history.append(c0_int)

            # 5-layer Code Predictor for groups 1..15
            c0_embed = codec_emb_fn(c0.view(1, 1))
            cp_cache = KvCache(cfg.cp_num_layers)
            cp_in = torch.cat([past_hidden, c0_embed], dim=1)  # [1, 2, 1024]
            cp_h = cp.model(cp_in, cp_cache)[:, -1, :]  # [1, 1024]

            group_tokens = [c0]
            group_embeds = [c0_embed]
            cp_h_list: list[torch.Tensor] = []
            cp_logits_list: list[torch.Tensor] = []

            for g in range(cfg.num_code_groups - 1):
                g_logits = cp.lm_head[g](cp_h).float()  # [1, 2048]
                if capture_golden and step == 0:
                    cp_h_list.append(cp_h.squeeze(0).detach().cpu().float())
                    cp_logits_list.append(g_logits.squeeze(0).detach().cpu().float())
                cg = sample_token(
                    g_logits,
                    do_sample=subtalker_dosample,
                    temperature=subtalker_temperature,
                    top_k=subtalker_top_k,
                    top_p=subtalker_top_p,
                    generator=gen,
                )
                group_tokens.append(cg)
                cg_embed = cp.model.codec_embedding[g](cg.view(1, 1))
                group_embeds.append(cg_embed)
                if g < cfg.num_code_groups - 2:
                    cp_h = cp.model(cg_embed, cp_cache)[:, -1, :]

            frame = torch.stack(group_tokens, dim=1)  # [1, 16]
            frames.append(frame)

            if capture_golden and step == 0:
                golden_lm["step0_cp_hidden_1_15"] = torch.stack(cp_h_list, dim=0).contiguous()
                golden_lm["step0_cp_logits_1_15"] = torch.stack(cp_logits_list, dim=0).contiguous()
                golden_lm["step0_cp_argmax_1_15"] = (
                    torch.cat(group_tokens[1:], dim=0).detach().cpu().to(torch.int64).contiguous()
                )
            elif capture_golden and step == 1:
                golden_lm["step1_frame_codes"] = frame.squeeze(0).detach().cpu().to(torch.int64).contiguous()

            next_embed = torch.cat(group_embeds, dim=1).sum(dim=1, keepdim=True)
            if step < trailing_text_hidden.shape[1]:
                next_embed = next_embed + trailing_text_hidden[:, step : step + 1]
            else:
                next_embed = next_embed + tts_pad_e
            past_hidden = talker.model(next_embed, talker_cache)

        _sync_if_cuda(device)
        t_lm1 = time.perf_counter()

        pred_codes = (
            torch.cat(frames, dim=0)
            if frames
            else torch.zeros((1, cfg.num_code_groups), dtype=torch.long, device=device)
        )

        # Stage 4: Shared 12Hz Audio Decoder
        if mode == "icl" and ref_codes is not None:
            decode_input = torch.cat([ref_codes, pred_codes], dim=0).unsqueeze(0)
        else:
            decode_input = pred_codes.unsqueeze(0)

        def _hook_pre_conv(_mod: Any, inputs: tuple[Any, ...]) -> None:
            dec_quant_holder.append(inputs[0].detach().cpu().float().contiguous())

        handle = codec.decoder.pre_conv.register_forward_pre_hook(_hook_pre_conv) if capture_golden else None
        _sync_if_cuda(device)
        t_dec0 = time.perf_counter()
        try:
            dec_out = codec.decode(decode_input)
        finally:
            if handle is not None:
                handle.remove()
        _sync_if_cuda(device)
        t_dec1 = time.perf_counter()

        full_wav = dec_out.audio_values[0].detach().cpu().float().numpy()
        if mode == "icl" and ref_codes is not None:
            ref_len = int(ref_codes.shape[0])
            total_len = int(decode_input.shape[1])
            cut = int(ref_len / max(total_len, 1) * full_wav.shape[0])
            gen_wav = full_wav[cut:]
        else:
            gen_wav = full_wav

    spk_ms = (t_spk - t0) * 1000.0
    enc_ms = (t_enc - t_spk) * 1000.0
    lm_ms = (t_lm1 - t_lm0) * 1000.0
    dec_ms = (t_dec1 - t_dec0) * 1000.0
    total_ms = spk_ms + enc_ms + lm_ms + dec_ms
    out_dur_s = float(len(gen_wav) / SAMPLE_RATE)
    rtf = (total_ms / 1000.0) / out_dur_s if out_dur_s > 0 else float("inf")

    result: dict[str, Any] = {
        "mode": mode,
        "language": lang_norm,
        "language_id": lang_id,
        "target_prompt": target_prompt_str,
        "ref_prompt": ref_prompt_str,
        "ref_frames": int(ref_codes.shape[0]) if ref_codes is not None else 0,
        "gen_frames": int(len(frames)),
        "eos_hit": eos_hit,
        "repetition_penalty": repetition_penalty,
        "timings_ms": {
            "speaker_encoder_ms": round(spk_ms, 2),
            "codec_encoder_ms": round(enc_ms, 2),
            "talker_ms": round(lm_ms, 2),
            "codec_decoder_ms": round(dec_ms, 2),
            "total_ms": round(total_ms, 2),
        },
        "ref_duration_s": round(float(len(ref_wav_24k) / SAMPLE_RATE), 4),
        "out_duration_s": round(out_dur_s, 4),
        "rtf": round(rtf, 4),
        "wav_metrics": compute_wav_metrics(gen_wav),
        "wav": gen_wav,
    }
    if capture_golden:
        assert ref_codes is not None
        golden_lm["generated_codec_ids"] = pred_codes.detach().cpu().to(torch.int64).contiguous()
        stage1: dict[str, torch.Tensor] = {
            "assistant_input_ids": input_ids.squeeze(0).detach().cpu().to(torch.int64).contiguous().clone(),
            "role_prefix_ids": role_prefix_ids.squeeze(0).detach().cpu().to(torch.int64).contiguous().clone(),
            "target_body_ids": target_body_ids.squeeze(0).detach().cpu().to(torch.int64).contiguous().clone(),
            "language_id": torch.tensor([lang_id if lang_id is not None else -1], dtype=torch.int64),
        }
        if ref_full_ids is not None and ref_body_ids is not None:
            stage1["ref_full_ids"] = ref_full_ids.squeeze(0).detach().cpu().to(torch.int64).contiguous().clone()
            stage1["ref_body_ids"] = ref_body_ids.squeeze(0).detach().cpu().to(torch.int64).contiguous().clone()
        result["golden"] = {
            "stage1": stage1,
            "stage2a": {
                "ref_waveform_24k": wav_t.detach().cpu().float().contiguous(),
                "ref_mel_spectrogram": mel_spec.detach().cpu().float().contiguous(),
                "xvector_embedding": spk_emb.detach().cpu().float().contiguous(),
            },
            "stage2b": {
                "ref_waveform_24k": wav_t.detach().cpu().float().contiguous(),
                "ref_pre_quantizer_latent": pre_quant_holder[0] if pre_quant_holder else torch.empty(0),
                "ref_codes": ref_codes.detach().cpu().to(torch.int64).contiguous(),
            },
            "stage3": golden_lm,
            "stage4": {
                "decode_input_codes": decode_input.detach().cpu().to(torch.int64).contiguous(),
                "gen_quantizer_decoded": dec_quant_holder[0] if dec_quant_holder else torch.empty(0),
                "decoded_full_waveform_24k": torch.from_numpy(full_wav).float().contiguous(),
                "gen_waveform_24k": torch.from_numpy(gen_wav).float().contiguous(),
            },
        }
    return result


def save_golden_case_dir(
    case_dir: Path,
    case_id: str,
    res: dict[str, Any],
    meta: dict[str, Any],
    ref_text: str | None,
    target_text: str,
    device: str,
    model_dtype: torch.dtype,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    case_dir.mkdir(parents=True, exist_ok=True)
    golden = res["golden"]
    file_map = {
        "stage1_bpe_tokenizer.safetensors": golden["stage1"],
        "stage2a_speaker_encoder.safetensors": golden["stage2a"],
        "stage2b_codec_encoder.safetensors": golden["stage2b"],
        "stage3_talker_greedy.safetensors": golden["stage3"],
        "stage4_codec_decoder.safetensors": golden["stage4"],
    }
    files_meta: list[dict[str, Any]] = []
    for fname, tensors in file_map.items():
        fpath = case_dir / fname
        safe_tensors = {k: v.detach().contiguous().clone() for k, v in tensors.items()}
        save_file(safe_tensors, str(fpath))
        t_list = [
            {"name": k, "dtype": str(v.dtype), "shape": list(v.shape)}
            for k, v in sorted(safe_tensors.items())
        ]
        files_meta.append(
            {
                "file": fname,
                "size_bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
                "tensor_count": len(t_list),
                "tensors": t_list,
            }
        )

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "case_id": case_id,
        "model_repo": meta["repo_id"],
        "model_revision": meta["revision"],
        "mode": res["mode"],
        "language": res["language"],
        "language_id": res["language_id"],
        "ref_text": ref_text,
        "target_text": target_text,
        "target_prompt": res["target_prompt"],
        "ref_prompt": res["ref_prompt"],
        "device": device,
        "model_dtype": str(model_dtype),
        "codec_dtype": "torch.float32",
        "greedy": True,
        "repetition_penalty": res["repetition_penalty"],
        "ref_frames": res["ref_frames"],
        "gen_frames": res["gen_frames"],
        "eos_hit": res["eos_hit"],
        "out_duration_s": res["out_duration_s"],
        "wav_metrics": res["wav_metrics"],
        "files": files_meta,
    }
    if extra_meta:
        manifest.update(extra_meta)
    (case_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Clean-room MIT Qwen3-TTS-12Hz-0.6B-Base inference baseline and Golden fixture exporter."
    )
    p.add_argument("--ref-audio", type=Path, required=True, help="Path to reference speech audio.")
    p.add_argument("--ref-text", type=str, default=None, help="Exact transcript of --ref-audio (required for ICL).")
    p.add_argument("--target-text", "--text", dest="target_text", type=str, required=True, help="Target text to synthesize.")
    p.add_argument("--language", "--lang", dest="language", type=str, default="korean", help="Language name or code (auto/ko/en/...).")
    p.add_argument("--mode", type=str, default="xvector", choices=["xvector", "icl"])
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--dtype", type=str, default="auto", choices=["auto", "float32", "bfloat16"])
    p.add_argument("--greedy", action="store_true", help="Use deterministic greedy decoding for talker and code predictor.")
    p.add_argument("--repetition-penalty", type=float, default=1.05)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--no-subtalker-dosample", action="store_true")
    p.add_argument("--subtalker-temperature", type=float, default=0.9)
    p.add_argument("--subtalker-top-k", type=int, default=50)
    p.add_argument("--subtalker-top-p", type=float, default=1.0)
    p.add_argument("--non-streaming-mode", action="store_true")
    p.add_argument("--min-new-tokens", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-trim-ref-silence", action="store_true")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/voice-clone-qwen3-m0-samples"))
    p.add_argument("--out-wav", type=Path, default=None)
    p.add_argument("--export-fixtures", "--export-golden", dest="export_fixtures", type=Path, default=None)
    p.add_argument("--export-model-specs", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    device, model_dtype = resolve_device_and_dtype(args.device, args.dtype)
    if device == "cuda":
        configure_cuda_safety(0.12)

    model, codec, tokenizer, meta = load_qwen3_models(device=device, model_dtype=model_dtype)
    if args.export_model_specs is not None:
        export_model_specs(args.export_model_specs, meta, tokenizer)

    ref_wav, ref_info = load_reference_audio(
        args.ref_audio, trim_silence=not args.no_trim_ref_silence
    )
    do_sample = not args.greedy
    sub_sample = (not args.greedy) and (not args.no_subtalker_dosample)
    res = synthesize_one(
        model=model,
        codec=codec,
        tokenizer=tokenizer,
        ref_wav_24k=ref_wav,
        target_text=args.target_text,
        language=args.language,
        mode=args.mode,
        ref_text=args.ref_text,
        device=device,
        do_sample=do_sample,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        subtalker_dosample=sub_sample,
        subtalker_temperature=args.subtalker_temperature,
        subtalker_top_k=args.subtalker_top_k,
        subtalker_top_p=args.subtalker_top_p,
        non_streaming_mode=args.non_streaming_mode,
        min_new_tokens=args.min_new_tokens,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        capture_golden=args.export_fixtures is not None,
    )

    out_wav = args.out_wav or (args.out_dir / f"output_{args.mode}.wav")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), np.clip(res["wav"], -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")

    if args.export_fixtures is not None:
        lang_tag = normalize_language_name(args.language)[:2]
        case_id = f"{lang_tag}_{args.mode}"
        save_golden_case_dir(
            case_dir=args.export_fixtures / case_id,
            case_id=case_id,
            res=res,
            meta=meta,
            ref_text=args.ref_text,
            target_text=args.target_text,
            device=device,
            model_dtype=model_dtype,
        )

    summary = {
        "device": device,
        "model_dtype": str(model_dtype),
        "platform": platform.machine(),
        "mode": args.mode,
        "language": res["language"],
        "out_wav": str(out_wav),
        "ref_info": ref_info,
        "ref_frames": res["ref_frames"],
        "gen_frames": res["gen_frames"],
        "eos_hit": res["eos_hit"],
        "repetition_penalty": args.repetition_penalty,
        "timings_ms": res["timings_ms"],
        "rtf": res["rtf"],
        "peak_rss_mb": peak_rss_mb(),
        "wav_metrics": res["wav_metrics"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
