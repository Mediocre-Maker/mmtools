"""Clean-room MIT Python (uv) baseline for GPT-SoVITS v2ProPlus (32 kHz).

Uses only permissive dependencies already locked in `tools/voice-clone/scripts/uv.lock`
(torch, transformers, safetensors, huggingface_hub, soundfile, scipy, numpy) with zero
GPL/LGPL/AGPL packages (no librosa, soxr, torchaudio, eunjeon, or Wiktionary ko-pron).

Supports:
- Pinned download of the 4-module non-Chinese core from `lj1995/GPT-SoVITS` (MIT)
  plus optional `chinese-roberta-wwm-ext-large` (Apache-2.0) strictly for Audit #1.
- Pure-Rust `voice-ko-g2p` invocation (prebuilt `g2p_eval` binary) or JSON override.
- Deterministic greedy and seeded top-k/top-p inference with full Stage 1-4 trace.
- Weight-norm & BatchNorm2d folding verification and `model-specs.json` inventory export.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import resource
import subprocess
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from scipy.signal import resample_poly
from torch.nn.utils import remove_weight_norm, weight_norm
from transformers import AutoModelForMaskedLM, AutoTokenizer, HubertModel

warnings.filterwarnings("ignore", category=FutureWarning)

DEFAULT_GSV_REPO = "lj1995/GPT-SoVITS"
DEFAULT_GSV_REV = "8f8857563c040d542de108a2c18b0425abd6c9c5"
DEFAULT_ROBERTA_REPO = "hfl/chinese-roberta-wwm-ext-large"
DEFAULT_ROBERTA_REV = "a25cc9e05974bd9687e528edd516f2cfdb3f5db9"

CORE_FILES = {
    "hubert_config": "chinese-hubert-base/config.json",
    "hubert_preproc": "chinese-hubert-base/preprocessor_config.json",
    "hubert_weights": "chinese-hubert-base/pytorch_model.bin",
    "sv_weights": "sv/pretrained_eres2netv2w24s4ep4.ckpt",
    "t2s_weights": "s1v3.ckpt",
    "vits_weights": "v2Pro/s2Gv2ProPlus.pth",
}

ROBERTA_GSV_FILES = {
    "config": "chinese-roberta-wwm-ext-large/config.json",
    "weights": "chinese-roberta-wwm-ext-large/pytorch_model.bin",
    "tokenizer": "chinese-roberta-wwm-ext-large/tokenizer.json",
}

SAMPLE_RATE_VITS = 32_000
SAMPLE_RATE_SSL = 16_000
FILTER_LENGTH = 2048
HOP_LENGTH = 640
WIN_LENGTH = 2048
LRELU_SLOPE = 0.1
DEFAULT_CUDA_MEM_FRACTION = 0.15
MAX_TENSOR_BUFFER_BYTES = 32 * 1024 * 1024

DEFAULT_G2P_EVAL_BIN = (
    Path(__file__).resolve().parent.parent
    / "target"
    / "release"
    / "examples"
    / "g2p_eval"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def read_meminfo_mb() -> dict[str, float]:
    info: dict[str, float] = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].rstrip(":") in {
                "MemTotal",
                "MemFree",
                "MemAvailable",
                "SwapTotal",
                "SwapFree",
            }:
                info[parts[0].rstrip(":")] = round(float(parts[1]) / 1024.0, 1)
    return info


def configure_cuda_safety(mem_fraction: float = DEFAULT_CUDA_MEM_FRACTION) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(mem_fraction)


def compute_wav_metrics(wav: np.ndarray, sr: int = SAMPLE_RATE_VITS) -> dict[str, Any]:
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    n = int(x.size)
    non_nan = bool(not np.isnan(x).any())
    non_inf = bool(not np.isinf(x).any())
    if n == 0 or not non_nan or not non_inf:
        return {
            "non_empty": n > 0,
            "non_nan": non_nan,
            "non_inf": non_inf,
            "non_silent": False,
            "num_samples": n,
            "sample_rate": int(sr),
            "duration_s": round(n / max(sr, 1), 4),
            "rms": 0.0,
            "rms_dbfs": -120.0,
            "peak": 0.0,
            "peak_dbfs": -120.0,
            "clipping_samples": 0,
            "active_frame_ratio": 0.0,
        }
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    peak = float(np.max(np.abs(x)))
    clip = int(np.sum(np.abs(x) >= 0.9999))
    win = max(int(sr * 0.02), 1)
    n_frames = n // win
    if n_frames > 0:
        frames = x[: n_frames * win].reshape(n_frames, win)
        f_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
        active_ratio = float(np.mean(f_rms > 0.01))
    else:
        active_ratio = float(rms > 0.01)
    return {
        "non_empty": True,
        "non_nan": True,
        "non_inf": True,
        "non_silent": rms > 1e-4,
        "num_samples": n,
        "sample_rate": int(sr),
        "duration_s": round(n / sr, 4),
        "rms": round(rms, 6),
        "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-6)), 2),
        "peak": round(peak, 6),
        "peak_dbfs": round(20.0 * math.log10(max(peak, 1e-6)), 2),
        "clipping_samples": clip,
        "active_frame_ratio": round(active_ratio, 4),
    }


def download_core_checkpoints(
    repo_id: str = DEFAULT_GSV_REPO,
    revision: str = DEFAULT_GSV_REV,
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for key, filename in CORE_FILES.items():
        paths[key] = Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision))
    return paths


def download_roberta_audit_files(
    gsv_repo: str = DEFAULT_GSV_REPO,
    gsv_rev: str = DEFAULT_GSV_REV,
) -> Path:
    """Download chinese-roberta-wwm-ext-large strictly for Audit #1 omission verification."""
    last_path: Path | None = None
    for filename in ROBERTA_GSV_FILES.values():
        last_path = Path(hf_hub_download(repo_id=gsv_repo, filename=filename, revision=gsv_rev))
    assert last_path is not None
    return last_path.parent


def load_sovits_checkpoint(sovits_path: Path) -> dict[str, Any]:
    """Load GPT-SoVITS v2ProPlus checkpoint handling the custom 2-byte version header."""
    import io

    with sovits_path.open("rb") as f:
        head = f.read(2)
        if head != b"PK":
            data = b"PK" + f.read()
            return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    return torch.load(str(sovits_path), map_location="cpu", weights_only=False)


# ---------------------------------------------------------------------------
# Pure-PyTorch Audio / Spectrogram / Kaldi Fbank Frontends
# ---------------------------------------------------------------------------


def resample_audio_np(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if int(src_sr) == int(dst_sr):
        return np.asarray(wav, dtype=np.float32)
    g = math.gcd(int(src_sr), int(dst_sr))
    return resample_poly(wav, int(dst_sr) // g, int(src_sr) // g).astype(np.float32)


def prepare_reference_waveforms(
    ref_audio_path: Path,
    trim_silence: bool = True,
    rms_thresh: float = 0.01,
    pad_ms: int = 80,
) -> dict[str, Any]:
    wav, sr = sf.read(str(ref_audio_path), dtype="float32")
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    raw_duration_s = round(len(wav) / sr, 4) if sr > 0 else 0.0
    if trim_silence and len(wav) > sr // 5:
        win = max(int(sr * 0.02), 1)
        n_frames = len(wav) // win
        if n_frames > 0:
            frames = wav[: n_frames * win].reshape(n_frames, win)
            f_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
            active = np.where(f_rms > rms_thresh)[0]
            if active.size > 0:
                pad = int(sr * pad_ms / 1000)
                s0 = max(int(active[0]) * win - pad, 0)
                s1 = min(int(active[-1] + 1) * win + pad, len(wav))
                wav = wav[s0:s1]
    trimmed_duration_s = round(len(wav) / sr, 4) if sr > 0 else 0.0

    wav_32k = resample_audio_np(wav, sr, SAMPLE_RATE_VITS)
    max_abs = float(np.max(np.abs(wav_32k))) if wav_32k.size else 0.0
    if max_abs > 1.0:
        wav_32k = wav_32k / min(2.0, max_abs)

    # Matching TTS.py: spec uses wav_32k; SV uses wav_32k resampled to 16 kHz;
    # CN-HuBERT uses wav_16k concatenated with 0.3s (9,600 samples at 32k*0.3) trailing zeros.
    wav_16k = resample_audio_np(wav_32k, SAMPLE_RATE_VITS, SAMPLE_RATE_SSL)
    zero_pad = np.zeros(int(SAMPLE_RATE_VITS * 0.3), dtype=np.float32)
    wav_16k_padded = np.concatenate([wav_16k, zero_pad], axis=0)

    return {
        "source_sr": int(sr),
        "raw_duration_s": raw_duration_s,
        "trimmed_duration_s": trimmed_duration_s,
        "wav_32k": wav_32k,
        "wav_16k": wav_16k,
        "wav_16k_padded": wav_16k_padded,
    }


def spectrogram_torch(
    y: torch.Tensor,
    n_fft: int = FILTER_LENGTH,
    hop_size: int = HOP_LENGTH,
    win_size: int = WIN_LENGTH,
    center: bool = False,
) -> torch.Tensor:
    pad = int((n_fft - hop_size) / 2)
    y_pad = F.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    win = torch.hann_window(win_size, device=y.device, dtype=torch.float32)
    spec_c = torch.stft(
        y_pad.float(),
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=win,
        center=center,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    mag = torch.sqrt(spec_c.real.pow(2) + spec_c.imag.pow(2) + 1e-8)
    return mag.to(dtype=y.dtype)


def _kaldi_mel_banks(
    num_bins: int = 80,
    window_length_padded: int = 512,
    sample_freq: float = 16000.0,
    low_freq: float = 20.0,
    high_freq: float = 0.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    num_fft_bins = window_length_padded // 2
    nyquist = 0.5 * sample_freq
    hi = nyquist + high_freq if high_freq <= 0.0 else high_freq
    fft_bin_width = sample_freq / window_length_padded
    mel_low = 1127.0 * math.log(1.0 + low_freq / 700.0)
    mel_high = 1127.0 * math.log(1.0 + hi / 700.0)
    mel_delta = (mel_high - mel_low) / (num_bins + 1)

    b = torch.arange(num_bins, dtype=torch.float32, device=device).unsqueeze(1)
    left_mel = mel_low + b * mel_delta
    center_mel = mel_low + (b + 1.0) * mel_delta
    right_mel = mel_low + (b + 2.0) * mel_delta
    freqs = fft_bin_width * torch.arange(num_fft_bins, dtype=torch.float32, device=device)
    mel = (1127.0 * torch.log1p(freqs / 700.0)).unsqueeze(0)

    up = (mel - left_mel) / (center_mel - left_mel)
    down = (right_mel - mel) / (right_mel - center_mel)
    bins = torch.clamp(torch.minimum(up, down), min=0.0)
    return F.pad(bins, (0, 1), mode="constant", value=0.0)


def kaldi_fbank_80(
    waveform_16k: torch.Tensor,
    num_mel_bins: int = 80,
    sample_frequency: float = 16000.0,
    frame_length_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    preemphasis: float = 0.97,
) -> torch.Tensor:
    """Exact pure-PyTorch equivalent of GPT-SoVITS `eres2net/kaldi.py:fbank(..., dither=0)`."""
    x = waveform_16k.float()
    if x.ndim == 2:
        x = x[0]
    win_size = int(sample_frequency * frame_length_ms * 0.001)  # 400
    win_shift = int(sample_frequency * frame_shift_ms * 0.001)  # 160
    padded_size = 1 << (win_size - 1).bit_length()  # 512
    n = x.size(0)
    m = 1 + (n - win_size) // win_shift
    strides = (win_shift * x.stride(0), x.stride(0))
    frames = x.as_strided((m, win_size), strides).clone()
    frames = frames - frames.mean(dim=1, keepdim=True)
    if preemphasis != 0.0:
        offset = F.pad(frames.unsqueeze(0), (1, 0), mode="replicate").squeeze(0)
        frames = frames - preemphasis * offset[:, :-1]
    povey = torch.hann_window(win_size, periodic=False, device=x.device, dtype=torch.float32).pow(0.85)
    frames = frames * povey.unsqueeze(0)
    if padded_size != win_size:
        frames = F.pad(frames, (0, padded_size - win_size), mode="constant", value=0.0)
    spectrum = torch.fft.rfft(frames).abs().pow(2.0)
    mel_fb = _kaldi_mel_banks(
        num_bins=num_mel_bins,
        window_length_padded=padded_size,
        sample_freq=sample_frequency,
        device=x.device,
    )
    eps = torch.finfo(torch.float32).eps
    mel_e = torch.mm(spectrum, mel_fb.T)
    return torch.clamp(mel_e, min=eps).log()


# ---------------------------------------------------------------------------
# Module 2: ERes2NetV2 Speaker Verification Encoder (Apache-2.0 arch)
# ---------------------------------------------------------------------------


class _BoundedReLU(nn.Hardtanh):
    def __init__(self, inplace: bool = False):
        super().__init__(0, 20, inplace)


class _AFF(nn.Module):
    def __init__(self, channels: int = 64, r: int = 4):
        super().__init__()
        inter = int(channels // r)
        self.local_att = nn.Sequential(
            nn.Conv2d(channels * 2, inter, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter),
            nn.SiLU(inplace=True),
            nn.Conv2d(inter, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor, ds_y: torch.Tensor) -> torch.Tensor:
        xa = torch.cat((x, ds_y), dim=1)
        x_att = 1.0 + torch.tanh(self.local_att(xa))
        return x * x_att + ds_y * (2.0 - x_att)


class _BasicBlockERes2NetV2(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1, baseWidth: int = 24, scale: int = 4, expansion: int = 4):
        super().__init__()
        width = int(math.floor(planes * (baseWidth / 64.0)))
        self.conv1 = nn.Conv2d(in_planes, width * scale, kernel_size=1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(width * scale)
        self.convs = nn.ModuleList([nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False) for _ in range(scale)])
        self.bns = nn.ModuleList([nn.BatchNorm2d(width) for _ in range(scale)])
        self.relu = _BoundedReLU(inplace=True)
        self.conv3 = nn.Conv2d(width * scale, planes * expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * expansion)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(expansion * planes),
            )
        self.width = width
        self.nums = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        spx = torch.split(out, self.width, 1)
        acc = None
        for i in range(self.nums):
            sp = spx[i] if i == 0 else sp + spx[i]
            sp = self.relu(self.bns[i](self.convs[i](sp)))
            acc = sp if acc is None else torch.cat((acc, sp), 1)
        out = self.bn3(self.conv3(acc)) + self.shortcut(x)
        return self.relu(out)


class _BasicBlockERes2NetV2AFF(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1, baseWidth: int = 24, scale: int = 4, expansion: int = 4):
        super().__init__()
        width = int(math.floor(planes * (baseWidth / 64.0)))
        self.conv1 = nn.Conv2d(in_planes, width * scale, kernel_size=1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(width * scale)
        self.convs = nn.ModuleList([nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False) for _ in range(scale)])
        self.bns = nn.ModuleList([nn.BatchNorm2d(width) for _ in range(scale)])
        self.fuse_models = nn.ModuleList([_AFF(channels=width, r=4) for _ in range(scale - 1)])
        self.relu = _BoundedReLU(inplace=True)
        self.conv3 = nn.Conv2d(width * scale, planes * expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * expansion)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(expansion * planes),
            )
        self.width = width
        self.nums = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        spx = torch.split(out, self.width, 1)
        acc = None
        for i in range(self.nums):
            sp = spx[i] if i == 0 else self.fuse_models[i - 1](sp, spx[i])
            sp = self.relu(self.bns[i](self.convs[i](sp)))
            acc = sp if acc is None else torch.cat((acc, sp), 1)
        out = self.bn3(self.conv3(acc)) + self.shortcut(x)
        return self.relu(out)


class ERes2NetV2(nn.Module):
    def __init__(
        self,
        num_blocks: list[int] | None = None,
        m_channels: int = 64,
        feat_dim: int = 80,
        embedding_size: int = 192,
        baseWidth: int = 24,
        scale: int = 4,
        expansion: int = 4,
    ):
        super().__init__()
        if num_blocks is None:
            num_blocks = [3, 4, 6, 3]
        self.in_planes = m_channels
        self.baseWidth = baseWidth
        self.scale = scale
        self.expansion = expansion
        self.stats_dim = int(feat_dim / 8) * m_channels * 8

        self.conv1 = nn.Conv2d(1, m_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(m_channels)
        self.layer1 = self._make_layer(_BasicBlockERes2NetV2, m_channels, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(_BasicBlockERes2NetV2, m_channels * 2, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(_BasicBlockERes2NetV2AFF, m_channels * 4, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(_BasicBlockERes2NetV2AFF, m_channels * 8, num_blocks[3], stride=2)
        self.layer3_ds = nn.Conv2d(
            m_channels * 4 * expansion,
            m_channels * 8 * expansion,
            kernel_size=3,
            padding=1,
            stride=2,
            bias=False,
        )
        self.fuse34 = _AFF(channels=m_channels * 8 * expansion, r=4)
        # Included so checkpoint loads with strict=True (not called by forward3).
        self.seg_1 = nn.Linear(self.stats_dim * expansion * 2, embedding_size)

    def _make_layer(self, block_cls: type[nn.Module], planes: int, count: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (count - 1)
        layers = []
        for s in strides:
            layers.append(
                block_cls(self.in_planes, planes, s, baseWidth=self.baseWidth, scale=self.scale, expansion=self.expansion)
            )
            self.in_planes = planes * self.expansion
        return nn.Sequential(*layers)

    def forward3(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1).unsqueeze(1)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out3 = self.layer3(out)
        out4 = self.layer4(out3)
        out3_ds = self.layer3_ds(out3)
        fuse_out34 = self.fuse34(out4, out3_ds)
        return fuse_out34.flatten(start_dim=1, end_dim=2).mean(-1)


# ---------------------------------------------------------------------------
# Module 3: T2S GPT (s1v3.ckpt) — Clean-Room Text2SemanticDecoder
# ---------------------------------------------------------------------------


class _TokenEmbedding(nn.Module):
    def __init__(self, embedding_dim: int, vocab_size: int):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, embedding_dim)

    @property
    def weight(self) -> torch.Tensor:
        return self.word_embeddings.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.word_embeddings(x)


class _SinePositionalEmbedding(nn.Module):
    def __init__(self, embedding_dim: int, alpha: bool = True, max_len: int = 4000):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.alpha = nn.Parameter(torch.ones(1), requires_grad=alpha)
        pe = torch.zeros(max_len, embedding_dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embedding_dim, 2, dtype=torch.float32) * -(math.log(10000.0) / embedding_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        pe_slice = self.pe[:, offset : offset + x.size(1)].to(dtype=x.dtype, device=x.device)
        return x + self.alpha * pe_slice


class _T2SAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = d_model
        self.head_dim = d_model // n_heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d_model, d_model))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * d_model))
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        q, k, v = F.linear(x, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        if k_cache is not None and v_cache is not None:
            k = torch.cat([k_cache, k], dim=1)
            v = torch.cat([v_cache, v], dim=1)
        kv_len = k.shape[1]
        qh = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        kh = k.view(bsz, kv_len, self.n_heads, self.head_dim).transpose(1, 2)
        vh = v.view(bsz, kv_len, self.n_heads, self.head_dim).transpose(1, 2)
        if attn_mask is not None:
            out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=~attn_mask)
        else:
            out = F.scaled_dot_product_attention(qh, kh, vh)
        out = out.transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        return self.out_proj(out), k, v


class _T2SLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dim_feedforward: int):
        super().__init__()
        self.self_attn = _T2SAttention(d_model, n_heads)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model, eps=1e-5)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-5)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn, nk, nv = self.self_attn(x, attn_mask=attn_mask, k_cache=k_cache, v_cache=v_cache)
        x = self.norm1(x + attn)
        x = self.norm2(x + self.linear2(F.relu(self.linear1(x))))
        return x, nk, nv


class _T2SEncoder(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_layers: int, norm_first: bool = False):
        super().__init__()
        self.layers = nn.ModuleList([_T2SLayer(d_model, n_heads, d_model * 4) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model, eps=1e-5) if norm_first else None


class Text2SemanticDecoder(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        mcfg = config["model"]
        self.model_dim = int(mcfg["hidden_dim"])
        self.embedding_dim = int(mcfg["embedding_dim"])
        self.num_head = int(mcfg["head"])
        self.num_layers = int(mcfg["n_layer"])
        self.vocab_size = int(mcfg["vocab_size"])
        self.phoneme_vocab_size = int(mcfg["phoneme_vocab_size"])
        self.EOS = int(mcfg["EOS"])
        self.norm_first = bool(mcfg.get("norm_first", False))

        self.bert_proj = nn.Linear(1024, self.embedding_dim)
        self.ar_text_embedding = _TokenEmbedding(self.embedding_dim, self.phoneme_vocab_size)
        self.ar_text_position = _SinePositionalEmbedding(self.embedding_dim, alpha=True)
        self.ar_audio_embedding = _TokenEmbedding(self.embedding_dim, self.vocab_size)
        self.ar_audio_position = _SinePositionalEmbedding(self.embedding_dim, alpha=True)
        self.h = _T2SEncoder(self.model_dim, self.num_head, self.num_layers, self.norm_first)
        self.ar_predict_layer = nn.Linear(self.model_dim, self.vocab_size, bias=False)

    @torch.no_grad()
    def infer_with_trace(
        self,
        all_phone_ids: torch.Tensor,
        prompt_semantic: torch.Tensor,
        bert_features: torch.Tensor,
        greedy: bool = True,
        top_k: int = 15,
        top_p: float = 1.0,
        temperature: float = 1.0,
        repetition_penalty: float = 1.35,
        early_stop_num: int = 2700,
        seed: int = 42,
    ) -> dict[str, Any]:
        """KV-cached T2S decoding matching upstream `infer_panel_naive`."""
        device = all_phone_ids.device
        dtype = self.ar_text_embedding.weight.dtype

        x_emb = self.ar_text_embedding(all_phone_ids)
        x_bert = self.bert_proj(bert_features.transpose(0, 1).unsqueeze(0).to(dtype=dtype, device=device))
        x = self.ar_text_position(x_emb + x_bert)
        x_len = x.shape[1]

        y = prompt_semantic.unsqueeze(0).to(device=device, dtype=torch.long)
        y_len = y.shape[1]
        prefix_len = y_len
        y_emb = self.ar_audio_embedding(y)
        y_pos = self.ar_audio_position(y_emb)
        xy_pos = torch.cat([x, y_pos], dim=1)
        xy_prefill_pos = xy_pos.detach().float().cpu()

        src_len = x_len + y_len
        x_mask = F.pad(torch.zeros((x_len, x_len), dtype=torch.bool, device=device), (0, y_len), value=True)
        y_mask = F.pad(
            torch.triu(torch.ones((y_len, y_len), dtype=torch.bool, device=device), diagonal=1),
            (x_len, 0),
            value=False,
        )
        attn_mask = torch.cat([x_mask, y_mask], dim=0).unsqueeze(0).unsqueeze(0).expand(1, self.num_head, src_len, src_len)

        k_caches: list[torch.Tensor | None] = [None] * self.num_layers
        v_caches: list[torch.Tensor | None] = [None] * self.num_layers

        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))

        eos_hit = False
        step_logits_raw: dict[int, torch.Tensor] = {}
        step_logits_pen: dict[int, torch.Tensor] = {}

        max_steps = min(1500, max(early_stop_num, 1))
        for idx in range(max_steps):
            cur = xy_pos
            mask_arg = attn_mask if idx == 0 else None
            for li, layer in enumerate(self.h.layers):
                cur, nk, nv = layer(cur, attn_mask=mask_arg, k_cache=k_caches[li], v_cache=v_caches[li])
                k_caches[li] = nk
                v_caches[li] = nv
            logits_full = self.ar_predict_layer(cur[:, -1]).float()
            if idx in (0, 1, 2):
                step_logits_raw[idx] = logits_full.detach().cpu()

            logits = logits_full[:, :-1].clone() if idx < 11 else logits_full.clone()

            # Apply repetition penalty matching AR/models/utils.py:logits_to_probs.
            if repetition_penalty != 1.0 and y.shape[1] > 0:
                score = torch.gather(logits, dim=1, index=y)
                score = torch.where(score < 0, score * repetition_penalty, score / repetition_penalty)
                logits.scatter_(dim=1, index=y, src=score)
            if idx in (0, 1, 2):
                step_logits_pen[idx] = logits.detach().cpu()

            if greedy:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
                argmax_tok = next_tok[0, 0].item()
            else:
                work = logits.clone()
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(work, descending=True)
                    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    rm = cum_probs > top_p
                    rm[:, 0] = False
                    rm_mask = rm.scatter(dim=1, index=sorted_indices, src=rm)
                    work = work.masked_fill(rm_mask, float("-inf"))
                work = work / max(float(temperature), 1e-5)
                if top_k is not None and top_k > 0:
                    v_topk, _ = torch.topk(work, min(int(top_k), work.size(-1)))
                    pivot = v_topk[:, -1].unsqueeze(-1)
                    work = torch.where(work < pivot, float("-inf"), work)
                probs = F.softmax(work, dim=-1)
                q = torch.empty_like(probs).exponential_(1.0, generator=gen)
                next_tok = torch.argmax(probs / q, dim=-1, keepdim=True)
                argmax_tok = int(torch.argmax(logits, dim=-1)[0].item())

            tok_val = int(next_tok[0, 0].item())
            if idx >= 11 and (argmax_tok == self.EOS or tok_val == self.EOS):
                eos_hit = True
                break

            y = torch.cat([y, next_tok.to(dtype=torch.long)], dim=1)
            if early_stop_num != -1 and (y.shape[1] - prefix_len) >= early_stop_num:
                break

            y_last_emb = self.ar_audio_embedding(y[:, -1:])
            xy_pos = self.ar_audio_position(y_last_emb, offset=y_len + idx)

        pred_only = y[:, prefix_len:]
        if pred_only.shape[1] == 0:
            pred_only = torch.zeros((1, 1), dtype=torch.long, device=device)

        return {
            "xy_prefill_pos": xy_prefill_pos,
            "pred_semantic_codes": pred_only.detach().cpu(),
            "eos_hit": eos_hit,
            "num_generated_tokens": int(pred_only.shape[1]),
            "step_logits_raw": step_logits_raw,
            "step_logits_pen": step_logits_pen,
        }


# ---------------------------------------------------------------------------
# Module 4: SoVITS v2ProPlus (SynthesizerTrn, 32 kHz)
# ---------------------------------------------------------------------------


def _sequence_mask(length: torch.Tensor, max_length: int | None = None) -> torch.Tensor:
    if max_length is None:
        max_length = int(length.max().item())
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x.unsqueeze(0) < length.unsqueeze(1)


def _get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


class _VitsLayerNorm(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, -1)
        xt = F.layer_norm(xt, (self.channels,), self.gamma, self.beta, self.eps)
        return xt.transpose(1, -1)


class _VitsMHA(nn.Module):
    def __init__(self, channels: int, out_channels: int, n_heads: int, window_size: int | None = None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.window_size = window_size
        self.k_channels = channels // n_heads
        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)
        self.conv_o = nn.Conv1d(channels, out_channels, 1)
        if window_size is not None:
            rel_std = self.k_channels ** -0.5
            self.emb_rel_k = nn.Parameter(torch.randn(1, window_size * 2 + 1, self.k_channels) * rel_std)
            self.emb_rel_v = nn.Parameter(torch.randn(1, window_size * 2 + 1, self.k_channels) * rel_std)

    def _get_rel(self, emb: torch.Tensor, length: int) -> torch.Tensor:
        assert self.window_size is not None
        pad_len = max(length - (self.window_size + 1), 0)
        start = max((self.window_size + 1) - length, 0)
        end = start + 2 * length - 1
        if pad_len > 0:
            emb = F.pad(emb, (0, 0, pad_len, pad_len, 0, 0))
        return emb[:, start:end]

    @staticmethod
    def _rel_to_abs(x: torch.Tensor) -> torch.Tensor:
        b, h, l, _ = x.size()
        x = F.pad(x, (0, 1))
        x_flat = x.view(b, h, l * 2 * l)
        x_flat = F.pad(x_flat, (0, l - 1))
        return x_flat.view(b, h, l + 1, 2 * l - 1)[:, :, :l, l - 1 :]

    @staticmethod
    def _abs_to_rel(x: torch.Tensor) -> torch.Tensor:
        b, h, l, _ = x.size()
        x = F.pad(x, (0, l - 1))
        x_flat = x.view(b, h, l * l + l * (l - 1))
        x_flat = F.pad(x_flat, (l, 0))
        return x_flat.view(b, h, l, 2 * l)[:, :, :, 1:]

    def forward(self, x: torch.Tensor, c: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        q = self.conv_q(x)
        k = self.conv_k(c)
        v = self.conv_v(c)
        b, d, t_s = k.size()
        t_t = q.size(2)
        qh = q.view(b, self.n_heads, self.k_channels, t_t).transpose(2, 3)
        kh = k.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
        vh = v.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
        scores = torch.matmul(qh / math.sqrt(self.k_channels), kh.transpose(-2, -1))
        if self.window_size is not None:
            rel_k = self._get_rel(self.emb_rel_k, t_s)
            rel_logits = torch.matmul(qh / math.sqrt(self.k_channels), rel_k.unsqueeze(0).transpose(-2, -1))
            scores = scores + self._rel_to_abs(rel_logits)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, -1e4)
        p_attn = F.softmax(scores, dim=-1)
        out = torch.matmul(p_attn, vh)
        if self.window_size is not None:
            rel_w = self._abs_to_rel(p_attn)
            rel_v = self._get_rel(self.emb_rel_v, t_s)
            out = out + torch.matmul(rel_w, rel_v.unsqueeze(0))
        out = out.transpose(2, 3).contiguous().view(b, d, t_t)
        return self.conv_o(out)


class _VitsFFN(nn.Module):
    def __init__(self, hidden: int, filt: int, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv_1 = nn.Conv1d(hidden, filt, kernel_size)
        self.conv_2 = nn.Conv1d(filt, hidden, kernel_size)

    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        if self.kernel_size == 1:
            return x
        p = (self.kernel_size - 1) // 2
        return F.pad(x, (p, p))

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv_1(self._pad(x * x_mask)))
        x = self.conv_2(self._pad(x * x_mask))
        return x * x_mask


class _VitsEncoder(nn.Module):
    def __init__(self, hidden: int, filt: int, n_heads: int, n_layers: int, kernel_size: int, window_size: int = 4):
        super().__init__()
        self.n_layers = n_layers
        self.attn_layers = nn.ModuleList([_VitsMHA(hidden, hidden, n_heads, window_size=window_size) for _ in range(n_layers)])
        self.norm_layers_1 = nn.ModuleList([_VitsLayerNorm(hidden) for _ in range(n_layers)])
        self.ffn_layers = nn.ModuleList([_VitsFFN(hidden, filt, kernel_size) for _ in range(n_layers)])
        self.norm_layers_2 = nn.ModuleList([_VitsLayerNorm(hidden) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
        x = x * x_mask
        for i in range(self.n_layers):
            x = self.norm_layers_1[i](x + self.attn_layers[i](x, x, attn_mask))
            x = self.norm_layers_2[i](x + self.ffn_layers[i](x, x_mask))
        return x * x_mask


class _MRTE(nn.Module):
    def __init__(self, content_ch: int = 192, hidden: int = 512, out_ch: int = 192, n_heads: int = 4):
        super().__init__()
        self.cross_attention = _VitsMHA(hidden, hidden, n_heads, window_size=None)
        self.c_pre = nn.Conv1d(content_ch, hidden, 1)
        self.text_pre = nn.Conv1d(content_ch, hidden, 1)
        self.c_post = nn.Conv1d(hidden, out_ch, 1)

    def forward(
        self,
        ssl_enc: torch.Tensor,
        ssl_mask: torch.Tensor,
        text: torch.Tensor,
        text_mask: torch.Tensor,
        ge: torch.Tensor,
    ) -> torch.Tensor:
        attn_mask = text_mask.unsqueeze(2) * ssl_mask.unsqueeze(-1)
        se = self.c_pre(ssl_enc * ssl_mask)
        te = self.text_pre(text * text_mask)
        x = self.cross_attention(se * ssl_mask, te * text_mask, attn_mask) + se + ge
        return self.c_post(x * ssl_mask)


class _TextEncoder(nn.Module):
    def __init__(self, out_ch: int, hidden: int, filt: int, n_heads: int, n_layers: int, kernel_size: int):
        super().__init__()
        self.out_channels = out_ch
        self.ssl_proj = nn.Conv1d(768, hidden, 1)
        self.encoder_ssl = _VitsEncoder(hidden, filt, n_heads, n_layers // 2, kernel_size)
        self.encoder_text = _VitsEncoder(hidden, filt, n_heads, n_layers, kernel_size)
        self.text_embedding = nn.Embedding(732, hidden)
        self.mrte = _MRTE(hidden, 512, hidden, n_heads=4)
        self.encoder2 = _VitsEncoder(hidden, filt, n_heads, n_layers // 2, kernel_size)
        self.proj = nn.Conv1d(hidden, out_ch * 2, 1)

    def forward(
        self,
        y: torch.Tensor,
        y_lengths: torch.Tensor,
        text: torch.Tensor,
        text_lengths: torch.Tensor,
        ge512: torch.Tensor,
        speed: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        y_mask = _sequence_mask(y_lengths, y.size(2)).unsqueeze(1).to(y.dtype)
        y = self.encoder_ssl(self.ssl_proj(y * y_mask) * y_mask, y_mask)
        text_mask = _sequence_mask(text_lengths, text.size(1)).unsqueeze(1).to(y.dtype)
        te = self.encoder_text(self.text_embedding(text).transpose(1, 2) * text_mask, text_mask)
        y = self.mrte(y, y_mask, te, text_mask, ge512)
        y = self.encoder2(y * y_mask, y_mask)
        if speed != 1.0:
            y = F.interpolate(y, size=int(y.shape[-1] / speed) + 1, mode="linear")
            y_mask = F.interpolate(y_mask, size=y.shape[-1], mode="nearest")
        stats = self.proj(y) * y_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        return y, m, logs, y_mask


class _WN(nn.Module):
    def __init__(self, hidden: int, kernel_size: int, dilation_rate: int, n_layers: int, gin_channels: int = 0):
        super().__init__()
        self.hidden_channels = hidden
        self.n_layers = n_layers
        self.gin_channels = gin_channels
        if gin_channels != 0:
            self.cond_layer = weight_norm(nn.Conv1d(gin_channels, 2 * hidden * n_layers, 1), name="weight")
        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()
        for i in range(n_layers):
            dil = dilation_rate ** i
            pad = int((kernel_size * dil - dil) / 2)
            self.in_layers.append(weight_norm(nn.Conv1d(hidden, 2 * hidden, kernel_size, dilation=dil, padding=pad), name="weight"))
            rs_ch = 2 * hidden if i < n_layers - 1 else hidden
            self.res_skip_layers.append(weight_norm(nn.Conv1d(hidden, rs_ch, 1), name="weight"))

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, g: torch.Tensor | None = None) -> torch.Tensor:
        out = torch.zeros_like(x)
        if g is not None:
            g = self.cond_layer(g)
        hc = self.hidden_channels
        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            in_act = x_in + g[:, i * 2 * hc : (i + 1) * 2 * hc, :] if g is not None else x_in
            acts = torch.tanh(in_act[:, :hc, :]) * torch.sigmoid(in_act[:, hc:, :])
            res_skip = self.res_skip_layers[i](acts)
            if i < self.n_layers - 1:
                x = (x + res_skip[:, :hc, :]) * x_mask
                out = out + res_skip[:, hc:, :]
            else:
                out = out + res_skip
        return out * x_mask

    def remove_weight_norm(self) -> None:
        if self.gin_channels != 0:
            remove_weight_norm(self.cond_layer)
        for l in self.in_layers:
            remove_weight_norm(l)
        for l in self.res_skip_layers:
            remove_weight_norm(l)


class _ResidualCouplingLayer(nn.Module):
    def __init__(self, channels: int, hidden: int, kernel_size: int, dilation_rate: int, n_layers: int, gin_channels: int):
        super().__init__()
        self.half_channels = channels // 2
        self.pre = nn.Conv1d(self.half_channels, hidden, 1)
        self.enc = _WN(hidden, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels)
        self.post = nn.Conv1d(hidden, self.half_channels, 1)

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, g: torch.Tensor, reverse: bool = True) -> torch.Tensor:
        x0, x1 = torch.split(x, [self.half_channels, self.half_channels], 1)
        m = self.post(self.enc(self.pre(x0) * x_mask, x_mask, g=g)) * x_mask
        x1 = (x1 - m) * x_mask if reverse else (m + x1) * x_mask
        return torch.cat([x0, x1], 1)


class _ResidualCouplingBlock(nn.Module):
    def __init__(self, channels: int, hidden: int, kernel_size: int, dilation_rate: int, n_layers: int, gin_channels: int, n_flows: int = 4):
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(_ResidualCouplingLayer(channels, hidden, kernel_size, dilation_rate, n_layers, gin_channels))
            self.flows.append(nn.Identity())

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, g: torch.Tensor, reverse: bool = True) -> torch.Tensor:
        seq = reversed(self.flows) if reverse else self.flows
        for flow in seq:
            if isinstance(flow, nn.Identity):
                x = torch.flip(x, [1])
            else:
                x = flow(x, x_mask, g=g, reverse=reverse)
        return x

    def remove_weight_norm(self) -> None:
        for flow in self.flows:
            if isinstance(flow, _ResidualCouplingLayer):
                flow.enc.remove_weight_norm()


class _ResBlock1(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: list[int]):
        super().__init__()
        self.convs1 = nn.ModuleList(
            [weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=d, padding=_get_padding(kernel_size, d))) for d in dilation]
        )
        self.convs2 = nn.ModuleList(
            [weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=_get_padding(kernel_size, 1))) for _ in dilation]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = c1(F.leaky_relu(x, LRELU_SLOPE))
            xt = c2(F.leaky_relu(xt, LRELU_SLOPE))
            x = xt + x
        return x

    def remove_weight_norm(self) -> None:
        for l in self.convs1:
            remove_weight_norm(l)
        for l in self.convs2:
            remove_weight_norm(l)


class _Generator(nn.Module):
    def __init__(
        self,
        initial_channel: int,
        resblock_kernel_sizes: list[int],
        resblock_dilation_sizes: list[list[int]],
        upsample_rates: list[int],
        upsample_initial_channel: int,
        upsample_kernel_sizes: list[int],
        gin_channels: int,
    ):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.conv_pre = nn.Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        upsample_initial_channel // (2 ** i),
                        upsample_initial_channel // (2 ** (i + 1)),
                        k,
                        u,
                        padding=(k - u) // 2,
                    )
                )
            )
        self.resblocks = nn.ModuleList()
        ch = upsample_initial_channel
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(_ResBlock1(ch, k, d))
        self.conv_post = nn.Conv1d(ch, 1, 7, 1, padding=3, bias=False)
        self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        x = self.conv_pre(x) + self.cond(g)
        for i in range(self.num_upsamples):
            x = self.ups[i](F.leaky_relu(x, LRELU_SLOPE))
            xs = self.resblocks[i * self.num_kernels](x)
            for j in range(1, self.num_kernels):
                xs = xs + self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels
        return torch.tanh(self.conv_post(F.leaky_relu(x)))

    def remove_weight_norm(self) -> None:
        for l in self.ups:
            remove_weight_norm(l)
        for l in self.resblocks:
            l.remove_weight_norm()


class _LinearNorm(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.fc = nn.Linear(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class _Mish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.tanh(F.softplus(x))


class _ConvNorm(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=(kernel_size - 1) // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _Conv1dGLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int):
        super().__init__()
        self.out_channels = out_ch
        self.conv1 = _ConvNorm(in_ch, 2 * out_ch, kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.split(self.conv1(x), self.out_channels, dim=1)
        return x + x1 * torch.sigmoid(x2)


class _StyleMHA(nn.Module):
    def __init__(self, n_head: int, d_model: int):
        super().__init__()
        self.n_head = n_head
        self.d_k = d_model // n_head
        self.d_model = d_model
        self.w_qs = nn.Linear(d_model, d_model)
        self.w_ks = nn.Linear(d_model, d_model)
        self.w_vs = nn.Linear(d_model, d_model)
        self.fc = nn.Linear(d_model, d_model)
        self.temperature = math.sqrt(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, l, _ = x.size()
        res = x
        q = self.w_qs(x).view(b, l, self.n_head, self.d_k).permute(2, 0, 1, 3).reshape(-1, l, self.d_k)
        k = self.w_ks(x).view(b, l, self.n_head, self.d_k).permute(2, 0, 1, 3).reshape(-1, l, self.d_k)
        v = self.w_vs(x).view(b, l, self.n_head, self.d_k).permute(2, 0, 1, 3).reshape(-1, l, self.d_k)
        attn = torch.bmm(q, k.transpose(1, 2)) / self.temperature
        if mask is not None:
            attn = attn.masked_fill(mask.repeat(self.n_head, 1, 1), -1e4 if attn.dtype == torch.float16 else float("-inf"))
        out = torch.bmm(F.softmax(attn, dim=2), v)
        out = out.view(self.n_head, b, l, self.d_k).permute(1, 2, 0, 3).contiguous().view(b, l, self.d_model)
        return self.fc(out) + res


class _MelStyleEncoder(nn.Module):
    def __init__(self, in_dim: int = 704, hidden: int = 128, out_dim: int = 1024, kernel_size: int = 5, n_head: int = 2):
        super().__init__()
        self.spectral = nn.Sequential(
            _LinearNorm(in_dim, hidden),
            _Mish(),
            nn.Identity(),
            _LinearNorm(hidden, hidden),
            _Mish(),
        )
        self.temporal = nn.Sequential(
            _Conv1dGLU(hidden, hidden, kernel_size),
            _Conv1dGLU(hidden, hidden, kernel_size),
        )
        self.slf_attn = _StyleMHA(n_head, hidden)
        self.fc = _LinearNorm(hidden, out_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        xt = x.transpose(1, 2)
        m = (mask.int() == 0).squeeze(1) if mask is not None else None
        slf_mask = m.unsqueeze(1).expand(-1, xt.shape[1], -1) if m is not None else None
        xt = self.spectral(xt)
        xt = self.temporal(xt.transpose(1, 2)).transpose(1, 2)
        if m is not None:
            xt = xt.masked_fill(m.unsqueeze(-1), 0)
        xt = self.slf_attn(xt, mask=slf_mask)
        xt = self.fc(xt)
        if m is None:
            return xt.mean(dim=1).unsqueeze(-1)
        length = (~m).sum(dim=1).unsqueeze(1).float()
        xt = xt.masked_fill(m.unsqueeze(-1), 0).float()
        return (xt / length.unsqueeze(1)).sum(dim=1).to(dtype=x.dtype).unsqueeze(-1)


class _EuclideanCodebook(nn.Module):
    def __init__(self, dim: int = 768, codebook_size: int = 1024):
        super().__init__()
        self.register_buffer("inited", torch.ones(1))
        self.register_buffer("cluster_size", torch.zeros(codebook_size))
        self.register_buffer("embed", torch.zeros(codebook_size, dim))
        self.register_buffer("embed_avg", torch.zeros(codebook_size, dim))

    def encode(self, x_bt_d: torch.Tensor) -> torch.Tensor:
        b, t, d = x_bt_d.shape
        flat = x_bt_d.reshape(-1, d)
        emb_t = self.embed.t()
        dist = -(flat.pow(2).sum(1, keepdim=True) - 2.0 * (flat @ emb_t) + emb_t.pow(2).sum(0, keepdim=True))
        return dist.max(dim=-1).indices.view(b, t)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        return F.embedding(codes, self.embed)


class _VQ(nn.Module):
    def __init__(self, dim: int = 768, codebook_size: int = 1024):
        super().__init__()
        self._codebook = _EuclideanCodebook(dim, codebook_size)


class _RVQ(nn.Module):
    def __init__(self, dim: int = 768, codebook_size: int = 1024):
        super().__init__()
        self.layers = nn.ModuleList([_VQ(dim, codebook_size)])


class _ResidualVectorQuantizer(nn.Module):
    def __init__(self, dim: int = 768, codebook_size: int = 1024):
        super().__init__()
        self.vq = _RVQ(dim, codebook_size)

    def encode_and_codes(self, x_bdt: torch.Tensor) -> torch.Tensor:
        return self.vq.layers[0]._codebook.encode(x_bdt.transpose(1, 2)).unsqueeze(0)

    def decode(self, codes_1bt: torch.Tensor) -> torch.Tensor:
        return self.vq.layers[0]._codebook.decode(codes_1bt[0]).transpose(1, 2)


class SoVitsV2ProPlus(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        m = config["model"]
        self.inter_channels = int(m["inter_channels"])
        self.hidden_channels = int(m["hidden_channels"])
        self.upsample_rates = list(m["upsample_rates"])
        self.gin_channels = int(m["gin_channels"])
        self.semantic_frame_rate = m["semantic_frame_rate"]

        self.enc_p = _TextEncoder(
            self.inter_channels,
            self.hidden_channels,
            int(m["filter_channels"]),
            int(m["n_heads"]),
            int(m["n_layers"]),
            int(m["kernel_size"]),
        )
        self.dec = _Generator(
            self.inter_channels,
            list(m["resblock_kernel_sizes"]),
            list(m["resblock_dilation_sizes"]),
            self.upsample_rates,
            int(m["upsample_initial_channel"]),
            list(m["upsample_kernel_sizes"]),
            gin_channels=self.gin_channels,
        )
        self.flow = _ResidualCouplingBlock(self.inter_channels, self.hidden_channels, 5, 1, 4, gin_channels=self.gin_channels)
        self.ref_enc = _MelStyleEncoder(704, out_dim=self.gin_channels)
        stride = 2 if self.semantic_frame_rate == "25hz" else 1
        kernel = 2 if stride == 2 else 1
        self.ssl_proj = nn.Conv1d(768, 768, kernel, stride=stride)
        self.quantizer = _ResidualVectorQuantizer(768, 1024)
        self.sv_emb = nn.Linear(20480, self.gin_channels)
        self.ge_to512 = nn.Linear(self.gin_channels, 512)
        self.prelu = nn.PReLU(num_parameters=self.gin_channels)

    def remove_all_weight_norm(self) -> None:
        self.flow.remove_weight_norm()
        self.dec.remove_weight_norm()

    @torch.no_grad()
    def extract_latent_with_trace(self, hubert_bct: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ssl = self.ssl_proj(hubert_bct)
        codes = self.quantizer.encode_and_codes(ssl)  # [1, B, T_25hz]
        return ssl, codes.transpose(0, 1)  # [B, 1, T_25hz]

    @torch.no_grad()
    def decode_with_trace(
        self,
        codes_11t: torch.Tensor,
        text_1p: torch.Tensor,
        refer_spec: torch.Tensor,
        sv_emb_vec: torch.Tensor,
        noise_scale: float = 0.0,
        speed: float = 1.0,
        seed: int = 42,
    ) -> dict[str, torch.Tensor]:
        refer_lengths = torch.tensor([refer_spec.size(2)], device=refer_spec.device, dtype=torch.long)
        refer_mask = _sequence_mask(refer_lengths, refer_spec.size(2)).unsqueeze(1).to(refer_spec.dtype)
        ge = self.ref_enc(refer_spec[:, :704] * refer_mask, refer_mask)
        ge = self.prelu(ge + self.sv_emb(sv_emb_vec).unsqueeze(-1))
        ge512 = self.ge_to512(ge.transpose(2, 1)).transpose(2, 1)

        y_lengths = torch.tensor([codes_11t.size(2) * 2], device=codes_11t.device, dtype=torch.long)
        text_lengths = torch.tensor([text_1p.size(-1)], device=text_1p.device, dtype=torch.long)
        quantized = self.quantizer.decode(codes_11t)
        if self.semantic_frame_rate == "25hz":
            quantized = F.interpolate(quantized, size=int(quantized.shape[-1] * 2), mode="nearest")

        _, m_p, logs_p, y_mask = self.enc_p(quantized, y_lengths, text_1p, text_lengths, ge512, speed=speed)
        if noise_scale == 0.0:
            z_p = m_p
        else:
            gen = torch.Generator(device=m_p.device)
            gen.manual_seed(int(seed))
            noise = torch.randn(m_p.shape, generator=gen, device=m_p.device, dtype=m_p.dtype)
            z_p = m_p + noise * torch.exp(logs_p) * noise_scale
        z = self.flow(z_p, y_mask, g=ge, reverse=True)
        o = self.dec((z * y_mask), g=ge)
        return {
            "ge": ge,
            "ge512": ge512,
            "vq_decoded_50hz": quantized,
            "enc_p_m_p": m_p,
            "enc_p_logs_p": logs_p,
            "flow_z": z,
            "waveform_32k": o[0, 0, :],
        }


# ---------------------------------------------------------------------------
# G2P Dispatch (pure-Rust voice-ko-g2p binary or JSON override)
# ---------------------------------------------------------------------------


def run_rust_g2p(
    items: list[dict[str, Any]],
    g2p_bin: Path = DEFAULT_G2P_EVAL_BIN,
) -> list[dict[str, Any]]:
    payload = "\n".join(json.dumps(item, ensure_ascii=False) for item in items) + "\n"
    if g2p_bin.exists():
        cmd = [str(g2p_bin)]
    else:
        cmd = [
            "cargo",
            "run",
            "--release",
            "--quiet",
            "-p",
            "voice-ko-g2p",
            "--example",
            "g2p_eval",
        ]
    env = None
    proc = subprocess.run(
        cmd,
        input=payload,
        text=True,
        capture_output=True,
        check=True,
        cwd=str(Path(__file__).resolve().parent.parent),
        env=env,
    )
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Model Bundle Loading & End-to-End Synthesis
# ---------------------------------------------------------------------------


def load_v2proplus_models(
    ckpt_paths: dict[str, Path],
    device: str = "cpu",
    dtype: str = "float32",
    load_roberta_dir: Path | None = None,
) -> dict[str, Any]:
    torch_device = torch.device(device)
    torch_dtype = torch.float16 if (dtype == "float16" and device != "cpu") else torch.float32
    t0 = time.perf_counter()

    # 1. CN-HuBERT
    hubert = HubertModel.from_pretrained(str(ckpt_paths["hubert_weights"].parent), local_files_only=True)
    hubert = hubert.eval().to(device=torch_device, dtype=torch_dtype)

    # 2. ERes2NetV2
    sv_state = torch.load(str(ckpt_paths["sv_weights"]), map_location="cpu", weights_only=False)
    sv_model = ERes2NetV2(baseWidth=24, scale=4, expansion=4)
    sv_model.load_state_dict(sv_state, strict=True)
    sv_model = sv_model.eval().to(device=torch_device, dtype=torch_dtype)

    # 3. T2S GPT (s1v3.ckpt)
    dict_s1 = torch.load(str(ckpt_paths["t2s_weights"]), map_location="cpu", weights_only=False)
    s1_cfg = dict_s1["config"]
    s1_weight = {
        (k[6:] if k.startswith("model.") else k): v
        for k, v in dict_s1["weight"].items()
        if not k.startswith("loss_fct.") and not k.startswith("ar_accuracy_metric.")
    }
    t2s = Text2SemanticDecoder(s1_cfg)
    t2s.load_state_dict(s1_weight, strict=True)
    t2s = t2s.eval().to(device=torch_device, dtype=torch_dtype)

    # 4. SoVITS v2ProPlus
    dict_s2 = load_sovits_checkpoint(ckpt_paths["vits_weights"])
    s2_cfg = dict_s2["config"]
    vits = SoVitsV2ProPlus(s2_cfg)
    s2_raw = {k: v for k, v in dict_s2["weight"].items() if not k.startswith("enc_q.")}
    missing, unexpected = vits.load_state_dict(s2_raw, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"SoVITS v2ProPlus key mismatch: missing={missing}, unexpected={unexpected}")
    vits = vits.eval().to(device=torch_device, dtype=torch_dtype)

    bundle: dict[str, Any] = {
        "device": torch_device,
        "dtype": torch_dtype,
        "hubert": hubert,
        "sv_model": sv_model,
        "t2s": t2s,
        "s1_cfg": s1_cfg,
        "vits": vits,
        "s2_cfg": s2_cfg,
        "bert_model": None,
        "bert_tokenizer": None,
        "load_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }

    if load_roberta_dir is not None:
        tok = AutoTokenizer.from_pretrained(str(load_roberta_dir), local_files_only=True)
        bert = AutoModelForMaskedLM.from_pretrained(str(load_roberta_dir), local_files_only=True)
        bert = bert.eval().to(device=torch_device, dtype=torch_dtype)
        bundle["bert_tokenizer"] = tok
        bundle["bert_model"] = bert
    return bundle


def get_bert_inf_upstream(
    bundle: dict[str, Any],
    phones_len: int,
    language: str,
    norm_text: str = "",
    word2ph: list[int] | None = None,
) -> torch.Tensor:
    """Exact mirror of upstream `TextPreprocessor.get_bert_inf()`."""
    lang = language.replace("all_", "")
    if lang == "zh" and bundle["bert_model"] is not None:
        assert word2ph is not None
        with torch.no_grad():
            inputs = bundle["bert_tokenizer"](norm_text, return_tensors="pt")
            inputs = {k: v.to(bundle["device"]) for k, v in inputs.items()}
            res = bundle["bert_model"](**inputs, output_hidden_states=True)
            hs = torch.cat(res["hidden_states"][-3:-2], -1)[0].cpu()[1:-1]
            chunks = [hs[i].repeat(word2ph[i], 1) for i in range(len(word2ph))]
            return torch.cat(chunks, dim=0).T.to(device=bundle["device"], dtype=bundle["dtype"])
    return torch.zeros((1024, phones_len), dtype=torch.float32, device=bundle["device"])


@torch.no_grad()
def synthesize_one(
    bundle: dict[str, Any],
    ref_audio_path: Path,
    prompt_phone_ids: list[int],
    target_phone_ids: list[int],
    prompt_lang: str,
    target_lang: str,
    greedy: bool = False,
    top_k: int = 15,
    top_p: float = 1.0,
    temperature: float = 1.0,
    repetition_penalty: float = 1.35,
    noise_scale: float = 0.5,
    speed: float = 1.0,
    seed: int = 42,
    early_stop_num: int | None = None,
    trim_ref_silence: bool = True,
    return_traces: bool = False,
) -> dict[str, Any]:
    device = bundle["device"]
    dtype = bundle["dtype"]
    max_sec = int(bundle["s1_cfg"]["data"]["max_sec"])
    stop_cap = early_stop_num if early_stop_num is not None else min(50 * max_sec, 1200)

    t_all = time.perf_counter()
    # Stage 1: zero-BERT tensor (matches upstream TextPreprocessor.get_bert_inf)
    prompt_bert = get_bert_inf_upstream(bundle, len(prompt_phone_ids), prompt_lang)
    target_bert = get_bert_inf_upstream(bundle, len(target_phone_ids), target_lang)
    all_bert = torch.cat([prompt_bert, target_bert], dim=1).to(dtype=dtype, device=device)
    all_phone_ids = torch.tensor([prompt_phone_ids + target_phone_ids], dtype=torch.long, device=device)
    target_ids_t = torch.tensor([target_phone_ids], dtype=torch.long, device=device)

    # Stage 2: Reference audio -> CN-HuBERT + RVQ + ERes2NetV2 + Linear Spec
    ref = prepare_reference_waveforms(ref_audio_path, trim_silence=trim_ref_silence)
    t_hub = time.perf_counter()
    wav16_pad = torch.from_numpy(ref["wav_16k_padded"]).to(device=device, dtype=dtype).unsqueeze(0)
    hubert_out = bundle["hubert"](wav16_pad)["last_hidden_state"].transpose(1, 2)
    ssl_proj_out, prompt_codes = bundle["vits"].extract_latent_with_trace(hubert_out)
    prompt_semantic = prompt_codes[0, 0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    hubert_ms = (time.perf_counter() - t_hub) * 1000.0

    t_sv = time.perf_counter()
    wav32_t = torch.from_numpy(ref["wav_32k"]).to(device=device, dtype=torch.float32).unsqueeze(0)
    ref_spec = spectrogram_torch(wav32_t).to(dtype=dtype, device=device)
    wav16_t = torch.from_numpy(ref["wav_16k"]).to(device=device, dtype=torch.float32).unsqueeze(0)
    fbank = kaldi_fbank_80(wav16_t).unsqueeze(0).to(dtype=dtype, device=device)
    sv_emb = bundle["sv_model"].forward3(fbank)
    if device.type == "cuda":
        torch.cuda.synchronize()
    sv_ms = (time.perf_counter() - t_sv) * 1000.0

    # Stage 3: T2S GPT autoregressive decoding
    t_t2s = time.perf_counter()
    t2s_out = bundle["t2s"].infer_with_trace(
        all_phone_ids=all_phone_ids,
        prompt_semantic=prompt_semantic,
        bert_features=all_bert,
        greedy=greedy,
        top_k=top_k,
        top_p=top_p,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        early_stop_num=stop_cap,
        seed=seed,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    t2s_ms = (time.perf_counter() - t_t2s) * 1000.0

    # Stage 4: SoVITS v2ProPlus waveform synthesis (32 kHz)
    t_vits = time.perf_counter()
    pred_codes_11t = t2s_out["pred_semantic_codes"].unsqueeze(0).to(device=device, dtype=torch.long)
    vits_out = bundle["vits"].decode_with_trace(
        codes_11t=pred_codes_11t,
        text_1p=target_ids_t,
        refer_spec=ref_spec,
        sv_emb_vec=sv_emb,
        noise_scale=noise_scale,
        speed=speed,
        seed=seed,
    )
    wav_np = vits_out["waveform_32k"].detach().float().cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    sovits_ms = (time.perf_counter() - t_vits) * 1000.0
    total_ms = (time.perf_counter() - t_all) * 1000.0

    metrics = compute_wav_metrics(wav_np, SAMPLE_RATE_VITS)
    rtf = (total_ms / 1000.0) / max(metrics["duration_s"], 1e-6)
    result: dict[str, Any] = {
        "waveform_32k": wav_np,
        "sample_rate": SAMPLE_RATE_VITS,
        "ref_raw_duration_s": ref["raw_duration_s"],
        "ref_duration_s": ref["trimmed_duration_s"],
        "eos_hit": t2s_out["eos_hit"],
        "prompt_semantic_len": int(prompt_semantic.shape[0]),
        "gen_semantic_len": int(t2s_out["num_generated_tokens"]),
        "timings_ms": {
            "hubert_ms": round(hubert_ms, 2),
            "sv_ms": round(sv_ms, 2),
            "t2s_ms": round(t2s_ms, 2),
            "sovits_ms": round(sovits_ms, 2),
            "total_ms": round(total_ms, 2),
        },
        "rtf": round(rtf, 4),
        "wav_metrics": metrics,
        "peak_rss_mb": peak_rss_mb(),
    }
    if return_traces:
        result["traces"] = {
            "stage1": {
                "zero_bert": all_bert.detach().float().cpu(),
            },
            "stage2": {
                "ref_wav_16k": torch.from_numpy(ref["wav_16k"]).float(),
                "ref_wav_16k_padded": torch.from_numpy(ref["wav_16k_padded"]).float(),
                "ref_wav_32k": torch.from_numpy(ref["wav_32k"]).float(),
                "cnhubert_ssl_last_hidden": hubert_out.detach().float().cpu(),
                "ssl_proj_out": ssl_proj_out.detach().float().cpu(),
                "prompt_semantic_codes": prompt_codes.detach().long().cpu(),
                "kaldi_fbank_80": fbank.detach().float().cpu(),
                "sv_embedding": sv_emb.detach().float().cpu(),
                "ref_linear_spec": ref_spec.detach().float().cpu(),
                "ref_linear_spec_704": ref_spec[:, :704, :].detach().float().cpu(),
            },
            "stage3": {
                "xy_prefill_pos": t2s_out["xy_prefill_pos"],
                "pred_semantic_codes": t2s_out["pred_semantic_codes"].long().cpu(),
                "step0_raw_logits": t2s_out["step_logits_raw"][0],
                "step0_penalized_logits": t2s_out["step_logits_pen"][0],
                "step1_raw_logits": t2s_out["step_logits_raw"][1],
                "step1_penalized_logits": t2s_out["step_logits_pen"][1],
                "step2_raw_logits": t2s_out["step_logits_raw"][2],
                "step2_penalized_logits": t2s_out["step_logits_pen"][2],
            },
            "stage4": {
                "ge": vits_out["ge"].detach().float().cpu(),
                "ge512": vits_out["ge512"].detach().float().cpu(),
                "vq_decoded_50hz": vits_out["vq_decoded_50hz"].detach().float().cpu(),
                "enc_p_m_p": vits_out["enc_p_m_p"].detach().float().cpu(),
                "enc_p_logs_p": vits_out["enc_p_logs_p"].detach().float().cpu(),
                "flow_z_det": vits_out["flow_z"].detach().float().cpu(),
                "waveform_32k_det": vits_out["waveform_32k"].detach().float().cpu(),
            },
        }
    return result


# ---------------------------------------------------------------------------
# Weight-Norm / BatchNorm Folding Verification & Model Specs Export
# ---------------------------------------------------------------------------


def _summarize_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    tensors = []
    total_params = 0
    total_fp16_bytes = 0
    total_fp32_bytes = 0
    oversized_fp32 = []
    oversized_fp16 = []
    for k in sorted(sd.keys()):
        v = sd[k]
        if not isinstance(v, torch.Tensor):
            continue
        numel = int(v.numel())
        total_params += numel
        b16 = numel * 2
        b32 = numel * 4
        total_fp16_bytes += b16
        total_fp32_bytes += b32
        if b32 > MAX_TENSOR_BUFFER_BYTES:
            oversized_fp32.append({"name": k, "shape": list(v.shape), "fp32_mib": round(b32 / (1024 * 1024), 2), "fp16_mib": round(b16 / (1024 * 1024), 2)})
        if b16 > MAX_TENSOR_BUFFER_BYTES:
            oversized_fp16.append({"name": k, "shape": list(v.shape), "fp16_mib": round(b16 / (1024 * 1024), 2)})
        tensors.append({
            "name": k,
            "dtype": str(v.dtype),
            "shape": list(v.shape),
            "numel": numel,
        })
    return {
        "tensor_count": len(tensors),
        "total_params": total_params,
        "fp16_bytes_est": total_fp16_bytes,
        "fp16_mib_est": round(total_fp16_bytes / (1024 * 1024), 2),
        "fp32_bytes_est": total_fp32_bytes,
        "fp32_mib_est": round(total_fp32_bytes / (1024 * 1024), 2),
        "exceeds_32mib_fp32": oversized_fp32,
        "exceeds_32mib_fp16": oversized_fp16,
        "tensors": tensors,
    }


def verify_bn_and_wn_folding(ckpt_paths: dict[str, Path]) -> dict[str, Any]:
    """Verify exact numerical equivalence of weight-norm removal and BatchNorm2d folding."""
    # 1. BatchNorm2d folding check on ERes2NetV2 stem (conv1 + bn1)
    sv_state = torch.load(str(ckpt_paths["sv_weights"]), map_location="cpu", weights_only=False)
    sv = ERes2NetV2(baseWidth=24, scale=4, expansion=4)
    sv.load_state_dict(sv_state, strict=True)
    sv.eval()
    x_sv = torch.randn(1, 1, 80, 100)
    with torch.no_grad():
        ref_out = sv.bn1(sv.conv1(x_sv))
        w = sv.conv1.weight.float()
        g = sv.bn1.weight.float()
        b = sv.bn1.bias.float()
        rm = sv.bn1.running_mean.float()
        rv = sv.bn1.running_var.float()
        eps = sv.bn1.eps
        scale = g / torch.sqrt(rv + eps)
        w_fold = w * scale.view(-1, 1, 1, 1)
        b_fold = b - rm * scale
        fold_out = F.conv2d(x_sv, w_fold, b_fold, stride=sv.conv1.stride, padding=sv.conv1.padding)
        bn_max_err = float((ref_out - fold_out).abs().max().item())

    # 2. Weight-norm removal check on SoVITS v2ProPlus Generator
    dict_s2 = load_sovits_checkpoint(ckpt_paths["vits_weights"])
    s2_cfg = dict_s2["config"]
    vits = SoVitsV2ProPlus(s2_cfg)
    s2_raw = {k: v for k, v in dict_s2["weight"].items() if not k.startswith("enc_q.")}
    vits.load_state_dict(s2_raw, strict=False)
    vits.eval()
    x_z = torch.randn(1, 192, 16)
    ge = torch.randn(1, 1024, 1)
    with torch.no_grad():
        ref_wav = vits.dec(x_z, ge)
        vits.remove_all_weight_norm()
        folded_wav = vits.dec(x_z, ge)
        wn_max_err = float((ref_wav - folded_wav).abs().max().item())
        folded_dec_tensors = len(vits.dec.state_dict())
        folded_flow_tensors = len(vits.flow.state_dict())

    del sv, vits, dict_s2, sv_state
    gc.collect()
    return {
        "eres2netv2_bn2d_fold_max_abs_err": bn_max_err,
        "sovits_weight_norm_remove_max_abs_err": wn_max_err,
        "folded_dec_tensors": folded_dec_tensors,
        "folded_flow_tensors": folded_flow_tensors,
        "bn_ok": bn_max_err < 1e-5,
        "wn_ok": wn_max_err < 1e-4,
    }


def export_model_specs(
    ckpt_paths: dict[str, Path],
    out_path: Path,
) -> dict[str, Any]:
    file_stats: dict[str, Any] = {}
    total_disk_bytes = 0
    for key, p in ckpt_paths.items():
        sz = p.stat().st_size
        if p.suffix in {".bin", ".ckpt", ".pth"}:
            total_disk_bytes += sz
        file_stats[key] = {
            "filename": CORE_FILES[key],
            "size_bytes": sz,
            "size_mib": round(sz / (1024 * 1024), 2),
            "sha256": sha256_file(p),
        }

    hubert_sd = torch.load(str(ckpt_paths["hubert_weights"]), map_location="cpu", weights_only=False)
    sv_sd = torch.load(str(ckpt_paths["sv_weights"]), map_location="cpu", weights_only=False)
    s1_ckpt = torch.load(str(ckpt_paths["t2s_weights"]), map_location="cpu", weights_only=False)
    s2_ckpt = load_sovits_checkpoint(ckpt_paths["vits_weights"])
    s2_infer_sd = {k: v for k, v in s2_ckpt["weight"].items() if not k.startswith("enc_q.")}
    s2_dropped_enc_q = [k for k in sorted(s2_ckpt["weight"].keys()) if k.startswith("enc_q.")]

    # Build folded SoVITS tensor count summary
    vits_folded = SoVitsV2ProPlus(s2_ckpt["config"])
    vits_folded.load_state_dict(s2_infer_sd, strict=False)
    vits_folded.remove_all_weight_norm()
    s2_folded_summary = _summarize_state_dict(vits_folded.state_dict())
    del vits_folded

    folding = verify_bn_and_wn_folding(ckpt_paths)

    specs: dict[str, Any] = {
        "schema_version": 1,
        "target_model": "GPT-SoVITS v2ProPlus",
        "upstream_repo": DEFAULT_GSV_REPO,
        "upstream_revision": DEFAULT_GSV_REV,
        "licenses": {
            "gpt_sovits_code_and_weights": "MIT",
            "chinese_hubert_base": "MIT (TencentGameMate/chinese-hubert-base @ fce0375452b1dd6c080ac3248d423d4d037bc831)",
            "eres2netv2_sv": "Apache-2.0 (iic/speech_eres2netv2w24s4ep4_sv_zh-cn_16k-common / 3D-Speaker)",
            "chinese_roberta_omitted": "Apache-2.0 (omitted for non-Chinese KO/EN inference)",
        },
        "native_sample_rate_hz": SAMPLE_RATE_VITS,
        "ssl_sample_rate_hz": SAMPLE_RATE_SSL,
        "semantic_frame_rate": "25hz",
        "vits_upsample_rates": list(s2_ckpt["config"]["model"]["upsample_rates"]),
        "vits_total_upsample": int(math.prod(s2_ckpt["config"]["model"]["upsample_rates"])),
        "total_non_zh_fp16_core_bytes": total_disk_bytes,
        "total_non_zh_fp16_core_mib": round(total_disk_bytes / (1024 * 1024), 2),
        "checkpoint_files": file_stats,
        "configs": {
            "s1_t2s": s1_ckpt["config"],
            "s2_v2proplus": s2_ckpt["config"],
            "hubert": json.loads(ckpt_paths["hubert_config"].read_text(encoding="utf-8")),
            "hubert_preprocessor": json.loads(ckpt_paths["hubert_preproc"].read_text(encoding="utf-8")),
        },
        "modules": {
            "cnhubert": _summarize_state_dict(hubert_sd),
            "eres2netv2": _summarize_state_dict(sv_sd),
            "t2s_s1v3": _summarize_state_dict(s1_ckpt["weight"]),
            "sovits_v2proplus_raw_infer": _summarize_state_dict(s2_infer_sd),
            "sovits_v2proplus_folded_infer": s2_folded_summary,
        },
        "sovits_dropped_training_only_keys": s2_dropped_enc_q,
        "folding_verification": folding,
        "m1_burn_0_22_1_plan": {
            "safetensors_bundle_layout": {
                "cnhubert.safetensors": "HuBERT 7-layer Conv1d feature extractor (GroupNorm/LayerNorm) + 12-layer Transformer (weight_norm removed on pos_conv_embed)",
                "eres2netv2.safetensors": "Conv2d + BatchNorm2d folded offline into bias-enabled Conv2d (removes BN layers for pure Burn inference); seg_1 dropped (unused by forward3)",
                "t2s_s1v3.safetensors": "Prefix-stripped s1v3 weights (bert_proj, ar_text_embedding, ar_text_position.alpha, ar_audio_embedding, ar_audio_position.alpha, 24-layer Post-LN Transformer, ar_predict_layer)",
                "sovits_v2proplus.safetensors": "weight_norm folded offline across WN/ResidualCouplingBlock/Generator; enc_q dropped; sv_emb.weight [1024, 20480] split 4-way along input dim into sv_emb.weight.part{0..3} [1024, 5120] (each 20.0 MiB FP32 / 10.0 MiB FP16 <= 32 MiB WebGPU MAX_TENSOR_BUFFER_BYTES)",
                "config.json": "Embedded s1/s2/hubert hyperparameters + symbols_v2 SHA-256 219b5dcfad7416e15eba4ced0adbeabce276060e71ed06861c5442231a5dd98e",
            },
            "rust_modules_planned": [
                "crates/voice-core/src/gsv_hubert.rs (CN-HuBERT 16 kHz SSL + 7-layer Conv1d + weight-norm-folded pos_conv + 12-layer Post-LN encoder)",
                "crates/voice-core/src/gsv_sv.rs (Pure-Rust Kaldi 80-bin Povey fbank + folded ERes2NetV2 forward3 -> [B, 20480])",
                "crates/voice-core/src/gsv_t2s.rs (KV-cached Text2SemanticDecoder with bert_proj.bias, bidirectional text / causal audio mask, repetition penalty, idx<11 EOS suppression)",
                "crates/voice-core/src/gsv_sovits.rs (MelStyleEncoder(704), RVQ decode, TextEncoder+MRTE+rel-pos attention, ResidualCouplingBlock reverse, 32 kHz HiFi-GAN Generator, split sv_emb linear)",
                "crates/voice-core/src/gpt_sovits.rs (End-to-end orchestration pairing voice-ko-g2p + 4 Burn modules, streaming shard loader compatible with WASM32 4 GiB cap)",
            ],
            "webgpu_buffer_splits": [
                {
                    "tensor": "sv_emb.weight",
                    "original_shape": [1024, 20480],
                    "fp32_mib": 80.0,
                    "fp16_mib": 40.0,
                    "split_axis": 1,
                    "parts": [
                        {"name": "sv_emb.weight.part0", "shape": [1024, 5120], "fp32_mib": 20.0, "fp16_mib": 10.0},
                        {"name": "sv_emb.weight.part1", "shape": [1024, 5120], "fp32_mib": 20.0, "fp16_mib": 10.0},
                        {"name": "sv_emb.weight.part2", "shape": [1024, 5120], "fp32_mib": 20.0, "fp16_mib": 10.0},
                        {"name": "sv_emb.weight.part3", "shape": [1024, 5120], "fp32_mib": 20.0, "fp16_mib": 10.0},
                    ],
                    "note": "4-way split along axis 1 keeps every part <= 20.0 MiB FP32 / 10.0 MiB FP16 (well below Burn WebGPU 32 MiB MAX_TENSOR_BUFFER_BYTES).",
                }
            ],
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(specs, indent=2, ensure_ascii=False), encoding="utf-8")
    del hubert_sd, sv_sd, s1_ckpt, s2_ckpt, s2_infer_sd
    gc.collect()
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean-room GPT-SoVITS v2ProPlus baseline CLI (32 kHz)")
    parser.add_argument("--ref-audio", type=Path, required=True)
    parser.add_argument("--ref-text", type=str, required=True)
    parser.add_argument("--ref-lang", type=str, default="ko", choices=["ko", "en", "all_ko", "auto"])
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--text-lang", type=str, default="ko", choices=["ko", "en", "all_ko", "auto"])
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float32", "float16"])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.35)
    parser.add_argument("--noise-scale", type=float, default=0.5)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-trim-ref-silence", action="store_true", help="Disable leading/trailing silence trimming on reference audio")
    parser.add_argument("--g2p-override-json", type=Path, default=None)
    parser.add_argument("--out-wav", type=Path, required=True)
    parser.add_argument("--export-golden", type=Path, default=None)
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    dtype = ("float16" if device == "cuda" else "float32") if args.dtype == "auto" else args.dtype
    if device == "cpu":
        torch.set_num_threads(args.threads)
    else:
        configure_cuda_safety(DEFAULT_CUDA_MEM_FRACTION)

    if args.g2p_override_json is not None:
        ov = json.loads(args.g2p_override_json.read_text(encoding="utf-8"))
        prompt_ids = ov["prompt_phone_ids"]
        target_ids = ov["target_phone_ids"]
    else:
        g2p_res = run_rust_g2p([
            {"id": "prompt", "text": args.ref_text, "lang": args.ref_lang, "pad_sentence": True},
            {"id": "target", "text": args.text, "lang": args.text_lang, "pad_sentence": True},
        ])
        prompt_ids = g2p_res[0]["phoneme_ids"]
        target_ids = g2p_res[1]["phoneme_ids"]

    ckpt_paths = download_core_checkpoints()
    bundle = load_v2proplus_models(ckpt_paths, device=device, dtype=dtype)
    res = synthesize_one(
        bundle=bundle,
        ref_audio_path=args.ref_audio,
        prompt_phone_ids=prompt_ids,
        target_phone_ids=target_ids,
        prompt_lang=args.ref_lang,
        target_lang=args.text_lang,
        greedy=args.greedy,
        top_k=args.top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
        noise_scale=args.noise_scale,
        speed=args.speed,
        seed=args.seed,
        trim_ref_silence=not args.no_trim_ref_silence,
        return_traces=args.export_golden is not None,
    )
    args.out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out_wav), np.clip(res["waveform_32k"], -1.0, 1.0), SAMPLE_RATE_VITS, subtype="PCM_16")
    if args.export_golden is not None:
        args.export_golden.mkdir(parents=True, exist_ok=True)
        for stage_name, tensors in res["traces"].items():
            clean_tensors = {k: v.detach().cpu().contiguous().clone() for k, v in tensors.items()}
            save_file(clean_tensors, str(args.export_golden / f"{stage_name}.safetensors"))
    summary = {k: v for k, v in res.items() if k not in {"waveform_32k", "traces"}}
    summary["device"] = device
    summary["dtype"] = dtype
    summary["out_wav"] = str(args.out_wav)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
