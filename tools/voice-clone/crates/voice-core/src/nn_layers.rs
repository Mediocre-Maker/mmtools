use std::f64::consts::PI;

use burn::module::Param;
use burn::nn::conv::{Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig};
use burn::nn::{
    Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig1d,
    RmsNorm, RmsNormConfig,
};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};

use crate::error::{Result, VoiceError};
use crate::package::{WeightSource, CONV_TILE_MAX_F32_BYTES};

/// Default precomputed RoPE sequence length cached on device.
pub const DEFAULT_ROPE_CACHE_LEN: usize = 2_048;

/// Split-half Rotary Position Embedding supporting standard and Llama-3 scaled frequencies,
/// with optional device-cached `(cos, sin)` tables to eliminate per-step allocations.
#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    pub head_dim: usize,
    inv_freq: Vec<f32>,
    cached_len: usize,
    cos_cache: Option<Tensor<4>>,
    sin_cache: Option<Tensor<4>>,
    cos_half_cache: Option<Tensor<4>>,
    sin_half_cache: Option<Tensor<4>>,
}

impl RotaryEmbedding {
    /// Standard unscaled RoPE (`theta = 10000` for Qwen3 12Hz codec).
    pub fn standard(head_dim: usize, theta: f64) -> Self {
        let half = head_dim / 2;
        let inv_freq = (0..half)
            .map(|i| (1.0 / theta.powf((2 * i) as f64 / head_dim as f64)) as f32)
            .collect();
        Self {
            head_dim,
            inv_freq,
            cached_len: 0,
            cos_cache: None,
            sin_cache: None,
            cos_half_cache: None,
            sin_half_cache: None,
        }
    }

    /// Standard unscaled RoPE with precomputed `[1, 1, max_cached_pos, head_dim]` tables on `device`.
    pub fn standard_cached(
        head_dim: usize,
        theta: f64,
        max_cached_pos: usize,
        device: &Device,
    ) -> Self {
        let mut rope = Self::standard(head_dim, theta);
        rope.populate_cache(max_cached_pos, device);
        rope
    }

    /// Llama-3 frequency-smoothed scaled RoPE (`theta = 500000`, `factor = 32`, `orig = 2048`).
    pub fn llama3_scaled(
        head_dim: usize,
        theta: f64,
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        orig_max_pos: f64,
    ) -> Self {
        let half = head_dim / 2;
        let low_wavelen = orig_max_pos / low_freq_factor;
        let high_wavelen = orig_max_pos / high_freq_factor;
        let inv_freq = (0..half)
            .map(|i| {
                let base = 1.0 / theta.powf((2 * i) as f64 / head_dim as f64);
                let wavelen = 2.0 * PI / base;
                let final_freq = if wavelen > low_wavelen {
                    base / factor
                } else if wavelen < high_wavelen {
                    base
                } else {
                    let smooth = (orig_max_pos / wavelen - low_freq_factor)
                        / (high_freq_factor - low_freq_factor);
                    (1.0 - smooth) * (base / factor) + smooth * base
                };
                final_freq as f32
            })
            .collect();
        Self {
            head_dim,
            inv_freq,
            cached_len: 0,
            cos_cache: None,
            sin_cache: None,
            cos_half_cache: None,
            sin_half_cache: None,
        }
    }

    /// Llama-3 scaled RoPE with precomputed `[1, 1, max_cached_pos, head_dim]` tables on `device`.
    #[allow(clippy::too_many_arguments)]
    pub fn llama3_scaled_cached(
        head_dim: usize,
        theta: f64,
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        orig_max_pos: f64,
        max_cached_pos: usize,
        device: &Device,
    ) -> Self {
        let mut rope = Self::llama3_scaled(
            head_dim,
            theta,
            factor,
            low_freq_factor,
            high_freq_factor,
            orig_max_pos,
        );
        rope.populate_cache(max_cached_pos, device);
        rope
    }

    fn populate_cache(&mut self, max_cached_pos: usize, device: &Device) {
        let half = self.head_dim / 2;
        let (cos, sin) = self.compute_cos_sin_fresh(0, max_cached_pos, device);
        self.cached_len = max_cached_pos;
        self.cos_half_cache = Some(cos.clone().narrow(3, 0, half));
        self.sin_half_cache = Some(sin.clone().narrow(3, 0, half));
        self.cos_cache = Some(cos);
        self.sin_cache = Some(sin);
    }

    fn compute_cos_sin_fresh(
        &self,
        start_pos: usize,
        seq_len: usize,
        device: &Device,
    ) -> (Tensor<4>, Tensor<4>) {
        let half = self.inv_freq.len();
        let dim = self.head_dim;
        let mut cos_vals = Vec::with_capacity(seq_len * dim);
        let mut sin_vals = Vec::with_capacity(seq_len * dim);
        for offset in 0..seq_len {
            let pos = (start_pos + offset) as f32;
            let row_start = cos_vals.len();
            for &freq in &self.inv_freq {
                let angle = pos * freq;
                cos_vals.push(angle.cos());
                sin_vals.push(angle.sin());
            }
            for j in 0..half {
                cos_vals.push(cos_vals[row_start + j]);
                sin_vals.push(sin_vals[row_start + j]);
            }
        }
        let cos = Tensor::from_data(TensorData::new(cos_vals, [1, 1, seq_len, dim]), device);
        let sin = Tensor::from_data(TensorData::new(sin_vals, [1, 1, seq_len, dim]), device);
        (cos, sin)
    }

    pub fn inv_freq(&self) -> &[f32] {
        &self.inv_freq
    }

    /// Return `(cos, sin)` tensors shaped `[1, 1, seq_len, head_dim]` for `[start_pos..start_pos+seq_len]`.
    pub fn cos_sin(
        &self,
        start_pos: usize,
        seq_len: usize,
        device: &Device,
    ) -> (Tensor<4>, Tensor<4>) {
        if start_pos + seq_len <= self.cached_len {
            if let (Some(c), Some(s)) = (&self.cos_cache, &self.sin_cache) {
                return (
                    c.clone().narrow(2, start_pos, seq_len),
                    s.clone().narrow(2, start_pos, seq_len),
                );
            }
        }
        self.compute_cos_sin_fresh(start_pos, seq_len, device)
    }

    /// Return half-width `(cos, sin)` tables shaped `[1, 1, seq_len, head_dim / 2]`.
    pub fn cos_sin_half(
        &self,
        start_pos: usize,
        seq_len: usize,
        device: &Device,
    ) -> (Tensor<4>, Tensor<4>) {
        if start_pos + seq_len <= self.cached_len {
            if let (Some(c), Some(s)) = (&self.cos_half_cache, &self.sin_half_cache) {
                return (
                    c.clone().narrow(2, start_pos, seq_len),
                    s.clone().narrow(2, start_pos, seq_len),
                );
            }
        }
        let half = self.head_dim / 2;
        let (cos, sin) = self.compute_cos_sin_fresh(start_pos, seq_len, device);
        (cos.narrow(3, 0, half), sin.narrow(3, 0, half))
    }

    fn rotate_with_half(x: Tensor<4>, cos_h: &Tensor<4>, sin_h: &Tensor<4>) -> Tensor<4> {
        let half = x.dims()[3] / 2;
        let x1 = x.clone().narrow(3, 0, half);
        let x2 = x.narrow(3, half, half);
        let out1 = x1.clone() * cos_h.clone() - x2.clone() * sin_h.clone();
        let out2 = x2 * cos_h.clone() + x1 * sin_h.clone();
        Tensor::cat(vec![out1, out2], 3)
    }

    /// Apply half-width `(cos_half, sin_half)` tables to `[B, H, T, D]` Q and K without
    /// allocating an intermediate full-width `rotate_half` buffer.
    pub fn apply_with_cos_sin_half(
        q: Tensor<4>,
        k: Tensor<4>,
        cos_half: &Tensor<4>,
        sin_half: &Tensor<4>,
    ) -> (Tensor<4>, Tensor<4>) {
        (
            Self::rotate_with_half(q, cos_half, sin_half),
            Self::rotate_with_half(k, cos_half, sin_half),
        )
    }

    /// Rotate half along the last axis of `[B, H, T, D]`.
    pub fn rotate_half(x: Tensor<4>) -> Tensor<4> {
        let half = x.dims()[3] / 2;
        let first = x.clone().narrow(3, 0, half);
        let second = x.narrow(3, half, half);
        Tensor::cat(vec![second.neg(), first], 3)
    }

    /// Apply pre-sliced `(cos, sin)` tables to `[B, H, T, D]` query and key tensors.
    pub fn apply_with_cos_sin(
        q: Tensor<4>,
        k: Tensor<4>,
        cos: &Tensor<4>,
        sin: &Tensor<4>,
    ) -> (Tensor<4>, Tensor<4>) {
        let q_rot = q.clone() * cos.clone() + Self::rotate_half(q) * sin.clone();
        let k_rot = k.clone() * cos.clone() + Self::rotate_half(k) * sin.clone();
        (q_rot, k_rot)
    }

    /// Apply split-half RoPE to query and key tensors shaped `[B, H, T, D]`.
    pub fn apply(
        &self,
        q: Tensor<4>,
        k: Tensor<4>,
        start_pos: usize,
        device: &Device,
    ) -> (Tensor<4>, Tensor<4>) {
        let seq_len = q.dims()[2];
        let (cos, sin) = self.cos_sin(start_pos, seq_len, device);
        Self::apply_with_cos_sin(q, k, &cos, &sin)
    }
}

/// Preallocated per-layer key/value cache storing sequence-major `[B, capacity, H_kv, D]`.
///
/// Storing the sequence axis at dim 1 makes `.narrow(1, 0, end)` contiguous on both
/// `burn-flex` and `burn-wgpu`, enabling in-place `slice_assign` without copies and
/// buffer reuse across autoregressive frames via [`KvCache::reset`].
#[derive(Debug, Clone)]
pub struct KvCache {
    keys: Vec<Option<Tensor<4>>>,
    values: Vec<Option<Tensor<4>>>,
    layer_lens: Vec<usize>,
    capacity: usize,
    batch_size: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl KvCache {
    /// Create a lazy cache that allocates on first append (kept for small/test callers).
    pub fn new(num_layers: usize) -> Self {
        Self {
            keys: vec![None; num_layers],
            values: vec![None; num_layers],
            layer_lens: vec![0; num_layers],
            capacity: 0,
            batch_size: 0,
            num_kv_heads: 0,
            head_dim: 0,
        }
    }

    /// Preallocate contiguous `[batch_size, capacity, num_kv_heads, head_dim]` buffers for every layer.
    pub fn with_capacity(
        num_layers: usize,
        batch_size: usize,
        num_kv_heads: usize,
        capacity: usize,
        head_dim: usize,
        device: &Device,
    ) -> Self {
        let mut keys = Vec::with_capacity(num_layers);
        let mut values = Vec::with_capacity(num_layers);
        let cap = capacity.max(1);
        for _ in 0..num_layers {
            keys.push(Some(Tensor::zeros(
                [batch_size, cap, num_kv_heads, head_dim],
                device,
            )));
            values.push(Some(Tensor::zeros(
                [batch_size, cap, num_kv_heads, head_dim],
                device,
            )));
        }
        Self {
            keys,
            values,
            layer_lens: vec![0; num_layers],
            capacity: cap,
            batch_size,
            num_kv_heads,
            head_dim,
        }
    }

    /// Reset logical sequence length to `0` while keeping all device buffers allocated.
    pub fn reset(&mut self) {
        self.layer_lens.fill(0);
    }

    pub fn seq_len(&self) -> usize {
        self.layer_lens.first().copied().unwrap_or(0)
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    fn grow_buffer(
        buf: Tensor<4>,
        cur_len: usize,
        new_cap: usize,
        b: usize,
        h: usize,
        d: usize,
    ) -> Tensor<4> {
        let device = buf.device();
        let mut grown = Tensor::zeros([b, new_cap, h, d], &device);
        if cur_len > 0 {
            let live = buf.narrow(1, 0, cur_len);
            grown = grown.slice_assign([0..b, 0..cur_len, 0..h, 0..d], live);
        }
        grown
    }

    pub fn append(
        &mut self,
        layer_idx: usize,
        k: Tensor<4>,
        v: Tensor<4>,
    ) -> (Tensor<4>, Tensor<4>) {
        let [b, h, t, d] = k.dims();
        let cur = self.layer_lens[layer_idx];
        let end = cur + t;

        if self.capacity == 0 {
            self.batch_size = b;
            self.num_kv_heads = h;
            self.head_dim = d;
            self.capacity = end.next_power_of_two().max(64);
        } else if end > self.capacity {
            let new_cap = end.next_power_of_two().max(self.capacity * 2);
            let old_len_snapshot = self.layer_lens.clone();
            for (li, &li_len) in old_len_snapshot.iter().enumerate().take(self.keys.len()) {
                if let Some(kb) = self.keys[li].take() {
                    self.keys[li] = Some(Self::grow_buffer(kb, li_len, new_cap, b, h, d));
                }
                if let Some(vb) = self.values[li].take() {
                    self.values[li] = Some(Self::grow_buffer(vb, li_len, new_cap, b, h, d));
                }
            }
            self.capacity = new_cap;
        }

        let device = k.device();
        let mut k_buf = self.keys[layer_idx]
            .take()
            .unwrap_or_else(|| Tensor::zeros([b, self.capacity, h, d], &device));
        let mut v_buf = self.values[layer_idx]
            .take()
            .unwrap_or_else(|| Tensor::zeros([b, self.capacity, h, d], &device));

        let k_seq = if t == 1 {
            k.reshape([b, 1, h, d])
        } else {
            k.swap_dims(1, 2)
        };
        let v_seq = if t == 1 {
            v.reshape([b, 1, h, d])
        } else {
            v.swap_dims(1, 2)
        };

        k_buf = k_buf.slice_assign([0..b, cur..end, 0..h, 0..d], k_seq);
        v_buf = v_buf.slice_assign([0..b, cur..end, 0..h, 0..d], v_seq);

        let k_view = if end == self.capacity {
            k_buf.clone()
        } else {
            k_buf.clone().narrow(1, 0, end)
        };
        let v_view = if end == self.capacity {
            v_buf.clone()
        } else {
            v_buf.clone().narrow(1, 0, end)
        };

        self.keys[layer_idx] = Some(k_buf);
        self.values[layer_idx] = Some(v_buf);
        self.layer_lens[layer_idx] = end;
        (k_view.swap_dims(1, 2), v_view.swap_dims(1, 2))
    }
}

/// Repeat KV heads for grouped-query attention (`[B, KV, T, D]` -> `[B, KV * groups, T, D]`).
pub fn repeat_kv(x: Tensor<4>, groups: usize) -> Tensor<4> {
    if groups == 1 {
        return x;
    }
    let [b, kv, t, d] = x.dims();
    x.unsqueeze_dim::<5>(2)
        .expand([b, kv, groups, t, d])
        .reshape([b, kv * groups, t, d])
}

/// Build a boolean mask shaped `[1, 1, q_len, kv_len]` where `true` indicates a masked position.
pub fn causal_attn_mask(
    q_len: usize,
    kv_len: usize,
    window: Option<usize>,
    device: &Device,
) -> Tensor<4, Bool> {
    let past_len = kv_len - q_len;
    let mut mask = Vec::with_capacity(q_len * kv_len);
    for qi in 0..q_len {
        let pos_q = past_len + qi;
        for pos_k in 0..kv_len {
            let forbidden = pos_k > pos_q || window.is_some_and(|w| pos_q - pos_k >= w);
            mask.push(forbidden);
        }
    }
    Tensor::from_data(TensorData::new(mask, [1, 1, q_len, kv_len]), device)
}

/// SnakeBeta periodic activation using WGSL-safe `sin(x * exp(a))^2` multiplication.
#[derive(Debug, Clone)]
pub struct SnakeBeta {
    alpha_exp: Tensor<3>,
    inv_beta: Tensor<3>,
}

impl SnakeBeta {
    pub fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        channels: usize,
        device: &Device,
    ) -> Result<Self> {
        let alpha_key = format!("{prefix}.alpha");
        let beta_key = format!("{prefix}.beta");
        let alpha_raw = ws.host_f32_vec(&alpha_key, &[channels]).or_else(|_| {
            ws.tensor_1d(&alpha_key, channels, device)?
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("{alpha_key}: {e:?}")))
        })?;
        let beta_raw = ws.host_f32_vec(&beta_key, &[channels]).or_else(|_| {
            ws.tensor_1d(&beta_key, channels, device)?
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("{beta_key}: {e:?}")))
        })?;
        let alpha_exp: Vec<f32> = alpha_raw.into_iter().map(f32::exp).collect();
        let inv_beta: Vec<f32> = beta_raw
            .into_iter()
            .map(|b| 1.0 / (b.exp() + 1e-9))
            .collect();
        Ok(Self {
            alpha_exp: Tensor::from_data(TensorData::new(alpha_exp, [1, channels, 1]), device),
            inv_beta: Tensor::from_data(TensorData::new(inv_beta, [1, channels, 1]), device),
        })
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let s2 = {
            let s = (x.clone() * self.alpha_exp.clone()).sin();
            s.clone() * s
        };
        x + s2 * self.inv_beta.clone()
    }
}

/// Per-channel residual LayerScale multiplying along the last dimension `[B, T, D]`.
#[derive(Debug, Clone)]
pub struct LayerScale {
    scale: Tensor<3>,
}

impl LayerScale {
    pub fn load(
        ws: &mut dyn WeightSource,
        key: &str,
        dim: usize,
        device: &Device,
    ) -> Result<Self> {
        let w = ws.tensor_1d(key, dim, device)?;
        Ok(Self {
            scale: w.reshape([1, 1, dim]),
        })
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        x * self.scale.clone()
    }
}

/// Padding strategy for [`CausalConv1d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PadMode {
    ConstantZero,
    ReplicateEdge,
}

/// Causal 1D convolution using `PaddingConfig1d::Valid` plus explicit left/right padding.
///
/// Large `groups == 1` weights (> 18 MiB FP32) are split along `out_channels` into
/// independent tiles so every single GPU buffer remains well under WebGPU limits.
#[derive(Debug, Clone)]
pub struct CausalConv1d {
    convs: Vec<Conv1d>,
    effective_kernel: usize,
    stride: usize,
    pad_total: usize,
    pad_mode: PadMode,
    max_weight_bytes: usize,
}

impl CausalConv1d {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        dilation: usize,
        groups: usize,
        has_bias: bool,
        pad_mode: PadMode,
        device: &Device,
    ) -> Result<Self> {
        let w_key = format!("{prefix}.weight");
        let b_key = format!("{prefix}.bias");
        let mut convs = Vec::new();
        let mut max_weight_bytes = 0usize;

        if ws.contains(&format!("{w_key}.part0")) {
            let mut part_idx = 0usize;
            let mut covered = 0usize;
            let total_f32_bytes = out_channels * (in_channels / groups) * kernel_size * 4;
            let num_parts = total_f32_bytes.div_ceil(CONV_TILE_MAX_F32_BYTES);
            let tile_ch = out_channels.div_ceil(num_parts);
            while ws.contains(&format!("{w_key}.part{part_idx}")) {
                let ch_len = (out_channels - covered).min(tile_ch);
                let mut conv = Conv1dConfig::new(in_channels, ch_len, kernel_size)
                    .with_stride(stride)
                    .with_dilation(dilation)
                    .with_groups(groups)
                    .with_bias(has_bias)
                    .with_padding(PaddingConfig1d::Valid)
                    .init(device);
                let w = ws.tensor_3d(
                    &format!("{w_key}.part{part_idx}"),
                    [ch_len, in_channels / groups, kernel_size],
                    device,
                )?;
                max_weight_bytes =
                    max_weight_bytes.max(ch_len * (in_channels / groups) * kernel_size * 4);
                conv.weight = Param::from_tensor(w);
                if has_bias {
                    let b = ws.tensor_1d(&format!("{b_key}.part{part_idx}"), ch_len, device)?;
                    conv.bias = Some(Param::from_tensor(b));
                } else {
                    conv.bias = None;
                }
                convs.push(conv);
                covered += ch_len;
                part_idx += 1;
            }
            if covered != out_channels {
                return Err(VoiceError::ShapeMismatch {
                    name: w_key,
                    expected: vec![out_channels, in_channels / groups, kernel_size],
                    actual: vec![covered, in_channels / groups, kernel_size],
                });
            }
        } else {
            let w = ws.tensor_3d(&w_key, [out_channels, in_channels / groups, kernel_size], device)?;
            let b = if has_bias {
                Some(ws.tensor_1d(&b_key, out_channels, device)?)
            } else {
                None
            };
            let total_f32_bytes = out_channels * (in_channels / groups) * kernel_size * 4;
            if groups == 1 && total_f32_bytes > CONV_TILE_MAX_F32_BYTES {
                let num_parts = total_f32_bytes.div_ceil(CONV_TILE_MAX_F32_BYTES);
                let tile_ch = out_channels.div_ceil(num_parts);
                let mut ch_start = 0usize;
                while ch_start < out_channels {
                    let ch_len = (out_channels - ch_start).min(tile_ch);
                    let mut conv = Conv1dConfig::new(in_channels, ch_len, kernel_size)
                        .with_stride(stride)
                        .with_dilation(dilation)
                        .with_groups(groups)
                        .with_bias(has_bias)
                        .with_padding(PaddingConfig1d::Valid)
                        .init(device);
                    let wt = w.clone().narrow(0, ch_start, ch_len);
                    max_weight_bytes = max_weight_bytes.max(ch_len * in_channels * kernel_size * 4);
                    conv.weight = Param::from_tensor(wt);
                    if let Some(ref bt) = b {
                        conv.bias = Some(Param::from_tensor(bt.clone().narrow(0, ch_start, ch_len)));
                    } else {
                        conv.bias = None;
                    }
                    convs.push(conv);
                    ch_start += ch_len;
                }
            } else {
                let mut conv = Conv1dConfig::new(in_channels, out_channels, kernel_size)
                    .with_stride(stride)
                    .with_dilation(dilation)
                    .with_groups(groups)
                    .with_bias(has_bias)
                    .with_padding(PaddingConfig1d::Valid)
                    .init(device);
                max_weight_bytes = total_f32_bytes;
                conv.weight = Param::from_tensor(w);
                conv.bias = b.map(Param::from_tensor);
                convs.push(conv);
            }
        }

        let effective_kernel = (kernel_size - 1) * dilation + 1;
        let pad_total = effective_kernel.saturating_sub(stride);
        Ok(Self {
            convs,
            effective_kernel,
            stride,
            pad_total,
            pad_mode,
            max_weight_bytes,
        })
    }

    pub fn max_buffer_bytes(&self) -> usize {
        self.max_weight_bytes
    }

    pub fn extra_padding(
        length: usize,
        effective_kernel: usize,
        stride: usize,
        pad_total: usize,
    ) -> usize {
        if length == 0 || stride <= 1 {
            return 0;
        }
        let n_frames = ((length as f64 - effective_kernel as f64 + pad_total as f64)
            / stride as f64
            + 1.0)
            .ceil() as i64
            - 1;
        let ideal = n_frames * stride as i64 + effective_kernel as i64 - pad_total as i64;
        (ideal - length as i64).max(0) as usize
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, c, t] = x.dims();
        let extra = Self::extra_padding(t, self.effective_kernel, self.stride, self.pad_total);
        let padded = if self.pad_total == 0 && extra == 0 {
            x
        } else {
            match self.pad_mode {
                PadMode::ConstantZero => {
                    let device = x.device();
                    let mut parts = Vec::with_capacity(3);
                    if self.pad_total > 0 {
                        parts.push(Tensor::zeros([b, c, self.pad_total], &device));
                    }
                    parts.push(x);
                    if extra > 0 {
                        parts.push(Tensor::zeros([b, c, extra], &device));
                    }
                    Tensor::cat(parts, 2)
                }
                PadMode::ReplicateEdge => {
                    let mut parts = Vec::with_capacity(3);
                    if self.pad_total > 0 {
                        let first = x.clone().narrow(2, 0, 1).repeat_dim(2, self.pad_total);
                        parts.push(first);
                    }
                    let last = if extra > 0 {
                        Some(x.clone().narrow(2, t - 1, 1).repeat_dim(2, extra))
                    } else {
                        None
                    };
                    parts.push(x);
                    if let Some(r) = last {
                        parts.push(r);
                    }
                    Tensor::cat(parts, 2)
                }
            }
        };
        if self.convs.len() == 1 {
            self.convs[0].forward(padded)
        } else {
            let mut outs = Vec::with_capacity(self.convs.len());
            for conv in &self.convs {
                outs.push(conv.forward(padded.clone()));
            }
            Tensor::cat(outs, 1)
        }
    }
}

/// Causal 1D transposed convolution with right-trim (`right_pad = kernel_size - stride`).
///
/// Large weights (> 18 MiB FP32) are split along `out_channels` (dim 1) into independent
/// tiles so every single GPU buffer remains well under WebGPU limits.
#[derive(Debug, Clone)]
pub struct CausalTransConv1d {
    convs: Vec<ConvTranspose1d>,
    right_pad: usize,
    max_weight_bytes: usize,
}

impl CausalTransConv1d {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        has_bias: bool,
        device: &Device,
    ) -> Result<Self> {
        let w_key = format!("{prefix}.weight");
        let b_key = format!("{prefix}.bias");
        let mut convs = Vec::new();
        let mut max_weight_bytes = 0usize;

        if ws.contains(&format!("{w_key}.part0")) {
            let total_f32_bytes = in_channels * out_channels * kernel_size * 4;
            let num_parts = total_f32_bytes.div_ceil(CONV_TILE_MAX_F32_BYTES);
            let tile_ch = out_channels.div_ceil(num_parts);
            let mut part_idx = 0usize;
            let mut covered = 0usize;
            while ws.contains(&format!("{w_key}.part{part_idx}")) {
                let ch_len = (out_channels - covered).min(tile_ch);
                let mut conv = ConvTranspose1dConfig::new([in_channels, ch_len], kernel_size)
                    .with_stride(stride)
                    .with_padding(0)
                    .with_padding_out(0)
                    .with_bias(has_bias)
                    .init(device);
                let w = ws.tensor_3d(
                    &format!("{w_key}.part{part_idx}"),
                    [in_channels, ch_len, kernel_size],
                    device,
                )?;
                max_weight_bytes = max_weight_bytes.max(in_channels * ch_len * kernel_size * 4);
                conv.weight = Param::from_tensor(w);
                if has_bias {
                    let b = ws.tensor_1d(&format!("{b_key}.part{part_idx}"), ch_len, device)?;
                    conv.bias = Some(Param::from_tensor(b));
                } else {
                    conv.bias = None;
                }
                convs.push(conv);
                covered += ch_len;
                part_idx += 1;
            }
            if covered != out_channels {
                return Err(VoiceError::ShapeMismatch {
                    name: w_key,
                    expected: vec![in_channels, out_channels, kernel_size],
                    actual: vec![in_channels, covered, kernel_size],
                });
            }
        } else {
            let w = ws.tensor_3d(&w_key, [in_channels, out_channels, kernel_size], device)?;
            let b = if has_bias {
                Some(ws.tensor_1d(&b_key, out_channels, device)?)
            } else {
                None
            };
            let total_f32_bytes = in_channels * out_channels * kernel_size * 4;
            if total_f32_bytes > CONV_TILE_MAX_F32_BYTES {
                let num_parts = total_f32_bytes.div_ceil(CONV_TILE_MAX_F32_BYTES);
                let tile_ch = out_channels.div_ceil(num_parts);
                let mut ch_start = 0usize;
                while ch_start < out_channels {
                    let ch_len = (out_channels - ch_start).min(tile_ch);
                    let mut conv = ConvTranspose1dConfig::new([in_channels, ch_len], kernel_size)
                        .with_stride(stride)
                        .with_padding(0)
                        .with_padding_out(0)
                        .with_bias(has_bias)
                        .init(device);
                    let wt = w.clone().narrow(1, ch_start, ch_len);
                    max_weight_bytes = max_weight_bytes.max(in_channels * ch_len * kernel_size * 4);
                    conv.weight = Param::from_tensor(wt);
                    if let Some(ref bt) = b {
                        conv.bias = Some(Param::from_tensor(bt.clone().narrow(0, ch_start, ch_len)));
                    } else {
                        conv.bias = None;
                    }
                    convs.push(conv);
                    ch_start += ch_len;
                }
            } else {
                let mut conv = ConvTranspose1dConfig::new([in_channels, out_channels], kernel_size)
                    .with_stride(stride)
                    .with_padding(0)
                    .with_padding_out(0)
                    .with_bias(has_bias)
                    .init(device);
                max_weight_bytes = total_f32_bytes;
                conv.weight = Param::from_tensor(w);
                conv.bias = b.map(Param::from_tensor);
                convs.push(conv);
            }
        }

        Ok(Self {
            convs,
            right_pad: kernel_size.saturating_sub(stride),
            max_weight_bytes,
        })
    }

    pub fn max_buffer_bytes(&self) -> usize {
        self.max_weight_bytes
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let y = if self.convs.len() == 1 {
            self.convs[0].forward(x)
        } else {
            let mut outs = Vec::with_capacity(self.convs.len());
            for conv in &self.convs {
                outs.push(conv.forward(x.clone()));
            }
            Tensor::cat(outs, 1)
        };
        if self.right_pad > 0 {
            let len = y.dims()[2];
            y.narrow(2, 0, len - self.right_pad)
        } else {
            y
        }
    }
}

/// Load a Burn `Linear` (`Row` layout) from `[d_out, d_in]` transposed to `[d_in, d_out]`.
pub fn load_linear(
    ws: &mut dyn WeightSource,
    prefix: &str,
    d_input: usize,
    d_output: usize,
    has_bias: bool,
    device: &Device,
) -> Result<Linear> {
    let mut linear = LinearConfig::new(d_input, d_output)
        .with_bias(has_bias)
        .init(device);
    let w = ws.tensor_2d_linear(&format!("{prefix}.weight"), [d_output, d_input], device)?;
    linear.weight = Param::from_tensor(w);
    if has_bias {
        let b = ws.tensor_1d(&format!("{prefix}.bias"), d_output, device)?;
        linear.bias = Some(Param::from_tensor(b));
    } else {
        linear.bias = None;
    }
    Ok(linear)
}

/// Load and horizontally fuse multiple `Linear` projections sharing the same input dimension
/// (`[d_in, d_out_0]`, `[d_in, d_out_1]`, ...) into a single GEMM matrix `[d_in, sum(d_out_i)]`.
pub fn load_fused_linear(
    ws: &mut dyn WeightSource,
    prefixes: &[(&str, usize)],
    d_input: usize,
    has_bias: bool,
    device: &Device,
) -> Result<Linear> {
    let total_out: usize = prefixes.iter().map(|&(_, d)| d).sum();
    let mut weights = Vec::with_capacity(prefixes.len());
    let mut biases = Vec::with_capacity(prefixes.len());
    for &(prefix, d_out) in prefixes {
        weights.push(ws.tensor_2d_linear(&format!("{prefix}.weight"), [d_out, d_input], device)?);
        if has_bias {
            biases.push(ws.tensor_1d(&format!("{prefix}.bias"), d_out, device)?);
        }
    }
    let mut linear = LinearConfig::new(d_input, total_out)
        .with_bias(has_bias)
        .init(device);
    linear.weight = Param::from_tensor(Tensor::cat(weights, 1));
    linear.bias = if has_bias {
        Some(Param::from_tensor(Tensor::cat(biases, 0)))
    } else {
        None
    };
    Ok(linear)
}

/// Return FP32 buffer byte count for a [`Linear`] layer's weight matrix.
pub fn linear_weight_bytes(linear: &Linear) -> usize {
    let [d_in, d_out] = linear.weight.dims();
    d_in * d_out * 4
}

/// Load a Burn `Embedding` (`[n_embed, d_model]`, no transpose).
pub fn load_embedding(
    ws: &mut dyn WeightSource,
    key: &str,
    n_embed: usize,
    d_model: usize,
    device: &Device,
) -> Result<Embedding> {
    let mut emb = EmbeddingConfig::new(n_embed, d_model).init(device);
    let w = ws.tensor_2d(key, [n_embed, d_model], device)?;
    emb.weight = Param::from_tensor(w);
    Ok(emb)
}

/// Load a Burn `LayerNorm` with explicit epsilon and affine weight/bias.
pub fn load_layer_norm(
    ws: &mut dyn WeightSource,
    prefix: &str,
    d_model: usize,
    eps: f64,
    device: &Device,
) -> Result<LayerNorm> {
    let mut norm = LayerNormConfig::new(d_model)
        .with_epsilon(eps)
        .with_bias(true)
        .init(device);
    norm.gamma = Param::from_tensor(ws.tensor_1d(&format!("{prefix}.weight"), d_model, device)?);
    norm.beta = Some(Param::from_tensor(ws.tensor_1d(
        &format!("{prefix}.bias"),
        d_model,
        device,
    )?));
    Ok(norm)
}

/// Load a Burn `RmsNorm` with explicit epsilon and scale weight.
pub fn load_rms_norm(
    ws: &mut dyn WeightSource,
    prefix: &str,
    d_model: usize,
    eps: f64,
    device: &Device,
) -> Result<RmsNorm> {
    let mut norm = RmsNormConfig::new(d_model).with_epsilon(eps).init(device);
    norm.gamma = Param::from_tensor(ws.tensor_1d(&format!("{prefix}.weight"), d_model, device)?);
    Ok(norm)
}

/// Helper to create a 1D `Int` index tensor on `device`.
pub fn int_tensor_1d(ids: &[i64], device: &Device) -> Tensor<1, Int> {
    Tensor::from_data(TensorData::new(ids.to_vec(), [ids.len()]), device)
}

/// Helper to create a 2D `Int` index tensor on `device`.
pub fn int_tensor_2d(ids: &[i64], shape: [usize; 2], device: &Device) -> Tensor<2, Int> {
    Tensor::from_data(TensorData::new(ids.to_vec(), shape), device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{resolve_device, BackendChoice};

    #[test]
    fn extra_padding_matches_mimi_formula() {
        assert_eq!(CausalConv1d::extra_padding(1, 4, 2, 2), 1);
        assert_eq!(CausalConv1d::extra_padding(112_320, 8, 4, 4), 0);
        assert_eq!(CausalConv1d::extra_padding(112_321, 8, 4, 4), 3);
        assert_eq!(CausalConv1d::extra_padding(10, 7, 1, 6), 0);
    }

    #[test]
    fn llama3_rope_frequencies_are_finite_and_ordered() {
        let rope = RotaryEmbedding::llama3_scaled(64, 500_000.0, 32.0, 1.0, 4.0, 2048.0);
        let freqs = rope.inv_freq();
        assert_eq!(freqs.len(), 32);
        assert!(freqs.iter().all(|f| f.is_finite() && *f > 0.0));
        assert!(freqs[0] > freqs[31]);
        assert!((freqs[0] - 1.0).abs() < 1e-6);
        let expected_last = (1.0 / 500_000.0f64.powf(62.0 / 64.0) / 32.0) as f32;
        assert!((freqs[31] - expected_last).abs() < 1e-10);
    }

    #[test]
    fn cached_rope_matches_uncached_slices() {
        let device = resolve_device(BackendChoice::Cpu).unwrap();
        let uncached = RotaryEmbedding::standard(64, 10_000.0);
        let cached = RotaryEmbedding::standard_cached(64, 10_000.0, 128, &device);
        let (c0, s0) = uncached.cos_sin(7, 5, &device);
        let (c1, s1) = cached.cos_sin(7, 5, &device);
        let dc = (c0 - c1).abs().max().into_scalar::<f32>();
        let ds = (s0 - s1).abs().max().into_scalar::<f32>();
        assert!(dc < 1e-6 && ds < 1e-6);

        let (ch, sh) = cached.cos_sin_half(7, 5, &device);
        let (cf, sf) = cached.cos_sin(7, 5, &device);
        let q = Tensor::<4>::from_data(
            TensorData::new(
                (0..(2 * 5 * 64))
                    .map(|i| (i as f32 * 0.03).sin())
                    .collect::<Vec<_>>(),
                [1, 2, 5, 64],
            ),
            &device,
        );
        let k = q.clone() * 0.5;
        let (qf, kf) = RotaryEmbedding::apply_with_cos_sin(q.clone(), k.clone(), &cf, &sf);
        let (qh, kh) = RotaryEmbedding::apply_with_cos_sin_half(q, k, &ch, &sh);
        assert!((qf - qh).abs().max().into_scalar::<f32>() < 1e-6);
        assert!((kf - kh).abs().max().into_scalar::<f32>() < 1e-6);
    }

    #[test]
    fn preallocated_kv_cache_append_and_reset_reuse_correctly() {
        let device = resolve_device(BackendChoice::Cpu).unwrap();
        let mut cache = KvCache::with_capacity(2, 1, 2, 16, 4, &device);
        let k0 = Tensor::<4>::ones([1, 2, 3, 4], &device);
        let v0 = Tensor::<4>::full([1, 2, 3, 4], 2.0, &device);
        let (kf, vf) = cache.append(0, k0, v0);
        assert_eq!(kf.dims(), [1, 2, 3, 4]);
        assert_eq!(vf.dims(), [1, 2, 3, 4]);
        assert_eq!(cache.seq_len(), 3);

        let k1 = Tensor::<4>::full([1, 2, 1, 4], 5.0, &device);
        let v1 = Tensor::<4>::full([1, 2, 1, 4], 6.0, &device);
        let (kf2, _) = cache.append(0, k1, v1);
        assert_eq!(kf2.dims(), [1, 2, 4, 4]);
        let vals = kf2.to_data().try_to_vec::<f32>().unwrap();
        // Last position across heads should be 5.0.
        assert!((vals[3 * 4] - 5.0).abs() < 1e-6);
        assert!((vals[0] - 1.0).abs() < 1e-6);

        cache.reset();
        assert_eq!(cache.seq_len(), 0);
        let k2 = Tensor::<4>::full([1, 2, 2, 4], 9.0, &device);
        let v2 = Tensor::<4>::full([1, 2, 2, 4], 10.0, &device);
        let (kf3, _) = cache.append(0, k2, v2);
        assert_eq!(kf3.dims(), [1, 2, 2, 4]);
        assert!((kf3.to_data().try_to_vec::<f32>().unwrap()[0] - 9.0).abs() < 1e-6);
    }

    #[test]
    fn snake_beta_handles_negative_values_without_nan() {
        let device = resolve_device(BackendChoice::Cpu).unwrap();
        let snake = SnakeBeta {
            alpha_exp: Tensor::from_data(TensorData::new(vec![1.5f32, 0.7], [1, 2, 1]), &device),
            inv_beta: Tensor::from_data(TensorData::new(vec![0.5f32, 2.0], [1, 2, 1]), &device),
        };
        let x = Tensor::from_data(
            TensorData::new(vec![-3.2f32, -1.0, 0.0, 1.0, 2.5, -0.5], [1, 2, 3]),
            &device,
        );
        let y = snake.forward(x.clone()).to_data().try_to_vec::<f32>().unwrap();
        let xv = x.to_data().try_to_vec::<f32>().unwrap();
        assert!(y.iter().all(|v| v.is_finite()));
        for i in 0..6 {
            let (a, ib) = if i < 3 { (1.5f32, 0.5f32) } else { (0.7f32, 2.0f32) };
            let s = (xv[i] * a).sin();
            let exp = xv[i] + s * s * ib;
            assert!((y[i] - exp).abs() < 1e-5);
        }
    }

    #[test]
    fn causal_trans_conv1d_trims_right_pad() {
        let device = resolve_device(BackendChoice::Cpu).unwrap();
        let mut conv = ConvTranspose1dConfig::new([2, 3], 4)
            .with_stride(2)
            .with_padding(0)
            .with_padding_out(0)
            .with_bias(false)
            .init(&device);
        conv.weight = Param::from_tensor(Tensor::ones([2, 3, 4], &device));
        let layer = CausalTransConv1d {
            convs: vec![conv],
            right_pad: 2,
            max_weight_bytes: 2 * 3 * 4 * 4,
        };
        let x = Tensor::ones([1, 2, 5], &device);
        let y = layer.forward(x);
        assert_eq!(y.dims(), [1, 3, 10]);
    }
}
