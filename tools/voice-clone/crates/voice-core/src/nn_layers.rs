use std::f64::consts::PI;

use burn::module::Param;
use burn::nn::conv::{Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig};
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig1d, RmsNorm, RmsNormConfig};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};

use crate::error::{Result, VoiceError};
use crate::safetensors_io::StReader;

/// Split-half Rotary Position Embedding supporting standard and Llama-3 scaled frequencies.
#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    pub head_dim: usize,
    inv_freq: Vec<f32>,
}

impl RotaryEmbedding {
    /// Standard unscaled RoPE (`theta = 10000` for Qwen3 12Hz codec).
    pub fn standard(head_dim: usize, theta: f64) -> Self {
        let half = head_dim / 2;
        let inv_freq = (0..half)
            .map(|i| (1.0 / theta.powf((2 * i) as f64 / head_dim as f64)) as f32)
            .collect();
        Self { head_dim, inv_freq }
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
        Self { head_dim, inv_freq }
    }

    pub fn inv_freq(&self) -> &[f32] {
        &self.inv_freq
    }

    /// Compute `(cos, sin)` tensors shaped `[1, 1, seq_len, head_dim]` for positions `[start..start+seq_len]`.
    pub fn cos_sin(&self, start_pos: usize, seq_len: usize, device: &Device) -> (Tensor<4>, Tensor<4>) {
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

    /// Rotate half along the last axis of `[B, H, T, D]`.
    pub fn rotate_half(x: Tensor<4>) -> Tensor<4> {
        let [b, h, t, d] = x.dims();
        let half = d / 2;
        let first = x.clone().narrow(3, 0, half);
        let second = x.narrow(3, half, half);
        let _ = (b, h, t);
        Tensor::cat(vec![second.neg(), first], 3)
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
        let q_rot = q.clone() * cos.clone() + Self::rotate_half(q) * sin.clone();
        let k_rot = k.clone() * cos + Self::rotate_half(k) * sin;
        (q_rot, k_rot)
    }
}

/// Explicit per-layer key/value cache storing `[B, H_kv, T, D]`.
#[derive(Debug, Clone)]
pub struct KvCache {
    keys: Vec<Option<Tensor<4>>>,
    values: Vec<Option<Tensor<4>>>,
}

impl KvCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            keys: vec![None; num_layers],
            values: vec![None; num_layers],
        }
    }

    pub fn seq_len(&self) -> usize {
        self.keys
            .first()
            .and_then(|k| k.as_ref())
            .map(|t| t.dims()[2])
            .unwrap_or(0)
    }

    pub fn append(&mut self, layer_idx: usize, k: Tensor<4>, v: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
        let k_full = match self.keys[layer_idx].take() {
            Some(prev) => Tensor::cat(vec![prev, k], 2),
            None => k,
        };
        let v_full = match self.values[layer_idx].take() {
            Some(prev) => Tensor::cat(vec![prev, v], 2),
            None => v,
        };
        self.keys[layer_idx] = Some(k_full.clone());
        self.values[layer_idx] = Some(v_full.clone());
        (k_full, v_full)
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
    pub fn load(r: &StReader<'_>, prefix: &str, channels: usize, device: &Device) -> Result<Self> {
        let alpha_key = format!("{prefix}.alpha");
        let beta_key = format!("{prefix}.beta");
        let (alpha_raw, a_shape) = r.read_f32_vec(&alpha_key)?;
        let (beta_raw, b_shape) = r.read_f32_vec(&beta_key)?;
        if a_shape != [channels] {
            return Err(VoiceError::ShapeMismatch {
                name: alpha_key,
                expected: vec![channels],
                actual: a_shape,
            });
        }
        if b_shape != [channels] {
            return Err(VoiceError::ShapeMismatch {
                name: beta_key,
                expected: vec![channels],
                actual: b_shape,
            });
        }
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
        let s = (x.clone() * self.alpha_exp.clone()).sin();
        x + s.clone() * s * self.inv_beta.clone()
    }
}

/// Per-channel residual LayerScale multiplying along the last dimension `[B, T, D]`.
#[derive(Debug, Clone)]
pub struct LayerScale {
    scale: Tensor<3>,
}

impl LayerScale {
    pub fn load(r: &StReader<'_>, key: &str, dim: usize, device: &Device) -> Result<Self> {
        let w = r.tensor_1d(key, dim, device)?;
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
#[derive(Debug, Clone)]
pub struct CausalConv1d {
    conv: Conv1d,
    effective_kernel: usize,
    stride: usize,
    pad_total: usize,
    pad_mode: PadMode,
}

impl CausalConv1d {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        r: &StReader<'_>,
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
        let mut cfg = Conv1dConfig::new(in_channels, out_channels, kernel_size)
            .with_stride(stride)
            .with_dilation(dilation)
            .with_groups(groups)
            .with_bias(has_bias)
            .with_padding(PaddingConfig1d::Valid);
        let _ = &mut cfg;
        let mut conv = cfg.init(device);
        let w_key = format!("{prefix}.weight");
        let w = r.tensor_3d(&w_key, [out_channels, in_channels / groups, kernel_size], device)?;
        conv.weight = Param::from_tensor(w);
        if has_bias {
            let b_key = format!("{prefix}.bias");
            let b = r.tensor_1d(&b_key, out_channels, device)?;
            conv.bias = Some(Param::from_tensor(b));
        } else {
            conv.bias = None;
        }
        let effective_kernel = (kernel_size - 1) * dilation + 1;
        let pad_total = effective_kernel.saturating_sub(stride);
        Ok(Self {
            conv,
            effective_kernel,
            stride,
            pad_total,
            pad_mode,
        })
    }

    pub fn extra_padding(length: usize, effective_kernel: usize, stride: usize, pad_total: usize) -> usize {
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
        self.conv.forward(padded)
    }
}

/// Causal 1D transposed convolution with right-trim (`right_pad = kernel_size - stride`).
#[derive(Debug, Clone)]
pub struct CausalTransConv1d {
    conv: ConvTranspose1d,
    right_pad: usize,
}

impl CausalTransConv1d {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        r: &StReader<'_>,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        has_bias: bool,
        device: &Device,
    ) -> Result<Self> {
        let mut conv = ConvTranspose1dConfig::new([in_channels, out_channels], kernel_size)
            .with_stride(stride)
            .with_padding(0)
            .with_padding_out(0)
            .with_bias(has_bias)
            .init(device);
        let w_key = format!("{prefix}.weight");
        let w = r.tensor_3d(&w_key, [in_channels, out_channels, kernel_size], device)?;
        conv.weight = Param::from_tensor(w);
        if has_bias {
            let b_key = format!("{prefix}.bias");
            let b = r.tensor_1d(&b_key, out_channels, device)?;
            conv.bias = Some(Param::from_tensor(b));
        } else {
            conv.bias = None;
        }
        Ok(Self {
            conv,
            right_pad: kernel_size.saturating_sub(stride),
        })
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let y = self.conv.forward(x);
        if self.right_pad > 0 {
            let len = y.dims()[2];
            y.narrow(2, 0, len - self.right_pad)
        } else {
            y
        }
    }
}

/// Load a Burn `Linear` (`Row` layout) by transposing PyTorch `[d_out, d_in]` -> `[d_in, d_out]`.
pub fn load_linear(
    r: &StReader<'_>,
    prefix: &str,
    d_input: usize,
    d_output: usize,
    has_bias: bool,
    device: &Device,
) -> Result<Linear> {
    let mut linear = LinearConfig::new(d_input, d_output)
        .with_bias(has_bias)
        .init(device);
    let w = r.tensor_2d_transposed(&format!("{prefix}.weight"), [d_output, d_input], device)?;
    linear.weight = Param::from_tensor(w);
    if has_bias {
        let b = r.tensor_1d(&format!("{prefix}.bias"), d_output, device)?;
        linear.bias = Some(Param::from_tensor(b));
    } else {
        linear.bias = None;
    }
    Ok(linear)
}

/// Load a Burn `Embedding` (`[n_embed, d_model]`, no transpose).
pub fn load_embedding(
    r: &StReader<'_>,
    key: &str,
    n_embed: usize,
    d_model: usize,
    device: &Device,
) -> Result<Embedding> {
    let mut emb = EmbeddingConfig::new(n_embed, d_model).init(device);
    let w = r.tensor_2d(key, [n_embed, d_model], device)?;
    emb.weight = Param::from_tensor(w);
    Ok(emb)
}

/// Load a Burn `LayerNorm` with explicit epsilon and affine weight/bias.
pub fn load_layer_norm(
    r: &StReader<'_>,
    prefix: &str,
    d_model: usize,
    eps: f64,
    device: &Device,
) -> Result<LayerNorm> {
    let mut norm = LayerNormConfig::new(d_model)
        .with_epsilon(eps)
        .with_bias(true)
        .init(device);
    norm.gamma = Param::from_tensor(r.tensor_1d(&format!("{prefix}.weight"), d_model, device)?);
    norm.beta = Some(Param::from_tensor(r.tensor_1d(
        &format!("{prefix}.bias"),
        d_model,
        device,
    )?));
    Ok(norm)
}

/// Load a Burn `RmsNorm` with explicit epsilon and scale weight.
pub fn load_rms_norm(
    r: &StReader<'_>,
    prefix: &str,
    d_model: usize,
    eps: f64,
    device: &Device,
) -> Result<RmsNorm> {
    let mut norm = RmsNormConfig::new(d_model).with_epsilon(eps).init(device);
    norm.gamma = Param::from_tensor(r.tensor_1d(&format!("{prefix}.weight"), d_model, device)?);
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
        // High-frequency component (index 0) is strictly larger than low-frequency component.
        assert!(freqs[0] > freqs[31]);
        // Highest freq matches unscaled theta^-0 = 1.0.
        assert!((freqs[0] - 1.0).abs() < 1e-6);
        // Lowest freq is scaled down by factor=32: (1 / 500000^(62/64)) / 32.
        let expected_last = (1.0 / 500_000.0f64.powf(62.0 / 64.0) / 32.0) as f32;
        assert!((freqs[31] - expected_last).abs() < 1e-10);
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
        let layer = CausalTransConv1d { conv, right_pad: 2 };
        let x = Tensor::ones([1, 2, 5], &device);
        let y = layer.forward(x);
        assert_eq!(y.dims(), [1, 3, 10]);
    }
}
