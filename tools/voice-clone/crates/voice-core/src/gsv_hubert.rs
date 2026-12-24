//! Pure-Rust Burn `0.22.1` implementation of `TencentGameMate/chinese-hubert-base`
//! (16 kHz SSL feature extractor + weight-norm-folded positional conv + 12-layer Post-LN encoder).

use burn::module::Param;
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{LayerNorm, Linear, PaddingConfig1d};
use burn::tensor::activation::{gelu, softmax};
use burn::tensor::{Device, Tensor};

use crate::error::Result;
use crate::nn_layers::{linear_weight_bytes, load_layer_norm, load_linear};
use crate::package::WeightSource;

const HUBERT_CONV_KERNELS: [usize; 7] = [10, 3, 3, 3, 3, 2, 2];
const HUBERT_CONV_STRIDES: [usize; 7] = [5, 2, 2, 2, 2, 2, 2];
const HUBERT_HIDDEN_SIZE: usize = 768;
const HUBERT_CONV_CHANNELS: usize = 512;
const HUBERT_INTERMEDIATE_SIZE: usize = 3072;
const HUBERT_NUM_HEADS: usize = 12;
const HUBERT_HEAD_DIM: usize = HUBERT_HIDDEN_SIZE / HUBERT_NUM_HEADS;
const HUBERT_NUM_LAYERS: usize = 12;
const HUBERT_POS_KERNEL: usize = 128;
const HUBERT_POS_GROUPS: usize = 16;
const HUBERT_NORM_EPS: f64 = 1e-5;

#[derive(Debug, Clone)]
struct GroupNorm1dAffine {
    weight: Tensor<3>, // [1, C, 1]
    bias: Tensor<3>,   // [1, C, 1]
    eps: f64,
}

impl GroupNorm1dAffine {
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        channels: usize,
        eps: f64,
        device: &Device,
    ) -> Result<Self> {
        let w = ws
            .tensor_1d(&format!("{prefix}.weight"), channels, device)?
            .reshape([1, channels, 1]);
        let b = ws
            .tensor_1d(&format!("{prefix}.bias"), channels, device)?
            .reshape([1, channels, 1]);
        Ok(Self {
            weight: w,
            bias: b,
            eps,
        })
    }

    /// `GroupNorm(num_groups = C, num_channels = C)` over `[B, C, T]` (biased variance over `T`).
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let mean = x.clone().mean_dim(2);
        let centered = x - mean;
        let var = centered.clone().powf_scalar(2.0).mean_dim(2);
        let norm = centered / (var + self.eps).sqrt();
        norm * self.weight.clone() + self.bias.clone()
    }
}

#[derive(Debug, Clone)]
struct HubertConvLayer {
    conv: Conv1d,
    norm: Option<GroupNorm1dAffine>,
    max_bytes: usize,
}

impl HubertConvLayer {
    #[allow(clippy::too_many_arguments)]
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        in_ch: usize,
        out_ch: usize,
        kernel: usize,
        stride: usize,
        with_group_norm: bool,
        device: &Device,
    ) -> Result<Self> {
        let mut conv = Conv1dConfig::new(in_ch, out_ch, kernel)
            .with_stride(stride)
            .with_bias(false)
            .with_padding(PaddingConfig1d::Valid)
            .init(device);
        let w = ws.tensor_3d(&format!("{prefix}.conv.weight"), [out_ch, in_ch, kernel], device)?;
        let max_bytes = out_ch * in_ch * kernel * 4;
        conv.weight = Param::from_tensor(w);
        conv.bias = None;

        let norm = if with_group_norm {
            Some(GroupNorm1dAffine::load(
                ws,
                &format!("{prefix}.layer_norm"),
                out_ch,
                HUBERT_NORM_EPS,
                device,
            )?)
        } else {
            None
        };
        Ok(Self {
            conv,
            norm,
            max_bytes,
        })
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let h = self.conv.forward(x);
        let h = match &self.norm {
            Some(gn) => gn.forward(h),
            None => h,
        };
        gelu(h)
    }
}

#[derive(Debug, Clone)]
struct HubertEncoderLayer {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    layer_norm: LayerNorm,
    intermediate_dense: Linear,
    output_dense: Linear,
    final_layer_norm: LayerNorm,
}

impl HubertEncoderLayer {
    fn load(ws: &mut dyn WeightSource, prefix: &str, device: &Device) -> Result<Self> {
        Ok(Self {
            q_proj: load_linear(
                ws,
                &format!("{prefix}.attention.q_proj"),
                HUBERT_HIDDEN_SIZE,
                HUBERT_HIDDEN_SIZE,
                true,
                device,
            )?,
            k_proj: load_linear(
                ws,
                &format!("{prefix}.attention.k_proj"),
                HUBERT_HIDDEN_SIZE,
                HUBERT_HIDDEN_SIZE,
                true,
                device,
            )?,
            v_proj: load_linear(
                ws,
                &format!("{prefix}.attention.v_proj"),
                HUBERT_HIDDEN_SIZE,
                HUBERT_HIDDEN_SIZE,
                true,
                device,
            )?,
            out_proj: load_linear(
                ws,
                &format!("{prefix}.attention.out_proj"),
                HUBERT_HIDDEN_SIZE,
                HUBERT_HIDDEN_SIZE,
                true,
                device,
            )?,
            layer_norm: load_layer_norm(
                ws,
                &format!("{prefix}.layer_norm"),
                HUBERT_HIDDEN_SIZE,
                HUBERT_NORM_EPS,
                device,
            )?,
            intermediate_dense: load_linear(
                ws,
                &format!("{prefix}.feed_forward.intermediate_dense"),
                HUBERT_HIDDEN_SIZE,
                HUBERT_INTERMEDIATE_SIZE,
                true,
                device,
            )?,
            output_dense: load_linear(
                ws,
                &format!("{prefix}.feed_forward.output_dense"),
                HUBERT_INTERMEDIATE_SIZE,
                HUBERT_HIDDEN_SIZE,
                true,
                device,
            )?,
            final_layer_norm: load_layer_norm(
                ws,
                &format!("{prefix}.final_layer_norm"),
                HUBERT_HIDDEN_SIZE,
                HUBERT_NORM_EPS,
                device,
            )?,
        })
    }

    fn max_buffer_bytes(&self) -> usize {
        linear_weight_bytes(&self.q_proj)
            .max(linear_weight_bytes(&self.k_proj))
            .max(linear_weight_bytes(&self.v_proj))
            .max(linear_weight_bytes(&self.out_proj))
            .max(linear_weight_bytes(&self.intermediate_dense))
            .max(linear_weight_bytes(&self.output_dense))
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, t, _] = x.dims();
        let scale = (HUBERT_HEAD_DIM as f32).powf(-0.5);

        let q = self
            .q_proj
            .forward(x.clone())
            .reshape([b, t, HUBERT_NUM_HEADS, HUBERT_HEAD_DIM])
            .swap_dims(1, 2);
        let k = self
            .k_proj
            .forward(x.clone())
            .reshape([b, t, HUBERT_NUM_HEADS, HUBERT_HEAD_DIM])
            .swap_dims(1, 2);
        let v = self
            .v_proj
            .forward(x.clone())
            .reshape([b, t, HUBERT_NUM_HEADS, HUBERT_HEAD_DIM])
            .swap_dims(1, 2);

        let scores = (q * scale).matmul(k.swap_dims(2, 3));
        let probs = softmax(scores, 3);
        let attn = probs
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([b, t, HUBERT_HIDDEN_SIZE]);
        let h = self.layer_norm.forward(x + self.out_proj.forward(attn));
        let ffn = self
            .output_dense
            .forward(gelu(self.intermediate_dense.forward(h.clone())));
        self.final_layer_norm.forward(h + ffn)
    }
}

/// Pre-folded `chinese-hubert-base` SSL feature extractor.
#[derive(Debug, Clone)]
pub struct CnHubert {
    conv_layers: Vec<HubertConvLayer>,
    proj_norm: LayerNorm,
    proj_linear: Linear,
    pos_conv: Conv1d,
    pos_conv_bytes: usize,
    encoder_norm: LayerNorm,
    layers: Vec<HubertEncoderLayer>,
}

impl CnHubert {
    /// Load `CN-HuBERT` weights from `ws` using `prefix` (`""` for standalone file or `"cnhubert."`).
    pub fn load(ws: &mut dyn WeightSource, prefix: &str, device: &Device) -> Result<Self> {
        let mut conv_layers = Vec::with_capacity(7);
        for i in 0..7 {
            let in_ch = if i == 0 { 1 } else { HUBERT_CONV_CHANNELS };
            conv_layers.push(HubertConvLayer::load(
                ws,
                &format!("{prefix}feature_extractor.conv_layers.{i}"),
                in_ch,
                HUBERT_CONV_CHANNELS,
                HUBERT_CONV_KERNELS[i],
                HUBERT_CONV_STRIDES[i],
                i == 0,
                device,
            )?);
        }

        let proj_norm = load_layer_norm(
            ws,
            &format!("{prefix}feature_projection.layer_norm"),
            HUBERT_CONV_CHANNELS,
            HUBERT_NORM_EPS,
            device,
        )?;
        let proj_linear = load_linear(
            ws,
            &format!("{prefix}feature_projection.projection"),
            HUBERT_CONV_CHANNELS,
            HUBERT_HIDDEN_SIZE,
            true,
            device,
        )?;

        let pad = HUBERT_POS_KERNEL / 2;
        let mut pos_conv = Conv1dConfig::new(HUBERT_HIDDEN_SIZE, HUBERT_HIDDEN_SIZE, HUBERT_POS_KERNEL)
            .with_stride(1)
            .with_groups(HUBERT_POS_GROUPS)
            .with_bias(true)
            .with_padding(PaddingConfig1d::Explicit(pad, pad))
            .init(device);
        let pos_w = ws.tensor_3d(
            &format!("{prefix}encoder.pos_conv_embed.conv.weight"),
            [
                HUBERT_HIDDEN_SIZE,
                HUBERT_HIDDEN_SIZE / HUBERT_POS_GROUPS,
                HUBERT_POS_KERNEL,
            ],
            device,
        )?;
        let pos_b = ws.tensor_1d(
            &format!("{prefix}encoder.pos_conv_embed.conv.bias"),
            HUBERT_HIDDEN_SIZE,
            device,
        )?;
        let pos_conv_bytes =
            HUBERT_HIDDEN_SIZE * (HUBERT_HIDDEN_SIZE / HUBERT_POS_GROUPS) * HUBERT_POS_KERNEL * 4;
        pos_conv.weight = Param::from_tensor(pos_w);
        pos_conv.bias = Some(Param::from_tensor(pos_b));

        let encoder_norm = load_layer_norm(
            ws,
            &format!("{prefix}encoder.layer_norm"),
            HUBERT_HIDDEN_SIZE,
            HUBERT_NORM_EPS,
            device,
        )?;

        let mut layers = Vec::with_capacity(HUBERT_NUM_LAYERS);
        for i in 0..HUBERT_NUM_LAYERS {
            layers.push(HubertEncoderLayer::load(
                ws,
                &format!("{prefix}encoder.layers.{i}"),
                device,
            )?);
        }

        Ok(Self {
            conv_layers,
            proj_norm,
            proj_linear,
            pos_conv,
            pos_conv_bytes,
            encoder_norm,
            layers,
        })
    }

    pub fn max_buffer_bytes(&self) -> usize {
        let mut max_b = self.pos_conv_bytes.max(linear_weight_bytes(&self.proj_linear));
        for c in &self.conv_layers {
            max_b = max_b.max(c.max_bytes);
        }
        for l in &self.layers {
            max_b = max_b.max(l.max_buffer_bytes());
        }
        max_b
    }

    /// Encode raw 16 kHz waveform (with 9,600 trailing zeros) into `[1, 768, T_50hz]`.
    pub fn forward_waveform(&self, wav_16k_padded: &[f32], device: &Device) -> Tensor<3> {
        let len = wav_16k_padded.len();
        let x = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(wav_16k_padded.to_vec(), [1, 1, len]),
            device,
        );
        self.forward(x)
    }

    /// Forward `[B, 1, L]` -> `[B, 768, T_50hz]` (`last_hidden_state.transpose(1, 2)`).
    pub fn forward(&self, wav_b1l: Tensor<3>) -> Tensor<3> {
        let mut h = wav_b1l;
        for layer in &self.conv_layers {
            h = layer.forward(h);
        }
        // [B, 512, T] -> [B, T, 512] -> [B, T, 768]
        let mut x = self.proj_linear.forward(self.proj_norm.forward(h.swap_dims(1, 2)));
        let t = x.dims()[1];
        // HubertPositionalConvEmbedding: same-pad drops 1 trailing frame for even kernel 128.
        let pos = gelu(self.pos_conv.forward(x.clone().swap_dims(1, 2)).narrow(2, 0, t))
            .swap_dims(1, 2);
        x = self.encoder_norm.forward(x + pos);
        for layer in &self.layers {
            x = layer.forward(x);
        }
        x.swap_dims(1, 2)
    }
}
