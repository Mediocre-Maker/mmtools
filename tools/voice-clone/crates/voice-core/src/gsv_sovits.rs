//! Pure-Rust Burn `0.22.1` implementation of `SoVITS v2ProPlus` (`SynthesizerTrn`, 32 kHz):
//! WeightNorm-folded `WN` / `ResidualCouplingBlock` / HiFi-GAN `Generator`, `MelStyleEncoder(704)`,
//! 4-way split `sv_emb.weight` (`<= 20 MiB` FP32 per part), `RVQ` codebook, `TextEncoder` + `MRTE`,
//! and relative-position self-attention.

use burn::module::Param;
use burn::nn::conv::{Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig};
use burn::nn::{Embedding, LayerNorm, Linear, LinearConfig, PaddingConfig1d};
use burn::tensor::activation::{leaky_relu, mish, prelu, relu, sigmoid, softmax};
use burn::tensor::{Bool, Device, Tensor, TensorData};

use crate::error::{Result, VoiceError};
use crate::gsv_sv::GSV_REF_ENC_BINS;
use crate::nn_layers::{int_tensor_2d, linear_weight_bytes, load_embedding, load_linear};
use crate::package::WeightSource;
use crate::sampling::Xoshiro256StarStar;

const VITS_INTER_CH: usize = 192;
const VITS_HIDDEN_CH: usize = 192;
const VITS_FILTER_CH: usize = 768;
const VITS_GIN_CH: usize = 1024;
const VITS_HEADS: usize = 2;
const VITS_WINDOW_SIZE: usize = 4;
const VITS_SSL_CH: usize = 768;
const VITS_CODEBOOK_SIZE: usize = 1024;
const VITS_PHONE_VOCAB: usize = 732;
const VITS_UPSAMPLE_INIT_CH: usize = 768;
const VITS_UPSAMPLE_RATES: [usize; 5] = [10, 8, 2, 2, 2];
const VITS_UPSAMPLE_KERNELS: [usize; 5] = [20, 16, 8, 2, 2];
const VITS_RESBLOCK_KERNELS: [usize; 3] = [3, 7, 11];
const VITS_RESBLOCK_DILATIONS: [[usize; 3]; 3] = [[1, 3, 5], [1, 3, 5], [1, 3, 5]];
const VITS_LRELU_SLOPE: f64 = 0.1;

/// Optional numerical trace captured during Stage 4 Golden verification.
#[derive(Debug, Clone, Default)]
pub struct GptSovitsStage4Trace {
    pub ge: Vec<f32>,
    pub ge512: Vec<f32>,
    pub vq_decoded_50hz: Vec<f32>,
    pub enc_p_m_p: Vec<f32>,
    pub enc_p_logs_p: Vec<f32>,
    pub flow_z_det: Vec<f32>,
    pub waveform_32k_det: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn load_conv1d(
    ws: &mut dyn WeightSource,
    prefix: &str,
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    padding: usize,
    has_bias: bool,
    device: &Device,
) -> Result<(Conv1d, usize)> {
    let mut conv = Conv1dConfig::new(in_ch, out_ch, kernel)
        .with_stride(stride)
        .with_dilation(dilation)
        .with_padding(PaddingConfig1d::Explicit(padding, padding))
        .with_bias(has_bias)
        .init(device);
    let w = ws.tensor_3d(&format!("{prefix}.weight"), [out_ch, in_ch, kernel], device)?;
    conv.weight = Param::from_tensor(w);
    if has_bias {
        let b = ws.tensor_1d(&format!("{prefix}.bias"), out_ch, device)?;
        conv.bias = Some(Param::from_tensor(b));
    } else {
        conv.bias = None;
    }
    Ok((conv, out_ch * in_ch * kernel * 4))
}

#[allow(clippy::too_many_arguments)]
fn load_conv_transpose1d(
    ws: &mut dyn WeightSource,
    prefix: &str,
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    device: &Device,
) -> Result<(ConvTranspose1d, usize)> {
    let mut conv = ConvTranspose1dConfig::new([in_ch, out_ch], kernel)
        .with_stride(stride)
        .with_padding(padding)
        .with_padding_out(0)
        .with_bias(true)
        .init(device);
    let w = ws.tensor_3d(&format!("{prefix}.weight"), [in_ch, out_ch, kernel], device)?;
    let b = ws.tensor_1d(&format!("{prefix}.bias"), out_ch, device)?;
    conv.weight = Param::from_tensor(w);
    conv.bias = Some(Param::from_tensor(b));
    Ok((conv, in_ch * out_ch * kernel * 4))
}

fn load_vits_layer_norm(
    ws: &mut dyn WeightSource,
    prefix: &str,
    channels: usize,
    device: &Device,
) -> Result<LayerNorm> {
    let mut norm = burn::nn::LayerNormConfig::new(channels)
        .with_epsilon(1e-5)
        .with_bias(true)
        .init(device);
    norm.gamma = Param::from_tensor(ws.tensor_1d(&format!("{prefix}.gamma"), channels, device)?);
    norm.beta = Some(Param::from_tensor(ws.tensor_1d(
        &format!("{prefix}.beta"),
        channels,
        device,
    )?));
    Ok(norm)
}

fn vits_ln_forward(ln: &LayerNorm, x_bct: Tensor<3>) -> Tensor<3> {
    ln.forward(x_bct.swap_dims(1, 2)).swap_dims(1, 2)
}

/// Convert relative attention logits `[B, H, L, 2*L-1]` to absolute `[B, H, L, L]`.
pub fn rel_to_abs(x: Tensor<4>) -> Tensor<4> {
    let [b, h, l, _] = x.dims();
    let device = x.device();
    let x_pad = Tensor::cat(vec![x, Tensor::zeros([b, h, l, 1], &device)], 3);
    let flat = x_pad.reshape([b, h, l * 2 * l]);
    let flat_pad = if l > 1 {
        Tensor::cat(vec![flat, Tensor::zeros([b, h, l - 1], &device)], 2)
    } else {
        flat
    };
    flat_pad
        .reshape([b, h, l + 1, 2 * l - 1])
        .narrow(2, 0, l)
        .narrow(3, l - 1, l)
}

/// Convert absolute attention weights `[B, H, L, L]` to relative `[B, H, L, 2*L-1]`.
pub fn abs_to_rel(x: Tensor<4>) -> Tensor<4> {
    let [b, h, l, _] = x.dims();
    let device = x.device();
    let x_pad = if l > 1 {
        Tensor::cat(vec![x, Tensor::zeros([b, h, l, l - 1], &device)], 3)
    } else {
        x
    };
    let flat = x_pad.reshape([b, h, l * l + l * (l - 1)]);
    let flat_pad = Tensor::cat(vec![Tensor::zeros([b, h, l], &device), flat], 2);
    flat_pad.reshape([b, h, l, 2 * l]).narrow(3, 1, 2 * l - 1)
}

#[derive(Debug, Clone)]
struct VitsMha {
    conv_q: Conv1d,
    conv_k: Conv1d,
    conv_v: Conv1d,
    conv_o: Conv1d,
    emb_rel_k: Option<Tensor<3>>,
    emb_rel_v: Option<Tensor<3>>,
    n_heads: usize,
    k_channels: usize,
    window_size: Option<usize>,
}

impl VitsMha {
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        channels: usize,
        n_heads: usize,
        window_size: Option<usize>,
        device: &Device,
    ) -> Result<Self> {
        let k_channels = channels / n_heads;
        let (conv_q, _) = load_conv1d(ws, &format!("{prefix}.conv_q"), channels, channels, 1, 1, 1, 0, true, device)?;
        let (conv_k, _) = load_conv1d(ws, &format!("{prefix}.conv_k"), channels, channels, 1, 1, 1, 0, true, device)?;
        let (conv_v, _) = load_conv1d(ws, &format!("{prefix}.conv_v"), channels, channels, 1, 1, 1, 0, true, device)?;
        let (conv_o, _) = load_conv1d(ws, &format!("{prefix}.conv_o"), channels, channels, 1, 1, 1, 0, true, device)?;
        let (emb_rel_k, emb_rel_v) = if let Some(w) = window_size {
            let ek = ws.tensor_3d(&format!("{prefix}.emb_rel_k"), [1, w * 2 + 1, k_channels], device)?;
            let ev = ws.tensor_3d(&format!("{prefix}.emb_rel_v"), [1, w * 2 + 1, k_channels], device)?;
            (Some(ek), Some(ev))
        } else {
            (None, None)
        };
        Ok(Self {
            conv_q,
            conv_k,
            conv_v,
            conv_o,
            emb_rel_k,
            emb_rel_v,
            n_heads,
            k_channels,
            window_size,
        })
    }

    fn get_rel_emb(emb: &Tensor<3>, window: usize, length: usize) -> Tensor<3> {
        let device = emb.device();
        let pad_len = length.saturating_sub(window + 1);
        let start = (window + 1).saturating_sub(length);
        let len = 2 * length - 1;
        let padded = if pad_len > 0 {
            let k_ch = emb.dims()[2];
            Tensor::cat(
                vec![
                    Tensor::zeros([1, pad_len, k_ch], &device),
                    emb.clone(),
                    Tensor::zeros([1, pad_len, k_ch], &device),
                ],
                1,
            )
        } else {
            emb.clone()
        };
        padded.narrow(1, start, len)
    }

    fn forward(&self, x: Tensor<3>, c: Tensor<3>) -> Tensor<3> {
        let q = self.conv_q.forward(x);
        let k = self.conv_k.forward(c.clone());
        let v = self.conv_v.forward(c);
        let [b, d, t_s] = k.dims();
        let t_t = q.dims()[2];
        let scale = (self.k_channels as f32).powf(-0.5);

        let qh = q
            .reshape([b, self.n_heads, self.k_channels, t_t])
            .swap_dims(2, 3);
        let kh = k
            .reshape([b, self.n_heads, self.k_channels, t_s])
            .swap_dims(2, 3);
        let vh = v
            .reshape([b, self.n_heads, self.k_channels, t_s])
            .swap_dims(2, 3);

        let mut scores = (qh.clone() * scale).matmul(kh.swap_dims(2, 3));
        if let (Some(w), Some(ek)) = (self.window_size, &self.emb_rel_k) {
            let rel_k = Self::get_rel_emb(ek, w, t_s)
                .unsqueeze_dim::<4>(0)
                .expand([b, self.n_heads, 2 * t_s - 1, self.k_channels]);
            let rel_logits = (qh * scale).matmul(rel_k.swap_dims(2, 3));
            scores = scores + rel_to_abs(rel_logits);
        }
        let p_attn = softmax(scores, 3);
        let mut out = p_attn.clone().matmul(vh);
        if let (Some(w), Some(ev)) = (self.window_size, &self.emb_rel_v) {
            let rel_w = abs_to_rel(p_attn);
            let rel_v = Self::get_rel_emb(ev, w, t_s)
                .unsqueeze_dim::<4>(0)
                .expand([b, self.n_heads, 2 * t_s - 1, self.k_channels]);
            out = out + rel_w.matmul(rel_v);
        }
        let out_bct = out.swap_dims(2, 3).reshape([b, d, t_t]);
        self.conv_o.forward(out_bct)
    }
}

#[derive(Debug, Clone)]
struct VitsFfn {
    conv_1: Conv1d,
    conv_2: Conv1d,
}

impl VitsFfn {
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        hidden: usize,
        filt: usize,
        kernel: usize,
        device: &Device,
    ) -> Result<Self> {
        let pad = (kernel - 1) / 2;
        let (conv_1, _) = load_conv1d(ws, &format!("{prefix}.conv_1"), hidden, filt, kernel, 1, 1, pad, true, device)?;
        let (conv_2, _) = load_conv1d(ws, &format!("{prefix}.conv_2"), filt, hidden, kernel, 1, 1, pad, true, device)?;
        Ok(Self { conv_1, conv_2 })
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.conv_2.forward(relu(self.conv_1.forward(x)))
    }
}

#[derive(Debug, Clone)]
struct VitsEncoder {
    attn_layers: Vec<VitsMha>,
    norm_1: Vec<LayerNorm>,
    ffn_layers: Vec<VitsFfn>,
    norm_2: Vec<LayerNorm>,
}

impl VitsEncoder {
    #[allow(clippy::too_many_arguments)]
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        hidden: usize,
        filt: usize,
        n_heads: usize,
        n_layers: usize,
        kernel: usize,
        device: &Device,
    ) -> Result<Self> {
        let mut attn_layers = Vec::with_capacity(n_layers);
        let mut norm_1 = Vec::with_capacity(n_layers);
        let mut ffn_layers = Vec::with_capacity(n_layers);
        let mut norm_2 = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            attn_layers.push(VitsMha::load(
                ws,
                &format!("{prefix}.attn_layers.{i}"),
                hidden,
                n_heads,
                Some(VITS_WINDOW_SIZE),
                device,
            )?);
            norm_1.push(load_vits_layer_norm(ws, &format!("{prefix}.norm_layers_1.{i}"), hidden, device)?);
            ffn_layers.push(VitsFfn::load(ws, &format!("{prefix}.ffn_layers.{i}"), hidden, filt, kernel, device)?);
            norm_2.push(load_vits_layer_norm(ws, &format!("{prefix}.norm_layers_2.{i}"), hidden, device)?);
        }
        Ok(Self {
            attn_layers,
            norm_1,
            ffn_layers,
            norm_2,
        })
    }

    fn forward(&self, mut x: Tensor<3>) -> Tensor<3> {
        for i in 0..self.attn_layers.len() {
            let a = self.attn_layers[i].forward(x.clone(), x.clone());
            x = vits_ln_forward(&self.norm_1[i], x + a);
            let f = self.ffn_layers[i].forward(x.clone());
            x = vits_ln_forward(&self.norm_2[i], x + f);
        }
        x
    }
}

#[derive(Debug, Clone)]
struct Mrte {
    cross_attn: VitsMha,
    c_pre: Conv1d,
    text_pre: Conv1d,
    c_post: Conv1d,
}

impl Mrte {
    fn load(ws: &mut dyn WeightSource, prefix: &str, device: &Device) -> Result<Self> {
        let (c_pre, _) = load_conv1d(ws, &format!("{prefix}.c_pre"), VITS_HIDDEN_CH, 512, 1, 1, 1, 0, true, device)?;
        let (text_pre, _) = load_conv1d(ws, &format!("{prefix}.text_pre"), VITS_HIDDEN_CH, 512, 1, 1, 1, 0, true, device)?;
        let (c_post, _) = load_conv1d(ws, &format!("{prefix}.c_post"), 512, VITS_HIDDEN_CH, 1, 1, 1, 0, true, device)?;
        let cross_attn = VitsMha::load(ws, &format!("{prefix}.cross_attention"), 512, 4, None, device)?;
        Ok(Self {
            cross_attn,
            c_pre,
            text_pre,
            c_post,
        })
    }

    fn forward(&self, ssl_enc: Tensor<3>, text: Tensor<3>, ge512: Tensor<3>) -> Tensor<3> {
        let se = self.c_pre.forward(ssl_enc);
        let te = self.text_pre.forward(text);
        let x = self.cross_attn.forward(se.clone(), te) + se + ge512;
        self.c_post.forward(x)
    }
}

#[derive(Debug, Clone)]
struct TextEncoder {
    ssl_proj: Conv1d,
    encoder_ssl: VitsEncoder,
    encoder_text: VitsEncoder,
    text_embedding: Embedding,
    mrte: Mrte,
    encoder2: VitsEncoder,
    proj: Conv1d,
}

impl TextEncoder {
    fn load(ws: &mut dyn WeightSource, prefix: &str, device: &Device) -> Result<Self> {
        let (ssl_proj, _) = load_conv1d(ws, &format!("{prefix}.ssl_proj"), VITS_SSL_CH, VITS_HIDDEN_CH, 1, 1, 1, 0, true, device)?;
        let encoder_ssl = VitsEncoder::load(ws, &format!("{prefix}.encoder_ssl"), VITS_HIDDEN_CH, VITS_FILTER_CH, VITS_HEADS, 3, 3, device)?;
        let encoder_text = VitsEncoder::load(ws, &format!("{prefix}.encoder_text"), VITS_HIDDEN_CH, VITS_FILTER_CH, VITS_HEADS, 6, 3, device)?;
        let text_embedding = load_embedding(ws, &format!("{prefix}.text_embedding.weight"), VITS_PHONE_VOCAB, VITS_HIDDEN_CH, device)?;
        let mrte = Mrte::load(ws, &format!("{prefix}.mrte"), device)?;
        let encoder2 = VitsEncoder::load(ws, &format!("{prefix}.encoder2"), VITS_HIDDEN_CH, VITS_FILTER_CH, VITS_HEADS, 3, 3, device)?;
        let (proj, _) = load_conv1d(ws, &format!("{prefix}.proj"), VITS_HIDDEN_CH, VITS_INTER_CH * 2, 1, 1, 1, 0, true, device)?;
        Ok(Self {
            ssl_proj,
            encoder_ssl,
            encoder_text,
            text_embedding,
            mrte,
            encoder2,
            proj,
        })
    }

    fn interpolate_speed(
        raw: Vec<f32>,
        b: usize,
        c: usize,
        t_in: usize,
        speed: f32,
        device: &Device,
    ) -> Tensor<3> {
        let t_out = ((t_in as f32 / speed) as usize + 1).max(1);
        let mut interp = vec![0.0f32; b * c * t_out];
        for ch in 0..c {
            for i in 0..t_out {
                let src = if t_out > 1 && t_in > 1 {
                    ((i as f32 + 0.5) * (t_in as f32 / t_out as f32) - 0.5)
                        .clamp(0.0, (t_in - 1) as f32)
                } else {
                    0.0
                };
                let i0 = src.floor() as usize;
                let i1 = (i0 + 1).min(t_in - 1);
                let f = src - i0 as f32;
                interp[ch * t_out + i] =
                    raw[ch * t_in + i0] * (1.0 - f) + raw[ch * t_in + i1] * f;
            }
        }
        Tensor::from_data(TensorData::new(interp, [b, c, t_out]), device)
    }

    fn forward_pre_proj(
        &self,
        vq_50hz: Tensor<3>,
        target_phone_ids: &[i64],
        ge512: Tensor<3>,
        device: &Device,
    ) -> Tensor<3> {
        let y = self.encoder_ssl.forward(self.ssl_proj.forward(vq_50hz));
        let p_ids = int_tensor_2d(target_phone_ids, [1, target_phone_ids.len()], device);
        let te = self
            .encoder_text
            .forward(self.text_embedding.forward(p_ids).swap_dims(1, 2));
        self.encoder2.forward(self.mrte.forward(y, te, ge512))
    }

    fn forward(
        &self,
        vq_50hz: Tensor<3>,
        target_phone_ids: &[i64],
        ge512: Tensor<3>,
        speed: f32,
        device: &Device,
    ) -> Result<(Tensor<3>, Tensor<3>)> {
        let mut y = self.forward_pre_proj(vq_50hz, target_phone_ids, ge512, device);
        if (speed - 1.0).abs() > 1e-4 {
            let [b, c, t_in] = y.dims();
            let raw = y
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("speed interp: {e:?}")))?;
            y = Self::interpolate_speed(raw, b, c, t_in, speed, device);
        }
        let stats = self.proj.forward(y);
        let m_p = stats.clone().narrow(1, 0, VITS_INTER_CH);
        let logs_p = stats.narrow(1, VITS_INTER_CH, VITS_INTER_CH);
        Ok((m_p, logs_p))
    }

    async fn forward_async(
        &self,
        vq_50hz: Tensor<3>,
        target_phone_ids: &[i64],
        ge512: Tensor<3>,
        speed: f32,
        device: &Device,
    ) -> Result<(Tensor<3>, Tensor<3>)> {
        let mut y = self.forward_pre_proj(vq_50hz, target_phone_ids, ge512, device);
        if (speed - 1.0).abs() > 1e-4 {
            let [b, c, t_in] = y.dims();
            let raw = y
                .into_data_async()
                .await
                .map_err(|e| VoiceError::Safetensors(format!("speed interp async: {e:?}")))?
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("speed interp vec: {e:?}")))?;
            y = Self::interpolate_speed(raw, b, c, t_in, speed, device);
        }
        let stats = self.proj.forward(y);
        let m_p = stats.clone().narrow(1, 0, VITS_INTER_CH);
        let logs_p = stats.narrow(1, VITS_INTER_CH, VITS_INTER_CH);
        Ok((m_p, logs_p))
    }
}

#[derive(Debug, Clone)]
struct WaveNetBlock {
    cond_layer: Conv1d,
    in_layers: Vec<Conv1d>,
    res_skip_layers: Vec<Conv1d>,
    hidden: usize,
}

impl WaveNetBlock {
    fn load(ws: &mut dyn WeightSource, prefix: &str, hidden: usize, n_layers: usize, device: &Device) -> Result<Self> {
        let (cond_layer, _) = load_conv1d(ws, &format!("{prefix}.cond_layer"), VITS_GIN_CH, 2 * hidden * n_layers, 1, 1, 1, 0, true, device)?;
        let mut in_layers = Vec::with_capacity(n_layers);
        let mut res_skip_layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let pad = (5 - 1) / 2; // kernel=5, dilation_rate=1
            let (in_l, _) = load_conv1d(ws, &format!("{prefix}.in_layers.{i}"), hidden, 2 * hidden, 5, 1, 1, pad, true, device)?;
            let rs_ch = if i + 1 < n_layers { 2 * hidden } else { hidden };
            let (rs_l, _) = load_conv1d(ws, &format!("{prefix}.res_skip_layers.{i}"), hidden, rs_ch, 1, 1, 1, 0, true, device)?;
            in_layers.push(in_l);
            res_skip_layers.push(rs_l);
        }
        Ok(Self {
            cond_layer,
            in_layers,
            res_skip_layers,
            hidden,
        })
    }

    fn forward(&self, mut x: Tensor<3>, g: Tensor<3>) -> Tensor<3> {
        let mut out = Tensor::zeros(x.dims(), &x.device());
        let g_all = self.cond_layer.forward(g);
        let hc = self.hidden;
        let n = self.in_layers.len();
        for i in 0..n {
            let x_in = self.in_layers[i].forward(x.clone());
            let g_i = g_all.clone().narrow(1, i * 2 * hc, 2 * hc);
            let in_act = x_in + g_i;
            let acts = in_act.clone().narrow(1, 0, hc).tanh()
                * sigmoid(in_act.narrow(1, hc, hc));
            let res_skip = self.res_skip_layers[i].forward(acts);
            if i + 1 < n {
                x = x + res_skip.clone().narrow(1, 0, hc);
                out = out + res_skip.narrow(1, hc, hc);
            } else {
                out = out + res_skip;
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
struct CouplingLayer {
    pre: Conv1d,
    enc: WaveNetBlock,
    post: Conv1d,
    half_ch: usize,
}

impl CouplingLayer {
    fn load(ws: &mut dyn WeightSource, prefix: &str, device: &Device) -> Result<Self> {
        let half_ch = VITS_INTER_CH / 2;
        let (pre, _) = load_conv1d(ws, &format!("{prefix}.pre"), half_ch, VITS_HIDDEN_CH, 1, 1, 1, 0, true, device)?;
        let enc = WaveNetBlock::load(ws, &format!("{prefix}.enc"), VITS_HIDDEN_CH, 4, device)?;
        let (post, _) = load_conv1d(ws, &format!("{prefix}.post"), VITS_HIDDEN_CH, half_ch, 1, 1, 1, 0, true, device)?;
        Ok(Self {
            pre,
            enc,
            post,
            half_ch,
        })
    }

    fn forward_reverse(&self, x: Tensor<3>, g: Tensor<3>) -> Tensor<3> {
        let x0 = x.clone().narrow(1, 0, self.half_ch);
        let x1 = x.narrow(1, self.half_ch, self.half_ch);
        let m = self.post.forward(self.enc.forward(self.pre.forward(x0.clone()), g));
        Tensor::cat(vec![x0, x1 - m], 1)
    }
}

#[derive(Debug, Clone)]
struct ResBlock1 {
    convs1: Vec<Conv1d>,
    convs2: Vec<Conv1d>,
    max_bytes: usize,
}

impl ResBlock1 {
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        channels: usize,
        kernel: usize,
        dilations: [usize; 3],
        device: &Device,
    ) -> Result<Self> {
        let mut convs1 = Vec::with_capacity(3);
        let mut convs2 = Vec::with_capacity(3);
        let mut max_bytes = 0usize;
        for (i, &d) in dilations.iter().enumerate() {
            let p1 = (kernel * d - d) / 2;
            let p2 = (kernel - 1) / 2;
            let (c1, b1) = load_conv1d(ws, &format!("{prefix}.convs1.{i}"), channels, channels, kernel, 1, d, p1, true, device)?;
            let (c2, b2) = load_conv1d(ws, &format!("{prefix}.convs2.{i}"), channels, channels, kernel, 1, 1, p2, true, device)?;
            max_bytes = max_bytes.max(b1).max(b2);
            convs1.push(c1);
            convs2.push(c2);
        }
        Ok(Self {
            convs1,
            convs2,
            max_bytes,
        })
    }

    fn forward(&self, mut x: Tensor<3>) -> Tensor<3> {
        for (c1, c2) in self.convs1.iter().zip(self.convs2.iter()) {
            let xt = c1.forward(leaky_relu(x.clone(), VITS_LRELU_SLOPE));
            let xt = c2.forward(leaky_relu(xt, VITS_LRELU_SLOPE));
            x = x + xt;
        }
        x
    }
}

#[derive(Debug, Clone)]
struct HifiGanGenerator {
    conv_pre: Conv1d,
    cond: Conv1d,
    ups: Vec<ConvTranspose1d>,
    resblocks: Vec<ResBlock1>,
    conv_post: Conv1d,
    max_bytes: usize,
}

impl HifiGanGenerator {
    fn load(ws: &mut dyn WeightSource, prefix: &str, device: &Device) -> Result<Self> {
        let (conv_pre, mut max_bytes) = load_conv1d(ws, &format!("{prefix}.conv_pre"), VITS_INTER_CH, VITS_UPSAMPLE_INIT_CH, 7, 1, 1, 3, true, device)?;
        let (cond, b_cond) = load_conv1d(ws, &format!("{prefix}.cond"), VITS_GIN_CH, VITS_UPSAMPLE_INIT_CH, 1, 1, 1, 0, true, device)?;
        max_bytes = max_bytes.max(b_cond);

        let mut ups = Vec::with_capacity(VITS_UPSAMPLE_RATES.len());
        let mut resblocks = Vec::with_capacity(VITS_UPSAMPLE_RATES.len() * VITS_RESBLOCK_KERNELS.len());
        for i in 0..VITS_UPSAMPLE_RATES.len() {
            let u = VITS_UPSAMPLE_RATES[i];
            let k = VITS_UPSAMPLE_KERNELS[i];
            let in_c = VITS_UPSAMPLE_INIT_CH >> i;
            let out_c = VITS_UPSAMPLE_INIT_CH >> (i + 1);
            let pad = (k - u) / 2;
            let (up, b_up) = load_conv_transpose1d(ws, &format!("{prefix}.ups.{i}"), in_c, out_c, k, u, pad, device)?;
            max_bytes = max_bytes.max(b_up);
            ups.push(up);
            for j in 0..VITS_RESBLOCK_KERNELS.len() {
                let rb = ResBlock1::load(
                    ws,
                    &format!("{prefix}.resblocks.{}", i * VITS_RESBLOCK_KERNELS.len() + j),
                    out_c,
                    VITS_RESBLOCK_KERNELS[j],
                    VITS_RESBLOCK_DILATIONS[j],
                    device,
                )?;
                max_bytes = max_bytes.max(rb.max_bytes);
                resblocks.push(rb);
            }
        }
        let final_ch = VITS_UPSAMPLE_INIT_CH >> VITS_UPSAMPLE_RATES.len(); // 24
        let (conv_post, b_post) = load_conv1d(ws, &format!("{prefix}.conv_post"), final_ch, 1, 7, 1, 1, 3, false, device)?;
        max_bytes = max_bytes.max(b_post);

        Ok(Self {
            conv_pre,
            cond,
            ups,
            resblocks,
            conv_post,
            max_bytes,
        })
    }

    fn forward(&self, z: Tensor<3>, ge: Tensor<3>) -> Tensor<3> {
        let mut x = self.conv_pre.forward(z) + self.cond.forward(ge);
        let num_k = VITS_RESBLOCK_KERNELS.len();
        for (i, up) in self.ups.iter().enumerate() {
            x = up.forward(leaky_relu(x, VITS_LRELU_SLOPE));
            let mut xs = self.resblocks[i * num_k].forward(x.clone());
            for j in 1..num_k {
                xs = xs + self.resblocks[i * num_k + j].forward(x.clone());
            }
            x = xs / (num_k as f32);
        }
        // PyTorch `F.leaky_relu(x)` uses default slope 0.01 before `conv_post`!
        self.conv_post.forward(leaky_relu(x, 0.01)).tanh()
    }
}

#[derive(Debug, Clone)]
struct MelStyleEncoder {
    sp0: Linear,
    sp3: Linear,
    t0: Conv1d,
    t1: Conv1d,
    w_qs: Linear,
    w_ks: Linear,
    w_vs: Linear,
    slf_fc: Linear,
    fc_out: Linear,
}

impl MelStyleEncoder {
    fn load(ws: &mut dyn WeightSource, prefix: &str, device: &Device) -> Result<Self> {
        let sp0 = load_linear(ws, &format!("{prefix}.spectral.0.fc"), GSV_REF_ENC_BINS, 128, true, device)?;
        let sp3 = load_linear(ws, &format!("{prefix}.spectral.3.fc"), 128, 128, true, device)?;
        let (t0, _) = load_conv1d(ws, &format!("{prefix}.temporal.0.conv1.conv"), 128, 256, 5, 1, 1, 2, true, device)?;
        let (t1, _) = load_conv1d(ws, &format!("{prefix}.temporal.1.conv1.conv"), 128, 256, 5, 1, 1, 2, true, device)?;
        let w_qs = load_linear(ws, &format!("{prefix}.slf_attn.w_qs"), 128, 128, true, device)?;
        let w_ks = load_linear(ws, &format!("{prefix}.slf_attn.w_ks"), 128, 128, true, device)?;
        let w_vs = load_linear(ws, &format!("{prefix}.slf_attn.w_vs"), 128, 128, true, device)?;
        let slf_fc = load_linear(ws, &format!("{prefix}.slf_attn.fc"), 128, 128, true, device)?;
        let fc_out = load_linear(ws, &format!("{prefix}.fc.fc"), 128, VITS_GIN_CH, true, device)?;
        Ok(Self {
            sp0,
            sp3,
            t0,
            t1,
            w_qs,
            w_ks,
            w_vs,
            slf_fc,
            fc_out,
        })
    }

    fn forward(&self, spec_704: Tensor<3>) -> Tensor<3> {
        // [B, 704, T] -> [B, T, 704]
        let h = mish(self.sp0.forward(spec_704.swap_dims(1, 2)));
        let h = mish(self.sp3.forward(h));
        let mut tc = h.swap_dims(1, 2); // [B, 128, T]
        for conv in [&self.t0, &self.t1] {
            let g = conv.forward(tc.clone());
            let x1 = g.clone().narrow(1, 0, 128);
            let x2 = g.narrow(1, 128, 128);
            tc = tc + x1 * sigmoid(x2);
        }
        let xt = tc.swap_dims(1, 2); // [B, T, 128]
        let [b, l, _] = xt.dims();
        // StyleMHA: temperature = sqrt(d_model) = sqrt(128) (NOT sqrt(d_k)!).
        let scale = (128.0f32).powf(-0.5);
        let q = self.w_qs.forward(xt.clone()).reshape([b, l, 2, 64]).swap_dims(1, 2);
        let k = self.w_ks.forward(xt.clone()).reshape([b, l, 2, 64]).swap_dims(1, 2);
        let v = self.w_vs.forward(xt.clone()).reshape([b, l, 2, 64]).swap_dims(1, 2);
        let probs = softmax((q * scale).matmul(k.swap_dims(2, 3)), 3);
        let out = probs.matmul(v).swap_dims(1, 2).reshape([b, l, 128]);
        let xt = self.slf_fc.forward(out) + xt;
        self.fc_out.forward(xt).mean_dim(1).swap_dims(1, 2) // [B, 1024, 1]
    }
}

fn fill_randn_seeded(len: usize, seed: u64) -> Vec<f32> {
    let mut rng = Xoshiro256StarStar::from_seed(seed);
    let mut out = Vec::with_capacity(len);
    let two_pi = 2.0 * std::f64::consts::PI;
    while out.len() < len {
        let u1 = rng.next_f64().max(1e-12);
        let u2 = rng.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        out.push((r * (two_pi * u2).cos()) as f32);
        if out.len() < len {
            out.push((r * (two_pi * u2).sin()) as f32);
        }
    }
    out
}

/// Stage 2a prompt semantic quantizer (`ssl_proj` + 1-codebook RVQ lookup).
///
/// Consumed and dropped immediately after Stage 2a so `CN-HuBERT` + `ssl_proj` never overlap
/// with `T2S` or `SoVITS` in memory; `into_codebook_host()` retains only the `3.00 MiB` codebook.
#[derive(Debug, Clone)]
pub struct GsvPromptQuantizer {
    ssl_proj: Conv1d,
    codebook_embed: Tensor<2>,       // [1024, 768]
    codebook_embed_norm2: Tensor<2>, // [1, 1024]
    codebook_host: Vec<f32>,         // 3.00 MiB F32 carried to Stage 4
    max_bytes: usize,
}

impl GsvPromptQuantizer {
    pub fn load(ws: &mut dyn WeightSource, prefix: &str, device: &Device) -> Result<Self> {
        let (ssl_proj, max_bytes) = load_conv1d(
            ws,
            &format!("{prefix}ssl_proj"),
            VITS_SSL_CH,
            VITS_SSL_CH,
            2,
            2,
            1,
            0,
            true,
            device,
        )?;
        let cb_key = format!("{prefix}quantizer.vq.layers.0._codebook.embed");
        let codebook_host = ws.host_f32_vec(&cb_key, &[VITS_CODEBOOK_SIZE, VITS_SSL_CH])?;
        let cb_bytes = codebook_host.len() * 4;
        let codebook_embed = Tensor::<2>::from_data(
            TensorData::new(codebook_host.clone(), [VITS_CODEBOOK_SIZE, VITS_SSL_CH]),
            device,
        );
        let codebook_embed_norm2 = codebook_embed
            .clone()
            .powf_scalar(2.0)
            .sum_dim(1)
            .reshape([1, VITS_CODEBOOK_SIZE]);
        Ok(Self {
            ssl_proj,
            codebook_embed,
            codebook_embed_norm2,
            codebook_host,
            max_bytes: max_bytes.max(cb_bytes),
        })
    }

    pub fn max_buffer_bytes(&self) -> usize {
        self.max_bytes
    }

    fn neg_dist_indices(&self, hubert_bct: Tensor<3>) -> (Tensor<3>, Tensor<1, burn::tensor::Int>) {
        let ssl = self.ssl_proj.forward(hubert_bct);
        let [_, d, t] = ssl.dims();
        let flat = ssl.clone().swap_dims(1, 2).reshape([t, d]); // [T, 768]
        let x2 = flat.clone().powf_scalar(2.0).sum_dim(1); // [T, 1]
        let dot = flat.matmul(self.codebook_embed.clone().swap_dims(0, 1)) * 2.0; // [T, 1024]
        let neg_dist = dot - x2 - self.codebook_embed_norm2.clone();
        (ssl, neg_dist.argmax(1).reshape([t]))
    }

    pub fn extract_latent(&self, hubert_bct: Tensor<3>) -> Result<(Tensor<3>, Vec<i64>)> {
        let (ssl, argmax_t) = self.neg_dist_indices(hubert_bct);
        let codes = crate::sampling::tensor_data_to_i64_vec(argmax_t.to_data())?;
        Ok((ssl, codes))
    }

    pub async fn extract_latent_codes_async(&self, hubert_bct: Tensor<3>) -> Result<Vec<i64>> {
        let (ssl, argmax_t) = self.neg_dist_indices(hubert_bct);
        drop(ssl);
        let data = argmax_t
            .into_data_async()
            .await
            .map_err(|e| VoiceError::Safetensors(format!("prompt_codes async: {e:?}")))?;
        crate::sampling::tensor_data_to_i64_vec(data)
    }

    /// Consume this quantizer, dropping its GPU tensors and returning the host codebook copy.
    pub fn into_codebook_host(self) -> Vec<f32> {
        self.codebook_host
    }
}

/// Stage 4 `SoVITS v2ProPlus` generator/vocoder (`32 kHz`), excluding Stage 2a `ssl_proj`.
#[derive(Debug, Clone)]
pub struct SoVitsDecoder {
    codebook_embed: Tensor<2>, // [1024, 768]
    ref_enc: MelStyleEncoder,
    sv_emb_parts: Vec<Linear>, // 4 x Linear(5120 -> 1024, bias=false), each 20 MiB FP32
    sv_emb_bias: Tensor<2>,    // [1, 1024]
    prelu_weight: Tensor<1>,   // [1024]
    ge_to512: Linear,
    enc_p: TextEncoder,
    flows: Vec<CouplingLayer>, // 4 layers (reverse order: 3, 2, 1, 0)
    dec: HifiGanGenerator,
    max_bytes: usize,
}

impl SoVitsDecoder {
    /// Load Stage 4 decoder weights, reusing `codebook_host` carried from Stage 2a when available.
    pub fn load_with_codebook(
        ws: &mut dyn WeightSource,
        prefix: &str,
        codebook_host: Option<Vec<f32>>,
        device: &Device,
    ) -> Result<Self> {
        let cb_vec = match codebook_host {
            Some(v) => {
                if v.len() != VITS_CODEBOOK_SIZE * VITS_SSL_CH {
                    return Err(VoiceError::ShapeMismatch {
                        name: format!("{prefix}quantizer.vq.layers.0._codebook.embed"),
                        expected: vec![VITS_CODEBOOK_SIZE, VITS_SSL_CH],
                        actual: vec![v.len()],
                    });
                }
                v
            }
            None => ws.host_f32_vec(
                &format!("{prefix}quantizer.vq.layers.0._codebook.embed"),
                &[VITS_CODEBOOK_SIZE, VITS_SSL_CH],
            )?,
        };
        let mut max_bytes = cb_vec.len() * 4;
        let codebook_embed = Tensor::<2>::from_data(
            TensorData::new(cb_vec, [VITS_CODEBOOK_SIZE, VITS_SSL_CH]),
            device,
        );

        let ref_enc = MelStyleEncoder::load(ws, &format!("{prefix}ref_enc"), device)?;

        let mut sv_emb_parts = Vec::with_capacity(4);
        for i in 0..4 {
            let mut lin = LinearConfig::new(5120, VITS_GIN_CH)
                .with_bias(false)
                .init(device);
            let w = ws.tensor_2d_linear(
                &format!("{prefix}sv_emb.weight.part{i}"),
                [VITS_GIN_CH, 5120],
                device,
            )?;
            lin.weight = Param::from_tensor(w);
            lin.bias = None;
            max_bytes = max_bytes.max(linear_weight_bytes(&lin));
            sv_emb_parts.push(lin);
        }
        let sv_emb_bias = ws
            .tensor_1d(&format!("{prefix}sv_emb.bias"), VITS_GIN_CH, device)?
            .reshape([1, VITS_GIN_CH]);
        let prelu_weight = ws.tensor_1d(&format!("{prefix}prelu.weight"), VITS_GIN_CH, device)?;
        let ge_to512 = load_linear(ws, &format!("{prefix}ge_to512"), VITS_GIN_CH, 512, true, device)?;
        max_bytes = max_bytes.max(linear_weight_bytes(&ge_to512));

        let enc_p = TextEncoder::load(ws, &format!("{prefix}enc_p"), device)?;
        let mut flows = Vec::with_capacity(4);
        for i in 0..4 {
            flows.push(CouplingLayer::load(
                ws,
                &format!("{prefix}flow.flows.{}", i * 2),
                device,
            )?);
        }
        let dec = HifiGanGenerator::load(ws, &format!("{prefix}dec"), device)?;
        max_bytes = max_bytes.max(dec.max_bytes);

        Ok(Self {
            codebook_embed,
            ref_enc,
            sv_emb_parts,
            sv_emb_bias,
            prelu_weight,
            ge_to512,
            enc_p,
            flows,
            dec,
            max_bytes,
        })
    }

    pub fn max_buffer_bytes(&self) -> usize {
        self.max_bytes
    }

    fn compute_ge_and_vq(
        &self,
        pred_codes: &[i64],
        ref_spec_704: Tensor<3>,
        sv_emb: Tensor<2>,
        device: &Device,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        let ge_style = self.ref_enc.forward(ref_spec_704); // [1, 1024, 1]
        let mut sv_proj = self.sv_emb_bias.clone();
        for (i, part) in self.sv_emb_parts.iter().enumerate() {
            let chunk = sv_emb.clone().narrow(1, i * 5120, 5120);
            sv_proj = sv_proj + part.forward(chunk);
        }
        let ge = prelu(
            ge_style + sv_proj.reshape([1, VITS_GIN_CH, 1]),
            self.prelu_weight.clone(),
        );
        let ge512 = self
            .ge_to512
            .forward(ge.clone().swap_dims(1, 2))
            .swap_dims(1, 2);

        let t25 = pred_codes.len();
        let mut doubled = Vec::with_capacity(t25 * 2);
        for &c in pred_codes {
            let clamped = c.clamp(0, (VITS_CODEBOOK_SIZE - 1) as i64);
            doubled.push(clamped);
            doubled.push(clamped);
        }
        let idx_t = int_tensor_2d(&doubled, [1, t25 * 2], device).reshape([t25 * 2]);
        let vq_50hz = self
            .codebook_embed
            .clone()
            .select(0, idx_t)
            .reshape([1, t25 * 2, VITS_SSL_CH])
            .swap_dims(1, 2); // [1, 768, 2*T25]
        (ge, ge512, vq_50hz)
    }

    fn run_flow_and_vocoder(
        &self,
        m_p: Tensor<3>,
        logs_p: Tensor<3>,
        ge: Tensor<3>,
        noise_scale: f32,
        seed: u64,
        device: &Device,
    ) -> Tensor<3> {
        let z_p = if noise_scale == 0.0 {
            m_p
        } else {
            let dims = m_p.dims();
            let noise_vec = fill_randn_seeded(dims[0] * dims[1] * dims[2], seed);
            let noise = Tensor::<3>::from_data(TensorData::new(noise_vec, dims), device);
            m_p + noise * logs_p.exp() * noise_scale
        };

        let mut z = z_p;
        for layer in self.flows.iter().rev() {
            z = z.flip([1]);
            z = layer.forward_reverse(z, ge.clone());
        }
        self.dec.forward(z, ge)
    }

    /// Decode `25 Hz` semantic codes + target phoneme IDs + reference conditioning -> `32 kHz` waveform.
    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        &self,
        pred_codes: &[i64],
        target_phone_ids: &[i64],
        ref_spec_704: Tensor<3>,
        sv_emb: Tensor<2>,
        noise_scale: f32,
        speed: f32,
        seed: u64,
        device: &Device,
        mut trace: Option<&mut GptSovitsStage4Trace>,
    ) -> Result<Vec<f32>> {
        let (ge, ge512, vq_50hz) = self.compute_ge_and_vq(pred_codes, ref_spec_704, sv_emb, device);

        if let Some(tr) = trace.as_deref_mut() {
            tr.ge = ge
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("ge readout: {e:?}")))?;
            tr.ge512 = ge512
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("ge512 readout: {e:?}")))?;
            tr.vq_decoded_50hz = vq_50hz
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("vq_50hz readout: {e:?}")))?;
        }

        let (m_p, logs_p) = self
            .enc_p
            .forward(vq_50hz, target_phone_ids, ge512, speed, device)?;

        if let Some(tr) = trace.as_deref_mut() {
            tr.enc_p_m_p = m_p
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("m_p readout: {e:?}")))?;
            tr.enc_p_logs_p = logs_p
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("logs_p readout: {e:?}")))?;
        }

        let z_p = if noise_scale == 0.0 {
            m_p
        } else {
            let dims = m_p.dims();
            let noise_vec = fill_randn_seeded(dims[0] * dims[1] * dims[2], seed);
            let noise = Tensor::<3>::from_data(TensorData::new(noise_vec, dims), device);
            m_p + noise * logs_p.exp() * noise_scale
        };

        let mut z = z_p;
        for layer in self.flows.iter().rev() {
            z = z.flip([1]);
            z = layer.forward_reverse(z, ge.clone());
        }

        if let Some(tr) = trace.as_deref_mut() {
            tr.flow_z_det = z
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("flow_z readout: {e:?}")))?;
        }

        let wav = self
            .dec
            .forward(z, ge)
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| VoiceError::Safetensors(format!("wav_32k readout: {e:?}")))?;
        if let Some(tr) = trace {
            tr.waveform_32k_det = wav.clone();
        }
        Ok(wav)
    }

    /// Async WebGPU-safe `32 kHz` waveform decoding using `into_data_async().await`.
    #[allow(clippy::too_many_arguments)]
    pub async fn decode_async(
        &self,
        pred_codes: &[i64],
        target_phone_ids: &[i64],
        ref_spec_704: Tensor<3>,
        sv_emb: Tensor<2>,
        noise_scale: f32,
        speed: f32,
        seed: u64,
        device: &Device,
    ) -> Result<Vec<f32>> {
        let (ge, ge512, vq_50hz) = self.compute_ge_and_vq(pred_codes, ref_spec_704, sv_emb, device);
        let (m_p, logs_p) = self
            .enc_p
            .forward_async(vq_50hz, target_phone_ids, ge512, speed, device)
            .await?;
        let wav_t = self.run_flow_and_vocoder(m_p, logs_p, ge, noise_scale, seed, device);
        wav_t
            .into_data_async()
            .await
            .map_err(|e| VoiceError::Safetensors(format!("wav_32k async readout: {e:?}")))?
            .try_to_vec::<f32>()
            .map_err(|e| VoiceError::Safetensors(format!("wav_32k async vec: {e:?}")))
    }

    /// Async WebGPU-safe `32 kHz` decode taking host slices directly (keeps callers free of `burn`).
    #[allow(clippy::too_many_arguments)]
    pub async fn decode_from_host_async(
        &self,
        pred_codes: &[i64],
        target_phone_ids: &[i64],
        spec_704: Vec<f32>,
        n_spec: usize,
        sv_emb: Vec<f32>,
        noise_scale: f32,
        speed: f32,
        seed: u64,
        device: &Device,
    ) -> Result<Vec<f32>> {
        let ref_spec_t =
            Tensor::<3>::from_data(TensorData::new(spec_704, [1, 704, n_spec]), device);
        let sv_len = sv_emb.len();
        let sv_t = Tensor::<2>::from_data(TensorData::new(sv_emb, [1, sv_len]), device);
        self.decode_async(
            pred_codes,
            target_phone_ids,
            ref_spec_t,
            sv_t,
            noise_scale,
            speed,
            seed,
            device,
        )
        .await
    }
}

/// Pure-Rust Burn `0.22.1` WeightNorm-folded `SoVITS v2ProPlus` generator/vocoder (`32 kHz`).
#[derive(Debug, Clone)]
pub struct SoVitsV2ProPlus {
    quantizer: GsvPromptQuantizer,
    decoder: SoVitsDecoder,
}

impl SoVitsV2ProPlus {
    /// Load folded `SoVITS v2ProPlus` weights from `ws` using `prefix` (`""` or `"sovits."`).
    pub fn load(ws: &mut dyn WeightSource, prefix: &str, device: &Device) -> Result<Self> {
        let quantizer = GsvPromptQuantizer::load(ws, prefix, device)?;
        let codebook_copy = quantizer.codebook_host.clone();
        let decoder = SoVitsDecoder::load_with_codebook(ws, prefix, Some(codebook_copy), device)?;
        Ok(Self { quantizer, decoder })
    }

    pub fn max_buffer_bytes(&self) -> usize {
        self.quantizer
            .max_buffer_bytes()
            .max(self.decoder.max_buffer_bytes())
    }

    /// Downsample `[1, 768, T_50hz]` -> `([1, 768, T_25hz], prompt_codes)` via `ssl_proj` + RVQ argmin.
    pub fn extract_latent(&self, hubert_bct: Tensor<3>) -> Result<(Tensor<3>, Vec<i64>)> {
        self.quantizer.extract_latent(hubert_bct)
    }

    /// Decode `25 Hz` semantic codes + target phoneme IDs + reference conditioning -> `32 kHz` waveform.
    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        &self,
        pred_codes: &[i64],
        target_phone_ids: &[i64],
        ref_spec_704: Tensor<3>,
        sv_emb: Tensor<2>,
        noise_scale: f32,
        speed: f32,
        seed: u64,
        device: &Device,
        trace: Option<&mut GptSovitsStage4Trace>,
    ) -> Result<Vec<f32>> {
        self.decoder.decode(
            pred_codes,
            target_phone_ids,
            ref_spec_704,
            sv_emb,
            noise_scale,
            speed,
            seed,
            device,
            trace,
        )
    }
}

#[allow(dead_code)]
fn _assert_bool_used(_: &Tensor<1, Bool>) {}
