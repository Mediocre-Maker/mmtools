//! Clean-room MIT pure-Rust Slaney mel frontend and Burn `0.22.1` ECAPA-TDNN
//! speaker encoder for `Qwen3-TTS-12Hz-0.6B-Base` (`76` tensors, zero BatchNorm).

use burn::module::Param;
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::PaddingConfig1d;
use burn::tensor::activation::{relu, sigmoid, softmax, tanh};
use burn::tensor::{Device, Tensor, TensorData};

use crate::audio;
use crate::error::{Result, VoiceError};
use crate::package::WeightSource;

pub const MEL_SAMPLE_RATE: u32 = 24_000;
pub const MEL_N_FFT: usize = 1_024;
pub const MEL_WIN_LENGTH: usize = 1_024;
pub const MEL_HOP_LENGTH: usize = 256;
pub const MEL_N_MELS: usize = 128;
pub const MEL_FMIN: f64 = 0.0;
pub const MEL_FMAX: f64 = 12_000.0;
pub const MEL_REFLECT_PAD: usize = 384;
pub const MEL_MAG_EPS: f32 = 1e-9;
pub const MEL_LOG_FLOOR: f32 = 1e-5;

pub const ECAPA_ENC_DIM: usize = 1_024;
pub const ECAPA_CHANNELS: usize = 512;
pub const ECAPA_MFA_CHANNELS: usize = 1_536;
pub const ECAPA_SE_CHANNELS: usize = 128;
pub const ECAPA_ATTN_CHANNELS: usize = 128;
pub const ECAPA_RES2NET_SCALE: usize = 8;
const ASP_EPS: f32 = 1e-12;

fn hz_to_mel_slaney(freq: f64) -> f64 {
    let min_log_hz = 1000.0;
    let f_sp = 200.0 / 3.0;
    if freq < min_log_hz {
        freq / f_sp
    } else {
        let min_log_mel = min_log_hz / f_sp; // 15.0
        let logstep = 6.4_f64.ln() / 27.0;
        min_log_mel + (freq / min_log_hz).ln() / logstep
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    let min_log_hz = 1000.0;
    let f_sp = 200.0 / 3.0;
    let min_log_mel = min_log_hz / f_sp; // 15.0
    if mel < min_log_mel {
        mel * f_sp
    } else {
        let logstep = 6.4_f64.ln() / 27.0;
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    }
}

/// Build a row-major `[n_mels, n_fft / 2 + 1]` Slaney-scale, Slaney-area-normalized
/// triangular mel filterbank matching `librosa` / `transformers.audio_utils`.
pub fn slaney_mel_filterbank(
    sr: u32,
    n_fft: usize,
    n_mels: usize,
    fmin: f64,
    fmax: f64,
) -> Vec<f32> {
    let n_freqs = n_fft / 2 + 1;
    let nyquist = sr as f64 / 2.0;
    let fft_freqs: Vec<f64> = (0..n_freqs)
        .map(|k| nyquist * (k as f64) / ((n_freqs - 1) as f64))
        .collect();

    let mel_min = hz_to_mel_slaney(fmin);
    let mel_max = hz_to_mel_slaney(fmax);
    let mel_freqs: Vec<f64> = (0..(n_mels + 2))
        .map(|i| {
            let m = mel_min + (mel_max - mel_min) * (i as f64) / ((n_mels + 1) as f64);
            mel_to_hz_slaney(m)
        })
        .collect();

    let mut weights = vec![0.0f32; n_mels * n_freqs];
    for i in 0..n_mels {
        let f_l = mel_freqs[i];
        let f_c = mel_freqs[i + 1];
        let f_r = mel_freqs[i + 2];
        let d_lo = f_c - f_l;
        let d_hi = f_r - f_c;
        let enorm = 2.0 / (f_r - f_l);
        let row_off = i * n_freqs;
        for (k, &hz) in fft_freqs.iter().enumerate() {
            let lower = (hz - f_l) / d_lo;
            let upper = (f_r - hz) / d_hi;
            let tri = lower.min(upper).max(0.0);
            weights[row_off + k] = (tri * enorm) as f32;
        }
    }
    weights
}

/// Symmetrically reflect-pad a 1D waveform slice by `pad` samples on both ends
/// (excluding boundary samples, matching `torch.nn.functional.pad(..., mode="reflect")`).
pub fn reflect_pad_signal_1d(samples: &[f32], pad: usize) -> Result<Vec<f32>> {
    if pad == 0 {
        return Ok(samples.to_vec());
    }
    let len = samples.len();
    if len <= pad {
        return Err(VoiceError::Audio(format!(
            "waveform too short ({len} samples) for reflect padding of {pad}"
        )));
    }
    let mut out = Vec::with_capacity(len + pad * 2);
    for i in (1..=pad).rev() {
        out.push(samples[i]);
    }
    out.extend_from_slice(samples);
    for i in 0..pad {
        out.push(samples[len - 2 - i]);
    }
    Ok(out)
}

/// Compute contiguous `[1, 128, T_mel]` log-mel spectrogram matching Qwen3-TTS's
/// ECAPA-TDNN speaker encoder frontend.
pub fn compute_qwen3_mel_spectrogram(wav_24k: &[f32]) -> Result<(Vec<f32>, usize)> {
    let padded = reflect_pad_signal_1d(wav_24k, MEL_REFLECT_PAD)?;
    if padded.len() < MEL_N_FFT {
        return Err(VoiceError::Audio(format!(
            "padded waveform ({}) shorter than n_fft ({MEL_N_FFT})",
            padded.len()
        )));
    }
    let t_mel = (padded.len() - MEL_N_FFT) / MEL_HOP_LENGTH + 1;
    if t_mel <= 4 {
        return Err(VoiceError::Audio(format!(
            "reference audio too short for ECAPA-TDNN reflect padding (t_mel={t_mel}, need > 4)"
        )));
    }
    let n_freqs = MEL_N_FFT / 2 + 1;
    let window: Vec<f32> = audio::hann_window(MEL_WIN_LENGTH)
        .into_iter()
        .map(|w| w as f32)
        .collect();
    let fb = slaney_mel_filterbank(
        MEL_SAMPLE_RATE,
        MEL_N_FFT,
        MEL_N_MELS,
        MEL_FMIN,
        MEL_FMAX,
    );

    let mut out = vec![0.0f32; MEL_N_MELS * t_mel];
    let mut re = vec![0.0f64; MEL_N_FFT];
    let mut im = vec![0.0f64; MEL_N_FFT];
    let mut mag = vec![0.0f32; n_freqs];

    for t in 0..t_mel {
        let start = t * MEL_HOP_LENGTH;
        for i in 0..MEL_N_FFT {
            re[i] = (padded[start + i] * window[i]) as f64;
            im[i] = 0.0;
        }
        audio::fft_radix2_in_place(&mut re, &mut im);
        for k in 0..n_freqs {
            let rf = re[k] as f32;
            let imf = im[k] as f32;
            mag[k] = (rf * rf + imf * imf + MEL_MAG_EPS).sqrt();
        }
        for m in 0..MEL_N_MELS {
            let fb_row = &fb[m * n_freqs..(m + 1) * n_freqs];
            let mut acc = 0.0f32;
            for k in 0..n_freqs {
                acc += fb_row[k] * mag[k];
            }
            out[m * t_mel + t] = acc.max(MEL_LOG_FLOOR).ln();
        }
    }

    Ok((out, t_mel))
}

/// Symmetrically reflect-pad a `[B, C, T]` tensor along dimension 2 (matching PyTorch
/// `padding_mode="reflect"` without requiring native Burn `PaddingMode::Reflect`).
pub fn reflect_pad_1d(x: Tensor<3>, pad: usize) -> Tensor<3> {
    if pad == 0 {
        return x;
    }
    let t = x.dims()[2];
    assert!(
        t > pad,
        "reflect_pad_1d requires sequence length ({t}) > pad ({pad})"
    );
    let mut parts = Vec::with_capacity(pad * 2 + 1);
    for idx in (1..=pad).rev() {
        parts.push(x.clone().narrow(2, idx, 1));
    }
    let right: Vec<Tensor<3>> = (0..pad)
        .map(|i| x.clone().narrow(2, t - 2 - i, 1))
        .collect();
    parts.push(x);
    parts.extend(right);
    Tensor::cat(parts, 2)
}

#[derive(Debug, Clone)]
struct ReflectConv1d {
    conv: Conv1d,
    pad: usize,
    weight_bytes: usize,
}

impl ReflectConv1d {
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        dilation: usize,
        device: &Device,
    ) -> Result<Self> {
        let mut conv = Conv1dConfig::new(in_channels, out_channels, kernel_size)
            .with_stride(1)
            .with_dilation(dilation)
            .with_bias(true)
            .with_padding(PaddingConfig1d::Valid)
            .init(device);
        let w = ws.tensor_3d(
            &format!("{prefix}.weight"),
            [out_channels, in_channels, kernel_size],
            device,
        )?;
        let b = ws.tensor_1d(&format!("{prefix}.bias"), out_channels, device)?;
        conv.weight = Param::from_tensor(w);
        conv.bias = Some(Param::from_tensor(b));
        let pad = ((kernel_size - 1) * dilation) / 2;
        Ok(Self {
            conv,
            pad,
            weight_bytes: out_channels * in_channels * kernel_size * 4,
        })
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let h = reflect_pad_1d(x, self.pad);
        self.conv.forward(h)
    }
}

#[derive(Debug, Clone)]
struct TdnnBlock {
    conv: ReflectConv1d,
}

impl TdnnBlock {
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        dilation: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            conv: ReflectConv1d::load(
                ws,
                &format!("{prefix}.conv"),
                in_channels,
                out_channels,
                kernel_size,
                dilation,
                device,
            )?,
        })
    }

    fn max_buffer_bytes(&self) -> usize {
        self.conv.weight_bytes
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        relu(self.conv.forward(x))
    }
}

#[derive(Debug, Clone)]
struct Res2NetBlock {
    blocks: Vec<TdnnBlock>,
    scale: usize,
    chunk_channels: usize,
}

impl Res2NetBlock {
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        channels: usize,
        scale: usize,
        kernel_size: usize,
        dilation: usize,
        device: &Device,
    ) -> Result<Self> {
        let chunk_channels = channels / scale;
        let mut blocks = Vec::with_capacity(scale - 1);
        for i in 0..(scale - 1) {
            blocks.push(TdnnBlock::load(
                ws,
                &format!("{prefix}.blocks.{i}"),
                chunk_channels,
                chunk_channels,
                kernel_size,
                dilation,
                device,
            )?);
        }
        Ok(Self {
            blocks,
            scale,
            chunk_channels,
        })
    }

    fn max_buffer_bytes(&self) -> usize {
        self.blocks
            .iter()
            .map(TdnnBlock::max_buffer_bytes)
            .max()
            .unwrap_or(0)
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let mut outs = Vec::with_capacity(self.scale);
        let mut prev: Option<Tensor<3>> = None;
        for i in 0..self.scale {
            let part = x.clone().narrow(1, i * self.chunk_channels, self.chunk_channels);
            let out = if i == 0 {
                part
            } else if i == 1 {
                self.blocks[0].forward(part)
            } else {
                let p = prev.take().expect("previous Res2Net branch must exist");
                self.blocks[i - 1].forward(part + p)
            };
            prev = Some(out.clone());
            outs.push(out);
        }
        Tensor::cat(outs, 1)
    }
}

#[derive(Debug, Clone)]
struct SqueezeExcitationBlock {
    conv1: ReflectConv1d,
    conv2: ReflectConv1d,
}

impl SqueezeExcitationBlock {
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        channels: usize,
        se_channels: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            conv1: ReflectConv1d::load(
                ws,
                &format!("{prefix}.conv1"),
                channels,
                se_channels,
                1,
                1,
                device,
            )?,
            conv2: ReflectConv1d::load(
                ws,
                &format!("{prefix}.conv2"),
                se_channels,
                channels,
                1,
                1,
                device,
            )?,
        })
    }

    fn max_buffer_bytes(&self) -> usize {
        self.conv1.weight_bytes.max(self.conv2.weight_bytes)
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let s = x.clone().mean_dim(2);
        let s = relu(self.conv1.forward(s));
        let s = sigmoid(self.conv2.forward(s));
        x * s
    }
}

#[derive(Debug, Clone)]
struct SeRes2NetBlock {
    tdnn1: TdnnBlock,
    res2net: Res2NetBlock,
    tdnn2: TdnnBlock,
    se: SqueezeExcitationBlock,
}

impl SeRes2NetBlock {
    #[allow(clippy::too_many_arguments)]
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        channels: usize,
        scale: usize,
        se_channels: usize,
        kernel_size: usize,
        dilation: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            tdnn1: TdnnBlock::load(
                ws,
                &format!("{prefix}.tdnn1"),
                channels,
                channels,
                1,
                1,
                device,
            )?,
            res2net: Res2NetBlock::load(
                ws,
                &format!("{prefix}.res2net_block"),
                channels,
                scale,
                kernel_size,
                dilation,
                device,
            )?,
            tdnn2: TdnnBlock::load(
                ws,
                &format!("{prefix}.tdnn2"),
                channels,
                channels,
                1,
                1,
                device,
            )?,
            se: SqueezeExcitationBlock::load(
                ws,
                &format!("{prefix}.se_block"),
                channels,
                se_channels,
                device,
            )?,
        })
    }

    fn max_buffer_bytes(&self) -> usize {
        self.tdnn1
            .max_buffer_bytes()
            .max(self.res2net.max_buffer_bytes())
            .max(self.tdnn2.max_buffer_bytes())
            .max(self.se.max_buffer_bytes())
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let h = self.tdnn1.forward(x.clone());
        let h = self.res2net.forward(h);
        let h = self.tdnn2.forward(h);
        let h = self.se.forward(h);
        x + h
    }
}

#[derive(Debug, Clone)]
struct AttentiveStatisticsPooling {
    tdnn: TdnnBlock,
    conv: ReflectConv1d,
}

impl AttentiveStatisticsPooling {
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        channels: usize,
        attention_channels: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            tdnn: TdnnBlock::load(
                ws,
                &format!("{prefix}.tdnn"),
                channels * 3,
                attention_channels,
                1,
                1,
                device,
            )?,
            conv: ReflectConv1d::load(
                ws,
                &format!("{prefix}.conv"),
                attention_channels,
                channels,
                1,
                1,
                device,
            )?,
        })
    }

    fn max_buffer_bytes(&self) -> usize {
        self.tdnn.max_buffer_bytes().max(self.conv.weight_bytes)
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let t = x.dims()[2];
        let mean = x.clone().mean_dim(2);
        let std = (x.clone() - mean.clone())
            .square()
            .mean_dim(2)
            .clamp_min(ASP_EPS)
            .sqrt();
        let ctx = Tensor::cat(
            vec![x.clone(), mean.repeat_dim(2, t), std.repeat_dim(2, t)],
            1,
        );
        // `self.tdnn` applies ReLU before Tanh, matching upstream `TimeDelayNetBlock`.
        let attn = self.conv.forward(tanh(self.tdnn.forward(ctx)));
        let alpha = softmax(attn, 2);
        let w_mean = (alpha.clone() * x.clone()).sum_dim(2);
        let w_std = (alpha * (x - w_mean.clone()).square())
            .sum_dim(2)
            .clamp_min(ASP_EPS)
            .sqrt();
        Tensor::cat(vec![w_mean, w_std], 1)
    }
}

/// Clean-room Burn `0.22.1` ECAPA-TDNN speaker encoder (`76` tensors, raw `1024`-dim output).
#[derive(Debug, Clone)]
pub struct SpeakerEncoder {
    block0: TdnnBlock,
    se_blocks: Vec<SeRes2NetBlock>,
    mfa: TdnnBlock,
    asp: AttentiveStatisticsPooling,
    fc: ReflectConv1d,
    enc_dim: usize,
    max_buffer_bytes: usize,
}

impl SpeakerEncoder {
    pub fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        enc_dim: usize,
        device: &Device,
    ) -> Result<Self> {
        let block0 = TdnnBlock::load(
            ws,
            &format!("{prefix}.blocks.0"),
            MEL_N_MELS,
            ECAPA_CHANNELS,
            5,
            1,
            device,
        )?;
        let mut se_blocks = Vec::with_capacity(3);
        for (i, &dilation) in [2usize, 3, 4].iter().enumerate() {
            se_blocks.push(SeRes2NetBlock::load(
                ws,
                &format!("{prefix}.blocks.{}", i + 1),
                ECAPA_CHANNELS,
                ECAPA_RES2NET_SCALE,
                ECAPA_SE_CHANNELS,
                3,
                dilation,
                device,
            )?);
        }
        let mfa = TdnnBlock::load(
            ws,
            &format!("{prefix}.mfa"),
            ECAPA_MFA_CHANNELS,
            ECAPA_MFA_CHANNELS,
            1,
            1,
            device,
        )?;
        let asp = AttentiveStatisticsPooling::load(
            ws,
            &format!("{prefix}.asp"),
            ECAPA_MFA_CHANNELS,
            ECAPA_ATTN_CHANNELS,
            device,
        )?;
        let fc = ReflectConv1d::load(
            ws,
            &format!("{prefix}.fc"),
            ECAPA_MFA_CHANNELS * 2,
            enc_dim,
            1,
            1,
            device,
        )?;
        let max_buffer_bytes = block0
            .max_buffer_bytes()
            .max(
                se_blocks
                    .iter()
                    .map(SeRes2NetBlock::max_buffer_bytes)
                    .max()
                    .unwrap_or(0),
            )
            .max(mfa.max_buffer_bytes())
            .max(asp.max_buffer_bytes())
            .max(fc.weight_bytes);

        Ok(Self {
            block0,
            se_blocks,
            mfa,
            asp,
            fc,
            enc_dim,
            max_buffer_bytes,
        })
    }

    pub fn enc_dim(&self) -> usize {
        self.enc_dim
    }

    pub fn max_buffer_bytes(&self) -> usize {
        self.max_buffer_bytes
    }

    /// Run ECAPA-TDNN on a `[B, 128, T_mel]` log-mel spectrogram and return raw `[B, enc_dim]`.
    pub fn forward_mel_tensor(&self, mel_1_128_t: Tensor<3>) -> Tensor<2> {
        let b = mel_1_128_t.dims()[0];
        let mut h = self.block0.forward(mel_1_128_t);
        let mut mfa_parts = Vec::with_capacity(self.se_blocks.len());
        for block in &self.se_blocks {
            h = block.forward(h);
            mfa_parts.push(h.clone());
        }
        // Skip blocks[0], concatenate blocks[1..=3] (1536 ch).
        let h_mfa = self.mfa.forward(Tensor::cat(mfa_parts, 1));
        let h_asp = self.asp.forward(h_mfa);
        self.fc.forward(h_asp).reshape([b, self.enc_dim])
    }

    /// Compute Slaney log-mel spectrogram on CPU and extract raw `[1, enc_dim]` x-vector.
    pub fn extract_xvector(
        &self,
        wav_24k: &[f32],
        device: &Device,
    ) -> Result<(Tensor<2>, Vec<f32>, usize)> {
        let (mel_vec, t_mel) = compute_qwen3_mel_spectrogram(wav_24k)?;
        let mel_t = Tensor::<3>::from_data(
            TensorData::new(mel_vec.clone(), [1, MEL_N_MELS, t_mel]),
            device,
        );
        let spk = self.forward_mel_tensor(mel_t);
        Ok((spk, mel_vec, t_mel))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{resolve_device, BackendChoice};

    #[test]
    fn slaney_mel_filterbank_properties() {
        let n_freqs = MEL_N_FFT / 2 + 1;
        let fb = slaney_mel_filterbank(
            MEL_SAMPLE_RATE,
            MEL_N_FFT,
            MEL_N_MELS,
            MEL_FMIN,
            MEL_FMAX,
        );
        assert_eq!(fb.len(), MEL_N_MELS * n_freqs);
        assert!(fb.iter().all(|&v| v.is_finite() && v >= 0.0));

        // Every mel filter band must be non-empty, and Slaney area norm keeps low bands taller.
        let mut peaks = Vec::with_capacity(MEL_N_MELS);
        for m in 0..MEL_N_MELS {
            let row = &fb[m * n_freqs..(m + 1) * n_freqs];
            let peak = row.iter().copied().fold(0.0f32, f32::max);
            assert!(peak > 0.0, "empty mel filter band {m}");
            peaks.push(peak);
        }
        assert!(peaks[0] > peaks[MEL_N_MELS - 1]);
    }

    #[test]
    fn reflect_pad_1d_matches_torch_semantics() {
        let device = resolve_device(BackendChoice::Cpu).unwrap();
        let data = vec![
            1.0f32, 2.0, 3.0, 4.0, 5.0, // ch 0
            10.0, 20.0, 30.0, 40.0, 50.0, // ch 1
        ];
        let x = Tensor::<3>::from_data(TensorData::new(data, [1, 2, 5]), &device);
        let y = reflect_pad_1d(x, 2).to_data().try_to_vec::<f32>().unwrap();
        assert_eq!(
            y,
            vec![
                3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, // ch 0
                30.0, 20.0, 10.0, 20.0, 30.0, 40.0, 50.0, 40.0, 30.0, // ch 1
            ]
        );
        let sig = reflect_pad_signal_1d(&[1.0, 2.0, 3.0, 4.0, 5.0], 2).unwrap();
        assert_eq!(sig, vec![3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0]);
    }

    #[test]
    fn speaker_encoder_mel_and_forward_shape() {
        let device = resolve_device(BackendChoice::Cpu).unwrap();
        let wav: Vec<f32> = (0..4_800)
            .map(|i| (2.0 * std::f64::consts::PI * 220.0 * i as f64 / 24_000.0).sin() as f32 * 0.25)
            .collect();
        let (mel, t_mel) = compute_qwen3_mel_spectrogram(&wav).unwrap();
        assert_eq!(t_mel, (4_800 + 768 - 1_024) / 256 + 1);
        assert_eq!(mel.len(), MEL_N_MELS * t_mel);
        assert!(mel.iter().all(|v| v.is_finite()));

        // Tiny synthetic weight source via zeros/small constants verifying tensor shapes and finiteness.
        let mk_conv = |in_c: usize, out_c: usize, k: usize, dilation: usize| ReflectConv1d {
            conv: Conv1dConfig::new(in_c, out_c, k)
                .with_stride(1)
                .with_dilation(dilation)
                .with_bias(true)
                .with_padding(PaddingConfig1d::Valid)
                .init(&device),
            pad: ((k - 1) * dilation) / 2,
            weight_bytes: out_c * in_c * k * 4,
        };
        let mk_tdnn = |in_c: usize, out_c: usize, k: usize, dilation: usize| TdnnBlock {
            conv: mk_conv(in_c, out_c, k, dilation),
        };
        let mk_se_res = |dilation: usize| SeRes2NetBlock {
            tdnn1: mk_tdnn(ECAPA_CHANNELS, ECAPA_CHANNELS, 1, 1),
            res2net: Res2NetBlock {
                blocks: (0..(ECAPA_RES2NET_SCALE - 1))
                    .map(|_| mk_tdnn(64, 64, 3, dilation))
                    .collect(),
                scale: ECAPA_RES2NET_SCALE,
                chunk_channels: 64,
            },
            tdnn2: mk_tdnn(ECAPA_CHANNELS, ECAPA_CHANNELS, 1, 1),
            se: SqueezeExcitationBlock {
                conv1: mk_conv(ECAPA_CHANNELS, ECAPA_SE_CHANNELS, 1, 1),
                conv2: mk_conv(ECAPA_SE_CHANNELS, ECAPA_CHANNELS, 1, 1),
            },
        };
        let enc = SpeakerEncoder {
            block0: mk_tdnn(MEL_N_MELS, ECAPA_CHANNELS, 5, 1),
            se_blocks: vec![mk_se_res(2), mk_se_res(3), mk_se_res(4)],
            mfa: mk_tdnn(ECAPA_MFA_CHANNELS, ECAPA_MFA_CHANNELS, 1, 1),
            asp: AttentiveStatisticsPooling {
                tdnn: mk_tdnn(ECAPA_MFA_CHANNELS * 3, ECAPA_ATTN_CHANNELS, 1, 1),
                conv: mk_conv(ECAPA_ATTN_CHANNELS, ECAPA_MFA_CHANNELS, 1, 1),
            },
            fc: mk_conv(ECAPA_MFA_CHANNELS * 2, ECAPA_ENC_DIM, 1, 1),
            enc_dim: ECAPA_ENC_DIM,
            max_buffer_bytes: 0,
        };
        let mel_t = Tensor::<3>::from_data(TensorData::new(mel, [1, MEL_N_MELS, t_mel]), &device);
        let out = enc.forward_mel_tensor(mel_t);
        assert_eq!(out.dims(), [1, ECAPA_ENC_DIM]);
        let vals = out.to_data().try_to_vec::<f32>().unwrap();
        assert!(vals.iter().all(|v| v.is_finite()));
    }
}
