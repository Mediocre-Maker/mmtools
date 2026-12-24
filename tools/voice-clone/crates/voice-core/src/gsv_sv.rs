//! Pure-Rust Kaldi 80-bin Povey fbank, 32 kHz linear spectrogram, and
//! BN2d-folded Burn `0.22.1` `ERes2NetV2` speaker verification encoder (`forward3`).

use std::f64::consts::PI;

use burn::module::Param;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::PaddingConfig2d;
use burn::tensor::activation::{relu, silu};
use burn::tensor::{Device, Tensor, TensorData};

use crate::audio::fft_radix2_in_place;
use crate::error::{Result, VoiceError};
use crate::package::WeightSource;

/// Number of Kaldi mel bins expected by `ERes2NetV2`.
pub const GSV_FBANK_BINS: usize = 80;

/// Linear STFT parameters for `SoVITS v2ProPlus` reference spectrogram (32 kHz).
pub const GSV_SPEC_N_FFT: usize = 2048;
pub const GSV_SPEC_HOP: usize = 640;
pub const GSV_SPEC_BINS: usize = GSV_SPEC_N_FFT / 2 + 1; // 1025
pub const GSV_REF_ENC_BINS: usize = 704;

/// Build Kaldi triangular mel filterbank `[80, 257]` for `16 kHz`, `512`-pt FFT (`20..8000 Hz`).
pub fn kaldi_mel_filterbank_80() -> Vec<Vec<(usize, f64)>> {
    let num_bins = GSV_FBANK_BINS;
    let fft_padded = 512usize;
    let num_fft_bins = fft_padded / 2; // 256 (bin 256 / Nyquist is padded 0)
    let sample_freq = 16_000.0f64;
    let low_freq = 20.0f64;
    let hi_freq = 0.5 * sample_freq;
    let fft_bin_width = sample_freq / fft_padded as f64;
    let mel_low = 1127.0 * (1.0 + low_freq / 700.0).ln();
    let mel_high = 1127.0 * (1.0 + hi_freq / 700.0).ln();
    let mel_delta = (mel_high - mel_low) / (num_bins + 1) as f64;

    let mut freqs_mel = Vec::with_capacity(num_fft_bins);
    for k in 0..num_fft_bins {
        let hz = fft_bin_width * k as f64;
        freqs_mel.push(1127.0 * (hz / 700.0).ln_1p());
    }

    let mut filters = Vec::with_capacity(num_bins);
    for b in 0..num_bins {
        let left = mel_low + (b as f64) * mel_delta;
        let center = mel_low + ((b + 1) as f64) * mel_delta;
        let right = mel_low + ((b + 2) as f64) * mel_delta;
        let mut row = Vec::new();
        for (k, &m) in freqs_mel.iter().enumerate() {
            let up = (m - left) / (center - left);
            let down = (right - m) / (right - center);
            let w = up.min(down).max(0.0);
            if w > 0.0 {
                row.push((k, w));
            }
        }
        filters.push(row);
    }
    filters
}

/// Exact pure-Rust equivalent of `gpt_sovits_baseline.py:kaldi_fbank_80` (`dither=0`).
/// Returns flattened row-major `[num_frames, 80]` and `num_frames`.
pub fn compute_kaldi_fbank_80(wav_16k: &[f32]) -> Result<(Vec<f32>, usize)> {
    let win_size = 400usize; // 25 ms @ 16 kHz
    let win_shift = 160usize; // 10 ms @ 16 kHz
    let fft_size = 512usize;
    let preemph = 0.97f64;
    if wav_16k.len() < win_size {
        return Err(VoiceError::Audio(format!(
            "16 kHz reference clip too short for Kaldi fbank ({} < {win_size})",
            wav_16k.len()
        )));
    }
    let num_frames = 1 + (wav_16k.len() - win_size) / win_shift;

    // Symmetric (`periodic=False`) Hann window raised to 0.85 (Povey window).
    let mut povey = [0.0f64; 400];
    for (j, slot) in povey.iter_mut().enumerate() {
        let hann = 0.5 - 0.5 * (2.0 * PI * j as f64 / (win_size - 1) as f64).cos();
        *slot = hann.max(0.0).powf(0.85);
    }
    let filters = kaldi_mel_filterbank_80();
    let eps = f32::EPSILON as f64;

    let mut out = vec![0.0f32; num_frames * GSV_FBANK_BINS];
    let mut frame = [0.0f64; 400];
    let mut re = vec![0.0f64; fft_size];
    let mut im = vec![0.0f64; fft_size];
    let mut power = [0.0f64; 257];

    for m in 0..num_frames {
        let start = m * win_shift;
        let mut mean = 0.0f64;
        for j in 0..win_size {
            let v = wav_16k[start + j] as f64;
            frame[j] = v;
            mean += v;
        }
        mean /= win_size as f64;
        for v in &mut frame {
            *v -= mean;
        }

        // Replicate-edge preemphasis followed by Povey window and zero-pad to 512.
        re[0] = (frame[0] - preemph * frame[0]) * povey[0];
        im[0] = 0.0;
        for j in 1..win_size {
            re[j] = (frame[j] - preemph * frame[j - 1]) * povey[j];
            im[j] = 0.0;
        }
        for j in win_size..fft_size {
            re[j] = 0.0;
            im[j] = 0.0;
        }

        fft_radix2_in_place(&mut re, &mut im);
        for k in 0..257 {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }

        let row_off = m * GSV_FBANK_BINS;
        for (b, row) in filters.iter().enumerate() {
            let mut e = 0.0f64;
            for &(k, w) in row {
                e += power[k] * w;
            }
            out[row_off + b] = e.max(eps).ln() as f32;
        }
    }
    Ok((out, num_frames))
}

/// Pure-Rust linear STFT magnitude matching `spectrogram_torch` (`32 kHz, n_fft=2048, hop=640`).
/// Returns flattened row-major `[1025, num_frames]` and `num_frames`.
pub fn compute_linear_spectrogram_32k(wav_32k: &[f32]) -> Result<(Vec<f32>, usize)> {
    let n = wav_32k.len();
    let pad = (GSV_SPEC_N_FFT - GSV_SPEC_HOP) / 2; // 704
    if n <= pad {
        return Err(VoiceError::Audio(format!(
            "32 kHz reference clip too short for reflect-padded STFT ({n} <= {pad})"
        )));
    }
    let padded_len = n + 2 * pad;
    let mut padded = Vec::with_capacity(padded_len);
    for i in (1..=pad).rev() {
        padded.push(wav_32k[i] as f64);
    }
    for &v in wav_32k {
        padded.push(v as f64);
    }
    for i in 0..pad {
        padded.push(wav_32k[n - 2 - i] as f64);
    }

    let num_frames = 1 + (padded_len - GSV_SPEC_N_FFT) / GSV_SPEC_HOP;
    let mut window = vec![0.0f64; GSV_SPEC_N_FFT];
    for (j, slot) in window.iter_mut().enumerate() {
        *slot = 0.5 - 0.5 * (2.0 * PI * j as f64 / GSV_SPEC_N_FFT as f64).cos();
    }

    let mut out = vec![0.0f32; GSV_SPEC_BINS * num_frames];
    let mut re = vec![0.0f64; GSV_SPEC_N_FFT];
    let mut im = vec![0.0f64; GSV_SPEC_N_FFT];

    for t in 0..num_frames {
        let start = t * GSV_SPEC_HOP;
        for j in 0..GSV_SPEC_N_FFT {
            re[j] = padded[start + j] * window[j];
            im[j] = 0.0;
        }
        fft_radix2_in_place(&mut re, &mut im);
        for k in 0..GSV_SPEC_BINS {
            let p = (re[k] * re[k] + im[k] * im[k]) as f32;
            out[k * num_frames + t] = (p + 1e-8f32).sqrt();
        }
    }
    Ok((out, num_frames))
}

/// Extract the lower `704` frequency bins `[704, num_frames]` consumed by `MelStyleEncoder`.
pub fn slice_spec_704(spec_1025: &[f32], num_frames: usize) -> Vec<f32> {
    spec_1025[..GSV_REF_ENC_BINS * num_frames].to_vec()
}

#[allow(clippy::too_many_arguments)]
fn load_conv2d_folded(
    ws: &mut dyn WeightSource,
    prefix: &str,
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    has_bias: bool,
    device: &Device,
) -> Result<(Conv2d, usize)> {
    let mut conv = Conv2dConfig::new([in_ch, out_ch], [kernel, kernel])
        .with_stride([stride, stride])
        .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
        .with_bias(has_bias)
        .init(device);
    let w = ws.tensor_4d(
        &format!("{prefix}.weight"),
        [out_ch, in_ch, kernel, kernel],
        device,
    )?;
    conv.weight = Param::from_tensor(w);
    if has_bias {
        let b = ws.tensor_1d(&format!("{prefix}.bias"), out_ch, device)?;
        conv.bias = Some(Param::from_tensor(b));
    } else {
        conv.bias = None;
    }
    Ok((conv, out_ch * in_ch * kernel * kernel * 4))
}

fn bounded_relu(x: Tensor<4>) -> Tensor<4> {
    x.clamp(0.0, 20.0)
}

#[derive(Debug, Clone)]
struct AffBlock {
    att0: Conv2d,
    att3: Conv2d,
    max_bytes: usize,
}

impl AffBlock {
    fn load(ws: &mut dyn WeightSource, prefix: &str, channels: usize, device: &Device) -> Result<Self> {
        let inter = channels / 4;
        let (att0, b0) = load_conv2d_folded(
            ws,
            &format!("{prefix}.local_att.0"),
            channels * 2,
            inter,
            1,
            1,
            0,
            true,
            device,
        )?;
        let (att3, b3) = load_conv2d_folded(
            ws,
            &format!("{prefix}.local_att.3"),
            inter,
            channels,
            1,
            1,
            0,
            true,
            device,
        )?;
        Ok(Self {
            att0,
            att3,
            max_bytes: b0.max(b3),
        })
    }

    fn forward(&self, x: Tensor<4>, ds_y: Tensor<4>) -> Tensor<4> {
        let cat = Tensor::cat(vec![x.clone(), ds_y.clone()], 1);
        let h = silu(self.att0.forward(cat));
        let att = self.att3.forward(h).tanh() + 1.0;
        x * att.clone() + ds_y * (att.neg() + 2.0)
    }
}

#[derive(Debug, Clone)]
struct ERes2NetBlock {
    conv1: Conv2d,
    convs: Vec<Conv2d>,
    conv3: Conv2d,
    shortcut: Option<Conv2d>,
    fuse_models: Vec<AffBlock>,
    width: usize,
    max_bytes: usize,
}

impl ERes2NetBlock {
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        in_planes: usize,
        planes: usize,
        stride: usize,
        use_aff: bool,
        device: &Device,
    ) -> Result<Self> {
        let scale = 4usize;
        let expansion = 4usize;
        let width = ((planes as f64) * (24.0 / 64.0)).floor() as usize;
        let out_planes = planes * expansion;

        let (conv1, mut max_bytes) = load_conv2d_folded(
            ws,
            &format!("{prefix}.conv1"),
            in_planes,
            width * scale,
            1,
            stride,
            0,
            true,
            device,
        )?;
        let mut convs = Vec::with_capacity(scale);
        for i in 0..scale {
            let (c, b) = load_conv2d_folded(
                ws,
                &format!("{prefix}.convs.{i}"),
                width,
                width,
                3,
                1,
                1,
                true,
                device,
            )?;
            max_bytes = max_bytes.max(b);
            convs.push(c);
        }
        let (conv3, b3) = load_conv2d_folded(
            ws,
            &format!("{prefix}.conv3"),
            width * scale,
            out_planes,
            1,
            1,
            0,
            true,
            device,
        )?;
        max_bytes = max_bytes.max(b3);

        let shortcut = if stride != 1 || in_planes != out_planes {
            let (sc, bs) = load_conv2d_folded(
                ws,
                &format!("{prefix}.shortcut.0"),
                in_planes,
                out_planes,
                1,
                stride,
                0,
                true,
                device,
            )?;
            max_bytes = max_bytes.max(bs);
            Some(sc)
        } else {
            None
        };

        let mut fuse_models = Vec::new();
        if use_aff {
            for i in 0..(scale - 1) {
                let aff = AffBlock::load(ws, &format!("{prefix}.fuse_models.{i}"), width, device)?;
                max_bytes = max_bytes.max(aff.max_bytes);
                fuse_models.push(aff);
            }
        }

        Ok(Self {
            conv1,
            convs,
            conv3,
            shortcut,
            fuse_models,
            width,
            max_bytes,
        })
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let out = bounded_relu(self.conv1.forward(x.clone()));
        let mut acc = Vec::with_capacity(4);
        let mut prev_sp: Option<Tensor<4>> = None;
        for i in 0..4 {
            let slice = out.clone().narrow(1, i * self.width, self.width);
            let merged = match prev_sp {
                None => slice,
                Some(sp) => {
                    if let Some(aff) = self.fuse_models.get(i - 1) {
                        aff.forward(sp, slice)
                    } else {
                        sp + slice
                    }
                }
            };
            let sp = bounded_relu(self.convs[i].forward(merged));
            acc.push(sp.clone());
            prev_sp = Some(sp);
        }
        let cat = Tensor::cat(acc, 1);
        let sc = match &self.shortcut {
            Some(s) => s.forward(x),
            None => x,
        };
        bounded_relu(self.conv3.forward(cat) + sc)
    }
}

/// BN2d-folded `ERes2NetV2(baseWidth=24, scale=4, expansion=4)` executing `forward3` -> `[B, 20480]`.
#[derive(Debug, Clone)]
pub struct ERes2NetV2 {
    conv1: Conv2d,
    layer1: Vec<ERes2NetBlock>,
    layer2: Vec<ERes2NetBlock>,
    layer3: Vec<ERes2NetBlock>,
    layer4: Vec<ERes2NetBlock>,
    layer3_ds_parts: Vec<Conv2d>, // 4 x Conv2d(1024 -> 512, k=3, s=2, pad=1, bias=false), 18 MiB FP32 each
    fuse34: AffBlock,
    max_bytes: usize,
}

impl ERes2NetV2 {
    /// Load folded `ERes2NetV2` weights from `ws` using `prefix` (`""` or `"sv."`).
    pub fn load(ws: &mut dyn WeightSource, prefix: &str, device: &Device) -> Result<Self> {
        let (conv1, mut max_bytes) = load_conv2d_folded(
            ws,
            &format!("{prefix}conv1"),
            1,
            64,
            3,
            1,
            1,
            true,
            device,
        )?;

        let mut in_planes = 64usize;
        let load_stage = |ws: &mut dyn WeightSource,
                          li: usize,
                          planes: usize,
                          count: usize,
                          first_stride: usize,
                          use_aff: bool,
                          in_p: &mut usize,
                          max_b: &mut usize|
         -> Result<Vec<ERes2NetBlock>> {
            let mut blocks = Vec::with_capacity(count);
            for bi in 0..count {
                let s = if bi == 0 { first_stride } else { 1 };
                let blk = ERes2NetBlock::load(
                    ws,
                    &format!("{prefix}layer{li}.{bi}"),
                    *in_p,
                    planes,
                    s,
                    use_aff,
                    device,
                )?;
                *max_b = (*max_b).max(blk.max_bytes);
                *in_p = planes * 4;
                blocks.push(blk);
            }
            Ok(blocks)
        };

        let layer1 = load_stage(ws, 1, 64, 3, 1, false, &mut in_planes, &mut max_bytes)?;
        let layer2 = load_stage(ws, 2, 128, 4, 2, false, &mut in_planes, &mut max_bytes)?;
        let layer3 = load_stage(ws, 3, 256, 6, 2, true, &mut in_planes, &mut max_bytes)?;
        let layer4 = load_stage(ws, 4, 512, 3, 2, true, &mut in_planes, &mut max_bytes)?;

        // Note: `layer3_ds` has NO BatchNorm2d and NO bias, and is split 4-way along out_channels
        // into [512, 1024, 3, 3] parts (18.0 MiB FP32 each <= 32 MiB WebGPU buffer limit).
        let mut layer3_ds_parts = Vec::with_capacity(4);
        for pi in 0..4 {
            let mut conv = Conv2dConfig::new([1024, 512], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_bias(false)
                .init(device);
            let w = ws.tensor_4d(
                &format!("{prefix}layer3_ds.weight.part{pi}"),
                [512, 1024, 3, 3],
                device,
            )?;
            conv.weight = Param::from_tensor(w);
            conv.bias = None;
            max_bytes = max_bytes.max(512 * 1024 * 3 * 3 * 4);
            layer3_ds_parts.push(conv);
        }
        let fuse34 = AffBlock::load(ws, &format!("{prefix}fuse34"), 2048, device)?;
        max_bytes = max_bytes.max(fuse34.max_bytes);

        Ok(Self {
            conv1,
            layer1,
            layer2,
            layer3,
            layer4,
            layer3_ds_parts,
            fuse34,
            max_bytes,
        })
    }

    pub fn max_buffer_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Compute `[1, 20480]` speaker verification embedding from `[1, M, 80]` Kaldi fbank features.
    pub fn forward3_from_fbank(&self, fbank: &[f32], num_frames: usize, device: &Device) -> Tensor<2> {
        let x = Tensor::<3>::from_data(
            TensorData::new(fbank.to_vec(), [1, num_frames, GSV_FBANK_BINS]),
            device,
        );
        self.forward3(x)
    }

    /// Async WebGPU-safe `[1, 20480]` speaker verification embedding readout.
    pub async fn forward3_from_fbank_async(
        &self,
        fbank: &[f32],
        num_frames: usize,
        device: &Device,
    ) -> Result<Vec<f32>> {
        self.forward3_from_fbank(fbank, num_frames, device)
            .into_data_async()
            .await
            .map_err(|e| VoiceError::Safetensors(format!("sv_emb async readout: {e:?}")))?
            .try_to_vec::<f32>()
            .map_err(|e| VoiceError::Safetensors(format!("sv_emb async vec: {e:?}")))
    }

    /// Forward `[B, M, 80]` -> `[B, 20480]`.
    pub fn forward3(&self, fbank_b_m_80: Tensor<3>) -> Tensor<2> {
        // [B, M, 80] -> [B, 1, 80, M]
        let x = fbank_b_m_80.swap_dims(1, 2).unsqueeze_dim::<4>(1);
        let mut out = relu(self.conv1.forward(x));
        for blk in &self.layer1 {
            out = blk.forward(out);
        }
        for blk in &self.layer2 {
            out = blk.forward(out);
        }
        let mut out3 = out;
        for blk in &self.layer3 {
            out3 = blk.forward(out3);
        }
        let mut out4 = out3.clone();
        for blk in &self.layer4 {
            out4 = blk.forward(out4);
        }
        let out3_ds = Tensor::cat(
            self.layer3_ds_parts
                .iter()
                .map(|c| c.forward(out3.clone()))
                .collect(),
            1,
        );
        drop(out3);
        let fuse = self.fuse34.forward(out4, out3_ds);
        let [b, c, f, t] = fuse.dims();
        fuse.reshape([b, c * f, t]).mean_dim(2).reshape([b, c * f])
    }
}
