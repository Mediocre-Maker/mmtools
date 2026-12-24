use std::f64::consts::PI;
use std::path::Path;

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use serde::{Deserialize, Serialize};

use crate::error::{Result, VoiceError};

/// Shared 12Hz codec audio sample rate (Hz).
pub const SAMPLE_RATE: u32 = 24_000;

/// Shared 12Hz codec hop length (samples per 12.5 Hz frame).
pub const HOP_LENGTH: usize = 1_920;

/// Native output sample rate for `GPT-SoVITS v2ProPlus` (Hz).
pub const GSV_SAMPLE_RATE_32K: u32 = 32_000;

/// SSL / Speaker-Encoder sample rate for `GPT-SoVITS v2ProPlus` (Hz).
pub const GSV_SSL_SAMPLE_RATE_16K: u32 = 16_000;

/// Trailing zero-padding appended to 16 kHz audio fed to `CN-HuBERT` (`0.3 s` at `32 kHz` = `9,600` samples, matching `TTS.py`).
pub const GSV_HUBERT_ZERO_PAD_SAMPLES: usize = 9_600;

/// Resampled reference audio bundle for `GPT-SoVITS v2ProPlus`.
#[derive(Debug, Clone)]
pub struct GsvReferenceAudio {
    pub wav_32k: Vec<f32>,
    pub wav_16k: Vec<f32>,
    pub wav_16k_padded: Vec<f32>,
    pub trim_info: TrimInfo,
}

/// Objective health and level metrics for a mono waveform.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioMetrics {
    pub non_empty: bool,
    pub non_nan: bool,
    pub non_inf: bool,
    pub non_silent: bool,
    pub num_samples: usize,
    pub sample_rate: u32,
    pub duration_s: f64,
    pub rms: f64,
    pub rms_dbfs: f64,
    pub peak: f64,
    pub peak_dbfs: f64,
    pub clipping_samples: usize,
    pub active_frame_ratio: f64,
}

/// Metadata recorded when loading and optionally trimming reference audio.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrimInfo {
    pub source_sample_rate: u32,
    pub source_channels: u16,
    pub raw_duration_s: f64,
    pub final_duration_s: f64,
    pub num_samples_24k: usize,
    pub trimmed: bool,
    pub start_s: f64,
    pub end_s: f64,
}

/// Load a WAV file as mono `f32` at 24 kHz, optionally trimming leading/trailing silence.
pub fn read_wav_mono_24k(
    path: &Path,
    trim_silence: bool,
    rms_thresh: f32,
    pad_ms: usize,
) -> Result<(Vec<f32>, TrimInfo)> {
    let reader = WavReader::open(path)
        .map_err(|e| VoiceError::Audio(format!("failed to open {}: {e}", path.display())))?;
    read_wav_mono_24k_from_reader(reader, trim_silence, rms_thresh, pad_ms)
}

/// Decode in-memory WAV bytes as mono `f32` at 24 kHz, optionally trimming leading/trailing silence.
pub fn read_wav_mono_24k_from_bytes(
    wav_bytes: &[u8],
    trim_silence: bool,
    rms_thresh: f32,
    pad_ms: usize,
) -> Result<(Vec<f32>, TrimInfo)> {
    let reader = WavReader::new(std::io::Cursor::new(wav_bytes))
        .map_err(|e| VoiceError::Audio(format!("failed to decode WAV bytes: {e}")))?;
    read_wav_mono_24k_from_reader(reader, trim_silence, rms_thresh, pad_ms)
}

/// Load a WAV file as mono `f32` preserving its native header sample rate (no resampling).
pub fn read_wav_mono_native(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = WavReader::open(path)
        .map_err(|e| VoiceError::Audio(format!("failed to open {}: {e}", path.display())))?;
    let spec = reader.spec();
    if spec.channels == 0 {
        return Err(VoiceError::Audio("WAV has 0 channels".to_string()));
    }
    if spec.sample_rate == 0 {
        return Err(VoiceError::Audio("WAV has 0 Hz sample rate".to_string()));
    }
    let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .map(|s| s.map_err(|e| VoiceError::Audio(e.to_string())))
            .collect::<Result<Vec<_>>>()?,
        (SampleFormat::Int, bits) if bits <= 8 => reader
            .samples::<i8>()
            .map(|s| {
                s.map(|v| v as f32 / 128.0)
                    .map_err(|e| VoiceError::Audio(e.to_string()))
            })
            .collect::<Result<Vec<_>>>()?,
        (SampleFormat::Int, bits) if bits <= 16 => reader
            .samples::<i16>()
            .map(|s| {
                s.map(|v| v as f32 / 32768.0)
                    .map_err(|e| VoiceError::Audio(e.to_string()))
            })
            .collect::<Result<Vec<_>>>()?,
        (SampleFormat::Int, bits) if bits <= 32 => {
            let scale = (1u64 << (bits - 1)) as f64;
            reader
                .samples::<i32>()
                .map(|s| {
                    s.map(|v| (v as f64 / scale) as f32)
                        .map_err(|e| VoiceError::Audio(e.to_string()))
                })
                .collect::<Result<Vec<_>>>()?
        }
        (fmt, bits) => {
            return Err(VoiceError::Audio(format!(
                "unsupported WAV format {fmt:?} ({bits} bits)"
            )));
        }
    };
    let ch = spec.channels as usize;
    let mono = if ch == 1 {
        interleaved
    } else {
        interleaved
            .chunks_exact(ch)
            .map(|frame| frame.iter().copied().sum::<f32>() / ch as f32)
            .collect()
    };
    Ok((mono, spec.sample_rate))
}

/// Load a WAV file and prepare `GPT-SoVITS v2ProPlus` reference streams (32 kHz, 16 kHz, 16 kHz + 9,600 zeros).
pub fn read_wav_gsv_reference(
    path: &Path,
    trim_silence: bool,
    rms_thresh: f32,
    pad_ms: usize,
) -> Result<GsvReferenceAudio> {
    let reader = WavReader::open(path)
        .map_err(|e| VoiceError::Audio(format!("failed to open {}: {e}", path.display())))?;
    read_wav_gsv_reference_from_reader(reader, trim_silence, rms_thresh, pad_ms)
}

/// Decode in-memory WAV bytes and prepare `GPT-SoVITS v2ProPlus` reference streams.
pub fn read_wav_gsv_reference_from_bytes(
    wav_bytes: &[u8],
    trim_silence: bool,
    rms_thresh: f32,
    pad_ms: usize,
) -> Result<GsvReferenceAudio> {
    let reader = WavReader::new(std::io::Cursor::new(wav_bytes))
        .map_err(|e| VoiceError::Audio(format!("failed to decode WAV bytes: {e}")))?;
    read_wav_gsv_reference_from_reader(reader, trim_silence, rms_thresh, pad_ms)
}

fn read_wav_gsv_reference_from_reader<R: std::io::Read>(
    mut reader: WavReader<R>,
    trim_silence: bool,
    rms_thresh: f32,
    pad_ms: usize,
) -> Result<GsvReferenceAudio> {
    let spec = reader.spec();
    if spec.channels == 0 {
        return Err(VoiceError::Audio("WAV has 0 channels".to_string()));
    }
    if spec.sample_rate == 0 {
        return Err(VoiceError::Audio("WAV has 0 Hz sample rate".to_string()));
    }

    let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .map(|s| s.map_err(|e| VoiceError::Audio(e.to_string())))
            .collect::<Result<Vec<_>>>()?,
        (SampleFormat::Int, bits) if bits <= 8 => reader
            .samples::<i8>()
            .map(|s| s.map(|v| v as f32 / 128.0).map_err(|e| VoiceError::Audio(e.to_string())))
            .collect::<Result<Vec<_>>>()?,
        (SampleFormat::Int, bits) if bits <= 16 => reader
            .samples::<i16>()
            .map(|s| {
                s.map(|v| v as f32 / 32768.0)
                    .map_err(|e| VoiceError::Audio(e.to_string()))
            })
            .collect::<Result<Vec<_>>>()?,
        (SampleFormat::Int, bits) if bits <= 32 => {
            let scale = (1u64 << (bits - 1)) as f64;
            reader
                .samples::<i32>()
                .map(|s| {
                    s.map(|v| (v as f64 / scale) as f32)
                        .map_err(|e| VoiceError::Audio(e.to_string()))
                })
                .collect::<Result<Vec<_>>>()?
        }
        (fmt, bits) => {
            return Err(VoiceError::Audio(format!(
                "unsupported WAV format {fmt:?} ({bits} bits)"
            )));
        }
    };

    let ch = spec.channels as usize;
    let mut mono = if ch == 1 {
        interleaved
    } else {
        interleaved
            .chunks_exact(ch)
            .map(|frame| frame.iter().copied().sum::<f32>() / ch as f32)
            .collect()
    };

    let sr = spec.sample_rate;
    let raw_duration_s = mono.len() as f64 / sr as f64;
    let mut trimmed = false;
    let mut start_s = 0.0;
    let mut end_s = raw_duration_s;

    // Match `prepare_reference_waveforms`: trim silence at source sample rate before resampling.
    if trim_silence && mono.len() > (sr as usize / 5) {
        let win = ((sr as usize * 20) / 1000).max(1);
        let n_frames = mono.len() / win;
        if n_frames > 0 {
            let mut first_active = None;
            let mut last_active = 0usize;
            for i in 0..n_frames {
                let slice = &mono[i * win..(i + 1) * win];
                let rms = (slice.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
                    / win as f64)
                    .sqrt();
                if rms > rms_thresh as f64 {
                    if first_active.is_none() {
                        first_active = Some(i);
                    }
                    last_active = i;
                }
            }
            if let Some(first) = first_active {
                let pad = (sr as usize * pad_ms) / 1000;
                let s0 = (first * win).saturating_sub(pad);
                let s1 = ((last_active + 1) * win + pad).min(mono.len());
                mono = mono[s0..s1].to_vec();
                trimmed = true;
                start_s = round_digits(s0 as f64 / sr as f64, 4);
                end_s = round_digits(s1 as f64 / sr as f64, 4);
            }
        }
    }

    let mut wav_32k = resample_windowed_sinc(&mono, sr, GSV_SAMPLE_RATE_32K);
    let max_abs = wav_32k
        .iter()
        .fold(0.0f32, |acc, &v| if v.abs() > acc { v.abs() } else { acc });
    if max_abs > 1.0 {
        let denom = max_abs.min(2.0);
        for v in &mut wav_32k {
            *v /= denom;
        }
    }
    let wav_16k = resample_windowed_sinc(&wav_32k, GSV_SAMPLE_RATE_32K, GSV_SSL_SAMPLE_RATE_16K);
    let mut wav_16k_padded = Vec::with_capacity(wav_16k.len() + GSV_HUBERT_ZERO_PAD_SAMPLES);
    wav_16k_padded.extend_from_slice(&wav_16k);
    wav_16k_padded.resize(wav_16k.len() + GSV_HUBERT_ZERO_PAD_SAMPLES, 0.0f32);

    let final_duration_s = round_digits(wav_32k.len() as f64 / GSV_SAMPLE_RATE_32K as f64, 4);
    let trim_info = TrimInfo {
        source_sample_rate: sr,
        source_channels: spec.channels,
        raw_duration_s: round_digits(raw_duration_s, 4),
        final_duration_s,
        num_samples_24k: wav_32k.len(),
        trimmed,
        start_s,
        end_s,
    };
    Ok(GsvReferenceAudio {
        wav_32k,
        wav_16k,
        wav_16k_padded,
        trim_info,
    })
}

fn read_wav_mono_24k_from_reader<R: std::io::Read>(
    mut reader: WavReader<R>,
    trim_silence: bool,
    rms_thresh: f32,
    pad_ms: usize,
) -> Result<(Vec<f32>, TrimInfo)> {
    let spec = reader.spec();
    if spec.channels == 0 {
        return Err(VoiceError::Audio("WAV has 0 channels".to_string()));
    }
    if spec.sample_rate == 0 {
        return Err(VoiceError::Audio("WAV has 0 Hz sample rate".to_string()));
    }

    let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .map(|s| s.map_err(|e| VoiceError::Audio(e.to_string())))
            .collect::<Result<Vec<_>>>()?,
        (SampleFormat::Int, bits) if bits <= 8 => reader
            .samples::<i8>()
            .map(|s| s.map(|v| v as f32 / 128.0).map_err(|e| VoiceError::Audio(e.to_string())))
            .collect::<Result<Vec<_>>>()?,
        (SampleFormat::Int, bits) if bits <= 16 => reader
            .samples::<i16>()
            .map(|s| {
                s.map(|v| v as f32 / 32768.0)
                    .map_err(|e| VoiceError::Audio(e.to_string()))
            })
            .collect::<Result<Vec<_>>>()?,
        (SampleFormat::Int, bits) if bits <= 32 => {
            let scale = (1u64 << (bits - 1)) as f64;
            reader
                .samples::<i32>()
                .map(|s| {
                    s.map(|v| (v as f64 / scale) as f32)
                        .map_err(|e| VoiceError::Audio(e.to_string()))
                })
                .collect::<Result<Vec<_>>>()?
        }
        (fmt, bits) => {
            return Err(VoiceError::Audio(format!(
                "unsupported WAV format {fmt:?} ({bits} bits)"
            )));
        }
    };

    let ch = spec.channels as usize;
    let mut mono = if ch == 1 {
        interleaved
    } else {
        interleaved
            .chunks_exact(ch)
            .map(|frame| frame.iter().copied().sum::<f32>() / ch as f32)
            .collect()
    };

    let raw_duration_s = mono.len() as f64 / spec.sample_rate as f64;
    if spec.sample_rate != SAMPLE_RATE {
        mono = resample_windowed_sinc(&mono, spec.sample_rate, SAMPLE_RATE);
    }

    let mut trimmed = false;
    let mut start_s = 0.0;
    let mut end_s = mono.len() as f64 / SAMPLE_RATE as f64;

    if trim_silence && mono.len() > (SAMPLE_RATE as usize / 5) {
        let win = (SAMPLE_RATE as usize * 20) / 1000; // 20 ms
        let n_frames = mono.len() / win;
        if n_frames > 0 {
            let mut first_active = None;
            let mut last_active = 0usize;
            for i in 0..n_frames {
                let slice = &mono[i * win..(i + 1) * win];
                let rms = (slice.iter().map(|&v| v * v).sum::<f32>() / win as f32).sqrt();
                if rms > rms_thresh {
                    if first_active.is_none() {
                        first_active = Some(i);
                    }
                    last_active = i;
                }
            }
            if let Some(first) = first_active {
                let pad_frames = ((pad_ms as f64) / 20.0).round().max(1.0) as usize;
                let start = first.saturating_sub(pad_frames) * win;
                let end = ((last_active + 1 + pad_frames) * win).min(mono.len());
                mono = mono[start..end].to_vec();
                trimmed = true;
                start_s = round_digits(start as f64 / SAMPLE_RATE as f64, 4);
                end_s = round_digits(end as f64 / SAMPLE_RATE as f64, 4);
            }
        }
    }

    let final_duration_s = round_digits(mono.len() as f64 / SAMPLE_RATE as f64, 4);
    let info = TrimInfo {
        source_sample_rate: spec.sample_rate,
        source_channels: spec.channels,
        raw_duration_s: round_digits(raw_duration_s, 4),
        final_duration_s,
        num_samples_24k: mono.len(),
        trimmed,
        start_s,
        end_s,
    };
    Ok((mono, info))
}

/// Pure-Rust Blackman-windowed sinc resampler (zero external C/LGPL dependencies).
pub fn resample_windowed_sinc(input: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if input.is_empty() || src_sr == dst_sr {
        return input.to_vec();
    }
    let ratio = dst_sr as f64 / src_sr as f64;
    let out_len = ((input.len() as f64) * ratio).round().max(1.0) as usize;
    let cutoff = (0.95 * ratio.min(1.0)).max(0.05);
    let half_taps = (16.0 / cutoff).ceil() as isize;
    let half_taps = half_taps.min(64);
    let mut output = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let pos = i as f64 / ratio;
        let center = pos.floor() as isize;
        let mut acc = 0.0f64;
        let mut weight_sum = 0.0f64;

        for k in -half_taps..=half_taps {
            let idx = center + k;
            if idx < 0 || idx >= input.len() as isize {
                continue;
            }
            let dist = pos - idx as f64;
            let norm = dist / half_taps as f64;
            if norm.abs() >= 1.0 {
                continue;
            }
            let sinc_arg = dist * cutoff;
            let sinc = if sinc_arg.abs() < 1e-8 {
                1.0
            } else {
                let x = PI * sinc_arg;
                x.sin() / x
            };
            let w_arg = PI * (norm + 1.0);
            let window = 0.42 - 0.5 * w_arg.cos() + 0.08 * (2.0 * w_arg).cos();
            let w = sinc * window * cutoff;
            acc += input[idx as usize] as f64 * w;
            weight_sum += w;
        }
        let sample = if weight_sum.abs() > 1e-12 {
            (acc / weight_sum) as f32
        } else {
            0.0
        };
        output.push(sample);
    }
    output
}

/// Write mono `f32` audio samples as a 16-bit PCM WAV file.
pub fn write_wav_pcm16(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|source| VoiceError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(path, spec)
        .map_err(|e| VoiceError::Audio(format!("failed to create {}: {e}", path.display())))?;
    write_pcm16_samples(&mut writer, samples)?;
    writer
        .finalize()
        .map_err(|e| VoiceError::Audio(e.to_string()))
}

/// Encode mono `f32` audio samples as in-memory 16-bit PCM WAV bytes.
pub fn encode_wav_pcm16_bytes(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut cursor = std::io::Cursor::new(Vec::with_capacity(samples.len() * 2 + 44));
    {
        let mut writer = WavWriter::new(&mut cursor, spec)
            .map_err(|e| VoiceError::Audio(format!("failed to encode WAV bytes: {e}")))?;
        write_pcm16_samples(&mut writer, samples)?;
        writer
            .finalize()
            .map_err(|e| VoiceError::Audio(e.to_string()))?;
    }
    Ok(cursor.into_inner())
}

fn write_pcm16_samples<W: std::io::Write + std::io::Seek>(
    writer: &mut WavWriter<W>,
    samples: &[f32],
) -> Result<()> {
    for &s in samples {
        let clamped = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let pcm = (clamped * 32767.0).round() as i16;
        writer
            .write_sample(pcm)
            .map_err(|e| VoiceError::Audio(e.to_string()))?;
    }
    Ok(())
}

/// Compute objective quality and sanity metrics for a waveform.
pub fn compute_audio_metrics(samples: &[f32], sample_rate: u32) -> AudioMetrics {
    if samples.is_empty() {
        return AudioMetrics {
            non_empty: false,
            non_nan: true,
            non_inf: true,
            non_silent: false,
            num_samples: 0,
            sample_rate,
            duration_s: 0.0,
            rms: 0.0,
            rms_dbfs: -240.0,
            peak: 0.0,
            peak_dbfs: -240.0,
            clipping_samples: 0,
            active_frame_ratio: 0.0,
        };
    }

    let mut has_nan = false;
    let mut has_inf = false;
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f64;
    let mut clipping_samples = 0usize;
    for &s in samples {
        if s.is_nan() {
            has_nan = true;
            continue;
        }
        if s.is_infinite() {
            has_inf = true;
            continue;
        }
        let v = s as f64;
        sum_sq += v * v;
        let a = v.abs();
        if a > peak {
            peak = a;
        }
        if a >= 0.999 {
            clipping_samples += 1;
        }
    }

    let rms = (sum_sq / samples.len() as f64).sqrt();
    let win = ((sample_rate as usize) * 20) / 1000;
    let active_frame_ratio = if win > 0 && samples.len() >= win {
        let n_frames = samples.len() / win;
        let active = (0..n_frames)
            .filter(|&i| {
                let slice = &samples[i * win..(i + 1) * win];
                let f_rms = (slice.iter().map(|&v| v as f64 * v as f64).sum::<f64>()
                    / win as f64)
                    .sqrt();
                f_rms > 0.01
            })
            .count();
        active as f64 / n_frames as f64
    } else {
        0.0
    };

    AudioMetrics {
        non_empty: true,
        non_nan: !has_nan,
        non_inf: !has_inf,
        non_silent: rms > 1e-4,
        num_samples: samples.len(),
        sample_rate,
        duration_s: round_digits(samples.len() as f64 / sample_rate as f64, 4),
        rms: round_digits(rms, 6),
        rms_dbfs: round_digits(20.0 * rms.max(1e-12).log10(), 2),
        peak: round_digits(peak, 6),
        peak_dbfs: round_digits(20.0 * peak.max(1e-12).log10(), 2),
        clipping_samples,
        active_frame_ratio: round_digits(active_frame_ratio, 4),
    }
}

fn round_digits(val: f64, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    (val * scale).round() / scale
}

/// Comprehensive acoustic, spectral, and intelligibility comparison between a reference
/// waveform (`fp32`) and a candidate waveform (`f16`/`q8`/`q4`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaveformComparisonReport {
    pub sample_rate: u32,
    pub ref_metrics: AudioMetrics,
    pub cand_metrics: AudioMetrics,
    pub duration_diff_s: f64,
    pub duration_ratio: f64,
    pub exact_length_match: bool,
    pub aligned_samples: usize,
    pub aligned_snr_db: Option<f64>,
    pub aligned_pearson_r: Option<f64>,
    pub prefix_snr_db: f64,
    pub prefix_pearson_r: f64,
    pub best_lag_samples: i64,
    pub best_lag_snr_db: f64,
    pub best_lag_pearson_r: f64,
    pub stft_spectral_convergence: f64,
    pub stft_log_mag_l1_db: f64,
    pub stft_log_mag_rmse_db: f64,
    pub log_mel_l1_db: f64,
    pub log_mel_cosine_sim: f64,
    pub envelope_20ms_corr: f64,
    pub hf_energy_ratio_ref: f64,
    pub hf_energy_ratio_cand: f64,
    pub spectral_flatness_ref: f64,
    pub spectral_flatness_cand: f64,
    pub voiced_periodicity_ref: f64,
    pub voiced_periodicity_cand: f64,
    pub clean_speech_verdict: bool,
}

/// Pure-Rust iterative radix-2 Cooley-Tukey FFT (requires power-of-two length).
pub(crate) fn fft_radix2_in_place(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = -2.0 * PI / (len as f64);
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        for start in (0..n).step_by(len) {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half] * w_re - im[start + k + half] * w_im;
                let v_im = re[start + k + half] * w_im + im[start + k + half] * w_re;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + half] = u_re - v_re;
                im[start + k + half] = u_im - v_im;
                let nw_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re;
            }
        }
        len <<= 1;
    }
}

pub(crate) fn hann_window(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos())
        .collect()
}

fn compute_stft_mag(samples: &[f32], fft_size: usize, hop: usize, window: &[f64]) -> Vec<Vec<f64>> {
    let bins = fft_size / 2 + 1;
    if samples.len() < fft_size {
        let mut re = vec![0.0f64; fft_size];
        let mut im = vec![0.0f64; fft_size];
        for (i, &s) in samples.iter().enumerate() {
            re[i] = (s as f64) * window[i];
        }
        fft_radix2_in_place(&mut re, &mut im);
        return vec![(0..bins)
            .map(|k| (re[k] * re[k] + im[k] * im[k]).sqrt())
            .collect()];
    }
    let num_frames = (samples.len() - fft_size) / hop + 1;
    let mut frames = Vec::with_capacity(num_frames);
    let mut re = vec![0.0f64; fft_size];
    let mut im = vec![0.0f64; fft_size];
    for f in 0..num_frames {
        let off = f * hop;
        for i in 0..fft_size {
            re[i] = (samples[off + i] as f64) * window[i];
            im[i] = 0.0;
        }
        fft_radix2_in_place(&mut re, &mut im);
        let mag: Vec<f64> = (0..bins)
            .map(|k| (re[k] * re[k] + im[k] * im[k]).sqrt())
            .collect();
        frames.push(mag);
    }
    frames
}

fn slice_snr_and_pearson(a: &[f32], b: &[f32]) -> (f64, f64) {
    let n = a.len().min(b.len());
    if n == 0 {
        return (0.0, 0.0);
    }
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    let mut mean_a = 0.0f64;
    let mut mean_b = 0.0f64;
    for i in 0..n {
        let af = a[i] as f64;
        let bf = b[i] as f64;
        sig += af * af;
        let d = af - bf;
        err += d * d;
        mean_a += af;
        mean_b += bf;
    }
    mean_a /= n as f64;
    mean_b /= n as f64;
    let mut cov = 0.0f64;
    let mut va = 0.0f64;
    let mut vb = 0.0f64;
    for i in 0..n {
        let da = a[i] as f64 - mean_a;
        let db = b[i] as f64 - mean_b;
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    let snr = if err <= 1e-24 {
        120.0
    } else if sig <= 1e-24 {
        -120.0
    } else {
        10.0 * (sig / err).log10()
    };
    let r = if va > 0.0 && vb > 0.0 {
        cov / (va.sqrt() * vb.sqrt())
    } else {
        0.0
    };
    (snr, r)
}

fn vec_pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let ma: f64 = a[..n].iter().sum::<f64>() / n as f64;
    let mb: f64 = b[..n].iter().sum::<f64>() / n as f64;
    let mut cov = 0.0f64;
    let mut va = 0.0f64;
    let mut vb = 0.0f64;
    for i in 0..n {
        let da = a[i] - ma;
        let db = b[i] - mb;
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    if va > 1e-24 && vb > 1e-24 {
        cov / (va.sqrt() * vb.sqrt())
    } else {
        0.0
    }
}

fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (10.0f64.powf(mel / 2595.0) - 1.0)
}

fn build_mel_filterbank(
    n_mels: usize,
    fft_size: usize,
    sample_rate: u32,
    f_min: f64,
    f_max: f64,
) -> Vec<Vec<(usize, f64)>> {
    let bins = fft_size / 2 + 1;
    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    let mut pts = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let m = mel_min + (mel_max - mel_min) * (i as f64) / ((n_mels + 1) as f64);
        pts.push(mel_to_hz(m));
    }
    let bin_hz = (sample_rate as f64) / (fft_size as f64);
    let mut filters = Vec::with_capacity(n_mels);
    for m in 0..n_mels {
        let f_l = pts[m];
        let f_c = pts[m + 1];
        let f_r = pts[m + 2];
        let mut weights = Vec::new();
        for b in 0..bins {
            let hz = b as f64 * bin_hz;
            let w = if hz >= f_l && hz <= f_c && f_c > f_l {
                (hz - f_l) / (f_c - f_l)
            } else if hz > f_c && hz <= f_r && f_r > f_c {
                (f_r - hz) / (f_r - f_c)
            } else {
                0.0
            };
            if w > 0.0 {
                weights.push((b, w));
            }
        }
        filters.push(weights);
    }
    filters
}

fn stft_frame_idx(i: usize, n_ref: usize, n_cand: usize) -> usize {
    if n_ref <= 1 || n_cand <= 1 {
        return 0;
    }
    ((i * (n_cand - 1)) + (n_ref - 1) / 2) / (n_ref - 1)
}

fn compute_hf_and_flatness(frames: &[Vec<f64>], fft_size: usize, sample_rate: u32) -> (f64, f64) {
    let bin_hz = (sample_rate as f64) / (fft_size as f64);
    let mut hf_sum = 0.0f64;
    let mut flat_sum = 0.0f64;
    let mut active_count = 0usize;

    let lo_b = (100.0 / bin_hz).floor() as usize;
    let mid_hi_b = (4_000.0 / bin_hz).ceil().min((fft_size / 2) as f64) as usize;
    let hf_lo_b = (6_000.0 / bin_hz).floor() as usize;
    let hf_hi_b = (12_000.0 / bin_hz).ceil().min((fft_size / 2) as f64) as usize;
    let flat_hi_b = (8_000.0 / bin_hz).ceil().min((fft_size / 2) as f64) as usize;

    for frame in frames {
        let mut mid_pow = 0.0f64;
        let mut hf_pow = 0.0f64;
        for (b, &m) in frame.iter().enumerate() {
            let p = m * m;
            if b >= lo_b && b <= mid_hi_b {
                mid_pow += p;
            }
            if b >= hf_lo_b && b <= hf_hi_b {
                hf_pow += p;
            }
        }
        if mid_pow + hf_pow < 1e-4 {
            continue;
        }
        hf_sum += hf_pow / mid_pow.max(1e-12);

        let mut log_sum = 0.0f64;
        let mut lin_sum = 0.0f64;
        let mut cnt = 0usize;
        for &m in &frame[lo_b..=flat_hi_b.min(frame.len() - 1)] {
            let p = (m * m).max(1e-12);
            log_sum += p.ln();
            lin_sum += p;
            cnt += 1;
        }
        if cnt > 0 && lin_sum > 1e-12 {
            let geom = (log_sum / cnt as f64).exp();
            let arith = lin_sum / cnt as f64;
            flat_sum += (geom / arith).clamp(0.0, 1.0);
        }
        active_count += 1;
    }

    if active_count == 0 {
        (0.0, 1.0)
    } else {
        (hf_sum / active_count as f64, flat_sum / active_count as f64)
    }
}

fn compute_voiced_periodicity(samples: &[f32], sample_rate: u32) -> f64 {
    let win = ((sample_rate as usize) * 40) / 1000;
    let hop = ((sample_rate as usize) * 20) / 1000;
    let lag_min = (sample_rate as usize) / 400; // 400 Hz
    let lag_max = (sample_rate as usize) / 60; // 60 Hz
    if samples.len() < win || lag_max >= win {
        return 0.0;
    }
    let mut sum_peak = 0.0f64;
    let mut active = 0usize;
    let mut off = 0usize;
    while off + win <= samples.len() {
        let frame = &samples[off..off + win];
        let e0: f64 = frame.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let rms = (e0 / win as f64).sqrt();
        if rms > 0.015 {
            let mut best = 0.0f64;
            for lag in lag_min..=lag_max {
                let mut dot = 0.0f64;
                let mut ea = 0.0f64;
                let mut eb = 0.0f64;
                let len = win - lag;
                for i in 0..len {
                    let a = frame[i] as f64;
                    let b = frame[i + lag] as f64;
                    dot += a * b;
                    ea += a * a;
                    eb += b * b;
                }
                if ea > 1e-12 && eb > 1e-12 {
                    let corr = dot / (ea.sqrt() * eb.sqrt());
                    if corr > best {
                        best = corr;
                    }
                }
            }
            sum_peak += best.clamp(0.0, 1.0);
            active += 1;
        }
        off += hop;
    }
    if active == 0 {
        0.0
    } else {
        sum_peak / active as f64
    }
}

/// Compare two mono waveforms (typically `fp32` reference vs quantized `f16`/`q8`/`q4`).
pub fn compare_waveforms(
    ref_samples: &[f32],
    cand_samples: &[f32],
    sample_rate: u32,
) -> Result<WaveformComparisonReport> {
    if ref_samples.is_empty() || cand_samples.is_empty() {
        return Err(VoiceError::Audio(
            "cannot compare empty waveform(s)".to_string(),
        ));
    }
    let ref_metrics = compute_audio_metrics(ref_samples, sample_rate);
    let cand_metrics = compute_audio_metrics(cand_samples, sample_rate);
    let duration_diff_s = cand_metrics.duration_s - ref_metrics.duration_s;
    let duration_ratio = if ref_metrics.duration_s > 0.0 {
        cand_metrics.duration_s / ref_metrics.duration_s
    } else {
        0.0
    };
    let exact_length_match = ref_samples.len() == cand_samples.len();
    let overlap = ref_samples.len().min(cand_samples.len());
    let (prefix_snr_db, prefix_pearson_r) =
        slice_snr_and_pearson(&ref_samples[..overlap], &cand_samples[..overlap]);
    let (aligned_snr_db, aligned_pearson_r) = if exact_length_match {
        (
            Some(round_digits(prefix_snr_db, 3)),
            Some(round_digits(prefix_pearson_r, 6)),
        )
    } else {
        (None, None)
    };

    // Bounded lag search (-40ms..=+40ms) using coarse step 16 then fine refinement.
    let max_lag = (((sample_rate as usize) * 40) / 1000).min(overlap / 4) as isize;
    let eval_lag = |lag: isize| -> (f64, f64) {
        let (r_slice, c_slice) = if lag >= 0 {
            let l = lag as usize;
            let len = overlap.saturating_sub(l);
            (&ref_samples[..len], &cand_samples[l..l + len])
        } else {
            let l = (-lag) as usize;
            let len = overlap.saturating_sub(l);
            (&ref_samples[l..l + len], &cand_samples[..len])
        };
        slice_snr_and_pearson(r_slice, c_slice)
    };
    let mut best_lag = 0isize;
    let (mut best_snr, mut best_r) = eval_lag(0);
    let mut lag = -max_lag;
    while lag <= max_lag {
        let (s, r) = eval_lag(lag);
        if r > best_r {
            best_r = r;
            best_snr = s;
            best_lag = lag;
        }
        lag += 16;
    }
    let refine_lo = (best_lag - 16).max(-max_lag);
    let refine_hi = (best_lag + 16).min(max_lag);
    for l in refine_lo..=refine_hi {
        let (s, r) = eval_lag(l);
        if r > best_r {
            best_r = r;
            best_snr = s;
            best_lag = l;
        }
    }

    // Multi-resolution STFT distance.
    let mut sc_acc = 0.0f64;
    let mut l1_acc = 0.0f64;
    let mut rmse_acc = 0.0f64;
    let fft_sizes = [512usize, 1_024, 2_048];
    let mut stft_1024_ref = Vec::new();
    let mut stft_1024_cand = Vec::new();

    for &fft_size in &fft_sizes {
        let hop = fft_size / 4;
        let win = hann_window(fft_size);
        let r_frames = compute_stft_mag(ref_samples, fft_size, hop, &win);
        let c_frames = compute_stft_mag(cand_samples, fft_size, hop, &win);
        let n_ref = r_frames.len();
        let n_cand = c_frames.len();
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        let mut log_abs_sum = 0.0f64;
        let mut log_sq_sum = 0.0f64;
        let mut elem_cnt = 0usize;
        for (i, rf) in r_frames.iter().enumerate() {
            let cf = &c_frames[stft_frame_idx(i, n_ref, n_cand)];
            for (&rv, &cv) in rf.iter().zip(cf.iter()) {
                let d = rv - cv;
                diff_sq += d * d;
                ref_sq += rv * rv;
                let l_r = 20.0 * rv.max(1e-5).log10();
                let l_c = 20.0 * cv.max(1e-5).log10();
                let ld = l_r - l_c;
                log_abs_sum += ld.abs();
                log_sq_sum += ld * ld;
                elem_cnt += 1;
            }
        }
        sc_acc += diff_sq.sqrt() / ref_sq.sqrt().max(1e-12);
        if elem_cnt > 0 {
            l1_acc += log_abs_sum / elem_cnt as f64;
            rmse_acc += (log_sq_sum / elem_cnt as f64).sqrt();
        }
        if fft_size == 1_024 {
            stft_1024_ref = r_frames;
            stft_1024_cand = c_frames;
        }
    }
    let stft_spectral_convergence = sc_acc / fft_sizes.len() as f64;
    let stft_log_mag_l1_db = l1_acc / fft_sizes.len() as f64;
    let stft_log_mag_rmse_db = rmse_acc / fft_sizes.len() as f64;

    // 80-bin Log-Mel distance and cosine similarity (using 1024-pt STFT frames).
    let n_mels = 80usize;
    let f_max = (sample_rate as f64 / 2.0).min(12_000.0);
    let mel_fb = build_mel_filterbank(n_mels, 1_024, sample_rate, 40.0, f_max);
    let to_log_mel = |frames: &[Vec<f64>]| -> Vec<Vec<f64>> {
        frames
            .iter()
            .map(|f| {
                mel_fb
                    .iter()
                    .map(|fb| {
                        let e: f64 = fb.iter().map(|&(b, w)| f[b] * w).sum();
                        20.0 * e.max(1e-5).log10()
                    })
                    .collect()
            })
            .collect()
    };
    let r_mel = to_log_mel(&stft_1024_ref);
    let c_mel = to_log_mel(&stft_1024_cand);
    let mut mel_l1 = 0.0f64;
    let mut mel_dot = 0.0f64;
    let mut mel_nr = 0.0f64;
    let mut mel_nc = 0.0f64;
    let mut mel_cnt = 0usize;
    for (i, rf) in r_mel.iter().enumerate() {
        let cf = &c_mel[stft_frame_idx(i, r_mel.len(), c_mel.len())];
        for (&rv, &cv) in rf.iter().zip(cf.iter()) {
            mel_l1 += (rv - cv).abs();
            // Shift by +100 dB floor so cosine similarity reflects relative spectral envelope.
            let rpos = (rv + 100.0).max(0.0);
            let cpos = (cv + 100.0).max(0.0);
            mel_dot += rpos * cpos;
            mel_nr += rpos * rpos;
            mel_nc += cpos * cpos;
            mel_cnt += 1;
        }
    }
    let log_mel_l1_db = if mel_cnt > 0 {
        mel_l1 / mel_cnt as f64
    } else {
        0.0
    };
    let log_mel_cosine_sim = if mel_nr > 0.0 && mel_nc > 0.0 {
        mel_dot / (mel_nr.sqrt() * mel_nc.sqrt())
    } else {
        0.0
    };

    // 20 ms RMS envelope correlation across timeline-mapped frames.
    let win_20 = ((sample_rate as usize) * 20) / 1000;
    let frame_rms = |s: &[f32]| -> Vec<f64> {
        if win_20 == 0 || s.len() < win_20 {
            return vec![compute_audio_metrics(s, sample_rate).rms];
        }
        s.chunks_exact(win_20)
            .map(|ch| {
                (ch.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / win_20 as f64).sqrt()
            })
            .collect()
    };
    let env_r = frame_rms(ref_samples);
    let env_c = frame_rms(cand_samples);
    let env_c_aligned: Vec<f64> = (0..env_r.len())
        .map(|i| env_c[stft_frame_idx(i, env_r.len(), env_c.len())])
        .collect();
    let envelope_20ms_corr = vec_pearson(&env_r, &env_c_aligned);

    let (hf_energy_ratio_ref, spectral_flatness_ref) =
        compute_hf_and_flatness(&stft_1024_ref, 1_024, sample_rate);
    let (hf_energy_ratio_cand, spectral_flatness_cand) =
        compute_hf_and_flatness(&stft_1024_cand, 1_024, sample_rate);
    let voiced_periodicity_ref = compute_voiced_periodicity(ref_samples, sample_rate);
    let voiced_periodicity_cand = compute_voiced_periodicity(cand_samples, sample_rate);

    let clean_speech_verdict = cand_metrics.non_empty
        && cand_metrics.non_nan
        && cand_metrics.non_inf
        && cand_metrics.non_silent
        && cand_metrics.clipping_samples == 0
        && (0.45..=2.2).contains(&duration_ratio)
        && cand_metrics.active_frame_ratio >= 0.25
        && hf_energy_ratio_cand <= (hf_energy_ratio_ref * 4.0 + 0.15)
        && spectral_flatness_cand <= 0.45
        && voiced_periodicity_cand >= 0.25;

    Ok(WaveformComparisonReport {
        sample_rate,
        ref_metrics,
        cand_metrics,
        duration_diff_s: round_digits(duration_diff_s, 4),
        duration_ratio: round_digits(duration_ratio, 4),
        exact_length_match,
        aligned_samples: overlap,
        aligned_snr_db,
        aligned_pearson_r,
        prefix_snr_db: round_digits(prefix_snr_db, 3),
        prefix_pearson_r: round_digits(prefix_pearson_r, 6),
        best_lag_samples: best_lag as i64,
        best_lag_snr_db: round_digits(best_snr, 3),
        best_lag_pearson_r: round_digits(best_r, 6),
        stft_spectral_convergence: round_digits(stft_spectral_convergence, 5),
        stft_log_mag_l1_db: round_digits(stft_log_mag_l1_db, 3),
        stft_log_mag_rmse_db: round_digits(stft_log_mag_rmse_db, 3),
        log_mel_l1_db: round_digits(log_mel_l1_db, 3),
        log_mel_cosine_sim: round_digits(log_mel_cosine_sim, 6),
        envelope_20ms_corr: round_digits(envelope_20ms_corr, 6),
        hf_energy_ratio_ref: round_digits(hf_energy_ratio_ref, 5),
        hf_energy_ratio_cand: round_digits(hf_energy_ratio_cand, 5),
        spectral_flatness_ref: round_digits(spectral_flatness_ref, 5),
        spectral_flatness_cand: round_digits(spectral_flatness_cand, 5),
        voiced_periodicity_ref: round_digits(voiced_periodicity_ref, 5),
        voiced_periodicity_cand: round_digits(voiced_periodicity_cand, 5),
        clean_speech_verdict,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_preserves_sine_duration_and_energy() {
        let src_sr = 16_000u32;
        let dur_s = 0.5f64;
        let freq = 440.0f64;
        let n = (src_sr as f64 * dur_s) as usize;
        let input: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * freq * i as f64 / src_sr as f64).sin() as f32 * 0.5)
            .collect();
        let out = resample_windowed_sinc(&input, src_sr, SAMPLE_RATE);
        assert_eq!(out.len(), 12_000);
        let m_in = compute_audio_metrics(&input, src_sr);
        let m_out = compute_audio_metrics(&out, SAMPLE_RATE);
        assert!((m_in.rms - m_out.rms).abs() < 0.02);
        assert!(m_out.non_nan && m_out.non_inf && m_out.non_silent);
    }

    #[test]
    fn wav_roundtrip_pcm16() {
        let path = std::env::temp_dir().join(format!("voice_core_test_{}.wav", std::process::id()));
        let samples: Vec<f32> = (0..2400)
            .map(|i| (2.0 * PI * 300.0 * i as f64 / 24_000.0).sin() as f32 * 0.25)
            .collect();
        write_wav_pcm16(&path, &samples, SAMPLE_RATE).unwrap();
        let (loaded, info) = read_wav_mono_24k(&path, false, 0.01, 80).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(info.source_sample_rate, SAMPLE_RATE);
        assert_eq!(loaded.len(), samples.len());
        let max_err = samples
            .iter()
            .zip(loaded.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3);
    }

    #[test]
    fn wav_bytes_roundtrip_pcm16() {
        let samples: Vec<f32> = (0..2400)
            .map(|i| (2.0 * PI * 300.0 * i as f64 / 24_000.0).sin() as f32 * 0.25)
            .collect();
        let bytes = encode_wav_pcm16_bytes(&samples, SAMPLE_RATE).unwrap();
        let (loaded, info) = read_wav_mono_24k_from_bytes(&bytes, false, 0.01, 80).unwrap();
        assert_eq!(info.source_sample_rate, SAMPLE_RATE);
        assert_eq!(loaded.len(), samples.len());
        let max_err = samples
            .iter()
            .zip(loaded.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3);
    }

    #[test]
    fn compare_waveforms_detects_identical_and_noisy_signals() {
        let n = 12_000usize; // 0.5s at 24 kHz
        let clean: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f64 / SAMPLE_RATE as f64;
                ((2.0 * PI * 180.0 * t).sin() * 0.25 + (2.0 * PI * 360.0 * t).sin() * 0.12) as f32
            })
            .collect();
        let ident = compare_waveforms(&clean, &clean, SAMPLE_RATE).unwrap();
        assert!(ident.exact_length_match);
        assert_eq!(ident.aligned_snr_db, Some(120.0));
        assert_eq!(ident.stft_log_mag_l1_db, 0.0);
        assert!(ident.voiced_periodicity_cand > 0.8);
        assert!(ident.clean_speech_verdict);

        // Deterministic pseudo-white noise should fail flatness/periodicity cleanliness.
        let mut seed = 1234567u64;
        let noisy: Vec<f32> = (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 33) as f32 / (u32::MAX as f32) - 0.5) * 0.4
            })
            .collect();
        let cmp = compare_waveforms(&clean, &noisy, SAMPLE_RATE).unwrap();
        assert!(cmp.aligned_snr_db.unwrap() < 5.0);
        assert!(cmp.spectral_flatness_cand > 0.5);
        assert!(!cmp.clean_speech_verdict);
    }
}
