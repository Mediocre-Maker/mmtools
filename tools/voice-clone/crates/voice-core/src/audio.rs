use std::f64::consts::PI;
use std::path::Path;

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use serde::{Deserialize, Serialize};

use crate::error::{Result, VoiceError};

/// Shared 12Hz codec audio sample rate (Hz).
pub const SAMPLE_RATE: u32 = 24_000;

/// Shared 12Hz codec hop length (samples per 12.5 Hz frame).
pub const HOP_LENGTH: usize = 1_920;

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
    writer
        .finalize()
        .map_err(|e| VoiceError::Audio(e.to_string()))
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
}
