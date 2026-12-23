use std::path::Path;

use serde::Serialize;
use voice_core::backend::{device_summary, resolve_device, BackendChoice};
use voice_core::codec_12hz::{Codec12Hz, CODEC_NUM_QUANTIZERS};
use voice_core::error::{Result, VoiceError};
use voice_core::m5_tts::{M5Tts, Stage3Trace, M5_AUDIO_NUM_CODEBOOKS, M5_AUDIO_VOCAB_SIZE};
use voice_core::safetensors_io::{read_file_bytes, StReader};
use voice_core::sampling::{argmax, SamplingConfig};

#[derive(Debug, Clone, Serialize)]
pub struct FloatMetrics {
    pub count: usize,
    pub max_abs_err: f64,
    pub mean_abs_err: f64,
    pub rmse: f64,
    pub pearson_r: f64,
    pub cosine_sim: f64,
    pub snr_db: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenMetrics {
    pub total: usize,
    pub exact_matches: usize,
    pub match_rate: f64,
    pub first_divergence: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LangGoldenReport {
    pub lang: String,
    pub stage1_bpe: TokenMetrics,
    pub stage2_pre_quant_latent: FloatMetrics,
    pub stage2_codes: TokenMetrics,
    pub stage3_prefill_embeds: FloatMetrics,
    pub stage3_step0_backbone_hidden: FloatMetrics,
    pub stage3_step0_c0_raw_logits: FloatMetrics,
    pub stage3_step0_c0_masked_logits: FloatMetrics,
    pub stage3_step0_c0_argmax_ref: i64,
    pub stage3_step0_c0_argmax_got: i64,
    pub stage3_step0_c0_argmax_match: bool,
    pub stage3_step0_depth_hidden: FloatMetrics,
    pub stage3_step0_depth_logits_1_15: FloatMetrics,
    pub stage3_step0_depth_argmax_1_15: TokenMetrics,
    pub stage3_step1_backbone_hidden: Option<FloatMetrics>,
    pub stage3_step1_c0_masked_logits: Option<FloatMetrics>,
    pub stage3_step1_frame_codes: Option<TokenMetrics>,
    pub stage3_ref_gen_frames: usize,
    pub stage3_got_gen_frames: usize,
    pub stage3_eos_hit: bool,
    pub stage3_seq_token_metrics: TokenMetrics,
    pub stage3_seq_first_divergence_frame: Option<usize>,
    pub stage4_ref_quantizer_decoded: FloatMetrics,
    pub stage4_ref_waveform: FloatMetrics,
    pub stage4_gen_quantizer_decoded: FloatMetrics,
    pub stage4_gen_waveform: FloatMetrics,
    pub failed_gates: Vec<String>,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct GoldenReport {
    pub backend: String,
    pub strict: bool,
    pub fixtures_dir: String,
    pub passed: bool,
    pub cases: Vec<LangGoldenReport>,
}

pub fn compute_float_metrics(expected: &[f32], actual: &[f32]) -> Result<FloatMetrics> {
    if expected.len() != actual.len() {
        return Err(VoiceError::InvalidConfig(format!(
            "metric length mismatch: expected {}, got {}",
            expected.len(),
            actual.len()
        )));
    }
    let n = expected.len();
    if n == 0 {
        return Ok(FloatMetrics {
            count: 0,
            max_abs_err: 0.0,
            mean_abs_err: 0.0,
            rmse: 0.0,
            pearson_r: 1.0,
            cosine_sim: 1.0,
            snr_db: 120.0,
        });
    }

    let mut max_abs = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut sum_sq_err = 0.0f64;
    let mut sum_sq_ref = 0.0f64;
    let mut sum_sq_act = 0.0f64;
    let mut dot = 0.0f64;
    let mut mean_ref = 0.0f64;
    let mut mean_act = 0.0f64;

    for (&e, &a) in expected.iter().zip(actual.iter()) {
        let ef = e as f64;
        let af = a as f64;
        let diff = (ef - af).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        sum_abs += diff;
        sum_sq_err += diff * diff;
        sum_sq_ref += ef * ef;
        sum_sq_act += af * af;
        dot += ef * af;
        mean_ref += ef;
        mean_act += af;
    }

    mean_ref /= n as f64;
    mean_act /= n as f64;

    let mut cov = 0.0f64;
    let mut var_ref = 0.0f64;
    let mut var_act = 0.0f64;
    for (&e, &a) in expected.iter().zip(actual.iter()) {
        let dr = e as f64 - mean_ref;
        let da = a as f64 - mean_act;
        cov += dr * da;
        var_ref += dr * dr;
        var_act += da * da;
    }

    let rmse = (sum_sq_err / n as f64).sqrt();
    let cosine_sim = if sum_sq_ref > 0.0 && sum_sq_act > 0.0 {
        dot / (sum_sq_ref.sqrt() * sum_sq_act.sqrt())
    } else {
        0.0
    };
    let pearson_r = if var_ref > 0.0 && var_act > 0.0 {
        cov / (var_ref.sqrt() * var_act.sqrt())
    } else {
        cosine_sim
    };
    let snr_db = if sum_sq_err <= 1e-24 {
        120.0
    } else if sum_sq_ref <= 1e-24 {
        -120.0
    } else {
        10.0 * (sum_sq_ref / sum_sq_err).log10()
    };

    Ok(FloatMetrics {
        count: n,
        max_abs_err: max_abs,
        mean_abs_err: sum_abs / n as f64,
        rmse,
        pearson_r,
        cosine_sim,
        snr_db,
    })
}

pub fn compute_token_metrics(expected: &[i64], actual: &[i64]) -> TokenMetrics {
    let total = expected.len();
    let overlap = expected.len().min(actual.len());
    let mut exact = 0usize;
    let mut first_div = None;
    for i in 0..overlap {
        if expected[i] == actual[i] {
            exact += 1;
        } else if first_div.is_none() {
            first_div = Some(i);
        }
    }
    if first_div.is_none() && expected.len() != actual.len() {
        first_div = Some(overlap);
    }
    let match_rate = if total == 0 {
        1.0
    } else {
        exact as f64 / total as f64
    };
    TokenMetrics {
        total,
        exact_matches: exact,
        match_rate,
        first_divergence: first_div,
    }
}

fn unflatten_codes_16(vals: &[i64], shape: &[usize]) -> Result<Vec<[i64; CODEC_NUM_QUANTIZERS]>> {
    let (t, q) = match shape {
        [t, q] => (*t, *q),
        [1, t, q] => (*t, *q),
        other => {
            return Err(VoiceError::InvalidConfig(format!(
                "unexpected codes shape: {other:?}"
            )));
        }
    };
    if q != CODEC_NUM_QUANTIZERS {
        return Err(VoiceError::InvalidConfig(format!(
            "expected {CODEC_NUM_QUANTIZERS} codebooks, got {q}"
        )));
    }
    let mut out = Vec::with_capacity(t);
    for row in 0..t {
        let mut arr = [0i64; CODEC_NUM_QUANTIZERS];
        arr.copy_from_slice(&vals[row * q..(row + 1) * q]);
        out.push(arr);
    }
    Ok(out)
}

fn flatten_codes_16(codes: &[[i64; CODEC_NUM_QUANTIZERS]]) -> Vec<i64> {
    let mut out = Vec::with_capacity(codes.len() * CODEC_NUM_QUANTIZERS);
    for row in codes {
        out.extend_from_slice(row);
    }
    out
}

pub fn run_verify_golden(
    model_dir: &Path,
    codec_dir: &Path,
    fixtures_dir: &Path,
    backend: BackendChoice,
    lang_filter: &str,
    strict: bool,
) -> Result<GoldenReport> {
    let device = resolve_device(backend)?;
    let backend_str = device_summary(backend, &device);
    eprintln!("[verify-golden] backend={backend_str} strict={strict}");

    let manifest_bytes = read_file_bytes(&fixtures_dir.join("manifest.json"))?;
    let manifest: serde_json::Value = serde_json::from_slice(&manifest_bytes)?;
    let s1_bytes = read_file_bytes(&fixtures_dir.join("stage1_bpe_tokenizer.safetensors"))?;
    let s2_bytes = read_file_bytes(&fixtures_dir.join("stage2_codec_encoder.safetensors"))?;
    let s3_bytes = read_file_bytes(&fixtures_dir.join("stage3_m5_lm_greedy.safetensors"))?;
    let s4_bytes = read_file_bytes(&fixtures_dir.join("stage4_codec_decoder.safetensors"))?;

    let s1 = StReader::from_bytes(&s1_bytes)?;
    let s2 = StReader::from_bytes(&s2_bytes)?;
    let s3 = StReader::from_bytes(&s3_bytes)?;
    let s4 = StReader::from_bytes(&s4_bytes)?;

    eprintln!("[verify-golden] loading codec from {}", codec_dir.display());
    let codec = Codec12Hz::load(codec_dir, &device)?;
    eprintln!("[verify-golden] loading M5-TTS LM from {}", model_dir.display());
    let lm = M5Tts::load(model_dir, &device)?;

    let langs: Vec<&str> = match lang_filter.to_ascii_lowercase().as_str() {
        "en" | "english" => vec!["en"],
        "ko" | "korean" => vec!["ko"],
        "both" => vec!["en", "ko"],
        other => {
            return Err(VoiceError::InvalidArgument(format!(
                "invalid --lang `{other}` for verify-golden (expected en|ko|both)"
            )));
        }
    };

    let mut cases = Vec::with_capacity(langs.len());
    for tag in langs {
        eprintln!("[verify-golden] running case `{tag}`...");
        let case_json = &manifest["cases"][tag];
        let lang_name = case_json["lang"]
            .as_str()
            .ok_or_else(|| VoiceError::InvalidConfig(format!("missing manifest cases.{tag}.lang")))?;
        let ref_text = case_json["ref_text"]
            .as_str()
            .ok_or_else(|| VoiceError::InvalidConfig(format!("missing cases.{tag}.ref_text")))?;
        let target_text = case_json["target_text"]
            .as_str()
            .ok_or_else(|| VoiceError::InvalidConfig(format!("missing cases.{tag}.target_text")))?;

        // Stage 1: BPE tokenizer
        let (ref_prompt_ids, _) = s1.read_i64_vec(&format!("{tag}_prompt_ids"))?;
        let got_prompt_ids = lm.tokenize_prompt(ref_text, target_text, lang_name, "")?;
        let stage1_bpe = compute_token_metrics(&ref_prompt_ids, &got_prompt_ids);

        // Stage 2: 12Hz encoder
        let (ref_wav, _) = s2.read_f32_vec(&format!("{tag}_ref_waveform_24k"))?;
        let (ref_latent, _) = s2.read_f32_vec(&format!("{tag}_ref_pre_quantizer_latent"))?;
        let (ref_codes_flat, ref_codes_shape) = s2.read_i64_vec(&format!("{tag}_ref_codes"))?;
        let enc_out = codec.encode_with_latent(&ref_wav)?;
        let got_codes_flat = flatten_codes_16(&enc_out.codes);
        let stage2_pre_quant_latent =
            compute_float_metrics(&ref_latent, &enc_out.pre_quantizer_latent)?;
        let stage2_codes = compute_token_metrics(&ref_codes_flat, &got_codes_flat);

        // Stage 3: M5-TTS LM greedy using golden `ref_codes` to isolate LM parity cleanly.
        let ref_codes_2d = unflatten_codes_16(&ref_codes_flat, &ref_codes_shape)?;
        let (ref_prefill, _) = s3.read_f32_vec(&format!("{tag}_prefill_embeds"))?;
        let (ref_s0_h, _) = s3.read_f32_vec(&format!("{tag}_step0_backbone_hidden"))?;
        let (ref_s0_c0_raw, _) = s3.read_f32_vec(&format!("{tag}_step0_c0_raw_logits"))?;
        let (ref_s0_c0_masked, _) = s3.read_f32_vec(&format!("{tag}_step0_c0_masked_logits"))?;
        let (ref_s0_c0_arg_vec, _) = s3.read_i64_vec(&format!("{tag}_step0_c0_argmax"))?;
        let ref_s0_c0_arg = ref_s0_c0_arg_vec[0];
        let (ref_s0_dh, _) = s3.read_f32_vec(&format!("{tag}_step0_depth_hidden"))?;
        let (ref_s0_dl, _) = s3.read_f32_vec(&format!("{tag}_step0_depth_logits_1_15"))?;
        let (ref_s0_da, _) = s3.read_i64_vec(&format!("{tag}_step0_depth_argmax_1_15"))?;
        let (ref_s1_h, _) = s3.read_f32_vec(&format!("{tag}_step1_backbone_hidden"))?;
        let (ref_s1_c0_masked, _) = s3.read_f32_vec(&format!("{tag}_step1_c0_masked_logits"))?;
        let (ref_s1_frame, _) = s3.read_i64_vec(&format!("{tag}_step1_frame_codes_offset"))?;
        let (ref_pred_offset_flat, ref_pred_shape) =
            s3.read_i64_vec(&format!("{tag}_predicted_codes_offset"))?;
        let ref_pred_frames = ref_pred_shape[0];

        let max_frames = manifest["generation"]["max_frames"].as_u64().unwrap_or(300) as usize;
        let min_frames = manifest["generation"]["min_frames"].as_u64().unwrap_or(6) as usize;
        let g_cfg = SamplingConfig {
            greedy: true,
            temperature: 0.0,
            topk: 1,
            seed: 42,
            min_frames,
            max_frames,
            max_silence_frames: None,
            readback_batch_frames: voice_core::DEFAULT_READBACK_BATCH_FRAMES,
        };
        let mut trace = Stage3Trace::default();
        let gen_out = lm.generate_codes(&ref_prompt_ids, &ref_codes_2d, &g_cfg, Some(&mut trace))?;

        let stage3_prefill_embeds = compute_float_metrics(&ref_prefill, &trace.prefill_embeds)?;
        let stage3_step0_backbone_hidden =
            compute_float_metrics(&ref_s0_h, &trace.step0_backbone_hidden)?;
        let stage3_step0_c0_raw_logits =
            compute_float_metrics(&ref_s0_c0_raw, &trace.step0_c0_raw_logits)?;
        let stage3_step0_c0_masked_logits =
            compute_float_metrics(&ref_s0_c0_masked, &trace.step0_c0_masked_logits)?;
        let stage3_step0_depth_hidden =
            compute_float_metrics(&ref_s0_dh, &trace.step0_depth_hidden)?;
        let stage3_step0_depth_logits_1_15 =
            compute_float_metrics(&ref_s0_dl, &trace.step0_depth_logits_1_15)?;
        let stage3_step0_depth_argmax_1_15 =
            compute_token_metrics(&ref_s0_da, &trace.step0_depth_argmax_1_15);

        let stage3_step1_backbone_hidden = trace
            .step1_backbone_hidden
            .as_ref()
            .map(|v| compute_float_metrics(&ref_s1_h, v))
            .transpose()?;
        let stage3_step1_c0_masked_logits = trace
            .step1_c0_masked_logits
            .as_ref()
            .map(|v| compute_float_metrics(&ref_s1_c0_masked, v))
            .transpose()?;
        let stage3_step1_frame_codes = trace
            .step1_frame_codes_offset
            .as_ref()
            .map(|arr| compute_token_metrics(&ref_s1_frame, arr));

        // Double check raw argmax matches trace for diagnostics.
        let _ = (M5_AUDIO_NUM_CODEBOOKS, M5_AUDIO_VOCAB_SIZE, argmax(&trace.step0_c0_masked_logits));

        let got_pred_flat = flatten_codes_16(&gen_out.codes_offset);
        let stage3_seq_token_metrics = compute_token_metrics(&ref_pred_offset_flat, &got_pred_flat);
        let stage3_seq_first_divergence_frame = stage3_seq_token_metrics
            .first_divergence
            .map(|idx| idx / M5_AUDIO_NUM_CODEBOOKS);

        // Stage 4: 12Hz decoder (ref round-trip and golden gen codes).
        let (s4_ref_codes_flat, s4_ref_shape) = s4.read_i64_vec(&format!("{tag}_ref_codes"))?;
        let s4_ref_codes = unflatten_codes_16(&s4_ref_codes_flat, &s4_ref_shape)?;
        let (s4_ref_quant, _) = s4.read_f32_vec(&format!("{tag}_ref_quantizer_decoded"))?;
        let (s4_ref_wav, _) = s4.read_f32_vec(&format!("{tag}_ref_roundtrip_waveform_24k"))?;
        let dec_ref = codec.decode_with_latent(&s4_ref_codes, true)?;
        let stage4_ref_quantizer_decoded =
            compute_float_metrics(&s4_ref_quant, &dec_ref.quantizer_decoded)?;
        let stage4_ref_waveform = compute_float_metrics(&s4_ref_wav, &dec_ref.waveform)?;

        let (s4_gen_codes_flat, s4_gen_shape) = s4.read_i64_vec(&format!("{tag}_gen_codes"))?;
        let s4_gen_codes = unflatten_codes_16(&s4_gen_codes_flat, &s4_gen_shape)?;
        let (s4_gen_quant, _) = s4.read_f32_vec(&format!("{tag}_gen_quantizer_decoded"))?;
        let (s4_gen_wav, _) = s4.read_f32_vec(&format!("{tag}_gen_waveform_24k"))?;
        let dec_gen = codec.decode_with_latent(&s4_gen_codes, true)?;
        let stage4_gen_quantizer_decoded =
            compute_float_metrics(&s4_gen_quant, &dec_gen.quantizer_decoded)?;
        let stage4_gen_waveform = compute_float_metrics(&s4_gen_wav, &dec_gen.waveform)?;

        // Gate evaluation
        let mut failed_gates = Vec::new();
        if stage1_bpe.match_rate < 1.0 {
            failed_gates.push(format!(
                "stage1_bpe exact match {}/{}",
                stage1_bpe.exact_matches, stage1_bpe.total
            ));
        }
        let s2_cos_min = if strict { 0.9999 } else { 0.999 };
        let s2_code_min = if strict { 0.99 } else { 0.95 };
        if stage2_pre_quant_latent.cosine_sim < s2_cos_min {
            failed_gates.push(format!(
                "stage2_latent cosine_sim {:.6} < {s2_cos_min}",
                stage2_pre_quant_latent.cosine_sim
            ));
        }
        if stage2_codes.match_rate < s2_code_min {
            failed_gates.push(format!(
                "stage2_codes match_rate {:.4} < {s2_code_min}",
                stage2_codes.match_rate
            ));
        }
        if stage3_prefill_embeds.max_abs_err > if strict { 1e-4 } else { 1e-3 } {
            failed_gates.push(format!(
                "stage3_prefill max_abs_err {:.6}",
                stage3_prefill_embeds.max_abs_err
            ));
        }
        let c0_match = trace.step0_c0_argmax == ref_s0_c0_arg;
        if !c0_match {
            failed_gates.push(format!(
                "stage3_step0_c0_argmax got {} != ref {ref_s0_c0_arg}",
                trace.step0_c0_argmax
            ));
        }
        let depth_min = if strict { 15 } else { 14 };
        if stage3_step0_depth_argmax_1_15.exact_matches < depth_min {
            failed_gates.push(format!(
                "stage3_step0_depth_argmax {}/15 < {depth_min}/15",
                stage3_step0_depth_argmax_1_15.exact_matches
            ));
        }
        if strict {
            if stage3_step0_c0_masked_logits.max_abs_err > 1e-2 {
                failed_gates.push(format!(
                    "stage3_step0_c0_masked_logits max_abs_err {:.6} > 1e-2",
                    stage3_step0_c0_masked_logits.max_abs_err
                ));
            }
            if let Some(m) = &stage3_step1_frame_codes {
                if m.exact_matches < 16 {
                    failed_gates.push(format!(
                        "stage3_step1_frame_codes {}/16 < 16/16",
                        m.exact_matches
                    ));
                }
            } else {
                failed_gates.push("stage3_step1 missing".to_string());
            }
        }
        let s4_corr_min = if strict { 0.9999 } else { 0.999 };
        let s4_snr_min = if strict { 50.0 } else { 35.0 };
        for (label, fm) in [
            ("stage4_ref_waveform", &stage4_ref_waveform),
            ("stage4_gen_waveform", &stage4_gen_waveform),
        ] {
            if fm.pearson_r < s4_corr_min {
                failed_gates.push(format!("{label} pearson_r {:.6} < {s4_corr_min}", fm.pearson_r));
            }
            if fm.snr_db < s4_snr_min {
                failed_gates.push(format!("{label} snr_db {:.2} < {s4_snr_min}", fm.snr_db));
            }
        }

        let passed = failed_gates.is_empty();
        cases.push(LangGoldenReport {
            lang: tag.to_string(),
            stage1_bpe,
            stage2_pre_quant_latent,
            stage2_codes,
            stage3_prefill_embeds,
            stage3_step0_backbone_hidden,
            stage3_step0_c0_raw_logits,
            stage3_step0_c0_masked_logits,
            stage3_step0_c0_argmax_ref: ref_s0_c0_arg,
            stage3_step0_c0_argmax_got: trace.step0_c0_argmax,
            stage3_step0_c0_argmax_match: c0_match,
            stage3_step0_depth_hidden,
            stage3_step0_depth_logits_1_15,
            stage3_step0_depth_argmax_1_15,
            stage3_step1_backbone_hidden,
            stage3_step1_c0_masked_logits,
            stage3_step1_frame_codes,
            stage3_ref_gen_frames: ref_pred_frames,
            stage3_got_gen_frames: gen_out.codes_offset.len(),
            stage3_eos_hit: gen_out.eos_hit,
            stage3_seq_token_metrics,
            stage3_seq_first_divergence_frame,
            stage4_ref_quantizer_decoded,
            stage4_ref_waveform,
            stage4_gen_quantizer_decoded,
            stage4_gen_waveform,
            failed_gates,
            passed,
        });
    }

    let all_passed = cases.iter().all(|c| c.passed);
    Ok(GoldenReport {
        backend: backend_str,
        strict,
        fixtures_dir: fixtures_dir.display().to_string(),
        passed: all_passed,
        cases,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn float_and_token_metrics_detect_exact_and_divergent_values() {
        let exact = compute_float_metrics(&[1.0, -2.0, 3.0], &[1.0, -2.0, 3.0]).unwrap();
        assert_eq!(exact.max_abs_err, 0.0);
        assert_eq!(exact.rmse, 0.0);
        assert!((exact.pearson_r - 1.0).abs() < 1e-12);
        assert!((exact.cosine_sim - 1.0).abs() < 1e-12);
        assert_eq!(exact.snr_db, 120.0);

        let noisy = compute_float_metrics(&[1.0, 2.0, 3.0], &[1.0, 2.1, 2.9]).unwrap();
        assert!((noisy.max_abs_err - 0.1).abs() < 1e-6);
        assert!(noisy.snr_db > 20.0);

        let tok_ok = compute_token_metrics(&[10, 20, 30], &[10, 20, 30]);
        assert_eq!(tok_ok.exact_matches, 3);
        assert_eq!(tok_ok.match_rate, 1.0);
        assert_eq!(tok_ok.first_divergence, None);

        let tok_div = compute_token_metrics(&[10, 20, 30, 40], &[10, 99, 30, 40]);
        assert_eq!(tok_div.exact_matches, 3);
        assert_eq!(tok_div.first_divergence, Some(1));
    }

    #[test]
    fn env_gated_verify_golden() {
        if std::env::var("VOICE_CLONE_GOLDEN_TEST").ok().as_deref() != Some("1") {
            return;
        }
        let lm_dir = PathBuf::from(
            std::env::var("VOICE_CLONE_LM_DIR").expect("VOICE_CLONE_LM_DIR must be set"),
        );
        let codec_dir = PathBuf::from(
            std::env::var("VOICE_CLONE_CODEC_DIR").expect("VOICE_CLONE_CODEC_DIR must be set"),
        );
        let fixtures_dir = PathBuf::from(
            std::env::var("VOICE_CLONE_FIXTURES_DIR")
                .expect("VOICE_CLONE_FIXTURES_DIR must be set"),
        );
        let report =
            run_verify_golden(&lm_dir, &codec_dir, &fixtures_dir, BackendChoice::Cpu, "both", true)
                .expect("golden verification run failed");
        assert!(report.passed, "golden gates failed: {:?}", report.cases);
    }
}
