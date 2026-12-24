use std::path::Path;

use serde::Serialize;
use voice_core::backend::{device_summary, resolve_device, BackendChoice};
use voice_core::codec_12hz::{Codec12Hz, CODEC_NUM_QUANTIZERS};
use voice_core::error::{Result, VoiceError};
use voice_core::gpt_sovits::{gsv_preprocess_text, gsv_zero_bert_shape, GptSovitsModel};
use voice_core::gsv_sovits::GptSovitsStage4Trace;
use voice_core::gsv_sv::{
    compute_kaldi_fbank_80, compute_linear_spectrogram_32k, slice_spec_704,
};
use voice_core::gsv_t2s::{GptSovitsSamplingConfig, GptSovitsStage3Trace};
use voice_core::m5_tts::{M5Tts, Stage3Trace, M5_AUDIO_NUM_CODEBOOKS, M5_AUDIO_VOCAB_SIZE};
use voice_core::qwen3_tts::{
    compute_icl_cut_samples, resolve_qwen3_language, Qwen3CloneMode, Qwen3SamplingConfig,
    Qwen3Stage3Trace, Qwen3Tts, QWEN3_NUM_CODE_GROUPS,
};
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

#[derive(Debug, Clone, Serialize)]
pub struct Qwen3CaseGoldenReport {
    pub case_id: String,
    pub mode: String,
    pub language: String,
    pub stage1_assistant_input_ids: TokenMetrics,
    pub stage1_role_prefix_ids: TokenMetrics,
    pub stage1_target_body_ids: TokenMetrics,
    pub stage1_language_id_match: bool,
    pub stage1_ref_full_ids: Option<TokenMetrics>,
    pub stage1_ref_body_ids: Option<TokenMetrics>,
    pub stage2a_mel: FloatMetrics,
    pub stage2a_xvector: FloatMetrics,
    pub stage2b_pre_quant_latent: FloatMetrics,
    pub stage2b_ref_codes: TokenMetrics,
    pub stage3_prefill_embeds: FloatMetrics,
    pub stage3_trailing_text_hidden: FloatMetrics,
    pub stage3_step0_talker_hidden: FloatMetrics,
    pub stage3_step0_c0_raw_logits: FloatMetrics,
    pub stage3_step0_c0_active_logits: FloatMetrics,
    pub stage3_step0_c0_argmax_ref: i64,
    pub stage3_step0_c0_argmax_got: i64,
    pub stage3_step0_c0_argmax_match: bool,
    pub stage3_step0_c0_top2_margin_ref: f64,
    pub stage3_step0_cp_hidden_1_15: FloatMetrics,
    pub stage3_step0_cp_logits_1_15: FloatMetrics,
    pub stage3_step0_cp_argmax_1_15: TokenMetrics,
    pub stage3_step1_talker_hidden: Option<FloatMetrics>,
    pub stage3_step1_c0_active_logits: Option<FloatMetrics>,
    pub stage3_step1_frame_codes: Option<TokenMetrics>,
    pub stage3_step2_c0_active_and_eos_logits: Option<FloatMetrics>,
    pub stage3_ref_gen_frames: usize,
    pub stage3_got_gen_frames: usize,
    pub stage3_ref_eos_hit: bool,
    pub stage3_got_eos_hit: bool,
    pub stage3_seq_token_metrics: TokenMetrics,
    pub stage3_seq_first_divergence_frame: Option<usize>,
    pub stage3_seq_first_divergence_group: Option<usize>,
    pub stage4_gen_quantizer_decoded: FloatMetrics,
    pub stage4_full_waveform: FloatMetrics,
    pub stage4_gen_waveform_exact_len: bool,
    pub stage4_gen_waveform: FloatMetrics,
    pub failed_gates: Vec<String>,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Qwen3GoldenReport {
    pub model: String,
    pub backend: String,
    pub strict: bool,
    pub fixtures_dir: String,
    pub passed: bool,
    pub cases: Vec<Qwen3CaseGoldenReport>,
}

fn top2_margin(logits: &[f32]) -> f64 {
    let mut best = f64::NEG_INFINITY;
    let mut second = f64::NEG_INFINITY;
    for &v in logits {
        let vf = v as f64;
        if !vf.is_finite() {
            continue;
        }
        if vf > best {
            second = best;
            best = vf;
        } else if vf > second {
            second = vf;
        }
    }
    if best.is_finite() && second.is_finite() {
        best - second
    } else {
        0.0
    }
}

pub fn run_verify_golden_qwen3(
    model_dir: &Path,
    codec_dir: &Path,
    fixtures_dir: &Path,
    backend: BackendChoice,
    lang_filter: &str,
    mode_filter: Option<Qwen3CloneMode>,
    strict: bool,
) -> Result<Qwen3GoldenReport> {
    let device = resolve_device(backend)?;
    let backend_str = device_summary(backend, &device);
    eprintln!("[verify-golden-qwen3] backend={backend_str} strict={strict}");

    let all_cases = ["en_xvector", "en_icl", "ko_xvector", "ko_icl"];
    let lf = lang_filter.trim().to_ascii_lowercase();
    let selected: Vec<&str> = all_cases
        .into_iter()
        .filter(|cid| {
            let is_en = cid.starts_with("en_");
            let is_ko = cid.starts_with("ko_");
            let is_icl = cid.ends_with("_icl");
            let lang_ok = match lf.as_str() {
                "both" | "all" => true,
                "en" | "english" => is_en,
                "ko" | "korean" => is_ko,
                exact => *cid == exact,
            };
            let mode_ok = match mode_filter {
                None => true,
                Some(Qwen3CloneMode::Xvector) => !is_icl,
                Some(Qwen3CloneMode::Icl) => is_icl,
            };
            lang_ok && mode_ok
        })
        .collect();
    if selected.is_empty() {
        return Err(VoiceError::InvalidArgument(format!(
            "no Qwen3-TTS Golden cases matched --lang={lang_filter} --mode={mode_filter:?}"
        )));
    }

    eprintln!("[verify-golden-qwen3] loading codec from {}", codec_dir.display());
    let codec = Codec12Hz::load(codec_dir, &device)?;
    eprintln!("[verify-golden-qwen3] loading Qwen3-TTS from {}", model_dir.display());
    let model = Qwen3Tts::load(model_dir, &device)?;

    let mut reports = Vec::with_capacity(selected.len());
    for cid in selected {
        eprintln!("[verify-golden-qwen3] running case `{cid}`...");
        let case_dir = fixtures_dir.join(cid);
        let manifest: serde_json::Value =
            serde_json::from_slice(&read_file_bytes(&case_dir.join("manifest.json"))?)?;
        let s1_bytes = read_file_bytes(&case_dir.join("stage1_bpe_tokenizer.safetensors"))?;
        let s1 = StReader::from_bytes(&s1_bytes)?;
        let s2a_bytes = read_file_bytes(&case_dir.join("stage2a_speaker_encoder.safetensors"))?;
        let s2a = StReader::from_bytes(&s2a_bytes)?;
        let s2b_bytes = read_file_bytes(&case_dir.join("stage2b_codec_encoder.safetensors"))?;
        let s2b = StReader::from_bytes(&s2b_bytes)?;
        let s3_bytes = read_file_bytes(&case_dir.join("stage3_talker_greedy.safetensors"))?;
        let s3 = StReader::from_bytes(&s3_bytes)?;
        let s4_bytes = read_file_bytes(&case_dir.join("stage4_codec_decoder.safetensors"))?;
        let s4 = StReader::from_bytes(&s4_bytes)?;

        let mode_str = manifest["mode"]
            .as_str()
            .ok_or_else(|| VoiceError::InvalidConfig(format!("{cid}: missing mode")))?;
        let mode = match mode_str {
            "xvector" => Qwen3CloneMode::Xvector,
            "icl" => Qwen3CloneMode::Icl,
            other => {
                return Err(VoiceError::InvalidConfig(format!(
                    "{cid}: invalid mode {other}"
                )));
            }
        };
        let lang_str = manifest["language"]
            .as_str()
            .ok_or_else(|| VoiceError::InvalidConfig(format!("{cid}: missing language")))?;
        let target_text = manifest["target_text"]
            .as_str()
            .ok_or_else(|| VoiceError::InvalidConfig(format!("{cid}: missing target_text")))?;
        let ref_text_opt = manifest["ref_text"].as_str();
        let rep_pen = manifest["repetition_penalty"].as_f64().unwrap_or(1.05) as f32;
        let max_new_tokens = manifest["max_new_tokens_used"].as_u64().unwrap_or(160) as usize;
        let ref_gen_frames = manifest["gen_frames"].as_u64().unwrap_or(0) as usize;
        let ref_eos_hit = manifest["eos_hit"].as_bool().unwrap_or(false);

        // Stage 1: BPE tokenization & language ID
        let (ref_asst_ids, _) = s1.read_i64_vec("assistant_input_ids")?;
        let (ref_role_ids, _) = s1.read_i64_vec("role_prefix_ids")?;
        let (ref_body_ids, _) = s1.read_i64_vec("target_body_ids")?;
        let (ref_lang_vec, _) = s1.read_i64_vec("language_id")?;
        let (_, resolved_lid) = resolve_qwen3_language(lang_str, &model.config)?;
        let got_lid = resolved_lid.unwrap_or(-1);
        let target_toks = model.tokenize_target(target_text)?;
        let stage1_assistant_input_ids =
            compute_token_metrics(&ref_asst_ids, &target_toks.assistant_input_ids);
        let stage1_role_prefix_ids =
            compute_token_metrics(&ref_role_ids, &target_toks.role_prefix_ids);
        let stage1_target_body_ids =
            compute_token_metrics(&ref_body_ids, &target_toks.target_body_ids);
        let stage1_language_id_match = got_lid == ref_lang_vec[0];

        let (ref_toks_opt, stage1_ref_full_ids, stage1_ref_body_ids) = if mode == Qwen3CloneMode::Icl {
            let rt = ref_text_opt.ok_or_else(|| {
                VoiceError::InvalidConfig(format!("{cid}: missing ref_text for ICL"))
            })?;
            let (exp_rf, _) = s1.read_i64_vec("ref_full_ids")?;
            let (exp_rb, _) = s1.read_i64_vec("ref_body_ids")?;
            let got_r = model.tokenize_ref(rt)?;
            let m_full = compute_token_metrics(&exp_rf, &got_r.ref_full_ids);
            let m_body = compute_token_metrics(&exp_rb, &got_r.ref_body_ids);
            (Some(got_r), Some(m_full), Some(m_body))
        } else {
            (None, None, None)
        };

        // Stage 2a: Slaney mel + ECAPA-TDNN x-vector
        let (ref_wav_24k, _) = s2a.read_f32_vec("ref_waveform_24k")?;
        let (ref_mel, _) = s2a.read_f32_vec("ref_mel_spectrogram")?;
        let (ref_xvec, _) = s2a.read_f32_vec("xvector_embedding")?;
        let (got_xvec_t, got_mel, _) = model.extract_speaker_embedding(&ref_wav_24k)?;
        let got_xvec = got_xvec_t
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| VoiceError::Safetensors(format!("xvec readout: {e:?}")))?;
        let stage2a_mel = compute_float_metrics(&ref_mel, &got_mel)?;
        let stage2a_xvector = compute_float_metrics(&ref_xvec, &got_xvec)?;

        // Stage 2b: Shared 12Hz encoder latent & ref codes
        let (ref_latent, _) = s2b.read_f32_vec("ref_pre_quantizer_latent")?;
        let (ref_codes_flat, ref_codes_shape) = s2b.read_i64_vec("ref_codes")?;
        let enc_out = codec.encode_with_latent(&ref_wav_24k)?;
        let got_codes_flat = flatten_codes_16(&enc_out.codes);
        let stage2b_pre_quant_latent =
            compute_float_metrics(&ref_latent, &enc_out.pre_quantizer_latent)?;
        let stage2b_ref_codes = compute_token_metrics(&ref_codes_flat, &got_codes_flat);

        // Stage 3: Greedy Talker + 5-layer Code Predictor using golden x-vector & ref_codes to isolate LM parity.
        let ref_codes_2d = unflatten_codes_16(&ref_codes_flat, &ref_codes_shape)?;
        let golden_xvec_t = model.speaker_embedding_from_slice(&ref_xvec)?;

        let (exp_prefill, _) = s3.read_f32_vec("prefill_embeds")?;
        let (exp_trailing, _) = s3.read_f32_vec("trailing_text_hidden")?;
        let (exp_s0_h, _) = s3.read_f32_vec("step0_talker_hidden")?;
        let (exp_s0_raw, _) = s3.read_f32_vec("step0_c0_raw_logits")?;
        let (exp_s0_act, _) = s3.read_f32_vec("step0_c0_active_logits")?;
        let (exp_s0_arg_vec, _) = s3.read_i64_vec("step0_c0_argmax")?;
        let exp_s0_arg = exp_s0_arg_vec[0];
        let (exp_cp_h, _) = s3.read_f32_vec("step0_cp_hidden_1_15")?;
        let (exp_cp_l, _) = s3.read_f32_vec("step0_cp_logits_1_15")?;
        let (exp_cp_a, _) = s3.read_i64_vec("step0_cp_argmax_1_15")?;
        let (exp_s1_h, _) = s3.read_f32_vec("step1_talker_hidden")?;
        let (exp_s1_act, _) = s3.read_f32_vec("step1_c0_active_logits")?;
        let (exp_s1_frame, _) = s3.read_i64_vec("step1_frame_codes")?;
        let (exp_s2_ae, _) = s3.read_f32_vec("step2_c0_active_and_eos_logits")?;
        let (exp_gen_codes_flat, _) = s3.read_i64_vec("generated_codec_ids")?;

        let g_cfg = Qwen3SamplingConfig {
            do_sample: false,
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            repetition_penalty: rep_pen,
            subtalker_dosample: false,
            subtalker_temperature: 0.0,
            subtalker_top_k: 1,
            subtalker_top_p: 1.0,
            min_new_tokens: 2,
            max_new_tokens,
            seed: 42,
            readback_batch_frames: voice_core::DEFAULT_READBACK_BATCH_FRAMES,
        };
        let mut trace = Qwen3Stage3Trace::default();
        let gen_out = model.generate_codes(
            mode,
            &target_toks,
            ref_toks_opt.as_ref(),
            &golden_xvec_t,
            if mode == Qwen3CloneMode::Icl {
                Some(&ref_codes_2d)
            } else {
                None
            },
            resolved_lid,
            &g_cfg,
            Some(&mut trace),
        )?;

        let stage3_prefill_embeds = compute_float_metrics(&exp_prefill, &trace.prefill_embeds)?;
        let stage3_trailing_text_hidden =
            compute_float_metrics(&exp_trailing, &trace.trailing_text_hidden)?;
        let stage3_step0_talker_hidden =
            compute_float_metrics(&exp_s0_h, &trace.step0_talker_hidden)?;
        let stage3_step0_c0_raw_logits =
            compute_float_metrics(&exp_s0_raw, &trace.step0_c0_raw_logits)?;
        let stage3_step0_c0_active_logits =
            compute_float_metrics(&exp_s0_act, &trace.step0_c0_active_logits)?;
        let stage3_step0_c0_argmax_match = trace.step0_c0_argmax == exp_s0_arg;
        let stage3_step0_c0_top2_margin_ref = top2_margin(&exp_s0_act);
        let stage3_step0_cp_hidden_1_15 =
            compute_float_metrics(&exp_cp_h, &trace.step0_cp_hidden_1_15)?;
        let stage3_step0_cp_logits_1_15 =
            compute_float_metrics(&exp_cp_l, &trace.step0_cp_logits_1_15)?;
        let stage3_step0_cp_argmax_1_15 =
            compute_token_metrics(&exp_cp_a, &trace.step0_cp_argmax_1_15);
        let stage3_step1_talker_hidden = trace
            .step1_talker_hidden
            .as_ref()
            .map(|v| compute_float_metrics(&exp_s1_h, v))
            .transpose()?;
        let stage3_step1_c0_active_logits = trace
            .step1_c0_active_logits
            .as_ref()
            .map(|v| compute_float_metrics(&exp_s1_act, v))
            .transpose()?;
        let stage3_step1_frame_codes = trace
            .step1_frame_codes
            .as_ref()
            .map(|arr| compute_token_metrics(&exp_s1_frame, arr));
        let stage3_step2_c0_active_and_eos_logits = trace
            .step2_c0_active_and_eos_logits
            .as_ref()
            .map(|v| compute_float_metrics(&exp_s2_ae, v))
            .transpose()?;

        let got_gen_codes_flat = flatten_codes_16(&gen_out.codec_codes);
        let stage3_seq_token_metrics =
            compute_token_metrics(&exp_gen_codes_flat, &got_gen_codes_flat);
        let stage3_seq_first_divergence_frame = stage3_seq_token_metrics
            .first_divergence
            .map(|i| i / QWEN3_NUM_CODE_GROUPS);
        let stage3_seq_first_divergence_group = stage3_seq_token_metrics
            .first_divergence
            .map(|i| i % QWEN3_NUM_CODE_GROUPS);

        // Stage 4: Shared 12Hz decoder & ICL trim formula
        let (s4_in_flat, s4_in_shape) = s4.read_i64_vec("decode_input_codes")?;
        let s4_in_codes = unflatten_codes_16(&s4_in_flat, &s4_in_shape)?;
        let (s4_quant, _) = s4.read_f32_vec("gen_quantizer_decoded")?;
        let (s4_full_wav, _) = s4.read_f32_vec("decoded_full_waveform_24k")?;
        let (s4_gen_wav, _) = s4.read_f32_vec("gen_waveform_24k")?;
        let dec_out = codec.decode_with_latent(&s4_in_codes, true)?;
        let stage4_gen_quantizer_decoded =
            compute_float_metrics(&s4_quant, &dec_out.quantizer_decoded)?;
        let stage4_full_waveform = compute_float_metrics(&s4_full_wav, &dec_out.waveform)?;
        let trimmed_wav = if mode == Qwen3CloneMode::Icl {
            let cut = compute_icl_cut_samples(
                ref_codes_2d.len(),
                s4_in_codes.len(),
                dec_out.waveform.len(),
            );
            &dec_out.waveform[cut.min(dec_out.waveform.len())..]
        } else {
            dec_out.waveform.as_slice()
        };
        let stage4_gen_waveform_exact_len = trimmed_wav.len() == s4_gen_wav.len();
        let stage4_gen_waveform = compute_float_metrics(&s4_gen_wav, trimmed_wav)?;

        // Gate evaluation
        let mut failed_gates = Vec::new();
        if stage1_assistant_input_ids.match_rate < 1.0
            || stage1_role_prefix_ids.match_rate < 1.0
            || stage1_target_body_ids.match_rate < 1.0
            || !stage1_language_id_match
        {
            failed_gates.push("stage1 target tokenization or language_id mismatch".to_string());
        }
        if let Some(m) = &stage1_ref_full_ids {
            if m.match_rate < 1.0 {
                failed_gates.push("stage1_ref_full_ids mismatch".to_string());
            }
        }
        if let Some(m) = &stage1_ref_body_ids {
            if m.match_rate < 1.0 {
                failed_gates.push("stage1_ref_body_ids mismatch".to_string());
            }
        }

        // `audio.rs` uses an FP64 radix-2 FFT whereas PyTorch `torch.stft` runs in FP32.
        // Near the `1e-5` log floor, d/dx ln(x) = 1/x amplifies ~1e-7 relative FP32 FFT
        // rounding to ~1.1e-3 on single near-silent high-frequency bins (matching
        // `torch.stft(float64)` vs `torch.stft(float32)` max_abs=1.19e-3), while overall
        // mean_abs <= 5.7e-6 and SNR >= 107 dB.
        let mel_cos_min = if strict { 0.999999 } else { 0.9999 };
        let mel_snr_min = if strict { 95.0 } else { 60.0 };
        let mel_mean_err_max = if strict { 2e-5 } else { 2e-4 };
        let mel_err_max = if strict { 2e-3 } else { 1e-2 };
        if stage2a_mel.cosine_sim < mel_cos_min
            || stage2a_mel.max_abs_err > mel_err_max
            || stage2a_mel.mean_abs_err > mel_mean_err_max
            || stage2a_mel.snr_db < mel_snr_min
        {
            failed_gates.push(format!(
                "stage2a_mel failed (max_abs={:.6}, mean_abs={:.2e}, cos={:.6}, snr={:.2})",
                stage2a_mel.max_abs_err,
                stage2a_mel.mean_abs_err,
                stage2a_mel.cosine_sim,
                stage2a_mel.snr_db
            ));
        }

        let xvec_cos_min = if strict { 0.99999 } else { 0.9999 };
        let xvec_err_max = if strict { 2e-3 } else { 1e-2 };
        let xvec_snr_min = if strict { 70.0 } else { 50.0 };
        if stage2a_xvector.cosine_sim < xvec_cos_min
            || stage2a_xvector.max_abs_err > xvec_err_max
            || stage2a_xvector.snr_db < xvec_snr_min
        {
            failed_gates.push(format!(
                "stage2a_xvector failed (max_abs={:.6}, cos={:.6}, snr={:.2})",
                stage2a_xvector.max_abs_err, stage2a_xvector.cosine_sim, stage2a_xvector.snr_db
            ));
        }

        let s2b_cos_min = if strict { 0.9999 } else { 0.999 };
        let s2b_code_min = if strict { 0.99 } else { 0.95 };
        if stage2b_pre_quant_latent.cosine_sim < s2b_cos_min {
            failed_gates.push(format!(
                "stage2b_latent cos={:.6} < {s2b_cos_min}",
                stage2b_pre_quant_latent.cosine_sim
            ));
        }
        if stage2b_ref_codes.match_rate < s2b_code_min {
            failed_gates.push(format!(
                "stage2b_ref_codes match={:.4} < {s2b_code_min}",
                stage2b_ref_codes.match_rate
            ));
        }

        let prefill_max = if strict { 1e-4 } else { 1e-3 };
        if stage3_prefill_embeds.max_abs_err > prefill_max {
            failed_gates.push(format!(
                "stage3_prefill_embeds max_abs={:.6} > {prefill_max}",
                stage3_prefill_embeds.max_abs_err
            ));
        }
        if stage3_trailing_text_hidden.max_abs_err > prefill_max {
            failed_gates.push(format!(
                "stage3_trailing_text_hidden max_abs={:.6} > {prefill_max}",
                stage3_trailing_text_hidden.max_abs_err
            ));
        }
        if !stage3_step0_c0_argmax_match {
            failed_gates.push(format!(
                "stage3_step0_c0_argmax got {} != ref {exp_s0_arg} (top2_margin={:.6})",
                trace.step0_c0_argmax, stage3_step0_c0_top2_margin_ref
            ));
        }
        let cp_min = if strict { 15 } else { 14 };
        if stage3_step0_cp_argmax_1_15.exact_matches < cp_min {
            failed_gates.push(format!(
                "stage3_step0_cp_argmax_1_15 {}/15 < {cp_min}/15",
                stage3_step0_cp_argmax_1_15.exact_matches
            ));
        }
        if strict {
            let logit_max = 1e-2;
            for (label, fm) in [
                ("stage3_step0_c0_raw_logits", &stage3_step0_c0_raw_logits),
                ("stage3_step0_c0_active_logits", &stage3_step0_c0_active_logits),
                ("stage3_step0_cp_logits_1_15", &stage3_step0_cp_logits_1_15),
            ] {
                if fm.max_abs_err > logit_max {
                    failed_gates.push(format!("{label} max_abs={:.6} > {logit_max}", fm.max_abs_err));
                }
            }
            if let Some(m) = &stage3_step1_c0_active_logits {
                if m.max_abs_err > logit_max {
                    failed_gates.push(format!(
                        "stage3_step1_c0_active_logits max_abs={:.6} > {logit_max}",
                        m.max_abs_err
                    ));
                }
            } else {
                failed_gates.push("stage3_step1_c0_active_logits missing".to_string());
            }
            if let Some(m) = &stage3_step1_frame_codes {
                if m.exact_matches < 16 {
                    failed_gates.push(format!(
                        "stage3_step1_frame_codes {}/16 < 16/16",
                        m.exact_matches
                    ));
                }
            } else {
                failed_gates.push("stage3_step1_frame_codes missing".to_string());
            }
            if let Some(m) = &stage3_step2_c0_active_and_eos_logits {
                if m.max_abs_err > logit_max {
                    failed_gates.push(format!(
                        "stage3_step2_c0_active_and_eos_logits max_abs={:.6} > {logit_max}",
                        m.max_abs_err
                    ));
                }
            } else {
                failed_gates.push("stage3_step2_c0_active_and_eos_logits missing".to_string());
            }
            if stage3_seq_token_metrics.match_rate < 1.0
                || gen_out.codec_codes.len() != ref_gen_frames
                || gen_out.eos_hit != ref_eos_hit
            {
                failed_gates.push(format!(
                    "stage3_seq mismatch: {}/{} (frames {}/{}, eos {}/{}, first_div={:?})",
                    stage3_seq_token_metrics.exact_matches,
                    stage3_seq_token_metrics.total,
                    gen_out.codec_codes.len(),
                    ref_gen_frames,
                    gen_out.eos_hit,
                    ref_eos_hit,
                    stage3_seq_first_divergence_frame.map(|f| (f, stage3_seq_first_divergence_group.unwrap_or(0)))
                ));
            }
        }

        if !stage4_gen_waveform_exact_len {
            failed_gates.push(format!(
                "stage4_gen_waveform length {} != ref {}",
                trimmed_wav.len(),
                s4_gen_wav.len()
            ));
        }
        let s4_corr_min = if strict { 0.9999 } else { 0.999 };
        let s4_snr_min = if strict { 50.0 } else { 35.0 };
        // Very quiet greedy-loop clips (e.g., en_xvector RMS -99 dBFS) may hit tiny absolute
        // float noise that dominates relative SNR despite near-zero max_abs_err.
        let ref_rms = (s4_gen_wav.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
            / s4_gen_wav.len().max(1) as f64)
            .sqrt();
        if ref_rms > 1e-3 {
            if stage4_gen_waveform.pearson_r < s4_corr_min {
                failed_gates.push(format!(
                    "stage4_gen_waveform pearson_r {:.6} < {s4_corr_min}",
                    stage4_gen_waveform.pearson_r
                ));
            }
            if stage4_gen_waveform.snr_db < s4_snr_min {
                failed_gates.push(format!(
                    "stage4_gen_waveform snr_db {:.2} < {s4_snr_min}",
                    stage4_gen_waveform.snr_db
                ));
            }
        } else if stage4_gen_waveform.max_abs_err > if strict { 1e-4 } else { 1e-3 } {
            failed_gates.push(format!(
                "stage4_gen_waveform quiet clip max_abs_err {:.6}",
                stage4_gen_waveform.max_abs_err
            ));
        }

        let passed = failed_gates.is_empty();
        reports.push(Qwen3CaseGoldenReport {
            case_id: cid.to_string(),
            mode: mode_str.to_string(),
            language: lang_str.to_string(),
            stage1_assistant_input_ids,
            stage1_role_prefix_ids,
            stage1_target_body_ids,
            stage1_language_id_match,
            stage1_ref_full_ids,
            stage1_ref_body_ids,
            stage2a_mel,
            stage2a_xvector,
            stage2b_pre_quant_latent,
            stage2b_ref_codes,
            stage3_prefill_embeds,
            stage3_trailing_text_hidden,
            stage3_step0_talker_hidden,
            stage3_step0_c0_raw_logits,
            stage3_step0_c0_active_logits,
            stage3_step0_c0_argmax_ref: exp_s0_arg,
            stage3_step0_c0_argmax_got: trace.step0_c0_argmax,
            stage3_step0_c0_argmax_match,
            stage3_step0_c0_top2_margin_ref,
            stage3_step0_cp_hidden_1_15,
            stage3_step0_cp_logits_1_15,
            stage3_step0_cp_argmax_1_15,
            stage3_step1_talker_hidden,
            stage3_step1_c0_active_logits,
            stage3_step1_frame_codes,
            stage3_step2_c0_active_and_eos_logits,
            stage3_ref_gen_frames: ref_gen_frames,
            stage3_got_gen_frames: gen_out.codec_codes.len(),
            stage3_ref_eos_hit: ref_eos_hit,
            stage3_got_eos_hit: gen_out.eos_hit,
            stage3_seq_token_metrics,
            stage3_seq_first_divergence_frame,
            stage3_seq_first_divergence_group,
            stage4_gen_quantizer_decoded,
            stage4_full_waveform,
            stage4_gen_waveform_exact_len,
            stage4_gen_waveform,
            failed_gates,
            passed,
        });
    }

    let all_passed = reports.iter().all(|c| c.passed);
    Ok(Qwen3GoldenReport {
        model: "qwen3-tts-0.6b".to_string(),
        backend: backend_str,
        strict,
        fixtures_dir: fixtures_dir.display().to_string(),
        passed: all_passed,
        cases: reports,
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct GptSovitsCaseGoldenReport {
    pub case_id: String,
    pub ref_lang: String,
    pub target_lang: String,
    pub stage1_prompt_phone_ids: TokenMetrics,
    pub stage1_target_phone_ids: TokenMetrics,
    pub stage1_all_phone_ids: TokenMetrics,
    pub stage1_zero_bert_shape: [usize; 2],
    pub stage1_zero_bert_all_zero: bool,
    pub stage2_cnhubert_ssl_last_hidden: FloatMetrics,
    pub stage2_ssl_proj_out: FloatMetrics,
    pub stage2_prompt_semantic_codes: TokenMetrics,
    pub stage2_kaldi_fbank_80: FloatMetrics,
    pub stage2_sv_embedding: FloatMetrics,
    pub stage2_ref_linear_spec: FloatMetrics,
    pub stage2_ref_linear_spec_704: FloatMetrics,
    pub stage3_xy_prefill_pos: FloatMetrics,
    pub stage3_step0_raw_logits: FloatMetrics,
    pub stage3_step0_penalized_logits: FloatMetrics,
    pub stage3_step0_argmax_ref: i64,
    pub stage3_step0_argmax_got: i64,
    pub stage3_step0_argmax_match: bool,
    pub stage3_step1_raw_logits: Option<FloatMetrics>,
    pub stage3_step1_penalized_logits: Option<FloatMetrics>,
    pub stage3_step2_raw_logits: Option<FloatMetrics>,
    pub stage3_step2_penalized_logits: Option<FloatMetrics>,
    pub stage3_ref_gen_tokens: usize,
    pub stage3_got_gen_tokens: usize,
    pub stage3_ref_eos_hit: bool,
    pub stage3_got_eos_hit: bool,
    pub stage3_pred_semantic_codes: TokenMetrics,
    pub stage4_ge: FloatMetrics,
    pub stage4_ge512: FloatMetrics,
    pub stage4_vq_decoded_50hz: FloatMetrics,
    pub stage4_enc_p_m_p: FloatMetrics,
    pub stage4_enc_p_logs_p: FloatMetrics,
    pub stage4_flow_z_det: FloatMetrics,
    pub stage4_waveform_exact_len: bool,
    pub stage4_waveform_32k_det: FloatMetrics,
    pub stage4_wav_clipping_samples: usize,
    pub stage4_wav_non_finite: usize,
    pub failed_gates: Vec<String>,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct GptSovitsGoldenReport {
    pub model: String,
    pub backend: String,
    pub strict: bool,
    pub fixtures_dir: String,
    pub passed: bool,
    pub cases: Vec<GptSovitsCaseGoldenReport>,
}

pub fn run_verify_golden_gptsovits(
    model_dir: &Path,
    fixtures_dir: &Path,
    backend: BackendChoice,
    lang_filter: &str,
    strict: bool,
) -> Result<GptSovitsGoldenReport> {
    let device = resolve_device(backend)?;
    let backend_str = device_summary(backend, &device);
    eprintln!("[verify-golden-gptsovits] backend={backend_str} strict={strict}");

    let all_cases = ["ko", "en", "cross_ko_to_en", "cross_en_to_ko"];
    let lf = lang_filter.trim().to_ascii_lowercase();
    let selected: Vec<&str> = match lf.as_str() {
        "both" => vec!["ko", "en"],
        "all" => all_cases.to_vec(),
        "ko" | "korean" => vec!["ko"],
        "en" | "english" => vec!["en"],
        exact => all_cases
            .into_iter()
            .filter(|&c| c == exact)
            .collect(),
    };
    if selected.is_empty() {
        return Err(VoiceError::InvalidArgument(format!(
            "no GPT-SoVITS Golden cases matched --lang={lang_filter} (expected ko|en|both|all|cross_ko_to_en|cross_en_to_ko)"
        )));
    }

    eprintln!(
        "[verify-golden-gptsovits] loading model from {}",
        model_dir.display()
    );
    let model = GptSovitsModel::load(model_dir, &device)?;

    let mut reports = Vec::with_capacity(selected.len());
    for cid in selected {
        eprintln!("[verify-golden-gptsovits] running case `{cid}`...");
        let case_dir = fixtures_dir.join(cid);
        let manifest: serde_json::Value =
            serde_json::from_slice(&read_file_bytes(&case_dir.join("manifest.json"))?)?;
        let s1_bytes = read_file_bytes(&case_dir.join("stage1_g2p_bert.safetensors"))?;
        let s1 = StReader::from_bytes(&s1_bytes)?;
        let s2_bytes = read_file_bytes(&case_dir.join("stage2_prompt_encoders.safetensors"))?;
        let s2 = StReader::from_bytes(&s2_bytes)?;
        let s3_bytes = read_file_bytes(&case_dir.join("stage3_t2s_greedy.safetensors"))?;
        let s3 = StReader::from_bytes(&s3_bytes)?;
        let s4_bytes = read_file_bytes(&case_dir.join("stage4_sovits_v2proplus.safetensors"))?;
        let s4 = StReader::from_bytes(&s4_bytes)?;

        let ref_text = manifest["ref_text"]
            .as_str()
            .ok_or_else(|| VoiceError::InvalidConfig(format!("{cid}: missing ref_text")))?;
        let ref_lang = manifest["ref_lang"]
            .as_str()
            .ok_or_else(|| VoiceError::InvalidConfig(format!("{cid}: missing ref_lang")))?;
        let target_text = manifest["target_text"]
            .as_str()
            .ok_or_else(|| VoiceError::InvalidConfig(format!("{cid}: missing target_text")))?;
        let target_lang = manifest["target_lang"]
            .as_str()
            .ok_or_else(|| VoiceError::InvalidConfig(format!("{cid}: missing target_lang")))?;
        let rep_pen = manifest["decoding"]["repetition_penalty"]
            .as_f64()
            .unwrap_or(1.35) as f32;
        let ref_eos_hit = manifest["eos_hit"].as_bool().unwrap_or(false);

        // Stage 1: pure-Rust voice-ko-g2p + zero-BERT ([1024, T])
        let (exp_p_ids, _) = s1.read_i64_vec("prompt_phone_ids_rust")?;
        let (exp_t_ids, _) = s1.read_i64_vec("target_phone_ids_rust")?;
        let (exp_all_ids, _) = s1.read_i64_vec("all_phone_ids_rust")?;
        let (exp_bert, exp_bert_shape) = s1.read_f32_vec("zero_bert")?;
        let got_p = gsv_preprocess_text(ref_text, ref_lang)?;
        let got_t = gsv_preprocess_text(target_text, target_lang)?;
        let got_p_i64: Vec<i64> = got_p.phoneme_ids.iter().map(|&v| v as i64).collect();
        let got_t_i64: Vec<i64> = got_t.phoneme_ids.iter().map(|&v| v as i64).collect();
        let mut got_all_i64 = Vec::with_capacity(got_p_i64.len() + got_t_i64.len());
        got_all_i64.extend_from_slice(&got_p_i64);
        got_all_i64.extend_from_slice(&got_t_i64);

        let stage1_prompt_phone_ids = compute_token_metrics(&exp_p_ids, &got_p_i64);
        let stage1_target_phone_ids = compute_token_metrics(&exp_t_ids, &got_t_i64);
        let stage1_all_phone_ids = compute_token_metrics(&exp_all_ids, &got_all_i64);
        let stage1_zero_bert_shape = gsv_zero_bert_shape(got_all_i64.len());
        let stage1_zero_bert_all_zero =
            exp_bert_shape == [1024, exp_all_ids.len()] && exp_bert.iter().all(|&v| v == 0.0);

        // Stage 2: CN-HuBERT SSL, ssl_proj + RVQ codes, Kaldi fbank, ERes2NetV2 SV, Linear Spec
        let (wav_16k, _) = s2.read_f32_vec("ref_wav_16k")?;
        let (wav_16k_pad, _) = s2.read_f32_vec("ref_wav_16k_padded")?;
        let (wav_32k, _) = s2.read_f32_vec("ref_wav_32k")?;
        let (exp_hubert, _) = s2.read_f32_vec("cnhubert_ssl_last_hidden")?;
        let (exp_ssl_proj, _) = s2.read_f32_vec("ssl_proj_out")?;
        let (exp_prompt_codes, _) = s2.read_i64_vec("prompt_semantic_codes")?;
        let (exp_fbank, _) = s2.read_f32_vec("kaldi_fbank_80")?;
        let (exp_sv, _) = s2.read_f32_vec("sv_embedding")?;
        let (exp_spec, _) = s2.read_f32_vec("ref_linear_spec")?;
        let (exp_spec_704, exp_spec_704_shape) = s2.read_f32_vec("ref_linear_spec_704")?;

        let got_hubert_t = model.extract_hubert(&wav_16k_pad);
        let got_hubert = got_hubert_t
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| VoiceError::Safetensors(format!("hubert readout: {e:?}")))?;
        let stage2_cnhubert_ssl_last_hidden = compute_float_metrics(&exp_hubert, &got_hubert)?;

        let (got_ssl_proj_t, got_prompt_codes) = model.extract_prompt_semantic(got_hubert_t)?;
        let got_ssl_proj = got_ssl_proj_t
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| VoiceError::Safetensors(format!("ssl_proj readout: {e:?}")))?;
        drop(got_ssl_proj_t);
        let stage2_ssl_proj_out = compute_float_metrics(&exp_ssl_proj, &got_ssl_proj)?;
        let stage2_prompt_semantic_codes =
            compute_token_metrics(&exp_prompt_codes, &got_prompt_codes);

        let (got_fbank, n_fbank) = compute_kaldi_fbank_80(&wav_16k)?;
        let stage2_kaldi_fbank_80 = compute_float_metrics(&exp_fbank, &got_fbank)?;

        let got_sv_t = model.extract_sv_embedding(&got_fbank, n_fbank);
        let got_sv = got_sv_t
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| VoiceError::Safetensors(format!("sv_emb readout: {e:?}")))?;
        drop(got_sv_t);
        let stage2_sv_embedding = compute_float_metrics(&exp_sv, &got_sv)?;

        let (got_spec, n_spec) = compute_linear_spectrogram_32k(&wav_32k)?;
        let got_spec_704 = slice_spec_704(&got_spec, n_spec);
        let stage2_ref_linear_spec = compute_float_metrics(&exp_spec, &got_spec)?;
        let stage2_ref_linear_spec_704 = compute_float_metrics(&exp_spec_704, &got_spec_704)?;

        // Stage 3: T2S GPT deterministic greedy using golden `prompt_semantic_codes` to isolate T2S parity
        let (exp_xy, _) = s3.read_f32_vec("xy_prefill_pos")?;
        let (exp_s0_raw, _) = s3.read_f32_vec("step0_raw_logits")?;
        let (exp_s0_pen, _) = s3.read_f32_vec("step0_penalized_logits")?;
        let (exp_s1_raw, _) = s3.read_f32_vec("step1_raw_logits")?;
        let (exp_s1_pen, _) = s3.read_f32_vec("step1_penalized_logits")?;
        let (exp_s2_raw, _) = s3.read_f32_vec("step2_raw_logits")?;
        let (exp_s2_pen, _) = s3.read_f32_vec("step2_penalized_logits")?;
        let (exp_pred_codes, _) = s3.read_i64_vec("pred_semantic_codes")?;

        let t2s_cfg = GptSovitsSamplingConfig {
            greedy: true,
            top_k: 1,
            top_p: 1.0,
            temperature: 0.0,
            repetition_penalty: rep_pen,
            max_steps: 250,
            seed: 42,
            readback_batch_frames: 1,
        };
        let mut s3_trace = GptSovitsStage3Trace::default();
        let t2s_out = model.generate_semantic(
            &exp_all_ids,
            &exp_prompt_codes,
            &t2s_cfg,
            Some(&mut s3_trace),
        )?;

        let stage3_xy_prefill_pos = compute_float_metrics(&exp_xy, &s3_trace.xy_prefill_pos)?;
        let stage3_step0_raw_logits =
            compute_float_metrics(&exp_s0_raw, &s3_trace.step_raw_logits[0])?;
        let stage3_step0_penalized_logits =
            compute_float_metrics(&exp_s0_pen, &s3_trace.step_penalized_logits[0])?;
        let stage3_step0_argmax_ref = argmax(&exp_s0_pen) as i64;
        let stage3_step0_argmax_got = argmax(&s3_trace.step_penalized_logits[0]) as i64;
        let stage3_step0_argmax_match = stage3_step0_argmax_ref == stage3_step0_argmax_got;

        let stage3_step1_raw_logits = s3_trace
            .step_raw_logits
            .get(1)
            .map(|v| compute_float_metrics(&exp_s1_raw, v))
            .transpose()?;
        let stage3_step1_penalized_logits = s3_trace
            .step_penalized_logits
            .get(1)
            .map(|v| compute_float_metrics(&exp_s1_pen, v))
            .transpose()?;
        let stage3_step2_raw_logits = s3_trace
            .step_raw_logits
            .get(2)
            .map(|v| compute_float_metrics(&exp_s2_raw, v))
            .transpose()?;
        let stage3_step2_penalized_logits = s3_trace
            .step_penalized_logits
            .get(2)
            .map(|v| compute_float_metrics(&exp_s2_pen, v))
            .transpose()?;
        let stage3_pred_semantic_codes =
            compute_token_metrics(&exp_pred_codes, &t2s_out.pred_semantic_codes);

        // Stage 4: SoVITS v2ProPlus deterministic decode using golden codes + golden conditioning
        let (exp_ge, _) = s4.read_f32_vec("ge")?;
        let (exp_ge512, _) = s4.read_f32_vec("ge512")?;
        let (exp_vq50, _) = s4.read_f32_vec("vq_decoded_50hz")?;
        let (exp_mp, _) = s4.read_f32_vec("enc_p_m_p")?;
        let (exp_logsp, _) = s4.read_f32_vec("enc_p_logs_p")?;
        let (exp_flow_z, _) = s4.read_f32_vec("flow_z_det")?;
        let (exp_wav, _) = s4.read_f32_vec("waveform_32k_det")?;

        let spec_704_t = model.upload_spec_704(&exp_spec_704, exp_spec_704_shape[2]);
        let sv_t = model.upload_sv_embedding(&exp_sv);
        let mut s4_trace = GptSovitsStage4Trace::default();
        let got_wav = model.decode_waveform(
            &exp_pred_codes,
            &exp_t_ids,
            spec_704_t,
            sv_t,
            0.0,
            1.0,
            42,
            Some(&mut s4_trace),
        )?;

        let stage4_ge = compute_float_metrics(&exp_ge, &s4_trace.ge)?;
        let stage4_ge512 = compute_float_metrics(&exp_ge512, &s4_trace.ge512)?;
        let stage4_vq_decoded_50hz = compute_float_metrics(&exp_vq50, &s4_trace.vq_decoded_50hz)?;
        let stage4_enc_p_m_p = compute_float_metrics(&exp_mp, &s4_trace.enc_p_m_p)?;
        let stage4_enc_p_logs_p = compute_float_metrics(&exp_logsp, &s4_trace.enc_p_logs_p)?;
        let stage4_flow_z_det = compute_float_metrics(&exp_flow_z, &s4_trace.flow_z_det)?;
        let stage4_waveform_exact_len = got_wav.len() == exp_wav.len();
        let stage4_waveform_32k_det = if stage4_waveform_exact_len {
            compute_float_metrics(&exp_wav, &got_wav)?
        } else {
            let min_len = exp_wav.len().min(got_wav.len());
            compute_float_metrics(&exp_wav[..min_len], &got_wav[..min_len])?
        };
        let stage4_wav_non_finite = got_wav.iter().filter(|v| !v.is_finite()).count();
        let stage4_wav_clipping_samples = got_wav.iter().filter(|v| v.abs() >= 0.9999).count();

        // Evaluate Stage 1-4 gates
        let mut failed_gates = Vec::new();
        if stage1_prompt_phone_ids.match_rate < 1.0
            || stage1_target_phone_ids.match_rate < 1.0
            || stage1_all_phone_ids.match_rate < 1.0
            || stage1_zero_bert_shape != [1024, exp_all_ids.len()]
            || !stage1_zero_bert_all_zero
        {
            failed_gates.push("stage1 g2p or zero-bert mismatch".to_string());
        }
        let s2_cos_min = if strict { 0.9999 } else { 0.999 };
        if stage2_cnhubert_ssl_last_hidden.cosine_sim < s2_cos_min {
            failed_gates.push(format!(
                "stage2_cnhubert cos={:.6} < {s2_cos_min}",
                stage2_cnhubert_ssl_last_hidden.cosine_sim
            ));
        }
        if stage2_ssl_proj_out.cosine_sim < s2_cos_min {
            failed_gates.push(format!(
                "stage2_ssl_proj cos={:.6} < {s2_cos_min}",
                stage2_ssl_proj_out.cosine_sim
            ));
        }
        let s2_code_min = if strict { 0.99 } else { 0.95 };
        if stage2_prompt_semantic_codes.match_rate < s2_code_min {
            failed_gates.push(format!(
                "stage2_prompt_semantic_codes match={:.4} < {s2_code_min}",
                stage2_prompt_semantic_codes.match_rate
            ));
        }
        if stage2_kaldi_fbank_80.cosine_sim < if strict { 0.99999 } else { 0.9999 } {
            failed_gates.push(format!(
                "stage2_kaldi_fbank_80 cos={:.6}",
                stage2_kaldi_fbank_80.cosine_sim
            ));
        }
        if stage2_sv_embedding.cosine_sim < s2_cos_min {
            failed_gates.push(format!(
                "stage2_sv_embedding cos={:.6} < {s2_cos_min}",
                stage2_sv_embedding.cosine_sim
            ));
        }
        if stage2_ref_linear_spec.cosine_sim < if strict { 0.99999 } else { 0.9999 } {
            failed_gates.push(format!(
                "stage2_ref_linear_spec cos={:.6}",
                stage2_ref_linear_spec.cosine_sim
            ));
        }
        if stage3_xy_prefill_pos.max_abs_err > if strict { 1e-4 } else { 1e-3 } {
            failed_gates.push(format!(
                "stage3_xy_prefill_pos max_abs={:.6}",
                stage3_xy_prefill_pos.max_abs_err
            ));
        }
        if !stage3_step0_argmax_match {
            failed_gates.push(format!(
                "stage3_step0_argmax got {stage3_step0_argmax_got} != ref {stage3_step0_argmax_ref}"
            ));
        }
        if strict {
            let logit_max = 1e-2;
            for (label, fm) in [
                ("stage3_step0_raw_logits", &stage3_step0_raw_logits),
                ("stage3_step0_penalized_logits", &stage3_step0_penalized_logits),
            ] {
                if fm.max_abs_err > logit_max {
                    failed_gates.push(format!("{label} max_abs={:.6} > {logit_max}", fm.max_abs_err));
                }
            }
            if let Some(m) = &stage3_step1_penalized_logits {
                if m.max_abs_err > logit_max {
                    failed_gates.push(format!(
                        "stage3_step1_penalized_logits max_abs={:.6} > {logit_max}",
                        m.max_abs_err
                    ));
                }
            }
            if let Some(m) = &stage3_step2_penalized_logits {
                if m.max_abs_err > logit_max {
                    failed_gates.push(format!(
                        "stage3_step2_penalized_logits max_abs={:.6} > {logit_max}",
                        m.max_abs_err
                    ));
                }
            }
            if stage3_pred_semantic_codes.match_rate < 1.0
                || t2s_out.pred_semantic_codes.len() != exp_pred_codes.len()
                || t2s_out.eos_hit != ref_eos_hit
            {
                failed_gates.push(format!(
                    "stage3_pred_semantic_codes mismatch: {}/{} (eos {}/{}, first_div={:?})",
                    stage3_pred_semantic_codes.exact_matches,
                    stage3_pred_semantic_codes.total,
                    t2s_out.eos_hit,
                    ref_eos_hit,
                    stage3_pred_semantic_codes.first_divergence
                ));
            }
        }
        if !stage4_waveform_exact_len {
            failed_gates.push(format!(
                "stage4_waveform_32k_det len {} != ref {}",
                got_wav.len(),
                exp_wav.len()
            ));
        }
        if stage4_wav_non_finite > 0 {
            failed_gates.push(format!("stage4 non-finite samples: {stage4_wav_non_finite}"));
        }
        if stage4_wav_clipping_samples > 0 {
            failed_gates.push(format!("stage4 clipping samples: {stage4_wav_clipping_samples}"));
        }
        let s4_corr_min = if strict { 0.9999 } else { 0.999 };
        let s4_snr_min = if strict { 50.0 } else { 35.0 };
        if stage4_waveform_32k_det.pearson_r < s4_corr_min {
            failed_gates.push(format!(
                "stage4_waveform_32k_det pearson_r {:.6} < {s4_corr_min}",
                stage4_waveform_32k_det.pearson_r
            ));
        }
        if stage4_waveform_32k_det.snr_db < s4_snr_min {
            failed_gates.push(format!(
                "stage4_waveform_32k_det snr_db {:.2} < {s4_snr_min}",
                stage4_waveform_32k_det.snr_db
            ));
        }

        let passed = failed_gates.is_empty();
        reports.push(GptSovitsCaseGoldenReport {
            case_id: cid.to_string(),
            ref_lang: ref_lang.to_string(),
            target_lang: target_lang.to_string(),
            stage1_prompt_phone_ids,
            stage1_target_phone_ids,
            stage1_all_phone_ids,
            stage1_zero_bert_shape,
            stage1_zero_bert_all_zero,
            stage2_cnhubert_ssl_last_hidden,
            stage2_ssl_proj_out,
            stage2_prompt_semantic_codes,
            stage2_kaldi_fbank_80,
            stage2_sv_embedding,
            stage2_ref_linear_spec,
            stage2_ref_linear_spec_704,
            stage3_xy_prefill_pos,
            stage3_step0_raw_logits,
            stage3_step0_penalized_logits,
            stage3_step0_argmax_ref,
            stage3_step0_argmax_got,
            stage3_step0_argmax_match,
            stage3_step1_raw_logits,
            stage3_step1_penalized_logits,
            stage3_step2_raw_logits,
            stage3_step2_penalized_logits,
            stage3_ref_gen_tokens: exp_pred_codes.len(),
            stage3_got_gen_tokens: t2s_out.pred_semantic_codes.len(),
            stage3_ref_eos_hit: ref_eos_hit,
            stage3_got_eos_hit: t2s_out.eos_hit,
            stage3_pred_semantic_codes,
            stage4_ge,
            stage4_ge512,
            stage4_vq_decoded_50hz,
            stage4_enc_p_m_p,
            stage4_enc_p_logs_p,
            stage4_flow_z_det,
            stage4_waveform_exact_len,
            stage4_waveform_32k_det,
            stage4_wav_clipping_samples,
            stage4_wav_non_finite,
            failed_gates,
            passed,
        });
    }

    let all_passed = reports.iter().all(|c| c.passed);
    Ok(GptSovitsGoldenReport {
        model: "gpt-sovits-v2proplus".to_string(),
        backend: backend_str,
        strict,
        fixtures_dir: fixtures_dir.display().to_string(),
        passed: all_passed,
        cases: reports,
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
