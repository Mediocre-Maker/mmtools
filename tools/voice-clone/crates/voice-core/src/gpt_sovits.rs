//! End-to-end pure-Rust Burn `0.22.1` orchestration for `GPT-SoVITS v2ProPlus` (`32 kHz`),
//! pairing `voice-ko-g2p` (Stage 1) with `CnHubert` + `ERes2NetV2` (Stage 2),
//! `T2sDecoder` (Stage 3), and `SoVitsV2ProPlus` (Stage 4).
//!
//! Zero Python / ONNX / libtorch dependencies and zero `chinese-roberta-wwm-ext-large`
//! loading (non-Chinese KO/EN inference omits RoBERTa bit-exactly).

use std::path::Path;
use std::time::Instant;

use burn::tensor::{Device, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use voice_ko_g2p::{preprocess_text, zero_bert_shape, G2pLang, G2pResult};

use crate::audio::GsvReferenceAudio;
use crate::error::{Result, VoiceError};
use crate::gsv_hubert::CnHubert;
use crate::gsv_sovits::{GptSovitsStage4Trace, GsvPromptQuantizer, SoVitsDecoder, SoVitsV2ProPlus};
use crate::gsv_sv::{
    compute_kaldi_fbank_80, compute_linear_spectrogram_32k, slice_spec_704, ERes2NetV2,
    GSV_SPEC_BINS,
};
use crate::gsv_t2s::{GptSovitsSamplingConfig, GptSovitsStage3Trace, T2sDecoder};
use crate::package::{
    load_package_manifest, stream_package_shards_from_dir, stream_stage_shards_from_dir,
    PackageTensorAccumulator, StWeightSource, WeightSource, GSV_STAGE_CNHUBERT,
    GSV_STAGE_ERES2NETV2, GSV_STAGE_SOVITS, GSV_STAGE_T2S,
};
use crate::safetensors_io::read_file_bytes;

/// Embedded metadata loaded from `config.json` in a folded or chunked `GPT-SoVITS v2ProPlus` directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GptSovitsConfig {
    pub model_type: String,
    pub native_sample_rate_hz: u32,
    pub ssl_sample_rate_hz: u32,
    pub symbols_v2_sha256: String,
    #[serde(default)]
    pub roberta_omitted: bool,
}

/// Resolve CLI language flag (`auto`, `ko`, `korean`, `all_ko`, `en`, `english`) into [`G2pLang`].
pub fn resolve_gsv_g2p_lang(raw: &str, text: &str) -> Result<G2pLang> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => {
            let has_hangul = text
                .chars()
                .any(|c| ('\u{AC00}'..='\u{D7A3}').contains(&c) || ('\u{3130}'..='\u{318F}').contains(&c));
            Ok(if has_hangul { G2pLang::Ko } else { G2pLang::En })
        }
        "ko" | "korean" | "kr" => Ok(G2pLang::Ko),
        "all_ko" => Ok(G2pLang::AllKo),
        "en" | "english" | "eng" => Ok(G2pLang::En),
        other => Err(VoiceError::InvalidArgument(format!(
            "unsupported GPT-SoVITS language `{other}` (expected auto|ko|all_ko|en)"
        ))),
    }
}

/// Run Stage 1 `voice-ko-g2p` preprocessing returning phonemes, `symbols_v2` IDs, and `[1024, T]` zero-BERT shape.
pub fn gsv_preprocess_text(text: &str, lang: &str) -> Result<G2pResult> {
    let g2p_lang = resolve_gsv_g2p_lang(lang, text)?;
    Ok(preprocess_text(text, g2p_lang, true))
}

/// Return the canonical zero-BERT shape `[1024, num_phonemes]` for non-Chinese inputs.
pub const fn gsv_zero_bert_shape(num_phonemes: usize) -> [usize; 2] {
    zero_bert_shape(num_phonemes)
}

/// Stage 2 conditioning output computed from reference waveforms.
#[derive(Debug, Clone)]
pub struct GsvPromptConditioning {
    pub prompt_semantic_codes: Vec<i64>,
    pub sv_embedding: Tensor<2>, // [1, 20480]
    pub ref_spec_704: Tensor<3>, // [1, 704, T_spec]
}

/// Output returned by [`GptSovitsModel::synthesize`].
#[derive(Debug, Clone)]
pub struct GptSovitsOutput {
    pub waveform_32k: Vec<f32>,
    pub sample_rate: u32,
    pub prompt_semantic_len: usize,
    pub gen_semantic_len: usize,
    pub eos_hit: bool,
    pub steps_executed: usize,
}

/// Incremental streaming loader for chunked `gpt-sovits-v2proplus` packages.
pub struct GptSovitsPackageLoader {
    acc: PackageTensorAccumulator,
    config: GptSovitsConfig,
}

impl GptSovitsPackageLoader {
    pub fn new(
        manifest: crate::package::PackageManifest,
        config: GptSovitsConfig,
        device: Device,
    ) -> Result<Self> {
        Ok(Self {
            acc: PackageTensorAccumulator::new(manifest, device)?,
            config,
        })
    }

    pub fn push_shard(
        &mut self,
        shard_index: usize,
        shard_bytes: &[u8],
    ) -> Result<crate::package::ShardLoadProgress> {
        self.acc.push_shard(shard_index, shard_bytes)
    }

    pub fn finalize(mut self, device: &Device) -> Result<GptSovitsModel> {
        self.acc.ensure_complete()?;
        let package_dtype = self.acc.dtype_label().to_string();
        let pkg_max_buf = self.acc.max_tensor_buffer_bytes();
        let hubert = CnHubert::load(&mut self.acc, "cnhubert.", device)?;
        let sv_model = ERes2NetV2::load(&mut self.acc, "sv.", device)?;
        let t2s = T2sDecoder::load(&mut self.acc, "t2s.", device)?;
        let sovits = SoVitsV2ProPlus::load(&mut self.acc, "sovits.", device)?;
        let max_buf = pkg_max_buf
            .max(hubert.max_buffer_bytes())
            .max(sv_model.max_buffer_bytes())
            .max(t2s.max_buffer_bytes())
            .max(sovits.max_buffer_bytes());
        Ok(GptSovitsModel {
            config: self.config,
            hubert,
            sv_model,
            t2s,
            sovits,
            device: device.clone(),
            package_dtype,
            max_tensor_buffer_bytes: max_buf,
        })
    }
}

/// Combined Stage 2a model bundle (`CN-HuBERT` + `ssl_proj` + prompt RVQ codebook).
///
/// Consumed and dropped immediately after Stage 2a completes so `CN-HuBERT` never overlaps
/// with `ERes2NetV2`, `T2S`, or `SoVITS` in WASM32 or GPU memory.
#[derive(Debug, Clone)]
pub struct GsvStage2Hubert {
    pub hubert: CnHubert,
    pub quantizer: GsvPromptQuantizer,
}

impl GsvStage2Hubert {
    pub fn load(
        ws: &mut dyn WeightSource,
        hubert_prefix: &str,
        sovits_prefix: &str,
        device: &Device,
    ) -> Result<Self> {
        let hubert = CnHubert::load(ws, hubert_prefix, device)?;
        let quantizer = GsvPromptQuantizer::load(ws, sovits_prefix, device)?;
        Ok(Self { hubert, quantizer })
    }

    pub fn max_buffer_bytes(&self) -> usize {
        self.hubert
            .max_buffer_bytes()
            .max(self.quantizer.max_buffer_bytes())
    }

    /// Run `CN-HuBERT` + `ssl_proj` + RVQ argmin, dropping all GPU tensors and returning
    /// `(prompt_semantic_codes, codebook_host_f32)`.
    pub fn extract_codes_and_into_codebook(
        self,
        wav_16k_padded: &[f32],
        device: &Device,
    ) -> Result<(Vec<i64>, Vec<f32>)> {
        let hubert_out = self.hubert.forward_waveform(wav_16k_padded, device);
        let (ssl_proj_out, codes) = self.quantizer.extract_latent(hubert_out)?;
        drop(ssl_proj_out);
        let cb = self.quantizer.into_codebook_host();
        Ok((codes, cb))
    }

    /// Async WebGPU-safe variant dropping all GPU tensors before returning.
    pub async fn extract_codes_and_into_codebook_async(
        self,
        wav_16k_padded: &[f32],
        device: &Device,
    ) -> Result<(Vec<i64>, Vec<f32>)> {
        let hubert_out = self.hubert.forward_waveform(wav_16k_padded, device);
        let codes = self.quantizer.extract_latent_codes_async(hubert_out).await?;
        let cb = self.quantizer.into_codebook_host();
        Ok((codes, cb))
    }
}

/// Stage-by-stage timing breakdown for low-memory `GPT-SoVITS v2ProPlus` synthesis.
#[derive(Debug, Clone, Default, Serialize)]
pub struct GptSovitsStagedTimings {
    pub load_ms: f64,
    pub hubert_ms: f64,
    pub speaker_encoder_ms: f64,
    pub spec_ms: f64,
    pub encoder_ms: f64,
    pub lm_ms: f64,
    pub decoder_ms: f64,
    pub total_infer_ms: f64,
}

/// Output returned by [`synthesize_gptsovits_staged`].
#[derive(Debug, Clone)]
pub struct GptSovitsStagedOutput {
    pub waveform_32k: Vec<f32>,
    pub sample_rate: u32,
    pub package_dtype: String,
    pub max_tensor_buffer_bytes: usize,
    pub prompt_semantic_len: usize,
    pub gen_semantic_len: usize,
    pub eos_hit: bool,
    pub steps_executed: usize,
    pub lm_readbacks: usize,
    pub lm_batch_frames: usize,
    pub timings: GptSovitsStagedTimings,
}

/// Execute `GPT-SoVITS v2ProPlus` strictly stage-by-stage (`cnhubert` -> drop ->
/// `eres2netv2` -> drop -> `t2s` + KV cache -> drop -> `sovits` -> drop) so only one
/// module's weights ever occupy GPU/host memory at a time.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_gptsovits_staged(
    model_dir: &Path,
    prompt_phone_ids: &[i64],
    target_phone_ids: &[i64],
    ref_audio: &GsvReferenceAudio,
    cfg: &GptSovitsSamplingConfig,
    noise_scale: f32,
    speed: f32,
    device: &Device,
) -> Result<GptSovitsStagedOutput> {
    let cfg_bytes = read_file_bytes(&model_dir.join("config.json"))?;
    let config: GptSovitsConfig = serde_json::from_slice(&cfg_bytes)?;
    let manifest_path = model_dir.join("manifest.json");

    let mut all_phone_ids = Vec::with_capacity(prompt_phone_ids.len() + target_phone_ids.len());
    all_phone_ids.extend_from_slice(prompt_phone_ids);
    all_phone_ids.extend_from_slice(target_phone_ids);

    let mut timings = GptSovitsStagedTimings::default();
    let mut max_buf = 0usize;
    let package_dtype: String;

    let (prompt_codes, codebook_host, sv_vec, t2s_out, wav_32k) = if manifest_path.exists() {
        let manifest = load_package_manifest(&manifest_path)?;
        if manifest.stages.is_empty() {
            // Fallback for older unstaged chunked manifests.
            let t_l0 = Instant::now();
            let model = GptSovitsModel::load(model_dir, device)?;
            timings.load_ms = t_l0.elapsed().as_secs_f64() * 1000.0;
            package_dtype = model.package_dtype().to_string();
            max_buf = model.max_tensor_buffer_bytes();
            let t_enc0 = Instant::now();
            let cond = model.prepare_conditioning(ref_audio)?;
            timings.encoder_ms = t_enc0.elapsed().as_secs_f64() * 1000.0;
            let p_codes = cond.prompt_semantic_codes.clone();
            let t_lm0 = Instant::now();
            let t2s_out = model.generate_semantic(&all_phone_ids, &cond.prompt_semantic_codes, cfg, None)?;
            timings.lm_ms = t_lm0.elapsed().as_secs_f64() * 1000.0;
            let t_dec0 = Instant::now();
            let wav = model.decode_waveform(
                &t2s_out.pred_semantic_codes,
                target_phone_ids,
                cond.ref_spec_704,
                cond.sv_embedding,
                noise_scale,
                speed,
                cfg.seed,
                None,
            )?;
            timings.decoder_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
            timings.total_infer_ms = timings.encoder_ms + timings.lm_ms + timings.decoder_ms;
            return Ok(GptSovitsStagedOutput {
                waveform_32k: wav,
                sample_rate: model.config.native_sample_rate_hz,
                package_dtype,
                max_tensor_buffer_bytes: max_buf,
                prompt_semantic_len: p_codes.len(),
                gen_semantic_len: t2s_out.pred_semantic_codes.len(),
                eos_hit: t2s_out.eos_hit,
                steps_executed: t2s_out.steps_executed,
                lm_readbacks: t2s_out.lm_readbacks,
                lm_batch_frames: t2s_out.lm_batch_frames,
                timings,
            });
        }

        package_dtype = manifest.dtype.clone();
        max_buf = max_buf.max(manifest.max_tensor_buffer_bytes);

        // Stage 2a: CN-HuBERT + ssl_proj + RVQ -> immediately drop.
        let (prompt_codes, codebook_host) = {
            let t_l = Instant::now();
            let mut acc = PackageTensorAccumulator::new_for_stage(
                &manifest,
                GSV_STAGE_CNHUBERT,
                device.clone(),
            )?;
            stream_stage_shards_from_dir(model_dir, GSV_STAGE_CNHUBERT, &mut acc)?;
            let s2a = GsvStage2Hubert::load(&mut acc, "cnhubert.", "sovits.", device)?;
            drop(acc);
            timings.load_ms += t_l.elapsed().as_secs_f64() * 1000.0;
            max_buf = max_buf.max(s2a.max_buffer_bytes());

            let t_r = Instant::now();
            let out = s2a.extract_codes_and_into_codebook(&ref_audio.wav_16k_padded, device)?;
            timings.hubert_ms = t_r.elapsed().as_secs_f64() * 1000.0;
            out
        };

        // Stage 2b: Kaldi fbank + ERes2NetV2 -> immediately drop.
        let sv_vec = {
            let t_r0 = Instant::now();
            let (fbank, n_fbank) = compute_kaldi_fbank_80(&ref_audio.wav_16k)?;
            let fbank_ms = t_r0.elapsed().as_secs_f64() * 1000.0;

            let t_l = Instant::now();
            let mut acc = PackageTensorAccumulator::new_for_stage(
                &manifest,
                GSV_STAGE_ERES2NETV2,
                device.clone(),
            )?;
            stream_stage_shards_from_dir(model_dir, GSV_STAGE_ERES2NETV2, &mut acc)?;
            let sv = ERes2NetV2::load(&mut acc, "sv.", device)?;
            drop(acc);
            timings.load_ms += t_l.elapsed().as_secs_f64() * 1000.0;
            max_buf = max_buf.max(sv.max_buffer_bytes());

            let t_r = Instant::now();
            let emb = sv
                .forward3_from_fbank(&fbank, n_fbank, device)
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("sv readout: {e:?}")))?;
            timings.speaker_encoder_ms = fbank_ms + t_r.elapsed().as_secs_f64() * 1000.0;
            emb
        };

        // Stage 3: T2S GPT AR + KV cache -> immediately drop.
        let t2s_out = {
            let t_l = Instant::now();
            let mut acc = PackageTensorAccumulator::new_for_stage(
                &manifest,
                GSV_STAGE_T2S,
                device.clone(),
            )?;
            stream_stage_shards_from_dir(model_dir, GSV_STAGE_T2S, &mut acc)?;
            let t2s = T2sDecoder::load(&mut acc, "t2s.", device)?;
            drop(acc);
            timings.load_ms += t_l.elapsed().as_secs_f64() * 1000.0;
            max_buf = max_buf.max(t2s.max_buffer_bytes());

            let t_r = Instant::now();
            let out = t2s.generate_semantic(&all_phone_ids, &prompt_codes, cfg, device, None)?;
            timings.lm_ms = t_r.elapsed().as_secs_f64() * 1000.0;
            out
        };

        // Stage 4: Linear spec + SoVITS v2ProPlus 32 kHz decode -> immediately drop.
        let wav_32k = {
            let t_s = Instant::now();
            let (spec_1025, n_spec) = compute_linear_spectrogram_32k(&ref_audio.wav_32k)?;
            let spec_704 = slice_spec_704(&spec_1025, n_spec);
            timings.spec_ms = t_s.elapsed().as_secs_f64() * 1000.0;

            let t_l = Instant::now();
            let mut acc = PackageTensorAccumulator::new_for_stage(
                &manifest,
                GSV_STAGE_SOVITS,
                device.clone(),
            )?;
            stream_stage_shards_from_dir(model_dir, GSV_STAGE_SOVITS, &mut acc)?;
            let dec = SoVitsDecoder::load_with_codebook(
                &mut acc,
                "sovits.",
                Some(codebook_host.clone()),
                device,
            )?;
            drop(acc);
            timings.load_ms += t_l.elapsed().as_secs_f64() * 1000.0;
            max_buf = max_buf.max(dec.max_buffer_bytes());

            let t_r = Instant::now();
            let ref_spec_t =
                Tensor::<3>::from_data(TensorData::new(spec_704, [1, 704, n_spec]), device);
            let sv_t =
                Tensor::<2>::from_data(TensorData::new(sv_vec.clone(), [1, sv_vec.len()]), device);
            let wav = dec.decode(
                &t2s_out.pred_semantic_codes,
                target_phone_ids,
                ref_spec_t,
                sv_t,
                noise_scale,
                speed,
                cfg.seed,
                device,
                None,
            )?;
            timings.decoder_ms = t_r.elapsed().as_secs_f64() * 1000.0;
            wav
        };
        (prompt_codes, codebook_host, sv_vec, t2s_out, wav_32k)
    } else {
        // Folded 4-file safetensors directory: load, execute, and drop each file sequentially.
        package_dtype = "safetensors-f32".to_string();

        let (prompt_codes, codebook_host) = {
            let t_l = Instant::now();
            let hubert = {
                let bytes = read_file_bytes(&model_dir.join("cnhubert.safetensors"))?;
                let mut ws = StWeightSource::from_bytes(&bytes)?;
                CnHubert::load(&mut ws, "", device)?
            };
            let quantizer = {
                let bytes = read_file_bytes(&model_dir.join("sovits_v2proplus.safetensors"))?;
                let mut ws = StWeightSource::from_bytes(&bytes)?;
                GsvPromptQuantizer::load(&mut ws, "", device)?
            };
            let s2a = GsvStage2Hubert { hubert, quantizer };
            timings.load_ms += t_l.elapsed().as_secs_f64() * 1000.0;
            max_buf = max_buf.max(s2a.max_buffer_bytes());

            let t_r = Instant::now();
            let out = s2a.extract_codes_and_into_codebook(&ref_audio.wav_16k_padded, device)?;
            timings.hubert_ms = t_r.elapsed().as_secs_f64() * 1000.0;
            out
        };

        let sv_vec = {
            let t_r0 = Instant::now();
            let (fbank, n_fbank) = compute_kaldi_fbank_80(&ref_audio.wav_16k)?;
            let fbank_ms = t_r0.elapsed().as_secs_f64() * 1000.0;

            let t_l = Instant::now();
            let sv = {
                let bytes = read_file_bytes(&model_dir.join("eres2netv2.safetensors"))?;
                let mut ws = StWeightSource::from_bytes(&bytes)?;
                ERes2NetV2::load(&mut ws, "", device)?
            };
            timings.load_ms += t_l.elapsed().as_secs_f64() * 1000.0;
            max_buf = max_buf.max(sv.max_buffer_bytes());

            let t_r = Instant::now();
            let emb = sv
                .forward3_from_fbank(&fbank, n_fbank, device)
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("sv readout: {e:?}")))?;
            timings.speaker_encoder_ms = fbank_ms + t_r.elapsed().as_secs_f64() * 1000.0;
            emb
        };

        let t2s_out = {
            let t_l = Instant::now();
            let t2s = {
                let bytes = read_file_bytes(&model_dir.join("t2s_s1v3.safetensors"))?;
                let mut ws = StWeightSource::from_bytes(&bytes)?;
                T2sDecoder::load(&mut ws, "", device)?
            };
            timings.load_ms += t_l.elapsed().as_secs_f64() * 1000.0;
            max_buf = max_buf.max(t2s.max_buffer_bytes());

            let t_r = Instant::now();
            let out = t2s.generate_semantic(&all_phone_ids, &prompt_codes, cfg, device, None)?;
            timings.lm_ms = t_r.elapsed().as_secs_f64() * 1000.0;
            out
        };

        let wav_32k = {
            let t_s = Instant::now();
            let (spec_1025, n_spec) = compute_linear_spectrogram_32k(&ref_audio.wav_32k)?;
            let spec_704 = slice_spec_704(&spec_1025, n_spec);
            timings.spec_ms = t_s.elapsed().as_secs_f64() * 1000.0;

            let t_l = Instant::now();
            let dec = {
                let bytes = read_file_bytes(&model_dir.join("sovits_v2proplus.safetensors"))?;
                let mut ws = StWeightSource::from_bytes(&bytes)?;
                SoVitsDecoder::load_with_codebook(&mut ws, "", Some(codebook_host.clone()), device)?
            };
            timings.load_ms += t_l.elapsed().as_secs_f64() * 1000.0;
            max_buf = max_buf.max(dec.max_buffer_bytes());

            let t_r = Instant::now();
            let ref_spec_t =
                Tensor::<3>::from_data(TensorData::new(spec_704, [1, 704, n_spec]), device);
            let sv_t =
                Tensor::<2>::from_data(TensorData::new(sv_vec.clone(), [1, sv_vec.len()]), device);
            let wav = dec.decode(
                &t2s_out.pred_semantic_codes,
                target_phone_ids,
                ref_spec_t,
                sv_t,
                noise_scale,
                speed,
                cfg.seed,
                device,
                None,
            )?;
            timings.decoder_ms = t_r.elapsed().as_secs_f64() * 1000.0;
            wav
        };
        (prompt_codes, codebook_host, sv_vec, t2s_out, wav_32k)
    };

    drop(codebook_host);
    drop(sv_vec);
    timings.encoder_ms = timings.hubert_ms + timings.speaker_encoder_ms + timings.spec_ms;
    timings.total_infer_ms = timings.encoder_ms + timings.lm_ms + timings.decoder_ms;
    Ok(GptSovitsStagedOutput {
        waveform_32k: wav_32k,
        sample_rate: config.native_sample_rate_hz,
        package_dtype,
        max_tensor_buffer_bytes: max_buf,
        prompt_semantic_len: prompt_codes.len(),
        gen_semantic_len: t2s_out.pred_semantic_codes.len(),
        eos_hit: t2s_out.eos_hit,
        steps_executed: t2s_out.steps_executed,
        lm_readbacks: t2s_out.lm_readbacks,
        lm_batch_frames: t2s_out.lm_batch_frames,
        timings,
    })
}

/// Complete 4-module pure-Rust Burn `0.22.1` `GPT-SoVITS v2ProPlus` engine (`32 kHz`).
#[derive(Debug, Clone)]
pub struct GptSovitsModel {
    pub config: GptSovitsConfig,
    hubert: CnHubert,
    sv_model: ERes2NetV2,
    t2s: T2sDecoder,
    sovits: SoVitsV2ProPlus,
    device: Device,
    package_dtype: String,
    max_tensor_buffer_bytes: usize,
}

impl GptSovitsModel {
    /// Load either a chunked `gpt-sovits-v2proplus` package (`manifest.json`) or a
    /// 4-file folded `.safetensors` directory sequentially (dropping raw bytes after each file).
    pub fn load(model_dir: &Path, device: &Device) -> Result<Self> {
        let cfg_bytes = read_file_bytes(&model_dir.join("config.json"))?;
        let config: GptSovitsConfig = serde_json::from_slice(&cfg_bytes)?;
        let manifest_path = model_dir.join("manifest.json");
        if manifest_path.exists() {
            let manifest = load_package_manifest(&manifest_path)?;
            let mut loader = GptSovitsPackageLoader::new(manifest, config, device.clone())?;
            stream_package_shards_from_dir(model_dir, &mut loader.acc)?;
            return loader.finalize(device);
        }

        // Load each folded safetensors archive one at a time and drop its host buffer immediately.
        let hubert = {
            let bytes = read_file_bytes(&model_dir.join("cnhubert.safetensors"))?;
            let mut ws = StWeightSource::from_bytes(&bytes)?;
            CnHubert::load(&mut ws, "", device)?
        };
        let sv_model = {
            let bytes = read_file_bytes(&model_dir.join("eres2netv2.safetensors"))?;
            let mut ws = StWeightSource::from_bytes(&bytes)?;
            ERes2NetV2::load(&mut ws, "", device)?
        };
        let t2s = {
            let bytes = read_file_bytes(&model_dir.join("t2s_s1v3.safetensors"))?;
            let mut ws = StWeightSource::from_bytes(&bytes)?;
            T2sDecoder::load(&mut ws, "", device)?
        };
        let sovits = {
            let bytes = read_file_bytes(&model_dir.join("sovits_v2proplus.safetensors"))?;
            let mut ws = StWeightSource::from_bytes(&bytes)?;
            SoVitsV2ProPlus::load(&mut ws, "", device)?
        };
        let max_buf = hubert
            .max_buffer_bytes()
            .max(sv_model.max_buffer_bytes())
            .max(t2s.max_buffer_bytes())
            .max(sovits.max_buffer_bytes());

        Ok(Self {
            config,
            hubert,
            sv_model,
            t2s,
            sovits,
            device: device.clone(),
            package_dtype: "safetensors-f32".to_string(),
            max_tensor_buffer_bytes: max_buf,
        })
    }

    pub fn package_dtype(&self) -> &str {
        &self.package_dtype
    }

    pub fn max_tensor_buffer_bytes(&self) -> usize {
        self.max_tensor_buffer_bytes
    }

    /// Stage 2a: Run `CN-HuBERT` on `wav_16k_padded` -> `[1, 768, T_50hz]`.
    pub fn extract_hubert(&self, wav_16k_padded: &[f32]) -> Tensor<3> {
        self.hubert.forward_waveform(wav_16k_padded, &self.device)
    }

    /// Stage 2b: Run `ssl_proj` + RVQ quantizer on `hubert_bct` -> `([1, 768, T_25hz], prompt_codes)`.
    pub fn extract_prompt_semantic(&self, hubert_bct: Tensor<3>) -> Result<(Tensor<3>, Vec<i64>)> {
        self.sovits.extract_latent(hubert_bct)
    }

    /// Stage 2c: Run `ERes2NetV2.forward3` on `[M, 80]` Kaldi fbank features -> `[1, 20480]`.
    pub fn extract_sv_embedding(&self, fbank: &[f32], num_frames: usize) -> Tensor<2> {
        self.sv_model
            .forward3_from_fbank(fbank, num_frames, &self.device)
    }

    /// Run Stage 2 end-to-end from [`GsvReferenceAudio`], dropping intermediate SSL tensors before Stage 3.
    pub fn prepare_conditioning(&self, ref_audio: &GsvReferenceAudio) -> Result<GsvPromptConditioning> {
        let hubert_out = self.extract_hubert(&ref_audio.wav_16k_padded);
        let (ssl_proj_out, prompt_semantic_codes) = self.extract_prompt_semantic(hubert_out)?;
        drop(ssl_proj_out);

        let (fbank, n_fbank) = compute_kaldi_fbank_80(&ref_audio.wav_16k)?;
        let sv_embedding = self.extract_sv_embedding(&fbank, n_fbank);

        let (spec_1025, n_spec) = compute_linear_spectrogram_32k(&ref_audio.wav_32k)?;
        let spec_704 = slice_spec_704(&spec_1025, n_spec);
        let _ = GSV_SPEC_BINS;
        let ref_spec_704 = Tensor::<3>::from_data(
            TensorData::new(spec_704, [1, 704, n_spec]),
            &self.device,
        );
        Ok(GsvPromptConditioning {
            prompt_semantic_codes,
            sv_embedding,
            ref_spec_704,
        })
    }

    /// Stage 3: Generate `25 Hz` semantic token IDs via KV-cached `T2sDecoder`.
    pub fn generate_semantic(
        &self,
        all_phone_ids: &[i64],
        prompt_semantic: &[i64],
        cfg: &GptSovitsSamplingConfig,
        trace: Option<&mut GptSovitsStage3Trace>,
    ) -> Result<crate::gsv_t2s::T2sOutput> {
        self.t2s
            .generate_semantic(all_phone_ids, prompt_semantic, cfg, &self.device, trace)
    }

    /// Stage 4: Decode `25 Hz` semantic tokens + target phoneme IDs -> `32 kHz` FP32 waveform.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_waveform(
        &self,
        pred_codes: &[i64],
        target_phone_ids: &[i64],
        ref_spec_704: Tensor<3>,
        sv_emb: Tensor<2>,
        noise_scale: f32,
        speed: f32,
        seed: u64,
        trace: Option<&mut GptSovitsStage4Trace>,
    ) -> Result<Vec<f32>> {
        self.sovits.decode(
            pred_codes,
            target_phone_ids,
            ref_spec_704,
            sv_emb,
            noise_scale,
            speed,
            seed,
            &self.device,
            trace,
        )
    }

    /// End-to-end synthesis from precomputed phoneme IDs and Stage 2 conditioning.
    pub fn synthesize(
        &self,
        prompt_phone_ids: &[i64],
        target_phone_ids: &[i64],
        cond: GsvPromptConditioning,
        cfg: &GptSovitsSamplingConfig,
        noise_scale: f32,
        speed: f32,
    ) -> Result<GptSovitsOutput> {
        let mut all_phone_ids = Vec::with_capacity(prompt_phone_ids.len() + target_phone_ids.len());
        all_phone_ids.extend_from_slice(prompt_phone_ids);
        all_phone_ids.extend_from_slice(target_phone_ids);

        let prompt_len = cond.prompt_semantic_codes.len();
        let t2s_out = self.generate_semantic(&all_phone_ids, &cond.prompt_semantic_codes, cfg, None)?;
        let gen_len = t2s_out.pred_semantic_codes.len();
        let wav = self.decode_waveform(
            &t2s_out.pred_semantic_codes,
            target_phone_ids,
            cond.ref_spec_704,
            cond.sv_embedding,
            noise_scale,
            speed,
            cfg.seed,
            None,
        )?;
        Ok(GptSovitsOutput {
            waveform_32k: wav,
            sample_rate: self.config.native_sample_rate_hz,
            prompt_semantic_len: prompt_len,
            gen_semantic_len: gen_len,
            eos_hit: t2s_out.eos_hit,
            steps_executed: t2s_out.steps_executed,
        })
    }

    /// Helper to upload a `[1, 704, T_spec]` host slice onto this model's device.
    pub fn upload_spec_704(&self, spec_704: &[f32], num_frames: usize) -> Tensor<3> {
        Tensor::<3>::from_data(TensorData::new(spec_704.to_vec(), [1, 704, num_frames]), &self.device)
    }

    /// Helper to upload a `[1, 20480]` SV embedding host slice onto this model's device.
    pub fn upload_sv_embedding(&self, sv_emb: &[f32]) -> Tensor<2> {
        Tensor::<2>::from_data(TensorData::new(sv_emb.to_vec(), [1, sv_emb.len()]), &self.device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{resolve_device, BackendChoice};
    use crate::gsv_sovits::{abs_to_rel, rel_to_abs};
    use crate::gsv_t2s::{apply_dedup_repetition_penalty, build_t2s_prefill_mask, GSV_T2S_VOCAB};

    #[test]
    fn kaldi_fbank_and_linear_spec_produce_finite_expected_shapes() {
        let wav_16k: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f64::consts::PI * 220.0 * i as f64 / 16_000.0).sin() as f32 * 0.2)
            .collect();
        let (fb, n_fb) = compute_kaldi_fbank_80(&wav_16k).unwrap();
        assert_eq!(n_fb, 1 + (16_000 - 400) / 160);
        assert_eq!(fb.len(), n_fb * 80);
        assert!(fb.iter().all(|v| v.is_finite()));

        let wav_32k: Vec<f32> = (0..32_000)
            .map(|i| (2.0 * std::f64::consts::PI * 220.0 * i as f64 / 32_000.0).sin() as f32 * 0.2)
            .collect();
        let (spec, n_spec) = compute_linear_spectrogram_32k(&wav_32k).unwrap();
        assert_eq!(n_spec, 50);
        assert_eq!(spec.len(), GSV_SPEC_BINS * n_spec);
        assert!(spec.iter().all(|v| v.is_finite() && *v >= 0.0));
        let s704 = slice_spec_704(&spec, n_spec);
        assert_eq!(s704.len(), 704 * n_spec);
    }

    #[test]
    fn rel_to_abs_and_abs_to_rel_shapes_and_values() {
        let device = resolve_device(BackendChoice::Cpu).unwrap();
        let l = 4usize;
        let x = Tensor::<4>::from_data(
            TensorData::new((0..(l * (2 * l - 1))).map(|i| i as f32).collect::<Vec<_>>(), [1, 1, l, 2 * l - 1]),
            &device,
        );
        let abs = rel_to_abs(x);
        assert_eq!(abs.dims(), [1, 1, l, l]);
        let abs_v = abs.to_data().try_to_vec::<f32>().unwrap();
        // Diagonal (offset = 0) sits at index l-1 = 3 for row 0
        assert_eq!(abs_v[0], 3.0);
        let rel = abs_to_rel(abs);
        assert_eq!(rel.dims(), [1, 1, l, 2 * l - 1]);
        let rel_v = rel.to_data().try_to_vec::<f32>().unwrap();
        assert_eq!(rel_v[l - 1], 3.0);
    }

    #[test]
    fn t2s_mask_and_dedup_repetition_penalty_match_upstream() {
        let device = resolve_device(BackendChoice::Cpu).unwrap();
        let m = build_t2s_prefill_mask(2, 3, &device);
        let mv = m.to_data().try_to_vec::<bool>().unwrap();
        assert_eq!(mv.len(), 25);
        // Text row 0 attends to text (0,1), masks audio (2,3,4)
        assert_eq!(&mv[0..5], &[false, false, true, true, true]);
        // Audio row 2 attends to text (0,1) + self (2), masks future (3,4)
        assert_eq!(&mv[10..15], &[false, false, false, true, true]);
        // Last audio row 4 attends to everything
        assert_eq!(&mv[20..25], &[false, false, false, false, false]);

        let mut logits = vec![2.7f32, -2.0, 1.0];
        let mut seen = [false; GSV_T2S_VOCAB];
        seen[0] = true;
        seen[1] = true;
        apply_dedup_repetition_penalty(&mut logits, &seen, 1.35);
        assert!((logits[0] - 2.0).abs() < 1e-5);
        assert!((logits[1] - (-2.7)).abs() < 1e-5);
        assert!((logits[2] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn gsv_g2p_helper_returns_ids_and_zero_bert_shape() {
        let ko = gsv_preprocess_text("안녕하세요.", "auto").unwrap();
        assert!(!ko.phoneme_ids.is_empty());
        assert_eq!(gsv_zero_bert_shape(ko.phoneme_ids.len()), [1024, ko.phoneme_ids.len()]);
        let en = gsv_preprocess_text("Hello world.", "auto").unwrap();
        assert!(!en.phoneme_ids.is_empty());
        assert_eq!(gsv_zero_bert_shape(en.phoneme_ids.len()), [1024, en.phoneme_ids.len()]);
    }
}
