//! Clean-room MIT Rust + Burn `0.22.1` inference runtime for `Qwen3-TTS-12Hz-0.6B-Base`.
//!
//! Architecture specifications match the Apache-2.0 `Qwen/Qwen3-TTS-12Hz-0.6B-Base`
//! checkpoint (`28`-layer Talker LM + `5`-layer Code Predictor + ECAPA-TDNN speaker
//! encoder) paired with the shared 12Hz audio tokenizer (`crate::codec_12hz`).

use std::path::Path;

use burn::nn::{Linear, RmsNorm};
use burn::tensor::activation::{silu, softmax};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::backend::is_cpu_device;
use crate::codec_12hz::{Codec12Hz, CODEC_HOP_LENGTH, CODEC_NUM_QUANTIZERS};
use crate::ecapa_tdnn::SpeakerEncoder;
use crate::error::{Result, VoiceError};
use crate::nn_layers::{
    causal_attn_mask, int_tensor_1d, linear_weight_bytes, load_fused_linear, load_linear,
    load_rms_norm, KvCache, RotaryEmbedding,
};
use crate::package::{
    load_package_manifest, resolve_package_dir, stream_package_shards_from_dir,
    synthesize_qwen2_tokenizer_json, PackageManifest, PackageTensorAccumulator, ShardLoadProgress,
    StWeightSource, WeightSource,
};
use crate::quant::ShardedQuantEmbedding;
use crate::safetensors_io::read_file_bytes;
use crate::sampling::{
    argmax, sample_logits_gpu, tensor_data_to_i64_vec, SamplingConfig, Xoshiro256StarStar,
};

pub const QWEN3_NUM_CODE_GROUPS: usize = 16;
pub const QWEN3_ACTIVE_CODEC_VOCAB: usize = 2_048;
pub const QWEN3_TALKER_ROPE_CACHE_LEN: usize = 4_096;
pub const QWEN3_CP_ROPE_CACHE_LEN: usize = 32;

/// Zero-shot cloning conditioning mode for `Qwen3-TTS-12Hz-0.6B-Base`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Qwen3CloneMode {
    Xvector,
    Icl,
}

impl Qwen3CloneMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Xvector => "xvector",
            Self::Icl => "icl",
        }
    }
}

/// Speaker encoder config section from `config.json`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Qwen3SpeakerEncoderConfig {
    #[serde(default = "default_enc_dim")]
    pub enc_dim: usize,
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
}

fn default_enc_dim() -> usize {
    1_024
}

fn default_sample_rate() -> u32 {
    24_000
}

impl Default for Qwen3SpeakerEncoderConfig {
    fn default() -> Self {
        Self {
            enc_dim: default_enc_dim(),
            sample_rate: default_sample_rate(),
        }
    }
}

/// 5-layer Code Predictor config section from `config.json`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Qwen3CodePredictorConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub vocab_size: usize,
    pub num_code_groups: usize,
}

/// 28-layer Talker LM config section from `config.json`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Qwen3TalkerConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub text_vocab_size: usize,
    pub text_hidden_size: usize,
    pub vocab_size: usize,
    pub num_code_groups: usize,
    pub codec_pad_id: i64,
    pub codec_bos_id: i64,
    pub codec_eos_token_id: i64,
    pub codec_think_id: i64,
    pub codec_nothink_id: i64,
    pub codec_think_bos_id: i64,
    pub codec_think_eos_id: i64,
    pub codec_language_id: std::collections::BTreeMap<String, i64>,
    pub code_predictor_config: Qwen3CodePredictorConfig,
}

/// Top-level `config.json` from `Qwen/Qwen3-TTS-12Hz-0.6B-Base`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Qwen3Config {
    pub model_type: String,
    pub im_start_token_id: i64,
    pub im_end_token_id: i64,
    pub tts_pad_token_id: i64,
    pub tts_bos_token_id: i64,
    pub tts_eos_token_id: i64,
    #[serde(default)]
    pub speaker_encoder_config: Qwen3SpeakerEncoderConfig,
    pub talker_config: Qwen3TalkerConfig,
}

/// Decoding parameters for `Qwen3Tts::generate_codes`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen3SamplingConfig {
    pub do_sample: bool,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub subtalker_dosample: bool,
    pub subtalker_temperature: f32,
    pub subtalker_top_k: usize,
    pub subtalker_top_p: f32,
    pub min_new_tokens: usize,
    pub max_new_tokens: usize,
    pub seed: u64,
    pub readback_batch_frames: usize,
}

impl Default for Qwen3SamplingConfig {
    fn default() -> Self {
        Self {
            do_sample: true,
            temperature: 0.9,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.05,
            subtalker_dosample: true,
            subtalker_temperature: 0.9,
            subtalker_top_k: 50,
            subtalker_top_p: 1.0,
            min_new_tokens: 2,
            max_new_tokens: 400,
            seed: 42,
            readback_batch_frames: crate::sampling::DEFAULT_READBACK_BATCH_FRAMES,
        }
    }
}

/// Tokenized target prompt segments (`<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`).
#[derive(Debug, Clone)]
pub struct Qwen3TargetTokens {
    pub assistant_input_ids: Vec<i64>,
    pub role_prefix_ids: Vec<i64>,
    pub target_body_ids: Vec<i64>,
}

/// Tokenized reference prompt segments for ICL (`<|im_start|>assistant\n{ref_text}<|im_end|>\n`).
#[derive(Debug, Clone)]
pub struct Qwen3RefTokens {
    pub ref_full_ids: Vec<i64>,
    pub ref_body_ids: Vec<i64>,
}

/// Captured Stage 3 Golden Test trace tensors (flattened `f32`/`i64`).
#[derive(Debug, Clone, Default)]
pub struct Qwen3Stage3Trace {
    pub prefill_embeds: Vec<f32>,
    pub prefill_shape: [usize; 3],
    pub trailing_text_hidden: Vec<f32>,
    pub trailing_shape: [usize; 3],
    pub tts_pad_embed: Vec<f32>,
    pub step0_talker_hidden: Vec<f32>,
    pub step0_c0_raw_logits: Vec<f32>,
    pub step0_c0_active_logits: Vec<f32>,
    pub step0_c0_argmax: i64,
    pub step0_cp_hidden_1_15: Vec<f32>,
    pub step0_cp_logits_1_15: Vec<f32>,
    pub step0_cp_argmax_1_15: Vec<i64>,
    pub step1_talker_hidden: Option<Vec<f32>>,
    pub step1_c0_raw_logits: Option<Vec<f32>>,
    pub step1_c0_active_logits: Option<Vec<f32>>,
    pub step1_frame_codes: Option<[i64; QWEN3_NUM_CODE_GROUPS]>,
    pub step2_c0_active_and_eos_logits: Option<Vec<f32>>,
}

/// Output of `Qwen3Tts::generate_codes`.
#[derive(Debug, Clone)]
pub struct Qwen3GenerationOutput {
    pub codec_codes: Vec<[i64; QWEN3_NUM_CODE_GROUPS]>,
    pub eos_hit: bool,
    pub lm_readbacks: usize,
    pub lm_batch_frames: usize,
}

/// Normalize a language name or alias and resolve its Talker language token ID.
pub fn resolve_qwen3_language(lang: &str, cfg: &Qwen3Config) -> Result<(String, Option<i64>)> {
    let key = lang.trim().to_ascii_lowercase();
    let canonical = match key.as_str() {
        "auto" => return Ok(("auto".to_string(), None)),
        "en" | "english" => "english",
        "ko" | "korean" => "korean",
        "zh" | "chinese" => "chinese",
        "ja" | "japanese" => "japanese",
        "de" | "german" => "german",
        "fr" | "french" => "french",
        "ru" | "russian" => "russian",
        "pt" | "portuguese" => "portuguese",
        "es" | "spanish" => "spanish",
        "it" | "italian" => "italian",
        other => {
            if cfg.talker_config.codec_language_id.contains_key(other) {
                other
            } else {
                let mut supported: Vec<&str> = cfg
                    .talker_config
                    .codec_language_id
                    .keys()
                    .map(String::as_str)
                    .collect();
                supported.sort_unstable();
                return Err(VoiceError::InvalidArgument(format!(
                    "unsupported Qwen3-TTS language `{lang}` (supported: auto, {})",
                    supported.join(", ")
                )));
            }
        }
    };
    let id = cfg
        .talker_config
        .codec_language_id
        .get(canonical)
        .copied()
        .ok_or_else(|| {
            VoiceError::InvalidArgument(format!(
                "language `{canonical}` missing from config.json codec_language_id"
            ))
        })?;
    Ok((canonical.to_string(), Some(id)))
}

/// Compute exact ICL leading waveform trim length matching Python's Stage 4 cut formula.
pub fn compute_icl_cut_samples(ref_frames: usize, total_frames: usize, full_wav_len: usize) -> usize {
    if total_frames == 0 {
        return 0;
    }
    if full_wav_len == total_frames * CODEC_HOP_LENGTH {
        return ref_frames * CODEC_HOP_LENGTH;
    }
    ((ref_frames as f64 / total_frames as f64) * (full_wav_len as f64)) as usize
}

/// Decode Qwen3-TTS codec frames through the shared [`Codec12Hz`] decoder, applying
/// reference prefix concatenation and exact trim in ICL mode.
pub fn decode_qwen3_waveform(
    codec: &Codec12Hz,
    mode: Qwen3CloneMode,
    ref_codes: Option<&[[i64; CODEC_NUM_QUANTIZERS]]>,
    gen_codes: &[[i64; CODEC_NUM_QUANTIZERS]],
) -> Result<Vec<f32>> {
    match mode {
        Qwen3CloneMode::Xvector => codec.decode(gen_codes),
        Qwen3CloneMode::Icl => {
            let r_codes = ref_codes.ok_or_else(|| {
                VoiceError::InvalidArgument("ref_codes required for ICL decoding".to_string())
            })?;
            let mut full_codes = Vec::with_capacity(r_codes.len() + gen_codes.len());
            full_codes.extend_from_slice(r_codes);
            full_codes.extend_from_slice(gen_codes);
            let full_wav = codec.decode(&full_codes)?;
            let cut = compute_icl_cut_samples(r_codes.len(), full_codes.len(), full_wav.len());
            Ok(full_wav[cut.min(full_wav.len())..].to_vec())
        }
    }
}

/// Apply HuggingFace/PyTorch `RepetitionPenaltyLogitsProcessor` in-place on a host logit slice.
pub fn apply_repetition_penalty_host(logits: &mut [f32], history: &[i64], penalty: f32) {
    if penalty == 1.0 || history.is_empty() {
        return;
    }
    for &tok in history {
        if tok >= 0 && (tok as usize) < logits.len() {
            let idx = tok as usize;
            let v = logits[idx];
            logits[idx] = if v < 0.0 { v * penalty } else { v / penalty };
        }
    }
}

/// Apply zero-readback repetition penalty on a `[1, vocab]` GPU logits tensor using `seen_counts`.
fn apply_repetition_penalty_gpu(
    raw_logits: Tensor<2>,
    seen_counts: &Tensor<2, Int>,
    penalty: f32,
) -> Tensor<2> {
    if penalty == 1.0 {
        return raw_logits;
    }
    let seen = seen_counts.clone().greater_elem(0);
    let neg = raw_logits.clone().lower_elem(0.0);
    let pen = (raw_logits.clone() / penalty).mask_where(neg, raw_logits.clone() * penalty);
    raw_logits.mask_where(seen, pen)
}

/// Host top-k + nucleus (top-p) categorical sampler matching HuggingFace `generate`.
fn sample_logits_host(
    logits: &[f32],
    do_sample: bool,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut Xoshiro256StarStar,
) -> usize {
    if !do_sample || temperature <= 0.0 {
        return argmax(logits);
    }
    let temp = temperature as f64;
    let mut indexed: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i, v as f64 / temp))
        .collect();
    if indexed.is_empty() {
        return 0;
    }
    let k = if top_k == 0 {
        indexed.len()
    } else {
        top_k.min(indexed.len())
    };
    let cmp = |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    if k < indexed.len() {
        indexed.select_nth_unstable_by(k - 1, cmp);
        indexed.truncate(k);
    }
    indexed.sort_by(cmp);

    let max_val = indexed[0].1;
    let mut probs: Vec<(usize, f64)> = Vec::with_capacity(indexed.len());
    let mut sum = 0.0f64;
    for &(id, v) in &indexed {
        let w = (v - max_val).exp();
        probs.push((id, w));
        sum += w;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return indexed[0].0;
    }
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(_, w) in &probs {
            cum += w / sum;
            keep += 1;
            if cum > top_p as f64 {
                break;
            }
        }
        probs.truncate(keep.max(1));
        sum = probs.iter().map(|(_, w)| *w).sum();
    }
    let target = rng.next_f64() * sum;
    let mut cdf = 0.0f64;
    for &(id, w) in &probs {
        cdf += w;
        if target < cdf {
            return id;
        }
    }
    probs[probs.len() - 1].0
}

fn sample_token_gpu(
    logits: &Tensor<2>,
    do_sample: bool,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut Xoshiro256StarStar,
    device: &Device,
) -> Result<Tensor<1, Int>> {
    if !do_sample || temperature <= 0.0 || top_p >= 1.0 {
        let cfg = SamplingConfig {
            greedy: !do_sample || temperature <= 0.0,
            temperature,
            topk: if top_k == 0 {
                logits.dims()[1]
            } else {
                top_k
            },
            ..Default::default()
        };
        return Ok(sample_logits_gpu(logits, &cfg, rng, device));
    }
    // Nucleus filtering (`top_p < 1.0`): read back logits to host to avoid Burn `float_sort` panic on WebGPU.
    let vals = logits
        .clone()
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| VoiceError::Safetensors(format!("top_p readout: {e:?}")))?;
    let tok = sample_logits_host(&vals, do_sample, temperature, top_k, top_p, rng) as i64;
    Ok(int_tensor_1d(&[tok], device))
}

#[derive(Debug, Clone, Copy)]
struct StackSpec {
    num_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rms_norm_eps: f64,
    rope_theta: f64,
    rope_cache_len: usize,
}

#[derive(Debug, Clone)]
struct ResizeMlp {
    linear_fc1: Linear,
    linear_fc2: Linear,
}

impl ResizeMlp {
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        in_dim: usize,
        hidden_dim: usize,
        out_dim: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            linear_fc1: load_linear(
                ws,
                &format!("{prefix}.linear_fc1"),
                in_dim,
                hidden_dim,
                true,
                device,
            )?,
            linear_fc2: load_linear(
                ws,
                &format!("{prefix}.linear_fc2"),
                hidden_dim,
                out_dim,
                true,
                device,
            )?,
        })
    }

    fn max_buffer_bytes(&self) -> usize {
        linear_weight_bytes(&self.linear_fc1).max(linear_weight_bytes(&self.linear_fc2))
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.linear_fc2.forward(silu(self.linear_fc1.forward(x)))
    }
}

#[derive(Debug, Clone)]
struct Qwen3TransformerBlock {
    input_layernorm: RmsNorm,
    qkv_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    o_proj: Linear,
    post_attention_layernorm: RmsNorm,
    gate_up_proj: Linear,
    down_proj: Linear,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
}

impl Qwen3TransformerBlock {
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        spec: StackSpec,
        device: &Device,
    ) -> Result<Self> {
        let q_dim = spec.num_heads * spec.head_dim;
        let kv_dim = spec.num_kv_heads * spec.head_dim;
        let q_prefix = format!("{prefix}.self_attn.q_proj");
        let k_prefix = format!("{prefix}.self_attn.k_proj");
        let v_prefix = format!("{prefix}.self_attn.v_proj");
        let gate_prefix = format!("{prefix}.mlp.gate_proj");
        let up_prefix = format!("{prefix}.mlp.up_proj");
        Ok(Self {
            input_layernorm: load_rms_norm(
                ws,
                &format!("{prefix}.input_layernorm"),
                spec.hidden_size,
                spec.rms_norm_eps,
                device,
            )?,
            qkv_proj: load_fused_linear(
                ws,
                &[(&q_prefix, q_dim), (&k_prefix, kv_dim), (&v_prefix, kv_dim)],
                spec.hidden_size,
                false,
                device,
            )?,
            q_norm: load_rms_norm(
                ws,
                &format!("{prefix}.self_attn.q_norm"),
                spec.head_dim,
                spec.rms_norm_eps,
                device,
            )?,
            k_norm: load_rms_norm(
                ws,
                &format!("{prefix}.self_attn.k_norm"),
                spec.head_dim,
                spec.rms_norm_eps,
                device,
            )?,
            o_proj: load_linear(
                ws,
                &format!("{prefix}.self_attn.o_proj"),
                q_dim,
                spec.hidden_size,
                false,
                device,
            )?,
            post_attention_layernorm: load_rms_norm(
                ws,
                &format!("{prefix}.post_attention_layernorm"),
                spec.hidden_size,
                spec.rms_norm_eps,
                device,
            )?,
            gate_up_proj: load_fused_linear(
                ws,
                &[
                    (&gate_prefix, spec.intermediate_size),
                    (&up_prefix, spec.intermediate_size),
                ],
                spec.hidden_size,
                false,
                device,
            )?,
            down_proj: load_linear(
                ws,
                &format!("{prefix}.mlp.down_proj"),
                spec.intermediate_size,
                spec.hidden_size,
                false,
                device,
            )?,
            num_heads: spec.num_heads,
            num_kv_heads: spec.num_kv_heads,
            head_dim: spec.head_dim,
            intermediate_size: spec.intermediate_size,
        })
    }

    fn max_buffer_bytes(&self) -> usize {
        linear_weight_bytes(&self.qkv_proj)
            .max(linear_weight_bytes(&self.o_proj))
            .max(linear_weight_bytes(&self.gate_up_proj))
            .max(linear_weight_bytes(&self.down_proj))
    }

    fn forward(
        &self,
        x: Tensor<3>,
        layer_idx: usize,
        cos: &Tensor<4>,
        sin: &Tensor<4>,
        mask: Option<&Tensor<4, Bool>>,
        cache: &mut KvCache,
    ) -> Tensor<3> {
        let [b, q_len, _] = x.dims();
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let groups = self.num_heads / self.num_kv_heads;

        let h = self.input_layernorm.forward(x.clone());
        let qkv = self.qkv_proj.forward(h);

        // Apply per-head QK-norm strictly BEFORE RoPE.
        let (q, k, v) = if q_len == 1 {
            let q = self
                .q_norm
                .forward(
                    qkv.clone()
                        .narrow(2, 0, q_dim)
                        .reshape([b, self.num_heads, 1, self.head_dim]),
                );
            let k = self
                .k_norm
                .forward(
                    qkv.clone()
                        .narrow(2, q_dim, kv_dim)
                        .reshape([b, self.num_kv_heads, 1, self.head_dim]),
                );
            let v = qkv
                .narrow(2, q_dim + kv_dim, kv_dim)
                .reshape([b, self.num_kv_heads, 1, self.head_dim]);
            (q, k, v)
        } else {
            let q = self
                .q_norm
                .forward(
                    qkv.clone()
                        .narrow(2, 0, q_dim)
                        .reshape([b, q_len, self.num_heads, self.head_dim]),
                )
                .swap_dims(1, 2);
            let k = self
                .k_norm
                .forward(
                    qkv.clone()
                        .narrow(2, q_dim, kv_dim)
                        .reshape([b, q_len, self.num_kv_heads, self.head_dim]),
                )
                .swap_dims(1, 2);
            let v = qkv
                .narrow(2, q_dim + kv_dim, kv_dim)
                .reshape([b, q_len, self.num_kv_heads, self.head_dim])
                .swap_dims(1, 2);
            (q, k, v)
        };

        let (q, k) = RotaryEmbedding::apply_with_cos_sin(q, k, cos, sin);
        let (k_full, v_full) = cache.append(layer_idx, k, v);
        let kv_len = k_full.dims()[2];
        let scale = (self.head_dim as f32).powf(-0.5);

        let attn = if q_len == 1 {
            let q_g = q.reshape([b, self.num_kv_heads, groups, self.head_dim]);
            let scores = q_g.matmul(k_full.swap_dims(2, 3)) * scale;
            let probs = softmax(scores, 3);
            probs.matmul(v_full).reshape([b, 1, q_dim])
        } else {
            let q_g = q.reshape([b, self.num_kv_heads, groups * q_len, self.head_dim]);
            let mut scores = (q_g.matmul(k_full.swap_dims(2, 3)) * scale).reshape([
                b,
                self.num_heads,
                q_len,
                kv_len,
            ]);
            if let Some(m) = mask {
                scores = scores.mask_fill(m.clone(), f32::NEG_INFINITY);
            }
            let probs = softmax(scores, 3).reshape([b, self.num_kv_heads, groups * q_len, kv_len]);
            probs
                .matmul(v_full)
                .reshape([b, self.num_heads, q_len, self.head_dim])
                .swap_dims(1, 2)
                .reshape([b, q_len, q_dim])
        };

        let x = x + self.o_proj.forward(attn);
        let m = self.post_attention_layernorm.forward(x.clone());
        let gu = self.gate_up_proj.forward(m);
        let gate = gu.clone().narrow(2, 0, self.intermediate_size);
        let up = gu.narrow(2, self.intermediate_size, self.intermediate_size);
        x + self.down_proj.forward(silu(gate) * up)
    }
}

#[derive(Debug, Clone)]
struct Qwen3TransformerStack {
    layers: Vec<Qwen3TransformerBlock>,
    norm: RmsNorm,
    rope: RotaryEmbedding,
    causal_mask_2x2: Tensor<4, Bool>,
    spec: StackSpec,
}

impl Qwen3TransformerStack {
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        spec: StackSpec,
        device: &Device,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(spec.num_layers);
        for i in 0..spec.num_layers {
            layers.push(Qwen3TransformerBlock::load(
                ws,
                &format!("{prefix}.layers.{i}"),
                spec,
                device,
            )?);
        }
        let norm = load_rms_norm(
            ws,
            &format!("{prefix}.norm"),
            spec.hidden_size,
            spec.rms_norm_eps,
            device,
        )?;
        // Interleaved 3D MRoPE with identical axes reduces exactly to 1D split-half RoPE.
        let rope = RotaryEmbedding::standard_cached(
            spec.head_dim,
            spec.rope_theta,
            spec.rope_cache_len,
            device,
        );
        let causal_mask_2x2 = causal_attn_mask(2, 2, None, device);
        Ok(Self {
            layers,
            norm,
            rope,
            causal_mask_2x2,
            spec,
        })
    }

    fn max_buffer_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(Qwen3TransformerBlock::max_buffer_bytes)
            .max()
            .unwrap_or(0)
    }

    fn new_cache_with_capacity(
        &self,
        batch_size: usize,
        capacity: usize,
        device: &Device,
    ) -> KvCache {
        KvCache::with_capacity(
            self.layers.len(),
            batch_size,
            self.spec.num_kv_heads,
            capacity,
            self.spec.head_dim,
            device,
        )
    }

    fn forward(&self, x: Tensor<3>, cache: &mut KvCache, device: &Device) -> Tensor<3> {
        let start_pos = cache.seq_len();
        let q_len = x.dims()[1];
        let (cos, sin) = self.rope.cos_sin(start_pos, q_len, device);
        let mask = if q_len == 2 && start_pos == 0 {
            Some(self.causal_mask_2x2.clone())
        } else if q_len > 1 {
            Some(causal_attn_mask(q_len, start_pos + q_len, None, device))
        } else {
            None
        };
        let mut h = x;
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(h, i, &cos, &sin, mask.as_ref(), cache);
        }
        self.norm.forward(h)
    }
}

/// Incremental one-shard-at-a-time loader for chunked `Qwen3-TTS-12Hz-0.6B-Base` LM packages.
pub struct Qwen3PackageLoader {
    config: Qwen3Config,
    tokenizer: Tokenizer,
    acc: PackageTensorAccumulator,
    device: Device,
}

impl Qwen3PackageLoader {
    pub fn new(
        manifest: PackageManifest,
        config: Qwen3Config,
        tokenizer_bytes: &[u8],
        device: &Device,
    ) -> Result<Self> {
        #[cfg(target_arch = "wasm32")]
        tokenizers::utils::parallelism::set_parallelism(false);

        let tokenizer = Tokenizer::from_bytes(tokenizer_bytes)
            .map_err(|e| VoiceError::Tokenizer(format!("tokenizer bytes: {e}")))?;
        let acc = PackageTensorAccumulator::new(manifest, device.clone())?;
        Ok(Self {
            config,
            tokenizer,
            acc,
            device: device.clone(),
        })
    }

    pub fn push_shard(
        &mut self,
        shard_index: usize,
        shard_bytes: &[u8],
    ) -> Result<ShardLoadProgress> {
        self.acc.push_shard(shard_index, shard_bytes)
    }

    pub fn finish(mut self) -> Result<Qwen3Tts> {
        self.acc.ensure_complete()?;
        Qwen3Tts::from_weight_source(self.config, self.tokenizer, &mut self.acc, self.device)
    }
}

fn load_qwen3_tokenizer_from_dir(dir: &Path) -> Result<Tokenizer> {
    let tok_nested = dir.join("tokenizer").join("tokenizer.json");
    if tok_nested.exists() {
        return Tokenizer::from_file(&tok_nested)
            .map_err(|e| VoiceError::Tokenizer(format!("{}: {e}", tok_nested.display())));
    }
    let tok_direct = dir.join("tokenizer.json");
    if tok_direct.exists() {
        return Tokenizer::from_file(&tok_direct)
            .map_err(|e| VoiceError::Tokenizer(format!("{}: {e}", tok_direct.display())));
    }
    let vocab_bytes = read_file_bytes(&dir.join("vocab.json"))?;
    let merges_bytes = read_file_bytes(&dir.join("merges.txt"))?;
    let tok_cfg_bytes = read_file_bytes(&dir.join("tokenizer_config.json"))?;
    let tok_json = synthesize_qwen2_tokenizer_json(&vocab_bytes, &merges_bytes, &tok_cfg_bytes)?;
    Tokenizer::from_bytes(&tok_json)
        .map_err(|e| VoiceError::Tokenizer(format!("synthesized Qwen2 tokenizer: {e}")))
}

fn decode_qwen3_batch_tokens(
    data: TensorData,
    batch_len: usize,
) -> Result<Vec<[i64; QWEN3_NUM_CODE_GROUPS]>> {
    let flat = tensor_data_to_i64_vec(data)?;
    let expected = batch_len * QWEN3_NUM_CODE_GROUPS;
    if flat.len() != expected {
        return Err(VoiceError::Safetensors(format!(
            "batched token readout length mismatch: expected {expected}, got {}",
            flat.len()
        )));
    }
    let mut out = Vec::with_capacity(batch_len);
    for row in 0..batch_len {
        let mut frame = [0i64; QWEN3_NUM_CODE_GROUPS];
        let start = row * QWEN3_NUM_CODE_GROUPS;
        frame.copy_from_slice(&flat[start..start + QWEN3_NUM_CODE_GROUPS]);
        out.push(frame);
    }
    Ok(out)
}

/// Clean-room MIT `Qwen3-TTS-12Hz-0.6B-Base` inference runtime.
pub struct Qwen3Tts {
    pub config: Qwen3Config,
    tokenizer: Tokenizer,
    speaker_encoder: SpeakerEncoder,
    talker: Qwen3TransformerStack,
    code_predictor: Qwen3TransformerStack,
    text_embedding: ShardedQuantEmbedding,
    text_projection: ResizeMlp,
    talker_codec_embedding: Tensor<2>,
    talker_codec_head: Linear,
    cp_codec_embeddings: Vec<Tensor<2>>,
    cp_lm_heads: Vec<Linear>,
    small_to_mtp_projection: Option<Linear>,
    vocab_arange: Tensor<2, Int>,
    suppress_mask: Tensor<2, Bool>,
    eos_mask: Tensor<2, Bool>,
    package_dtype: String,
    max_tensor_buffer_bytes: usize,
    device: Device,
}

impl Qwen3Tts {
    fn from_weight_source(
        config: Qwen3Config,
        tokenizer: Tokenizer,
        ws: &mut dyn WeightSource,
        device: Device,
    ) -> Result<Self> {
        let tc = &config.talker_config;
        let cp = &tc.code_predictor_config;
        if tc.num_code_groups != QWEN3_NUM_CODE_GROUPS {
            return Err(VoiceError::InvalidConfig(format!(
                "expected {QWEN3_NUM_CODE_GROUPS} code groups, got {}",
                tc.num_code_groups
            )));
        }

        let speaker_encoder = SpeakerEncoder::load(
            ws,
            "speaker_encoder",
            config.speaker_encoder_config.enc_dim,
            &device,
        )?;
        let talker_spec = StackSpec {
            num_layers: tc.num_hidden_layers,
            hidden_size: tc.hidden_size,
            intermediate_size: tc.intermediate_size,
            num_heads: tc.num_attention_heads,
            num_kv_heads: tc.num_key_value_heads,
            head_dim: tc.head_dim,
            rms_norm_eps: tc.rms_norm_eps,
            rope_theta: tc.rope_theta,
            rope_cache_len: QWEN3_TALKER_ROPE_CACHE_LEN,
        };
        let cp_spec = StackSpec {
            num_layers: cp.num_hidden_layers,
            hidden_size: cp.hidden_size,
            intermediate_size: cp.intermediate_size,
            num_heads: cp.num_attention_heads,
            num_kv_heads: cp.num_key_value_heads,
            head_dim: cp.head_dim,
            rms_norm_eps: cp.rms_norm_eps,
            rope_theta: cp.rope_theta,
            rope_cache_len: QWEN3_CP_ROPE_CACHE_LEN,
        };
        let talker = Qwen3TransformerStack::load(ws, "talker.model", talker_spec, &device)?;
        let code_predictor =
            Qwen3TransformerStack::load(ws, "talker.code_predictor.model", cp_spec, &device)?;

        let text_embedding = ws.quant_embedding(
            "talker.model.text_embedding.weight",
            [tc.text_vocab_size, tc.text_hidden_size],
        )?;
        let text_projection = ResizeMlp::load(
            ws,
            "talker.text_projection",
            tc.text_hidden_size,
            tc.text_hidden_size,
            tc.hidden_size,
            &device,
        )?;
        let talker_codec_embedding = ws.tensor_2d(
            "talker.model.codec_embedding.weight",
            [tc.vocab_size, tc.hidden_size],
            &device,
        )?;
        let talker_codec_head = load_linear(
            ws,
            "talker.codec_head",
            tc.hidden_size,
            tc.vocab_size,
            false,
            &device,
        )?;

        let num_rest = tc.num_code_groups - 1;
        let mut cp_codec_embeddings = Vec::with_capacity(num_rest);
        let mut cp_lm_heads = Vec::with_capacity(num_rest);
        for g in 0..num_rest {
            cp_codec_embeddings.push(ws.tensor_2d(
                &format!("talker.code_predictor.model.codec_embedding.{g}.weight"),
                [cp.vocab_size, tc.hidden_size],
                &device,
            )?);
            cp_lm_heads.push(load_linear(
                ws,
                &format!("talker.code_predictor.lm_head.{g}"),
                cp.hidden_size,
                cp.vocab_size,
                false,
                &device,
            )?);
        }
        let small_to_mtp_projection = if cp.hidden_size != tc.hidden_size
            || ws.contains("talker.code_predictor.small_to_mtp_projection.weight")
        {
            Some(load_linear(
                ws,
                "talker.code_predictor.small_to_mtp_projection",
                tc.hidden_size,
                cp.hidden_size,
                true,
                &device,
            )?)
        } else {
            None
        };

        let arange_vals: Vec<i64> = (0..tc.vocab_size as i64).collect();
        let vocab_arange = Tensor::<2, Int>::from_data(
            TensorData::new(arange_vals, [1, tc.vocab_size]),
            &device,
        );
        let mut suppress = vec![false; tc.vocab_size];
        let active_cutoff = tc.vocab_size.saturating_sub(1_024);
        for (i, slot) in suppress.iter_mut().enumerate().skip(active_cutoff) {
            if i as i64 != tc.codec_eos_token_id {
                *slot = true;
            }
        }
        let suppress_mask =
            Tensor::<2, Bool>::from_data(TensorData::new(suppress, [1, tc.vocab_size]), &device);

        let mut eos = vec![false; tc.vocab_size];
        if tc.codec_eos_token_id >= 0 && (tc.codec_eos_token_id as usize) < tc.vocab_size {
            eos[tc.codec_eos_token_id as usize] = true;
        }
        let eos_mask =
            Tensor::<2, Bool>::from_data(TensorData::new(eos, [1, tc.vocab_size]), &device);

        let max_tensor_buffer_bytes = speaker_encoder
            .max_buffer_bytes()
            .max(talker.max_buffer_bytes())
            .max(code_predictor.max_buffer_bytes())
            .max(text_projection.max_buffer_bytes())
            .max(text_embedding.max_part_bytes())
            .max(tc.vocab_size * tc.hidden_size * 4)
            .max(linear_weight_bytes(&talker_codec_head))
            .max(cp.vocab_size * cp.hidden_size * 4);

        let package_dtype = ws.dtype_label().to_string();
        Ok(Self {
            config,
            tokenizer,
            speaker_encoder,
            talker,
            code_predictor,
            text_embedding,
            text_projection,
            talker_codec_embedding,
            talker_codec_head,
            cp_codec_embeddings,
            cp_lm_heads,
            small_to_mtp_projection,
            vocab_arange,
            suppress_mask,
            eos_mask,
            package_dtype,
            max_tensor_buffer_bytes,
            device,
        })
    }

    /// Load from either a chunked `manifest.json` package (`qwen3-tts-lm` or `voice-clone-bundle`)
    /// or a raw HF directory (`config.json`, `model.safetensors`, and `vocab.json`/`merges.txt`/`tokenizer_config.json`).
    pub fn load(model_dir: &Path, device: &Device) -> Result<Self> {
        #[cfg(target_arch = "wasm32")]
        tokenizers::utils::parallelism::set_parallelism(false);

        let resolved_dir = resolve_package_dir(model_dir, "lm")?;
        let config: Qwen3Config =
            serde_json::from_slice(&read_file_bytes(&resolved_dir.join("config.json"))?)?;
        let manifest_path = resolved_dir.join("manifest.json");
        if manifest_path.exists() {
            let manifest = load_package_manifest(&manifest_path)?;
            let tok_bytes =
                read_file_bytes(&resolved_dir.join("tokenizer").join("tokenizer.json"))?;
            let mut loader = Qwen3PackageLoader::new(manifest, config, &tok_bytes, device)?;
            stream_package_shards_from_dir(&resolved_dir, &mut loader.acc)?;
            return loader.finish();
        }

        let tokenizer = load_qwen3_tokenizer_from_dir(&resolved_dir)?;
        let ckpt_bytes = read_file_bytes(&resolved_dir.join("model.safetensors"))?;
        let mut ws = StWeightSource::from_bytes(&ckpt_bytes)?;
        let model = Self::from_weight_source(config, tokenizer, &mut ws, device.clone())?;
        drop(ws);
        drop(ckpt_bytes);
        Ok(model)
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn package_dtype(&self) -> &str {
        &self.package_dtype
    }

    pub fn max_tensor_buffer_bytes(&self) -> usize {
        self.max_tensor_buffer_bytes
    }

    pub fn host_embedding_bytes(&self) -> usize {
        self.text_embedding.resident_bytes()
    }

    pub fn speaker_encoder(&self) -> &SpeakerEncoder {
        &self.speaker_encoder
    }

    /// Tokenize target prompt matching upstream `_build_assistant_text`.
    pub fn tokenize_target(&self, target_text: &str) -> Result<Qwen3TargetTokens> {
        #[cfg(target_arch = "wasm32")]
        tokenizers::utils::parallelism::set_parallelism(false);

        let prompt = format!("<|im_start|>assistant\n{target_text}<|im_end|>\n<|im_start|>assistant\n");
        let enc = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| VoiceError::Tokenizer(e.to_string()))?;
        let ids: Vec<i64> = enc.get_ids().iter().map(|&id| id as i64).collect();
        if ids.len() <= 8 {
            return Err(VoiceError::Tokenizer(format!(
                "tokenized target prompt unexpectedly short ({} tokens)",
                ids.len()
            )));
        }
        Ok(Qwen3TargetTokens {
            role_prefix_ids: ids[..3].to_vec(),
            target_body_ids: ids[3..ids.len() - 5].to_vec(),
            assistant_input_ids: ids,
        })
    }

    /// Tokenize reference prompt for ICL matching upstream `_build_ref_text`.
    pub fn tokenize_ref(&self, ref_text: &str) -> Result<Qwen3RefTokens> {
        #[cfg(target_arch = "wasm32")]
        tokenizers::utils::parallelism::set_parallelism(false);

        let prompt = format!("<|im_start|>assistant\n{ref_text}<|im_end|>\n");
        let enc = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| VoiceError::Tokenizer(e.to_string()))?;
        let ids: Vec<i64> = enc.get_ids().iter().map(|&id| id as i64).collect();
        if ids.len() <= 5 {
            return Err(VoiceError::Tokenizer(format!(
                "tokenized ref prompt unexpectedly short ({} tokens)",
                ids.len()
            )));
        }
        Ok(Qwen3RefTokens {
            ref_body_ids: ids[3..ids.len() - 2].to_vec(),
            ref_full_ids: ids,
        })
    }

    /// Extract raw `[1, 1024]` x-vector speaker embedding, plus `[1, 128, T_mel]` host mel vector.
    pub fn extract_speaker_embedding(
        &self,
        wav_24k: &[f32],
    ) -> Result<(Tensor<2>, Vec<f32>, usize)> {
        self.speaker_encoder.extract_xvector(wav_24k, &self.device)
    }

    /// Construct a `[1, enc_dim]` speaker embedding tensor on this model's device from host FP32 data.
    pub fn speaker_embedding_from_slice(&self, emb: &[f32]) -> Result<Tensor<2>> {
        let enc_dim = self.config.speaker_encoder_config.enc_dim;
        if emb.len() != enc_dim {
            return Err(VoiceError::InvalidConfig(format!(
                "speaker embedding length mismatch: expected {enc_dim}, got {}",
                emb.len()
            )));
        }
        Ok(Tensor::<2>::from_data(
            TensorData::new(emb.to_vec(), [1, enc_dim]),
            &self.device,
        ))
    }

    fn text_embed_proj(&self, ids: &[i64]) -> Result<Tensor<3>> {
        let len = ids.len();
        let dim = self.config.talker_config.text_hidden_size;
        let emb = self
            .text_embedding
            .lookup_tensor_2d(ids, &self.device)?
            .reshape([1, len, dim]);
        Ok(self.text_projection.forward(emb))
    }

    fn embed_talker_codec_ids(&self, ids: &[i64]) -> Tensor<3> {
        let len = ids.len();
        let h = self.config.talker_config.hidden_size;
        let idx = int_tensor_1d(ids, &self.device);
        self.talker_codec_embedding
            .clone()
            .select(0, idx)
            .reshape([1, len, h])
    }

    fn embed_ref_codes_sum(&self, ref_codes: &[[i64; QWEN3_NUM_CODE_GROUPS]]) -> Tensor<3> {
        let t_ref = ref_codes.len();
        let h = self.config.talker_config.hidden_size;
        let mut c0_ids = Vec::with_capacity(t_ref);
        for row in ref_codes {
            c0_ids.push(row[0]);
        }
        let mut sum = self.embed_talker_codec_ids(&c0_ids);
        let mut group_ids = vec![0i64; t_ref];
        for (g, emb_table) in self.cp_codec_embeddings.iter().enumerate() {
            for (t, row) in ref_codes.iter().enumerate() {
                group_ids[t] = row[g + 1];
            }
            let idx = int_tensor_1d(&group_ids, &self.device);
            let e = emb_table.clone().select(0, idx).reshape([1, t_ref, h]);
            sum = sum + e;
        }
        sum
    }

    fn build_prefill_and_trailing(
        &self,
        mode: Qwen3CloneMode,
        target: &Qwen3TargetTokens,
        ref_tokens: Option<&Qwen3RefTokens>,
        spk_emb_1_1024: &Tensor<2>,
        ref_codes: Option<&[[i64; QWEN3_NUM_CODE_GROUPS]]>,
        language_id: Option<i64>,
    ) -> Result<(Tensor<3>, Tensor<3>, Tensor<3>)> {
        let tc = &self.config.talker_config;
        let h = tc.hidden_size;

        let special_e = self.text_embed_proj(&[
            self.config.tts_bos_token_id,
            self.config.tts_eos_token_id,
            self.config.tts_pad_token_id,
        ])?;
        let tts_bos_e = special_e.clone().narrow(1, 0, 1);
        let tts_eos_e = special_e.clone().narrow(1, 1, 1);
        let tts_pad_e = special_e.narrow(1, 2, 1);

        let codec_prefix_ids: Vec<i64> = match language_id {
            None => vec![
                tc.codec_nothink_id,
                tc.codec_think_bos_id,
                tc.codec_think_eos_id,
            ],
            Some(lid) => vec![
                tc.codec_think_id,
                tc.codec_think_bos_id,
                lid,
                tc.codec_think_eos_id,
            ],
        };
        let codec_emb_0 = self.embed_talker_codec_ids(&codec_prefix_ids);
        let codec_emb_1 = self.embed_talker_codec_ids(&[tc.codec_pad_id, tc.codec_bos_id]);
        let codec_in = Tensor::cat(
            vec![
                codec_emb_0,
                spk_emb_1_1024.clone().reshape([1, 1, h]),
                codec_emb_1,
            ],
            1,
        );
        let codec_in_len = codec_in.dims()[1];
        let role_embed = self.text_embed_proj(&target.role_prefix_ids)?;
        let header_text = Tensor::cat(
            vec![
                tts_pad_e.clone().repeat_dim(1, codec_in_len - 2),
                tts_bos_e,
            ],
            1,
        );
        let header_embed = header_text + codec_in.clone().narrow(1, 0, codec_in_len - 1);
        let prefix_embed = Tensor::cat(vec![role_embed, header_embed], 1);

        match mode {
            Qwen3CloneMode::Xvector => {
                let first_tok_e = self.text_embed_proj(&target.target_body_ids[..1])?
                    + codec_in.narrow(1, codec_in_len - 1, 1);
                let prefill = Tensor::cat(vec![prefix_embed, first_tok_e], 1);
                let trailing = if target.target_body_ids.len() > 1 {
                    let rest_e = self.text_embed_proj(&target.target_body_ids[1..])?;
                    Tensor::cat(vec![rest_e, tts_eos_e], 1)
                } else {
                    tts_eos_e
                };
                Ok((prefill, trailing, tts_pad_e))
            }
            Qwen3CloneMode::Icl => {
                let r_tok = ref_tokens.ok_or_else(|| {
                    VoiceError::InvalidArgument("ref_tokens required in ICL mode".to_string())
                })?;
                let r_codes = ref_codes.ok_or_else(|| {
                    VoiceError::InvalidArgument("ref_codes required in ICL mode".to_string())
                })?;
                if r_codes.is_empty() {
                    return Err(VoiceError::InvalidArgument(
                        "ref_codes is empty in ICL mode".to_string(),
                    ));
                }
                let mut combined_ids =
                    Vec::with_capacity(r_tok.ref_body_ids.len() + target.target_body_ids.len());
                combined_ids.extend_from_slice(&r_tok.ref_body_ids);
                combined_ids.extend_from_slice(&target.target_body_ids);
                let text_embed =
                    Tensor::cat(vec![self.text_embed_proj(&combined_ids)?, tts_eos_e], 1);
                let bos_e = self.embed_talker_codec_ids(&[tc.codec_bos_id]);
                let ref_frames_e = self.embed_ref_codes_sum(r_codes);
                let codec_embed = Tensor::cat(vec![bos_e, ref_frames_e], 1);

                let t1 = text_embed.dims()[1];
                let t2 = codec_embed.dims()[1];
                let (icl_embed, trailing) = if t1 > t2 {
                    (
                        text_embed.clone().narrow(1, 0, t2) + codec_embed,
                        text_embed.narrow(1, t2, t1 - t2),
                    )
                } else {
                    let padded_text = if t2 > t1 {
                        Tensor::cat(vec![text_embed, tts_pad_e.clone().repeat_dim(1, t2 - t1)], 1)
                    } else {
                        text_embed
                    };
                    (padded_text + codec_embed, tts_pad_e.clone())
                };
                let prefill = Tensor::cat(vec![prefix_embed, icl_embed], 1);
                Ok((prefill, trailing, tts_pad_e))
            }
        }
    }

    fn run_code_predictor_frame(
        &self,
        past_hidden_1_h: &Tensor<2>,
        c0_tok: &Tensor<1, Int>,
        cp_cache: &mut KvCache,
        cfg: &Qwen3SamplingConfig,
        rng: &mut Xoshiro256StarStar,
        mut capture_step0: Option<&mut (Vec<f32>, Vec<f32>)>,
    ) -> Result<(Vec<Tensor<1, Int>>, Tensor<2>)> {
        let h = self.config.talker_config.hidden_size;
        let cp_h_dim = self.config.talker_config.code_predictor_config.hidden_size;
        let c0_emb = self
            .talker_codec_embedding
            .clone()
            .select(0, c0_tok.clone()); // [1, h]
        let mut frame_sum = c0_emb.clone();
        let mut frame_tokens = Vec::with_capacity(QWEN3_NUM_CODE_GROUPS);
        frame_tokens.push(c0_tok.clone());

        let cp_stack = Tensor::cat(vec![past_hidden_1_h.clone(), c0_emb], 0).reshape([1, 2, h]);
        let cp_in = if let Some(proj) = &self.small_to_mtp_projection {
            proj.forward(cp_stack)
        } else {
            cp_stack
        };

        cp_cache.reset();
        let mut cp_h = self
            .code_predictor
            .forward(cp_in, cp_cache, &self.device)
            .narrow(1, 1, 1)
            .reshape([1, cp_h_dim]);

        let num_rest = self.config.talker_config.num_code_groups - 1;
        for g in 0..num_rest {
            let g_logits = self.cp_lm_heads[g].forward(cp_h.clone()); // [1, 2048]
            if let Some((h_buf, l_buf)) = capture_step0.as_deref_mut() {
                let hv = cp_h
                    .to_data()
                    .try_to_vec::<f32>()
                    .map_err(|e| VoiceError::Safetensors(format!("cp h0 readout: {e:?}")))?;
                let lv = g_logits
                    .clone()
                    .to_data()
                    .try_to_vec::<f32>()
                    .map_err(|e| VoiceError::Safetensors(format!("cp l0 readout: {e:?}")))?;
                h_buf.extend_from_slice(&hv);
                l_buf.extend_from_slice(&lv);
            }
            let cg_tok = sample_token_gpu(
                &g_logits,
                cfg.subtalker_dosample,
                cfg.subtalker_temperature,
                cfg.subtalker_top_k,
                cfg.subtalker_top_p,
                rng,
                &self.device,
            )?;
            frame_tokens.push(cg_tok.clone());
            let cg_emb = self.cp_codec_embeddings[g].clone().select(0, cg_tok);
            frame_sum = frame_sum + cg_emb.clone();
            if g < num_rest - 1 {
                let step_in = if let Some(proj) = &self.small_to_mtp_projection {
                    proj.forward(cg_emb.reshape([1, 1, h]))
                } else {
                    cg_emb.reshape([1, 1, h])
                };
                cp_h = self
                    .code_predictor
                    .forward(step_in, cp_cache, &self.device)
                    .reshape([1, cp_h_dim]);
            }
        }
        Ok((frame_tokens, frame_sum))
    }

    /// Generate 16-group codec frames (`[T_gen][16]`) using preallocated KV caches and
    /// zero-readback GPU `repetition_penalty` + control-token suppression.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_codes(
        &self,
        mode: Qwen3CloneMode,
        target: &Qwen3TargetTokens,
        ref_tokens: Option<&Qwen3RefTokens>,
        spk_emb_1_1024: &Tensor<2>,
        ref_codes: Option<&[[i64; QWEN3_NUM_CODE_GROUPS]]>,
        language_id: Option<i64>,
        cfg: &Qwen3SamplingConfig,
        mut trace: Option<&mut Qwen3Stage3Trace>,
    ) -> Result<Qwen3GenerationOutput> {
        let tc = &self.config.talker_config;
        let h = tc.hidden_size;
        let eos_id = tc.codec_eos_token_id;
        let (prefill, trailing, tts_pad_e) = self.build_prefill_and_trailing(
            mode,
            target,
            ref_tokens,
            spk_emb_1_1024,
            ref_codes,
            language_id,
        )?;
        let prefill_len = prefill.dims()[1];
        let trailing_len = trailing.dims()[1];
        let tts_pad_2d = tts_pad_e.reshape([1, h]);

        if let Some(tr) = trace.as_deref_mut() {
            tr.prefill_embeds = prefill
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("prefill readout: {e:?}")))?;
            tr.prefill_shape = [1, prefill_len, h];
            tr.trailing_text_hidden = trailing
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("trailing readout: {e:?}")))?;
            tr.trailing_shape = [1, trailing_len, h];
            tr.tts_pad_embed = tts_pad_2d
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("tts_pad readout: {e:?}")))?;
        }

        // Preallocate both KV caches once across the full generation run.
        let mut talker_cache = self.talker.new_cache_with_capacity(
            1,
            prefill_len + cfg.max_new_tokens + 2,
            &self.device,
        );
        let mut cp_cache = self
            .code_predictor
            .new_cache_with_capacity(1, QWEN3_NUM_CODE_GROUPS + 2, &self.device);

        let talker_out = self.talker.forward(prefill, &mut talker_cache, &self.device);
        let mut past_hidden = talker_out.narrow(1, prefill_len - 1, 1).reshape([1, h]);
        let mut seen_counts = Tensor::<2, Int>::zeros([1, tc.vocab_size], &self.device);
        let mut rng = Xoshiro256StarStar::from_seed(cfg.seed);

        let batch_frames = if is_cpu_device(&self.device) {
            1
        } else {
            cfg.readback_batch_frames.max(1)
        };
        let mut frames: Vec<[i64; QWEN3_NUM_CODE_GROUPS]> = Vec::new();
        let mut eos_hit = false;
        let mut lm_readbacks = 0usize;
        let mut step = 0usize;

        while step < cfg.max_new_tokens {
            let single_trace = trace.is_some() && step <= 2;
            let cur_batch = if single_trace || batch_frames == 1 {
                1
            } else {
                batch_frames.min(cfg.max_new_tokens - step)
            };

            if cur_batch == 1 {
                let raw_c0_t = self.talker_codec_head.forward(past_hidden.clone());
                let proc_c0_t = if step > 0 {
                    apply_repetition_penalty_gpu(
                        raw_c0_t.clone(),
                        &seen_counts,
                        cfg.repetition_penalty,
                    )
                } else {
                    raw_c0_t.clone()
                };

                let mut raw_c0_host = Vec::new();
                let mut proc_c0_host = Vec::new();
                if single_trace {
                    raw_c0_host = raw_c0_t
                        .to_data()
                        .try_to_vec::<f32>()
                        .map_err(|e| VoiceError::Safetensors(format!("raw c0 readout: {e:?}")))?;
                    proc_c0_host = proc_c0_t
                        .clone()
                        .to_data()
                        .try_to_vec::<f32>()
                        .map_err(|e| VoiceError::Safetensors(format!("proc c0 readout: {e:?}")))?;
                    lm_readbacks += 2;
                }

                let mut masked_c0_t = proc_c0_t.mask_fill(self.suppress_mask.clone(), f32::NEG_INFINITY);
                if step < cfg.min_new_tokens {
                    masked_c0_t = masked_c0_t.mask_fill(self.eos_mask.clone(), f32::NEG_INFINITY);
                }
                let c0_tok = sample_token_gpu(
                    &masked_c0_t,
                    cfg.do_sample,
                    cfg.temperature,
                    cfg.top_k,
                    cfg.top_p,
                    &mut rng,
                    &self.device,
                )?;
                let c0_vec = tensor_data_to_i64_vec(c0_tok.clone().to_data())?;
                lm_readbacks += 1;
                let c0_int = c0_vec[0];

                if let Some(tr) = trace.as_deref_mut() {
                    if step == 0 {
                        tr.step0_talker_hidden = past_hidden
                            .to_data()
                            .try_to_vec::<f32>()
                            .map_err(|e| VoiceError::Safetensors(format!("h0 readout: {e:?}")))?;
                        tr.step0_c0_raw_logits = raw_c0_host;
                        tr.step0_c0_active_logits =
                            tr.step0_c0_raw_logits[..QWEN3_ACTIVE_CODEC_VOCAB].to_vec();
                        tr.step0_c0_argmax = c0_int;
                    } else if step == 1 {
                        tr.step1_talker_hidden = Some(
                            past_hidden
                                .to_data()
                                .try_to_vec::<f32>()
                                .map_err(|e| VoiceError::Safetensors(format!("h1 readout: {e:?}")))?,
                        );
                        tr.step1_c0_raw_logits = Some(raw_c0_host);
                        tr.step1_c0_active_logits =
                            Some(proc_c0_host[..QWEN3_ACTIVE_CODEC_VOCAB].to_vec());
                    } else if step == 2 {
                        let mut combined = proc_c0_host[..QWEN3_ACTIVE_CODEC_VOCAB].to_vec();
                        combined.push(proc_c0_host[eos_id as usize]);
                        tr.step2_c0_active_and_eos_logits = Some(combined);
                    }
                }

                if c0_int == eos_id {
                    eos_hit = true;
                    break;
                }

                // Update zero-readback repetition-penalty seen counter.
                let hit = self
                    .vocab_arange
                    .clone()
                    .equal(c0_tok.clone().reshape([1, 1]).expand([1, tc.vocab_size]))
                    .int();
                seen_counts = seen_counts + hit;

                let mut cp_capture = if trace.is_some() && step == 0 {
                    Some((Vec::new(), Vec::new()))
                } else {
                    None
                };
                let (frame_tokens, frame_sum) = self.run_code_predictor_frame(
                    &past_hidden,
                    &c0_tok,
                    &mut cp_cache,
                    cfg,
                    &mut rng,
                    cp_capture.as_mut(),
                )?;
                let frame_data = Tensor::cat(frame_tokens, 0)
                    .reshape([1, QWEN3_NUM_CODE_GROUPS])
                    .to_data();
                lm_readbacks += 1;
                let frame = decode_qwen3_batch_tokens(frame_data, 1)?[0];
                frames.push(frame);

                if let Some(tr) = trace.as_deref_mut() {
                    if step == 0 {
                        if let Some((hb, lb)) = cp_capture {
                            tr.step0_cp_hidden_1_15 = hb;
                            tr.step0_cp_logits_1_15 = lb;
                        }
                        tr.step0_cp_argmax_1_15 = frame[1..].to_vec();
                    } else if step == 1 {
                        tr.step1_frame_codes = Some(frame);
                    }
                }

                if step + 1 < cfg.max_new_tokens {
                    let trail_step = if step < trailing_len {
                        trailing.clone().narrow(1, step, 1).reshape([1, h])
                    } else {
                        tts_pad_2d.clone()
                    };
                    let next_in = (frame_sum + trail_step).reshape([1, 1, h]);
                    past_hidden = self
                        .talker
                        .forward(next_in, &mut talker_cache, &self.device)
                        .reshape([1, h]);
                }
                step += 1;
            } else {
                // Multi-frame GPU batching (zero host readback inside batch).
                let mut flat_tokens = Vec::with_capacity(cur_batch * QWEN3_NUM_CODE_GROUPS);
                for local_i in 0..cur_batch {
                    let cur_step = step + local_i;
                    let raw_c0_t = self.talker_codec_head.forward(past_hidden.clone());
                    let proc_c0_t = if cur_step > 0 {
                        apply_repetition_penalty_gpu(
                            raw_c0_t,
                            &seen_counts,
                            cfg.repetition_penalty,
                        )
                    } else {
                        raw_c0_t
                    };
                    let mut masked_c0_t =
                        proc_c0_t.mask_fill(self.suppress_mask.clone(), f32::NEG_INFINITY);
                    if cur_step < cfg.min_new_tokens {
                        masked_c0_t =
                            masked_c0_t.mask_fill(self.eos_mask.clone(), f32::NEG_INFINITY);
                    }
                    let c0_tok = sample_token_gpu(
                        &masked_c0_t,
                        cfg.do_sample,
                        cfg.temperature,
                        cfg.top_k,
                        cfg.top_p,
                        &mut rng,
                        &self.device,
                    )?;
                    let hit = self
                        .vocab_arange
                        .clone()
                        .equal(c0_tok.clone().reshape([1, 1]).expand([1, tc.vocab_size]))
                        .int();
                    seen_counts = seen_counts + hit;

                    let (frame_tokens, frame_sum) = self.run_code_predictor_frame(
                        &past_hidden,
                        &c0_tok,
                        &mut cp_cache,
                        cfg,
                        &mut rng,
                        None,
                    )?;
                    flat_tokens.extend(frame_tokens);

                    if cur_step + 1 < cfg.max_new_tokens {
                        let trail_step = if cur_step < trailing_len {
                            trailing.clone().narrow(1, cur_step, 1).reshape([1, h])
                        } else {
                            tts_pad_2d.clone()
                        };
                        let next_in = (frame_sum + trail_step).reshape([1, 1, h]);
                        past_hidden = self
                            .talker
                            .forward(next_in, &mut talker_cache, &self.device)
                            .reshape([1, h]);
                    }
                }
                let batch_data = Tensor::cat(flat_tokens, 0)
                    .reshape([cur_batch, QWEN3_NUM_CODE_GROUPS])
                    .to_data();
                lm_readbacks += 1;
                let decoded = decode_qwen3_batch_tokens(batch_data, cur_batch)?;
                step += cur_batch;
                for frame in decoded {
                    if frame[0] == eos_id {
                        eos_hit = true;
                        break;
                    }
                    frames.push(frame);
                }
                if eos_hit {
                    break;
                }
            }
        }

        if frames.is_empty() {
            frames.push([0i64; QWEN3_NUM_CODE_GROUPS]);
        }

        Ok(Qwen3GenerationOutput {
            codec_codes: frames,
            eos_hit,
            lm_readbacks,
            lm_batch_frames: batch_frames,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{resolve_device, BackendChoice};

    fn sample_config() -> Qwen3Config {
        let mut langs = std::collections::BTreeMap::new();
        langs.insert("english".to_string(), 2050);
        langs.insert("german".to_string(), 2053);
        langs.insert("spanish".to_string(), 2054);
        langs.insert("chinese".to_string(), 2055);
        langs.insert("japanese".to_string(), 2058);
        langs.insert("french".to_string(), 2061);
        langs.insert("korean".to_string(), 2064);
        langs.insert("russian".to_string(), 2069);
        langs.insert("italian".to_string(), 2070);
        langs.insert("portuguese".to_string(), 2071);
        Qwen3Config {
            model_type: "qwen3_tts".to_string(),
            im_start_token_id: 151_644,
            im_end_token_id: 151_645,
            tts_pad_token_id: 151_671,
            tts_bos_token_id: 151_672,
            tts_eos_token_id: 151_673,
            speaker_encoder_config: Qwen3SpeakerEncoderConfig::default(),
            talker_config: Qwen3TalkerConfig {
                hidden_size: 1_024,
                intermediate_size: 3_072,
                num_hidden_layers: 28,
                num_attention_heads: 16,
                num_key_value_heads: 8,
                head_dim: 128,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                text_vocab_size: 151_936,
                text_hidden_size: 2_048,
                vocab_size: 3_072,
                num_code_groups: 16,
                codec_pad_id: 2_148,
                codec_bos_id: 2_149,
                codec_eos_token_id: 2_150,
                codec_think_id: 2_154,
                codec_nothink_id: 2_155,
                codec_think_bos_id: 2_156,
                codec_think_eos_id: 2_157,
                codec_language_id: langs,
                code_predictor_config: Qwen3CodePredictorConfig {
                    hidden_size: 1_024,
                    intermediate_size: 3_072,
                    num_hidden_layers: 5,
                    num_attention_heads: 16,
                    num_key_value_heads: 8,
                    head_dim: 128,
                    rms_norm_eps: 1e-6,
                    rope_theta: 1_000_000.0,
                    vocab_size: 2_048,
                    num_code_groups: 16,
                },
            },
        }
    }

    #[test]
    fn resolves_known_languages_and_rejects_unknown() {
        let cfg = sample_config();
        assert_eq!(resolve_qwen3_language("auto", &cfg).unwrap(), ("auto".to_string(), None));
        assert_eq!(resolve_qwen3_language("ko", &cfg).unwrap(), ("korean".to_string(), Some(2064)));
        assert_eq!(resolve_qwen3_language("Korean", &cfg).unwrap(), ("korean".to_string(), Some(2064)));
        assert_eq!(resolve_qwen3_language("en", &cfg).unwrap(), ("english".to_string(), Some(2050)));
        assert_eq!(resolve_qwen3_language("ja", &cfg).unwrap(), ("japanese".to_string(), Some(2058)));
        assert_eq!(resolve_qwen3_language("zh", &cfg).unwrap(), ("chinese".to_string(), Some(2055)));
        assert!(resolve_qwen3_language("klingon", &cfg).is_err());
    }

    #[test]
    fn icl_cut_formula_matches_golden_sample_lengths() {
        assert_eq!(compute_icl_cut_samples(101, 197, 378_240), 193_920);
        assert_eq!(378_240 - compute_icl_cut_samples(101, 197, 378_240), 184_320);
        assert_eq!(compute_icl_cut_samples(59, 122, 234_240), 113_280);
        assert_eq!(234_240 - compute_icl_cut_samples(59, 122, 234_240), 120_960);
    }

    #[test]
    fn gpu_and_host_repetition_penalty_match_sign_rules() {
        let mut host = vec![2.1f32, -2.0, 0.0, 4.2, -1.5];
        apply_repetition_penalty_host(&mut host, &[0, 1, 2], 1.05);
        assert!((host[0] - 2.0).abs() < 1e-6);
        assert!((host[1] - (-2.1)).abs() < 1e-6);
        assert!((host[2] - 0.0).abs() < 1e-6);
        assert!((host[3] - 4.2).abs() < 1e-6);
        assert!((host[4] - (-1.5)).abs() < 1e-6);

        let device = resolve_device(BackendChoice::Cpu).unwrap();
        let logits = Tensor::<2>::from_data(
            TensorData::new(vec![2.1f32, -2.0, 0.0, 4.2, -1.5], [1, 5]),
            &device,
        );
        let seen = Tensor::<2, Int>::from_data(TensorData::new(vec![2i64, 1, 1, 0, 0], [1, 5]), &device);
        let got = apply_repetition_penalty_gpu(logits, &seen, 1.05)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (a, b) in host.iter().zip(got.iter()) {
            assert!((a - b).abs() < 1e-6, "host={a} gpu={b}");
        }
    }

    #[test]
    fn qwen2_tokenizer_synthesis_and_prompt_slices_work() {
        let vocab = br#"{"a":0,"b":1,"ab":2,"\u010a":3,"h":4,"i":5,"hi":6}"#;
        let merges = b"#version: 0.2\na b\nh i\n";
        let tok_cfg = br#"{
            "added_tokens_decoder": {
                "7": {"content": "<|im_start|>", "lstrip": false, "normalized": false, "rstrip": false, "single_word": false, "special": true},
                "8": {"content": "<|im_end|>", "lstrip": false, "normalized": false, "rstrip": false, "single_word": false, "special": true}
            }
        }"#;
        let bytes = synthesize_qwen2_tokenizer_json(vocab, merges, tok_cfg).unwrap();
        let tok = Tokenizer::from_bytes(&bytes).unwrap();
        let enc = tok
            .encode("<|im_start|>hi\nab<|im_end|>\n", false)
            .unwrap();
        let ids: Vec<i64> = enc.get_ids().iter().map(|&x| x as i64).collect();
        assert_eq!(ids, vec![7, 6, 3, 2, 8, 3]);
    }
}
