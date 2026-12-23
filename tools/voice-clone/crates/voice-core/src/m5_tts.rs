//! Clean-room MIT inference runtime for `M5-TTS-50M-VoiceClone`.
//!
//! Architecture specs are derived strictly from the Apache-2.0 Hugging Face
//! `config.json`, `conditioning.json`, and safetensors tensor inventory. No code
//! is copied or vendored from the unlicensed `ASLP-lab/M5-TTS` GitHub repository.

use std::path::Path;

use burn::nn::{Linear, RmsNorm};
use burn::tensor::activation::{silu, softmax};
use burn::tensor::{Bool, Device, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::error::{Result, VoiceError};
use crate::nn_layers::{
    causal_attn_mask, linear_weight_bytes, load_fused_linear, load_linear, load_rms_norm,
    KvCache, RotaryEmbedding, DEFAULT_ROPE_CACHE_LEN,
};
use crate::package::{
    load_package_manifest, resolve_package_dir, stream_package_shards_from_dir, PackageManifest,
    PackageTensorAccumulator, ShardLoadProgress, StWeightSource, WeightSource,
};
use crate::quant::ShardedQuantEmbedding;
use crate::safetensors_io::read_file_bytes;
use crate::sampling::{sample_logits, SamplingConfig, Xoshiro256StarStar};

pub const M5_AUDIO_NUM_CODEBOOKS: usize = 16;
pub const M5_AUDIO_VOCAB_SIZE: usize = 2_051;
pub const M5_EOS_TOKEN: i64 = 0;

/// Parsed `config.json` from `ASLP-lab/M5-TTS-50M-VoiceClone`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct M5Config {
    pub backbone_flavor: String,
    pub decoder_flavor: String,
    pub audio_vocab_size: usize,
    pub audio_num_codebooks: usize,
    pub use_codebooks: usize,
}

/// Parsed `conditioning.json` (`m5-caption-accent-speaker-lang-v3`).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ConditioningConfig {
    pub format: String,
    pub vocab_size: usize,
    pub bos_token_id: i64,
    pub eos_token_id: i64,
}

#[derive(Debug, Clone, Copy)]
struct FlavorSpec {
    num_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    norm_eps: f64,
    final_norm_eps: f64,
}

fn flavor_spec(name: &str) -> Result<FlavorSpec> {
    match name {
        "llama-30M" => Ok(FlavorSpec {
            num_layers: 8,
            hidden_size: 512,
            intermediate_size: 2_048,
            num_heads: 8,
            num_kv_heads: 2,
            head_dim: 64,
            norm_eps: 1e-5,
            final_norm_eps: 1e-5,
        }),
        "llama-20M" => Ok(FlavorSpec {
            num_layers: 5,
            hidden_size: 512,
            intermediate_size: 2_048,
            num_heads: 8,
            num_kv_heads: 2,
            head_dim: 64,
            norm_eps: 1e-5,
            final_norm_eps: 1e-6,
        }),
        other => Err(VoiceError::InvalidConfig(format!(
            "unsupported M5-TTS transformer flavor: {other}"
        ))),
    }
}

/// Captured Stage 3 Golden Test trace tensors (flattened `f32`/`i64`).
#[derive(Debug, Clone, Default)]
pub struct Stage3Trace {
    pub prefill_embeds: Vec<f32>,
    pub prefill_shape: [usize; 3],
    pub step0_backbone_hidden: Vec<f32>,
    pub step0_c0_raw_logits: Vec<f32>,
    pub step0_c0_masked_logits: Vec<f32>,
    pub step0_c0_argmax: i64,
    pub step0_depth_hidden: Vec<f32>,
    pub step0_depth_logits_1_15: Vec<f32>,
    pub step0_depth_argmax_1_15: Vec<i64>,
    pub step1_backbone_hidden: Option<Vec<f32>>,
    pub step1_c0_masked_logits: Option<Vec<f32>>,
    pub step1_frame_codes_offset: Option<[i64; M5_AUDIO_NUM_CODEBOOKS]>,
}

/// Output of `M5Tts::generate_codes`.
#[derive(Debug, Clone)]
pub struct GenerationOutput {
    /// Offset codes (`1..=2048`, `0` = EOS not included in frame list).
    pub codes_offset: Vec<[i64; M5_AUDIO_NUM_CODEBOOKS]>,
    /// Codec IDs (`0..=2047`) ready for `Codec12Hz::decode`.
    pub codec_codes: Vec<[i64; M5_AUDIO_NUM_CODEBOOKS]>,
    pub eos_hit: bool,
    pub silence_guard_triggered: bool,
}

#[derive(Debug, Clone)]
struct TransformerBlock {
    input_layernorm: RmsNorm,
    qkv_proj: Linear,
    o_proj: Linear,
    post_attention_layernorm: RmsNorm,
    gate_up_proj: Linear,
    down_proj: Linear,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
}

impl TransformerBlock {
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        spec: FlavorSpec,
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
                spec.norm_eps,
                device,
            )?,
            qkv_proj: load_fused_linear(
                ws,
                &[(&q_prefix, q_dim), (&k_prefix, kv_dim), (&v_prefix, kv_dim)],
                spec.hidden_size,
                false,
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
                spec.norm_eps,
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
        let (q, k, v) = if q_len == 1 {
            // Avoid redundant swap_dims copies on single-token decode steps.
            let q = qkv
                .clone()
                .narrow(2, 0, q_dim)
                .reshape([b, self.num_heads, 1, self.head_dim]);
            let k = qkv
                .clone()
                .narrow(2, q_dim, kv_dim)
                .reshape([b, self.num_kv_heads, 1, self.head_dim]);
            let v = qkv
                .narrow(2, q_dim + kv_dim, kv_dim)
                .reshape([b, self.num_kv_heads, 1, self.head_dim]);
            (q, k, v)
        } else {
            let q = qkv
                .clone()
                .narrow(2, 0, q_dim)
                .reshape([b, q_len, self.num_heads, self.head_dim])
                .swap_dims(1, 2);
            let k = qkv
                .clone()
                .narrow(2, q_dim, kv_dim)
                .reshape([b, q_len, self.num_kv_heads, self.head_dim])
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

        // Zero-copy grouped GQA (no repeat_kv 4x KV materialization).
        let attn = if q_len == 1 {
            let q_g = q.reshape([b, self.num_kv_heads, groups, self.head_dim]);
            let scores = q_g.matmul(k_full.swap_dims(2, 3)) * scale; // [b, kv, groups, kv_len]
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
        let m = self.down_proj.forward(silu(gate) * up);
        x + m
    }
}

#[derive(Debug, Clone)]
struct TransformerStack {
    layers: Vec<TransformerBlock>,
    norm: RmsNorm,
    rope: RotaryEmbedding,
    spec: FlavorSpec,
}

impl TransformerStack {
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        spec: FlavorSpec,
        device: &Device,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(spec.num_layers);
        for i in 0..spec.num_layers {
            layers.push(TransformerBlock::load(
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
            spec.final_norm_eps,
            device,
        )?;
        let rope = RotaryEmbedding::llama3_scaled_cached(
            spec.head_dim,
            500_000.0,
            32.0,
            1.0,
            4.0,
            2048.0,
            DEFAULT_ROPE_CACHE_LEN,
            device,
        );
        Ok(Self {
            layers,
            norm,
            rope,
            spec,
        })
    }

    fn max_buffer_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.max_buffer_bytes())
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
        let mask = if q_len > 1 {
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

/// Incremental one-shard-at-a-time loader for chunked `M5-TTS-50M` LM packages.
pub struct M5PackageLoader {
    config: M5Config,
    conditioning: ConditioningConfig,
    tokenizer: Tokenizer,
    acc: PackageTensorAccumulator,
    device: Device,
}

impl M5PackageLoader {
    pub fn new(
        manifest: PackageManifest,
        config: M5Config,
        conditioning: ConditioningConfig,
        tokenizer_bytes: &[u8],
        device: &Device,
    ) -> Result<Self> {
        #[cfg(target_arch = "wasm32")]
        tokenizers::utils::parallelism::set_parallelism(false);

        if config.audio_num_codebooks != M5_AUDIO_NUM_CODEBOOKS {
            return Err(VoiceError::InvalidConfig(format!(
                "expected {M5_AUDIO_NUM_CODEBOOKS} codebooks, got {}",
                config.audio_num_codebooks
            )));
        }
        let tokenizer = Tokenizer::from_bytes(tokenizer_bytes)
            .map_err(|e| VoiceError::Tokenizer(format!("tokenizer bytes: {e}")))?;
        let acc = PackageTensorAccumulator::new(manifest, device.clone())?;
        Ok(Self {
            config,
            conditioning,
            tokenizer,
            acc,
            device: device.clone(),
        })
    }

    pub fn shard_count(&self) -> usize {
        self.acc.shard_count()
    }

    pub fn push_shard(
        &mut self,
        shard_index: usize,
        shard_bytes: &[u8],
    ) -> Result<ShardLoadProgress> {
        self.acc.push_shard(shard_index, shard_bytes)
    }

    pub fn finish(mut self) -> Result<M5Tts> {
        self.acc.ensure_complete()?;
        M5Tts::from_weight_source(
            self.config,
            self.conditioning,
            self.tokenizer,
            &mut self.acc,
            self.device,
        )
    }
}

/// Clean-room MIT `M5-TTS-50M-VoiceClone` model (temporal backbone + local MTP depth decoder).
pub struct M5Tts {
    pub config: M5Config,
    pub conditioning: ConditioningConfig,
    tokenizer: Tokenizer,
    backbone: TransformerStack,
    decoder: TransformerStack,
    text_embeddings: ShardedQuantEmbedding,
    audio_embeddings: ShardedQuantEmbedding,
    projection: Linear,
    codebook0_head: Linear,
    /// Shape `[15][512, 2051]` slices (no transpose vs safetensors `[15, 512, 2051]`).
    audio_heads: Vec<Tensor<2>>,
    package_dtype: String,
    max_tensor_buffer_bytes: usize,
    device: Device,
}

impl M5Tts {
    fn from_weight_source(
        config: M5Config,
        conditioning: ConditioningConfig,
        tokenizer: Tokenizer,
        ws: &mut dyn WeightSource,
        device: Device,
    ) -> Result<Self> {
        let bb_spec = flavor_spec(&config.backbone_flavor)?;
        let dec_spec = flavor_spec(&config.decoder_flavor)?;
        if config.audio_num_codebooks != M5_AUDIO_NUM_CODEBOOKS {
            return Err(VoiceError::InvalidConfig(format!(
                "expected {M5_AUDIO_NUM_CODEBOOKS} codebooks, got {}",
                config.audio_num_codebooks
            )));
        }

        let backbone = TransformerStack::load(ws, "backbone", bb_spec, &device)?;
        let decoder = TransformerStack::load(ws, "decoder", dec_spec, &device)?;
        let text_embeddings = ws.quant_embedding(
            "text_embeddings.weight",
            [conditioning.vocab_size, bb_spec.hidden_size],
        )?;
        let audio_embeddings = ws.quant_embedding(
            "audio_embeddings.weight",
            [
                config.audio_vocab_size * config.audio_num_codebooks,
                bb_spec.hidden_size,
            ],
        )?;
        let projection = load_linear(
            ws,
            "projection",
            bb_spec.hidden_size,
            dec_spec.hidden_size,
            false,
            &device,
        )?;
        let codebook0_head = load_linear(
            ws,
            "codebook0_head",
            bb_spec.hidden_size,
            config.audio_vocab_size,
            false,
            &device,
        )?;

        let num_rest = config.audio_num_codebooks - 1;
        let mut audio_heads = Vec::with_capacity(num_rest);
        if ws.contains("audio_head.0") {
            for cb in 0..num_rest {
                audio_heads.push(ws.tensor_2d(
                    &format!("audio_head.{cb}"),
                    [dec_spec.hidden_size, config.audio_vocab_size],
                    &device,
                )?);
            }
        } else {
            let ah_vals = ws.host_f32_vec(
                "audio_head",
                &[num_rest, dec_spec.hidden_size, config.audio_vocab_size],
            )?;
            let slice_len = dec_spec.hidden_size * config.audio_vocab_size;
            for cb in 0..num_rest {
                let slice = ah_vals[cb * slice_len..(cb + 1) * slice_len].to_vec();
                audio_heads.push(Tensor::from_data(
                    TensorData::new(slice, [dec_spec.hidden_size, config.audio_vocab_size]),
                    &device,
                ));
            }
        }

        let head_bytes = dec_spec.hidden_size * config.audio_vocab_size * 4;
        let max_tensor_buffer_bytes = backbone
            .max_buffer_bytes()
            .max(decoder.max_buffer_bytes())
            .max(linear_weight_bytes(&projection))
            .max(linear_weight_bytes(&codebook0_head))
            .max(head_bytes)
            .max(text_embeddings.max_part_bytes())
            .max(audio_embeddings.max_part_bytes());
        let package_dtype = ws.dtype_label().to_string();

        Ok(Self {
            config,
            conditioning,
            tokenizer,
            backbone,
            decoder,
            text_embeddings,
            audio_embeddings,
            projection,
            codebook0_head,
            audio_heads,
            package_dtype,
            max_tensor_buffer_bytes,
            device,
        })
    }

    /// Load from a directory containing either a chunked `manifest.json` package
    /// (`m5-tts-lm` or `voice-clone-bundle`) or raw `model.safetensors`.
    pub fn load(model_dir: &Path, device: &Device) -> Result<Self> {
        #[cfg(target_arch = "wasm32")]
        tokenizers::utils::parallelism::set_parallelism(false);

        let resolved_dir = resolve_package_dir(model_dir, "lm")?;
        let cfg_path = resolved_dir.join("config.json");
        let cond_path = resolved_dir.join("conditioning.json");
        let tok_path = resolved_dir.join("tokenizer").join("tokenizer.json");
        let manifest_path = resolved_dir.join("manifest.json");

        let config: M5Config = serde_json::from_slice(&read_file_bytes(&cfg_path)?)?;
        let conditioning: ConditioningConfig =
            serde_json::from_slice(&read_file_bytes(&cond_path)?)?;

        if manifest_path.exists() {
            let manifest = load_package_manifest(&manifest_path)?;
            let tok_bytes = read_file_bytes(&tok_path)?;
            let mut loader = M5PackageLoader::new(manifest, config, conditioning, &tok_bytes, device)?;
            stream_package_shards_from_dir(&resolved_dir, &mut loader.acc)?;
            return loader.finish();
        }

        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| VoiceError::Tokenizer(format!("{}: {e}", tok_path.display())))?;
        let ckpt_bytes = read_file_bytes(&resolved_dir.join("model.safetensors"))?;
        let mut ws = StWeightSource::from_bytes(&ckpt_bytes)?;
        Self::from_weight_source(config, conditioning, tokenizer, &mut ws, device.clone())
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
        self.text_embeddings.resident_bytes() + self.audio_embeddings.resident_bytes()
    }

    /// Format and tokenize a prompt using the exact `m5-caption-accent-speaker-lang-v3` template.
    pub fn tokenize_prompt(
        &self,
        ref_text: &str,
        target_text: &str,
        lang: &str,
        accent: &str,
    ) -> Result<Vec<i64>> {
        #[cfg(target_arch = "wasm32")]
        tokenizers::utils::parallelism::set_parallelism(false);

        let prompt = build_conditioned_prompt(ref_text, target_text, lang, accent, "", "None");
        let encoding = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| VoiceError::Tokenizer(e.to_string()))?;
        Ok(encoding.get_ids().iter().map(|&id| id as i64).collect())
    }

    /// Run autoregressive generation producing offset codes and codec IDs.
    pub fn generate_codes(
        &self,
        prompt_ids: &[i64],
        ref_codes: &[[i64; M5_AUDIO_NUM_CODEBOOKS]],
        cfg: &SamplingConfig,
        mut trace: Option<&mut Stage3Trace>,
    ) -> Result<GenerationOutput> {
        if prompt_ids.is_empty() {
            return Err(VoiceError::InvalidArgument("prompt_ids is empty".to_string()));
        }
        if ref_codes.is_empty() {
            return Err(VoiceError::InvalidArgument("ref_codes is empty".to_string()));
        }
        let mut rng = Xoshiro256StarStar::from_seed(cfg.seed);
        let av = self.config.audio_vocab_size as i64;

        let text_emb = self
            .text_embeddings
            .lookup_tensor_2d(prompt_ids, &self.device)?; // [L_text, 512]
        let audio_emb = self
            .audio_embeddings
            .embed_audio_sequence(ref_codes, av, &self.device)?; // [T_ref, 512]
        let prefill_len = prompt_ids.len() + ref_codes.len();
        let prefill = Tensor::cat(vec![text_emb, audio_emb], 0).reshape([1, prefill_len, 512]);

        if let Some(tr) = trace.as_deref_mut() {
            tr.prefill_embeds = prefill
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("prefill readout: {e:?}")))?;
            tr.prefill_shape = [1, prefill_len, 512];
        }

        // Preallocate both KV caches once across the full generation run.
        let mut bb_cache =
            self.backbone
                .new_cache_with_capacity(1, prefill_len + cfg.max_frames + 1, &self.device);
        let mut dec_cache =
            self.decoder
                .new_cache_with_capacity(1, M5_AUDIO_NUM_CODEBOOKS + 2, &self.device);

        let bb_out = self.backbone.forward(prefill, &mut bb_cache, &self.device);
        let mut last_h = bb_out.narrow(1, prefill_len - 1, 1).reshape([1, 512]);

        let mut frames_offset: Vec<[i64; M5_AUDIO_NUM_CODEBOOKS]> = Vec::new();
        let mut eos_hit = false;
        let mut silence_guard_triggered = false;
        let mut prev_c0: Option<i64> = None;
        let mut repeat_c0_run = 0usize;

        for step in 0..cfg.max_frames {
            let c0_raw = self
                .codebook0_head
                .forward(last_h.clone())
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("c0 readout: {e:?}")))?;
            let mut c0_masked = c0_raw.clone();
            if step < cfg.min_frames {
                c0_masked[M5_EOS_TOKEN as usize] = -1e5;
            }
            let c0 = sample_logits(&c0_masked, cfg, &mut rng) as i64;

            let c0_emb = self
                .audio_embeddings
                .embed_codebook_token(0, c0, av, &self.device)?;
            let dec_stack = Tensor::cat(vec![last_h.clone(), c0_emb], 0).reshape([1, 2, 512]);
            let dec_in = self.projection.forward(dec_stack);

            // Reset & reuse preallocated depth decoder KV cache every frame.
            dec_cache.reset();
            let mut dec_h = self
                .decoder
                .forward(dec_in, &mut dec_cache, &self.device)
                .narrow(1, 1, 1)
                .reshape([1, 512]);

            let mut frame = [0i64; M5_AUDIO_NUM_CODEBOOKS];
            frame[0] = c0;
            let mut step0_depth_h = Vec::new();
            let mut step0_depth_logits = Vec::new();
            let mut step0_depth_argmax = Vec::new();

            for (cb, slot) in frame
                .iter_mut()
                .enumerate()
                .take(self.config.audio_num_codebooks)
                .skip(1)
            {
                let raw_logits = dec_h
                    .clone()
                    .matmul(self.audio_heads[cb - 1].clone())
                    .to_data()
                    .try_to_vec::<f32>()
                    .map_err(|e| VoiceError::Safetensors(format!("depth readout: {e:?}")))?;
                if step == 0 && trace.is_some() {
                    let h_vec = dec_h
                        .to_data()
                        .try_to_vec::<f32>()
                        .map_err(|e| VoiceError::Safetensors(format!("depth h readout: {e:?}")))?;
                    step0_depth_h.extend_from_slice(&h_vec);
                    step0_depth_logits.extend_from_slice(&raw_logits);
                }
                let mut masked_ci = raw_logits;
                masked_ci[M5_EOS_TOKEN as usize] = f32::NEG_INFINITY;
                let ci = sample_logits(&masked_ci, cfg, &mut rng) as i64;
                *slot = ci;
                if step == 0 && trace.is_some() {
                    step0_depth_argmax.push(ci);
                }
                if cb < self.config.audio_num_codebooks - 1 {
                    let ci_emb = self
                        .projection
                        .forward(
                            self.audio_embeddings
                                .embed_codebook_token(cb, ci, av, &self.device)?,
                        )
                        .reshape([1, 1, 512]);
                    dec_h = self
                        .decoder
                        .forward(ci_emb, &mut dec_cache, &self.device)
                        .reshape([1, 512]);
                }
            }

            if let Some(tr) = trace.as_deref_mut() {
                if step == 0 {
                    tr.step0_backbone_hidden = last_h
                        .to_data()
                        .try_to_vec::<f32>()
                        .map_err(|e| VoiceError::Safetensors(format!("bb h0 readout: {e:?}")))?;
                    tr.step0_c0_raw_logits = c0_raw;
                    tr.step0_c0_masked_logits = c0_masked;
                    tr.step0_c0_argmax = c0;
                    tr.step0_depth_hidden = step0_depth_h;
                    tr.step0_depth_logits_1_15 = step0_depth_logits;
                    tr.step0_depth_argmax_1_15 = step0_depth_argmax;
                } else if step == 1 {
                    tr.step1_backbone_hidden = Some(
                        last_h
                            .to_data()
                            .try_to_vec::<f32>()
                            .map_err(|e| VoiceError::Safetensors(format!("bb h1 readout: {e:?}")))?,
                    );
                    tr.step1_c0_masked_logits = Some(c0_masked);
                    tr.step1_frame_codes_offset = Some(frame);
                }
            }

            if c0 == M5_EOS_TOKEN {
                eos_hit = true;
                break;
            }

            if !cfg.greedy {
                if let Some(limit) = cfg.max_silence_frames {
                    if prev_c0 == Some(c0) {
                        repeat_c0_run += 1;
                    } else {
                        prev_c0 = Some(c0);
                        repeat_c0_run = 1;
                    }
                    if repeat_c0_run >= limit && frames_offset.len() >= cfg.min_frames {
                        silence_guard_triggered = true;
                        break;
                    }
                }
            }

            frames_offset.push(frame);
            let next_emb = self
                .audio_embeddings
                .embed_audio_frame(&frame, av, &self.device)?
                .reshape([1, 1, 512]);
            last_h = self
                .backbone
                .forward(next_emb, &mut bb_cache, &self.device)
                .reshape([1, 512]);
        }

        if frames_offset.is_empty() {
            frames_offset.push([1i64; M5_AUDIO_NUM_CODEBOOKS]);
        }
        let codec_codes: Vec<[i64; M5_AUDIO_NUM_CODEBOOKS]> = frames_offset
            .iter()
            .map(|frame| frame.map(|tok| (tok - 1).clamp(0, 2047)))
            .collect();

        Ok(GenerationOutput {
            codes_offset: frames_offset,
            codec_codes,
            eos_hit,
            silence_guard_triggered,
        })
    }

    /// Run autoregressive generation asynchronously (safe for browser WebGPU where sync readback panics).
    pub async fn generate_codes_async(
        &self,
        prompt_ids: &[i64],
        ref_codes: &[[i64; M5_AUDIO_NUM_CODEBOOKS]],
        cfg: &SamplingConfig,
    ) -> Result<GenerationOutput> {
        if prompt_ids.is_empty() {
            return Err(VoiceError::InvalidArgument("prompt_ids is empty".to_string()));
        }
        if ref_codes.is_empty() {
            return Err(VoiceError::InvalidArgument("ref_codes is empty".to_string()));
        }
        let mut rng = Xoshiro256StarStar::from_seed(cfg.seed);
        let av = self.config.audio_vocab_size as i64;

        let text_emb = self
            .text_embeddings
            .lookup_tensor_2d(prompt_ids, &self.device)?;
        let audio_emb = self
            .audio_embeddings
            .embed_audio_sequence(ref_codes, av, &self.device)?;
        let prefill_len = prompt_ids.len() + ref_codes.len();
        let prefill = Tensor::cat(vec![text_emb, audio_emb], 0).reshape([1, prefill_len, 512]);

        let mut bb_cache =
            self.backbone
                .new_cache_with_capacity(1, prefill_len + cfg.max_frames + 1, &self.device);
        let mut dec_cache =
            self.decoder
                .new_cache_with_capacity(1, M5_AUDIO_NUM_CODEBOOKS + 2, &self.device);

        let bb_out = self.backbone.forward(prefill, &mut bb_cache, &self.device);
        let mut last_h = bb_out.narrow(1, prefill_len - 1, 1).reshape([1, 512]);

        let mut frames_offset: Vec<[i64; M5_AUDIO_NUM_CODEBOOKS]> = Vec::new();
        let mut eos_hit = false;
        let mut silence_guard_triggered = false;
        let mut prev_c0: Option<i64> = None;
        let mut repeat_c0_run = 0usize;

        for step in 0..cfg.max_frames {
            let mut c0_masked = self
                .codebook0_head
                .forward(last_h.clone())
                .into_data_async()
                .await
                .map_err(|e| VoiceError::Safetensors(format!("c0 readout: {e:?}")))?
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("c0 readout vec: {e:?}")))?;
            if step < cfg.min_frames {
                c0_masked[M5_EOS_TOKEN as usize] = -1e5;
            }
            let c0 = sample_logits(&c0_masked, cfg, &mut rng) as i64;

            let c0_emb = self
                .audio_embeddings
                .embed_codebook_token(0, c0, av, &self.device)?;
            let dec_stack = Tensor::cat(vec![last_h.clone(), c0_emb], 0).reshape([1, 2, 512]);
            let dec_in = self.projection.forward(dec_stack);

            dec_cache.reset();
            let mut dec_h = self
                .decoder
                .forward(dec_in, &mut dec_cache, &self.device)
                .narrow(1, 1, 1)
                .reshape([1, 512]);

            let mut frame = [0i64; M5_AUDIO_NUM_CODEBOOKS];
            frame[0] = c0;

            for (cb, slot) in frame
                .iter_mut()
                .enumerate()
                .take(self.config.audio_num_codebooks)
                .skip(1)
            {
                let mut masked_ci = dec_h
                    .clone()
                    .matmul(self.audio_heads[cb - 1].clone())
                    .into_data_async()
                    .await
                    .map_err(|e| VoiceError::Safetensors(format!("depth readout: {e:?}")))?
                    .try_to_vec::<f32>()
                    .map_err(|e| VoiceError::Safetensors(format!("depth readout vec: {e:?}")))?;
                masked_ci[M5_EOS_TOKEN as usize] = f32::NEG_INFINITY;
                let ci = sample_logits(&masked_ci, cfg, &mut rng) as i64;
                *slot = ci;
                if cb < self.config.audio_num_codebooks - 1 {
                    let ci_emb = self
                        .projection
                        .forward(
                            self.audio_embeddings
                                .embed_codebook_token(cb, ci, av, &self.device)?,
                        )
                        .reshape([1, 1, 512]);
                    dec_h = self
                        .decoder
                        .forward(ci_emb, &mut dec_cache, &self.device)
                        .reshape([1, 512]);
                }
            }

            if c0 == M5_EOS_TOKEN {
                eos_hit = true;
                break;
            }

            if !cfg.greedy {
                if let Some(limit) = cfg.max_silence_frames {
                    if prev_c0 == Some(c0) {
                        repeat_c0_run += 1;
                    } else {
                        prev_c0 = Some(c0);
                        repeat_c0_run = 1;
                    }
                    if repeat_c0_run >= limit && frames_offset.len() >= cfg.min_frames {
                        silence_guard_triggered = true;
                        break;
                    }
                }
            }

            frames_offset.push(frame);
            let next_emb = self
                .audio_embeddings
                .embed_audio_frame(&frame, av, &self.device)?
                .reshape([1, 1, 512]);
            last_h = self
                .backbone
                .forward(next_emb, &mut bb_cache, &self.device)
                .reshape([1, 512]);
        }

        if frames_offset.is_empty() {
            frames_offset.push([1i64; M5_AUDIO_NUM_CODEBOOKS]);
        }
        let codec_codes: Vec<[i64; M5_AUDIO_NUM_CODEBOOKS]> = frames_offset
            .iter()
            .map(|frame| frame.map(|tok| (tok - 1).clamp(0, 2047)))
            .collect();

        Ok(GenerationOutput {
            codes_offset: frames_offset,
            codec_codes,
            eos_hit,
            silence_guard_triggered,
        })
    }
}

/// Resolve language argument (`ko|en|auto` or full upstream tag) into the M5-TTS conditioning tag.
pub fn resolve_lang_tag(lang: &str, target_text: &str) -> Result<String> {
    match lang.trim().to_ascii_lowercase().as_str() {
        "ko" | "korean" => Ok("Korean".to_string()),
        "en" | "english" => Ok("English".to_string()),
        "zh" | "chinese" => Ok("Chinese".to_string()),
        "ja" | "japanese" => Ok("Japanese".to_string()),
        "de" | "german" => Ok("German".to_string()),
        "fr" | "french" => Ok("French".to_string()),
        "auto" => {
            let has_hangul = target_text.chars().any(|c| {
                ('\u{AC00}'..='\u{D7A3}').contains(&c)
                    || ('\u{1100}'..='\u{11FF}').contains(&c)
                    || ('\u{3130}'..='\u{318F}').contains(&c)
            });
            Ok(if has_hangul { "Korean" } else { "English" }.to_string())
        }
        other => Err(VoiceError::InvalidArgument(format!(
            "unsupported language `{other}` (expected ko|en|auto|Chinese|Japanese|German|French)"
        ))),
    }
}

/// Build the exact `m5-caption-accent-speaker-lang-v3` conditioned prompt string.
pub fn build_conditioned_prompt(
    ref_text: &str,
    target_text: &str,
    lang: &str,
    accent: &str,
    caption: &str,
    speaker: &str,
) -> String {
    let full_text = format!("{} {}", ref_text.trim(), target_text.trim())
        .trim()
        .to_string();
    format!(
        "<|caption_begin|>{caption}<|caption_end|>\
         <|accent_begin|>{accent}<|accent_end|>\
         <|speaker_start|>{speaker}<|speaker_end|>\
         <|lang_begin|>{lang}<|lang_end|>{full_text}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_auto_language_using_hangul_detection() {
        assert_eq!(resolve_lang_tag("auto", "안녕하세요 테스트입니다.").unwrap(), "Korean");
        assert_eq!(resolve_lang_tag("auto", "Hello local voice cloning.").unwrap(), "English");
        assert_eq!(resolve_lang_tag("ko", "Hello").unwrap(), "Korean");
        assert_eq!(resolve_lang_tag("en", "안녕").unwrap(), "English");
    }

    #[test]
    fn builds_exact_v3_conditioning_string() {
        let s = build_conditioned_prompt("Ref.", "Target.", "English", "", "", "None");
        assert_eq!(
            s,
            "<|caption_begin|><|caption_end|><|accent_begin|><|accent_end|><|speaker_start|>None<|speaker_end|><|lang_begin|>English<|lang_end|>Ref. Target."
        );
    }
}
