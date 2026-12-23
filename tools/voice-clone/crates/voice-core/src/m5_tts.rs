//! Clean-room MIT inference runtime for `M5-TTS-50M-VoiceClone`.
//!
//! Architecture specs are derived strictly from the Apache-2.0 Hugging Face
//! `config.json`, `conditioning.json`, and safetensors tensor inventory. No code
//! is copied or vendored from the unlicensed `ASLP-lab/M5-TTS` GitHub repository.

use std::future::Future;
use std::path::Path;

use burn::nn::{Linear, RmsNorm};
use burn::tensor::activation::{silu, softmax};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::backend::is_cpu_device;
use crate::error::{Result, VoiceError};
use crate::nn_layers::{
    causal_attn_mask, int_tensor_1d, linear_weight_bytes, load_fused_linear, load_linear,
    load_rms_norm, KvCache, RotaryEmbedding, DEFAULT_ROPE_CACHE_LEN,
};
use crate::package::{
    load_package_manifest, resolve_package_dir, stream_package_shards_from_dir, PackageManifest,
    PackageTensorAccumulator, ShardLoadProgress, StWeightSource, WeightSource,
};
use crate::quant::ShardedQuantEmbedding;
use crate::safetensors_io::read_file_bytes;
use crate::sampling::{
    sample_logits, sample_logits_gpu, tensor_data_to_i64_vec, SamplingConfig, Xoshiro256StarStar,
};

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

/// Progress snapshot emitted between batches during autoregressive generation.
#[derive(Debug, Clone, Serialize)]
pub struct GenerationProgress {
    pub frames_generated: usize,
    pub max_frames: usize,
    pub batch_frames: usize,
    pub lm_readbacks: usize,
    pub eos_hit: bool,
    pub silence_guard_triggered: bool,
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
    /// Number of host readbacks (`into_data_async` / `to_data`) executed during generation.
    pub lm_readbacks: usize,
    /// Batch size (`B`) used for multi-frame GPU readback (`1` on CPU host loop).
    pub lm_batch_frames: usize,
}

/// Backend-aware storage for M5-TTS audio embeddings.
///
/// On CPU backends the compressed host-sharded table is retained directly to keep
/// WASM linear memory low. On GPU backends it is split into 16 per-codebook `[2051, 512]`
/// device tables (`~4.01 MiB` each) so depth-decoder lookups execute entirely on GPU
/// with zero host round-trips, and the host copy is dropped immediately.
#[derive(Debug, Clone)]
enum AudioEmbeddingStore {
    Host(ShardedQuantEmbedding),
    Device {
        tables: Vec<Tensor<2>>,
        per_table_bytes: usize,
    },
}

impl AudioEmbeddingStore {
    fn from_sharded(
        emb: ShardedQuantEmbedding,
        num_codebooks: usize,
        audio_vocab_size: usize,
        device: &Device,
    ) -> Result<Self> {
        if is_cpu_device(device) {
            return Ok(Self::Host(emb));
        }
        let dim = emb.dim();
        let mut tables = Vec::with_capacity(num_codebooks);
        for cb in 0..num_codebooks {
            let mut buf = vec![0.0f32; audio_vocab_size * dim];
            let base = cb * audio_vocab_size;
            for tok in 0..audio_vocab_size {
                let off = tok * dim;
                emb.dequantize_row_add(base + tok, &mut buf[off..off + dim])?;
            }
            tables.push(Tensor::from_data(
                TensorData::new(buf, [audio_vocab_size, dim]),
                device,
            ));
        }
        Ok(Self::Device {
            tables,
            per_table_bytes: audio_vocab_size * dim * 4,
        })
    }

    fn max_buffer_bytes(&self) -> usize {
        match self {
            Self::Host(emb) => emb.max_part_bytes(),
            Self::Device {
                per_table_bytes, ..
            } => *per_table_bytes,
        }
    }

    fn host_resident_bytes(&self) -> usize {
        match self {
            Self::Host(emb) => emb.resident_bytes(),
            Self::Device { .. } => 0,
        }
    }

    fn embed_ref_sequence(
        &self,
        ref_codes: &[[i64; M5_AUDIO_NUM_CODEBOOKS]],
        audio_vocab_size: i64,
        device: &Device,
    ) -> Result<Tensor<2>> {
        match self {
            Self::Host(emb) => emb.embed_audio_sequence(ref_codes, audio_vocab_size, device),
            Self::Device { tables, .. } => {
                let t_ref = ref_codes.len();
                let dim = tables[0].dims()[1];
                let mut sum = Tensor::zeros([t_ref, dim], device);
                let mut ids = vec![0i64; t_ref];
                for (cb, table) in tables.iter().enumerate() {
                    for (t, frame) in ref_codes.iter().enumerate() {
                        let tok = frame[cb] + 1;
                        if tok < 0 || tok >= audio_vocab_size {
                            return Err(VoiceError::InvalidArgument(format!(
                                "reference audio token {tok} out of range for codebook {cb} (vocab={audio_vocab_size})"
                            )));
                        }
                        ids[t] = tok;
                    }
                    let ids_t = int_tensor_1d(&ids, device);
                    sum = sum + table.clone().select(0, ids_t);
                }
                Ok(sum)
            }
        }
    }
}

fn consume_batch_frames(
    batch: &[[i64; M5_AUDIO_NUM_CODEBOOKS]],
    cfg: &SamplingConfig,
    frames_offset: &mut Vec<[i64; M5_AUDIO_NUM_CODEBOOKS]>,
    prev_c0: &mut Option<i64>,
    repeat_c0_run: &mut usize,
) -> (bool, bool) {
    for &frame in batch {
        let c0 = frame[0];
        if c0 == M5_EOS_TOKEN {
            return (true, false);
        }
        if !cfg.greedy {
            if let Some(limit) = cfg.max_silence_frames {
                if *prev_c0 == Some(c0) {
                    *repeat_c0_run += 1;
                } else {
                    *prev_c0 = Some(c0);
                    *repeat_c0_run = 1;
                }
                if *repeat_c0_run >= limit && frames_offset.len() >= cfg.min_frames {
                    return (false, true);
                }
            }
        }
        frames_offset.push(frame);
    }
    (false, false)
}

fn decode_batch_tokens(
    data: TensorData,
    batch_len: usize,
) -> Result<Vec<[i64; M5_AUDIO_NUM_CODEBOOKS]>> {
    let flat = tensor_data_to_i64_vec(data)?;
    let expected = batch_len * M5_AUDIO_NUM_CODEBOOKS;
    if flat.len() != expected {
        return Err(VoiceError::Safetensors(format!(
            "batched token readout length mismatch: expected {expected}, got {}",
            flat.len()
        )));
    }
    let mut out = Vec::with_capacity(batch_len);
    for row in 0..batch_len {
        let mut frame = [0i64; M5_AUDIO_NUM_CODEBOOKS];
        let start = row * M5_AUDIO_NUM_CODEBOOKS;
        frame.copy_from_slice(&flat[start..start + M5_AUDIO_NUM_CODEBOOKS]);
        out.push(frame);
    }
    Ok(out)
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

        let (q, k) = RotaryEmbedding::apply_with_cos_sin_half(q, k, cos, sin);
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
    /// Preallocated `[1, 1, 2, 2]` causal mask reused for depth-decoder prefill (`q_len == 2`)
    /// so no `ScheduleTask::Write` (`queue.submit` flush) occurs on every autoregressive frame.
    causal_mask_2x2: Tensor<4, Bool>,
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
        let (cos, sin) = self.rope.cos_sin_half(start_pos, q_len, device);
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
    audio_embeddings: AudioEmbeddingStore,
    eos_col0_mask: Tensor<2, Bool>,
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
        let audio_embeddings_sharded = ws.quant_embedding(
            "audio_embeddings.weight",
            [
                config.audio_vocab_size * config.audio_num_codebooks,
                bb_spec.hidden_size,
            ],
        )?;
        let audio_embeddings = AudioEmbeddingStore::from_sharded(
            audio_embeddings_sharded,
            config.audio_num_codebooks,
            config.audio_vocab_size,
            &device,
        )?;
        let mut eos_mask = vec![false; config.audio_vocab_size];
        eos_mask[M5_EOS_TOKEN as usize] = true;
        let eos_col0_mask =
            Tensor::from_data(TensorData::new(eos_mask, [1, config.audio_vocab_size]), &device);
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
            .max(audio_embeddings.max_buffer_bytes());
        let package_dtype = ws.dtype_label().to_string();

        Ok(Self {
            config,
            conditioning,
            tokenizer,
            backbone,
            decoder,
            text_embeddings,
            audio_embeddings,
            eos_col0_mask,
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
        self.text_embeddings.resident_bytes() + self.audio_embeddings.host_resident_bytes()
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

    /// Generate a contiguous batch of `batch_len` frames entirely on GPU and return `[batch_len, 16]` token IDs.
    #[allow(clippy::too_many_arguments)]
    fn generate_batch_gpu(
        &self,
        batch_len: usize,
        start_step: usize,
        last_h: &mut Tensor<2>,
        bb_cache: &mut KvCache,
        dec_cache: &mut KvCache,
        cfg: &SamplingConfig,
        rng: &mut Xoshiro256StarStar,
        tables: &[Tensor<2>],
    ) -> Tensor<2, Int> {
        let mut flat_tokens = Vec::with_capacity(batch_len * M5_AUDIO_NUM_CODEBOOKS);
        for local_i in 0..batch_len {
            let cur_step = start_step + local_i;
            let raw_c0 = self.codebook0_head.forward(last_h.clone());
            let c0_logits = if cur_step < cfg.min_frames {
                raw_c0.mask_fill(self.eos_col0_mask.clone(), -1e5)
            } else {
                raw_c0
            };
            let c0_tok = sample_logits_gpu(&c0_logits, cfg, rng, &self.device);
            let c0_emb = tables[0].clone().select(0, c0_tok.clone());
            let mut frame_emb_sum = c0_emb.clone();
            flat_tokens.push(c0_tok);

            let dec_stack = Tensor::cat(vec![last_h.clone(), c0_emb], 0).reshape([1, 2, 512]);
            let dec_in = self.projection.forward(dec_stack);

            // Reset & reuse preallocated depth decoder KV cache every frame.
            dec_cache.reset();
            let mut dec_h = self
                .decoder
                .forward(dec_in, dec_cache, &self.device)
                .narrow(1, 1, 1)
                .reshape([1, 512]);

            for (cb, table) in tables
                .iter()
                .enumerate()
                .take(self.config.audio_num_codebooks)
                .skip(1)
            {
                let raw_ci = dec_h.clone().matmul(self.audio_heads[cb - 1].clone());
                let masked_ci = raw_ci.mask_fill(self.eos_col0_mask.clone(), f32::NEG_INFINITY);
                let ci_tok = sample_logits_gpu(&masked_ci, cfg, rng, &self.device);
                flat_tokens.push(ci_tok.clone());

                let ci_emb = table.clone().select(0, ci_tok);
                frame_emb_sum = frame_emb_sum + ci_emb.clone();
                if cb < self.config.audio_num_codebooks - 1 {
                    let dec_step_in = self.projection.forward(ci_emb).reshape([1, 1, 512]);
                    dec_h = self
                        .decoder
                        .forward(dec_step_in, dec_cache, &self.device)
                        .reshape([1, 512]);
                }
            }

            if cur_step + 1 < cfg.max_frames {
                *last_h = self
                    .backbone
                    .forward(frame_emb_sum.reshape([1, 1, 512]), bb_cache, &self.device)
                    .reshape([1, 512]);
            }
        }
        Tensor::cat(flat_tokens, 0).reshape([batch_len, M5_AUDIO_NUM_CODEBOOKS])
    }

    fn finalize_generation(
        mut frames_offset: Vec<[i64; M5_AUDIO_NUM_CODEBOOKS]>,
        eos_hit: bool,
        silence_guard_triggered: bool,
        lm_readbacks: usize,
        lm_batch_frames: usize,
    ) -> GenerationOutput {
        if frames_offset.is_empty() {
            frames_offset.push([1i64; M5_AUDIO_NUM_CODEBOOKS]);
        }
        let codec_codes: Vec<[i64; M5_AUDIO_NUM_CODEBOOKS]> = frames_offset
            .iter()
            .map(|frame| frame.map(|tok| (tok - 1).clamp(0, 2047)))
            .collect();

        GenerationOutput {
            codes_offset: frames_offset,
            codec_codes,
            eos_hit,
            silence_guard_triggered,
            lm_readbacks,
            lm_batch_frames,
        }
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
            .embed_ref_sequence(ref_codes, av, &self.device)?; // [T_ref, 512]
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
        let mut lm_readbacks = 0usize;

        match &self.audio_embeddings {
            AudioEmbeddingStore::Device { tables, .. } => {
                let batch_frames = cfg.readback_batch_frames.max(1);
                let mut step = 0usize;
                while step < cfg.max_frames {
                    // When tracing steps 0 and 1, execute single-frame trace capture first, then
                    // switch to full multi-frame batching for steps 2..max_frames.
                    if trace.is_some() && step < 2 {
                        let raw_c0_t = self.codebook0_head.forward(last_h.clone());
                        let raw_c0 = raw_c0_t
                            .clone()
                            .to_data()
                            .try_to_vec::<f32>()
                            .map_err(|e| VoiceError::Safetensors(format!("c0 readout: {e:?}")))?;
                        lm_readbacks += 1;
                        let c0_logits_t = if step < cfg.min_frames {
                            raw_c0_t.mask_fill(self.eos_col0_mask.clone(), -1e5)
                        } else {
                            raw_c0_t
                        };
                        let mut c0_masked = raw_c0.clone();
                        if step < cfg.min_frames {
                            c0_masked[M5_EOS_TOKEN as usize] = -1e5;
                        }
                        let c0_tok = sample_logits_gpu(&c0_logits_t, cfg, &mut rng, &self.device);
                        let c0_emb = tables[0].clone().select(0, c0_tok.clone());
                        let mut frame_emb_sum = c0_emb.clone();
                        let mut frame_tokens = Vec::with_capacity(M5_AUDIO_NUM_CODEBOOKS);
                        frame_tokens.push(c0_tok);

                        let dec_stack =
                            Tensor::cat(vec![last_h.clone(), c0_emb], 0).reshape([1, 2, 512]);
                        let dec_in = self.projection.forward(dec_stack);
                        dec_cache.reset();
                        let mut dec_h = self
                            .decoder
                            .forward(dec_in, &mut dec_cache, &self.device)
                            .narrow(1, 1, 1)
                            .reshape([1, 512]);

                        let mut step0_depth_h = Vec::new();
                        let mut step0_depth_logits = Vec::new();
                        for (cb, table) in tables
                            .iter()
                            .enumerate()
                            .take(self.config.audio_num_codebooks)
                            .skip(1)
                        {
                            let raw_ci_t = dec_h.clone().matmul(self.audio_heads[cb - 1].clone());
                            if step == 0 {
                                let h_vec = dec_h.to_data().try_to_vec::<f32>().map_err(|e| {
                                    VoiceError::Safetensors(format!("depth h readout: {e:?}"))
                                })?;
                                let l_vec =
                                    raw_ci_t.clone().to_data().try_to_vec::<f32>().map_err(
                                        |e| {
                                            VoiceError::Safetensors(format!(
                                                "depth readout: {e:?}"
                                            ))
                                        },
                                    )?;
                                step0_depth_h.extend_from_slice(&h_vec);
                                step0_depth_logits.extend_from_slice(&l_vec);
                                lm_readbacks += 2;
                            }
                            let masked_ci_t =
                                raw_ci_t.mask_fill(self.eos_col0_mask.clone(), f32::NEG_INFINITY);
                            let ci_tok =
                                sample_logits_gpu(&masked_ci_t, cfg, &mut rng, &self.device);
                            frame_tokens.push(ci_tok.clone());
                            let ci_emb = table.clone().select(0, ci_tok);
                            frame_emb_sum = frame_emb_sum + ci_emb.clone();
                            if cb < self.config.audio_num_codebooks - 1 {
                                let dec_step_in =
                                    self.projection.forward(ci_emb).reshape([1, 1, 512]);
                                dec_h = self
                                    .decoder
                                    .forward(dec_step_in, &mut dec_cache, &self.device)
                                    .reshape([1, 512]);
                            }
                        }

                        let frame_data = Tensor::cat(frame_tokens, 0)
                            .reshape([1, M5_AUDIO_NUM_CODEBOOKS])
                            .to_data();
                        lm_readbacks += 1;
                        let frame = decode_batch_tokens(frame_data, 1)?[0];
                        if let Some(tr) = trace.as_deref_mut() {
                            if step == 0 {
                                tr.step0_backbone_hidden = last_h
                                    .to_data()
                                    .try_to_vec::<f32>()
                                    .map_err(|e| {
                                        VoiceError::Safetensors(format!("bb h0 readout: {e:?}"))
                                    })?;
                                tr.step0_c0_raw_logits = raw_c0;
                                tr.step0_c0_masked_logits = c0_masked;
                                tr.step0_c0_argmax = frame[0];
                                tr.step0_depth_hidden = step0_depth_h;
                                tr.step0_depth_logits_1_15 = step0_depth_logits;
                                tr.step0_depth_argmax_1_15 = frame[1..].to_vec();
                            } else if step == 1 {
                                tr.step1_backbone_hidden = Some(
                                    last_h.to_data().try_to_vec::<f32>().map_err(|e| {
                                        VoiceError::Safetensors(format!("bb h1 readout: {e:?}"))
                                    })?,
                                );
                                tr.step1_c0_masked_logits = Some(c0_masked);
                                tr.step1_frame_codes_offset = Some(frame);
                            }
                        }

                        let (hit_eos, hit_sil) = consume_batch_frames(
                            &[frame],
                            cfg,
                            &mut frames_offset,
                            &mut prev_c0,
                            &mut repeat_c0_run,
                        );
                        if hit_eos {
                            eos_hit = true;
                            break;
                        }
                        if hit_sil {
                            silence_guard_triggered = true;
                            break;
                        }
                        if step + 1 < cfg.max_frames {
                            last_h = self
                                .backbone
                                .forward(
                                    frame_emb_sum.reshape([1, 1, 512]),
                                    &mut bb_cache,
                                    &self.device,
                                )
                                .reshape([1, 512]);
                        }
                        step += 1;
                        continue;
                    }

                    let batch_len = batch_frames.min(cfg.max_frames - step);
                    let batch_tokens = self.generate_batch_gpu(
                        batch_len,
                        step,
                        &mut last_h,
                        &mut bb_cache,
                        &mut dec_cache,
                        cfg,
                        &mut rng,
                        tables,
                    );
                    let batch = decode_batch_tokens(batch_tokens.to_data(), batch_len)?;
                    lm_readbacks += 1;
                    let (hit_eos, hit_sil) = consume_batch_frames(
                        &batch,
                        cfg,
                        &mut frames_offset,
                        &mut prev_c0,
                        &mut repeat_c0_run,
                    );
                    step += batch_len;
                    if hit_eos {
                        eos_hit = true;
                        break;
                    }
                    if hit_sil {
                        silence_guard_triggered = true;
                        break;
                    }
                }
                Ok(Self::finalize_generation(
                    frames_offset,
                    eos_hit,
                    silence_guard_triggered,
                    lm_readbacks,
                    batch_frames,
                ))
            }
            AudioEmbeddingStore::Host(audio_emb_host) => {
                for step in 0..cfg.max_frames {
                    let c0_raw = self
                        .codebook0_head
                        .forward(last_h.clone())
                        .to_data()
                        .try_to_vec::<f32>()
                        .map_err(|e| VoiceError::Safetensors(format!("c0 readout: {e:?}")))?;
                    lm_readbacks += 1;
                    let mut c0_masked = c0_raw.clone();
                    if step < cfg.min_frames {
                        c0_masked[M5_EOS_TOKEN as usize] = -1e5;
                    }
                    let c0 = sample_logits(&c0_masked, cfg, &mut rng) as i64;

                    let c0_emb = audio_emb_host.embed_codebook_token(0, c0, av, &self.device)?;
                    let dec_stack =
                        Tensor::cat(vec![last_h.clone(), c0_emb], 0).reshape([1, 2, 512]);
                    let dec_in = self.projection.forward(dec_stack);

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
                            .map_err(|e| {
                                VoiceError::Safetensors(format!("depth readout: {e:?}"))
                            })?;
                        lm_readbacks += 1;
                        if step == 0 && trace.is_some() {
                            let h_vec = dec_h.to_data().try_to_vec::<f32>().map_err(|e| {
                                VoiceError::Safetensors(format!("depth h readout: {e:?}"))
                            })?;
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
                                .forward(audio_emb_host.embed_codebook_token(
                                    cb,
                                    ci,
                                    av,
                                    &self.device,
                                )?)
                                .reshape([1, 1, 512]);
                            dec_h = self
                                .decoder
                                .forward(ci_emb, &mut dec_cache, &self.device)
                                .reshape([1, 512]);
                        }
                    }

                    if let Some(tr) = trace.as_deref_mut() {
                        if step == 0 {
                            tr.step0_backbone_hidden =
                                last_h.to_data().try_to_vec::<f32>().map_err(|e| {
                                    VoiceError::Safetensors(format!("bb h0 readout: {e:?}"))
                                })?;
                            tr.step0_c0_raw_logits = c0_raw;
                            tr.step0_c0_masked_logits = c0_masked;
                            tr.step0_c0_argmax = c0;
                            tr.step0_depth_hidden = step0_depth_h;
                            tr.step0_depth_logits_1_15 = step0_depth_logits;
                            tr.step0_depth_argmax_1_15 = step0_depth_argmax;
                        } else if step == 1 {
                            tr.step1_backbone_hidden = Some(
                                last_h.to_data().try_to_vec::<f32>().map_err(|e| {
                                    VoiceError::Safetensors(format!("bb h1 readout: {e:?}"))
                                })?,
                            );
                            tr.step1_c0_masked_logits = Some(c0_masked);
                            tr.step1_frame_codes_offset = Some(frame);
                        }
                    }

                    let (hit_eos, hit_sil) = consume_batch_frames(
                        &[frame],
                        cfg,
                        &mut frames_offset,
                        &mut prev_c0,
                        &mut repeat_c0_run,
                    );
                    if hit_eos {
                        eos_hit = true;
                        break;
                    }
                    if hit_sil {
                        silence_guard_triggered = true;
                        break;
                    }
                    if step + 1 < cfg.max_frames {
                        let next_emb = audio_emb_host
                            .embed_audio_frame(&frame, av, &self.device)?
                            .reshape([1, 1, 512]);
                        last_h = self
                            .backbone
                            .forward(next_emb, &mut bb_cache, &self.device)
                            .reshape([1, 512]);
                    }
                }
                Ok(Self::finalize_generation(
                    frames_offset,
                    eos_hit,
                    silence_guard_triggered,
                    lm_readbacks,
                    1,
                ))
            }
        }
    }

    /// Run autoregressive generation asynchronously with per-batch progress callbacks
    /// and cooperative cancellation (safe for browser WebGPU where sync readback panics).
    pub async fn generate_codes_with_callbacks_async<FProg, FCancel, Fut>(
        &self,
        prompt_ids: &[i64],
        ref_codes: &[[i64; M5_AUDIO_NUM_CODEBOOKS]],
        cfg: &SamplingConfig,
        mut on_progress: FProg,
        mut check_cancel: FCancel,
    ) -> Result<GenerationOutput>
    where
        FProg: FnMut(GenerationProgress),
        FCancel: FnMut() -> Fut,
        Fut: Future<Output = Result<()>>,
    {
        if prompt_ids.is_empty() {
            return Err(VoiceError::InvalidArgument("prompt_ids is empty".to_string()));
        }
        if ref_codes.is_empty() {
            return Err(VoiceError::InvalidArgument("ref_codes is empty".to_string()));
        }
        check_cancel().await?;

        let mut rng = Xoshiro256StarStar::from_seed(cfg.seed);
        let av = self.config.audio_vocab_size as i64;
        let batch_frames = cfg.readback_batch_frames.max(1);

        let text_emb = self
            .text_embeddings
            .lookup_tensor_2d(prompt_ids, &self.device)?;
        let audio_emb = self
            .audio_embeddings
            .embed_ref_sequence(ref_codes, av, &self.device)?;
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
        let mut lm_readbacks = 0usize;

        on_progress(GenerationProgress {
            frames_generated: 0,
            max_frames: cfg.max_frames,
            batch_frames,
            lm_readbacks: 0,
            eos_hit: false,
            silence_guard_triggered: false,
        });

        match &self.audio_embeddings {
            AudioEmbeddingStore::Device { tables, .. } => {
                let mut step = 0usize;
                while step < cfg.max_frames {
                    check_cancel().await?;
                    let batch_len = batch_frames.min(cfg.max_frames - step);
                    let batch_tokens = self.generate_batch_gpu(
                        batch_len,
                        step,
                        &mut last_h,
                        &mut bb_cache,
                        &mut dec_cache,
                        cfg,
                        &mut rng,
                        tables,
                    );
                    let raw_data = batch_tokens
                        .into_data_async()
                        .await
                        .map_err(|e| VoiceError::Safetensors(format!("batch readout: {e:?}")))?;
                    lm_readbacks += 1;
                    let batch = decode_batch_tokens(raw_data, batch_len)?;
                    let (hit_eos, hit_sil) = consume_batch_frames(
                        &batch,
                        cfg,
                        &mut frames_offset,
                        &mut prev_c0,
                        &mut repeat_c0_run,
                    );
                    step += batch_len;
                    eos_hit = hit_eos;
                    silence_guard_triggered = hit_sil;
                    on_progress(GenerationProgress {
                        frames_generated: frames_offset.len(),
                        max_frames: cfg.max_frames,
                        batch_frames,
                        lm_readbacks,
                        eos_hit,
                        silence_guard_triggered,
                    });
                    if eos_hit || silence_guard_triggered {
                        break;
                    }
                }
                Ok(Self::finalize_generation(
                    frames_offset,
                    eos_hit,
                    silence_guard_triggered,
                    lm_readbacks,
                    batch_frames,
                ))
            }
            AudioEmbeddingStore::Host(audio_emb_host) => {
                for step in 0..cfg.max_frames {
                    if step.is_multiple_of(batch_frames) {
                        check_cancel().await?;
                    }
                    let mut c0_masked = self
                        .codebook0_head
                        .forward(last_h.clone())
                        .into_data_async()
                        .await
                        .map_err(|e| VoiceError::Safetensors(format!("c0 readout: {e:?}")))?
                        .try_to_vec::<f32>()
                        .map_err(|e| VoiceError::Safetensors(format!("c0 readout vec: {e:?}")))?;
                    lm_readbacks += 1;
                    if step < cfg.min_frames {
                        c0_masked[M5_EOS_TOKEN as usize] = -1e5;
                    }
                    let c0 = sample_logits(&c0_masked, cfg, &mut rng) as i64;

                    let c0_emb = audio_emb_host.embed_codebook_token(0, c0, av, &self.device)?;
                    let dec_stack =
                        Tensor::cat(vec![last_h.clone(), c0_emb], 0).reshape([1, 2, 512]);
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
                            .map_err(|e| {
                                VoiceError::Safetensors(format!("depth readout vec: {e:?}"))
                            })?;
                        lm_readbacks += 1;
                        masked_ci[M5_EOS_TOKEN as usize] = f32::NEG_INFINITY;
                        let ci = sample_logits(&masked_ci, cfg, &mut rng) as i64;
                        *slot = ci;
                        if cb < self.config.audio_num_codebooks - 1 {
                            let ci_emb = self
                                .projection
                                .forward(audio_emb_host.embed_codebook_token(
                                    cb,
                                    ci,
                                    av,
                                    &self.device,
                                )?)
                                .reshape([1, 1, 512]);
                            dec_h = self
                                .decoder
                                .forward(ci_emb, &mut dec_cache, &self.device)
                                .reshape([1, 512]);
                        }
                    }

                    let (hit_eos, hit_sil) = consume_batch_frames(
                        &[frame],
                        cfg,
                        &mut frames_offset,
                        &mut prev_c0,
                        &mut repeat_c0_run,
                    );
                    eos_hit = hit_eos;
                    silence_guard_triggered = hit_sil;
                    if eos_hit
                        || silence_guard_triggered
                        || (step + 1).is_multiple_of(batch_frames)
                        || step + 1 == cfg.max_frames
                    {
                        on_progress(GenerationProgress {
                            frames_generated: frames_offset.len(),
                            max_frames: cfg.max_frames,
                            batch_frames: 1,
                            lm_readbacks,
                            eos_hit,
                            silence_guard_triggered,
                        });
                    }
                    if eos_hit || silence_guard_triggered {
                        break;
                    }
                    if step + 1 < cfg.max_frames {
                        let next_emb = audio_emb_host
                            .embed_audio_frame(&frame, av, &self.device)?
                            .reshape([1, 1, 512]);
                        last_h = self
                            .backbone
                            .forward(next_emb, &mut bb_cache, &self.device)
                            .reshape([1, 512]);
                    }
                }
                Ok(Self::finalize_generation(
                    frames_offset,
                    eos_hit,
                    silence_guard_triggered,
                    lm_readbacks,
                    1,
                ))
            }
        }
    }

    /// Run autoregressive generation asynchronously without progress/cancel hooks.
    pub async fn generate_codes_async(
        &self,
        prompt_ids: &[i64],
        ref_codes: &[[i64; M5_AUDIO_NUM_CODEBOOKS]],
        cfg: &SamplingConfig,
    ) -> Result<GenerationOutput> {
        self.generate_codes_with_callbacks_async(
            prompt_ids,
            ref_codes,
            cfg,
            |_| {},
            || async { Ok(()) },
        )
        .await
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

    fn make_frame(c0: i64) -> [i64; M5_AUDIO_NUM_CODEBOOKS] {
        let mut f = [1i64; M5_AUDIO_NUM_CODEBOOKS];
        f[0] = c0;
        f
    }

    #[test]
    fn consume_batch_frames_truncates_cleanly_at_eos() {
        let cfg = SamplingConfig {
            greedy: true,
            min_frames: 0,
            max_frames: 16,
            ..Default::default()
        };

        // EOS at index 0.
        let mut out0 = Vec::new();
        let (mut prev, mut run) = (None, 0);
        let (eos, sil) = consume_batch_frames(
            &[make_frame(0), make_frame(5), make_frame(6)],
            &cfg,
            &mut out0,
            &mut prev,
            &mut run,
        );
        assert!(eos && !sil && out0.is_empty());

        // EOS in middle of batch.
        let mut out1 = Vec::new();
        let (mut prev, mut run) = (None, 0);
        let (eos, sil) = consume_batch_frames(
            &[make_frame(11), make_frame(12), make_frame(0), make_frame(13)],
            &cfg,
            &mut out1,
            &mut prev,
            &mut run,
        );
        assert!(eos && !sil && out1.len() == 2);
        assert_eq!(out1[0][0], 11);
        assert_eq!(out1[1][0], 12);

        // EOS at end of batch.
        let mut out2 = Vec::new();
        let (mut prev, mut run) = (None, 0);
        let (eos, sil) = consume_batch_frames(
            &[make_frame(2), make_frame(3), make_frame(4), make_frame(0)],
            &cfg,
            &mut out2,
            &mut prev,
            &mut run,
        );
        assert!(eos && !sil && out2.len() == 3);
    }

    #[test]
    fn consume_batch_frames_matches_single_frame_silence_guard() {
        let cfg = SamplingConfig {
            greedy: false,
            min_frames: 2,
            max_frames: 16,
            max_silence_frames: Some(3),
            ..Default::default()
        };
        let batch = vec![
            make_frame(7),
            make_frame(7),
            make_frame(7),
            make_frame(7),
            make_frame(8),
        ];

        // Batched scan.
        let mut out_b = Vec::new();
        let (mut prev_b, mut run_b) = (None, 0);
        let (eos_b, sil_b) =
            consume_batch_frames(&batch, &cfg, &mut out_b, &mut prev_b, &mut run_b);

        // Frame-by-frame scan.
        let mut out_1 = Vec::new();
        let (mut prev_1, mut run_1) = (None, 0);
        let (mut eos_1, mut sil_1) = (false, false);
        for f in batch {
            let (e, s) = consume_batch_frames(&[f], &cfg, &mut out_1, &mut prev_1, &mut run_1);
            if e || s {
                eos_1 = e;
                sil_1 = s;
                break;
            }
        }
        assert_eq!((eos_b, sil_b, &out_b), (eos_1, sil_1, &out_1));
        assert!(sil_b && out_b.len() == 2);
    }

    #[test]
    fn decode_batch_tokens_supports_i64_and_i32() {
        let vals_i64: Vec<i64> = (0..(2 * M5_AUDIO_NUM_CODEBOOKS) as i64).collect();
        let d64 = TensorData::new(vals_i64, [2, M5_AUDIO_NUM_CODEBOOKS]);
        let frames64 = decode_batch_tokens(d64, 2).unwrap();
        assert_eq!(frames64[0][0], 0);
        assert_eq!(frames64[1][0], 16);

        let vals_i32: Vec<i32> = (0..(2 * M5_AUDIO_NUM_CODEBOOKS) as i32).collect();
        let d32 = TensorData::new(vals_i32, [2, M5_AUDIO_NUM_CODEBOOKS]);
        let frames32 = decode_batch_tokens(d32, 2).unwrap();
        assert_eq!(frames32, frames64);
    }
}
