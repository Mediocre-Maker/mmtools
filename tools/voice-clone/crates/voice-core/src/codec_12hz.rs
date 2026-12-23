//! Standalone, model-agnostic shared 12Hz audio tokenizer (`Qwen3TTSTokenizerV2Model`).
//!
//! Zero coupling to any specific LM so both `M5-TTS-50M-VoiceClone` and
//! `Qwen3-TTS-12Hz-0.6B-Base` can reuse this module directly.

use std::path::Path;

use burn::nn::{LayerNorm, Linear, RmsNorm};
use burn::tensor::activation::{elu, gelu, silu, softmax};
use burn::tensor::{Bool, Device, Tensor, TensorData};

use crate::error::{Result, VoiceError};
use crate::nn_layers::{
    causal_attn_mask, linear_weight_bytes, load_fused_linear, load_layer_norm, load_linear,
    load_rms_norm, CausalConv1d, CausalTransConv1d, LayerScale, PadMode, RotaryEmbedding,
    SnakeBeta, DEFAULT_ROPE_CACHE_LEN,
};
use crate::package::{
    load_package_manifest, resolve_package_dir, stream_package_shards_from_dir, PackageManifest,
    PackageTensorAccumulator, ShardLoadProgress, StWeightSource, WeightSource,
};
use crate::safetensors_io::read_file_bytes;

/// Verified SHA-256 of the byte-identical Apache-2.0 12Hz audio tokenizer (`model.safetensors`).
pub const SHARED_CODEC_12HZ_SHA256: &str =
    "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258";

pub const CODEC_SAMPLE_RATE: u32 = 24_000;
pub const CODEC_HOP_LENGTH: usize = 1_920;
pub const CODEC_NUM_QUANTIZERS: usize = 16;
pub const CODEC_CODEBOOK_SIZE: usize = 2_048;
pub const CODEC_CODEBOOK_DIM: usize = 256;
pub const CODEC_HIDDEN_DIM: usize = 512;
pub const CODEC_EMA_EPS: f32 = 1e-5;

const ENC_NUM_LAYERS: usize = 8;
const ENC_NUM_HEADS: usize = 8;
const ENC_HEAD_DIM: usize = 64;
const ENC_MLP_DIM: usize = 2_048;
const ENC_NORM_EPS: f64 = 1e-5;
const ENC_ROPE_THETA: f64 = 10_000.0;

const DEC_NUM_LAYERS: usize = 8;
const DEC_NUM_HEADS: usize = 16;
const DEC_HEAD_DIM: usize = 64;
const DEC_MLP_DIM: usize = 1_024;
const DEC_LATENT_DIM: usize = 1_024;
const DEC_NORM_EPS: f64 = 1e-5;
const DEC_SLIDING_WINDOW: usize = 72;
const DEC_ROPE_THETA: f64 = 10_000.0;

/// Output of `Codec12Hz::encode_with_latent`.
#[derive(Debug, Clone)]
pub struct EncodeOutput {
    /// Quantized codebook IDs shaped `[T_frames][16]` (values in `0..2048`).
    pub codes: Vec<[i64; CODEC_NUM_QUANTIZERS]>,
    /// Pre-quantizer latent tensor flattened as `[1, 512, T_frames]`.
    pub pre_quantizer_latent: Vec<f32>,
    /// Number of 12.5 Hz frames.
    pub num_frames: usize,
}

/// Output of `Codec12Hz::decode_with_latent`.
#[derive(Debug, Clone)]
pub struct DecodeOutput {
    /// Reconstructed 24 kHz mono waveform clamped to `[-1.0, 1.0]`.
    pub waveform: Vec<f32>,
    /// RVQ-decoded latent flattened as `[1, 512, T_frames]` (input to `pre_conv`).
    pub quantizer_decoded: Vec<f32>,
    /// Number of decoded frames.
    pub num_frames: usize,
}

#[derive(Debug, Clone)]
struct NormalizedCodebook {
    /// Row-major normalized embeddings `[2048, 256]` kept on CPU for fast decoder lookup.
    embed_cpu: Vec<f32>,
    /// Transposed embeddings `[256, 2048]` on device for fast encoder distance matmul.
    embed_t: Tensor<2>,
    /// Precomputed squared L2 norm of each centroid `[1, 2048]`.
    norm_sq: Tensor<2>,
}

impl NormalizedCodebook {
    fn load(
        ws: &mut dyn WeightSource,
        prenorm_key: &str,
        sum_key: &str,
        usage_key: &str,
        device: &Device,
    ) -> Result<Self> {
        let embed_cpu = if ws.contains(prenorm_key) {
            ws.host_f32_vec(prenorm_key, &[CODEC_CODEBOOK_SIZE, CODEC_CODEBOOK_DIM])?
        } else {
            let sum = ws.host_f32_vec(sum_key, &[CODEC_CODEBOOK_SIZE, CODEC_CODEBOOK_DIM])?;
            let usage = ws.host_f32_vec(usage_key, &[CODEC_CODEBOOK_SIZE])?;
            let mut normalized = vec![0f32; CODEC_CODEBOOK_SIZE * CODEC_CODEBOOK_DIM];
            for (row, &u) in usage.iter().enumerate().take(CODEC_CODEBOOK_SIZE) {
                let denom = u.max(CODEC_EMA_EPS);
                let off = row * CODEC_CODEBOOK_DIM;
                for col in 0..CODEC_CODEBOOK_DIM {
                    normalized[off + col] = sum[off + col] / denom;
                }
            }
            normalized
        };

        let mut transposed = vec![0f32; CODEC_CODEBOOK_DIM * CODEC_CODEBOOK_SIZE];
        let mut norm_sq = vec![0f32; CODEC_CODEBOOK_SIZE];
        for row in 0..CODEC_CODEBOOK_SIZE {
            let off = row * CODEC_CODEBOOK_DIM;
            let mut acc = 0.0f32;
            for col in 0..CODEC_CODEBOOK_DIM {
                let v = embed_cpu[off + col];
                transposed[col * CODEC_CODEBOOK_SIZE + row] = v;
                acc += v * v;
            }
            norm_sq[row] = acc;
        }

        let embed_t = Tensor::from_data(
            TensorData::new(transposed, [CODEC_CODEBOOK_DIM, CODEC_CODEBOOK_SIZE]),
            device,
        );
        let norm_sq_t =
            Tensor::from_data(TensorData::new(norm_sq, [1, CODEC_CODEBOOK_SIZE]), device);
        Ok(Self {
            embed_cpu,
            embed_t,
            norm_sq: norm_sq_t,
        })
    }

    fn tensor_data_to_indices(raw_idx: TensorData) -> Result<Vec<i64>> {
        if let Ok(v) = raw_idx.clone().try_to_vec::<i64>() {
            Ok(v)
        } else if let Ok(v) = raw_idx.try_to_vec::<i32>() {
            Ok(v.into_iter().map(|x| x as i64).collect())
        } else {
            Err(VoiceError::Safetensors(
                "unexpected argmin integer dtype".to_string(),
            ))
        }
    }

    fn gather_quantized(&self, indices: &[i64], device: &Device) -> Tensor<2> {
        let t = indices.len();
        let mut quantized = vec![0f32; t * CODEC_CODEBOOK_DIM];
        for (ti, &code) in indices.iter().enumerate() {
            let c = (code as usize).min(CODEC_CODEBOOK_SIZE - 1);
            let src = &self.embed_cpu[c * CODEC_CODEBOOK_DIM..(c + 1) * CODEC_CODEBOOK_DIM];
            let dst = &mut quantized[ti * CODEC_CODEBOOK_DIM..(ti + 1) * CODEC_CODEBOOK_DIM];
            dst.copy_from_slice(src);
        }
        Tensor::from_data(TensorData::new(quantized, [t, CODEC_CODEBOOK_DIM]), device)
    }

    fn quantize_residual(&self, residual: &Tensor<2>, device: &Device) -> (Vec<i64>, Tensor<2>) {
        let r_norm_sq = residual.clone().square().sum_dim(1); // [T, 1]
        let dots = residual.clone().matmul(self.embed_t.clone()); // [T, 2048]
        let dists = r_norm_sq + self.norm_sq.clone() - dots * 2.0;
        let idx_t = dists.argmin(1); // [T, 1]
        let indices = Self::tensor_data_to_indices(idx_t.to_data())
            .expect("argmin integer dtype must be i64 or i32");
        let q_tensor = self.gather_quantized(&indices, device);
        (indices, q_tensor)
    }

    async fn quantize_residual_async(
        &self,
        residual: &Tensor<2>,
        device: &Device,
    ) -> Result<(Vec<i64>, Tensor<2>)> {
        let r_norm_sq = residual.clone().square().sum_dim(1); // [T, 1]
        let dots = residual.clone().matmul(self.embed_t.clone()); // [T, 2048]
        let dists = r_norm_sq + self.norm_sq.clone() - dots * 2.0;
        let idx_t = dists.argmin(1); // [T, 1]
        let raw_idx = idx_t
            .into_data_async()
            .await
            .map_err(|e| VoiceError::Safetensors(format!("argmin readout: {e:?}")))?;
        let indices = Self::tensor_data_to_indices(raw_idx)?;
        let q_tensor = self.gather_quantized(&indices, device);
        Ok((indices, q_tensor))
    }
}

#[derive(Debug, Clone)]
struct SeanetResBlock {
    conv1: CausalConv1d,
    conv2: CausalConv1d,
}

impl SeanetResBlock {
    fn load(ws: &mut dyn WeightSource, prefix: &str, dim: usize, device: &Device) -> Result<Self> {
        let hidden = dim / 2;
        let conv1 = CausalConv1d::load(
            ws,
            &format!("{prefix}.block.1.conv"),
            dim,
            hidden,
            3,
            1,
            1,
            1,
            true,
            PadMode::ConstantZero,
            device,
        )?;
        let conv2 = CausalConv1d::load(
            ws,
            &format!("{prefix}.block.3.conv"),
            hidden,
            dim,
            1,
            1,
            1,
            1,
            true,
            PadMode::ConstantZero,
            device,
        )?;
        Ok(Self { conv1, conv2 })
    }

    fn max_buffer_bytes(&self) -> usize {
        self.conv1.max_buffer_bytes().max(self.conv2.max_buffer_bytes())
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let h = self.conv1.forward(elu(x.clone(), 1.0));
        let h = self.conv2.forward(elu(h, 1.0));
        x + h
    }
}

#[derive(Debug, Clone)]
struct EncoderTransformerLayer {
    input_layernorm: LayerNorm,
    qkv_proj: Linear,
    o_proj: Linear,
    self_attn_scale: LayerScale,
    post_attention_layernorm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    mlp_scale: LayerScale,
}

impl EncoderTransformerLayer {
    fn load(ws: &mut dyn WeightSource, prefix: &str, device: &Device) -> Result<Self> {
        let q_prefix = format!("{prefix}.self_attn.q_proj");
        let k_prefix = format!("{prefix}.self_attn.k_proj");
        let v_prefix = format!("{prefix}.self_attn.v_proj");
        Ok(Self {
            input_layernorm: load_layer_norm(
                ws,
                &format!("{prefix}.input_layernorm"),
                CODEC_HIDDEN_DIM,
                ENC_NORM_EPS,
                device,
            )?,
            qkv_proj: load_fused_linear(
                ws,
                &[
                    (&q_prefix, CODEC_HIDDEN_DIM),
                    (&k_prefix, CODEC_HIDDEN_DIM),
                    (&v_prefix, CODEC_HIDDEN_DIM),
                ],
                CODEC_HIDDEN_DIM,
                false,
                device,
            )?,
            o_proj: load_linear(
                ws,
                &format!("{prefix}.self_attn.o_proj"),
                CODEC_HIDDEN_DIM,
                CODEC_HIDDEN_DIM,
                false,
                device,
            )?,
            self_attn_scale: LayerScale::load(
                ws,
                &format!("{prefix}.self_attn_layer_scale.scale"),
                CODEC_HIDDEN_DIM,
                device,
            )?,
            post_attention_layernorm: load_layer_norm(
                ws,
                &format!("{prefix}.post_attention_layernorm"),
                CODEC_HIDDEN_DIM,
                ENC_NORM_EPS,
                device,
            )?,
            fc1: load_linear(
                ws,
                &format!("{prefix}.mlp.fc1"),
                CODEC_HIDDEN_DIM,
                ENC_MLP_DIM,
                false,
                device,
            )?,
            fc2: load_linear(
                ws,
                &format!("{prefix}.mlp.fc2"),
                ENC_MLP_DIM,
                CODEC_HIDDEN_DIM,
                false,
                device,
            )?,
            mlp_scale: LayerScale::load(
                ws,
                &format!("{prefix}.mlp_layer_scale.scale"),
                CODEC_HIDDEN_DIM,
                device,
            )?,
        })
    }

    fn max_buffer_bytes(&self) -> usize {
        linear_weight_bytes(&self.qkv_proj)
            .max(linear_weight_bytes(&self.o_proj))
            .max(linear_weight_bytes(&self.fc1))
            .max(linear_weight_bytes(&self.fc2))
    }

    fn forward(
        &self,
        x: Tensor<3>,
        cos: &Tensor<4>,
        sin: &Tensor<4>,
        mask: Option<&Tensor<4, Bool>>,
    ) -> Tensor<3> {
        let [b, t, _] = x.dims();
        let h = self.input_layernorm.forward(x.clone());
        let qkv = self.qkv_proj.forward(h);
        let q = qkv
            .clone()
            .narrow(2, 0, CODEC_HIDDEN_DIM)
            .reshape([b, t, ENC_NUM_HEADS, ENC_HEAD_DIM])
            .swap_dims(1, 2);
        let k = qkv
            .clone()
            .narrow(2, CODEC_HIDDEN_DIM, CODEC_HIDDEN_DIM)
            .reshape([b, t, ENC_NUM_HEADS, ENC_HEAD_DIM])
            .swap_dims(1, 2);
        let v = qkv
            .narrow(2, CODEC_HIDDEN_DIM * 2, CODEC_HIDDEN_DIM)
            .reshape([b, t, ENC_NUM_HEADS, ENC_HEAD_DIM])
            .swap_dims(1, 2);

        let (q, k) = RotaryEmbedding::apply_with_cos_sin(q, k, cos, sin);
        let scale = (ENC_HEAD_DIM as f32).powf(-0.5);
        let mut scores = q.matmul(k.swap_dims(2, 3)) * scale;
        if let Some(m) = mask {
            scores = scores.mask_fill(m.clone(), f32::NEG_INFINITY);
        }
        let probs = softmax(scores, 3);
        let attn = probs
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([b, t, ENC_NUM_HEADS * ENC_HEAD_DIM]);
        let attn_out = self.self_attn_scale.forward(self.o_proj.forward(attn));
        let x = x + attn_out;

        let m = self.post_attention_layernorm.forward(x.clone());
        let m = self.fc2.forward(gelu(self.fc1.forward(m)));
        x + self.mlp_scale.forward(m)
    }
}

#[derive(Debug, Clone)]
struct CodecEncoder {
    init_conv: CausalConv1d,
    stages: Vec<(SeanetResBlock, CausalConv1d)>,
    final_conv: CausalConv1d,
    transformer: Vec<EncoderTransformerLayer>,
    rope: RotaryEmbedding,
    downsample: CausalConv1d,
    sem_in_proj: CausalConv1d,
    sem_codebooks: Vec<NormalizedCodebook>,
    aco_in_proj: CausalConv1d,
    aco_codebooks: Vec<NormalizedCodebook>,
}

impl CodecEncoder {
    fn load(ws: &mut dyn WeightSource, device: &Device) -> Result<Self> {
        let init_conv = CausalConv1d::load(
            ws,
            "encoder.encoder.layers.0.conv",
            1,
            64,
            7,
            1,
            1,
            1,
            true,
            PadMode::ConstantZero,
            device,
        )?;
        let stage_specs = [
            (1usize, 3usize, 64usize, 128usize, 8usize, 4usize),
            (4, 6, 128, 256, 10, 5),
            (7, 9, 256, 512, 12, 6),
            (10, 12, 512, 1024, 16, 8),
        ];
        let mut stages = Vec::with_capacity(stage_specs.len());
        for (res_idx, down_idx, c_in, c_out, k, s) in stage_specs {
            let res = SeanetResBlock::load(ws, &format!("encoder.encoder.layers.{res_idx}"), c_in, device)?;
            let down = CausalConv1d::load(
                ws,
                &format!("encoder.encoder.layers.{down_idx}.conv"),
                c_in,
                c_out,
                k,
                s,
                1,
                1,
                true,
                PadMode::ConstantZero,
                device,
            )?;
            stages.push((res, down));
        }
        let final_conv = CausalConv1d::load(
            ws,
            "encoder.encoder.layers.14.conv",
            1024,
            CODEC_HIDDEN_DIM,
            3,
            1,
            1,
            1,
            true,
            PadMode::ConstantZero,
            device,
        )?;
        let mut transformer = Vec::with_capacity(ENC_NUM_LAYERS);
        for i in 0..ENC_NUM_LAYERS {
            transformer.push(EncoderTransformerLayer::load(
                ws,
                &format!("encoder.encoder_transformer.layers.{i}"),
                device,
            )?);
        }
        let downsample = CausalConv1d::load(
            ws,
            "encoder.downsample.conv",
            CODEC_HIDDEN_DIM,
            CODEC_HIDDEN_DIM,
            4,
            2,
            1,
            1,
            false,
            PadMode::ReplicateEdge,
            device,
        )?;

        let sem_in_proj = CausalConv1d::load(
            ws,
            "encoder.quantizer.semantic_residual_vector_quantizer.input_proj",
            CODEC_HIDDEN_DIM,
            CODEC_CODEBOOK_DIM,
            1,
            1,
            1,
            1,
            false,
            PadMode::ConstantZero,
            device,
        )?;
        let sem_codebooks = vec![NormalizedCodebook::load(
            ws,
            "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.embed",
            "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.embed_sum",
            "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.cluster_usage",
            device,
        )?];

        let aco_in_proj = CausalConv1d::load(
            ws,
            "encoder.quantizer.acoustic_residual_vector_quantizer.input_proj",
            CODEC_HIDDEN_DIM,
            CODEC_CODEBOOK_DIM,
            1,
            1,
            1,
            1,
            false,
            PadMode::ConstantZero,
            device,
        )?;
        let mut aco_codebooks = Vec::with_capacity(CODEC_NUM_QUANTIZERS - 1);
        for i in 0..(CODEC_NUM_QUANTIZERS - 1) {
            let p = format!("encoder.quantizer.acoustic_residual_vector_quantizer.layers.{i}.codebook");
            aco_codebooks.push(NormalizedCodebook::load(
                ws,
                &format!("{p}.embed"),
                &format!("{p}.embed_sum"),
                &format!("{p}.cluster_usage"),
                device,
            )?);
        }

        Ok(Self {
            init_conv,
            stages,
            final_conv,
            transformer,
            rope: RotaryEmbedding::standard_cached(
                ENC_HEAD_DIM,
                ENC_ROPE_THETA,
                DEFAULT_ROPE_CACHE_LEN,
                device,
            ),
            downsample,
            sem_in_proj,
            sem_codebooks,
            aco_in_proj,
            aco_codebooks,
        })
    }

    fn max_buffer_bytes(&self) -> usize {
        let mut m = self
            .init_conv
            .max_buffer_bytes()
            .max(self.final_conv.max_buffer_bytes())
            .max(self.downsample.max_buffer_bytes())
            .max(self.sem_in_proj.max_buffer_bytes())
            .max(self.aco_in_proj.max_buffer_bytes())
            .max(CODEC_CODEBOOK_SIZE * CODEC_CODEBOOK_DIM * 4);
        for (res, down) in &self.stages {
            m = m.max(res.max_buffer_bytes()).max(down.max_buffer_bytes());
        }
        for l in &self.transformer {
            m = m.max(l.max_buffer_bytes());
        }
        m
    }

    fn forward_latent(&self, wav_24k: &[f32], device: &Device) -> Result<(Tensor<3>, usize)> {
        if wav_24k.is_empty() {
            return Err(VoiceError::Audio("cannot encode empty waveform".to_string()));
        }
        let n_samples = wav_24k.len();
        let expected_frames = n_samples.div_ceil(CODEC_HOP_LENGTH);
        let x = Tensor::from_data(TensorData::new(wav_24k.to_vec(), [1, 1, n_samples]), device);
        let mut h = self.init_conv.forward(x);
        for (res, down) in &self.stages {
            h = res.forward(h);
            h = down.forward(elu(h, 1.0));
        }
        h = self.final_conv.forward(elu(h, 1.0));

        // [1, 512, T'] -> [1, T', 512]; pre-slice RoPE and causal mask once across all 8 layers.
        let mut seq = h.swap_dims(1, 2);
        let t_enc = seq.dims()[1];
        let (cos, sin) = self.rope.cos_sin(0, t_enc, device);
        let mask = if t_enc > 1 {
            Some(causal_attn_mask(t_enc, t_enc, None, device))
        } else {
            None
        };
        for layer in &self.transformer {
            seq = layer.forward(seq, &cos, &sin, mask.as_ref());
        }
        drop(cos);
        drop(sin);
        drop(mask);
        let mut lat = self.downsample.forward(seq.swap_dims(1, 2));
        let raw_frames = lat.dims()[2];
        let num_frames = expected_frames.min(raw_frames);
        if raw_frames > num_frames {
            lat = lat.narrow(2, 0, num_frames);
        }
        Ok((lat, num_frames))
    }

    fn encode(
        &self,
        wav_24k: &[f32],
        device: &Device,
        capture_latent: bool,
    ) -> Result<EncodeOutput> {
        let (lat, num_frames) = self.forward_latent(wav_24k, device)?;
        let pre_quantizer_latent = if capture_latent {
            lat.to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("latent readout: {e:?}")))?
        } else {
            Vec::new()
        };

        let sem_res = self
            .sem_in_proj
            .forward(lat.clone())
            .swap_dims(1, 2)
            .reshape([num_frames, CODEC_CODEBOOK_DIM]);
        let (sem_idx, _) = self.sem_codebooks[0].quantize_residual(&sem_res, device);

        let mut aco_res = self
            .aco_in_proj
            .forward(lat)
            .swap_dims(1, 2)
            .reshape([num_frames, CODEC_CODEBOOK_DIM]);
        let mut aco_indices: Vec<Vec<i64>> = Vec::with_capacity(self.aco_codebooks.len());
        for cb in &self.aco_codebooks {
            let (idx, q) = cb.quantize_residual(&aco_res, device);
            aco_res = aco_res - q;
            aco_indices.push(idx);
        }

        let mut codes = Vec::with_capacity(num_frames);
        for t in 0..num_frames {
            let mut row = [0i64; CODEC_NUM_QUANTIZERS];
            row[0] = sem_idx[t];
            for (q_idx, list) in aco_indices.iter().enumerate() {
                row[q_idx + 1] = list[t];
            }
            codes.push(row);
        }

        Ok(EncodeOutput {
            codes,
            pre_quantizer_latent,
            num_frames,
        })
    }

    async fn encode_async(
        &self,
        wav_24k: &[f32],
        device: &Device,
    ) -> Result<Vec<[i64; CODEC_NUM_QUANTIZERS]>> {
        let (lat, num_frames) = self.forward_latent(wav_24k, device)?;

        let sem_res = self
            .sem_in_proj
            .forward(lat.clone())
            .swap_dims(1, 2)
            .reshape([num_frames, CODEC_CODEBOOK_DIM]);
        let (sem_idx, _) = self.sem_codebooks[0]
            .quantize_residual_async(&sem_res, device)
            .await?;

        let mut aco_res = self
            .aco_in_proj
            .forward(lat)
            .swap_dims(1, 2)
            .reshape([num_frames, CODEC_CODEBOOK_DIM]);
        let mut aco_indices: Vec<Vec<i64>> = Vec::with_capacity(self.aco_codebooks.len());
        for cb in &self.aco_codebooks {
            let (idx, q) = cb.quantize_residual_async(&aco_res, device).await?;
            aco_res = aco_res - q;
            aco_indices.push(idx);
        }

        let mut codes = Vec::with_capacity(num_frames);
        for t in 0..num_frames {
            let mut row = [0i64; CODEC_NUM_QUANTIZERS];
            row[0] = sem_idx[t];
            for (q_idx, list) in aco_indices.iter().enumerate() {
                row[q_idx + 1] = list[t];
            }
            codes.push(row);
        }
        Ok(codes)
    }
}

#[derive(Debug, Clone)]
struct DecoderTransformerLayer {
    input_layernorm: RmsNorm,
    qkv_proj: Linear,
    o_proj: Linear,
    self_attn_scale: LayerScale,
    post_attention_layernorm: RmsNorm,
    gate_up_proj: Linear,
    down_proj: Linear,
    mlp_scale: LayerScale,
}

impl DecoderTransformerLayer {
    fn load(ws: &mut dyn WeightSource, prefix: &str, device: &Device) -> Result<Self> {
        let qkv_dim = DEC_NUM_HEADS * DEC_HEAD_DIM; // 1024
        let q_prefix = format!("{prefix}.self_attn.q_proj");
        let k_prefix = format!("{prefix}.self_attn.k_proj");
        let v_prefix = format!("{prefix}.self_attn.v_proj");
        let gate_prefix = format!("{prefix}.mlp.gate_proj");
        let up_prefix = format!("{prefix}.mlp.up_proj");
        Ok(Self {
            input_layernorm: load_rms_norm(
                ws,
                &format!("{prefix}.input_layernorm"),
                CODEC_HIDDEN_DIM,
                DEC_NORM_EPS,
                device,
            )?,
            qkv_proj: load_fused_linear(
                ws,
                &[(&q_prefix, qkv_dim), (&k_prefix, qkv_dim), (&v_prefix, qkv_dim)],
                CODEC_HIDDEN_DIM,
                false,
                device,
            )?,
            o_proj: load_linear(
                ws,
                &format!("{prefix}.self_attn.o_proj"),
                qkv_dim,
                CODEC_HIDDEN_DIM,
                false,
                device,
            )?,
            self_attn_scale: LayerScale::load(
                ws,
                &format!("{prefix}.self_attn_layer_scale.scale"),
                CODEC_HIDDEN_DIM,
                device,
            )?,
            post_attention_layernorm: load_rms_norm(
                ws,
                &format!("{prefix}.post_attention_layernorm"),
                CODEC_HIDDEN_DIM,
                DEC_NORM_EPS,
                device,
            )?,
            gate_up_proj: load_fused_linear(
                ws,
                &[(&gate_prefix, DEC_MLP_DIM), (&up_prefix, DEC_MLP_DIM)],
                CODEC_HIDDEN_DIM,
                false,
                device,
            )?,
            down_proj: load_linear(
                ws,
                &format!("{prefix}.mlp.down_proj"),
                DEC_MLP_DIM,
                CODEC_HIDDEN_DIM,
                false,
                device,
            )?,
            mlp_scale: LayerScale::load(
                ws,
                &format!("{prefix}.mlp_layer_scale.scale"),
                CODEC_HIDDEN_DIM,
                device,
            )?,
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
        cos: &Tensor<4>,
        sin: &Tensor<4>,
        mask: Option<&Tensor<4, Bool>>,
    ) -> Tensor<3> {
        let [b, t, _] = x.dims();
        let qkv_dim = DEC_NUM_HEADS * DEC_HEAD_DIM;
        let h = self.input_layernorm.forward(x.clone());
        let qkv = self.qkv_proj.forward(h);
        let q = qkv
            .clone()
            .narrow(2, 0, qkv_dim)
            .reshape([b, t, DEC_NUM_HEADS, DEC_HEAD_DIM])
            .swap_dims(1, 2);
        let k = qkv
            .clone()
            .narrow(2, qkv_dim, qkv_dim)
            .reshape([b, t, DEC_NUM_HEADS, DEC_HEAD_DIM])
            .swap_dims(1, 2);
        let v = qkv
            .narrow(2, qkv_dim * 2, qkv_dim)
            .reshape([b, t, DEC_NUM_HEADS, DEC_HEAD_DIM])
            .swap_dims(1, 2);

        let (q, k) = RotaryEmbedding::apply_with_cos_sin(q, k, cos, sin);
        let scale = (DEC_HEAD_DIM as f32).powf(-0.5);
        let mut scores = q.matmul(k.swap_dims(2, 3)) * scale;
        if let Some(m) = mask {
            scores = scores.mask_fill(m.clone(), f32::NEG_INFINITY);
        }
        let probs = softmax(scores, 3);
        let attn = probs
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([b, t, DEC_NUM_HEADS * DEC_HEAD_DIM]);
        let x = x + self.self_attn_scale.forward(self.o_proj.forward(attn));

        let m = self.post_attention_layernorm.forward(x.clone());
        let gu = self.gate_up_proj.forward(m);
        let gate = gu.clone().narrow(2, 0, DEC_MLP_DIM);
        let up = gu.narrow(2, DEC_MLP_DIM, DEC_MLP_DIM);
        let m = self.down_proj.forward(silu(gate) * up);
        x + self.mlp_scale.forward(m)
    }
}

#[derive(Debug, Clone)]
struct ConvNeXtBlock {
    dwconv: CausalConv1d,
    norm: LayerNorm,
    pwconv1: Linear,
    pwconv2: Linear,
    gamma: Tensor<3>,
}

impl ConvNeXtBlock {
    fn load(ws: &mut dyn WeightSource, prefix: &str, dim: usize, device: &Device) -> Result<Self> {
        let dwconv = CausalConv1d::load(
            ws,
            &format!("{prefix}.dwconv.conv"),
            dim,
            dim,
            7,
            1,
            1,
            dim,
            true,
            PadMode::ConstantZero,
            device,
        )?;
        let norm = load_layer_norm(ws, &format!("{prefix}.norm"), dim, 1e-6, device)?;
        let pwconv1 = load_linear(ws, &format!("{prefix}.pwconv1"), dim, 4 * dim, true, device)?;
        let pwconv2 = load_linear(ws, &format!("{prefix}.pwconv2"), 4 * dim, dim, true, device)?;
        let gamma = ws
            .tensor_1d(&format!("{prefix}.gamma"), dim, device)?
            .reshape([1, 1, dim]);
        Ok(Self {
            dwconv,
            norm,
            pwconv1,
            pwconv2,
            gamma,
        })
    }

    fn max_buffer_bytes(&self) -> usize {
        self.dwconv
            .max_buffer_bytes()
            .max(linear_weight_bytes(&self.pwconv1))
            .max(linear_weight_bytes(&self.pwconv2))
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let h = self.dwconv.forward(x.clone()).swap_dims(1, 2);
        let h = self.norm.forward(h);
        let h = gelu(self.pwconv1.forward(h));
        let h = self.pwconv2.forward(h) * self.gamma.clone();
        x + h.swap_dims(1, 2)
    }
}

#[derive(Debug, Clone)]
struct DecoderResUnit {
    act1: SnakeBeta,
    conv1: CausalConv1d,
    act2: SnakeBeta,
    conv2: CausalConv1d,
}

impl DecoderResUnit {
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        dim: usize,
        dilation: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            act1: SnakeBeta::load(ws, &format!("{prefix}.act1"), dim, device)?,
            conv1: CausalConv1d::load(
                ws,
                &format!("{prefix}.conv1.conv"),
                dim,
                dim,
                7,
                1,
                dilation,
                1,
                true,
                PadMode::ConstantZero,
                device,
            )?,
            act2: SnakeBeta::load(ws, &format!("{prefix}.act2"), dim, device)?,
            conv2: CausalConv1d::load(
                ws,
                &format!("{prefix}.conv2.conv"),
                dim,
                dim,
                1,
                1,
                1,
                1,
                true,
                PadMode::ConstantZero,
                device,
            )?,
        })
    }

    fn max_buffer_bytes(&self) -> usize {
        self.conv1.max_buffer_bytes().max(self.conv2.max_buffer_bytes())
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let h = self.conv1.forward(self.act1.forward(x.clone()));
        let h = self.conv2.forward(self.act2.forward(h));
        x + h
    }
}

#[derive(Debug, Clone)]
struct DecoderUpsampleBlock {
    act: SnakeBeta,
    trans_conv: CausalTransConv1d,
    res_units: Vec<DecoderResUnit>,
}

impl DecoderUpsampleBlock {
    fn load(
        ws: &mut dyn WeightSource,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        rate: usize,
        device: &Device,
    ) -> Result<Self> {
        let act = SnakeBeta::load(ws, &format!("{prefix}.block.0"), in_dim, device)?;
        let trans_conv = CausalTransConv1d::load(
            ws,
            &format!("{prefix}.block.1.conv"),
            in_dim,
            out_dim,
            2 * rate,
            rate,
            true,
            device,
        )?;
        let dilations = [1usize, 3, 9];
        let mut res_units = Vec::with_capacity(dilations.len());
        for (i, &d) in dilations.iter().enumerate() {
            res_units.push(DecoderResUnit::load(
                ws,
                &format!("{prefix}.block.{}", i + 2),
                out_dim,
                d,
                device,
            )?);
        }
        Ok(Self {
            act,
            trans_conv,
            res_units,
        })
    }

    fn max_buffer_bytes(&self) -> usize {
        let mut m = self.trans_conv.max_buffer_bytes();
        for u in &self.res_units {
            m = m.max(u.max_buffer_bytes());
        }
        m
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let mut h = self.trans_conv.forward(self.act.forward(x));
        for u in &self.res_units {
            h = u.forward(h);
        }
        h
    }
}

#[derive(Debug, Clone)]
struct CodecDecoder {
    first_codebook: Vec<f32>,
    first_out_proj: CausalConv1d,
    rest_codebooks: Vec<Vec<f32>>,
    rest_out_proj: CausalConv1d,
    pre_conv: CausalConv1d,
    pre_input_proj: Linear,
    pre_transformer: Vec<DecoderTransformerLayer>,
    pre_norm: RmsNorm,
    pre_output_proj: Linear,
    rope: RotaryEmbedding,
    upsample: Vec<(CausalTransConv1d, ConvNeXtBlock)>,
    dec_init: CausalConv1d,
    dec_blocks: Vec<DecoderUpsampleBlock>,
    dec_final_act: SnakeBeta,
    dec_final_conv: CausalConv1d,
}

impl CodecDecoder {
    fn load_dec_codebook(ws: &mut dyn WeightSource, prefix: &str) -> Result<Vec<f32>> {
        let prenorm_key = format!("{prefix}.embed");
        if ws.contains(&prenorm_key) {
            return ws.host_f32_vec(&prenorm_key, &[CODEC_CODEBOOK_SIZE, CODEC_CODEBOOK_DIM]);
        }
        let sum_key = format!("{prefix}.embedding_sum");
        let usage_key = format!("{prefix}.cluster_usage");
        let sum = ws.host_f32_vec(&sum_key, &[CODEC_CODEBOOK_SIZE, CODEC_CODEBOOK_DIM])?;
        let usage = ws.host_f32_vec(&usage_key, &[CODEC_CODEBOOK_SIZE])?;
        let mut out = vec![0f32; CODEC_CODEBOOK_SIZE * CODEC_CODEBOOK_DIM];
        for (row, &u) in usage.iter().enumerate().take(CODEC_CODEBOOK_SIZE) {
            let denom = u.max(CODEC_EMA_EPS);
            let off = row * CODEC_CODEBOOK_DIM;
            for col in 0..CODEC_CODEBOOK_DIM {
                out[off + col] = sum[off + col] / denom;
            }
        }
        Ok(out)
    }

    fn load(ws: &mut dyn WeightSource, device: &Device) -> Result<Self> {
        let first_codebook = Self::load_dec_codebook(
            ws,
            "decoder.quantizer.rvq_first.vq.layers.0._codebook",
        )?;
        let first_out_proj = CausalConv1d::load(
            ws,
            "decoder.quantizer.rvq_first.output_proj",
            CODEC_CODEBOOK_DIM,
            CODEC_HIDDEN_DIM,
            1,
            1,
            1,
            1,
            false,
            PadMode::ConstantZero,
            device,
        )?;
        let mut rest_codebooks = Vec::with_capacity(CODEC_NUM_QUANTIZERS - 1);
        for i in 0..(CODEC_NUM_QUANTIZERS - 1) {
            rest_codebooks.push(Self::load_dec_codebook(
                ws,
                &format!("decoder.quantizer.rvq_rest.vq.layers.{i}._codebook"),
            )?);
        }
        let rest_out_proj = CausalConv1d::load(
            ws,
            "decoder.quantizer.rvq_rest.output_proj",
            CODEC_CODEBOOK_DIM,
            CODEC_HIDDEN_DIM,
            1,
            1,
            1,
            1,
            false,
            PadMode::ConstantZero,
            device,
        )?;
        let pre_conv = CausalConv1d::load(
            ws,
            "decoder.pre_conv.conv",
            CODEC_HIDDEN_DIM,
            DEC_LATENT_DIM,
            3,
            1,
            1,
            1,
            true,
            PadMode::ConstantZero,
            device,
        )?;
        let pre_input_proj = load_linear(
            ws,
            "decoder.pre_transformer.input_proj",
            DEC_LATENT_DIM,
            CODEC_HIDDEN_DIM,
            true,
            device,
        )?;
        let mut pre_transformer = Vec::with_capacity(DEC_NUM_LAYERS);
        for i in 0..DEC_NUM_LAYERS {
            pre_transformer.push(DecoderTransformerLayer::load(
                ws,
                &format!("decoder.pre_transformer.layers.{i}"),
                device,
            )?);
        }
        let pre_norm = load_rms_norm(
            ws,
            "decoder.pre_transformer.norm",
            CODEC_HIDDEN_DIM,
            DEC_NORM_EPS,
            device,
        )?;
        let pre_output_proj = load_linear(
            ws,
            "decoder.pre_transformer.output_proj",
            CODEC_HIDDEN_DIM,
            DEC_LATENT_DIM,
            true,
            device,
        )?;

        let mut upsample = Vec::with_capacity(2);
        for stage in 0..2 {
            let tconv = CausalTransConv1d::load(
                ws,
                &format!("decoder.upsample.{stage}.0.conv"),
                DEC_LATENT_DIM,
                DEC_LATENT_DIM,
                2,
                2,
                true,
                device,
            )?;
            let cnext = ConvNeXtBlock::load(
                ws,
                &format!("decoder.upsample.{stage}.1"),
                DEC_LATENT_DIM,
                device,
            )?;
            upsample.push((tconv, cnext));
        }

        let dec_init = CausalConv1d::load(
            ws,
            "decoder.decoder.0.conv",
            DEC_LATENT_DIM,
            1536,
            7,
            1,
            1,
            1,
            true,
            PadMode::ConstantZero,
            device,
        )?;
        let block_specs = [
            (1usize, 1536usize, 768usize, 8usize),
            (2, 768, 384, 5),
            (3, 384, 192, 4),
            (4, 192, 96, 3),
        ];
        let mut dec_blocks = Vec::with_capacity(block_specs.len());
        for (idx, in_d, out_d, rate) in block_specs {
            dec_blocks.push(DecoderUpsampleBlock::load(
                ws,
                &format!("decoder.decoder.{idx}"),
                in_d,
                out_d,
                rate,
                device,
            )?);
        }
        let dec_final_act = SnakeBeta::load(ws, "decoder.decoder.5", 96, device)?;
        let dec_final_conv = CausalConv1d::load(
            ws,
            "decoder.decoder.6.conv",
            96,
            1,
            7,
            1,
            1,
            1,
            true,
            PadMode::ConstantZero,
            device,
        )?;

        Ok(Self {
            first_codebook,
            first_out_proj,
            rest_codebooks,
            rest_out_proj,
            pre_conv,
            pre_input_proj,
            pre_transformer,
            pre_norm,
            pre_output_proj,
            rope: RotaryEmbedding::standard_cached(
                DEC_HEAD_DIM,
                DEC_ROPE_THETA,
                DEFAULT_ROPE_CACHE_LEN,
                device,
            ),
            upsample,
            dec_init,
            dec_blocks,
            dec_final_act,
            dec_final_conv,
        })
    }

    fn max_buffer_bytes(&self) -> usize {
        let mut m = self
            .first_out_proj
            .max_buffer_bytes()
            .max(self.rest_out_proj.max_buffer_bytes())
            .max(self.pre_conv.max_buffer_bytes())
            .max(linear_weight_bytes(&self.pre_input_proj))
            .max(linear_weight_bytes(&self.pre_output_proj))
            .max(self.dec_init.max_buffer_bytes())
            .max(self.dec_final_conv.max_buffer_bytes());
        for l in &self.pre_transformer {
            m = m.max(l.max_buffer_bytes());
        }
        for (tc, cn) in &self.upsample {
            m = m.max(tc.max_buffer_bytes()).max(cn.max_buffer_bytes());
        }
        for b in &self.dec_blocks {
            m = m.max(b.max_buffer_bytes());
        }
        m
    }

    fn dequantize(&self, codes: &[[i64; CODEC_NUM_QUANTIZERS]], device: &Device) -> Tensor<3> {
        let t = codes.len();
        let mut first_buf = vec![0f32; CODEC_CODEBOOK_DIM * t];
        let mut rest_buf = vec![0f32; CODEC_CODEBOOK_DIM * t];

        for (ti, frame) in codes.iter().enumerate() {
            let c0 = frame[0].clamp(0, (CODEC_CODEBOOK_SIZE - 1) as i64) as usize;
            let row0 = &self.first_codebook[c0 * CODEC_CODEBOOK_DIM..(c0 + 1) * CODEC_CODEBOOK_DIM];
            for (d, &v) in row0.iter().enumerate() {
                first_buf[d * t + ti] = v;
            }
            for (q_idx, cb) in self.rest_codebooks.iter().enumerate() {
                let cq = frame[q_idx + 1].clamp(0, (CODEC_CODEBOOK_SIZE - 1) as i64) as usize;
                let row = &cb[cq * CODEC_CODEBOOK_DIM..(cq + 1) * CODEC_CODEBOOK_DIM];
                for (d, &v) in row.iter().enumerate() {
                    rest_buf[d * t + ti] += v;
                }
            }
        }

        let first_t =
            Tensor::from_data(TensorData::new(first_buf, [1, CODEC_CODEBOOK_DIM, t]), device);
        let rest_t =
            Tensor::from_data(TensorData::new(rest_buf, [1, CODEC_CODEBOOK_DIM, t]), device);
        self.first_out_proj.forward(first_t) + self.rest_out_proj.forward(rest_t)
    }

    fn forward_decode_tensor(&self, quant: Tensor<3>, device: &Device) -> Tensor<3> {
        let mut h = self.pre_conv.forward(quant);
        let mut seq = self.pre_input_proj.forward(h.swap_dims(1, 2));
        let t_dec = seq.dims()[1];
        let (cos, sin) = self.rope.cos_sin(0, t_dec, device);
        let mask = if t_dec > 1 {
            Some(causal_attn_mask(
                t_dec,
                t_dec,
                Some(DEC_SLIDING_WINDOW),
                device,
            ))
        } else {
            None
        };
        for layer in &self.pre_transformer {
            seq = layer.forward(seq, &cos, &sin, mask.as_ref());
        }
        drop(cos);
        drop(sin);
        drop(mask);
        h = self
            .pre_output_proj
            .forward(self.pre_norm.forward(seq))
            .swap_dims(1, 2);

        for (tconv, cnext) in &self.upsample {
            h = cnext.forward(tconv.forward(h));
        }
        h = self.dec_init.forward(h);
        for blk in &self.dec_blocks {
            h = blk.forward(h);
        }
        self.dec_final_conv.forward(self.dec_final_act.forward(h))
    }

    fn decode_segment(
        &self,
        codes: &[[i64; CODEC_NUM_QUANTIZERS]],
        device: &Device,
        capture_quant: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let quant = self.dequantize(codes, device);
        let quant_vec = if capture_quant {
            quant
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("quant readout: {e:?}")))?
        } else {
            Vec::new()
        };
        let h = self.forward_decode_tensor(quant, device);
        let wav = h
            .clamp(-1.0, 1.0)
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| VoiceError::Safetensors(format!("wav readout: {e:?}")))?;
        Ok((wav, quant_vec))
    }

    async fn decode_segment_async(
        &self,
        codes: &[[i64; CODEC_NUM_QUANTIZERS]],
        device: &Device,
    ) -> Result<Vec<f32>> {
        let quant = self.dequantize(codes, device);
        let h = self.forward_decode_tensor(quant, device);
        h.clamp(-1.0, 1.0)
            .into_data_async()
            .await
            .map_err(|e| VoiceError::Safetensors(format!("wav readout: {e:?}")))?
            .try_to_vec::<f32>()
            .map_err(|e| VoiceError::Safetensors(format!("wav readout vec: {e:?}")))
    }
}

/// Incremental one-shard-at-a-time loader for chunked shared 12Hz codec packages.
pub struct CodecPackageLoader {
    acc: PackageTensorAccumulator,
    device: Device,
}

impl CodecPackageLoader {
    pub fn new(manifest: PackageManifest, device: &Device) -> Result<Self> {
        let acc = PackageTensorAccumulator::new(manifest, device.clone())?;
        Ok(Self {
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

    pub fn finish(mut self) -> Result<Codec12Hz> {
        self.acc.ensure_complete()?;
        Codec12Hz::from_weight_source(&mut self.acc, self.device)
    }
}

/// Decoupled, model-agnostic Qwen3 12Hz audio tokenizer (`encoder` + causal `decoder`).
#[derive(Debug, Clone)]
pub struct Codec12Hz {
    encoder: CodecEncoder,
    decoder: CodecDecoder,
    package_dtype: String,
    max_tensor_buffer_bytes: usize,
    device: Device,
}

impl Codec12Hz {
    fn from_weight_source(ws: &mut dyn WeightSource, device: Device) -> Result<Self> {
        let encoder = CodecEncoder::load(ws, &device)?;
        let decoder = CodecDecoder::load(ws, &device)?;
        let max_tensor_buffer_bytes = encoder.max_buffer_bytes().max(decoder.max_buffer_bytes());
        let package_dtype = ws.dtype_label().to_string();
        Ok(Self {
            encoder,
            decoder,
            package_dtype,
            max_tensor_buffer_bytes,
            device,
        })
    }

    /// Load from either a chunked `manifest.json` package (`shared-codec-12hz` or
    /// `voice-clone-bundle`) or raw/pre-normalized `model.safetensors`.
    pub fn load(codec_dir: &Path, device: &Device) -> Result<Self> {
        if codec_dir.is_file() {
            let bytes = read_file_bytes(codec_dir)?;
            let mut ws = StWeightSource::from_bytes(&bytes)?;
            return Self::from_weight_source(&mut ws, device.clone());
        }
        let resolved_dir = resolve_package_dir(codec_dir, "codec")?;
        let manifest_path = resolved_dir.join("manifest.json");
        if manifest_path.exists() {
            let manifest = load_package_manifest(&manifest_path)?;
            let mut loader = CodecPackageLoader::new(manifest, device)?;
            stream_package_shards_from_dir(&resolved_dir, &mut loader.acc)?;
            return loader.finish();
        }
        let bytes = read_file_bytes(&resolved_dir.join("model.safetensors"))?;
        let mut ws = StWeightSource::from_bytes(&bytes)?;
        Self::from_weight_source(&mut ws, device.clone())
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

    /// Encode mono 24 kHz audio into 12.5 Hz 16-codebook tokens.
    pub fn encode(&self, wav_24k: &[f32]) -> Result<Vec<[i64; CODEC_NUM_QUANTIZERS]>> {
        Ok(self.encoder.encode(wav_24k, &self.device, false)?.codes)
    }

    /// Encode mono 24 kHz audio asynchronously (safe for browser WebGPU where sync readback panics).
    pub async fn encode_async(&self, wav_24k: &[f32]) -> Result<Vec<[i64; CODEC_NUM_QUANTIZERS]>> {
        self.encoder.encode_async(wav_24k, &self.device).await
    }

    /// Encode mono 24 kHz audio and return both tokens and pre-quantizer latent `[1, 512, T]`.
    pub fn encode_with_latent(&self, wav_24k: &[f32]) -> Result<EncodeOutput> {
        self.encoder.encode(wav_24k, &self.device, true)
    }

    /// Decode 16-codebook tokens (`[T][16]`) to mono 24 kHz audio using chunked causal context.
    pub fn decode(&self, codes: &[[i64; CODEC_NUM_QUANTIZERS]]) -> Result<Vec<f32>> {
        Ok(self.decode_with_latent(codes, false)?.waveform)
    }

    /// Decode 16-codebook tokens asynchronously (safe for browser WebGPU where sync readback panics).
    pub async fn decode_async(&self, codes: &[[i64; CODEC_NUM_QUANTIZERS]]) -> Result<Vec<f32>> {
        if codes.is_empty() {
            return Err(VoiceError::Audio(
                "cannot decode empty code sequence".to_string(),
            ));
        }
        let num_frames = codes.len();
        let target_samples = num_frames * CODEC_HOP_LENGTH;
        let chunk_size = 300usize;
        let left_context = 25usize;
        let mut waveform = Vec::with_capacity(target_samples);
        let mut start = 0usize;
        while start < num_frames {
            let end = (start + chunk_size).min(num_frames);
            let ctx = if start > left_context {
                left_context
            } else {
                start
            };
            let chunk_wav = self
                .decoder
                .decode_segment_async(&codes[start - ctx..end], &self.device)
                .await?;
            let skip = ctx * CODEC_HOP_LENGTH;
            if skip < chunk_wav.len() {
                waveform.extend_from_slice(&chunk_wav[skip..]);
            }
            start = end;
        }
        if waveform.len() > target_samples {
            waveform.truncate(target_samples);
        }
        Ok(waveform)
    }

    /// Decode 16-codebook tokens using chunked causal decoding (`chunk_size = 300`, `left_context = 25`).
    pub fn decode_with_latent(
        &self,
        codes: &[[i64; CODEC_NUM_QUANTIZERS]],
        capture_quant: bool,
    ) -> Result<DecodeOutput> {
        if codes.is_empty() {
            return Err(VoiceError::Audio(
                "cannot decode empty code sequence".to_string(),
            ));
        }
        let num_frames = codes.len();
        let target_samples = num_frames * CODEC_HOP_LENGTH;
        let quantizer_decoded = if capture_quant {
            let quant = self.decoder.dequantize(codes, &self.device);
            quant
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| VoiceError::Safetensors(format!("quant readout: {e:?}")))?
        } else {
            Vec::new()
        };

        let chunk_size = 300usize;
        let left_context = 25usize;
        let mut waveform = Vec::with_capacity(target_samples);
        let mut start = 0usize;
        while start < num_frames {
            let end = (start + chunk_size).min(num_frames);
            let ctx = if start > left_context {
                left_context
            } else {
                start
            };
            let (chunk_wav, _) =
                self.decoder
                    .decode_segment(&codes[start - ctx..end], &self.device, false)?;
            let skip = ctx * CODEC_HOP_LENGTH;
            if skip < chunk_wav.len() {
                waveform.extend_from_slice(&chunk_wav[skip..]);
            }
            start = end;
        }
        if waveform.len() > target_samples {
            waveform.truncate(target_samples);
        }
        Ok(DecodeOutput {
            waveform,
            quantizer_decoded,
            num_frames,
        })
    }
}
