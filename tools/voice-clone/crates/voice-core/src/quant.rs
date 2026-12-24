//! Pure-Rust deterministic quantization (`f16`, `q8`, `q4`) and host-sharded
//! compressed embedding tables compatible with both native CPU/`wgpu` and
//! `wasm32-unknown-unknown` CPU/WebGPU targets.

use std::fmt;
use std::str::FromStr;

use burn::tensor::{Device, Tensor, TensorData};
use half::{bf16, f16};
use safetensors::tensor::Dtype;
use serde::{Deserialize, Serialize};

use crate::error::{Result, VoiceError};

/// Default block size (elements per `f16` scale factor) for `q8` and `q4` weights.
pub const DEFAULT_QUANT_GROUP_SIZE: usize = 32;

/// Number of rows per host-side embedding shard (`8192 * 512 * 4 = 16 MiB` max in F32).
pub const EMBED_PART_ROWS: usize = 8_192;

/// Hard maximum FP32 byte size per host-side embedding shard part (`16 MiB`).
pub const MAX_EMBED_PART_F32_BYTES: usize = 16 * 1024 * 1024;

/// Dynamic row count per host-side embedding part keeping each FP32 slice `<= 16 MiB`
/// (`8_192` rows for M5 `dim=512`; `2_048` rows for Qwen3 `dim=2048`).
pub const fn embed_part_rows_for_dim(dim: usize) -> usize {
    if dim == 0 {
        return EMBED_PART_ROWS;
    }
    let rows = MAX_EMBED_PART_F32_BYTES / (dim * 4);
    if rows == 0 {
        1
    } else {
        rows
    }
}

/// Tensors with fewer elements than this threshold stay in `f32` under `q8`/`q4` policies.
pub const SMALL_TENSOR_F32_THRESHOLD: usize = 32_768;

/// Stored tensor element format inside chunked packages and host embedding tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WeightFormat {
    F32,
    F16,
    Bf16,
    Q8,
    Q4,
}

impl WeightFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
        }
    }

    pub fn uses_groups(self) -> bool {
        matches!(self, Self::Q8 | Self::Q4)
    }

    /// Exact encoded byte length for `numel` elements.
    pub fn encoded_bytes(self, numel: usize, group_size: usize) -> usize {
        match self {
            Self::F32 => numel * 4,
            Self::F16 | Self::Bf16 => numel * 2,
            Self::Q8 => {
                debug_assert!(group_size > 0);
                let num_groups = numel.div_ceil(group_size);
                num_groups * 2 + numel
            }
            Self::Q4 => {
                debug_assert!(group_size > 0);
                let num_groups = numel.div_ceil(group_size);
                num_groups * 4 + numel.div_ceil(2)
            }
        }
    }

    /// Effective bits per parameter excluding negligible metadata.
    pub fn nominal_bits(self) -> f32 {
        match self {
            Self::F32 => 32.0,
            Self::F16 | Self::Bf16 => 16.0,
            Self::Q8 => 8.0,
            Self::Q4 => 4.0,
        }
    }
}

impl fmt::Display for WeightFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for WeightFormat {
    type Err = VoiceError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Ok(Self::F32),
            "f16" | "fp16" => Ok(Self::F16),
            "bf16" => Ok(Self::Bf16),
            "q8" | "int8" => Ok(Self::Q8),
            "q4" | "int4" => Ok(Self::Q4),
            other => Err(VoiceError::InvalidArgument(format!(
                "unsupported weight format `{other}` (expected f32|f16|q8|q4)"
            ))),
        }
    }
}

/// Summary of tensor and element counts per stored precision, serialized into package manifests.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FormatCounts {
    pub tensors: usize,
    pub elements: usize,
    pub stored_bytes: u64,
}

/// Explicit precision policy recorded in every exported package `manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrecisionPolicyDoc {
    pub target_dtype: String,
    pub group_size: usize,
    pub q8_scheme: String,
    pub q4_scheme: String,
    pub runtime_compute_dtype: String,
    pub host_embedding_rows_per_part: usize,
    pub max_single_tensor_f32_bytes: usize,
    pub rules: Vec<String>,
    pub counts_by_format: std::collections::BTreeMap<String, FormatCounts>,
}

/// Deterministic mixed-precision selector balancing footprint and speech fidelity.
pub struct PrecisionPolicy;

impl PrecisionPolicy {
    /// Returns true if `name` is a sensitive layer kept at `Q8` inside `Q4` packages.
    pub fn is_q4_sensitive_layer(name: &str) -> bool {
        // GPT-SoVITS v2ProPlus explicit mixed-precision policy (checked before generic rules).
        // 1D tensors and small tensors (numel < SMALL_TENSOR_F32_THRESHOLD) stay F32.
        if name.starts_with("cnhubert.") {
            return name.starts_with("cnhubert.feature_extractor.")
                || name.starts_with("cnhubert.feature_projection.")
                || (name.starts_with("cnhubert.encoder.layers.")
                    && name.contains(".attention.")
                    && name.ends_with(".weight"));
        }
        if name.starts_with("sv.") {
            return name.starts_with("sv.layer1.")
                || name.starts_with("sv.fuse34.")
                || name.contains(".fuse_models.");
        }
        if name.starts_with("t2s.") {
            return name == "t2s.ar_predict_layer.weight"
                || name.starts_with("t2s.ar_text_embedding.")
                || name.starts_with("t2s.ar_audio_embedding.")
                || (name.starts_with("t2s.h.layers.")
                    && name.contains(".self_attn.")
                    && name.contains("weight"));
        }
        if name.starts_with("sovits.") {
            if name.starts_with("sovits.sv_emb.weight.part")
                || (name.starts_with("sovits.flow.flows.") && name.ends_with(".enc.cond_layer.weight"))
                || name.starts_with("sovits.dec.resblocks.0.")
                || name.starts_with("sovits.dec.resblocks.1.")
                || name.starts_with("sovits.dec.resblocks.2.")
            {
                return false;
            }
            return true;
        }
        // Qwen3-TTS explicit mixed-precision policy (checked before generic `.self_attn.`).
        if name.starts_with("speaker_encoder.") {
            return name.ends_with(".weight");
        }
        if name.starts_with("talker.") {
            if name == "talker.codec_head.weight"
                || name == "talker.model.codec_embedding.weight"
                || (name.starts_with("talker.text_projection.") && name.ends_with(".weight"))
                || name == "talker.code_predictor.small_to_mtp_projection.weight"
                || (name.starts_with("talker.code_predictor.lm_head.") && name.ends_with(".weight"))
                || (name.starts_with("talker.code_predictor.model.codec_embedding.")
                    && name.ends_with(".weight"))
                || (name.starts_with("talker.code_predictor.model.layers.")
                    && name.contains(".self_attn.")
                    && name.ends_with(".weight"))
                || (name.starts_with("talker.model.layers.")
                    && (name.ends_with(".self_attn.k_proj.weight")
                        || name.ends_with(".self_attn.v_proj.weight")))
            {
                return true;
            }
            return false;
        }
        // LM heads, audio embeddings, all 15 depth heads, and the 5-layer depth/MTP
        // decoder that govern codebook0/EOS and residual acoustic codebooks c1..c15.
        if name == "codebook0_head.weight"
            || name == "projection.weight"
            || name == "audio_embeddings.weight"
            || name.starts_with("audio_head.")
            || (name.starts_with("decoder.layers.") && name.ends_with(".weight"))
        {
            return true;
        }
        // Attention projections across LM backbone/decoder and codec transformers.
        if name.contains(".self_attn.") && name.ends_with(".weight") {
            return true;
        }
        // Codec RVQ codebooks and 1x1 quantizer/transformer bottleneck projections.
        if name.ends_with(".embed")
            || name.contains(".input_proj.weight")
            || name.contains(".output_proj.weight")
            || name.starts_with("decoder.pre_conv.conv.weight")
            || name == "encoder.downsample.conv.weight"
        {
            return true;
        }
        // Codec vocoder pre-transformer, 2x upsample transposed convs, vocoder entry
        // and SnakeBeta residual blocks, final vocoder stages, and encoder conv stack
        // (except large layers.12).
        if (name.starts_with("decoder.pre_transformer.layers.") && name.ends_with(".weight"))
            || (name.starts_with("decoder.upsample.") && name.ends_with(".0.conv.weight"))
            || (name.starts_with("decoder.decoder.0.") && name.ends_with(".weight"))
            || ((name.starts_with("decoder.decoder.1.block.2.")
                || name.starts_with("decoder.decoder.1.block.3.")
                || name.starts_with("decoder.decoder.1.block.4."))
                && name.ends_with(".weight"))
            || ((name.starts_with("decoder.decoder.2.")
                || name.starts_with("decoder.decoder.3.")
                || name.starts_with("decoder.decoder.4."))
                && name.ends_with(".weight"))
            || (name.starts_with("encoder.encoder.layers.")
                && !name.starts_with("encoder.encoder.layers.12.")
                && name.ends_with(".weight"))
        {
            return true;
        }
        false
    }

    /// Select the serialized [`WeightFormat`] for a tensor under `package_dtype`.
    pub fn select_tensor_format(
        package_dtype: WeightFormat,
        name: &str,
        shape: &[usize],
    ) -> WeightFormat {
        let numel: usize = shape.iter().copied().product::<usize>().max(1);
        match package_dtype {
            WeightFormat::F32 => WeightFormat::F32,
            WeightFormat::Bf16 => {
                if shape.len() <= 1 {
                    WeightFormat::F32
                } else {
                    WeightFormat::Bf16
                }
            }
            WeightFormat::F16 => {
                if shape.len() <= 1 {
                    WeightFormat::F32
                } else {
                    WeightFormat::F16
                }
            }
            WeightFormat::Q8 => {
                if shape.len() <= 1 || numel < SMALL_TENSOR_F32_THRESHOLD {
                    WeightFormat::F32
                } else {
                    WeightFormat::Q8
                }
            }
            WeightFormat::Q4 => {
                if shape.len() <= 1 || numel < SMALL_TENSOR_F32_THRESHOLD {
                    WeightFormat::F32
                } else if Self::is_q4_sensitive_layer(name) {
                    WeightFormat::Q8
                } else {
                    WeightFormat::Q4
                }
            }
        }
    }

    /// Build a human- and machine-readable policy document for `manifest.json`.
    pub fn describe(
        target_dtype: WeightFormat,
        group_size: usize,
        max_single_tensor_f32_bytes: usize,
    ) -> PrecisionPolicyDoc {
        let rules = match target_dtype {
            WeightFormat::F32 => vec!["All tensors stored in little-endian IEEE FP32.".to_string()],
            WeightFormat::F16 => vec![
                "1D tensors (norms, biases, SnakeBeta alpha/beta, LayerScale, ConvNeXt gamma) kept in F32."
                    .to_string(),
                "Rank >= 2 tensors (weights, embeddings, codebooks) stored in IEEE F16."
                    .to_string(),
            ],
            WeightFormat::Bf16 => vec![
                "1D tensors kept in F32; rank >= 2 tensors stored in BF16.".to_string(),
            ],
            WeightFormat::Q8 => vec![
                format!(
                    "1D tensors and small tensors (numel < {SMALL_TENSOR_F32_THRESHOLD}) kept in F32 (norms, biases, SnakeBeta, LayerScale, edge/depthwise convs)."
                ),
                format!(
                    "All remaining rank >= 2 tensors quantized to symmetric group-{group_size} Q8 (f16 scale + i8)."
                ),
            ],
            WeightFormat::Q4 => vec![
                format!(
                    "1D tensors and small tensors (numel < {SMALL_TENSOR_F32_THRESHOLD}) kept in F32 (norms, biases, SnakeBeta, LayerScale, edge/depthwise convs)."
                ),
                format!(
                    "Sensitive layers kept in group-{group_size} Q8: LM codebook0_head/projection/audio_embeddings/audio_head.*/decoder.layers.*, all *.self_attn.*.weight, codec RVQ codebooks (*.embed), quantizer/pre_transformer input_proj & output_proj, decoder.pre_conv, decoder.pre_transformer.layers.*, decoder.upsample.*.0.conv, decoder.decoder.0.*, decoder.decoder.1.block.2/3/4.*, decoder.decoder.2/3/4.*, encoder.downsample, and encoder.encoder.layers.* (except layers.12)."
                ),
                format!(
                    "Bulk layers quantized to group-{group_size} Affine-MSE Q4 (f16 scale + f16 min + unsigned 0..=15 packed nibbles): text_embeddings (host-sharded), LM backbone MLP layers, codec encoder_transformer MLPs, encoder.encoder.layers.12, decoder.upsample.*.1.pwconv*, and decoder.decoder.1.block.1 transposed conv weights."
                ),
            ],
        };
        PrecisionPolicyDoc {
            target_dtype: target_dtype.as_str().to_string(),
            group_size: if target_dtype.uses_groups() {
                group_size
            } else {
                0
            },
            q8_scheme: "symmetric per-group i8 (-127..=127) with IEEE f16 scale".to_string(),
            q4_scheme: "zero-point-aligned affine-MSE per-group u4 (0..=15, two nibbles/byte low-first) with interleaved IEEE f16 scale + f16 min".to_string(),
            runtime_compute_dtype: "f32 (zero optional shader-f16/shader-i8 WebGPU feature requirements)".to_string(),
            host_embedding_rows_per_part: EMBED_PART_ROWS,
            max_single_tensor_f32_bytes,
            rules,
            counts_by_format: std::collections::BTreeMap::new(),
        }
    }

    /// Build a package-aware precision policy document while keeping `shared-codec-12hz`
    /// and `M5-TTS` manifests byte-for-byte identical to [`Self::describe`].
    pub fn describe_for_package(
        package_kind: &str,
        target_dtype: WeightFormat,
        group_size: usize,
        max_single_tensor_f32_bytes: usize,
    ) -> PrecisionPolicyDoc {
        let mut doc = Self::describe(target_dtype, group_size, max_single_tensor_f32_bytes);
        if package_kind == "qwen3-tts-lm" || package_kind == "qwen3-voice-clone-bundle" {
            doc.host_embedding_rows_per_part = embed_part_rows_for_dim(2_048);
            if target_dtype == WeightFormat::Q4 {
                doc.rules = vec![
                    format!(
                        "1D tensors and small tensors (numel < {SMALL_TENSOR_F32_THRESHOLD}) kept in F32 (RMSNorm/LayerNorm, q_norm/k_norm, biases, Res2Net 64x64x3 convs, SnakeBeta, LayerScale, edge/depthwise convs)."
                    ),
                    format!(
                        "Sensitive Qwen3 layers kept in group-{group_size} Q8: speaker_encoder.* weights (ECAPA-TDNN), talker.text_projection.*, talker.codec_head, talker.model.codec_embedding (host-sharded), talker.code_predictor.small_to_mtp_projection, talker.code_predictor.lm_head.*, talker.code_predictor.model.codec_embedding.* (host-sharded), talker.code_predictor.model.layers.*.self_attn.*, talker.model.layers.*.self_attn.{{k_proj,v_proj}}, plus shared 12Hz codec sensitive layers (RVQ codebooks, input_proj/output_proj, pre_conv, pre_transformer, upsample.*.0, decoder.decoder.0/2/3/4, decoder.decoder.1.block.2/3/4, encoder.downsample, encoder.encoder.layers.* except layers.12)."
                    ),
                    format!(
                        "Bulk Qwen3 layers quantized to group-{group_size} Affine-MSE Q4 (f16 scale + f16 min + unsigned 0..=15 packed nibbles): talker.model.text_embedding (host-sharded in 2,048-row parts), talker.model.layers.*.mlp.{{gate_proj,up_proj,down_proj}}, talker.model.layers.*.self_attn.{{q_proj,o_proj}}, talker.code_predictor.model.layers.*.mlp.{{gate_proj,up_proj,down_proj}}, plus shared 12Hz codec bulk layers (encoder_transformer MLPs, encoder.encoder.layers.12, decoder.upsample.*.1.pwconv*, decoder.decoder.1.block.1)."
                    ),
                ];
            }
        } else if package_kind == "gpt-sovits-v2proplus" {
            doc.host_embedding_rows_per_part = 0;
            if target_dtype == WeightFormat::Q4 {
                doc.rules = vec![
                    format!(
                        "1D tensors and small tensors (numel < {SMALL_TENSOR_F32_THRESHOLD}) kept in F32 (norms, biases, t2s.bert_proj.bias, positional alphas, PReLU)."
                    ),
                    format!(
                        "Sensitive GPT-SoVITS v2ProPlus layers kept in group-{group_size} Q8: cnhubert.feature_extractor.*, cnhubert.feature_projection.*, cnhubert.encoder.layers.*.attention.*.weight, sv.layer1.*, sv.fuse34.*, sv.*.fuse_models.*, t2s.ar_predict_layer.weight, t2s.ar_text_embedding.*, t2s.ar_audio_embedding.*, t2s.h.layers.*.self_attn.*weight*, and all sovits.* except bulk sv_emb/flow cond_layer/low-rate dec.resblocks.0..2 (preserving ssl_proj, RVQ codebook, ref_enc, ge_to512, enc_p/MRTE, flow WaveNet layers, dec.conv_pre/cond/ups.0..4/resblocks.3..14/conv_post at Q8)."
                    ),
                    format!(
                        "Bulk layers quantized to group-{group_size} Affine-MSE Q4 (f16 scale + f16 min + unsigned 0..=15 packed nibbles): cnhubert.encoder.layers.*.feed_forward.*, cnhubert.encoder.pos_conv_embed.conv.weight, sv.layer2.*, sv.layer3.*, sv.layer3_ds.weight.part{{0..3}}, sv.layer4.*, t2s.h.layers.*.{{linear1,linear2}}.weight, sovits.sv_emb.weight.part{{0..3}}, sovits.flow.flows.*.enc.cond_layer.weight, and sovits.dec.resblocks.{{0..2}}.*."
                    ),
                ];
            }
        }
        doc
    }
}

/// Encode `f32` values into the compact byte layout specified by `format`.
pub fn encode_tensor(values: &[f32], format: WeightFormat, group_size: usize) -> Result<Vec<u8>> {
    if format.uses_groups() && group_size == 0 {
        return Err(VoiceError::InvalidArgument(
            "quantization group_size must be > 0".to_string(),
        ));
    }
    match format {
        WeightFormat::F32 => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        WeightFormat::F16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        WeightFormat::Bf16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        WeightFormat::Q8 => Ok(quantize_q8(values, group_size)),
        WeightFormat::Q4 => Ok(quantize_q4(values, group_size)),
    }
}

/// Decode `data` encoded as `format` into `numel` IEEE `f32` values.
pub fn decode_tensor(
    data: &[u8],
    format: WeightFormat,
    numel: usize,
    group_size: usize,
) -> Result<Vec<f32>> {
    if format.uses_groups() && group_size == 0 {
        return Err(VoiceError::InvalidArgument(
            "quantization group_size must be > 0".to_string(),
        ));
    }
    let expected = format.encoded_bytes(numel, group_size);
    if data.len() != expected {
        return Err(VoiceError::Safetensors(format!(
            "encoded byte length mismatch for {format} (numel={numel}, group={group_size}): expected {expected}, got {}",
            data.len()
        )));
    }
    match format {
        WeightFormat::F32 => Ok(data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()),
        WeightFormat::F16 => Ok(data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16::from_le_bytes(*b).to_f32())
            .collect()),
        WeightFormat::Bf16 => Ok(data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16::from_le_bytes(*b).to_f32())
            .collect()),
        WeightFormat::Q8 => Ok(dequantize_q8(data, numel, group_size)),
        WeightFormat::Q4 => Ok(dequantize_q4(data, numel, group_size)),
    }
}

/// Decode a raw safetensors byte slice directly to `Vec<f32>` without loading the full archive.
pub fn decode_safetensors_slice_to_f32(dtype: Dtype, data: &[u8], name: &str) -> Result<Vec<f32>> {
    match dtype {
        Dtype::F32 => Ok(data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()),
        Dtype::BF16 => Ok(data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16::from_le_bytes(*b).to_f32())
            .collect()),
        Dtype::F16 => Ok(data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16::from_le_bytes(*b).to_f32())
            .collect()),
        Dtype::F64 => Ok(data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b) as f32)
            .collect()),
        other => Err(VoiceError::UnsupportedDtype {
            name: name.to_string(),
            dtype: format!("{other:?}"),
        }),
    }
}

/// Symmetric per-group Q8: `[num_groups * 2B f16 scales][numel * 1B i8 quants]`.
pub fn quantize_q8(values: &[f32], group_size: usize) -> Vec<u8> {
    let numel = values.len();
    let num_groups = numel.div_ceil(group_size);
    let scales_bytes = num_groups * 2;
    let mut out = vec![0u8; scales_bytes + numel];
    let (scales_buf, quants_buf) = out.split_at_mut(scales_bytes);

    for (g, chunk) in values.chunks(group_size).enumerate() {
        let max_abs = chunk
            .iter()
            .fold(0.0f32, |acc, &v| if v.is_finite() { acc.max(v.abs()) } else { acc });
        let scale_f16 = f16::from_f32(max_abs / 127.0);
        scales_buf[g * 2..g * 2 + 2].copy_from_slice(&scale_f16.to_le_bytes());
        let s = scale_f16.to_f32();
        let inv_s = if s > 0.0 && s.is_finite() { 1.0 / s } else { 0.0 };
        let q_dst = &mut quants_buf[g * group_size..g * group_size + chunk.len()];
        for (&v, slot) in chunk.iter().zip(q_dst.iter_mut()) {
            let q = if inv_s > 0.0 && v.is_finite() {
                (v * inv_s).round().clamp(-127.0, 127.0) as i8
            } else {
                0i8
            };
            *slot = q as u8;
        }
    }
    out
}

pub fn dequantize_q8(data: &[u8], numel: usize, group_size: usize) -> Vec<f32> {
    let num_groups = numel.div_ceil(group_size);
    let scales_bytes = num_groups * 2;
    let scales_buf = &data[..scales_bytes];
    let quants_buf = &data[scales_bytes..];
    let mut out = Vec::with_capacity(numel);
    for g in 0..num_groups {
        let s = f16::from_le_bytes([scales_buf[g * 2], scales_buf[g * 2 + 1]]).to_f32();
        let start = g * group_size;
        let end = (start + group_size).min(numel);
        for &qb in &quants_buf[start..end] {
            out.push((qb as i8 as f32) * s);
        }
    }
    out
}

/// Zero-point-aligned affine-MSE per-group Q4 (`0..=15`):
/// `[num_groups * 4B interleaved (f16 scale, f16 min)][numel.div_ceil(2) * 1B packed nibbles]`.
pub fn quantize_q4(values: &[f32], group_size: usize) -> Vec<u8> {
    const RATIOS: [f32; 7] = [1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76];

    let numel = values.len();
    let num_groups = numel.div_ceil(group_size);
    let meta_bytes = num_groups * 4;
    let packed_bytes = numel.div_ceil(2);
    let mut out = vec![0u8; meta_bytes + packed_bytes];
    let (meta_buf, quants_buf) = out.split_at_mut(meta_bytes);

    for (g, chunk) in values.chunks(group_size).enumerate() {
        let mut v_min = f32::INFINITY;
        let mut v_max = f32::NEG_INFINITY;
        for &v in chunk {
            if v.is_finite() {
                if v < v_min {
                    v_min = v;
                }
                if v > v_max {
                    v_max = v;
                }
            }
        }
        if !v_min.is_finite() || !v_max.is_finite() {
            v_min = 0.0;
            v_max = 0.0;
        }

        let (best_scale_f16, best_min_f16) = if v_max <= v_min {
            (f16::from_f32(0.0), f16::from_f32(v_min))
        } else {
            let span = v_max - v_min;
            let center = 0.5 * (v_min + v_max);
            let crosses_zero = v_min <= 0.0 && v_max >= 0.0;
            let mut best_err = f32::INFINITY;
            let mut best_s = f16::from_f32(0.0);
            let mut best_m = f16::from_f32(center);

            for &ratio in &RATIOS {
                let s0 = (span * ratio) / 15.0;
                if s0 <= 0.0 || !s0.is_finite() {
                    continue;
                }
                let m0 = if ratio == 1.0 {
                    v_min
                } else {
                    center - 7.5 * s0
                };
                let (s_f16, m_f16) = if crosses_zero {
                    let z = ((-m0) / s0).round().clamp(0.0, 15.0);
                    let s_fit = if ratio == 1.0 {
                        let neg = if z > 0.0 { (-v_min) / z } else { 0.0 };
                        let pos = if z < 15.0 { v_max / (15.0 - z) } else { 0.0 };
                        neg.max(pos)
                    } else {
                        s0
                    };
                    let sh = f16::from_f32(s_fit);
                    let sv = sh.to_f32();
                    if sv <= 0.0 || !sv.is_finite() {
                        continue;
                    }
                    (sh, f16::from_f32(-z * sv))
                } else {
                    (f16::from_f32(s0), f16::from_f32(m0))
                };

                let s = s_f16.to_f32();
                let m = m_f16.to_f32();
                if s <= 0.0 || !s.is_finite() || !m.is_finite() {
                    continue;
                }
                let inv_s = 1.0 / s;
                let mut err = 0.0f32;
                for &v in chunk {
                    if v.is_finite() {
                        let q = ((v - m) * inv_s).round().clamp(0.0, 15.0);
                        let diff = (q * s + m) - v;
                        err += diff * diff;
                    }
                }
                if err < best_err {
                    best_err = err;
                    best_s = s_f16;
                    best_m = m_f16;
                }
            }
            (best_s, best_m)
        };

        meta_buf[g * 4..g * 4 + 2].copy_from_slice(&best_scale_f16.to_le_bytes());
        meta_buf[g * 4 + 2..g * 4 + 4].copy_from_slice(&best_min_f16.to_le_bytes());
        let s = best_scale_f16.to_f32();
        let m = best_min_f16.to_f32();
        let inv_s = if s > 0.0 && s.is_finite() { 1.0 / s } else { 0.0 };

        let base_idx = g * group_size;
        for (offset, &v) in chunk.iter().enumerate() {
            let nib = if inv_s > 0.0 && v.is_finite() {
                ((v - m) * inv_s).round().clamp(0.0, 15.0) as u8
            } else {
                0u8
            };
            let elem_idx = base_idx + offset;
            let byte_idx = elem_idx / 2;
            if elem_idx.is_multiple_of(2) {
                quants_buf[byte_idx] = (quants_buf[byte_idx] & 0xf0) | (nib & 0x0f);
            } else {
                quants_buf[byte_idx] = (quants_buf[byte_idx] & 0x0f) | ((nib & 0x0f) << 4);
            }
        }
    }
    out
}

pub fn dequantize_q4(data: &[u8], numel: usize, group_size: usize) -> Vec<f32> {
    let num_groups = numel.div_ceil(group_size);
    let meta_bytes = num_groups * 4;
    let meta_buf = &data[..meta_bytes];
    let quants_buf = &data[meta_bytes..];
    let mut out = Vec::with_capacity(numel);
    for g in 0..num_groups {
        let s = f16::from_le_bytes([meta_buf[g * 4], meta_buf[g * 4 + 1]]).to_f32();
        let m = f16::from_le_bytes([meta_buf[g * 4 + 2], meta_buf[g * 4 + 3]]).to_f32();
        let start = g * group_size;
        let end = (start + group_size).min(numel);
        for elem_idx in start..end {
            let b = quants_buf[elem_idx / 2];
            let nib = if elem_idx.is_multiple_of(2) {
                b & 0x0f
            } else {
                (b >> 4) & 0x0f
            };
            out.push((nib as f32) * s + m);
        }
    }
    out
}

/// One compressed host-resident chunk of rows belonging to a [`ShardedQuantEmbedding`].
#[derive(Debug, Clone)]
pub struct QuantEmbeddingPart {
    pub row_offset: usize,
    pub num_rows: usize,
    pub dim: usize,
    pub format: WeightFormat,
    pub group_size: usize,
    pub data: Vec<u8>,
}

impl QuantEmbeddingPart {
    pub fn validate(&self) -> Result<()> {
        let numel = self.num_rows.checked_mul(self.dim).ok_or_else(|| {
            VoiceError::InvalidConfig("embedding part element count overflow".to_string())
        })?;
        if self.format.uses_groups() && self.group_size == 0 {
            return Err(VoiceError::InvalidConfig(
                "embedding part group_size must be > 0".to_string(),
            ));
        }
        let expected = self.format.encoded_bytes(numel, self.group_size);
        if self.data.len() != expected {
            return Err(VoiceError::Safetensors(format!(
                "embedding part byte mismatch at row_offset={} ({}x{}, {}): expected {expected}, got {}",
                self.row_offset,
                self.num_rows,
                self.dim,
                self.format,
                self.data.len()
            )));
        }
        Ok(())
    }

    /// Add one row's dequantized values directly into `dst[..self.dim]`.
    pub fn dequantize_row_add(&self, local_row: usize, dst: &mut [f32]) {
        let dim = self.dim;
        let out = &mut dst[..dim];
        match self.format {
            WeightFormat::F32 => {
                let start = local_row * dim * 4;
                let row_bytes = &self.data[start..start + dim * 4];
                for (o, chunk) in out.iter_mut().zip(row_bytes.as_chunks::<4>().0.iter()) {
                    *o += f32::from_le_bytes(*chunk);
                }
            }
            WeightFormat::F16 => {
                let start = local_row * dim * 2;
                let row_bytes = &self.data[start..start + dim * 2];
                for (o, chunk) in out.iter_mut().zip(row_bytes.as_chunks::<2>().0.iter()) {
                    *o += f16::from_le_bytes(*chunk).to_f32();
                }
            }
            WeightFormat::Bf16 => {
                let start = local_row * dim * 2;
                let row_bytes = &self.data[start..start + dim * 2];
                for (o, chunk) in out.iter_mut().zip(row_bytes.as_chunks::<2>().0.iter()) {
                    *o += bf16::from_le_bytes(*chunk).to_f32();
                }
            }
            WeightFormat::Q8 => {
                let numel = self.num_rows * dim;
                let num_groups = numel.div_ceil(self.group_size);
                let scales_bytes = num_groups * 2;
                let scales_buf = &self.data[..scales_bytes];
                let quants_buf = &self.data[scales_bytes..];
                let row_elem_start = local_row * dim;
                if dim.is_multiple_of(self.group_size) {
                    let g_per_row = dim / self.group_size;
                    let g_start = row_elem_start / self.group_size;
                    for gr in 0..g_per_row {
                        let g = g_start + gr;
                        let s = f16::from_le_bytes([scales_buf[g * 2], scales_buf[g * 2 + 1]])
                            .to_f32();
                        let q_off = row_elem_start + gr * self.group_size;
                        let o_off = gr * self.group_size;
                        for j in 0..self.group_size {
                            out[o_off + j] += (quants_buf[q_off + j] as i8 as f32) * s;
                        }
                    }
                } else {
                    for (j, slot) in out.iter_mut().enumerate() {
                        let elem_idx = row_elem_start + j;
                        let g = elem_idx / self.group_size;
                        let s = f16::from_le_bytes([scales_buf[g * 2], scales_buf[g * 2 + 1]])
                            .to_f32();
                        *slot += (quants_buf[elem_idx] as i8 as f32) * s;
                    }
                }
            }
            WeightFormat::Q4 => {
                let numel = self.num_rows * dim;
                let num_groups = numel.div_ceil(self.group_size);
                let meta_bytes = num_groups * 4;
                let meta_buf = &self.data[..meta_bytes];
                let quants_buf = &self.data[meta_bytes..];
                let row_elem_start = local_row * dim;
                if dim.is_multiple_of(self.group_size) && self.group_size.is_multiple_of(2) {
                    let g_per_row = dim / self.group_size;
                    let g_start = row_elem_start / self.group_size;
                    let half_g = self.group_size / 2;
                    for gr in 0..g_per_row {
                        let g = g_start + gr;
                        let s = f16::from_le_bytes([meta_buf[g * 4], meta_buf[g * 4 + 1]])
                            .to_f32();
                        let m = f16::from_le_bytes([meta_buf[g * 4 + 2], meta_buf[g * 4 + 3]])
                            .to_f32();
                        let q_byte_off = (row_elem_start + gr * self.group_size) / 2;
                        let o_off = gr * self.group_size;
                        for jb in 0..half_g {
                            let b = quants_buf[q_byte_off + jb];
                            let q0 = b & 0x0f;
                            let q1 = (b >> 4) & 0x0f;
                            out[o_off + jb * 2] += (q0 as f32) * s + m;
                            out[o_off + jb * 2 + 1] += (q1 as f32) * s + m;
                        }
                    }
                } else {
                    for (j, slot) in out.iter_mut().enumerate() {
                        let elem_idx = row_elem_start + j;
                        let g = elem_idx / self.group_size;
                        let s = f16::from_le_bytes([meta_buf[g * 4], meta_buf[g * 4 + 1]])
                            .to_f32();
                        let m = f16::from_le_bytes([meta_buf[g * 4 + 2], meta_buf[g * 4 + 3]])
                            .to_f32();
                        let b = quants_buf[elem_idx / 2];
                        let nib = if elem_idx.is_multiple_of(2) {
                            b & 0x0f
                        } else {
                            (b >> 4) & 0x0f
                        };
                        *slot += (nib as f32) * s + m;
                    }
                }
            }
        }
    }
}

/// Host-sharded compressed embedding table with zero persistent GPU storage buffer.
///
/// Only the queried rows are dequantized on demand into small `[T, dim]` device tensors,
/// keeping `M5-TTS-50M`'s `129,992 x 512` `text_embeddings` well below WebGPU buffer limits
/// and WASM32 peak memory ceilings.
#[derive(Debug, Clone)]
pub struct ShardedQuantEmbedding {
    vocab_size: usize,
    dim: usize,
    parts: Vec<QuantEmbeddingPart>,
}

impl ShardedQuantEmbedding {
    /// Construct from pre-split parts (assembled incrementally during chunked shard loading).
    pub fn from_parts(
        vocab_size: usize,
        dim: usize,
        mut parts: Vec<QuantEmbeddingPart>,
    ) -> Result<Self> {
        parts.sort_by_key(|p| p.row_offset);
        let mut cursor = 0usize;
        for part in &parts {
            part.validate()?;
            if part.dim != dim {
                return Err(VoiceError::ShapeMismatch {
                    name: "embedding_part".to_string(),
                    expected: vec![part.num_rows, dim],
                    actual: vec![part.num_rows, part.dim],
                });
            }
            if part.row_offset != cursor {
                return Err(VoiceError::InvalidConfig(format!(
                    "embedding part gap/overlap: expected row_offset {cursor}, got {}",
                    part.row_offset
                )));
            }
            cursor += part.num_rows;
        }
        if cursor != vocab_size {
            return Err(VoiceError::InvalidConfig(format!(
                "embedding row count mismatch: expected {vocab_size}, got {cursor}"
            )));
        }
        Ok(Self {
            vocab_size,
            dim,
            parts,
        })
    }

    /// Slice a raw safetensors embedding view directly into `rows_per_part` host blocks with
    /// zero full-table FP32 materialization.
    pub fn from_safetensors_view(
        name: &str,
        dtype: Dtype,
        shape: &[usize],
        raw_data: &[u8],
        rows_per_part: usize,
    ) -> Result<Self> {
        if shape.len() != 2 {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: vec![0, 0],
                actual: shape.to_vec(),
            });
        }
        let vocab_size = shape[0];
        let dim = shape[1];
        let (format, elem_bytes) = match dtype {
            Dtype::F32 => (WeightFormat::F32, 4usize),
            Dtype::F16 => (WeightFormat::F16, 2usize),
            Dtype::BF16 => (WeightFormat::Bf16, 2usize),
            Dtype::F64 => {
                // Downcast row blocks cleanly to F32 chunks.
                let row_src_bytes = dim * 8;
                let mut parts = Vec::with_capacity(vocab_size.div_ceil(rows_per_part));
                let mut row_offset = 0usize;
                while row_offset < vocab_size {
                    let num_rows = (vocab_size - row_offset).min(rows_per_part);
                    let src = &raw_data[row_offset * row_src_bytes..(row_offset + num_rows) * row_src_bytes];
                    let vals = decode_safetensors_slice_to_f32(dtype, src, name)?;
                    let data = encode_tensor(&vals, WeightFormat::F32, 0)?;
                    parts.push(QuantEmbeddingPart {
                        row_offset,
                        num_rows,
                        dim,
                        format: WeightFormat::F32,
                        group_size: 0,
                        data,
                    });
                    row_offset += num_rows;
                }
                return Self::from_parts(vocab_size, dim, parts);
            }
            other => {
                return Err(VoiceError::UnsupportedDtype {
                    name: name.to_string(),
                    dtype: format!("{other:?}"),
                });
            }
        };

        let row_bytes = dim * elem_bytes;
        let expected_len = vocab_size * row_bytes;
        if raw_data.len() != expected_len {
            return Err(VoiceError::Safetensors(format!(
                "embedding {name} byte mismatch: expected {expected_len}, got {}",
                raw_data.len()
            )));
        }

        let mut parts = Vec::with_capacity(vocab_size.div_ceil(rows_per_part));
        let mut row_offset = 0usize;
        while row_offset < vocab_size {
            let num_rows = (vocab_size - row_offset).min(rows_per_part);
            let start = row_offset * row_bytes;
            let end = start + num_rows * row_bytes;
            parts.push(QuantEmbeddingPart {
                row_offset,
                num_rows,
                dim,
                format,
                group_size: 0,
                data: raw_data[start..end].to_vec(),
            });
            row_offset += num_rows;
        }
        Self::from_parts(vocab_size, dim, parts)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn resident_bytes(&self) -> usize {
        self.parts.iter().map(|p| p.data.len()).sum()
    }

    pub fn max_part_bytes(&self) -> usize {
        self.parts.iter().map(|p| p.data.len()).max().unwrap_or(0)
    }

    pub fn dequantize_row_add(&self, row_idx: usize, dst: &mut [f32]) -> Result<()> {
        if row_idx >= self.vocab_size {
            return Err(VoiceError::InvalidArgument(format!(
                "embedding row index {row_idx} out of range (vocab_size={})",
                self.vocab_size
            )));
        }
        let part_idx = self
            .parts
            .partition_point(|p| p.row_offset + p.num_rows <= row_idx);
        let part = &self.parts[part_idx];
        part.dequantize_row_add(row_idx - part.row_offset, dst);
        Ok(())
    }

    /// Look up `ids` into a `[ids.len(), dim]` float tensor on `device`.
    pub fn lookup_tensor_2d(&self, ids: &[i64], device: &Device) -> Result<Tensor<2>> {
        let mut buf = vec![0.0f32; ids.len() * self.dim];
        for (i, &id) in ids.iter().enumerate() {
            if id < 0 {
                return Err(VoiceError::InvalidArgument(format!(
                    "negative embedding token id: {id}"
                )));
            }
            let off = i * self.dim;
            self.dequantize_row_add(id as usize, &mut buf[off..off + self.dim])?;
        }
        Ok(Tensor::from_data(
            TensorData::new(buf, [ids.len(), self.dim]),
            device,
        ))
    }

    /// Sum 16 codebook offset tokens into one `[1, dim]` audio frame embedding on `device`.
    pub fn embed_audio_frame<const N: usize>(
        &self,
        frame_offset: &[i64; N],
        audio_vocab_size: i64,
        device: &Device,
    ) -> Result<Tensor<2>> {
        let mut buf = vec![0.0f32; self.dim];
        for (cb, &tok) in frame_offset.iter().enumerate() {
            let shifted = tok + (cb as i64) * audio_vocab_size;
            if shifted < 0 {
                return Err(VoiceError::InvalidArgument(format!(
                    "negative audio embedding index: {shifted}"
                )));
            }
            self.dequantize_row_add(shifted as usize, &mut buf)?;
        }
        Ok(Tensor::from_data(
            TensorData::new(buf, [1, self.dim]),
            device,
        ))
    }

    /// Embed a sequence of `[T][16]` codec IDs (offset `+1` for EOS reservation) as `[T, dim]`.
    pub fn embed_audio_sequence<const N: usize>(
        &self,
        ref_codes: &[[i64; N]],
        audio_vocab_size: i64,
        device: &Device,
    ) -> Result<Tensor<2>> {
        let mut buf = vec![0.0f32; ref_codes.len() * self.dim];
        for (t, frame) in ref_codes.iter().enumerate() {
            let off = t * self.dim;
            for (cb, &codec_id) in frame.iter().enumerate() {
                let shifted = (codec_id + 1) + (cb as i64) * audio_vocab_size;
                if shifted < 0 {
                    return Err(VoiceError::InvalidArgument(format!(
                        "negative audio embedding index: {shifted}"
                    )));
                }
                self.dequantize_row_add(shifted as usize, &mut buf[off..off + self.dim])?;
            }
        }
        Ok(Tensor::from_data(
            TensorData::new(buf, [ref_codes.len(), self.dim]),
            device,
        ))
    }

    /// Look up one codebook token into a `[1, dim]` tensor on `device`.
    pub fn embed_codebook_token(
        &self,
        codebook_idx: usize,
        token: i64,
        audio_vocab_size: i64,
        device: &Device,
    ) -> Result<Tensor<2>> {
        let shifted = token + (codebook_idx as i64) * audio_vocab_size;
        if shifted < 0 {
            return Err(VoiceError::InvalidArgument(format!(
                "negative audio embedding index: {shifted}"
            )));
        }
        let mut buf = vec![0.0f32; self.dim];
        self.dequantize_row_add(shifted as usize, &mut buf)?;
        Ok(Tensor::from_data(
            TensorData::new(buf, [1, self.dim]),
            device,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{resolve_device, BackendChoice};

    fn snr_db(reference: &[f32], actual: &[f32]) -> f64 {
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        for (&r, &a) in reference.iter().zip(actual.iter()) {
            let rf = r as f64;
            let d = rf - a as f64;
            sig += rf * rf;
            err += d * d;
        }
        if err <= 1e-24 {
            120.0
        } else {
            10.0 * (sig / err).log10()
        }
    }

    #[test]
    fn roundtrip_f16_q8_q4_non_multiple_and_extremes() {
        // Length 99 is neither a multiple of 32 nor even.
        let mut vals: Vec<f32> = (0..99)
            .map(|i| ((i as f32) * 0.37).sin() * 0.8 + ((i as f32) * 0.11).cos() * 0.2)
            .collect();
        // Include an exact zero block and asymmetric extremes.
        for v in &mut vals[32..64] {
            *v = 0.0;
        }
        vals[0] = -1.25;
        vals[1] = 1.09;

        for (fmt, min_snr) in [
            (WeightFormat::F32, 119.0),
            (WeightFormat::F16, 65.0),
            (WeightFormat::Q8, 40.0),
            (WeightFormat::Q4, 19.0),
        ] {
            let enc = encode_tensor(&vals, fmt, 32).unwrap();
            assert_eq!(enc.len(), fmt.encoded_bytes(vals.len(), 32));
            let dec = decode_tensor(&enc, fmt, vals.len(), 32).unwrap();
            assert_eq!(dec.len(), vals.len());
            assert!(dec.iter().all(|v| v.is_finite()));
            // Exact zero block must decode identically to 0.0.
            assert!(dec[32..64].iter().all(|&v| v == 0.0));
            let snr = snr_db(&vals, &dec);
            assert!(snr >= min_snr, "{fmt}: snr {snr:.2} dB < {min_snr:.2} dB");
        }
    }

    #[test]
    fn sharded_quant_embedding_matches_across_part_boundaries() {
        let vocab = 12usize;
        let dim = 64usize;
        let rows_per_part = 5usize; // forces parts [0..5], [5..10], [10..12]
        let full: Vec<f32> = (0..vocab * dim)
            .map(|i| ((i as f32) * 0.13).sin() * 0.5)
            .collect();

        for fmt in [WeightFormat::F32, WeightFormat::F16, WeightFormat::Q8, WeightFormat::Q4] {
            let mut parts = Vec::new();
            let mut row_off = 0usize;
            while row_off < vocab {
                let n = (vocab - row_off).min(rows_per_part);
                let slice = &full[row_off * dim..(row_off + n) * dim];
                let data = encode_tensor(slice, fmt, 32).unwrap();
                parts.push(QuantEmbeddingPart {
                    row_offset: row_off,
                    num_rows: n,
                    dim,
                    format: fmt,
                    group_size: if fmt.uses_groups() { 32 } else { 0 },
                    data,
                });
                row_off += n;
            }
            let emb = ShardedQuantEmbedding::from_parts(vocab, dim, parts).unwrap();
            let device = resolve_device(BackendChoice::Cpu).unwrap();
            // Query rows spanning all three parts (0, 4, 5, 9, 10, 11).
            let ids = [0i64, 4, 5, 9, 10, 11];
            let got = emb
                .lookup_tensor_2d(&ids, &device)
                .unwrap()
                .to_data()
                .try_to_vec::<f32>()
                .unwrap();
            for (slot, &id) in ids.iter().enumerate() {
                let row_ref = &full[id as usize * dim..(id as usize + 1) * dim];
                let row_got = &got[slot * dim..(slot + 1) * dim];
                let s = snr_db(row_ref, row_got);
                let min_s = match fmt {
                    WeightFormat::Q4 => 14.0,
                    WeightFormat::Q8 => 38.0,
                    _ => 60.0,
                };
                assert!(s >= min_s, "{fmt} row {id}: snr {s:.2} dB < {min_s:.2} dB");
            }
        }
    }

    #[test]
    fn sharded_embedding_accumulates_audio_frame_and_sequence() {
        let vocab = 16 * 8;
        let dim = 64usize;
        let full: Vec<f32> = (0..vocab * dim)
            .map(|i| ((i as f32) * 0.07).cos() * 0.25)
            .collect();
        let bytes = encode_tensor(&full, WeightFormat::F32, 0).unwrap();
        let emb = ShardedQuantEmbedding::from_safetensors_view(
            "audio_embeddings.weight",
            Dtype::F32,
            &[vocab, dim],
            &bytes,
            50,
        )
        .unwrap();
        let device = resolve_device(BackendChoice::Cpu).unwrap();
        let frame = [1i64, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 1, 2];
        let got = emb
            .embed_audio_frame(&frame, 8, &device)
            .unwrap()
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let mut expected = vec![0.0f32; dim];
        for (cb, &tok) in frame.iter().enumerate() {
            let idx = (tok + (cb as i64) * 8) as usize;
            for d in 0..dim {
                expected[d] += full[idx * dim + d];
            }
        }
        let max_err = expected
            .iter()
            .zip(got.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-6);
    }

    #[test]
    fn q4_affine_mse_zero_point_and_policy_selection() {
        assert!(PrecisionPolicy::is_q4_sensitive_layer("audio_embeddings.weight"));
        assert!(PrecisionPolicy::is_q4_sensitive_layer("audio_head.0"));
        assert!(PrecisionPolicy::is_q4_sensitive_layer("audio_head.3"));
        assert!(PrecisionPolicy::is_q4_sensitive_layer("audio_head.4"));
        assert!(PrecisionPolicy::is_q4_sensitive_layer(
            "decoder.layers.0.mlp.down_proj.weight"
        ));
        assert!(PrecisionPolicy::is_q4_sensitive_layer(
            "backbone.layers.0.self_attn.q_proj.weight"
        ));
        assert!(!PrecisionPolicy::is_q4_sensitive_layer("text_embeddings.weight"));
        assert!(!PrecisionPolicy::is_q4_sensitive_layer(
            "backbone.layers.0.mlp.down_proj.weight"
        ));
        assert!(PrecisionPolicy::is_q4_sensitive_layer(
            "encoder.encoder.layers.10.conv.weight"
        ));
        assert!(!PrecisionPolicy::is_q4_sensitive_layer(
            "encoder.encoder.layers.12.conv.weight"
        ));
        assert!(PrecisionPolicy::is_q4_sensitive_layer(
            "decoder.decoder.1.block.2.conv1.conv.weight"
        ));
        assert!(PrecisionPolicy::is_q4_sensitive_layer(
            "decoder.decoder.2.block.1.conv.weight"
        ));
        assert!(!PrecisionPolicy::is_q4_sensitive_layer(
            "decoder.decoder.1.block.1.conv.weight"
        ));
        assert!(!PrecisionPolicy::is_q4_sensitive_layer(
            "decoder.upsample.0.1.pwconv1.weight"
        ));
        assert!(PrecisionPolicy::is_q4_sensitive_layer(
            "speaker_encoder.blocks.0.conv.weight"
        ));
        assert!(PrecisionPolicy::is_q4_sensitive_layer(
            "talker.code_predictor.lm_head.0.weight"
        ));
        assert!(PrecisionPolicy::is_q4_sensitive_layer(
            "talker.code_predictor.model.codec_embedding.0.weight"
        ));
        assert!(PrecisionPolicy::is_q4_sensitive_layer(
            "talker.code_predictor.model.layers.0.self_attn.q_proj.weight"
        ));
        assert!(PrecisionPolicy::is_q4_sensitive_layer(
            "talker.code_predictor.model.layers.0.self_attn.k_proj.weight"
        ));
        assert!(PrecisionPolicy::is_q4_sensitive_layer(
            "talker.code_predictor.small_to_mtp_projection.weight"
        ));
        assert!(!PrecisionPolicy::is_q4_sensitive_layer(
            "talker.code_predictor.model.layers.0.mlp.gate_proj.weight"
        ));
        assert!(!PrecisionPolicy::is_q4_sensitive_layer(
            "talker.code_predictor.model.layers.0.mlp.down_proj.weight"
        ));
        assert!(PrecisionPolicy::is_q4_sensitive_layer(
            "talker.text_projection.linear_fc1.weight"
        ));
        assert!(PrecisionPolicy::is_q4_sensitive_layer(
            "talker.codec_head.weight"
        ));
        assert!(PrecisionPolicy::is_q4_sensitive_layer(
            "talker.model.codec_embedding.weight"
        ));
        assert!(PrecisionPolicy::is_q4_sensitive_layer(
            "talker.model.layers.0.self_attn.k_proj.weight"
        ));
        assert!(PrecisionPolicy::is_q4_sensitive_layer(
            "talker.model.layers.0.self_attn.v_proj.weight"
        ));
        assert!(!PrecisionPolicy::is_q4_sensitive_layer(
            "talker.model.layers.0.self_attn.q_proj.weight"
        ));
        assert!(!PrecisionPolicy::is_q4_sensitive_layer(
            "talker.model.layers.0.self_attn.o_proj.weight"
        ));
        assert!(!PrecisionPolicy::is_q4_sensitive_layer(
            "talker.model.text_embedding.weight"
        ));
        assert!(!PrecisionPolicy::is_q4_sensitive_layer(
            "talker.model.layers.0.mlp.down_proj.weight"
        ));
        let qwen_doc = PrecisionPolicy::describe_for_package("qwen3-tts-lm", WeightFormat::Q4, 32, 16 * 1024 * 1024);
        assert_eq!(qwen_doc.host_embedding_rows_per_part, 2_048);
        let codec_doc = PrecisionPolicy::describe_for_package("shared-codec-12hz", WeightFormat::Q4, 32, 18 * 1024 * 1024);
        let base_doc = PrecisionPolicy::describe(WeightFormat::Q4, 32, 18 * 1024 * 1024);
        assert_eq!(codec_doc.host_embedding_rows_per_part, base_doc.host_embedding_rows_per_part);
        assert_eq!(codec_doc.rules, base_doc.rules);
        assert_eq!(embed_part_rows_for_dim(512), 8_192);
        assert_eq!(embed_part_rows_for_dim(2_048), 2_048);
        assert_eq!(embed_part_rows_for_dim(2_048) * 2_048 * 4, MAX_EMBED_PART_F32_BYTES);

        // Positive-only affine block (tests non-zero min offset accuracy).
        let pos: Vec<f32> = (0..32).map(|i| 1.0 + (i as f32) * 0.05).collect();
        let enc = encode_tensor(&pos, WeightFormat::Q4, 32).unwrap();
        let dec = decode_tensor(&enc, WeightFormat::Q4, 32, 32).unwrap();
        assert!(snr_db(&pos, &dec) > 35.0);

        // Exercises the patched `gemm-f16` crate on the CPU backend via `DType::F16` matmul.
        let device = resolve_device(BackendChoice::Cpu).unwrap();
        let a_vals: Vec<f16> = (0..24)
            .map(|i| f16::from_f32((i as f32) * 0.25 - 1.5))
            .collect();
        let b_vals: Vec<f16> = (0..24)
            .map(|i| f16::from_f32((i as f32) * 0.125 + 0.5))
            .collect();
        let a: Tensor<2> = Tensor::<2>::from_data(TensorData::new(a_vals.clone(), [4, 6]), &device)
            .cast(burn::tensor::DType::F16);
        let b: Tensor<2> = Tensor::<2>::from_data(TensorData::new(b_vals.clone(), [6, 4]), &device)
            .cast(burn::tensor::DType::F16);
        let out_data = a.matmul(b).to_data();
        assert_eq!(out_data.dtype(), burn::tensor::DType::F16);
        let got = out_data.try_to_vec::<f16>().unwrap();
        for i in 0..4 {
            for j in 0..4 {
                let mut exp = 0.0f32;
                for p in 0..6 {
                    exp += a_vals[i * 6 + p].to_f32() * b_vals[p * 4 + j].to_f32();
                }
                let diff = (got[i * 4 + j].to_f32() - exp).abs();
                assert!(diff < 0.05, "f16 matmul [{i},{j}]: diff={diff}");
            }
        }
    }
}
