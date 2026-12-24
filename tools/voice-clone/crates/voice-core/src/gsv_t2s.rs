//! Pure-Rust Burn `0.22.1` implementation of `GPT-SoVITS v2ProPlus` `s1v3`
//! `Text2SemanticDecoder` (24-layer Post-LN Transformer with pre-allocated KV cache,
//! preserved `bert_proj.bias`, deduplicated repetition penalty, and EOS `1024`).

use burn::module::Param;
use burn::nn::{Embedding, LayerNorm, Linear, LinearConfig};
use burn::tensor::activation::{relu, softmax};
use burn::tensor::{Bool, Device, Tensor, TensorData};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::nn_layers::{
    int_tensor_2d, linear_weight_bytes, load_embedding, load_layer_norm, load_linear, KvCache,
};
use crate::package::WeightSource;
use crate::sampling::{argmax, Xoshiro256StarStar};

pub const GSV_T2S_DIM: usize = 512;
pub const GSV_T2S_HEADS: usize = 16;
pub const GSV_T2S_HEAD_DIM: usize = GSV_T2S_DIM / GSV_T2S_HEADS; // 32
pub const GSV_T2S_FFN: usize = 2048;
pub const GSV_T2S_LAYERS: usize = 24;
pub const GSV_T2S_VOCAB: usize = 1025;
pub const GSV_PHONE_VOCAB: usize = 732;
pub const GSV_EOS_TOKEN: i64 = 1024;
pub const GSV_MIN_EOS_STEP: usize = 11;
pub const GSV_MAX_PE_LEN: usize = 4000;
const T2S_NORM_EPS: f64 = 1e-5;

/// Decoding parameters for `GPT-SoVITS v2ProPlus` Stage 3 semantic token generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GptSovitsSamplingConfig {
    pub greedy: bool,
    pub top_k: usize,
    pub top_p: f32,
    pub temperature: f32,
    pub repetition_penalty: f32,
    pub max_steps: usize,
    pub seed: u64,
}

impl Default for GptSovitsSamplingConfig {
    fn default() -> Self {
        Self {
            greedy: false,
            top_k: 15,
            top_p: 1.0,
            temperature: 1.0,
            repetition_penalty: 1.35,
            max_steps: 300,
            seed: 42,
        }
    }
}

/// Optional numerical trace captured during Stage 3 greedy Golden verification.
#[derive(Debug, Clone, Default)]
pub struct GptSovitsStage3Trace {
    pub xy_prefill_pos: Vec<f32>,
    pub step_raw_logits: Vec<Vec<f32>>,
    pub step_penalized_logits: Vec<Vec<f32>>,
}

/// Result returned by [`T2sDecoder::generate_semantic`].
#[derive(Debug, Clone)]
pub struct T2sOutput {
    pub pred_semantic_codes: Vec<i64>,
    pub eos_hit: bool,
    pub steps_executed: usize,
}

fn build_sine_pe_table(max_len: usize, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut div = Vec::with_capacity(half);
    let scale = -((10_000.0f64).ln()) / dim as f64;
    for j in 0..half {
        div.push((2.0 * j as f64 * scale).exp());
    }
    let mut pe = vec![0.0f32; max_len * dim];
    for pos in 0..max_len {
        let p = pos as f64;
        let row = pos * dim;
        for j in 0..half {
            let ang = p * div[j];
            pe[row + 2 * j] = ang.sin() as f32;
            pe[row + 2 * j + 1] = ang.cos() as f32;
        }
    }
    pe
}

/// Build the exact `[1, 1, x_len + y_len, x_len + y_len]` attention mask matching upstream
/// `infer_panel_naive` (`true` = masked/forbidden):
/// - text queries (`qi < x_len`) attend to all text keys (`pos_k < x_len`), NOT audio keys.
/// - audio queries (`qi >= x_len`) attend to all text keys + causal audio keys (`pos_k <= qi`).
pub fn build_t2s_prefill_mask(x_len: usize, y_len: usize, device: &Device) -> Tensor<4, Bool> {
    let total = x_len + y_len;
    let mut mask = vec![false; total * total];
    for qi in 0..total {
        let row = qi * total;
        for ki in 0..total {
            mask[row + ki] = if qi < x_len { ki >= x_len } else { ki > qi };
        }
    }
    Tensor::from_data(TensorData::new(mask, [1, 1, total, total]), device)
}

/// Apply repetition penalty matching `AR/models/utils.py:logits_to_probs` (`torch.gather` + `scatter_`):
/// each unique token ID seen anywhere in `y` is penalized strictly once.
pub fn apply_dedup_repetition_penalty(
    logits: &mut [f32],
    seen: &[bool; GSV_T2S_VOCAB],
    penalty: f32,
) {
    if (penalty - 1.0).abs() < 1e-7 {
        return;
    }
    for (tok, v) in logits.iter_mut().enumerate() {
        if seen[tok] {
            *v = if *v < 0.0 {
                *v * penalty
            } else {
                *v / penalty
            };
        }
    }
}

/// Sample one token using upstream `AR/models/utils.py:sample` semantics (top-p, temp, top-k, Gumbel/exp).
fn sample_t2s_token(
    logits: &[f32],
    cfg: &GptSovitsSamplingConfig,
    rng: &mut Xoshiro256StarStar,
) -> usize {
    if cfg.greedy || cfg.temperature <= 0.0 {
        return argmax(logits);
    }
    let vocab = logits.len();
    let mut work = logits.to_vec();

    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut order: Vec<(usize, f32)> = work.iter().copied().enumerate().collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let max_v = order[0].1;
        let probs: Vec<f64> = order.iter().map(|&(_, v)| ((v - max_v) as f64).exp()).collect();
        let sum: f64 = probs.iter().sum();
        let mut cum = 0.0f64;
        for (idx, &(tok, _)) in order.iter().enumerate() {
            cum += probs[idx] / sum;
            if idx > 0 && cum > cfg.top_p as f64 {
                work[tok] = f32::NEG_INFINITY;
            }
        }
    }

    let inv_t = 1.0 / cfg.temperature.max(1e-5) as f64;
    let mut order: Vec<(usize, f64)> = work
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, if v.is_finite() { v as f64 * inv_t } else { f64::NEG_INFINITY }))
        .collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let keep = if cfg.top_k > 0 {
        cfg.top_k.min(vocab)
    } else {
        vocab
    };
    order.truncate(keep);

    let max_l = order[0].1;
    let mut weights = Vec::with_capacity(keep);
    let mut sum = 0.0f64;
    for &(_, val) in &order {
        let w = if val.is_finite() { (val - max_l).exp() } else { 0.0 };
        weights.push(w);
        sum += w;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return order[0].0;
    }
    let target = rng.next_f64() * sum;
    let mut cdf = 0.0f64;
    for (slot, &w) in weights.iter().enumerate() {
        cdf += w;
        if target < cdf {
            return order[slot].0;
        }
    }
    order[keep - 1].0
}

#[derive(Debug, Clone)]
struct T2sLayer {
    in_proj: Linear, // fused QKV [512, 1536] + bias [1536]
    out_proj: Linear,
    norm1: LayerNorm,
    linear1: Linear,
    linear2: Linear,
    norm2: LayerNorm,
}

impl T2sLayer {
    fn load(ws: &mut dyn WeightSource, prefix: &str, device: &Device) -> Result<Self> {
        let mut in_proj = LinearConfig::new(GSV_T2S_DIM, GSV_T2S_DIM * 3)
            .with_bias(true)
            .init(device);
        let in_w = ws.tensor_2d_linear(
            &format!("{prefix}.self_attn.in_proj_weight"),
            [GSV_T2S_DIM * 3, GSV_T2S_DIM],
            device,
        )?;
        let in_b = ws.tensor_1d(
            &format!("{prefix}.self_attn.in_proj_bias"),
            GSV_T2S_DIM * 3,
            device,
        )?;
        in_proj.weight = Param::from_tensor(in_w);
        in_proj.bias = Some(Param::from_tensor(in_b));

        Ok(Self {
            in_proj,
            out_proj: load_linear(
                ws,
                &format!("{prefix}.self_attn.out_proj"),
                GSV_T2S_DIM,
                GSV_T2S_DIM,
                true,
                device,
            )?,
            norm1: load_layer_norm(
                ws,
                &format!("{prefix}.norm1"),
                GSV_T2S_DIM,
                T2S_NORM_EPS,
                device,
            )?,
            linear1: load_linear(
                ws,
                &format!("{prefix}.linear1"),
                GSV_T2S_DIM,
                GSV_T2S_FFN,
                true,
                device,
            )?,
            linear2: load_linear(
                ws,
                &format!("{prefix}.linear2"),
                GSV_T2S_FFN,
                GSV_T2S_DIM,
                true,
                device,
            )?,
            norm2: load_layer_norm(
                ws,
                &format!("{prefix}.norm2"),
                GSV_T2S_DIM,
                T2S_NORM_EPS,
                device,
            )?,
        })
    }

    fn max_buffer_bytes(&self) -> usize {
        linear_weight_bytes(&self.in_proj)
            .max(linear_weight_bytes(&self.out_proj))
            .max(linear_weight_bytes(&self.linear1))
            .max(linear_weight_bytes(&self.linear2))
    }

    fn forward(
        &self,
        x: Tensor<3>,
        layer_idx: usize,
        mask: Option<&Tensor<4, Bool>>,
        cache: &mut KvCache,
    ) -> Tensor<3> {
        let [b, seq_len, _] = x.dims();
        let qkv = self.in_proj.forward(x.clone());
        let (q, k, v) = if seq_len == 1 {
            let q = qkv
                .clone()
                .narrow(2, 0, GSV_T2S_DIM)
                .reshape([b, GSV_T2S_HEADS, 1, GSV_T2S_HEAD_DIM]);
            let k = qkv
                .clone()
                .narrow(2, GSV_T2S_DIM, GSV_T2S_DIM)
                .reshape([b, GSV_T2S_HEADS, 1, GSV_T2S_HEAD_DIM]);
            let v = qkv
                .narrow(2, GSV_T2S_DIM * 2, GSV_T2S_DIM)
                .reshape([b, GSV_T2S_HEADS, 1, GSV_T2S_HEAD_DIM]);
            (q, k, v)
        } else {
            let q = qkv
                .clone()
                .narrow(2, 0, GSV_T2S_DIM)
                .reshape([b, seq_len, GSV_T2S_HEADS, GSV_T2S_HEAD_DIM])
                .swap_dims(1, 2);
            let k = qkv
                .clone()
                .narrow(2, GSV_T2S_DIM, GSV_T2S_DIM)
                .reshape([b, seq_len, GSV_T2S_HEADS, GSV_T2S_HEAD_DIM])
                .swap_dims(1, 2);
            let v = qkv
                .narrow(2, GSV_T2S_DIM * 2, GSV_T2S_DIM)
                .reshape([b, seq_len, GSV_T2S_HEADS, GSV_T2S_HEAD_DIM])
                .swap_dims(1, 2);
            (q, k, v)
        };

        let (k_full, v_full) = cache.append(layer_idx, k, v);
        let scale = (GSV_T2S_HEAD_DIM as f32).powf(-0.5);
        let mut scores = (q * scale).matmul(k_full.swap_dims(2, 3));
        if let Some(m) = mask {
            scores = scores.mask_fill(m.clone(), f32::NEG_INFINITY);
        }
        let probs = softmax(scores, 3);
        let attn = if seq_len == 1 {
            probs.matmul(v_full).reshape([b, 1, GSV_T2S_DIM])
        } else {
            probs
                .matmul(v_full)
                .swap_dims(1, 2)
                .reshape([b, seq_len, GSV_T2S_DIM])
        };

        // Post-LN residual block matching upstream `nn.TransformerEncoderLayer(norm_first=False)`
        let h = self.norm1.forward(x + self.out_proj.forward(attn));
        let ffn = self.linear2.forward(relu(self.linear1.forward(h.clone())));
        self.norm2.forward(h + ffn)
    }
}

/// Pure-Rust Burn `0.22.1` `s1v3` Text2Semantic autoregressive decoder.
#[derive(Debug, Clone)]
pub struct T2sDecoder {
    bert_proj_bias: Tensor<3>, // [1, 1, 512] (non-zero! L2 = 45.748692)
    ar_text_embedding: Embedding,
    ar_audio_embedding: Embedding,
    text_pos_alpha: f32,
    audio_pos_alpha: f32,
    pe_table: Vec<f32>,
    layers: Vec<T2sLayer>,
    ar_predict_layer: Linear,
}

impl T2sDecoder {
    /// Load `s1v3` T2S weights from `ws` using `prefix` (`""` or `"t2s."`).
    pub fn load(ws: &mut dyn WeightSource, prefix: &str, device: &Device) -> Result<Self> {
        let bert_proj_bias = ws
            .tensor_1d(&format!("{prefix}bert_proj.bias"), GSV_T2S_DIM, device)?
            .reshape([1, 1, GSV_T2S_DIM]);
        let ar_text_embedding = load_embedding(
            ws,
            &format!("{prefix}ar_text_embedding.word_embeddings.weight"),
            GSV_PHONE_VOCAB,
            GSV_T2S_DIM,
            device,
        )?;
        let ar_audio_embedding = load_embedding(
            ws,
            &format!("{prefix}ar_audio_embedding.word_embeddings.weight"),
            GSV_T2S_VOCAB,
            GSV_T2S_DIM,
            device,
        )?;
        let text_pos_alpha = ws
            .tensor_1d(&format!("{prefix}ar_text_position.alpha"), 1, device)?
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| crate::error::VoiceError::Safetensors(format!("text_pos_alpha: {e:?}")))?[0];
        let audio_pos_alpha = ws
            .tensor_1d(&format!("{prefix}ar_audio_position.alpha"), 1, device)?
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| crate::error::VoiceError::Safetensors(format!("audio_pos_alpha: {e:?}")))?[0];

        let mut layers = Vec::with_capacity(GSV_T2S_LAYERS);
        for i in 0..GSV_T2S_LAYERS {
            layers.push(T2sLayer::load(
                ws,
                &format!("{prefix}h.layers.{i}"),
                device,
            )?);
        }
        let ar_predict_layer = load_linear(
            ws,
            &format!("{prefix}ar_predict_layer"),
            GSV_T2S_DIM,
            GSV_T2S_VOCAB,
            false,
            device,
        )?;

        Ok(Self {
            bert_proj_bias,
            ar_text_embedding,
            ar_audio_embedding,
            text_pos_alpha,
            audio_pos_alpha,
            pe_table: build_sine_pe_table(GSV_MAX_PE_LEN, GSV_T2S_DIM),
            layers,
            ar_predict_layer,
        })
    }

    pub fn max_buffer_bytes(&self) -> usize {
        let mut max_b = linear_weight_bytes(&self.ar_predict_layer)
            .max(GSV_PHONE_VOCAB * GSV_T2S_DIM * 4)
            .max(GSV_T2S_VOCAB * GSV_T2S_DIM * 4);
        for l in &self.layers {
            max_b = max_b.max(l.max_buffer_bytes());
        }
        max_b
    }

    fn pe_slice(&self, offset: usize, len: usize, alpha: f32, device: &Device) -> Tensor<3> {
        let mut vals = Vec::with_capacity(len * GSV_T2S_DIM);
        for p in offset..(offset + len) {
            let idx = p.min(GSV_MAX_PE_LEN - 1) * GSV_T2S_DIM;
            for j in 0..GSV_T2S_DIM {
                vals.push(self.pe_table[idx + j] * alpha);
            }
        }
        Tensor::from_data(TensorData::new(vals, [1, len, GSV_T2S_DIM]), device)
    }

    /// Generate 25 Hz semantic codes given concatenated prompt+target phoneme IDs and prompt codes.
    pub fn generate_semantic(
        &self,
        all_phone_ids: &[i64],
        prompt_semantic: &[i64],
        cfg: &GptSovitsSamplingConfig,
        device: &Device,
        mut trace: Option<&mut GptSovitsStage3Trace>,
    ) -> Result<T2sOutput> {
        let x_len = all_phone_ids.len();
        let y_len = prompt_semantic.len();
        let src_len = x_len + y_len;
        let max_steps = cfg.max_steps.clamp(1, 1500);

        let x_ids = int_tensor_2d(all_phone_ids, [1, x_len], device);
        let x_emb = self.ar_text_embedding.forward(x_ids) + self.bert_proj_bias.clone();
        let x_pos = x_emb + self.pe_slice(0, x_len, self.text_pos_alpha, device);

        let y_ids = int_tensor_2d(prompt_semantic, [1, y_len], device);
        let y_emb = self.ar_audio_embedding.forward(y_ids);
        let y_pos = y_emb + self.pe_slice(0, y_len, self.audio_pos_alpha, device);

        let mut xy_pos = Tensor::cat(vec![x_pos, y_pos], 1);
        if let Some(tr) = trace.as_deref_mut() {
            tr.xy_prefill_pos = xy_pos
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| crate::error::VoiceError::Safetensors(format!("xy_prefill_pos: {e:?}")))?;
        }

        let prefill_mask = build_t2s_prefill_mask(x_len, y_len, device);
        let mut cache = KvCache::with_capacity(
            GSV_T2S_LAYERS,
            1,
            GSV_T2S_HEADS,
            src_len + max_steps + 4,
            GSV_T2S_HEAD_DIM,
            device,
        );

        let mut seen = [false; GSV_T2S_VOCAB];
        for &tok in prompt_semantic {
            if (0..GSV_T2S_VOCAB as i64).contains(&tok) {
                seen[tok as usize] = true;
            }
        }

        let mut rng = Xoshiro256StarStar::from_seed(cfg.seed);
        let mut pred_codes: Vec<i64> = Vec::with_capacity(max_steps.min(256));
        let mut eos_hit = false;
        let mut steps_executed = 0usize;

        for idx in 0..max_steps {
            steps_executed += 1;
            let mut cur = xy_pos;
            let mask_arg = if idx == 0 { Some(&prefill_mask) } else { None };
            for (li, layer) in self.layers.iter().enumerate() {
                cur = layer.forward(cur, li, mask_arg, &mut cache);
            }
            let seq_cur = cur.dims()[1];
            let last_h = cur.narrow(1, seq_cur - 1, 1);
            let logits_raw = self
                .ar_predict_layer
                .forward(last_h)
                .reshape([GSV_T2S_VOCAB])
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| crate::error::VoiceError::Safetensors(format!("t2s logits: {e:?}")))?;

            if idx < 3 {
                if let Some(tr) = trace.as_deref_mut() {
                    tr.step_raw_logits.push(logits_raw.clone());
                }
            }

            let active_len = if idx < GSV_MIN_EOS_STEP {
                GSV_T2S_VOCAB - 1
            } else {
                GSV_T2S_VOCAB
            };
            let mut work = logits_raw[..active_len].to_vec();
            apply_dedup_repetition_penalty(&mut work, &seen, cfg.repetition_penalty);

            if idx < 3 {
                if let Some(tr) = trace.as_deref_mut() {
                    tr.step_penalized_logits.push(work.clone());
                }
            }

            let argmax_tok = argmax(&work) as i64;
            let next_tok = sample_t2s_token(&work, cfg, &mut rng) as i64;
            if idx >= GSV_MIN_EOS_STEP && (argmax_tok == GSV_EOS_TOKEN || next_tok == GSV_EOS_TOKEN)
            {
                eos_hit = true;
                break;
            }

            pred_codes.push(next_tok);
            if (0..GSV_T2S_VOCAB as i64).contains(&next_tok) {
                seen[next_tok as usize] = true;
            }
            if idx + 1 >= max_steps {
                break;
            }

            let tok_t = int_tensor_2d(&[next_tok], [1, 1], device);
            let emb = self.ar_audio_embedding.forward(tok_t);
            xy_pos = emb + self.pe_slice(y_len + idx, 1, self.audio_pos_alpha, device);
        }

        if pred_codes.is_empty() {
            pred_codes.push(0);
        }

        Ok(T2sOutput {
            pred_semantic_codes: pred_codes,
            eos_hit,
            steps_executed,
        })
    }
}
