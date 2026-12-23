use burn::tensor::{Device, Int, Tensor, TensorData};
use serde::{Deserialize, Serialize};

use crate::error::{Result, VoiceError};

/// Default number of autoregressive frames buffered on GPU before one batched readback.
///
/// Tuned empirically on Firefox WebGPU (`B = 4` beat `B = 8` and `B = 16` by minimizing
/// speculative post-EOS overshoot while reducing readbacks by >60x vs per-codebook sync).
pub const DEFAULT_READBACK_BATCH_FRAMES: usize = 4;

/// Maximum `k` routed through CubeCL's direct single-pass `TopK(k)` reduction kernel on GPU.
/// Larger `k < vocab_size` uses an exact pairwise rank filter without calling `float_sort`.
pub const MAX_GPU_TOPK_DIRECT: usize = 64;

fn default_readback_batch_frames() -> usize {
    DEFAULT_READBACK_BATCH_FRAMES
}

/// Decoding parameters for M5-TTS autoregressive generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingConfig {
    pub greedy: bool,
    pub temperature: f32,
    pub topk: usize,
    pub seed: u64,
    pub min_frames: usize,
    pub max_frames: usize,
    /// Optional consecutive identical `c0` repeat guard (always ignored under `greedy`).
    pub max_silence_frames: Option<usize>,
    /// Number of frames generated per batched GPU->CPU token readback (clamped to `>= 1`).
    #[serde(default = "default_readback_batch_frames")]
    pub readback_batch_frames: usize,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            greedy: false,
            temperature: 0.9,
            topk: 10,
            seed: 42,
            min_frames: 6,
            max_frames: 400,
            max_silence_frames: None,
            readback_batch_frames: DEFAULT_READBACK_BATCH_FRAMES,
        }
    }
}

/// Decode an integer [`TensorData`] readback (`i64` or `i32` backend default) into `Vec<i64>`.
pub fn tensor_data_to_i64_vec(data: TensorData) -> Result<Vec<i64>> {
    if let Ok(v) = data.clone().try_to_vec::<i64>() {
        Ok(v)
    } else if let Ok(v) = data.try_to_vec::<i32>() {
        Ok(v.into_iter().map(|x| x as i64).collect())
    } else {
        Err(VoiceError::Safetensors(
            "unexpected integer tensor dtype (expected i64 or i32)".to_string(),
        ))
    }
}

fn sample_full_vocab_gpu(logits: &Tensor<2>, temperature: f32, u: f32) -> Tensor<1, Int> {
    let vocab_size = logits.dims()[1];
    let max_val = logits.clone().max_dim(1).clamp_min(-1e30);
    let weights = ((logits.clone() - max_val) / temperature).exp();
    let cdf = weights.cumsum(1);
    let sum = cdf.clone().narrow(1, vocab_size - 1, 1);
    let target = sum.clone() * u;
    let valid = sum.greater_elem(0.0).int();
    (cdf.lower_equal(target).int().sum_dim(1) * valid)
        .clamp(0, (vocab_size - 1) as i64)
        .reshape([1])
}

/// Select one token ID (`Tensor<1, Int>` shaped `[1]`) completely on device with zero readback.
///
/// Avoids Burn's default `float_sort` fallback (which calls `try_read_sync` and panics on
/// browser WebGPU): `k <= MAX_GPU_TOPK_DIRECT` uses `topk_with_indices` (single-pass GPU kernel
/// in CubeCL), `k >= vocab_size` samples full-vocab CDF directly, and intermediate `k` uses an
/// exact pairwise rank mask with lower-index tie breaking.
pub fn sample_logits_gpu(
    logits: &Tensor<2>,
    cfg: &SamplingConfig,
    rng: &mut Xoshiro256StarStar,
    device: &Device,
) -> Tensor<1, Int> {
    if cfg.greedy || cfg.temperature <= 0.0 {
        return logits.clone().argmax(1).reshape([1]);
    }

    let vocab_size = logits.dims()[1];
    let k = cfg.topk.clamp(1, vocab_size);
    let u = (rng.next_f64() as f32).clamp(0.0, f32::from_bits(1.0f32.to_bits() - 1));

    if k == 1 {
        return logits.clone().argmax(1).reshape([1]);
    }

    if k <= MAX_GPU_TOPK_DIRECT {
        let (top_vals, top_idx) = logits.clone().topk_with_indices(k, 1); // [1, k]
        let max_val = top_vals.clone().narrow(1, 0, 1).clamp_min(-1e30);
        let weights = ((top_vals - max_val) / cfg.temperature).exp();
        let cdf = weights.cumsum(1);
        let sum = cdf.clone().narrow(1, k - 1, 1);
        let target = sum.clone() * u;
        let valid = sum.greater_elem(0.0).int();
        let slot = (cdf.lower_equal(target).int().sum_dim(1) * valid)
            .clamp(0, (k - 1) as i64)
            .reshape([1]);
        return top_idx.reshape([k]).select(0, slot).reshape([1]);
    }

    if k >= vocab_size {
        return sample_full_vocab_gpu(logits, cfg.temperature, u);
    }

    // Intermediate top-k (64 < k < vocab_size): exact descending rank filter on device without sort.
    let row = logits.clone().reshape([vocab_size, 1]).expand([vocab_size, vocab_size]);
    let col = logits.clone().reshape([1, vocab_size]).expand([vocab_size, vocab_size]);
    let idx = Tensor::<1, Int>::arange(0..vocab_size as i64, device);
    let idx_row = idx.clone().reshape([vocab_size, 1]).expand([vocab_size, vocab_size]);
    let idx_col = idx.reshape([1, vocab_size]).expand([vocab_size, vocab_size]);
    let beats = col.clone().greater(row.clone()).int()
        + col.equal(row).int() * idx_col.lower(idx_row).int();
    let rank = beats.sum_dim(1).reshape([1, vocab_size]);
    let masked = logits
        .clone()
        .mask_fill(rank.greater_equal_elem(k as i64), f32::NEG_INFINITY);
    sample_full_vocab_gpu(&masked, cfg.temperature, u)
}

/// Select one token ID (`Tensor<1, Int>` shaped `[1]`) completely on device with zero readback,
/// supporting combined `top_k` and nucleus (`top_p`) filtering without calling `float_sort`.
pub fn sample_logits_topk_topp_gpu(
    logits: &Tensor<2>,
    do_sample: bool,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut Xoshiro256StarStar,
    device: &Device,
) -> Tensor<1, Int> {
    if !do_sample || temperature <= 0.0 {
        return logits.clone().argmax(1).reshape([1]);
    }
    let vocab_size = logits.dims()[1];
    let eff_k = if top_k == 0 {
        vocab_size
    } else {
        top_k.clamp(1, vocab_size)
    };
    if top_p <= 0.0 || top_p >= 1.0 {
        let cfg = SamplingConfig {
            greedy: false,
            temperature,
            topk: eff_k,
            ..Default::default()
        };
        return sample_logits_gpu(logits, &cfg, rng, device);
    }

    let u = (rng.next_f64() as f32).clamp(0.0, f32::from_bits(1.0f32.to_bits() - 1));
    if eff_k == 1 {
        return logits.clone().argmax(1).reshape([1]);
    }

    if eff_k <= MAX_GPU_TOPK_DIRECT {
        let (top_vals, top_idx) = logits.clone().topk_with_indices(eff_k, 1); // [1, k]
        let max_val = top_vals.clone().narrow(1, 0, 1).clamp_min(-1e30);
        let weights = ((top_vals - max_val) / temperature).exp();
        let cdf = weights.clone().cumsum(1);
        let sum = cdf.clone().narrow(1, eff_k - 1, 1);
        // `cdf_before[0] == 0.0`, so `cdf_before > sum * top_p` always retains at least slot 0.
        let cdf_before = cdf - weights.clone();
        let kept_weights = weights.mask_fill(cdf_before.greater(sum * top_p), 0.0);
        let kept_cdf = kept_weights.cumsum(1);
        let kept_sum = kept_cdf.clone().narrow(1, eff_k - 1, 1);
        let target = kept_sum.clone() * u;
        let valid = kept_sum.greater_elem(0.0).int();
        let slot = (kept_cdf.lower_equal(target).int().sum_dim(1) * valid)
            .clamp(0, (eff_k - 1) as i64)
            .reshape([1]);
        return top_idx.reshape([eff_k]).select(0, slot).reshape([1]);
    }

    // Intermediate/full vocab with nucleus filtering: pairwise descending precedence on GPU (no sort).
    let row = logits
        .clone()
        .reshape([vocab_size, 1])
        .expand([vocab_size, vocab_size]);
    let col = logits
        .clone()
        .reshape([1, vocab_size])
        .expand([vocab_size, vocab_size]);
    let idx = Tensor::<1, Int>::arange(0..vocab_size as i64, device);
    let idx_row = idx
        .clone()
        .reshape([vocab_size, 1])
        .expand([vocab_size, vocab_size]);
    let idx_col = idx.reshape([1, vocab_size]).expand([vocab_size, vocab_size]);
    let beats = col.clone().greater(row.clone()).int()
        + col.equal(row).int() * idx_col.lower(idx_row).int();
    let masked = if eff_k < vocab_size {
        let rank = beats.clone().sum_dim(1).reshape([1, vocab_size]);
        logits
            .clone()
            .mask_fill(rank.greater_equal_elem(eff_k as i64), f32::NEG_INFINITY)
    } else {
        logits.clone()
    };
    let max_val = masked.clone().max_dim(1).clamp_min(-1e30);
    let weights = ((masked - max_val) / temperature).exp();
    let sum = weights.clone().sum_dim(1);
    let w_col = weights
        .clone()
        .reshape([1, vocab_size])
        .expand([vocab_size, vocab_size]);
    let cdf_before = (w_col * beats.float()).sum_dim(1).reshape([1, vocab_size]);
    let kept_weights = weights.mask_fill(cdf_before.greater(sum * top_p), 0.0);
    let kept_cdf = kept_weights.cumsum(1);
    let kept_sum = kept_cdf.clone().narrow(1, vocab_size - 1, 1);
    let target = kept_sum.clone() * u;
    let valid = kept_sum.greater_elem(0.0).int();
    (kept_cdf.lower_equal(target).int().sum_dim(1) * valid)
        .clamp(0, (vocab_size - 1) as i64)
        .reshape([1])
}

/// Fast CPU `f32` top-k + nucleus (`top_p`) sampler matching [`sample_logits_topk_topp_gpu`].
pub fn sample_logits_topk_topp_host_f32(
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
    let vocab_size = logits.len();
    if vocab_size == 0 {
        return 0;
    }
    let eff_k = if top_k == 0 {
        vocab_size
    } else {
        top_k.clamp(1, vocab_size)
    };
    let u = (rng.next_f64() as f32).clamp(0.0, f32::from_bits(1.0f32.to_bits() - 1));
    if eff_k == 1 {
        return argmax(logits);
    }

    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    let cmp = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    if eff_k < indexed.len() {
        indexed.select_nth_unstable_by(eff_k - 1, cmp);
        indexed.truncate(eff_k);
    }
    indexed.sort_by(cmp);

    let use_vocab_order = eff_k > MAX_GPU_TOPK_DIRECT;
    let max_val = indexed[0].1.max(-1e30);
    let mut weights: Vec<f32> = indexed
        .iter()
        .map(|&(_, v)| ((v - max_val) / temperature).exp())
        .collect();
    let sum: f32 = weights.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return 0;
    }

    if top_p > 0.0 && top_p < 1.0 {
        let cutoff = sum * top_p;
        let mut cdf = 0.0f32;
        for w in &mut weights {
            let cdf_before = cdf;
            cdf += *w;
            if cdf_before > cutoff {
                *w = 0.0;
            }
        }
    }

    if use_vocab_order {
        let mut pairs: Vec<(usize, f32)> = indexed
            .iter()
            .zip(weights.iter())
            .map(|(&(id, _), &w)| (id, w))
            .collect();
        pairs.sort_unstable_by_key(|&(id, _)| id);
        let kept_sum: f32 = pairs.iter().map(|&(_, w)| w).sum();
        if kept_sum <= 0.0 || !kept_sum.is_finite() {
            return 0;
        }
        let target = kept_sum * u;
        let mut cdf = 0.0f32;
        let mut last_kept = 0usize;
        let mut count_le = 0usize;
        // Count vocab indices whose full-vocab cumulative sum <= target.
        let mut full_w = vec![0.0f32; vocab_size];
        for (id, w) in pairs {
            full_w[id] = w;
            if w > 0.0 {
                last_kept = id;
            }
        }
        for w in full_w {
            cdf += w;
            if cdf <= target {
                count_le += 1;
            }
        }
        let _ = last_kept;
        return count_le.min(vocab_size - 1);
    }

    let kept_sum: f32 = weights.iter().sum();
    if kept_sum <= 0.0 || !kept_sum.is_finite() {
        return 0;
    }
    let target = kept_sum * u;
    let mut cdf = 0.0f32;
    let mut slot = 0usize;
    for &w in &weights {
        cdf += w;
        if cdf <= target {
            slot += 1;
        }
    }
    indexed[slot.min(eff_k - 1)].0
}

/// Deterministic Xoshiro256** PRNG seeded through SplitMix64.
#[derive(Debug, Clone)]
pub struct Xoshiro256StarStar {
    state: [u64; 4],
}

impl Xoshiro256StarStar {
    pub fn from_seed(seed: u64) -> Self {
        let mut z = seed;
        let mut next_sm = || {
            z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        };
        Self {
            state: [next_sm(), next_sm(), next_sm(), next_sm()],
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let result = (self.state[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Uniform float in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Return index of the maximum finite element (first index on ties, matching PyTorch `argmax`).
pub fn argmax(logits: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

/// Sample one token ID using greedy argmax or deterministic top-k/temperature softmax.
pub fn sample_logits(
    logits: &[f32],
    cfg: &SamplingConfig,
    rng: &mut Xoshiro256StarStar,
) -> usize {
    if cfg.greedy || cfg.temperature <= 0.0 {
        return argmax(logits);
    }

    let temp = cfg.temperature as f64;
    let k = cfg.topk.clamp(1, logits.len());
    let mut indexed: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v as f64 / temp))
        .collect();
    let cmp = |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    if k < indexed.len() {
        indexed.select_nth_unstable_by(k - 1, cmp);
        indexed.truncate(k);
    }
    indexed.sort_by(cmp);

    let max_logit = indexed[0].1;
    let mut weights = Vec::with_capacity(k);
    let mut sum = 0.0f64;
    for &(_, val) in &indexed {
        let w = (val - max_logit).exp();
        weights.push(w);
        sum += w;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return indexed[0].0;
    }

    let target = rng.next_f64() * sum;
    let mut cdf = 0.0f64;
    for (slot, &w) in weights.iter().enumerate() {
        cdf += w;
        if target < cdf {
            return indexed[slot].0;
        }
    }
    indexed[k - 1].0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_selects_argmax_first_tie() {
        let logits = vec![-1.0f32, 2.5, 2.5, 0.3];
        let cfg = SamplingConfig {
            greedy: true,
            ..Default::default()
        };
        let mut rng = Xoshiro256StarStar::from_seed(42);
        assert_eq!(sample_logits(&logits, &cfg, &mut rng), 1);
    }

    #[test]
    fn seeded_topk_is_deterministic() {
        let logits = vec![0.1f32, 1.0, 1.2, 1.1, 0.9, -2.0];
        let cfg = SamplingConfig {
            greedy: false,
            temperature: 0.9,
            topk: 3,
            seed: 12345,
            ..Default::default()
        };
        let mut r1 = Xoshiro256StarStar::from_seed(cfg.seed);
        let mut r2 = Xoshiro256StarStar::from_seed(cfg.seed);
        let s1: Vec<usize> = (0..16).map(|_| sample_logits(&logits, &cfg, &mut r1)).collect();
        let s2: Vec<usize> = (0..16).map(|_| sample_logits(&logits, &cfg, &mut r2)).collect();
        assert_eq!(s1, s2);
        assert!(s1.iter().all(|&tok| tok == 1 || tok == 2 || tok == 3));
    }

    #[test]
    fn gpu_greedy_and_topk_sampling_match_cpu_semantics() {
        let device = crate::backend::resolve_device(crate::backend::BackendChoice::Cpu).unwrap();
        let vals = vec![-1.0f32, 2.5, 2.5, 0.3, -4.0, 1.8, 0.9, -0.5];
        let logits = Tensor::<2>::from_data(TensorData::new(vals.clone(), [1, vals.len()]), &device);

        // Greedy first-tie matching.
        let greedy_cfg = SamplingConfig {
            greedy: true,
            ..Default::default()
        };
        let mut r = Xoshiro256StarStar::from_seed(42);
        let tok = tensor_data_to_i64_vec(sample_logits_gpu(&logits, &greedy_cfg, &mut r, &device).to_data())
            .unwrap()[0];
        assert_eq!(tok, 1);

        // k=1 matches argmax and stays deterministic.
        let k1_cfg = SamplingConfig {
            greedy: false,
            temperature: 0.9,
            topk: 1,
            seed: 99,
            ..Default::default()
        };
        let mut r1 = Xoshiro256StarStar::from_seed(99);
        let t1 = tensor_data_to_i64_vec(sample_logits_gpu(&logits, &k1_cfg, &mut r1, &device).to_data())
            .unwrap()[0];
        assert_eq!(t1, 1);

        // Direct top-k (k=3) matches CPU sample_logits exactly for repeated draws.
        let k3_cfg = SamplingConfig {
            greedy: false,
            temperature: 0.9,
            topk: 3,
            seed: 12345,
            ..Default::default()
        };
        let mut rg = Xoshiro256StarStar::from_seed(12345);
        let mut rc = Xoshiro256StarStar::from_seed(12345);
        for _ in 0..16 {
            let tg =
                tensor_data_to_i64_vec(sample_logits_gpu(&logits, &k3_cfg, &mut rg, &device).to_data())
                    .unwrap()[0] as usize;
            let tc = sample_logits(&vals, &k3_cfg, &mut rc);
            assert_eq!(tg, tc);
        }

        // Full vocab (k >= V) and intermediate k (64 < k < V) sample from the exact same
        // top-k categorical distribution in vocab-index order (avoiding `float_sort`).
        let cpu_vocab_order_topk = |vals: &[f32], k: usize, temp: f32, u: f32| -> usize {
            let mut order: Vec<(usize, f32)> = vals.iter().copied().enumerate().collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let keep: std::collections::HashSet<usize> =
                order.into_iter().take(k).map(|(i, _)| i).collect();
            let max_v = vals
                .iter()
                .enumerate()
                .filter(|(i, _)| keep.contains(i))
                .map(|(_, &v)| v)
                .fold(-1e30f32, f32::max);
            let weights: Vec<f32> = vals
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    if keep.contains(&i) {
                        ((v - max_v) / temp).exp()
                    } else {
                        0.0
                    }
                })
                .collect();
            let sum: f32 = weights.iter().sum();
            let target = sum * u;
            let mut cdf = 0.0f32;
            let mut slot = 0usize;
            for w in &weights {
                cdf += *w;
                if cdf <= target {
                    slot += 1;
                }
            }
            slot.min(vals.len() - 1)
        };

        let kv_cfg = SamplingConfig {
            greedy: false,
            temperature: 0.9,
            topk: vals.len(),
            seed: 77,
            ..Default::default()
        };
        let mut rg = Xoshiro256StarStar::from_seed(77);
        let mut rc = Xoshiro256StarStar::from_seed(77);
        for _ in 0..12 {
            // k == 8 <= MAX_GPU_TOPK_DIRECT, so sample_logits_gpu uses descending TopK order.
            let tg =
                tensor_data_to_i64_vec(sample_logits_gpu(&logits, &kv_cfg, &mut rg, &device).to_data())
                    .unwrap()[0] as usize;
            let tc = sample_logits(&vals, &kv_cfg, &mut rc);
            assert_eq!(tg, tc);
        }

        // Direct full-vocab CDF helper uses vocab-index order.
        let mut rc = Xoshiro256StarStar::from_seed(77);
        for _ in 0..12 {
            let u = (rc.next_f64() as f32).clamp(0.0, f32::from_bits(1.0f32.to_bits() - 1));
            let tg = tensor_data_to_i64_vec(sample_full_vocab_gpu(&logits, 0.9, u).to_data())
                .unwrap()[0] as usize;
            let exp = cpu_vocab_order_topk(&vals, vals.len(), 0.9, u);
            assert_eq!(tg, exp);
        }

        // Intermediate k path (64 < k < V) with synthetic 96-vocab logits matches exact vocab-order top-k.
        let big_vals: Vec<f32> = (0..96).map(|i| ((i as f32) * 0.31).sin() * 2.0).collect();
        let big_logits =
            Tensor::<2>::from_data(TensorData::new(big_vals.clone(), [1, big_vals.len()]), &device);
        let k70_cfg = SamplingConfig {
            greedy: false,
            temperature: 0.9,
            topk: 70,
            seed: 2026,
            ..Default::default()
        };
        let mut rg = Xoshiro256StarStar::from_seed(2026);
        let mut rc = Xoshiro256StarStar::from_seed(2026);
        for _ in 0..16 {
            let u = (rc.next_f64() as f32).clamp(0.0, f32::from_bits(1.0f32.to_bits() - 1));
            let tg = tensor_data_to_i64_vec(
                sample_logits_gpu(&big_logits, &k70_cfg, &mut rg, &device).to_data(),
            )
            .unwrap()[0] as usize;
            let exp = cpu_vocab_order_topk(&big_vals, 70, 0.9, u);
            assert_eq!(tg, exp);
        }

        // All -inf logits must return finite index 0 without NaN panic.
        let neg_inf =
            Tensor::<2>::from_data(TensorData::new(vec![f32::NEG_INFINITY; 8], [1, 8]), &device);
        let mut r_inf = Xoshiro256StarStar::from_seed(7);
        let t_inf =
            tensor_data_to_i64_vec(sample_logits_gpu(&neg_inf, &k3_cfg, &mut r_inf, &device).to_data())
                .unwrap()[0];
        assert_eq!(t_inf, 0);
    }

    #[test]
    fn gpu_and_host_topk_topp_match_across_cutoffs() {
        let device = crate::backend::resolve_device(crate::backend::BackendChoice::Cpu).unwrap();
        let vals: Vec<f32> = (0..96)
            .map(|i| ((i as f32) * 0.27).sin() * 2.5 + ((i as f32) * 0.09).cos())
            .collect();
        let logits = Tensor::<2>::from_data(TensorData::new(vals.clone(), [1, vals.len()]), &device);

        for (top_k, top_p) in [(50, 1.0f32), (50, 0.9), (50, 0.5), (50, 0.01), (80, 0.85)] {
            let mut rg = Xoshiro256StarStar::from_seed(1337);
            let mut rh = Xoshiro256StarStar::from_seed(1337);
            for _ in 0..12 {
                let tg = tensor_data_to_i64_vec(
                    sample_logits_topk_topp_gpu(&logits, true, 0.9, top_k, top_p, &mut rg, &device)
                        .to_data(),
                )
                .unwrap()[0] as usize;
                let th = sample_logits_topk_topp_host_f32(&vals, true, 0.9, top_k, top_p, &mut rh);
                assert_eq!(tg, th, "mismatch for top_k={top_k} top_p={top_p}");
            }
        }
        // Greedy ignores top_p and matches argmax.
        let mut rg = Xoshiro256StarStar::from_seed(1);
        let mut rh = Xoshiro256StarStar::from_seed(1);
        let tg = tensor_data_to_i64_vec(
            sample_logits_topk_topp_gpu(&logits, false, 0.9, 50, 0.5, &mut rg, &device).to_data(),
        )
        .unwrap()[0] as usize;
        let th = sample_logits_topk_topp_host_f32(&vals, false, 0.9, 50, 0.5, &mut rh);
        assert_eq!(tg, th);
        assert_eq!(tg, argmax(&vals));
    }
}
