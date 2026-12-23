use serde::{Deserialize, Serialize};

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
        }
    }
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
}
