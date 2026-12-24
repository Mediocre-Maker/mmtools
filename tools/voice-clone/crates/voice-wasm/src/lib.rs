//! Browser WebAssembly (`wasm32-unknown-unknown`) bindings for `voice-clone`.
//!
//! Exposes asynchronous WebGPU (`burn-wgpu`) initialization with `burn-flex` CPU
//! fallback, incremental one-shard-at-a-time model loading (`push_codec_shard` /
//! `push_lm_shard`), and async WAV synthesis returning a zero-copy `Uint8Array`
//! plus structured telemetry.

use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};

pub use voice_core::codec_12hz::SHARED_CODEC_12HZ_SHA256;
pub use voice_core::{
    DEFAULT_READBACK_BATCH_FRAMES, GSV_SAMPLE_RATE_32K, HOP_LENGTH, MAX_TENSOR_BUFFER_BYTES,
    SAMPLE_RATE,
};

/// Canonical error prefix emitted when synthesis stops due to cooperative cancellation.
pub const SYNTHESIS_CANCELLED_CODE: &str = "SYNTHESIS_CANCELLED";

/// Minimum WebGPU buffer size / storage binding size required by the tiled Q4/Q8/F16 packages
/// (including Qwen3-TTS-0.6B's fused `gate_up_proj` runtime buffer of 24 MiB).
pub const MIN_REQUIRED_GPU_BUFFER_BYTES: u64 = 24 * 1024 * 1024;

/// Supported model identifiers exposed to browser JS callers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WasmModelKind {
    #[serde(rename = "m5-tts-50m")]
    M5Tts50m,
    #[serde(rename = "qwen3-tts-0.6b")]
    Qwen3Tts06b,
    #[serde(rename = "gpt-sovits-v2proplus")]
    GptSovitsV2ProPlus,
}

impl WasmModelKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::M5Tts50m => "m5-tts-50m",
            Self::Qwen3Tts06b => "qwen3-tts-0.6b",
            Self::GptSovitsV2ProPlus => "gpt-sovits-v2proplus",
        }
    }
}

/// Parse a model ID string passed from JavaScript.
pub fn parse_model_kind(raw: &str) -> Result<WasmModelKind, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "m5-tts-50m" | "m5" | "m5-tts" => Ok(WasmModelKind::M5Tts50m),
        "qwen3-tts-0.6b" | "qwen3" | "qwen3-tts" => Ok(WasmModelKind::Qwen3Tts06b),
        "gpt-sovits-v2proplus" | "gpt-sovits" | "gptsovits" | "gsv" | "v2proplus" => {
            Ok(WasmModelKind::GptSovitsV2ProPlus)
        }
        other => Err(format!(
            "unsupported model `{other}` (expected m5-tts-50m|qwen3-tts-0.6b|gpt-sovits-v2proplus)"
        )),
    }
}

/// Supported Qwen3-TTS cloning modes exposed to browser JS callers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WasmCloneMode {
    Xvector,
    Icl,
}

impl WasmCloneMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Xvector => "xvector",
            Self::Icl => "icl",
        }
    }
}

/// Parse a Qwen3 clone mode string passed from JavaScript.
pub fn parse_clone_mode(raw: &str) -> Result<WasmCloneMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "xvector" | "x-vector" | "x_vector" => Ok(WasmCloneMode::Xvector),
        "icl" => Ok(WasmCloneMode::Icl),
        other => Err(format!(
            "unsupported clone mode `{other}` (expected xvector|icl)"
        )),
    }
}

/// Returns the crate metadata version.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Requested execution backend parsed from JS (`"auto" | "webgpu" | "cpu"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RequestedBackend {
    Auto,
    WebGpu,
    Cpu,
}

impl RequestedBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::WebGpu => "webgpu",
            Self::Cpu => "cpu",
        }
    }
}

/// Parse a backend string passed from JavaScript.
pub fn parse_backend_request(raw: &str) -> Result<RequestedBackend, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => Ok(RequestedBackend::Auto),
        "webgpu" | "wgpu" | "gpu" => Ok(RequestedBackend::WebGpu),
        "cpu" | "flex" => Ok(RequestedBackend::Cpu),
        other => Err(format!(
            "unsupported backend `{other}` (expected auto|webgpu|cpu)"
        )),
    }
}

/// Lowercase hex-encoded SHA-256 digest helper used for WAV telemetry verification.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use core::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn default_max_frames() -> usize {
    400
}

fn default_readback_batch_frames() -> usize {
    DEFAULT_READBACK_BATCH_FRAMES
}

fn deserialize_optional_max_frames<'de, D>(deserializer: D) -> Result<usize, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<usize>::deserialize(deserializer)?.unwrap_or_else(default_max_frames))
}

fn deserialize_optional_batch_frames<'de, D>(deserializer: D) -> Result<usize, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<usize>::deserialize(deserializer)?.unwrap_or_else(default_readback_batch_frames))
}

fn default_clone_mode() -> String {
    "xvector".to_string()
}

fn default_top_p() -> f32 {
    1.0
}

fn default_repetition_penalty() -> f32 {
    1.05
}

fn default_subtalker_temperature() -> f32 {
    0.9
}

fn default_subtalker_top_k() -> usize {
    50
}

fn default_ref_lang() -> String {
    "auto".to_string()
}

fn default_noise_scale() -> f32 {
    0.5
}

fn default_speed() -> f32 {
    1.0
}

/// JSON synthesis options passed to `WasmVoiceEngine::synthesize_wav` and
/// `WasmVoiceEngine::synthesize_wav_with_callbacks`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct WasmSynthOptions {
    #[serde(
        default = "default_clone_mode",
        alias = "cloneMode",
        alias = "clone_mode"
    )]
    pub mode: String,
    pub lang: String,
    #[serde(default = "default_ref_lang", alias = "refLang", alias = "ref_lang")]
    pub ref_lang: String,
    pub accent: String,
    pub greedy: bool,
    pub temperature: f32,
    #[serde(alias = "topK", alias = "top_k")]
    pub topk: usize,
    #[serde(default = "default_top_p", alias = "topP", alias = "top_p")]
    pub top_p: f32,
    #[serde(
        default = "default_repetition_penalty",
        alias = "repetitionPenalty",
        alias = "repetition_penalty"
    )]
    pub repetition_penalty: f32,
    #[serde(
        default = "default_noise_scale",
        alias = "noiseScale",
        alias = "noise_scale"
    )]
    pub noise_scale: f32,
    #[serde(default = "default_speed")]
    pub speed: f32,
    #[serde(
        default = "default_subtalker_temperature",
        alias = "subtalkerTemperature",
        alias = "subtalker_temperature"
    )]
    pub subtalker_temperature: f32,
    #[serde(
        default = "default_subtalker_top_k",
        alias = "subtalkerTopK",
        alias = "subtalker_top_k"
    )]
    pub subtalker_top_k: usize,
    #[serde(
        alias = "noSubtalkerDosample",
        alias = "no_subtalker_dosample"
    )]
    pub no_subtalker_dosample: bool,
    pub seed: u64,
    #[serde(alias = "min_frames")]
    pub min_frames: usize,
    #[serde(
        default = "default_max_frames",
        alias = "max_frames",
        deserialize_with = "deserialize_optional_max_frames"
    )]
    pub max_frames: usize,
    #[serde(alias = "max_silence_frames")]
    pub max_silence_frames: Option<usize>,
    #[serde(
        default = "default_readback_batch_frames",
        alias = "batchFrames",
        alias = "batch_frames",
        alias = "readback_batch_frames",
        deserialize_with = "deserialize_optional_batch_frames"
    )]
    pub readback_batch_frames: usize,
    #[serde(alias = "trim_ref_silence")]
    pub trim_ref_silence: bool,
}

impl Default for WasmSynthOptions {
    fn default() -> Self {
        Self {
            mode: default_clone_mode(),
            lang: "auto".to_string(),
            ref_lang: default_ref_lang(),
            accent: String::new(),
            greedy: false,
            temperature: 0.9,
            topk: 10,
            top_p: default_top_p(),
            repetition_penalty: default_repetition_penalty(),
            noise_scale: default_noise_scale(),
            speed: default_speed(),
            subtalker_temperature: default_subtalker_temperature(),
            subtalker_top_k: default_subtalker_top_k(),
            no_subtalker_dosample: false,
            seed: 42,
            min_frames: 6,
            max_frames: default_max_frames(),
            max_silence_frames: None,
            readback_batch_frames: DEFAULT_READBACK_BATCH_FRAMES,
            trim_ref_silence: true,
        }
    }
}

/// Parse synthesis options JSON with model-specific defaults for omitted fields.
pub fn parse_synth_options_for_model(
    options_json: &str,
    model: WasmModelKind,
) -> Result<WasmSynthOptions, String> {
    let trimmed = options_json.trim();
    let mut opts: WasmSynthOptions = if trimmed.is_empty() {
        WasmSynthOptions::default()
    } else {
        serde_json::from_str(trimmed)
            .map_err(|e| format!("invalid synthesis options: {e}"))?
    };

    let raw_obj = if trimmed.is_empty() {
        None
    } else {
        serde_json::from_str::<serde_json::Value>(trimmed).ok()
    };
    let has_any = |keys: &[&str]| -> bool {
        raw_obj
            .as_ref()
            .and_then(|v| v.as_object())
            .is_some_and(|m| keys.iter().any(|k| m.contains_key(*k)))
    };

    if model == WasmModelKind::Qwen3Tts06b {
        if !has_any(&["topk", "topK", "top_k"]) {
            opts.topk = 50;
        }
        if !has_any(&["minFrames", "min_frames"]) {
            opts.min_frames = 2;
        }
    } else if model == WasmModelKind::GptSovitsV2ProPlus {
        if !has_any(&["topk", "topK", "top_k"]) {
            opts.topk = 15;
        }
        if !has_any(&["temperature"]) {
            opts.temperature = 1.0;
        }
        if !has_any(&["repetitionPenalty", "repetition_penalty"]) {
            opts.repetition_penalty = 1.35;
        }
        if !has_any(&["maxFrames", "max_frames"]) {
            opts.max_frames = 300;
        }
        if !has_any(&["noiseScale", "noise_scale"]) {
            opts.noise_scale = 0.5;
        }
        if !has_any(&["speed"]) {
            opts.speed = 1.0;
        }
    }

    validate_synth_options(&opts)?;
    Ok(opts)
}

/// Validate user-supplied synthesis options prior to running inference.
pub fn validate_synth_options(opts: &WasmSynthOptions) -> Result<(), String> {
    parse_clone_mode(&opts.mode)?;
    if !opts.temperature.is_finite() || !(0.0..=5.0).contains(&opts.temperature) {
        return Err(format!(
            "temperature must be finite and within 0.0..=5.0 (got {})",
            opts.temperature
        ));
    }
    if opts.topk == 0 {
        return Err("topK must be >= 1".to_string());
    }
    if !opts.top_p.is_finite() || !(0.0..=1.0).contains(&opts.top_p) {
        return Err(format!(
            "topP must be finite and within 0.0..=1.0 (got {})",
            opts.top_p
        ));
    }
    if !opts.repetition_penalty.is_finite() || opts.repetition_penalty <= 0.0 {
        return Err(format!(
            "repetitionPenalty must be finite and > 0.0 (got {})",
            opts.repetition_penalty
        ));
    }
    if !opts.noise_scale.is_finite() || !(0.0..=2.0).contains(&opts.noise_scale) {
        return Err(format!(
            "noiseScale must be finite and within 0.0..=2.0 (got {})",
            opts.noise_scale
        ));
    }
    if !opts.speed.is_finite() || !(0.25..=4.0).contains(&opts.speed) {
        return Err(format!(
            "speed must be finite and within 0.25..=4.0 (got {})",
            opts.speed
        ));
    }
    if !opts.subtalker_temperature.is_finite()
        || !(0.0..=5.0).contains(&opts.subtalker_temperature)
    {
        return Err(format!(
            "subtalkerTemperature must be finite and within 0.0..=5.0 (got {})",
            opts.subtalker_temperature
        ));
    }
    if opts.subtalker_top_k == 0 {
        return Err("subtalkerTopK must be >= 1".to_string());
    }
    if opts.max_frames == 0 {
        return Err("maxFrames must be >= 1".to_string());
    }
    Ok(())
}

/// Serializable adapter diagnostics returned in `runtime_info()` and synthesis telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WasmAdapterInfo {
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub device_type: String,
    pub backend: String,
    pub max_storage_buffer_binding_size: u64,
    pub max_buffer_size: u64,
}

/// Runtime backend selection summary returned by `WasmVoiceEngine::runtime_info()`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WasmRuntimeInfo {
    pub requested_backend: String,
    pub backend: String,
    pub fallback_reason: Option<String>,
    pub adapter_info: Option<WasmAdapterInfo>,
    pub wasm_memory_bytes: usize,
    pub shared_codec_12hz_sha256: String,
}

/// Per-synthesis metrics emitted by `WasmVoiceEngine::synthesize_wav*`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WasmSynthMetrics {
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    pub backend: String,
    pub lang: String,
    pub ref_frames: usize,
    pub frames: usize,
    pub frames_generated: usize,
    pub eos_hit: bool,
    pub silence_guard_triggered: bool,
    pub lm_readbacks: usize,
    pub lm_batch_frames: usize,
    pub greedy: bool,
    pub temperature: f32,
    pub top_k: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f32>,
    pub seed: u64,
    pub max_frames: usize,
    pub encode_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker_encoder_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub codec_encode_ms: Option<f64>,
    pub lm_ms: f64,
    pub decode_ms: f64,
    pub total_infer_ms: f64,
    pub audio_duration_sec: f64,
    pub rtf: f64,
    pub sample_rate: u32,
    pub num_samples: usize,
    pub rms_dbfs: f64,
    pub peak_dbfs: f64,
    pub clipping_samples: usize,
    pub wav_sha256: String,
    pub wasm_memory_bytes: usize,
    pub peak_wasm_bytes: usize,
    pub max_tensor_buffer_bytes: usize,
    pub host_embedding_bytes: usize,
}

#[cfg(target_arch = "wasm32")]
mod wasm_bindings {
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicBool, Ordering};

    use js_sys::{Object, Reflect, Uint8Array};
    use voice_core::backend::{init_wgpu_device_async, resolve_device, BackendChoice, WgpuAdapterMetadata};
    use voice_core::codec_12hz::{Codec12Hz, CodecPackageLoader};
    use voice_core::m5_tts::{ConditioningConfig, M5Config, M5PackageLoader, M5Tts};
    use voice_core::package::{PackageManifest, PackageTensorAccumulator, GSV_STAGE_ORDER};
    use voice_core::{
        compute_audio_metrics, compute_kaldi_fbank_80, compute_linear_spectrogram_32k,
        decode_qwen3_waveform_async, encode_wav_pcm16_bytes, gsv_preprocess_text,
        gsv_zero_bert_shape, read_wav_gsv_reference_from_bytes, read_wav_mono_24k_from_bytes,
        resolve_gsv_g2p_lang, resolve_lang_tag, resolve_qwen3_language, slice_spec_704,
        ERes2NetV2, GptSovitsConfig, GptSovitsSamplingConfig, GsvStage2Hubert, Qwen3CloneMode,
        Qwen3Config, Qwen3PackageLoader, Qwen3SamplingConfig, Qwen3Tts, SamplingConfig,
        SoVitsDecoder, T2sDecoder, VoiceError,
    };
    use wasm_bindgen::prelude::*;

    use super::*;

    struct CachedWgpuState {
        meta: WgpuAdapterMetadata,
    }

    thread_local! {
        static PANIC_HOOK_SET: RefCell<bool> = const { RefCell::new(false) };
        static WGPU_INIT_STATE: RefCell<Option<Result<CachedWgpuState, String>>> = const { RefCell::new(None) };
    }

    fn console_error(msg: &str) {
        let global = js_sys::global();
        if let Ok(console) = Reflect::get(&global, &JsValue::from_str("console")) {
            if let Ok(error_fn) = Reflect::get(&console, &JsValue::from_str("error")) {
                if let Some(f) = error_fn.dyn_ref::<js_sys::Function>() {
                    let _ = f.call1(&console, &JsValue::from_str(msg));
                }
            }
        }
    }

    fn install_panic_hook() {
        PANIC_HOOK_SET.with(|flag| {
            let mut set = flag.borrow_mut();
            if !*set {
                *set = true;
                std::panic::set_hook(Box::new(|info| {
                    console_error(&format!("[voice-wasm panic] {info}"));
                }));
            }
        });
    }

    fn now_ms() -> f64 {
        let global = js_sys::global();
        if let Ok(perf) = Reflect::get(&global, &JsValue::from_str("performance")) {
            if !perf.is_undefined() && !perf.is_null() {
                if let Ok(now_val) = Reflect::get(&perf, &JsValue::from_str("now")) {
                    if let Some(now_fn) = now_val.dyn_ref::<js_sys::Function>() {
                        if let Ok(res) = now_fn.call0(&perf) {
                            if let Some(ms) = res.as_f64() {
                                return ms;
                            }
                        }
                    }
                }
            }
        }
        js_sys::Date::now()
    }

    fn js_err(msg: impl Into<String>) -> JsValue {
        JsValue::from_str(&msg.into())
    }

    fn js_abort_error() -> JsValue {
        let err = js_sys::Error::new(&format!("{SYNTHESIS_CANCELLED_CODE}: synthesis cancelled"));
        err.set_name("AbortError");
        err.into()
    }

    fn try_message_channel_yield() -> Option<js_sys::Promise> {
        let global = js_sys::global();
        let mc_ctor = Reflect::get(&global, &JsValue::from_str("MessageChannel"))
            .ok()?
            .dyn_into::<js_sys::Function>()
            .ok()?;
        let channel = Reflect::construct(&mc_ctor, &js_sys::Array::new()).ok()?;
        let port1 = Reflect::get(&channel, &JsValue::from_str("port1")).ok()?;
        let port2 = Reflect::get(&channel, &JsValue::from_str("port2")).ok()?;
        let post = Reflect::get(&port2, &JsValue::from_str("postMessage"))
            .ok()?
            .dyn_into::<js_sys::Function>()
            .ok()?;
        let close1 = Reflect::get(&port1, &JsValue::from_str("close"))
            .ok()
            .and_then(|v| v.dyn_into::<js_sys::Function>().ok());
        let close2 = Reflect::get(&port2, &JsValue::from_str("close"))
            .ok()
            .and_then(|v| v.dyn_into::<js_sys::Function>().ok());
        let p = js_sys::Promise::new(&mut |resolve, _reject| {
            let p1 = port1.clone();
            let p2 = port2.clone();
            let c1 = close1.clone();
            let c2 = close2.clone();
            let cb = Closure::once_into_js(move || {
                let _ = Reflect::set(&p1, &JsValue::from_str("onmessage"), &JsValue::NULL);
                if let Some(f) = c1 {
                    let _ = f.call0(&p1);
                }
                if let Some(f) = c2 {
                    let _ = f.call0(&p2);
                }
                let _ = resolve.call0(&JsValue::UNDEFINED);
            });
            let _ = Reflect::set(&port1, &JsValue::from_str("onmessage"), &cb);
            let _ = post.call1(&port2, &JsValue::UNDEFINED);
        });
        Some(p)
    }

    async fn yield_macrotask_js() {
        let promise = try_message_channel_yield()
            .unwrap_or_else(|| js_sys::Promise::resolve(&JsValue::UNDEFINED));
        let _ = wasm_bindgen_futures::JsFuture::from(promise).await;
    }

    fn emit_stage_progress(callback: Option<&js_sys::Function>, payload: &Object) {
        if let Some(cb) = callback {
            let _ = cb.call1(&JsValue::NULL, payload);
        }
    }

    fn should_cancel_now(
        cancel_flag: &AtomicBool,
        callback: Option<&js_sys::Function>,
    ) -> bool {
        if cancel_flag.load(Ordering::Relaxed) {
            return true;
        }
        if let Some(cb) = callback {
            if let Ok(val) = cb.call0(&JsValue::NULL) {
                if val.is_truthy() {
                    return true;
                }
            }
        }
        false
    }

    fn to_js_json<T: Serialize>(value: &T) -> Result<JsValue, JsValue> {
        let json = serde_json::to_string(value).map_err(|e| js_err(e.to_string()))?;
        js_sys::JSON::parse(&json)
    }

    fn round_2(v: f64) -> f64 {
        (v * 100.0).round() / 100.0
    }

    fn round_4(v: f64) -> f64 {
        (v * 10_000.0).round() / 10_000.0
    }

    /// Current linear memory size of this WebAssembly module in bytes.
    #[wasm_bindgen]
    pub fn wasm_memory_bytes() -> usize {
        core::arch::wasm32::memory_size(0) * 65_536
    }

    /// Shared 12Hz codec upstream safetensors SHA-256 identity.
    #[wasm_bindgen]
    pub fn shared_codec_12hz_sha256() -> String {
        SHARED_CODEC_12HZ_SHA256.to_string()
    }

    /// Pure-Rust MIT Korean/English G2P preview for `GPT-SoVITS v2ProPlus` (`symbols2` IDs + zero-BERT shape).
    #[wasm_bindgen]
    pub fn gsv_g2p_preview(text: &str, lang: &str) -> Result<JsValue, JsValue> {
        let res = gsv_preprocess_text(text, lang).map_err(|e| js_err(e.to_string()))?;
        let zero_bert = gsv_zero_bert_shape(res.phoneme_ids.len());
        let doc = serde_json::json!({
            "phonemes": res.phonemes,
            "phonemeIds": res.phoneme_ids,
            "bertShape": res.bert_shape,
            "zeroBertShape": zero_bert,
            "segments": res.segments,
        });
        to_js_json(&doc)
    }

    fn adapter_info_from_meta(m: &WgpuAdapterMetadata) -> WasmAdapterInfo {
        WasmAdapterInfo {
            name: m.name.clone(),
            vendor: m.vendor,
            device: m.device,
            device_type: m.device_type.clone(),
            backend: m.backend.clone(),
            max_storage_buffer_binding_size: m.max_storage_buffer_binding_size,
            max_buffer_size: m.max_buffer_size,
        }
    }

    async fn try_get_or_init_wgpu() -> Result<WgpuAdapterMetadata, String> {
        if let Some(cached) = WGPU_INIT_STATE.with(|s| s.borrow().as_ref().map(|r| match r {
            Ok(state) => Ok(state.meta.clone()),
            Err(e) => Err(e.clone()),
        })) {
            return cached;
        }

        match init_wgpu_device_async().await {
            Ok((_device, meta)) => {
                if meta.max_storage_buffer_binding_size < MIN_REQUIRED_GPU_BUFFER_BYTES
                    || meta.max_buffer_size < MIN_REQUIRED_GPU_BUFFER_BYTES
                {
                    let err = format!(
                        "WebGPU adapter limits too small (maxStorageBufferBindingSize={}, maxBufferSize={}, required>={})",
                        meta.max_storage_buffer_binding_size,
                        meta.max_buffer_size,
                        MIN_REQUIRED_GPU_BUFFER_BYTES
                    );
                    WGPU_INIT_STATE.with(|s| {
                        *s.borrow_mut() = Some(Err(err.clone()));
                    });
                    return Err(err);
                }
                WGPU_INIT_STATE.with(|s| {
                    *s.borrow_mut() = Some(Ok(CachedWgpuState { meta: meta.clone() }));
                });
                Ok(meta)
            }
            Err(e) => {
                let msg = e.to_string();
                WGPU_INIT_STATE.with(|s| {
                    *s.borrow_mut() = Some(Err(msg.clone()));
                });
                Err(msg)
            }
        }
    }

    struct GsvConfiguredPackage {
        manifest: PackageManifest,
        sample_rate_hz: u32,
    }

    struct GsvSynthSession {
        opts: WasmSynthOptions,
        resolved_lang: String,
        target_ids: Vec<i64>,
        all_ids: Vec<i64>,
        wav_16k_padded: Option<Vec<f32>>,
        fbank: Option<Vec<f32>>,
        n_fbank: usize,
        spec_704: Vec<f32>,
        n_spec: usize,
        prompt_semantic_codes: Vec<i64>,
        codebook_f32: Option<Vec<f32>>,
        sv_embedding: Vec<f32>,
        pred_semantic_codes: Vec<i64>,
        eos_hit: bool,
        lm_readbacks: usize,
        lm_batch_frames: usize,
        hubert_ms: f64,
        speaker_encoder_ms: f64,
        spec_ms: f64,
        lm_ms: f64,
        max_buf: usize,
        sample_rate_hz: u32,
        peak_wasm: usize,
    }

    enum ActiveLmLoader {
        M5(M5PackageLoader),
        Qwen3(Qwen3PackageLoader),
    }

    enum ActiveLm {
        M5(M5Tts),
        Qwen3(Box<Qwen3Tts>),
        GptSovitsStaged(GsvConfiguredPackage),
    }

    impl ActiveLm {
        fn model_kind(&self) -> WasmModelKind {
            match self {
                Self::M5(_) => WasmModelKind::M5Tts50m,
                Self::Qwen3(_) => WasmModelKind::Qwen3Tts06b,
                Self::GptSovitsStaged(_) => WasmModelKind::GptSovitsV2ProPlus,
            }
        }
    }

    /// Stateful browser voice-cloning engine supporting incremental shard loading,
    /// `M5-TTS-50M` and `Qwen3-TTS-0.6B` atop the shared 12Hz codec, stage-by-stage
    /// low-memory `GPT-SoVITS v2ProPlus` (`32 kHz`, `< 4 GiB` WASM32), and WebGPU
    /// primary execution with `burn-flex` CPU fallback.
    #[wasm_bindgen]
    pub struct WasmVoiceEngine {
        choice: BackendChoice,
        requested_backend: RequestedBackend,
        fallback_reason: Option<String>,
        adapter_info: Option<WasmAdapterInfo>,
        codec_loader: Option<CodecPackageLoader>,
        lm_loader: Option<ActiveLmLoader>,
        codec: Option<Codec12Hz>,
        lm: Option<ActiveLm>,
        gsv_stage_acc: Option<(String, PackageTensorAccumulator)>,
        gsv_session: Option<GsvSynthSession>,
        cancel_flag: AtomicBool,
    }

    #[wasm_bindgen]
    impl WasmVoiceEngine {
        /// Asynchronously initialize the engine (`"auto" | "webgpu" | "cpu"`).
        #[wasm_bindgen]
        pub async fn create(requested_backend: &str) -> Result<WasmVoiceEngine, JsValue> {
            install_panic_hook();
            let req = parse_backend_request(requested_backend).map_err(js_err)?;
            match req {
                RequestedBackend::Cpu => Ok(Self {
                    choice: BackendChoice::Cpu,
                    requested_backend: req,
                    fallback_reason: None,
                    adapter_info: None,
                    codec_loader: None,
                    lm_loader: None,
                    codec: None,
                    lm: None,
                    gsv_stage_acc: None,
                    gsv_session: None,
                    cancel_flag: AtomicBool::new(false),
                }),
                RequestedBackend::WebGpu => {
                    let meta = try_get_or_init_wgpu().await.map_err(js_err)?;
                    Ok(Self {
                        choice: BackendChoice::Wgpu,
                        requested_backend: req,
                        fallback_reason: None,
                        adapter_info: Some(adapter_info_from_meta(&meta)),
                        codec_loader: None,
                        lm_loader: None,
                        codec: None,
                        lm: None,
                        gsv_stage_acc: None,
                        gsv_session: None,
                        cancel_flag: AtomicBool::new(false),
                    })
                }
                RequestedBackend::Auto => match try_get_or_init_wgpu().await {
                    Ok(meta) => Ok(Self {
                        choice: BackendChoice::Wgpu,
                        requested_backend: req,
                        fallback_reason: None,
                        adapter_info: Some(adapter_info_from_meta(&meta)),
                        codec_loader: None,
                        lm_loader: None,
                        codec: None,
                        lm: None,
                        gsv_stage_acc: None,
                        gsv_session: None,
                        cancel_flag: AtomicBool::new(false),
                    }),
                    Err(reason) => Ok(Self {
                        choice: BackendChoice::Cpu,
                        requested_backend: req,
                        fallback_reason: Some(reason),
                        adapter_info: None,
                        codec_loader: None,
                        lm_loader: None,
                        codec: None,
                        lm: None,
                        gsv_stage_acc: None,
                        gsv_session: None,
                        cancel_flag: AtomicBool::new(false),
                    }),
                },
            }
        }

        /// Signal cooperative cancellation to an in-flight synthesis call (`&self`-safe).
        pub fn request_cancel(&self) {
            self.cancel_flag.store(true, Ordering::Relaxed);
        }

        /// Clear any pending cooperative cancellation flag.
        pub fn clear_cancel(&self) {
            self.cancel_flag.store(false, Ordering::Relaxed);
        }

        /// Check whether cooperative cancellation has been requested.
        pub fn is_cancel_requested(&self) -> bool {
            self.cancel_flag.load(Ordering::Relaxed)
        }

        /// Active backend label (`"webgpu"` or `"cpu"`).
        pub fn backend(&self) -> String {
            match self.choice {
                BackendChoice::Wgpu => "webgpu".to_string(),
                BackendChoice::Cpu => "cpu".to_string(),
            }
        }

        /// Runtime metadata including fallback reason, adapter limits, and current WASM memory.
        pub fn runtime_info(&self) -> Result<JsValue, JsValue> {
            let info = WasmRuntimeInfo {
                requested_backend: self.requested_backend.as_str().to_string(),
                backend: self.backend(),
                fallback_reason: self.fallback_reason.clone(),
                adapter_info: self.adapter_info.clone(),
                wasm_memory_bytes: wasm_memory_bytes(),
                shared_codec_12hz_sha256: SHARED_CODEC_12HZ_SHA256.to_string(),
            };
            to_js_json(&info)
        }

        /// Initialize incremental loading for the shared 12Hz codec package.
        pub fn begin_codec_load(&mut self, manifest_json: &str) -> Result<JsValue, JsValue> {
            let manifest: PackageManifest =
                serde_json::from_str(manifest_json).map_err(|e| js_err(format!("codec manifest: {e}")))?;
            let device = resolve_device(self.choice).map_err(|e| js_err(e.to_string()))?;
            let loader = CodecPackageLoader::new(manifest, &device).map_err(|e| js_err(e.to_string()))?;
            let shard_count = loader.shard_count();
            self.codec = None;
            self.codec_loader = Some(loader);
            let out = Object::new();
            let _ = Reflect::set(&out, &JsValue::from_str("shardCount"), &JsValue::from_f64(shard_count as f64));
            let _ = Reflect::set(&out, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(wasm_memory_bytes() as f64));
            Ok(out.into())
        }

        /// Ingest one SHA-256-verified codec shard buffer (caller may release immediately afterward).
        pub fn push_codec_shard(
            &mut self,
            shard_index: usize,
            shard_bytes: &[u8],
        ) -> Result<JsValue, JsValue> {
            let loader = self
                .codec_loader
                .as_mut()
                .ok_or_else(|| js_err("codec loader not initialized; call begin_codec_load first"))?;
            let prog = loader
                .push_shard(shard_index, shard_bytes)
                .map_err(|e| js_err(e.to_string()))?;
            let out = to_js_json(&prog)?;
            let _ = Reflect::set(
                &out,
                &JsValue::from_str("wasmMemoryBytes"),
                &JsValue::from_f64(wasm_memory_bytes() as f64),
            );
            Ok(out)
        }

        /// Finalize the shared 12Hz codec model and drop its incremental accumulator.
        pub fn finish_codec_load(&mut self) -> Result<JsValue, JsValue> {
            let loader = self
                .codec_loader
                .take()
                .ok_or_else(|| js_err("codec loader not initialized"))?;
            let codec = loader.finish().map_err(|e| js_err(e.to_string()))?;
            let max_buf = codec.max_tensor_buffer_bytes();
            self.codec = Some(codec);
            let out = Object::new();
            let _ = Reflect::set(&out, &JsValue::from_str("ready"), &JsValue::TRUE);
            let _ = Reflect::set(&out, &JsValue::from_str("maxTensorBufferBytes"), &JsValue::from_f64(max_buf as f64));
            let _ = Reflect::set(&out, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(wasm_memory_bytes() as f64));
            Ok(out.into())
        }

        /// Active model identifier if an LM is currently loaded.
        pub fn active_model(&self) -> Option<String> {
            self.lm.as_ref().map(|lm| lm.model_kind().as_str().to_string())
        }

        /// Whether the shared 12Hz codec is currently resident in memory.
        pub fn has_codec(&self) -> bool {
            self.codec.is_some()
        }

        /// Drop the active LM (and any in-progress LM/stage loader) while retaining the shared 12Hz codec.
        pub fn unload_lm(&mut self) -> JsValue {
            self.lm = None;
            self.lm_loader = None;
            self.gsv_stage_acc = None;
            self.gsv_session = None;
            let out = Object::new();
            let _ = Reflect::set(&out, &JsValue::from_str("unloaded"), &JsValue::TRUE);
            let _ = Reflect::set(&out, &JsValue::from_str("hasCodec"), &JsValue::from_bool(self.codec.is_some()));
            let _ = Reflect::set(&out, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(wasm_memory_bytes() as f64));
            out.into()
        }

        /// Drop all LM, stage, session, and shared 12Hz codec resources to release device/heap allocations.
        pub fn unload_all(&mut self) -> JsValue {
            self.lm = None;
            self.lm_loader = None;
            self.gsv_stage_acc = None;
            self.gsv_session = None;
            self.codec = None;
            self.codec_loader = None;
            let out = Object::new();
            let _ = Reflect::set(&out, &JsValue::from_str("unloaded"), &JsValue::TRUE);
            let _ = Reflect::set(&out, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(wasm_memory_bytes() as f64));
            out.into()
        }

        /// Initialize incremental loading for the `M5-TTS-50M` LM package.
        pub fn begin_lm_load(
            &mut self,
            manifest_json: &str,
            config_json: &str,
            conditioning_json: &str,
            tokenizer_bytes: &[u8],
        ) -> Result<JsValue, JsValue> {
            self.lm = None;
            self.lm_loader = None;
            self.gsv_stage_acc = None;
            self.gsv_session = None;
            let manifest: PackageManifest =
                serde_json::from_str(manifest_json).map_err(|e| js_err(format!("lm manifest: {e}")))?;
            let config: M5Config =
                serde_json::from_str(config_json).map_err(|e| js_err(format!("lm config: {e}")))?;
            let conditioning: ConditioningConfig = serde_json::from_str(conditioning_json)
                .map_err(|e| js_err(format!("lm conditioning: {e}")))?;
            let device = resolve_device(self.choice).map_err(|e| js_err(e.to_string()))?;
            let loader = M5PackageLoader::new(manifest, config, conditioning, tokenizer_bytes, &device)
                .map_err(|e| js_err(e.to_string()))?;
            let shard_count = loader.shard_count();
            self.lm_loader = Some(ActiveLmLoader::M5(loader));
            let out = Object::new();
            let _ = Reflect::set(&out, &JsValue::from_str("model"), &JsValue::from_str(WasmModelKind::M5Tts50m.as_str()));
            let _ = Reflect::set(&out, &JsValue::from_str("shardCount"), &JsValue::from_f64(shard_count as f64));
            let _ = Reflect::set(&out, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(wasm_memory_bytes() as f64));
            Ok(out.into())
        }

        /// Initialize incremental loading for the `Qwen3-TTS-12Hz-0.6B-Base` LM package.
        pub fn begin_qwen3_lm_load(
            &mut self,
            manifest_json: &str,
            config_json: &str,
            tokenizer_bytes: &[u8],
        ) -> Result<JsValue, JsValue> {
            self.lm = None;
            self.lm_loader = None;
            self.gsv_stage_acc = None;
            self.gsv_session = None;
            let manifest: PackageManifest =
                serde_json::from_str(manifest_json).map_err(|e| js_err(format!("qwen3 manifest: {e}")))?;
            let config: Qwen3Config =
                serde_json::from_str(config_json).map_err(|e| js_err(format!("qwen3 config: {e}")))?;
            let device = resolve_device(self.choice).map_err(|e| js_err(e.to_string()))?;
            let loader = Qwen3PackageLoader::new(manifest, config, tokenizer_bytes, &device)
                .map_err(|e| js_err(e.to_string()))?;
            let shard_count = loader.shard_count();
            self.lm_loader = Some(ActiveLmLoader::Qwen3(loader));
            let out = Object::new();
            let _ = Reflect::set(&out, &JsValue::from_str("model"), &JsValue::from_str(WasmModelKind::Qwen3Tts06b.as_str()));
            let _ = Reflect::set(&out, &JsValue::from_str("shardCount"), &JsValue::from_f64(shard_count as f64));
            let _ = Reflect::set(&out, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(wasm_memory_bytes() as f64));
            Ok(out.into())
        }

        /// Ingest one SHA-256-verified LM shard buffer (caller may release immediately afterward).
        pub fn push_lm_shard(
            &mut self,
            shard_index: usize,
            shard_bytes: &[u8],
        ) -> Result<JsValue, JsValue> {
            let loader = self
                .lm_loader
                .as_mut()
                .ok_or_else(|| js_err("LM loader not initialized; call begin_lm_load or begin_qwen3_lm_load first"))?;
            let prog = match loader {
                ActiveLmLoader::M5(l) => l.push_shard(shard_index, shard_bytes),
                ActiveLmLoader::Qwen3(l) => l.push_shard(shard_index, shard_bytes),
            }
            .map_err(|e| js_err(e.to_string()))?;
            let out = to_js_json(&prog)?;
            let _ = Reflect::set(
                &out,
                &JsValue::from_str("wasmMemoryBytes"),
                &JsValue::from_f64(wasm_memory_bytes() as f64),
            );
            Ok(out)
        }

        /// Finalize the active LM (`M5-TTS-50M` or `Qwen3-TTS-0.6B`) and drop its accumulator.
        pub fn finish_lm_load(&mut self) -> Result<JsValue, JsValue> {
            let loader = self
                .lm_loader
                .take()
                .ok_or_else(|| js_err("LM loader not initialized"))?;
            let (model_label, max_buf, host_emb, active_lm) = match loader {
                ActiveLmLoader::M5(l) => {
                    let lm = l.finish().map_err(|e| js_err(e.to_string()))?;
                    (
                        WasmModelKind::M5Tts50m.as_str(),
                        lm.max_tensor_buffer_bytes(),
                        lm.host_embedding_bytes(),
                        ActiveLm::M5(lm),
                    )
                }
                ActiveLmLoader::Qwen3(l) => {
                    let lm = l.finish().map_err(|e| js_err(e.to_string()))?;
                    (
                        WasmModelKind::Qwen3Tts06b.as_str(),
                        lm.max_tensor_buffer_bytes(),
                        lm.host_embedding_bytes(),
                        ActiveLm::Qwen3(Box::new(lm)),
                    )
                }
            };
            self.lm = Some(active_lm);
            let out = Object::new();
            let _ = Reflect::set(&out, &JsValue::from_str("ready"), &JsValue::TRUE);
            let _ = Reflect::set(&out, &JsValue::from_str("model"), &JsValue::from_str(model_label));
            let _ = Reflect::set(&out, &JsValue::from_str("maxTensorBufferBytes"), &JsValue::from_f64(max_buf as f64));
            let _ = Reflect::set(&out, &JsValue::from_str("hostEmbeddingBytes"), &JsValue::from_f64(host_emb as f64));
            let _ = Reflect::set(&out, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(wasm_memory_bytes() as f64));
            Ok(out.into())
        }

        /// Configure stage-by-stage low-memory `GPT-SoVITS v2ProPlus` (`32 kHz`, `< 4 GiB` WASM32).
        ///
        /// Drops any previously loaded codec/LM/session and retains only compact JSON metadata
        /// so each synthesis stage loads, executes, and unloads its own shards sequentially.
        pub fn configure_gptsovits(
            &mut self,
            manifest_json: &str,
            config_json: &str,
        ) -> Result<JsValue, JsValue> {
            self.unload_all();
            let manifest: PackageManifest = serde_json::from_str(manifest_json)
                .map_err(|e| js_err(format!("gptsovits manifest: {e}")))?;
            if manifest.schema_version != voice_core::PACKAGE_SCHEMA_VERSION {
                return Err(js_err(format!(
                    "unsupported gptsovits schema_version {} (expected {})",
                    manifest.schema_version,
                    voice_core::PACKAGE_SCHEMA_VERSION
                )));
            }
            if manifest.package_kind != "gpt-sovits-v2proplus" {
                return Err(js_err(format!(
                    "unexpected gptsovits package_kind `{}`",
                    manifest.package_kind
                )));
            }
            for req_stage in GSV_STAGE_ORDER {
                if !manifest.stages.iter().any(|s| s.stage == req_stage) {
                    return Err(js_err(format!(
                        "gptsovits manifest missing required stage `{req_stage}`"
                    )));
                }
            }
            let config: GptSovitsConfig = serde_json::from_str(config_json)
                .map_err(|e| js_err(format!("gptsovits config: {e}")))?;
            if !config.roberta_omitted {
                return Err(js_err("gptsovits config must have roberta_omitted == true"));
            }
            let shard_count = manifest.shards.len();
            let max_buf = manifest.max_tensor_buffer_bytes;
            let sample_rate = config.native_sample_rate_hz;
            self.lm = Some(ActiveLm::GptSovitsStaged(GsvConfiguredPackage {
                manifest,
                sample_rate_hz: sample_rate,
            }));
            let out = Object::new();
            let _ = Reflect::set(&out, &JsValue::from_str("ready"), &JsValue::TRUE);
            let _ = Reflect::set(
                &out,
                &JsValue::from_str("model"),
                &JsValue::from_str(WasmModelKind::GptSovitsV2ProPlus.as_str()),
            );
            let _ = Reflect::set(&out, &JsValue::from_str("shardCount"), &JsValue::from_f64(shard_count as f64));
            let _ = Reflect::set(&out, &JsValue::from_str("sampleRate"), &JsValue::from_f64(sample_rate as f64));
            let _ = Reflect::set(&out, &JsValue::from_str("maxTensorBufferBytes"), &JsValue::from_f64(max_buf as f64));
            let _ = Reflect::set(&out, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(wasm_memory_bytes() as f64));
            Ok(out.into())
        }

        /// Drop any active stage accumulator and synthesis session for `GPT-SoVITS v2ProPlus`.
        pub fn gsv_abort_session(&mut self) {
            self.gsv_stage_acc = None;
            self.gsv_session = None;
            self.clear_cancel();
        }

        /// Stage 1: pure-Rust `voice-ko-g2p` + WAV resampling + Kaldi fbank + 32 kHz STFT.
        pub fn gsv_prepare_synthesis(
            &mut self,
            ref_wav_bytes: &[u8],
            ref_text: &str,
            target_text: &str,
            options_json: &str,
        ) -> Result<JsValue, JsValue> {
            self.clear_cancel();
            self.gsv_stage_acc = None;
            let (max_buf, sample_rate_hz) = match self.lm.as_ref() {
                Some(ActiveLm::GptSovitsStaged(pkg)) => {
                    (pkg.manifest.max_tensor_buffer_bytes, pkg.sample_rate_hz)
                }
                _ => return Err(js_err("GPT-SoVITS is not configured; call configure_gptsovits first")),
            };
            if ref_text.trim().is_empty() {
                return Err(js_err("reference transcript is required for GPT-SoVITS v2ProPlus"));
            }
            let opts = parse_synth_options_for_model(
                options_json,
                WasmModelKind::GptSovitsV2ProPlus,
            )
            .map_err(js_err)?;
            let resolved_lang = match resolve_gsv_g2p_lang(&opts.lang, target_text)
                .map_err(|e| js_err(e.to_string()))?
            {
                voice_core::G2pLang::En => "en",
                voice_core::G2pLang::AllKo => "all_ko",
                voice_core::G2pLang::Ko | voice_core::G2pLang::Auto => "ko",
            }
            .to_string();
            let p_g2p = gsv_preprocess_text(ref_text, &opts.ref_lang)
                .map_err(|e| js_err(e.to_string()))?;
            let t_g2p = gsv_preprocess_text(target_text, &opts.lang)
                .map_err(|e| js_err(e.to_string()))?;
            let prompt_ids: Vec<i64> = p_g2p.phoneme_ids.iter().map(|&v| v as i64).collect();
            let target_ids: Vec<i64> = t_g2p.phoneme_ids.iter().map(|&v| v as i64).collect();
            let mut all_ids = Vec::with_capacity(prompt_ids.len() + target_ids.len());
            all_ids.extend_from_slice(&prompt_ids);
            all_ids.extend_from_slice(&target_ids);

            let ref_audio = read_wav_gsv_reference_from_bytes(
                ref_wav_bytes,
                opts.trim_ref_silence,
                0.01,
                80,
            )
            .map_err(|e| js_err(e.to_string()))?;

            let t_fb = now_ms();
            let (fbank, n_fbank) =
                compute_kaldi_fbank_80(&ref_audio.wav_16k).map_err(|e| js_err(e.to_string()))?;
            let fbank_ms = now_ms() - t_fb;

            let t_sp = now_ms();
            let (spec_1025, n_spec) = compute_linear_spectrogram_32k(&ref_audio.wav_32k)
                .map_err(|e| js_err(e.to_string()))?;
            let spec_704 = slice_spec_704(&spec_1025, n_spec);
            let spec_ms = now_ms() - t_sp;

            let wav_16k_padded = ref_audio.wav_16k_padded;
            drop(ref_audio.wav_16k);
            drop(ref_audio.wav_32k);
            let peak_wasm = wasm_memory_bytes();

            self.gsv_session = Some(GsvSynthSession {
                opts,
                resolved_lang,
                target_ids,
                all_ids,
                wav_16k_padded: Some(wav_16k_padded),
                fbank: Some(fbank),
                n_fbank,
                spec_704,
                n_spec,
                prompt_semantic_codes: Vec::new(),
                codebook_f32: None,
                sv_embedding: Vec::new(),
                pred_semantic_codes: Vec::new(),
                eos_hit: false,
                lm_readbacks: 0,
                lm_batch_frames: 1,
                hubert_ms: 0.0,
                speaker_encoder_ms: fbank_ms,
                spec_ms,
                lm_ms: 0.0,
                max_buf,
                sample_rate_hz,
                peak_wasm,
            });
            let out = Object::new();
            let _ = Reflect::set(&out, &JsValue::from_str("ready"), &JsValue::TRUE);
            let _ = Reflect::set(&out, &JsValue::from_str("promptPhones"), &JsValue::from_f64(prompt_ids.len() as f64));
            let _ = Reflect::set(&out, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(peak_wasm as f64));
            Ok(out.into())
        }

        /// Begin streaming one `GPT-SoVITS v2ProPlus` stage (`cnhubert|eres2netv2|t2s|sovits`).
        pub fn gsv_begin_stage(&mut self, stage_id: &str) -> Result<JsValue, JsValue> {
            self.gsv_stage_acc = None;
            let manifest = match self.lm.as_ref() {
                Some(ActiveLm::GptSovitsStaged(pkg)) => &pkg.manifest,
                _ => return Err(js_err("GPT-SoVITS is not configured")),
            };
            let device = resolve_device(self.choice).map_err(|e| js_err(e.to_string()))?;
            let acc = PackageTensorAccumulator::new_for_stage(manifest, stage_id, device)
                .map_err(|e| js_err(e.to_string()))?;
            let shard_count = acc.shard_count();
            self.gsv_stage_acc = Some((stage_id.to_string(), acc));
            let out = Object::new();
            let _ = Reflect::set(&out, &JsValue::from_str("stage"), &JsValue::from_str(stage_id));
            let _ = Reflect::set(&out, &JsValue::from_str("shardCount"), &JsValue::from_f64(shard_count as f64));
            let _ = Reflect::set(&out, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(wasm_memory_bytes() as f64));
            Ok(out.into())
        }

        /// Push one SHA-256-verified shard belonging to the active `GPT-SoVITS` stage.
        pub fn gsv_push_stage_shard(
            &mut self,
            shard_index: usize,
            shard_bytes: &[u8],
        ) -> Result<JsValue, JsValue> {
            let (_stage, acc) = self
                .gsv_stage_acc
                .as_mut()
                .ok_or_else(|| js_err("no active GPT-SoVITS stage; call gsv_begin_stage first"))?;
            let prog = acc
                .push_shard(shard_index, shard_bytes)
                .map_err(|e| js_err(e.to_string()))?;
            let mem = wasm_memory_bytes();
            if let Some(sess) = self.gsv_session.as_mut() {
                sess.peak_wasm = sess.peak_wasm.max(mem);
            }
            let out = to_js_json(&prog)?;
            let _ = Reflect::set(&out, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(mem as f64));
            Ok(out)
        }

        /// Stage 2a: load `CN-HuBERT` + `ssl_proj`, extract prompt semantic codes, and unload immediately.
        pub async fn gsv_run_stage2_hubert(&mut self) -> Result<JsValue, JsValue> {
            let (stage, mut acc) = self
                .gsv_stage_acc
                .take()
                .ok_or_else(|| js_err("cnhubert stage shards not loaded"))?;
            if stage != "cnhubert" {
                return Err(js_err(format!("expected stage `cnhubert`, got `{stage}`")));
            }
            acc.ensure_complete().map_err(|e| js_err(e.to_string()))?;
            let device = resolve_device(self.choice).map_err(|e| js_err(e.to_string()))?;
            let s2a = GsvStage2Hubert::load(&mut acc, "cnhubert.", "sovits.", &device)
                .map_err(|e| js_err(e.to_string()))?;
            drop(acc);
            let max_buf = s2a.max_buffer_bytes();

            let wav_16k_padded = self
                .gsv_session
                .as_mut()
                .and_then(|s| s.wav_16k_padded.take())
                .ok_or_else(|| js_err("GPT-SoVITS session missing wav_16k_padded"))?;
            let t0 = now_ms();
            let (codes, cb_f32) = s2a
                .extract_codes_and_into_codebook_async(&wav_16k_padded, &device)
                .await
                .map_err(|e| js_err(format!("CN-HuBERT failed: {e}")))?;
            // `s2a` is consumed & dropped inside `extract_codes_and_into_codebook_async`.
            let hubert_ms = now_ms() - t0;
            let mem = wasm_memory_bytes();
            let ref_frames = codes.len();
            let sess = self
                .gsv_session
                .as_mut()
                .ok_or_else(|| js_err("GPT-SoVITS session missing"))?;
            sess.prompt_semantic_codes = codes;
            sess.codebook_f32 = Some(cb_f32);
            sess.hubert_ms = hubert_ms;
            sess.max_buf = sess.max_buf.max(max_buf);
            sess.peak_wasm = sess.peak_wasm.max(mem);

            let out = Object::new();
            let _ = Reflect::set(&out, &JsValue::from_str("refFrames"), &JsValue::from_f64(ref_frames as f64));
            let _ = Reflect::set(&out, &JsValue::from_str("hubertMs"), &JsValue::from_f64(round_2(hubert_ms)));
            let _ = Reflect::set(&out, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(mem as f64));
            Ok(out.into())
        }

        /// Stage 2b: load `ERes2NetV2`, extract `[20480]` speaker embedding, and unload immediately.
        pub async fn gsv_run_stage2_sv(&mut self) -> Result<JsValue, JsValue> {
            let (stage, mut acc) = self
                .gsv_stage_acc
                .take()
                .ok_or_else(|| js_err("eres2netv2 stage shards not loaded"))?;
            if stage != "eres2netv2" {
                return Err(js_err(format!("expected stage `eres2netv2`, got `{stage}`")));
            }
            acc.ensure_complete().map_err(|e| js_err(e.to_string()))?;
            let device = resolve_device(self.choice).map_err(|e| js_err(e.to_string()))?;
            let sv = ERes2NetV2::load(&mut acc, "sv.", &device)
                .map_err(|e| js_err(e.to_string()))?;
            drop(acc);
            let max_buf = sv.max_buffer_bytes();

            let (fbank, n_fbank) = {
                let sess = self
                    .gsv_session
                    .as_mut()
                    .ok_or_else(|| js_err("GPT-SoVITS session missing"))?;
                let fb = sess
                    .fbank
                    .take()
                    .ok_or_else(|| js_err("GPT-SoVITS session missing fbank"))?;
                (fb, sess.n_fbank)
            };
            let t0 = now_ms();
            let emb = sv
                .forward3_from_fbank_async(&fbank, n_fbank, &device)
                .await
                .map_err(|e| js_err(format!("ERes2NetV2 failed: {e}")))?;
            drop(sv);
            let sv_ms = now_ms() - t0;
            let mem = wasm_memory_bytes();
            let sess = self
                .gsv_session
                .as_mut()
                .ok_or_else(|| js_err("GPT-SoVITS session missing"))?;
            sess.sv_embedding = emb;
            sess.speaker_encoder_ms += sv_ms;
            sess.max_buf = sess.max_buf.max(max_buf);
            sess.peak_wasm = sess.peak_wasm.max(mem);

            let out = Object::new();
            let _ = Reflect::set(&out, &JsValue::from_str("speakerEncoderMs"), &JsValue::from_f64(round_2(sess.speaker_encoder_ms)));
            let _ = Reflect::set(&out, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(mem as f64));
            Ok(out.into())
        }

        /// Stage 3: load `T2S` + KV cache, generate 25 Hz semantic tokens, and unload immediately.
        pub async fn gsv_run_stage3_t2s(
            &mut self,
            on_progress: Option<js_sys::Function>,
            should_cancel: Option<js_sys::Function>,
        ) -> Result<JsValue, JsValue> {
            let (stage, mut acc) = self
                .gsv_stage_acc
                .take()
                .ok_or_else(|| js_err("t2s stage shards not loaded"))?;
            if stage != "t2s" {
                return Err(js_err(format!("expected stage `t2s`, got `{stage}`")));
            }
            acc.ensure_complete().map_err(|e| js_err(e.to_string()))?;
            let device = resolve_device(self.choice).map_err(|e| js_err(e.to_string()))?;
            let t2s = T2sDecoder::load(&mut acc, "t2s.", &device)
                .map_err(|e| js_err(e.to_string()))?;
            drop(acc);
            let max_buf = t2s.max_buffer_bytes();

            let (all_ids, prompt_codes, cfg, ref_frames) = {
                let sess = self
                    .gsv_session
                    .as_ref()
                    .ok_or_else(|| js_err("GPT-SoVITS session missing"))?;
                let cfg = GptSovitsSamplingConfig {
                    greedy: sess.opts.greedy,
                    top_k: sess.opts.topk,
                    top_p: sess.opts.top_p,
                    temperature: if sess.opts.greedy {
                        0.0
                    } else {
                        sess.opts.temperature
                    },
                    repetition_penalty: sess.opts.repetition_penalty,
                    max_steps: sess.opts.max_frames.clamp(1, 1500),
                    seed: sess.opts.seed,
                    readback_batch_frames: sess.opts.readback_batch_frames.max(1),
                };
                (
                    sess.all_ids.clone(),
                    sess.prompt_semantic_codes.clone(),
                    cfg,
                    sess.prompt_semantic_codes.len(),
                )
            };

            let is_cpu = self.choice == BackendChoice::Cpu;
            let cancel_flag = &self.cancel_flag;
            let mut local_peak = wasm_memory_bytes();
            let t0 = now_ms();
            let gen_res = t2s
                .generate_semantic_with_callbacks_async(
                    &all_ids,
                    &prompt_codes,
                    &cfg,
                    &device,
                    |prog| {
                        let mem = wasm_memory_bytes();
                        local_peak = local_peak.max(mem);
                        let ev = Object::new();
                        let _ = Reflect::set(&ev, &JsValue::from_str("stage"), &JsValue::from_str("generating"));
                        let _ = Reflect::set(&ev, &JsValue::from_str("framesGenerated"), &JsValue::from_f64(prog.frames_generated as f64));
                        let _ = Reflect::set(&ev, &JsValue::from_str("maxFrames"), &JsValue::from_f64(prog.max_frames as f64));
                        let _ = Reflect::set(&ev, &JsValue::from_str("refFrames"), &JsValue::from_f64(ref_frames as f64));
                        let _ = Reflect::set(&ev, &JsValue::from_str("batchFrames"), &JsValue::from_f64(prog.batch_frames as f64));
                        let _ = Reflect::set(&ev, &JsValue::from_str("lmReadbacks"), &JsValue::from_f64(prog.lm_readbacks as f64));
                        let _ = Reflect::set(&ev, &JsValue::from_str("eosHit"), &JsValue::from_bool(prog.eos_hit));
                        let _ = Reflect::set(&ev, &JsValue::from_str("silenceGuardTriggered"), &JsValue::FALSE);
                        let _ = Reflect::set(&ev, &JsValue::from_str("elapsedLmMs"), &JsValue::from_f64(round_2(now_ms() - t0)));
                        let _ = Reflect::set(&ev, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(mem as f64));
                        emit_stage_progress(on_progress.as_ref(), &ev);
                    },
                    || {
                        let cancel_cb = should_cancel.as_ref();
                        async move {
                            if is_cpu {
                                yield_macrotask_js().await;
                            }
                            if should_cancel_now(cancel_flag, cancel_cb) {
                                Err(VoiceError::Cancelled)
                            } else {
                                Ok(())
                            }
                        }
                    },
                )
                .await;
            drop(t2s);
            let t2s_out = match gen_res {
                Ok(g) => g,
                Err(VoiceError::Cancelled) => {
                    self.gsv_session = None;
                    self.clear_cancel();
                    return Err(js_abort_error());
                }
                Err(e) => return Err(js_err(format!("T2S generation failed: {e}"))),
            };
            let lm_ms = now_ms() - t0;
            let mem = wasm_memory_bytes();
            local_peak = local_peak.max(mem);
            let frames_generated = t2s_out.pred_semantic_codes.len();
            let eos_hit = t2s_out.eos_hit;
            let lm_readbacks = t2s_out.lm_readbacks;
            let lm_batch_frames = t2s_out.lm_batch_frames;

            let sess = self
                .gsv_session
                .as_mut()
                .ok_or_else(|| js_err("GPT-SoVITS session missing"))?;
            sess.pred_semantic_codes = t2s_out.pred_semantic_codes;
            sess.eos_hit = eos_hit;
            sess.lm_readbacks = lm_readbacks;
            sess.lm_batch_frames = lm_batch_frames;
            sess.lm_ms = lm_ms;
            sess.max_buf = sess.max_buf.max(max_buf);
            sess.peak_wasm = sess.peak_wasm.max(local_peak);

            let out = Object::new();
            let _ = Reflect::set(&out, &JsValue::from_str("framesGenerated"), &JsValue::from_f64(frames_generated as f64));
            let _ = Reflect::set(&out, &JsValue::from_str("eosHit"), &JsValue::from_bool(eos_hit));
            let _ = Reflect::set(&out, &JsValue::from_str("lmReadbacks"), &JsValue::from_f64(lm_readbacks as f64));
            let _ = Reflect::set(&out, &JsValue::from_str("lmBatchFrames"), &JsValue::from_f64(lm_batch_frames as f64));
            let _ = Reflect::set(&out, &JsValue::from_str("lmMs"), &JsValue::from_f64(round_2(lm_ms)));
            let _ = Reflect::set(&out, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(mem as f64));
            Ok(out.into())
        }

        /// Stage 4: load `SoVITS v2ProPlus`, decode `32 kHz` PCM WAV, unload immediately, and return `{ wavBytes, metrics }`.
        pub async fn gsv_run_stage4_sovits(&mut self) -> Result<JsValue, JsValue> {
            let (stage, mut acc) = self
                .gsv_stage_acc
                .take()
                .ok_or_else(|| js_err("sovits stage shards not loaded"))?;
            if stage != "sovits" {
                return Err(js_err(format!("expected stage `sovits`, got `{stage}`")));
            }
            acc.ensure_complete().map_err(|e| js_err(e.to_string()))?;
            let mut sess = self
                .gsv_session
                .take()
                .ok_or_else(|| js_err("GPT-SoVITS session missing"))?;
            let device = resolve_device(self.choice).map_err(|e| js_err(e.to_string()))?;
            let dec = SoVitsDecoder::load_with_codebook(
                &mut acc,
                "sovits.",
                sess.codebook_f32.take(),
                &device,
            )
            .map_err(|e| js_err(e.to_string()))?;
            drop(acc);
            sess.max_buf = sess.max_buf.max(dec.max_buffer_bytes());

            let t0 = now_ms();
            let eff_noise = if sess.opts.greedy {
                0.0
            } else {
                sess.opts.noise_scale
            };
            let wav_samples = dec
                .decode_from_host_async(
                    &sess.pred_semantic_codes,
                    &sess.target_ids,
                    sess.spec_704,
                    sess.n_spec,
                    sess.sv_embedding,
                    eff_noise,
                    sess.opts.speed,
                    sess.opts.seed,
                    &device,
                )
                .await
                .map_err(|e| js_err(format!("SoVITS decode failed: {e}")))?;
            drop(dec);
            let decode_ms = now_ms() - t0;

            let wav_bytes = encode_wav_pcm16_bytes(&wav_samples, sess.sample_rate_hz)
                .map_err(|e| js_err(e.to_string()))?;
            let wav_metrics = compute_audio_metrics(&wav_samples, sess.sample_rate_hz);
            drop(wav_samples);
            let encode_ms = sess.hubert_ms + sess.speaker_encoder_ms + sess.spec_ms;
            let total_infer_ms = encode_ms + sess.lm_ms + decode_ms;
            let rtf = if wav_metrics.duration_s > 0.0 {
                (total_infer_ms / 1000.0) / wav_metrics.duration_s
            } else {
                0.0
            };
            let cur_wasm = wasm_memory_bytes();
            let peak_wasm = sess.peak_wasm.max(cur_wasm);
            let wav_sha256 = sha256_hex(&wav_bytes);
            let metrics = WasmSynthMetrics {
                model: WasmModelKind::GptSovitsV2ProPlus.as_str().to_string(),
                mode: None,
                backend: self.backend(),
                lang: sess.resolved_lang,
                ref_frames: sess.prompt_semantic_codes.len(),
                frames: sess.pred_semantic_codes.len(),
                frames_generated: sess.pred_semantic_codes.len(),
                eos_hit: sess.eos_hit,
                silence_guard_triggered: false,
                lm_readbacks: sess.lm_readbacks,
                lm_batch_frames: sess.lm_batch_frames,
                greedy: sess.opts.greedy,
                temperature: if sess.opts.greedy {
                    0.0
                } else {
                    sess.opts.temperature
                },
                top_k: sess.opts.topk,
                repetition_penalty: Some(sess.opts.repetition_penalty),
                seed: sess.opts.seed,
                max_frames: sess.opts.max_frames,
                encode_ms: round_2(encode_ms),
                speaker_encoder_ms: Some(round_2(sess.speaker_encoder_ms)),
                codec_encode_ms: Some(round_2(sess.hubert_ms)),
                lm_ms: round_2(sess.lm_ms),
                decode_ms: round_2(decode_ms),
                total_infer_ms: round_2(total_infer_ms),
                audio_duration_sec: round_4(wav_metrics.duration_s),
                rtf: round_4(rtf),
                sample_rate: sess.sample_rate_hz,
                num_samples: wav_metrics.num_samples,
                rms_dbfs: wav_metrics.rms_dbfs,
                peak_dbfs: wav_metrics.peak_dbfs,
                clipping_samples: wav_metrics.clipping_samples,
                wav_sha256,
                wasm_memory_bytes: cur_wasm,
                peak_wasm_bytes: peak_wasm,
                max_tensor_buffer_bytes: sess.max_buf,
                host_embedding_bytes: 0,
            };

            let result = Object::new();
            let js_wav = Uint8Array::from(&wav_bytes[..]);
            Reflect::set(&result, &JsValue::from_str("wavBytes"), &js_wav)?;
            Reflect::set(&result, &JsValue::from_str("metrics"), &to_js_json(&metrics)?)?;
            Ok(result.into())
        }

        /// Run full async encode -> AR LM -> decode synthesis with stage progress callbacks
        /// and cooperative cancellation, returning `{ wavBytes, metrics }`.
        pub async fn synthesize_wav_with_callbacks(
            &self,
            ref_wav_bytes: &[u8],
            ref_text: &str,
            target_text: &str,
            options_json: &str,
            on_progress: Option<js_sys::Function>,
            should_cancel: Option<js_sys::Function>,
        ) -> Result<JsValue, JsValue> {
            self.clear_cancel();
            let codec = self
                .codec
                .as_ref()
                .ok_or_else(|| js_err("codec not loaded"))?;
            let active_lm = self.lm.as_ref().ok_or_else(|| js_err("LM not loaded"))?;
            let model_kind = active_lm.model_kind();
            let opts = parse_synth_options_for_model(options_json, model_kind).map_err(js_err)?;

            let mut peak_wasm = wasm_memory_bytes();
            let (ref_wav, _trim) = read_wav_mono_24k_from_bytes(
                ref_wav_bytes,
                opts.trim_ref_silence,
                0.01,
                80,
            )
            .map_err(|e| js_err(e.to_string()))?;

            if should_cancel_now(&self.cancel_flag, should_cancel.as_ref()) {
                self.clear_cancel();
                return Err(js_abort_error());
            }

            let enc_ev = Object::new();
            let _ = Reflect::set(&enc_ev, &JsValue::from_str("stage"), &JsValue::from_str("encoding"));
            let _ = Reflect::set(&enc_ev, &JsValue::from_str("framesGenerated"), &JsValue::from_f64(0.0));
            let _ = Reflect::set(&enc_ev, &JsValue::from_str("maxFrames"), &JsValue::from_f64(opts.max_frames as f64));
            let _ = Reflect::set(&enc_ev, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(peak_wasm as f64));
            emit_stage_progress(on_progress.as_ref(), &enc_ev);

            let effective_temp = if opts.greedy { 0.0 } else { opts.temperature };
            let is_cpu = self.choice == BackendChoice::Cpu;

            let (
                lang_tag,
                mode_label,
                ref_frames,
                gen_frames,
                eos_hit,
                silence_guard_triggered,
                lm_readbacks,
                lm_batch_frames,
                encode_ms,
                speaker_encoder_ms,
                codec_encode_ms,
                lm_ms,
                decode_ms,
                wav_samples,
                max_tensor_buffer_bytes,
                host_embedding_bytes,
                repetition_penalty,
            ) = match active_lm {
                ActiveLm::M5(lm) => {
                    let lang_tag =
                        resolve_lang_tag(&opts.lang, target_text).map_err(|e| js_err(e.to_string()))?;
                    let t0 = now_ms();
                    let ref_codes = codec
                        .encode_async(&ref_wav)
                        .await
                        .map_err(|e| js_err(format!("encode failed: {e}")))?;
                    drop(ref_wav);
                    let encode_ms = now_ms() - t0;
                    peak_wasm = peak_wasm.max(wasm_memory_bytes());

                    if should_cancel_now(&self.cancel_flag, should_cancel.as_ref()) {
                        self.clear_cancel();
                        return Err(js_abort_error());
                    }

                    let prompt_ids = lm
                        .tokenize_prompt(ref_text, target_text, &lang_tag, &opts.accent)
                        .map_err(|e| js_err(format!("tokenize failed: {e}")))?;
                    let sample_cfg = SamplingConfig {
                        greedy: opts.greedy,
                        temperature: opts.temperature,
                        topk: opts.topk,
                        seed: opts.seed,
                        min_frames: opts.min_frames,
                        max_frames: opts.max_frames,
                        max_silence_frames: opts.max_silence_frames,
                        readback_batch_frames: opts.readback_batch_frames.max(1),
            };
                    let ref_frames = ref_codes.len();

                    let t1 = now_ms();
                    let gen_res = lm
                        .generate_codes_with_callbacks_async(
                            &prompt_ids,
                            &ref_codes,
                            &sample_cfg,
                            |prog| {
                                let mem = wasm_memory_bytes();
                                peak_wasm = peak_wasm.max(mem);
                                let ev = Object::new();
                                let _ = Reflect::set(&ev, &JsValue::from_str("stage"), &JsValue::from_str("generating"));
                                let _ = Reflect::set(&ev, &JsValue::from_str("framesGenerated"), &JsValue::from_f64(prog.frames_generated as f64));
                                let _ = Reflect::set(&ev, &JsValue::from_str("maxFrames"), &JsValue::from_f64(prog.max_frames as f64));
                                let _ = Reflect::set(&ev, &JsValue::from_str("refFrames"), &JsValue::from_f64(ref_frames as f64));
                                let _ = Reflect::set(&ev, &JsValue::from_str("batchFrames"), &JsValue::from_f64(prog.batch_frames as f64));
                                let _ = Reflect::set(&ev, &JsValue::from_str("lmReadbacks"), &JsValue::from_f64(prog.lm_readbacks as f64));
                                let _ = Reflect::set(&ev, &JsValue::from_str("eosHit"), &JsValue::from_bool(prog.eos_hit));
                                let _ = Reflect::set(&ev, &JsValue::from_str("silenceGuardTriggered"), &JsValue::from_bool(prog.silence_guard_triggered));
                                let _ = Reflect::set(&ev, &JsValue::from_str("elapsedLmMs"), &JsValue::from_f64(round_2(now_ms() - t1)));
                                let _ = Reflect::set(&ev, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(mem as f64));
                                emit_stage_progress(on_progress.as_ref(), &ev);
                            },
                            || {
                                let cancel_cb = should_cancel.as_ref();
                                let cancel_flag = &self.cancel_flag;
                                async move {
                                    if is_cpu {
                                        yield_macrotask_js().await;
                                    }
                                    if should_cancel_now(cancel_flag, cancel_cb) {
                                        Err(VoiceError::Cancelled)
                                    } else {
                                        Ok(())
                                    }
                                }
                            },
                        )
                        .await;
                    let gen = match gen_res {
                        Ok(g) => g,
                        Err(VoiceError::Cancelled) => {
                            self.clear_cancel();
                            return Err(js_abort_error());
                        }
                        Err(e) => return Err(js_err(format!("LM generation failed: {e}"))),
            };
                    let lm_ms = now_ms() - t1;
                    peak_wasm = peak_wasm.max(wasm_memory_bytes());

                    if should_cancel_now(&self.cancel_flag, should_cancel.as_ref()) {
                        self.clear_cancel();
                        return Err(js_abort_error());
                    }

                    let dec_ev = Object::new();
                    let _ = Reflect::set(&dec_ev, &JsValue::from_str("stage"), &JsValue::from_str("decoding"));
                    let _ = Reflect::set(&dec_ev, &JsValue::from_str("framesGenerated"), &JsValue::from_f64(gen.codec_codes.len() as f64));
                    let _ = Reflect::set(&dec_ev, &JsValue::from_str("maxFrames"), &JsValue::from_f64(opts.max_frames as f64));
                    let _ = Reflect::set(&dec_ev, &JsValue::from_str("refFrames"), &JsValue::from_f64(ref_frames as f64));
                    let _ = Reflect::set(&dec_ev, &JsValue::from_str("lmReadbacks"), &JsValue::from_f64(gen.lm_readbacks as f64));
                    let _ = Reflect::set(&dec_ev, &JsValue::from_str("eosHit"), &JsValue::from_bool(gen.eos_hit));
                    let _ = Reflect::set(&dec_ev, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(peak_wasm as f64));
                    emit_stage_progress(on_progress.as_ref(), &dec_ev);

                    let t2 = now_ms();
                    let wav_samples = codec
                        .decode_async(&gen.codec_codes)
                        .await
                        .map_err(|e| js_err(format!("decode failed: {e}")))?;
                    let decode_ms = now_ms() - t2;

                    (
                        lang_tag,
                        None,
                        ref_frames,
                        gen.codec_codes.len(),
                        gen.eos_hit,
                        gen.silence_guard_triggered,
                        gen.lm_readbacks,
                        gen.lm_batch_frames,
                        encode_ms,
                        None,
                        None,
                        lm_ms,
                        decode_ms,
                        wav_samples,
                        codec.max_tensor_buffer_bytes().max(lm.max_tensor_buffer_bytes()),
                        lm.host_embedding_bytes(),
                        None,
                    )
                }
                ActiveLm::Qwen3(qwen) => {
                    let parsed_mode = parse_clone_mode(&opts.mode).map_err(js_err)?;
                    let clone_mode = match parsed_mode {
                        WasmCloneMode::Xvector => Qwen3CloneMode::Xvector,
                        WasmCloneMode::Icl => Qwen3CloneMode::Icl,
            };
                    if clone_mode == Qwen3CloneMode::Icl && ref_text.trim().is_empty() {
                        return Err(js_err(
                            "reference transcript is required for Qwen3-TTS ICL mode",
                        ));
                    }
                    let (lang_tag, language_id) = resolve_qwen3_language(&opts.lang, &qwen.config)
                        .map_err(|e| js_err(e.to_string()))?;

                    let t_spk0 = now_ms();
                    let (spk_emb, _, _) = qwen
                        .extract_speaker_embedding(&ref_wav)
                        .map_err(|e| js_err(format!("speaker encoder failed: {e}")))?;
                    let spk_ms = now_ms() - t_spk0;
                    peak_wasm = peak_wasm.max(wasm_memory_bytes());

                    if is_cpu {
                        yield_macrotask_js().await;
                    }
                    if should_cancel_now(&self.cancel_flag, should_cancel.as_ref()) {
                        self.clear_cancel();
                        return Err(js_abort_error());
                    }

                    let (ref_codes_opt, codec_enc_ms) = if clone_mode == Qwen3CloneMode::Icl {
                        let t_enc0 = now_ms();
                        let codes = codec
                            .encode_async(&ref_wav)
                            .await
                            .map_err(|e| js_err(format!("encode failed: {e}")))?;
                        (Some(codes), now_ms() - t_enc0)
                    } else {
                        (None, 0.0)
            };
                    drop(ref_wav);
                    peak_wasm = peak_wasm.max(wasm_memory_bytes());

                    if should_cancel_now(&self.cancel_flag, should_cancel.as_ref()) {
                        self.clear_cancel();
                        return Err(js_abort_error());
                    }

                    let target_toks = qwen
                        .tokenize_target(target_text)
                        .map_err(|e| js_err(format!("tokenize target failed: {e}")))?;
                    let ref_toks_opt = if clone_mode == Qwen3CloneMode::Icl {
                        Some(
                            qwen.tokenize_ref(ref_text)
                                .map_err(|e| js_err(format!("tokenize ref failed: {e}")))?,
                        )
                    } else {
                        None
            };
                    let ref_frames = ref_codes_opt.as_ref().map_or(0, Vec::len);
                    let q_cfg = Qwen3SamplingConfig {
                        do_sample: !opts.greedy,
                        temperature: opts.temperature,
                        top_k: opts.topk,
                        top_p: opts.top_p,
                        repetition_penalty: opts.repetition_penalty,
                        subtalker_dosample: !opts.greedy && !opts.no_subtalker_dosample,
                        subtalker_temperature: opts.subtalker_temperature,
                        subtalker_top_k: opts.subtalker_top_k,
                        subtalker_top_p: 1.0,
                        min_new_tokens: opts.min_frames,
                        max_new_tokens: opts.max_frames,
                        seed: opts.seed,
                        readback_batch_frames: opts.readback_batch_frames.max(1),
            };

                    let t1 = now_ms();
                    let gen_res = qwen
                        .generate_codes_with_callbacks_async(
                            clone_mode,
                            &target_toks,
                            ref_toks_opt.as_ref(),
                            &spk_emb,
                            ref_codes_opt.as_deref(),
                            language_id,
                            &q_cfg,
                            |prog| {
                                let mem = wasm_memory_bytes();
                                peak_wasm = peak_wasm.max(mem);
                                let ev = Object::new();
                                let _ = Reflect::set(&ev, &JsValue::from_str("stage"), &JsValue::from_str("generating"));
                                let _ = Reflect::set(&ev, &JsValue::from_str("framesGenerated"), &JsValue::from_f64(prog.frames_generated as f64));
                                let _ = Reflect::set(&ev, &JsValue::from_str("maxFrames"), &JsValue::from_f64(prog.max_frames as f64));
                                let _ = Reflect::set(&ev, &JsValue::from_str("refFrames"), &JsValue::from_f64(ref_frames as f64));
                                let _ = Reflect::set(&ev, &JsValue::from_str("batchFrames"), &JsValue::from_f64(prog.batch_frames as f64));
                                let _ = Reflect::set(&ev, &JsValue::from_str("lmReadbacks"), &JsValue::from_f64(prog.lm_readbacks as f64));
                                let _ = Reflect::set(&ev, &JsValue::from_str("eosHit"), &JsValue::from_bool(prog.eos_hit));
                                let _ = Reflect::set(&ev, &JsValue::from_str("silenceGuardTriggered"), &JsValue::from_bool(prog.silence_guard_triggered));
                                let _ = Reflect::set(&ev, &JsValue::from_str("elapsedLmMs"), &JsValue::from_f64(round_2(now_ms() - t1)));
                                let _ = Reflect::set(&ev, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(mem as f64));
                                emit_stage_progress(on_progress.as_ref(), &ev);
                            },
                            || {
                                let cancel_cb = should_cancel.as_ref();
                                let cancel_flag = &self.cancel_flag;
                                async move {
                                    if is_cpu {
                                        yield_macrotask_js().await;
                                    }
                                    if should_cancel_now(cancel_flag, cancel_cb) {
                                        Err(VoiceError::Cancelled)
                                    } else {
                                        Ok(())
                                    }
                                }
                            },
                        )
                        .await;
                    drop(spk_emb);
                    let gen = match gen_res {
                        Ok(g) => g,
                        Err(VoiceError::Cancelled) => {
                            self.clear_cancel();
                            return Err(js_abort_error());
                        }
                        Err(e) => return Err(js_err(format!("Qwen3 generation failed: {e}"))),
            };
                    let lm_ms = now_ms() - t1;
                    peak_wasm = peak_wasm.max(wasm_memory_bytes());

                    if should_cancel_now(&self.cancel_flag, should_cancel.as_ref()) {
                        self.clear_cancel();
                        return Err(js_abort_error());
                    }

                    let dec_ev = Object::new();
                    let _ = Reflect::set(&dec_ev, &JsValue::from_str("stage"), &JsValue::from_str("decoding"));
                    let _ = Reflect::set(&dec_ev, &JsValue::from_str("framesGenerated"), &JsValue::from_f64(gen.codec_codes.len() as f64));
                    let _ = Reflect::set(&dec_ev, &JsValue::from_str("maxFrames"), &JsValue::from_f64(opts.max_frames as f64));
                    let _ = Reflect::set(&dec_ev, &JsValue::from_str("refFrames"), &JsValue::from_f64(ref_frames as f64));
                    let _ = Reflect::set(&dec_ev, &JsValue::from_str("lmReadbacks"), &JsValue::from_f64(gen.lm_readbacks as f64));
                    let _ = Reflect::set(&dec_ev, &JsValue::from_str("eosHit"), &JsValue::from_bool(gen.eos_hit));
                    let _ = Reflect::set(&dec_ev, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(peak_wasm as f64));
                    emit_stage_progress(on_progress.as_ref(), &dec_ev);

                    let t2 = now_ms();
                    let wav_samples = decode_qwen3_waveform_async(
                        codec,
                        clone_mode,
                        ref_codes_opt.as_deref(),
                        &gen.codec_codes,
                    )
                    .await
                    .map_err(|e| js_err(format!("decode failed: {e}")))?;
                    let decode_ms = now_ms() - t2;

                    (
                        lang_tag,
                        Some(parsed_mode.as_str().to_string()),
                        ref_frames,
                        gen.codec_codes.len(),
                        gen.eos_hit,
                        false,
                        gen.lm_readbacks,
                        gen.lm_batch_frames,
                        spk_ms + codec_enc_ms,
                        Some(round_2(spk_ms)),
                        Some(round_2(codec_enc_ms)),
                        lm_ms,
                        decode_ms,
                        wav_samples,
                        codec.max_tensor_buffer_bytes().max(qwen.max_tensor_buffer_bytes()),
                        qwen.host_embedding_bytes(),
                        Some(opts.repetition_penalty),
                    )
                }
                ActiveLm::GptSovitsStaged(_) => {
                    return Err(js_err(
                        "GPT-SoVITS v2ProPlus requires stage-by-stage synthesis via loader.js synthesizeWithTelemetry() / gsv_* methods",
                    ));
                }
            };
            peak_wasm = peak_wasm.max(wasm_memory_bytes());

            let wav_bytes =
                encode_wav_pcm16_bytes(&wav_samples, SAMPLE_RATE).map_err(|e| js_err(e.to_string()))?;
            let wav_metrics = compute_audio_metrics(&wav_samples, SAMPLE_RATE);
            drop(wav_samples);
            let total_infer_ms = encode_ms + lm_ms + decode_ms;
            let rtf = if wav_metrics.duration_s > 0.0 {
                (total_infer_ms / 1000.0) / wav_metrics.duration_s
            } else {
                0.0
            };
            let wav_sha256 = sha256_hex(&wav_bytes);
            let cur_wasm = wasm_memory_bytes();
            peak_wasm = peak_wasm.max(cur_wasm);

            let metrics = WasmSynthMetrics {
                model: model_kind.as_str().to_string(),
                mode: mode_label,
                backend: self.backend(),
                lang: lang_tag,
                ref_frames,
                frames: gen_frames,
                frames_generated: gen_frames,
                eos_hit,
                silence_guard_triggered,
                lm_readbacks,
                lm_batch_frames,
                greedy: opts.greedy,
                temperature: effective_temp,
                top_k: opts.topk,
                repetition_penalty,
                seed: opts.seed,
                max_frames: opts.max_frames,
                encode_ms: round_2(encode_ms),
                speaker_encoder_ms,
                codec_encode_ms,
                lm_ms: round_2(lm_ms),
                decode_ms: round_2(decode_ms),
                total_infer_ms: round_2(total_infer_ms),
                audio_duration_sec: round_4(wav_metrics.duration_s),
                rtf: round_4(rtf),
                sample_rate: SAMPLE_RATE,
                num_samples: wav_metrics.num_samples,
                rms_dbfs: wav_metrics.rms_dbfs,
                peak_dbfs: wav_metrics.peak_dbfs,
                clipping_samples: wav_metrics.clipping_samples,
                wav_sha256,
                wasm_memory_bytes: cur_wasm,
                peak_wasm_bytes: peak_wasm,
                max_tensor_buffer_bytes,
                host_embedding_bytes,
            };

            let result = Object::new();
            let js_wav = Uint8Array::from(&wav_bytes[..]);
            Reflect::set(&result, &JsValue::from_str("wavBytes"), &js_wav)?;
            Reflect::set(&result, &JsValue::from_str("metrics"), &to_js_json(&metrics)?)?;
            Ok(result.into())
        }

        /// Run full async encode -> AR LM -> decode synthesis and return `{ wavBytes, metrics }`.
        pub async fn synthesize_wav(
            &self,
            ref_wav_bytes: &[u8],
            ref_text: &str,
            target_text: &str,
            options_json: &str,
        ) -> Result<JsValue, JsValue> {
            self.synthesize_wav_with_callbacks(
                ref_wav_bytes,
                ref_text,
                target_text,
                options_json,
                None,
                None,
            )
            .await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_supported_backend_requests() {
        assert_eq!(parse_backend_request("auto").unwrap(), RequestedBackend::Auto);
        assert_eq!(parse_backend_request("webgpu").unwrap(), RequestedBackend::WebGpu);
        assert_eq!(parse_backend_request("wgpu").unwrap(), RequestedBackend::WebGpu);
        assert_eq!(parse_backend_request("cpu").unwrap(), RequestedBackend::Cpu);
        assert!(parse_backend_request("metal").is_err());
    }

    #[test]
    fn sha256_hex_matches_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn synth_options_defaults_match_cli_profile() {
        let opts: WasmSynthOptions = serde_json::from_str("{}").unwrap();
        assert_eq!(opts.lang, "auto");
        assert!(!opts.greedy);
        assert_eq!(opts.seed, 42);
        assert_eq!(opts.topk, 10);
        assert_eq!(opts.max_frames, 400);
        assert_eq!(opts.readback_batch_frames, DEFAULT_READBACK_BATCH_FRAMES);
        assert!(opts.trim_ref_silence);
        assert!(validate_synth_options(&opts).is_ok());
    }

    #[test]
    fn synth_options_accept_camel_and_snake_aliases_and_validate() {
        let o1: WasmSynthOptions = serde_json::from_str(
            r#"{"temperature":0.7,"top_k":20,"seed":7,"max_frames":null,"batchFrames":16}"#,
        )
        .unwrap();
        assert_eq!(o1.temperature, 0.7);
        assert_eq!(o1.topk, 20);
        assert_eq!(o1.seed, 7);
        assert_eq!(o1.max_frames, 400);
        assert_eq!(o1.readback_batch_frames, 16);
        assert!(validate_synth_options(&o1).is_ok());

        let o2: WasmSynthOptions =
            serde_json::from_str(r#"{"topK":5,"maxFrames":120,"batch_frames":4}"#).unwrap();
        assert_eq!(o2.topk, 5);
        assert_eq!(o2.max_frames, 120);
        assert_eq!(o2.readback_batch_frames, 4);

        let bad_temp = WasmSynthOptions {
            temperature: 9.0,
            ..Default::default()
        };
        assert!(validate_synth_options(&bad_temp).is_err());

        let bad_k = WasmSynthOptions {
            topk: 0,
            ..Default::default()
        };
        assert!(validate_synth_options(&bad_k).is_err());

        let bad_max = WasmSynthOptions {
            max_frames: 0,
            ..Default::default()
        };
        assert!(validate_synth_options(&bad_max).is_err());
    }

    #[test]
    fn parses_model_kind_clone_mode_and_qwen3_defaults() {
        assert_eq!(parse_model_kind("").unwrap(), WasmModelKind::M5Tts50m);
        assert_eq!(parse_model_kind("m5-tts-50m").unwrap(), WasmModelKind::M5Tts50m);
        assert_eq!(parse_model_kind("qwen3-tts-0.6b").unwrap(), WasmModelKind::Qwen3Tts06b);
        assert_eq!(parse_model_kind("Qwen3").unwrap(), WasmModelKind::Qwen3Tts06b);
        assert!(parse_model_kind("unknown").is_err());

        assert_eq!(parse_clone_mode("").unwrap(), WasmCloneMode::Xvector);
        assert_eq!(parse_clone_mode("x-vector").unwrap(), WasmCloneMode::Xvector);
        assert_eq!(parse_clone_mode("ICL").unwrap(), WasmCloneMode::Icl);
        assert!(parse_clone_mode("zero").is_err());

        let q_default = parse_synth_options_for_model("{}", WasmModelKind::Qwen3Tts06b).unwrap();
        assert_eq!(q_default.topk, 50);
        assert_eq!(q_default.min_frames, 2);
        assert_eq!(q_default.repetition_penalty, 1.05);
        assert_eq!(q_default.mode, "xvector");

        let q_icl = parse_synth_options_for_model(
            r#"{"mode":"icl","topK":32,"minFrames":4,"repetitionPenalty":1.1,"topP":0.95}"#,
            WasmModelKind::Qwen3Tts06b,
        )
        .unwrap();
        assert_eq!(q_icl.mode, "icl");
        assert_eq!(q_icl.topk, 32);
        assert_eq!(q_icl.min_frames, 4);
        assert_eq!(q_icl.repetition_penalty, 1.1);
        assert_eq!(q_icl.top_p, 0.95);

        assert!(parse_synth_options_for_model(
            r#"{"mode":"bad"}"#,
            WasmModelKind::Qwen3Tts06b
        )
        .is_err());
        assert!(parse_synth_options_for_model(
            r#"{"repetitionPenalty":0.0}"#,
            WasmModelKind::Qwen3Tts06b
        )
        .is_err());
        assert!(parse_synth_options_for_model(
            r#"{"topP":1.5}"#,
            WasmModelKind::Qwen3Tts06b
        )
        .is_err());

        assert_eq!(
            parse_model_kind("gpt-sovits-v2proplus").unwrap(),
            WasmModelKind::GptSovitsV2ProPlus
        );
        assert_eq!(parse_model_kind("gsv").unwrap(), WasmModelKind::GptSovitsV2ProPlus);
        assert_eq!(
            parse_model_kind("GPT-SoVITS").unwrap(),
            WasmModelKind::GptSovitsV2ProPlus
        );
        let gsv_def =
            parse_synth_options_for_model("{}", WasmModelKind::GptSovitsV2ProPlus).unwrap();
        assert_eq!(gsv_def.topk, 15);
        assert_eq!(gsv_def.temperature, 1.0);
        assert_eq!(gsv_def.repetition_penalty, 1.35);
        assert_eq!(gsv_def.max_frames, 300);
        assert_eq!(gsv_def.noise_scale, 0.5);
        assert_eq!(gsv_def.speed, 1.0);
        assert!(parse_synth_options_for_model(
            r#"{"noiseScale":3.0}"#,
            WasmModelKind::GptSovitsV2ProPlus
        )
        .is_err());
        assert!(parse_synth_options_for_model(
            r#"{"speed":0.1}"#,
            WasmModelKind::GptSovitsV2ProPlus
        )
        .is_err());
    }
}
