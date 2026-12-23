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
    DEFAULT_READBACK_BATCH_FRAMES, HOP_LENGTH, MAX_TENSOR_BUFFER_BYTES, SAMPLE_RATE,
};

/// Canonical error prefix emitted when synthesis stops due to cooperative cancellation.
pub const SYNTHESIS_CANCELLED_CODE: &str = "SYNTHESIS_CANCELLED";

/// Minimum WebGPU buffer size / storage binding size required by the tiled Q4/Q8/F16 packages.
pub const MIN_REQUIRED_GPU_BUFFER_BYTES: u64 = 18 * 1024 * 1024;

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

/// JSON synthesis options passed to `WasmVoiceEngine::synthesize_wav` and
/// `WasmVoiceEngine::synthesize_wav_with_callbacks`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct WasmSynthOptions {
    pub lang: String,
    pub accent: String,
    pub greedy: bool,
    pub temperature: f32,
    #[serde(alias = "topK", alias = "top_k")]
    pub topk: usize,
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
            lang: "auto".to_string(),
            accent: String::new(),
            greedy: false,
            temperature: 0.9,
            topk: 10,
            seed: 42,
            min_frames: 6,
            max_frames: default_max_frames(),
            max_silence_frames: None,
            readback_batch_frames: DEFAULT_READBACK_BATCH_FRAMES,
            trim_ref_silence: true,
        }
    }
}

/// Validate user-supplied synthesis options prior to running inference.
pub fn validate_synth_options(opts: &WasmSynthOptions) -> Result<(), String> {
    if !opts.temperature.is_finite() || !(0.0..=5.0).contains(&opts.temperature) {
        return Err(format!(
            "temperature must be finite and within 0.0..=5.0 (got {})",
            opts.temperature
        ));
    }
    if opts.topk == 0 {
        return Err("topK must be >= 1".to_string());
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
    pub seed: u64,
    pub max_frames: usize,
    pub encode_ms: f64,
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
    use voice_core::package::PackageManifest;
    use voice_core::{
        compute_audio_metrics, encode_wav_pcm16_bytes, read_wav_mono_24k_from_bytes,
        resolve_lang_tag, SamplingConfig, VoiceError,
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

    /// Stateful browser voice-cloning engine supporting incremental shard loading and
    /// WebGPU primary execution with `burn-flex` CPU fallback.
    #[wasm_bindgen]
    pub struct WasmVoiceEngine {
        choice: BackendChoice,
        requested_backend: RequestedBackend,
        fallback_reason: Option<String>,
        adapter_info: Option<WasmAdapterInfo>,
        codec_loader: Option<CodecPackageLoader>,
        lm_loader: Option<M5PackageLoader>,
        codec: Option<Codec12Hz>,
        lm: Option<M5Tts>,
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

        /// Initialize incremental loading for the `M5-TTS-50M` LM package.
        pub fn begin_lm_load(
            &mut self,
            manifest_json: &str,
            config_json: &str,
            conditioning_json: &str,
            tokenizer_bytes: &[u8],
        ) -> Result<JsValue, JsValue> {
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
            self.lm = None;
            self.lm_loader = Some(loader);
            let out = Object::new();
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
                .ok_or_else(|| js_err("LM loader not initialized; call begin_lm_load first"))?;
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

        /// Finalize the `M5-TTS-50M` LM and drop its incremental accumulator.
        pub fn finish_lm_load(&mut self) -> Result<JsValue, JsValue> {
            let loader = self
                .lm_loader
                .take()
                .ok_or_else(|| js_err("LM loader not initialized"))?;
            let lm = loader.finish().map_err(|e| js_err(e.to_string()))?;
            let max_buf = lm.max_tensor_buffer_bytes();
            let host_emb = lm.host_embedding_bytes();
            self.lm = Some(lm);
            let out = Object::new();
            let _ = Reflect::set(&out, &JsValue::from_str("ready"), &JsValue::TRUE);
            let _ = Reflect::set(&out, &JsValue::from_str("maxTensorBufferBytes"), &JsValue::from_f64(max_buf as f64));
            let _ = Reflect::set(&out, &JsValue::from_str("hostEmbeddingBytes"), &JsValue::from_f64(host_emb as f64));
            let _ = Reflect::set(&out, &JsValue::from_str("wasmMemoryBytes"), &JsValue::from_f64(wasm_memory_bytes() as f64));
            Ok(out.into())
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
            let lm = self.lm.as_ref().ok_or_else(|| js_err("LM not loaded"))?;
            let opts: WasmSynthOptions = if options_json.trim().is_empty() {
                WasmSynthOptions::default()
            } else {
                serde_json::from_str(options_json)
                    .map_err(|e| js_err(format!("invalid synthesis options: {e}")))?
            };
            validate_synth_options(&opts).map_err(js_err)?;

            let mut peak_wasm = wasm_memory_bytes();
            let lang_tag =
                resolve_lang_tag(&opts.lang, target_text).map_err(|e| js_err(e.to_string()))?;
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
            let effective_temp = if opts.greedy { 0.0 } else { opts.temperature };
            let ref_frames = ref_codes.len();
            let is_cpu = self.choice == BackendChoice::Cpu;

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
                backend: self.backend(),
                lang: lang_tag,
                ref_frames,
                frames: gen.codec_codes.len(),
                frames_generated: gen.codec_codes.len(),
                eos_hit: gen.eos_hit,
                silence_guard_triggered: gen.silence_guard_triggered,
                lm_readbacks: gen.lm_readbacks,
                lm_batch_frames: gen.lm_batch_frames,
                greedy: opts.greedy,
                temperature: effective_temp,
                top_k: opts.topk,
                seed: opts.seed,
                max_frames: opts.max_frames,
                encode_ms: round_2(encode_ms),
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
                max_tensor_buffer_bytes: codec
                    .max_tensor_buffer_bytes()
                    .max(lm.max_tensor_buffer_bytes()),
                host_embedding_bytes: lm.host_embedding_bytes(),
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
}
