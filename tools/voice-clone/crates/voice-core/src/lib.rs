//! Clean-room MIT Rust + Burn `0.22.1` core library for `voice-clone`.
//!
//! Houses the reusable decoupled 12Hz audio tokenizer (`codec_12hz`), pure-Rust
//! quantization (`quant`), content-addressed chunked streaming loader (`package`),
//! and the `M5-TTS-50M-VoiceClone` inference runtime (`m5_tts`).

pub mod audio;
pub mod backend;
pub mod codec_12hz;
pub mod error;
pub mod m5_tts;
pub mod nn_layers;
pub mod package;
pub mod quant;
pub mod safetensors_io;
pub mod sampling;

pub use audio::{
    compare_waveforms, compute_audio_metrics, encode_wav_pcm16_bytes, read_wav_mono_24k_from_bytes,
    AudioMetrics, TrimInfo, WaveformComparisonReport, HOP_LENGTH, SAMPLE_RATE,
};
pub use backend::{is_cpu_device, resolve_device, BackendChoice, WgpuAdapterMetadata};
#[cfg(feature = "wgpu")]
pub use backend::init_wgpu_device_async;
pub use codec_12hz::{Codec12Hz, CodecPackageLoader, SHARED_CODEC_12HZ_SHA256};
pub use error::{Result, VoiceError};
pub use m5_tts::{
    resolve_lang_tag, GenerationOutput, GenerationProgress, M5PackageLoader, M5Tts,
};
pub use package::{
    export_chunked_bundle, BundleManifest, ExportedBundleSummary, PackageManifest,
    ShardLoadProgress, SharedCodecIdentity, MAX_TENSOR_BUFFER_BYTES, PACKAGE_SCHEMA_VERSION,
};
pub use quant::{PrecisionPolicy, ShardedQuantEmbedding, WeightFormat, DEFAULT_QUANT_GROUP_SIZE};
pub use sampling::{SamplingConfig, DEFAULT_READBACK_BATCH_FRAMES};