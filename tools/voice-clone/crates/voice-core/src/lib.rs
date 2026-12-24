//! Clean-room MIT Rust + Burn `0.22.1` core library for `voice-clone`.
//!
//! Houses the reusable decoupled 12Hz audio tokenizer (`codec_12hz`), pure-Rust
//! quantization (`quant`), content-addressed chunked streaming loader (`package`),
//! and the `M5-TTS-50M-VoiceClone` inference runtime (`m5_tts`).

pub mod audio;
pub mod backend;
pub mod codec_12hz;
pub mod ecapa_tdnn;
pub mod error;
pub mod gpt_sovits;
pub mod gsv_hubert;
pub mod gsv_sovits;
pub mod gsv_sv;
pub mod gsv_t2s;
pub mod m5_tts;
pub mod nn_layers;
pub mod package;
pub mod quant;
pub mod qwen3_tts;
pub mod safetensors_io;
pub mod sampling;

pub use audio::{
    compare_waveforms, compute_audio_metrics, encode_wav_pcm16_bytes, read_wav_gsv_reference,
    read_wav_gsv_reference_from_bytes, read_wav_mono_24k_from_bytes, read_wav_mono_native,
    AudioMetrics, GsvReferenceAudio, TrimInfo, WaveformComparisonReport,
    GSV_HUBERT_ZERO_PAD_SAMPLES, GSV_SAMPLE_RATE_32K, GSV_SSL_SAMPLE_RATE_16K, HOP_LENGTH,
    SAMPLE_RATE,
};
pub use backend::{is_cpu_device, resolve_device, BackendChoice, WgpuAdapterMetadata};
#[cfg(feature = "wgpu")]
pub use backend::init_wgpu_device_async;
pub use codec_12hz::{Codec12Hz, CodecPackageLoader, SHARED_CODEC_12HZ_SHA256};
pub use ecapa_tdnn::{compute_qwen3_mel_spectrogram, slaney_mel_filterbank, SpeakerEncoder};
pub use error::{Result, VoiceError};
pub use gpt_sovits::{
    gsv_preprocess_text, gsv_zero_bert_shape, resolve_gsv_g2p_lang, synthesize_gptsovits_staged,
    GptSovitsConfig, GptSovitsModel, GptSovitsOutput, GptSovitsPackageLoader,
    GptSovitsStagedOutput, GptSovitsStagedTimings, GsvPromptConditioning, GsvStage2Hubert,
};
pub use voice_ko_g2p::G2pLang;
pub use gsv_sovits::{GptSovitsStage4Trace, GsvPromptQuantizer, SoVitsDecoder};
pub use gsv_sv::{
    compute_kaldi_fbank_80, compute_linear_spectrogram_32k, slice_spec_704, ERes2NetV2,
    GSV_FBANK_BINS, GSV_REF_ENC_BINS, GSV_SPEC_BINS,
};
pub use gsv_t2s::{
    GptSovitsSamplingConfig, GptSovitsStage3Trace, T2sDecoder, T2sOutput, T2sProgress,
    GSV_EOS_TOKEN,
};
pub use m5_tts::{
    resolve_lang_tag, GenerationOutput, GenerationProgress, M5PackageLoader, M5Tts,
};
pub use package::{
    export_chunked_bundle, export_gptsovits_chunked_package, stream_stage_shards_from_dir,
    synthesize_qwen2_tokenizer_json, BundleManifest, ExportedBundleSummary,
    ExportedGptSovitsSummary, PackageManifest, PackageTensorAccumulator, ShardLoadProgress,
    SharedCodecIdentity, StageShardInfo, GSV_STAGE_CNHUBERT, GSV_STAGE_ERES2NETV2, GSV_STAGE_ORDER,
    GSV_STAGE_SOVITS, GSV_STAGE_T2S, MAX_TENSOR_BUFFER_BYTES, PACKAGE_SCHEMA_VERSION,
};
pub use quant::{
    embed_part_rows_for_dim, PrecisionPolicy, ShardedQuantEmbedding, WeightFormat,
    DEFAULT_QUANT_GROUP_SIZE, MAX_EMBED_PART_F32_BYTES,
};
pub use qwen3_tts::{
    compute_icl_cut_samples, decode_qwen3_waveform, decode_qwen3_waveform_async,
    resolve_qwen3_language, Qwen3CloneMode, Qwen3Config, Qwen3GenerationOutput,
    Qwen3PackageLoader, Qwen3SamplingConfig, Qwen3Stage3Trace, Qwen3Tts,
};
pub use sampling::{SamplingConfig, DEFAULT_READBACK_BATCH_FRAMES};