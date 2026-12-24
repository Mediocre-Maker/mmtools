mod golden;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use serde_json::json;
use voice_core::audio::{
    compare_waveforms, compute_audio_metrics, read_wav_gsv_reference, read_wav_mono_24k,
    write_wav_pcm16, AudioMetrics, TrimInfo, WaveformComparisonReport, GSV_SAMPLE_RATE_32K,
    SAMPLE_RATE,
};
use voice_core::backend::{device_summary, resolve_device, BackendChoice};
use voice_core::codec_12hz::{Codec12Hz, CODEC_EMA_EPS, SHARED_CODEC_12HZ_SHA256};
use voice_core::error::{Result, VoiceError};
use voice_core::gpt_sovits::{gsv_preprocess_text, GptSovitsModel};
use voice_core::gsv_t2s::GptSovitsSamplingConfig;
use voice_core::m5_tts::{resolve_lang_tag, M5Tts};
use voice_core::package::{
    export_chunked_bundle, export_gptsovits_chunked_package, load_bundle_manifest,
    load_package_manifest, resolve_package_dir, BundleManifest, ExportedBundleSummary,
    ExportedGptSovitsSummary, PackageManifest, PACKAGE_SCHEMA_VERSION,
    SHARD_DEFAULT_TARGET_BYTES, SHARD_MAX_BYTES, SHARD_MIN_BYTES,
};
use voice_core::quant::{WeightFormat, DEFAULT_QUANT_GROUP_SIZE};
use voice_core::qwen3_tts::{
    decode_qwen3_waveform, resolve_qwen3_language, Qwen3CloneMode, Qwen3SamplingConfig, Qwen3Tts,
};
use voice_core::safetensors_io::{
    inspect_safetensors_file, read_file_bytes, sha256_file, SafetensorsSummary,
};
use voice_core::sampling::SamplingConfig;

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
enum CliModelKind {
    Auto,
    #[value(name = "m5-tts-50m")]
    M5Tts50m,
    #[value(name = "qwen3-tts-0.6b")]
    Qwen3Tts06b,
    #[value(name = "gpt-sovits-v2proplus")]
    GptSovitsV2ProPlus,
}

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
enum CliCloneMode {
    Xvector,
    Icl,
}

impl From<CliCloneMode> for Qwen3CloneMode {
    fn from(value: CliCloneMode) -> Self {
        match value {
            CliCloneMode::Xvector => Qwen3CloneMode::Xvector,
            CliCloneMode::Icl => Qwen3CloneMode::Icl,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedModel {
    M5Tts50m,
    Qwen3Tts06b,
    GptSovitsV2ProPlus,
}

impl ResolvedModel {
    fn as_str(self) -> &'static str {
        match self {
            Self::M5Tts50m => "m5-tts-50m",
            Self::Qwen3Tts06b => "qwen3-tts-0.6b",
            Self::GptSovitsV2ProPlus => "gpt-sovits-v2proplus",
        }
    }
}

fn detect_model_kind(model_dir: &Path, requested: CliModelKind) -> Result<ResolvedModel> {
    let mut detected = None;
    let manifest_path = model_dir.join("manifest.json");
    if manifest_path.exists() {
        let raw: serde_json::Value = serde_json::from_slice(&read_file_bytes(&manifest_path)?)?;
        let kind = raw
            .get("package_kind")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if kind == "voice-clone-bundle" {
            let lm_kind = raw["lm"]["package_kind"].as_str().unwrap_or("");
            if lm_kind == "qwen3-tts-lm" {
                detected = Some(ResolvedModel::Qwen3Tts06b);
            } else if lm_kind == "m5-tts-lm" {
                detected = Some(ResolvedModel::M5Tts50m);
            }
        } else if kind == "qwen3-tts-lm" {
            detected = Some(ResolvedModel::Qwen3Tts06b);
        } else if kind == "m5-tts-lm" {
            detected = Some(ResolvedModel::M5Tts50m);
        } else if kind == "gpt-sovits-v2proplus" {
            detected = Some(ResolvedModel::GptSovitsV2ProPlus);
        }
    }
    if detected.is_none() {
        let cfg_path = model_dir.join("config.json");
        if cfg_path.exists() {
            let raw: serde_json::Value = serde_json::from_slice(&read_file_bytes(&cfg_path)?)?;
            if raw.get("model_type").and_then(|v| v.as_str()) == Some("qwen3_tts") {
                detected = Some(ResolvedModel::Qwen3Tts06b);
            } else if raw.get("model_type").and_then(|v| v.as_str()) == Some("gpt_sovits_v2proplus")
            {
                detected = Some(ResolvedModel::GptSovitsV2ProPlus);
            } else if raw.get("backbone_flavor").is_some() {
                detected = Some(ResolvedModel::M5Tts50m);
            }
        }
    }

    match (requested, detected) {
        (CliModelKind::Auto, Some(m)) => Ok(m),
        (CliModelKind::Auto, None) => Ok(ResolvedModel::M5Tts50m),
        (CliModelKind::M5Tts50m, Some(other)) if other != ResolvedModel::M5Tts50m => {
            Err(VoiceError::InvalidArgument(format!(
                "--model m5-tts-50m does not match detected {} directory {}",
                other.as_str(),
                model_dir.display()
            )))
        }
        (CliModelKind::Qwen3Tts06b, Some(other)) if other != ResolvedModel::Qwen3Tts06b => {
            Err(VoiceError::InvalidArgument(format!(
                "--model qwen3-tts-0.6b does not match detected {} directory {}",
                other.as_str(),
                model_dir.display()
            )))
        }
        (CliModelKind::GptSovitsV2ProPlus, Some(other))
            if other != ResolvedModel::GptSovitsV2ProPlus =>
        {
            Err(VoiceError::InvalidArgument(format!(
                "--model gpt-sovits-v2proplus does not match detected {} directory {}",
                other.as_str(),
                model_dir.display()
            )))
        }
        (CliModelKind::M5Tts50m, _) => Ok(ResolvedModel::M5Tts50m),
        (CliModelKind::Qwen3Tts06b, _) => Ok(ResolvedModel::Qwen3Tts06b),
        (CliModelKind::GptSovitsV2ProPlus, _) => Ok(ResolvedModel::GptSovitsV2ProPlus),
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliBackend {
    Cpu,
    Wgpu,
}

impl From<CliBackend> for BackendChoice {
    fn from(value: CliBackend) -> Self {
        match value {
            CliBackend::Cpu => BackendChoice::Cpu,
            CliBackend::Wgpu => BackendChoice::Wgpu,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PrepDtype {
    F32,
    F16,
    Q8,
    Q4,
}

impl From<PrepDtype> for WeightFormat {
    fn from(value: PrepDtype) -> Self {
        match value {
            PrepDtype::F32 => WeightFormat::F32,
            PrepDtype::F16 => WeightFormat::F16,
            PrepDtype::Q8 => WeightFormat::Q8,
            PrepDtype::Q4 => WeightFormat::Q4,
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "voice-cli",
    version,
    about = "Clean-room MIT Rust + Burn 0.22.1 CLI for M5-TTS-50M, Qwen3-TTS-0.6B, GPT-SoVITS v2ProPlus, and the shared 12Hz audio tokenizer"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
#[allow(clippy::large_enum_variant)]
enum Commands {
    /// Emit machine-readable CLI schema (commands, flags, defaults, ranges, exit codes).
    Schema {
        #[arg(long)]
        json: bool,
    },

    /// Inspect raw safetensors or chunked v2 package directories, checksums, and tensor counts.
    Inspect {
        #[arg(long, value_enum, default_value_t = CliModelKind::Auto)]
        model: CliModelKind,
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        codec_dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },

    /// Export a versioned chunked (16-32 MiB shards) bundle with f32/f16/q8/q4 precision.
    Prep {
        #[arg(long, value_enum, default_value_t = CliModelKind::Auto)]
        model: CliModelKind,
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        codec_dir: Option<PathBuf>,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, value_enum, default_value_t = PrepDtype::F16)]
        dtype: PrepDtype,
        #[arg(long)]
        chunked: bool,
        #[arg(long, default_value_t = DEFAULT_QUANT_GROUP_SIZE)]
        group_size: usize,
        #[arg(long, default_value_t = SHARD_DEFAULT_TARGET_BYTES / (1024 * 1024))]
        shard_max_mb: usize,
        #[arg(long)]
        json: bool,
    },

    /// Synthesize speech from a reference audio clip, optional transcript, and target text.
    Synthesize {
        #[arg(long, value_enum, default_value_t = CliModelKind::Auto)]
        model: CliModelKind,
        #[arg(long, value_enum, default_value_t = CliCloneMode::Xvector)]
        mode: CliCloneMode,
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        codec_dir: Option<PathBuf>,
        #[arg(long)]
        ref_audio: PathBuf,
        #[arg(long, default_value = "")]
        ref_text: String,
        #[arg(long, default_value = "auto")]
        ref_lang: String,
        #[arg(long)]
        text: String,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, visible_alias = "language", default_value = "auto")]
        lang: String,
        #[arg(long, default_value = "")]
        accent: String,
        #[arg(long, value_enum, default_value_t = CliBackend::Cpu)]
        backend: CliBackend,
        #[arg(long)]
        greedy: bool,
        #[arg(long, default_value_t = 0.9)]
        temperature: f32,
        #[arg(long, visible_alias = "top-k")]
        topk: Option<usize>,
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        #[arg(long, default_value_t = 1.05)]
        repetition_penalty: f32,
        #[arg(long, default_value_t = 0.5)]
        noise_scale: f32,
        #[arg(long, default_value_t = 0.9)]
        subtalker_temperature: f32,
        #[arg(long, default_value_t = 50)]
        subtalker_top_k: usize,
        #[arg(long)]
        no_subtalker_dosample: bool,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, visible_alias = "min-new-tokens")]
        min_frames: Option<usize>,
        #[arg(long, visible_alias = "max-new-tokens", default_value_t = 400)]
        max_frames: usize,
        #[arg(long)]
        max_silence_frames: Option<usize>,
        #[arg(long, default_value_t = voice_core::DEFAULT_READBACK_BATCH_FRAMES)]
        batch_frames: usize,
        #[arg(long)]
        no_trim_ref_silence: bool,
        #[arg(long)]
        json: bool,
    },

    /// Run Stage 1-4 numerical equivalence checks against exported Golden Test fixtures.
    VerifyGolden {
        #[arg(long, value_enum, default_value_t = CliModelKind::Auto)]
        model: CliModelKind,
        #[arg(long, value_enum)]
        mode: Option<CliCloneMode>,
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        codec_dir: Option<PathBuf>,
        #[arg(long)]
        fixtures_dir: PathBuf,
        #[arg(long, value_enum, default_value_t = CliBackend::Cpu)]
        backend: CliBackend,
        #[arg(long, visible_alias = "language", default_value = "both")]
        lang: String,
        #[arg(long)]
        strict: bool,
        #[arg(long)]
        json: bool,
    },

    /// Compare two mono WAV files using waveform, multi-res STFT, log-mel, and artifact metrics.
    CompareWav {
        #[arg(long)]
        ref_wav: PathBuf,
        #[arg(long)]
        cand_wav: PathBuf,
        #[arg(long)]
        json: bool,
    },
}

impl Commands {
    fn is_json(&self) -> bool {
        match self {
            Commands::Schema { json }
            | Commands::Inspect { json, .. }
            | Commands::Prep { json, .. }
            | Commands::Synthesize { json, .. }
            | Commands::VerifyGolden { json, .. }
            | Commands::CompareWav { json, .. } => *json,
        }
    }
}

#[derive(Serialize)]
struct ErrorResponse<'a> {
    ok: bool,
    exit_code: u8,
    error: &'a str,
}

#[derive(Serialize)]
#[serde(tag = "format", rename_all = "snake_case")]
enum InspectReport {
    Safetensors {
        ok: bool,
        model: String,
        lm_dir: String,
        lm_config: serde_json::Value,
        lm_conditioning: Option<serde_json::Value>,
        lm_generation_config: Option<serde_json::Value>,
        lm_tokenizer_sha256: Option<String>,
        lm_weights: SafetensorsSummary,
        lm_component_params: BTreeMap<String, usize>,
        codec: Option<CodecInspectReport>,
    },
    ChunkedBundle {
        ok: bool,
        bundle_dir: String,
        manifest: BundleManifest,
    },
    ChunkedPackage {
        ok: bool,
        package_dir: String,
        manifest: PackageManifest,
    },
    GptSovitsFolded {
        ok: bool,
        model: String,
        model_dir: String,
        config: serde_json::Value,
        components: BTreeMap<String, SafetensorsSummary>,
    },
}

#[derive(Serialize)]
struct CodecInspectReport {
    codec_dir: String,
    codec_config: Option<serde_json::Value>,
    codec_weights: SafetensorsSummary,
    expected_shared_sha256: &'static str,
    codec_byte_identical_to_shared_12hz: bool,
}

#[derive(Serialize)]
#[serde(untagged)]
enum PrepSummaryUnion {
    Bundle(ExportedBundleSummary),
    GptSovits(ExportedGptSovitsSummary),
}

#[derive(Serialize)]
struct PrepReport {
    ok: bool,
    #[serde(flatten)]
    summary: PrepSummaryUnion,
}

#[derive(Serialize)]
struct TimingsMs {
    load_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    speaker_encoder_ms: Option<f64>,
    encoder_ms: f64,
    lm_ms: f64,
    decoder_ms: f64,
    total_infer_ms: f64,
}

#[derive(Serialize)]
struct SynthesizeReport {
    ok: bool,
    model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    mode: Option<String>,
    backend: String,
    lm_package_dtype: String,
    codec_package_dtype: String,
    max_tensor_buffer_bytes: usize,
    host_embedding_bytes: usize,
    lang: String,
    out_wav: String,
    greedy: bool,
    temperature: f32,
    topk: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    repetition_penalty: Option<f32>,
    seed: u64,
    ref_info: TrimInfo,
    ref_frames: usize,
    gen_frames: usize,
    eos_hit: bool,
    silence_guard_triggered: bool,
    lm_readbacks: usize,
    lm_batch_frames: usize,
    timings_ms: TimingsMs,
    rtf: f64,
    peak_rss_mb: Option<f64>,
    wav_metrics: AudioMetrics,
}

#[derive(Serialize)]
struct CompareWavReport {
    ok: bool,
    ref_wav: String,
    cand_wav: String,
    #[serde(flatten)]
    metrics: WaveformComparisonReport,
}

fn build_schema() -> serde_json::Value {
    json!({
        "name": "voice-cli",
        "version": env!("CARGO_PKG_VERSION"),
        "license": "MIT",
        "package_schema_version": PACKAGE_SCHEMA_VERSION,
        "shared_codec_12hz_sha256": SHARED_CODEC_12HZ_SHA256,
        "supported_models": ["m5-tts-50m", "qwen3-tts-0.6b", "gpt-sovits-v2proplus"],
        "exit_codes": {
            "0": "success / golden verification passed",
            "1": "usage, I/O, or runtime error",
            "2": "golden verification gate failure"
        },
        "commands": [
            {
                "name": "schema",
                "args": [
                    { "name": "--json", "type": "bool", "default": false }
                ]
            },
            {
                "name": "inspect",
                "args": [
                    { "name": "--model", "type": "enum(auto|m5-tts-50m|qwen3-tts-0.6b|gpt-sovits-v2proplus)", "default": "auto" },
                    { "name": "--model-dir", "type": "path", "required": true },
                    { "name": "--codec-dir", "type": "path", "required": false },
                    { "name": "--json", "type": "bool", "default": false }
                ]
            },
            {
                "name": "prep",
                "args": [
                    { "name": "--model", "type": "enum(auto|m5-tts-50m|qwen3-tts-0.6b|gpt-sovits-v2proplus)", "default": "auto" },
                    { "name": "--model-dir", "type": "path", "required": true },
                    { "name": "--codec-dir", "type": "path", "required": false, "note": "optional when --model-dir contains speech_tokenizer/ or for gpt-sovits-v2proplus" },
                    { "name": "--out-dir", "type": "path", "required": true },
                    { "name": "--dtype", "type": "enum(f32|f16|q8|q4)", "default": "f16" },
                    { "name": "--chunked", "type": "bool", "default": true, "note": "accepted explicitly; schema_version=2 chunked export is always enabled" },
                    { "name": "--group-size", "type": "usize", "default": DEFAULT_QUANT_GROUP_SIZE, "range": "8..=256" },
                    { "name": "--shard-max-mb", "type": "usize", "default": SHARD_DEFAULT_TARGET_BYTES / (1024 * 1024), "range": format!("{}..={}", SHARD_MIN_BYTES / (1024 * 1024), SHARD_MAX_BYTES / (1024 * 1024)) },
                    { "name": "--json", "type": "bool", "default": false }
                ]
            },
            {
                "name": "synthesize",
                "args": [
                    { "name": "--model", "type": "enum(auto|m5-tts-50m|qwen3-tts-0.6b|gpt-sovits-v2proplus)", "default": "auto" },
                    { "name": "--mode", "type": "enum(xvector|icl)", "default": "xvector" },
                    { "name": "--model-dir", "type": "path", "required": true },
                    { "name": "--codec-dir", "type": "path", "required": false, "note": "required for m5-tts-50m and qwen3-tts-0.6b unless bundled" },
                    { "name": "--ref-audio", "type": "path", "required": true },
                    { "name": "--ref-text", "type": "string", "default": "", "note": "required for m5-tts-50m, gpt-sovits-v2proplus, and qwen3-tts-0.6b icl mode" },
                    { "name": "--ref-lang", "type": "string", "default": "auto" },
                    { "name": "--text", "type": "string", "required": true },
                    { "name": "--out", "type": "path", "required": true },
                    { "name": "--lang", "aliases": ["--language"], "type": "string", "default": "auto" },
                    { "name": "--accent", "type": "string", "default": "" },
                    { "name": "--backend", "type": "enum(cpu|wgpu)", "default": "cpu" },
                    { "name": "--greedy", "type": "bool", "default": false },
                    { "name": "--temperature", "type": "f32", "default": 0.9, "range": "0.0..=5.0" },
                    { "name": "--topk", "aliases": ["--top-k"], "type": "usize?", "default": "10 (m5) / 50 (qwen3) / 15 (gsv)" },
                    { "name": "--top-p", "type": "f32", "default": 1.0, "range": "0.0..=1.0" },
                    { "name": "--repetition-penalty", "type": "f32", "default": 1.05 },
                    { "name": "--noise-scale", "type": "f32", "default": 0.5 },
                    { "name": "--subtalker-temperature", "type": "f32", "default": 0.9 },
                    { "name": "--subtalker-top-k", "type": "usize", "default": 50 },
                    { "name": "--no-subtalker-dosample", "type": "bool", "default": false },
                    { "name": "--seed", "type": "u64", "default": 42 },
                    { "name": "--min-frames", "aliases": ["--min-new-tokens"], "type": "usize?", "default": "6 (m5) / 2 (qwen3)" },
                    { "name": "--max-frames", "aliases": ["--max-new-tokens"], "type": "usize", "default": 400 },
                    { "name": "--max-silence-frames", "type": "usize?", "default": null },
                    { "name": "--batch-frames", "type": "usize", "default": voice_core::DEFAULT_READBACK_BATCH_FRAMES },
                    { "name": "--no-trim-ref-silence", "type": "bool", "default": false },
                    { "name": "--json", "type": "bool", "default": false }
                ]
            },
            {
                "name": "verify-golden",
                "args": [
                    { "name": "--model", "type": "enum(auto|m5-tts-50m|qwen3-tts-0.6b|gpt-sovits-v2proplus)", "default": "auto" },
                    { "name": "--mode", "type": "enum(xvector|icl)?", "default": null },
                    { "name": "--model-dir", "type": "path", "required": true },
                    { "name": "--codec-dir", "type": "path", "required": false, "note": "required for m5-tts-50m and qwen3-tts-0.6b unless bundled" },
                    { "name": "--fixtures-dir", "type": "path", "required": true },
                    { "name": "--backend", "type": "enum(cpu|wgpu)", "default": "cpu" },
                    { "name": "--lang", "aliases": ["--language"], "type": "enum(en|ko|both|all|en_xvector|en_icl|ko_xvector|ko_icl|cross_ko_to_en|cross_en_to_ko)", "default": "both" },
                    { "name": "--strict", "type": "bool", "default": false },
                    { "name": "--json", "type": "bool", "default": false }
                ]
            },
            {
                "name": "compare-wav",
                "args": [
                    { "name": "--ref-wav", "type": "path", "required": true },
                    { "name": "--cand-wav", "type": "path", "required": true },
                    { "name": "--json", "type": "bool", "default": false }
                ]
            }
        ]
    })
}

fn read_peak_rss_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some((kb / 1024.0 * 100.0).round() / 100.0);
        }
    }
    None
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

fn run_inspect(
    requested_model: CliModelKind,
    model_dir: &Path,
    codec_dir: Option<&Path>,
) -> Result<InspectReport> {
    let manifest_path = model_dir.join("manifest.json");
    if manifest_path.exists() {
        let raw: serde_json::Value = serde_json::from_slice(&read_file_bytes(&manifest_path)?)?;
        let kind = raw.get("package_kind").and_then(|v| v.as_str());
        if kind == Some("voice-clone-bundle") {
            let _ = detect_model_kind(model_dir, requested_model)?;
            let manifest = load_bundle_manifest(&manifest_path)?;
            return Ok(InspectReport::ChunkedBundle {
                ok: true,
                bundle_dir: model_dir.display().to_string(),
                manifest,
            });
        }
        if kind == Some("m5-tts-lm")
            || kind == Some("qwen3-tts-lm")
            || kind == Some("gpt-sovits-v2proplus")
            || kind == Some("shared-codec-12hz")
        {
            if kind != Some("shared-codec-12hz") {
                let _ = detect_model_kind(model_dir, requested_model)?;
            }
            let manifest = load_package_manifest(&manifest_path)?;
            return Ok(InspectReport::ChunkedPackage {
                ok: true,
                package_dir: model_dir.display().to_string(),
                manifest,
            });
        }
    }

    let model_kind = detect_model_kind(model_dir, requested_model)?;
    let lm_config: serde_json::Value =
        serde_json::from_slice(&read_file_bytes(&model_dir.join("config.json"))?)?;
    if model_kind == ResolvedModel::GptSovitsV2ProPlus {
        let mut components = BTreeMap::new();
        for fname in [
            "cnhubert.safetensors",
            "eres2netv2.safetensors",
            "t2s_s1v3.safetensors",
            "sovits_v2proplus.safetensors",
        ] {
            let (summary, _) = inspect_safetensors_file(&model_dir.join(fname))?;
            components.insert(fname.to_string(), summary);
        }
        return Ok(InspectReport::GptSovitsFolded {
            ok: true,
            model: model_kind.as_str().to_string(),
            model_dir: model_dir.display().to_string(),
            config: lm_config,
            components,
        });
    }
    let cond_path = model_dir.join("conditioning.json");
    let lm_conditioning = if cond_path.exists() {
        Some(serde_json::from_slice(&read_file_bytes(&cond_path)?)?)
    } else {
        None
    };
    let gen_cfg_path = model_dir.join("generation_config.json");
    let lm_generation_config = if gen_cfg_path.exists() {
        Some(serde_json::from_slice(&read_file_bytes(&gen_cfg_path)?)?)
    } else {
        None
    };
    let tok_nested = model_dir.join("tokenizer").join("tokenizer.json");
    let tok_direct = model_dir.join("tokenizer.json");
    let lm_tokenizer_sha256 = if tok_nested.exists() {
        Some(sha256_file(&tok_nested)?)
    } else if tok_direct.exists() {
        Some(sha256_file(&tok_direct)?)
    } else {
        None
    };

    let (lm_weights, lm_tensors) = inspect_safetensors_file(&model_dir.join("model.safetensors"))?;
    let mut lm_component_params = BTreeMap::new();
    for t in &lm_tensors {
        let parts: Vec<&str> = t.name.split('.').collect();
        let prefix = if parts.first() == Some(&"talker") && parts.len() >= 2 {
            format!("{}.{}", parts[0], parts[1])
        } else {
            parts.first().copied().unwrap_or("other").to_string()
        };
        *lm_component_params.entry(prefix).or_insert(0) += t.numel;
    }

    let effective_codec_dir = codec_dir.map(Path::to_path_buf).or_else(|| {
        let nested = model_dir.join("speech_tokenizer");
        if nested.join("model.safetensors").exists() {
            Some(nested)
        } else {
            None
        }
    });
    let codec = match effective_codec_dir {
        Some(dir) => {
            let resolved = resolve_package_dir(&dir, "codec")?;
            let cfg_path = resolved.join("config.json");
            let codec_config = if cfg_path.exists() {
                Some(serde_json::from_slice(&read_file_bytes(&cfg_path)?)?)
            } else {
                None
            };
            let (codec_weights, _) =
                inspect_safetensors_file(&resolved.join("model.safetensors"))?;
            let byte_identical = codec_weights.sha256 == SHARED_CODEC_12HZ_SHA256;
            Some(CodecInspectReport {
                codec_dir: resolved.display().to_string(),
                codec_config,
                codec_weights,
                expected_shared_sha256: SHARED_CODEC_12HZ_SHA256,
                codec_byte_identical_to_shared_12hz: byte_identical,
            })
        }
        None => None,
    };

    Ok(InspectReport::Safetensors {
        ok: true,
        model: model_kind.as_str().to_string(),
        lm_dir: model_dir.display().to_string(),
        lm_config,
        lm_conditioning,
        lm_generation_config,
        lm_tokenizer_sha256,
        lm_weights,
        lm_component_params,
        codec,
    })
}

fn run_prep(
    requested_model: CliModelKind,
    model_dir: &Path,
    codec_dir_opt: Option<&Path>,
    out_dir: &Path,
    dtype: PrepDtype,
    group_size: usize,
    shard_max_mb: usize,
) -> Result<PrepReport> {
    let model_kind = detect_model_kind(model_dir, requested_model)?;
    let min_mb = SHARD_MIN_BYTES / (1024 * 1024);
    let max_mb = SHARD_MAX_BYTES / (1024 * 1024);
    if !(min_mb..=max_mb).contains(&shard_max_mb) {
        return Err(VoiceError::InvalidArgument(format!(
            "--shard-max-mb must be within {min_mb}..={max_mb} (got {shard_max_mb})"
        )));
    }
    let fmt: WeightFormat = dtype.into();
    if fmt.uses_groups() && !(8..=256).contains(&group_size) {
        return Err(VoiceError::InvalidArgument(format!(
            "--group-size must be within 8..=256 (got {group_size})"
        )));
    }
    let target_bytes = shard_max_mb * 1024 * 1024;
    if model_kind == ResolvedModel::GptSovitsV2ProPlus {
        let summary = export_gptsovits_chunked_package(
            model_dir,
            out_dir,
            fmt,
            group_size,
            target_bytes,
        )?;
        return Ok(PrepReport {
            ok: true,
            summary: PrepSummaryUnion::GptSovits(summary),
        });
    }
    let bundled_codec = model_dir.join("speech_tokenizer");
    let codec_dir_buf = match codec_dir_opt {
        Some(p) => p.to_path_buf(),
        None if bundled_codec.exists() => bundled_codec,
        None => {
            return Err(VoiceError::InvalidArgument(
                "--codec-dir is required when --model-dir does not contain speech_tokenizer/"
                    .to_string(),
            ));
        }
    };
    let resolved_codec = resolve_package_dir(&codec_dir_buf, "codec")?;
    let summary = export_chunked_bundle(
        model_dir,
        &resolved_codec,
        out_dir,
        fmt,
        group_size,
        target_bytes,
        SHARED_CODEC_12HZ_SHA256,
        CODEC_EMA_EPS,
    )?;
    Ok(PrepReport {
        ok: true,
        summary: PrepSummaryUnion::Bundle(summary),
    })
}

fn require_codec_dir(model_dir: &Path, codec_dir: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = codec_dir {
        return Ok(p.to_path_buf());
    }
    let nested = model_dir.join("speech_tokenizer");
    if nested.exists() {
        return Ok(nested);
    }
    let bundled = model_dir.join("codec");
    if bundled.exists() {
        return Ok(bundled);
    }
    Err(VoiceError::InvalidArgument(
        "--codec-dir is required for m5-tts-50m and qwen3-tts-0.6b".to_string(),
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_synthesize(
    requested_model: CliModelKind,
    mode: CliCloneMode,
    model_dir: &Path,
    codec_dir_opt: Option<&Path>,
    ref_audio: &Path,
    ref_text: &str,
    ref_lang: &str,
    text: &str,
    out: &Path,
    lang: &str,
    accent: &str,
    backend: BackendChoice,
    greedy: bool,
    temperature: f32,
    topk_opt: Option<usize>,
    top_p: f32,
    repetition_penalty: f32,
    noise_scale: f32,
    subtalker_temperature: f32,
    subtalker_top_k: usize,
    no_subtalker_dosample: bool,
    seed: u64,
    min_frames_opt: Option<usize>,
    max_frames: usize,
    max_silence_frames: Option<usize>,
    batch_frames: usize,
    trim_silence: bool,
) -> Result<SynthesizeReport> {
    if !(0.0..=5.0).contains(&temperature) {
        return Err(VoiceError::InvalidArgument(
            "--temperature must be within 0.0..=5.0".to_string(),
        ));
    }
    if !(0.0..=1.0).contains(&top_p) {
        return Err(VoiceError::InvalidArgument(
            "--top-p must be within 0.0..=1.0".to_string(),
        ));
    }
    if repetition_penalty <= 0.0 || !repetition_penalty.is_finite() {
        return Err(VoiceError::InvalidArgument(
            "--repetition-penalty must be finite and > 0".to_string(),
        ));
    }

    let model_kind = detect_model_kind(model_dir, requested_model)?;
    let device = resolve_device(backend)?;
    let backend_str = device_summary(backend, &device);

    match model_kind {
        ResolvedModel::M5Tts50m => {
            let codec_dir = require_codec_dir(model_dir, codec_dir_opt)?;
            if ref_text.trim().is_empty() {
                return Err(VoiceError::InvalidArgument(
                    "--ref-text is required for m5-tts-50m".to_string(),
                ));
            }
            let topk = topk_opt.unwrap_or(10);
            if topk == 0 {
                return Err(VoiceError::InvalidArgument("--topk must be >= 1".to_string()));
            }
            let min_frames = min_frames_opt.unwrap_or(6);
            let resolved_lang = resolve_lang_tag(lang, text)?;

            let t_load0 = Instant::now();
            let codec = Codec12Hz::load(&codec_dir, &device)?;
            let lm = M5Tts::load(model_dir, &device)?;
            let load_ms = t_load0.elapsed().as_secs_f64() * 1000.0;

            let (ref_wav, ref_info) = read_wav_mono_24k(ref_audio, trim_silence, 0.01, 80)?;
            let prompt_ids = lm.tokenize_prompt(ref_text, text, &resolved_lang, accent)?;

            let t_enc0 = Instant::now();
            let ref_codes = codec.encode(&ref_wav)?;
            let encoder_ms = t_enc0.elapsed().as_secs_f64() * 1000.0;

            let cfg = SamplingConfig {
                greedy,
                temperature,
                topk,
                seed,
                min_frames,
                max_frames,
                max_silence_frames,
                readback_batch_frames: batch_frames.max(1),
            };
            let t_lm0 = Instant::now();
            let gen = lm.generate_codes(&prompt_ids, &ref_codes, &cfg, None)?;
            let lm_ms = t_lm0.elapsed().as_secs_f64() * 1000.0;

            let t_dec0 = Instant::now();
            let out_wav = codec.decode(&gen.codec_codes)?;
            let decoder_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;

            write_wav_pcm16(out, &out_wav, SAMPLE_RATE)?;
            let wav_metrics = compute_audio_metrics(&out_wav, SAMPLE_RATE);
            let total_infer_ms = encoder_ms + lm_ms + decoder_ms;
            let rtf = if wav_metrics.duration_s > 0.0 {
                (total_infer_ms / 1000.0) / wav_metrics.duration_s
            } else {
                f64::INFINITY
            };

            Ok(SynthesizeReport {
                ok: true,
                model: model_kind.as_str().to_string(),
                mode: None,
                backend: backend_str,
                lm_package_dtype: lm.package_dtype().to_string(),
                codec_package_dtype: codec.package_dtype().to_string(),
                max_tensor_buffer_bytes: lm
                    .max_tensor_buffer_bytes()
                    .max(codec.max_tensor_buffer_bytes()),
                host_embedding_bytes: lm.host_embedding_bytes(),
                lang: resolved_lang,
                out_wav: out.display().to_string(),
                greedy,
                temperature: if greedy { 0.0 } else { temperature },
                topk,
                repetition_penalty: None,
                seed,
                ref_info,
                ref_frames: ref_codes.len(),
                gen_frames: gen.codec_codes.len(),
                eos_hit: gen.eos_hit,
                silence_guard_triggered: gen.silence_guard_triggered,
                lm_readbacks: gen.lm_readbacks,
                lm_batch_frames: gen.lm_batch_frames,
                timings_ms: TimingsMs {
                    load_ms: round2(load_ms),
                    speaker_encoder_ms: None,
                    encoder_ms: round2(encoder_ms),
                    lm_ms: round2(lm_ms),
                    decoder_ms: round2(decoder_ms),
                    total_infer_ms: round2(total_infer_ms),
                },
                rtf: round4(rtf),
                peak_rss_mb: read_peak_rss_mb(),
                wav_metrics,
            })
        }
        ResolvedModel::Qwen3Tts06b => {
            let codec_dir = require_codec_dir(model_dir, codec_dir_opt)?;
            let clone_mode: Qwen3CloneMode = mode.into();
            if clone_mode == Qwen3CloneMode::Icl && ref_text.trim().is_empty() {
                return Err(VoiceError::InvalidArgument(
                    "--ref-text is required for qwen3-tts-0.6b --mode icl".to_string(),
                ));
            }
            let topk = topk_opt.unwrap_or(50);
            if topk == 0 {
                return Err(VoiceError::InvalidArgument("--topk must be >= 1".to_string()));
            }
            let min_frames = min_frames_opt.unwrap_or(2);

            let t_load0 = Instant::now();
            let codec = Codec12Hz::load(&codec_dir, &device)?;
            let model = Qwen3Tts::load(model_dir, &device)?;
            let load_ms = t_load0.elapsed().as_secs_f64() * 1000.0;

            let (resolved_lang, language_id) = resolve_qwen3_language(lang, &model.config)?;
            let (ref_wav, ref_info) = read_wav_mono_24k(ref_audio, trim_silence, 0.01, 80)?;
            let target_toks = model.tokenize_target(text)?;
            let ref_toks_opt = if clone_mode == Qwen3CloneMode::Icl {
                Some(model.tokenize_ref(ref_text)?)
            } else {
                None
            };

            let t_spk0 = Instant::now();
            let (spk_emb, _, _) = model.extract_speaker_embedding(&ref_wav)?;
            let spk_ms = t_spk0.elapsed().as_secs_f64() * 1000.0;

            let t_enc0 = Instant::now();
            let ref_codes_opt = if clone_mode == Qwen3CloneMode::Icl {
                Some(codec.encode(&ref_wav)?)
            } else {
                None
            };
            let encoder_ms = t_enc0.elapsed().as_secs_f64() * 1000.0;

            let q_cfg = Qwen3SamplingConfig {
                do_sample: !greedy,
                temperature,
                top_k: topk,
                top_p,
                repetition_penalty,
                subtalker_dosample: !greedy && !no_subtalker_dosample,
                subtalker_temperature,
                subtalker_top_k,
                subtalker_top_p: 1.0,
                min_new_tokens: min_frames,
                max_new_tokens: max_frames,
                seed,
                readback_batch_frames: batch_frames.max(1),
            };
            let t_lm0 = Instant::now();
            let gen = model.generate_codes(
                clone_mode,
                &target_toks,
                ref_toks_opt.as_ref(),
                &spk_emb,
                ref_codes_opt.as_deref(),
                language_id,
                &q_cfg,
                None,
            )?;
            let lm_ms = t_lm0.elapsed().as_secs_f64() * 1000.0;

            let t_dec0 = Instant::now();
            let out_wav = decode_qwen3_waveform(
                &codec,
                clone_mode,
                ref_codes_opt.as_deref(),
                &gen.codec_codes,
            )?;
            let decoder_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;

            write_wav_pcm16(out, &out_wav, SAMPLE_RATE)?;
            let wav_metrics = compute_audio_metrics(&out_wav, SAMPLE_RATE);
            let total_infer_ms = spk_ms + encoder_ms + lm_ms + decoder_ms;
            let rtf = if wav_metrics.duration_s > 0.0 {
                (total_infer_ms / 1000.0) / wav_metrics.duration_s
            } else {
                f64::INFINITY
            };

            Ok(SynthesizeReport {
                ok: true,
                model: model_kind.as_str().to_string(),
                mode: Some(clone_mode.as_str().to_string()),
                backend: backend_str,
                lm_package_dtype: model.package_dtype().to_string(),
                codec_package_dtype: codec.package_dtype().to_string(),
                max_tensor_buffer_bytes: model
                    .max_tensor_buffer_bytes()
                    .max(codec.max_tensor_buffer_bytes()),
                host_embedding_bytes: model.host_embedding_bytes(),
                lang: resolved_lang,
                out_wav: out.display().to_string(),
                greedy,
                temperature: if greedy { 0.0 } else { temperature },
                topk,
                repetition_penalty: Some(repetition_penalty),
                seed,
                ref_info,
                ref_frames: ref_codes_opt.as_ref().map_or(0, Vec::len),
                gen_frames: gen.codec_codes.len(),
                eos_hit: gen.eos_hit,
                silence_guard_triggered: false,
                lm_readbacks: gen.lm_readbacks,
                lm_batch_frames: gen.lm_batch_frames,
                timings_ms: TimingsMs {
                    load_ms: round2(load_ms),
                    speaker_encoder_ms: Some(round2(spk_ms)),
                    encoder_ms: round2(encoder_ms),
                    lm_ms: round2(lm_ms),
                    decoder_ms: round2(decoder_ms),
                    total_infer_ms: round2(total_infer_ms),
                },
                rtf: round4(rtf),
                peak_rss_mb: read_peak_rss_mb(),
                wav_metrics,
            })
        }
        ResolvedModel::GptSovitsV2ProPlus => {
            if ref_text.trim().is_empty() {
                return Err(VoiceError::InvalidArgument(
                    "--ref-text is required for gpt-sovits-v2proplus".to_string(),
                ));
            }
            let topk = topk_opt.unwrap_or(15);
            if topk == 0 {
                return Err(VoiceError::InvalidArgument("--topk must be >= 1".to_string()));
            }
            let p_g2p = gsv_preprocess_text(ref_text, ref_lang)?;
            let t_g2p = gsv_preprocess_text(text, lang)?;
            let prompt_ids: Vec<i64> = p_g2p.phoneme_ids.iter().map(|&v| v as i64).collect();
            let target_ids: Vec<i64> = t_g2p.phoneme_ids.iter().map(|&v| v as i64).collect();

            let t_load0 = Instant::now();
            let model = GptSovitsModel::load(model_dir, &device)?;
            let load_ms = t_load0.elapsed().as_secs_f64() * 1000.0;

            let ref_audio_bundle = read_wav_gsv_reference(ref_audio, trim_silence, 0.01, 80)?;
            let ref_info = ref_audio_bundle.trim_info.clone();

            let t_enc0 = Instant::now();
            let cond = model.prepare_conditioning(&ref_audio_bundle)?;
            let encoder_ms = t_enc0.elapsed().as_secs_f64() * 1000.0;
            let ref_frames = cond.prompt_semantic_codes.len();

            let mut all_ids = Vec::with_capacity(prompt_ids.len() + target_ids.len());
            all_ids.extend_from_slice(&prompt_ids);
            all_ids.extend_from_slice(&target_ids);

            let cfg = GptSovitsSamplingConfig {
                greedy,
                top_k: topk,
                top_p,
                temperature: if greedy { 0.0 } else { temperature },
                repetition_penalty,
                max_steps: max_frames.clamp(1, 1500),
                seed,
            };
            let t_lm0 = Instant::now();
            let t2s_out =
                model.generate_semantic(&all_ids, &cond.prompt_semantic_codes, &cfg, None)?;
            let lm_ms = t_lm0.elapsed().as_secs_f64() * 1000.0;

            let t_dec0 = Instant::now();
            let eff_noise = if greedy { 0.0 } else { noise_scale };
            let out_wav = model.decode_waveform(
                &t2s_out.pred_semantic_codes,
                &target_ids,
                cond.ref_spec_704,
                cond.sv_embedding,
                eff_noise,
                1.0,
                seed,
                None,
            )?;
            let decoder_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;

            write_wav_pcm16(out, &out_wav, GSV_SAMPLE_RATE_32K)?;
            let wav_metrics = compute_audio_metrics(&out_wav, GSV_SAMPLE_RATE_32K);
            let total_infer_ms = encoder_ms + lm_ms + decoder_ms;
            let rtf = if wav_metrics.duration_s > 0.0 {
                (total_infer_ms / 1000.0) / wav_metrics.duration_s
            } else {
                f64::INFINITY
            };

            Ok(SynthesizeReport {
                ok: true,
                model: model_kind.as_str().to_string(),
                mode: None,
                backend: backend_str,
                lm_package_dtype: model.package_dtype().to_string(),
                codec_package_dtype: "integrated-32khz".to_string(),
                max_tensor_buffer_bytes: model.max_tensor_buffer_bytes(),
                host_embedding_bytes: 0,
                lang: lang.to_string(),
                out_wav: out.display().to_string(),
                greedy,
                temperature: if greedy { 0.0 } else { temperature },
                topk,
                repetition_penalty: Some(repetition_penalty),
                seed,
                ref_info,
                ref_frames,
                gen_frames: t2s_out.pred_semantic_codes.len(),
                eos_hit: t2s_out.eos_hit,
                silence_guard_triggered: false,
                lm_readbacks: t2s_out.steps_executed,
                lm_batch_frames: 1,
                timings_ms: TimingsMs {
                    load_ms: round2(load_ms),
                    speaker_encoder_ms: None,
                    encoder_ms: round2(encoder_ms),
                    lm_ms: round2(lm_ms),
                    decoder_ms: round2(decoder_ms),
                    total_infer_ms: round2(total_infer_ms),
                },
                rtf: round4(rtf),
                peak_rss_mb: read_peak_rss_mb(),
                wav_metrics,
            })
        }
    }
}

fn run_compare_wav(ref_wav: &Path, cand_wav: &Path) -> Result<CompareWavReport> {
    let (r_samples, _) = read_wav_mono_24k(ref_wav, false, 0.0, 0)?;
    let (c_samples, _) = read_wav_mono_24k(cand_wav, false, 0.0, 0)?;
    let metrics = compare_waveforms(&r_samples, &c_samples, SAMPLE_RATE)?;
    Ok(CompareWavReport {
        ok: true,
        ref_wav: ref_wav.display().to_string(),
        cand_wav: cand_wav.display().to_string(),
        metrics,
    })
}

fn emit_json<T: Serialize>(value: &T) {
    match serde_json::to_string(value) {
        Ok(s) => println!("{s}"),
        Err(e) => println!("{{\"ok\":false,\"exit_code\":1,\"error\":\"{e}\"}}"),
    }
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().collect();
    let want_json_early = raw_args.iter().any(|a| a == "--json");

    let cli = match Cli::try_parse_from(&raw_args) {
        Ok(c) => c,
        Err(e) => {
            if matches!(
                e.kind(),
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
            ) {
                let _ = e.print();
                return ExitCode::SUCCESS;
            }
            if want_json_early {
                let msg = e.to_string();
                emit_json(&ErrorResponse {
                    ok: false,
                    exit_code: 1,
                    error: msg.trim(),
                });
            } else {
                eprintln!("{e}");
            }
            return ExitCode::from(1);
        }
    };

    let want_json = cli.command.is_json();
    match cli.command {
        Commands::Schema { json } => {
            let schema = build_schema();
            if json {
                emit_json(&schema);
            } else {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&schema).unwrap_or_default()
                );
            }
            ExitCode::SUCCESS
        }
        Commands::Inspect {
            model,
            model_dir,
            codec_dir,
            json,
        } => match run_inspect(model, &model_dir, codec_dir.as_deref()) {
            Ok(rep) => {
                if json {
                    emit_json(&rep);
                } else {
                    println!("{}", serde_json::to_string_pretty(&rep).unwrap_or_default());
                }
                ExitCode::SUCCESS
            }
            Err(e) => fail_out(want_json, 1, &e.to_string()),
        },
        Commands::Prep {
            model,
            model_dir,
            codec_dir,
            out_dir,
            dtype,
            chunked: _,
            group_size,
            shard_max_mb,
            json,
        } => match run_prep(
            model,
            &model_dir,
            codec_dir.as_deref(),
            &out_dir,
            dtype,
            group_size,
            shard_max_mb,
        ) {
            Ok(rep) => {
                if json {
                    emit_json(&rep);
                } else {
                    println!("{}", serde_json::to_string_pretty(&rep).unwrap_or_default());
                }
                ExitCode::SUCCESS
            }
            Err(e) => fail_out(want_json, 1, &e.to_string()),
        },
        Commands::Synthesize {
            model,
            mode,
            model_dir,
            codec_dir,
            ref_audio,
            ref_text,
            ref_lang,
            text,
            out,
            lang,
            accent,
            backend,
            greedy,
            temperature,
            topk,
            top_p,
            repetition_penalty,
            noise_scale,
            subtalker_temperature,
            subtalker_top_k,
            no_subtalker_dosample,
            seed,
            min_frames,
            max_frames,
            max_silence_frames,
            batch_frames,
            no_trim_ref_silence,
            json,
        } => match run_synthesize(
            model,
            mode,
            &model_dir,
            codec_dir.as_deref(),
            &ref_audio,
            &ref_text,
            &ref_lang,
            &text,
            &out,
            &lang,
            &accent,
            backend.into(),
            greedy,
            temperature,
            topk,
            top_p,
            repetition_penalty,
            noise_scale,
            subtalker_temperature,
            subtalker_top_k,
            no_subtalker_dosample,
            seed,
            min_frames,
            max_frames,
            max_silence_frames,
            batch_frames,
            !no_trim_ref_silence,
        ) {
            Ok(rep) => {
                if json {
                    emit_json(&rep);
                } else {
                    println!("{}", serde_json::to_string_pretty(&rep).unwrap_or_default());
                }
                ExitCode::SUCCESS
            }
            Err(e) => fail_out(want_json, 1, &e.to_string()),
        },
        Commands::VerifyGolden {
            model,
            mode,
            model_dir,
            codec_dir,
            fixtures_dir,
            backend,
            lang,
            strict,
            json,
        } => {
            let resolved = match detect_model_kind(&model_dir, model) {
                Ok(m) => m,
                Err(e) => return fail_out(want_json, 1, &e.to_string()),
            };
            match resolved {
                ResolvedModel::M5Tts50m => {
                    let cdir = match require_codec_dir(&model_dir, codec_dir.as_deref()) {
                        Ok(p) => p,
                        Err(e) => return fail_out(want_json, 1, &e.to_string()),
                    };
                    match golden::run_verify_golden(
                        &model_dir,
                        &cdir,
                        &fixtures_dir,
                        backend.into(),
                        &lang,
                        strict,
                    ) {
                        Ok(rep) => {
                            let code = if rep.passed { 0 } else { 2 };
                            if json {
                                emit_json(&rep);
                            } else {
                                println!(
                                    "{}",
                                    serde_json::to_string_pretty(&rep).unwrap_or_default()
                                );
                            }
                            ExitCode::from(code)
                        }
                        Err(e) => fail_out(want_json, 1, &e.to_string()),
                    }
                }
                ResolvedModel::Qwen3Tts06b => {
                    let cdir = match require_codec_dir(&model_dir, codec_dir.as_deref()) {
                        Ok(p) => p,
                        Err(e) => return fail_out(want_json, 1, &e.to_string()),
                    };
                    match golden::run_verify_golden_qwen3(
                        &model_dir,
                        &cdir,
                        &fixtures_dir,
                        backend.into(),
                        &lang,
                        mode.map(Into::into),
                        strict,
                    ) {
                        Ok(rep) => {
                            let code = if rep.passed { 0 } else { 2 };
                            if json {
                                emit_json(&rep);
                            } else {
                                println!(
                                    "{}",
                                    serde_json::to_string_pretty(&rep).unwrap_or_default()
                                );
                            }
                            ExitCode::from(code)
                        }
                        Err(e) => fail_out(want_json, 1, &e.to_string()),
                    }
                }
                ResolvedModel::GptSovitsV2ProPlus => {
                    match golden::run_verify_golden_gptsovits(
                        &model_dir,
                        &fixtures_dir,
                        backend.into(),
                        &lang,
                        strict,
                    ) {
                        Ok(rep) => {
                            let code = if rep.passed { 0 } else { 2 };
                            if json {
                                emit_json(&rep);
                            } else {
                                println!(
                                    "{}",
                                    serde_json::to_string_pretty(&rep).unwrap_or_default()
                                );
                            }
                            ExitCode::from(code)
                        }
                        Err(e) => fail_out(want_json, 1, &e.to_string()),
                    }
                }
            }
        }
        Commands::CompareWav {
            ref_wav,
            cand_wav,
            json,
        } => match run_compare_wav(&ref_wav, &cand_wav) {
            Ok(rep) => {
                if json {
                    emit_json(&rep);
                } else {
                    println!("{}", serde_json::to_string_pretty(&rep).unwrap_or_default());
                }
                ExitCode::SUCCESS
            }
            Err(e) => fail_out(want_json, 1, &e.to_string()),
        },
    }
}

fn fail_out(want_json: bool, code: u8, msg: &str) -> ExitCode {
    if want_json {
        emit_json(&ErrorResponse {
            ok: false,
            exit_code: code,
            error: msg,
        });
    } else {
        eprintln!("error: {msg}");
    }
    ExitCode::from(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_lists_all_subcommands_and_quant_dtypes() {
        let s = build_schema();
        let cmds: Vec<&str> = s["commands"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["name"].as_str().unwrap())
            .collect();
        for expected in [
            "schema",
            "inspect",
            "prep",
            "synthesize",
            "verify-golden",
            "compare-wav",
        ] {
            assert!(cmds.contains(&expected), "missing command {expected}");
        }
        let prep = s["commands"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == "prep")
            .unwrap();
        let dtype_arg = prep["args"]
            .as_array()
            .unwrap()
            .iter()
            .find(|a| a["name"] == "--dtype")
            .unwrap();
        assert_eq!(dtype_arg["type"].as_str().unwrap(), "enum(f32|f16|q8|q4)");
        let models = s["supported_models"].as_array().unwrap();
        assert!(models.iter().any(|m| m.as_str() == Some("m5-tts-50m")));
        assert!(models.iter().any(|m| m.as_str() == Some("qwen3-tts-0.6b")));
        assert!(models
            .iter()
            .any(|m| m.as_str() == Some("gpt-sovits-v2proplus")));
        let synth = s["commands"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == "synthesize")
            .unwrap();
        let arg_names: Vec<&str> = synth["args"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a["name"].as_str().unwrap())
            .collect();
        for flag in ["--model", "--mode", "--repetition-penalty", "--subtalker-temperature", "--subtalker-top-k"] {
            assert!(arg_names.contains(&flag), "missing synth flag {flag}");
        }
    }

    #[test]
    fn cli_parses_qwen3_flags_and_aliases() {
        let cli = Cli::try_parse_from([
            "voice-cli",
            "synthesize",
            "--model",
            "qwen3-tts-0.6b",
            "--mode",
            "icl",
            "--model-dir",
            "/tmp/m",
            "--codec-dir",
            "/tmp/c",
            "--ref-audio",
            "/tmp/r.wav",
            "--ref-text",
            "hello",
            "--text",
            "world",
            "--language",
            "korean",
            "--repetition-penalty",
            "1.05",
            "--out",
            "/tmp/o.wav",
            "--json",
        ])
        .unwrap();
        assert!(cli.command.is_json());
    }

    #[test]
    fn cli_parses_qwen3_prep_chunked_flags() {
        let cli = Cli::try_parse_from([
            "voice-cli",
            "prep",
            "--model",
            "qwen3-tts-0.6b",
            "--dtype",
            "q4",
            "--chunked",
            "--model-dir",
            "/tmp/m",
            "--out-dir",
            "/tmp/o",
            "--json",
        ])
        .unwrap();
        assert!(cli.command.is_json());
    }

    #[test]
    fn compare_wav_command_parses_and_compares() {
        let p = std::env::temp_dir().join(format!("voice_cli_cmp_{}.wav", std::process::id()));
        let samples: Vec<f32> = (0..4800)
            .map(|i| (2.0 * std::f64::consts::PI * 220.0 * i as f64 / 24_000.0).sin() as f32 * 0.25)
            .collect();
        write_wav_pcm16(&p, &samples, SAMPLE_RATE).unwrap();
        let rep = run_compare_wav(&p, &p).unwrap();
        let _ = std::fs::remove_file(&p);
        assert!(rep.ok);
        assert_eq!(rep.metrics.aligned_snr_db, Some(120.0));
        assert!(rep.metrics.clean_speech_verdict);
    }

    #[test]
    fn cli_parses_gptsovits_without_codec_dir() {
        let cli = Cli::try_parse_from([
            "voice-cli",
            "synthesize",
            "--model",
            "gpt-sovits-v2proplus",
            "--model-dir",
            "/tmp/gsv",
            "--ref-audio",
            "/tmp/r.wav",
            "--ref-text",
            "안녕하세요.",
            "--ref-lang",
            "ko",
            "--text",
            "테스트 문장입니다.",
            "--lang",
            "ko",
            "--noise-scale",
            "0.5",
            "--out",
            "/tmp/o.wav",
            "--json",
        ])
        .unwrap();
        assert!(cli.command.is_json());

        let vg = Cli::try_parse_from([
            "voice-cli",
            "verify-golden",
            "--model",
            "gpt-sovits-v2proplus",
            "--model-dir",
            "/tmp/gsv",
            "--fixtures-dir",
            "/tmp/fx",
            "--lang",
            "all",
            "--strict",
            "--json",
        ])
        .unwrap();
        assert!(vg.command.is_json());
    }
}
