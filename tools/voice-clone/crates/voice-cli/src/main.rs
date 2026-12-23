mod golden;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use serde_json::json;
use voice_core::audio::{compute_audio_metrics, read_wav_mono_24k, write_wav_pcm16, AudioMetrics, TrimInfo, SAMPLE_RATE};
use voice_core::backend::{device_summary, resolve_device, BackendChoice};
use voice_core::codec_12hz::{Codec12Hz, CODEC_EMA_EPS, SHARED_CODEC_12HZ_SHA256};
use voice_core::error::{Result, VoiceError};
use voice_core::m5_tts::{resolve_lang_tag, M5Tts};
use voice_core::safetensors_io::{
    inspect_safetensors_file, read_file_bytes, sha256_file, write_safetensors, OwnedTensor,
    SafetensorsSummary, StReader,
};
use voice_core::sampling::SamplingConfig;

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
}

#[derive(Parser, Debug)]
#[command(
    name = "voice-cli",
    version,
    about = "Clean-room MIT Rust + Burn 0.22.1 CLI for M5-TTS-50M-VoiceClone and the shared 12Hz audio tokenizer"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Emit machine-readable CLI schema (commands, flags, defaults, ranges, exit codes).
    Schema {
        #[arg(long)]
        json: bool,
    },

    /// Inspect model and optional shared 12Hz codec directories, checksums, and tensor counts.
    Inspect {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        codec_dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },

    /// Validate and export a normalized weight bundle with pre-normalized RVQ codebooks.
    Prep {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        codec_dir: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, value_enum, default_value_t = PrepDtype::F16)]
        dtype: PrepDtype,
        #[arg(long)]
        json: bool,
    },

    /// Synthesize speech from a reference audio clip, its transcript, and target text.
    Synthesize {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        codec_dir: PathBuf,
        #[arg(long)]
        ref_audio: PathBuf,
        #[arg(long)]
        ref_text: String,
        #[arg(long)]
        text: String,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "auto")]
        lang: String,
        #[arg(long, default_value = "")]
        accent: String,
        #[arg(long, value_enum, default_value_t = CliBackend::Cpu)]
        backend: CliBackend,
        #[arg(long)]
        greedy: bool,
        #[arg(long, default_value_t = 0.9)]
        temperature: f32,
        #[arg(long, default_value_t = 10)]
        topk: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 6)]
        min_frames: usize,
        #[arg(long, default_value_t = 400)]
        max_frames: usize,
        #[arg(long)]
        max_silence_frames: Option<usize>,
        #[arg(long)]
        no_trim_ref_silence: bool,
        #[arg(long)]
        json: bool,
    },

    /// Run Stage 1-4 numerical equivalence checks against exported Golden Test fixtures.
    VerifyGolden {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        codec_dir: PathBuf,
        #[arg(long)]
        fixtures_dir: PathBuf,
        #[arg(long, value_enum, default_value_t = CliBackend::Cpu)]
        backend: CliBackend,
        #[arg(long, default_value = "both")]
        lang: String,
        #[arg(long)]
        strict: bool,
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
            | Commands::VerifyGolden { json, .. } => *json,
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
struct InspectReport {
    ok: bool,
    lm_dir: String,
    lm_config: serde_json::Value,
    lm_conditioning: serde_json::Value,
    lm_tokenizer_sha256: Option<String>,
    lm_weights: SafetensorsSummary,
    lm_component_params: BTreeMap<String, usize>,
    codec: Option<CodecInspectReport>,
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
struct PrepReport {
    ok: bool,
    out_dir: String,
    dtype: String,
    lm_out_path: String,
    lm_out_sha256: String,
    lm_out_bytes: u64,
    codec_out_path: String,
    codec_out_sha256: String,
    codec_out_bytes: u64,
    codec_tensors_written: usize,
    manifest_path: String,
}

#[derive(Serialize)]
struct TimingsMs {
    load_ms: f64,
    encoder_ms: f64,
    lm_ms: f64,
    decoder_ms: f64,
    total_infer_ms: f64,
}

#[derive(Serialize)]
struct SynthesizeReport {
    ok: bool,
    backend: String,
    lang: String,
    out_wav: String,
    greedy: bool,
    temperature: f32,
    topk: usize,
    seed: u64,
    ref_info: TrimInfo,
    ref_frames: usize,
    gen_frames: usize,
    eos_hit: bool,
    silence_guard_triggered: bool,
    timings_ms: TimingsMs,
    rtf: f64,
    peak_rss_mb: Option<f64>,
    wav_metrics: AudioMetrics,
}

fn build_schema() -> serde_json::Value {
    json!({
        "name": "voice-cli",
        "version": env!("CARGO_PKG_VERSION"),
        "license": "MIT",
        "shared_codec_12hz_sha256": SHARED_CODEC_12HZ_SHA256,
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
                    { "name": "--model-dir", "type": "path", "required": true },
                    { "name": "--codec-dir", "type": "path", "required": false },
                    { "name": "--json", "type": "bool", "default": false }
                ]
            },
            {
                "name": "prep",
                "args": [
                    { "name": "--model-dir", "type": "path", "required": true },
                    { "name": "--codec-dir", "type": "path", "required": true },
                    { "name": "--out-dir", "type": "path", "required": true },
                    { "name": "--dtype", "type": "enum(f32|f16)", "default": "f16" },
                    { "name": "--json", "type": "bool", "default": false }
                ]
            },
            {
                "name": "synthesize",
                "args": [
                    { "name": "--model-dir", "type": "path", "required": true },
                    { "name": "--codec-dir", "type": "path", "required": true },
                    { "name": "--ref-audio", "type": "path", "required": true },
                    { "name": "--ref-text", "type": "string", "required": true },
                    { "name": "--text", "type": "string", "required": true },
                    { "name": "--out", "type": "path", "required": true },
                    { "name": "--lang", "type": "enum(ko|en|auto|Chinese|Japanese|German|French)", "default": "auto" },
                    { "name": "--accent", "type": "string", "default": "" },
                    { "name": "--backend", "type": "enum(cpu|wgpu)", "default": "cpu" },
                    { "name": "--greedy", "type": "bool", "default": false },
                    { "name": "--temperature", "type": "f32", "default": 0.9, "range": "0.0..=5.0" },
                    { "name": "--topk", "type": "usize", "default": 10, "range": "1..=2051" },
                    { "name": "--seed", "type": "u64", "default": 42 },
                    { "name": "--min-frames", "type": "usize", "default": 6 },
                    { "name": "--max-frames", "type": "usize", "default": 400 },
                    { "name": "--max-silence-frames", "type": "usize?", "default": null },
                    { "name": "--no-trim-ref-silence", "type": "bool", "default": false },
                    { "name": "--json", "type": "bool", "default": false }
                ]
            },
            {
                "name": "verify-golden",
                "args": [
                    { "name": "--model-dir", "type": "path", "required": true },
                    { "name": "--codec-dir", "type": "path", "required": true },
                    { "name": "--fixtures-dir", "type": "path", "required": true },
                    { "name": "--backend", "type": "enum(cpu|wgpu)", "default": "cpu" },
                    { "name": "--lang", "type": "enum(en|ko|both)", "default": "both" },
                    { "name": "--strict", "type": "bool", "default": false },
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

fn copy_if_exists(src: &Path, dst: &Path) -> Result<()> {
    if !src.exists() {
        return Ok(());
    }
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent).map_err(|source| VoiceError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    std::fs::copy(src, dst).map_err(|source| VoiceError::Io {
        path: dst.to_path_buf(),
        source,
    })?;
    Ok(())
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

fn run_inspect(model_dir: &Path, codec_dir: Option<&Path>) -> Result<InspectReport> {
    let lm_config: serde_json::Value =
        serde_json::from_slice(&read_file_bytes(&model_dir.join("config.json"))?)?;
    let lm_conditioning: serde_json::Value =
        serde_json::from_slice(&read_file_bytes(&model_dir.join("conditioning.json"))?)?;
    let tok_path = model_dir.join("tokenizer").join("tokenizer.json");
    let lm_tokenizer_sha256 = if tok_path.exists() {
        Some(sha256_file(&tok_path)?)
    } else {
        None
    };

    let (lm_weights, lm_tensors) = inspect_safetensors_file(&model_dir.join("model.safetensors"))?;
    let mut lm_component_params = BTreeMap::new();
    for t in &lm_tensors {
        let prefix = t.name.split('.').next().unwrap_or("other").to_string();
        *lm_component_params.entry(prefix).or_insert(0) += t.numel;
    }

    let codec = match codec_dir {
        Some(dir) => {
            let cfg_path = dir.join("config.json");
            let codec_config = if cfg_path.exists() {
                Some(serde_json::from_slice(&read_file_bytes(&cfg_path)?)?)
            } else {
                None
            };
            let (codec_weights, _) = inspect_safetensors_file(&dir.join("model.safetensors"))?;
            let byte_identical = codec_weights.sha256 == SHARED_CODEC_12HZ_SHA256;
            Some(CodecInspectReport {
                codec_dir: dir.display().to_string(),
                codec_config,
                codec_weights,
                expected_shared_sha256: SHARED_CODEC_12HZ_SHA256,
                codec_byte_identical_to_shared_12hz: byte_identical,
            })
        }
        None => None,
    };

    Ok(InspectReport {
        ok: true,
        lm_dir: model_dir.display().to_string(),
        lm_config,
        lm_conditioning,
        lm_tokenizer_sha256,
        lm_weights,
        lm_component_params,
        codec,
    })
}

fn run_prep(
    model_dir: &Path,
    codec_dir: &Path,
    out_dir: &Path,
    dtype: PrepDtype,
) -> Result<PrepReport> {
    let as_f16 = matches!(dtype, PrepDtype::F16);
    let dtype_str = if as_f16 { "f16" } else { "f32" };

    // 1. Export LM weights + companion JSON/tokenizer metadata.
    let lm_bytes = read_file_bytes(&model_dir.join("model.safetensors"))?;
    let lm_reader = StReader::from_bytes(&lm_bytes)?;
    let mut lm_out = BTreeMap::new();
    for name in lm_reader.sorted_names() {
        let (vals, shape) = lm_reader.read_f32_vec(&name)?;
        lm_out.insert(name, OwnedTensor::from_f32(shape, &vals, as_f16));
    }
    let lm_dir_out = out_dir.join("lm");
    let lm_out_path = lm_dir_out.join("model.safetensors");
    write_safetensors(&lm_out_path, &lm_out)?;
    copy_if_exists(&model_dir.join("config.json"), &lm_dir_out.join("config.json"))?;
    copy_if_exists(
        &model_dir.join("conditioning.json"),
        &lm_dir_out.join("conditioning.json"),
    )?;
    copy_if_exists(
        &model_dir.join("tokenizer").join("tokenizer.json"),
        &lm_dir_out.join("tokenizer").join("tokenizer.json"),
    )?;

    // 2. Export Codec weights with pre-normalized RVQ codebooks stored under `*.embed`.
    let codec_bytes = read_file_bytes(&codec_dir.join("model.safetensors"))?;
    let codec_reader = StReader::from_bytes(&codec_bytes)?;
    let mut codec_out = BTreeMap::new();
    for name in codec_reader.sorted_names() {
        if name.ends_with(".cluster_usage") || name.ends_with(".initialized") {
            continue;
        }
        if let Some(prefix) = name.strip_suffix(".embed_sum") {
            let (sum, shape) = codec_reader.read_f32_vec(&name)?;
            let (usage, _) = codec_reader.read_f32_vec(&format!("{prefix}.cluster_usage"))?;
            let rows = shape[0];
            let cols = shape[1];
            let mut norm = vec![0f32; sum.len()];
            for r in 0..rows {
                let d = usage[r].max(CODEC_EMA_EPS);
                for c in 0..cols {
                    norm[r * cols + c] = sum[r * cols + c] / d;
                }
            }
            codec_out.insert(format!("{prefix}.embed"), OwnedTensor::from_f32(shape, &norm, as_f16));
        } else if let Some(prefix) = name.strip_suffix(".embedding_sum") {
            let (sum, shape) = codec_reader.read_f32_vec(&name)?;
            let (usage, _) = codec_reader.read_f32_vec(&format!("{prefix}.cluster_usage"))?;
            let rows = shape[0];
            let cols = shape[1];
            let mut norm = vec![0f32; sum.len()];
            for r in 0..rows {
                let d = usage[r].max(CODEC_EMA_EPS);
                for c in 0..cols {
                    norm[r * cols + c] = sum[r * cols + c] / d;
                }
            }
            codec_out.insert(format!("{prefix}.embed"), OwnedTensor::from_f32(shape, &norm, as_f16));
        } else {
            let (vals, shape) = codec_reader.read_f32_vec(&name)?;
            codec_out.insert(name, OwnedTensor::from_f32(shape, &vals, as_f16));
        }
    }
    let codec_dir_out = out_dir.join("codec");
    let codec_out_path = codec_dir_out.join("model.safetensors");
    write_safetensors(&codec_out_path, &codec_out)?;
    copy_if_exists(&codec_dir.join("config.json"), &codec_dir_out.join("config.json"))?;

    let lm_out_sha256 = sha256_file(&lm_out_path)?;
    let codec_out_sha256 = sha256_file(&codec_out_path)?;
    let lm_out_bytes = std::fs::metadata(&lm_out_path)
        .map_err(|source| VoiceError::Io {
            path: lm_out_path.clone(),
            source,
        })?
        .len();
    let codec_out_bytes = std::fs::metadata(&codec_out_path)
        .map_err(|source| VoiceError::Io {
            path: codec_out_path.clone(),
            source,
        })?
        .len();

    let manifest_path = out_dir.join("manifest.json");
    let manifest = json!({
        "schema_version": 1,
        "dtype": dtype_str,
        "prenormalized_rvq_codebooks": true,
        "source_shared_codec_12hz_sha256": sha256_file(&codec_dir.join("model.safetensors"))?,
        "lm": {
            "path": "lm/model.safetensors",
            "sha256": lm_out_sha256,
            "bytes": lm_out_bytes,
            "tensor_count": lm_out.len()
        },
        "codec": {
            "path": "codec/model.safetensors",
            "sha256": codec_out_sha256,
            "bytes": codec_out_bytes,
            "tensor_count": codec_out.len()
        }
    });
    std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?).map_err(|source| {
        VoiceError::Io {
            path: manifest_path.clone(),
            source,
        }
    })?;

    Ok(PrepReport {
        ok: true,
        out_dir: out_dir.display().to_string(),
        dtype: dtype_str.to_string(),
        lm_out_path: lm_out_path.display().to_string(),
        lm_out_sha256,
        lm_out_bytes,
        codec_out_path: codec_out_path.display().to_string(),
        codec_out_sha256,
        codec_out_bytes,
        codec_tensors_written: codec_out.len(),
        manifest_path: manifest_path.display().to_string(),
    })
}

#[allow(clippy::too_many_arguments)]
fn run_synthesize(
    model_dir: &Path,
    codec_dir: &Path,
    ref_audio: &Path,
    ref_text: &str,
    text: &str,
    out: &Path,
    lang: &str,
    accent: &str,
    backend: BackendChoice,
    greedy: bool,
    temperature: f32,
    topk: usize,
    seed: u64,
    min_frames: usize,
    max_frames: usize,
    max_silence_frames: Option<usize>,
    trim_silence: bool,
) -> Result<SynthesizeReport> {
    if !(0.0..=5.0).contains(&temperature) {
        return Err(VoiceError::InvalidArgument(
            "--temperature must be within 0.0..=5.0".to_string(),
        ));
    }
    if topk == 0 {
        return Err(VoiceError::InvalidArgument("--topk must be >= 1".to_string()));
    }
    let resolved_lang = resolve_lang_tag(lang, text)?;
    let device = resolve_device(backend)?;
    let backend_str = device_summary(backend, &device);

    let t_load0 = Instant::now();
    let codec = Codec12Hz::load(codec_dir, &device)?;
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
        backend: backend_str,
        lang: resolved_lang,
        out_wav: out.display().to_string(),
        greedy,
        temperature: if greedy { 0.0 } else { temperature },
        topk,
        seed,
        ref_info,
        ref_frames: ref_codes.len(),
        gen_frames: gen.codec_codes.len(),
        eos_hit: gen.eos_hit,
        silence_guard_triggered: gen.silence_guard_triggered,
        timings_ms: TimingsMs {
            load_ms: round2(load_ms),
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
                println!("{}", serde_json::to_string_pretty(&schema).unwrap_or_default());
            }
            ExitCode::SUCCESS
        }
        Commands::Inspect {
            model_dir,
            codec_dir,
            json,
        } => match run_inspect(&model_dir, codec_dir.as_deref()) {
            Ok(rep) => {
                if json {
                    emit_json(&rep);
                } else {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&rep).unwrap_or_default()
                    );
                }
                ExitCode::SUCCESS
            }
            Err(e) => fail_out(want_json, 1, &e.to_string()),
        },
        Commands::Prep {
            model_dir,
            codec_dir,
            out_dir,
            dtype,
            json,
        } => match run_prep(&model_dir, &codec_dir, &out_dir, dtype) {
            Ok(rep) => {
                if json {
                    emit_json(&rep);
                } else {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&rep).unwrap_or_default()
                    );
                }
                ExitCode::SUCCESS
            }
            Err(e) => fail_out(want_json, 1, &e.to_string()),
        },
        Commands::Synthesize {
            model_dir,
            codec_dir,
            ref_audio,
            ref_text,
            text,
            out,
            lang,
            accent,
            backend,
            greedy,
            temperature,
            topk,
            seed,
            min_frames,
            max_frames,
            max_silence_frames,
            no_trim_ref_silence,
            json,
        } => match run_synthesize(
            &model_dir,
            &codec_dir,
            &ref_audio,
            &ref_text,
            &text,
            &out,
            &lang,
            &accent,
            backend.into(),
            greedy,
            temperature,
            topk,
            seed,
            min_frames,
            max_frames,
            max_silence_frames,
            !no_trim_ref_silence,
        ) {
            Ok(rep) => {
                if json {
                    emit_json(&rep);
                } else {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&rep).unwrap_or_default()
                    );
                }
                ExitCode::SUCCESS
            }
            Err(e) => fail_out(want_json, 1, &e.to_string()),
        },
        Commands::VerifyGolden {
            model_dir,
            codec_dir,
            fixtures_dir,
            backend,
            lang,
            strict,
            json,
        } => match golden::run_verify_golden(
            &model_dir,
            &codec_dir,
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
    fn schema_contains_expected_commands_and_exit_codes() {
        let s = build_schema();
        assert_eq!(s["name"], "voice-cli");
        assert_eq!(s["shared_codec_12hz_sha256"], SHARED_CODEC_12HZ_SHA256);
        assert_eq!(s["exit_codes"]["0"], "success / golden verification passed");
        assert_eq!(s["exit_codes"]["2"], "golden verification gate failure");
        let cmds = s["commands"].as_array().unwrap();
        let names: Vec<&str> = cmds
            .iter()
            .map(|c| c["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            vec!["schema", "inspect", "prep", "synthesize", "verify-golden"]
        );
    }

    #[test]
    fn cli_parses_schema_json() {
        let cli = Cli::try_parse_from(["voice-cli", "schema", "--json"]).unwrap();
        assert!(cli.command.is_json());
    }
}
