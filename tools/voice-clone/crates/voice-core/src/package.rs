//! Versioned content-addressed chunked model packages (`16-32 MiB` shards) and
//! incremental one-shard-at-a-time streaming loaders compatible with native and
//! `wasm32` hosts (avoiding duplicate JS/WASM heap buffering).

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use burn::tensor::{Device, Tensor, TensorData};
use safetensors::tensor::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{Result, VoiceError};
use crate::quant::{
    decode_safetensors_slice_to_f32, decode_tensor, embed_part_rows_for_dim, encode_tensor,
    PrecisionPolicy, PrecisionPolicyDoc, QuantEmbeddingPart, ShardedQuantEmbedding, WeightFormat,
    DEFAULT_QUANT_GROUP_SIZE,
};
use crate::safetensors_io::{read_file_bytes, sha256_file};

/// Current chunked package manifest schema version.
pub const PACKAGE_SCHEMA_VERSION: u32 = 2;

/// Hard upper bound on any single serialized tensor entry or runtime GPU buffer (`32 MiB`).
pub const MAX_TENSOR_BUFFER_BYTES: usize = 32 * 1024 * 1024;

/// Maximum FP32 byte size for a single unsplit convolution kernel tile (`18 MiB`).
pub const CONV_TILE_MAX_F32_BYTES: usize = 18 * 1024 * 1024;

/// Target minimum binary shard size (`16 MiB`).
pub const SHARD_MIN_BYTES: usize = 16 * 1024 * 1024;

/// Default target binary shard size (`24 MiB`, centered in `16-32 MiB`).
pub const SHARD_DEFAULT_TARGET_BYTES: usize = 24 * 1024 * 1024;

/// Hard maximum binary shard size (`32 MiB`).
pub const SHARD_MAX_BYTES: usize = 32 * 1024 * 1024;

/// Byte alignment between packed tensor payloads inside each binary shard.
const SHARD_ALIGN_BYTES: usize = 64;

/// Ordered execution stages for stage-by-stage low-memory `GPT-SoVITS v2ProPlus` loading.
pub const GSV_STAGE_CNHUBERT: &str = "cnhubert";
pub const GSV_STAGE_ERES2NETV2: &str = "eres2netv2";
pub const GSV_STAGE_T2S: &str = "t2s";
pub const GSV_STAGE_SOVITS: &str = "sovits";
pub const GSV_STAGE_ORDER: [&str; 4] = [
    GSV_STAGE_CNHUBERT,
    GSV_STAGE_ERES2NETV2,
    GSV_STAGE_T2S,
    GSV_STAGE_SOVITS,
];

/// Per-stage shard grouping recorded in `schema_version = 2` staged manifests.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StageShardInfo {
    pub stage: String,
    pub shard_indices: Vec<usize>,
    pub shard_count: usize,
    pub total_tensors: usize,
    pub total_elements: usize,
    pub total_shard_bytes: u64,
    pub min_shard_bytes: u64,
    pub max_shard_bytes: u64,
    pub max_tensor_buffer_bytes: usize,
}

/// Content-addressed identity for the shared 12Hz audio tokenizer reused across
/// `M5-TTS-50M-VoiceClone` and `Qwen3-TTS-12Hz-0.6B-Base`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SharedCodecIdentity {
    pub codec_id: String,
    pub upstream_safetensors_sha256: String,
    pub source_safetensors_sha256: String,
    pub source_matches_upstream_shared_12hz: bool,
    pub cache_namespace: String,
    pub compatible_models: Vec<String>,
}

impl SharedCodecIdentity {
    pub fn for_package(
        expected_upstream_sha256: &str,
        source_sha256: &str,
        dtype: WeightFormat,
        group_size: usize,
    ) -> Self {
        let g = if dtype.uses_groups() { group_size } else { 0 };
        let cache_namespace = format!(
            "shared-codec-12hz/{expected_upstream_sha256}/{}-g{g}-v{PACKAGE_SCHEMA_VERSION}",
            dtype.as_str()
        );
        Self {
            codec_id: "qwen3-tts-tokenizer-12hz-v2".to_string(),
            upstream_safetensors_sha256: expected_upstream_sha256.to_string(),
            source_safetensors_sha256: source_sha256.to_string(),
            source_matches_upstream_shared_12hz: source_sha256 == expected_upstream_sha256,
            cache_namespace,
            compatible_models: vec![
                "ASLP-lab/M5-TTS-50M-VoiceClone".to_string(),
                "Qwen/Qwen3-TTS-12Hz-0.6B-Base".to_string(),
            ],
        }
    }
}

/// Content-addressed metadata for one binary shard (`shards/<sha256>.bin`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardMeta {
    pub index: usize,
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    pub tensor_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
}

/// Role determining how an entry inside a shard is materialized during incremental loading.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TensorRole {
    DeviceFloat,
    DeviceLinearTransposed,
    HostQuantEmbeddingPart {
        base_name: String,
        part_index: usize,
        row_offset: usize,
        total_rows: usize,
    },
    HostFloatVec,
}

/// Manifest descriptor for one serialized tensor (or tensor tile/part) inside a shard.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorEntryMeta {
    pub name: String,
    pub role: TensorRole,
    pub format: WeightFormat,
    pub group_size: usize,
    pub shape: Vec<usize>,
    pub numel: usize,
    pub shard_index: usize,
    pub offset: usize,
    pub bytes: usize,
    pub runtime_buffer_bytes: usize,
}

/// Versioned manifest describing a single chunked sub-package (`lm` or `shared-codec-12hz`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackageManifest {
    pub schema_version: u32,
    pub package_kind: String,
    pub model_id: String,
    pub dtype: String,
    pub group_size: usize,
    pub shard_target_bytes: usize,
    pub total_tensors: usize,
    pub total_elements: usize,
    pub total_shard_bytes: u64,
    pub min_shard_bytes: u64,
    pub max_shard_bytes: u64,
    pub max_tensor_buffer_bytes: usize,
    pub prenormalized_rvq_codebooks: bool,
    pub precision_policy: PrecisionPolicyDoc,
    pub shared_codec_12hz: Option<SharedCodecIdentity>,
    pub shards: Vec<ShardMeta>,
    pub tensors: Vec<TensorEntryMeta>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stages: Vec<StageShardInfo>,
}

/// Reference from a bundle manifest to its `lm` or `codec` sub-package manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubPackageRef {
    pub dir: String,
    pub manifest_path: String,
    pub package_kind: String,
    pub dtype: String,
    pub shard_count: usize,
    pub total_shard_bytes: u64,
    pub min_shard_bytes: u64,
    pub max_shard_bytes: u64,
    pub max_tensor_buffer_bytes: usize,
    pub total_tensors: usize,
}

/// Top-level bundle manifest emitted by `voice-cli prep`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BundleManifest {
    pub schema_version: u32,
    pub package_kind: String,
    pub dtype: String,
    pub group_size: usize,
    pub shard_target_bytes: usize,
    pub max_tensor_buffer_bytes: usize,
    pub precision_policy: PrecisionPolicyDoc,
    pub shared_codec_12hz: SharedCodecIdentity,
    pub lm: SubPackageRef,
    pub codec: SubPackageRef,
}

/// Export summary returned by [`export_chunked_bundle`].
#[derive(Debug, Clone, Serialize)]
pub struct ExportedBundleSummary {
    pub out_dir: String,
    pub bundle_manifest_path: String,
    pub lm_manifest_path: String,
    pub codec_manifest_path: String,
    pub dtype: String,
    pub group_size: usize,
    pub shard_target_bytes: usize,
    pub lm_shard_count: usize,
    pub lm_total_shard_bytes: u64,
    pub lm_min_shard_bytes: u64,
    pub lm_max_shard_bytes: u64,
    pub lm_max_tensor_buffer_bytes: usize,
    pub codec_shard_count: usize,
    pub codec_total_shard_bytes: u64,
    pub codec_min_shard_bytes: u64,
    pub codec_max_shard_bytes: u64,
    pub codec_max_tensor_buffer_bytes: usize,
    pub shared_codec_12hz: SharedCodecIdentity,
}

/// Progress update returned after each shard is accepted by an incremental loader.
#[derive(Debug, Clone, Serialize)]
pub struct ShardLoadProgress {
    pub shard_index: usize,
    pub shards_loaded: usize,
    pub total_shards: usize,
    pub shard_bytes: usize,
    pub tensors_loaded_in_shard: usize,
    pub complete: bool,
}

/// Unified weight-reading abstraction shared by raw `.safetensors` and chunked packages.
pub trait WeightSource {
    fn contains(&self, name: &str) -> bool;
    fn tensor_1d(&mut self, name: &str, expected: usize, device: &Device) -> Result<Tensor<1>>;
    fn tensor_2d(
        &mut self,
        name: &str,
        expected: [usize; 2],
        device: &Device,
    ) -> Result<Tensor<2>>;
    /// Returns a linear weight already transposed from PyTorch `[d_out, d_in]` to Burn `[d_in, d_out]`.
    fn tensor_2d_linear(
        &mut self,
        name: &str,
        expected_pt: [usize; 2],
        device: &Device,
    ) -> Result<Tensor<2>>;
    fn tensor_3d(
        &mut self,
        name: &str,
        expected: [usize; 3],
        device: &Device,
    ) -> Result<Tensor<3>>;
    fn tensor_4d(
        &mut self,
        name: &str,
        expected: [usize; 4],
        device: &Device,
    ) -> Result<Tensor<4>>;
    fn host_f32_vec(&mut self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>>;
    fn quant_embedding(
        &mut self,
        name: &str,
        expected: [usize; 2],
    ) -> Result<ShardedQuantEmbedding>;
    fn dtype_label(&self) -> &str;
    fn max_tensor_buffer_bytes(&self) -> usize;
}

/// [`WeightSource`] backed directly by an in-memory `.safetensors` archive.
pub struct StWeightSource<'a> {
    inner: SafeTensors<'a>,
    max_buf_seen: usize,
}

impl<'a> StWeightSource<'a> {
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self> {
        let inner =
            SafeTensors::deserialize(bytes).map_err(|e| VoiceError::Safetensors(e.to_string()))?;
        Ok(Self {
            inner,
            max_buf_seen: 0,
        })
    }

    fn read_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let view = self
            .inner
            .tensor(name)
            .map_err(|_| VoiceError::MissingTensor(name.to_string()))?;
        let vals = decode_safetensors_slice_to_f32(view.dtype(), view.data(), name)?;
        Ok((vals, view.shape().to_vec()))
    }
}

impl WeightSource for StWeightSource<'_> {
    fn contains(&self, name: &str) -> bool {
        self.inner.tensor(name).is_ok()
    }

    fn tensor_1d(&mut self, name: &str, expected: usize, device: &Device) -> Result<Tensor<1>> {
        let (vals, shape) = self.read_f32(name)?;
        if shape != [expected] {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: vec![expected],
                actual: shape,
            });
        }
        self.max_buf_seen = self.max_buf_seen.max(expected * 4);
        Ok(Tensor::from_data(TensorData::new(vals, [expected]), device))
    }

    fn tensor_2d(
        &mut self,
        name: &str,
        expected: [usize; 2],
        device: &Device,
    ) -> Result<Tensor<2>> {
        let (vals, shape) = self.read_f32(name)?;
        if shape != expected {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: expected.to_vec(),
                actual: shape,
            });
        }
        self.max_buf_seen = self.max_buf_seen.max(expected[0] * expected[1] * 4);
        Ok(Tensor::from_data(TensorData::new(vals, expected), device))
    }

    fn tensor_2d_linear(
        &mut self,
        name: &str,
        expected_pt: [usize; 2],
        device: &Device,
    ) -> Result<Tensor<2>> {
        let (vals, shape) = self.read_f32(name)?;
        if shape != expected_pt {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: expected_pt.to_vec(),
                actual: shape,
            });
        }
        let transposed = transpose_2d(&vals, expected_pt[0], expected_pt[1]);
        self.max_buf_seen = self
            .max_buf_seen
            .max(expected_pt[0] * expected_pt[1] * 4);
        Ok(Tensor::from_data(
            TensorData::new(transposed, [expected_pt[1], expected_pt[0]]),
            device,
        ))
    }

    fn tensor_3d(
        &mut self,
        name: &str,
        expected: [usize; 3],
        device: &Device,
    ) -> Result<Tensor<3>> {
        let (vals, shape) = self.read_f32(name)?;
        if shape != expected {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: expected.to_vec(),
                actual: shape,
            });
        }
        self.max_buf_seen = self
            .max_buf_seen
            .max(expected[0] * expected[1] * expected[2] * 4);
        Ok(Tensor::from_data(TensorData::new(vals, expected), device))
    }

    fn tensor_4d(
        &mut self,
        name: &str,
        expected: [usize; 4],
        device: &Device,
    ) -> Result<Tensor<4>> {
        let (vals, shape) = self.read_f32(name)?;
        if shape != expected {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: expected.to_vec(),
                actual: shape,
            });
        }
        self.max_buf_seen = self
            .max_buf_seen
            .max(expected[0] * expected[1] * expected[2] * expected[3] * 4);
        Ok(Tensor::from_data(TensorData::new(vals, expected), device))
    }

    fn host_f32_vec(&mut self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        let (vals, shape) = self.read_f32(name)?;
        if shape != expected_shape {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: expected_shape.to_vec(),
                actual: shape,
            });
        }
        Ok(vals)
    }

    fn quant_embedding(
        &mut self,
        name: &str,
        expected: [usize; 2],
    ) -> Result<ShardedQuantEmbedding> {
        let view = self
            .inner
            .tensor(name)
            .map_err(|_| VoiceError::MissingTensor(name.to_string()))?;
        if view.shape() != expected {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: expected.to_vec(),
                actual: view.shape().to_vec(),
            });
        }
        ShardedQuantEmbedding::from_safetensors_view(
            name,
            view.dtype(),
            view.shape(),
            view.data(),
            embed_part_rows_for_dim(expected[1]),
        )
    }

    fn dtype_label(&self) -> &str {
        "safetensors-f32"
    }

    fn max_tensor_buffer_bytes(&self) -> usize {
        self.max_buf_seen
    }
}

/// Incremental shard accumulator that accepts one binary shard at a time and moves
/// decoded tensors directly onto `device` (dropping temporary host buffers immediately).
pub struct PackageTensorAccumulator {
    manifest: PackageManifest,
    device: Device,
    allowed_shards: Vec<bool>,
    target_shard_count: usize,
    loaded_shards: Vec<bool>,
    shards_loaded: usize,
    entries_by_shard: Vec<Vec<TensorEntryMeta>>,
    known_names: std::collections::HashSet<String>,
    tensors_1d: HashMap<String, Tensor<1>>,
    tensors_2d: HashMap<String, Tensor<2>>,
    tensors_3d: HashMap<String, Tensor<3>>,
    tensors_4d: HashMap<String, Tensor<4>>,
    host_floats: HashMap<String, Vec<f32>>,
    embedding_parts: HashMap<String, Vec<QuantEmbeddingPart>>,
    embedding_meta: HashMap<String, (usize, usize)>,
}

impl PackageTensorAccumulator {
    pub fn new(manifest: PackageManifest, device: Device) -> Result<Self> {
        let num_shards = manifest.shards.len();
        let allowed = vec![true; num_shards];
        Self::new_with_allowed(manifest, allowed, device)
    }

    /// Create an accumulator restricted strictly to the shards belonging to `stage`.
    pub fn new_for_stage(manifest: &PackageManifest, stage: &str, device: Device) -> Result<Self> {
        let stage_info = manifest
            .stages
            .iter()
            .find(|s| s.stage == stage)
            .ok_or_else(|| {
                VoiceError::InvalidConfig(format!("manifest missing stage `{stage}`"))
            })?;
        let num_shards = manifest.shards.len();
        let mut allowed = vec![false; num_shards];
        for &idx in &stage_info.shard_indices {
            if idx >= num_shards {
                return Err(VoiceError::InvalidConfig(format!(
                    "stage `{stage}` references shard_index {idx} >= {num_shards}"
                )));
            }
            allowed[idx] = true;
        }
        Self::new_with_allowed(manifest.clone(), allowed, device)
    }

    fn new_with_allowed(
        manifest: PackageManifest,
        allowed_shards: Vec<bool>,
        device: Device,
    ) -> Result<Self> {
        if manifest.schema_version != PACKAGE_SCHEMA_VERSION {
            return Err(VoiceError::InvalidConfig(format!(
                "unsupported package schema_version {} (expected {PACKAGE_SCHEMA_VERSION})",
                manifest.schema_version
            )));
        }
        let num_shards = manifest.shards.len();
        if allowed_shards.len() != num_shards {
            return Err(VoiceError::InvalidConfig(
                "allowed_shards length mismatch".to_string(),
            ));
        }
        let target_shard_count = allowed_shards.iter().filter(|&&b| b).count();
        let mut entries_by_shard = vec![Vec::new(); num_shards];
        let mut known_names = std::collections::HashSet::with_capacity(manifest.tensors.len());
        for entry in &manifest.tensors {
            if entry.shard_index >= num_shards {
                return Err(VoiceError::InvalidConfig(format!(
                    "tensor {} references shard_index {} >= {num_shards}",
                    entry.name, entry.shard_index
                )));
            }
            if allowed_shards[entry.shard_index] {
                known_names.insert(entry.name.clone());
                entries_by_shard[entry.shard_index].push(entry.clone());
            }
        }
        Ok(Self {
            manifest,
            device,
            allowed_shards,
            target_shard_count,
            loaded_shards: vec![false; num_shards],
            shards_loaded: 0,
            entries_by_shard,
            known_names,
            tensors_1d: HashMap::new(),
            tensors_2d: HashMap::new(),
            tensors_3d: HashMap::new(),
            tensors_4d: HashMap::new(),
            host_floats: HashMap::new(),
            embedding_parts: HashMap::new(),
            embedding_meta: HashMap::new(),
        })
    }

    pub fn manifest(&self) -> &PackageManifest {
        &self.manifest
    }

    pub fn shard_count(&self) -> usize {
        self.target_shard_count
    }

    pub fn is_complete(&self) -> bool {
        self.shards_loaded == self.target_shard_count
    }

    /// Ingest a single content-addressed shard buffer, verifying its SHA-256 checksum.
    ///
    /// Callers may drop `shard_bytes` immediately after this call returns so only one
    /// shard is buffered at a time.
    pub fn push_shard(&mut self, shard_index: usize, shard_bytes: &[u8]) -> Result<ShardLoadProgress> {
        if shard_index >= self.manifest.shards.len() {
            return Err(VoiceError::InvalidArgument(format!(
                "shard_index {shard_index} out of range ({} shards)",
                self.manifest.shards.len()
            )));
        }
        if !self.allowed_shards[shard_index] {
            return Err(VoiceError::InvalidArgument(format!(
                "shard_index {shard_index} does not belong to active stage"
            )));
        }
        if self.loaded_shards[shard_index] {
            return Err(VoiceError::InvalidArgument(format!(
                "shard {shard_index} already loaded"
            )));
        }
        let meta = &self.manifest.shards[shard_index];
        if shard_bytes.len() as u64 != meta.bytes {
            return Err(VoiceError::Safetensors(format!(
                "shard {shard_index} size mismatch: expected {} bytes, got {}",
                meta.bytes,
                shard_bytes.len()
            )));
        }
        let actual_sha = sha256_bytes(shard_bytes);
        if actual_sha != meta.sha256 {
            return Err(VoiceError::Safetensors(format!(
                "shard {shard_index} SHA-256 mismatch: expected {}, got {actual_sha}",
                meta.sha256
            )));
        }

        let entries = std::mem::take(&mut self.entries_by_shard[shard_index]);
        let count = entries.len();
        for entry in entries {
            let end = entry.offset.checked_add(entry.bytes).ok_or_else(|| {
                VoiceError::Safetensors(format!("tensor {} offset overflow", entry.name))
            })?;
            if end > shard_bytes.len() {
                return Err(VoiceError::Safetensors(format!(
                    "tensor {} exceeds shard {shard_index} bounds ({end} > {})",
                    entry.name,
                    shard_bytes.len()
                )));
            }
            let slice = &shard_bytes[entry.offset..end];
            match entry.role {
                TensorRole::HostQuantEmbeddingPart {
                    base_name,
                    part_index: _,
                    row_offset,
                    total_rows,
                } => {
                    if entry.shape.len() != 2 {
                        return Err(VoiceError::ShapeMismatch {
                            name: entry.name,
                            expected: vec![0, 0],
                            actual: entry.shape,
                        });
                    }
                    let part = QuantEmbeddingPart {
                        row_offset,
                        num_rows: entry.shape[0],
                        dim: entry.shape[1],
                        format: entry.format,
                        group_size: entry.group_size,
                        data: slice.to_vec(),
                    };
                    part.validate()?;
                    self.embedding_meta
                        .entry(base_name.clone())
                        .or_insert((total_rows, entry.shape[1]));
                    self.embedding_parts
                        .entry(base_name)
                        .or_default()
                        .push(part);
                }
                TensorRole::HostFloatVec => {
                    let vals = decode_tensor(slice, entry.format, entry.numel, entry.group_size)?;
                    self.host_floats.insert(entry.name, vals);
                }
                TensorRole::DeviceFloat => {
                    let vals = decode_tensor(slice, entry.format, entry.numel, entry.group_size)?;
                    match entry.shape.as_slice() {
                        &[d0] => {
                            if entry.name.ends_with(".alpha") || entry.name.ends_with(".beta") {
                                self.host_floats.insert(entry.name.clone(), vals.clone());
                            }
                            let t = Tensor::from_data(TensorData::new(vals, [d0]), &self.device);
                            self.tensors_1d.insert(entry.name, t);
                        }
                        &[d0, d1] => {
                            let t =
                                Tensor::from_data(TensorData::new(vals, [d0, d1]), &self.device);
                            self.tensors_2d.insert(entry.name, t);
                        }
                        &[d0, d1, d2] => {
                            let t = Tensor::from_data(
                                TensorData::new(vals, [d0, d1, d2]),
                                &self.device,
                            );
                            self.tensors_3d.insert(entry.name, t);
                        }
                        &[d0, d1, d2, d3] => {
                            let t = Tensor::from_data(
                                TensorData::new(vals, [d0, d1, d2, d3]),
                                &self.device,
                            );
                            self.tensors_4d.insert(entry.name, t);
                        }
                        other => {
                            return Err(VoiceError::InvalidConfig(format!(
                                "unsupported tensor rank for {}: {other:?}",
                                entry.name
                            )));
                        }
                    }
                }
                TensorRole::DeviceLinearTransposed => {
                    let [rows, cols] = match entry.shape.as_slice() {
                        &[r, c] => [r, c],
                        other => {
                            return Err(VoiceError::ShapeMismatch {
                                name: entry.name,
                                expected: vec![0, 0],
                                actual: other.to_vec(),
                            });
                        }
                    };
                    let vals = decode_tensor(slice, entry.format, entry.numel, entry.group_size)?;
                    let transposed = transpose_2d(&vals, rows, cols);
                    drop(vals);
                    let t = Tensor::from_data(TensorData::new(transposed, [cols, rows]), &self.device);
                    self.tensors_2d.insert(entry.name, t);
                }
            }
        }

        self.loaded_shards[shard_index] = true;
        self.shards_loaded += 1;
        Ok(ShardLoadProgress {
            shard_index,
            shards_loaded: self.shards_loaded,
            total_shards: self.target_shard_count,
            shard_bytes: shard_bytes.len(),
            tensors_loaded_in_shard: count,
            complete: self.is_complete(),
        })
    }

    pub fn ensure_complete(&self) -> Result<()> {
        if !self.is_complete() {
            let missing: Vec<usize> = self
                .loaded_shards
                .iter()
                .enumerate()
                .filter_map(|(i, &done)| {
                    if self.allowed_shards[i] && !done {
                        Some(i)
                    } else {
                        None
                    }
                })
                .collect();
            return Err(VoiceError::InvalidConfig(format!(
                "package incomplete: missing shard indices {missing:?}"
            )));
        }
        Ok(())
    }
}

impl WeightSource for PackageTensorAccumulator {
    fn contains(&self, name: &str) -> bool {
        self.known_names.contains(name)
    }

    fn tensor_1d(&mut self, name: &str, expected: usize, _device: &Device) -> Result<Tensor<1>> {
        let t = self
            .tensors_1d
            .remove(name)
            .ok_or_else(|| VoiceError::MissingTensor(name.to_string()))?;
        if t.dims() != [expected] {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: vec![expected],
                actual: t.dims().to_vec(),
            });
        }
        Ok(t)
    }

    fn tensor_2d(
        &mut self,
        name: &str,
        expected: [usize; 2],
        _device: &Device,
    ) -> Result<Tensor<2>> {
        let t = self
            .tensors_2d
            .remove(name)
            .ok_or_else(|| VoiceError::MissingTensor(name.to_string()))?;
        if t.dims() != expected {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: expected.to_vec(),
                actual: t.dims().to_vec(),
            });
        }
        Ok(t)
    }

    fn tensor_2d_linear(
        &mut self,
        name: &str,
        expected_pt: [usize; 2],
        _device: &Device,
    ) -> Result<Tensor<2>> {
        let expected_burn = [expected_pt[1], expected_pt[0]];
        let t = self
            .tensors_2d
            .remove(name)
            .ok_or_else(|| VoiceError::MissingTensor(name.to_string()))?;
        if t.dims() != expected_burn {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: expected_burn.to_vec(),
                actual: t.dims().to_vec(),
            });
        }
        Ok(t)
    }

    fn tensor_3d(
        &mut self,
        name: &str,
        expected: [usize; 3],
        _device: &Device,
    ) -> Result<Tensor<3>> {
        let t = self
            .tensors_3d
            .remove(name)
            .ok_or_else(|| VoiceError::MissingTensor(name.to_string()))?;
        if t.dims() != expected {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: expected.to_vec(),
                actual: t.dims().to_vec(),
            });
        }
        Ok(t)
    }

    fn tensor_4d(
        &mut self,
        name: &str,
        expected: [usize; 4],
        _device: &Device,
    ) -> Result<Tensor<4>> {
        let t = self
            .tensors_4d
            .remove(name)
            .ok_or_else(|| VoiceError::MissingTensor(name.to_string()))?;
        if t.dims() != expected {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: expected.to_vec(),
                actual: t.dims().to_vec(),
            });
        }
        Ok(t)
    }

    fn host_f32_vec(&mut self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        let v = self
            .host_floats
            .remove(name)
            .ok_or_else(|| VoiceError::MissingTensor(name.to_string()))?;
        let expected_len: usize = expected_shape.iter().copied().product();
        if v.len() != expected_len {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: expected_shape.to_vec(),
                actual: vec![v.len()],
            });
        }
        Ok(v)
    }

    fn quant_embedding(
        &mut self,
        name: &str,
        expected: [usize; 2],
    ) -> Result<ShardedQuantEmbedding> {
        let (total_rows, dim) = self
            .embedding_meta
            .remove(name)
            .ok_or_else(|| VoiceError::MissingTensor(name.to_string()))?;
        if [total_rows, dim] != expected {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: expected.to_vec(),
                actual: vec![total_rows, dim],
            });
        }
        let parts = self
            .embedding_parts
            .remove(name)
            .ok_or_else(|| VoiceError::MissingTensor(name.to_string()))?;
        ShardedQuantEmbedding::from_parts(total_rows, dim, parts)
    }

    fn dtype_label(&self) -> &str {
        &self.manifest.dtype
    }

    fn max_tensor_buffer_bytes(&self) -> usize {
        self.manifest.max_tensor_buffer_bytes
    }
}

/// Load a [`PackageManifest`] from disk.
pub fn load_package_manifest(path: &Path) -> Result<PackageManifest> {
    let bytes = read_file_bytes(path)?;
    Ok(serde_json::from_slice(&bytes)?)
}

/// Load a [`BundleManifest`] from disk.
pub fn load_bundle_manifest(path: &Path) -> Result<BundleManifest> {
    let bytes = read_file_bytes(path)?;
    Ok(serde_json::from_slice(&bytes)?)
}

/// Resolve a model or codec directory to either a chunked `PackageManifest` path or raw safetensors.
pub fn resolve_package_dir(dir: &Path, sub_key: &str) -> Result<PathBuf> {
    let manifest_path = dir.join("manifest.json");
    if manifest_path.exists() {
        let raw: serde_json::Value = serde_json::from_slice(&read_file_bytes(&manifest_path)?)?;
        if raw.get("package_kind").and_then(|v| v.as_str()) == Some("voice-clone-bundle") {
            let sub_dir = raw[sub_key]["dir"]
                .as_str()
                .ok_or_else(|| VoiceError::InvalidConfig(format!("bundle missing {sub_key}.dir")))?;
            return Ok(dir.join(sub_dir));
        }
    }
    if sub_key == "codec" {
        let nested = dir.join("speech_tokenizer");
        if nested.join("model.safetensors").exists() {
            if !dir.join("model.safetensors").exists() {
                return Ok(nested);
            }
            if let Ok(cfg_bytes) = read_file_bytes(&dir.join("config.json")) {
                if let Ok(cfg) = serde_json::from_slice::<serde_json::Value>(&cfg_bytes) {
                    if cfg.get("model_type").and_then(|v| v.as_str()) == Some("qwen3_tts") {
                        return Ok(nested);
                    }
                }
            }
        }
    }
    Ok(dir.to_path_buf())
}

/// Lowercase hex SHA-256 of an in-memory byte slice.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn transpose_2d(vals: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row_off = r * cols;
        for c in 0..cols {
            out[c * rows + r] = vals[row_off + c];
        }
    }
    out
}

fn align_up(value: usize, align: usize) -> usize {
    value.div_ceil(align) * align
}

struct PendingEntry {
    name: String,
    role: TensorRole,
    format: WeightFormat,
    group_size: usize,
    shape: Vec<usize>,
    numel: usize,
    runtime_buffer_bytes: usize,
    data: Vec<u8>,
}

type PackedShards = (Vec<Vec<u8>>, Vec<ShardMeta>, Vec<TensorEntryMeta>);

/// Pack entries into content-addressed binary shards targeting `[min_bytes, max_bytes]`.
fn pack_entries_into_shards(
    entries: Vec<PendingEntry>,
    target_bytes: usize,
    min_bytes: usize,
    max_bytes: usize,
) -> Result<PackedShards> {
    if entries.is_empty() {
        return Err(VoiceError::InvalidConfig("no tensors to pack into shards".to_string()));
    }
    for e in &entries {
        if e.data.len() > max_bytes {
            return Err(VoiceError::InvalidConfig(format!(
                "tensor {} encoded size {} exceeds max shard size {max_bytes}",
                e.name,
                e.data.len()
            )));
        }
    }

    // Group entries into shard index buckets.
    let mut buckets: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut current_size = 0usize;

    for (idx, e) in entries.iter().enumerate() {
        let padded_start = align_up(current_size, SHARD_ALIGN_BYTES);
        let next_size = padded_start + e.data.len();
        let should_split = next_size > max_bytes || (current_size >= min_bytes && next_size > target_bytes);
        if !current.is_empty() && should_split {
            buckets.push(current);
            current = vec![idx];
            current_size = e.data.len();
        } else {
            current.push(idx);
            current_size = next_size;
        }
    }
    if !current.is_empty() {
        buckets.push(current);
    }

    let bucket_bytes = |b: &[usize]| -> usize {
        let mut sz = 0usize;
        for &idx in b {
            sz = align_up(sz, SHARD_ALIGN_BYTES) + entries[idx].data.len();
        }
        sz
    };

    // Rebalance any undersized shard (< min_bytes) so every shard stays in `[min_bytes, max_bytes]`
    // whenever total packed bytes permit.
    if buckets.len() >= 2 {
        let mut merged_any = true;
        while merged_any && buckets.len() >= 2 {
            merged_any = false;
            for i in 0..buckets.len() {
                if bucket_bytes(&buckets[i]) >= min_bytes {
                    continue;
                }
                if let Some(j) = (0..buckets.len()).find(|&j| {
                    j != i
                        && bucket_bytes(&buckets[i]) + bucket_bytes(&buckets[j]) + SHARD_ALIGN_BYTES
                            <= max_bytes
                }) {
                    let (lo, hi) = if i < j { (i, j) } else { (j, i) };
                    let rhs = buckets.remove(hi);
                    buckets[lo].extend(rhs);
                    buckets[lo].sort_unstable();
                    merged_any = true;
                    break;
                }
            }
        }

        let max_moves = entries.len().saturating_mul(2);
        for _ in 0..max_moves {
            let Some(dst_idx) = (0..buckets.len()).find(|&i| bucket_bytes(&buckets[i]) < min_bytes)
            else {
                break;
            };
            let dst_sz = bucket_bytes(&buckets[dst_idx]);
            let room = max_bytes.saturating_sub(dst_sz);
            let mut best_move: Option<(usize, usize, usize, usize)> = None;
            for (donor_idx, donor_bucket) in buckets.iter().enumerate() {
                if donor_idx == dst_idx || donor_bucket.len() <= 1 {
                    continue;
                }
                let donor_sz = bucket_bytes(donor_bucket);
                if donor_sz <= min_bytes {
                    continue;
                }
                for (pos, &entry_idx) in donor_bucket.iter().enumerate() {
                    let e_sz = entries[entry_idx].data.len();
                    if e_sz + SHARD_ALIGN_BYTES > room {
                        continue;
                    }
                    if e_sz + SHARD_ALIGN_BYTES > donor_sz.saturating_sub(min_bytes) {
                        continue;
                    }
                    let better = match best_move {
                        None => true,
                        Some((_, _, bs, bd_sz)) => {
                            (e_sz > bs) || (e_sz == bs && donor_sz > bd_sz)
                        }
                    };
                    if better {
                        best_move = Some((donor_idx, pos, e_sz, donor_sz));
                    }
                }
            }
            if let Some((donor_idx, pos, _, _)) = best_move {
                let item = buckets[donor_idx].remove(pos);
                buckets[dst_idx].push(item);
                buckets[dst_idx].sort_unstable();
            } else {
                break;
            }
        }
    }

    // Materialize binary shard buffers and content-addressed metadata.
    let mut shard_bufs = Vec::with_capacity(buckets.len());
    let mut shard_metas = Vec::with_capacity(buckets.len());
    let mut tensor_metas = Vec::with_capacity(entries.len());

    for (shard_index, bucket) in buckets.iter().enumerate() {
        let capacity = bucket_bytes(bucket);
        let mut buf = Vec::with_capacity(capacity);
        for &idx in bucket {
            let e = &entries[idx];
            let offset = align_up(buf.len(), SHARD_ALIGN_BYTES);
            if offset > buf.len() {
                buf.resize(offset, 0u8);
            }
            buf.extend_from_slice(&e.data);
            tensor_metas.push(TensorEntryMeta {
                name: e.name.clone(),
                role: e.role.clone(),
                format: e.format,
                group_size: e.group_size,
                shape: e.shape.clone(),
                numel: e.numel,
                shard_index,
                offset,
                bytes: e.data.len(),
                runtime_buffer_bytes: e.runtime_buffer_bytes,
            });
        }
        let sha256 = sha256_bytes(&buf);
        let path = format!("shards/{sha256}.bin");
        shard_metas.push(ShardMeta {
            index: shard_index,
            path,
            sha256,
            bytes: buf.len() as u64,
            tensor_count: bucket.len(),
            stage: None,
        });
        shard_bufs.push(buf);
    }

    Ok((shard_bufs, shard_metas, tensor_metas))
}

fn record_format_counts(
    policy: &mut PrecisionPolicyDoc,
    format: WeightFormat,
    numel: usize,
    bytes: usize,
) {
    let entry = policy
        .counts_by_format
        .entry(format.as_str().to_string())
        .or_default();
    entry.tensors += 1;
    entry.elements += numel;
    entry.stored_bytes += bytes as u64;
}

#[allow(clippy::too_many_arguments)]
fn write_package_dir(
    out_dir: &Path,
    package_kind: &str,
    model_id: &str,
    dtype: WeightFormat,
    group_size: usize,
    shard_target_bytes: usize,
    prenormalized_rvq_codebooks: bool,
    shared_codec_12hz: Option<SharedCodecIdentity>,
    entries: Vec<PendingEntry>,
) -> Result<(PackageManifest, PathBuf)> {
    let total_tensors = entries.len();
    let total_elements: usize = entries.iter().map(|e| e.numel).sum();
    let max_tensor_buffer_bytes = entries
        .iter()
        .map(|e| e.runtime_buffer_bytes)
        .max()
        .unwrap_or(0);
    if max_tensor_buffer_bytes > MAX_TENSOR_BUFFER_BYTES {
        return Err(VoiceError::InvalidConfig(format!(
            "tensor runtime buffer {max_tensor_buffer_bytes} exceeds MAX_TENSOR_BUFFER_BYTES ({MAX_TENSOR_BUFFER_BYTES})"
        )));
    }

    let mut policy = PrecisionPolicy::describe_for_package(
        package_kind,
        dtype,
        group_size,
        max_tensor_buffer_bytes,
    );
    for e in &entries {
        record_format_counts(&mut policy, e.format, e.numel, e.data.len());
    }

    let (shard_bufs, shards, tensors) =
        pack_entries_into_shards(entries, shard_target_bytes, SHARD_MIN_BYTES, SHARD_MAX_BYTES)?;

    let shards_dir = out_dir.join("shards");
    std::fs::create_dir_all(&shards_dir).map_err(|source| VoiceError::Io {
        path: shards_dir.clone(),
        source,
    })?;
    for (meta, buf) in shards.iter().zip(shard_bufs.iter()) {
        let shard_path = out_dir.join(&meta.path);
        std::fs::write(&shard_path, buf).map_err(|source| VoiceError::Io {
            path: shard_path,
            source,
        })?;
    }

    let total_shard_bytes: u64 = shards.iter().map(|s| s.bytes).sum();
    let min_shard_bytes = shards.iter().map(|s| s.bytes).min().unwrap_or(0);
    let max_shard_bytes = shards.iter().map(|s| s.bytes).max().unwrap_or(0);

    let manifest = PackageManifest {
        schema_version: PACKAGE_SCHEMA_VERSION,
        package_kind: package_kind.to_string(),
        model_id: model_id.to_string(),
        dtype: dtype.as_str().to_string(),
        group_size: if dtype.uses_groups() { group_size } else { 0 },
        shard_target_bytes,
        total_tensors,
        total_elements,
        total_shard_bytes,
        min_shard_bytes,
        max_shard_bytes,
        max_tensor_buffer_bytes,
        prenormalized_rvq_codebooks,
        precision_policy: policy,
        shared_codec_12hz,
        shards,
        tensors,
        stages: Vec::new(),
    };

    let manifest_path = out_dir.join("manifest.json");
    std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?).map_err(|source| {
        VoiceError::Io {
            path: manifest_path.clone(),
            source,
        }
    })?;
    Ok((manifest, manifest_path))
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

fn is_linear_weight_name(name: &str) -> bool {
    name.ends_with(".q_proj.weight")
        || name.ends_with(".k_proj.weight")
        || name.ends_with(".v_proj.weight")
        || name.ends_with(".o_proj.weight")
        || name.ends_with(".gate_proj.weight")
        || name.ends_with(".up_proj.weight")
        || name.ends_with(".down_proj.weight")
        || name.ends_with(".fc1.weight")
        || name.ends_with(".fc2.weight")
        || name.ends_with(".linear_fc1.weight")
        || name.ends_with(".linear_fc2.weight")
        || name.ends_with(".pwconv1.weight")
        || name.ends_with(".pwconv2.weight")
        || name == "projection.weight"
        || name == "codebook0_head.weight"
        || name == "talker.codec_head.weight"
        || name == "talker.code_predictor.small_to_mtp_projection.weight"
        || (name.starts_with("talker.code_predictor.lm_head.") && name.ends_with(".weight"))
        || name == "decoder.pre_transformer.input_proj.weight"
        || name == "decoder.pre_transformer.output_proj.weight"
}

/// Synthesize a Rust `tokenizers`-compatible `tokenizer.json` from Qwen2-style
/// `vocab.json`, `merges.txt`, and `tokenizer_config.json` (matching `fix_mistral_regex=True`).
pub fn synthesize_qwen2_tokenizer_json(
    vocab_bytes: &[u8],
    merges_bytes: &[u8],
    tokenizer_config_bytes: &[u8],
) -> Result<Vec<u8>> {
    let vocab_val: serde_json::Value = serde_json::from_slice(vocab_bytes)?;
    if !vocab_val.is_object() {
        return Err(VoiceError::Tokenizer(
            "vocab.json root must be a JSON object".to_string(),
        ));
    }

    let merges_str = std::str::from_utf8(merges_bytes)
        .map_err(|e| VoiceError::Tokenizer(format!("merges.txt UTF-8 error: {e}")))?;
    let mut merges = Vec::new();
    for line in merges_str.lines() {
        if line.is_empty() || line.starts_with("#version") {
            continue;
        }
        let Some((a, b)) = line.split_once(' ') else {
            return Err(VoiceError::Tokenizer(format!(
                "invalid merges.txt entry: {line:?}"
            )));
        };
        merges.push(serde_json::json!([a, b]));
    }

    let tok_cfg: serde_json::Value = serde_json::from_slice(tokenizer_config_bytes)?;
    let mut added_entries: Vec<(u32, serde_json::Value)> = Vec::new();
    if let Some(decoder_map) = tok_cfg
        .get("added_tokens_decoder")
        .and_then(|v| v.as_object())
    {
        for (id_str, info) in decoder_map {
            let id: u32 = id_str.parse().map_err(|e| {
                VoiceError::Tokenizer(format!("invalid added token id {id_str:?}: {e}"))
            })?;
            let content = info
                .get("content")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    VoiceError::Tokenizer(format!("added token {id} missing content"))
                })?;
            added_entries.push((
                id,
                serde_json::json!({
                    "id": id,
                    "content": content,
                    "single_word": info.get("single_word").and_then(|v| v.as_bool()).unwrap_or(false),
                    "lstrip": info.get("lstrip").and_then(|v| v.as_bool()).unwrap_or(false),
                    "rstrip": info.get("rstrip").and_then(|v| v.as_bool()).unwrap_or(false),
                    "normalized": info.get("normalized").and_then(|v| v.as_bool()).unwrap_or(false),
                    "special": info.get("special").and_then(|v| v.as_bool()).unwrap_or(false),
                }),
            ));
        }
        added_entries.sort_by_key(|(id, _)| *id);
    }
    let added_tokens: Vec<serde_json::Value> =
        added_entries.into_iter().map(|(_, v)| v).collect();

    let regex_pattern = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    let doc = serde_json::json!({
        "version": "1.0",
        "truncation": serde_json::Value::Null,
        "padding": serde_json::Value::Null,
        "added_tokens": added_tokens,
        "normalizer": {
            "type": "NFC"
        },
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": regex_pattern
                    },
                    "behavior": "Isolated",
                    "invert": false
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": true,
                    "use_regex": false
                }
            ]
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": true,
            "trim_offsets": false,
            "use_regex": true
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": true,
            "trim_offsets": true,
            "use_regex": true
        },
        "model": {
            "type": "BPE",
            "dropout": serde_json::Value::Null,
            "unk_token": serde_json::Value::Null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab_val,
            "merges": merges
        }
    });
    let out = serde_json::to_vec(&doc)?;
    let _ = tokenizers::Tokenizer::from_bytes(&out)
        .map_err(|e| VoiceError::Tokenizer(format!("synthesized Qwen2 tokenizer invalid: {e}")))?;
    Ok(out)
}

fn split_embedding_entries(
    base_name: &str,
    src_dtype: Dtype,
    shape: &[usize],
    raw_data: &[u8],
    package_dtype: WeightFormat,
    group_size: usize,
) -> Result<Vec<PendingEntry>> {
    let total_rows = shape[0];
    let dim = shape[1];
    let fmt = PrecisionPolicy::select_tensor_format(package_dtype, base_name, shape);
    let g = if fmt.uses_groups() { group_size } else { 0 };
    let src_elem_bytes = match src_dtype {
        Dtype::F32 => 4,
        Dtype::F16 | Dtype::BF16 => 2,
        Dtype::F64 => 8,
        other => {
            return Err(VoiceError::UnsupportedDtype {
                name: base_name.to_string(),
                dtype: format!("{other:?}"),
            });
        }
    };
    let row_src_bytes = dim * src_elem_bytes;
    let part_rows = embed_part_rows_for_dim(dim);

    let mut entries = Vec::with_capacity(total_rows.div_ceil(part_rows));
    let mut row_offset = 0usize;
    let mut part_index = 0usize;
    while row_offset < total_rows {
        let num_rows = (total_rows - row_offset).min(part_rows);
        let src_slice =
            &raw_data[row_offset * row_src_bytes..(row_offset + num_rows) * row_src_bytes];
        let vals = decode_safetensors_slice_to_f32(src_dtype, src_slice, base_name)?;
        let data = encode_tensor(&vals, fmt, g)?;
        let numel = num_rows * dim;
        let data_len = data.len();
        entries.push(PendingEntry {
            name: format!("{base_name}.part{part_index}"),
            role: TensorRole::HostQuantEmbeddingPart {
                base_name: base_name.to_string(),
                part_index,
                row_offset,
                total_rows,
            },
            format: fmt,
            group_size: g,
            shape: vec![num_rows, dim],
            numel,
            // Host-resident compressed embedding part (0 B GPU storage buffer).
            runtime_buffer_bytes: data_len,
            data,
        });
        row_offset += num_rows;
        part_index += 1;
    }
    Ok(entries)
}

/// Split a large `Conv1d(groups=1)` (`[out_ch, in_ch, k]`) or `ConvTranspose1d`
/// (`[in_ch, out_ch, k]`) weight along `out_channels` into `<= CONV_TILE_MAX_F32_BYTES` tiles.
fn split_conv_weight_entries(
    name: &str,
    vals: &[f32],
    shape: &[usize],
    is_transposed_conv: bool,
    package_dtype: WeightFormat,
    group_size: usize,
) -> Result<(Vec<PendingEntry>, Option<usize>)> {
    let total_f32_bytes = vals.len() * 4;
    if shape.len() != 3 || total_f32_bytes <= CONV_TILE_MAX_F32_BYTES {
        let fmt = PrecisionPolicy::select_tensor_format(package_dtype, name, shape);
        let g = if fmt.uses_groups() { group_size } else { 0 };
        let data = encode_tensor(vals, fmt, g)?;
        return Ok((
            vec![PendingEntry {
                name: name.to_string(),
                role: TensorRole::DeviceFloat,
                format: fmt,
                group_size: g,
                shape: shape.to_vec(),
                numel: vals.len(),
                runtime_buffer_bytes: total_f32_bytes,
                data,
            }],
            None,
        ));
    }

    let [d0, d1, k] = [shape[0], shape[1], shape[2]];
    let out_ch = if is_transposed_conv { d1 } else { d0 };
    let num_parts = total_f32_bytes.div_ceil(CONV_TILE_MAX_F32_BYTES);
    let tile_ch = out_ch.div_ceil(num_parts);
    let fmt = PrecisionPolicy::select_tensor_format(package_dtype, name, shape);
    let g = if fmt.uses_groups() { group_size } else { 0 };

    let mut entries = Vec::with_capacity(num_parts);
    let mut part_idx = 0usize;
    let mut ch_start = 0usize;
    while ch_start < out_ch {
        let ch_len = (out_ch - ch_start).min(tile_ch);
        let (tile_vals, tile_shape) = if is_transposed_conv {
            let mut tv = Vec::with_capacity(d0 * ch_len * k);
            for ic in 0..d0 {
                let src_base = (ic * d1 + ch_start) * k;
                tv.extend_from_slice(&vals[src_base..src_base + ch_len * k]);
            }
            (tv, vec![d0, ch_len, k])
        } else {
            let start = ch_start * d1 * k;
            let len = ch_len * d1 * k;
            (vals[start..start + len].to_vec(), vec![ch_len, d1, k])
        };
        let numel = tile_vals.len();
        let data = encode_tensor(&tile_vals, fmt, g)?;
        entries.push(PendingEntry {
            name: format!("{name}.part{part_idx}"),
            role: TensorRole::DeviceFloat,
            format: fmt,
            group_size: g,
            shape: tile_shape,
            numel,
            runtime_buffer_bytes: numel * 4,
            data,
        });
        ch_start += ch_len;
        part_idx += 1;
    }
    Ok((entries, Some(part_idx)))
}

fn split_conv_bias_entries(
    name: &str,
    vals: &[f32],
    num_parts: usize,
) -> Result<Vec<PendingEntry>> {
    let out_ch = vals.len();
    let tile_ch = out_ch.div_ceil(num_parts);
    let mut entries = Vec::with_capacity(num_parts);
    let mut ch_start = 0usize;
    let mut part_idx = 0usize;
    while ch_start < out_ch {
        let ch_len = (out_ch - ch_start).min(tile_ch);
        let slice = &vals[ch_start..ch_start + ch_len];
        let data = encode_tensor(slice, WeightFormat::F32, 0)?;
        entries.push(PendingEntry {
            name: format!("{name}.part{part_idx}"),
            role: TensorRole::DeviceFloat,
            format: WeightFormat::F32,
            group_size: 0,
            shape: vec![ch_len],
            numel: ch_len,
            runtime_buffer_bytes: ch_len * 4,
            data,
        });
        ch_start += ch_len;
        part_idx += 1;
    }
    Ok(entries)
}

fn is_transposed_conv_weight(name: &str) -> bool {
    name.starts_with("decoder.upsample.") && name.ends_with(".0.conv.weight")
        || matches!(
            name,
            "decoder.decoder.1.block.1.conv.weight"
                | "decoder.decoder.2.block.1.conv.weight"
                | "decoder.decoder.3.block.1.conv.weight"
                | "decoder.decoder.4.block.1.conv.weight"
        )
}

fn is_unused_codec_tensor(name: &str) -> bool {
    matches!(
        name,
        "encoder.quantizer.semantic_residual_vector_quantizer.output_proj.weight"
            | "encoder.quantizer.acoustic_residual_vector_quantizer.output_proj.weight"
            | "decoder.quantizer.rvq_first.input_proj.weight"
            | "decoder.quantizer.rvq_rest.input_proj.weight"
    )
}

/// Export both `M5-TTS-50M` LM and shared 12Hz codec as versioned content-addressed chunked
/// packages (`16-32 MiB` shards) under `out_dir/{lm,codec}` plus top-level `manifest.json`.
#[allow(clippy::too_many_arguments)]
pub fn export_chunked_bundle(
    model_dir: &Path,
    codec_dir: &Path,
    out_dir: &Path,
    dtype: WeightFormat,
    group_size: usize,
    shard_target_bytes: usize,
    expected_shared_codec_sha256: &str,
    ema_eps: f32,
) -> Result<ExportedBundleSummary> {
    if !(SHARD_MIN_BYTES..=SHARD_MAX_BYTES).contains(&shard_target_bytes) {
        return Err(VoiceError::InvalidArgument(format!(
            "shard target bytes {shard_target_bytes} must be within [{SHARD_MIN_BYTES}, {SHARD_MAX_BYTES}]"
        )));
    }
    let effective_group = if dtype.uses_groups() {
        if group_size == 0 {
            DEFAULT_QUANT_GROUP_SIZE
        } else {
            group_size
        }
    } else {
        0
    };

    // 1. Detect model family (`qwen3_tts` vs `m5_tts`) and build LM chunked sub-package.
    let raw_cfg_bytes = read_file_bytes(&model_dir.join("config.json"))?;
    let raw_cfg_val: serde_json::Value = serde_json::from_slice(&raw_cfg_bytes)?;
    let is_qwen3 = raw_cfg_val.get("model_type").and_then(|v| v.as_str()) == Some("qwen3_tts");

    let lm_bytes = read_file_bytes(&model_dir.join("model.safetensors"))?;
    let lm_st = SafeTensors::deserialize(&lm_bytes)
        .map_err(|e| VoiceError::Safetensors(e.to_string()))?;
    let mut lm_names: Vec<String> = lm_st.names().into_iter().map(|s| s.to_string()).collect();
    lm_names.sort();

    let mut lm_entries = Vec::new();
    for name in lm_names {
        let view = lm_st
            .tensor(&name)
            .map_err(|e| VoiceError::Safetensors(format!("{name}: {e}")))?;
        let shape = view.shape().to_vec();
        if (!is_qwen3 && (name == "text_embeddings.weight" || name == "audio_embeddings.weight"))
            || (is_qwen3
                && (name == "talker.model.text_embedding.weight"
                    || name == "talker.model.codec_embedding.weight"
                    || (name.starts_with("talker.code_predictor.model.codec_embedding.")
                        && name.ends_with(".weight"))))
        {
            let mut parts = split_embedding_entries(
                &name,
                view.dtype(),
                &shape,
                view.data(),
                dtype,
                effective_group,
            )?;
            lm_entries.append(&mut parts);
        } else if !is_qwen3 && name == "audio_head" {
            // Split `[15, 512, 2051]` into 15 independent `[512, 2051]` slices (`4.01 MiB` F32 each).
            let vals = decode_safetensors_slice_to_f32(view.dtype(), view.data(), &name)?;
            let [num_cb, h, v] = [shape[0], shape[1], shape[2]];
            let slice_len = h * v;
            for cb in 0..num_cb {
                let slice_name = format!("audio_head.{cb}");
                let fmt = PrecisionPolicy::select_tensor_format(dtype, &slice_name, &[h, v]);
                let g = if fmt.uses_groups() { effective_group } else { 0 };
                let slice = &vals[cb * slice_len..(cb + 1) * slice_len];
                let data = encode_tensor(slice, fmt, g)?;
                lm_entries.push(PendingEntry {
                    name: slice_name,
                    role: TensorRole::DeviceFloat,
                    format: fmt,
                    group_size: g,
                    shape: vec![h, v],
                    numel: slice_len,
                    runtime_buffer_bytes: slice_len * 4,
                    data,
                });
            }
        } else {
            let vals = decode_safetensors_slice_to_f32(view.dtype(), view.data(), &name)?;
            let numel = vals.len();
            let fmt = PrecisionPolicy::select_tensor_format(dtype, &name, &shape);
            let g = if fmt.uses_groups() { effective_group } else { 0 };
            let role = if is_linear_weight_name(&name) {
                TensorRole::DeviceLinearTransposed
            } else {
                TensorRole::DeviceFloat
            };
            let data = encode_tensor(&vals, fmt, g)?;
            lm_entries.push(PendingEntry {
                name,
                role,
                format: fmt,
                group_size: g,
                shape,
                numel,
                runtime_buffer_bytes: numel * 4,
                data,
            });
        }
    }
    drop(lm_st);
    drop(lm_bytes);

    let lm_dir_out = out_dir.join("lm");
    let (pkg_kind, model_id) = if is_qwen3 {
        ("qwen3-tts-lm", "Qwen/Qwen3-TTS-12Hz-0.6B-Base")
    } else {
        ("m5-tts-lm", "ASLP-lab/M5-TTS-50M-VoiceClone")
    };
    let (lm_manifest, lm_manifest_path) = write_package_dir(
        &lm_dir_out,
        pkg_kind,
        model_id,
        dtype,
        effective_group,
        shard_target_bytes,
        false,
        None,
        lm_entries,
    )?;
    copy_if_exists(&model_dir.join("config.json"), &lm_dir_out.join("config.json"))?;
    if is_qwen3 {
        copy_if_exists(
            &model_dir.join("generation_config.json"),
            &lm_dir_out.join("generation_config.json"),
        )?;
        let dst_tok = lm_dir_out.join("tokenizer").join("tokenizer.json");
        if model_dir.join("tokenizer").join("tokenizer.json").exists() {
            copy_if_exists(&model_dir.join("tokenizer").join("tokenizer.json"), &dst_tok)?;
        } else if model_dir.join("tokenizer.json").exists() {
            copy_if_exists(&model_dir.join("tokenizer.json"), &dst_tok)?;
        } else {
            let vocab_bytes = read_file_bytes(&model_dir.join("vocab.json"))?;
            let merges_bytes = read_file_bytes(&model_dir.join("merges.txt"))?;
            let tok_cfg_bytes = read_file_bytes(&model_dir.join("tokenizer_config.json"))?;
            let tok_json =
                synthesize_qwen2_tokenizer_json(&vocab_bytes, &merges_bytes, &tok_cfg_bytes)?;
            if let Some(parent) = dst_tok.parent() {
                std::fs::create_dir_all(parent).map_err(|source| VoiceError::Io {
                    path: parent.to_path_buf(),
                    source,
                })?;
            }
            std::fs::write(&dst_tok, tok_json).map_err(|source| VoiceError::Io {
                path: dst_tok,
                source,
            })?;
        }
    } else {
        copy_if_exists(
            &model_dir.join("conditioning.json"),
            &lm_dir_out.join("conditioning.json"),
        )?;
        copy_if_exists(
            &model_dir.join("tokenizer").join("tokenizer.json"),
            &lm_dir_out.join("tokenizer").join("tokenizer.json"),
        )?;
    }

    // 2. Build or reuse verified shared 12Hz codec chunked sub-package.
    let resolved_codec_dir = resolve_package_dir(codec_dir, "codec")?;
    let codec_ckpt_path = resolved_codec_dir.join("model.safetensors");
    let codec_manifest_in = resolved_codec_dir.join("manifest.json");
    let codec_dir_out = out_dir.join("codec");

    let (codec_manifest, codec_manifest_path, shared_identity) = if !codec_ckpt_path.exists()
        && codec_manifest_in.exists()
    {
        let existing_codec_manifest = load_package_manifest(&codec_manifest_in)?;
        if existing_codec_manifest.schema_version != PACKAGE_SCHEMA_VERSION {
            return Err(VoiceError::InvalidConfig(format!(
                "pre-chunked codec schema_version {} != {PACKAGE_SCHEMA_VERSION}",
                existing_codec_manifest.schema_version
            )));
        }
        if existing_codec_manifest.package_kind != "shared-codec-12hz" {
            return Err(VoiceError::InvalidConfig(format!(
                "pre-chunked codec package_kind `{}` != `shared-codec-12hz`",
                existing_codec_manifest.package_kind
            )));
        }
        if existing_codec_manifest.dtype != dtype.as_str() {
            return Err(VoiceError::InvalidConfig(format!(
                "pre-chunked codec dtype `{}` does not match requested `{}`",
                existing_codec_manifest.dtype,
                dtype.as_str()
            )));
        }
        if existing_codec_manifest.group_size != effective_group {
            return Err(VoiceError::InvalidConfig(format!(
                "pre-chunked codec group_size {} does not match requested {effective_group}",
                existing_codec_manifest.group_size
            )));
        }
        if existing_codec_manifest.max_shard_bytes > SHARD_MAX_BYTES as u64 {
            return Err(VoiceError::InvalidConfig(format!(
                "pre-chunked codec max_shard_bytes {} exceeds {SHARD_MAX_BYTES}",
                existing_codec_manifest.max_shard_bytes
            )));
        }
        if existing_codec_manifest.max_tensor_buffer_bytes > MAX_TENSOR_BUFFER_BYTES {
            return Err(VoiceError::InvalidConfig(format!(
                "pre-chunked codec max_tensor_buffer_bytes {} exceeds {MAX_TENSOR_BUFFER_BYTES}",
                existing_codec_manifest.max_tensor_buffer_bytes
            )));
        }
        let shared = existing_codec_manifest
            .shared_codec_12hz
            .clone()
            .ok_or_else(|| {
                VoiceError::InvalidConfig(
                    "pre-chunked codec manifest missing shared_codec_12hz identity".to_string(),
                )
            })?;
        if shared.upstream_safetensors_sha256 != expected_shared_codec_sha256 {
            return Err(VoiceError::InvalidConfig(format!(
                "pre-chunked codec upstream SHA-256 {} != expected {expected_shared_codec_sha256}",
                shared.upstream_safetensors_sha256
            )));
        }
        let same_dir = std::fs::canonicalize(&resolved_codec_dir).ok()
            == std::fs::canonicalize(&codec_dir_out).ok();
        for shard in &existing_codec_manifest.shards {
            let src_shard = resolved_codec_dir.join(&shard.path);
            let meta = std::fs::metadata(&src_shard).map_err(|source| VoiceError::Io {
                path: src_shard.clone(),
                source,
            })?;
            if meta.len() != shard.bytes {
                return Err(VoiceError::Safetensors(format!(
                    "pre-chunked codec shard {} size mismatch: expected {}, got {}",
                    shard.path,
                    shard.bytes,
                    meta.len()
                )));
            }
            let actual_sha = sha256_file(&src_shard)?;
            if actual_sha != shard.sha256 {
                return Err(VoiceError::Safetensors(format!(
                    "pre-chunked codec shard {} SHA-256 mismatch: expected {}, got {actual_sha}",
                    shard.path, shard.sha256
                )));
            }
            if !same_dir {
                copy_if_exists(&src_shard, &codec_dir_out.join(&shard.path))?;
            }
        }
        let dst_manifest = codec_dir_out.join("manifest.json");
        if !same_dir {
            copy_if_exists(&codec_manifest_in, &dst_manifest)?;
            copy_if_exists(
                &resolved_codec_dir.join("config.json"),
                &codec_dir_out.join("config.json"),
            )?;
        }
        (existing_codec_manifest, dst_manifest, shared)
    } else {
        let source_codec_sha256 = sha256_file(&codec_ckpt_path)?;
        let shared_identity = SharedCodecIdentity::for_package(
            expected_shared_codec_sha256,
            &source_codec_sha256,
            dtype,
            effective_group,
        );

        let codec_bytes = read_file_bytes(&codec_ckpt_path)?;
        let codec_st = SafeTensors::deserialize(&codec_bytes)
            .map_err(|e| VoiceError::Safetensors(e.to_string()))?;
        let mut codec_names: Vec<String> =
            codec_st.names().into_iter().map(|s| s.to_string()).collect();
        codec_names.sort();

        // First pass: detect tiled conv weights so their companion biases are tiled identically.
        let mut split_bias_parts: BTreeMap<String, usize> = BTreeMap::new();
        let mut codec_entries = Vec::new();
        let mut deferred_biases: Vec<(String, Vec<f32>)> = Vec::new();

        for name in codec_names {
            if name.ends_with(".cluster_usage")
                || name.ends_with(".initialized")
                || is_unused_codec_tensor(&name)
            {
                continue;
            }
            if let Some(prefix) = name
                .strip_suffix(".embed_sum")
                .or_else(|| name.strip_suffix(".embedding_sum"))
            {
                let sum_view = codec_st
                    .tensor(&name)
                    .map_err(|e| VoiceError::Safetensors(format!("{name}: {e}")))?;
                let usage_key = format!("{prefix}.cluster_usage");
                let usage_view = codec_st
                    .tensor(&usage_key)
                    .map_err(|e| VoiceError::Safetensors(format!("{usage_key}: {e}")))?;
                let sum =
                    decode_safetensors_slice_to_f32(sum_view.dtype(), sum_view.data(), &name)?;
                let usage = decode_safetensors_slice_to_f32(
                    usage_view.dtype(),
                    usage_view.data(),
                    &usage_key,
                )?;
                let shape = sum_view.shape().to_vec();
                let [rows, cols] = [shape[0], shape[1]];
                let mut norm = vec![0.0f32; sum.len()];
                for r in 0..rows {
                    let d = usage[r].max(ema_eps);
                    for c in 0..cols {
                        norm[r * cols + c] = sum[r * cols + c] / d;
                    }
                }
                let embed_name = format!("{prefix}.embed");
                let fmt = PrecisionPolicy::select_tensor_format(dtype, &embed_name, &shape);
                let g = if fmt.uses_groups() {
                    effective_group
                } else {
                    0
                };
                let numel = norm.len();
                let data = encode_tensor(&norm, fmt, g)?;
                codec_entries.push(PendingEntry {
                    name: embed_name,
                    role: TensorRole::HostFloatVec,
                    format: fmt,
                    group_size: g,
                    shape,
                    numel,
                    runtime_buffer_bytes: numel * 4,
                    data,
                });
                continue;
            }

            let view = codec_st
                .tensor(&name)
                .map_err(|e| VoiceError::Safetensors(format!("{name}: {e}")))?;
            let shape = view.shape().to_vec();
            let vals = decode_safetensors_slice_to_f32(view.dtype(), view.data(), &name)?;

            if name.ends_with(".embed") {
                let fmt = PrecisionPolicy::select_tensor_format(dtype, &name, &shape);
                let g = if fmt.uses_groups() {
                    effective_group
                } else {
                    0
                };
                let numel = vals.len();
                let data = encode_tensor(&vals, fmt, g)?;
                codec_entries.push(PendingEntry {
                    name,
                    role: TensorRole::HostFloatVec,
                    format: fmt,
                    group_size: g,
                    shape,
                    numel,
                    runtime_buffer_bytes: numel * 4,
                    data,
                });
            } else if name.ends_with(".conv.weight") {
                let is_tconv = is_transposed_conv_weight(&name);
                let (mut parts, split_count) = split_conv_weight_entries(
                    &name,
                    &vals,
                    &shape,
                    is_tconv,
                    dtype,
                    effective_group,
                )?;
                if let Some(n) = split_count {
                    let bias_name = name.replace(".weight", ".bias");
                    split_bias_parts.insert(bias_name, n);
                }
                codec_entries.append(&mut parts);
            } else if name.ends_with(".conv.bias") {
                deferred_biases.push((name, vals));
            } else {
                let numel = vals.len();
                let fmt = PrecisionPolicy::select_tensor_format(dtype, &name, &shape);
                let g = if fmt.uses_groups() {
                    effective_group
                } else {
                    0
                };
                let role = if is_linear_weight_name(&name) {
                    TensorRole::DeviceLinearTransposed
                } else {
                    TensorRole::DeviceFloat
                };
                let data = encode_tensor(&vals, fmt, g)?;
                codec_entries.push(PendingEntry {
                    name,
                    role,
                    format: fmt,
                    group_size: g,
                    shape,
                    numel,
                    runtime_buffer_bytes: numel * 4,
                    data,
                });
            }
        }

        for (bias_name, vals) in deferred_biases {
            if let Some(&num_parts) = split_bias_parts.get(&bias_name) {
                let mut parts = split_conv_bias_entries(&bias_name, &vals, num_parts)?;
                codec_entries.append(&mut parts);
            } else {
                let numel = vals.len();
                let data = encode_tensor(&vals, WeightFormat::F32, 0)?;
                codec_entries.push(PendingEntry {
                    name: bias_name,
                    role: TensorRole::DeviceFloat,
                    format: WeightFormat::F32,
                    group_size: 0,
                    shape: vec![numel],
                    numel,
                    runtime_buffer_bytes: numel * 4,
                    data,
                });
            }
        }
        drop(codec_st);
        drop(codec_bytes);

        let (codec_manifest, codec_manifest_path) = write_package_dir(
            &codec_dir_out,
            "shared-codec-12hz",
            "Qwen/Qwen3-TTS-Tokenizer-12Hz",
            dtype,
            effective_group,
            shard_target_bytes,
            true,
            Some(shared_identity.clone()),
            codec_entries,
        )?;
        copy_if_exists(
            &resolved_codec_dir.join("config.json"),
            &codec_dir_out.join("config.json"),
        )?;
        (codec_manifest, codec_manifest_path, shared_identity)
    };

    let max_tensor_buffer_bytes = lm_manifest
        .max_tensor_buffer_bytes
        .max(codec_manifest.max_tensor_buffer_bytes);
    let mut bundle_policy = PrecisionPolicy::describe_for_package(
        if is_qwen3 {
            "qwen3-voice-clone-bundle"
        } else {
            "m5-voice-clone-bundle"
        },
        dtype,
        effective_group,
        max_tensor_buffer_bytes,
    );
    for (fmt, counts) in &lm_manifest.precision_policy.counts_by_format {
        let b = bundle_policy.counts_by_format.entry(fmt.clone()).or_default();
        b.tensors += counts.tensors;
        b.elements += counts.elements;
        b.stored_bytes += counts.stored_bytes;
    }
    for (fmt, counts) in &codec_manifest.precision_policy.counts_by_format {
        let b = bundle_policy.counts_by_format.entry(fmt.clone()).or_default();
        b.tensors += counts.tensors;
        b.elements += counts.elements;
        b.stored_bytes += counts.stored_bytes;
    }

    let bundle_manifest = BundleManifest {
        schema_version: PACKAGE_SCHEMA_VERSION,
        package_kind: "voice-clone-bundle".to_string(),
        dtype: dtype.as_str().to_string(),
        group_size: effective_group,
        shard_target_bytes,
        max_tensor_buffer_bytes,
        precision_policy: bundle_policy,
        shared_codec_12hz: shared_identity.clone(),
        lm: SubPackageRef {
            dir: "lm".to_string(),
            manifest_path: "lm/manifest.json".to_string(),
            package_kind: lm_manifest.package_kind.clone(),
            dtype: lm_manifest.dtype.clone(),
            shard_count: lm_manifest.shards.len(),
            total_shard_bytes: lm_manifest.total_shard_bytes,
            min_shard_bytes: lm_manifest.min_shard_bytes,
            max_shard_bytes: lm_manifest.max_shard_bytes,
            max_tensor_buffer_bytes: lm_manifest.max_tensor_buffer_bytes,
            total_tensors: lm_manifest.total_tensors,
        },
        codec: SubPackageRef {
            dir: "codec".to_string(),
            manifest_path: "codec/manifest.json".to_string(),
            package_kind: codec_manifest.package_kind.clone(),
            dtype: codec_manifest.dtype.clone(),
            shard_count: codec_manifest.shards.len(),
            total_shard_bytes: codec_manifest.total_shard_bytes,
            min_shard_bytes: codec_manifest.min_shard_bytes,
            max_shard_bytes: codec_manifest.max_shard_bytes,
            max_tensor_buffer_bytes: codec_manifest.max_tensor_buffer_bytes,
            total_tensors: codec_manifest.total_tensors,
        },
    };
    let bundle_manifest_path = out_dir.join("manifest.json");
    std::fs::write(
        &bundle_manifest_path,
        serde_json::to_string_pretty(&bundle_manifest)?,
    )
    .map_err(|source| VoiceError::Io {
        path: bundle_manifest_path.clone(),
        source,
    })?;

    Ok(ExportedBundleSummary {
        out_dir: out_dir.display().to_string(),
        bundle_manifest_path: bundle_manifest_path.display().to_string(),
        lm_manifest_path: lm_manifest_path.display().to_string(),
        codec_manifest_path: codec_manifest_path.display().to_string(),
        dtype: dtype.as_str().to_string(),
        group_size: effective_group,
        shard_target_bytes,
        lm_shard_count: lm_manifest.shards.len(),
        lm_total_shard_bytes: lm_manifest.total_shard_bytes,
        lm_min_shard_bytes: lm_manifest.min_shard_bytes,
        lm_max_shard_bytes: lm_manifest.max_shard_bytes,
        lm_max_tensor_buffer_bytes: lm_manifest.max_tensor_buffer_bytes,
        codec_shard_count: codec_manifest.shards.len(),
        codec_total_shard_bytes: codec_manifest.total_shard_bytes,
        codec_min_shard_bytes: codec_manifest.min_shard_bytes,
        codec_max_shard_bytes: codec_manifest.max_shard_bytes,
        codec_max_tensor_buffer_bytes: codec_manifest.max_tensor_buffer_bytes,
        shared_codec_12hz: shared_identity,
    })
}

/// Export summary returned by [`export_gptsovits_chunked_package`].
#[derive(Debug, Clone, Serialize)]
pub struct ExportedGptSovitsSummary {
    pub out_dir: String,
    pub manifest_path: String,
    pub package_kind: String,
    pub dtype: String,
    pub group_size: usize,
    pub shard_target_bytes: usize,
    pub shard_count: usize,
    pub total_tensors: usize,
    pub total_elements: usize,
    pub total_shard_bytes: u64,
    pub min_shard_bytes: u64,
    pub max_shard_bytes: u64,
    pub max_tensor_buffer_bytes: usize,
    pub roberta_omitted: bool,
    pub stages: Vec<StageShardInfo>,
}

fn is_gptsovits_linear_weight_name(name: &str) -> bool {
    name == "cnhubert.feature_projection.projection.weight"
        || (name.starts_with("cnhubert.encoder.layers.")
            && (name.ends_with(".q_proj.weight")
                || name.ends_with(".k_proj.weight")
                || name.ends_with(".v_proj.weight")
                || name.ends_with(".out_proj.weight")
                || name.ends_with(".intermediate_dense.weight")
                || name.ends_with(".output_dense.weight")))
        || (name.starts_with("t2s.h.layers.")
            && (name.ends_with(".self_attn.in_proj_weight")
                || name.ends_with(".self_attn.out_proj.weight")
                || name.ends_with(".linear1.weight")
                || name.ends_with(".linear2.weight")))
        || name == "t2s.ar_predict_layer.weight"
        || (name.starts_with("sovits.ref_enc.spectral.") && name.ends_with(".fc.weight"))
        || (name.starts_with("sovits.ref_enc.slf_attn.") && name.ends_with(".weight"))
        || name == "sovits.ref_enc.fc.fc.weight"
        || name.starts_with("sovits.sv_emb.weight.part")
        || name == "sovits.ge_to512.weight"
}

fn is_gsv_prompt_quantizer_key(full_name: &str) -> bool {
    matches!(
        full_name,
        "sovits.ssl_proj.weight"
            | "sovits.ssl_proj.bias"
            | "sovits.quantizer.vq.layers.0._codebook.embed"
    )
}

fn build_gsv_entry(
    full_name: String,
    shape: Vec<usize>,
    vals: Vec<f32>,
    dtype: WeightFormat,
    effective_group: usize,
) -> Result<PendingEntry> {
    let numel = vals.len();
    let fmt = PrecisionPolicy::select_tensor_format(dtype, &full_name, &shape);
    let g = if fmt.uses_groups() {
        effective_group
    } else {
        0
    };
    let role = if full_name == "sovits.quantizer.vq.layers.0._codebook.embed" {
        TensorRole::HostFloatVec
    } else if shape.len() == 2 && is_gptsovits_linear_weight_name(&full_name) {
        TensorRole::DeviceLinearTransposed
    } else {
        TensorRole::DeviceFloat
    };
    let data = encode_tensor(&vals, fmt, g)?;
    Ok(PendingEntry {
        name: full_name,
        role,
        format: fmt,
        group_size: g,
        shape,
        numel,
        runtime_buffer_bytes: numel * 4,
        data,
    })
}

/// Export a folded 4-file `GPT-SoVITS v2ProPlus` `.safetensors` directory into a single
/// versioned content-addressed chunked package (`schema_version = 2`, `<= 32 MiB` shards,
/// strictly partitioned per execution stage so WASM32 only materializes one stage at a time).
pub fn export_gptsovits_chunked_package(
    model_dir: &Path,
    out_dir: &Path,
    dtype: WeightFormat,
    group_size: usize,
    shard_target_bytes: usize,
) -> Result<ExportedGptSovitsSummary> {
    if !(SHARD_MIN_BYTES..=SHARD_MAX_BYTES).contains(&shard_target_bytes) {
        return Err(VoiceError::InvalidArgument(format!(
            "shard target bytes {shard_target_bytes} must be within [{SHARD_MIN_BYTES}, {SHARD_MAX_BYTES}]"
        )));
    }
    let effective_group = if dtype.uses_groups() {
        if group_size == 0 {
            DEFAULT_QUANT_GROUP_SIZE
        } else {
            group_size
        }
    } else {
        0
    };

    let cfg_bytes = read_file_bytes(&model_dir.join("config.json"))?;
    let cfg_val: serde_json::Value = serde_json::from_slice(&cfg_bytes)?;
    if cfg_val.get("model_type").and_then(|v| v.as_str()) != Some("gpt_sovits_v2proplus") {
        return Err(VoiceError::InvalidConfig(
            "expected config.json model_type == \"gpt_sovits_v2proplus\"".to_string(),
        ));
    }
    let roberta_omitted = cfg_val
        .get("roberta_omitted")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !roberta_omitted {
        return Err(VoiceError::InvalidConfig(
            "GPT-SoVITS config.json must confirm roberta_omitted == true".to_string(),
        ));
    }

    let mut stage_hubert: Vec<PendingEntry> = Vec::new();
    let mut stage_sv: Vec<PendingEntry> = Vec::new();
    let mut stage_t2s: Vec<PendingEntry> = Vec::new();
    let mut stage_sovits: Vec<PendingEntry> = Vec::new();

    // 1. CN-HuBERT (Stage 2a)
    {
        let bytes = read_file_bytes(&model_dir.join("cnhubert.safetensors"))?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| VoiceError::Safetensors(format!("cnhubert.safetensors: {e}")))?;
        let mut names: Vec<String> = st.names().into_iter().map(|s| s.to_string()).collect();
        names.sort();
        for name in names {
            let view = st
                .tensor(&name)
                .map_err(|e| VoiceError::Safetensors(format!("cnhubert.safetensors:{name}: {e}")))?;
            let full_name = format!("cnhubert.{name}");
            let vals = decode_safetensors_slice_to_f32(view.dtype(), view.data(), &full_name)?;
            stage_hubert.push(build_gsv_entry(
                full_name,
                view.shape().to_vec(),
                vals,
                dtype,
                effective_group,
            )?);
        }
    }

    // 2. ERes2NetV2 (Stage 2b)
    {
        let bytes = read_file_bytes(&model_dir.join("eres2netv2.safetensors"))?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| VoiceError::Safetensors(format!("eres2netv2.safetensors: {e}")))?;
        let mut names: Vec<String> = st.names().into_iter().map(|s| s.to_string()).collect();
        names.sort();
        for name in names {
            let view = st
                .tensor(&name)
                .map_err(|e| VoiceError::Safetensors(format!("eres2netv2.safetensors:{name}: {e}")))?;
            let full_name = format!("sv.{name}");
            let vals = decode_safetensors_slice_to_f32(view.dtype(), view.data(), &full_name)?;
            stage_sv.push(build_gsv_entry(
                full_name,
                view.shape().to_vec(),
                vals,
                dtype,
                effective_group,
            )?);
        }
        for pi in 0..4 {
            let key = format!("sv.layer3_ds.weight.part{pi}");
            if !stage_sv.iter().any(|e| e.name == key) {
                return Err(VoiceError::InvalidConfig(format!(
                    "missing 4-way split tensor {key}"
                )));
            }
        }
    }

    // 3. T2S s1v3 (Stage 3)
    {
        let bytes = read_file_bytes(&model_dir.join("t2s_s1v3.safetensors"))?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| VoiceError::Safetensors(format!("t2s_s1v3.safetensors: {e}")))?;
        let mut names: Vec<String> = st.names().into_iter().map(|s| s.to_string()).collect();
        names.sort();
        for name in names {
            let lower = name.to_ascii_lowercase();
            if lower.contains("roberta") || lower.contains("bert_proj.weight") {
                return Err(VoiceError::InvalidConfig(format!(
                    "unexpected RoBERTa / bert_proj.weight tensor `{name}` in t2s_s1v3.safetensors"
                )));
            }
            let view = st
                .tensor(&name)
                .map_err(|e| VoiceError::Safetensors(format!("t2s_s1v3.safetensors:{name}: {e}")))?;
            let full_name = format!("t2s.{name}");
            let vals = decode_safetensors_slice_to_f32(view.dtype(), view.data(), &full_name)?;
            stage_t2s.push(build_gsv_entry(
                full_name,
                view.shape().to_vec(),
                vals,
                dtype,
                effective_group,
            )?);
        }
        if !stage_t2s.iter().any(|e| e.name == "t2s.bert_proj.bias") {
            return Err(VoiceError::InvalidConfig(
                "missing required t2s.bert_proj.bias tensor".to_string(),
            ));
        }
    }

    // 4. SoVITS v2ProPlus: route the 3 prompt-semantic quantizer tensors into Stage 2a (`cnhubert`),
    // and the remaining 544 tensors into Stage 4 (`sovits`).
    {
        let bytes = read_file_bytes(&model_dir.join("sovits_v2proplus.safetensors"))?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| VoiceError::Safetensors(format!("sovits_v2proplus.safetensors: {e}")))?;
        let mut names: Vec<String> = st.names().into_iter().map(|s| s.to_string()).collect();
        names.sort();
        for name in names {
            let view = st.tensor(&name).map_err(|e| {
                VoiceError::Safetensors(format!("sovits_v2proplus.safetensors:{name}: {e}"))
            })?;
            let full_name = format!("sovits.{name}");
            let vals = decode_safetensors_slice_to_f32(view.dtype(), view.data(), &full_name)?;
            let entry = build_gsv_entry(
                full_name.clone(),
                view.shape().to_vec(),
                vals,
                dtype,
                effective_group,
            )?;
            if is_gsv_prompt_quantizer_key(&full_name) {
                stage_hubert.push(entry);
            } else {
                stage_sovits.push(entry);
            }
        }
        for key in [
            "sovits.ssl_proj.weight",
            "sovits.ssl_proj.bias",
            "sovits.quantizer.vq.layers.0._codebook.embed",
        ] {
            if !stage_hubert.iter().any(|e| e.name == key) {
                return Err(VoiceError::InvalidConfig(format!(
                    "missing Stage 2a prompt quantizer tensor {key}"
                )));
            }
        }
        for pi in 0..4 {
            let key = format!("sovits.sv_emb.weight.part{pi}");
            if !stage_sovits.iter().any(|e| e.name == key) {
                return Err(VoiceError::InvalidConfig(format!(
                    "missing 4-way split tensor {key}"
                )));
            }
        }
    }

    let shards_dir = out_dir.join("shards");
    std::fs::create_dir_all(&shards_dir).map_err(|source| VoiceError::Io {
        path: shards_dir.clone(),
        source,
    })?;

    let mut all_shards: Vec<ShardMeta> = Vec::new();
    let mut all_tensors: Vec<TensorEntryMeta> = Vec::new();
    let mut stage_infos: Vec<StageShardInfo> = Vec::with_capacity(4);
    let mut total_tensors = 0usize;
    let mut total_elements = 0usize;
    let mut max_tensor_buffer_bytes = 0usize;
    let mut policy = PrecisionPolicy::describe_for_package(
        "gpt-sovits-v2proplus",
        dtype,
        effective_group,
        0,
    );

    let stage_groups = [
        (GSV_STAGE_CNHUBERT, stage_hubert),
        (GSV_STAGE_ERES2NETV2, stage_sv),
        (GSV_STAGE_T2S, stage_t2s),
        (GSV_STAGE_SOVITS, stage_sovits),
    ];

    for (stage_name, stage_entries) in stage_groups {
        let stage_tensor_count = stage_entries.len();
        let stage_elements: usize = stage_entries.iter().map(|e| e.numel).sum();
        let stage_max_buf = stage_entries
            .iter()
            .map(|e| e.runtime_buffer_bytes)
            .max()
            .unwrap_or(0);
        if stage_max_buf > MAX_TENSOR_BUFFER_BYTES {
            return Err(VoiceError::InvalidConfig(format!(
                "stage `{stage_name}` tensor runtime buffer {stage_max_buf} exceeds MAX_TENSOR_BUFFER_BYTES ({MAX_TENSOR_BUFFER_BYTES})"
            )));
        }
        for e in &stage_entries {
            record_format_counts(&mut policy, e.format, e.numel, e.data.len());
        }

        let (shard_bufs, mut shards, mut tensors) = pack_entries_into_shards(
            stage_entries,
            shard_target_bytes,
            SHARD_MIN_BYTES,
            SHARD_MAX_BYTES,
        )?;
        let global_offset = all_shards.len();
        let mut stage_indices = Vec::with_capacity(shards.len());
        let mut stage_total_bytes = 0u64;
        let mut stage_min_bytes = u64::MAX;
        let mut stage_max_bytes = 0u64;

        for (meta, buf) in shards.iter_mut().zip(shard_bufs.iter()) {
            let g_idx = global_offset + meta.index;
            meta.index = g_idx;
            meta.stage = Some(stage_name.to_string());
            if meta.bytes > SHARD_MAX_BYTES as u64 {
                return Err(VoiceError::InvalidConfig(format!(
                    "stage `{stage_name}` shard {g_idx} size {} exceeds SHARD_MAX_BYTES ({SHARD_MAX_BYTES})",
                    meta.bytes
                )));
            }
            let shard_path = out_dir.join(&meta.path);
            std::fs::write(&shard_path, buf).map_err(|source| VoiceError::Io {
                path: shard_path,
                source,
            })?;
            stage_indices.push(g_idx);
            stage_total_bytes += meta.bytes;
            stage_min_bytes = stage_min_bytes.min(meta.bytes);
            stage_max_bytes = stage_max_bytes.max(meta.bytes);
        }
        for t in &mut tensors {
            t.shard_index += global_offset;
        }

        stage_infos.push(StageShardInfo {
            stage: stage_name.to_string(),
            shard_count: shards.len(),
            shard_indices: stage_indices,
            total_tensors: stage_tensor_count,
            total_elements: stage_elements,
            total_shard_bytes: stage_total_bytes,
            min_shard_bytes: if shards.is_empty() { 0 } else { stage_min_bytes },
            max_shard_bytes: stage_max_bytes,
            max_tensor_buffer_bytes: stage_max_buf,
        });

        total_tensors += stage_tensor_count;
        total_elements += stage_elements;
        max_tensor_buffer_bytes = max_tensor_buffer_bytes.max(stage_max_buf);
        all_shards.append(&mut shards);
        all_tensors.append(&mut tensors);
    }

    policy.max_single_tensor_f32_bytes = max_tensor_buffer_bytes;
    let total_shard_bytes: u64 = all_shards.iter().map(|s| s.bytes).sum();
    let min_shard_bytes = all_shards.iter().map(|s| s.bytes).min().unwrap_or(0);
    let max_shard_bytes = all_shards.iter().map(|s| s.bytes).max().unwrap_or(0);

    let manifest = PackageManifest {
        schema_version: PACKAGE_SCHEMA_VERSION,
        package_kind: "gpt-sovits-v2proplus".to_string(),
        model_id: "lj1995/GPT-SoVITS-v2ProPlus".to_string(),
        dtype: dtype.as_str().to_string(),
        group_size: if dtype.uses_groups() {
            effective_group
        } else {
            0
        },
        shard_target_bytes,
        total_tensors,
        total_elements,
        total_shard_bytes,
        min_shard_bytes,
        max_shard_bytes,
        max_tensor_buffer_bytes,
        prenormalized_rvq_codebooks: true,
        precision_policy: policy,
        shared_codec_12hz: None,
        shards: all_shards,
        tensors: all_tensors,
        stages: stage_infos.clone(),
    };

    let manifest_path = out_dir.join("manifest.json");
    std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?).map_err(
        |source| VoiceError::Io {
            path: manifest_path.clone(),
            source,
        },
    )?;
    copy_if_exists(&model_dir.join("config.json"), &out_dir.join("config.json"))?;

    Ok(ExportedGptSovitsSummary {
        out_dir: out_dir.display().to_string(),
        manifest_path: manifest_path.display().to_string(),
        package_kind: manifest.package_kind,
        dtype: manifest.dtype,
        group_size: manifest.group_size,
        shard_target_bytes: manifest.shard_target_bytes,
        shard_count: manifest.shards.len(),
        total_tensors: manifest.total_tensors,
        total_elements: manifest.total_elements,
        total_shard_bytes: manifest.total_shard_bytes,
        min_shard_bytes: manifest.min_shard_bytes,
        max_shard_bytes: manifest.max_shard_bytes,
        max_tensor_buffer_bytes: manifest.max_tensor_buffer_bytes,
        roberta_omitted,
        stages: stage_infos,
    })
}

/// Stream only the shards belonging to `stage` from disk one shard buffer at a time.
pub fn stream_stage_shards_from_dir(
    pkg_dir: &Path,
    stage: &str,
    acc: &mut PackageTensorAccumulator,
) -> Result<()> {
    let stage_info = acc
        .manifest()
        .stages
        .iter()
        .find(|s| s.stage == stage)
        .ok_or_else(|| VoiceError::InvalidConfig(format!("manifest missing stage `{stage}`")))?;
    let shard_indices = stage_info.shard_indices.clone();
    let shards: Vec<ShardMeta> = shard_indices
        .iter()
        .map(|&idx| acc.manifest().shards[idx].clone())
        .collect();
    for shard in &shards {
        let shard_path = pkg_dir.join(&shard.path);
        let bytes = read_file_bytes(&shard_path)?;
        acc.push_shard(shard.index, &bytes)?;
        // `bytes` drops here before the next shard is read.
    }
    acc.ensure_complete()
}

/// Stream every shard of a chunked package from disk one shard buffer at a time.
pub fn stream_package_shards_from_dir(
    pkg_dir: &Path,
    acc: &mut PackageTensorAccumulator,
) -> Result<()> {
    let shards: Vec<ShardMeta> = acc.manifest().shards.clone();
    for shard in &shards {
        let shard_path = pkg_dir.join(&shard.path);
        let bytes = read_file_bytes(&shard_path)?;
        acc.push_shard(shard.index, &bytes)?;
        // `bytes` drops here before the next shard is read.
    }
    acc.ensure_complete()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{resolve_device, BackendChoice};

    #[test]
    fn shard_rebalancing_keeps_shards_in_bounds() {
        // 5 entries of 10 MiB each with target=24 MiB, min=16 MiB, max=32 MiB
        let entries: Vec<PendingEntry> = (0..5)
            .map(|i| PendingEntry {
                name: format!("t{i}"),
                role: TensorRole::DeviceFloat,
                format: WeightFormat::Q8,
                group_size: 32,
                shape: vec![1024],
                numel: 1024,
                runtime_buffer_bytes: 4096,
                data: vec![i as u8; 10 * 1024 * 1024],
            })
            .collect();
        let (bufs, metas, _) =
            pack_entries_into_shards(entries, 24 * 1024 * 1024, 16 * 1024 * 1024, 32 * 1024 * 1024)
                .unwrap();
        assert_eq!(bufs.len(), metas.len());
        for m in &metas {
            assert!(
                m.bytes >= 16 * 1024 * 1024 && m.bytes <= 32 * 1024 * 1024,
                "shard {} size {} outside [16 MiB, 32 MiB]",
                m.index,
                m.bytes
            );
        }
    }

    #[test]
    fn incremental_loader_verifies_sha256_and_supports_out_of_order_push() {
        let w_vals: Vec<f32> = (0..64).map(|i| (i as f32) * 0.1 - 3.0).collect();
        let b_vals: Vec<f32> = (0..8).map(|i| i as f32 * 0.25).collect();
        let entries = vec![
            PendingEntry {
                name: "lin.weight".to_string(),
                role: TensorRole::DeviceLinearTransposed,
                format: WeightFormat::Q8,
                group_size: 32,
                shape: vec![8, 8],
                numel: 64,
                runtime_buffer_bytes: 256,
                data: encode_tensor(&w_vals, WeightFormat::Q8, 32).unwrap(),
            },
            PendingEntry {
                name: "lin.bias".to_string(),
                role: TensorRole::DeviceFloat,
                format: WeightFormat::F32,
                group_size: 0,
                shape: vec![8],
                numel: 8,
                runtime_buffer_bytes: 32,
                data: encode_tensor(&b_vals, WeightFormat::F32, 0).unwrap(),
            },
        ];
        // Force 2 separate shards (tiny target).
        let (bufs, shards, tensors) = pack_entries_into_shards(entries, 100, 1, 1024).unwrap();
        assert_eq!(bufs.len(), 2);

        let manifest = PackageManifest {
            schema_version: PACKAGE_SCHEMA_VERSION,
            package_kind: "test".to_string(),
            model_id: "test".to_string(),
            dtype: "q8".to_string(),
            group_size: 32,
            shard_target_bytes: 100,
            total_tensors: tensors.len(),
            total_elements: 72,
            total_shard_bytes: shards.iter().map(|s| s.bytes).sum(),
            min_shard_bytes: shards.iter().map(|s| s.bytes).min().unwrap(),
            max_shard_bytes: shards.iter().map(|s| s.bytes).max().unwrap(),
            max_tensor_buffer_bytes: 256,
            prenormalized_rvq_codebooks: false,
            precision_policy: PrecisionPolicy::describe(WeightFormat::Q8, 32, 256),
            shared_codec_12hz: None,
            shards,
            tensors,
            stages: Vec::new(),
        };

        let device = resolve_device(BackendChoice::Cpu).unwrap();
        let mut acc = PackageTensorAccumulator::new(manifest.clone(), device.clone()).unwrap();

        // Tampered byte must be rejected.
        let mut bad = bufs[0].clone();
        bad[0] ^= 0xff;
        assert!(acc.push_shard(0, &bad).is_err());

        // Out-of-order valid push succeeds (shard 1 then shard 0).
        let p1 = acc.push_shard(1, &bufs[1]).unwrap();
        assert!(!p1.complete);
        let p0 = acc.push_shard(0, &bufs[0]).unwrap();
        assert!(p0.complete);
        acc.ensure_complete().unwrap();

        let w = acc.tensor_2d_linear("lin.weight", [8, 8], &device).unwrap();
        let b = acc.tensor_1d("lin.bias", 8, &device).unwrap();
        assert_eq!(w.dims(), [8, 8]);
        assert_eq!(b.dims(), [8]);
    }

    #[test]
    fn host_quant_embedding_roundtrip_and_prechunked_codec_reuse() {
        use std::collections::HashMap;
        let tmp = std::env::temp_dir().join(format!("voice_pkg_reuse_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let lm_src = tmp.join("lm_src");
        let pre_codec = tmp.join("pre_codec");
        let out_dir = tmp.join("out_bundle");
        std::fs::create_dir_all(&lm_src).unwrap();
        std::fs::create_dir_all(&pre_codec).unwrap();

        let emb_vals: Vec<f32> = (0..(16 * 64)).map(|i| ((i as f32) * 0.05).sin()).collect();
        let emb_bytes: Vec<u8> = emb_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut tmap: HashMap<String, safetensors::tensor::TensorView<'_>> = HashMap::new();
        tmap.insert(
            "talker.model.codec_embedding.weight".to_string(),
            safetensors::tensor::TensorView::new(Dtype::F32, vec![16, 64], &emb_bytes).unwrap(),
        );
        let st_bytes = safetensors::tensor::serialize(tmap, None).unwrap();
        std::fs::write(lm_src.join("model.safetensors"), &st_bytes).unwrap();
        std::fs::write(
            lm_src.join("config.json"),
            r#"{"model_type":"qwen3_tts"}"#,
        )
        .unwrap();
        std::fs::write(lm_src.join("tokenizer.json"), r#"{"version":"1.0"}"#).unwrap();

        let fake_upstream_sha = "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258";
        let shared = SharedCodecIdentity::for_package(
            fake_upstream_sha,
            fake_upstream_sha,
            WeightFormat::Q4,
            32,
        );
        let c_vals = vec![0.25f32; 64];
        let c_entries = vec![PendingEntry {
            name: "codec.norm.weight".to_string(),
            role: TensorRole::DeviceFloat,
            format: WeightFormat::F32,
            group_size: 0,
            shape: vec![64],
            numel: 64,
            runtime_buffer_bytes: 256,
            data: encode_tensor(&c_vals, WeightFormat::F32, 0).unwrap(),
        }];
        let (c_manifest, c_manifest_path) = write_package_dir(
            &pre_codec,
            "shared-codec-12hz",
            "Qwen/Qwen3-TTS-Tokenizer-12Hz",
            WeightFormat::Q4,
            32,
            SHARD_DEFAULT_TARGET_BYTES,
            true,
            Some(shared),
            c_entries,
        )
        .unwrap();
        std::fs::write(pre_codec.join("config.json"), "{}").unwrap();
        let orig_manifest_bytes = read_file_bytes(&c_manifest_path).unwrap();
        let orig_shard_sha = c_manifest.shards[0].sha256.clone();

        let summary = export_chunked_bundle(
            &lm_src,
            &pre_codec,
            &out_dir,
            WeightFormat::Q4,
            32,
            SHARD_DEFAULT_TARGET_BYTES,
            fake_upstream_sha,
            1e-5,
        )
        .unwrap();
        assert_eq!(summary.codec_shard_count, 1);
        let copied_manifest = read_file_bytes(&out_dir.join("codec/manifest.json")).unwrap();
        assert_eq!(copied_manifest, orig_manifest_bytes);
        let copied_shard = out_dir.join("codec").join(&c_manifest.shards[0].path);
        assert_eq!(sha256_file(&copied_shard).unwrap(), orig_shard_sha);

        let lm_manifest = load_package_manifest(&out_dir.join("lm/manifest.json")).unwrap();
        let entry = lm_manifest
            .tensors
            .iter()
            .find(|t| t.name == "talker.model.codec_embedding.weight.part0")
            .unwrap();
        assert!(matches!(entry.role, TensorRole::HostQuantEmbeddingPart { .. }));
        let device = resolve_device(BackendChoice::Cpu).unwrap();
        let mut acc = PackageTensorAccumulator::new(lm_manifest, device.clone()).unwrap();
        stream_package_shards_from_dir(&out_dir.join("lm"), &mut acc).unwrap();
        let emb = acc
            .quant_embedding("talker.model.codec_embedding.weight", [16, 64])
            .unwrap();
        let row = emb
            .lookup_tensor_2d(&[3], &device)
            .unwrap()
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        for j in 0..64 {
            assert!((row[j] - emb_vals[3 * 64 + j]).abs() < 1e-4);
        }

        let bad_shard = pre_codec.join(&c_manifest.shards[0].path);
        let mut tampered = read_file_bytes(&bad_shard).unwrap();
        tampered[0] ^= 0x01;
        std::fs::write(&bad_shard, tampered).unwrap();
        let out_bad = tmp.join("out_bad");
        assert!(export_chunked_bundle(
            &lm_src,
            &pre_codec,
            &out_bad,
            WeightFormat::Q4,
            32,
            SHARD_DEFAULT_TARGET_BYTES,
            fake_upstream_sha,
            1e-5,
        )
        .is_err());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn stage_scoped_accumulator_isolates_stage_shards() {
        let a_vals = vec![1.0f32; 16];
        let b_vals = vec![2.0f32; 16];
        let entries_a = vec![PendingEntry {
            name: "cnhubert.bias".to_string(),
            role: TensorRole::DeviceFloat,
            format: WeightFormat::F32,
            group_size: 0,
            shape: vec![16],
            numel: 16,
            runtime_buffer_bytes: 64,
            data: encode_tensor(&a_vals, WeightFormat::F32, 0).unwrap(),
        }];
        let entries_b = vec![PendingEntry {
            name: "t2s.bert_proj.bias".to_string(),
            role: TensorRole::DeviceFloat,
            format: WeightFormat::F32,
            group_size: 0,
            shape: vec![16],
            numel: 16,
            runtime_buffer_bytes: 64,
            data: encode_tensor(&b_vals, WeightFormat::F32, 0).unwrap(),
        }];
        let (buf_a, mut sh_a, t_a) = pack_entries_into_shards(entries_a, 1024, 1, 2048).unwrap();
        let (buf_b, mut sh_b, mut t_b) = pack_entries_into_shards(entries_b, 1024, 1, 2048).unwrap();
        sh_a[0].stage = Some(GSV_STAGE_CNHUBERT.to_string());
        sh_b[0].index = 1;
        sh_b[0].stage = Some(GSV_STAGE_T2S.to_string());
        t_b[0].shard_index = 1;
        let shards = vec![sh_a[0].clone(), sh_b[0].clone()];
        let tensors = vec![t_a[0].clone(), t_b[0].clone()];
        let manifest = PackageManifest {
            schema_version: PACKAGE_SCHEMA_VERSION,
            package_kind: "gpt-sovits-v2proplus".to_string(),
            model_id: "test".to_string(),
            dtype: "q4".to_string(),
            group_size: 32,
            shard_target_bytes: 1024,
            total_tensors: 2,
            total_elements: 32,
            total_shard_bytes: shards.iter().map(|s| s.bytes).sum(),
            min_shard_bytes: shards.iter().map(|s| s.bytes).min().unwrap(),
            max_shard_bytes: shards.iter().map(|s| s.bytes).max().unwrap(),
            max_tensor_buffer_bytes: 64,
            prenormalized_rvq_codebooks: true,
            precision_policy: PrecisionPolicy::describe_for_package(
                "gpt-sovits-v2proplus",
                WeightFormat::Q4,
                32,
                64,
            ),
            shared_codec_12hz: None,
            shards,
            tensors,
            stages: vec![
                StageShardInfo {
                    stage: GSV_STAGE_CNHUBERT.to_string(),
                    shard_indices: vec![0],
                    shard_count: 1,
                    total_tensors: 1,
                    total_elements: 16,
                    total_shard_bytes: sh_a[0].bytes,
                    min_shard_bytes: sh_a[0].bytes,
                    max_shard_bytes: sh_a[0].bytes,
                    max_tensor_buffer_bytes: 64,
                },
                StageShardInfo {
                    stage: GSV_STAGE_T2S.to_string(),
                    shard_indices: vec![1],
                    shard_count: 1,
                    total_tensors: 1,
                    total_elements: 16,
                    total_shard_bytes: sh_b[0].bytes,
                    min_shard_bytes: sh_b[0].bytes,
                    max_shard_bytes: sh_b[0].bytes,
                    max_tensor_buffer_bytes: 64,
                },
            ],
        };
        let device = resolve_device(BackendChoice::Cpu).unwrap();
        let mut acc = PackageTensorAccumulator::new_for_stage(&manifest, GSV_STAGE_T2S, device.clone()).unwrap();
        assert_eq!(acc.shard_count(), 1);
        assert!(acc.push_shard(0, &buf_a[0]).is_err());
        let p = acc.push_shard(1, &buf_b[0]).unwrap();
        assert!(p.complete);
        assert_eq!(p.total_shards, 1);
        acc.ensure_complete().unwrap();
        assert!(!acc.contains("cnhubert.bias"));
        assert!(acc.contains("t2s.bert_proj.bias"));
        let t = acc.tensor_1d("t2s.bert_proj.bias", 16, &device).unwrap();
        assert_eq!(t.dims(), [16]);
    }
}
