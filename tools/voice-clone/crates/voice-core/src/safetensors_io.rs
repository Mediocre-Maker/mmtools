use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use burn::tensor::{Device, Tensor, TensorData};
use half::{bf16, f16};
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::error::{Result, VoiceError};

/// Metadata summary for a single tensor in a `.safetensors` archive.
#[derive(Debug, Clone, Serialize)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub numel: usize,
    pub bytes: usize,
}

/// Summary of a `.safetensors` file (checksum, tensor count, total elements/bytes).
#[derive(Debug, Clone, Serialize)]
pub struct SafetensorsSummary {
    pub file_size_bytes: u64,
    pub sha256: String,
    pub tensor_count: usize,
    pub total_elements: usize,
    pub total_tensor_bytes: usize,
}

/// Compute lowercase hex SHA-256 checksum using a bounded streaming buffer.
pub fn sha256_file(path: &Path) -> Result<String> {
    let file = File::open(path).map_err(|source| VoiceError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    loop {
        let n = reader.read(&mut buf).map_err(|source| VoiceError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

/// Read an entire `.safetensors` file into memory.
pub fn read_file_bytes(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|source| VoiceError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Inspect a `.safetensors` file without converting tensor payloads.
pub fn inspect_safetensors_file(path: &Path) -> Result<(SafetensorsSummary, Vec<TensorInfo>)> {
    let bytes = read_file_bytes(path)?;
    let file_size_bytes = bytes.len() as u64;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let digest = hasher.finalize();
    let mut sha256 = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut sha256, "{b:02x}");
    }

    let st = SafeTensors::deserialize(&bytes).map_err(|e| VoiceError::Safetensors(e.to_string()))?;
    let mut names: Vec<String> = st.names().into_iter().map(|s| s.to_string()).collect();
    names.sort();

    let mut infos = Vec::with_capacity(names.len());
    let mut total_elements = 0usize;
    let mut total_tensor_bytes = 0usize;
    for name in names {
        let view = st
            .tensor(&name)
            .map_err(|e| VoiceError::Safetensors(format!("{name}: {e}")))?;
        let shape = view.shape().to_vec();
        let numel = shape.iter().copied().product::<usize>().max(1);
        let nbytes = view.data().len();
        total_elements += numel;
        total_tensor_bytes += nbytes;
        infos.push(TensorInfo {
            name,
            dtype: format!("{:?}", view.dtype()),
            shape,
            numel,
            bytes: nbytes,
        });
    }

    Ok((
        SafetensorsSummary {
            file_size_bytes,
            sha256,
            tensor_count: infos.len(),
            total_elements,
            total_tensor_bytes,
        },
        infos,
    ))
}

/// Typed reader wrapper over [`SafeTensors`].
pub struct StReader<'a> {
    inner: SafeTensors<'a>,
}

impl<'a> StReader<'a> {
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self> {
        let inner =
            SafeTensors::deserialize(bytes).map_err(|e| VoiceError::Safetensors(e.to_string()))?;
        Ok(Self { inner })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.inner.tensor(name).is_ok()
    }

    pub fn sorted_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.inner.names().into_iter().map(|s| s.to_string()).collect();
        names.sort();
        names
    }

    pub fn read_f32_vec(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let view = self
            .inner
            .tensor(name)
            .map_err(|_| VoiceError::MissingTensor(name.to_string()))?;
        let shape = view.shape().to_vec();
        let data = view.data();
        let values = match view.dtype() {
            Dtype::F32 => data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            Dtype::BF16 => data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_le_bytes(*b).to_f32())
                .collect(),
            Dtype::F16 => data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16::from_le_bytes(*b).to_f32())
                .collect(),
            Dtype::F64 => data
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| f64::from_le_bytes(*b) as f32)
                .collect(),
            other => {
                return Err(VoiceError::UnsupportedDtype {
                    name: name.to_string(),
                    dtype: format!("{other:?}"),
                });
            }
        };
        Ok((values, shape))
    }

    pub fn read_i64_vec(&self, name: &str) -> Result<(Vec<i64>, Vec<usize>)> {
        let view = self
            .inner
            .tensor(name)
            .map_err(|_| VoiceError::MissingTensor(name.to_string()))?;
        let shape = view.shape().to_vec();
        let data = view.data();
        let values = match view.dtype() {
            Dtype::I64 => data
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| i64::from_le_bytes(*b))
                .collect(),
            Dtype::I32 => data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_le_bytes(*b) as i64)
                .collect(),
            other => {
                return Err(VoiceError::UnsupportedDtype {
                    name: name.to_string(),
                    dtype: format!("{other:?}"),
                });
            }
        };
        Ok((values, shape))
    }

    pub fn tensor_1d(&self, name: &str, expected: usize, device: &Device) -> Result<Tensor<1>> {
        let (vals, shape) = self.read_f32_vec(name)?;
        if shape != [expected] {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: vec![expected],
                actual: shape,
            });
        }
        Ok(Tensor::from_data(TensorData::new(vals, [expected]), device))
    }

    pub fn tensor_2d(
        &self,
        name: &str,
        expected: [usize; 2],
        device: &Device,
    ) -> Result<Tensor<2>> {
        let (vals, shape) = self.read_f32_vec(name)?;
        if shape != expected {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: expected.to_vec(),
                actual: shape,
            });
        }
        Ok(Tensor::from_data(TensorData::new(vals, expected), device))
    }

    /// Read a PyTorch `[d_out, d_in]` matrix and transpose on host into Burn `[d_in, d_out]`.
    pub fn tensor_2d_transposed(
        &self,
        name: &str,
        expected_pt: [usize; 2],
        device: &Device,
    ) -> Result<Tensor<2>> {
        let (vals, shape) = self.read_f32_vec(name)?;
        if shape != expected_pt {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: expected_pt.to_vec(),
                actual: shape,
            });
        }
        let [rows, cols] = expected_pt;
        let mut out = vec![0f32; rows * cols];
        for r in 0..rows {
            let row_off = r * cols;
            for c in 0..cols {
                out[c * rows + r] = vals[row_off + c];
            }
        }
        Ok(Tensor::from_data(
            TensorData::new(out, [cols, rows]),
            device,
        ))
    }

    pub fn tensor_3d(
        &self,
        name: &str,
        expected: [usize; 3],
        device: &Device,
    ) -> Result<Tensor<3>> {
        let (vals, shape) = self.read_f32_vec(name)?;
        if shape != expected {
            return Err(VoiceError::ShapeMismatch {
                name: name.to_string(),
                expected: expected.to_vec(),
                actual: shape,
            });
        }
        Ok(Tensor::from_data(TensorData::new(vals, expected), device))
    }
}

/// Owned serialized tensor payload used when writing `prep` safetensors bundles.
pub enum OwnedTensor {
    F32 { shape: Vec<usize>, data: Vec<u8> },
    F16 { shape: Vec<usize>, data: Vec<u8> },
}

impl OwnedTensor {
    pub fn from_f32(shape: Vec<usize>, values: &[f32], as_f16: bool) -> Self {
        if as_f16 {
            let mut bytes = Vec::with_capacity(values.len() * 2);
            for &v in values {
                bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            Self::F16 { shape, data: bytes }
        } else {
            let mut bytes = Vec::with_capacity(values.len() * 4);
            for &v in values {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Self::F32 { shape, data: bytes }
        }
    }
}

/// Write a map of named tensors to a `.safetensors` file.
pub fn write_safetensors(
    path: &Path,
    tensors: &BTreeMap<String, OwnedTensor>,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|source| VoiceError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let mut views: Vec<(&str, TensorView<'_>)> = Vec::with_capacity(tensors.len());
    for (name, tensor) in tensors {
        let view = match tensor {
            OwnedTensor::F32 { shape, data } => {
                TensorView::new(Dtype::F32, shape.clone(), data)
                    .map_err(|e| VoiceError::Safetensors(format!("{name}: {e}")))?
            }
            OwnedTensor::F16 { shape, data } => {
                TensorView::new(Dtype::F16, shape.clone(), data)
                    .map_err(|e| VoiceError::Safetensors(format!("{name}: {e}")))?
            }
        };
        views.push((name.as_str(), view));
    }
    let metadata: Option<std::collections::HashMap<String, String>> = None;
    let serialized = safetensors::tensor::serialize(
        views.into_iter().map(|(k, v)| (Cow::Borrowed(k), v)),
        metadata,
    )
    .map_err(|e| VoiceError::Safetensors(e.to_string()))?;
    std::fs::write(path, serialized).map_err(|source| VoiceError::Io {
        path: path.to_path_buf(),
        source,
    })
}
