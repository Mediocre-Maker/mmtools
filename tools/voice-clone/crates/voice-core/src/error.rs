use std::path::PathBuf;

use thiserror::Error;

/// Unified error type for `voice-core`.
#[derive(Debug, Error)]
pub enum VoiceError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("safetensors error: {0}")]
    Safetensors(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("audio error: {0}")]
    Audio(String),

    #[error("missing tensor: {0}")]
    MissingTensor(String),

    #[error("tensor shape mismatch for {name}: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },

    #[error("unsupported dtype {dtype} for tensor {name}")]
    UnsupportedDtype { name: String, dtype: String },

    #[error("invalid model config: {0}")]
    InvalidConfig(String),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("backend unavailable: {0}")]
    BackendUnavailable(String),

    #[error("synthesis cancelled")]
    Cancelled,
}

pub type Result<T> = std::result::Result<T, VoiceError>;
