//! Clean-room MIT Rust + Burn `0.22.1` core library for `voice-clone`.
//!
//! Houses the reusable decoupled 12Hz audio tokenizer (`codec_12hz`) and the
//! `M5-TTS-50M-VoiceClone` inference runtime (`m5_tts`).

pub mod audio;
pub mod backend;
pub mod codec_12hz;
pub mod error;
pub mod m5_tts;
pub mod nn_layers;
pub mod safetensors_io;
pub mod sampling;

pub use audio::{HOP_LENGTH, SAMPLE_RATE};
pub use backend::{resolve_device, BackendChoice};
pub use codec_12hz::{Codec12Hz, SHARED_CODEC_12HZ_SHA256};
pub use error::{Result, VoiceError};
pub use m5_tts::{resolve_lang_tag, M5Tts};
pub use sampling::SamplingConfig;
