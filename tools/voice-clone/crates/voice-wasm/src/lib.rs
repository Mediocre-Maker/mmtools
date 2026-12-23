//! Minimal WASM stub crate for the `voice-clone` workspace.
//! Full `wasm-bindgen` / Web Worker browser bindings are deferred to Phase M2.

pub use voice_core::codec_12hz::SHARED_CODEC_12HZ_SHA256;
pub use voice_core::{HOP_LENGTH, SAMPLE_RATE};

/// Returns the stub crate metadata version.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
