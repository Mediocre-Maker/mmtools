use std::fmt;

use burn::tensor::Device;
use serde::{Deserialize, Serialize};

#[allow(unused_imports)]
use crate::error::{Result, VoiceError};

/// Supported runtime execution backends for `voice-core`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendChoice {
    Cpu,
    Wgpu,
}

impl fmt::Display for BackendChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BackendChoice::Cpu => f.write_str("cpu"),
            BackendChoice::Wgpu => f.write_str("wgpu"),
        }
    }
}

/// Resolve a Burn `0.22.1` runtime [`Device`] from [`BackendChoice`].
///
/// On unified-memory GPUs (such as Apple Silicon or integrated Vulkan GPUs),
/// `DeviceKind::DefaultDevice` avoids forcing `DiscreteGpu(0)`.
pub fn resolve_device(choice: BackendChoice) -> Result<Device> {
    match choice {
        BackendChoice::Cpu => {
            #[cfg(feature = "cpu")]
            {
                // `Device::ndarray()` is deprecated in Burn 0.22 in favor of Flex,
                // but remains isolated here so the CPU feature tracks burn-ndarray cleanly.
                #[allow(deprecated)]
                return Ok(Device::ndarray());
            }
            #[cfg(all(not(feature = "cpu"), feature = "flex"))]
            {
                return Ok(Device::flex());
            }
            #[cfg(all(not(feature = "cpu"), not(feature = "flex")))]
            {
                Err(VoiceError::BackendUnavailable(
                    "CPU backend feature (`cpu` or `flex`) is not enabled".to_string(),
                ))
            }
        }
        BackendChoice::Wgpu => {
            #[cfg(feature = "wgpu")]
            {
                Ok(Device::wgpu(burn::tensor::DeviceKind::DefaultDevice))
            }
            #[cfg(not(feature = "wgpu"))]
            {
                Err(VoiceError::BackendUnavailable(
                    "WGPU backend feature (`wgpu`) is not enabled".to_string(),
                ))
            }
        }
    }
}

/// Human-readable device description for diagnostics and JSON reports.
pub fn device_summary(choice: BackendChoice, device: &Device) -> String {
    format!("{choice} ({device:?})")
}
