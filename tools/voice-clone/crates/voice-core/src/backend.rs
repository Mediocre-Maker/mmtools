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
            #[cfg(feature = "flex")]
            {
                Ok(Device::flex())
            }
            #[cfg(all(not(feature = "flex"), feature = "ndarray"))]
            {
                // `Device::ndarray()` is deprecated in Burn 0.22 in favor of Flex,
                // retained here as an opt-in backend for CPU benchmarking.
                #[allow(deprecated)]
                Ok(Device::ndarray())
            }
            #[cfg(all(not(feature = "flex"), not(feature = "ndarray")))]
            {
                Err(VoiceError::BackendUnavailable(
                    "CPU backend feature (`cpu`/`flex` or `ndarray`) is not enabled".to_string(),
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

/// Metadata returned after asynchronous WebGPU initialization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WgpuAdapterMetadata {
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub device_type: String,
    pub backend: String,
    pub max_storage_buffer_binding_size: u64,
    pub max_buffer_size: u64,
}

/// Asynchronously initialize the Burn `wgpu` backend (safe for browser WebGPU where sync init panics).
#[cfg(feature = "wgpu")]
pub async fn init_wgpu_device_async() -> Result<(Device, WgpuAdapterMetadata)> {
    let (device, setup) = Device::wgpu_options()
        .device_kind(burn::tensor::DeviceKind::DefaultDevice)
        .init_with_setup_async()
        .await
        .map_err(|e| VoiceError::BackendUnavailable(format!("WebGPU init failed: {e}")))?;
    let info = setup.adapter.get_info();
    let limits = setup.device.limits();
    let meta = WgpuAdapterMetadata {
        name: info.name,
        vendor: info.vendor,
        device: info.device,
        device_type: format!("{:?}", info.device_type),
        backend: format!("{:?}", setup.backend),
        max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
        max_buffer_size: limits.max_buffer_size,
    };
    Ok((device, meta))
}

/// Return `true` when `device` executes on a CPU backend (`burn-flex` or `burn-ndarray`).
pub fn is_cpu_device(device: &Device) -> bool {
    #[cfg(feature = "flex")]
    if *device == Device::flex() {
        return true;
    }
    #[cfg(feature = "ndarray")]
    {
        #[allow(deprecated)]
        if *device == Device::ndarray() {
            return true;
        }
    }
    let _ = device;
    false
}

/// Human-readable device description for diagnostics and JSON reports.
pub fn device_summary(choice: BackendChoice, device: &Device) -> String {
    format!("{choice} ({device:?})")
}
