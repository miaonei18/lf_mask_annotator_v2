from __future__ import annotations

import torch

from core.profiles import HardwareCapabilities, HardwareProfile, resolve_hardware_profile

BYTES_PER_GIB = float(1024**3)


def probe_cuda_hardware(device_index: int = 0) -> HardwareCapabilities:
    if not torch.cuda.is_available():
        return HardwareCapabilities(
            cuda_available=False,
            total_vram_gib=0.0,
            device_name="cpu",
        )
    props = torch.cuda.get_device_properties(device_index)
    total_vram_gib = float(props.total_memory) / BYTES_PER_GIB
    return HardwareCapabilities(
        cuda_available=True,
        total_vram_gib=total_vram_gib,
        device_name=str(props.name),
    )


def detect_hardware_profile(
    requested_profile: str,
    device_index: int = 0,
) -> tuple[HardwareProfile, HardwareCapabilities]:
    capabilities = probe_cuda_hardware(device_index=device_index)
    profile = resolve_hardware_profile(
        requested_profile=requested_profile,
        cuda_available=capabilities.cuda_available,
        total_vram_gib=capabilities.total_vram_gib,
    )
    return profile, capabilities
