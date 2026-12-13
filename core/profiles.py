from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from core.grid import InputValidationError

ProfileName = Literal["auto", "8g", "12g", "48g"]
EffectiveProfileName = Literal["8g", "12g", "48g", "cpu"]
PrecisionMode = Literal["fp16", "fp32"]
DeviceType = Literal["cuda", "cpu"]

VALID_REQUESTED_PROFILES: tuple[ProfileName, ...] = ("auto", "8g", "12g", "48g")
CUDA_PROFILE_ORDER: tuple[EffectiveProfileName, ...] = ("8g", "12g", "48g")

VRAM_THRESHOLD_12G_GIB = 10.5
VRAM_THRESHOLD_48G_GIB = 24.0

MODEL_ID_8G = "depth-anything/Depth-Anything-V2-Small-hf"
MODEL_ID_12G = "depth-anything/Depth-Anything-V2-Base-hf"
MODEL_ID_48G = "depth-anything/Depth-Anything-V2-Large-hf"
MODEL_ID_CPU = "depth-anything/Depth-Anything-V2-Small-hf"

SAM2_MODEL_ID_8G = "facebook/sam2.1-hiera-tiny"
SAM2_MODEL_ID_12G = "facebook/sam2.1-hiera-small"
SAM2_MODEL_ID_48G = "facebook/sam2.1-hiera-base-plus"
SAM2_MODEL_ID_CPU = "facebook/sam2.1-hiera-tiny"


@dataclass(frozen=True, slots=True)
class HardwareCapabilities:
    cuda_available: bool
    total_vram_gib: float = 0.0
    device_name: str = "cpu"


@dataclass(frozen=True, slots=True)
class _ProfileSpec:
    device_type: DeviceType
    model_id: str
    sam2_model_id: str
    precision: PrecisionMode
    work_max_side: int
    disparity_chunk_size: int
    view_batch_size: int


_PROFILE_SPECS: dict[EffectiveProfileName, _ProfileSpec] = {
    "8g": _ProfileSpec(
        device_type="cuda",
        model_id=MODEL_ID_8G,
        sam2_model_id=SAM2_MODEL_ID_8G,
        precision="fp16",
        work_max_side=512,
        disparity_chunk_size=8,
        view_batch_size=1,
    ),
    "12g": _ProfileSpec(
        device_type="cuda",
        model_id=MODEL_ID_12G,
        sam2_model_id=SAM2_MODEL_ID_12G,
        precision="fp16",
        work_max_side=640,
        disparity_chunk_size=16,
        view_batch_size=4,
    ),
    "48g": _ProfileSpec(
        device_type="cuda",
        model_id=MODEL_ID_48G,
        sam2_model_id=SAM2_MODEL_ID_48G,
        precision="fp32",
        work_max_side=768,
        disparity_chunk_size=32,
        view_batch_size=8,
    ),
    "cpu": _ProfileSpec(
        device_type="cpu",
        model_id=MODEL_ID_CPU,
        sam2_model_id=SAM2_MODEL_ID_CPU,
        precision="fp32",
        work_max_side=512,
        disparity_chunk_size=8,
        view_batch_size=1,
    ),
}


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    requested_profile: ProfileName
    effective_profile: EffectiveProfileName
    device_type: DeviceType
    model_id: str
    precision: PrecisionMode
    work_max_side: int
    disparity_chunk_size: int
    view_batch_size: int
    sam2_model_id: str = SAM2_MODEL_ID_8G


def validate_profile_name(requested_profile: str) -> ProfileName:
    if requested_profile not in VALID_REQUESTED_PROFILES:
        supported = "、".join(VALID_REQUESTED_PROFILES)
        raise InputValidationError(
            f"不支持的显存档位：{requested_profile}。"
            f"请使用 --profile 指定 {supported} 之一。"
        )
    return requested_profile


def resolve_hardware_profile(
    requested_profile: str,
    *,
    cuda_available: bool,
    total_vram_gib: float,
) -> HardwareProfile:
    validated = validate_profile_name(requested_profile)
    if not math.isfinite(total_vram_gib) or total_vram_gib < 0.0:
        raise InputValidationError(
            f"检测到非法显存数值：{total_vram_gib} GiB。"
            "请检查 CUDA 驱动状态或显式指定 --profile 档位。"
        )

    if not cuda_available or total_vram_gib <= 0.0:
        effective: EffectiveProfileName = "cpu"
    elif validated == "auto":
        if total_vram_gib >= VRAM_THRESHOLD_48G_GIB:
            effective = "48g"
        elif total_vram_gib >= VRAM_THRESHOLD_12G_GIB:
            effective = "12g"
        else:
            effective = "8g"
    else:
        effective = validated

    spec = _PROFILE_SPECS[effective]
    return HardwareProfile(
        requested_profile=validated,
        effective_profile=effective,
        device_type=spec.device_type,
        model_id=spec.model_id,
        sam2_model_id=spec.sam2_model_id,
        precision=spec.precision,
        work_max_side=spec.work_max_side,
        disparity_chunk_size=spec.disparity_chunk_size,
        view_batch_size=spec.view_batch_size,
    )


def compute_safe_view_batch_size(
    profile: HardwareProfile,
    image_height: int,
    image_width: int,
    physical_vram_gib: float | None = None,
) -> int:
    if image_height <= 0 or image_width <= 0:
        raise ValueError(f"图像尺寸必须为正整数，收到 {image_width}x{image_height}。")
    if profile.device_type != "cuda" or profile.view_batch_size <= 1:
        return max(1, profile.view_batch_size)
    if (
        physical_vram_gib is None
        or not math.isfinite(physical_vram_gib)
        or physical_vram_gib <= 0.0
    ):
        return profile.view_batch_size

    pixels = float(image_height * image_width)
    per_view_gib = (pixels * 192.0) / float(1024**3)
    reserved_gib = 2.8 if profile.effective_profile == "48g" else 1.5
    budget_gib = max(0.25, physical_vram_gib * 0.72 - reserved_gib)
    max_safe = max(1, int(budget_gib // per_view_gib))
    return min(profile.view_batch_size, max_safe)
