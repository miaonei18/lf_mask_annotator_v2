from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from core.grid import ViewCoord

MaskMode = Literal["binary", "soft", "both"]
ProfileName = Literal["auto"]

UInt8Image = NDArray[np.uint8]
Float32Array = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class SceneMetadata:
    scene_name: str
    width: int
    height: int
    view_count: int


@dataclass(frozen=True, slots=True)
class SceneRunResult:
    scene_name: str
    view_count: int
    width: int
    height: int
    mask_mode: MaskMode
    effective_profile: ProfileName
    device: str
    disparity_sign_u: int
    disparity_sign_v: int
    aspect_uv: float
    foreground_ratio: float
    cross_view_consistency: float
    center_foreground_disparity: float
    center_background_disparity: float
    center_foreground_depth_score: float
    center_background_depth_score: float
    elapsed_seconds: float
    peak_vram_mb: float

    def to_meta_dict(self) -> dict[str, object]:
        return {
            "scene_name": self.scene_name,
            "view_count": self.view_count,
            "grid_size": [15, 15],
            "center_view": "07_07.png",
            "width": self.width,
            "height": self.height,
            "mask_mode": self.mask_mode,
            "effective_profile": self.effective_profile,
            "device": self.device,
            "disparity_sign_u": self.disparity_sign_u,
            "disparity_sign_v": self.disparity_sign_v,
            "aspect_uv": round(self.aspect_uv, 4),
            "foreground_ratio": round(self.foreground_ratio, 6),
            "cross_view_consistency": round(self.cross_view_consistency, 6),
            "center_foreground_disparity": round(self.center_foreground_disparity, 6),
            "center_background_disparity": round(self.center_background_disparity, 6),
            "center_foreground_depth_score": round(self.center_foreground_depth_score, 6),
            "center_background_depth_score": round(self.center_background_depth_score, 6),
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "peak_vram_mb": round(self.peak_vram_mb, 2),
        }


class DepthEstimator(Protocol):
    def predict_closeness(self, image_rgb: UInt8Image) -> Float32Array: ...


class LightFieldSceneReader(Protocol):
    def list_scenes(self) -> list[str]: ...

    def inspect_scene(self, scene_name: str) -> SceneMetadata: ...

    def read_view(self, scene_name: str, coord: ViewCoord) -> UInt8Image: ...


class MaskWriter(Protocol):
    def prepare_scene(self, scene_name: str, mask_mode: MaskMode) -> None: ...

    def write_mask(
        self,
        scene_name: str,
        coord: ViewCoord,
        mask_kind: Literal["binary", "soft"],
        mask_u8: UInt8Image,
    ) -> None: ...

    def write_meta(self, scene_name: str, result: SceneRunResult) -> None: ...
