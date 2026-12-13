from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from core.grid import ViewCoord
from core.manifest import SceneManifestObservation
from core.profiles import EffectiveProfileName as EffectiveProfileName
from core.profiles import HardwareProfile as HardwareProfile
from core.profiles import PrecisionMode as PrecisionMode
from core.profiles import ProfileName as ProfileName

MaskKind = Literal["binary", "soft"]
MaskMode = Literal["binary", "soft", "both"]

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
    requested_profile: ProfileName
    effective_profile: EffectiveProfileName
    device: str
    model_id: str
    precision: PrecisionMode
    work_max_side: int
    disparity_chunk_size: int
    view_batch_size: int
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
    refined: bool = False

    def to_meta_dict(self) -> dict[str, object]:
        return {
            "scene_name": self.scene_name,
            "view_count": self.view_count,
            "grid_size": [15, 15],
            "center_view": "07_07.png",
            "width": self.width,
            "height": self.height,
            "mask_mode": self.mask_mode,
            "requested_profile": self.requested_profile,
            "effective_profile": self.effective_profile,
            "device": self.device,
            "model_id": self.model_id,
            "precision": self.precision,
            "work_max_side": self.work_max_side,
            "disparity_chunk_size": self.disparity_chunk_size,
            "view_batch_size": self.view_batch_size,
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
            "refined": self.refined,
        }


class DepthEstimator(Protocol):
    def predict_closeness(self, image_rgb: UInt8Image) -> Float32Array: ...


class MaskPromptSegmenter(Protocol):
    def predict_mask_probability(
        self,
        image_rgb: UInt8Image,
        point_coords: Sequence[tuple[float, float]],
        point_labels: Sequence[int],
        box_xyxy: tuple[float, float, float, float] | None = None,
    ) -> Float32Array: ...

    def predict_mask_candidates(
        self,
        image_rgb: UInt8Image,
        point_coords: Sequence[tuple[float, float]],
        point_labels: Sequence[int],
        box_xyxy: tuple[float, float, float, float] | None = None,
    ) -> list[tuple[Float32Array, float]]: ...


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
        mask_kind: MaskKind,
        mask_u8: UInt8Image,
    ) -> None: ...

    def write_meta(self, scene_name: str, result: SceneRunResult) -> None: ...


@dataclass(frozen=True, slots=True)
class PreviewArtifact:
    mask_kind: MaskKind
    center_filename: str
    center_width: int
    center_height: int
    grid_filename: str
    grid_width: int
    grid_height: int


@dataclass(frozen=True, slots=True)
class ScenePreviewResult:
    scene_name: str
    width: int
    height: int
    mask_kinds: tuple[MaskKind, ...]
    artifacts: tuple[PreviewArtifact, ...]
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class SceneRefineResult:
    run_result: SceneRunResult
    preview_result: ScenePreviewResult


class MaskReader(Protocol):
    def list_output_scenes(self) -> list[str]: ...

    def detect_mask_kinds(self, scene_name: str) -> tuple[MaskKind, ...]: ...

    def read_mask(
        self,
        scene_name: str,
        coord: ViewCoord,
        mask_kind: MaskKind,
        expected_width: int,
        expected_height: int,
    ) -> UInt8Image: ...

    def read_center_mask_file(
        self,
        mask_path: Path,
        expected_width: int,
        expected_height: int,
    ) -> UInt8Image: ...


class PreviewWriter(Protocol):
    def prepare_preview(self, scene_name: str) -> None: ...

    def write_preview(
        self,
        scene_name: str,
        filename: str,
        image_rgb: UInt8Image,
    ) -> None: ...


class ManifestInspector(Protocol):
    def list_input_scenes(self) -> list[str]: ...

    def inspect_scene_for_manifest(self, scene_name: str) -> SceneManifestObservation: ...


class ManifestWriter(Protocol):
    def write_manifest_csv(self, csv_text: str) -> str: ...
