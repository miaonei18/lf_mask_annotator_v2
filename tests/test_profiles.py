from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

from adapters.filesystem import (
    FileSystemManifestInspector,
    FileSystemManifestWriter,
    FileSystemMaskWriter,
    FileSystemSceneReader,
)
from adapters.hardware import detect_hardware_profile, probe_cuda_hardware
from core.disparity import estimate_light_field_disparity, sample_angular_coords
from core.grid import CENTER_INDEX, InputValidationError, ViewCoord, expected_view_coords
from core.manifest import NORMAL_ANOMALY_TEXT
from core.pipeline import export_batch_manifest, run_batch
from core.profiles import (
    MODEL_ID_8G,
    MODEL_ID_12G,
    MODEL_ID_48G,
    MODEL_ID_CPU,
    VALID_REQUESTED_PROFILES,
    VRAM_THRESHOLD_12G_GIB,
    VRAM_THRESHOLD_48G_GIB,
    HardwareProfile,
    compute_safe_view_batch_size,
    resolve_hardware_profile,
)
from core.propagation import propagate_mask_to_view, propagate_masks_batch
from core.types import Float32Array, UInt8Image

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


class _SyntheticDepthEstimator:
    def predict_closeness(self, image_rgb: UInt8Image) -> Float32Array:
        gray = image_rgb.astype(np.float32).mean(axis=2) / 255.0
        return np.asarray(np.clip(gray, 0.0, 1.0), dtype=np.float32)


def _write_synthetic_scene(scene_dir: Path, width: int = 32, height: int = 24) -> None:
    scene_dir.mkdir(parents=True, exist_ok=True)
    for coord in expected_view_coords():
        arr = np.full((height, width, 3), 35, dtype=np.uint8)
        y0 = max(2, min(height - 10, 6 + coord.du // 2))
        x0 = max(2, min(width - 10, 10 + coord.dv // 2))
        arr[y0 : y0 + 8, x0 : x0 + 8] = [225, 210, 195]
        Image.fromarray(arr, mode="RGB").save(scene_dir / coord.filename, format="PNG")


def test_resolve_profiles_exact_tiers_and_cpu_fallback() -> None:
    p_auto_8g = resolve_hardware_profile("auto", cuda_available=True, total_vram_gib=7.995)
    assert p_auto_8g.requested_profile == "auto"
    assert p_auto_8g.effective_profile == "8g"
    assert p_auto_8g.device_type == "cuda"
    assert p_auto_8g.model_id == MODEL_ID_8G
    assert p_auto_8g.precision == "fp16"
    assert p_auto_8g.work_max_side == 512
    assert p_auto_8g.disparity_chunk_size == 8
    assert p_auto_8g.view_batch_size == 1

    p_auto_12g = resolve_hardware_profile("auto", cuda_available=True, total_vram_gib=12.0)
    assert p_auto_12g.effective_profile == "12g"
    assert p_auto_12g.model_id == MODEL_ID_12G
    assert p_auto_12g.precision == "fp16"
    assert p_auto_12g.work_max_side == 640
    assert p_auto_12g.disparity_chunk_size == 16
    assert p_auto_12g.view_batch_size == 4

    p_auto_48g = resolve_hardware_profile("auto", cuda_available=True, total_vram_gib=48.0)
    assert p_auto_48g.effective_profile == "48g"
    assert p_auto_48g.model_id == MODEL_ID_48G
    assert p_auto_48g.precision == "fp32"
    assert p_auto_48g.work_max_side == 768
    assert p_auto_48g.disparity_chunk_size == 32
    assert p_auto_48g.view_batch_size == 8

    p_boundary_12g = resolve_hardware_profile(
        "auto",
        cuda_available=True,
        total_vram_gib=VRAM_THRESHOLD_12G_GIB,
    )
    assert p_boundary_12g.effective_profile == "12g"

    p_boundary_48g = resolve_hardware_profile(
        "auto",
        cuda_available=True,
        total_vram_gib=VRAM_THRESHOLD_48G_GIB,
    )
    assert p_boundary_48g.effective_profile == "48g"

    p_override_48g = resolve_hardware_profile("48g", cuda_available=True, total_vram_gib=7.995)
    assert p_override_48g.requested_profile == "48g"
    assert p_override_48g.effective_profile == "48g"
    assert p_override_48g.model_id == MODEL_ID_48G

    for req in VALID_REQUESTED_PROFILES:
        p_cpu = resolve_hardware_profile(req, cuda_available=False, total_vram_gib=0.0)
        assert p_cpu.requested_profile == req
        assert p_cpu.effective_profile == "cpu"
        assert p_cpu.device_type == "cpu"
        assert p_cpu.model_id == MODEL_ID_CPU
        assert p_cpu.precision == "fp32"


@pytest.mark.parametrize("bad_vram", [-0.1, -16.0, float("nan"), float("inf"), float("-inf")])
def test_invalid_vram_values_raise_chinese_error(bad_vram: float) -> None:
    with pytest.raises(InputValidationError) as exc_info:
        resolve_hardware_profile("auto", cuda_available=True, total_vram_gib=bad_vram)
    message = str(exc_info.value)
    assert _CJK_RE.search(message) is not None
    assert "显存" in message


@settings(max_examples=80, deadline=None)
@given(
    vram_gib=st.floats(min_value=0.0, max_value=128.0, allow_nan=False, allow_infinity=False),
    cuda_available=st.booleans(),
    requested=st.sampled_from(VALID_REQUESTED_PROFILES),
)
def test_hypothesis_profile_resolution_has_no_gaps_and_positive_fields(
    vram_gib: float,
    cuda_available: bool,
    requested: str,
) -> None:
    profile = resolve_hardware_profile(
        requested,
        cuda_available=cuda_available,
        total_vram_gib=vram_gib,
    )
    assert profile.requested_profile == requested
    assert profile.precision in ("fp16", "fp32")
    assert profile.model_id.startswith("depth-anything/Depth-Anything-V2-")

    for field_value in (
        profile.work_max_side,
        profile.disparity_chunk_size,
        profile.view_batch_size,
    ):
        assert isinstance(field_value, int) and not isinstance(field_value, bool)
        assert field_value > 0
        assert math.isfinite(float(field_value))

    if not cuda_available or vram_gib <= 0.0:
        assert profile.effective_profile == "cpu"
        assert profile.device_type == "cpu"
        assert profile.precision == "fp32"
    elif requested == "auto":
        assert profile.device_type == "cuda"
        if vram_gib >= VRAM_THRESHOLD_48G_GIB:
            assert profile.effective_profile == "48g"
        elif vram_gib >= VRAM_THRESHOLD_12G_GIB:
            assert profile.effective_profile == "12g"
        else:
            assert profile.effective_profile == "8g"
    else:
        assert profile.device_type == "cuda"
        assert profile.effective_profile == requested


@settings(max_examples=50, deadline=None)
@given(
    vram_gib=st.floats(min_value=0.01, max_value=128.0, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_three_tiers_are_strictly_monotonic(vram_gib: float) -> None:
    p8 = resolve_hardware_profile("8g", cuda_available=True, total_vram_gib=vram_gib)
    p12 = resolve_hardware_profile("12g", cuda_available=True, total_vram_gib=vram_gib)
    p48 = resolve_hardware_profile("48g", cuda_available=True, total_vram_gib=vram_gib)

    assert p8.work_max_side < p12.work_max_side < p48.work_max_side
    assert p8.disparity_chunk_size < p12.disparity_chunk_size < p48.disparity_chunk_size
    assert p8.view_batch_size < p12.view_batch_size < p48.view_batch_size
    assert len({p8.model_id, p12.model_id, p48.model_id}) == 3
    assert "Small" in p8.model_id
    assert "Base" in p12.model_id
    assert "Large" in p48.model_id


@settings(max_examples=50, deadline=None)
@given(
    bad_profile=st.text(min_size=0, max_size=20).filter(
        lambda text: text not in VALID_REQUESTED_PROFILES
    ),
    vram_gib=st.floats(min_value=0.0, max_value=128.0, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_invalid_profile_raises_chinese_input_validation_error(
    bad_profile: str,
    vram_gib: float,
) -> None:
    with pytest.raises(InputValidationError) as exc_info:
        resolve_hardware_profile(bad_profile, cuda_available=True, total_vram_gib=vram_gib)
    message = str(exc_info.value)
    assert _CJK_RE.search(message) is not None
    assert "auto" in message
    assert "8g" in message
    assert "12g" in message
    assert "48g" in message


@settings(max_examples=50, deadline=None)
@given(
    tier=st.sampled_from(["8g", "12g", "48g"]),
    height=st.integers(min_value=16, max_value=4096),
    width=st.integers(min_value=16, max_value=4096),
    vram_low=st.floats(min_value=1.0, max_value=24.0, allow_nan=False, allow_infinity=False),
    vram_delta=st.floats(min_value=0.0, max_value=64.0, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_safe_view_batch_size_bounds_and_monotonic_in_vram(
    tier: str,
    height: int,
    width: int,
    vram_low: float,
    vram_delta: float,
) -> None:
    profile = resolve_hardware_profile(tier, cuda_available=True, total_vram_gib=vram_low)
    safe_low = compute_safe_view_batch_size(profile, height, width, physical_vram_gib=vram_low)
    safe_high = compute_safe_view_batch_size(
        profile,
        height,
        width,
        physical_vram_gib=vram_low + vram_delta,
    )
    assert 1 <= safe_low <= profile.view_batch_size
    assert 1 <= safe_high <= profile.view_batch_size
    assert safe_low <= safe_high


@settings(max_examples=20, deadline=None)
@given(
    height=st.integers(min_value=20, max_value=36),
    width=st.integers(min_value=20, max_value=36),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_hypothesis_batched_propagation_matches_single_view(
    height: int,
    width: int,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    soft_center = rng.uniform(0.0, 1.0, size=(height, width)).astype(np.float32)
    disp = rng.uniform(-1.2, 1.2, size=(height, width)).astype(np.float32)
    close = soft_center.copy()
    coords = (
        ViewCoord(u=0, v=0),
        ViewCoord(u=CENTER_INDEX, v=CENTER_INDEX),
        ViewCoord(u=CENTER_INDEX, v=12),
        ViewCoord(u=14, v=3),
    )
    rgbs: list[UInt8Image | None] = [
        rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8),
        None,
        rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8),
    ]
    device = torch.device("cpu")

    batched = propagate_masks_batch(
        center_soft_mask=soft_center,
        propagation_disparity=disp,
        closeness_norm=close,
        coords=coords,
        sign_u=1,
        sign_v=-1,
        aspect_uv=1.0,
        device=device,
        target_rgbs_u8=rgbs,
    )
    assert len(batched) == len(coords)
    for (soft_b, bin_b), coord, rgb in zip(batched, coords, rgbs, strict=True):
        soft_s, bin_s = propagate_mask_to_view(
            center_soft_mask=soft_center,
            propagation_disparity=disp,
            closeness_norm=close,
            coord=coord,
            sign_u=1,
            sign_v=-1,
            aspect_uv=1.0,
            device=device,
            target_rgb_u8=rgb,
        )
        assert np.allclose(soft_b, soft_s, atol=1e-5)
        assert np.array_equal(bin_b, bin_s)


def test_disparity_honors_work_max_side_and_chunk_size() -> None:
    rng = np.random.default_rng(7)
    center = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    sampled = {coord: center.copy() for coord in sample_angular_coords()}
    mono = np.linspace(0.0, 1.0, 48 * 64, dtype=np.float32).reshape(48, 64)

    res_a = estimate_light_field_disparity(
        center_rgb_u8=center,
        sampled_views_u8=sampled,
        mono_closeness=mono,
        device=torch.device("cpu"),
        work_max_side=32,
        disparity_chunk_size=8,
    )
    res_b = estimate_light_field_disparity(
        center_rgb_u8=center,
        sampled_views_u8=sampled,
        mono_closeness=mono,
        device=torch.device("cpu"),
        work_max_side=32,
        disparity_chunk_size=32,
    )
    assert res_a.disparity_full.shape == (48, 64)
    assert res_b.disparity_full.shape == (48, 64)
    assert np.allclose(res_a.disparity_full, res_b.disparity_full, atol=1e-5)


def test_pipeline_records_profile_fields_in_meta_and_manifest(tmp_path: Path) -> None:
    input_root = tmp_path / "input"
    output_root = tmp_path / "output"
    _write_synthetic_scene(input_root / "scene_p", width=32, height=24)

    simulated_profile = HardwareProfile(
        requested_profile="auto",
        effective_profile="12g",
        device_type="cpu",
        model_id=MODEL_ID_12G,
        precision="fp16",
        work_max_side=640,
        disparity_chunk_size=16,
        view_batch_size=4,
    )
    results = run_batch(
        reader=FileSystemSceneReader(input_root),
        writer=FileSystemMaskWriter(output_root),
        depth_estimator=_SyntheticDepthEstimator(),
        mask_mode="binary",
        profile="auto",
        hardware_profile=simulated_profile,
        physical_vram_gib=12.0,
    )
    assert len(results) == 1
    item = results[0]
    assert item.requested_profile == "auto"
    assert item.effective_profile == "12g"
    assert item.model_id == MODEL_ID_12G
    assert item.precision == "fp16"
    assert item.work_max_side == 640
    assert item.disparity_chunk_size == 16
    assert item.view_batch_size == 4

    meta = json.loads((output_root / "scene_p" / "meta.json").read_text(encoding="utf-8"))
    assert meta["requested_profile"] == "auto"
    assert meta["effective_profile"] == "12g"
    assert meta["model_id"] == MODEL_ID_12G
    assert meta["precision"] == "fp16"
    assert meta["work_max_side"] == 640
    assert meta["disparity_chunk_size"] == 16
    assert meta["view_batch_size"] == 4

    summary, manifest_path = export_batch_manifest(
        inspector=FileSystemManifestInspector(input_root, output_root),
        manifest_writer=FileSystemManifestWriter(output_root),
    )
    assert summary.total_scenes == 1
    assert summary.normal_scenes == 1
    with Path(manifest_path).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["effective_profile"] == "12g"
    assert rows[0]["anomaly"] == NORMAL_ANOMALY_TEXT

    binary_profile = HardwareProfile(
        requested_profile="8g",
        effective_profile="8g",
        device_type="cpu",
        model_id=MODEL_ID_8G,
        precision="fp16",
        work_max_side=512,
        disparity_chunk_size=8,
        view_batch_size=1,
    )
    run_batch(
        reader=FileSystemSceneReader(input_root),
        writer=FileSystemMaskWriter(output_root),
        depth_estimator=_SyntheticDepthEstimator(),
        mask_mode="both",
        profile="8g",
        hardware_profile=binary_profile,
        physical_vram_gib=8.0,
    )
    assert (output_root / "scene_p" / "soft").is_dir()

    run_batch(
        reader=FileSystemSceneReader(input_root),
        writer=FileSystemMaskWriter(output_root),
        depth_estimator=_SyntheticDepthEstimator(),
        mask_mode="binary",
        profile="8g",
        hardware_profile=binary_profile,
        physical_vram_gib=8.0,
    )
    assert not (output_root / "scene_p" / "soft").exists()
    switched_summary, switched_manifest = export_batch_manifest(
        inspector=FileSystemManifestInspector(input_root, output_root),
        manifest_writer=FileSystemManifestWriter(output_root),
    )
    assert switched_summary.anomalous_scenes == 0
    with Path(switched_manifest).open("r", encoding="utf-8", newline="") as handle:
        switched_rows = list(csv.DictReader(handle))
    assert switched_rows[0]["mask_mode"] == "binary"
    assert switched_rows[0]["effective_profile"] == "8g"
    assert switched_rows[0]["anomaly"] == NORMAL_ANOMALY_TEXT


def test_hardware_probe_adapter_consistency() -> None:
    caps = probe_cuda_hardware()
    assert math.isfinite(caps.total_vram_gib)
    assert caps.total_vram_gib >= 0.0
    if caps.cuda_available:
        assert caps.total_vram_gib > 0.0
    else:
        assert caps.total_vram_gib == 0.0

    profile, detected_caps = detect_hardware_profile("auto")
    assert detected_caps == caps
    assert profile.requested_profile == "auto"
    if caps.cuda_available:
        assert profile.effective_profile in ("8g", "12g", "48g")
        assert profile.device_type == "cuda"
    else:
        assert profile.effective_profile == "cpu"
        assert profile.device_type == "cpu"
