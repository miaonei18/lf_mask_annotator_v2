from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from adapters.depth_model import DepthAnythingV2Adapter
from adapters.filesystem import FileSystemSceneReader
from adapters.hardware import detect_hardware_profile
from adapters.public_dataset import download_epfl_scene
from adapters.sam2_model import Sam2SegmenterAdapter
from core.disparity import (
    estimate_light_field_disparity,
    sample_angular_coords,
    suppress_bottom_depth_ramp,
)
from core.grid import CENTER_INDEX, InputValidationError, ViewCoord
from core.manifest import MANIFEST_COLUMNS
from core.profiles import (
    SAM2_MODEL_ID_8G,
    SAM2_MODEL_ID_12G,
    SAM2_MODEL_ID_48G,
    SAM2_MODEL_ID_CPU,
    resolve_hardware_profile,
)
from core.segmentation import (
    _compute_base_closeness,
    _otsu_threshold,
    expand_foreground_disparity,
    prune_sam2_mask_with_4d_physics,
    segment_center_occlusion,
)
from core.types import Float32Array


@given(
    height=st.integers(min_value=24, max_value=56),
    width=st.integers(min_value=24, max_value=56),
    slope_y=st.floats(min_value=0.45, max_value=1.8, allow_nan=False, allow_infinity=False),
    slope_x=st.floats(min_value=-0.35, max_value=0.35, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=20, deadline=None)
def test_hypothesis_bottom_depth_ramp_suppression_bounds_and_plane_detection(
    height: int,
    width: int,
    slope_y: float,
    slope_x: float,
) -> None:
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, height, dtype=np.float32),
        np.linspace(0.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )
    ramp = (slope_y * yy + slope_x * xx + 0.2).astype(np.float32)
    depth = np.where(yy >= 0.62, ramp, np.float32(0.05)).astype(np.float32)

    suppression = suppress_bottom_depth_ramp(depth)
    assert suppression.shape == (height, width)
    assert suppression.dtype == np.float32
    assert bool(np.isfinite(suppression).all())
    assert float(suppression.min()) >= 0.0
    assert float(suppression.max()) <= 1.0

    bottom_slice = suppression[int(0.82 * height) :, :]
    assert float(bottom_slice.mean()) >= 0.45
    assert float(suppression[: int(0.45 * height), :].max()) == 0.0

    vertical_wall = np.where(
        (xx >= 0.30) & (xx <= 0.70) & (yy >= 0.20),
        np.float32(0.85),
        np.float32(0.10),
    ).astype(np.float32)
    wall_sup = suppress_bottom_depth_ramp(vertical_wall)
    assert float(wall_sup.max()) == 0.0


@given(
    height=st.integers(min_value=24, max_value=44),
    width=st.integers(min_value=24, max_value=44),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=25, deadline=None)
def test_hypothesis_4d_hole_pruning_and_fine_union_invariants(
    height: int,
    width: int,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    sam2_prob: Float32Array = rng.uniform(0.65, 0.98, size=(height, width)).astype(np.float32)
    near_adv: Float32Array = rng.uniform(0.01, 0.08, size=(height, width)).astype(np.float32)
    bg_res: Float32Array = rng.uniform(0.30, 0.80, size=(height, width)).astype(np.float32)
    near_res: Float32Array = rng.uniform(0.20, 0.70, size=(height, width)).astype(np.float32)
    support: Float32Array = np.zeros((height, width), dtype=np.float32)

    hole_y0, hole_x0 = 2, 2
    hole_slice = (slice(hole_y0, hole_y0 + 5), slice(hole_x0, hole_x0 + 5))
    sam2_prob[hole_slice] = 0.98
    near_adv[hole_slice] = -0.06
    bg_res[hole_slice] = 0.02
    near_res[hole_slice] = 0.0

    pin_y, pin_x = height // 2, width // 2
    sam2_prob[pin_y, pin_x] = 0.96
    near_adv[pin_y, pin_x] = -0.06
    bg_res[pin_y, pin_x] = 0.01
    near_res[pin_y, pin_x] = 0.0

    spike_y, spike_x = 1, width - 2
    sam2_prob[spike_y, spike_x] = 0.0
    near_adv[spike_y, spike_x] = 0.06
    bg_res[spike_y, spike_x] = 0.80
    near_res[spike_y, spike_x] = 0.95

    table_slice = (slice(height - 5, height - 1), slice(width - 5, width - 1))
    sam2_prob[table_slice] = 0.95
    support[table_slice] = 0.95

    fused = prune_sam2_mask_with_4d_physics(
        sam2_prob=sam2_prob,
        near_cost_advantage=near_adv,
        bg_refocus_residual=bg_res,
        near_residual=near_res,
        support_plane_suppression=support,
    )
    assert fused.shape == (height, width)
    assert fused.dtype == np.float32
    assert bool(np.isfinite(fused).all())
    assert float(fused.min()) >= 0.0
    assert float(fused.max()) <= 1.0

    assert float(fused[hole_slice].mean()) <= 0.02
    assert float(fused[pin_y, pin_x]) >= 0.90
    assert float(fused[spike_y, spike_x]) <= 0.02
    assert float(fused[table_slice].mean()) <= 0.02


@given(
    height=st.integers(min_value=20, max_value=44),
    width=st.integers(min_value=20, max_value=44),
    core_disp=st.floats(min_value=1.0, max_value=4.0, allow_nan=False, allow_infinity=False),
    bg_disp=st.floats(min_value=-2.0, max_value=-0.2, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=25, deadline=None)
def test_hypothesis_expand_foreground_disparity_fills_all_foreground_and_preserves_bg(
    height: int,
    width: int,
    core_disp: float,
    bg_disp: float,
) -> None:
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, height, dtype=np.float32),
        np.linspace(0.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )
    fg_core = (yy >= 0.45) & (yy <= 0.80) & (xx >= 0.30) & (xx <= 0.70)
    fg_top_ext = (yy >= 0.15) & (yy < 0.45) & (xx >= 0.35) & (xx <= 0.65)
    fg_all = fg_core | fg_top_ext

    soft_mask = np.where(fg_all, np.float32(1.0), np.float32(0.0)).astype(np.float32)
    disparity = np.full((height, width), np.float32(bg_disp), dtype=np.float32)
    disparity[fg_core] = np.float32(core_disp)
    disparity[fg_top_ext] = np.float32(bg_disp)

    confidence = np.full((height, width), np.float32(0.02), dtype=np.float32)
    confidence[fg_core] = np.float32(0.90)

    expanded = expand_foreground_disparity(
        disparity_full=disparity,
        confidence_full=confidence,
        soft_mask=soft_mask,
        bg_disparity=bg_disp,
    )
    assert expanded.shape == (height, width)
    assert expanded.dtype == np.float32
    assert bool(np.isfinite(expanded).all())

    assert np.allclose(expanded[fg_top_ext], core_disp, atol=1e-5)
    assert np.array_equal(expanded[~fg_all], disparity[~fg_all])


def test_profiles_include_sam2_tiers_and_preserve_manifest_columns() -> None:
    p8 = resolve_hardware_profile("8g", cuda_available=True, total_vram_gib=8.0)
    p12 = resolve_hardware_profile("12g", cuda_available=True, total_vram_gib=12.0)
    p48 = resolve_hardware_profile("48g", cuda_available=True, total_vram_gib=48.0)
    pcpu = resolve_hardware_profile("auto", cuda_available=False, total_vram_gib=0.0)

    assert p8.sam2_model_id == SAM2_MODEL_ID_8G
    assert p12.sam2_model_id == SAM2_MODEL_ID_12G
    assert p48.sam2_model_id == SAM2_MODEL_ID_48G
    assert pcpu.sam2_model_id == SAM2_MODEL_ID_CPU
    assert MANIFEST_COLUMNS == (
        "scene_name",
        "view_count",
        "resolution",
        "mask_mode",
        "effective_profile",
        "foreground_ratio",
        "cross_view_consistency",
        "anomaly",
    )


def test_sam2_adapter_raises_waiting_external_when_weights_unreachable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def _fail_load(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("network unreachable")

    monkeypatch.setattr("adapters.sam2_model.Sam2Processor.from_pretrained", _fail_load)
    monkeypatch.setattr("adapters.sam2_model.Sam2Model.from_pretrained", _fail_load)

    adapter = Sam2SegmenterAdapter(
        model_id="facebook/sam2.1-hiera-tiny",
        device=torch.device("cpu"),
        local_cache_dir=tmp_path / "missing_cache",
    )
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    with pytest.raises(NotImplementedError, match="等待接入：SAM2 开源权重"):
        adapter.predict_mask_probability(img, point_coords=[(8.0, 8.0)], point_labels=[1])


def test_public_dataset_epfl_rejects_unknown_scene(tmp_path: Path) -> None:
    with pytest.raises(InputValidationError, match="未知的 EPFL 公开光场样本名"):
        download_epfl_scene("epfl_nonexistent_scene", input_root=tmp_path)


def test_old_vs_new_real_sample_segmentation_comparison() -> None:
    input_root = Path("input")
    required_scenes = (
        "stanford_amethyst",
        "stanford_eucalyptus_flowers",
        "epfl_black_fence",
        "epfl_spear_fence_1",
    )
    if not all((input_root / name).is_dir() for name in required_scenes):
        pytest.skip("本地未放置公开对比样本目录，跳过真样本新旧对比测试")

    profile, _ = detect_hardware_profile("auto")
    device = torch.device(profile.device_type)
    reader = FileSystemSceneReader(input_root)
    depth_est = DepthAnythingV2Adapter.from_profile(profile)
    sam2 = Sam2SegmenterAdapter.from_profile(profile)

    try:
        for scene in required_scenes:
            center_rgb = reader.read_view(scene, ViewCoord(CENTER_INDEX, CENTER_INDEX))
            mono = depth_est.predict_closeness(center_rgb)
            depth_est.release()

            sampled = {c: reader.read_view(scene, c) for c in sample_angular_coords()}
            disp = estimate_light_field_disparity(
                center_rgb_u8=center_rgb,
                sampled_views_u8=sampled,
                mono_closeness=mono,
                device=device,
                work_max_side=profile.work_max_side,
                disparity_chunk_size=profile.disparity_chunk_size,
            )

            base_close, _ = _compute_base_closeness(disp.disparity_full, mono)
            old_thresh, _, _ = _otsu_threshold(base_close)
            old_fg = base_close >= old_thresh

            new_seg = segment_center_occlusion(
                center_rgb_u8=center_rgb,
                disparity_full=disp.disparity_full,
                mono_closeness=mono,
                device=device,
                confidence_full=disp.confidence_full,
                bg_disparity=disp.bg_disparity,
                bg_refocus_residual=disp.bg_refocus_residual_full,
                near_residual=disp.near_residual_full,
                near_cost_advantage=disp.near_cost_advantage_full,
                support_plane_suppression=disp.support_plane_suppression_full,
                sam2_segmenter=sam2,
            )
            sam2.release()
            new_fg = new_seg.binary_mask_u8 > 0

            assert new_seg.center_foreground_depth_score > new_seg.center_background_depth_score
            assert new_seg.center_foreground_disparity > new_seg.center_background_disparity

            if scene == "stanford_amethyst":
                h, w = center_rgb.shape[:2]
                table_corners = np.zeros((h, w), dtype=np.bool_)
                table_corners[int(0.84 * h) :, : int(0.14 * w)] = True
                table_corners[int(0.84 * h) :, int(0.86 * w) :] = True
                old_table_fp = float(old_fg[table_corners].mean())
                new_table_fp = float(new_fg[table_corners].mean())
                assert old_table_fp > 0.70
                assert new_table_fp < 0.05

                top_crystal = (center_rgb[:, :, 0] > 40) & (
                    np.arange(h)[:, None] < int(0.12 * h)
                )
                assert float(new_fg[top_crystal].mean()) > float(old_fg[top_crystal].mean()) + 0.15

            elif scene == "stanford_eucalyptus_flowers":
                h, w = center_rgb.shape[:2]
                table_band = np.zeros((h, w), dtype=np.bool_)
                table_band[int(0.82 * h) :, : int(0.32 * w)] = True
                table_band[int(0.82 * h) :, int(0.82 * w) :] = True
                old_table_fp = float(old_fg[table_band].mean())
                new_table_fp = float(new_fg[table_band].mean())
                assert old_table_fp > 0.75
                assert new_table_fp < 0.05

                upper_green = (
                    (np.arange(h)[:, None] >= int(0.05 * h))
                    & (np.arange(h)[:, None] <= int(0.28 * h))
                    & (np.arange(w)[None, :] >= int(0.22 * w))
                    & (np.arange(w)[None, :] <= int(0.72 * w))
                    & (center_rgb[:, :, 1].astype(np.int16) > 55)
                )
                assert float(new_fg[upper_green].mean()) > float(old_fg[upper_green].mean()) + 0.35

            elif scene == "epfl_black_fence":
                h, w = center_rgb.shape[:2]
                ground_roi = np.zeros((h, w), dtype=np.bool_)
                ground_roi[int(0.82 * h) :, : int(0.40 * w)] = True
                assert float(new_fg[ground_roi].mean()) < 0.05
                assert float(new_fg[ground_roi].mean()) < float(old_fg[ground_roi].mean()) - 0.50

                sky_bldg_roi = np.zeros((h, w), dtype=np.bool_)
                sky_bldg_roi[: int(0.18 * h), :] = True
                assert float(new_fg[sky_bldg_roi].mean()) < 0.02

            elif scene == "epfl_spear_fence_1":
                h, w = center_rgb.shape[:2]
                sky_top_hole = np.zeros((h, w), dtype=np.bool_)
                sky_top_hole[int(0.05 * h) : int(0.18 * h), int(0.82 * w) : int(0.92 * w)] = True
                sky_mid_hole = np.zeros((h, w), dtype=np.bool_)
                sky_mid_hole[int(0.20 * h) : int(0.30 * h), int(0.52 * w) : int(0.62 * w)] = True
                assert float(new_fg[sky_top_hole].mean()) < 0.02
                assert float(new_fg[sky_mid_hole].mean()) < 0.02
                assert 0.25 <= new_seg.foreground_ratio <= 0.55
    finally:
        sam2.release()
        depth_est.release()
