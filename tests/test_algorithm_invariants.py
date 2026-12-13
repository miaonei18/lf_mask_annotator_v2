from __future__ import annotations

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from core.disparity import estimate_light_field_disparity, sample_angular_coords
from core.grid import (
    CENTER_INDEX,
    GRID_SIZE,
    InputValidationError,
    ViewCoord,
    expected_view_filenames,
    validate_scene_filenames,
)
from core.propagation import propagate_mask_to_view, soft_to_uint8
from core.segmentation import segment_center_occlusion
from core.types import Float32Array, UInt8Image

BoolMask = NDArray[np.bool_]


def _render_synthetic_occlusion_lf(
    height: int,
    width: int,
    fg_disp: float,
    bg_disp: float,
    sign_u: int,
    sign_v: int,
) -> tuple[dict[ViewCoord, UInt8Image], dict[ViewCoord, BoolMask], Float32Array]:
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )

    def _bg_color(y: Float32Array, x: Float32Array) -> Float32Array:
        r = 80.0 + 40.0 * np.sin(0.35 * x + 0.15 * y)
        g = 100.0 + 40.0 * np.cos(0.30 * y - 0.20 * x)
        b = 120.0 + 35.0 * np.sin(0.25 * (x + y))
        return np.stack([r, g, b], axis=-1).astype(np.float32)

    def _fg_color(y: Float32Array, x: Float32Array) -> Float32Array:
        r = 200.0 + 35.0 * np.sin(0.55 * x - 0.25 * y)
        g = 90.0 + 35.0 * np.cos(0.45 * x + 0.50 * y)
        b = 60.0 + 30.0 * np.sin(0.60 * y)
        return np.stack([r, g, b], axis=-1).astype(np.float32)

    center_y0, center_y1 = height // 4, (3 * height) // 4
    center_x0, center_x1 = width // 4, (3 * width) // 4

    views: dict[ViewCoord, UInt8Image] = {}
    gt_masks: dict[ViewCoord, BoolMask] = {}

    needed = list(sample_angular_coords()) + [ViewCoord(CENTER_INDEX, CENTER_INDEX)]
    for coord in needed:
        bg_src_y = (yy - float(coord.du * sign_u) * bg_disp).astype(np.float32)
        bg_src_x = (xx - float(coord.dv * sign_v) * bg_disp).astype(np.float32)
        img = _bg_color(bg_src_y, bg_src_x)

        fg_src_y = (yy - float(coord.du * sign_u) * fg_disp).astype(np.float32)
        fg_src_x = (xx - float(coord.dv * sign_v) * fg_disp).astype(np.float32)
        fg_mask: BoolMask = (
            (fg_src_y >= center_y0)
            & (fg_src_y < center_y1)
            & (fg_src_x >= center_x0)
            & (fg_src_x < center_x1)
        )
        fg_rgb = _fg_color(fg_src_y, fg_src_x)
        img[fg_mask] = fg_rgb[fg_mask]

        views[coord] = np.clip(img, 0.0, 255.0).astype(np.uint8)
        gt_masks[coord] = fg_mask

    mono_closeness = np.where(gt_masks[ViewCoord(CENTER_INDEX, CENTER_INDEX)], 0.9, 0.1).astype(
        np.float32
    )
    return views, gt_masks, mono_closeness


def _iou(mask_a: BoolMask, mask_b: BoolMask) -> float:
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum()) / float(union)


@pytest.mark.parametrize(
    ("true_sign_u", "true_sign_v"),
    [(1, 1), (1, -1), (-1, 1), (-1, -1)],
)
def test_disparity_sign_detection_and_propagation_accuracy(
    true_sign_u: int,
    true_sign_v: int,
) -> None:
    views, gt_masks, mono_closeness = _render_synthetic_occlusion_lf(
        height=64,
        width=64,
        fg_disp=1.5,
        bg_disp=-0.5,
        sign_u=true_sign_u,
        sign_v=true_sign_v,
    )
    center = ViewCoord(CENTER_INDEX, CENTER_INDEX)
    sampled = {k: v for k, v in views.items() if k != center}
    device = torch.device("cpu")

    disp = estimate_light_field_disparity(
        center_rgb_u8=views[center],
        sampled_views_u8=sampled,
        mono_closeness=mono_closeness,
        device=device,
    )
    assert disp.sign_u == true_sign_u
    assert disp.sign_v == true_sign_v

    seg = segment_center_occlusion(
        center_rgb_u8=views[center],
        disparity_full=disp.disparity_full,
        mono_closeness=mono_closeness,
        device=device,
    )
    assert seg.center_foreground_disparity > seg.center_background_disparity + 0.8
    assert _iou(seg.binary_mask_u8 > 0, gt_masks[center]) > 0.90

    check_coords = [
        ViewCoord(CENTER_INDEX, 2),
        ViewCoord(CENTER_INDEX, 12),
        ViewCoord(2, CENTER_INDEX),
        ViewCoord(12, CENTER_INDEX),
        ViewCoord(4, 10),
    ]
    for coord in check_coords:
        _, bin_uv = propagate_mask_to_view(
            center_soft_mask=seg.soft_mask,
            propagation_disparity=seg.propagation_disparity,
            closeness_norm=seg.closeness_norm,
            coord=coord,
            sign_u=disp.sign_u,
            sign_v=disp.sign_v,
            aspect_uv=disp.aspect_uv,
            device=device,
            target_rgb_u8=views[coord],
        )
        assert _iou(bin_uv > 0, gt_masks[coord]) > 0.80


@settings(max_examples=25, deadline=None)
@given(
    height=st.integers(min_value=24, max_value=44),
    width=st.integers(min_value=24, max_value=44),
    u=st.integers(min_value=0, max_value=GRID_SIZE - 1),
    v=st.integers(min_value=0, max_value=GRID_SIZE - 1),
    sign_u=st.sampled_from([-1, 1]),
    sign_v=st.sampled_from([-1, 1]),
    disp_val=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_hypothesis_propagation_shape_dtype_and_value_invariants(
    height: int,
    width: int,
    u: int,
    v: int,
    sign_u: int,
    sign_v: int,
    disp_val: float,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    soft_center = rng.uniform(0.0, 1.0, size=(height, width)).astype(np.float32)
    disp = np.full((height, width), disp_val, dtype=np.float32)
    close = soft_center.copy()

    soft_out, bin_out = propagate_mask_to_view(
        center_soft_mask=soft_center,
        propagation_disparity=disp,
        closeness_norm=close,
        coord=ViewCoord(u=u, v=v),
        sign_u=sign_u,
        sign_v=sign_v,
        aspect_uv=1.0,
        device=torch.device("cpu"),
    )
    soft_u8 = soft_to_uint8(soft_out)

    assert soft_out.shape == (height, width)
    assert bin_out.shape == (height, width)
    assert soft_u8.shape == (height, width)
    assert soft_out.dtype == np.float32
    assert bin_out.dtype == np.uint8
    assert soft_u8.dtype == np.uint8
    assert bool(np.isfinite(soft_out).all())
    assert float(soft_out.min()) >= 0.0
    assert float(soft_out.max()) <= 1.0
    assert set(np.unique(bin_out).tolist()) <= {0, 255}
    assert int(soft_u8.min()) >= 0
    assert int(soft_u8.max()) <= 255


@settings(max_examples=20, deadline=None)
@given(
    u=st.integers(min_value=0, max_value=GRID_SIZE - 1),
    v=st.integers(min_value=0, max_value=GRID_SIZE - 1),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_hypothesis_zero_disparity_produces_zero_displacement(u: int, v: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    soft_center = rng.uniform(0.0, 1.0, size=(32, 32)).astype(np.float32)
    zeros = np.zeros((32, 32), dtype=np.float32)

    soft_out, bin_out = propagate_mask_to_view(
        center_soft_mask=soft_center,
        propagation_disparity=zeros,
        closeness_norm=soft_center,
        coord=ViewCoord(u=u, v=v),
        sign_u=1,
        sign_v=1,
        aspect_uv=1.0,
        device=torch.device("cpu"),
    )
    expected_bin = np.where(soft_center >= 0.5, np.uint8(255), np.uint8(0)).astype(np.uint8)
    assert np.allclose(soft_out, soft_center, atol=1e-6)
    assert np.array_equal(bin_out, expected_bin)


@settings(max_examples=25, deadline=None)
@given(
    d1=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    delta=st.floats(min_value=0.35, max_value=1.5, allow_nan=False, allow_infinity=False),
    sign_v=st.sampled_from([-1, 1]),
    box_x=st.integers(min_value=18, max_value=30),
    box_y=st.integers(min_value=18, max_value=30),
)
def test_hypothesis_adjacent_view_displacement_is_monotonic_in_disparity(
    d1: float,
    delta: float,
    sign_v: int,
    box_x: int,
    box_y: int,
) -> None:
    d2 = d1 + delta
    height, width = 64, 64
    soft_center = np.zeros((height, width), dtype=np.float32)
    soft_center[box_y : box_y + 14, box_x : box_x + 14] = 1.0

    xs = np.arange(width, dtype=np.float32)[None, :]
    cx_center = float((soft_center * xs).sum() / soft_center.sum())

    def _centroid_for_disp(d_fg: float) -> float:
        disp = np.where(soft_center > 0.5, d_fg, 0.0).astype(np.float32)
        soft_adj, _ = propagate_mask_to_view(
            center_soft_mask=soft_center,
            propagation_disparity=disp,
            closeness_norm=soft_center,
            coord=ViewCoord(u=CENTER_INDEX, v=CENTER_INDEX + 1),
            sign_u=1,
            sign_v=sign_v,
            aspect_uv=1.0,
            device=torch.device("cpu"),
        )
        return float((soft_adj * xs).sum() / soft_adj.sum())

    shift_1 = float(sign_v) * (_centroid_for_disp(d1) - cx_center)
    shift_2 = float(sign_v) * (_centroid_for_disp(d2) - cx_center)

    assert shift_2 > shift_1 + 0.2
    assert abs(shift_1 - d1) < 0.35
    assert abs(shift_2 - d2) < 0.35


@settings(max_examples=25, deadline=None)
@given(
    missing_indices=st.lists(
        st.integers(min_value=0, max_value=GRID_SIZE * GRID_SIZE - 1),
        min_size=1,
        max_size=20,
        unique=True,
    )
)
def test_hypothesis_225_view_conservation_rejects_any_missing_subset(
    missing_indices: list[int],
) -> None:
    all_names = sorted(expected_view_filenames())
    missing_set = {all_names[idx] for idx in missing_indices}
    remaining = [name for name in all_names if name not in missing_set]

    with pytest.raises(InputValidationError) as exc_info:
        validate_scene_filenames("random_scene", remaining)
    assert "缺少" in str(exc_info.value)
