from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import ndimage

from adapters.depth_model import DepthAnythingV2Adapter
from adapters.filesystem import FileSystemSceneReader
from adapters.hardware import detect_hardware_profile
from adapters.sam2_model import Sam2SegmenterAdapter
from core.disparity import estimate_light_field_disparity, sample_angular_coords
from core.grid import CENTER_INDEX, ViewCoord
from core.segmentation import (
    extract_sam2_prompts,
    segment_center_occlusion,
)
from core.types import Float32Array, UInt8Image


def _shift_image_subpixel(img: np.ndarray, dy: float, dx: float) -> np.ndarray:
    t = torch.from_numpy(img.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    h, w = int(img.shape[0]), int(img.shape[1])
    ys = torch.linspace(-1.0, 1.0, h, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, w, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack(
        [
            gx - dx * (2.0 / float(max(w - 1, 1))),
            gy - dy * (2.0 / float(max(h - 1, 1))),
        ],
        dim=-1,
    ).unsqueeze(0)
    warped = torch.nn.functional.grid_sample(
        t,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return np.clip(np.rint(warped[0].permute(1, 2, 0).numpy()), 0.0, 255.0).astype(np.uint8)


def _render_multilayer_lf(
    height: int,
    width: int,
    bg_rgb: UInt8Image,
    layers: list[tuple[np.ndarray, UInt8Image, float]],
    sign_u: int = -1,
    sign_v: int = -1,
) -> tuple[UInt8Image, dict[ViewCoord, UInt8Image]]:
    sorted_layers = sorted(layers, key=lambda item: item[2])

    def render_view(du: int, dv: int) -> UInt8Image:
        canvas = bg_rgb.copy()
        for mask_bool, layer_rgb, disp in sorted_layers:
            dx = float(sign_v * dv) * disp
            dy = float(sign_u * du) * disp
            shifted_rgb = _shift_image_subpixel(layer_rgb, dy=dy, dx=dx)
            mask_3 = np.repeat(mask_bool[:, :, None].astype(np.float32) * 255.0, 3, axis=2)
            shifted_m = _shift_image_subpixel(mask_3, dy=dy, dx=dx)[:, :, 0] >= 128
            canvas[shifted_m] = shifted_rgb[shifted_m]
        return canvas

    center = render_view(0, 0)
    sampled = {c: render_view(c.du, c.dv) for c in sample_angular_coords()}
    return center, sampled


class _SolidBlobSam2Stub:
    def __init__(self, blob_mask: np.ndarray) -> None:
        self._prob = np.where(blob_mask, np.float32(0.95), np.float32(0.02)).astype(np.float32)

    def predict_mask_probability(
        self,
        image_rgb: UInt8Image,
        point_coords: Sequence[tuple[float, float]],
        point_labels: Sequence[int],
        box_xyxy: tuple[float, float, float, float] | None = None,
    ) -> Float32Array:
        return self._prob.copy()

    def predict_mask_candidates(
        self,
        image_rgb: UInt8Image,
        point_coords: Sequence[tuple[float, float]],
        point_labels: Sequence[int],
        box_xyxy: tuple[float, float, float, float] | None = None,
    ) -> list[tuple[Float32Array, float]]:
        return [(self._prob.copy(), 0.90)]


def test_repro_small_disparity_adaptive_fine_sweep_resolves_subpixel_bars() -> None:
    height, width = 96, 128
    rng = np.random.default_rng(7)
    yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    bg_rgb = np.stack(
        [
            ((xx * 7 + yy * 5) % 180 + 40).astype(np.uint8),
            ((xx * 3 + yy * 11) % 180 + 40).astype(np.uint8),
            rng.integers(60, 210, size=(height, width), dtype=np.uint8),
        ],
        axis=-1,
    )

    receding_mask = (yy >= 16) & (yy < 44) & (xx >= 14) & (xx < 46)
    receding_rgb = np.stack(
        [
            ((xx * 13 + yy * 7) % 80 + 20).astype(np.uint8),
            ((xx * 5 + yy * 17) % 80 + 25).astype(np.uint8),
            ((xx * 11 + yy * 3) % 80 + 30).astype(np.uint8),
        ],
        axis=-1,
    )
    near_mask = (yy >= 48) & (yy < 84) & (xx >= 70) & (xx < 112)
    near_rgb = np.stack(
        [
            ((xx * 19 + yy * 9) % 120 + 100).astype(np.uint8),
            ((xx * 7 + yy * 13) % 120 + 60).astype(np.uint8),
            ((xx * 11 + yy * 5) % 120 + 40).astype(np.uint8),
        ],
        axis=-1,
    )

    center, sampled = _render_multilayer_lf(
        height,
        width,
        bg_rgb,
        [
            (receding_mask, receding_rgb, 0.18),
            (near_mask, near_rgb, 0.36),
        ],
        sign_u=-1,
        sign_v=-1,
    )
    mono = np.full((height, width), 0.08, dtype=np.float32)
    mono[receding_mask] = 0.28
    mono[near_mask] = 0.92

    disp = estimate_light_field_disparity(
        center_rgb_u8=center,
        sampled_views_u8=sampled,
        mono_closeness=mono,
        device=torch.device("cpu"),
        work_max_side=128,
        disparity_chunk_size=8,
    )
    receding_est = float(np.median(disp.disparity_full[receding_mask]))
    near_est = float(np.median(disp.disparity_full[near_mask]))
    assert abs(disp.bg_disparity - 0.0) < 0.06
    assert abs(receding_est - 0.18) < 0.055
    assert abs(near_est - 0.36) < 0.06
    assert receding_est > disp.bg_disparity + 0.11


def test_repro_narrow_slit_pruning_opens_3px_slits_while_protecting_thick_dark_bar() -> None:
    height, width = 96, 160
    yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    bg_rgb = np.stack(
        [
            np.clip(215 + 15 * np.sin(yy / 4.0), 0, 255).astype(np.uint8),
            np.clip(185 + 15 * np.cos(xx / 5.0), 0, 255).astype(np.uint8),
            np.clip(145 + 15 * np.sin((xx + yy) / 6.0), 0, 255).astype(np.uint8),
        ],
        axis=-1,
    )

    thick_post = (yy >= 8) & (yy < 88) & (xx >= 10) & (xx < 40)
    slats = np.zeros((height, width), dtype=np.bool_)
    slits = np.zeros((height, width), dtype=np.bool_)
    for x0 in range(64, 148, 13):
        slats |= (yy >= 16) & (yy < 88) & (xx >= x0) & (xx < x0 + 10)
        slits |= (yy >= 16) & (yy < 88) & (xx >= x0 + 10) & (xx < x0 + 13)

    fg_mask = thick_post | slats
    dark_fg_rgb = np.full((height, width, 3), 16, dtype=np.uint8)
    center, sampled = _render_multilayer_lf(
        height,
        width,
        bg_rgb,
        [(fg_mask, dark_fg_rgb, 0.42)],
        sign_u=-1,
        sign_v=-1,
    )

    mono = np.full((height, width), 0.10, dtype=np.float32)
    mono[thick_post] = 0.55
    mono[slats | slits] = 0.85

    disp = estimate_light_field_disparity(
        center_rgb_u8=center,
        sampled_views_u8=sampled,
        mono_closeness=mono,
        device=torch.device("cpu"),
        work_max_side=128,
        disparity_chunk_size=8,
    )
    thick_interior = (yy >= 18) & (yy < 78) & (xx >= 17) & (xx < 33)
    assert float(np.median(disp.disparity_full[thick_interior])) > 0.28

    coarse_blob = thick_post | slats | slits
    seg = segment_center_occlusion(
        center_rgb_u8=center,
        disparity_full=disp.disparity_full,
        mono_closeness=mono,
        device=torch.device("cpu"),
        confidence_full=disp.confidence_full,
        bg_disparity=disp.bg_disparity,
        bg_refocus_residual=disp.bg_refocus_residual_full,
        near_residual=disp.near_residual_full,
        near_cost_advantage=disp.near_cost_advantage_full,
        support_plane_suppression=disp.support_plane_suppression_full,
        sam2_segmenter=_SolidBlobSam2Stub(coarse_blob),
    )
    fg_out = seg.binary_mask_u8 > 0
    assert float(fg_out[slits].mean()) < 0.25
    assert float(fg_out[slats].mean()) > 0.75
    assert float(fg_out[thick_interior].mean()) > 0.90


def test_repro_local_contrast_recalls_thin_pole_without_pulling_midground() -> None:
    height, width = 120, 160
    yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")

    suppressed = np.full((height, width), 0.05, dtype=np.float32)
    near_res = np.zeros((height, width), dtype=np.float32)
    bg_res = np.full((height, width), 0.02, dtype=np.float32)
    near_adv = np.full((height, width), -0.02, dtype=np.float32)
    support = np.zeros((height, width), dtype=np.float32)

    midground_house = (yy >= 60) & (yy < 115) & (xx >= 45) & (xx < 125)
    suppressed[midground_house] = 0.26

    near_main = (yy >= 70) & (yy < 115) & (xx >= 8) & (xx < 40)
    suppressed[near_main] = 0.94
    near_adv[near_main] = 0.04
    bg_res[near_main] = 0.40

    receding_bar = (yy >= 20) & (yy < 52) & (xx >= 10) & (xx < 26)
    suppressed[receding_bar] = 0.28
    near_adv[receding_bar] = 0.015
    bg_res[receding_bar] = 0.30

    thin_pole = (yy >= 10) & (yy < 58) & (xx >= 142) & (xx < 148)
    suppressed[thin_pole] = 0.34
    near_adv[thin_pole] = 0.02
    bg_res[thin_pole] = 0.35

    prompts = extract_sam2_prompts(
        suppressed_closeness=suppressed,
        near_residual=near_res,
        bg_refocus_residual=bg_res,
        near_cost_advantage=near_adv,
        support_plane_suppression=support,
    )
    pos_pts = [
        (int(round(x)), int(round(y)))
        for (x, y), lbl in zip(prompts.point_coords, prompts.point_labels, strict=True)
        if lbl == 1
    ]
    assert any(thin_pole[py, px] for px, py in pos_pts)
    assert any(receding_bar[py, px] for px, py in pos_pts)
    assert not any(midground_house[py, px] for px, py in pos_pts)


def test_repro_large_image_chunked_refocus_deterministic_and_vram_safe() -> None:
    input_root = Path("input")
    if not (input_root / "stanford_eucalyptus_flowers").is_dir():
        pytest.skip("本地未放置 stanford_eucalyptus_flowers 样本，跳过大图分块显存测试")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reader = FileSystemSceneReader(input_root)
    center = reader.read_view("stanford_eucalyptus_flowers", ViewCoord(CENTER_INDEX, CENTER_INDEX))
    sampled = {
        c: reader.read_view("stanford_eucalyptus_flowers", c) for c in sample_angular_coords()
    }
    yy = np.linspace(0.0, 1.0, center.shape[0], dtype=np.float32)[:, None]
    mono = np.broadcast_to(yy, center.shape[:2]).copy()

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    res_c4 = estimate_light_field_disparity(
        center_rgb_u8=center,
        sampled_views_u8=sampled,
        mono_closeness=mono,
        device=device,
        work_max_side=512,
        disparity_chunk_size=4,
    )
    peak_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )
    res_c16 = estimate_light_field_disparity(
        center_rgb_u8=center,
        sampled_views_u8=sampled,
        mono_closeness=mono,
        device=device,
        work_max_side=512,
        disparity_chunk_size=16,
    )
    assert res_c4.bg_refocus_residual_full.shape == center.shape[:2]
    assert bool(np.isfinite(res_c4.bg_refocus_residual_full).all())
    assert bool(np.isfinite(res_c4.near_cost_advantage_full).all())
    assert np.allclose(
        res_c4.bg_refocus_residual_full,
        res_c16.bg_refocus_residual_full,
        atol=1e-4,
    )
    assert np.allclose(
        res_c4.near_cost_advantage_full,
        res_c16.near_cost_advantage_full,
        atol=1e-4,
    )
    if device.type == "cuda":
        assert peak_mb < 2500.0


def test_repro_real_epfl_complex_occluder_bugfixes() -> None:
    input_root = Path("input")
    if not (
        (input_root / "epfl_black_fence").is_dir() and (input_root / "epfl_spear_fence_1").is_dir()
    ):
        pytest.skip("本地未放置 EPFL 公开复杂遮挡样本，跳过真样本复现测试")

    profile, _ = detect_hardware_profile("auto")
    device = torch.device(profile.device_type)
    reader = FileSystemSceneReader(input_root)
    depth_est = DepthAnythingV2Adapter.from_profile(profile)
    sam2 = Sam2SegmenterAdapter.from_profile(profile)

    try:
        rgb_bf = reader.read_view("epfl_black_fence", ViewCoord(CENTER_INDEX, CENTER_INDEX))
        mono_bf = depth_est.predict_closeness(rgb_bf)
        depth_est.release()
        sampled_bf = {c: reader.read_view("epfl_black_fence", c) for c in sample_angular_coords()}
        disp_bf = estimate_light_field_disparity(
            center_rgb_u8=rgb_bf,
            sampled_views_u8=sampled_bf,
            mono_closeness=mono_bf,
            device=device,
            work_max_side=profile.work_max_side,
            disparity_chunk_size=profile.disparity_chunk_size,
        )
        seg_bf = segment_center_occlusion(
            center_rgb_u8=rgb_bf,
            disparity_full=disp_bf.disparity_full,
            mono_closeness=mono_bf,
            device=device,
            confidence_full=disp_bf.confidence_full,
            bg_disparity=disp_bf.bg_disparity,
            bg_refocus_residual=disp_bf.bg_refocus_residual_full,
            near_residual=disp_bf.near_residual_full,
            near_cost_advantage=disp_bf.near_cost_advantage_full,
            support_plane_suppression=disp_bf.support_plane_suppression_full,
            sam2_segmenter=sam2,
        )
        sam2.release()
        fg_bf = seg_bf.binary_mask_u8 > 0
        gray_bf = rgb_bf.mean(axis=-1)
        h_bf, w_bf = rgb_bf.shape[:2]

        ul_posts = np.zeros((h_bf, w_bf), dtype=np.bool_)
        for px in (41, 82, 130, 188, 259):
            ul_posts[120:190, px - 4 : px + 4] = True
        ul_posts &= gray_bf < 35
        r_box = np.zeros((h_bf, w_bf), dtype=np.bool_)
        r_box[240:400, 380:620] = True
        r_slits = r_box & (gray_bf > 110)
        r_bars = r_box & (gray_bf < 35)
        ground_bf = np.zeros((h_bf, w_bf), dtype=np.bool_)
        ground_bf[int(0.82 * h_bf) :, : int(0.40 * w_bf)] = True

        assert float(fg_bf[ul_posts].mean()) >= 0.55
        assert float(fg_bf[r_slits].mean()) <= 0.12
        assert float(fg_bf[r_bars].mean()) >= 0.85
        assert float(fg_bf[ground_bf].mean()) <= 0.05
        glass_window = fg_bf[60:95, 318:344]
        assert float(glass_window.mean()) <= 0.05
        bf_lbl, bf_n = ndimage.label(fg_bf)
        bf_small = int((np.bincount(bf_lbl.ravel())[1:] < 64).sum()) if bf_n else 0
        assert bf_small <= 15

        rgb_sf = reader.read_view("epfl_spear_fence_1", ViewCoord(CENTER_INDEX, CENTER_INDEX))
        mono_sf = depth_est.predict_closeness(rgb_sf)
        depth_est.release()
        sampled_sf = {
            c: reader.read_view("epfl_spear_fence_1", c) for c in sample_angular_coords()
        }
        disp_sf = estimate_light_field_disparity(
            center_rgb_u8=rgb_sf,
            sampled_views_u8=sampled_sf,
            mono_closeness=mono_sf,
            device=device,
            work_max_side=profile.work_max_side,
            disparity_chunk_size=profile.disparity_chunk_size,
        )
        seg_sf = segment_center_occlusion(
            center_rgb_u8=rgb_sf,
            disparity_full=disp_sf.disparity_full,
            mono_closeness=mono_sf,
            device=device,
            confidence_full=disp_sf.confidence_full,
            bg_disparity=disp_sf.bg_disparity,
            bg_refocus_residual=disp_sf.bg_refocus_residual_full,
            near_residual=disp_sf.near_residual_full,
            near_cost_advantage=disp_sf.near_cost_advantage_full,
            support_plane_suppression=disp_sf.support_plane_suppression_full,
            sam2_segmenter=sam2,
        )
        sam2.release()
        fg_sf = seg_sf.binary_mask_u8 > 0
        gray_sf = rgb_sf.mean(axis=-1)
        h_sf, w_sf = rgb_sf.shape[:2]

        left_post = np.zeros((h_sf, w_sf), dtype=np.bool_)
        left_post[40:420, 10:105] = True
        mid_bar = np.zeros((h_sf, w_sf), dtype=np.bool_)
        mid_bar[30:410, 415:465] = True
        mid_bar &= gray_sf < 75
        pink_house = np.zeros((h_sf, w_sf), dtype=np.bool_)
        pink_house[220:320, 220:420] = True
        pink_house &= (
            rgb_sf[:, :, 0].astype(np.int16) - rgb_sf[:, :, 2].astype(np.int16) > 20
        ) & (rgb_sf[:, :, 0] > 110)
        car = np.zeros((h_sf, w_sf), dtype=np.bool_)
        car[350:425, 340:560] = True

        assert float(fg_sf[left_post].mean()) >= 0.90
        assert float(fg_sf[mid_bar].mean()) >= 0.50
        assert float(fg_sf[pink_house].mean()) <= 0.20
        assert float(fg_sf[car].mean()) <= 0.25
        sf_lbl, sf_n = ndimage.label(fg_sf)
        sf_small = int((np.bincount(sf_lbl.ravel())[1:] < 64).sum()) if sf_n else 0
        assert sf_small <= 15
    finally:
        sam2.release()
        depth_est.release()


@given(
    height=st.integers(min_value=32, max_value=64),
    width=st.integers(min_value=48, max_value=80),
    slit_width=st.integers(min_value=2, max_value=4),
    bar_luma=st.integers(min_value=5, max_value=35),
    slit_luma=st.integers(min_value=170, max_value=245),
)
@settings(max_examples=20, deadline=None)
def test_hypothesis_color_aware_slit_pruning_protects_uniform_bars(
    height: int,
    width: int,
    slit_width: int,
    bar_luma: int,
    slit_luma: int,
) -> None:
    rgb = np.full((height, width, 3), bar_luma, dtype=np.uint8)
    slit_x0 = width // 2
    slit_x1 = min(width - 2, slit_x0 + slit_width)
    slit_mask = np.zeros((height, width), dtype=np.bool_)
    slit_mask[2 : height - 2, slit_x0:slit_x1] = True
    rgb[slit_mask] = np.uint8(slit_luma)

    disparity_full = np.full((height, width), np.float32(0.45), dtype=np.float32)
    disparity_full[slit_mask] = np.float32(0.0)
    mono = np.full((height, width), np.float32(0.85), dtype=np.float32)
    mono[slit_mask] = np.float32(0.10)
    near_adv = np.zeros((height, width), dtype=np.float32)
    near_adv[slit_mask] = np.float32(-0.025)
    bg_res = np.full((height, width), np.float32(0.02), dtype=np.float32)
    bg_res[slit_mask] = np.float32(0.08)
    near_res = np.zeros((height, width), dtype=np.float32)
    support = np.zeros((height, width), dtype=np.float32)

    seg = segment_center_occlusion(
        center_rgb_u8=rgb,
        disparity_full=disparity_full,
        mono_closeness=mono,
        device=torch.device("cpu"),
        bg_disparity=0.0,
        bg_refocus_residual=bg_res,
        near_residual=near_res,
        near_cost_advantage=near_adv,
        support_plane_suppression=support,
        sam2_segmenter=_SolidBlobSam2Stub(np.ones((height, width), dtype=np.bool_)),
    )
    fused = seg.soft_mask
    assert fused.shape == (height, width)
    assert fused.dtype == np.float32
    assert bool(np.isfinite(fused).all())
    assert float(fused.min()) >= 0.0
    assert float(fused.max()) <= 1.0

    thick_bar = np.zeros((height, width), dtype=np.bool_)
    thick_bar[4 : height - 4, 2 : max(4, slit_x0 - 3)] = True
    assert float(fused[thick_bar].mean()) >= 0.90
    assert float(fused[slit_mask].mean()) <= 0.25


def test_repro_enclosed_bg_wall_and_glass_pruned_and_prompted() -> None:
    height, width = 128, 160
    yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")

    frame = (
        ((yy >= 20) & (yy < 30) & (xx >= 20) & (xx < 140))
        | ((yy >= 98) & (yy < 108) & (xx >= 20) & (xx < 140))
        | ((yy >= 20) & (yy < 108) & (xx >= 20) & (xx < 30))
        | ((yy >= 20) & (yy < 108) & (xx >= 130) & (xx < 140))
    )
    enclosed_wall = (yy >= 30) & (yy < 98) & (xx >= 30) & (xx < 130)

    rgb = np.full((height, width, 3), 205, dtype=np.uint8)
    rgb[enclosed_wall] = np.array([180, 185, 175], dtype=np.uint8)
    rgb[frame] = np.array([18, 18, 20], dtype=np.uint8)

    disparity_full = np.zeros((height, width), dtype=np.float32)
    disparity_full[frame] = 0.45
    mono = np.full((height, width), 0.12, dtype=np.float32)
    mono[frame] = 0.88
    near_adv = np.full((height, width), -0.02, dtype=np.float32)
    near_adv[frame] = 0.04
    near_adv[enclosed_wall] = -0.004
    bg_res = np.full((height, width), 0.04, dtype=np.float32)
    bg_res[frame] = 0.42
    bg_res[enclosed_wall] = 0.08
    near_res = np.zeros((height, width), dtype=np.float32)
    near_res[frame] = 0.50
    support = np.zeros((height, width), dtype=np.float32)

    prompts = extract_sam2_prompts(
        suppressed_closeness=mono,
        near_residual=near_res,
        bg_refocus_residual=bg_res,
        near_cost_advantage=near_adv,
        support_plane_suppression=support,
    )
    neg_pts = [
        (int(round(x)), int(round(y)))
        for (x, y), lbl in zip(prompts.point_coords, prompts.point_labels, strict=True)
        if lbl == 0
    ]
    assert any(enclosed_wall[py, px] for px, py in neg_pts)

    seg = segment_center_occlusion(
        center_rgb_u8=rgb,
        disparity_full=disparity_full,
        mono_closeness=mono,
        device=torch.device("cpu"),
        bg_disparity=0.0,
        bg_refocus_residual=bg_res,
        near_residual=near_res,
        near_cost_advantage=near_adv,
        support_plane_suppression=support,
        sam2_segmenter=_SolidBlobSam2Stub(frame | enclosed_wall),
    )
    fg_out = seg.binary_mask_u8 > 0
    assert float(fg_out[enclosed_wall].mean()) < 0.10
    assert float(fg_out[frame].mean()) > 0.85


def test_repro_no_scattered_speckles_or_tiny_holes_on_solid_object() -> None:
    height, width = 128, 128
    yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    solid_obj = ((yy - 64) ** 2 + (xx - 64) ** 2) <= (38**2)

    rgb = np.full((height, width, 3), 24, dtype=np.uint8)
    rgb[solid_obj] = np.array([150, 80, 95], dtype=np.uint8)

    disparity_full = np.zeros((height, width), dtype=np.float32)
    disparity_full[solid_obj] = 0.55
    mono = np.full((height, width), 0.10, dtype=np.float32)
    mono[solid_obj] = 0.88
    near_adv = np.full((height, width), -0.03, dtype=np.float32)
    near_adv[solid_obj] = 0.03
    bg_res = np.full((height, width), 0.03, dtype=np.float32)
    bg_res[solid_obj] = 0.35
    near_res = np.zeros((height, width), dtype=np.float32)
    near_res[solid_obj] = 0.45
    support = np.zeros((height, width), dtype=np.float32)

    for cy, cx in ((50, 52), (66, 74), (78, 56)):
        patch = (yy >= cy) & (yy < cy + 6) & (xx >= cx) & (xx < cx + 6)
        near_adv[patch] = -0.045
        bg_res[patch] = 0.03
    for cy, cx in ((10, 14), (108, 104)):
        spike = (yy >= cy) & (yy < cy + 5) & (xx >= cx) & (xx < cx + 5)
        near_res[spike] = 0.85
        near_adv[spike] = 0.05

    seg = segment_center_occlusion(
        center_rgb_u8=rgb,
        disparity_full=disparity_full,
        mono_closeness=mono,
        device=torch.device("cpu"),
        bg_disparity=0.0,
        bg_refocus_residual=bg_res,
        near_residual=near_res,
        near_cost_advantage=near_adv,
        support_plane_suppression=support,
        sam2_segmenter=_SolidBlobSam2Stub(solid_obj),
    )
    fg_out = seg.binary_mask_u8 > 0
    _, n_fg = ndimage.label(fg_out)
    bg_lbl, n_bg = ndimage.label(~fg_out)
    border_ids = set(
        np.unique(np.concatenate([bg_lbl[0, :], bg_lbl[-1, :], bg_lbl[:, 0], bg_lbl[:, -1]]))
    )
    internal_holes = sum(1 for cid in range(1, n_bg + 1) if cid not in border_ids)
    assert n_fg == 1
    assert internal_holes == 0
    assert float(fg_out[solid_obj].mean()) > 0.95
    assert float(fg_out[~solid_obj].mean()) < 0.02


class _PromptAwareWireSam2Stub:
    def __init__(self, wire_mask: np.ndarray) -> None:
        self._wire_mask = wire_mask

    def _predict(
        self,
        point_coords: Sequence[tuple[float, float]],
        point_labels: Sequence[int],
    ) -> Float32Array:
        h, w = self._wire_mask.shape
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        out = np.full((h, w), 0.02, dtype=np.float32)
        for (px, py), lbl in zip(point_coords, point_labels, strict=True):
            if int(lbl) == 1:
                near = ((xx - px) ** 2 + (yy - py) ** 2) <= (18**2)
                out = np.where(self._wire_mask & near, np.float32(0.95), out)
        return out

    def predict_mask_probability(
        self,
        image_rgb: UInt8Image,
        point_coords: Sequence[tuple[float, float]],
        point_labels: Sequence[int],
        box_xyxy: tuple[float, float, float, float] | None = None,
    ) -> Float32Array:
        return self._predict(point_coords, point_labels)

    def predict_mask_candidates(
        self,
        image_rgb: UInt8Image,
        point_coords: Sequence[tuple[float, float]],
        point_labels: Sequence[int],
        box_xyxy: tuple[float, float, float, float] | None = None,
    ) -> list[tuple[Float32Array, float]]:
        return [(self._predict(point_coords, point_labels), 0.90)]


def test_repro_thin_continuous_wire_endpoint_extension_prompting() -> None:
    height, width = 96, 160
    yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    wire_all = (yy >= 46) & (yy < 50) & (xx >= 20) & (xx < 140)
    wire_left = wire_all & (xx < 75)
    wire_right = wire_all & (xx >= 80)

    rgb = np.full((height, width, 3), 215, dtype=np.uint8)
    rgb[wire_all] = np.array([25, 25, 28], dtype=np.uint8)

    disparity_full = np.zeros((height, width), dtype=np.float32)
    disparity_full[wire_left] = 0.40
    disparity_full[wire_right] = 0.08
    mono = np.full((height, width), 0.10, dtype=np.float32)
    mono[wire_left] = 0.85
    mono[wire_right] = 0.14
    near_adv = np.full((height, width), -0.02, dtype=np.float32)
    near_adv[wire_left] = 0.03
    near_adv[wire_right] = 0.005
    bg_res = np.full((height, width), 0.02, dtype=np.float32)
    bg_res[wire_left] = 0.35
    bg_res[wire_right] = 0.10
    near_res = np.zeros((height, width), dtype=np.float32)
    support = np.zeros((height, width), dtype=np.float32)

    seg = segment_center_occlusion(
        center_rgb_u8=rgb,
        disparity_full=disparity_full,
        mono_closeness=mono,
        device=torch.device("cpu"),
        bg_disparity=0.0,
        bg_refocus_residual=bg_res,
        near_residual=near_res,
        near_cost_advantage=near_adv,
        support_plane_suppression=support,
        sam2_segmenter=_PromptAwareWireSam2Stub(wire_all),
    )
    fg_out = seg.binary_mask_u8 > 0
    assert float(fg_out[wire_left].mean()) > 0.75
    assert float(fg_out[wire_right].mean()) > 0.65
    assert float(fg_out[~wire_all].mean()) < 0.03
