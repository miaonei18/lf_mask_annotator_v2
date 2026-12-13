from __future__ import annotations

import time

import numpy as np
import torch

from core.disparity import estimate_light_field_disparity, sample_angular_coords
from core.grid import CENTER_INDEX, GRID_SIZE, InputValidationError, ViewCoord, expected_view_coords
from core.propagation import compute_shifted_iou, propagate_mask_to_view, soft_to_uint8
from core.segmentation import segment_center_occlusion
from core.types import (
    DepthEstimator,
    LightFieldSceneReader,
    MaskMode,
    MaskWriter,
    ProfileName,
    SceneRunResult,
    UInt8Image,
)


def select_device(profile: ProfileName) -> torch.device:
    if profile != "auto":
        raise InputValidationError(
            f"当前 F1 仅支持 --profile auto，收到不支持的参数：{profile}。"
        )
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def run_scene(
    scene_name: str,
    reader: LightFieldSceneReader,
    writer: MaskWriter,
    depth_estimator: DepthEstimator,
    mask_mode: MaskMode,
    profile: ProfileName = "auto",
) -> SceneRunResult:
    device = select_device(profile)
    start_time = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    meta = reader.inspect_scene(scene_name)
    center_coord = ViewCoord(u=CENTER_INDEX, v=CENTER_INDEX)
    center_rgb = reader.read_view(scene_name, center_coord)
    mono_closeness = depth_estimator.predict_closeness(center_rgb)

    sampled_views: dict[ViewCoord, UInt8Image] = {
        coord: reader.read_view(scene_name, coord) for coord in sample_angular_coords()
    }
    disp_result = estimate_light_field_disparity(
        center_rgb_u8=center_rgb,
        sampled_views_u8=sampled_views,
        mono_closeness=mono_closeness,
        device=device,
    )

    seg_result = segment_center_occlusion(
        center_rgb_u8=center_rgb,
        disparity_full=disp_result.disparity_full,
        mono_closeness=mono_closeness,
        device=device,
    )

    writer.prepare_scene(scene_name, mask_mode)

    row_binaries: dict[int, UInt8Image] = {}
    col_binaries: dict[int, UInt8Image] = {}

    for coord in expected_view_coords():
        if coord == center_coord:
            soft_uv = seg_result.soft_mask
            binary_uv = seg_result.binary_mask_u8
        else:
            target_rgb = (
                sampled_views[coord]
                if coord in sampled_views
                else reader.read_view(scene_name, coord)
            )
            soft_uv, binary_uv = propagate_mask_to_view(
                center_soft_mask=seg_result.soft_mask,
                propagation_disparity=seg_result.propagation_disparity,
                closeness_norm=seg_result.closeness_norm,
                coord=coord,
                sign_u=disp_result.sign_u,
                sign_v=disp_result.sign_v,
                aspect_uv=disp_result.aspect_uv,
                device=device,
                target_rgb_u8=target_rgb,
            )

        if mask_mode in ("binary", "both"):
            writer.write_mask(scene_name, coord, "binary", binary_uv)
        if mask_mode in ("soft", "both"):
            writer.write_mask(scene_name, coord, "soft", soft_to_uint8(soft_uv))

        if coord.u == CENTER_INDEX:
            row_binaries[coord.v] = binary_uv
        if coord.v == CENTER_INDEX:
            col_binaries[coord.u] = binary_uv

    fg_disp = seg_result.center_foreground_disparity
    expected_dx = float(disp_result.sign_v) * fg_disp
    expected_dy = float(disp_result.sign_u) * disp_result.aspect_uv * fg_disp

    ious: list[float] = []
    for v in range(GRID_SIZE - 1):
        ious.append(compute_shifted_iou(row_binaries[v], row_binaries[v + 1], 0.0, expected_dx))
    for u in range(GRID_SIZE - 1):
        ious.append(compute_shifted_iou(col_binaries[u], col_binaries[u + 1], expected_dy, 0.0))
    consistency = float(np.mean(ious)) if ious else 1.0

    elapsed = time.perf_counter() - start_time
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    result = SceneRunResult(
        scene_name=scene_name,
        view_count=meta.view_count,
        width=meta.width,
        height=meta.height,
        mask_mode=mask_mode,
        effective_profile=profile,
        device=device.type,
        disparity_sign_u=disp_result.sign_u,
        disparity_sign_v=disp_result.sign_v,
        aspect_uv=disp_result.aspect_uv,
        foreground_ratio=seg_result.foreground_ratio,
        cross_view_consistency=consistency,
        center_foreground_disparity=seg_result.center_foreground_disparity,
        center_background_disparity=seg_result.center_background_disparity,
        center_foreground_depth_score=seg_result.center_foreground_depth_score,
        center_background_depth_score=seg_result.center_background_depth_score,
        elapsed_seconds=elapsed,
        peak_vram_mb=peak_vram_mb,
    )
    writer.write_meta(scene_name, result)
    return result


def run_batch(
    reader: LightFieldSceneReader,
    writer: MaskWriter,
    depth_estimator: DepthEstimator,
    mask_mode: MaskMode = "both",
    profile: ProfileName = "auto",
) -> list[SceneRunResult]:
    scenes = reader.list_scenes()
    if not scenes:
        raise InputValidationError(
            "输入目录下未找到任何光场场景子目录。请将 15×15 PNG 阵列放入 input/<场景名>/ 后重试。"
        )
    for scene_name in scenes:
        reader.inspect_scene(scene_name)
    return [
        run_scene(
            scene_name=scene_name,
            reader=reader,
            writer=writer,
            depth_estimator=depth_estimator,
            mask_mode=mask_mode,
            profile=profile,
        )
        for scene_name in scenes
    ]
