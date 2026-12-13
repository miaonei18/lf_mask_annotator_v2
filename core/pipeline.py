from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from core.disparity import (
    DisparityEstimationResult,
    estimate_light_field_disparity,
    sample_angular_coords,
)
from core.grid import CENTER_INDEX, GRID_SIZE, InputValidationError, ViewCoord, expected_view_coords
from core.manifest import ManifestSummary, build_manifest_rows, format_manifest_csv
from core.preview import build_multiview_preview, preview_sample_coords, render_mask_overlay
from core.profiles import (
    HardwareProfile,
    compute_safe_view_batch_size,
    resolve_hardware_profile,
)
from core.propagation import compute_shifted_iou, propagate_masks_batch, soft_to_uint8
from core.segmentation import (
    CenterSegmentationResult,
    build_refined_center_segmentation,
    segment_center_occlusion,
)
from core.types import (
    DepthEstimator,
    Float32Array,
    LightFieldSceneReader,
    ManifestInspector,
    ManifestWriter,
    MaskMode,
    MaskPromptSegmenter,
    MaskReader,
    MaskWriter,
    PreviewArtifact,
    PreviewWriter,
    ProfileName,
    SceneMetadata,
    ScenePreviewResult,
    SceneRefineResult,
    SceneRunResult,
    UInt8Image,
)


def _release_adapter_cache(adapter: object | None, device: torch.device) -> None:
    if adapter is not None:
        release_fn = getattr(adapter, "release", None)
        if callable(release_fn):
            release_fn()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _propagate_and_write_scene(
    *,
    scene_name: str,
    meta: SceneMetadata,
    reader: LightFieldSceneReader,
    writer: MaskWriter,
    sampled_views: dict[ViewCoord, UInt8Image],
    disp_result: DisparityEstimationResult,
    seg_result: CenterSegmentationResult,
    mask_mode: MaskMode,
    resolved_profile: HardwareProfile,
    physical_vram_gib: float | None,
    device: torch.device,
    start_time: float,
    refined: bool,
) -> SceneRunResult:
    center_coord = ViewCoord(u=CENTER_INDEX, v=CENTER_INDEX)
    writer.prepare_scene(scene_name, mask_mode)

    row_binaries: dict[int, UInt8Image] = {}
    col_binaries: dict[int, UInt8Image] = {}

    all_coords = expected_view_coords()
    effective_batch_size = compute_safe_view_batch_size(
        resolved_profile,
        image_height=meta.height,
        image_width=meta.width,
        physical_vram_gib=physical_vram_gib,
    )

    for start in range(0, len(all_coords), effective_batch_size):
        chunk_coords = all_coords[start : start + effective_batch_size]
        non_center_coords = [coord for coord in chunk_coords if coord != center_coord]
        propagated_map: dict[ViewCoord, tuple[Float32Array, UInt8Image]] = {}
        if non_center_coords:
            target_rgbs: list[UInt8Image | None] = [
                sampled_views[coord]
                if coord in sampled_views
                else reader.read_view(scene_name, coord)
                for coord in non_center_coords
            ]
            propagated_list = propagate_masks_batch(
                center_soft_mask=seg_result.soft_mask,
                propagation_disparity=seg_result.propagation_disparity,
                closeness_norm=seg_result.closeness_norm,
                coords=non_center_coords,
                sign_u=disp_result.sign_u,
                sign_v=disp_result.sign_v,
                aspect_uv=disp_result.aspect_uv,
                device=device,
                target_rgbs_u8=target_rgbs,
            )
            propagated_map = dict(zip(non_center_coords, propagated_list, strict=True))

        for coord in chunk_coords:
            if coord == center_coord:
                soft_uv = seg_result.soft_mask
                binary_uv = seg_result.binary_mask_u8
            else:
                soft_uv, binary_uv = propagated_map[coord]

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
        ious.append(
            compute_shifted_iou(row_binaries[v], row_binaries[v + 1], 0.0, expected_dx)
        )
    for u in range(GRID_SIZE - 1):
        ious.append(
            compute_shifted_iou(col_binaries[u], col_binaries[u + 1], expected_dy, 0.0)
        )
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
        requested_profile=resolved_profile.requested_profile,
        effective_profile=resolved_profile.effective_profile,
        device=resolved_profile.device_type,
        model_id=resolved_profile.model_id,
        precision=resolved_profile.precision,
        work_max_side=resolved_profile.work_max_side,
        disparity_chunk_size=resolved_profile.disparity_chunk_size,
        view_batch_size=resolved_profile.view_batch_size,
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
        refined=refined,
    )
    writer.write_meta(scene_name, result)
    return result


def run_scene(
    scene_name: str,
    reader: LightFieldSceneReader,
    writer: MaskWriter,
    depth_estimator: DepthEstimator,
    mask_mode: MaskMode,
    profile: ProfileName = "auto",
    hardware_profile: HardwareProfile | None = None,
    physical_vram_gib: float | None = None,
    sam2_segmenter: MaskPromptSegmenter | None = None,
) -> SceneRunResult:
    resolved_profile = (
        hardware_profile
        if hardware_profile is not None
        else resolve_hardware_profile(profile, cuda_available=False, total_vram_gib=0.0)
    )
    device = torch.device(resolved_profile.device_type)
    start_time = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    try:
        meta = reader.inspect_scene(scene_name)
        center_coord = ViewCoord(u=CENTER_INDEX, v=CENTER_INDEX)
        center_rgb = reader.read_view(scene_name, center_coord)
        mono_closeness = depth_estimator.predict_closeness(center_rgb)
        _release_adapter_cache(depth_estimator, device)

        sampled_views: dict[ViewCoord, UInt8Image] = {
            coord: reader.read_view(scene_name, coord) for coord in sample_angular_coords()
        }
        disp_result = estimate_light_field_disparity(
            center_rgb_u8=center_rgb,
            sampled_views_u8=sampled_views,
            mono_closeness=mono_closeness,
            device=device,
            work_max_side=resolved_profile.work_max_side,
            disparity_chunk_size=resolved_profile.disparity_chunk_size,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

        seg_result = segment_center_occlusion(
            center_rgb_u8=center_rgb,
            disparity_full=disp_result.disparity_full,
            mono_closeness=mono_closeness,
            device=device,
            confidence_full=disp_result.confidence_full,
            bg_disparity=disp_result.bg_disparity,
            bg_refocus_residual=disp_result.bg_refocus_residual_full,
            near_residual=disp_result.near_residual_full,
            near_cost_advantage=disp_result.near_cost_advantage_full,
            support_plane_suppression=disp_result.support_plane_suppression_full,
            sam2_segmenter=sam2_segmenter,
        )
        _release_adapter_cache(sam2_segmenter, device)

        return _propagate_and_write_scene(
            scene_name=scene_name,
            meta=meta,
            reader=reader,
            writer=writer,
            sampled_views=sampled_views,
            disp_result=disp_result,
            seg_result=seg_result,
            mask_mode=mask_mode,
            resolved_profile=resolved_profile,
            physical_vram_gib=physical_vram_gib,
            device=device,
            start_time=start_time,
            refined=False,
        )
    finally:
        _release_adapter_cache(sam2_segmenter, device)
        _release_adapter_cache(depth_estimator, device)


def refine_scene(
    scene_name: str,
    center_mask_path: Path,
    reader: LightFieldSceneReader,
    writer: MaskWriter,
    mask_reader: MaskReader,
    preview_writer: PreviewWriter,
    depth_estimator: DepthEstimator,
    mask_mode: MaskMode = "both",
    profile: ProfileName = "auto",
    hardware_profile: HardwareProfile | None = None,
    physical_vram_gib: float | None = None,
) -> SceneRefineResult:
    resolved_profile = (
        hardware_profile
        if hardware_profile is not None
        else resolve_hardware_profile(profile, cuda_available=False, total_vram_gib=0.0)
    )
    device = torch.device(resolved_profile.device_type)
    start_time = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    try:
        meta = reader.inspect_scene(scene_name)
        edited_center_mask_u8 = mask_reader.read_center_mask_file(
            mask_path=center_mask_path,
            expected_width=meta.width,
            expected_height=meta.height,
        )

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
            work_max_side=resolved_profile.work_max_side,
            disparity_chunk_size=resolved_profile.disparity_chunk_size,
        )

        seg_result = build_refined_center_segmentation(
            center_rgb_u8=center_rgb,
            edited_center_mask_u8=edited_center_mask_u8,
            disparity_full=disp_result.disparity_full,
            mono_closeness=mono_closeness,
            device=device,
            confidence_full=disp_result.confidence_full,
            bg_disparity=disp_result.bg_disparity,
        )
        _release_adapter_cache(depth_estimator, device)

        run_result = _propagate_and_write_scene(
            scene_name=scene_name,
            meta=meta,
            reader=reader,
            writer=writer,
            sampled_views=sampled_views,
            disp_result=disp_result,
            seg_result=seg_result,
            mask_mode=mask_mode,
            resolved_profile=resolved_profile,
            physical_vram_gib=physical_vram_gib,
            device=device,
            start_time=start_time,
            refined=True,
        )
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()

    preview_result = generate_scene_preview(
        scene_name=scene_name,
        reader=reader,
        mask_reader=mask_reader,
        preview_writer=preview_writer,
    )
    return SceneRefineResult(run_result=run_result, preview_result=preview_result)


def run_batch(
    reader: LightFieldSceneReader,
    writer: MaskWriter,
    depth_estimator: DepthEstimator,
    mask_mode: MaskMode = "both",
    profile: ProfileName = "auto",
    hardware_profile: HardwareProfile | None = None,
    physical_vram_gib: float | None = None,
    sam2_segmenter: MaskPromptSegmenter | None = None,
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
            hardware_profile=hardware_profile,
            physical_vram_gib=physical_vram_gib,
            sam2_segmenter=sam2_segmenter,
        )
        for scene_name in scenes
    ]


def generate_scene_preview(
    scene_name: str,
    reader: LightFieldSceneReader,
    mask_reader: MaskReader,
    preview_writer: PreviewWriter,
) -> ScenePreviewResult:
    start_time = time.perf_counter()
    meta = reader.inspect_scene(scene_name)
    mask_kinds = mask_reader.detect_mask_kinds(scene_name)

    sample_coords = preview_sample_coords()
    center_coord = ViewCoord(u=CENTER_INDEX, v=CENTER_INDEX)
    sampled_views: dict[ViewCoord, UInt8Image] = {
        coord: reader.read_view(scene_name, coord) for coord in sample_coords
    }
    center_rgb = sampled_views[center_coord]

    preview_writer.prepare_preview(scene_name)

    artifacts: list[PreviewArtifact] = []
    for kind in mask_kinds:
        sampled_masks: dict[ViewCoord, UInt8Image] = {
            coord: mask_reader.read_mask(
                scene_name=scene_name,
                coord=coord,
                mask_kind=kind,
                expected_width=meta.width,
                expected_height=meta.height,
            )
            for coord in sample_coords
        }

        center_overlay = render_mask_overlay(
            image_rgb=center_rgb,
            mask_u8=sampled_masks[center_coord],
            mask_kind=kind,
        )
        center_filename = f"07_07_overlay_{kind}.png"
        preview_writer.write_preview(scene_name, center_filename, center_overlay)

        grid_overlay = build_multiview_preview(
            views_rgb=sampled_views,
            masks_u8=sampled_masks,
            mask_kind=kind,
        )
        grid_filename = f"multiview_grid_{kind}.png"
        preview_writer.write_preview(scene_name, grid_filename, grid_overlay)

        artifacts.append(
            PreviewArtifact(
                mask_kind=kind,
                center_filename=center_filename,
                center_width=int(center_overlay.shape[1]),
                center_height=int(center_overlay.shape[0]),
                grid_filename=grid_filename,
                grid_width=int(grid_overlay.shape[1]),
                grid_height=int(grid_overlay.shape[0]),
            )
        )

    elapsed = time.perf_counter() - start_time
    return ScenePreviewResult(
        scene_name=scene_name,
        width=meta.width,
        height=meta.height,
        mask_kinds=mask_kinds,
        artifacts=tuple(artifacts),
        elapsed_seconds=elapsed,
    )


def generate_batch_previews(
    reader: LightFieldSceneReader,
    mask_reader: MaskReader,
    preview_writer: PreviewWriter,
) -> list[ScenePreviewResult]:
    input_scenes = reader.list_scenes()
    if not input_scenes:
        raise InputValidationError(
            "输入目录下未找到任何光场场景子目录。请将 15×15 PNG 阵列放入 input/<场景名>/ 后重试。"
        )
    output_scenes = mask_reader.list_output_scenes()

    missing_input = sorted(set(output_scenes) - set(input_scenes))
    if missing_input:
        raise InputValidationError(
            f"输出目录存在缺少对应输入原图的场景：{'、'.join(missing_input)}。"
            "请补齐对应 input/<场景名>/ 目录后再导出预览图。"
        )

    missing_output = sorted(set(input_scenes) - set(output_scenes))
    if missing_output:
        raise InputValidationError(
            f"以下输入场景缺少对应掩码输出目录：{'、'.join(missing_output)}。"
            "请先运行分割命令生成掩码后再导出预览图。"
        )

    for scene_name in input_scenes:
        reader.inspect_scene(scene_name)
        mask_reader.detect_mask_kinds(scene_name)

    return [
        generate_scene_preview(
            scene_name=scene_name,
            reader=reader,
            mask_reader=mask_reader,
            preview_writer=preview_writer,
        )
        for scene_name in input_scenes
    ]


def export_batch_manifest(
    inspector: ManifestInspector,
    manifest_writer: ManifestWriter,
) -> tuple[ManifestSummary, str]:
    input_scenes = inspector.list_input_scenes()
    if not input_scenes:
        raise InputValidationError(
            "输入目录下未找到任何光场场景子目录。请将 15×15 PNG 阵列放入 input/<场景名>/ 后重试。"
        )
    observations = [
        inspector.inspect_scene_for_manifest(scene_name) for scene_name in sorted(input_scenes)
    ]
    rows = build_manifest_rows(observations)
    csv_text = format_manifest_csv(rows)
    output_path = manifest_writer.write_manifest_csv(csv_text)
    return ManifestSummary(rows=rows), output_path
