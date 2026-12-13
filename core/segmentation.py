from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from core.guided_filter import guided_filter_color
from core.types import Float32Array, MaskPromptSegmenter, UInt8Image


@dataclass(frozen=True, slots=True)
class CenterSegmentationResult:
    soft_mask: Float32Array
    binary_mask_u8: UInt8Image
    propagation_disparity: Float32Array
    closeness_norm: Float32Array
    foreground_ratio: float
    center_foreground_disparity: float
    center_background_disparity: float
    center_foreground_depth_score: float
    center_background_depth_score: float


@dataclass(frozen=True, slots=True)
class Sam2PromptBundle:
    point_coords: tuple[tuple[float, float], ...]
    point_labels: tuple[int, ...]
    box_xyxy: tuple[float, float, float, float] | None


def _robust_normalize(arr: Float32Array) -> Float32Array:
    low = float(np.percentile(arr, 1.0))
    high = float(np.percentile(arr, 99.0))
    span = high - low
    if span <= 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    norm = np.asarray(np.clip((arr - low) / span, 0.0, 1.0), dtype=np.float32)
    return norm


def _otsu_threshold(values: Float32Array, num_bins: int = 256) -> tuple[float, float, float]:
    clipped = np.clip(values.reshape(-1), 0.0, 1.0)
    hist, bin_edges = np.histogram(clipped, bins=num_bins, range=(0.0, 1.0))
    counts = hist.astype(np.float64)
    total = float(counts.sum())
    if total <= 0.0:
        return 0.5, 0.25, 0.75

    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    probs = counts / total
    w0 = np.cumsum(probs)
    w1 = 1.0 - w0
    cum_mean = np.cumsum(probs * centers)
    total_mean = float(cum_mean[-1])

    valid = (w0 > 1e-6) & (w1 > 1e-6)
    if not np.any(valid):
        return 0.5, total_mean, total_mean

    mu0 = np.divide(cum_mean, w0, out=np.zeros_like(cum_mean), where=valid)
    mu1 = np.divide(total_mean - cum_mean, w1, out=np.zeros_like(cum_mean), where=valid)
    between = np.where(valid, w0 * w1 * (mu1 - mu0) ** 2, -1.0)
    best_idx = int(np.argmax(between))
    return float(centers[best_idx]), float(mu0[best_idx]), float(mu1[best_idx])


def _compute_base_closeness(
    disparity_full: Float32Array,
    mono_closeness: Float32Array,
) -> tuple[Float32Array, Float32Array]:
    disp_norm = _robust_normalize(disparity_full)
    mono_norm = _robust_normalize(mono_closeness)
    disp_span = float(np.percentile(disparity_full, 99.0) - np.percentile(disparity_full, 1.0))
    if disp_span > 0.25:
        closeness = (0.65 * disp_norm + 0.35 * mono_norm).astype(np.float32, copy=False)
    else:
        closeness = mono_norm
    return closeness, mono_norm


def _compute_priority_closeness(
    base_closeness: Float32Array,
    soft_mask: Float32Array,
    fg_bool: np.ndarray,
) -> Float32Array:
    fg_priority = 0.60 + 0.25 * base_closeness + 0.15 * np.clip((soft_mask - 0.5) * 2.0, 0.0, 1.0)
    bg_priority = 0.25 * base_closeness + 0.15 * np.clip(soft_mask * 2.0, 0.0, 1.0)
    return np.ascontiguousarray(
        np.clip(np.where(fg_bool, fg_priority, bg_priority), 0.0, 1.0),
        dtype=np.float32,
    )


def _select_farthest_points(
    mask: np.ndarray,
    scores: Float32Array,
    max_points: int,
    min_spacing: float,
) -> list[tuple[float, float]]:
    if max_points <= 0 or not bool(np.any(mask)):
        return []

    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return []

    max_candidates = 2000
    if ys.size > max_candidates:
        stride = max(1, ys.size // max_candidates)
        ys = ys[::stride]
        xs = xs[::stride]

    cand_scores = scores[ys, xs].astype(np.float64)
    cand_x = xs.astype(np.float64)
    cand_y = ys.astype(np.float64)

    first_idx = int(np.argmax(cand_scores))
    selected_indices = [first_idx]
    min_dist_sq = (cand_x - cand_x[first_idx]) ** 2 + (cand_y - cand_y[first_idx]) ** 2
    min_spacing_sq = float(min_spacing * min_spacing)

    score_min = float(cand_scores.min())
    score_span = max(float(cand_scores.max()) - score_min, 1e-6)
    norm_scores = (cand_scores - score_min) / score_span

    while len(selected_indices) < max_points:
        far_enough = min_dist_sq >= min_spacing_sq
        if not bool(np.any(far_enough)):
            break
        dist_scale = max(float(min_dist_sq[far_enough].max()), 1.0)
        combined = np.where(
            far_enough,
            0.78 * (min_dist_sq / dist_scale) + 0.22 * norm_scores,
            -1.0,
        )
        next_idx = int(np.argmax(combined))
        if combined[next_idx] < 0.0:
            break
        selected_indices.append(next_idx)
        d2 = (cand_x - cand_x[next_idx]) ** 2 + (cand_y - cand_y[next_idx]) ** 2
        min_dist_sq = np.minimum(min_dist_sq, d2)

    return [(float(cand_x[idx]), float(cand_y[idx])) for idx in selected_indices]


def extract_sam2_prompts(
    suppressed_closeness: Float32Array,
    near_residual: Float32Array,
    bg_refocus_residual: Float32Array,
    near_cost_advantage: Float32Array,
    support_plane_suppression: Float32Array,
) -> Sam2PromptBundle:
    height, width = int(suppressed_closeness.shape[0]), int(suppressed_closeness.shape[1])
    min_dim = float(min(height, width))
    spacing = max(8.0, 0.08 * min_dim)

    non_support = support_plane_suppression < 0.30
    valid_vals = (
        suppressed_closeness[non_support] if bool(np.any(non_support)) else suppressed_closeness
    )
    threshold, mu_bg, mu_fg = _otsu_threshold(valid_vals)
    sep = max(mu_fg - mu_bg, 0.08)

    high_fg_thresh = max(threshold + 0.06 * sep, 0.5 * (threshold + mu_fg) - 0.06 * sep)
    fg_core = (
        ((suppressed_closeness >= high_fg_thresh) | (near_residual >= 0.45))
        & (support_plane_suppression < 0.15)
    )
    if not bool(np.any(fg_core)):
        fg_core = (suppressed_closeness >= threshold) & (support_plane_suppression < 0.25)

    margin_y = max(2, int(0.025 * height))
    margin_x = max(2, int(0.025 * width))
    inner_roi = np.zeros((height, width), dtype=np.bool_)
    if height > 2 * margin_y and width > 2 * margin_x:
        inner_roi[margin_y : height - margin_y, margin_x : width - margin_x] = True
    else:
        inner_roi[:, :] = True

    erode_iter = max(2, min(6, int(min_dim // 120)))
    fg_interior = ndimage.binary_erosion(fg_core, iterations=erode_iter) & inner_roi
    if int(fg_interior.sum()) < 32:
        fg_interior = fg_core & inner_roi
    if int(fg_interior.sum()) < 16:
        fg_interior = fg_core

    fg_priority_score = (0.85 * suppressed_closeness + 0.15 * near_residual).astype(np.float32)
    pos_points = _select_farthest_points(
        fg_interior,
        fg_priority_score,
        max_points=10,
        min_spacing=spacing,
    )

    neg_points: list[tuple[float, float]] = []
    support_core = support_plane_suppression >= 0.72
    if int(support_core.sum()) >= 32:
        sup_erode = max(3, min(10, int(min_dim // 64)))
        support_interior = ndimage.binary_erosion(support_core, iterations=sup_erode)
        if int(support_interior.sum()) < 16:
            support_interior = support_core
        y_bias = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        sup_score = (0.65 * support_plane_suppression + 0.35 * y_bias).astype(np.float32)
        neg_points.extend(
            _select_farthest_points(
                support_interior,
                sup_score,
                max_points=4,
                min_spacing=spacing,
            )
        )

    bg_vals = (
        suppressed_closeness[non_support] if bool(np.any(non_support)) else suppressed_closeness
    )
    bg_p20 = float(np.percentile(bg_vals, 20.0))
    bg_cut = min(bg_p20, mu_bg + 0.20 * sep)
    bg_core = (
        (suppressed_closeness <= bg_cut)
        & (support_plane_suppression < 0.15)
        & (near_residual < 0.08)
    )
    if int(bg_core.sum()) >= 32:
        bg_erode = max(3, min(10, int(min_dim // 48)))
        bg_interior = ndimage.binary_erosion(bg_core, iterations=bg_erode)
        if int(bg_interior.sum()) < 16:
            bg_interior = bg_core
        bg_score = (
            (1.0 - suppressed_closeness)
            + 0.40 * np.clip(-near_cost_advantage / 0.05, 0.0, 1.0)
            + 0.30 * (1.0 - bg_refocus_residual)
        ).astype(np.float32)
        neg_points.extend(
            _select_farthest_points(
                bg_interior,
                bg_score,
                max_points=4,
                min_spacing=spacing,
            )
        )

    box_thresh = max(0.28, threshold - 0.10 * sep)
    broad_fg = (
        ((suppressed_closeness >= box_thresh) | (near_residual >= 0.35))
        & (support_plane_suppression < 0.35)
    )
    box_xyxy: tuple[float, float, float, float] | None = None
    if bool(np.any(broad_fg)):
        labeled, num_comp = ndimage.label(broad_fg)
        min_area = max(16, int(0.0005 * height * width))
        if num_comp > 0:
            counts = np.bincount(labeled.ravel())
            keep_ids = np.nonzero((np.arange(counts.size) > 0) & (counts >= min_area))[0]
            cleaned = np.isin(labeled, keep_ids) if keep_ids.size > 0 else broad_fg
        else:
            cleaned = broad_fg

        by, bx = np.nonzero(cleaned)
        if by.size > 0:
            has_support = bool(np.any(support_plane_suppression >= 0.60))
            pad_x = 0.04 * float(width)
            pad_top = 0.08 * float(height)
            pad_bottom = (0.01 if has_support else 0.04) * float(height)
            x0 = max(0.0, float(bx.min()) - pad_x)
            y0 = max(0.0, float(by.min()) - pad_top)
            x1 = min(float(width - 1), float(bx.max()) + pad_x)
            y1 = min(float(height - 1), float(by.max()) + pad_bottom)
            if x1 > x0 + 2.0 and y1 > y0 + 2.0:
                box_xyxy = (x0, y0, x1, y1)

    point_coords = tuple(pos_points + neg_points)
    point_labels = tuple([1] * len(pos_points) + [0] * len(neg_points))
    return Sam2PromptBundle(
        point_coords=point_coords,
        point_labels=point_labels,
        box_xyxy=box_xyxy,
    )


def prune_sam2_mask_with_4d_physics(
    sam2_prob: Float32Array,
    near_cost_advantage: Float32Array,
    bg_refocus_residual: Float32Array,
    near_residual: Float32Array,
    support_plane_suppression: Float32Array,
) -> Float32Array:
    shapes = (
        sam2_prob.shape,
        near_cost_advantage.shape,
        bg_refocus_residual.shape,
        near_residual.shape,
        support_plane_suppression.shape,
    )
    if len(set(shapes)) != 1 or sam2_prob.ndim != 2:
        raise ValueError(f"4D 门控融合输入必须为同尺寸二维数组，收到 shapes={shapes}。")
    for arr in (
        sam2_prob,
        near_cost_advantage,
        bg_refocus_residual,
        near_residual,
        support_plane_suppression,
    ):
        if not bool(np.isfinite(arr).all()):
            raise ValueError("4D 门控融合输入包含非有限数值（NaN/Inf）。")

    sam_clamped = np.clip(sam2_prob, 0.0, 1.0).astype(np.float32, copy=False)
    bg_beats_near = np.clip((-near_cost_advantage - 0.015) / 0.030, 0.0, 1.0).astype(np.float32)
    bg_resid_zero = np.clip((0.12 - bg_refocus_residual) / 0.09, 0.0, 1.0).astype(np.float32)
    hole_weight = (bg_beats_near * bg_resid_zero).astype(np.float32)

    support_gate = np.clip((support_plane_suppression - 0.35) / 0.40, 0.0, 1.0).astype(np.float32)
    pruned_sam = sam_clamped * (1.0 - hole_weight) * (1.0 - support_gate)

    fine_near_res = np.clip((near_residual - 0.28) / 0.25, 0.0, 1.0).astype(np.float32)
    fine_near_cost = np.clip((near_cost_advantage - 0.002) / 0.012, 0.0, 1.0).astype(np.float32)
    fine_support_keep = (1.0 - np.clip(support_plane_suppression / 0.50, 0.0, 1.0)).astype(
        np.float32
    )
    fine_near_mask = (fine_near_res * fine_near_cost * fine_support_keep).astype(np.float32)

    fused = np.maximum(pruned_sam, fine_near_mask)
    return np.ascontiguousarray(np.clip(fused, 0.0, 1.0), dtype=np.float32)


def expand_foreground_disparity(
    disparity_full: Float32Array,
    confidence_full: Float32Array,
    soft_mask: Float32Array,
    bg_disparity: float | None = None,
) -> Float32Array:
    if disparity_full.ndim != 2 or confidence_full.shape != disparity_full.shape:
        raise ValueError(
            f"视差图 {disparity_full.shape} 与置信度图 {confidence_full.shape} "
            "必须是同尺寸二维数组。"
        )
    if soft_mask.shape != disparity_full.shape:
        raise ValueError(
            f"软掩码尺寸 {soft_mask.shape} 与视差图尺寸 {disparity_full.shape} 不一致。"
        )
    if not (
        bool(np.isfinite(disparity_full).all())
        and bool(np.isfinite(confidence_full).all())
        and bool(np.isfinite(soft_mask).all())
    ):
        raise ValueError("视差扩展输入包含非有限数值（NaN/Inf）。")

    fg_core = soft_mask >= 0.5
    fg_region = soft_mask > 0.05
    if not bool(np.any(fg_core)):
        return np.ascontiguousarray(disparity_full, dtype=np.float32)

    core_conf = confidence_full[fg_core]
    core_disp = disparity_full[fg_core]
    disp_span = float(np.percentile(disparity_full, 98.0) - np.percentile(disparity_full, 2.0))
    bg_offset = max(0.05, min(0.15, 0.12 * disp_span))
    conf_thresh = max(0.08, float(np.percentile(core_conf, 35.0)))
    disp_p20 = float(np.percentile(core_disp, 20.0))
    if (
        bg_disparity is not None
        and float(np.percentile(core_disp, 75.0)) > bg_disparity + bg_offset
    ):
        disp_floor = max(disp_p20, float(bg_disparity) + bg_offset)
    else:
        disp_floor = disp_p20

    trusted_seeds = fg_core & (confidence_full >= conf_thresh) & (disparity_full >= disp_floor)
    min_seed_count = max(8, int(0.02 * int(fg_core.sum())))
    if int(trusted_seeds.sum()) < min_seed_count:
        trusted_seeds = fg_core & (disparity_full >= float(np.percentile(core_disp, 50.0)))
    if not bool(np.any(trusted_seeds)):
        trusted_seeds = fg_core

    _, nearest_indices = ndimage.distance_transform_edt(
        ~trusted_seeds,
        return_distances=True,
        return_indices=True,
    )
    filled_disp = disparity_full[nearest_indices[0], nearest_indices[1]]

    need_fill = fg_region & ~trusted_seeds
    expanded = np.where(need_fill, filled_disp, disparity_full).astype(np.float32, copy=False)
    return np.ascontiguousarray(expanded, dtype=np.float32)


def _select_physics_aligned_candidate(
    candidates: list[tuple[Float32Array, float]],
    prompts: Sam2PromptBundle,
    physics_prior_fg: np.ndarray,
    support_plane_suppression: Float32Array,
) -> Float32Array:
    if len(candidates) == 1:
        return candidates[0][0]

    height, width = int(physics_prior_fg.shape[0]), int(physics_prior_fg.shape[1])
    pos_pts = [
        (int(np.clip(round(x), 0, width - 1)), int(np.clip(round(y), 0, height - 1)))
        for (x, y), lbl in zip(prompts.point_coords, prompts.point_labels, strict=True)
        if int(lbl) == 1
    ]
    neg_pts = [
        (int(np.clip(round(x), 0, width - 1)), int(np.clip(round(y), 0, height - 1)))
        for (x, y), lbl in zip(prompts.point_coords, prompts.point_labels, strict=True)
        if int(lbl) == 0
    ]
    support_bool = support_plane_suppression >= 0.65

    best_prob = candidates[0][0]
    best_score = -1e9
    for cand, iou_val in candidates:
        fg = cand >= 0.5
        inter = int(np.logical_and(fg, physics_prior_fg).sum())
        union = int(np.logical_or(fg, physics_prior_fg).sum())
        phys_iou = float(inter) / float(union) if union > 0 else 0.0
        support_leak = (
            float(np.logical_and(fg, support_bool).sum()) / float(max(1, int(support_bool.sum())))
            if bool(np.any(support_bool))
            else 0.0
        )
        pos_mean = float(np.mean([cand[py, px] for px, py in pos_pts])) if pos_pts else 0.5
        neg_mean = float(np.mean([cand[ny, nx] for nx, ny in neg_pts])) if neg_pts else 0.0
        prompt_margin = pos_mean - neg_mean
        aligned_bonus = 2.0 if prompt_margin > 0.15 else 0.0
        score = (
            aligned_bonus
            + 0.55 * iou_val
            + 1.25 * phys_iou
            + 0.35 * prompt_margin
            - 0.60 * support_leak
        )
        if score > best_score:
            best_score = score
            best_prob = cand
    return best_prob


def _run_sam2_with_recall(
    center_rgb_u8: UInt8Image,
    sam2_segmenter: MaskPromptSegmenter,
    prompts: Sam2PromptBundle,
    suppressed_closeness: Float32Array,
    near_residual: Float32Array,
    support_plane_suppression: Float32Array,
) -> Float32Array:
    height, width = int(center_rgb_u8.shape[0]), int(center_rgb_u8.shape[1])
    non_support = support_plane_suppression < 0.30
    valid_vals = (
        suppressed_closeness[non_support] if bool(np.any(non_support)) else suppressed_closeness
    )
    threshold, mu_bg, mu_fg = _otsu_threshold(valid_vals)
    sep = max(mu_fg - mu_bg, 0.08)
    physics_prior_fg = (
        ((suppressed_closeness >= threshold) | (near_residual >= 0.40))
        & (support_plane_suppression < 0.35)
    )

    candidates = sam2_segmenter.predict_mask_candidates(
        image_rgb=center_rgb_u8,
        point_coords=prompts.point_coords,
        point_labels=prompts.point_labels,
        box_xyxy=prompts.box_xyxy,
    )
    sam_prob = _select_physics_aligned_candidate(
        candidates=candidates,
        prompts=prompts,
        physics_prior_fg=physics_prior_fg,
        support_plane_suppression=support_plane_suppression,
    )

    strong_fg_cut = max(threshold + 0.06 * sep, 0.42)
    uncovered = (
        ((suppressed_closeness >= strong_fg_cut) | (near_residual >= 0.45))
        & (support_plane_suppression < 0.15)
        & (sam_prob < 0.45)
    )
    labeled, num_comp = ndimage.label(uncovered)
    min_recall_area = max(64, int(0.012 * height * width))
    if num_comp > 0:
        counts = np.bincount(labeled.ravel())
        large_ids = np.nonzero((np.arange(counts.size) > 0) & (counts >= min_recall_area))[0]
        if large_ids.size > 0:
            recall_mask = np.isin(labeled, large_ids)
            min_dim = float(min(height, width))
            erode_n = max(2, min(5, int(min_dim // 160)))
            recall_interior = ndimage.binary_erosion(recall_mask, iterations=erode_n)
            if int(recall_interior.sum()) < 24:
                recall_interior = recall_mask
            recall_pos = _select_farthest_points(
                recall_interior,
                suppressed_closeness,
                max_points=6,
                min_spacing=max(8.0, 0.06 * min_dim),
            )
            neg_coords = [
                pt
                for pt, lbl in zip(prompts.point_coords, prompts.point_labels, strict=True)
                if lbl == 0
            ]
            if recall_pos:
                ry, rx = np.nonzero(recall_mask)
                pad_x = 0.04 * float(width)
                pad_y = 0.04 * float(height)
                recall_box = (
                    max(0.0, float(rx.min()) - pad_x),
                    max(0.0, float(ry.min()) - pad_y),
                    min(float(width - 1), float(rx.max()) + pad_x),
                    min(float(height - 1), float(ry.max()) + pad_y),
                )
                recall_prompts = Sam2PromptBundle(
                    point_coords=tuple(recall_pos + neg_coords),
                    point_labels=tuple([1] * len(recall_pos) + [0] * len(neg_coords)),
                    box_xyxy=recall_box,
                )
                recall_cands = sam2_segmenter.predict_mask_candidates(
                    image_rgb=center_rgb_u8,
                    point_coords=recall_prompts.point_coords,
                    point_labels=recall_prompts.point_labels,
                    box_xyxy=recall_prompts.box_xyxy,
                )
                recall_prob = _select_physics_aligned_candidate(
                    candidates=recall_cands,
                    prompts=recall_prompts,
                    physics_prior_fg=recall_mask,
                    support_plane_suppression=support_plane_suppression,
                )
                recall_fg = recall_prob >= 0.5
                overlap_bg = float(
                    np.logical_and(recall_fg, suppressed_closeness < threshold * 0.5).sum()
                ) / float(max(1, int(recall_fg.sum())))
                if overlap_bg < 0.35:
                    sam_prob = np.maximum(sam_prob, recall_prob).astype(np.float32, copy=False)

    return np.ascontiguousarray(np.clip(sam_prob, 0.0, 1.0), dtype=np.float32)


@torch.no_grad()
def segment_center_occlusion(
    center_rgb_u8: UInt8Image,
    disparity_full: Float32Array,
    mono_closeness: Float32Array,
    device: torch.device,
    *,
    confidence_full: Float32Array | None = None,
    bg_disparity: float | None = None,
    bg_refocus_residual: Float32Array | None = None,
    near_residual: Float32Array | None = None,
    near_cost_advantage: Float32Array | None = None,
    support_plane_suppression: Float32Array | None = None,
    sam2_segmenter: MaskPromptSegmenter | None = None,
) -> CenterSegmentationResult:
    height, width = int(center_rgb_u8.shape[0]), int(center_rgb_u8.shape[1])
    base_closeness, mono_norm = _compute_base_closeness(disparity_full, mono_closeness)

    conf_arr = (
        confidence_full
        if confidence_full is not None
        else np.ones((height, width), dtype=np.float32)
    )
    bg_res_arr = (
        bg_refocus_residual
        if bg_refocus_residual is not None
        else np.ones((height, width), dtype=np.float32)
    )
    near_res_arr = (
        near_residual
        if near_residual is not None
        else np.zeros((height, width), dtype=np.float32)
    )
    near_adv_arr = (
        near_cost_advantage
        if near_cost_advantage is not None
        else np.zeros((height, width), dtype=np.float32)
    )
    support_arr = (
        support_plane_suppression
        if support_plane_suppression is not None
        else np.zeros((height, width), dtype=np.float32)
    )

    suppressed_closeness = np.clip(
        np.maximum(base_closeness, 0.85 * near_res_arr) * (1.0 - 0.85 * support_arr),
        0.0,
        1.0,
    ).astype(np.float32, copy=False)

    prob_init: Float32Array | None = None
    if sam2_segmenter is not None:
        prompts = extract_sam2_prompts(
            suppressed_closeness=suppressed_closeness,
            near_residual=near_res_arr,
            bg_refocus_residual=bg_res_arr,
            near_cost_advantage=near_adv_arr,
            support_plane_suppression=support_arr,
        )
        if prompts.point_coords or prompts.box_xyxy is not None:
            sam2_prob = _run_sam2_with_recall(
                center_rgb_u8=center_rgb_u8,
                sam2_segmenter=sam2_segmenter,
                prompts=prompts,
                suppressed_closeness=suppressed_closeness,
                near_residual=near_res_arr,
                support_plane_suppression=support_arr,
            )
            prob_init = prune_sam2_mask_with_4d_physics(
                sam2_prob=sam2_prob,
                near_cost_advantage=near_adv_arr,
                bg_refocus_residual=bg_res_arr,
                near_residual=near_res_arr,
                support_plane_suppression=support_arr,
            )

    if prob_init is None:
        non_support = support_arr < 0.30
        threshold, mu_bg, mu_fg = _otsu_threshold(
            suppressed_closeness[non_support] if bool(np.any(non_support)) else suppressed_closeness
        )
        separation = max(mu_fg - mu_bg, 0.08)
        sigma = max(0.03, 0.12 * separation)
        logits = np.clip((suppressed_closeness - threshold) / sigma, -20.0, 20.0)
        raw_prob = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32, copy=False)
        prob_init = prune_sam2_mask_with_4d_physics(
            sam2_prob=raw_prob,
            near_cost_advantage=near_adv_arr,
            bg_refocus_residual=bg_res_arr,
            near_residual=near_res_arr,
            support_plane_suppression=support_arr,
        )

    rgb_t = (
        torch.from_numpy(np.ascontiguousarray(center_rgb_u8, dtype=np.float32) / 255.0)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device)
    )
    prob_t = torch.from_numpy(np.ascontiguousarray(prob_init)).unsqueeze(0).unsqueeze(0).to(device)
    radius = max(2, min(6, min(height, width) // 32))
    soft_t = guided_filter_color(rgb_t, prob_t, radius=radius, eps=1e-3)[0, 0].clamp(0.0, 1.0)
    soft_np = soft_t.detach().cpu().numpy().astype(np.float32, copy=False)

    fg_bool = soft_np >= 0.5
    bg_bool = ~fg_bool
    binary_u8 = np.where(fg_bool, np.uint8(255), np.uint8(0)).astype(np.uint8, copy=False)

    prop_disp = expand_foreground_disparity(
        disparity_full=disparity_full,
        confidence_full=conf_arr,
        soft_mask=soft_np,
        bg_disparity=bg_disparity,
    )
    priority_closeness = _compute_priority_closeness(suppressed_closeness, soft_np, fg_bool)

    fg_ratio = float(fg_bool.mean())
    fg_disp = float(prop_disp[fg_bool].mean()) if np.any(fg_bool) else 0.0
    bg_disp = float(disparity_full[bg_bool].mean()) if np.any(bg_bool) else 0.0
    fg_depth = float(mono_norm[fg_bool].mean()) if np.any(fg_bool) else 0.0
    bg_depth = float(mono_norm[bg_bool].mean()) if np.any(bg_bool) else 0.0

    return CenterSegmentationResult(
        soft_mask=soft_np,
        binary_mask_u8=binary_u8,
        propagation_disparity=prop_disp,
        closeness_norm=priority_closeness,
        foreground_ratio=fg_ratio,
        center_foreground_disparity=fg_disp,
        center_background_disparity=bg_disp,
        center_foreground_depth_score=fg_depth,
        center_background_depth_score=bg_depth,
    )


@torch.no_grad()
def build_refined_center_segmentation(
    center_rgb_u8: UInt8Image,
    edited_center_mask_u8: UInt8Image,
    disparity_full: Float32Array,
    mono_closeness: Float32Array,
    device: torch.device,
    *,
    confidence_full: Float32Array | None = None,
    bg_disparity: float | None = None,
) -> CenterSegmentationResult:
    if center_rgb_u8.ndim != 3 or center_rgb_u8.shape[2] != 3 or center_rgb_u8.dtype != np.uint8:
        raise ValueError(
            "中心原图必须是 RGB uint8 三维数组，"
            f"收到 shape={center_rgb_u8.shape}, dtype={center_rgb_u8.dtype}。"
        )
    if edited_center_mask_u8.ndim != 2 or edited_center_mask_u8.dtype != np.uint8:
        raise ValueError(
            "中心掩码必须是单通道 uint8 二维数组，"
            f"收到 shape={edited_center_mask_u8.shape}, dtype={edited_center_mask_u8.dtype}。"
        )
    height, width = int(center_rgb_u8.shape[0]), int(center_rgb_u8.shape[1])
    if edited_center_mask_u8.shape != (height, width):
        raise ValueError(
            f"中心掩码尺寸 {edited_center_mask_u8.shape} 与中心原图尺寸 {(height, width)} 不一致。"
        )
    if disparity_full.shape != (height, width) or mono_closeness.shape != (height, width):
        raise ValueError(
            f"视差图 {disparity_full.shape} 或深度图 {mono_closeness.shape} "
            f"与中心原图尺寸 {(height, width)} 不一致。"
        )
    if not (bool(np.isfinite(disparity_full).all()) and bool(np.isfinite(mono_closeness).all())):
        raise ValueError("视差图或单目深度图包含非有限数值（NaN/Inf）。")

    is_pure_binary = bool(np.all((edited_center_mask_u8 == 0) | (edited_center_mask_u8 == 255)))
    if is_pure_binary:
        fg_bool = edited_center_mask_u8 == 255
        binary_u8 = np.where(fg_bool, np.uint8(255), np.uint8(0)).astype(np.uint8, copy=False)
        bin_t = (
            torch.from_numpy(np.ascontiguousarray(fg_bool, dtype=np.float32))
            .unsqueeze(0)
            .unsqueeze(0)
            .to(device=device)
        )
        dilated = F.max_pool2d(bin_t, kernel_size=5, stride=1, padding=2)
        eroded = 1.0 - F.max_pool2d(1.0 - bin_t, kernel_size=5, stride=1, padding=2)
        narrow_band = (dilated - eroded) > 0.5

        if bool(narrow_band.any().item()):
            rgb_t = (
                torch.from_numpy(np.ascontiguousarray(center_rgb_u8, dtype=np.float32) / 255.0)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(device=device)
            )
            radius = max(1, min(3, min(height, width) // 16))
            guided = guided_filter_color(rgb_t, bin_t, radius=radius, eps=2e-3).clamp(0.0, 1.0)
            bounded = torch.where(
                bin_t >= 0.5,
                guided.clamp(min=0.502, max=1.0),
                guided.clamp(min=0.0, max=0.498),
            )
            soft_t = torch.where(narrow_band, bounded, bin_t)[0, 0]
        else:
            soft_t = bin_t[0, 0]
        soft_np = soft_t.detach().cpu().numpy().astype(np.float32, copy=False)
    else:
        soft_np = (edited_center_mask_u8.astype(np.float32) / 255.0).astype(np.float32, copy=False)
        fg_bool = soft_np >= 0.5
        binary_u8 = np.where(fg_bool, np.uint8(255), np.uint8(0)).astype(np.uint8, copy=False)

    base_closeness, mono_norm = _compute_base_closeness(disparity_full, mono_closeness)
    conf_arr = (
        confidence_full
        if confidence_full is not None
        else np.ones((height, width), dtype=np.float32)
    )
    prop_disp = expand_foreground_disparity(
        disparity_full=disparity_full,
        confidence_full=conf_arr,
        soft_mask=soft_np,
        bg_disparity=bg_disparity,
    )
    refined_closeness = _compute_priority_closeness(base_closeness, soft_np, fg_bool)

    bg_bool = ~fg_bool
    fg_ratio = float(fg_bool.mean())
    fg_disp = float(prop_disp[fg_bool].mean()) if np.any(fg_bool) else 0.0
    bg_disp = float(disparity_full[bg_bool].mean()) if np.any(bg_bool) else 0.0
    fg_depth = float(mono_norm[fg_bool].mean()) if np.any(fg_bool) else 0.0
    bg_depth = float(mono_norm[bg_bool].mean()) if np.any(bg_bool) else 0.0

    return CenterSegmentationResult(
        soft_mask=soft_np,
        binary_mask_u8=binary_u8,
        propagation_disparity=prop_disp,
        closeness_norm=refined_closeness,
        foreground_ratio=fg_ratio,
        center_foreground_disparity=fg_disp,
        center_background_disparity=bg_disp,
        center_foreground_depth_score=fg_depth,
        center_background_depth_score=bg_depth,
    )
