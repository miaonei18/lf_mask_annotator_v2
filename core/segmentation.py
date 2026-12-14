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


def _adaptive_bg_adv_thresholds(near_cost_advantage: Float32Array) -> tuple[float, float]:
    neg_mask = near_cost_advantage < -1e-4
    if bool(np.any(neg_mask)):
        neg_p75 = float(np.percentile(-near_cost_advantage[neg_mask], 75.0))
    else:
        neg_p75 = 0.06
    adv_lo = min(0.015, max(0.008, 0.25 * neg_p75))
    adv_hi = min(0.045, max(0.022, 0.72 * neg_p75))
    return adv_lo, adv_hi


def _local_background_percentile(
    values: Float32Array,
    window_size: int,
    percentile: float = 25.0,
) -> Float32Array:
    height, width = int(values.shape[0]), int(values.shape[1])
    stride = max(1, min(4, min(height, width) // 96))
    if stride > 1:
        small = values[::stride, ::stride]
        small_win = max(7, int(round(window_size / float(stride))) | 1)
        filt_small = ndimage.percentile_filter(
            small,
            percentile=percentile,
            size=small_win,
            mode="nearest",
        ).astype(np.float32, copy=False)
        t = torch.from_numpy(np.ascontiguousarray(filt_small)).unsqueeze(0).unsqueeze(0)
        up = F.interpolate(t, size=(height, width), mode="bilinear", align_corners=False)[0, 0]
        return np.ascontiguousarray(up.numpy(), dtype=np.float32)
    return np.ascontiguousarray(
        ndimage.percentile_filter(
            values,
            percentile=percentile,
            size=max(7, int(window_size) | 1),
            mode="nearest",
        ),
        dtype=np.float32,
    )


def _compute_fg_bg_regions(
    suppressed_closeness: Float32Array,
    near_residual: Float32Array,
    bg_refocus_residual: Float32Array,
    near_cost_advantage: Float32Array,
    support_plane_suppression: Float32Array,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    height, width = int(suppressed_closeness.shape[0]), int(suppressed_closeness.shape[1])
    min_dim = float(min(height, width))

    adv_lo, _ = _adaptive_bg_adv_thresholds(near_cost_advantage)
    confirmed_bg = (near_cost_advantage < -adv_lo) & (bg_refocus_residual < 0.22)

    support_raw = support_plane_suppression >= 0.40
    if bool(np.any(support_raw)):
        sup_dil_iters = max(2, min(8, int(min_dim // 96)))
        support_blocked = ndimage.binary_dilation(support_raw, iterations=sup_dil_iters) | (
            support_plane_suppression >= 0.15
        )
    else:
        support_blocked = support_plane_suppression >= 0.15

    non_support = (support_plane_suppression < 0.30) & (~confirmed_bg)
    valid_vals = (
        suppressed_closeness[non_support] if bool(np.any(non_support)) else suppressed_closeness
    )
    threshold, mu_bg, mu_fg = _otsu_threshold(valid_vals)
    sep = max(mu_fg - mu_bg, 0.08)

    high_fg_thresh = max(threshold + 0.06 * sep, 0.5 * (threshold + mu_fg) - 0.06 * sep)
    otsu_fg = (
        ((suppressed_closeness >= high_fg_thresh) | (near_residual >= 0.45))
        & (~support_blocked)
        & (~confirmed_bg)
    )
    if not bool(np.any(otsu_fg)):
        otsu_fg = (
            (suppressed_closeness >= threshold)
            & (support_plane_suppression < 0.25)
            & (~confirmed_bg)
        )

    win = max(21, min(65, int(round(0.11 * min_dim)) | 1))
    local_bg_floor = _local_background_percentile(
        suppressed_closeness, window_size=win, percentile=25.0
    )
    local_elev = np.maximum(0.0, suppressed_closeness - local_bg_floor)
    strong_elev_thr = max(0.16, 0.28 * sep)
    slender_elev_thr = max(0.08, 0.14 * sep)

    strong_local = (
        (local_elev >= strong_elev_thr)
        & (suppressed_closeness >= np.maximum(0.18, local_bg_floor + strong_elev_thr))
        & (local_bg_floor <= mu_bg + 0.15 * sep)
        & (~support_blocked)
        & (~confirmed_bg)
    )
    slender_cand = (
        (local_elev >= slender_elev_thr)
        & (suppressed_closeness >= np.maximum(0.10, local_bg_floor + slender_elev_thr))
        & (local_bg_floor <= min(mu_bg + 0.06 * sep, 0.12))
        & ((bg_refocus_residual >= 0.025) | (near_cost_advantage >= 0.008))
        & (~support_blocked)
        & (~confirmed_bg)
    )
    if bool(np.any(slender_cand)):
        open_sz = max(15, min(29, int(round(0.05 * min_dim)) | 1))
        wide_blobs = ndimage.binary_opening(
            slender_cand, structure=np.ones((open_sz, open_sz), dtype=np.bool_)
        )
        if bool(np.any(wide_blobs)):
            wide_zone = ndimage.binary_dilation(wide_blobs, iterations=4)
            slender_local = slender_cand & (~wide_zone)
        else:
            slender_local = slender_cand
    else:
        slender_local = slender_cand

    local_recall_raw = strong_local | slender_local
    min_local_area = max(12, int(0.0002 * height * width))
    loc_lbl, loc_n = ndimage.label(local_recall_raw)
    if loc_n > 0:
        loc_counts = np.bincount(loc_lbl.ravel())
        keep_loc = np.nonzero((np.arange(loc_counts.size) > 0) & (loc_counts >= min_local_area))[0]
        local_recall = np.isin(loc_lbl, keep_loc) if keep_loc.size > 0 else np.zeros_like(otsu_fg)
    else:
        local_recall = local_recall_raw

    fg_core = otsu_fg | local_recall

    support_core = support_plane_suppression >= 0.72

    bg_p20 = float(np.percentile(valid_vals, 20.0))
    bg_cut = min(bg_p20, mu_bg + 0.20 * sep)
    bg_core = (
        (
            (suppressed_closeness <= bg_cut)
            | (confirmed_bg & (suppressed_closeness <= mu_bg + 0.25 * sep))
        )
        & (support_plane_suppression < 0.15)
        & (near_residual < 0.08)
        & (~fg_core)
    )
    return otsu_fg, fg_core, support_core, bg_core, confirmed_bg, threshold, mu_bg, sep


def _sample_ridge_points_per_component(
    fg_core: np.ndarray,
    scores: Float32Array,
    max_points: int,
    min_spacing: float,
) -> list[tuple[float, float]]:
    if max_points <= 0 or not bool(np.any(fg_core)):
        return []

    height, width = int(fg_core.shape[0]), int(fg_core.shape[1])
    dist = np.asarray(ndimage.distance_transform_edt(fg_core), dtype=np.float32)
    labeled, num_comp = ndimage.label(fg_core)
    min_comp_area = max(24, int(0.0006 * height * width))

    ridge_mask = np.zeros((height, width), dtype=np.bool_)
    comp_candidates: list[tuple[float, int, np.ndarray]] = []
    if num_comp > 0:
        counts = np.bincount(labeled.ravel())
        for cid in range(1, num_comp + 1):
            area = int(counts[cid])
            if area < min_comp_area:
                continue
            comp_m = labeled == cid
            max_d = float(dist[comp_m].max())
            if max_d >= 30.0:
                comp_ridge = comp_m & (dist >= min(14.0, 0.25 * max_d))
            elif max_d >= 8.0:
                comp_ridge = comp_m & (dist >= min(6.0, 0.45 * max_d))
            else:
                comp_ridge = comp_m & (dist >= max(1.0, 0.65 * max_d))
            if not bool(np.any(comp_ridge)):
                comp_ridge = comp_m
            ridge_mask |= comp_ridge
            comp_score = float(scores[comp_ridge].mean()) * float(area)
            comp_candidates.append((comp_score, cid, comp_ridge))

    if not bool(np.any(ridge_mask)):
        ridge_mask = fg_core

    comp_candidates.sort(key=lambda item: item[0], reverse=True)
    selected: list[tuple[float, float]] = []
    min_sp_sq = float(min_spacing * min_spacing)
    ridge_score = (0.75 * scores + 0.25 * _robust_normalize(dist)).astype(np.float32)

    comp_budget = max(3, max_points // 2)
    for _, _, comp_ridge in comp_candidates:
        if len(selected) >= comp_budget:
            break
        ys, xs = np.nonzero(comp_ridge)
        if ys.size == 0:
            continue
        best_i = int(np.argmax(ridge_score[ys, xs]))
        pt = (float(xs[best_i]), float(ys[best_i]))
        if all((pt[0] - sx) ** 2 + (pt[1] - sy) ** 2 >= 0.35 * min_sp_sq for sx, sy in selected):
            selected.append(pt)

    remaining = max_points - len(selected)
    if remaining > 0:
        extra = _select_farthest_points(
            ridge_mask,
            ridge_score,
            max_points=max_points,
            min_spacing=min_spacing,
        )
        for pt in extra:
            if len(selected) >= max_points:
                break
            if all(
                (pt[0] - sx) ** 2 + (pt[1] - sy) ** 2 >= 0.50 * min_sp_sq for sx, sy in selected
            ):
                selected.append(pt)

    return selected


def _build_prompts_from_regions(
    fg_core: np.ndarray,
    support_core: np.ndarray,
    bg_core: np.ndarray,
    suppressed_closeness: Float32Array,
    near_residual: Float32Array,
    bg_refocus_residual: Float32Array,
    near_cost_advantage: Float32Array,
    support_plane_suppression: Float32Array,
    threshold: float,
    sep: float,
    max_pos_points: int = 14,
) -> Sam2PromptBundle:
    height, width = int(suppressed_closeness.shape[0]), int(suppressed_closeness.shape[1])
    min_dim = float(min(height, width))
    spacing = max(8.0, 0.07 * min_dim)

    fg_priority_score = (0.85 * suppressed_closeness + 0.15 * near_residual).astype(np.float32)
    pos_points = _sample_ridge_points_per_component(
        fg_core=fg_core,
        scores=fg_priority_score,
        max_points=max_pos_points,
        min_spacing=spacing,
    )

    neg_points: list[tuple[float, float]] = []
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

    if int(bg_core.sum()) >= 32:
        bg_erode = max(3, min(14, int(min_dim // 42)))
        bg_interior = ndimage.binary_erosion(bg_core, iterations=bg_erode)
        if int(bg_interior.sum()) < 16:
            bg_interior = bg_core
        bg_dist = np.asarray(ndimage.distance_transform_edt(bg_core), dtype=np.float32)
        bg_score = (
            (1.0 - suppressed_closeness)
            + 0.30 * (1.0 - bg_refocus_residual)
            + 0.25 * _robust_normalize(bg_dist)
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
        fg_core
        | (
            ((suppressed_closeness >= box_thresh) | (near_residual >= 0.35))
            & (support_plane_suppression < 0.35)
        )
    )
    box_xyxy: tuple[float, float, float, float] | None = None
    if bool(np.any(broad_fg)):
        labeled, num_comp = ndimage.label(broad_fg)
        min_area = max(24, int(0.0006 * height * width))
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


def extract_sam2_prompts(
    suppressed_closeness: Float32Array,
    near_residual: Float32Array,
    bg_refocus_residual: Float32Array,
    near_cost_advantage: Float32Array,
    support_plane_suppression: Float32Array,
) -> Sam2PromptBundle:
    _, fg_core, support_core, bg_core, _, threshold, _, sep = _compute_fg_bg_regions(
        suppressed_closeness=suppressed_closeness,
        near_residual=near_residual,
        bg_refocus_residual=bg_refocus_residual,
        near_cost_advantage=near_cost_advantage,
        support_plane_suppression=support_plane_suppression,
    )
    return _build_prompts_from_regions(
        fg_core=fg_core,
        support_core=support_core,
        bg_core=bg_core,
        suppressed_closeness=suppressed_closeness,
        near_residual=near_residual,
        bg_refocus_residual=bg_refocus_residual,
        near_cost_advantage=near_cost_advantage,
        support_plane_suppression=support_plane_suppression,
        threshold=threshold,
        sep=sep,
    )


def _prune_sam2_mask_with_4d_and_color(
    sam2_prob: Float32Array,
    near_cost_advantage: Float32Array,
    bg_refocus_residual: Float32Array,
    near_residual: Float32Array,
    support_plane_suppression: Float32Array,
    center_rgb_u8: UInt8Image | None = None,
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

    adv_lo, adv_hi = _adaptive_bg_adv_thresholds(near_cost_advantage)
    adv_span = max(adv_hi - adv_lo, 0.010)

    bg_beats_near = np.clip((-near_cost_advantage - adv_lo) / adv_span, 0.0, 1.0).astype(np.float32)
    bg_resid_zero = np.clip((0.24 - bg_refocus_residual) / 0.14, 0.0, 1.0).astype(np.float32)
    hole_weight = (bg_beats_near * bg_resid_zero).astype(np.float32)

    if center_rgb_u8 is not None and center_rgb_u8.shape[:2] == sam_clamped.shape:
        sam_fg = sam_clamped >= 0.45
        if bool(np.any(sam_fg)):
            rgb_f = center_rgb_u8.astype(np.float32) / 255.0
            bar_anchor = sam_fg & (hole_weight < 0.35) & (near_cost_advantage >= -0.012)
            if int(bar_anchor.sum()) >= 32:
                anchor_f = bar_anchor.astype(np.float32)
                win_size = 19
                w_sum = ndimage.uniform_filter(anchor_f, size=win_size, mode="nearest")
                local_bar_rgb = np.empty_like(rgb_f)
                for ch in range(3):
                    num = ndimage.uniform_filter(
                        rgb_f[:, :, ch] * anchor_f, size=win_size, mode="nearest"
                    )
                    local_bar_rgb[:, :, ch] = num / np.maximum(w_sum, 1e-4)
                has_local_bar = w_sum >= 0.12
                color_diff = np.sqrt(
                    np.mean((rgb_f - local_bar_rgb) ** 2, axis=-1)
                ).astype(np.float32)
                slit_cand = (
                    sam_fg
                    & has_local_bar
                    & (color_diff >= 0.20)
                    & (bg_refocus_residual <= 0.45)
                    & (near_cost_advantage < -0.003)
                    & (near_residual < 0.15)
                )
                if bool(np.any(slit_cand)):
                    slit_dist = np.asarray(
                        ndimage.distance_transform_edt(slit_cand), dtype=np.float32
                    )
                    slit_labeled, n_slit = ndimage.label(slit_cand)
                    max_d_per = ndimage.maximum(
                        slit_dist, labels=slit_labeled, index=np.arange(1, n_slit + 1)
                    )
                    narrow_ids = np.nonzero(np.asarray(max_d_per, dtype=np.float32) <= 5.5)[0] + 1
                    narrow_slit = np.isin(slit_labeled, narrow_ids)
                    slit_color_w = (
                        np.clip((color_diff - 0.15) / 0.14, 0.0, 1.0)
                        * np.clip((0.50 - bg_refocus_residual) / 0.20, 0.0, 1.0)
                    ).astype(np.float32)
                    hole_weight = np.where(
                        narrow_slit,
                        np.maximum(hole_weight, slit_color_w),
                        hole_weight,
                    ).astype(np.float32, copy=False)

        hole_bin = hole_weight >= 0.35
        if bool(np.any(hole_bin)):
            h_lbl, h_num = ndimage.label(hole_bin)
            if h_num > 0:
                h_counts = np.bincount(h_lbl.ravel())
                min_hole_area = max(24, int(0.00010 * sam_clamped.shape[0] * sam_clamped.shape[1]))
                valid_holes = np.nonzero(
                    (np.arange(h_counts.size) > 0) & (h_counts >= min_hole_area)
                )[0]
                keep_hole_mask = (
                    np.isin(h_lbl, valid_holes)
                    if valid_holes.size > 0
                    else np.zeros_like(hole_bin)
                )
                hole_weight = np.where(keep_hole_mask, hole_weight, np.float32(0.0)).astype(
                    np.float32, copy=False
                )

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


def prune_sam2_mask_with_4d_physics(
    sam2_prob: Float32Array,
    near_cost_advantage: Float32Array,
    bg_refocus_residual: Float32Array,
    near_residual: Float32Array,
    support_plane_suppression: Float32Array,
) -> Float32Array:
    return _prune_sam2_mask_with_4d_and_color(
        sam2_prob=sam2_prob,
        near_cost_advantage=near_cost_advantage,
        bg_refocus_residual=bg_refocus_residual,
        near_residual=near_residual,
        support_plane_suppression=support_plane_suppression,
        center_rgb_u8=None,
    )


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
    bg_core: np.ndarray | None = None,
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
        bg_leak = (
            float(np.logical_and(fg, bg_core).sum()) / float(max(1, int(fg.sum())))
            if bg_core is not None and bool(np.any(fg))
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
            - 1.40 * bg_leak
        )
        if score > best_score:
            best_score = score
            best_prob = cand
    return best_prob


def _should_use_tiled_sam2(
    broad_fg: np.ndarray,
    height: int,
    width: int,
) -> bool:
    if height < 128 or width < 128 or not bool(np.any(broad_fg)):
        return False

    labeled, num_comp = ndimage.label(broad_fg)
    min_comp = max(48, int(0.002 * height * width))
    if num_comp == 0:
        return False
    counts = np.bincount(labeled.ravel())
    keep_ids = np.nonzero((np.arange(counts.size) > 0) & (counts >= min_comp))[0]
    if keep_ids.size == 0:
        return False

    sig_fg = np.isin(labeled, keep_ids)
    edge_w = max(4, int(0.02 * width))
    left_rows = np.any(sig_fg[:, :edge_w], axis=1)
    right_rows = np.any(sig_fg[:, width - edge_w :], axis=1)
    left_cov = float(left_rows.mean())
    right_cov = float(right_rows.mean())
    return max(left_cov, right_cov) >= 0.35


def _tile_blend_weights_1d(length: int, fade_start: int, fade_end: int) -> Float32Array:
    w = np.ones(length, dtype=np.float32)
    if fade_start > 0:
        n = min(fade_start, length)
        t = np.linspace(0.0, np.pi, n, dtype=np.float32)
        w[:n] = 0.5 * (1.0 - np.cos(t)) + 1e-3
    if fade_end > 0:
        n = min(fade_end, length)
        t = np.linspace(0.0, np.pi, n, dtype=np.float32)
        w[length - n :] = np.minimum(w[length - n :], 0.5 * (1.0 + np.cos(t)) + 1e-3)
    return w


def _predict_tile_with_component_recovery(
    tile_rgb: UInt8Image,
    sam2_segmenter: MaskPromptSegmenter,
    tile_fg: np.ndarray,
    tile_support_core: np.ndarray,
    tile_bg_core: np.ndarray,
    tile_prior_fg: np.ndarray,
    tile_suppressed: Float32Array,
    tile_near_res: Float32Array,
    tile_bg_res: Float32Array,
    tile_near_adv: Float32Array,
    tile_support: Float32Array,
    threshold: float,
    mu_bg: float,
    sep: float,
) -> Float32Array:
    tile_h, tile_w = int(tile_rgb.shape[0]), int(tile_rgb.shape[1])
    tile_prompts = _build_prompts_from_regions(
        fg_core=tile_fg,
        support_core=tile_support_core,
        bg_core=tile_bg_core,
        suppressed_closeness=tile_suppressed,
        near_residual=tile_near_res,
        bg_refocus_residual=tile_bg_res,
        near_cost_advantage=tile_near_adv,
        support_plane_suppression=tile_support,
        threshold=threshold,
        sep=sep,
        max_pos_points=10,
    )
    if not tile_prompts.point_coords and tile_prompts.box_xyxy is None:
        return np.zeros((tile_h, tile_w), dtype=np.float32)

    tile_cands = sam2_segmenter.predict_mask_candidates(
        image_rgb=tile_rgb,
        point_coords=tile_prompts.point_coords,
        point_labels=tile_prompts.point_labels,
        box_xyxy=tile_prompts.box_xyxy,
    )
    non_fg_bg = (
        tile_bg_core
        | (
            (tile_suppressed < max(0.18, threshold * 0.62))
            & (~tile_fg)
            & (tile_near_res < 0.15)
        )
    )
    tile_bg_interior = ndimage.binary_erosion(non_fg_bg, iterations=2)
    if int(tile_bg_interior.sum()) < 16:
        tile_bg_interior = non_fg_bg

    tile_prob = _select_physics_aligned_candidate(
        candidates=tile_cands,
        prompts=tile_prompts,
        physics_prior_fg=tile_prior_fg,
        support_plane_suppression=tile_support,
        bg_core=tile_bg_interior,
    )

    neg_pts = [
        pt
        for pt, lbl in zip(tile_prompts.point_coords, tile_prompts.point_labels, strict=True)
        if lbl == 0
    ]
    min_uncov_area = max(32, int(0.0018 * tile_h * tile_w))
    large_comp_area = max(96, int(0.006 * tile_h * tile_w))
    tried_mask = np.zeros((tile_h, tile_w), dtype=np.bool_)
    for _ in range(5):
        uncovered = tile_fg & (tile_prob < 0.45) & (~tried_mask)
        if int(uncovered.sum()) < min_uncov_area:
            break
        raw_lbl, n_raw = ndimage.label(uncovered)
        comp_mask: np.ndarray | None = None
        if n_raw > 0:
            raw_counts = np.bincount(raw_lbl.ravel())
            best_cid = 0
            best_weight = 0.0
            for cid in range(1, n_raw + 1):
                area = int(raw_counts[cid])
                if area < large_comp_area:
                    continue
                comp_m = raw_lbl == cid
                weight = float(area) * (0.25 + float(tile_suppressed[comp_m].mean()))
                if weight > best_weight:
                    best_weight = weight
                    best_cid = cid
            if best_cid > 0:
                comp_mask = raw_lbl == best_cid

        if comp_mask is None:
            grouped = ndimage.binary_dilation(uncovered, iterations=4)
            grp_lbl, n_grp = ndimage.label(grouped)
            best_gid = 0
            best_weight = 0.0
            for gid in range(1, n_grp + 1):
                comp_m = uncovered & (grp_lbl == gid)
                area = int(comp_m.sum())
                if area < min_uncov_area:
                    continue
                weight = float(area) * (0.25 + float(tile_suppressed[comp_m].mean()))
                if weight > best_weight:
                    best_weight = weight
                    best_gid = gid
            if best_gid > 0:
                comp_mask = uncovered & (grp_lbl == best_gid)

        if comp_mask is None:
            break

        tried_mask |= comp_mask
        comp_pos = _sample_ridge_points_per_component(
            fg_core=comp_mask,
            scores=tile_suppressed,
            max_points=8,
            min_spacing=max(6.0, 0.05 * float(min(tile_h, tile_w))),
        )
        if not comp_pos:
            continue
        cy, cx = np.nonzero(comp_mask)
        pad_x = max(4.0, 0.03 * float(tile_w))
        pad_y = max(4.0, 0.03 * float(tile_h))
        comp_box = (
            max(0.0, float(cx.min()) - pad_x),
            max(0.0, float(cy.min()) - pad_y),
            min(float(tile_w - 1), float(cx.max()) + pad_x),
            min(float(tile_h - 1), float(cy.max()) + pad_y),
        )
        comp_prompts = Sam2PromptBundle(
            point_coords=tuple(comp_pos + neg_pts),
            point_labels=tuple([1] * len(comp_pos) + [0] * len(neg_pts)),
            box_xyxy=comp_box,
        )
        comp_cands = sam2_segmenter.predict_mask_candidates(
            image_rgb=tile_rgb,
            point_coords=comp_prompts.point_coords,
            point_labels=comp_prompts.point_labels,
            box_xyxy=comp_prompts.box_xyxy,
        )
        comp_prob = _select_physics_aligned_candidate(
            candidates=comp_cands,
            prompts=comp_prompts,
            physics_prior_fg=comp_mask,
            support_plane_suppression=tile_support,
            bg_core=tile_bg_interior,
        )
        comp_fg = comp_prob >= 0.5
        bg_leak = float(np.logical_and(comp_fg, tile_bg_interior).sum()) / float(
            max(1, int(comp_fg.sum()))
        )
        leak_lim = 0.26 if int(comp_mask.sum()) < int(0.015 * tile_h * tile_w) else 0.18
        if bg_leak < leak_lim and float(comp_fg[comp_mask].mean()) > 0.25:
            tile_prob = np.maximum(tile_prob, comp_prob).astype(np.float32, copy=False)

    fg_near_zone = ndimage.binary_dilation(tile_fg | tile_prior_fg, iterations=5)
    far_bg_spill = (
        (~fg_near_zone)
        & (tile_suppressed < max(0.08, 0.70 * mu_bg))
        & (tile_near_res < 0.05)
    )
    if bool(np.any(far_bg_spill)):
        tile_prob = np.where(far_bg_spill, np.float32(0.0), tile_prob).astype(
            np.float32, copy=False
        )

    return tile_prob


def _run_sam2_with_recall(
    center_rgb_u8: UInt8Image,
    sam2_segmenter: MaskPromptSegmenter,
    prompts: Sam2PromptBundle,
    suppressed_closeness: Float32Array,
    near_residual: Float32Array,
    bg_refocus_residual: Float32Array,
    near_cost_advantage: Float32Array,
    support_plane_suppression: Float32Array,
) -> Float32Array:
    height, width = int(center_rgb_u8.shape[0]), int(center_rgb_u8.shape[1])
    otsu_fg, fg_core, support_core, bg_core, confirmed_bg, threshold, mu_bg, sep = (
        _compute_fg_bg_regions(
            suppressed_closeness=suppressed_closeness,
            near_residual=near_residual,
            bg_refocus_residual=bg_refocus_residual,
            near_cost_advantage=near_cost_advantage,
            support_plane_suppression=support_plane_suppression,
        )
    )
    broad_otsu = (
        ((suppressed_closeness >= threshold) | (near_residual >= 0.40))
        & (support_plane_suppression < 0.35)
        & (~confirmed_bg)
    )
    physics_prior_fg = fg_core | broad_otsu

    if not _should_use_tiled_sam2(broad_otsu, height, width):
        solid_prompts = _build_prompts_from_regions(
            fg_core=otsu_fg,
            support_core=support_core,
            bg_core=bg_core,
            suppressed_closeness=suppressed_closeness,
            near_residual=near_residual,
            bg_refocus_residual=bg_refocus_residual,
            near_cost_advantage=near_cost_advantage,
            support_plane_suppression=support_plane_suppression,
            threshold=threshold,
            sep=sep,
            max_pos_points=10,
        )
        active_prompts = (
            solid_prompts
            if (solid_prompts.point_coords or solid_prompts.box_xyxy is not None)
            else prompts
        )
        candidates = sam2_segmenter.predict_mask_candidates(
            image_rgb=center_rgb_u8,
            point_coords=active_prompts.point_coords,
            point_labels=active_prompts.point_labels,
            box_xyxy=active_prompts.box_xyxy,
        )
        sam_prob = _select_physics_aligned_candidate(
            candidates=candidates,
            prompts=active_prompts,
            physics_prior_fg=broad_otsu,
            support_plane_suppression=support_plane_suppression,
        )
        strong_fg_cut = max(threshold + 0.06 * sep, 0.42)
        uncovered = (
            ((suppressed_closeness >= strong_fg_cut) | (near_residual >= 0.45))
            & (support_plane_suppression < 0.15)
            & (~confirmed_bg)
            & (sam_prob < 0.45)
        )
        labeled_u, num_u = ndimage.label(uncovered)
        min_recall_area = max(64, int(0.012 * height * width))
        if num_u > 0:
            u_counts = np.bincount(labeled_u.ravel())
            large_ids = np.nonzero((np.arange(u_counts.size) > 0) & (u_counts >= min_recall_area))[
                0
            ]
            if large_ids.size > 0:
                recall_mask = np.isin(labeled_u, large_ids)
                recall_pos = _sample_ridge_points_per_component(
                    fg_core=recall_mask,
                    scores=suppressed_closeness,
                    max_points=6,
                    min_spacing=max(8.0, 0.06 * float(min(height, width))),
                )
                neg_coords = [
                    pt
                    for pt, lbl in zip(
                        active_prompts.point_coords, active_prompts.point_labels, strict=True
                    )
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
                    support_leak = float(
                        np.logical_and(recall_fg, support_plane_suppression >= 0.55).sum()
                    ) / float(max(1, int(recall_fg.sum())))
                    if support_leak < 0.20:
                        sam_prob = np.maximum(sam_prob, recall_prob).astype(
                            np.float32, copy=False
                        )
        return np.ascontiguousarray(np.clip(sam_prob, 0.0, 1.0), dtype=np.float32)

    y_mid_hi = min(height, int(round(0.58 * height)))
    y_mid_lo = max(0, int(round(0.42 * height)))
    x_mid_hi = min(width, int(round(0.58 * width)))
    x_mid_lo = max(0, int(round(0.42 * width)))
    ov_y = max(1, y_mid_hi - y_mid_lo)
    ov_x = max(1, x_mid_hi - x_mid_lo)

    tiles = (
        (0, y_mid_hi, 0, x_mid_hi, 0, ov_y, 0, ov_x),
        (0, y_mid_hi, x_mid_lo, width, 0, ov_y, ov_x, 0),
        (y_mid_lo, height, 0, x_mid_hi, ov_y, 0, 0, ov_x),
        (y_mid_lo, height, x_mid_lo, width, ov_y, 0, ov_x, 0),
    )
    prob_acc = np.zeros((height, width), dtype=np.float32)
    weight_acc = np.zeros((height, width), dtype=np.float32)

    for y0, y1, x0, x1, fy0, fy1, fx0, fx1 in tiles:
        tile_fg = fg_core[y0:y1, x0:x1]
        tile_h, tile_w = y1 - y0, x1 - x0
        if int(tile_fg.sum()) < max(16, int(0.0015 * tile_h * tile_w)):
            continue

        tile_rgb = np.ascontiguousarray(center_rgb_u8[y0:y1, x0:x1])
        tile_prob = _predict_tile_with_component_recovery(
            tile_rgb=tile_rgb,
            sam2_segmenter=sam2_segmenter,
            tile_fg=tile_fg,
            tile_support_core=support_core[y0:y1, x0:x1],
            tile_bg_core=bg_core[y0:y1, x0:x1],
            tile_prior_fg=physics_prior_fg[y0:y1, x0:x1],
            tile_suppressed=suppressed_closeness[y0:y1, x0:x1],
            tile_near_res=near_residual[y0:y1, x0:x1],
            tile_bg_res=bg_refocus_residual[y0:y1, x0:x1],
            tile_near_adv=near_cost_advantage[y0:y1, x0:x1],
            tile_support=support_plane_suppression[y0:y1, x0:x1],
            threshold=threshold,
            mu_bg=mu_bg,
            sep=sep,
        )
        wy = _tile_blend_weights_1d(tile_h, fy0, fy1)[:, None]
        wx = _tile_blend_weights_1d(tile_w, fx0, fx1)[None, :]
        w2d = (wy * wx).astype(np.float32)
        prob_acc[y0:y1, x0:x1] += w2d * tile_prob
        weight_acc[y0:y1, x0:x1] += w2d

    if float(weight_acc.max()) <= 1e-6:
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
        return np.ascontiguousarray(np.clip(sam_prob, 0.0, 1.0), dtype=np.float32)

    sam_prob = np.where(weight_acc > 1e-6, prob_acc / np.maximum(weight_acc, 1e-6), 0.0)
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
                bg_refocus_residual=bg_res_arr,
                near_cost_advantage=near_adv_arr,
                support_plane_suppression=support_arr,
            )
            prob_init = _prune_sam2_mask_with_4d_and_color(
                sam2_prob=sam2_prob,
                near_cost_advantage=near_adv_arr,
                bg_refocus_residual=bg_res_arr,
                near_residual=near_res_arr,
                support_plane_suppression=support_arr,
                center_rgb_u8=center_rgb_u8,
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
        prob_init = _prune_sam2_mask_with_4d_and_color(
            sam2_prob=raw_prob,
            near_cost_advantage=near_adv_arr,
            bg_refocus_residual=bg_res_arr,
            near_residual=near_res_arr,
            support_plane_suppression=support_arr,
            center_rgb_u8=center_rgb_u8,
        )

    rgb_t = (
        torch.from_numpy(np.ascontiguousarray(center_rgb_u8, dtype=np.float32) / 255.0)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device)
    )
    prob_t = torch.from_numpy(np.ascontiguousarray(prob_init)).unsqueeze(0).unsqueeze(0).to(device)
    radius = 1 if min(height, width) <= 640 else 2
    soft_t = guided_filter_color(rgb_t, prob_t, radius=radius, eps=5e-4)[0, 0].clamp(0.0, 1.0)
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
