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
    return np.asarray(np.clip((arr - low) / span, 0.0, 1.0), dtype=np.float32)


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


def _sample_enclosed_bg_points(
    bg_core: np.ndarray,
    fg_core: np.ndarray,
    bg_score: Float32Array,
    max_comp_points: int,
    min_spacing: float,
) -> list[tuple[float, float]]:
    if max_comp_points <= 0 or not bool(np.any(bg_core)):
        return []

    height, width = int(bg_core.shape[0]), int(bg_core.shape[1])
    bg_dist = np.asarray(ndimage.distance_transform_edt(bg_core), dtype=np.float32)
    labeled, num_comp = ndimage.label(bg_core)
    if num_comp == 0:
        return []

    counts = np.bincount(labeled.ravel())
    min_bg_area = max(32, int(0.0008 * height * width))
    border_ids = set(
        np.unique(
            np.concatenate([labeled[0, :], labeled[-1, :], labeled[:, 0], labeled[:, -1]])
        ).tolist()
    )
    fg_dil = ndimage.binary_dilation(fg_core, iterations=2)

    candidates: list[tuple[int, float, tuple[float, float]]] = []
    for cid in range(1, num_comp + 1):
        area = int(counts[cid])
        if area < min_bg_area:
            continue
        comp_m = labeled == cid
        is_enclosed = 1 if cid not in border_ids else 0
        touches_fg = bool(np.any(comp_m & fg_dil))
        if not is_enclosed and not touches_fg:
            continue
        ys, xs = np.nonzero(comp_m)
        local_score = bg_dist[ys, xs] * (0.5 + np.clip(bg_score[ys, xs], 0.0, 2.0))
        best_i = int(np.argmax(local_score))
        pt = (float(xs[best_i]), float(ys[best_i]))
        candidates.append((is_enclosed, float(area), pt))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected: list[tuple[float, float]] = []
    min_sp_sq = float((0.40 * min_spacing) ** 2)
    for _, _, pt in candidates:
        if len(selected) >= max_comp_points:
            break
        if all((pt[0] - sx) ** 2 + (pt[1] - sy) ** 2 >= min_sp_sq for sx, sy in selected):
            selected.append(pt)
    return selected


def _extend_thin_wire_skeletons(
    fg_core: np.ndarray,
    center_rgb_u8: UInt8Image,
    near_cost_advantage: Float32Array,
    bg_refocus_residual: Float32Array,
    support_plane_suppression: Float32Array,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    height, width = int(fg_core.shape[0]), int(fg_core.shape[1])
    extended_mask = np.zeros((height, width), dtype=np.bool_)
    extra_points: list[tuple[float, float]] = []
    if not bool(np.any(fg_core)):
        return extended_mask, extra_points

    rgb_f = center_rgb_u8.astype(np.float32) / 255.0
    dist = np.asarray(ndimage.distance_transform_edt(fg_core), dtype=np.float32)
    labeled, num_comp = ndimage.label(fg_core)
    if num_comp == 0:
        return extended_mask, extra_points

    counts = np.bincount(labeled.ravel())
    max_trace_len = max(32, int(0.45 * max(height, width)))
    step_px = 2.0
    prompt_interval = max(14.0, 0.04 * float(min(height, width)))

    for cid in range(1, num_comp + 1):
        area = int(counts[cid])
        if area < 16 or area > int(0.08 * height * width):
            continue
        comp_m = labeled == cid
        comp_d = dist[comp_m]
        max_d = float(comp_d.max())
        med_d = float(np.median(comp_d))
        if max_d > 8.5 or med_d > 4.5:
            continue

        ys, xs = np.nonzero(comp_m)
        y_span = float(ys.max() - ys.min() + 1)
        x_span = float(xs.max() - xs.min() + 1)
        diag = float(np.hypot(x_span, y_span))
        if diag < 14.0 or (
            float(area) / max(y_span * x_span, 1.0) > 0.65
            and max(x_span, y_span) < 2.5 * min(x_span, y_span)
        ):
            continue

        cy = float(ys.mean())
        cx = float(xs.mean())
        idx1 = int(np.argmax((xs - cx) ** 2 + (ys - cy) ** 2))
        p1 = (float(xs[idx1]), float(ys[idx1]))
        idx2 = int(np.argmax((xs - p1[0]) ** 2 + (ys - p1[1]) ** 2))
        p2 = (float(xs[idx2]), float(ys[idx2]))
        half_w = max(1.5, min(3.5, med_d + 0.5))
        bg_offset = half_w + 4.5

        for ep in (p1, p2):
            local_r = max(10.0, min(24.0, 0.35 * diag))
            near_ep = ((xs - ep[0]) ** 2 + (ys - ep[1]) ** 2) <= (local_r * local_r)
            if int(near_ep.sum()) < 4:
                continue
            ly = ys[near_ep]
            lx = xs[near_ep]
            vx = ep[0] - float(lx.mean())
            vy = ep[1] - float(ly.mean())
            v_norm = float(np.hypot(vx, vy))
            if v_norm < 1.5:
                continue
            dx = vx / v_norm
            dy = vy / v_norm
            ref_rgb = np.median(rgb_f[ly, lx], axis=0).astype(np.float32)

            cur_x, cur_y = ep[0], ep[1]
            traced_dist = 0.0
            last_pt_dist = 0.0
            for _ in range(int(max_trace_len / step_px)):
                nx = cur_x + dx * step_px
                ny = cur_y + dy * step_px
                if nx < 1.0 or nx >= float(width - 2) or ny < 1.0 or ny >= float(height - 2):
                    break

                perp_x, perp_y = -dy, dx
                best_diff = 1e9
                best_x, best_y = nx, ny
                for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                    sx = int(round(nx + perp_x * off))
                    sy = int(round(ny + perp_y * off))
                    if 0 <= sx < width and 0 <= sy < height:
                        diff = float(np.sqrt(np.mean((rgb_f[sy, sx] - ref_rgb) ** 2)))
                        if diff < best_diff:
                            best_diff = diff
                            best_x = float(sx)
                            best_y = float(sy)

                ix, iy = int(round(best_x)), int(round(best_y))
                if fg_core[iy, ix]:
                    break
                if best_diff > 0.14 or support_plane_suppression[iy, ix] >= 0.40:
                    break
                if near_cost_advantage[iy, ix] < -0.015 and bg_refocus_residual[iy, ix] < 0.05:
                    break

                side_diffs: list[float] = []
                for sign in (-1.0, 1.0):
                    bx = int(np.clip(round(best_x + sign * perp_x * bg_offset), 0, width - 1))
                    by = int(np.clip(round(best_y + sign * perp_y * bg_offset), 0, height - 1))
                    side_diffs.append(float(np.sqrt(np.mean((rgb_f[by, bx] - ref_rgb) ** 2))))
                if max(side_diffs) < 0.12:
                    break

                step_vx = best_x - cur_x
                step_vy = best_y - cur_y
                step_norm = float(np.hypot(step_vx, step_vy))
                if step_norm > 0.5:
                    dx = 0.75 * dx + 0.25 * (step_vx / step_norm)
                    dy = 0.75 * dy + 0.25 * (step_vy / step_norm)
                    d_norm = max(float(np.hypot(dx, dy)), 1e-6)
                    dx /= d_norm
                    dy /= d_norm

                cur_x, cur_y = best_x, best_y
                traced_dist += step_px

                r_int = max(1, int(round(half_w)))
                y0 = max(0, iy - r_int)
                y1 = min(height, iy + r_int + 1)
                x0 = max(0, ix - r_int)
                x1 = min(width, ix + r_int + 1)
                patch = rgb_f[y0:y1, x0:x1]
                p_diff = np.sqrt(np.mean((patch - ref_rgb[None, None, :]) ** 2, axis=-1))
                extended_mask[y0:y1, x0:x1] |= (p_diff <= 0.14) & (
                    support_plane_suppression[y0:y1, x0:x1] < 0.40
                )

                if traced_dist - last_pt_dist >= prompt_interval:
                    extra_points.append((cur_x, cur_y))
                    last_pt_dist = traced_dist

            if traced_dist >= 6.0 and traced_dist - last_pt_dist >= 0.4 * prompt_interval:
                extra_points.append((cur_x, cur_y))

    return extended_mask, extra_points[:10]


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
    extra_pos_points: list[tuple[float, float]] | None = None,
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
    if extra_pos_points:
        min_extra_sq = float((0.40 * spacing) ** 2)
        for pt in extra_pos_points:
            if all((pt[0] - sx) ** 2 + (pt[1] - sy) ** 2 >= min_extra_sq for sx, sy in pos_points):
                pos_points.append(pt)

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
        bg_dist = np.asarray(ndimage.distance_transform_edt(bg_core), dtype=np.float32)
        bg_score = (
            (1.0 - suppressed_closeness)
            + 0.30 * (1.0 - bg_refocus_residual)
            + 0.25 * _robust_normalize(bg_dist)
        ).astype(np.float32)

        comp_neg = _sample_enclosed_bg_points(
            bg_core=bg_core,
            fg_core=fg_core,
            bg_score=bg_score,
            max_comp_points=6,
            min_spacing=spacing,
        )
        neg_points.extend(comp_neg)

        bg_erode = max(3, min(14, int(min_dim // 42)))
        bg_interior = ndimage.binary_erosion(bg_core, iterations=bg_erode)
        if int(bg_interior.sum()) < 16:
            bg_interior = bg_core
        global_neg = _select_farthest_points(
            bg_interior,
            bg_score,
            max_points=4,
            min_spacing=spacing,
        )
        min_neg_sq = float((0.50 * spacing) ** 2)
        for pt in global_neg:
            if all((pt[0] - sx) ** 2 + (pt[1] - sy) ** 2 >= min_neg_sq for sx, sy in neg_points):
                neg_points.append(pt)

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
            if extra_pos_points:
                ex = [p[0] for p in extra_pos_points]
                ey = [p[1] for p in extra_pos_points]
                x0 = max(0.0, min(x0, min(ex) - pad_x))
                y0 = max(0.0, min(y0, min(ey) - pad_top))
                x1 = min(float(width - 1), max(x1, max(ex) + pad_x))
                y1 = min(float(height - 1), max(y1, max(ey) + pad_bottom))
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


def _prune_sam2_mask_region_level(
    sam2_prob: Float32Array,
    near_cost_advantage: Float32Array,
    bg_refocus_residual: Float32Array,
    near_residual: Float32Array,
    support_plane_suppression: Float32Array,
    center_rgb_u8: UInt8Image | None = None,
    suppressed_closeness: Float32Array | None = None,
    mono_norm: Float32Array | None = None,
) -> tuple[Float32Array, np.ndarray]:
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

    height, width = int(sam2_prob.shape[0]), int(sam2_prob.shape[1])
    sam_clamped = np.clip(sam2_prob, 0.0, 1.0).astype(np.float32, copy=False)
    sam_fg = sam_clamped >= 0.45
    adv_lo, _ = _adaptive_bg_adv_thresholds(near_cost_advantage)

    verified_slits = np.zeros((height, width), dtype=np.bool_)
    region_holes = np.zeros((height, width), dtype=np.bool_)

    if bool(np.any(sam_fg)):
        if center_rgb_u8 is not None and center_rgb_u8.shape[:2] == (height, width):
            rgb_f = center_rgb_u8.astype(np.float32) / 255.0
            bar_anchor = (
                sam_fg & (near_cost_advantage >= -0.012) & (support_plane_suppression < 0.35)
            )
            if suppressed_closeness is not None:
                bar_anchor &= suppressed_closeness >= 0.20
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
                    & (color_diff >= 0.16)
                    & (bg_refocus_residual <= 0.48)
                    & (near_cost_advantage < 0.004)
                    & (near_residual < 0.20)
                )
                if bool(np.any(slit_cand)):
                    slit_dist = np.asarray(
                        ndimage.distance_transform_edt(slit_cand), dtype=np.float32
                    )
                    slit_lbl, n_slit = ndimage.label(slit_cand)
                    slit_counts = np.bincount(slit_lbl.ravel())
                    min_slit_area = max(10, int(0.00004 * height * width))
                    for cid in range(1, n_slit + 1):
                        if int(slit_counts[cid]) < min_slit_area:
                            continue
                        comp_m = slit_lbl == cid
                        max_d = float(slit_dist[comp_m].max())
                        if max_d > 6.5:
                            continue
                        sy, sx = np.nonzero(comp_m)
                        y_span = float(sy.max() - sy.min() + 1)
                        x_span = float(sx.max() - sx.min() + 1)
                        major_span = max(y_span, x_span)
                        if major_span < max(12.0, 2.5 * (2.0 * max_d)):
                            continue
                        if (
                            float(color_diff[comp_m].mean()) >= 0.22
                            and float(near_cost_advantage[comp_m].mean()) < -0.005
                            and float(bg_refocus_residual[comp_m].mean()) <= 0.36
                        ):
                            verified_slits |= comp_m

        if suppressed_closeness is not None and mono_norm is not None:
            non_sup = support_plane_suppression < 0.30
            vals = suppressed_closeness[non_sup] if bool(np.any(non_sup)) else suppressed_closeness
            thr, _, _ = _otsu_threshold(vals)
            close_gate = min(0.34, max(0.22, thr))
            wide_bg_cand = (
                sam_fg
                & (near_cost_advantage <= 0.008)
                & (bg_refocus_residual < 0.18)
                & (near_residual < 0.10)
                & (suppressed_closeness <= close_gate)
                & (mono_norm <= 0.35)
            )
            min_wide_area = max(24, int(0.00025 * height * width))
            adv_req = 0.007
            bg_res_req = 0.15
        else:
            wide_bg_cand = (
                sam_fg
                & (near_cost_advantage < -adv_lo)
                & (bg_refocus_residual < 0.24)
                & (near_residual < 0.12)
            )
            min_wide_area = max(12, int(0.0002 * height * width))
            adv_req = -adv_lo
            bg_res_req = 0.22

        if bool(np.any(wide_bg_cand)):
            bg_lbl, n_bg = ndimage.label(wide_bg_cand)
            bg_counts = np.bincount(bg_lbl.ravel())
            bg_dist = (
                np.asarray(ndimage.distance_transform_edt(wide_bg_cand), dtype=np.float32)
                if suppressed_closeness is not None and mono_norm is not None
                else None
            )
            for cid in range(1, n_bg + 1):
                if int(bg_counts[cid]) < min_wide_area:
                    continue
                comp_m = bg_lbl == cid
                if bg_dist is not None and float(bg_dist[comp_m].max()) < 3.5:
                    continue
                if (
                    float(near_cost_advantage[comp_m].mean()) <= adv_req
                    and float(bg_refocus_residual[comp_m].mean()) < bg_res_req
                ):
                    region_holes |= comp_m

    all_holes = verified_slits | region_holes
    support_gate = np.clip((support_plane_suppression - 0.35) / 0.40, 0.0, 1.0).astype(np.float32)
    pruned = sam_clamped * (1.0 - support_gate)
    if bool(np.any(all_holes)):
        pruned = np.where(all_holes, np.float32(0.0), pruned).astype(np.float32, copy=False)

    return np.ascontiguousarray(np.clip(pruned, 0.0, 1.0), dtype=np.float32), verified_slits


def prune_sam2_mask_with_4d_physics(
    sam2_prob: Float32Array,
    near_cost_advantage: Float32Array,
    bg_refocus_residual: Float32Array,
    near_residual: Float32Array,
    support_plane_suppression: Float32Array,
) -> Float32Array:
    pruned, _ = _prune_sam2_mask_region_level(
        sam2_prob=sam2_prob,
        near_cost_advantage=near_cost_advantage,
        bg_refocus_residual=bg_refocus_residual,
        near_residual=near_residual,
        support_plane_suppression=support_plane_suppression,
    )
    return pruned


def _cleanup_tiny_fragments(
    fg_bool: np.ndarray,
    verified_slits: np.ndarray | None = None,
) -> np.ndarray:
    height, width = int(fg_bool.shape[0]), int(fg_bool.shape[1])
    cleaned = fg_bool.copy()

    min_fg_area = max(24, int(0.00018 * height * width))
    fg_lbl, n_fg = ndimage.label(cleaned)
    if n_fg > 0:
        counts = np.bincount(fg_lbl.ravel())
        keep_ids = np.nonzero((np.arange(counts.size) > 0) & (counts >= min_fg_area))[0]
        if keep_ids.size > 0:
            cleaned = np.isin(fg_lbl, keep_ids)

    min_hole_area = max(28, int(0.00045 * height * width))
    bg_lbl, n_bg = ndimage.label(~cleaned)
    if n_bg > 0:
        bg_counts = np.bincount(bg_lbl.ravel())
        border_ids = set(
            np.unique(
                np.concatenate([bg_lbl[0, :], bg_lbl[-1, :], bg_lbl[:, 0], bg_lbl[:, -1]])
            ).tolist()
        )
        fill_ids: list[int] = []
        for cid in range(1, n_bg + 1):
            if cid in border_ids or int(bg_counts[cid]) >= min_hole_area:
                continue
            if verified_slits is not None and bool(np.any((bg_lbl == cid) & verified_slits)):
                continue
            fill_ids.append(cid)
        if fill_ids:
            cleaned |= np.isin(bg_lbl, np.asarray(fill_ids, dtype=bg_lbl.dtype))

    return cleaned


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


def _run_unified_sam2_pipeline(
    center_rgb_u8: UInt8Image,
    sam2_segmenter: MaskPromptSegmenter,
    suppressed_closeness: Float32Array,
    near_residual: Float32Array,
    bg_refocus_residual: Float32Array,
    near_cost_advantage: Float32Array,
    support_plane_suppression: Float32Array,
) -> Float32Array | None:
    height, width = int(center_rgb_u8.shape[0]), int(center_rgb_u8.shape[1])
    _, fg_core, support_core, bg_core, confirmed_bg, threshold, _, sep = _compute_fg_bg_regions(
        suppressed_closeness=suppressed_closeness,
        near_residual=near_residual,
        bg_refocus_residual=bg_refocus_residual,
        near_cost_advantage=near_cost_advantage,
        support_plane_suppression=support_plane_suppression,
    )
    extended_wire_mask, wire_pos_points = _extend_thin_wire_skeletons(
        fg_core=fg_core,
        center_rgb_u8=center_rgb_u8,
        near_cost_advantage=near_cost_advantage,
        bg_refocus_residual=bg_refocus_residual,
        support_plane_suppression=support_plane_suppression,
    )

    main_prompts = _build_prompts_from_regions(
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
        max_pos_points=14,
        extra_pos_points=wire_pos_points,
    )
    if not main_prompts.point_coords and main_prompts.box_xyxy is None:
        return None

    broad_otsu = (
        ((suppressed_closeness >= threshold) | (near_residual >= 0.40))
        & (support_plane_suppression < 0.35)
        & (~confirmed_bg)
    )
    physics_prior_fg = fg_core | broad_otsu | extended_wire_mask
    non_fg_bg = (
        bg_core
        | (
            (suppressed_closeness < max(0.18, threshold * 0.62))
            & (~fg_core)
            & (~extended_wire_mask)
            & (near_residual < 0.15)
        )
    )
    bg_interior = ndimage.binary_erosion(non_fg_bg, iterations=2)
    if int(bg_interior.sum()) < 16:
        bg_interior = non_fg_bg

    candidates = sam2_segmenter.predict_mask_candidates(
        image_rgb=center_rgb_u8,
        point_coords=main_prompts.point_coords,
        point_labels=main_prompts.point_labels,
        box_xyxy=main_prompts.box_xyxy,
    )
    sam_prob = _select_physics_aligned_candidate(
        candidates=candidates,
        prompts=main_prompts,
        physics_prior_fg=physics_prior_fg,
        support_plane_suppression=support_plane_suppression,
        bg_core=bg_interior,
    )

    neg_pts = [
        pt
        for pt, lbl in zip(main_prompts.point_coords, main_prompts.point_labels, strict=True)
        if lbl == 0
    ]
    recall_target = fg_core | extended_wire_mask
    min_uncov_area = max(32, int(0.0008 * height * width))
    large_comp_area = max(96, int(0.005 * height * width))
    cluster_radius = max(40, int(0.16 * max(height, width)))
    tried_mask = np.zeros((height, width), dtype=np.bool_)

    for _ in range(20):
        uncovered = recall_target & (sam_prob < 0.45) & (~tried_mask)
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
                weight = float(area) * (0.25 + float(suppressed_closeness[comp_m].mean()))
                if weight > best_weight:
                    best_weight = weight
                    best_cid = cid
            if best_cid > 0:
                comp_mask = raw_lbl == best_cid

        if comp_mask is None:
            grouped = ndimage.binary_dilation(uncovered, iterations=5)
            grp_lbl, n_grp = ndimage.label(grouped)
            best_gid = 0
            best_weight = 0.0
            for gid in range(1, n_grp + 1):
                comp_m = uncovered & (grp_lbl == gid)
                area = int(comp_m.sum())
                if area < min_uncov_area:
                    continue
                weight = float(area) * (0.25 + float(suppressed_closeness[comp_m].mean()))
                if weight > best_weight:
                    best_weight = weight
                    best_gid = gid
            if best_gid > 0:
                comp_mask = uncovered & (grp_lbl == best_gid)

        if comp_mask is None:
            break

        cy, cx = np.nonzero(comp_mask)
        box_area = int((cy.max() - cy.min() + 1) * (cx.max() - cx.min() + 1))
        if box_area > int(0.20 * height * width):
            comp_dist = np.asarray(ndimage.distance_transform_edt(comp_mask), dtype=np.float32)
            seed_scores = suppressed_closeness[cy, cx] + 0.35 * _robust_normalize(comp_dist)[cy, cx]
            seed_i = int(np.argmax(seed_scores))
            sy_c, sx_c = int(cy[seed_i]), int(cx[seed_i])
            win_y0 = max(0, sy_c - cluster_radius)
            win_y1 = min(height, sy_c + cluster_radius + 1)
            win_x0 = max(0, sx_c - cluster_radius)
            win_x1 = min(width, sx_c + cluster_radius + 1)
            local_mask = np.zeros_like(comp_mask)
            local_mask[win_y0:win_y1, win_x0:win_x1] = comp_mask[win_y0:win_y1, win_x0:win_x1]
            if int(local_mask.sum()) >= min_uncov_area:
                comp_mask = local_mask
                cy, cx = np.nonzero(comp_mask)

        comp_pos = _sample_ridge_points_per_component(
            fg_core=comp_mask,
            scores=suppressed_closeness,
            max_points=6,
            min_spacing=max(6.0, 0.04 * float(min(height, width))),
        )
        if not comp_pos:
            tried_mask |= comp_mask
            continue
        pad_x = max(4.0, 0.03 * float(width))
        pad_y = max(4.0, 0.03 * float(height))
        bx0 = max(0.0, float(cx.min()) - pad_x)
        by0 = max(0.0, float(cy.min()) - pad_y)
        bx1 = min(float(width - 1), float(cx.max()) + pad_x)
        by1 = min(float(height - 1), float(cy.max()) + pad_y)

        crop_pad_x = max(32, int(0.20 * (bx1 - bx0)))
        crop_pad_y = max(32, int(0.20 * (by1 - by0)))
        crop_x0 = max(0, int(np.floor(bx0)) - crop_pad_x)
        crop_y0 = max(0, int(np.floor(by0)) - crop_pad_y)
        crop_x1 = min(width, int(np.ceil(bx1)) + crop_pad_x + 1)
        crop_y1 = min(height, int(np.ceil(by1)) + crop_pad_y + 1)
        if (crop_y1 - crop_y0) < 32 or (crop_x1 - crop_x0) < 32:
            crop_x0, crop_y0, crop_x1, crop_y1 = 0, 0, width, height

        mid_x = 0.5 * (bx0 + bx1)
        mid_y = 0.5 * (by0 + by1)
        comp_excl = ndimage.binary_dilation(comp_mask, iterations=12)
        local_neg = [
            pt
            for pt in neg_pts
            if (bx0 <= pt[0] <= bx1)
            and (by0 <= pt[1] <= by1)
            and not comp_excl[
                int(np.clip(round(pt[1]), 0, height - 1)),
                int(np.clip(round(pt[0]), 0, width - 1)),
            ]
        ]
        if len(local_neg) > 2:
            local_neg = sorted(
                local_neg, key=lambda p: (p[0] - mid_x) ** 2 + (p[1] - mid_y) ** 2
            )[:2]

        crop_pos = [(px - float(crop_x0), py - float(crop_y0)) for px, py in comp_pos]
        crop_neg = [(nx - float(crop_x0), ny - float(crop_y0)) for nx, ny in local_neg]
        crop_box = (
            bx0 - float(crop_x0),
            by0 - float(crop_y0),
            bx1 - float(crop_x0),
            by1 - float(crop_y0),
        )
        comp_prompts = Sam2PromptBundle(
            point_coords=tuple(crop_pos + crop_neg),
            point_labels=tuple([1] * len(crop_pos) + [0] * len(crop_neg)),
            box_xyxy=crop_box,
        )
        crop_rgb = np.ascontiguousarray(center_rgb_u8[crop_y0:crop_y1, crop_x0:crop_x1])
        crop_comp = comp_mask[crop_y0:crop_y1, crop_x0:crop_x1]
        crop_prior = physics_prior_fg[crop_y0:crop_y1, crop_x0:crop_x1]
        crop_support = support_plane_suppression[crop_y0:crop_y1, crop_x0:crop_x1]
        crop_bg = bg_interior[crop_y0:crop_y1, crop_x0:crop_x1]

        comp_cands = sam2_segmenter.predict_mask_candidates(
            image_rgb=crop_rgb,
            point_coords=comp_prompts.point_coords,
            point_labels=comp_prompts.point_labels,
            box_xyxy=comp_prompts.box_xyxy,
        )
        crop_prob = _select_physics_aligned_candidate(
            candidates=comp_cands,
            prompts=comp_prompts,
            physics_prior_fg=crop_prior,
            support_plane_suppression=crop_support,
            bg_core=crop_bg,
        )
        crop_fg = crop_prob >= 0.5
        bg_leak = float(np.logical_and(crop_fg, crop_bg).sum()) / float(max(1, int(crop_fg.sum())))
        support_leak = float(np.logical_and(crop_fg, crop_support >= 0.55).sum()) / float(
            max(1, int(crop_fg.sum()))
        )
        leak_lim = 0.24 if int(comp_mask.sum()) < int(0.015 * height * width) else 0.16
        cov = float(crop_fg[crop_comp].mean())
        min_cov = 0.15 if bg_leak < 0.05 else 0.25
        if bg_leak < leak_lim and support_leak < 0.20 and cov > min_cov:
            sam_prob[crop_y0:crop_y1, crop_x0:crop_x1] = np.maximum(
                sam_prob[crop_y0:crop_y1, crop_x0:crop_x1], crop_prob
            ).astype(np.float32, copy=False)
            covered_now = np.zeros_like(comp_mask)
            covered_now[crop_y0:crop_y1, crop_x0:crop_x1] = crop_comp & crop_fg
            tried_mask |= covered_now
        else:
            tried_mask |= comp_mask

    if bool(np.any(extended_wire_mask)):
        sam_seed = ndimage.binary_dilation(sam_prob >= 0.5, iterations=2)
        ext_lbl, n_ext = ndimage.label(extended_wire_mask)
        if n_ext > 0:
            connected_ids = np.unique(ext_lbl[extended_wire_mask & sam_seed])
            connected_ids = connected_ids[connected_ids > 0]
            if connected_ids.size > 0:
                wire_fill = np.isin(ext_lbl, connected_ids) & (support_plane_suppression < 0.35)
                sam_prob = np.where(wire_fill, np.maximum(sam_prob, np.float32(0.90)), sam_prob)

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

    raw_prob: Float32Array | None = None
    if sam2_segmenter is not None:
        raw_prob = _run_unified_sam2_pipeline(
            center_rgb_u8=center_rgb_u8,
            sam2_segmenter=sam2_segmenter,
            suppressed_closeness=suppressed_closeness,
            near_residual=near_res_arr,
            bg_refocus_residual=bg_res_arr,
            near_cost_advantage=near_adv_arr,
            support_plane_suppression=support_arr,
        )

    if raw_prob is None:
        non_support = support_arr < 0.30
        threshold, mu_bg, mu_fg = _otsu_threshold(
            suppressed_closeness[non_support] if bool(np.any(non_support)) else suppressed_closeness
        )
        separation = max(mu_fg - mu_bg, 0.08)
        sigma = max(0.03, 0.12 * separation)
        logits = np.clip((suppressed_closeness - threshold) / sigma, -20.0, 20.0)
        raw_prob = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32, copy=False)

    prob_init, verified_slits = _prune_sam2_mask_region_level(
        sam2_prob=raw_prob,
        near_cost_advantage=near_adv_arr,
        bg_refocus_residual=bg_res_arr,
        near_residual=near_res_arr,
        support_plane_suppression=support_arr,
        center_rgb_u8=center_rgb_u8,
        suppressed_closeness=suppressed_closeness,
        mono_norm=mono_norm,
    )

    init_fg = prob_init >= 0.5
    cleaned_init = _cleanup_tiny_fragments(init_fg, verified_slits=verified_slits)
    prob_init = np.where(
        cleaned_init,
        np.maximum(prob_init, np.float32(0.85)),
        np.minimum(prob_init, np.float32(0.10)),
    ).astype(np.float32, copy=False)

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

    fg_bool = _cleanup_tiny_fragments(soft_np >= 0.5, verified_slits=verified_slits)
    soft_np = np.where(
        fg_bool,
        np.maximum(soft_np, np.float32(0.502)),
        np.minimum(soft_np, np.float32(0.498)),
    ).astype(np.float32, copy=False)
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
