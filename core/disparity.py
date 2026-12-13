from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from core.grid import CENTER_INDEX, GRID_SIZE, ViewCoord
from core.guided_filter import GuidedFilterColorContext
from core.types import Float32Array, UInt8Image


@dataclass(frozen=True, slots=True)
class DisparityEstimationResult:
    disparity_full: Float32Array
    confidence_full: Float32Array
    sign_u: int
    sign_v: int
    aspect_uv: float
    bg_disparity: float
    bg_refocus_residual_full: Float32Array
    near_residual_full: Float32Array
    near_cost_advantage_full: Float32Array
    support_plane_suppression_full: Float32Array


def sample_angular_coords() -> tuple[ViewCoord, ...]:
    coords: set[ViewCoord] = set()
    for idx in range(GRID_SIZE):
        if idx != CENTER_INDEX:
            coords.add(ViewCoord(u=CENTER_INDEX, v=idx))
            coords.add(ViewCoord(u=idx, v=CENTER_INDEX))
            coords.add(ViewCoord(u=idx, v=idx))
            coords.add(ViewCoord(u=idx, v=GRID_SIZE - 1 - idx))
    return tuple(sorted(coords, key=lambda c: (c.u, c.v)))


def _image_to_tensor(image_rgb: UInt8Image, device: torch.device) -> torch.Tensor:
    arr = np.ascontiguousarray(image_rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device)


def _resize_tensor(tensor: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if int(tensor.shape[-2]) == size[0] and int(tensor.shape[-1]) == size[1]:
        return tensor
    return F.interpolate(tensor, size=size, mode="bilinear", align_corners=False)


def _sobel_gradients(rgb: torch.Tensor) -> torch.Tensor:
    gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
    padded = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=rgb.dtype,
        device=rgb.device,
    ).view(1, 1, 3, 3) / 8.0
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=rgb.dtype,
        device=rgb.device,
    ).view(1, 1, 3, 3) / 8.0
    gx = F.conv2d(padded, kx)
    gy = F.conv2d(padded, ky)
    return torch.cat([gx, gy], dim=1)


def _compute_plane_sweep(
    center_rgb: torch.Tensor,
    views_rgb: torch.Tensor,
    du_vec: torch.Tensor,
    dv_vec: torch.Tensor,
    candidates: torch.Tensor,
    scale_y: float,
    scale_x: float,
    guide_ctx: GuidedFilterColorContext,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_views = int(views_rgb.shape[0])
    height, width = int(center_rgb.shape[-2]), int(center_rgb.shape[-1])
    device = center_rgb.device
    safe_chunk_size = max(1, int(chunk_size))

    center_grad = _sobel_gradients(center_rgb)
    views_grad = _sobel_gradients(views_rgb)
    grad_mag = torch.sqrt((center_grad[:, 0] ** 2 + center_grad[:, 1] ** 2).clamp_min(1e-12))[0]

    ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(num_views, -1, -1, -1)

    denom_x = float(max(width - 1, 1))
    denom_y = float(max(height - 1, 1))
    keep_k = max(2, min(num_views, (num_views + 1) // 2))

    cost_slices: list[torch.Tensor] = []
    raw_chunk: list[torch.Tensor] = []

    for disp_val in candidates.tolist():
        shift_x = (dv_vec * (scale_x * disp_val) * (2.0 / denom_x)).view(num_views, 1, 1)
        shift_y = (du_vec * (scale_y * disp_val) * (2.0 / denom_y)).view(num_views, 1, 1)
        sample_grid = base_grid.clone()
        sample_grid[..., 0] = sample_grid[..., 0] + shift_x
        sample_grid[..., 1] = sample_grid[..., 1] + shift_y

        in_bounds = (
            (sample_grid[..., 0] >= -1.0)
            & (sample_grid[..., 0] <= 1.0)
            & (sample_grid[..., 1] >= -1.0)
            & (sample_grid[..., 1] <= 1.0)
        )

        warped_rgb = F.grid_sample(
            views_rgb,
            sample_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        warped_grad = F.grid_sample(
            views_grad,
            sample_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

        color_err = (warped_rgb - center_rgb).abs().mean(dim=1).clamp_max(0.25)
        grad_err = (warped_grad - center_grad).abs().mean(dim=1).clamp_max(0.15)
        per_view_cost = 0.65 * color_err + 0.35 * grad_err
        per_view_cost = torch.where(in_bounds, per_view_cost, torch.full_like(per_view_cost, 0.35))

        sorted_cost, _ = torch.sort(per_view_cost, dim=0)
        trimmed_cost = sorted_cost[:keep_k].mean(dim=0, keepdim=True)
        raw_chunk.append(trimmed_cost)

        if len(raw_chunk) == safe_chunk_size:
            stacked = torch.cat(raw_chunk, dim=0).unsqueeze(0)
            cost_slices.append(guide_ctx.filter(stacked)[0])
            raw_chunk.clear()

    if raw_chunk:
        stacked = torch.cat(raw_chunk, dim=0).unsqueeze(0)
        cost_slices.append(guide_ctx.filter(stacked)[0])

    cost_vol = torch.cat(cost_slices, dim=0)
    num_disp = int(cost_vol.shape[0])
    step = float(candidates[1] - candidates[0]) if num_disp > 1 else 0.0

    best_cost, best_idx = torch.min(cost_vol, dim=0)
    disp_map = candidates[best_idx]

    if num_disp >= 3:
        idx_prev = (best_idx - 1).clamp(0, num_disp - 1)
        idx_next = (best_idx + 1).clamp(0, num_disp - 1)
        c_prev = cost_vol.gather(0, idx_prev.unsqueeze(0))[0]
        c_next = cost_vol.gather(0, idx_next.unsqueeze(0))[0]
        denom = 2.0 * (c_prev - 2.0 * best_cost + c_next)
        interior = (best_idx > 0) & (best_idx < num_disp - 1) & (denom > 1e-6)
        offset = torch.where(
            interior,
            ((c_prev - c_next) / denom.clamp_min(1e-6)).clamp(-0.5, 0.5),
            torch.zeros_like(best_cost),
        )
        disp_map = disp_map + offset * step

    median_cost = cost_vol.median(dim=0).values
    cost_margin = ((median_cost - best_cost) / (median_cost + 1e-4)).clamp(0.0, 1.0)
    grad_scale = float(torch.quantile(grad_mag.reshape(-1), 0.85).item())
    tex_weight = (grad_mag / max(grad_scale, 1e-4)).clamp(0.0, 1.0)
    confidence = (cost_margin * tex_weight).clamp(0.0, 1.0)
    return disp_map, confidence, cost_vol


def _weighted_correlation(x: torch.Tensor, y: torch.Tensor, weights: torch.Tensor) -> float:
    w = weights.reshape(-1).clamp_min(0.0)
    w_sum = float(w.sum().item())
    if w_sum <= 1e-6:
        return 0.0
    xv = x.reshape(-1)
    yv = y.reshape(-1)
    mean_x = (w * xv).sum() / w_sum
    mean_y = (w * yv).sum() / w_sum
    dx = xv - mean_x
    dy = yv - mean_y
    var_x = float((w * dx * dx).sum().item())
    var_y = float((w * dy * dy).sum().item())
    if var_x <= 1e-10 or var_y <= 1e-10:
        return 0.0
    cov = float((w * dx * dy).sum().item())
    return cov / float(np.sqrt(var_x * var_y))


def _estimate_aspect_uv(
    aligned_dx: torch.Tensor,
    aligned_dy: torch.Tensor,
    conf_x: torch.Tensor,
    conf_y: torch.Tensor,
) -> float:
    joint_w = (conf_x * conf_y).reshape(-1)
    if float(joint_w.max().item()) <= 1e-4:
        return 1.0
    thresh = float(torch.quantile(joint_w, 0.70).item())
    mask = joint_w >= max(thresh, 1e-4)
    if int(mask.sum().item()) < 32:
        return 1.0
    dx = aligned_dx.reshape(-1)[mask]
    dy = aligned_dy.reshape(-1)[mask]
    mad_x = float((dx - dx.median()).abs().median().item())
    mad_y = float((dy - dy.median()).abs().median().item())
    if mad_x <= 0.15 or mad_y <= 0.15:
        return 1.0
    ratio = mad_y / mad_x
    return float(np.clip(ratio, 0.5, 2.0))


def _robust_affine_align(
    source: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[float, float]:
    x = source.reshape(-1)
    y = target.reshape(-1)
    base_w = weights.reshape(-1).clamp_min(0.0)
    if float(base_w.sum().item()) <= 1e-5:
        return 0.0, float(y.median().item())

    w = base_w.clone()
    slope = 0.0
    intercept = float(y.median().item())

    for _ in range(5):
        w_sum = w.sum().clamp_min(1e-8)
        mx = (w * x).sum() / w_sum
        my = (w * y).sum() / w_sum
        dx = x - mx
        dy = y - my
        denom = float((w * dx * dx).sum().item())
        if denom <= 1e-8:
            slope = 0.0
            intercept = float(my.item())
            break
        raw_slope = float((w * dx * dy).sum().item()) / denom
        slope = max(0.0, raw_slope)
        intercept = float((my - slope * mx).item())
        residual = (y - (slope * x + intercept)).abs()
        scale = float(torch.quantile(residual, 0.70).item())
        delta = max(scale, 0.1)
        huber = torch.where(residual <= delta, torch.ones_like(residual), delta / residual)
        w = base_w * huber

    return slope, intercept


def _build_fine_candidates(
    coarse_disp: torch.Tensor,
    coarse_conf: torch.Tensor,
    max_disp: float,
) -> torch.Tensor:
    flat_conf = coarse_conf.reshape(-1)
    conf_thr = max(0.05, float(torch.quantile(flat_conf, 0.50).item()))
    rel_mask = coarse_conf >= conf_thr
    vals = coarse_disp[rel_mask] if int(rel_mask.sum().item()) >= 64 else coarse_disp.reshape(-1)
    d_lo = float(torch.quantile(vals, 0.02).item())
    d_hi = float(torch.quantile(vals, 0.98).item())
    span = max(d_hi - d_lo, 0.25)
    fine_step = max(0.03, min(0.15, span / 48.0))
    pad = max(0.25, 0.22 * span)
    fine_lo = max(-max_disp, d_lo - pad)
    fine_hi = min(max_disp, d_hi + pad)
    min_range = max(0.60, 4.0 * fine_step)
    if fine_hi - fine_lo < min_range:
        mid = 0.5 * (fine_lo + fine_hi)
        fine_lo = max(-max_disp, mid - 0.5 * min_range)
        fine_hi = min(max_disp, mid + 0.5 * min_range)
    num_fine = max(21, min(141, int(round((fine_hi - fine_lo) / fine_step)) + 1))
    return torch.linspace(
        fine_lo,
        fine_hi,
        num_fine,
        device=coarse_disp.device,
        dtype=torch.float32,
    )


def _diffuse_edge_disparity(
    center_work: torch.Tensor,
    disp_lf: torch.Tensor,
    conf_lf: torch.Tensor,
    mono_work: torch.Tensor,
    num_iters: int = 36,
) -> tuple[torch.Tensor, torch.Tensor]:
    height, width = int(disp_lf.shape[0]), int(disp_lf.shape[1])
    rgb = center_work[0]
    luma = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    far_dark_bg = (mono_work < 0.30) & (luma < 0.045) & (conf_lf < 0.04)
    padded_rgb = F.pad(center_work, (1, 1, 1, 1), mode="replicate")[0]

    offsets = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )
    two_sigma_sq = 2.0 * (0.032**2)
    edge_barrier_sq = 0.0055
    affinities: list[torch.Tensor] = []
    for dy, dx in offsets:
        nb_rgb = padded_rgb[:, 1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
        diff_sq = ((rgb - nb_rgb) ** 2).sum(dim=0)
        aff = torch.where(
            (diff_sq <= edge_barrier_sq) & (~far_dark_bg),
            torch.exp(-diff_sq / two_sigma_sq),
            torch.zeros_like(diff_sq),
        )
        affinities.append(aff)

    conf_p75 = float(torch.quantile(conf_lf.reshape(-1), 0.75).item())
    seed_thr = max(0.06, min(0.18, 0.65 * conf_p75))
    w0 = torch.where(conf_lf >= seed_thr, conf_lf, torch.zeros_like(conf_lf))
    if float(w0.max().item()) <= 1e-6:
        return disp_lf, conf_lf

    u = disp_lf.clone()
    c = w0.clone()
    u_anchor = w0 * disp_lf
    decay = 0.945

    for _ in range(num_iters):
        pad_u = F.pad(u.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate")[0, 0]
        pad_c = F.pad(c.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate")[0, 0]
        nb_w = torch.zeros_like(w0)
        nb_u = torch.zeros_like(w0)
        max_reach = torch.zeros_like(w0)
        for (dy, dx), aff in zip(offsets, affinities, strict=True):
            c_nb = pad_c[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
            u_nb = pad_u[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
            w_nb = aff * c_nb
            nb_w = nb_w + w_nb
            nb_u = nb_u + w_nb * u_nb
            max_reach = torch.maximum(max_reach, w_nb)
        denom = w0 + nb_w
        u = torch.where(denom > 1e-5, (u_anchor + nb_u) / denom.clamp_min(1e-5), u)
        c = torch.maximum(w0, decay * max_reach)

    c_gated = torch.where(c >= 0.04, c, torch.zeros_like(c))
    return u, c_gated


def _estimate_bg_disparity_and_margin(
    center_work: torch.Tensor,
    disp_lf: torch.Tensor,
    conf_lf: torch.Tensor,
    mono_work: torch.Tensor,
    candidates: torch.Tensor,
) -> tuple[float, float, float]:
    far_q35 = float(torch.quantile(mono_work.reshape(-1), 0.35).item())
    far_thresh = min(far_q35, 0.30)
    far_mask = mono_work <= far_thresh
    if int(far_mask.sum().item()) < 64:
        far_mask = mono_work <= far_q35
    far_textured = far_mask & (conf_lf >= 0.08)
    rgb = center_work[0]
    luma = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    far_luma_med = (
        float(torch.quantile(luma[far_mask], 0.50).item()) if bool(far_mask.any().item()) else 0.0
    )
    tex_ratio = 0.15 if far_luma_med < 0.08 else 0.05
    min_textured_far = max(64, int(tex_ratio * int(far_mask.sum().item())))

    disp_span = float(
        (torch.quantile(disp_lf.reshape(-1), 0.98) - torch.quantile(disp_lf.reshape(-1), 0.02))
        .clamp_min(0.15)
        .item()
    )
    if int(far_textured.sum().item()) >= min_textured_far:
        far_disps = disp_lf[far_textured]
        bg_disp = float(torch.quantile(far_disps, 0.45).item())
        bg_iqr = float(
            (torch.quantile(far_disps, 0.75) - torch.quantile(far_disps, 0.25)).item()
        )
    else:
        tex_all = conf_lf >= 0.08
        if int(tex_all.sum().item()) >= 64:
            tex_p02 = float(torch.quantile(disp_lf[tex_all], 0.02).item())
            bg_disp = tex_p02 - max(0.35, 0.45 * disp_span)
        elif bool(far_mask.any().item()):
            bg_disp = float(torch.quantile(disp_lf[far_mask], 0.10).item()) - 0.35
        else:
            bg_disp = float(torch.quantile(disp_lf.reshape(-1), 0.05).item()) - 0.35
        bg_iqr = 0.35

    step = float((candidates[1] - candidates[0]).item()) if int(candidates.numel()) > 1 else 0.05
    bg_margin = max(step * 1.25, min(0.80, max(bg_iqr * 0.55, 0.22 * disp_span)))
    return bg_disp, bg_margin, step


def _compute_axis_min_k_errors_chunked(
    center_full: torch.Tensor,
    sampled_views_u8: dict[ViewCoord, UInt8Image],
    coords: list[ViewCoord],
    bg_disp_full: float,
    near_disp_map: torch.Tensor,
    scale_y_full: float,
    scale_x_full: float,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    height, width = int(center_full.shape[-2]), int(center_full.shape[-1])
    device = center_full.device
    num_views = len(coords)
    if num_views == 0:
        zeros = torch.zeros((height, width), device=device, dtype=torch.float32)
        return zeros, zeros

    k_keep = max(1, min(5, max(2, num_views // 3 + 1), num_views))
    view_chunk = max(1, min(int(chunk_size), 6))

    ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    base_grid_1 = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)

    inv_x = 2.0 / float(max(width - 1, 1))
    inv_y = 2.0 / float(max(height - 1, 1))
    near_d_3d = near_disp_map.unsqueeze(0)

    best_bg: torch.Tensor | None = None
    best_near: torch.Tensor | None = None

    for start in range(0, num_views, view_chunk):
        batch_coords = coords[start : start + view_chunk]
        n_b = len(batch_coords)
        batch_views = torch.cat(
            [_image_to_tensor(sampled_views_u8[c], device) for c in batch_coords],
            dim=0,
        )
        du_b = torch.tensor(
            [float(c.du) for c in batch_coords], device=device, dtype=torch.float32
        ).view(n_b, 1, 1)
        dv_b = torch.tensor(
            [float(c.dv) for c in batch_coords], device=device, dtype=torch.float32
        ).view(n_b, 1, 1)

        base_b = base_grid_1.expand(n_b, -1, -1, -1)

        bg_grid = base_b.clone()
        bg_grid[..., 0] = bg_grid[..., 0] + dv_b * (scale_x_full * bg_disp_full * inv_x)
        bg_grid[..., 1] = bg_grid[..., 1] + du_b * (scale_y_full * bg_disp_full * inv_y)
        in_bg = (
            (bg_grid[..., 0] >= -1.0)
            & (bg_grid[..., 0] <= 1.0)
            & (bg_grid[..., 1] >= -1.0)
            & (bg_grid[..., 1] <= 1.0)
        )
        warped_bg = F.grid_sample(
            batch_views,
            bg_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        err_bg = (warped_bg - center_full).abs().mean(dim=1)
        err_bg = torch.where(in_bg, err_bg, torch.ones_like(err_bg))

        near_grid = base_b.clone()
        near_grid[..., 0] = near_grid[..., 0] + dv_b * (scale_x_full * inv_x) * near_d_3d
        near_grid[..., 1] = near_grid[..., 1] + du_b * (scale_y_full * inv_y) * near_d_3d
        in_near = (
            (near_grid[..., 0] >= -1.0)
            & (near_grid[..., 0] <= 1.0)
            & (near_grid[..., 1] >= -1.0)
            & (near_grid[..., 1] <= 1.0)
        )
        warped_near = F.grid_sample(
            batch_views,
            near_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        err_near = (warped_near - center_full).abs().mean(dim=1)
        err_near = torch.where(in_near, err_near, torch.ones_like(err_near))

        cand_bg = err_bg if best_bg is None else torch.cat([best_bg, err_bg], dim=0)
        cand_near = err_near if best_near is None else torch.cat([best_near, err_near], dim=0)
        kk = min(k_keep, int(cand_bg.shape[0]))
        best_bg = torch.topk(cand_bg, k=kk, dim=0, largest=False, sorted=True).values
        best_near = torch.topk(cand_near, k=kk, dim=0, largest=False, sorted=True).values

    assert best_bg is not None and best_near is not None
    return best_bg.mean(dim=0), best_near.mean(dim=0)


def _compute_fullres_refocus_and_advantage(
    center_full: torch.Tensor,
    sampled_views_u8: dict[ViewCoord, UInt8Image],
    row_coords: list[ViewCoord],
    col_coords: list[ViewCoord],
    disp_full_raw: torch.Tensor,
    bg_disp_full: float,
    bg_margin_full: float,
    step_full: float,
    scale_y_full: float,
    scale_x_full: float,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    near_floor = bg_disp_full + min(bg_margin_full, 0.35)
    fg_p98 = float(torch.quantile(disp_full_raw.reshape(-1), 0.98).item())
    near_ceil = max(fg_p98, near_floor + max(step_full, 0.10))
    near_disp_map = disp_full_raw.clamp(min=near_floor, max=near_ceil)

    eb_r, en_r = _compute_axis_min_k_errors_chunked(
        center_full=center_full,
        sampled_views_u8=sampled_views_u8,
        coords=row_coords,
        bg_disp_full=bg_disp_full,
        near_disp_map=near_disp_map,
        scale_y_full=scale_y_full,
        scale_x_full=scale_x_full,
        chunk_size=chunk_size,
    )
    eb_c, en_c = _compute_axis_min_k_errors_chunked(
        center_full=center_full,
        sampled_views_u8=sampled_views_u8,
        coords=col_coords,
        bg_disp_full=bg_disp_full,
        near_disp_map=near_disp_map,
        scale_y_full=scale_y_full,
        scale_x_full=scale_x_full,
        chunk_size=chunk_size,
    )

    eps = 0.015
    rel_r = (eb_r - en_r) / (eb_r + en_r + eps)
    rel_c = (eb_c - en_c) / (eb_c + en_c + eps)

    bg_mismatch_r = ((eb_r - 0.012) / 0.016).clamp(0.0, 1.0)
    bg_mismatch_c = ((eb_c - 0.012) / 0.016).clamp(0.0, 1.0)
    pos_r = rel_r.clamp_min(0.0) * ((0.055 - en_r) / 0.035).clamp(0.0, 1.0) * bg_mismatch_r
    pos_c = rel_c.clamp_min(0.0) * ((0.055 - en_c) / 0.035).clamp(0.0, 1.0) * bg_mismatch_c
    fg_adv = torch.maximum(pos_r, pos_c)

    near_mismatch_r = ((en_r - 1.25 * eb_r - 0.0018) / 0.012).clamp(0.0, 1.0)
    near_mismatch_c = ((en_c - 1.25 * eb_c - 0.0018) / 0.012).clamp(0.0, 1.0)
    neg_r = rel_r.clamp_max(0.0) * ((0.08 - eb_r) / 0.05).clamp(0.0, 1.0) * near_mismatch_r
    neg_c = rel_c.clamp_max(0.0) * ((0.08 - eb_c) / 0.05).clamp(0.0, 1.0) * near_mismatch_c
    bg_adv = torch.minimum(neg_r, neg_c)

    eb_min = torch.minimum(eb_r, eb_c)
    eb_max = torch.maximum(eb_r, eb_c)
    en_min = torch.minimum(en_r, en_c)
    en_max = torch.maximum(en_r, en_c)

    cross_slit_neg = -(
        ((en_max - eb_min) / (en_max + eb_min + 0.02)).clamp(0.0, 1.0)
        * ((0.045 - eb_min) / 0.030).clamp(0.0, 1.0)
        * ((en_max - 0.040) / 0.025).clamp(0.0, 1.0)
    )
    bg_adv = torch.where(
        (fg_adv < 0.06) | (eb_min < en_min),
        torch.minimum(bg_adv, 0.85 * cross_slit_neg),
        bg_adv,
    )

    slit_bg_wins = (bg_adv < -0.012) & (eb_min < en_min)
    near_adv_full = torch.where(
        slit_bg_wins,
        bg_adv,
        torch.where(fg_adv > 0.08, fg_adv, fg_adv + bg_adv),
    ) * 0.30
    bg_res_full = (eb_min / 0.18).clamp(0.0, 1.0)

    fg_res_signal = (eb_max / 0.18).clamp(0.0, 1.0)
    near_disp_gate = (
        (disp_full_raw - (bg_disp_full + 0.75 * bg_margin_full))
        / max(step_full, 0.45 * bg_margin_full)
    ).clamp(0.0, 1.0)
    near_cost_gate = ((near_adv_full - 0.008) / 0.025).clamp(0.0, 1.0)
    near_res_full = (fg_res_signal * near_disp_gate * near_cost_gate).clamp(0.0, 1.0)
    return bg_res_full, near_res_full, near_adv_full


def suppress_bottom_depth_ramp(
    depth_map: Float32Array,
    rgb_u8: UInt8Image | None = None,
) -> Float32Array:
    if depth_map.ndim != 2:
        raise ValueError(f"深度图必须是二维数组，收到 shape={depth_map.shape}。")
    height, width = int(depth_map.shape[0]), int(depth_map.shape[1])
    if height < 8 or width < 8:
        return np.zeros((height, width), dtype=np.float32)
    if not bool(np.isfinite(depth_map).all()):
        raise ValueError("深度图包含非有限数值（NaN/Inf）。")

    z = np.asarray(depth_map, dtype=np.float32)
    low = float(np.percentile(z, 1.0))
    high = float(np.percentile(z, 99.0))
    span = high - low
    if span <= 1e-5:
        return np.zeros((height, width), dtype=np.float32)
    z_norm = np.clip((z - low) / span, 0.0, 1.0).astype(np.float32, copy=False)

    smooth_sigma = max(1.0, float(min(height, width)) / 96.0)
    z_smooth = ndimage.gaussian_filter(z_norm, sigma=smooth_sigma).astype(np.float32, copy=False)

    dy_px = ndimage.sobel(z_smooth, axis=0) / 8.0
    dx_px = ndimage.sobel(z_smooth, axis=1) / 8.0
    dy_norm = dy_px * float(max(height - 1, 1))
    laplacian = np.abs(ndimage.laplace(z_smooth))

    y_coords = np.linspace(0.0, 1.0, height, dtype=np.float32)
    x_coords = np.linspace(0.0, 1.0, width, dtype=np.float32)
    yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")

    bottom_start = int(0.68 * height)
    bottom_end = max(bottom_start + 4, int(0.94 * height))
    bottom_lap_thresh = max(
        0.002,
        float(np.percentile(laplacian[bottom_start:bottom_end, :], 75.0)),
    )
    ramp_seed_mask = (
        (yy >= 0.68)
        & (yy <= 0.94)
        & (dy_norm >= 0.25)
        & (dy_norm <= 4.5)
        & (laplacian <= bottom_lap_thresh)
        & (np.abs(dx_px) * float(max(width - 1, 1)) <= 3.0 * np.maximum(dy_norm, 0.25))
    )

    seed_ys, seed_xs = np.nonzero(ramp_seed_mask)
    if seed_ys.size < max(24, int(0.03 * height * width)):
        return np.zeros((height, width), dtype=np.float32)

    pts_y = yy[seed_ys, seed_xs]
    pts_x = xx[seed_ys, seed_xs]
    pts_z = z_smooth[seed_ys, seed_xs]

    max_eval = 1500
    if pts_y.size > max_eval:
        stride = max(1, pts_y.size // max_eval)
        eval_y = pts_y[::stride]
        eval_x = pts_x[::stride]
        eval_z = pts_z[::stride]
    else:
        eval_y, eval_x, eval_z = pts_y, pts_x, pts_z

    sample_n = min(18, eval_y.size)
    sample_idx = np.linspace(0, eval_y.size - 1, sample_n, dtype=np.intp)
    best_params: tuple[float, float, float] | None = None
    best_score = -1.0
    inlier_tol = 0.035

    for i in range(sample_n):
        idx_a = int(sample_idx[i])
        for j in range(i + 1, sample_n):
            idx_b = int(sample_idx[j])
            for k in range(j + 1, sample_n):
                idx_c = int(sample_idx[k])
                mat = np.array(
                    [
                        [eval_y[idx_a], eval_x[idx_a], 1.0],
                        [eval_y[idx_b], eval_x[idx_b], 1.0],
                        [eval_y[idx_c], eval_x[idx_c], 1.0],
                    ],
                    dtype=np.float64,
                )
                det = float(np.linalg.det(mat))
                if abs(det) < 1e-4:
                    continue
                rhs = np.array([eval_z[idx_a], eval_z[idx_b], eval_z[idx_c]], dtype=np.float64)
                try:
                    params = np.linalg.solve(mat, rhs)
                except np.linalg.LinAlgError:
                    continue
                slope_y, slope_x, bias = float(params[0]), float(params[1]), float(params[2])
                if slope_y < 0.25 or slope_y > 4.5 or abs(slope_x) > 1.8 * slope_y:
                    continue
                pred = slope_y * eval_y + slope_x * eval_x + bias
                resid = np.abs(eval_z - pred)
                inliers = resid <= inlier_tol
                soft_inlier = float(np.maximum(0.0, 1.0 - resid / inlier_tol).sum())
                score = float(inliers.sum()) + soft_inlier
                if score > best_score:
                    best_score = score
                    best_params = (slope_y, slope_x, bias)

    if best_params is None:
        return np.zeros((height, width), dtype=np.float32)

    slope_y, slope_x, bias = best_params
    design = np.stack([eval_y, eval_x, np.ones_like(eval_y)], axis=1).astype(np.float64)
    target_vec = eval_z.astype(np.float64)
    for _ in range(5):
        pred = design @ np.array([slope_y, slope_x, bias], dtype=np.float64)
        resid = np.abs(target_vec - pred)
        delta = 0.025
        weights = np.where(resid <= delta, 1.0, delta / np.maximum(resid, 1e-6))
        weights = np.where(resid <= 0.08, weights, 0.0)
        if float(weights.sum()) < 16.0:
            break
        w_design = design * weights[:, None]
        lhs = w_design.T @ design + 1e-8 * np.eye(3, dtype=np.float64)
        rhs_vec = w_design.T @ target_vec
        try:
            refined = np.linalg.solve(lhs, rhs_vec)
        except np.linalg.LinAlgError:
            break
        slope_y, slope_x, bias = float(refined[0]), float(refined[1]), float(refined[2])

    if slope_y < 0.25 or slope_y > 4.5 or abs(slope_x) > 1.8 * slope_y:
        return np.zeros((height, width), dtype=np.float32)

    plane_z = (slope_y * yy + slope_x * xx + bias).astype(np.float32)
    signed_diff = z_norm - plane_z
    abs_resid = np.abs(signed_diff)

    bottom_band = (yy >= 0.78) & (yy <= 0.95)
    bottom_inliers = bottom_band & (abs_resid <= 0.05) & (dy_norm >= 0.12)
    bottom_coverage = float(bottom_inliers.sum()) / float(max(1, int(bottom_band.sum())))
    if bottom_coverage < 0.15:
        return np.zeros((height, width), dtype=np.float32)

    candidate_plane = (
        (yy >= 0.56)
        & (abs_resid <= 0.055)
        & (signed_diff <= 0.032)
        & ((dy_norm >= 0.10) | (yy >= 0.90))
    )
    if rgb_u8 is not None and rgb_u8.shape[:2] == (height, width):
        gray = (
            0.299 * rgb_u8[:, :, 0].astype(np.float32)
            + 0.587 * rgb_u8[:, :, 1].astype(np.float32)
            + 0.114 * rgb_u8[:, :, 2].astype(np.float32)
        ) / 255.0
        rgb_grad = np.hypot(
            ndimage.sobel(gray, axis=0) / 8.0,
            ndimage.sobel(gray, axis=1) / 8.0,
        )
        edge_cut = max(0.06, float(np.percentile(rgb_grad, 90.0)))
        candidate_plane = candidate_plane & ((rgb_grad <= edge_cut) | (yy >= 0.94))

    labeled, num_comp = ndimage.label(candidate_plane)
    if num_comp == 0:
        return np.zeros((height, width), dtype=np.float32)

    bottom_rows = labeled[max(0, height - max(4, int(0.04 * height))) :, :]
    bottom_labels = set(np.unique(bottom_rows).tolist()) - {0}
    if not bottom_labels:
        return np.zeros((height, width), dtype=np.float32)

    connected_plane = np.isin(labeled, list(bottom_labels))
    connected_plane = ndimage.binary_closing(connected_plane, iterations=2)
    connected_plane = connected_plane & (yy >= 0.54) & (signed_diff <= 0.045)
    bottom_strip_fit = (yy >= 0.92) & (abs_resid <= 0.085) & (signed_diff <= 0.06)
    connected_plane = connected_plane | bottom_strip_fit

    if int(connected_plane.sum()) < max(32, int(0.02 * height * width)):
        return np.zeros((height, width), dtype=np.float32)

    plane_conf = np.clip(1.0 - abs_resid / 0.085, 0.0, 1.0).astype(np.float32)
    plane_conf = np.where(bottom_strip_fit, np.maximum(plane_conf, np.float32(0.85)), plane_conf)
    suppression = np.where(connected_plane, plane_conf, np.float32(0.0)).astype(
        np.float32,
        copy=False,
    )
    suppression = ndimage.gaussian_filter(suppression, sigma=1.0).astype(np.float32, copy=False)
    suppression = np.where(bottom_strip_fit, np.maximum(suppression, np.float32(0.85)), suppression)
    return np.ascontiguousarray(np.clip(suppression, 0.0, 1.0), dtype=np.float32)


@torch.no_grad()
def estimate_light_field_disparity(
    center_rgb_u8: UInt8Image,
    sampled_views_u8: dict[ViewCoord, UInt8Image],
    mono_closeness: Float32Array,
    device: torch.device,
    work_max_side: int = 512,
    disparity_chunk_size: int = 16,
) -> DisparityEstimationResult:
    height, width = int(center_rgb_u8.shape[0]), int(center_rgb_u8.shape[1])
    max_side = max(height, width)
    safe_work_max_side = max(16, int(work_max_side))
    scale = min(1.0, float(safe_work_max_side) / float(max_side))
    work_h = max(8, int(round(height * scale)))
    work_w = max(8, int(round(width * scale)))

    center_full = _image_to_tensor(center_rgb_u8, device)
    center_work = _resize_tensor(center_full, (work_h, work_w))
    mono_full = torch.from_numpy(np.ascontiguousarray(mono_closeness, dtype=np.float32)).to(device)
    mono_work = _resize_tensor(mono_full.unsqueeze(0).unsqueeze(0), (work_h, work_w))[0, 0]

    guide_work = GuidedFilterColorContext(center_work, radius=2, eps=5e-4)

    max_disp = min(8.0, max(4.0, 0.02 * float(max(work_h, work_w))))
    max_disp = min(max_disp, float(min(work_h, work_w)) / 6.0)
    num_coarse = max(21, int(round(2.0 * max_disp / 0.20)) + 1)
    coarse_candidates = torch.linspace(
        -max_disp, max_disp, num_coarse, device=device, dtype=torch.float32
    )

    work_cache: dict[ViewCoord, torch.Tensor] = {}
    for coord, img_u8 in sampled_views_u8.items():
        view_t = _resize_tensor(_image_to_tensor(img_u8, device), (work_h, work_w))[0]
        if float(view_t.mean().item()) > 1e-3:
            work_cache[coord] = view_t

    if not work_cache:
        for coord, img_u8 in sampled_views_u8.items():
            work_cache[coord] = _resize_tensor(_image_to_tensor(img_u8, device), (work_h, work_w))[
                0
            ]

    row_coords = [c for c in sorted(work_cache, key=lambda item: item.v) if c.du == 0]
    col_coords = [c for c in sorted(work_cache, key=lambda item: item.u) if c.dv == 0]
    if not row_coords:
        row_coords = [c for c in sorted(sampled_views_u8, key=lambda item: item.v) if c.du == 0]
        for c in row_coords:
            work_cache[c] = _resize_tensor(
                _image_to_tensor(sampled_views_u8[c], device), (work_h, work_w)
            )[0]
    if not col_coords:
        col_coords = [c for c in sorted(sampled_views_u8, key=lambda item: item.u) if c.dv == 0]
        for c in col_coords:
            work_cache[c] = _resize_tensor(
                _image_to_tensor(sampled_views_u8[c], device), (work_h, work_w)
            )[0]

    row_views = torch.stack([work_cache[c] for c in row_coords], dim=0)
    row_du = torch.zeros(len(row_coords), device=device, dtype=torch.float32)
    row_dv = torch.tensor([float(c.dv) for c in row_coords], device=device, dtype=torch.float32)
    raw_dx, conf_x, _ = _compute_plane_sweep(
        center_work,
        row_views,
        row_du,
        row_dv,
        coarse_candidates,
        scale_y=0.0,
        scale_x=1.0,
        guide_ctx=guide_work,
        chunk_size=disparity_chunk_size,
    )

    col_views = torch.stack([work_cache[c] for c in col_coords], dim=0)
    col_du = torch.tensor([float(c.du) for c in col_coords], device=device, dtype=torch.float32)
    col_dv = torch.zeros(len(col_coords), device=device, dtype=torch.float32)
    raw_dy, conf_y, _ = _compute_plane_sweep(
        center_work,
        col_views,
        col_du,
        col_dv,
        coarse_candidates,
        scale_y=1.0,
        scale_x=0.0,
        guide_ctx=guide_work,
        chunk_size=disparity_chunk_size,
    )

    corr_v = _weighted_correlation(raw_dx, mono_work, conf_x)
    corr_u = _weighted_correlation(raw_dy, mono_work, conf_y)
    sign_v = 1 if corr_v >= 0.0 else -1
    sign_u = 1 if corr_u >= 0.0 else -1

    aspect_work = _estimate_aspect_uv(sign_v * raw_dx, sign_u * raw_dy, conf_x, conf_y)

    all_coords = sorted(work_cache.keys(), key=lambda c: (c.u, c.v))
    all_views = torch.stack([work_cache[c] for c in all_coords], dim=0)
    all_du = torch.tensor([float(c.du) for c in all_coords], device=device, dtype=torch.float32)
    all_dv = torch.tensor([float(c.dv) for c in all_coords], device=device, dtype=torch.float32)

    aligned_scale_y = float(sign_u) * aspect_work
    aligned_scale_x = float(sign_v)
    coarse_disp, coarse_conf, _ = _compute_plane_sweep(
        center_work,
        all_views,
        all_du,
        all_dv,
        coarse_candidates,
        scale_y=aligned_scale_y,
        scale_x=aligned_scale_x,
        guide_ctx=guide_work,
        chunk_size=disparity_chunk_size,
    )
    fine_candidates = _build_fine_candidates(coarse_disp, coarse_conf, max_disp=max_disp)
    disp_lf, conf_lf, _ = _compute_plane_sweep(
        center_work,
        all_views,
        all_du,
        all_dv,
        fine_candidates,
        scale_y=aligned_scale_y,
        scale_x=aligned_scale_x,
        guide_ctx=guide_work,
        chunk_size=disparity_chunk_size,
    )

    disp_diffused, conf_diffused = _diffuse_edge_disparity(
        center_work=center_work,
        disp_lf=disp_lf,
        conf_lf=conf_lf,
        mono_work=mono_work,
    )

    slope, intercept = _robust_affine_align(mono_work, disp_lf, conf_lf)
    mono_aligned = slope * mono_work + intercept

    conf_scale = float(torch.quantile(conf_lf.reshape(-1), 0.80).item())
    if conf_scale > 1e-4:
        eff_conf = torch.maximum(conf_lf, conf_diffused)
        blend_w = (eff_conf / conf_scale).clamp(0.0, 1.0).pow(0.7)
        disp_work_fused = blend_w * disp_diffused + (1.0 - blend_w) * mono_aligned
    else:
        disp_work_fused = disp_diffused

    bg_disp_work, bg_margin_work, step_work = _estimate_bg_disparity_and_margin(
        center_work=center_work,
        disp_lf=disp_work_fused,
        conf_lf=conf_lf,
        mono_work=mono_work,
        candidates=fine_candidates,
    )
    fused_p45 = float(torch.quantile(disp_work_fused.reshape(-1), 0.45).item())
    bg_disp_work = float(min(bg_disp_work, fused_p45))

    center_work_u8 = (
        (center_work[0].permute(1, 2, 0).detach().cpu().numpy() * 255.0)
        .clip(0.0, 255.0)
        .astype(np.uint8)
    )
    mono_work_np = mono_work.detach().cpu().numpy().astype(np.float32, copy=False)
    disp_work_np = disp_work_fused.detach().cpu().numpy().astype(np.float32, copy=False)
    disp_span_work = float(np.percentile(disp_work_np, 99.0) - np.percentile(disp_work_np, 1.0))
    if disp_span_work > 0.25:
        d_low = float(np.percentile(disp_work_np, 1.0))
        d_norm_work = np.clip((disp_work_np - d_low) / disp_span_work, 0.0, 1.0).astype(
            np.float32
        )
        ramp_source = (0.35 * d_norm_work + 0.65 * mono_work_np).astype(np.float32)
    else:
        ramp_source = mono_work_np

    support_work_np = suppress_bottom_depth_ramp(ramp_source, rgb_u8=center_work_u8)
    support_work_t = torch.from_numpy(support_work_np).to(device=device)

    scale_x = float(width) / float(work_w)
    scale_y = float(height) / float(work_h)
    aspect_full = aspect_work * (scale_y / scale_x)

    disp_up = _resize_tensor(disp_work_fused.unsqueeze(0).unsqueeze(0), (height, width)) * scale_x
    conf_up = _resize_tensor(conf_lf.unsqueeze(0).unsqueeze(0), (height, width))
    support_up = _resize_tensor(support_work_t.unsqueeze(0).unsqueeze(0), (height, width))

    guide_full = GuidedFilterColorContext(center_full, radius=2, eps=5e-4)
    disp_refined = guide_full.filter(disp_up)[0, 0]
    support_refined = torch.maximum(
        guide_full.filter(support_up)[0, 0].clamp(0.0, 1.0),
        torch.where(support_up[0, 0] >= 0.80, support_up[0, 0], torch.zeros_like(support_up[0, 0])),
    )

    bg_disp_full = float(bg_disp_work * scale_x)
    bg_margin_full = float(bg_margin_work * scale_x)
    step_full = float(step_work * scale_x)
    bg_res_full, near_res_full, near_adv_full = _compute_fullres_refocus_and_advantage(
        center_full=center_full,
        sampled_views_u8=sampled_views_u8,
        row_coords=row_coords,
        col_coords=col_coords,
        disp_full_raw=disp_refined,
        bg_disp_full=bg_disp_full,
        bg_margin_full=bg_margin_full,
        step_full=step_full,
        scale_y_full=float(sign_u) * float(aspect_full),
        scale_x_full=float(sign_v),
        chunk_size=disparity_chunk_size,
    )

    return DisparityEstimationResult(
        disparity_full=disp_refined.detach().cpu().numpy().astype(np.float32, copy=False),
        confidence_full=conf_up[0, 0].detach().cpu().numpy().astype(np.float32, copy=False),
        sign_u=sign_u,
        sign_v=sign_v,
        aspect_uv=float(aspect_full),
        bg_disparity=bg_disp_full,
        bg_refocus_residual_full=bg_res_full.detach().cpu().numpy().astype(np.float32, copy=False),
        near_residual_full=near_res_full.detach().cpu().numpy().astype(np.float32, copy=False),
        near_cost_advantage_full=near_adv_full.detach()
        .cpu()
        .numpy()
        .astype(np.float32, copy=False),
        support_plane_suppression_full=support_refined.detach()
        .cpu()
        .numpy()
        .astype(np.float32, copy=False),
    )
