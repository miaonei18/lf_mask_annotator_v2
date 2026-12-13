from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from core.grid import CENTER_INDEX, GRID_SIZE, ViewCoord
from core.guided_filter import GuidedFilterColorContext, guided_filter_color
from core.types import Float32Array, UInt8Image


@dataclass(frozen=True, slots=True)
class DisparityEstimationResult:
    disparity_full: Float32Array
    confidence_full: Float32Array
    sign_u: int
    sign_v: int
    aspect_uv: float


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
) -> tuple[torch.Tensor, torch.Tensor]:
    if chunk_size <= 0:
        raise ValueError(f"视差 plane-sweep 分块大小必须为正整数，收到 {chunk_size}。")
    num_views = int(views_rgb.shape[0])
    height, width = int(center_rgb.shape[-2]), int(center_rgb.shape[-1])
    device = center_rgb.device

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

        if len(raw_chunk) == chunk_size:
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
    return disp_map, confidence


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


@torch.no_grad()
def estimate_light_field_disparity(
    center_rgb_u8: UInt8Image,
    sampled_views_u8: dict[ViewCoord, UInt8Image],
    mono_closeness: Float32Array,
    device: torch.device,
    work_max_side: int = 512,
    disparity_chunk_size: int = 16,
) -> DisparityEstimationResult:
    if work_max_side < 8:
        raise ValueError(f"工作分辨率最大边长不能小于 8，收到 {work_max_side}。")
    if disparity_chunk_size <= 0:
        raise ValueError(f"视差 plane-sweep 分块大小必须为正整数，收到 {disparity_chunk_size}。")

    height, width = int(center_rgb_u8.shape[0]), int(center_rgb_u8.shape[1])
    max_side = max(height, width)
    scale = min(1.0, float(work_max_side) / float(max_side))
    work_h = max(8, int(round(height * scale)))
    work_w = max(8, int(round(width * scale)))

    center_full = _image_to_tensor(center_rgb_u8, device)
    center_work = _resize_tensor(center_full, (work_h, work_w))
    mono_full = torch.from_numpy(np.ascontiguousarray(mono_closeness, dtype=np.float32)).to(device)
    mono_work = _resize_tensor(mono_full.unsqueeze(0).unsqueeze(0), (work_h, work_w))[0, 0]

    guide_work = GuidedFilterColorContext(center_work, radius=3, eps=5e-4)

    max_disp = min(10.0, max(4.0, 0.02 * float(max(work_h, work_w))))
    max_disp = min(max_disp, float(min(work_h, work_w)) / 6.0)
    num_steps = max(17, int(round(2.0 * max_disp / 0.25)) + 1)
    candidates = torch.linspace(-max_disp, max_disp, num_steps, device=device, dtype=torch.float32)

    row_coords = [c for c in sorted(sampled_views_u8, key=lambda item: item.v) if c.du == 0]
    col_coords = [c for c in sorted(sampled_views_u8, key=lambda item: item.u) if c.dv == 0]

    work_cache: dict[ViewCoord, torch.Tensor] = {}
    for coord, img_u8 in sampled_views_u8.items():
        work_cache[coord] = _resize_tensor(_image_to_tensor(img_u8, device), (work_h, work_w))[0]

    row_views = torch.stack([work_cache[c] for c in row_coords], dim=0)
    row_du = torch.zeros(len(row_coords), device=device, dtype=torch.float32)
    row_dv = torch.tensor([float(c.dv) for c in row_coords], device=device, dtype=torch.float32)
    raw_dx, conf_x = _compute_plane_sweep(
        center_work,
        row_views,
        row_du,
        row_dv,
        candidates,
        scale_y=0.0,
        scale_x=1.0,
        guide_ctx=guide_work,
        chunk_size=disparity_chunk_size,
    )

    col_views = torch.stack([work_cache[c] for c in col_coords], dim=0)
    col_du = torch.tensor([float(c.du) for c in col_coords], device=device, dtype=torch.float32)
    col_dv = torch.zeros(len(col_coords), device=device, dtype=torch.float32)
    raw_dy, conf_y = _compute_plane_sweep(
        center_work,
        col_views,
        col_du,
        col_dv,
        candidates,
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

    disp_lf, conf_lf = _compute_plane_sweep(
        center_work,
        all_views,
        all_du,
        all_dv,
        candidates,
        scale_y=float(sign_u) * aspect_work,
        scale_x=float(sign_v),
        guide_ctx=guide_work,
        chunk_size=disparity_chunk_size,
    )

    slope, intercept = _robust_affine_align(mono_work, disp_lf, conf_lf)
    mono_aligned = slope * mono_work + intercept

    conf_scale = float(torch.quantile(conf_lf.reshape(-1), 0.80).item())
    if conf_scale > 1e-4:
        blend_w = (conf_lf / conf_scale).clamp(0.0, 1.0).pow(0.7)
        disp_work_fused = blend_w * disp_lf + (1.0 - blend_w) * mono_aligned
    else:
        disp_work_fused = disp_lf

    scale_x = float(width) / float(work_w)
    scale_y = float(height) / float(work_h)
    aspect_full = aspect_work * (scale_y / scale_x)

    disp_up = _resize_tensor(disp_work_fused.unsqueeze(0).unsqueeze(0), (height, width)) * scale_x
    conf_up = _resize_tensor(conf_lf.unsqueeze(0).unsqueeze(0), (height, width))

    disp_refined = guided_filter_color(center_full, disp_up, radius=4, eps=5e-4)[0, 0]

    return DisparityEstimationResult(
        disparity_full=disp_refined.detach().cpu().numpy().astype(np.float32, copy=False),
        confidence_full=conf_up[0, 0].detach().cpu().numpy().astype(np.float32, copy=False),
        sign_u=sign_u,
        sign_v=sign_v,
        aspect_uv=float(aspect_full),
    )
