from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from core.grid import ViewCoord
from core.guided_filter import guided_filter_color
from core.types import Float32Array, UInt8Image


def _splat_displacement_field(
    dx_t: torch.Tensor,
    dy_t: torch.Tensor,
    close_t: torch.Tensor,
    height: int,
    width: int,
    max_shift: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = dx_t.device
    pad = min(max(height, width), int(np.ceil(max_shift)) + 2)
    dx_pad = F.pad(dx_t.unsqueeze(0).unsqueeze(0), (pad, pad, pad, pad), mode="replicate")[0, 0]
    dy_pad = F.pad(dy_t.unsqueeze(0).unsqueeze(0), (pad, pad, pad, pad), mode="replicate")[0, 0]
    close_pad = F.pad(close_t.unsqueeze(0).unsqueeze(0), (pad, pad, pad, pad), mode="replicate")[
        0, 0
    ]

    pad_h, pad_w = int(dx_pad.shape[0]), int(dx_pad.shape[1])
    ys = torch.arange(pad_h, device=device, dtype=torch.float32) - float(pad)
    xs = torch.arange(pad_w, device=device, dtype=torch.float32) - float(pad)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    target_x = grid_x + dx_pad
    target_y = grid_y + dy_pad

    x0 = torch.floor(target_x).to(torch.long)
    y0 = torch.floor(target_y).to(torch.long)
    fx = target_x - x0.to(torch.float32)
    fy = target_y - y0.to(torch.float32)

    z_weight = torch.exp(close_pad.clamp(0.0, 1.0) * 16.0)
    total_pixels = height * width
    accum_w = torch.zeros(total_pixels, device=device, dtype=torch.float32)
    accum_cov = torch.zeros(total_pixels, device=device, dtype=torch.float32)
    accum_dx = torch.zeros(total_pixels, device=device, dtype=torch.float32)
    accum_dy = torch.zeros(total_pixels, device=device, dtype=torch.float32)

    dx_flat = dx_pad.reshape(-1)
    dy_flat = dy_pad.reshape(-1)
    z_flat = z_weight.reshape(-1)

    corners = (
        (x0, y0, (1.0 - fx) * (1.0 - fy)),
        (x0 + 1, y0, fx * (1.0 - fy)),
        (x0, y0 + 1, (1.0 - fx) * fy),
        (x0 + 1, y0 + 1, fx * fy),
    )

    for cx, cy, bil_w in corners:
        valid = (cx >= 0) & (cx < width) & (cy >= 0) & (cy < height)
        valid_flat = valid.reshape(-1)
        if not bool(valid_flat.any().item()):
            continue
        idx = (cy.reshape(-1)[valid_flat] * width + cx.reshape(-1)[valid_flat]).to(torch.long)
        bw = bil_w.reshape(-1)[valid_flat]
        wz = bw * z_flat[valid_flat]
        accum_cov.index_add_(0, idx, bw)
        accum_w.index_add_(0, idx, wz)
        accum_dx.index_add_(0, idx, wz * dx_flat[valid_flat])
        accum_dy.index_add_(0, idx, wz * dy_flat[valid_flat])

    valid_target = accum_w > 1e-6
    safe_w = accum_w.clamp_min(1e-6)
    target_dx = torch.where(valid_target, accum_dx / safe_w, torch.zeros_like(accum_dx)).view(
        height, width
    )
    target_dy = torch.where(valid_target, accum_dy / safe_w, torch.zeros_like(accum_dy)).view(
        height, width
    )
    coverage = accum_cov.view(height, width)
    return target_dx, target_dy, coverage


@torch.no_grad()
def propagate_masks_batch(
    center_soft_mask: Float32Array,
    propagation_disparity: Float32Array,
    closeness_norm: Float32Array,
    coords: Sequence[ViewCoord],
    sign_u: int,
    sign_v: int,
    aspect_uv: float,
    device: torch.device,
    target_rgbs_u8: Sequence[UInt8Image | None] | None = None,
) -> list[tuple[Float32Array, UInt8Image]]:
    if not coords:
        return []
    rgbs: Sequence[UInt8Image | None] = (
        target_rgbs_u8 if target_rgbs_u8 is not None else [None] * len(coords)
    )
    if len(rgbs) != len(coords):
        raise ValueError(
            f"目标视角图像数量（{len(rgbs)}）与视角坐标数量（{len(coords)}）不一致。"
        )

    identity_soft = np.clip(center_soft_mask, 0.0, 1.0).astype(np.float32, copy=False)
    identity_bin = np.where(identity_soft >= 0.5, np.uint8(255), np.uint8(0)).astype(
        np.uint8,
        copy=False,
    )

    results: list[tuple[Float32Array, UInt8Image] | None] = [None] * len(coords)
    pending_indices: list[int] = []
    for idx, coord in enumerate(coords):
        if coord.du == 0 and coord.dv == 0:
            results[idx] = (identity_soft.copy(), identity_bin.copy())
        else:
            pending_indices.append(idx)

    if not pending_indices:
        return [item for item in results if item is not None]

    height, width = int(center_soft_mask.shape[0]), int(center_soft_mask.shape[1])
    disp_t = torch.from_numpy(np.ascontiguousarray(propagation_disparity, dtype=np.float32)).to(
        device
    )
    close_t = torch.from_numpy(np.ascontiguousarray(closeness_norm, dtype=np.float32)).to(device)
    soft_t = torch.from_numpy(np.ascontiguousarray(center_soft_mask, dtype=np.float32)).to(device)

    out_y = torch.arange(height, device=device, dtype=torch.float32)
    out_x = torch.arange(width, device=device, dtype=torch.float32)
    oy_grid, ox_grid = torch.meshgrid(out_y, out_x, indexing="ij")
    denom_x = float(max(width - 1, 1))
    denom_y = float(max(height - 1, 1))

    active_indices: list[int] = []
    norm_grids: list[torch.Tensor] = []
    disoccluded_list: list[torch.Tensor] = []
    snap_positions: list[int] = []
    snap_rgbs: list[UInt8Image] = []

    for idx in pending_indices:
        coord = coords[idx]
        dx_t = disp_t * float(sign_v * coord.dv)
        dy_t = disp_t * float(sign_u * coord.du) * float(aspect_uv)
        max_shift = float(max(dx_t.abs().max().item(), dy_t.abs().max().item()))
        if max_shift <= 1e-6:
            results[idx] = (identity_soft.copy(), identity_bin.copy())
            continue

        target_dx, target_dy, coverage = _splat_displacement_field(
            dx_t=dx_t,
            dy_t=dy_t,
            close_t=close_t,
            height=height,
            width=width,
            max_shift=max_shift,
        )
        src_x = ox_grid - target_dx
        src_y = oy_grid - target_dy
        norm_grid = torch.stack(
            [2.0 * src_x / denom_x - 1.0, 2.0 * src_y / denom_y - 1.0],
            dim=-1,
        )
        batch_pos = len(active_indices)
        active_indices.append(idx)
        norm_grids.append(norm_grid)
        disoccluded_list.append(coverage < 0.05)

        rgb_img = rgbs[idx]
        if rgb_img is not None and min(height, width) >= 16:
            snap_positions.append(batch_pos)
            snap_rgbs.append(rgb_img)

    if active_indices:
        batch_len = len(active_indices)
        grid_batch = torch.stack(norm_grids, dim=0)
        disocc_batch = torch.stack(disoccluded_list, dim=0).unsqueeze(1)
        soft_src = soft_t.unsqueeze(0).unsqueeze(0).expand(batch_len, -1, -1, -1)

        pulled = F.grid_sample(
            soft_src,
            grid_batch,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        soft_warped = torch.where(disocc_batch, torch.zeros_like(pulled), pulled).clamp(0.0, 1.0)

        if snap_positions:
            rgb_stack = (
                np.stack(
                    [np.ascontiguousarray(img, dtype=np.float32) for img in snap_rgbs],
                    axis=0,
                )
                / 255.0
            )
            target_rgb_t = torch.from_numpy(rgb_stack).permute(0, 3, 1, 2).to(device=device)
            snap_idx_t = torch.tensor(snap_positions, device=device, dtype=torch.long)
            warped_subset = soft_warped.index_select(0, snap_idx_t)
            snapped = guided_filter_color(
                target_rgb_t,
                warped_subset,
                radius=2,
                eps=2e-3,
            ).clamp(0.0, 1.0)
            edge_band = ((warped_subset > 0.02) & (warped_subset < 0.98)).to(torch.float32)
            edge_band = F.max_pool2d(edge_band, kernel_size=5, stride=1, padding=2)
            blended = edge_band * snapped + (1.0 - edge_band) * warped_subset
            soft_warped = soft_warped.clone()
            soft_warped.index_copy_(0, snap_idx_t, blended)

        soft_np_batch = soft_warped[:, 0].detach().cpu().numpy().astype(np.float32, copy=False)
        for batch_pos, orig_idx in enumerate(active_indices):
            soft_np = np.ascontiguousarray(soft_np_batch[batch_pos], dtype=np.float32)
            binary_u8 = np.where(soft_np >= 0.5, np.uint8(255), np.uint8(0)).astype(
                np.uint8,
                copy=False,
            )
            results[orig_idx] = (soft_np, binary_u8)

    final_results: list[tuple[Float32Array, UInt8Image]] = []
    for item in results:
        assert item is not None
        final_results.append(item)
    return final_results


@torch.no_grad()
def propagate_mask_to_view(
    center_soft_mask: Float32Array,
    propagation_disparity: Float32Array,
    closeness_norm: Float32Array,
    coord: ViewCoord,
    sign_u: int,
    sign_v: int,
    aspect_uv: float,
    device: torch.device,
    target_rgb_u8: UInt8Image | None = None,
) -> tuple[Float32Array, UInt8Image]:
    return propagate_masks_batch(
        center_soft_mask=center_soft_mask,
        propagation_disparity=propagation_disparity,
        closeness_norm=closeness_norm,
        coords=(coord,),
        sign_u=sign_u,
        sign_v=sign_v,
        aspect_uv=aspect_uv,
        device=device,
        target_rgbs_u8=(target_rgb_u8,),
    )[0]


def soft_to_uint8(soft_mask: Float32Array) -> UInt8Image:
    clipped = np.clip(soft_mask, 0.0, 1.0)
    return np.rint(clipped * 255.0).astype(np.uint8, copy=False)


def compute_shifted_iou(
    mask_a_u8: UInt8Image,
    mask_b_u8: UInt8Image,
    shift_y: float,
    shift_x: float,
) -> float:
    height, width = int(mask_a_u8.shape[0]), int(mask_a_u8.shape[1])
    dy = int(round(shift_y))
    dx = int(round(shift_x))

    y_a0 = max(0, -dy)
    y_a1 = min(height, height - dy)
    x_a0 = max(0, -dx)
    x_a1 = min(width, width - dx)
    if y_a1 <= y_a0 or x_a1 <= x_a0:
        return 0.0

    crop_a = mask_a_u8[y_a0:y_a1, x_a0:x_a1] > 0
    crop_b = mask_b_u8[y_a0 + dy : y_a1 + dy, x_a0 + dx : x_a1 + dx] > 0
    union = int(np.logical_or(crop_a, crop_b).sum())
    if union == 0:
        return 1.0
    inter = int(np.logical_and(crop_a, crop_b).sum())
    return float(inter) / float(union)
