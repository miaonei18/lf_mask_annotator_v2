from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from core.grid import ViewCoord
from core.guided_filter import guided_filter_color
from core.types import Float32Array, UInt8Image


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
    if coord.du == 0 and coord.dv == 0:
        soft_clamped = np.clip(center_soft_mask, 0.0, 1.0).astype(np.float32, copy=False)
        binary_u8 = np.where(soft_clamped >= 0.5, np.uint8(255), np.uint8(0)).astype(
            np.uint8,
            copy=False,
        )
        return soft_clamped, binary_u8

    height, width = int(center_soft_mask.shape[0]), int(center_soft_mask.shape[1])
    disp_t = torch.from_numpy(np.ascontiguousarray(propagation_disparity, dtype=np.float32)).to(
        device
    )
    close_t = torch.from_numpy(np.ascontiguousarray(closeness_norm, dtype=np.float32)).to(device)
    soft_t = torch.from_numpy(np.ascontiguousarray(center_soft_mask, dtype=np.float32)).to(device)

    dx_t = disp_t * float(sign_v * coord.dv)
    dy_t = disp_t * float(sign_u * coord.du) * float(aspect_uv)

    max_shift = float(max(dx_t.abs().max().item(), dy_t.abs().max().item()))
    if max_shift <= 1e-6:
        soft_clamped = np.clip(center_soft_mask, 0.0, 1.0).astype(np.float32, copy=False)
        binary_u8 = np.where(soft_clamped >= 0.5, np.uint8(255), np.uint8(0)).astype(
            np.uint8,
            copy=False,
        )
        return soft_clamped, binary_u8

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

    out_y = torch.arange(height, device=device, dtype=torch.float32)
    out_x = torch.arange(width, device=device, dtype=torch.float32)
    oy_grid, ox_grid = torch.meshgrid(out_y, out_x, indexing="ij")

    src_x = ox_grid - target_dx
    src_y = oy_grid - target_dy
    denom_x = float(max(width - 1, 1))
    denom_y = float(max(height - 1, 1))
    norm_grid = torch.stack(
        [2.0 * src_x / denom_x - 1.0, 2.0 * src_y / denom_y - 1.0],
        dim=-1,
    ).unsqueeze(0)

    pulled = F.grid_sample(
        soft_t.unsqueeze(0).unsqueeze(0),
        norm_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )[0, 0]

    disoccluded = coverage < 0.05
    soft_warped = torch.where(disoccluded, torch.zeros_like(pulled), pulled).clamp(0.0, 1.0)

    if target_rgb_u8 is not None and min(height, width) >= 16:
        target_rgb_t = (
            torch.from_numpy(np.ascontiguousarray(target_rgb_u8, dtype=np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device)
        )
        snapped = guided_filter_color(
            target_rgb_t,
            soft_warped.unsqueeze(0).unsqueeze(0),
            radius=2,
            eps=2e-3,
        )[0, 0].clamp(0.0, 1.0)
        edge_band = ((soft_warped > 0.02) & (soft_warped < 0.98)).to(torch.float32)
        edge_band = F.max_pool2d(
            edge_band.unsqueeze(0).unsqueeze(0),
            kernel_size=5,
            stride=1,
            padding=2,
        )[0, 0]
        soft_warped = edge_band * snapped + (1.0 - edge_band) * soft_warped

    soft_np = soft_warped.detach().cpu().numpy().astype(np.float32, copy=False)
    binary_u8 = np.where(soft_np >= 0.5, np.uint8(255), np.uint8(0)).astype(np.uint8, copy=False)
    return soft_np, binary_u8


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
