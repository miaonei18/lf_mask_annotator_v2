from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from core.guided_filter import guided_filter_color
from core.types import Float32Array, UInt8Image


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


def _extrapolate_foreground_boundary_disparity(
    disparity: torch.Tensor,
    soft_mask: torch.Tensor,
) -> torch.Tensor:
    fg_core = (soft_mask >= 0.5).to(disparity.dtype)
    fg_band = (soft_mask > 0.05) & (soft_mask < 0.95)
    min_val = float(disparity.min().item()) - 1.0
    masked_disp = torch.where(fg_core > 0.5, disparity, torch.full_like(disparity, min_val))
    local_fg_max = F.max_pool2d(
        masked_disp.unsqueeze(0).unsqueeze(0),
        kernel_size=5,
        stride=1,
        padding=2,
    )[0, 0]
    has_fg_neighbor = local_fg_max > (min_val + 0.5)
    return torch.where(fg_band & has_fg_neighbor, torch.maximum(disparity, local_fg_max), disparity)


@torch.no_grad()
def segment_center_occlusion(
    center_rgb_u8: UInt8Image,
    disparity_full: Float32Array,
    mono_closeness: Float32Array,
    device: torch.device,
) -> CenterSegmentationResult:
    disp_norm = _robust_normalize(disparity_full)
    mono_norm = _robust_normalize(mono_closeness)

    disp_span = float(np.percentile(disparity_full, 99.0) - np.percentile(disparity_full, 1.0))
    if disp_span > 0.25:
        closeness = (0.65 * disp_norm + 0.35 * mono_norm).astype(np.float32, copy=False)
    else:
        closeness = mono_norm

    threshold, mu_bg, mu_fg = _otsu_threshold(closeness)
    separation = max(mu_fg - mu_bg, 0.08)
    sigma = max(0.03, 0.12 * separation)

    logits = np.clip((closeness - threshold) / sigma, -20.0, 20.0)
    prob_init = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32, copy=False)

    rgb_t = (
        torch.from_numpy(np.ascontiguousarray(center_rgb_u8, dtype=np.float32) / 255.0)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device)
    )
    prob_t = torch.from_numpy(prob_init).unsqueeze(0).unsqueeze(0).to(device=device)
    radius = max(3, min(8, min(int(center_rgb_u8.shape[0]), int(center_rgb_u8.shape[1])) // 24))
    soft_t = guided_filter_color(rgb_t, prob_t, radius=radius, eps=1e-3)[0, 0].clamp(0.0, 1.0)

    disp_t = torch.from_numpy(np.ascontiguousarray(disparity_full, dtype=np.float32)).to(device)
    prop_disp_t = _extrapolate_foreground_boundary_disparity(disp_t, soft_t)

    soft_np = soft_t.detach().cpu().numpy().astype(np.float32, copy=False)
    fg_bool = soft_np >= 0.5
    bg_bool = ~fg_bool
    binary_u8 = np.where(fg_bool, np.uint8(255), np.uint8(0)).astype(np.uint8, copy=False)

    fg_ratio = float(fg_bool.mean())
    fg_disp = float(disparity_full[fg_bool].mean()) if np.any(fg_bool) else 0.0
    bg_disp = float(disparity_full[bg_bool].mean()) if np.any(bg_bool) else 0.0
    fg_depth = float(mono_norm[fg_bool].mean()) if np.any(fg_bool) else 0.0
    bg_depth = float(mono_norm[bg_bool].mean()) if np.any(bg_bool) else 0.0

    return CenterSegmentationResult(
        soft_mask=soft_np,
        binary_mask_u8=binary_u8,
        propagation_disparity=prop_disp_t.detach().cpu().numpy().astype(np.float32, copy=False),
        closeness_norm=closeness,
        foreground_ratio=fg_ratio,
        center_foreground_disparity=fg_disp,
        center_background_disparity=bg_disp,
        center_foreground_depth_score=fg_depth,
        center_background_depth_score=bg_depth,
    )
