from __future__ import annotations

import torch
import torch.nn.functional as F


def _box_mean(tensor: torch.Tensor, radius: int) -> torch.Tensor:
    height, width = int(tensor.shape[-2]), int(tensor.shape[-1])
    safe_radius = min(radius, max(0, min(height, width) - 1))
    if safe_radius <= 0:
        return tensor
    padded = F.pad(
        tensor,
        (safe_radius, safe_radius, safe_radius, safe_radius),
        mode="reflect",
    )
    kernel = 2 * safe_radius + 1
    return F.avg_pool2d(padded, kernel_size=kernel, stride=1)


class GuidedFilterColorContext:
    def __init__(self, guide_rgb: torch.Tensor, radius: int = 4, eps: float = 1e-3) -> None:
        self.radius = radius
        self.r = guide_rgb[:, 0:1]
        self.g = guide_rgb[:, 1:2]
        self.b = guide_rgb[:, 2:3]

        self.mean_r = _box_mean(self.r, radius)
        self.mean_g = _box_mean(self.g, radius)
        self.mean_b = _box_mean(self.b, radius)

        var_rr = _box_mean(self.r * self.r, radius) - self.mean_r * self.mean_r + eps
        var_rg = _box_mean(self.r * self.g, radius) - self.mean_r * self.mean_g
        var_rb = _box_mean(self.r * self.b, radius) - self.mean_r * self.mean_b
        var_gg = _box_mean(self.g * self.g, radius) - self.mean_g * self.mean_g + eps
        var_gb = _box_mean(self.g * self.b, radius) - self.mean_g * self.mean_b
        var_bb = _box_mean(self.b * self.b, radius) - self.mean_b * self.mean_b + eps

        inv_rr = var_gg * var_bb - var_gb * var_gb
        inv_rg = var_gb * var_rb - var_rg * var_bb
        inv_rb = var_rg * var_gb - var_gg * var_rb
        inv_gg = var_rr * var_bb - var_rb * var_rb
        inv_gb = var_rb * var_rg - var_rr * var_gb
        inv_bb = var_rr * var_gg - var_rg * var_rg

        det = (var_rr * inv_rr + var_rg * inv_rg + var_rb * inv_rb).clamp_min(1e-12)
        self.inv_rr = inv_rr / det
        self.inv_rg = inv_rg / det
        self.inv_rb = inv_rb / det
        self.inv_gg = inv_gg / det
        self.inv_gb = inv_gb / det
        self.inv_bb = inv_bb / det

    def filter(self, src: torch.Tensor) -> torch.Tensor:
        mean_p = _box_mean(src, self.radius)
        cov_rp = _box_mean(self.r * src, self.radius) - self.mean_r * mean_p
        cov_gp = _box_mean(self.g * src, self.radius) - self.mean_g * mean_p
        cov_bp = _box_mean(self.b * src, self.radius) - self.mean_b * mean_p

        a_r = self.inv_rr * cov_rp + self.inv_rg * cov_gp + self.inv_rb * cov_bp
        a_g = self.inv_rg * cov_rp + self.inv_gg * cov_gp + self.inv_gb * cov_bp
        a_b = self.inv_rb * cov_rp + self.inv_gb * cov_gp + self.inv_bb * cov_bp
        bias = mean_p - a_r * self.mean_r - a_g * self.mean_g - a_b * self.mean_b

        return (
            _box_mean(a_r, self.radius) * self.r
            + _box_mean(a_g, self.radius) * self.g
            + _box_mean(a_b, self.radius) * self.b
            + _box_mean(bias, self.radius)
        )


def guided_filter_gray(
    guide: torch.Tensor,
    src: torch.Tensor,
    radius: int = 4,
    eps: float = 1e-3,
) -> torch.Tensor:
    mean_i = _box_mean(guide, radius)
    mean_p = _box_mean(src, radius)
    cov_ip = _box_mean(guide * src, radius) - mean_i * mean_p
    var_i = _box_mean(guide * guide, radius) - mean_i * mean_i
    coeff_a = cov_ip / (var_i + eps)
    coeff_b = mean_p - coeff_a * mean_i
    return _box_mean(coeff_a, radius) * guide + _box_mean(coeff_b, radius)


def guided_filter_color(
    guide_rgb: torch.Tensor,
    src: torch.Tensor,
    radius: int = 4,
    eps: float = 1e-3,
) -> torch.Tensor:
    return GuidedFilterColorContext(guide_rgb, radius=radius, eps=eps).filter(src)
