from __future__ import annotations

import csv
import io
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from core.grid import EXPECTED_VIEW_COUNT

ManifestMaskMode = Literal["binary", "soft", "both", "none"]

MANIFEST_COLUMNS: tuple[str, ...] = (
    "scene_name",
    "view_count",
    "resolution",
    "mask_mode",
    "effective_profile",
    "foreground_ratio",
    "cross_view_consistency",
    "anomaly",
)

MIN_FOREGROUND_RATIO = 0.01
MAX_FOREGROUND_RATIO = 0.99
NORMAL_ANOMALY_TEXT = "无"
UNKNOWN_PROFILE = "unknown"
UNKNOWN_RESOLUTION = "unknown"


@dataclass(frozen=True, slots=True)
class MaskKindAudit:
    present_count: int
    valid_count: int
    resolution_mismatch_count: int = 0
    corrupt_count: int = 0
    unexpected_file_count: int = 0
    subdir_count: int = 0
    sample_mismatch_resolution: str | None = None


@dataclass(frozen=True, slots=True)
class SceneMetaAudit:
    exists: bool
    parse_error: str | None = None
    effective_profile: str | None = None
    mask_mode: str | None = None
    foreground_ratio: float | None = None
    cross_view_consistency: float | None = None
    center_foreground_disparity: float | None = None
    center_background_disparity: float | None = None
    center_foreground_depth_score: float | None = None
    center_background_depth_score: float | None = None
    has_invalid_numeric_field: bool = False


@dataclass(frozen=True, slots=True)
class SceneManifestObservation:
    scene_name: str
    input_width: int | None
    input_height: int | None
    output_dir_exists: bool
    binary_audit: MaskKindAudit | None = None
    soft_audit: MaskKindAudit | None = None
    verified_view_count: int | None = None
    measured_foreground_ratio: float | None = None
    meta: SceneMetaAudit = SceneMetaAudit(exists=False)
    input_issues: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ManifestRow:
    scene_name: str
    view_count: int
    resolution: str
    mask_mode: ManifestMaskMode
    effective_profile: str
    foreground_ratio: float
    cross_view_consistency: float
    anomaly: str

    @property
    def is_normal(self) -> bool:
        return self.anomaly == NORMAL_ANOMALY_TEXT

    def to_csv_values(self) -> tuple[str, ...]:
        if not math.isfinite(self.foreground_ratio):
            raise ValueError(
                f"场景「{self.scene_name}」的 foreground_ratio 非有限数值："
                f"{self.foreground_ratio}。"
            )
        if not math.isfinite(self.cross_view_consistency):
            raise ValueError(
                f"场景「{self.scene_name}」的 cross_view_consistency 非有限数值："
                f"{self.cross_view_consistency}。"
            )
        fg_val = _normalize_zero(self.foreground_ratio)
        cons_val = _normalize_zero(self.cross_view_consistency)
        return (
            self.scene_name,
            str(self.view_count),
            self.resolution,
            self.mask_mode,
            self.effective_profile,
            f"{fg_val:.6f}",
            f"{cons_val:.6f}",
            self.anomaly,
        )


@dataclass(frozen=True, slots=True)
class ManifestSummary:
    rows: tuple[ManifestRow, ...]

    @property
    def total_scenes(self) -> int:
        return len(self.rows)

    @property
    def normal_scenes(self) -> int:
        return sum(1 for row in self.rows if row.is_normal)

    @property
    def anomalous_scenes(self) -> int:
        return self.total_scenes - self.normal_scenes


def _is_valid_unit_float(value: float) -> bool:
    return math.isfinite(value) and 0.0 <= value <= 1.0


def _normalize_zero(value: float) -> float:
    return 0.0 if value == 0.0 else float(value)


def _resolve_mask_mode(observation: SceneManifestObservation) -> ManifestMaskMode:
    if not observation.output_dir_exists:
        return "none"
    has_binary = observation.binary_audit is not None
    has_soft = observation.soft_audit is not None
    if has_binary and has_soft:
        return "both"
    if has_binary:
        return "binary"
    if has_soft:
        return "soft"
    return "none"


def _resolve_verified_view_count(
    observation: SceneManifestObservation,
    mask_mode: ManifestMaskMode,
) -> int:
    if not observation.output_dir_exists or mask_mode == "none":
        return 0
    if observation.verified_view_count is not None:
        raw_count = observation.verified_view_count
    elif observation.binary_audit is not None and observation.soft_audit is not None:
        raw_count = min(observation.binary_audit.valid_count, observation.soft_audit.valid_count)
    elif observation.binary_audit is not None:
        raw_count = observation.binary_audit.valid_count
    elif observation.soft_audit is not None:
        raw_count = observation.soft_audit.valid_count
    else:
        raw_count = 0
    return max(0, min(EXPECTED_VIEW_COUNT, raw_count))


def _resolve_resolution(width: int | None, height: int | None) -> str:
    if width is not None and height is not None and width > 0 and height > 0:
        return f"{width}x{height}"
    return UNKNOWN_RESOLUTION


def _resolve_effective_profile(observation: SceneManifestObservation) -> str:
    if (
        not observation.output_dir_exists
        or not observation.meta.exists
        or observation.meta.parse_error is not None
        or observation.meta.effective_profile is None
    ):
        return UNKNOWN_PROFILE
    cleaned = " ".join(observation.meta.effective_profile.split())
    return cleaned if cleaned else UNKNOWN_PROFILE


def _collect_mask_kind_anomalies(
    kind: str,
    audit: MaskKindAudit,
    expected_resolution: str,
    anomalies: list[str],
) -> bool:
    reported_shortage_or_defect = False
    if audit.resolution_mismatch_count > 0:
        sample = (
            f"，示例 {audit.sample_mismatch_resolution}"
            if audit.sample_mismatch_resolution
            else ""
        )
        anomalies.append(
            f"{kind} 掩码与原图分辨率不符（{audit.resolution_mismatch_count} 张，"
            f"期望 {expected_resolution}{sample}）"
        )
        reported_shortage_or_defect = True
    if audit.corrupt_count > 0:
        anomalies.append(f"{kind} 掩码文件损坏或无法读取（{audit.corrupt_count} 张）")
        reported_shortage_or_defect = True
    if audit.subdir_count > 0:
        anomalies.append(f"{kind} 掩码目录包含非法子文件夹（{audit.subdir_count} 个）")
    if audit.unexpected_file_count > 0:
        anomalies.append(f"{kind} 掩码目录存在非法命名文件（{audit.unexpected_file_count} 个）")
    if audit.present_count < EXPECTED_VIEW_COUNT:
        anomalies.append(
            f"{kind} 掩码张数不足 {EXPECTED_VIEW_COUNT}"
            f"（{audit.present_count}/{EXPECTED_VIEW_COUNT}）"
        )
        reported_shortage_or_defect = True
    elif audit.valid_count < EXPECTED_VIEW_COUNT and not reported_shortage_or_defect:
        anomalies.append(
            f"{kind} 有效掩码张数不足 {EXPECTED_VIEW_COUNT}"
            f"（{audit.valid_count}/{EXPECTED_VIEW_COUNT}）"
        )
        reported_shortage_or_defect = True
    return reported_shortage_or_defect


def _check_depth_inversion(meta: SceneMetaAudit, anomalies: list[str]) -> bool:
    numeric_fields = (
        meta.center_foreground_disparity,
        meta.center_background_disparity,
        meta.center_foreground_depth_score,
        meta.center_background_depth_score,
    )
    has_non_finite = any(val is not None and not math.isfinite(val) for val in numeric_fields)

    fg_depth = meta.center_foreground_depth_score
    bg_depth = meta.center_background_depth_score
    fg_disp = meta.center_foreground_disparity
    bg_disp = meta.center_background_disparity

    depth_inverted = (
        fg_depth is not None
        and bg_depth is not None
        and math.isfinite(fg_depth)
        and math.isfinite(bg_depth)
        and fg_depth < bg_depth
    )
    disp_inverted = (
        fg_disp is not None
        and bg_disp is not None
        and math.isfinite(fg_disp)
        and math.isfinite(bg_disp)
        and fg_disp < bg_disp
    )

    if depth_inverted and disp_inverted:
        assert fg_depth is not None and bg_depth is not None
        assert fg_disp is not None and bg_disp is not None
        anomalies.append(
            f"前景与背景深度倒置（深度分 {fg_depth:.4f} < {bg_depth:.4f}，"
            f"视差 {fg_disp:.4f} < {bg_disp:.4f}）"
        )
    elif depth_inverted:
        assert fg_depth is not None and bg_depth is not None
        anomalies.append(f"前景与背景深度倒置（深度分 {fg_depth:.4f} < {bg_depth:.4f}）")
    elif disp_inverted:
        assert fg_disp is not None and bg_disp is not None
        anomalies.append(f"前景与背景深度倒置（视差 {fg_disp:.4f} < {bg_disp:.4f}）")

    return has_non_finite


def build_manifest_row(observation: SceneManifestObservation) -> ManifestRow:
    if not observation.scene_name:
        raise ValueError("场景名不能为空。")

    resolution = _resolve_resolution(observation.input_width, observation.input_height)
    mask_mode = _resolve_mask_mode(observation)
    view_count = _resolve_verified_view_count(observation, mask_mode)
    effective_profile = _resolve_effective_profile(observation)

    anomalies: list[str] = list(observation.input_issues)

    if not observation.output_dir_exists:
        anomalies.append("缺少输出目录")
        return ManifestRow(
            scene_name=observation.scene_name,
            view_count=0,
            resolution=resolution,
            mask_mode="none",
            effective_profile=UNKNOWN_PROFILE,
            foreground_ratio=0.0,
            cross_view_consistency=0.0,
            anomaly="；".join(anomalies),
        )

    reported_mask_issue = False
    if mask_mode == "none":
        anomalies.append("缺少掩码目录（未找到 binary/ 或 soft/）")
        reported_mask_issue = True
    else:
        if observation.binary_audit is not None:
            reported_mask_issue = (
                _collect_mask_kind_anomalies(
                    "binary", observation.binary_audit, resolution, anomalies
                )
                or reported_mask_issue
            )
        if observation.soft_audit is not None:
            reported_mask_issue = (
                _collect_mask_kind_anomalies(
                    "soft", observation.soft_audit, resolution, anomalies
                )
                or reported_mask_issue
            )
        if view_count < EXPECTED_VIEW_COUNT and not reported_mask_issue:
            anomalies.append(
                f"有效视角掩码张数不足 {EXPECTED_VIEW_COUNT}（{view_count}/{EXPECTED_VIEW_COUNT}）"
            )

    meta = observation.meta
    cross_view_consistency = 0.0
    if not meta.exists:
        anomalies.append("缺少 meta.json")
    elif meta.parse_error is not None:
        anomalies.append(f"meta.json 解析失败（{meta.parse_error}）")
    else:
        if effective_profile == UNKNOWN_PROFILE:
            anomalies.append("meta.json 缺少有效 effective_profile")
        if meta.mask_mode is not None and mask_mode != "none" and meta.mask_mode != mask_mode:
            anomalies.append(
                f"掩码模式与 meta.json 不符（实际 {mask_mode}，记录 {meta.mask_mode}）"
            )

        has_non_finite_depth = _check_depth_inversion(meta, anomalies)
        if meta.has_invalid_numeric_field or has_non_finite_depth:
            anomalies.append("meta.json 含非法数值")

        if meta.cross_view_consistency is None:
            if not meta.has_invalid_numeric_field:
                anomalies.append("meta.json 缺少 cross_view_consistency")
        elif not _is_valid_unit_float(meta.cross_view_consistency):
            anomalies.append("跨视角一致性数值非法")
        else:
            cross_view_consistency = _normalize_zero(meta.cross_view_consistency)

    candidate_fg: float | None = observation.measured_foreground_ratio
    if candidate_fg is None and meta.exists and meta.parse_error is None:
        candidate_fg = meta.foreground_ratio

    foreground_ratio = 0.0
    if candidate_fg is not None:
        if not _is_valid_unit_float(candidate_fg):
            anomalies.append("前景占比数值非法")
        else:
            foreground_ratio = _normalize_zero(candidate_fg)
            if foreground_ratio < MIN_FOREGROUND_RATIO:
                anomalies.append(
                    f"前景占比异常过低（{foreground_ratio:.6f} < {MIN_FOREGROUND_RATIO:.2f}）"
                )
            elif foreground_ratio > MAX_FOREGROUND_RATIO:
                anomalies.append(
                    f"前景占比异常过高（{foreground_ratio:.6f} > {MAX_FOREGROUND_RATIO:.2f}）"
                )

    anomaly_text = "；".join(anomalies) if anomalies else NORMAL_ANOMALY_TEXT
    return ManifestRow(
        scene_name=observation.scene_name,
        view_count=view_count,
        resolution=resolution,
        mask_mode=mask_mode,
        effective_profile=effective_profile,
        foreground_ratio=foreground_ratio,
        cross_view_consistency=cross_view_consistency,
        anomaly=anomaly_text,
    )


def build_manifest_rows(
    observations: Sequence[SceneManifestObservation],
) -> tuple[ManifestRow, ...]:
    seen: set[str] = set()
    for obs in observations:
        if obs.scene_name in seen:
            raise ValueError(f"清单输入包含重复场景名：{obs.scene_name}。")
        seen.add(obs.scene_name)

    ordered = sorted(observations, key=lambda item: item.scene_name)
    return tuple(build_manifest_row(obs) for obs in ordered)


def format_manifest_csv(rows: Sequence[ManifestRow]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(MANIFEST_COLUMNS)
    for row in rows:
        writer.writerow(row.to_csv_values())
    return buffer.getvalue()
