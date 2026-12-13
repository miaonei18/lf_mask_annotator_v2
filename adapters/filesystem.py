from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from core.grid import (
    CENTER_INDEX,
    EXPECTED_VIEW_COUNT,
    InputValidationError,
    ViewCoord,
    expected_view_coords,
    expected_view_filenames,
    validate_scene_filenames,
)
from core.manifest import MaskKindAudit, SceneManifestObservation, SceneMetaAudit
from core.types import MaskKind, MaskMode, SceneMetadata, SceneRunResult, UInt8Image


def ensure_disjoint_io_dirs(input_root: Path, output_root: Path) -> None:
    resolved_in = input_root.resolve()
    resolved_out = output_root.resolve()
    if (
        resolved_in == resolved_out
        or resolved_in in resolved_out.parents
        or resolved_out in resolved_in.parents
    ):
        raise InputValidationError(
            f"输出目录 {output_root} 不得与输入目录 {input_root} 相同或互相包含，"
            "以防改动原始输入数据。请指定独立的输出目录（如 output）。"
        )


class FileSystemSceneReader:
    def __init__(self, input_root: Path) -> None:
        self.input_root = input_root

    def list_scenes(self) -> list[str]:
        if not self.input_root.exists() or not self.input_root.is_dir():
            raise InputValidationError(
                f"输入目录不存在或不是文件夹：{self.input_root}。"
                "请先创建输入目录并放入 15×15 光场场景文件夹。"
            )
        loose_pngs = sorted(
            p.name for p in self.input_root.iterdir() if p.is_file() and p.suffix.lower() == ".png"
        )
        if loose_pngs:
            raise InputValidationError(
                f"输入根目录 {self.input_root} 下存在散落 PNG 文件（如 {loose_pngs[0]}）。"
                "请将每套 15×15 阵列放入独立的 input/<场景名>/ 子文件夹中。"
            )
        return sorted(p.name for p in self.input_root.iterdir() if p.is_dir())

    def inspect_scene(self, scene_name: str) -> SceneMetadata:
        if (
            not scene_name.strip()
            or scene_name in (".", "..")
            or "/" in scene_name
            or "\\" in scene_name
            or Path(scene_name).name != scene_name
        ):
            raise InputValidationError(
                f"非法场景名：「{scene_name}」。请指定输入目录下的单个场景文件夹名。"
            )
        if not self.input_root.exists() or not self.input_root.is_dir():
            raise InputValidationError(
                f"输入目录不存在或不是文件夹：{self.input_root}。"
                "请先创建输入目录并放入 15×15 光场场景文件夹。"
            )
        scene_dir = self.input_root / scene_name
        if not scene_dir.exists() or not scene_dir.is_dir():
            raise InputValidationError(
                f"输入目录中找不到指定场景「{scene_name}」：{scene_dir}。"
                "请检查 --scene 名称是否与 input/ 下的场景文件夹名一致。"
            )

        entries = list(scene_dir.iterdir())
        subdirs = sorted(p.name for p in entries if p.is_dir())
        if subdirs:
            raise InputValidationError(
                f"场景「{scene_name}」目录内包含非法子文件夹（如 {subdirs[0]}）。"
                "请确保目录内仅放置 00_00.png 至 14_14.png 共 225 张 PNG 图像。"
            )

        actual_filenames = [p.name for p in entries if p.is_file()]
        validate_scene_filenames(scene_name, actual_filenames)

        ref_size: tuple[int, int] | None = None
        for coord in expected_view_coords():
            img_path = scene_dir / coord.filename
            try:
                with Image.open(img_path) as img:
                    size = img.size
            except (OSError, UnidentifiedImageError) as exc:
                raise InputValidationError(
                    f"场景「{scene_name}」视角文件损坏或无法读取：{coord.filename}。"
                ) from exc

            if ref_size is None:
                ref_size = size
            elif size != ref_size:
                raise InputValidationError(
                    f"场景「{scene_name}」分辨率不一致：{coord.filename} 为 {size[0]}×{size[1]}，"
                    f"与首视角 {ref_size[0]}×{ref_size[1]} 不符。"
                )

        assert ref_size is not None
        return SceneMetadata(
            scene_name=scene_name,
            width=int(ref_size[0]),
            height=int(ref_size[1]),
            view_count=EXPECTED_VIEW_COUNT,
        )

    def read_view(self, scene_name: str, coord: ViewCoord) -> UInt8Image:
        img_path = self.input_root / scene_name / coord.filename
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            return np.asarray(rgb, dtype=np.uint8)


class FileSystemMaskWriter:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root

    def prepare_scene(self, scene_name: str, mask_mode: MaskMode) -> None:
        if self.output_root.exists() and not self.output_root.is_dir():
            raise InputValidationError(f"输出路径不是文件夹：{self.output_root}。")
        scene_out = self.output_root / scene_name
        scene_out.mkdir(parents=True, exist_ok=True)
        binary_dir = scene_out / "binary"
        soft_dir = scene_out / "soft"
        if mask_mode in ("binary", "both"):
            binary_dir.mkdir(parents=True, exist_ok=True)
        elif binary_dir.is_dir():
            shutil.rmtree(binary_dir)
        if mask_mode in ("soft", "both"):
            soft_dir.mkdir(parents=True, exist_ok=True)
        elif soft_dir.is_dir():
            shutil.rmtree(soft_dir)

    def write_mask(
        self,
        scene_name: str,
        coord: ViewCoord,
        mask_kind: MaskKind,
        mask_u8: UInt8Image,
    ) -> None:
        if mask_u8.ndim != 2 or mask_u8.dtype != np.uint8:
            raise ValueError(
                "掩码必须是单通道 uint8 二维数组，"
                f"收到 shape={mask_u8.shape}, dtype={mask_u8.dtype}。"
            )
        target_path = self.output_root / scene_name / mask_kind / coord.filename
        Image.fromarray(mask_u8, mode="L").save(target_path, format="PNG")

    def write_meta(self, scene_name: str, result: SceneRunResult) -> None:
        meta_path = self.output_root / scene_name / "meta.json"
        meta_path.write_text(
            json.dumps(result.to_meta_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


class FileSystemMaskReader:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root

    def list_output_scenes(self) -> list[str]:
        if not self.output_root.exists() or not self.output_root.is_dir():
            raise InputValidationError(
                f"输出目录不存在或不是文件夹：{self.output_root}。"
                "请先运行分割命令生成掩码后再导出预览图。"
            )
        return sorted(p.name for p in self.output_root.iterdir() if p.is_dir())

    def detect_mask_kinds(self, scene_name: str) -> tuple[MaskKind, ...]:
        scene_out = self.output_root / scene_name
        if not scene_out.exists() or not scene_out.is_dir():
            raise InputValidationError(
                f"场景「{scene_name}」缺少对应输出目录：{scene_out}。"
                "请先对该场景运行分割命令生成掩码。"
            )

        found_kinds: list[MaskKind] = []
        for kind in ("binary", "soft"):
            mask_kind: MaskKind = kind
            mask_dir = scene_out / mask_kind
            if not mask_dir.exists():
                continue
            if not mask_dir.is_dir():
                raise InputValidationError(
                    f"场景「{scene_name}」的 {mask_kind} 路径不是文件夹：{mask_dir}。"
                )
            entries = list(mask_dir.iterdir())
            subdirs = sorted(p.name for p in entries if p.is_dir())
            if subdirs:
                raise InputValidationError(
                    f"场景「{scene_name}」掩码目录 {mask_kind}/ 包含非法子文件夹"
                    f"（如 {subdirs[0]}）。"
                    "请确保掩码目录内仅放置 00_00.png 至 14_14.png 共 225 张 PNG 图像。"
                )
            actual_filenames = [p.name for p in entries if p.is_file()]
            validate_scene_filenames(f"{scene_name}/{mask_kind}", actual_filenames)
            found_kinds.append(mask_kind)

        if not found_kinds:
            raise InputValidationError(
                f"场景「{scene_name}」缺少掩码目录：在 {scene_out} 下未找到 binary/ 或 soft/。"
                "请先运行分割命令生成掩码。"
            )
        return tuple(found_kinds)

    def read_mask(
        self,
        scene_name: str,
        coord: ViewCoord,
        mask_kind: MaskKind,
        expected_width: int,
        expected_height: int,
    ) -> UInt8Image:
        mask_path = self.output_root / scene_name / mask_kind / coord.filename
        if not mask_path.exists() or not mask_path.is_file():
            raise InputValidationError(
                f"场景「{scene_name}」缺少掩码文件：{mask_kind}/{coord.filename}。"
            )
        try:
            with Image.open(mask_path) as img:
                if img.size != (expected_width, expected_height):
                    raise InputValidationError(
                        f"场景「{scene_name}」掩码 {mask_kind}/{coord.filename} "
                        f"分辨率为 {img.size[0]}×{img.size[1]}，"
                        f"与原图 {expected_width}×{expected_height} 不一致。"
                    )
                gray = img.convert("L")
                return np.asarray(gray, dtype=np.uint8)
        except (OSError, UnidentifiedImageError) as exc:
            raise InputValidationError(
                f"场景「{scene_name}」掩码文件损坏或无法读取：{mask_kind}/{coord.filename}。"
            ) from exc

    def read_center_mask_file(
        self,
        mask_path: Path,
        expected_width: int,
        expected_height: int,
    ) -> UInt8Image:
        if not mask_path.exists():
            raise InputValidationError(
                f"找不到中心掩码文件：{mask_path}。请检查 --center-mask 路径是否正确。"
            )
        if not mask_path.is_file():
            raise InputValidationError(
                f"中心掩码路径不是文件：{mask_path}。请指定有效的 07_07.png 掩码文件。"
            )
        try:
            with Image.open(mask_path) as img:
                img.load()
                if img.size != (expected_width, expected_height):
                    raise InputValidationError(
                        f"中心掩码分辨率为 {img.size[0]}×{img.size[1]}，"
                        f"与场景中心视角 07_07.png 分辨率 "
                        f"{expected_width}×{expected_height} 不一致。"
                    )
                if img.mode == "L":
                    arr = np.asarray(img, dtype=np.uint8)
                elif img.mode == "1":
                    arr = np.asarray(img.convert("L"), dtype=np.uint8)
                elif img.mode == "LA":
                    arr = np.asarray(img.getchannel("L"), dtype=np.uint8)
                elif img.mode in ("RGB", "RGBA", "P"):
                    rgb_img = img if img.mode == "RGB" else img.convert("RGB")
                    rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
                    if np.array_equal(rgb_arr[:, :, 0], rgb_arr[:, :, 1]) and np.array_equal(
                        rgb_arr[:, :, 1], rgb_arr[:, :, 2]
                    ):
                        arr = rgb_arr[:, :, 0]
                    else:
                        arr = np.asarray(rgb_img.convert("L"), dtype=np.uint8)
                else:
                    raise InputValidationError(
                        f"中心掩码色彩模式或位深不支持（当前为 {img.mode}）：{mask_path}。"
                        "请提供 8 位（0~255）单通道灰度（L）或灰阶 RGB/RGBA PNG 掩码。"
                    )
                return np.ascontiguousarray(arr, dtype=np.uint8)
        except InputValidationError:
            raise
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise InputValidationError(
                f"中心掩码文件损坏或不是有效图像：{mask_path}。"
            ) from exc


class FileSystemPreviewWriter:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root

    def prepare_preview(self, scene_name: str) -> None:
        preview_dir = self.output_root / scene_name / "preview"
        if preview_dir.is_dir():
            shutil.rmtree(preview_dir)
        preview_dir.mkdir(parents=True, exist_ok=True)

    def write_preview(
        self,
        scene_name: str,
        filename: str,
        image_rgb: UInt8Image,
    ) -> None:
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
            raise ValueError(
                "预览图必须是 RGB uint8 三维数组，"
                f"收到 shape={image_rgb.shape}, dtype={image_rgb.dtype}。"
            )
        target_path = self.output_root / scene_name / "preview" / filename
        Image.fromarray(image_rgb, mode="RGB").save(target_path, format="PNG")


def _parse_optional_float(data: dict[str, object], key: str) -> tuple[float | None, bool]:
    if key not in data or data[key] is None:
        return None, False
    raw = data[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None, True
    value = float(raw)
    if not math.isfinite(value):
        return value, True
    return value, False


def _inspect_meta_json(meta_path: Path) -> SceneMetaAudit:
    if not meta_path.exists() or not meta_path.is_file():
        return SceneMetaAudit(exists=False)
    try:
        raw_text = meta_path.read_text(encoding="utf-8")
        parsed: object = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return SceneMetaAudit(exists=True, parse_error="JSON 格式无效或无法读取")

    if not isinstance(parsed, dict):
        return SceneMetaAudit(exists=True, parse_error="顶层结构不是 JSON 对象")

    data: dict[str, object] = parsed
    raw_profile = data.get("effective_profile")
    effective_profile = (
        raw_profile.strip() if isinstance(raw_profile, str) and raw_profile.strip() else None
    )
    raw_mode = data.get("mask_mode")
    recorded_mode = raw_mode.strip() if isinstance(raw_mode, str) and raw_mode.strip() else None

    fg_ratio, bad_fg = _parse_optional_float(data, "foreground_ratio")
    consistency, bad_cons = _parse_optional_float(data, "cross_view_consistency")
    fg_disp, bad_fg_disp = _parse_optional_float(data, "center_foreground_disparity")
    bg_disp, bad_bg_disp = _parse_optional_float(data, "center_background_disparity")
    fg_depth, bad_fg_depth = _parse_optional_float(data, "center_foreground_depth_score")
    bg_depth, bad_bg_depth = _parse_optional_float(data, "center_background_depth_score")

    has_invalid = any((bad_fg, bad_cons, bad_fg_disp, bad_bg_disp, bad_fg_depth, bad_bg_depth))
    return SceneMetaAudit(
        exists=True,
        effective_profile=effective_profile,
        mask_mode=recorded_mode,
        foreground_ratio=fg_ratio,
        cross_view_consistency=consistency,
        center_foreground_disparity=fg_disp,
        center_background_disparity=bg_disp,
        center_foreground_depth_score=fg_depth,
        center_background_depth_score=bg_depth,
        has_invalid_numeric_field=has_invalid,
    )


class FileSystemManifestInspector:
    def __init__(self, input_root: Path, output_root: Path) -> None:
        self.input_root = input_root
        self.output_root = output_root
        self._scene_reader = FileSystemSceneReader(input_root)

    def list_input_scenes(self) -> list[str]:
        if self.output_root.exists() and not self.output_root.is_dir():
            raise InputValidationError(f"输出路径不是文件夹：{self.output_root}。")
        return self._scene_reader.list_scenes()

    def _inspect_input_scene(
        self,
        scene_name: str,
    ) -> tuple[int | None, int | None, tuple[str, ...]]:
        scene_dir = self.input_root / scene_name
        issues: list[str] = []
        if not scene_dir.exists() or not scene_dir.is_dir():
            return None, None, ("缺少输入场景目录",)

        entries = list(scene_dir.iterdir())
        subdirs = sorted(p.name for p in entries if p.is_dir())
        if subdirs:
            issues.append(f"输入目录包含非法子文件夹（如 {subdirs[0]}）")

        expected_names = expected_view_filenames()
        file_names = {p.name for p in entries if p.is_file()}
        missing = sorted(expected_names - file_names)
        unexpected = sorted(file_names - expected_names)
        if missing:
            issues.append(
                f"输入视角不足 {EXPECTED_VIEW_COUNT}（缺少 {len(missing)} 张，如 {missing[0]}）"
            )
        if unexpected:
            issues.append(f"输入目录存在非法命名文件（{len(unexpected)} 个，如 {unexpected[0]}）")

        center_name = ViewCoord(u=CENTER_INDEX, v=CENTER_INDEX).filename
        ordered_coords = expected_view_coords()
        ref_size: tuple[int, int] | None = None
        if center_name in file_names:
            try:
                with Image.open(scene_dir / center_name) as center_img:
                    ref_size = (int(center_img.size[0]), int(center_img.size[1]))
            except (OSError, UnidentifiedImageError):
                ref_size = None

        corrupt_count = 0
        mismatch_count = 0
        for coord in ordered_coords:
            if coord.filename not in file_names:
                continue
            try:
                with Image.open(scene_dir / coord.filename) as img:
                    size = (int(img.size[0]), int(img.size[1]))
            except (OSError, UnidentifiedImageError):
                corrupt_count += 1
                continue
            if ref_size is None:
                ref_size = size
            elif size != ref_size:
                mismatch_count += 1

        if corrupt_count > 0:
            issues.append(f"输入视角文件损坏或无法读取（{corrupt_count} 张）")
        if mismatch_count > 0 and ref_size is not None:
            issues.append(
                f"输入视角分辨率不一致（{mismatch_count} 张，"
                f"与参考 {ref_size[0]}x{ref_size[1]} 不符）"
            )

        if ref_size is None:
            return None, None, tuple(issues)
        return ref_size[0], ref_size[1], tuple(issues)

    def _inspect_mask_dir(
        self,
        mask_dir: Path,
        expected_size: tuple[int, int] | None,
    ) -> tuple[MaskKindAudit, set[ViewCoord], float | None]:
        entries = list(mask_dir.iterdir())
        subdir_count = sum(1 for p in entries if p.is_dir())
        file_names = {p.name for p in entries if p.is_file()}
        expected_names = expected_view_filenames()
        present_expected = expected_names & file_names
        unexpected_file_count = len(file_names - expected_names)

        center_coord = ViewCoord(u=CENTER_INDEX, v=CENTER_INDEX)
        valid_coords: set[ViewCoord] = set()
        resolution_mismatch_count = 0
        corrupt_count = 0
        sample_mismatch: str | None = None
        center_fg_ratio: float | None = None

        for coord in expected_view_coords():
            if coord.filename not in present_expected:
                continue
            mask_path = mask_dir / coord.filename
            try:
                with Image.open(mask_path) as img:
                    size = (int(img.size[0]), int(img.size[1]))
                    if coord == center_coord and size[0] > 0 and size[1] > 0:
                        gray_arr = np.asarray(img.convert("L"), dtype=np.uint8)
                        center_fg_ratio = float((gray_arr >= 128).mean())
            except (OSError, UnidentifiedImageError):
                corrupt_count += 1
                continue

            if expected_size is not None and size != expected_size:
                resolution_mismatch_count += 1
                if sample_mismatch is None:
                    sample_mismatch = f"{size[0]}x{size[1]}"
                continue
            valid_coords.add(coord)

        audit = MaskKindAudit(
            present_count=len(present_expected),
            valid_count=len(valid_coords),
            resolution_mismatch_count=resolution_mismatch_count,
            corrupt_count=corrupt_count,
            unexpected_file_count=unexpected_file_count,
            subdir_count=subdir_count,
            sample_mismatch_resolution=sample_mismatch,
        )
        return audit, valid_coords, center_fg_ratio

    def inspect_scene_for_manifest(self, scene_name: str) -> SceneManifestObservation:
        input_w, input_h, input_issues = self._inspect_input_scene(scene_name)
        scene_out = self.output_root / scene_name
        if not scene_out.exists() or not scene_out.is_dir():
            return SceneManifestObservation(
                scene_name=scene_name,
                input_width=input_w,
                input_height=input_h,
                output_dir_exists=False,
                input_issues=input_issues,
            )

        expected_size = (
            (input_w, input_h) if input_w is not None and input_h is not None else None
        )
        binary_audit: MaskKindAudit | None = None
        soft_audit: MaskKindAudit | None = None
        binary_valid: set[ViewCoord] = set()
        soft_valid: set[ViewCoord] = set()
        binary_fg: float | None = None
        soft_fg: float | None = None

        binary_dir = scene_out / "binary"
        if binary_dir.exists() and binary_dir.is_dir():
            binary_audit, binary_valid, binary_fg = self._inspect_mask_dir(
                binary_dir,
                expected_size,
            )

        soft_dir = scene_out / "soft"
        if soft_dir.exists() and soft_dir.is_dir():
            soft_audit, soft_valid, soft_fg = self._inspect_mask_dir(
                soft_dir,
                expected_size,
            )

        if binary_audit is not None and soft_audit is not None:
            verified_count = len(binary_valid & soft_valid)
        elif binary_audit is not None:
            verified_count = len(binary_valid)
        elif soft_audit is not None:
            verified_count = len(soft_valid)
        else:
            verified_count = 0

        measured_fg = binary_fg if binary_fg is not None else soft_fg
        meta_audit = _inspect_meta_json(scene_out / "meta.json")

        return SceneManifestObservation(
            scene_name=scene_name,
            input_width=input_w,
            input_height=input_h,
            output_dir_exists=True,
            binary_audit=binary_audit,
            soft_audit=soft_audit,
            verified_view_count=verified_count,
            measured_foreground_ratio=measured_fg,
            meta=meta_audit,
            input_issues=input_issues,
        )


class FileSystemManifestWriter:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root

    def write_manifest_csv(self, csv_text: str) -> str:
        if self.output_root.exists() and not self.output_root.is_dir():
            raise InputValidationError(f"输出路径不是文件夹：{self.output_root}。")
        self.output_root.mkdir(parents=True, exist_ok=True)
        target_path = self.output_root / "manifest.csv"
        with target_path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(csv_text)
        return str(target_path)
