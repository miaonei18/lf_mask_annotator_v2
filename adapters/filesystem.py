from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from core.grid import (
    EXPECTED_VIEW_COUNT,
    InputValidationError,
    ViewCoord,
    expected_view_coords,
    validate_scene_filenames,
)
from core.types import MaskKind, MaskMode, SceneMetadata, SceneRunResult, UInt8Image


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
        scene_dir = self.input_root / scene_name
        if not scene_dir.exists() or not scene_dir.is_dir():
            raise InputValidationError(f"找不到场景目录：{scene_dir}。")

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
        scene_out = self.output_root / scene_name
        scene_out.mkdir(parents=True, exist_ok=True)
        if mask_mode in ("binary", "both"):
            (scene_out / "binary").mkdir(parents=True, exist_ok=True)
        if mask_mode in ("soft", "both"):
            (scene_out / "soft").mkdir(parents=True, exist_ok=True)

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


class FileSystemPreviewWriter:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root

    def prepare_preview(self, scene_name: str) -> None:
        preview_dir = self.output_root / scene_name / "preview"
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
