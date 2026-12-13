from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from adapters.filesystem import (
    FileSystemManifestInspector,
    FileSystemManifestWriter,
    FileSystemMaskReader,
    FileSystemMaskWriter,
    FileSystemPreviewWriter,
    FileSystemSceneReader,
    ensure_disjoint_io_dirs,
)
from core.grid import InputValidationError
from core.pipeline import (
    export_batch_manifest,
    generate_batch_previews,
    refine_scene,
    run_batch,
)
from core.profiles import VALID_REQUESTED_PROFILES
from core.types import MaskMode, ProfileName


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lf-mask-annotator",
        description="15×15 光场子孔径遮挡掩码批量分割工具",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="批量执行 15×15 光场遮挡分割（F1/F4）")
    run_parser.add_argument(
        "--input",
        type=Path,
        default=Path("input"),
        help="输入根目录，包含若干 15×15 场景子目录",
    )
    run_parser.add_argument(
        "--output",
        type=Path,
        default=Path("output"),
        help="输出根目录，按同名场景写入掩码与元数据",
    )
    run_parser.add_argument(
        "--mask-mode",
        choices=("binary", "soft", "both"),
        default="both",
        help="输出掩码类型：binary、soft 或 both",
    )
    run_parser.add_argument(
        "--profile",
        choices=VALID_REQUESTED_PROFILES,
        default="auto",
        help="显存档位：auto（自动探测）、8g、12g 或 48g",
    )

    preview_parser = subparsers.add_parser(
        "preview",
        help="导出中心视角叠加图与 5×5 多视角拼接预览图（F2）",
    )
    preview_parser.add_argument(
        "--input",
        type=Path,
        default=Path("input"),
        help="输入根目录，包含原始 15×15 场景子目录",
    )
    preview_parser.add_argument(
        "--output",
        type=Path,
        default=Path("output"),
        help="输出根目录，读取已有掩码并写入 <场景>/preview/",
    )

    manifest_parser = subparsers.add_parser(
        "manifest",
        help="汇总批处理结果并导出 output/manifest.csv 清单（F3）",
    )
    manifest_parser.add_argument(
        "--input",
        type=Path,
        default=Path("input"),
        help="输入根目录，包含原始 15×15 场景子目录",
    )
    manifest_parser.add_argument(
        "--output",
        type=Path,
        default=Path("output"),
        help="输出根目录，核验各场景掩码与 meta.json 并写入 manifest.csv",
    )

    refine_parser = subparsers.add_parser(
        "refine",
        help="基于人工修正中心视角掩码重传播单场景并更新预览图（F5）",
    )
    refine_parser.add_argument(
        "--scene",
        type=str,
        required=True,
        help="待微调场景名，需与 input/<场景名>/ 目录名一致",
    )
    refine_parser.add_argument(
        "--center-mask",
        type=Path,
        required=True,
        help="人工修正后的中心视角 07_07.png 掩码文件路径",
    )
    refine_parser.add_argument(
        "--input",
        type=Path,
        default=Path("input"),
        help="输入根目录，包含原始 15×15 场景子目录",
    )
    refine_parser.add_argument(
        "--output",
        type=Path,
        default=Path("output"),
        help="输出根目录，仅更新目标场景掩码、meta.json 与预览图",
    )
    refine_parser.add_argument(
        "--mask-mode",
        choices=("binary", "soft", "both"),
        default="both",
        help="输出掩码类型：binary、soft 或 both",
    )
    refine_parser.add_argument(
        "--profile",
        choices=VALID_REQUESTED_PROFILES,
        default="auto",
        help="显存档位：auto（自动探测）、8g、12g 或 48g",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        ensure_disjoint_io_dirs(args.input, args.output)
        if args.command == "run":
            from adapters.depth_model import DepthAnythingV2Adapter
            from adapters.hardware import detect_hardware_profile
            from adapters.sam2_model import Sam2SegmenterAdapter

            requested_profile = cast(ProfileName, args.profile)
            hw_profile, capabilities = detect_hardware_profile(requested_profile)
            mask_mode = cast(MaskMode, args.mask_mode)

            reader = FileSystemSceneReader(args.input)
            writer = FileSystemMaskWriter(args.output)
            depth_estimator = DepthAnythingV2Adapter.from_profile(hw_profile)
            sam2_segmenter = Sam2SegmenterAdapter.from_profile(hw_profile)

            results = run_batch(
                reader=reader,
                writer=writer,
                depth_estimator=depth_estimator,
                mask_mode=mask_mode,
                profile=requested_profile,
                hardware_profile=hw_profile,
                physical_vram_gib=capabilities.total_vram_gib,
                sam2_segmenter=sam2_segmenter,
            )
            for item in results:
                model_short = item.model_id.rsplit("/", 1)[-1]
                print(
                    f"[完成] 场景={item.scene_name} 视角={item.view_count} "
                    f"分辨率={item.width}x{item.height} 模式={item.mask_mode} "
                    f"档位={item.effective_profile}(请求={item.requested_profile},"
                    f"{item.device},{item.precision}) "
                    f"模型={model_short} "
                    f"视差方向=({item.disparity_sign_u:+d},{item.disparity_sign_v:+d}) "
                    f"前景占比={item.foreground_ratio:.3f} "
                    f"跨视角一致性={item.cross_view_consistency:.4f} "
                    f"耗时={item.elapsed_seconds:.2f}s 峰值显存={item.peak_vram_mb:.1f}MB",
                    flush=True,
                )
            return 0
        if args.command == "preview":
            reader = FileSystemSceneReader(args.input)
            mask_reader = FileSystemMaskReader(args.output)
            preview_writer = FileSystemPreviewWriter(args.output)

            preview_results = generate_batch_previews(
                reader=reader,
                mask_reader=mask_reader,
                preview_writer=preview_writer,
            )
            for preview in preview_results:
                artifact_summary = "，".join(
                    f"{art.mask_kind}[中心={art.center_filename}"
                    f"({art.center_width}x{art.center_height}), "
                    f"网格={art.grid_filename}({art.grid_width}x{art.grid_height})]"
                    for art in preview.artifacts
                )
                print(
                    f"[预览完成] 场景={preview.scene_name} 原图={preview.width}x{preview.height} "
                    f"网格=(0,3,7,11,14)x(0,3,7,11,14) 产物={artifact_summary} "
                    f"耗时={preview.elapsed_seconds:.2f}s",
                    flush=True,
                )
            return 0
        if args.command == "manifest":
            inspector = FileSystemManifestInspector(args.input, args.output)
            manifest_writer = FileSystemManifestWriter(args.output)
            summary, manifest_path = export_batch_manifest(
                inspector=inspector,
                manifest_writer=manifest_writer,
            )
            print(
                f"[清单完成] 总场景数={summary.total_scenes} "
                f"正常={summary.normal_scenes} "
                f"异常={summary.anomalous_scenes} "
                f"清单路径={manifest_path}",
                flush=True,
            )
            return 0
        if args.command == "refine":
            from adapters.depth_model import DepthAnythingV2Adapter
            from adapters.hardware import detect_hardware_profile

            requested_profile = cast(ProfileName, args.profile)
            hw_profile, capabilities = detect_hardware_profile(requested_profile)
            mask_mode = cast(MaskMode, args.mask_mode)

            reader = FileSystemSceneReader(args.input)
            writer = FileSystemMaskWriter(args.output)
            mask_reader = FileSystemMaskReader(args.output)
            preview_writer = FileSystemPreviewWriter(args.output)
            depth_estimator = DepthAnythingV2Adapter.from_profile(hw_profile)

            refined = refine_scene(
                scene_name=args.scene,
                center_mask_path=args.center_mask,
                reader=reader,
                writer=writer,
                mask_reader=mask_reader,
                preview_writer=preview_writer,
                depth_estimator=depth_estimator,
                mask_mode=mask_mode,
                profile=requested_profile,
                hardware_profile=hw_profile,
                physical_vram_gib=capabilities.total_vram_gib,
            )
            item = refined.run_result
            preview = refined.preview_result
            model_short = item.model_id.rsplit("/", 1)[-1]
            artifact_summary = "，".join(
                f"{art.mask_kind}[中心={art.center_filename}"
                f"({art.center_width}x{art.center_height}), "
                f"网格={art.grid_filename}({art.grid_width}x{art.grid_height})]"
                for art in preview.artifacts
            )
            print(
                f"[微调完成] 场景={item.scene_name} 视角={item.view_count} "
                f"分辨率={item.width}x{item.height} 模式={item.mask_mode} "
                f"档位={item.effective_profile}(请求={item.requested_profile},"
                f"{item.device},{item.precision}) "
                f"模型={model_short} "
                f"视差方向=({item.disparity_sign_u:+d},{item.disparity_sign_v:+d}) "
                f"前景占比={item.foreground_ratio:.3f} "
                f"跨视角一致性={item.cross_view_consistency:.4f} "
                f"预览={artifact_summary} "
                f"耗时={item.elapsed_seconds + preview.elapsed_seconds:.2f}s "
                f"峰值显存={item.peak_vram_mb:.1f}MB",
                flush=True,
            )
            return 0
    except InputValidationError as exc:
        print(f"[错误] {exc}", file=sys.stderr, flush=True)
        return 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
