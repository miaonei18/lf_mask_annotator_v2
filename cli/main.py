from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from adapters.depth_model import DepthAnythingV2Adapter
from adapters.filesystem import FileSystemMaskWriter, FileSystemSceneReader
from core.grid import InputValidationError
from core.pipeline import run_batch, select_device
from core.types import MaskMode, ProfileName


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lf-mask-annotator",
        description="15×15 光场子孔径遮挡掩码批量分割工具",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="批量执行 15×15 光场遮挡分割（F1）")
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
        default="auto",
        help="运行档位（F1 阶段支持 auto）",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "run":
            profile = cast(ProfileName, args.profile)
            device = select_device(profile)
            mask_mode = cast(MaskMode, args.mask_mode)

            reader = FileSystemSceneReader(args.input)
            writer = FileSystemMaskWriter(args.output)
            depth_estimator = DepthAnythingV2Adapter(device=device)

            results = run_batch(
                reader=reader,
                writer=writer,
                depth_estimator=depth_estimator,
                mask_mode=mask_mode,
                profile=profile,
            )
            for item in results:
                print(
                    f"[完成] 场景={item.scene_name} 视角={item.view_count} "
                    f"分辨率={item.width}x{item.height} 模式={item.mask_mode} "
                    f"档位={item.effective_profile}({item.device}) "
                    f"视差方向=({item.disparity_sign_u:+d},{item.disparity_sign_v:+d}) "
                    f"前景占比={item.foreground_ratio:.3f} "
                    f"跨视角一致性={item.cross_view_consistency:.4f} "
                    f"耗时={item.elapsed_seconds:.2f}s 峰值显存={item.peak_vram_mb:.1f}MB",
                    flush=True,
                )
            return 0
    except InputValidationError as exc:
        print(f"[错误] {exc}", file=sys.stderr, flush=True)
        return 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
