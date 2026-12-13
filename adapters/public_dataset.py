from __future__ import annotations

import re
import urllib.request
import zipfile
from pathlib import Path

from core.grid import GRID_SIZE, InputValidationError

STANFORD_PUBLIC_SCENES: dict[str, str] = {
    "stanford_amethyst": "http://lightfield.stanford.edu/data/amethyst_lf/rectified.zip",
    "stanford_eucalyptus_flowers": "http://lightfield.stanford.edu/data/gum_nuts_lf/rectified.zip",
    "stanford_lego_knights": "http://lightfield.stanford.edu/data/lego_lf/rectified.zip",
    "stanford_chess": "http://lightfield.stanford.edu/data/chess_lf/rectified.zip",
}

VIEW_INDEX_PATTERN = re.compile(r"(?:^|[_-])(\d{2})_(\d{2})(?:[_.-]|\.png$)", re.IGNORECASE)


def download_stanford_scene(
    scene_key: str,
    input_root: Path,
    cache_root: Path = Path(".cache/public_datasets"),
) -> Path:
    if scene_key not in STANFORD_PUBLIC_SCENES:
        available = ", ".join(sorted(STANFORD_PUBLIC_SCENES))
        raise InputValidationError(
            f"未知的公开光场样本名：{scene_key}。可选：{available}。"
        )

    url = STANFORD_PUBLIC_SCENES[scene_key]
    cache_root.mkdir(parents=True, exist_ok=True)
    zip_path = cache_root / f"{scene_key}_rectified.zip"

    if not zip_path.exists():
        tmp_path = cache_root / f"{scene_key}_rectified.zip.part"
        urllib.request.urlretrieve(url, tmp_path)
        tmp_path.replace(zip_path)

    target_dir = input_root / scene_key
    target_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        indexed_members: dict[tuple[int, int], str] = {}
        for name in zf.namelist():
            if not name.lower().endswith(".png"):
                continue
            basename = Path(name).name
            match = VIEW_INDEX_PATTERN.search(basename)
            if match is None:
                continue
            row = int(match.group(1))
            col = int(match.group(2))
            indexed_members[(row, col)] = name

        if not indexed_members:
            raise InputValidationError(f"压缩包 {zip_path} 中未解析到标准行列编号 PNG 视角图。")

        rows = sorted({r for r, _ in indexed_members})
        cols = sorted({c for _, c in indexed_members})
        if len(rows) < GRID_SIZE or len(cols) < GRID_SIZE:
            raise InputValidationError(
                f"公开样本 {scene_key} 网格尺寸不足 15×15（实际 {len(rows)}×{len(cols)}）。"
            )

        row_start = (len(rows) - GRID_SIZE) // 2
        col_start = (len(cols) - GRID_SIZE) // 2
        selected_rows = rows[row_start : row_start + GRID_SIZE]
        selected_cols = cols[col_start : col_start + GRID_SIZE]

        for u, src_row in enumerate(selected_rows):
            for v, src_col in enumerate(selected_cols):
                member = indexed_members.get((src_row, src_col))
                if member is None:
                    raise InputValidationError(
                        f"公开样本 {scene_key} 缺少原始视角 ({src_row:02d}, {src_col:02d})。"
                    )
                out_file = target_dir / f"{u:02d}_{v:02d}.png"
                out_file.write_bytes(zf.read(member))

    return target_dir
