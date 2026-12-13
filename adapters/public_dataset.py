from __future__ import annotations

import concurrent.futures
import io
import re
import urllib.request
import zipfile
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from core.grid import GRID_SIZE, InputValidationError

STANFORD_PUBLIC_SCENES: dict[str, str] = {
    "stanford_amethyst": "http://lightfield.stanford.edu/data/amethyst_lf/rectified.zip",
    "stanford_eucalyptus_flowers": "http://lightfield.stanford.edu/data/gum_nuts_lf/rectified.zip",
    "stanford_lego_knights": "http://lightfield.stanford.edu/data/lego_lf/rectified.zip",
    "stanford_chess": "http://lightfield.stanford.edu/data/chess_lf/rectified.zip",
}

EPFL_PUBLIC_SCENES: dict[str, tuple[str, str]] = {
    "epfl_black_fence": (
        "http://plenodb.jpeg.org/lf/epfl/buildings/black_fence_4d_lf_mat.zip",
        "Buildings/Black_Fence.mat",
    ),
    "epfl_chain_link_fence_1": (
        "http://plenodb.jpeg.org/lf/epfl/grids/chain_link_fence_1_4d_lf_mat.zip",
        "Grids/Chain-link_Fence_1.mat",
    ),
    "epfl_spear_fence_1": (
        "http://plenodb.jpeg.org/lf/epfl/grids/spear_fence_1_4d_lf_mat.zip",
        "Grids/Spear_Fence_1.mat",
    ),
}

VIEW_INDEX_PATTERN = re.compile(r"(?:^|[_-])(\d{2})_(\d{2})(?:[_.-]|\.png$)", re.IGNORECASE)


def _download_range_chunk(url: str, start: int, end: int, part_path: Path) -> None:
    expected = end - start + 1
    for _ in range(8):
        existing = part_path.stat().st_size if part_path.exists() else 0
        if existing == expected:
            return
        if existing > expected:
            part_path.unlink()
            existing = 0
        req = urllib.request.Request(
            url,
            headers={
                "Range": f"bytes={start + existing}-{end}",
                "User-Agent": "Mozilla/5.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp, part_path.open("ab") as fh:
                while True:
                    chunk = resp.read(262144)
                    if not chunk:
                        break
                    fh.write(chunk)
            if part_path.stat().st_size == expected:
                return
        except OSError:
            continue
    raise InputValidationError(
        f"下载公开光场压缩包分段失败：{url}（已下载 {part_path.stat().st_size}/{expected} 字节）。"
    )


def _download_with_range_support(url: str, dst_path: Path, cache_root: Path) -> None:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        content_len = resp.headers.get("Content-Length")
        accept_ranges = resp.headers.get("Accept-Ranges", "")

    if content_len is None or "bytes" not in accept_ranges.lower():
        tmp_path = dst_path.with_suffix(dst_path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp_path)
        tmp_path.replace(dst_path)
        return

    total = int(content_len)
    num_parts = 8
    part_size = (total + num_parts - 1) // num_parts
    parts_dir = cache_root / f"{dst_path.stem}_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[int, int, Path]] = []
    for idx in range(num_parts):
        start = idx * part_size
        end = min(total - 1, (idx + 1) * part_size - 1)
        if start <= end:
            jobs.append((start, end, parts_dir / f"part_{idx}.bin"))

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [
            pool.submit(_download_range_chunk, url, start, end, part_path)
            for start, end, part_path in jobs
        ]
        for fut in futures:
            fut.result()

    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    with tmp_path.open("wb") as out_handle:
        for _, _, part_path in jobs:
            with part_path.open("rb") as in_handle:
                while True:
                    buf = in_handle.read(1024 * 1024)
                    if not buf:
                        break
                    out_handle.write(buf)
            part_path.unlink()
    parts_dir.rmdir()
    tmp_path.replace(dst_path)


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


def download_epfl_scene(
    scene_key: str,
    input_root: Path,
    cache_root: Path = Path(".cache/public_datasets"),
) -> Path:
    if scene_key not in EPFL_PUBLIC_SCENES:
        available = ", ".join(sorted(EPFL_PUBLIC_SCENES))
        raise InputValidationError(
            f"未知的 EPFL 公开光场样本名：{scene_key}。可选：{available}。"
        )

    url, expected_mat_entry = EPFL_PUBLIC_SCENES[scene_key]
    cache_root.mkdir(parents=True, exist_ok=True)
    zip_path = cache_root / f"{scene_key}_4d_lf_mat.zip"
    if not zip_path.exists():
        _download_with_range_support(url, zip_path, cache_root)

    target_dir = input_root / scene_key
    target_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        mat_name = (
            expected_mat_entry
            if expected_mat_entry in zf.namelist()
            else next((n for n in zf.namelist() if n.lower().endswith(".mat")), None)
        )
        if mat_name is None:
            raise InputValidationError(f"压缩包 {zip_path} 中未找到 4D 光场 .mat 文件。")
        raw_mat = zf.read(mat_name)

    with h5py.File(io.BytesIO(raw_mat), "r") as hf:
        if "LF" not in hf:
            raise InputValidationError(f"EPFL 光场文件 {mat_name} 缺少 LF 数据集。")
        lf_raw = np.asarray(hf["LF"])

    if lf_raw.ndim != 5:
        raise InputValidationError(f"EPFL 光场数组维度异常：期望 5 维，收到 {lf_raw.shape}。")

    lf_u_v_y_x_c = np.transpose(lf_raw, (4, 3, 2, 1, 0))
    u_size, v_size = int(lf_u_v_y_x_c.shape[0]), int(lf_u_v_y_x_c.shape[1])
    if u_size < GRID_SIZE or v_size < GRID_SIZE:
        raise InputValidationError(
            f"EPFL 样本 {scene_key} 视角网格不足 15×15（实际 {u_size}×{v_size}）。"
        )

    u_start = (u_size - GRID_SIZE) // 2
    v_start = (v_size - GRID_SIZE) // 2
    scale_div = 65535.0 if lf_u_v_y_x_c.dtype == np.uint16 else 255.0

    for u in range(GRID_SIZE):
        for v in range(GRID_SIZE):
            rgb_raw = lf_u_v_y_x_c[u_start + u, v_start + v, :, :, :3]
            if scale_div > 255.0:
                rgb_u8 = np.clip(
                    np.rint(rgb_raw.astype(np.float32) * (255.0 / scale_div)),
                    0.0,
                    255.0,
                ).astype(np.uint8)
            else:
                rgb_u8 = rgb_raw.astype(np.uint8, copy=False)
            out_file = target_dir / f"{u:02d}_{v:02d}.png"
            Image.fromarray(rgb_u8, mode="RGB").save(out_file, format="PNG")

    return target_dir
