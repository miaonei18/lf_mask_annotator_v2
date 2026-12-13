from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from core.grid import CENTER_INDEX, ViewCoord
from core.types import MaskKind, UInt8Image

PREVIEW_SAMPLE_INDICES: tuple[int, ...] = (0, 3, 7, 11, 14)
DEFAULT_TILE_MAX_SIDE = 320
DEFAULT_GRID_GAP = 4

_BINARY_FILL_RGB = np.array((255.0, 60.0, 40.0), dtype=np.float32)
_BINARY_CONTOUR_RGB = np.array((255, 240, 0), dtype=np.uint8)
_SOFT_FILL_RGB = np.array((0.0, 210.0, 255.0), dtype=np.float32)
_SOFT_CONTOUR_RGB = np.array((255, 245, 96), dtype=np.uint8)
_GRID_BG_RGB = np.array((24, 24, 24), dtype=np.uint8)
_CENTER_FRAME_RGB = np.array((255, 220, 0), dtype=np.uint8)

BoolMask = NDArray[np.bool_]


def preview_sample_coords() -> tuple[ViewCoord, ...]:
    return tuple(
        ViewCoord(u=u, v=v) for u in PREVIEW_SAMPLE_INDICES for v in PREVIEW_SAMPLE_INDICES
    )


def extract_mask_contour(mask_u8: UInt8Image, thickness: int = 2) -> BoolMask:
    if mask_u8.ndim != 2 or mask_u8.dtype != np.uint8:
        raise ValueError(
            f"掩码必须是二维 uint8 数组，收到 shape={mask_u8.shape}, dtype={mask_u8.dtype}。"
        )
    if mask_u8.shape[0] == 0 or mask_u8.shape[1] == 0:
        raise ValueError(f"掩码尺寸不能为空，收到 shape={mask_u8.shape}。")
    if thickness < 0:
        raise ValueError(f"轮廓线宽必须大于等于 0，收到 thickness={thickness}。")

    fg: BoolMask = np.asarray(mask_u8 >= 128, dtype=np.bool_)
    if thickness == 0 or not bool(fg.any()):
        return np.zeros(mask_u8.shape, dtype=np.bool_)

    eroded = fg.copy()
    for _ in range(thickness):
        padded = np.pad(eroded, pad_width=1, mode="edge")
        eroded = (
            padded[1:-1, 1:-1]
            & padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )

    contour: BoolMask = np.asarray(fg & ~eroded, dtype=np.bool_)
    return contour


def render_mask_overlay(
    image_rgb: UInt8Image,
    mask_u8: UInt8Image,
    mask_kind: MaskKind = "binary",
    alpha: float = 0.42,
    contour_thickness: int = 2,
) -> UInt8Image:
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError(
            "原图必须是 RGB uint8 三维数组，"
            f"收到 shape={image_rgb.shape}, dtype={image_rgb.dtype}。"
        )
    if mask_u8.ndim != 2 or mask_u8.dtype != np.uint8:
        raise ValueError(
            f"掩码必须是二维 uint8 数组，收到 shape={mask_u8.shape}, dtype={mask_u8.dtype}。"
        )
    if mask_u8.shape != image_rgb.shape[:2]:
        raise ValueError(
            f"原图尺寸 {image_rgb.shape[:2]} 与掩码尺寸 {mask_u8.shape} 不一致。"
        )
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"半透明混合系数必须在 [0, 1] 内，收到 alpha={alpha}。")
    if contour_thickness < 0:
        raise ValueError(f"轮廓线宽必须大于等于 0，收到 contour_thickness={contour_thickness}。")

    if not bool(np.any(mask_u8)):
        return image_rgb.copy()

    if mask_kind == "binary":
        fill_rgb = _BINARY_FILL_RGB
        contour_rgb = _BINARY_CONTOUR_RGB
    else:
        fill_rgb = _SOFT_FILL_RGB
        contour_rgb = _SOFT_CONTOUR_RGB

    weight = (mask_u8.astype(np.float32) / 255.0) * float(alpha)
    weight_3 = weight[:, :, None]
    blended = image_rgb.astype(np.float32) * (1.0 - weight_3) + fill_rgb[None, None, :] * weight_3
    blended_u8: UInt8Image = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
    result: UInt8Image = np.where(mask_u8[:, :, None] > 0, blended_u8, image_rgb).astype(np.uint8)

    contour = extract_mask_contour(mask_u8, thickness=contour_thickness)
    if bool(contour.any()):
        result[contour] = contour_rgb
    return result


def resize_array_u8(array: UInt8Image, target_height: int, target_width: int) -> UInt8Image:
    if array.dtype != np.uint8 or array.ndim not in (2, 3):
        raise ValueError(
            f"待缩放数组必须是二维或三维 uint8，收到 shape={array.shape}, dtype={array.dtype}。"
        )
    if array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"待缩放数组宽高必须大于 0，收到 shape={array.shape}。")
    if target_height < 1 or target_width < 1:
        raise ValueError(
            f"目标尺寸必须大于等于 1，收到 target=({target_height}, {target_width})。"
        )

    src_h, src_w = int(array.shape[0]), int(array.shape[1])
    if src_h == target_height and src_w == target_width:
        return array.copy()

    src_y = (np.arange(target_height, dtype=np.float32) + 0.5) * (
        src_h / float(target_height)
    ) - 0.5
    src_x = (np.arange(target_width, dtype=np.float32) + 0.5) * (
        src_w / float(target_width)
    ) - 0.5
    src_y = np.clip(src_y, 0.0, float(src_h - 1))
    src_x = np.clip(src_x, 0.0, float(src_w - 1))

    y0 = np.floor(src_y).astype(np.intp)
    x0 = np.floor(src_x).astype(np.intp)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)

    wy = (src_y - y0).astype(np.float32)
    wx = (src_x - x0).astype(np.float32)
    if array.ndim == 3:
        wy_b = wy[:, None, None]
        wx_b = wx[None, :, None]
    else:
        wy_b = wy[:, None]
        wx_b = wx[None, :]

    arr_f = array.astype(np.float32)
    top_left = arr_f[y0[:, None], x0[None, :]]
    top_right = arr_f[y0[:, None], x1[None, :]]
    bottom_left = arr_f[y1[:, None], x0[None, :]]
    bottom_right = arr_f[y1[:, None], x1[None, :]]

    top = top_left * (1.0 - wx_b) + top_right * wx_b
    bottom = bottom_left * (1.0 - wx_b) + bottom_right * wx_b
    interp = top * (1.0 - wy_b) + bottom * wy_b
    resized: UInt8Image = np.clip(np.rint(interp), 0.0, 255.0).astype(np.uint8)
    return resized


def compute_tile_size(
    src_height: int,
    src_width: int,
    max_tile_side: int | None = DEFAULT_TILE_MAX_SIDE,
) -> tuple[int, int]:
    if src_height < 1 or src_width < 1:
        raise ValueError(f"源图像尺寸必须大于等于 1，收到 ({src_height}, {src_width})。")
    if max_tile_side is None:
        return src_height, src_width
    if max_tile_side < 1:
        raise ValueError(f"单元格最大边长必须大于等于 1，收到 max_tile_side={max_tile_side}。")

    longest = max(src_height, src_width)
    if longest <= max_tile_side:
        return src_height, src_width

    scale = float(max_tile_side) / float(longest)
    tile_h = max(1, int(round(src_height * scale)))
    tile_w = max(1, int(round(src_width * scale)))
    return tile_h, tile_w


def compose_multiview_grid(
    tiles: Mapping[ViewCoord, UInt8Image],
    gap: int = DEFAULT_GRID_GAP,
) -> UInt8Image:
    if gap < 0:
        raise ValueError(f"网格间距必须大于等于 0，收到 gap={gap}。")

    required = preview_sample_coords()
    missing = [coord.filename for coord in required if coord not in tiles]
    if missing:
        raise ValueError(f"多视角拼接缺少必需视角：{', '.join(missing[:6])}。")

    first = tiles[required[0]]
    if first.ndim != 3 or first.shape[2] != 3 or first.dtype != np.uint8:
        raise ValueError(
            f"网格单元必须是 RGB uint8 三维数组，收到 shape={first.shape}, dtype={first.dtype}。"
        )
    tile_h, tile_w = int(first.shape[0]), int(first.shape[1])
    if tile_h < 1 or tile_w < 1:
        raise ValueError(f"网格单元尺寸必须大于等于 1，收到 ({tile_h}, {tile_w})。")

    for coord in required[1:]:
        tile = tiles[coord]
        if tile.dtype != np.uint8 or tile.shape != (tile_h, tile_w, 3):
            raise ValueError(
                f"视角 {coord.filename} 尺寸或类型不一致："
                f"期望 {(tile_h, tile_w, 3)} uint8，收到 {tile.shape} {tile.dtype}。"
            )

    grid_n = len(PREVIEW_SAMPLE_INDICES)
    canvas_h = grid_n * tile_h + (grid_n - 1) * gap
    canvas_w = grid_n * tile_w + (grid_n - 1) * gap
    canvas: UInt8Image = np.empty((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:, :] = _GRID_BG_RGB

    if gap > 0:
        center_idx = PREVIEW_SAMPLE_INDICES.index(CENTER_INDEX)
        cy0 = center_idx * (tile_h + gap)
        cx0 = center_idx * (tile_w + gap)
        canvas[cy0 - gap : cy0 + tile_h + gap, cx0 - gap : cx0 + tile_w + gap] = _CENTER_FRAME_RGB

    for row, u in enumerate(PREVIEW_SAMPLE_INDICES):
        y0 = row * (tile_h + gap)
        for col, v in enumerate(PREVIEW_SAMPLE_INDICES):
            x0 = col * (tile_w + gap)
            canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = tiles[ViewCoord(u=u, v=v)]

    return canvas


def build_multiview_preview(
    views_rgb: Mapping[ViewCoord, UInt8Image],
    masks_u8: Mapping[ViewCoord, UInt8Image],
    mask_kind: MaskKind = "binary",
    alpha: float = 0.42,
    max_tile_side: int | None = DEFAULT_TILE_MAX_SIDE,
    gap: int = DEFAULT_GRID_GAP,
) -> UInt8Image:
    required = preview_sample_coords()
    missing_views = [coord.filename for coord in required if coord not in views_rgb]
    if missing_views:
        raise ValueError(f"缺少待拼接原图视角：{', '.join(missing_views[:6])}。")
    missing_masks = [coord.filename for coord in required if coord not in masks_u8]
    if missing_masks:
        raise ValueError(f"缺少待拼接掩码视角：{', '.join(missing_masks[:6])}。")

    first_rgb = views_rgb[required[0]]
    if first_rgb.ndim != 3 or first_rgb.shape[2] != 3 or first_rgb.dtype != np.uint8:
        raise ValueError(
            "原图必须是 RGB uint8 三维数组，"
            f"收到 shape={first_rgb.shape}, dtype={first_rgb.dtype}。"
        )
    src_h, src_w = int(first_rgb.shape[0]), int(first_rgb.shape[1])
    tile_h, tile_w = compute_tile_size(src_h, src_w, max_tile_side=max_tile_side)

    tiles: dict[ViewCoord, UInt8Image] = {}
    for coord in required:
        rgb = views_rgb[coord]
        mask = masks_u8[coord]
        if rgb.shape != (src_h, src_w, 3) or rgb.dtype != np.uint8:
            raise ValueError(
                f"原图视角 {coord.filename} 尺寸或类型不一致：收到 {rgb.shape} {rgb.dtype}。"
            )
        if mask.shape != (src_h, src_w) or mask.dtype != np.uint8:
            raise ValueError(
                f"掩码视角 {coord.filename} 尺寸或类型不一致：收到 {mask.shape} {mask.dtype}。"
            )

        tile_rgb = resize_array_u8(rgb, tile_h, tile_w)
        tile_mask = resize_array_u8(mask, tile_h, tile_w)
        if mask_kind == "binary":
            tile_mask = np.where(tile_mask >= 128, np.uint8(255), np.uint8(0)).astype(np.uint8)
        tiles[coord] = render_mask_overlay(
            image_rgb=tile_rgb,
            mask_u8=tile_mask,
            mask_kind=mask_kind,
            alpha=alpha,
            contour_thickness=1,
        )

    return compose_multiview_grid(tiles, gap=gap)
