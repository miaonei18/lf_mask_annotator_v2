from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

from cli.main import main as cli_main
from core.grid import ViewCoord, expected_view_coords
from core.preview import (
    PREVIEW_SAMPLE_INDICES,
    build_multiview_preview,
    compose_multiview_grid,
    compute_tile_size,
    extract_mask_contour,
    preview_sample_coords,
    render_mask_overlay,
)
from core.types import MaskKind, UInt8Image


def _hash_directory(root: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for file_path in sorted(root.rglob("*")):
        if file_path.is_file():
            rel = file_path.relative_to(root).as_posix()
            digests[rel] = hashlib.sha256(file_path.read_bytes()).hexdigest()
    return digests


def _write_synthetic_scene_and_masks(
    input_root: Path,
    output_root: Path,
    scene_name: str,
    mask_kinds: tuple[MaskKind, ...],
    width: int = 40,
    height: int = 30,
) -> None:
    scene_in = input_root / scene_name
    scene_in.mkdir(parents=True, exist_ok=True)
    scene_out = output_root / scene_name
    for kind in mask_kinds:
        (scene_out / kind).mkdir(parents=True, exist_ok=True)

    for coord in expected_view_coords():
        rgb = np.full((height, width, 3), (45, 70, 95), dtype=np.uint8)
        y0 = max(2, min(height - 10, 8 + coord.du // 2))
        x0 = max(2, min(width - 12, 12 + coord.dv // 2))
        rgb[y0 : y0 + 8, x0 : x0 + 10] = (180, 190, 200)
        Image.fromarray(rgb, mode="RGB").save(scene_in / coord.filename, format="PNG")

        if "binary" in mask_kinds:
            mask_bin = np.zeros((height, width), dtype=np.uint8)
            mask_bin[y0 : y0 + 8, x0 : x0 + 10] = 255
            Image.fromarray(mask_bin, mode="L").save(
                scene_out / "binary" / coord.filename,
                format="PNG",
            )
        if "soft" in mask_kinds:
            mask_soft = np.zeros((height, width), dtype=np.uint8)
            sy0, sy1 = max(0, y0 - 1), min(height, y0 + 9)
            sx0, sx1 = max(0, x0 - 1), min(width, x0 + 11)
            mask_soft[sy0:sy1, sx0:sx1] = 96
            mask_soft[y0 : y0 + 8, x0 : x0 + 10] = 240
            Image.fromarray(mask_soft, mode="L").save(
                scene_out / "soft" / coord.filename,
                format="PNG",
            )


@settings(max_examples=30, deadline=None)
@given(
    height=st.integers(min_value=8, max_value=48),
    width=st.integers(min_value=8, max_value=48),
    mask_kind=st.sampled_from(["binary", "soft"]),
    alpha=st.floats(min_value=0.1, max_value=0.9, allow_nan=False, allow_infinity=False),
    contour_thickness=st.integers(min_value=0, max_value=3),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_hypothesis_overlay_shape_zero_mask_and_determinism(
    height: int,
    width: int,
    mask_kind: MaskKind,
    alpha: float,
    contour_thickness: int,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    image_rgb: UInt8Image = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    zero_mask = np.zeros((height, width), dtype=np.uint8)

    zero_overlay = render_mask_overlay(
        image_rgb=image_rgb,
        mask_u8=zero_mask,
        mask_kind=mask_kind,
        alpha=alpha,
        contour_thickness=contour_thickness,
    )
    assert zero_overlay.shape == (height, width, 3)
    assert zero_overlay.dtype == np.uint8
    assert np.array_equal(zero_overlay, image_rgb)

    rand_mask: UInt8Image = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
    overlay_a = render_mask_overlay(
        image_rgb=image_rgb,
        mask_u8=rand_mask,
        mask_kind=mask_kind,
        alpha=alpha,
        contour_thickness=contour_thickness,
    )
    overlay_b = render_mask_overlay(
        image_rgb=image_rgb,
        mask_u8=rand_mask,
        mask_kind=mask_kind,
        alpha=alpha,
        contour_thickness=contour_thickness,
    )
    assert overlay_a.shape == (height, width, 3)
    assert overlay_a.dtype == np.uint8
    assert np.array_equal(overlay_a, overlay_b)

    zero_positions = rand_mask == 0
    if bool(zero_positions.any()):
        assert np.array_equal(overlay_a[zero_positions], image_rgb[zero_positions])


@settings(max_examples=25, deadline=None)
@given(
    height=st.integers(min_value=16, max_value=44),
    width=st.integers(min_value=16, max_value=44),
    mask_kind=st.sampled_from(["binary", "soft"]),
)
def test_hypothesis_nonzero_mask_tints_foreground_and_highlights_contour(
    height: int,
    width: int,
    mask_kind: MaskKind,
) -> None:
    image_rgb = np.full((height, width, 3), (30, 40, 50), dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)
    y0, y1 = 4, height - 4
    x0, x1 = 4, width - 4
    mask[y0:y1, x0:x1] = 255

    contour = extract_mask_contour(mask, thickness=1)
    assert bool(contour.any())
    assert bool(contour[y0, x0])
    assert bool(contour[y1 - 1, x1 - 1])
    assert not bool(contour[y0 - 1, x0])
    assert not bool(contour[(y0 + y1) // 2, (x0 + x1) // 2])

    overlay = render_mask_overlay(
        image_rgb=image_rgb,
        mask_u8=mask,
        mask_kind=mask_kind,
        alpha=0.5,
        contour_thickness=1,
    )
    interior_pixel = overlay[(y0 + y1) // 2, (x0 + x1) // 2]
    contour_pixel = overlay[y0, x0]
    background_pixel = overlay[0, 0]

    assert np.array_equal(background_pixel, image_rgb[0, 0])
    assert not np.array_equal(interior_pixel, image_rgb[(y0 + y1) // 2, (x0 + x1) // 2])
    assert not np.array_equal(contour_pixel, interior_pixel)
    assert not np.array_equal(contour_pixel, image_rgb[y0, x0])


@settings(max_examples=25, deadline=None)
@given(
    src_h=st.integers(min_value=10, max_value=80),
    src_w=st.integers(min_value=10, max_value=80),
    max_tile_side=st.integers(min_value=8, max_value=64),
    gap=st.integers(min_value=0, max_value=6),
    mask_kind=st.sampled_from(["binary", "soft"]),
)
def test_hypothesis_multiview_grid_dimensions_and_order_conservation(
    src_h: int,
    src_w: int,
    max_tile_side: int,
    gap: int,
    mask_kind: MaskKind,
) -> None:
    coords = preview_sample_coords()
    assert len(coords) == 25

    views: dict[ViewCoord, UInt8Image] = {}
    masks: dict[ViewCoord, UInt8Image] = {}
    for coord in coords:
        color = np.array([coord.u * 15, coord.v * 15, 100], dtype=np.uint8)
        views[coord] = np.broadcast_to(color, (src_h, src_w, 3)).copy()
        masks[coord] = np.zeros((src_h, src_w), dtype=np.uint8)

    grid = build_multiview_preview(
        views_rgb=views,
        masks_u8=masks,
        mask_kind=mask_kind,
        max_tile_side=max_tile_side,
        gap=gap,
    )
    tile_h, tile_w = compute_tile_size(src_h, src_w, max_tile_side=max_tile_side)
    expected_h = 5 * tile_h + 4 * gap
    expected_w = 5 * tile_w + 4 * gap

    assert grid.shape == (expected_h, expected_w, 3)
    assert grid.dtype == np.uint8

    for row, u in enumerate(PREVIEW_SAMPLE_INDICES):
        y0 = row * (tile_h + gap)
        for col, v in enumerate(PREVIEW_SAMPLE_INDICES):
            x0 = col * (tile_w + gap)
            cell = grid[y0 : y0 + tile_h, x0 : x0 + tile_w]
            expected_color = np.array([u * 15, v * 15, 100], dtype=np.uint8)
            assert np.array_equal(cell[tile_h // 2, tile_w // 2], expected_color)


def test_compose_multiview_grid_rejects_missing_coord() -> None:
    coords = preview_sample_coords()
    tiles = {coord: np.zeros((10, 12, 3), dtype=np.uint8) for coord in coords[:-1]}
    with pytest.raises(ValueError) as exc_info:
        compose_multiview_grid(tiles)
    assert "缺少必需视角" in str(exc_info.value)


@pytest.mark.parametrize(
    "mask_kinds",
    [
        ("binary",),
        ("soft",),
        ("binary", "soft"),
    ],
)
def test_cli_preview_supports_binary_soft_and_both_without_mutating_inputs(
    tmp_path: Path,
    mask_kinds: tuple[MaskKind, ...],
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_root = tmp_path / "input"
    output_root = tmp_path / "output"
    _write_synthetic_scene_and_masks(
        input_root=input_root,
        output_root=output_root,
        scene_name="demo_scene",
        mask_kinds=mask_kinds,
        width=40,
        height=30,
    )

    input_hashes_before = _hash_directory(input_root)
    mask_hashes_before = {
        kind: _hash_directory(output_root / "demo_scene" / kind) for kind in mask_kinds
    }

    code = cli_main(["preview", "--input", str(input_root), "--output", str(output_root)])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert "demo_scene" in captured.out
    assert "(0,3,7,11,14)x(0,3,7,11,14)" in captured.out

    assert _hash_directory(input_root) == input_hashes_before
    for kind in mask_kinds:
        assert _hash_directory(output_root / "demo_scene" / kind) == mask_hashes_before[kind]

    preview_dir = output_root / "demo_scene" / "preview"
    assert preview_dir.is_dir()

    expected_files: set[str] = set()
    for kind in mask_kinds:
        center_name = f"07_07_overlay_{kind}.png"
        grid_name = f"multiview_grid_{kind}.png"
        expected_files.update({center_name, grid_name})

        with Image.open(preview_dir / center_name) as center_img:
            assert center_img.mode == "RGB"
            assert center_img.size == (40, 30)
        with Image.open(preview_dir / grid_name) as grid_img:
            assert grid_img.mode == "RGB"
            assert grid_img.size == (5 * 40 + 4 * 4, 5 * 30 + 4 * 4)

    actual_files = {p.name for p in preview_dir.iterdir() if p.is_file()}
    assert actual_files == expected_files


def test_cli_preview_reports_clear_chinese_errors_for_missing_scene_or_masks(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_root = tmp_path / "input"
    output_root = tmp_path / "output"
    _write_synthetic_scene_and_masks(
        input_root=input_root,
        output_root=output_root,
        scene_name="scene_ok",
        mask_kinds=("binary",),
        width=24,
        height=20,
    )

    code_missing_out_dir = cli_main(
        ["preview", "--input", str(input_root), "--output", str(tmp_path / "missing_output")]
    )
    err_missing_out_dir = capsys.readouterr().err
    assert code_missing_out_dir == 2
    assert "输出目录不存在" in err_missing_out_dir

    (output_root / "orphan_output_scene" / "binary").mkdir(parents=True)
    code_orphan_out = cli_main(
        ["preview", "--input", str(input_root), "--output", str(output_root)]
    )
    err_orphan_out = capsys.readouterr().err
    assert code_orphan_out == 2
    assert "缺少对应输入原图" in err_orphan_out
    assert "orphan_output_scene" in err_orphan_out
    (output_root / "orphan_output_scene" / "binary").rmdir()
    (output_root / "orphan_output_scene").rmdir()

    (input_root / "scene_no_output").mkdir(parents=True)
    code_missing_output = cli_main(
        ["preview", "--input", str(input_root), "--output", str(output_root)]
    )
    err_missing_output = capsys.readouterr().err
    assert code_missing_output == 2
    assert "缺少对应掩码输出目录" in err_missing_output
    assert "scene_no_output" in err_missing_output

    (output_root / "scene_no_output").mkdir(parents=True)
    _write_synthetic_scene_and_masks(
        input_root=input_root,
        output_root=tmp_path / "unused",
        scene_name="scene_no_output",
        mask_kinds=(),
        width=24,
        height=20,
    )
    code_no_mask_subdirs = cli_main(
        ["preview", "--input", str(input_root), "--output", str(output_root)]
    )
    err_no_mask_subdirs = capsys.readouterr().err
    assert code_no_mask_subdirs == 2
    assert "未找到 binary/ 或 soft/" in err_no_mask_subdirs
    (output_root / "scene_no_output").rmdir()
    for p in (input_root / "scene_no_output").iterdir():
        p.unlink()
    (input_root / "scene_no_output").rmdir()

    (output_root / "scene_ok" / "binary" / "03_11.png").unlink()
    code_missing_mask_file = cli_main(
        ["preview", "--input", str(input_root), "--output", str(output_root)]
    )
    err_missing_mask_file = capsys.readouterr().err
    assert code_missing_mask_file == 2
    assert "缺少" in err_missing_mask_file
    assert "03_11.png" in err_missing_mask_file

    bad_mask = np.zeros((22, 24), dtype=np.uint8)
    Image.fromarray(bad_mask, mode="L").save(
        output_root / "scene_ok" / "binary" / "03_11.png",
        format="PNG",
    )
    code_bad_size = cli_main(
        ["preview", "--input", str(input_root), "--output", str(output_root)]
    )
    err_bad_size = capsys.readouterr().err
    assert code_bad_size == 2
    assert "不一致" in err_bad_size
    assert "03_11.png" in err_bad_size
