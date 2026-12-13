from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

from adapters.filesystem import (
    FileSystemManifestInspector,
    FileSystemManifestWriter,
    FileSystemMaskReader,
    FileSystemMaskWriter,
    FileSystemPreviewWriter,
    FileSystemSceneReader,
)
from cli.main import main as cli_main
from core.grid import (
    CENTER_INDEX,
    InputValidationError,
    ViewCoord,
    expected_view_coords,
    expected_view_filenames,
)
from core.pipeline import (
    export_batch_manifest,
    generate_batch_previews,
    refine_scene,
    run_batch,
)
from core.propagation import propagate_mask_to_view, propagate_masks_batch, soft_to_uint8
from core.segmentation import build_refined_center_segmentation
from core.types import Float32Array, UInt8Image

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


class _SyntheticDepthEstimator:
    def predict_closeness(self, image_rgb: UInt8Image) -> Float32Array:
        gray = image_rgb.astype(np.float32).mean(axis=2) / 255.0
        return np.asarray(np.clip(gray, 0.0, 1.0), dtype=np.float32)


def _hash_directory(root: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for file_path in sorted(root.rglob("*")):
        if file_path.is_file():
            rel = file_path.relative_to(root).as_posix()
            digests[rel] = hashlib.sha256(file_path.read_bytes()).hexdigest()
    return digests


def _write_textured_occlusion_scene(
    scene_dir: Path,
    *,
    width: int = 40,
    height: int = 32,
    fg_y0: int = 8,
    fg_y1: int = 24,
    fg_x0: int = 10,
    fg_x1: int = 28,
    fg_disp: float = 0.8,
    bg_disp: float = -0.2,
    sign_u: int = 1,
    sign_v: int = -1,
) -> None:
    scene_dir.mkdir(parents=True, exist_ok=True)
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    for coord in expected_view_coords():
        bg_y = yy - float(coord.du * sign_u) * bg_disp
        bg_x = xx - float(coord.dv * sign_v) * bg_disp
        bg = np.stack(
            [
                55.0 + 25.0 * np.sin(0.35 * bg_x + 0.15 * bg_y),
                65.0 + 25.0 * np.cos(0.30 * bg_y - 0.20 * bg_x),
                75.0 + 20.0 * np.sin(0.25 * (bg_x + bg_y)),
            ],
            axis=-1,
        )

        fg_y = yy - float(coord.du * sign_u) * fg_disp
        fg_x = xx - float(coord.dv * sign_v) * fg_disp
        fg_mask = (fg_y >= fg_y0) & (fg_y < fg_y1) & (fg_x >= fg_x0) & (fg_x < fg_x1)
        fg = np.stack(
            [
                205.0 + 30.0 * np.sin(0.55 * fg_x - 0.25 * fg_y),
                175.0 + 30.0 * np.cos(0.45 * fg_x + 0.50 * fg_y),
                165.0 + 25.0 * np.sin(0.60 * fg_y),
            ],
            axis=-1,
        )
        bg[fg_mask] = fg[fg_mask]
        img = np.clip(bg, 0.0, 255.0).astype(np.uint8)
        Image.fromarray(img, mode="RGB").save(scene_dir / coord.filename, format="PNG")


@settings(max_examples=30, deadline=None)
@given(
    height=st.integers(min_value=16, max_value=40),
    width=st.integers(min_value=16, max_value=40),
    pattern=st.sampled_from(["random", "patch", "all_zero", "all_one"]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_hypothesis_refined_binary_center_mask_preserves_edits_and_bounds(
    height: int,
    width: int,
    pattern: str,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    center_rgb: UInt8Image = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    disparity: Float32Array = rng.uniform(-3.0, 3.0, size=(height, width)).astype(np.float32)
    mono: Float32Array = rng.uniform(0.0, 1.0, size=(height, width)).astype(np.float32)

    if pattern == "all_zero":
        edited = np.zeros((height, width), dtype=np.uint8)
    elif pattern == "all_one":
        edited = np.full((height, width), 255, dtype=np.uint8)
    elif pattern == "patch":
        edited = np.zeros((height, width), dtype=np.uint8)
        edited[height // 4 : (3 * height) // 4, width // 4 : (3 * width) // 4] = 255
    else:
        edited = np.where(rng.random((height, width)) > 0.5, np.uint8(255), np.uint8(0)).astype(
            np.uint8
        )

    seg = build_refined_center_segmentation(
        center_rgb_u8=center_rgb,
        edited_center_mask_u8=edited,
        disparity_full=disparity,
        mono_closeness=mono,
        device=torch.device("cpu"),
    )

    assert np.array_equal(seg.binary_mask_u8, edited)
    assert np.array_equal(seg.soft_mask >= 0.5, edited == 255)
    assert np.array_equal(soft_to_uint8(seg.soft_mask) >= 128, edited == 255)
    assert seg.soft_mask.shape == (height, width)
    assert seg.propagation_disparity.shape == (height, width)
    assert seg.closeness_norm.shape == (height, width)
    assert bool(np.isfinite(seg.soft_mask).all())
    assert bool(np.isfinite(seg.propagation_disparity).all())
    assert bool(np.isfinite(seg.closeness_norm).all())
    assert float(seg.soft_mask.min()) >= 0.0
    assert float(seg.soft_mask.max()) <= 1.0
    assert float(seg.closeness_norm.min()) >= 0.0
    assert float(seg.closeness_norm.max()) <= 1.0
    assert abs(seg.foreground_ratio - float((edited == 255).mean())) < 1e-6

    fg_bool = edited == 255
    bg_bool = ~fg_bool
    if bool(fg_bool.any()) and bool(bg_bool.any()):
        assert float(seg.closeness_norm[fg_bool].min()) > float(seg.closeness_norm[bg_bool].max())


@settings(max_examples=15, deadline=None)
@given(
    height=st.integers(min_value=16, max_value=32),
    width=st.integers(min_value=16, max_value=32),
    sign_u=st.sampled_from([-1, 1]),
    sign_v=st.sampled_from([-1, 1]),
    disp_val=st.floats(min_value=-1.5, max_value=1.5, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_hypothesis_refined_soft_mask_preserves_transitions_and_conserves_225_views(
    height: int,
    width: int,
    sign_u: int,
    sign_v: int,
    disp_val: float,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    center_rgb: UInt8Image = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    edited_soft: UInt8Image = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
    edited_soft[0, 0] = 64
    edited_soft[0, 1] = 192
    disparity = np.full((height, width), disp_val, dtype=np.float32)
    mono: Float32Array = rng.uniform(0.0, 1.0, size=(height, width)).astype(np.float32)

    seg = build_refined_center_segmentation(
        center_rgb_u8=center_rgb,
        edited_center_mask_u8=edited_soft,
        disparity_full=disparity,
        mono_closeness=mono,
        device=torch.device("cpu"),
    )

    expected_soft = edited_soft.astype(np.float32) / 255.0
    expected_bin = np.where(edited_soft >= 128, np.uint8(255), np.uint8(0)).astype(np.uint8)
    assert np.allclose(seg.soft_mask, expected_soft, atol=1e-6)
    assert np.array_equal(soft_to_uint8(seg.soft_mask), edited_soft)
    assert np.array_equal(seg.binary_mask_u8, expected_bin)

    all_coords = expected_view_coords()
    propagated = propagate_masks_batch(
        center_soft_mask=seg.soft_mask,
        propagation_disparity=seg.propagation_disparity,
        closeness_norm=seg.closeness_norm,
        coords=all_coords,
        sign_u=sign_u,
        sign_v=sign_v,
        aspect_uv=1.0,
        device=torch.device("cpu"),
    )
    assert len(propagated) == 225
    center_idx = all_coords.index(ViewCoord(u=CENTER_INDEX, v=CENTER_INDEX))
    for idx, (soft_uv, bin_uv) in enumerate(propagated):
        assert soft_uv.shape == (height, width)
        assert bin_uv.shape == (height, width)
        assert soft_uv.dtype == np.float32
        assert bin_uv.dtype == np.uint8
        assert bool(np.isfinite(soft_uv).all())
        assert float(soft_uv.min()) >= 0.0
        assert float(soft_uv.max()) <= 1.0
        assert set(np.unique(bin_uv).tolist()) <= {0, 255}
        if idx == center_idx:
            assert np.allclose(soft_uv, seg.soft_mask, atol=1e-6)
            assert np.array_equal(bin_uv, seg.binary_mask_u8)


def test_refined_zbuffer_priority_prevents_added_fg_swallowing_and_erased_ghosting() -> None:
    height, width = 64, 64
    center_rgb = np.full((height, width, 3), 120, dtype=np.uint8)
    edited = np.zeros((height, width), dtype=np.uint8)
    edited[20:40, 20:40] = 255

    disparity = np.full((height, width), -0.5, dtype=np.float32)
    disparity[20:40, 20:40] = 1.5
    disparity[20:40, 44:56] = 1.5

    mono_inverted = np.full((height, width), 0.95, dtype=np.float32)
    mono_inverted[20:40, 20:40] = 0.05

    seg = build_refined_center_segmentation(
        center_rgb_u8=center_rgb,
        edited_center_mask_u8=edited,
        disparity_full=disparity,
        mono_closeness=mono_inverted,
        device=torch.device("cpu"),
    )

    _, bin_shifted = propagate_mask_to_view(
        center_soft_mask=seg.soft_mask,
        propagation_disparity=seg.propagation_disparity,
        closeness_norm=seg.closeness_norm,
        coord=ViewCoord(u=CENTER_INDEX, v=CENTER_INDEX + 2),
        sign_u=1,
        sign_v=1,
        aspect_uv=1.0,
        device=torch.device("cpu"),
    )
    expected_shifted = np.zeros((height, width), dtype=bool)
    expected_shifted[20:40, 23:43] = True
    actual = bin_shifted > 0
    iou = float(np.logical_and(actual, expected_shifted).sum()) / float(
        np.logical_or(actual, expected_shifted).sum()
    )
    assert iou > 0.85
    assert int(actual[20:40, 47:59].sum()) == 0


def test_center_mask_reader_supports_l_1_rgb_rgba_and_rejects_invalid_inputs(
    tmp_path: Path,
) -> None:
    mask_reader = FileSystemMaskReader(tmp_path / "output")
    expected_w, expected_h = 20, 16
    base = np.arange(expected_h * expected_w, dtype=np.uint16).reshape(expected_h, expected_w)
    gray = (base % 256).astype(np.uint8)

    l_path = tmp_path / "mask_l.png"
    Image.fromarray(gray, mode="L").save(l_path, format="PNG")
    assert np.array_equal(mask_reader.read_center_mask_file(l_path, expected_w, expected_h), gray)

    bilevel_bin = np.where(gray >= 128, np.uint8(255), np.uint8(0)).astype(np.uint8)
    one_path = tmp_path / "mask_1.png"
    Image.fromarray(bilevel_bin, mode="L").convert("1").save(one_path, format="PNG")
    assert np.array_equal(
        mask_reader.read_center_mask_file(one_path, expected_w, expected_h),
        bilevel_bin,
    )

    rgb_arr = np.stack([gray, gray, gray], axis=-1)
    rgb_path = tmp_path / "mask_rgb.png"
    Image.fromarray(rgb_arr, mode="RGB").save(rgb_path, format="PNG")
    assert np.array_equal(mask_reader.read_center_mask_file(rgb_path, expected_w, expected_h), gray)

    rgba_arr = np.stack([gray, gray, gray, np.full_like(gray, 255)], axis=-1)
    rgba_path = tmp_path / "mask_rgba.png"
    Image.fromarray(rgba_arr, mode="RGBA").save(rgba_path, format="PNG")
    assert np.array_equal(
        mask_reader.read_center_mask_file(rgba_path, expected_w, expected_h),
        gray,
    )

    with pytest.raises(InputValidationError) as exc_missing:
        mask_reader.read_center_mask_file(tmp_path / "missing.png", expected_w, expected_h)
    assert _CJK_RE.search(str(exc_missing.value)) is not None
    assert "找不到" in str(exc_missing.value)

    dir_path = tmp_path / "a_dir"
    dir_path.mkdir()
    with pytest.raises(InputValidationError) as exc_dir:
        mask_reader.read_center_mask_file(dir_path, expected_w, expected_h)
    assert "不是文件" in str(exc_dir.value)

    corrupt_path = tmp_path / "corrupt.png"
    corrupt_path.write_text("not a png", encoding="utf-8")
    with pytest.raises(InputValidationError) as exc_corrupt:
        mask_reader.read_center_mask_file(corrupt_path, expected_w, expected_h)
    assert "损坏" in str(exc_corrupt.value) or "有效图像" in str(exc_corrupt.value)

    wrong_size_path = tmp_path / "wrong_size.png"
    Image.fromarray(np.zeros((expected_h + 2, expected_w), dtype=np.uint8), mode="L").save(
        wrong_size_path,
        format="PNG",
    )
    with pytest.raises(InputValidationError) as exc_size:
        mask_reader.read_center_mask_file(wrong_size_path, expected_w, expected_h)
    assert "分辨率" in str(exc_size.value)
    assert "不一致" in str(exc_size.value)

    u16_path = tmp_path / "mask_16bit.png"
    Image.fromarray(np.zeros((expected_h, expected_w), dtype=np.uint16)).save(
        u16_path,
        format="PNG",
    )
    with pytest.raises(InputValidationError) as exc_mode:
        mask_reader.read_center_mask_file(u16_path, expected_w, expected_h)
    assert "模式" in str(exc_mode.value) or "位深" in str(exc_mode.value)


def test_refine_scene_isolates_target_updates_225_masks_meta_preview_and_preserves_others(
    tmp_path: Path,
) -> None:
    input_root = tmp_path / "input"
    output_root = tmp_path / "output"
    _write_textured_occlusion_scene(input_root / "scene_target", width=40, height=32)
    _write_textured_occlusion_scene(
        input_root / "scene_other",
        width=36,
        height=28,
        fg_y0=6,
        fg_y1=20,
        fg_x0=8,
        fg_x1=24,
    )

    reader = FileSystemSceneReader(input_root)
    writer = FileSystemMaskWriter(output_root)
    mask_reader = FileSystemMaskReader(output_root)
    preview_writer = FileSystemPreviewWriter(output_root)
    estimator = _SyntheticDepthEstimator()

    run_batch(reader=reader, writer=writer, depth_estimator=estimator, mask_mode="both")
    generate_batch_previews(reader=reader, mask_reader=mask_reader, preview_writer=preview_writer)

    input_hashes_before = _hash_directory(input_root)
    other_hashes_before = _hash_directory(output_root / "scene_other")
    target_preview_before = _hash_directory(output_root / "scene_target" / "preview")

    edited_mask = np.zeros((32, 40), dtype=np.uint8)
    edited_mask[6:26, 8:30] = 255
    edited_mask[6:10, 8:12] = 0
    edited_path = tmp_path / "edited_07_07.png"
    Image.fromarray(edited_mask, mode="L").save(edited_path, format="PNG")

    refined = refine_scene(
        scene_name="scene_target",
        center_mask_path=edited_path,
        reader=reader,
        writer=writer,
        mask_reader=mask_reader,
        preview_writer=preview_writer,
        depth_estimator=estimator,
        mask_mode="both",
        profile="auto",
    )

    assert _hash_directory(input_root) == input_hashes_before
    assert _hash_directory(output_root / "scene_other") == other_hashes_before

    target_dir = output_root / "scene_target"
    expected_names = expected_view_filenames()
    assert {p.name for p in (target_dir / "binary").iterdir() if p.is_file()} == expected_names
    assert {p.name for p in (target_dir / "soft").iterdir() if p.is_file()} == expected_names

    center_bin_out = np.asarray(Image.open(target_dir / "binary" / "07_07.png"), dtype=np.uint8)
    center_soft_out = np.asarray(Image.open(target_dir / "soft" / "07_07.png"), dtype=np.uint8)
    assert np.array_equal(center_bin_out, edited_mask)
    assert np.array_equal(center_soft_out >= 128, edited_mask == 255)
    assert bool(np.any((center_soft_out > 0) & (center_soft_out < 255)))

    meta = json.loads((target_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["refined"] is True
    assert meta["mask_mode"] == "both"
    assert meta["view_count"] == 225
    assert abs(float(meta["foreground_ratio"]) - float((edited_mask == 255).mean())) < 1e-5
    assert 0.0 <= float(meta["cross_view_consistency"]) <= 1.0
    assert refined.run_result.refined is True

    preview_dir = target_dir / "preview"
    expected_previews = {
        "07_07_overlay_binary.png",
        "multiview_grid_binary.png",
        "07_07_overlay_soft.png",
        "multiview_grid_soft.png",
    }
    assert {p.name for p in preview_dir.iterdir() if p.is_file()} == expected_previews
    assert _hash_directory(preview_dir) != target_preview_before

    summary, _ = export_batch_manifest(
        inspector=FileSystemManifestInspector(input_root, output_root),
        manifest_writer=FileSystemManifestWriter(output_root),
    )
    assert summary.total_scenes == 2
    assert summary.anomalous_scenes == 0


def test_refine_scene_allows_in_place_output_center_mask_and_mode_switch(tmp_path: Path) -> None:
    input_root = tmp_path / "input"
    output_root = tmp_path / "output"
    _write_textured_occlusion_scene(input_root / "scene_inplace", width=36, height=28)

    reader = FileSystemSceneReader(input_root)
    writer = FileSystemMaskWriter(output_root)
    mask_reader = FileSystemMaskReader(output_root)
    preview_writer = FileSystemPreviewWriter(output_root)
    estimator = _SyntheticDepthEstimator()

    run_batch(reader=reader, writer=writer, depth_estimator=estimator, mask_mode="both")
    generate_batch_previews(reader=reader, mask_reader=mask_reader, preview_writer=preview_writer)

    in_place_path = output_root / "scene_inplace" / "binary" / "07_07.png"
    edited_bin = np.zeros((28, 36), dtype=np.uint8)
    edited_bin[6:22, 8:28] = 255
    Image.fromarray(edited_bin, mode="L").save(in_place_path, format="PNG")

    refine_scene(
        scene_name="scene_inplace",
        center_mask_path=in_place_path,
        reader=reader,
        writer=writer,
        mask_reader=mask_reader,
        preview_writer=preview_writer,
        depth_estimator=estimator,
        mask_mode="both",
    )
    reloaded_bin = np.asarray(Image.open(in_place_path), dtype=np.uint8)
    assert np.array_equal(reloaded_bin, edited_bin)

    refine_scene(
        scene_name="scene_inplace",
        center_mask_path=in_place_path,
        reader=reader,
        writer=writer,
        mask_reader=mask_reader,
        preview_writer=preview_writer,
        depth_estimator=estimator,
        mask_mode="soft",
    )
    scene_out = output_root / "scene_inplace"
    assert not (scene_out / "binary").exists()
    assert len(list((scene_out / "soft").iterdir())) == 225
    reloaded_soft = np.asarray(Image.open(scene_out / "soft" / "07_07.png"), dtype=np.uint8)
    assert np.array_equal(reloaded_soft >= 128, edited_bin == 255)
    preview_files = {p.name for p in (scene_out / "preview").iterdir() if p.is_file()}
    assert preview_files == {"07_07_overlay_soft.png", "multiview_grid_soft.png"}


def test_cli_refine_reports_clear_chinese_errors_without_touching_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_root = tmp_path / "input"
    output_root = tmp_path / "output"
    _write_textured_occlusion_scene(input_root / "scene_ok", width=24, height=20)
    (output_root / "scene_ok").mkdir(parents=True)
    sentinel = output_root / "scene_ok" / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")
    output_before = _hash_directory(output_root)

    valid_mask = tmp_path / "valid_mask.png"
    Image.fromarray(np.zeros((20, 24), dtype=np.uint8), mode="L").save(valid_mask, format="PNG")

    code_missing_scene = cli_main(
        [
            "refine",
            "--scene",
            "no_such_scene",
            "--center-mask",
            str(valid_mask),
            "--input",
            str(input_root),
            "--output",
            str(output_root),
        ]
    )
    err_missing_scene = capsys.readouterr().err
    assert code_missing_scene == 2
    assert "no_such_scene" in err_missing_scene
    assert _CJK_RE.search(err_missing_scene) is not None

    code_bad_scene = cli_main(
        [
            "refine",
            "--scene",
            "../escape",
            "--center-mask",
            str(valid_mask),
            "--input",
            str(input_root),
            "--output",
            str(output_root),
        ]
    )
    err_bad_scene = capsys.readouterr().err
    assert code_bad_scene == 2
    assert "非法场景名" in err_bad_scene

    code_missing_mask = cli_main(
        [
            "refine",
            "--scene",
            "scene_ok",
            "--center-mask",
            str(tmp_path / "absent.png"),
            "--input",
            str(input_root),
            "--output",
            str(output_root),
        ]
    )
    err_missing_mask = capsys.readouterr().err
    assert code_missing_mask == 2
    assert "找不到中心掩码文件" in err_missing_mask

    bad_size_mask = tmp_path / "bad_size.png"
    Image.fromarray(np.zeros((24, 24), dtype=np.uint8), mode="L").save(bad_size_mask, format="PNG")
    code_bad_size = cli_main(
        [
            "refine",
            "--scene",
            "scene_ok",
            "--center-mask",
            str(bad_size_mask),
            "--input",
            str(input_root),
            "--output",
            str(output_root),
        ]
    )
    err_bad_size = capsys.readouterr().err
    assert code_bad_size == 2
    assert "分辨率" in err_bad_size
    assert "不一致" in err_bad_size

    corrupt_mask = tmp_path / "corrupt.png"
    corrupt_mask.write_text("corrupt", encoding="utf-8")
    code_corrupt = cli_main(
        [
            "refine",
            "--scene",
            "scene_ok",
            "--center-mask",
            str(corrupt_mask),
            "--input",
            str(input_root),
            "--output",
            str(output_root),
        ]
    )
    err_corrupt = capsys.readouterr().err
    assert code_corrupt == 2
    assert "损坏" in err_corrupt or "有效图像" in err_corrupt

    assert _hash_directory(output_root) == output_before
