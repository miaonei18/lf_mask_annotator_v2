from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from adapters.filesystem import (
    FileSystemMaskWriter,
    FileSystemSceneReader,
    ensure_disjoint_io_dirs,
)
from cli.main import main as cli_main
from core.grid import (
    EXPECTED_VIEW_COUNT,
    InputValidationError,
    ViewCoord,
    expected_view_coords,
    expected_view_filenames,
    validate_scene_filenames,
)
from core.pipeline import run_batch
from core.types import Float32Array, UInt8Image


class _SyntheticDepthEstimator:
    def predict_closeness(self, image_rgb: UInt8Image) -> Float32Array:
        gray = image_rgb.astype(np.float32).mean(axis=2) / 255.0
        clipped: Float32Array = np.asarray(np.clip(gray, 0.0, 1.0), dtype=np.float32)
        return clipped


def _write_uniform_scene(scene_dir: Path, width: int = 32, height: int = 24) -> None:
    scene_dir.mkdir(parents=True, exist_ok=True)
    for coord in expected_view_coords():
        arr = np.full((height, width, 3), 40, dtype=np.uint8)
        y0 = max(2, min(height - 10, 6 + coord.du // 2))
        x0 = max(2, min(width - 10, 10 + coord.dv // 2))
        arr[y0 : y0 + 8, x0 : x0 + 8] = [220, 210, 200]
        Image.fromarray(arr, mode="RGB").save(scene_dir / coord.filename, format="PNG")


def _hash_directory(root: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for file_path in sorted(root.rglob("*")):
        if file_path.is_file():
            rel = file_path.relative_to(root).as_posix()
            digests[rel] = hashlib.sha256(file_path.read_bytes()).hexdigest()
    return digests


def test_expected_view_coords_and_filenames_count_225() -> None:
    coords = expected_view_coords()
    names = expected_view_filenames()
    assert len(coords) == EXPECTED_VIEW_COUNT == 225
    assert len(names) == 225
    assert "00_00.png" in names
    assert "07_07.png" in names
    assert "14_14.png" in names
    center = [c for c in coords if c.filename == "07_07.png"][0]
    assert center == ViewCoord(u=7, v=7)
    assert center.du == 0
    assert center.dv == 0


def test_validate_scene_filenames_accepts_exact_225() -> None:
    validate_scene_filenames("demo_scene", expected_view_filenames())


def test_validate_scene_filenames_rejects_missing_view_with_chinese_error() -> None:
    names = set(expected_view_filenames())
    names.remove("07_07.png")
    with pytest.raises(InputValidationError) as exc_info:
        validate_scene_filenames("scene_missing", names)
    message = str(exc_info.value)
    assert "scene_missing" in message
    assert "缺少" in message
    assert "07_07.png" in message


def test_validate_scene_filenames_rejects_misnamed_view_with_chinese_error() -> None:
    names = set(expected_view_filenames())
    names.add("bad_view.png")
    with pytest.raises(InputValidationError) as exc_info:
        validate_scene_filenames("scene_bad_name", names)
    message = str(exc_info.value)
    assert "非法命名" in message
    assert "bad_view.png" in message


def test_filesystem_reader_rejects_mismatched_resolution(tmp_path: Path) -> None:
    input_root = tmp_path / "input"
    scene_dir = input_root / "scene_mismatch"
    _write_uniform_scene(scene_dir, width=24, height=20)

    bad_img = np.zeros((22, 24, 3), dtype=np.uint8)
    Image.fromarray(bad_img, mode="RGB").save(scene_dir / "08_08.png", format="PNG")

    reader = FileSystemSceneReader(input_root)
    with pytest.raises(InputValidationError) as exc_info:
        reader.inspect_scene("scene_mismatch")
    message = str(exc_info.value)
    assert "分辨率不一致" in message
    assert "08_08.png" in message


@pytest.mark.parametrize("mask_mode", ["both", "binary", "soft"])
def test_batch_preserves_input_hashes_and_switches_mask_modes(
    tmp_path: Path,
    mask_mode: str,
) -> None:
    input_root = tmp_path / "input"
    output_root = tmp_path / f"output_{mask_mode}"
    _write_uniform_scene(input_root / "scene_a", width=32, height=24)

    before_hashes = _hash_directory(input_root)
    reader = FileSystemSceneReader(input_root)
    writer = FileSystemMaskWriter(output_root)
    results = run_batch(
        reader=reader,
        writer=writer,
        depth_estimator=_SyntheticDepthEstimator(),
        mask_mode=mask_mode,  # type: ignore[arg-type]
        profile="auto",
    )
    after_hashes = _hash_directory(input_root)
    assert before_hashes == after_hashes
    assert len(results) == 1

    scene_out = output_root / "scene_a"
    meta = json.loads((scene_out / "meta.json").read_text(encoding="utf-8"))
    assert meta["scene_name"] == "scene_a"
    assert meta["view_count"] == 225
    assert meta["width"] == 32
    assert meta["height"] == 24
    assert meta["mask_mode"] == mask_mode

    expected_names = expected_view_filenames()
    if mask_mode in ("binary", "both"):
        bin_files = {p.name for p in (scene_out / "binary").iterdir() if p.is_file()}
        assert bin_files == expected_names
        with Image.open(scene_out / "binary" / "07_07.png") as img:
            assert img.mode == "L"
            assert img.size == (32, 24)
            arr = np.asarray(img)
            assert set(np.unique(arr).tolist()) <= {0, 255}
    else:
        assert not (scene_out / "binary").exists()

    if mask_mode in ("soft", "both"):
        soft_files = {p.name for p in (scene_out / "soft").iterdir() if p.is_file()}
        assert soft_files == expected_names
        with Image.open(scene_out / "soft" / "07_07.png") as img:
            assert img.mode == "L"
            assert img.size == (32, 24)
            arr = np.asarray(img)
            assert arr.dtype == np.uint8
    else:
        assert not (scene_out / "soft").exists()


def test_cli_rejects_missing_view_and_unsupported_profile(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_root = tmp_path / "input"
    output_root = tmp_path / "output"
    scene_dir = input_root / "broken_scene"
    _write_uniform_scene(scene_dir, width=20, height=20)
    (scene_dir / "14_14.png").unlink()

    code_missing = cli_main(
        ["run", "--input", str(input_root), "--output", str(output_root), "--mask-mode", "binary"]
    )
    err_missing = capsys.readouterr().err
    assert code_missing == 2
    assert "缺少" in err_missing
    assert "14_14.png" in err_missing

    with pytest.raises(SystemExit) as exc_info:
        cli_main(
            [
                "run",
                "--input",
                str(input_root),
                "--output",
                str(output_root),
                "--profile",
                "24g",
            ]
        )
    err_profile = capsys.readouterr().err
    assert exc_info.value.code == 2
    assert "auto" in err_profile
    assert "8g" in err_profile
    assert "12g" in err_profile
    assert "48g" in err_profile


def test_cli_rejects_output_overlapping_input(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_root = tmp_path / "input"
    _write_uniform_scene(input_root / "scene_a", width=20, height=20)

    code_same = cli_main(["run", "--input", str(input_root), "--output", str(input_root)])
    err_same = capsys.readouterr().err
    assert code_same == 2
    assert "不得与输入目录" in err_same
    assert "互相包含" in err_same

    nested_out = input_root / "nested_out"
    code_nested = cli_main(["manifest", "--input", str(input_root), "--output", str(nested_out)])
    err_nested = capsys.readouterr().err
    assert code_nested == 2
    assert "不得与输入目录" in err_nested
    assert "互相包含" in err_nested


def test_cli_rejects_output_ancestor_of_input_all_subcommands(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_root = tmp_path / "input"
    _write_uniform_scene(input_root / "input", width=20, height=20)
    center_mask = tmp_path / "center_mask.png"
    Image.fromarray(np.full((20, 20), 255, dtype=np.uint8), mode="L").save(
        center_mask, format="PNG"
    )

    before_hashes = _hash_directory(input_root)
    commands: tuple[list[str], ...] = (
        ["run", "--input", str(input_root), "--output", str(tmp_path), "--mask-mode", "binary"],
        ["preview", "--input", str(input_root), "--output", str(tmp_path)],
        ["manifest", "--input", str(input_root), "--output", str(tmp_path)],
        [
            "refine",
            "--scene",
            "input",
            "--center-mask",
            str(center_mask),
            "--input",
            str(input_root),
            "--output",
            str(tmp_path),
            "--mask-mode",
            "binary",
        ],
    )

    for argv in commands:
        code = cli_main(argv)
        err = capsys.readouterr().err
        assert code == 2
        assert "不得与输入目录" in err
        assert "互相包含" in err
        assert _hash_directory(input_root) == before_hashes
        assert not (input_root / "binary").exists()
        assert not (input_root / "soft").exists()
        assert not (input_root / "preview").exists()
        assert not (tmp_path / "manifest.csv").exists()

    deep_input = tmp_path / "level1" / "level2" / "input"
    with pytest.raises(InputValidationError, match="互相包含"):
        ensure_disjoint_io_dirs(deep_input, tmp_path)


def test_public_dataset_adapter_rejects_unknown_scene(tmp_path: Path) -> None:
    from adapters.public_dataset import download_stanford_scene

    with pytest.raises(InputValidationError, match="未知的公开光场样本名"):
        download_stanford_scene("nonexistent_scene", input_root=tmp_path)
