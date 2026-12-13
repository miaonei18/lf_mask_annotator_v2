from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

from cli.main import main as cli_main
from core.grid import EXPECTED_VIEW_COUNT, expected_view_coords
from core.manifest import (
    MANIFEST_COLUMNS,
    NORMAL_ANOMALY_TEXT,
    UNKNOWN_PROFILE,
    ManifestRow,
    MaskKindAudit,
    SceneManifestObservation,
    SceneMetaAudit,
    build_manifest_row,
    build_manifest_rows,
    format_manifest_csv,
)
from core.types import MaskKind

_SIX_DECIMALS_RE = re.compile(r"^\d+\.\d{6}$")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _hash_directory(root: Path, exclude_names: frozenset[str] = frozenset()) -> dict[str, str]:
    digests: dict[str, str] = {}
    if not root.exists():
        return digests
    for file_path in sorted(root.rglob("*")):
        if file_path.is_file() and file_path.name not in exclude_names:
            rel = file_path.relative_to(root).as_posix()
            digests[rel] = hashlib.sha256(file_path.read_bytes()).hexdigest()
    return digests


def _write_synthetic_input_scene(
    input_root: Path,
    scene_name: str,
    width: int = 32,
    height: int = 24,
) -> None:
    scene_dir = input_root / scene_name
    scene_dir.mkdir(parents=True, exist_ok=True)
    rgb = np.full((height, width, 3), (40, 60, 80), dtype=np.uint8)
    rgb[4 : height - 4, 6 : width - 6] = (180, 190, 200)
    image = Image.fromarray(rgb, mode="RGB")
    for coord in expected_view_coords():
        image.save(scene_dir / coord.filename, format="PNG")


def _write_synthetic_output_masks(
    output_root: Path,
    scene_name: str,
    mask_kinds: tuple[MaskKind, ...],
    width: int = 32,
    height: int = 24,
    fill_mode: str = "half",
) -> float:
    scene_out = output_root / scene_name
    scene_out.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((height, width), dtype=np.uint8)
    if fill_mode == "half":
        mask[height // 4 : (3 * height) // 4, width // 4 : (3 * width) // 4] = 255
    elif fill_mode == "all_black":
        mask[:, :] = 0
    elif fill_mode == "all_white":
        mask[:, :] = 255

    fg_ratio = float((mask >= 128).mean())
    for kind in mask_kinds:
        kind_dir = scene_out / kind
        kind_dir.mkdir(parents=True, exist_ok=True)
        img_mask = Image.fromarray(mask, mode="L")
        for coord in expected_view_coords():
            img_mask.save(kind_dir / coord.filename, format="PNG")
    return fg_ratio


def _write_meta_json(
    output_root: Path,
    scene_name: str,
    mask_mode: str,
    fg_ratio: float,
    consistency: float = 0.995,
    effective_profile: str = "auto",
    fg_disp: float = 1.2,
    bg_disp: float = -0.4,
    fg_depth: float = 0.75,
    bg_depth: float = 0.15,
    width: int = 32,
    height: int = 24,
) -> None:
    meta = {
        "scene_name": scene_name,
        "view_count": EXPECTED_VIEW_COUNT,
        "grid_size": [15, 15],
        "center_view": "07_07.png",
        "width": width,
        "height": height,
        "mask_mode": mask_mode,
        "effective_profile": effective_profile,
        "device": "cuda",
        "foreground_ratio": round(fg_ratio, 6),
        "cross_view_consistency": round(consistency, 6),
        "center_foreground_disparity": fg_disp,
        "center_background_disparity": bg_disp,
        "center_foreground_depth_score": fg_depth,
        "center_background_depth_score": bg_depth,
    }
    meta_path = output_root / scene_name / "meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _healthy_observation(
    scene_name: str = "scene_ok",
    width: int = 768,
    height: int = 1024,
    mask_mode: str = "both",
    profile: str = "auto",
    fg_ratio: float = 0.45,
    consistency: float = 0.995,
    fg_disp: float = 1.1,
    bg_disp: float = -0.6,
    fg_depth: float = 0.72,
    bg_depth: float = 0.18,
) -> SceneManifestObservation:
    full_audit = MaskKindAudit(present_count=EXPECTED_VIEW_COUNT, valid_count=EXPECTED_VIEW_COUNT)
    binary_audit = full_audit if mask_mode in ("binary", "both") else None
    soft_audit = full_audit if mask_mode in ("soft", "both") else None
    return SceneManifestObservation(
        scene_name=scene_name,
        input_width=width,
        input_height=height,
        output_dir_exists=True,
        binary_audit=binary_audit,
        soft_audit=soft_audit,
        verified_view_count=EXPECTED_VIEW_COUNT,
        measured_foreground_ratio=fg_ratio,
        meta=SceneMetaAudit(
            exists=True,
            effective_profile=profile,
            mask_mode=mask_mode,
            foreground_ratio=fg_ratio,
            cross_view_consistency=consistency,
            center_foreground_disparity=fg_disp,
            center_background_disparity=bg_disp,
            center_foreground_depth_score=fg_depth,
            center_background_depth_score=bg_depth,
        ),
    )


_SCENE_NAME_STRATEGY = st.text(
    alphabet=st.characters(
        whitelist_categories=("Ll", "Lu", "Nd", "Lo"),
        whitelist_characters="_-,\"' ",
    ),
    min_size=1,
    max_size=24,
).filter(lambda s: bool(s.strip()))

_FLOAT_WITH_EXTREMES = st.one_of(
    st.floats(min_value=-0.5, max_value=1.5, allow_nan=False, allow_infinity=False),
    st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    st.none(),
)


@st.composite
def _random_observation_strategy(draw: st.DrawFn, scene_name: str) -> SceneManifestObservation:
    width = draw(st.one_of(st.integers(min_value=8, max_value=2048), st.none()))
    height = draw(st.one_of(st.integers(min_value=8, max_value=2048), st.none()))
    output_exists = draw(st.booleans())
    has_binary = draw(st.booleans()) if output_exists else False
    has_soft = draw(st.booleans()) if output_exists else False

    def _draw_audit() -> MaskKindAudit:
        present = draw(st.integers(min_value=0, max_value=EXPECTED_VIEW_COUNT))
        mismatch = draw(st.integers(min_value=0, max_value=present))
        corrupt = draw(st.integers(min_value=0, max_value=present - mismatch))
        valid = present - mismatch - corrupt
        return MaskKindAudit(
            present_count=present,
            valid_count=valid,
            resolution_mismatch_count=mismatch,
            corrupt_count=corrupt,
            unexpected_file_count=draw(st.integers(min_value=0, max_value=3)),
        )

    binary_audit = _draw_audit() if has_binary else None
    soft_audit = _draw_audit() if has_soft else None
    meta_exists = draw(st.booleans()) if output_exists else False
    meta = SceneMetaAudit(
        exists=meta_exists,
        parse_error=draw(st.sampled_from([None, "JSON 格式无效"])) if meta_exists else None,
        effective_profile=draw(st.sampled_from([None, "", "auto", "8g", "12g", "48g"])),
        mask_mode=draw(st.sampled_from([None, "binary", "soft", "both"])),
        foreground_ratio=draw(_FLOAT_WITH_EXTREMES),
        cross_view_consistency=draw(_FLOAT_WITH_EXTREMES),
        center_foreground_disparity=draw(_FLOAT_WITH_EXTREMES),
        center_background_disparity=draw(_FLOAT_WITH_EXTREMES),
        center_foreground_depth_score=draw(_FLOAT_WITH_EXTREMES),
        center_background_depth_score=draw(_FLOAT_WITH_EXTREMES),
        has_invalid_numeric_field=draw(st.booleans()),
    )
    return SceneManifestObservation(
        scene_name=scene_name,
        input_width=width,
        input_height=height,
        output_dir_exists=output_exists,
        binary_audit=binary_audit,
        soft_audit=soft_audit,
        measured_foreground_ratio=draw(_FLOAT_WITH_EXTREMES) if output_exists else None,
        meta=meta,
    )


@st.composite
def _observation_batch_strategy(draw: st.DrawFn) -> list[SceneManifestObservation]:
    names = draw(st.lists(_SCENE_NAME_STRATEGY, min_size=0, max_size=18, unique=True))
    return [draw(_random_observation_strategy(name)) for name in names]


@settings(max_examples=40, deadline=None)
@given(observations=_observation_batch_strategy())
def test_hypothesis_row_count_order_numeric_validity_and_csv_roundtrip(
    observations: list[SceneManifestObservation],
) -> None:
    rows = build_manifest_rows(observations)
    assert len(rows) == len(observations)
    expected_names = sorted(obs.scene_name for obs in observations)
    assert [row.scene_name for row in rows] == expected_names

    csv_text = format_manifest_csv(rows)
    parsed = list(csv.reader(io.StringIO(csv_text, newline="")))
    assert len(parsed) == len(observations) + 1
    assert tuple(parsed[0]) == MANIFEST_COLUMNS

    for parsed_row, expected_name in zip(parsed[1:], expected_names, strict=True):
        assert len(parsed_row) == len(MANIFEST_COLUMNS)
        assert parsed_row[0] == expected_name

        view_count = int(parsed_row[1])
        assert 0 <= view_count <= EXPECTED_VIEW_COUNT
        assert parsed_row[3] in {"binary", "soft", "both", "none"}
        assert parsed_row[4].strip() != ""

        fg_str, cons_str = parsed_row[5], parsed_row[6]
        assert _SIX_DECIMALS_RE.match(fg_str), fg_str
        assert _SIX_DECIMALS_RE.match(cons_str), cons_str
        fg_val, cons_val = float(fg_str), float(cons_str)
        assert math.isfinite(fg_val) and 0.0 <= fg_val <= 1.0
        assert math.isfinite(cons_val) and 0.0 <= cons_val <= 1.0

        assert parsed_row[7] != ""
        assert _CJK_RE.search(parsed_row[7]) is not None

    reversed_rows = build_manifest_rows(list(reversed(observations)))
    assert format_manifest_csv(reversed_rows) == csv_text


@settings(max_examples=30, deadline=None)
@given(
    width=st.integers(min_value=16, max_value=4096),
    height=st.integers(min_value=16, max_value=4096),
    mask_mode=st.sampled_from(["binary", "soft", "both"]),
    profile=st.sampled_from(["auto", "8g", "12g", "48g"]),
    fg_ratio=st.floats(min_value=0.01, max_value=0.99, allow_nan=False, allow_infinity=False),
    consistency=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    bg_disp=st.floats(min_value=-4.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    disp_gap=st.floats(min_value=0.0, max_value=4.0, allow_nan=False, allow_infinity=False),
    bg_depth=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
    depth_gap=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_healthy_scene_always_reports_normal(
    width: int,
    height: int,
    mask_mode: str,
    profile: str,
    fg_ratio: float,
    consistency: float,
    bg_disp: float,
    disp_gap: float,
    bg_depth: float,
    depth_gap: float,
) -> None:
    obs = _healthy_observation(
        width=width,
        height=height,
        mask_mode=mask_mode,
        profile=profile,
        fg_ratio=fg_ratio,
        consistency=consistency,
        fg_disp=bg_disp + disp_gap,
        bg_disp=bg_disp,
        fg_depth=bg_depth + depth_gap,
        bg_depth=bg_depth,
    )
    row = build_manifest_row(obs)
    assert row.anomaly == NORMAL_ANOMALY_TEXT
    assert row.is_normal is True
    assert row.view_count == EXPECTED_VIEW_COUNT
    assert row.resolution == f"{width}x{height}"
    assert row.mask_mode == mask_mode
    assert row.effective_profile == profile


@settings(max_examples=30, deadline=None)
@given(
    present_count=st.integers(min_value=0, max_value=EXPECTED_VIEW_COUNT - 1),
    mismatch_count=st.integers(min_value=1, max_value=EXPECTED_VIEW_COUNT),
    low_fg=st.floats(min_value=0.0, max_value=0.0099, allow_nan=False, allow_infinity=False),
    high_fg=st.floats(min_value=0.9901, max_value=1.0, allow_nan=False, allow_infinity=False),
    bg_depth=st.floats(min_value=0.2, max_value=0.95, allow_nan=False, allow_infinity=False),
    invert_gap=st.floats(min_value=0.01, max_value=0.19, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_anomalies_produce_explicit_chinese_messages(
    present_count: int,
    mismatch_count: int,
    low_fg: float,
    high_fg: float,
    bg_depth: float,
    invert_gap: float,
) -> None:
    missing_out = build_manifest_row(
        SceneManifestObservation(
            scene_name="s_missing_out",
            input_width=64,
            input_height=48,
            output_dir_exists=False,
        )
    )
    assert not missing_out.is_normal
    assert "缺少输出目录" in missing_out.anomaly
    assert missing_out.mask_mode == "none"
    assert missing_out.effective_profile == UNKNOWN_PROFILE

    short_views = build_manifest_row(
        SceneManifestObservation(
            scene_name="s_short",
            input_width=64,
            input_height=48,
            output_dir_exists=True,
            binary_audit=MaskKindAudit(present_count=present_count, valid_count=present_count),
            verified_view_count=present_count,
            measured_foreground_ratio=0.4,
            meta=_healthy_observation(mask_mode="binary").meta,
        )
    )
    assert not short_views.is_normal
    assert "不足 225" in short_views.anomaly
    assert short_views.view_count == present_count

    bad_res = build_manifest_row(
        SceneManifestObservation(
            scene_name="s_res",
            input_width=64,
            input_height=48,
            output_dir_exists=True,
            binary_audit=MaskKindAudit(
                present_count=EXPECTED_VIEW_COUNT,
                valid_count=EXPECTED_VIEW_COUNT - mismatch_count,
                resolution_mismatch_count=mismatch_count,
                sample_mismatch_resolution="32x32",
            ),
            verified_view_count=EXPECTED_VIEW_COUNT - mismatch_count,
            measured_foreground_ratio=0.4,
            meta=_healthy_observation(mask_mode="binary").meta,
        )
    )
    assert not bad_res.is_normal
    assert "分辨率不符" in bad_res.anomaly

    low_row = build_manifest_row(_healthy_observation(scene_name="s_low", fg_ratio=low_fg))
    assert not low_row.is_normal
    assert "前景占比异常过低" in low_row.anomaly

    high_row = build_manifest_row(_healthy_observation(scene_name="s_high", fg_ratio=high_fg))
    assert not high_row.is_normal
    assert "前景占比异常过高" in high_row.anomaly

    inv_depth_row = build_manifest_row(
        _healthy_observation(
            scene_name="s_inv_depth",
            fg_depth=bg_depth - invert_gap,
            bg_depth=bg_depth,
        )
    )
    assert not inv_depth_row.is_normal
    assert "前景与背景深度倒置" in inv_depth_row.anomaly

    inv_disp_row = build_manifest_row(
        _healthy_observation(
            scene_name="s_inv_disp",
            fg_disp=-invert_gap,
            bg_disp=invert_gap,
        )
    )
    assert not inv_disp_row.is_normal
    assert "前景与背景深度倒置" in inv_disp_row.anomaly

    no_meta_row = build_manifest_row(
        SceneManifestObservation(
            scene_name="s_no_meta",
            input_width=64,
            input_height=48,
            output_dir_exists=True,
            binary_audit=MaskKindAudit(
                present_count=EXPECTED_VIEW_COUNT,
                valid_count=EXPECTED_VIEW_COUNT,
            ),
            verified_view_count=EXPECTED_VIEW_COUNT,
            measured_foreground_ratio=0.5,
            meta=SceneMetaAudit(exists=False),
        )
    )
    assert not no_meta_row.is_normal
    assert "缺少 meta.json" in no_meta_row.anomaly
    assert no_meta_row.effective_profile == UNKNOWN_PROFILE


def test_manifest_validation_guards() -> None:
    obs_a = _healthy_observation(scene_name="dup")
    with pytest.raises(ValueError, match="重复场景名"):
        build_manifest_rows([obs_a, obs_a])

    bad_row = ManifestRow(
        scene_name="bad_num",
        view_count=225,
        resolution="64x64",
        mask_mode="binary",
        effective_profile="auto",
        foreground_ratio=float("nan"),
        cross_view_consistency=0.9,
        anomaly=NORMAL_ANOMALY_TEXT,
    )
    with pytest.raises(ValueError, match="非有限数值"):
        format_manifest_csv([bad_row])


def test_cli_manifest_covers_complete_and_anomalous_scenes_without_mutating_files(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_root = tmp_path / "input"
    output_root = tmp_path / "output"

    for name in (
        "scene_a_both",
        "scene_b_binary",
        "scene_c_unprocessed",
        "scene_d_missing_meta",
        "scene_e_defective",
    ):
        _write_synthetic_input_scene(input_root, name, width=32, height=24)

    fg_a = _write_synthetic_output_masks(output_root, "scene_a_both", ("binary", "soft"))
    _write_meta_json(output_root, "scene_a_both", mask_mode="both", fg_ratio=fg_a)
    preview_dir = output_root / "scene_a_both" / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((24, 32, 3), dtype=np.uint8), mode="RGB").save(
        preview_dir / "07_07_overlay_binary.png",
        format="PNG",
    )

    fg_b = _write_synthetic_output_masks(output_root, "scene_b_binary", ("binary",))
    _write_meta_json(output_root, "scene_b_binary", mask_mode="binary", fg_ratio=fg_b)

    _write_synthetic_output_masks(output_root, "scene_d_missing_meta", ("soft",))

    _write_synthetic_output_masks(
        output_root,
        "scene_e_defective",
        ("binary",),
        fill_mode="all_black",
    )
    (output_root / "scene_e_defective" / "binary" / "14_14.png").unlink()
    Image.fromarray(np.zeros((20, 20), dtype=np.uint8), mode="L").save(
        output_root / "scene_e_defective" / "binary" / "00_00.png",
        format="PNG",
    )
    _write_meta_json(
        output_root,
        "scene_e_defective",
        mask_mode="binary",
        fg_ratio=0.0,
        fg_disp=-0.8,
        bg_disp=0.6,
        fg_depth=0.12,
        bg_depth=0.81,
    )

    input_hashes_before = _hash_directory(input_root)
    output_hashes_before = _hash_directory(output_root, exclude_names=frozenset({"manifest.csv"}))

    code = cli_main(["manifest", "--input", str(input_root), "--output", str(output_root)])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert "总场景数=5" in captured.out
    assert "正常=2" in captured.out
    assert "异常=3" in captured.out
    assert "manifest.csv" in captured.out

    assert _hash_directory(input_root) == input_hashes_before
    assert (
        _hash_directory(output_root, exclude_names=frozenset({"manifest.csv"}))
        == output_hashes_before
    )

    manifest_path = output_root / "manifest.csv"
    assert manifest_path.is_file()
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert tuple(rows[0].keys()) == MANIFEST_COLUMNS
    assert [row["scene_name"] for row in rows] == [
        "scene_a_both",
        "scene_b_binary",
        "scene_c_unprocessed",
        "scene_d_missing_meta",
        "scene_e_defective",
    ]

    by_name = {row["scene_name"]: row for row in rows}
    assert by_name["scene_a_both"]["view_count"] == "225"
    assert by_name["scene_a_both"]["resolution"] == "32x24"
    assert by_name["scene_a_both"]["mask_mode"] == "both"
    assert by_name["scene_a_both"]["effective_profile"] == "auto"
    assert by_name["scene_a_both"]["foreground_ratio"] == f"{fg_a:.6f}"
    assert by_name["scene_a_both"]["cross_view_consistency"] == "0.995000"
    assert by_name["scene_a_both"]["anomaly"] == NORMAL_ANOMALY_TEXT

    assert by_name["scene_b_binary"]["view_count"] == "225"
    assert by_name["scene_b_binary"]["mask_mode"] == "binary"
    assert by_name["scene_b_binary"]["anomaly"] == NORMAL_ANOMALY_TEXT

    assert by_name["scene_c_unprocessed"]["view_count"] == "0"
    assert by_name["scene_c_unprocessed"]["resolution"] == "32x24"
    assert by_name["scene_c_unprocessed"]["mask_mode"] == "none"
    assert by_name["scene_c_unprocessed"]["effective_profile"] == UNKNOWN_PROFILE
    assert "缺少输出目录" in by_name["scene_c_unprocessed"]["anomaly"]

    assert by_name["scene_d_missing_meta"]["view_count"] == "225"
    assert by_name["scene_d_missing_meta"]["mask_mode"] == "soft"
    assert by_name["scene_d_missing_meta"]["effective_profile"] == UNKNOWN_PROFILE
    assert "缺少 meta.json" in by_name["scene_d_missing_meta"]["anomaly"]

    defective = by_name["scene_e_defective"]
    assert defective["view_count"] == "223"
    assert defective["mask_mode"] == "binary"
    assert defective["foreground_ratio"] == "0.000000"
    assert "分辨率不符" in defective["anomaly"]
    assert "不足 225" in defective["anomaly"]
    assert "前景占比异常过低" in defective["anomaly"]
    assert "前景与背景深度倒置" in defective["anomaly"]


def test_cli_manifest_handles_missing_output_root_corrupt_meta_and_invalid_input(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_in = tmp_path / "missing_input"
    code_err = cli_main(["manifest", "--input", str(missing_in), "--output", str(tmp_path / "out")])
    err_text = capsys.readouterr().err
    assert code_err == 2
    assert "输入目录不存在" in err_text

    input_root = tmp_path / "input"
    _write_synthetic_input_scene(input_root, "scene_only_in", width=24, height=20)
    fresh_output = tmp_path / "brand_new_output"
    code_no_out = cli_main(["manifest", "--input", str(input_root), "--output", str(fresh_output)])
    out_text = capsys.readouterr().out
    assert code_no_out == 0
    assert "总场景数=1" in out_text
    assert "异常=1" in out_text

    with (fresh_output / "manifest.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["scene_name"] == "scene_only_in"
    assert "缺少输出目录" in rows[0]["anomaly"]

    _write_synthetic_output_masks(fresh_output, "scene_only_in", ("binary",), width=24, height=20)
    (fresh_output / "scene_only_in" / "meta.json").write_text(
        '{"effective_profile": "auto", "cross_view_consistency": NaN}',
        encoding="utf-8",
    )
    code_nan = cli_main(["manifest", "--input", str(input_root), "--output", str(fresh_output)])
    assert code_nan == 0
    capsys.readouterr()
    with (fresh_output / "manifest.csv").open("r", encoding="utf-8", newline="") as handle:
        nan_rows = list(csv.DictReader(handle))
    assert nan_rows[0]["cross_view_consistency"] == "0.000000"
    assert "非法数值" in nan_rows[0]["anomaly"]
