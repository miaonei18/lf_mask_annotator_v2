from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

GRID_SIZE = 15
CENTER_INDEX = 7
EXPECTED_VIEW_COUNT = GRID_SIZE * GRID_SIZE
CENTER_FILENAME = f"{CENTER_INDEX:02d}_{CENTER_INDEX:02d}.png"


class InputValidationError(ValueError):
    """输入目录、视角文件命名或图像尺寸不符合 15×15 规范时抛出。"""


@dataclass(frozen=True, slots=True)
class ViewCoord:
    u: int
    v: int

    @property
    def filename(self) -> str:
        return f"{self.u:02d}_{self.v:02d}.png"

    @property
    def du(self) -> int:
        return self.u - CENTER_INDEX

    @property
    def dv(self) -> int:
        return self.v - CENTER_INDEX


def expected_view_coords() -> tuple[ViewCoord, ...]:
    return tuple(ViewCoord(u=u, v=v) for u in range(GRID_SIZE) for v in range(GRID_SIZE))


def expected_view_filenames() -> frozenset[str]:
    return frozenset(coord.filename for coord in expected_view_coords())


def validate_scene_filenames(scene_name: str, actual_filenames: Iterable[str]) -> None:
    expected = expected_view_filenames()
    actual = set(actual_filenames)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)

    if not missing and not unexpected:
        return

    details: list[str] = []
    if missing:
        sample = ", ".join(missing[:6])
        suffix = " 等" if len(missing) > 6 else ""
        details.append(f"缺少 {len(missing)} 张视角图（如 {sample}{suffix}）")
    if unexpected:
        sample = ", ".join(unexpected[:6])
        suffix = " 等" if len(unexpected) > 6 else ""
        details.append(f"存在 {len(unexpected)} 个非法命名文件（如 {sample}{suffix}）")

    raise InputValidationError(
        f"场景「{scene_name}」视角文件不合规：{'；'.join(details)}。"
        f"请确保目录内严格包含 00_00.png 至 14_14.png 共 {EXPECTED_VIEW_COUNT} 张 PNG 图像。"
    )
