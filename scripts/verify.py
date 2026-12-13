from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKS: tuple[tuple[str, list[str], str], ...] = (
    (
        "Ruff 代码规范检查",
        [sys.executable, "-m", "ruff", "check", "core", "adapters", "cli", "scripts", "tests"],
        "改法：根据上方报错行号修正代码规范或导入顺序，可运行 uv run ruff check --fix 后重试。",
    ),
    (
        "Mypy 类型检查",
        [sys.executable, "-m", "mypy", "core", "adapters", "cli", "scripts", "tests"],
        "改法：补齐函数参数与返回值类型注解，消除类型不匹配错误后重试。",
    ),
    (
        "Pytest 行为与架构测试",
        [sys.executable, "-m", "pytest", "-v"],
        "改法：按上方失败用例的中文提示修复业务逻辑、目录边界或代码整洁问题，禁止跳过测试。",
    ),
)


def main() -> int:
    for name, command, fix_hint in CHECKS:
        print(f"==> 开始执行：{name}", flush=True)
        result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
        if result.returncode != 0:
            print(f"[失败] {name} 未通过（退出码 {result.returncode}）。{fix_hint}", flush=True)
            return result.returncode
    print("[通过] 全部静态检查、架构边界与行为测试均已通过。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
