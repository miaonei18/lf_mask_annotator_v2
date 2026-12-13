from __future__ import annotations

import ast
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = PROJECT_ROOT / "core"
FORBIDDEN_TOP_LEVEL_MODULES = frozenset({"adapters", "cli"})


def _iter_core_python_files() -> list[Path]:
    if not CORE_DIR.exists():
        return []
    return sorted(CORE_DIR.rglob("*.py"))


def test_core_does_not_import_adapters_or_cli() -> None:
    violations: list[str] = []

    for py_file in _iter_core_python_files():
        rel_path = py_file.relative_to(PROJECT_ROOT).as_posix()
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel_path)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_module = alias.name.split(".", 1)[0]
                    if top_module in FORBIDDEN_TOP_LEVEL_MODULES:
                        violations.append(
                            f"目录边界违规：{rel_path} 第 {node.lineno} 行禁止导入 {alias.name}。"
                            "改法：将外部工具、模型权重或真实文件读写移至 adapters/，"
                            "再通过参数或协议传入 core/。"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                top_module = node.module.split(".", 1)[0]
                if top_module in FORBIDDEN_TOP_LEVEL_MODULES:
                    violations.append(
                        f"目录边界违规：{rel_path} 第 {node.lineno} 行禁止从 {node.module} 导入。"
                        f"改法：将外部依赖隔离到 adapters/ 或 cli/，保持 core/ 只包含纯内部逻辑。"
                    )

    assert not violations, "\n".join(violations)
