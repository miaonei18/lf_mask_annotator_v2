from __future__ import annotations

import ast
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = PROJECT_ROOT / "core"
FORBIDDEN_TOP_LEVEL_MODULES = frozenset({"adapters", "cli"})
FORBIDDEN_EXTERNAL_IO_MODULES = frozenset(
    {"PIL", "urllib", "requests", "httpx", "transformers", "huggingface_hub"}
)


def _iter_core_python_files() -> list[Path]:
    if not CORE_DIR.exists():
        return []
    return sorted(CORE_DIR.rglob("*.py"))


def _iter_imported_top_modules(py_file: Path) -> list[tuple[int, str, str]]:
    rel_path = py_file.relative_to(PROJECT_ROOT).as_posix()
    source = py_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel_path)
    imports: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((node.lineno, alias.name.split(".", 1)[0], alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imports.append((node.lineno, node.module.split(".", 1)[0], node.module))
    return imports


def test_core_does_not_import_adapters_or_cli() -> None:
    violations: list[str] = []

    for py_file in _iter_core_python_files():
        rel_path = py_file.relative_to(PROJECT_ROOT).as_posix()
        for lineno, top_module, full_name in _iter_imported_top_modules(py_file):
            if top_module in FORBIDDEN_TOP_LEVEL_MODULES:
                violations.append(
                    f"目录边界违规：{rel_path} 第 {lineno} 行禁止导入 {full_name}。"
                    "改法：将外部工具、模型权重或真实文件读写移至 adapters/，"
                    "再通过参数或协议传入 core/。"
                )

    assert not violations, "\n".join(violations)


def test_core_does_not_import_external_io_or_model_libs() -> None:
    violations: list[str] = []

    for py_file in _iter_core_python_files():
        rel_path = py_file.relative_to(PROJECT_ROOT).as_posix()
        for lineno, top_module, full_name in _iter_imported_top_modules(py_file):
            if top_module in FORBIDDEN_EXTERNAL_IO_MODULES:
                violations.append(
                    f"目录边界违规：{rel_path} 第 {lineno} 行禁止在 core/ 直接导入 {full_name}。"
                    "改法：将图像读写、网络请求与外部模型加载收拢到 adapters/ 中实现。"
                )

    assert not violations, "\n".join(violations)
