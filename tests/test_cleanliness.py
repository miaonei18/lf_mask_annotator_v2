from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIRS = ("core", "adapters", "cli")
FORBIDDEN_COMMENT_PATTERN = re.compile(r"\b(TODO|FIXME)\b", re.IGNORECASE)


def _iter_source_python_files() -> list[Path]:
    files: list[Path] = []
    for dirname in SOURCE_DIRS:
        target_dir = PROJECT_ROOT / dirname
        if target_dir.exists():
            files.extend(sorted(target_dir.rglob("*.py")))
    return files


def _is_docstring_expr(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _has_only_pass(body: list[ast.stmt]) -> ast.Pass | None:
    effective = [stmt for stmt in body if not _is_docstring_expr(stmt)]
    if len(effective) == 1 and isinstance(effective[0], ast.Pass):
        return effective[0]
    return None


def test_no_bare_todo_or_fixme_in_source_code() -> None:
    violations: list[str] = []

    for py_file in _iter_source_python_files():
        rel_path = py_file.relative_to(PROJECT_ROOT).as_posix()
        source = py_file.read_text(encoding="utf-8")
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for token in tokens:
            if token.type == tokenize.COMMENT:
                match = FORBIDDEN_COMMENT_PATTERN.search(token.string)
                if match is not None:
                    tag = match.group(1).upper()
                    lineno = token.start[0]
                    violations.append(
                        f"代码整洁违规：{rel_path} 第 {lineno} 行残留 {tag} 注释。"
                        "改法：补全实际实现并删除该注释；"
                        "若缺外部资源，仅在对应 adapters/ 单文件抛出"
                        ' NotImplementedError("等待接入：<具体资源名>")。'
                    )

    assert not violations, "\n".join(violations)


def test_no_empty_pass_stubs_in_source_code() -> None:
    violations: list[str] = []

    for py_file in _iter_source_python_files():
        rel_path = py_file.relative_to(PROJECT_ROOT).as_posix()
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel_path)

        for node in ast.walk(tree):
            bodies: list[list[ast.stmt]] = []
            if isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.With,
                    ast.AsyncWith,
                    ast.ExceptHandler,
                ),
            ):
                bodies.append(node.body)
            elif isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                bodies.append(node.body)
                if node.orelse:
                    bodies.append(node.orelse)
            elif isinstance(node, ast.Try):
                bodies.append(node.body)
                if node.orelse:
                    bodies.append(node.orelse)
                if node.finalbody:
                    bodies.append(node.finalbody)

            for body in bodies:
                pass_stmt = _has_only_pass(body)
                if pass_stmt is not None:
                    violations.append(
                        f"代码整洁违规：{rel_path} 第 {pass_stmt.lineno} 行存在无逻辑空 pass。"
                        f"改法：删除空壳占位结构，或直接补齐真实业务逻辑。"
                    )

    assert not violations, "\n".join(violations)
