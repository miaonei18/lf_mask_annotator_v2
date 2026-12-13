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


def test_no_sleep_in_tests() -> None:
    violations: list[str] = []
    tests_dir = PROJECT_ROOT / "tests"

    for py_file in sorted(tests_dir.rglob("*.py")):
        rel_path = py_file.relative_to(PROJECT_ROOT).as_posix()
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel_path)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_sleep = (isinstance(func, ast.Name) and func.id == "sleep") or (
                isinstance(func, ast.Attribute) and func.attr == "sleep"
            )
            if is_sleep:
                violations.append(
                    f"测试纪律违规：{rel_path} 第 {node.lineno} 行禁止使用 sleep 规避偶发失败。"
                    "改法：定位并修复根因，改用确定性断言。"
                )

    assert not violations, "\n".join(violations)


def _is_binary_open_call(node: ast.Call) -> bool:
    mode_node: ast.expr | None = None
    if isinstance(node.func, ast.Name) and len(node.args) >= 2:
        mode_node = node.args[1]
    elif isinstance(node.func, ast.Attribute) and len(node.args) >= 1:
        mode_node = node.args[0]
    for kw in node.keywords:
        if kw.arg == "mode":
            mode_node = kw.value
            break
    if isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str):
        return "b" in mode_node.value
    return False


def test_explicit_utf8_encoding_for_text_io() -> None:
    violations: list[str] = []
    check_dirs = (*SOURCE_DIRS, "scripts")

    for dirname in check_dirs:
        target_dir = PROJECT_ROOT / dirname
        if not target_dir.exists():
            continue
        for py_file in sorted(target_dir.rglob("*.py")):
            rel_path = py_file.relative_to(PROJECT_ROOT).as_posix()
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=rel_path)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                if isinstance(func, ast.Attribute):
                    if isinstance(func.value, ast.Name) and func.value.id == "Image":
                        continue
                    call_name = func.attr
                elif isinstance(func, ast.Name):
                    call_name = func.id
                else:
                    continue

                if call_name not in ("open", "read_text", "write_text"):
                    continue
                if call_name == "open" and _is_binary_open_call(node):
                    continue

                encoding_ok = False
                for kw in node.keywords:
                    if (
                        kw.arg == "encoding"
                        and isinstance(kw.value, ast.Constant)
                        and isinstance(kw.value.value, str)
                        and kw.value.value.lower() == "utf-8"
                    ):
                        encoding_ok = True
                        break
                if not encoding_ok:
                    violations.append(
                        f"编码规范违规：{rel_path} 第 {node.lineno} 行调用 {call_name} "
                        '未显式指定 encoding="utf-8"。'
                        '改法：在文本读写调用中显式传入 encoding="utf-8"。'
                    )

    assert not violations, "\n".join(violations)
