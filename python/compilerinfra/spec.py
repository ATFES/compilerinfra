"""Executable Markdown design specification verifier for CompilerInfra products."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from . import CompilationError

_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*#*[ \t]*\r?$")
_OPEN_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})([^\r\n]*)\r?$")
_MLIR_LOC_RE = re.compile(r'loc\("([^"]*)":(\d+):(\d+)(?:\s+to\s+\d+:\d+)?\)')
_COLON_LOC_RE = re.compile(
    r"(?:^|(?<=[\s(]))(<[^>]+>|-|stdin|buffer|[^\s:()]+):(\d+):(\d+):"
)
_SKIP_FLAGS = frozenset({"no-verify", "skip-verify", "ignore"})
_LEADING_NUMBER_RE = re.compile(r"^\d+[.．、)\s]+")


@dataclass(frozen=True)
class SpecBlock:
    """One fenced code block extracted from a Markdown design document."""

    index: int
    fence: str
    info: str
    fence_line: int
    start_line: int
    end_line: int
    section_path: tuple[str, ...]
    code: str


class SpecVerificationError(ValueError):
    """Raised when a fenced block in a Markdown spec fails parsing or boundary verification."""

    def __init__(
        self,
        path: Path,
        line: int,
        column: int | None,
        block: SpecBlock | None,
        detail: str,
    ):
        self.path = Path(path)
        self.line = int(line)
        self.column = int(column) if column is not None else None
        self.block = block
        self.detail = detail.strip()
        loc = (
            f"{self.path}:{self.line}:{self.column}"
            if self.column is not None
            else f"{self.path}:{self.line}"
        )
        super().__init__(f"{loc}: {self.detail}")


def _heading_matches(title: str, target: str) -> bool:
    needle = target.strip()
    cleaned = title.strip()
    if cleaned == needle or needle in cleaned:
        return True
    stripped = _LEADING_NUMBER_RE.sub("", cleaned).strip()
    return stripped == needle


def extract_spec_blocks(
    markdown_path: str | Path,
    *,
    fence: str = "python",
    section: str | None = None,
) -> list[SpecBlock]:
    """Extract fenced code blocks matching ``fence`` (and optional ``section``) with 1-based line numbers."""
    path = Path(markdown_path).resolve(strict=True)
    raw_lines = path.read_text(encoding="utf-8").splitlines(keepends=True)

    heading_stack: list[tuple[int, str]] = []
    saw_matching_section = section is None
    blocks: list[SpecBlock] = []

    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_info = ""
    fence_line = 0
    fence_headings: tuple[str, ...] = ()
    body_lines: list[str] = []

    for line_no, raw_line in enumerate(raw_lines, start=1):
        if not in_fence:
            h_match = _HEADING_RE.match(raw_line)
            if h_match:
                level = len(h_match.group(1))
                title = (h_match.group(2) or "").strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                if section is not None and any(
                    _heading_matches(t, section) for _, t in heading_stack
                ):
                    saw_matching_section = True
                continue

            f_match = _OPEN_FENCE_RE.match(raw_line)
            if f_match:
                marker = f_match.group(1)
                info = f_match.group(2).strip()
                if marker[0] == "`" and "`" in info:
                    continue
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                fence_info = info
                fence_line = line_no
                fence_headings = tuple(t for _, t in heading_stack)
                body_lines = []
        else:
            stripped = raw_line.rstrip("\r\n")
            lstripped = stripped.lstrip(" ")
            leading_spaces = len(stripped) - len(lstripped)
            if (
                leading_spaces <= 3
                and len(lstripped) >= fence_len
                and lstripped.rstrip(" \t")
                and set(lstripped.rstrip(" \t")) == {fence_char}
            ):
                in_fence = False
                tokens = fence_info.replace(",", " ").split()
                lang = tokens[0] if tokens else ""
                flags = set(tokens[1:])
                in_target_section = section is None or any(
                    _heading_matches(t, section) for t in fence_headings
                )
                if (
                    lang == fence
                    and not (flags & _SKIP_FLAGS)
                    and in_target_section
                ):
                    start_line = fence_line + 1
                    end_line = max(start_line, line_no - 1)
                    blocks.append(
                        SpecBlock(
                            index=len(blocks),
                            fence=fence,
                            info=fence_info,
                            fence_line=fence_line,
                            start_line=start_line,
                            end_line=end_line,
                            section_path=fence_headings,
                            code="".join(body_lines),
                        )
                    )
            else:
                body_lines.append(raw_line)

    if in_fence:
        raise SpecVerificationError(
            path, fence_line, 1, None, "unclosed fenced code block"
        )
    if section is not None and not saw_matching_section:
        raise SpecVerificationError(
            path, 1, None, None, f"section {section!r} not found"
        )
    if not blocks:
        qual = f" under section {section!r}" if section is not None else ""
        raise SpecVerificationError(
            path, 1, None, None, f"no ```{fence} fenced code blocks found{qual}"
        )
    return blocks


def _ast_location_from_traceback(exc: BaseException, block: SpecBlock) -> tuple[int, int | None]:
    best_expr: tuple[int, int | None] | None = None
    best_stmt: tuple[int, int | None] | None = None
    best_fn: tuple[int, int | None] | None = None
    tb = exc.__traceback__
    frames = []
    while tb is not None:
        frames.append(tb.tb_frame)
        tb = tb.tb_next
    for frame in reversed(frames):
        for val in frame.f_locals.values():
            if not isinstance(val, ast.AST):
                continue
            lineno = getattr(val, "lineno", None)
            if not isinstance(lineno, int):
                continue
            mapped = (
                lineno
                if block.start_line <= lineno <= block.end_line + 1
                else block.start_line + max(lineno, 1) - 1
            )
            col_raw = getattr(val, "col_offset", None)
            col = int(col_raw) + 1 if isinstance(col_raw, int) else None
            if isinstance(val, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if best_fn is None:
                    best_fn = (mapped, col)
            elif isinstance(val, ast.stmt):
                if best_stmt is None:
                    best_stmt = (mapped, col)
            elif isinstance(val, ast.expr):
                if best_expr is None:
                    best_expr = (mapped, col)
    return best_expr or best_stmt or best_fn or (block.start_line, 1)


def _blank_top_level_imports(padded_text: str, module: ast.Module) -> str | None:
    imports = [
        stmt for stmt in module.body if isinstance(stmt, (ast.Import, ast.ImportFrom))
    ]
    non_imports = [
        stmt for stmt in module.body if not isinstance(stmt, (ast.Import, ast.ImportFrom))
    ]
    if not imports or not non_imports:
        return None
    lines = padded_text.splitlines(keepends=True)
    for stmt in imports:
        start = stmt.lineno - 1
        end = getattr(stmt, "end_lineno", stmt.lineno)
        for idx in range(start, min(end, len(lines))):
            lines[idx] = "\n"
    return "".join(lines)


def _map_diagnostic(
    raw_error: str,
    path: Path,
    block: SpecBlock,
    *,
    is_direct_mlir: bool,
) -> tuple[int, int | None, str]:
    max_line = block.end_line + 1
    found_line: int | None = None
    found_col: int | None = None

    def resolve_line(raw_line: int, source_tag: str) -> int | None:
        if block.start_line <= raw_line <= max_line:
            return raw_line
        if is_direct_mlir:
            return block.start_line + max(raw_line, 1) - 1
        if source_tag not in {"", "-", "<stdin>", "stdin", "buffer", "<unknown>"}:
            return block.start_line + max(raw_line, 1) - 1
        return None

    def replace_mlir_loc(match: re.Match[str]) -> str:
        nonlocal found_line, found_col
        src_tag = match.group(1)
        raw_l = int(match.group(2))
        raw_c = int(match.group(3))
        mapped = resolve_line(raw_l, src_tag)
        if mapped is None:
            return match.group(0)
        if found_line is None:
            found_line, found_col = mapped, raw_c
        return f"{path}:{mapped}:{raw_c}"

    rewritten = _MLIR_LOC_RE.sub(replace_mlir_loc, raw_error)

    if found_line is None:
        c_match = _COLON_LOC_RE.search(rewritten)
        if c_match:
            src_tag = c_match.group(1)
            raw_l = int(c_match.group(2))
            raw_c = int(c_match.group(3))
            mapped = resolve_line(raw_l, src_tag)
            if mapped is not None:
                found_line, found_col = mapped, raw_c

    cleaned_lines = []
    prefix_self = f"{path}:"
    for line in rewritten.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(prefix_self):
            after = s[len(prefix_self) :]
            parts = after.split(":", 2)
            if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
                cleaned_lines.append(parts[2].strip())
                continue
        cleaned_lines.append(s)
    detail = "; ".join(cleaned_lines) if cleaned_lines else raw_error.strip()
    return (found_line or block.start_line), found_col, detail


def _python_to_root_ir(
    compiler,
    path: Path,
    block: SpecBlock,
    padded_text: str,
) -> bytes:
    try:
        module = ast.parse(padded_text, filename=str(path))
    except SyntaxError as exc:
        line = exc.lineno or block.start_line
        if line < block.start_line:
            line = block.start_line + max(line, 1) - 1
        raise SpecVerificationError(
            path, line, exc.offset or 1, block, f"SyntaxError: {exc.msg}"
        ) from exc

    try:
        return compiler.root_ir(padded_text.encode("utf-8"))
    except Exception as first_exc:
        blanked = _blank_top_level_imports(padded_text, module)
        if blanked is not None:
            try:
                return compiler.root_ir(blanked.encode("utf-8"))
            except Exception as second_exc:
                line, col = _ast_location_from_traceback(second_exc, block)
                raise SpecVerificationError(
                    path,
                    line,
                    col,
                    block,
                    f"{type(second_exc).__name__}: {second_exc}",
                ) from second_exc
        line, col = _ast_location_from_traceback(first_exc, block)
        raise SpecVerificationError(
            path,
            line,
            col,
            block,
            f"{type(first_exc).__name__}: {first_exc}",
        ) from first_exc


def verify_markdown_spec(
    markdown_path: str | Path,
    compiler,
    *,
    exit_name: str,
    through: str,
    fence: str = "python",
    section: str | None = None,
) -> dict[str, Any]:
    """Extract fenced code blocks from a Markdown spec and verify them through ``through``.

    Line numbers in frontend syntax/capture errors and MLIR boundary verifier diagnostics
    are mapped back to exact 1-based line numbers in ``markdown_path``.
    """
    if not exit_name:
        raise ValueError("exit_name must be non-empty")
    if not through:
        raise ValueError("through boundary must be non-empty")

    path = Path(markdown_path).resolve(strict=True)
    blocks = extract_spec_blocks(path, fence=fence, section=section)
    verified_blocks: list[dict[str, Any]] = []

    for block in blocks:
        padded_text = ("\n" * (block.start_line - 1)) + block.code
        is_direct_mlir = fence == "mlir"
        if is_direct_mlir:
            root_bytes = padded_text.encode("utf-8")
        elif fence == "python":
            root_bytes = _python_to_root_ir(compiler, path, block, padded_text)
        else:
            try:
                root_bytes = compiler.root_ir(padded_text.encode("utf-8"))
            except Exception as exc:
                line, col, detail = _map_diagnostic(
                    f"{type(exc).__name__}: {exc}",
                    path,
                    block,
                    is_direct_mlir=False,
                )
                raise SpecVerificationError(path, line, col, block, detail) from exc

        try:
            compiled = compiler.compile(
                root_bytes,
                exit=exit_name,
                through=through,
                text=True,
            )
        except CompilationError as exc:
            raw_err = str(exc.report.get("error") or exc)
            line, col, detail = _map_diagnostic(
                raw_err, path, block, is_direct_mlir=is_direct_mlir
            )
            raise SpecVerificationError(path, line, col, block, detail) from exc
        except Exception as exc:
            line, col, detail = _map_diagnostic(
                str(exc), path, block, is_direct_mlir=is_direct_mlir
            )
            raise SpecVerificationError(path, line, col, block, detail) from exc

        verified_blocks.append(
            {
                "index": block.index,
                "fence_line": block.fence_line,
                "start_line": block.start_line,
                "end_line": block.end_line,
                "section": " > ".join(block.section_path),
                "ir_bytes": len(compiled),
            }
        )

    return {
        "markdown_path": str(path),
        "exit": exit_name,
        "through": through,
        "fence": fence,
        "section": section,
        "verified_count": len(verified_blocks),
        "blocks": verified_blocks,
    }
