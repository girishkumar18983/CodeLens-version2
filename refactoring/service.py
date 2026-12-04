"""Analysis and explicitly approved source edits for the refactoring workspace."""
import ast
import difflib
import hashlib
import os
import tempfile
from collections import defaultdict
from pathlib import Path


class RefactoringError(ValueError):
    pass


def scoped_file(root, relative_path):
    root = Path(root).resolve()
    target = (root / relative_path).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise RefactoringError("Selected file is outside the indexed repository.")
    return target


def analyze_python(source: str):
    """Return lightweight, deterministic complexity and duplication signals."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise RefactoringError(f"Python source could not be parsed: {exc}") from exc

    functions = []
    equivalents = defaultdict(list)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        complexity = 1 + sum(
            isinstance(part, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler,
                              ast.IfExp, ast.comprehension))
            for part in ast.walk(node)
        )
        complexity += sum(max(0, len(part.values) - 1)
                          for part in ast.walk(node) if isinstance(part, ast.BoolOp))
        start = min([node.lineno] + [decorator.lineno for decorator in node.decorator_list])
        code = "\n".join(source.splitlines()[start - 1:node.end_lineno])
        body_key = ast.dump(ast.Module(body=node.body, type_ignores=[]), include_attributes=False)
        equivalents[body_key].append(node.name)
        functions.append({
            "name": node.name,
            "selection": f"{node.name}@{node.lineno}",
            "start_line": start,
            "end_line": node.end_lineno,
            "complexity": complexity,
            "lines": node.end_lineno - start + 1,
            "code": code,
        })

    duplicates = [names for names in equivalents.values() if len(names) > 1]
    for function in functions:
        issues = []
        if function["complexity"] >= 10:
            issues.append("high branching complexity")
        if function["lines"] >= 50:
            issues.append("long function")
        if any(function["name"] in names for names in duplicates):
            issues.append("body duplicates another function")
        function["issues"] = issues
    return {"functions": functions, "duplicate_groups": duplicates}


def make_prompt(source: str, analysis: dict, selection: str | None = None):
    selected = next((fn for fn in analysis["functions"] if fn["selection"] == selection), None)
    target = selected["code"] if selected else source
    summary = {
        "duplicate_groups": analysis["duplicate_groups"],
        "functions": [{key: fn[key] for key in ("name", "selection", "complexity", "lines", "issues")}
                      for fn in analysis["functions"]],
    }
    return (
        "Review the selected Python code for duplicated logic, branching complexity, "
        "and maintainability. Propose a conservative refactor that preserves behavior. "
        "Return only valid JSON with keys suggested_code, explanation, issues (array), "
        "and behavior_notes. suggested_code must contain only the replacement code for "
        "the selected target. Do not claim tests passed.\n\n"
        f"Static analysis: {summary}\nSelection: {selection or 'entire file'}\n"
        f"Selected code:\n```python\n{target}\n```"
    )


def replace_selection(source: str, suggestion: str, analysis: dict, selection: str | None):
    """Construct a full-file preview, requiring an exact function selection when scoped."""
    if not selection:
        updated = suggestion.rstrip() + "\n"
        try:
            ast.parse(updated)
        except SyntaxError as exc:
            raise RefactoringError(f"Suggested Python source is invalid: {exc}") from exc
        return updated
    target = next((fn for fn in analysis["functions"] if fn["selection"] == selection), None)
    if target is None:
        raise RefactoringError("The selected function is no longer present in the source.")
    lines = source.splitlines(keepends=True)
    start = target["start_line"] - 1
    end = target["end_line"]
    replacement = suggestion.rstrip("\n").splitlines(keepends=True)
    if replacement and not replacement[-1].endswith("\n"):
        replacement[-1] += "\n"
    updated = "".join(lines[:start] + replacement + lines[end:])
    try:
        ast.parse(updated)
    except SyntaxError as exc:
        raise RefactoringError(f"Suggested Python source is invalid: {exc}") from exc
    return updated


def unified_preview(before: str, after: str, filename: str):
    return "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                         fromfile=f"before/{filename}",
                                         tofile=f"after/{filename}"))


def apply_approved_change(path, original: str, updated: str, *, approved: bool):
    """Atomically replace a file only after explicit approval and stale-source check."""
    target = Path(path).resolve()
    if not approved:
        raise RefactoringError("Applying a refactor requires explicit user approval.")
    if not target.is_file() or target.read_text(encoding="utf-8") != original:
        raise RefactoringError("The file changed since analysis; reload it before applying.")
    # Basic integrity guard against accidentally applying an empty or unchanged result.
    if not updated.strip() or updated == original:
        raise RefactoringError("The proposed change is empty or unchanged.")
    mode = target.stat().st_mode
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as output:
            output.write(updated)
            output.flush()
            os.fsync(output.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return hashlib.sha256(updated.encode("utf-8")).hexdigest()
