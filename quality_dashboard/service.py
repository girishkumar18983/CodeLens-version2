"""Repository quality signals with explicit measured/estimated boundaries."""
import ast
import json
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from ingestion.file_filter import IGNORED_DIRECTORIES, get_language, should_ignore


SKIP_DIRS = IGNORED_DIRECTORIES | {".ruff_cache", ".mypy_cache"}


def _complexity(function):
    count = 1
    stack = [(function, 0)]
    max_nesting = 0
    while stack:
        node, nesting = stack.pop()
        if node is not function and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        decision = isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While,
                                     ast.ExceptHandler, ast.IfExp, ast.comprehension))
        if isinstance(node, ast.BoolOp):
            count += max(0, len(node.values) - 1)
        elif decision:
            count += 1
        next_nesting = nesting + int(decision)
        max_nesting = max(max_nesting, next_nesting)
        stack.extend((child, next_nesting) for child in ast.iter_child_nodes(node))
    return count, max_nesting


def _functions(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def _coverage(root):
    report = root / "coverage.xml"
    if not report.is_file():
        return {"available": False, "source": None, "percent": None, "files": {}}
    try:
        tree = ET.parse(report).getroot()
        percent = float(tree.attrib["line-rate"]) * 100
        files = {}
        for item in tree.findall(".//class"):
            filename = item.attrib.get("filename")
            rate = item.attrib.get("line-rate")
            if filename and rate is not None:
                files[Path(filename).as_posix()] = round(float(rate) * 100, 1)
        return {"available": True, "source": "coverage.xml", "percent": round(percent, 1), "files": files}
    except (ET.ParseError, KeyError, ValueError):
        return {"available": False, "source": "coverage.xml (invalid)", "percent": None, "files": {}}


def _ruff(root):
    executable = shutil.which("ruff")
    if not executable:
        return {"available": False, "count": None, "diagnostics": [], "source": None}
    try:
        result = subprocess.run([executable, "check", "--output-format", "json", "."],
                                cwd=root, capture_output=True, text=True, timeout=45, check=False)
        diagnostics = json.loads(result.stdout or "[]")
        return {"available": True, "count": len(diagnostics),
                "diagnostics": diagnostics, "source": "Ruff scan"}
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError):
        return {"available": False, "count": None, "diagnostics": [], "source": "Ruff scan failed"}


def scan_repository(repository_root, *, run_lint=True):
    """Measure Python source signals and optionally run Ruff when installed."""
    root = Path(repository_root).resolve()
    if not root.is_dir():
        raise ValueError("Repository path does not exist or is not a directory.")

    per_file = []
    bodies = defaultdict(list)
    parse_errors = []
    total_lines = total_functions = total_complexity = 0
    max_complexity = 0
    py_count = 0
    for base, dirs, names in os.walk(root):
        dirs[:] = [name for name in dirs if name not in SKIP_DIRS and not name.startswith(".")]
        for name in names:
            if not name.endswith(".py"):
                continue
            path = Path(base) / name
            relative = path.relative_to(root).as_posix()
            if should_ignore(Path(relative)) or get_language(path) != "python":
                continue
            try:
                source = path.read_text(encoding="utf-8")
                tree = ast.parse(source, filename=relative)
            except (OSError, UnicodeError, SyntaxError) as exc:
                parse_errors.append({"file": relative, "error": str(exc)})
                continue
            py_count += 1
            lines = source.splitlines()
            functions = list(_functions(tree))
            complexities = []
            duplicate_count = 0
            for function in functions:
                complexity, nesting = _complexity(function)
                complexities.append(complexity)
                body_key = ast.dump(ast.Module(body=function.body, type_ignores=[]), include_attributes=False)
                bodies[body_key].append((relative, function.name, function.lineno, complexity))
            nonblank = [line for line in lines if line.strip()]
            comment_lines = sum(line.lstrip().startswith("#") for line in nonblank)
            avg_complexity = round(sum(complexities) / len(complexities), 2) if complexities else 0
            max_file_complexity = max(complexities, default=0)
            total_lines += len(lines)
            total_functions += len(functions)
            total_complexity += sum(complexities)
            max_complexity = max(max_complexity, max_file_complexity)
            per_file.append({
                "file": relative,
                "lines": len(lines),
                "functions": len(functions),
                "average_complexity": avg_complexity,
                "max_complexity": max_file_complexity,
                "comment_percent": round(100 * comment_lines / len(nonblank), 1) if nonblank else 0,
                "coverage_percent": None,
                "duplicate_functions": duplicate_count,
                "estimated_maintainability": None,
            })

    dupes_by_file = defaultdict(int)
    duplicate_groups = []
    for entries in bodies.values():
        if len(entries) > 1:
            duplicate_groups.append(entries)
            for entry in entries[1:]:
                dupes_by_file[entry[0]] += 1
    for item in per_file:
        item["duplicate_functions"] = dupes_by_file[item["file"]]
        # Heuristic indicator, not a recognized maintainability index.
        item["estimated_maintainability"] = max(0, min(100, round(
            100 - max(0, item["max_complexity"] - 5) * 3
            - max(0, item["lines"] - 200) * 0.08
            - item["duplicate_functions"] * 8
        )))

    coverage = _coverage(root)
    for item in per_file:
        item["coverage_percent"] = coverage["files"].get(item["file"])

    ruff = _ruff(root) if run_lint else {"available": False, "count": None, "diagnostics": [], "source": None}
    lint_by_file = defaultdict(int)
    for diagnostic in ruff["diagnostics"]:
        filename = diagnostic.get("filename")
        if filename:
            diagnostic_path = Path(filename)
            if diagnostic_path.is_absolute():
                try:
                    filename = diagnostic_path.resolve().relative_to(root).as_posix()
                except ValueError:
                    continue
            lint_by_file[Path(filename).as_posix()] += 1
    for item in per_file:
        item["lint_diagnostics"] = lint_by_file[item["file"]] if ruff["available"] else None
    high_complexity = sum(item["max_complexity"] >= 10 for item in per_file)
    long_files = sum(item["lines"] >= 300 for item in per_file)
    duplicate_count = sum(max(0, len(group) - 1) for group in duplicate_groups)
    # Explicit planning heuristic; not measured engineering effort.
    debt_minutes = high_complexity * 20 + long_files * 10 + duplicate_count * 15
    suggestions = []
    if high_complexity:
        suggestions.append(f"Review {high_complexity} file(s) with a function complexity of 10 or higher.")
    if duplicate_count:
        suggestions.append(f"Consolidate {duplicate_count} repeated function body occurrence(s).")
    if coverage["percent"] is None:
        suggestions.append("Generate coverage.xml with your test suite to measure line coverage.")
    elif coverage["percent"] < 80:
        suggestions.append("Add tests around uncovered code paths; measured coverage is below 80%.")
    if not ruff["available"]:
        suggestions.append("Install Ruff or run Ruff externally to measure lint diagnostics.")
    if not suggestions:
        suggestions.append("No high complexity or duplicate-body signals found by these checks.")

    return {
        "scanned_at": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "files_scanned": py_count,
        "parse_errors": parse_errors,
        "total_lines": total_lines,
        "total_functions": total_functions,
        "average_complexity": round(total_complexity / total_functions, 2) if total_functions else 0,
        "maximum_complexity": max_complexity,
        "duplicate_occurrences": duplicate_count,
        "estimated_maintainability": round(sum(item["estimated_maintainability"] for item in per_file) / len(per_file), 1) if per_file else None,
        "estimated_debt_minutes": debt_minutes,
        "coverage": coverage,
        "lint": ruff,
        "lint_diagnostics": ruff["count"],
        "files": sorted(per_file, key=lambda item: item["file"]),
        "duplicate_groups": duplicate_groups,
        "suggestions": suggestions,
    }
