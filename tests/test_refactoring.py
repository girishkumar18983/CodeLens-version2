import pytest

from refactoring.service import (
    RefactoringError,
    analyze_python,
    apply_approved_change,
    replace_selection,
    scoped_file,
    unified_preview,
)


def test_analysis_reports_complexity_and_duplicate_bodies():
    source = """def first(flag):
    if flag:
        return 1
    return 0

def second(flag):
    if flag:
        return 1
    return 0
"""
    result = analyze_python(source)
    assert result["duplicate_groups"] == [["first", "second"]]
    assert result["functions"][0]["complexity"] == 2
    assert "body duplicates another function" in result["functions"][1]["issues"]


def test_scoped_function_replacement_preserves_neighboring_code():
    source = """def keep():
    return 3

def target(value):
    if value:
        return value
    return 0

def also_keep():
    return 4
"""
    analysis = analyze_python(source)
    selection = analysis["functions"][1]["selection"]
    updated = replace_selection(source, "def target(value):\n    return value or 0\n", analysis, selection)
    assert "def keep():\n    return 3" in updated
    assert "def also_keep():\n    return 4" in updated
    assert "def target(value):\n    return value or 0" in updated
    assert "target.py" in unified_preview(source, updated, "target.py")


def test_apply_requires_approval_and_preserves_original(tmp_path):
    path = tmp_path / "sample.py"
    original = "def answer():\n    return 41\n"
    path.write_text(original)
    with pytest.raises(RefactoringError, match="explicit user approval"):
        apply_approved_change(path, original, "def answer():\n    return 42\n", approved=False)
    assert path.read_text() == original


def test_approved_apply_writes_atomically_and_rejects_stale_source(tmp_path):
    path = tmp_path / "sample.py"
    original = "def answer():\n    return 41\n"
    updated = "def answer():\n    return 42\n"
    path.write_text(original)
    apply_approved_change(path, original, updated, approved=True)
    assert path.read_text() == updated
    with pytest.raises(RefactoringError, match="changed since analysis"):
        apply_approved_change(path, original, "# stale\n", approved=True)


def test_scoped_file_blocks_symlink_escape(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("secret = True\n")
    (root / "escape.py").symlink_to(outside)
    with pytest.raises(RefactoringError, match="outside the indexed repository"):
        scoped_file(root, "escape.py")


def test_invalid_suggested_python_is_rejected():
    analysis = analyze_python("def f():\n    return 1\n")
    with pytest.raises(RefactoringError, match="invalid"):
        replace_selection("def f():\n    return 1\n", "def f(:\n", analysis, None)
