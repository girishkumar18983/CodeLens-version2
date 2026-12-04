import quality_dashboard.service as quality_service
from quality_dashboard.service import scan_repository


def test_scan_measures_python_signals_and_labels_unavailable_reports(tmp_path):
    (tmp_path / "one.py").write_text(
        "def first(flag):\n    if flag:\n        return 1\n    return 0\n", encoding="utf-8"
    )
    (tmp_path / "two.py").write_text(
        "def second(flag):\n    if flag:\n        return 1\n    return 0\n", encoding="utf-8"
    )
    (tmp_path / "broken.py").write_text("def broken(:\n", encoding="utf-8")

    result = scan_repository(tmp_path, run_lint=False)

    assert result["files_scanned"] == 2
    assert result["total_functions"] == 2
    assert result["average_complexity"] == 2
    assert result["duplicate_occurrences"] == 1
    assert len(result["parse_errors"]) == 1
    assert result["coverage"]["available"] is False
    assert result["coverage"]["percent"] is None
    assert result["lint"]["count"] is None
    assert result["estimated_maintainability"] is not None
    assert result["estimated_debt_minutes"] == 15


def test_scan_reads_measured_coverage_xml(tmp_path):
    (tmp_path / "module.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (tmp_path / "coverage.xml").write_text(
        '<coverage line-rate="0.75"><packages><package><classes>'
        '<class filename="module.py" line-rate="0.5"/>'
        '</classes></package></packages></coverage>', encoding="utf-8"
    )

    result = scan_repository(tmp_path, run_lint=False)

    assert result["coverage"] == {
        "available": True,
        "source": "coverage.xml",
        "percent": 75.0,
        "files": {"module.py": 50.0},
    }
    assert result["files"][0]["coverage_percent"] == 50.0


def test_lint_diagnostics_are_measured_per_file_when_tool_is_available(tmp_path, monkeypatch):
    (tmp_path / "module.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    monkeypatch.setattr(quality_service, "_ruff", lambda root: {
        "available": True,
        "count": 1,
        "diagnostics": [{"filename": "module.py", "code": "F401", "message": "unused import"}],
        "source": "Ruff scan",
    })

    result = scan_repository(tmp_path, run_lint=True)

    assert result["lint_diagnostics"] == 1
    assert result["files"][0]["lint_diagnostics"] == 1
