"""User-triggered repository health checks with explicit availability reporting."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

from ingestion.fingerprint import repository_snapshot
from quality_dashboard.service import scan_repository


MAX_MANIFEST_BYTES = 10_000_000
MAX_DEPENDENCIES = 5000
MANIFEST_NAMES = {
    "requirements.txt", "requirements-dev.txt", "requirements.in", "pyproject.toml",
    "poetry.lock", "Pipfile", "Pipfile.lock", "package.json", "package-lock.json",
    "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml", "go.mod", "go.sum",
    "Cargo.toml", "Cargo.lock", "Gemfile", "Gemfile.lock",
}
IGNORED_DIRS = {".git", ".hg", ".svn", "node_modules", "vendor", "dist", "build",
                ".venv", "venv", "__pycache__", ".tox", ".mypy_cache", ".pytest_cache"}


def _dependency_key(ecosystem, name):
    return f"{ecosystem}:{name.lower()}"


def _python_name(spec):
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", spec)
    return match.group(1).lower().replace("_", "-") if match else None


def _inventory(root):
    files, dependencies = {}, {}
    for base, dirs, names in os.walk(root):
        dirs[:] = sorted(name for name in dirs if name not in IGNORED_DIRS and not name.startswith("."))
        for filename in sorted(names):
            if filename not in MANIFEST_NAMES:
                continue
            path = Path(base) / filename
            relative = path.relative_to(root).as_posix()
            try:
                raw = path.read_bytes()
                if len(raw) > MAX_MANIFEST_BYTES:
                    continue
                source = raw.decode("utf-8")
            except (OSError, UnicodeError):
                continue
            files[relative] = hashlib.sha256(raw).hexdigest()
            if filename.startswith("requirements") or filename.endswith(".in"):
                for line in source.splitlines():
                    value = line.split("#", 1)[0].strip()
                    if not value or value.startswith(("-", "http:", "https:")):
                        continue
                    name = _python_name(value)
                    if name:
                        dependencies[_dependency_key("python", name)] = {
                            "name": name, "ecosystem": "Python", "specification": value,
                            "source": relative,
                        }
            elif filename == "pyproject.toml":
                try:
                    data = tomllib.loads(source)
                    project = data.get("project", {})
                    for spec in project.get("dependencies", []):
                        name = _python_name(spec)
                        if name:
                            dependencies[_dependency_key("python", name)] = {
                                "name": name, "ecosystem": "Python", "specification": spec,
                                "source": relative,
                            }
                    for group in project.get("optional-dependencies", {}).values():
                        for spec in group:
                            name = _python_name(spec)
                            if name:
                                dependencies[_dependency_key("python", name)] = {
                                    "name": name, "ecosystem": "Python", "specification": spec,
                                    "source": relative,
                                }
                    poetry = data.get("tool", {}).get("poetry", {}).get("dependencies", {})
                    for name, spec in poetry.items():
                        if name.lower() == "python":
                            continue
                        dependencies[_dependency_key("Python", name)] = {
                            "name": name, "ecosystem": "Python", "specification": str(spec),
                            "source": relative,
                        }
                except (tomllib.TOMLDecodeError, AttributeError, TypeError):
                    pass
            elif filename == "package.json":
                try:
                    data = json.loads(source)
                    for group in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
                        for name, spec in data.get(group, {}).items():
                            dependencies[_dependency_key("npm", name)] = {
                                "name": name, "ecosystem": "npm", "specification": str(spec),
                                "source": relative,
                            }
                except (json.JSONDecodeError, AttributeError):
                    pass
            elif filename == "go.mod":
                for match in re.finditer(r"(?m)^\s*([A-Za-z0-9._~+/-]+)\s+(v\S+)", source):
                    name, version = match.groups()
                    if name not in {"module", "go", "toolchain", "replace", "exclude", "require"}:
                        dependencies[_dependency_key("go", name)] = {
                            "name": name, "ecosystem": "Go", "specification": version,
                            "source": relative,
                        }
            if len(dependencies) >= MAX_DEPENDENCIES:
                return files, dict(list(dependencies.items())[:MAX_DEPENDENCIES])
    return files, dependencies


def _dependency_delta(current, previous):
    if previous is None:
        return {"baseline": False, "added": [], "removed": [], "changed": [], "manifest_changes": []}
    old = (previous or {}).get("dependencies", {})
    added, removed, changed = [], [], []
    for key in sorted(current.keys() - old.keys()):
        added.append(current[key])
    for key in sorted(old.keys() - current.keys()):
        removed.append(old[key])
    for key in sorted(current.keys() & old.keys()):
        if current[key].get("specification") != old[key].get("specification"):
            changed.append({"name": current[key]["name"], "ecosystem": current[key]["ecosystem"],
                            "from": old[key].get("specification"), "to": current[key].get("specification"),
                            "source": current[key].get("source")})
    return {"baseline": True, "added": added, "removed": removed, "changed": changed,
            "manifest_changes": []}


def _run(command, root, timeout=90):
    try:
        result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=timeout, check=False)
        return result.returncode, result.stdout, result.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, "", str(exc)


def _security_audit(root, manifest_paths, enabled):
    if not enabled:
        return {"status": "not requested", "findings": [], "tools": []}
    findings, tools, ran = [], [], []
    pip_audit = shutil.which("pip-audit")
    requirements = [str(root / name) for name in manifest_paths if Path(name).name.startswith("requirements")]
    if pip_audit and requirements:
        for requirement in requirements[:10]:
            code, stdout, stderr = _run([pip_audit, "--format=json", "-r", requirement], root, timeout=120)
            if code is None:
                tools.append({"tool": "pip-audit", "status": "unavailable", "detail": stderr[:300]})
                continue
            ran.append("pip-audit")
            try:
                data = json.loads(stdout or "{}")
                for dependency in data.get("dependencies", []):
                    for vuln in dependency.get("vulns", []):
                        findings.append({"ecosystem": "Python", "package": dependency.get("name"),
                                         "version": dependency.get("version"), "id": vuln.get("id"),
                                         "fix_versions": vuln.get("fix_versions", []),
                                         "description": (vuln.get("description") or "")[:500], "tool": "pip-audit"})
                tools.append({"tool": "pip-audit", "status": "completed", "detail": ""})
            except json.JSONDecodeError:
                tools.append({"tool": "pip-audit", "status": "failed", "detail": (stderr or stdout)[:300]})
    npm = shutil.which("npm")
    if npm and (root / "package-lock.json").is_file():
        code, stdout, stderr = _run([npm, "audit", "--json"], root, timeout=120)
        if code is not None:
            ran.append("npm audit")
            try:
                data = json.loads(stdout or "{}")
                for package, info in data.get("vulnerabilities", {}).items():
                    findings.append({"ecosystem": "npm", "package": package,
                                     "severity": info.get("severity"), "id": ", ".join(info.get("via", [])[:3]) if all(isinstance(x, str) for x in info.get("via", [])) else "Advisory available",
                                     "fix_versions": info.get("fixAvailable"), "description": "",
                                     "tool": "npm audit"})
                tools.append({"tool": "npm audit", "status": "completed", "detail": ""})
            except json.JSONDecodeError:
                tools.append({"tool": "npm audit", "status": "failed", "detail": (stderr or stdout)[:300]})
    if not tools:
        return {"status": "unavailable", "findings": [], "tools": [],
                "detail": "Install pip-audit or npm to scan supported manifests; audit requires registry access."}
    if not ran:
        status = "unavailable"
    elif any(item["status"] == "failed" for item in tools):
        status = "partial"
    else:
        status = "completed"
    return {"status": status, "findings": findings[:500], "tools": tools}


def _outdated_packages(root, manifest_paths, enabled):
    if not enabled:
        return {"status": "not requested", "packages": [], "tools": []}
    packages, tools = [], []
    npm = shutil.which("npm")
    if npm and (root / "package.json").is_file() and (root / "node_modules").is_dir():
        code, stdout, stderr = _run([npm, "outdated", "--json"], root, timeout=90)
        try:
            data = json.loads(stdout or "{}")
            for name, info in data.items():
                packages.append({"ecosystem": "npm", "name": name,
                                 "current": info.get("current"), "wanted": info.get("wanted"), "latest": info.get("latest")})
            tools.append({"tool": "npm outdated", "status": "completed" if code in (0, 1) else "failed",
                          "detail": "" if code in (0, 1) else stderr[:300]})
        except (json.JSONDecodeError, AttributeError):
            tools.append({"tool": "npm outdated", "status": "failed", "detail": (stderr or stdout)[:300]})
    python_venv = next((path for path in (root / ".venv" / "bin" / "python", root / "venv" / "bin" / "python",
                                           root / ".venv" / "Scripts" / "python.exe", root / "venv" / "Scripts" / "python.exe") if path.is_file()), None)
    if python_venv and any(Path(name).name.startswith("requirements") or Path(name).name == "pyproject.toml" for name in manifest_paths):
        code, stdout, stderr = _run([str(python_venv), "-m", "pip", "list", "--outdated", "--format=json"], root, timeout=90)
        try:
            for item in json.loads(stdout or "[]"):
                packages.append({"ecosystem": "Python", "name": item.get("name"),
                                 "current": item.get("version"), "latest": item.get("latest_version")})
            tools.append({"tool": "pip list --outdated", "status": "completed" if code == 0 else "failed",
                          "detail": "" if code == 0 else stderr[:300]})
        except json.JSONDecodeError:
            tools.append({"tool": "pip list --outdated", "status": "failed", "detail": (stderr or stdout)[:300]})
    if not tools:
        return {"status": "unavailable", "packages": [], "tools": [],
                "detail": "Outdated checks need a repository-local Python environment or npm node_modules directory."}
    return {"status": "completed" if all(item["status"] == "completed" for item in tools) else "partial",
            "packages": packages[:500], "tools": tools}


def _test_report(root, run_tests):
    if run_tests:
        pytest = shutil.which("pytest")
        if not pytest:
            return {"status": "unavailable", "passed": None, "failed": None, "skipped": None,
                    "source": "pytest", "detail": "pytest executable not found."}
        with tempfile.TemporaryDirectory(prefix="codelens-health-") as temporary:
            report = Path(temporary) / "junit.xml"
            code, stdout, stderr = _run([pytest, "-q", "--junitxml", str(report)], root, timeout=300)
            if code is None:
                return {"status": "timed out or unavailable", "passed": None, "failed": None,
                        "skipped": None, "source": "pytest", "detail": stderr[:500]}
            if report.is_file():
                result = _parse_junit(report, "pytest run")
                result["status"] = "passed" if code == 0 and (result["failed"] or 0) == 0 else "failing"
                result["detail"] = (stderr or stdout)[-500:]
                return result
            return {"status": "failed to report", "passed": None, "failed": None, "skipped": None,
                    "source": "pytest", "detail": (stderr or stdout)[-500:]}
    for filename in ("junit.xml", "test-results.xml", "pytest.xml", "reports/junit.xml", "test-results/junit.xml"):
        report = root / filename
        if report.is_file():
            return _parse_junit(report, filename)
    return {"status": "no test report found", "passed": None, "failed": None, "skipped": None,
            "source": None, "detail": "Run tests and save a JUnit XML report, or select Run pytest during scan."}


def _parse_junit(path, source):
    try:
        root = ET.parse(path).getroot()
        suites = [root] if root.tag.endswith("testsuite") else list(root.iter("testsuite"))
        return {"status": "failing" if sum(int(item.attrib.get("failures", 0)) + int(item.attrib.get("errors", 0)) for item in suites) else "passed",
                "passed": sum(int(item.attrib.get("tests", 0)) - int(item.attrib.get("failures", 0)) - int(item.attrib.get("errors", 0)) - int(item.attrib.get("skipped", 0)) for item in suites),
                "failed": sum(int(item.attrib.get("failures", 0)) + int(item.attrib.get("errors", 0)) for item in suites),
                "skipped": sum(int(item.attrib.get("skipped", 0)) for item in suites), "source": source, "detail": ""}
    except (ET.ParseError, OSError, ValueError):
        return {"status": "invalid test report", "passed": None, "failed": None, "skipped": None,
                "source": source, "detail": "The JUnit XML report could not be parsed."}


def scan_repository_health(repository_root, project, previous=None, *, check_registries=False,
                           run_tests=False, qdrant_collections=None, quality_snapshots=None):
    """Collect one bounded health report; network-backed checks only run on request."""
    root = Path(repository_root).resolve()
    if not root.is_dir():
        raise ValueError("Repository path does not exist or is not a directory.")
    manifest_hashes, dependencies = _inventory(root)
    before = previous or {}
    delta = _dependency_delta(dependencies, before.get("dependency_state"))
    old_hashes = before.get("dependency_state", {}).get("manifest_hashes", {})
    delta["manifest_changes"] = [{"path": path, "change": status}
                                 for path, status in sorted(
                                     [(path, "added") for path in manifest_hashes.keys() - old_hashes.keys()]
                                     + [(path, "removed") for path in old_hashes.keys() - manifest_hashes.keys()]
                                     + [(path, "modified") for path in manifest_hashes.keys() & old_hashes.keys()
                                        if manifest_hashes[path] != old_hashes[path]])]
    quality = scan_repository(root, run_lint=False)
    try:
        snapshot = repository_snapshot(root)
    except Exception:
        snapshot = {"fingerprint": None, "complete": False}
    indexed_fingerprint = project.get("source_fingerprint")
    if not indexed_fingerprint:
        index_status = "unknown (index fingerprint unavailable)"
    elif not qdrant_collections or project.get("collection") not in qdrant_collections:
        index_status = "missing collection"
    elif not snapshot.get("complete"):
        index_status = "unable to verify source fingerprint"
    elif indexed_fingerprint == snapshot.get("fingerprint"):
        index_status = "current"
    else:
        index_status = "stale source index"
    report = {
        "scanned_at": datetime.now(timezone.utc).isoformat(),
        "repository": project.get("repo", str(root)), "collection": project.get("collection"),
        "dependency_state": {"manifest_hashes": manifest_hashes, "dependencies": dependencies},
        "dependency_changes": delta,
        "security": _security_audit(root, manifest_hashes, check_registries),
        "outdated": _outdated_packages(root, manifest_hashes, check_registries),
        "tests": _test_report(root, run_tests),
        "indexing": {"status": index_status, "indexed_at": project.get("date"),
                     "files": project.get("files"), "chunks": project.get("chunks"),
                     "source_files": snapshot.get("files"), "fingerprint_complete": snapshot.get("complete")},
        "quality": {"files_scanned": quality["files_scanned"], "average_complexity": quality["average_complexity"],
                    "maximum_complexity": quality["maximum_complexity"],
                    "duplicate_occurrences": quality["duplicate_occurrences"],
                    "estimated_maintainability": quality["estimated_maintainability"],
                    "estimated_debt_minutes": quality["estimated_debt_minutes"],
                    "coverage_percent": quality["coverage"]["percent"],
                    "lint_status": "not run by health scan"},
        "quality_history": (quality_snapshots or [])[-30:],
    }
    report["suggestions"] = _suggestions(report)
    return report


def _suggestions(report):
    suggestions = []
    changes = report["dependency_changes"]
    if changes["added"] or changes["removed"] or changes["changed"]:
        suggestions.append("Review the dependency changes since the previous health report.")
    if report["security"]["findings"]:
        suggestions.append(f"Triage {len(report['security']['findings'])} dependency security finding(s).")
    if report["outdated"]["packages"]:
        suggestions.append(f"Review updates for {len(report['outdated']['packages'])} outdated package(s).")
    if report["tests"]["status"] == "failing":
        suggestions.append(f"Investigate {report['tests'].get('failed') or 'the'} failing test(s).")
    if report["indexing"]["status"] == "stale source index":
        suggestions.append("Reindex this repository so CodeLens search uses current source files.")
    if report["indexing"]["status"] == "missing collection":
        suggestions.append("Restore or recreate the missing vector collection by indexing this repository.")
    if report["quality"]["maximum_complexity"] >= 10:
        suggestions.append("Review the high-complexity functions highlighted by the code quality scan.")
    if not suggestions:
        suggestions.append("No actionable findings were detected by the checks that ran.")
    return suggestions
