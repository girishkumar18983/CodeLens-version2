"""Assemble existing CodeLens analysis results into Markdown and PDF exports."""
import re
import subprocess
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path


SECTIONS = ("Architecture", "Code reviews", "Security findings", "Code quality",
            "Change impact", "Documentation")


def _git_version(repository_root):
    if not repository_root:
        return "unavailable"
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repository_root,
                                capture_output=True, text=True, timeout=5, check=False)
        return result.stdout.strip() if result.returncode == 0 else "unavailable"
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable"


def assemble_report(project, history, *, selected_sections=None, quality_result=None,
                    comparison_result=None, debug_result=None, refactor_result=None,
                    api_result=None):
    """Build a report from already available analysis results; never invokes an LLM."""
    collection = project.get("collection")
    selected = set(selected_sections or SECTIONS)
    cache = history.get("onboarding_cache", {}).get(collection, {})
    guide = cache.get("guide", {}) if isinstance(cache, dict) else {}
    health_reports = history.get("health_reports", {}).get(collection, [])
    health = health_reports[-1] if health_reports else None
    qa_items = [item for item in history.get("qa", []) if item.get("collection") == collection][:12]
    comparison_data = comparison_result.get("report", comparison_result) if comparison_result else None
    debug_data = debug_result.get("report", debug_result) if debug_result else None
    sources = {}
    for item in guide.get("sources", []) if isinstance(guide, dict) else []:
        reference = f"{item.get('file_path', 'unknown')}:{item.get('start_line', '?')}-{item.get('end_line', '?')}"
        sources[reference] = f"{item.get('id', '')} {reference}".strip()
    architecture = {}
    if guide:
        architecture = {
            "overview": guide.get("project_overview", {}), "folders": guide.get("folders", []),
            "entry_points": guide.get("entry_points", []), "execution_flow": guide.get("execution_flow", []),
        }
    if api_result:
        routes = api_result.get("routes", [])
        architecture["api_routes"] = routes
        for route in routes:
            sources[f"{route.get('file_path', 'unknown')}:{route.get('line', '?')}"] = \
                f"{route.get('file_path', 'unknown')}:{route.get('line', '?')} — {route.get('method', '')} {route.get('path', '')}"
    if comparison_data:
        for item in comparison_data.get("files", []):
            path = item.get("path")
            if path:
                sources.setdefault(path, path)
    if debug_data:
        for item in debug_data.get("sources", []):
            reference = f"{item.get('file_path', 'unknown')}:{item.get('start_line', '?')}-{item.get('end_line', '?')}"
            sources.setdefault(reference, f"{item.get('id', '')} {reference}".strip())

    if quality_result and quality_result.get("collection") == collection:
        quality = quality_result.get("report", {})
    elif health:
        quality = health.get("quality", {})
    else:
        snapshots = history.get("quality_snapshots", {}).get(collection, [])
        quality = snapshots[-1] if snapshots else {}
    security = health.get("security", {}) if health else {}
    change = comparison_data
    debug = debug_data
    refactor = refactor_result.get("proposal", {}) if refactor_result else {}

    report = {
        "title": "Engineering Report",
        "repository": project.get("repo", "Unknown repository"),
        "collection": collection or "unknown",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repository_version": _git_version(project.get("repository_path")),
        "sections": {},
        "source_references": list(sources.values()),
    }
    if "Architecture" in selected:
        report["sections"]["Architecture"] = architecture
    if "Code reviews" in selected:
        report["sections"]["Code reviews"] = {
            "saved_repository_questions": qa_items,
            "debug_analysis": debug,
            "refactor_proposal": refactor,
        }
    if "Security findings" in selected:
        report["sections"]["Security findings"] = security
    if "Code quality" in selected:
        report["sections"]["Code quality"] = quality
    if "Change impact" in selected:
        report["sections"]["Change impact"] = change or {}
    if "Documentation" in selected:
        report["sections"]["Documentation"] = {
            "setup_instructions": guide.get("setup_instructions", []) if isinstance(guide, dict) else [],
            "documentation_sources": [item for item in guide.get("sources", [])
                                       if item.get("type") == "project metadata"] if isinstance(guide, dict) else [],
        }
    for file_metric in quality.get("files", []) if isinstance(quality, dict) else []:
        path = file_metric.get("file")
        if path:
            sources.setdefault(path, path)
    report["source_references"] = list(sources.values())
    return report


def _plain(value):
    if value is None:
        return "Unavailable"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (str, int, float)):
        return str(value)
    if isinstance(value, list):
        if not value:
            return "None recorded"
        return "\n".join(f"- {_plain(item)}" for item in value)
    if isinstance(value, dict):
        if not value:
            return "No saved analysis is available."
        return "\n".join(f"- **{key.replace('_', ' ').title()}:** {_plain(item)}" for key, item in value.items())
    return str(value)


def render_markdown(report):
    lines = [f"# {report['title']}", "", f"- **Repository:** {report['repository']}",
             f"- **Collection:** `{report['collection']}`", f"- **Generated (UTC):** {report['generated_at']}",
             f"- **Repository version:** `{report['repository_version']}`", "",
             "This report reuses results already present in CodeLens. Missing sections indicate that no matching analysis was saved; exporting does not run new analyses.", ""]
    sections = report.get("sections", {})
    for title, data in sections.items():
        lines.extend([f"## {title}", ""])
        if title == "Architecture":
            overview = data.get("overview", {})
            lines.extend(["### Overview", "", str(overview.get("text", "No saved onboarding overview.")), ""])
            lines.extend(["### Folder responsibilities", ""])
            lines.extend(_item_lines(data.get("folders", []), ("path", "purpose", "evidence")))
            lines.extend(["### Entry points", ""])
            lines.extend(_item_lines(data.get("entry_points", []), ("path", "role", "evidence")))
            lines.extend(["### Execution flow", ""])
            lines.extend(_item_lines(data.get("execution_flow", []), ("step", "evidence")))
            if data.get("api_routes"):
                lines.extend(["### Detected API routes", ""])
                lines.extend(_item_lines(data["api_routes"], ("method", "path", "file_path", "line", "authentication_required")))
        elif title == "Code reviews":
            questions = data.get("saved_repository_questions", [])
            lines.extend(["### Saved repository Q&A", ""])
            if questions:
                for qa in questions:
                    lines.extend([f"#### {qa.get('date', 'Saved question')}", "", f"**Question:** {qa.get('question', '')}", "",
                                  str(qa.get("answer", "")), ""])
            else:
                lines.extend(["No saved code review or repository Q&A results were found.", ""])
            debug = data.get("debug_analysis")
            lines.extend(["### Debug analysis", "", _plain(debug.get("summary") if debug else None), ""])
            if debug:
                lines.extend(_item_lines(debug.get("probable_causes", []), ("cause", "explanation", "confidence", "evidence")))
            refactor = data.get("refactor_proposal", {})
            lines.extend(["### Refactor proposal", "", _plain(refactor.get("explanation")), ""])
            lines.extend(_item_lines(refactor.get("issues", []), ()))
        elif title == "Security findings":
            lines.extend([f"**Audit status:** {data.get('status', 'No saved health scan')}", ""])
            lines.extend(_item_lines(data.get("findings", []), ("ecosystem", "package", "version", "severity", "id", "fix_versions", "description", "tool")))
            if data.get("detail"):
                lines.extend([data["detail"], ""])
        elif title == "Code quality":
            if not data:
                lines.extend(["No saved code quality scan or health report was found.", ""])
            else:
                lines.extend([_plain(data), ""])
        elif title == "Change impact":
            if not data:
                lines.extend(["No saved repository comparison was found.", ""])
            else:
                lines.extend([f"**Base:** {data.get('base', {}).get('name', '?')} `{data.get('base', {}).get('commit', '?')}`",
                              f"**Target:** {data.get('target', {}).get('name', '?')} `{data.get('target', {}).get('commit', '?')}`", "",
                              "### Impact summaries", ""])
                lines.extend(_item_lines(data.get("impact_summaries", []), ()))
                lines.extend(["### Changed files", ""])
                lines.extend(_item_lines(data.get("files", []), ("status", "path", "old_path")))
                lines.extend(["### Symbol changes", ""])
                symbols = data.get("symbols", {})
                for kind in ("added", "removed", "modified"):
                    lines.extend([f"**{kind.title()}**", ""])
                    lines.extend(_item_lines(symbols.get(kind, []), ("path", "name", "kind")))
        elif title == "Documentation":
            lines.extend(["### Setup instructions", ""])
            lines.extend(_item_lines(data.get("setup_instructions", []), ("step", "evidence")))
            lines.extend(["### Documentation sources", ""])
            lines.extend(_item_lines(data.get("documentation_sources", []), ("file_path", "start_line", "end_line", "id")))
        else:
            lines.extend([_plain(data), ""])
    lines.extend(["## Source references", ""])
    if report.get("source_references"):
        lines.extend(f"- `{reference}`" for reference in report["source_references"])
    else:
        lines.append("No source-level references were included in the saved analyses.")
    lines.append("")
    return "\n".join(lines)


def _item_lines(items, keys):
    if not items:
        return ["No saved results.", ""]
    output = []
    for item in items:
        if not keys:
            text = item if isinstance(item, str) else _plain(item)
        else:
            text = "; ".join(f"{key.replace('_', ' ')}: {_plain(item.get(key))}" for key in keys if key in item)
        output.append(f"- {text}")
    output.append("")
    return output


def render_pdf(markdown):
    """Create a small dependency-free, paginated PDF from the report Markdown."""
    lines = []
    for source_line in markdown.splitlines():
        line = re.sub(r"[`*_#]", "", source_line).replace("\t", "    ")
        if not line:
            lines.append("")
            continue
        while len(line) > 92:
            split_at = line.rfind(" ", 0, 92)
            if split_at < 30:
                split_at = 92
            lines.append(line[:split_at])
            line = "  " + line[split_at:].lstrip()
        lines.append(line)
    pages = [lines[index:index + 54] for index in range(0, max(1, len(lines)), 54)]
    objects = [b""]
    font_id = 3 + 2 * len(pages)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    page_ids = [3 + 2 * index for index in range(len(pages))]
    objects.append(("<< /Type /Pages /Kids [" + " ".join(f"{item} 0 R" for item in page_ids) +
                    f"] /Count {len(pages)} >>").encode("ascii"))
    for index, page_lines in enumerate(pages):
        page_id, stream_id = 3 + 2 * index, 4 + 2 * index
        commands = ["BT", "/F1 9 Tf", "48 750 Td", "12 TL"]
        for line in page_lines:
            encoded = line.encode("cp1252", "replace").hex().upper()
            commands.extend([f"<{encoded}> Tj", "T*"])
        commands.append("ET")
        stream = "\n".join(commands).encode("ascii")
        objects.append((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                        f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {stream_id} 0 R >>").encode("ascii"))
        objects.append(b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    output = BytesIO()
    output.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for index, body in enumerate(objects[1:], start=1):
        offsets.append(output.tell())
        output.write(f"{index} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
    xref_offset = output.tell()
    output.write(f"xref\n0 {len(objects)}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets[1:]:
        output.write(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.write(f"trailer\n<< /Size {len(objects)} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii"))
    return output.getvalue()
