"""Parse and constrain evidence-grounded debugging responses and patch previews."""
import json
import re
from pathlib import Path
from refactoring.service import unified_preview


def extract_symbols(text):
    patterns = (
        r"name ['\"]([A-Za-z_][\w]*)['\"] is not defined",
        r"has no attribute ['\"]([A-Za-z_][\w]*)['\"]",
        r"attribute ['\"]([A-Za-z_][\w]*)['\"]",
        r"\bin ([A-Za-z_][\w]*)\s*(?:\n|$)",
    )
    found = []
    for pattern in patterns:
        found.extend(re.findall(pattern, text, flags=re.IGNORECASE))
    return list(dict.fromkeys(found))[:8]


def extract_traceback_paths(text):
    found = re.findall(r'File ["\']([^"\']+)["\']\s*,\s*line\s+\d+', text)
    found.extend(re.findall(
        r"([\w./\\-]+\.(?:py|js|jsx|ts|tsx|java|go|rs|c|cc|cpp|cs|rb|php|swift|kt|scala)):\d+",
        text, flags=re.IGNORECASE,
    ))
    paths = []
    for value in found:
        normalized = Path(value.replace("\\", "/")).as_posix().lstrip("/")
        if normalized not in paths:
            paths.append(normalized)
    return paths[:8]


def parse_response(text):
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    first, last = raw.find("{"), raw.rfind("}")
    if first < 0 or last < first:
        raise ValueError("The debugging model did not return a JSON report.")
    result = json.loads(raw[first:last + 1])
    if not isinstance(result, dict):
        raise ValueError("The debugging report must be a JSON object.")
    result.setdefault("summary", "")
    result.setdefault("probable_causes", [])
    result.setdefault("alternatives", [])
    result.setdefault("patches", [])
    return result


def _valid_evidence(items, valid_ids):
    if not isinstance(items, list):
        return []
    return list(dict.fromkeys(item for item in items if isinstance(item, str) and item in valid_ids))


def normalize_report(report, sources):
    """Keep only repository citations and patch previews grounded in retrieved code."""
    valid_ids = {source["id"] for source in sources}
    normalized = dict(report)
    for key in ("probable_causes", "alternatives"):
        entries = report.get(key, [])
        safe_entries = []
        if isinstance(entries, list):
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                item = dict(entry)
                try:
                    confidence = float(item.get("confidence"))
                    item["confidence"] = min(1.0, max(0.0, confidence))
                except (TypeError, ValueError):
                    item["confidence"] = None
                item["evidence"] = _valid_evidence(item.get("evidence"), valid_ids)
                if not item["evidence"]:
                    continue
                safe_entries.append(item)
        normalized[key] = safe_entries

    patches = []
    rejected = []
    if isinstance(report.get("patches", []), list):
        for patch in report["patches"]:
            if not isinstance(patch, dict):
                continue
            path = str(patch.get("file_path", ""))
            before, after = patch.get("before"), patch.get("after")
            evidence = _valid_evidence(patch.get("evidence"), valid_ids)
            matched = next((source for source in sources
                            if source.get("file_path") == path
                            and isinstance(before, str) and before.strip()
                            and before in source.get("content", "")), None)
            if matched is None or not isinstance(after, str) or not evidence:
                rejected.append({"file_path": path, "reason": "Patch did not match a retrieved source excerpt or cite valid evidence."})
                continue
            diff = unified_preview(before, after, path)
            patches.append({"file_path": path, "rationale": str(patch.get("rationale", "")),
                            "evidence": evidence, "diff": diff, "before": before, "after": after})
    normalized["patches"] = patches
    normalized["rejected_patches"] = rejected
    normalized["sources"] = sources
    return normalized
