"""Evidence-grounded onboarding guide generation over indexed repository context."""
import json
import os
import re
from pathlib import Path

from ingestion.file_filter import IGNORED_DIRECTORIES


METADATA_FILES = (
    "README.md", "README.rst", "README.txt", "pyproject.toml", "requirements.txt",
    "requirements-dev.txt", "package.json", "go.mod", "Cargo.toml", "Makefile",
    "Dockerfile", "docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml",
    ".env.example", "setup.cfg", "tox.ini",
)
ENTRYPOINT_NAMES = {"main.py", "app.py", "server.py", "manage.py", "wsgi.py", "asgi.py",
                    "cli.py", "__main__.py", "index.js", "index.ts", "main.go"}


def folder_tree(repository_root, *, max_depth=3, max_entries=160):
    root = Path(repository_root).resolve()
    rows, count = [], 0
    for base, dirs, files in os.walk(root):
        relative_base = Path(base).relative_to(root)
        depth = 0 if str(relative_base) == "." else len(relative_base.parts)
        dirs[:] = sorted(name for name in dirs if name not in IGNORED_DIRECTORIES and not name.startswith("."))
        if depth >= max_depth:
            dirs[:] = []
        if depth:
            rows.append("  " * (depth - 1) + f"{relative_base.as_posix()}/")
            count += 1
        if depth < max_depth:
            for name in sorted(files):
                if name.startswith("."):
                    continue
                rel = (relative_base / name).as_posix() if depth else name
                rows.append("  " * depth + rel)
                count += 1
                if count >= max_entries:
                    rows.append("… (tree truncated)")
                    return rows
        if count >= max_entries:
            rows.append("… (tree truncated)")
            break
    return rows


def entrypoint_candidates(repository_root):
    root = Path(repository_root).resolve()
    found = []
    for base, dirs, files in os.walk(root):
        dirs[:] = [name for name in dirs if name not in IGNORED_DIRECTORIES and not name.startswith(".")]
        for name in files:
            if name.lower() in ENTRYPOINT_NAMES:
                path = (Path(base) / name).relative_to(root).as_posix()
                found.append({"path": path, "reason": f"Conventional entry-point filename ({name})."})
        if len(found) >= 100:
            break
    return sorted(found, key=lambda item: item["path"])[:100]


def _metadata_sources(repository_root):
    root = Path(repository_root)
    sources = []
    total_chars = 0
    for relative in METADATA_FILES:
        path = root / relative
        if not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError):
            continue
        # Skip files too large for a concise setup-context supplement.
        lines = lines[:180]
        content = "\n".join(lines)
        remaining = 30_000 - total_chars
        if remaining <= 0:
            break
        if len(content) > remaining:
            content = content[:remaining]
        total_chars += len(content)
        if content:
            sources.append({"id": f"D{len(sources) + 1}", "file_path": relative,
                            "start_line": 1, "end_line": len(content.splitlines()),
                            "name": Path(relative).name, "type": "project metadata",
                            "content": content, "score": None})
    return sources


def _parse_json(text):
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < start:
        raise ValueError("The onboarding model did not return a JSON guide.")
    data = json.loads(raw[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("The onboarding response must be a JSON object.")
    return data


def _cited_items(items, valid_ids, valid_paths=None):
    output = []
    if not isinstance(items, list):
        return output
    for entry in items:
        if not isinstance(entry, dict):
            continue
        item = dict(entry)
        citations = item.get("evidence", [])
        item["evidence"] = list(dict.fromkeys(ref for ref in citations
                                               if isinstance(ref, str) and ref in valid_ids)) if isinstance(citations, list) else []
        if not item["evidence"]:
            continue
        if valid_paths is not None and item.get("path") not in valid_paths:
            continue
        output.append(item)
    return output


def build_onboarding_guide(pipeline, repository_root, *, snippets_per_query=4):
    """Generate a cited guide from RAG results plus concise project metadata files."""
    root = Path(repository_root).resolve()
    queries = (
        "What problem does this repository solve? Explain its architecture, major modules, and folder responsibilities.",
        "Identify application entry points, startup commands, and the runtime execution flow across the repository.",
        "Explain how to install dependencies, configure the project, and run the application or tests.",
    )
    retrieved = {}
    for query in queries:
        for point in pipeline.retriever.retrieve(query, top_k=snippets_per_query, mode="hybrid"):
            key = point.id
            payload = point.payload or {}
            current = retrieved.get(key)
            score = float(getattr(point, "score", 0.0) or 0.0)
            if current is None or score > current["score"]:
                retrieved[key] = {
                    "file_path": payload.get("file_path", "unknown"),
                    "name": payload.get("name", ""), "type": payload.get("type", "snippet"),
                    "start_line": payload.get("start_line", "?"), "end_line": payload.get("end_line", "?"),
                    "content": payload.get("content", ""), "score": score,
                }
    indexed_sources = sorted(retrieved.values(), key=lambda item: item["score"], reverse=True)[:12]
    for index, source in enumerate(indexed_sources, start=1):
        source["id"] = f"E{index}"
    metadata_sources = _metadata_sources(root)
    sources = indexed_sources + metadata_sources
    tree = folder_tree(root)
    entrypoints = entrypoint_candidates(root)
    if not indexed_sources:
        raise ValueError("No indexed repository snippets were found. Index this repository before generating its onboarding guide.")

    source_context = "\n\n".join(
        f"[{item['id']}] {item['file_path']}:{item['start_line']}-{item['end_line']} "
        f"({item['type']} {item.get('name', '')})\n{item['content']}" for item in sources
    )
    prompt = (
        "Create a practical onboarding guide for an engineer new to this repository. "
        "Use only the provided evidence; label uncertainty instead of guessing. "
        "Return JSON with project_overview (object: text and evidence IDs), "
        "folders (array of path, purpose, evidence IDs), entry_points (array of path, role, evidence IDs), "
        "execution_flow (array of step, evidence IDs), and setup_instructions (array of step, evidence IDs). "
        "Cite every claim with one or more provided evidence IDs (E# for indexed code, D# for repository docs/manifests). "
        "Use only paths from the folder tree, detected entry points, or evidence. Do not invent install commands or credentials.\n\n"
        f"Repository folder tree:\n{chr(10).join(tree)}\n\n"
        f"Deterministic entry-point candidates:\n{json.dumps(entrypoints)}\n\n"
        f"Repository evidence:\n{source_context}"
    )
    response = pipeline.llm.generate(question=prompt, context="Build the onboarding guide only from the supplied repository evidence.", feature="onboarding")
    report = _parse_json(response)
    valid_ids = {item["id"] for item in sources}
    folder_paths = {line.strip().rstrip("/") for line in tree if line.strip().endswith("/")}
    source_paths = {item["file_path"] for item in sources} | {item["path"] for item in entrypoints}
    for path in tuple(source_paths):
        parent = Path(path).parent
        while str(parent) not in {".", ""}:
            folder_paths.add(parent.as_posix())
            parent = parent.parent
    valid_paths = source_paths | folder_paths
    overview = report.get("project_overview", {})
    if not isinstance(overview, dict):
        overview = {"text": str(overview), "evidence": []}
    evidence = overview.get("evidence", [])
    overview["evidence"] = [ref for ref in evidence if isinstance(ref, str) and ref in valid_ids] if isinstance(evidence, list) else []
    if not overview["evidence"]:
        overview["text"] = "The retrieved evidence was insufficient to produce a cited project overview."
    return {
        "project_overview": overview,
        "folders": _cited_items(report.get("folders", []), valid_ids, valid_paths),
        "entry_points": _cited_items(report.get("entry_points", []), valid_ids, valid_paths),
        "execution_flow": _cited_items(report.get("execution_flow", []), valid_ids),
        "setup_instructions": _cited_items(report.get("setup_instructions", []), valid_ids),
        "folder_tree": tree,
        "sources": sources,
    }
