"""Bounded, read-only comparisons of Git trees and their code manifests."""
import ast
import json
import re
import tomllib
from collections import defaultdict
from pathlib import Path

from git import Repo
from ingestion.file_filter import get_language


DEFAULT_MAX_FILES = 3000
DEFAULT_MAX_BLOB_BYTES = 1_000_000
DEFAULT_MAX_TOTAL_BYTES = 40_000_000
MANIFEST_NAMES = {"requirements.txt", "requirements-dev.txt", "pyproject.toml",
                  "package.json", "go.mod", "cargo.toml"}
CONFIG_NAMES = {".env", ".env.example", "settings.py", "config.py", "config.yaml",
                "config.yml", "config.toml", "settings.toml", "application.yml"}


def list_refs(repository_path):
    repo = Repo(repository_path, search_parent_directories=True)
    refs = sorted({ref.name for ref in repo.references})
    return refs


def _blob_bytes(blob, max_bytes):
    if blob is None:
        return b""
    if blob.size > max_bytes:
        raise ValueError("blob exceeds configured size limit")
    return blob.data_stream.read(max_bytes + 1)


def _changed_files(repo, base, target, max_files):
    # Avoid rename similarity scans; additions/deletions remain explicit and fast.
    diff = base.tree.diff(target.tree, create_patch=False)
    changes = []
    for entry in diff:
        if len(changes) >= max_files:
            break
        status = entry.change_type or "M"
        changes.append({
            "status": status,
            "old_path": entry.a_path,
            "path": entry.b_path or entry.a_path,
            "old_blob": entry.a_blob,
            "new_blob": entry.b_blob,
        })
    return changes, len(diff)


def _read_changed_blobs(changes, max_blob_bytes, max_total_bytes):
    old_text, new_text = {}, {}
    skipped = []
    remaining = max_total_bytes
    for item in changes:
        for key, blob_key in (("old", "old_blob"), ("new", "new_blob")):
            blob = item[blob_key]
            if blob is None:
                continue
            if blob.size > max_blob_bytes or blob.size > remaining:
                skipped.append(item["path"])
                continue
            try:
                data = _blob_bytes(blob, max_blob_bytes)
                remaining -= len(data)
                blob_path = (item["path"] if key == "new" else item["old_path"]) or item["path"]
                (old_text if key == "old" else new_text)[blob_path] = data.decode("utf-8")
            except (UnicodeDecodeError, ValueError, OSError):
                skipped.append(item["path"])
    return old_text, new_text, sorted(set(skipped))


def _dependencies(path, text):
    name = Path(path).name.lower()
    result = {}
    try:
        if name == "package.json":
            data = json.loads(text)
            for section in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
                for package, version in data.get(section, {}).items():
                    result[package.lower()] = str(version)
        elif name == "pyproject.toml":
            data = tomllib.loads(text)
            project = data.get("project", {})
            for item in project.get("dependencies", []):
                match = re.match(r"\s*([A-Za-z0-9_.-]+)(?:\[[^]]+\])?\s*(.*)", item)
                if match:
                    result[match.group(1).lower().replace("_", "-")] = match.group(2).strip() or "*"
            for values in project.get("optional-dependencies", {}).values():
                for item in values:
                    match = re.match(r"\s*([A-Za-z0-9_.-]+)(?:\[[^]]+\])?\s*(.*)", item)
                    if match:
                        result[match.group(1).lower().replace("_", "-")] = match.group(2).strip() or "*"
            poetry = data.get("tool", {}).get("poetry", {})
            for section in ("dependencies", "dev-dependencies"):
                for package, version in poetry.get(section, {}).items():
                    if package.lower() != "python":
                        result[package.lower().replace("_", "-")] = str(version)
        elif name.startswith("requirements") and name.endswith(".txt"):
            for line in text.splitlines():
                line = line.split("#", 1)[0].strip()
                if not line or line.startswith(("-", "git+", "http:", "https:")):
                    continue
                match = re.match(r"([A-Za-z0-9_.-]+)(?:\[[^]]+\])?\s*(.*)", line)
                if match:
                    result[match.group(1).lower().replace("_", "-")] = match.group(2).strip() or "*"
        elif name == "go.mod":
            in_require = False
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("require ("):
                    in_require = True
                    continue
                if in_require and stripped == ")":
                    in_require = False
                    continue
                if stripped.startswith("require "):
                    stripped = stripped[len("require "):]
                elif not in_require:
                    continue
                parts = stripped.split()
                if len(parts) >= 2:
                    result[parts[0].lower()] = parts[1]
        elif name == "cargo.toml":
            data = tomllib.loads(text)
            for section in ("dependencies", "dev-dependencies", "build-dependencies"):
                for package, version in data.get(section, {}).items():
                    result[package.lower().replace("_", "-")] = str(version.get("version", "*")) if isinstance(version, dict) else str(version)
    except (ValueError, TypeError, tomllib.TOMLDecodeError):
        return {}
    return result


def _python_components(path, text):
    try:
        tree = ast.parse(text, filename=path)
    except SyntaxError as exc:
        return {"symbols": {}, "imports": set(), "apis": set(), "config_keys": {},
                "parse_error": f"line {exc.lineno}: {exc.msg}"}
    symbols, imports, apis, config_keys = {}, set(), set(), {}

    def walk(nodes, scope=""):
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qualified = f"{scope}.{node.name}" if scope else node.name
                symbols[qualified] = ("function" if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else "class",
                                      ast.dump(node, include_attributes=False))
                walk(node.body, qualified)
                decorators = node.decorator_list
                for decorator in decorators:
                    call = decorator if isinstance(decorator, ast.Call) else None
                    target = call.func if call else decorator
                    if isinstance(target, ast.Attribute) and target.attr.lower() in {"get", "post", "put", "patch", "delete", "options", "head", "route", "api_route", "websocket"}:
                        route = call.args[0] if call and call.args else next((kw.value for kw in call.keywords if kw.arg in {"path", "rule"}), None) if call else None
                        if isinstance(route, ast.Constant) and isinstance(route.value, str):
                            apis.add((target.attr.upper(), route.value))
            elif isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name) and target.id.isupper():
                        config_keys[target.id] = ast.dump(node.value, include_attributes=False) if node.value else ""
            for child in getattr(node, "body", []) if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else []:
                if isinstance(child, ast.stmt):
                    walk([child], scope)

    walk(tree.body)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            is_getenv = (isinstance(node.func, ast.Attribute) and node.func.attr == "getenv"
                         and isinstance(node.func.value, ast.Name) and node.func.value.id == "os")
            is_environ_get = (isinstance(node.func, ast.Attribute) and node.func.attr == "get"
                              and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "environ"
                              and isinstance(node.func.value.value, ast.Name) and node.func.value.value.id == "os")
            if (is_getenv or is_environ_get) and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    config_keys.setdefault(arg.value, "environment reference")
    return {"symbols": symbols, "imports": imports, "apis": apis, "config_keys": config_keys,
            "parse_error": None}


def _config_keys(path, text):
    name = Path(path).name.lower()
    if name.startswith(".env"):
        return {match.group(1): match.group(2).strip() for line in text.splitlines()
                if (match := re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)", line))}
    if name.endswith((".yaml", ".yml")):
        return {match.group(1): match.group(2).strip() for line in text.splitlines()
                if (match := re.match(r"^([A-Za-z_][A-Za-z0-9_.-]*)\s*:\s*(.*)$", line))}
    if name in {"config.toml", "settings.toml", "pyproject.toml"}:
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError:
            return {}
        flattened = {}
        def walk(value, prefix=""):
            for key, item in value.items():
                full_key = f"{prefix}.{key}" if prefix else key
                if isinstance(item, dict):
                    walk(item, full_key)
                elif full_key in {"project.dependencies", "project.optional-dependencies"} or full_key.startswith("project.optional-dependencies.") or full_key.startswith("tool.poetry.dependencies.") or full_key.startswith("tool.poetry.dev-dependencies."):
                    continue
                else:
                    flattened[full_key] = repr(item)
        walk(data)
        return flattened
    return {}


def _component_changes(old_text, new_text, changes, skipped=()):
    added, removed, modified = [], [], []
    apis_old, apis_new = set(), set()
    imports_old, imports_new = set(), set()
    config_old, config_new = {}, {}
    modules_added, modules_removed = [], []
    parse_errors = []
    skipped = set(skipped)
    for change in changes:
        path = change["path"]
        old_path = change["old_path"] or path
        if path in skipped or old_path in skipped:
            continue
        old = old_text.get(old_path, "")
        new = new_text.get(path, "")
        empty = {"symbols": {}, "imports": set(), "apis": set(), "config_keys": {}, "parse_error": None}
        old_data = _python_components(old_path, old) if old_path.endswith(".py") and old else empty
        new_data = _python_components(path, new) if path.endswith(".py") and new else empty
        if change["status"] == "A":
            if get_language(Path(path)):
                modules_added.append(path)
        elif change["status"] == "D":
            if get_language(Path(old_path)):
                modules_removed.append(old_path)
        if old_data["parse_error"] or new_data["parse_error"]:
            parse_errors.append({"path": path, "base_error": old_data["parse_error"],
                                "target_error": new_data["parse_error"]})
            continue
        for name in old_data["symbols"].keys() - new_data["symbols"].keys():
            removed.append({"path": old_path, "name": name, "kind": old_data["symbols"][name][0]})
        for name in new_data["symbols"].keys() - old_data["symbols"].keys():
            added.append({"path": path, "name": name, "kind": new_data["symbols"][name][0]})
        for name in old_data["symbols"].keys() & new_data["symbols"].keys():
            if old_data["symbols"][name][1] != new_data["symbols"][name][1]:
                modified.append({"path": path, "name": name, "kind": new_data["symbols"][name][0]})
        apis_old.update((old_path, *item) for item in old_data["apis"])
        apis_new.update((path, *item) for item in new_data["apis"])
        imports_old.update((old_path, module) for module in old_data["imports"])
        imports_new.update((path, module) for module in new_data["imports"])
        old_config = dict(old_data["config_keys"])
        old_config.update(_config_keys(old_path, old))
        new_config = dict(new_data["config_keys"])
        new_config.update(_config_keys(path, new))
        config_old.update({(old_path, key): value for key, value in old_config.items()})
        config_new.update({(path, key): value for key, value in new_config.items()})
    old_keys, new_keys = set(config_old), set(config_new)
    return {
        "symbols": {"added": added, "removed": removed, "modified": modified},
        "parse_errors": parse_errors,
        "apis": {"added": sorted(apis_new - apis_old), "removed": sorted(apis_old - apis_new)},
        "architecture": {
            "modules_added": sorted(modules_added), "modules_removed": sorted(modules_removed),
            "imports_added": sorted(imports_new - imports_old), "imports_removed": sorted(imports_old - imports_new),
        },
        "configuration": {
            "keys_added": sorted(new_keys - old_keys),
            "keys_removed": sorted(old_keys - new_keys),
            "keys_updated": sorted(key for key in old_keys & new_keys if config_old[key] != config_new[key]),
        },
    }


def _manifest_changes(changes, old_text, new_text, skipped=()):
    old_deps, new_deps = {}, {}
    manifests = []
    for item in changes:
        path, old_path = item["path"], item["old_path"]
        old_path = old_path or path
        if not any(Path(value).name.lower() in MANIFEST_NAMES
                   or (Path(value).name.lower().startswith("requirements") and Path(value).suffix.lower() == ".txt")
                   for value in (path, old_path)):
            continue
        if path in skipped or old_path in skipped:
            continue
        manifests.append(path if item["status"] != "D" else old_path)
        old_deps.update(_dependencies(old_path, old_text.get(old_path, "")))
        new_deps.update(_dependencies(path, new_text.get(path, "")))
    added = [{"name": name, "version": new_deps[name]} for name in sorted(new_deps.keys() - old_deps.keys())]
    removed = [{"name": name, "version": old_deps[name]} for name in sorted(old_deps.keys() - new_deps.keys())]
    updated = [{"name": name, "from": old_deps[name], "to": new_deps[name]}
               for name in sorted(old_deps.keys() & new_deps.keys()) if old_deps[name] != new_deps[name]]
    return {"manifests": sorted(set(manifests)), "added": added, "removed": removed, "updated": updated}


def compare_revisions(repository_path, base_ref, target_ref, *, max_files=DEFAULT_MAX_FILES,
                      max_blob_bytes=DEFAULT_MAX_BLOB_BYTES, max_total_bytes=DEFAULT_MAX_TOTAL_BYTES):
    """Compare two Git revisions without checkout; read only changed blobs and manifests."""
    repo = Repo(repository_path, search_parent_directories=True)
    try:
        base = repo.commit(base_ref)
        target = repo.commit(target_ref)
    except Exception as exc:
        raise ValueError(f"Could not resolve both Git revisions: {exc}") from exc
    changes, total = _changed_files(repo, base, target, max_files)
    old_text, new_text, skipped = _read_changed_blobs(changes, max_blob_bytes, max_total_bytes)
    components = _component_changes(old_text, new_text, changes, skipped)
    dependencies = _manifest_changes(changes, old_text, new_text, skipped)

    files = [{"status": item["status"], "path": item["path"],
              "old_path": item["old_path"] if item["old_path"] != item["path"] else None}
             for item in changes]
    counts = defaultdict(int)
    for item in changes:
        counts[item["status"]] += 1
    impacts = []
    if components["apis"]["removed"]:
        impacts.append("Removed API routes may break callers: " + ", ".join(f"{m} {p}" for _, m, p in components["apis"]["removed"][:8]))
    if components["apis"]["added"]:
        impacts.append(f"{len(components['apis']['added'])} API route(s) were added.")
    if dependencies["removed"]:
        impacts.append("Dependencies were removed; check imports and deployment lockfiles.")
    if dependencies["added"]:
        impacts.append("Dependencies were added; review runtime footprint, security, and deployment lockfiles.")
    if dependencies["updated"]:
        impacts.append("Dependency versions changed; review compatibility and lockfiles.")
    if components["configuration"]["keys_removed"]:
        impacts.append("Configuration keys were removed and may require deployment updates.")
    if components["configuration"]["keys_added"]:
        impacts.append("New configuration keys may need environment values in each deployment.")
    if components["configuration"]["keys_updated"]:
        impacts.append("Configuration values changed for: " + ", ".join(key for _, key in components["configuration"]["keys_updated"][:10]))
    if components["symbols"]["removed"]:
        impacts.append(f"{len(components['symbols']['removed'])} function/class symbol(s) were removed; check importers and callers.")
    if components["symbols"]["modified"]:
        impacts.append(f"{len(components['symbols']['modified'])} function/class implementation(s) changed.")
    if components["symbols"]["added"]:
        impacts.append(f"{len(components['symbols']['added'])} function/class symbol(s) were added; update public exports or docs if needed.")
    if components["architecture"]["modules_added"] or components["architecture"]["modules_removed"]:
        impacts.append("Module boundaries changed; review package exports and import paths.")
    if components["architecture"]["imports_added"] or components["architecture"]["imports_removed"]:
        impacts.append("Module dependency edges changed; check for layering or initialization effects.")
    if not impacts:
        impacts.append("No API, dependency, or configuration compatibility changes were detected in the changed files.")

    return {
        "repository": str(repo.working_tree_dir),
        "base": {"name": base_ref, "commit": base.hexsha},
        "target": {"name": target_ref, "commit": target.hexsha},
        "total_changed_files": total,
        "files_truncated": total > len(changes),
        "file_counts": dict(counts),
        "files": files,
        **components,
        "dependencies": dependencies,
        "skipped_large_or_binary_files": skipped,
        "impact_summaries": impacts,
    }
