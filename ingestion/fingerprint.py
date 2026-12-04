"""Content fingerprints for indexed source and onboarding-relevant project files."""
import hashlib
import os
from pathlib import Path

from ingestion.file_filter import IGNORED_DIRECTORIES, get_language, should_ignore


MAX_FILES = 50_000
MAX_BYTES = 1_000_000_000
EXTRA_RELEVANT = {
    "pyproject.toml", "cargo.toml", "go.mod", "setup.cfg", "tox.ini", "makefile",
    "dockerfile", "compose.yml", "compose.yaml", "docker-compose.yml", "docker-compose.yaml",
    ".env.example", "requirements.in", "requirements-dev.in",
}


def _relevant(path):
    name = path.name.lower()
    return (get_language(path) is not None or name in EXTRA_RELEVANT
            or name.startswith("readme.") or (name.startswith("requirements") and path.suffix.lower() == ".txt"))


def repository_stat_token(repository_root):
    """Cheap cache invalidation token; content is hashed only if metadata changed."""
    root = Path(repository_root).resolve()
    digest = hashlib.sha256()
    count = 0
    for base, dirs, names in os.walk(root):
        dirs[:] = sorted(name for name in dirs if name not in IGNORED_DIRECTORIES and not name.startswith("."))
        for name in sorted(names):
            path = Path(base) / name
            relative = path.relative_to(root)
            if should_ignore(relative) or not _relevant(path) or name == ".env":
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            digest.update(f"{relative.as_posix()}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
            count += 1
    return digest.hexdigest(), count


def repository_snapshot(repository_root, known_files=None, *, max_files=MAX_FILES, max_bytes=MAX_BYTES):
    """Hash relevant file contents, optionally reusing the indexer's scanned text."""
    root = Path(repository_root).resolve()
    known = {item["path"]: item.get("content", "") for item in (known_files or [])}
    digest = hashlib.sha256()
    stat_digest = hashlib.sha256()
    count = total_bytes = 0
    complete = True
    for base, dirs, names in os.walk(root):
        dirs[:] = sorted(name for name in dirs if name not in IGNORED_DIRECTORIES and not name.startswith("."))
        for name in sorted(names):
            path = Path(base) / name
            relative = path.relative_to(root)
            if should_ignore(relative) or not _relevant(path) or name == ".env":
                continue
            if count >= max_files:
                complete = False
                break
            try:
                stat = path.stat()
                stat_digest.update(f"{relative.as_posix()}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
                if relative.as_posix() in known:
                    content = known[relative.as_posix()].encode("utf-8")
                else:
                    with path.open("rb") as source:
                        content = source.read(max_bytes - total_bytes + 1)
                total_bytes += len(content)
                if total_bytes > max_bytes:
                    complete = False
                    break
                digest.update(relative.as_posix().encode("utf-8") + b"\0")
                digest.update(hashlib.sha256(content).digest())
                count += 1
            except (OSError, UnicodeError):
                complete = False
        if not complete:
            break
    return {"fingerprint": digest.hexdigest() if complete else None,
            "stat_token": stat_digest.hexdigest(), "files": count,
            "bytes": total_bytes, "complete": complete}
