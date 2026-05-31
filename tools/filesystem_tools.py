from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from config import SETTINGS

HOME_DIR = Path.home()
SKIP_DIR_NAMES = {
    ".git",
    ".cache",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "dist",
    "build",
    "target",
    "__pycache__",
}


def _safe_iter_children(root_dir: Path) -> Iterable[Path]:
    for current_root, dirnames, filenames in os.walk(root_dir):
        current_path = Path(current_root)
        dirnames[:] = [name for name in dirnames if name not in SKIP_DIR_NAMES and not name.startswith(".")]
        for dirname in dirnames:
            yield current_path / dirname
        for filename in filenames:
            yield current_path / filename


def search_files(query: str, root_dir: str | Path | None = None, max_results: int | None = None) -> list[dict[str, str]]:
    """Recursively search for files and folders that match the provided query."""
    if not query.strip():
        return []

    root_path = Path(root_dir).expanduser().resolve() if root_dir else HOME_DIR
    query_lower = query.lower().strip()
    limit = max_results or SETTINGS.max_search_results
    matches: list[dict[str, str]] = []

    try:
        for candidate in _safe_iter_children(root_path):
            candidate_text = str(candidate).lower()
            if query_lower in candidate_text or query_lower in candidate.name.lower():
                matches.append(
                    {
                        "path": str(candidate),
                        "type": "directory" if candidate.is_dir() else "file",
                    }
                )
                if len(matches) >= limit:
                    break
    except (PermissionError, OSError):
        return matches

    return matches


def read_file(path: str | Path, max_chars: int | None = None) -> dict[str, str | bool | int]:
    """Safely read a text file and truncate it to a fixed maximum size."""
    file_path = Path(path).expanduser()
    limit = max_chars or SETTINGS.max_file_snippet_chars

    if not file_path.exists():
        return {"path": str(file_path), "ok": False, "error": "File does not exist"}
    if not file_path.is_file():
        return {"path": str(file_path), "ok": False, "error": "Path is not a file"}

    try:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
    except (OSError, UnicodeError) as exc:
        return {"path": str(file_path), "ok": False, "error": str(exc)}

    truncated = content[:limit]
    return {
        "path": str(file_path),
        "ok": True,
        "truncated": len(content) > limit,
        "chars": len(truncated),
        "content": truncated,
    }


def list_large_files(min_size_mb: int = 100, root_dir: str | Path | None = None, max_results: int = 200) -> list[dict[str, str | float]]:
    """Return large files under the search root, sorted from largest to smallest."""
    root_path = Path(root_dir).expanduser().resolve() if root_dir else HOME_DIR
    threshold_bytes = min_size_mb * 1024 * 1024
    large_files: list[dict[str, str | float]] = []

    try:
        for current_root, dirnames, filenames in os.walk(root_path):
            dirnames[:] = [name for name in dirnames if name not in SKIP_DIR_NAMES and not name.startswith(".")]
            current_path = Path(current_root)
            for filename in filenames:
                file_path = current_path / filename
                try:
                    size_bytes = file_path.stat().st_size
                except (OSError, PermissionError):
                    continue
                if size_bytes >= threshold_bytes:
                    large_files.append(
                        {
                            "path": str(file_path),
                            "size_mb": round(size_bytes / (1024**2), 2),
                        }
                    )
    except (PermissionError, OSError):
        pass

    large_files.sort(key=lambda item: item["size_mb"], reverse=True)
    return large_files[:max_results]
