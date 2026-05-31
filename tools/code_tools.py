from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, asdict
from pathlib import Path

from config import SETTINGS
from tools.filesystem_tools import HOME_DIR, SKIP_DIR_NAMES, read_file

CODE_EXTENSIONS = {".py", ".java"}
PROJECT_MARKERS = {
    "pyproject.toml",
    "requirements.txt",
    "setup.py",
    "setup.cfg",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "settings.gradle",
    "settings.gradle.kts",
}
SUSPICIOUS_FILE_NAMES = ("temp", "tmp", "backup", "old", "unused", "copy", "archive")


@dataclass(frozen=True)
class CodeFinding:
    path: str
    language: str
    line_count: int
    issue_count: int
    findings: list[str]


def discover_project_roots(root_dir: str | Path | None = None, max_results: int | None = None) -> list[str]:
    """Find project roots by looking for standard build files."""
    root_path = Path(root_dir).expanduser().resolve() if root_dir else HOME_DIR
    limit = max_results or SETTINGS.max_projects
    candidates: list[Path] = []

    try:
        for current_root, dirnames, filenames in os.walk(root_path):
            dirnames[:] = [name for name in dirnames if name not in SKIP_DIR_NAMES and not name.startswith(".")]
            if any(marker in filenames for marker in PROJECT_MARKERS):
                candidates.append(Path(current_root))
                if len(candidates) >= limit * 4:
                    break
    except (PermissionError, OSError):
        pass

    candidates = _deduplicate_project_roots(candidates)
    return [str(path) for path in candidates[:limit]]


def collect_code_files(project_root: str | Path, max_files: int = 10) -> list[str]:
    """Collect the first relevant Python and Java source files in a project."""
    project_path = Path(project_root).expanduser().resolve()
    files: list[str] = []

    try:
        for current_root, dirnames, filenames in os.walk(project_path):
            dirnames[:] = [name for name in dirnames if name not in SKIP_DIR_NAMES and not name.startswith(".")]
            current_path = Path(current_root)
            for filename in filenames:
                if Path(filename).suffix.lower() not in CODE_EXTENSIONS:
                    continue
                files.append(str(current_path / filename))
                if len(files) >= max_files:
                    return files
    except (PermissionError, OSError):
        return files

    return files


def analyze_code_file(path: str | Path) -> dict[str, object]:
    """Analyze a Python or Java source file for common performance issues."""
    file_path = Path(path).expanduser()
    content = _read_full_text(file_path)
    if content is None:
        return {
            "path": str(path),
            "language": _detect_language(path),
            "line_count": 0,
            "issue_count": 0,
            "findings": ["File could not be read for analysis."],
        }

    language = _detect_language(path)
    findings = _analyze_code_text(content, language)
    line_count = content.count("\n") + 1 if content else 0
    return asdict(CodeFinding(path=str(path), language=language, line_count=line_count, issue_count=len(findings), findings=findings))


def analyze_project_structure(project_root: str | Path) -> dict[str, object]:
    """Summarize structural hotspots in a project tree."""
    project_path = Path(project_root).expanduser().resolve()
    directory_counts: dict[str, int] = {}
    file_count = 0
    depth_histogram: dict[int, int] = {}
    suspicious_files: list[str] = []

    try:
        for current_root, dirnames, filenames in os.walk(project_path):
            dirnames[:] = [name for name in dirnames if name not in SKIP_DIR_NAMES and not name.startswith(".")]
            current_path = Path(current_root)
            depth = len(current_path.relative_to(project_path).parts)
            depth_histogram[depth] = depth_histogram.get(depth, 0) + len(filenames)
            directory_counts[str(current_path)] = len(filenames)
            file_count += len(filenames)

            for filename in filenames:
                lower_name = filename.lower()
                if any(token in lower_name for token in SUSPICIOUS_FILE_NAMES):
                    suspicious_files.append(str(current_path / filename))
    except (PermissionError, OSError):
        pass

    hotspot_dirs = [path for path, count in sorted(directory_counts.items(), key=lambda item: item[1], reverse=True) if count >= 25][:10]
    deep_layers = [depth for depth, count in depth_histogram.items() if depth >= 6 and count >= 10]

    findings: list[str] = []
    if hotspot_dirs:
        findings.append(f"Directories with many files: {', '.join(hotspot_dirs[:3])}")
    if deep_layers:
        findings.append("Deep directory nesting may be slowing navigation and maintenance.")
    if suspicious_files:
        findings.append(f"Possible unused or stale files: {', '.join(suspicious_files[:5])}")

    return {
        "path": str(project_path),
        "file_count": file_count,
        "hotspot_dirs": hotspot_dirs,
        "findings": findings,
    }


def _deduplicate_project_roots(candidates: list[Path]) -> list[Path]:
    ordered = sorted(set(candidates), key=lambda item: (len(item.parts), str(item)))
    selected: list[Path] = []
    for candidate in ordered:
        if any(existing in candidate.parents for existing in selected):
            continue
        selected.append(candidate)
    return selected


def _detect_language(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == ".py":
        return "python"
    if suffix == ".java":
        return "java"
    return "unknown"


def _analyze_code_text(content: str, language: str) -> list[str]:
    findings: list[str] = []
    line_count = content.count("\n") + 1 if content else 0

    if line_count > 300:
        findings.append("Large source file; consider splitting responsibilities into smaller units.")

    if language == "python":
        findings.extend(_analyze_python(content))
    elif language == "java":
        findings.extend(_analyze_java(content))
    else:
        findings.append("Unsupported file type for code performance analysis.")

    return findings[:12]


def _analyze_python(content: str) -> list[str]:
    findings: list[str] = []
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return ["Python file could not be parsed cleanly; inspect for syntax issues or partial code." ]

    loop_nodes = [node for node in ast.walk(tree) if isinstance(node, (ast.For, ast.While))]
    if len(loop_nodes) >= 2:
        findings.append("Multiple loops detected; review for nested or repeated iterations over the same data.")

    nested_loops = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.While)):
            if any(isinstance(child, (ast.For, ast.While)) for child in ast.walk(node) if child is not node):
                nested_loops += 1
    if nested_loops:
        findings.append("Nested loops detected; this can create O(n^2) or worse behavior on large inputs.")

    if "readlines(" in content or "list(" in content and ".read(" in content:
        findings.append("Possible full-file loading pattern; stream data instead of materializing large files.")

    if "append(" in content and len(loop_nodes) >= 1:
        findings.append("List accumulation inside loops may increase memory usage; validate whether streaming is possible.")

    if "pandas" in content.lower() and "apply(" in content:
        findings.append("Pandas apply usage can become expensive on large datasets; consider vectorized operations.")

    return findings


def _analyze_java(content: str) -> list[str]:
    findings: list[str] = []
    loop_matches = re.findall(r"\b(for|while)\s*\(", content)
    if len(loop_matches) >= 2:
        findings.append("Multiple Java loops detected; inspect for nested iteration over large collections.")

    if re.search(r"stream\(\)\.collect\(Collectors\.toList\(\)\)", content):
        findings.append("Stream collection into a list may allocate heavily on large inputs.")

    if "Files.readAllLines" in content or "readAllBytes" in content:
        findings.append("Whole-file read API detected; stream the content if the file can be large.")

    if re.search(r"new\s+(ArrayList|HashMap|HashSet|byte\[)", content):
        findings.append("Heap-heavy collection or array allocation detected; validate size bounds and reuse opportunities.")

    if "StringBuilder" in content and len(loop_matches) >= 1:
        findings.append("String building inside loops may be expensive if buffers grow repeatedly.")

    return findings


def _read_full_text(file_path: Path) -> str | None:
    try:
        return file_path.read_text(encoding="utf-8", errors="ignore")
    except (OSError, UnicodeError):
        return None
