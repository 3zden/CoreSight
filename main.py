from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agents import create_system_performance_analyst
from config import SETTINGS, build_llm
from tools import (
    analyze_code_file,
    analyze_project_structure,
    collect_code_files,
    discover_project_roots,
    get_system_stats,
    list_large_files,
    read_file,
    search_files,
)

REPORT_SECTIONS = [
    "System Overview",
    "File System Analysis",
    "Code Analysis",
    "Performance Issues Found",
    "Recommended Fixes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local system and code performance assistant.")
    parser.add_argument("--root", default=str(Path.home()), help="Root directory to inspect.")
    parser.add_argument("--search", default="", help="Optional filesystem search query.")
    parser.add_argument(
        "--min-size-mb",
        type=int,
        default=SETTINGS.large_file_threshold_mb,
        help="Minimum file size in MB when listing large files.",
    )
    parser.add_argument(
        "--max-projects",
        type=int,
        default=SETTINGS.max_projects,
        help="Maximum project roots to inspect.",
    )
    parser.add_argument(
        "--max-code-files-per-project",
        type=int,
        default=SETTINGS.max_code_files_per_project,
        help="Maximum Python/Java files to inspect per project.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip CrewAI synthesis and print a deterministic local report.",
    )
    return parser.parse_args()


def gather_evidence(root_dir: Path, search_query: str, min_size_mb: int, max_projects: int, max_code_files: int) -> dict[str, Any]:
    system_stats = get_system_stats()
    project_roots = discover_project_roots(root_dir, max_results=max_projects)
    if not project_roots and root_dir.exists():
        project_roots = [str(root_dir.resolve())]

    search_results = search_files(search_query, root_dir=root_dir) if search_query.strip() else []
    large_files = list_large_files(min_size_mb=min_size_mb, root_dir=root_dir)

    project_summaries: list[dict[str, Any]] = []
    code_samples: list[dict[str, Any]] = []
    code_analyses: list[dict[str, Any]] = []

    for project_root in project_roots[:max_projects]:
        project_summary = analyze_project_structure(project_root)
        project_summaries.append(project_summary)

        for code_path in collect_code_files(project_root, max_files=max_code_files):
            analysis = analyze_code_file(code_path)
            code_analyses.append(analysis)

            file_info = read_file(code_path)
            code_samples.append(
                {
                    "path": code_path,
                    "language": analysis.get("language", "unknown"),
                    "findings": analysis.get("findings", []),
                    "snippet": str(file_info.get("content", ""))[:1500],
                }
            )

    return {
        "root_dir": str(root_dir),
        "system_stats": system_stats,
        "search_query": search_query,
        "search_results": search_results,
        "large_files": large_files,
        "project_roots": project_roots,
        "project_summaries": project_summaries,
        "code_samples": code_samples,
        "code_analyses": code_analyses,
    }


def build_analysis_prompt(evidence: dict[str, Any]) -> str:
    return (
        "You are analyzing a local machine and codebase.\n"
        "Do not suggest deleting files automatically. Do not claim certainty where evidence is partial.\n"
        "Work strictly offline and provide only an analysis and recommendations.\n\n"
        "Return a report with these exact sections:\n"
        "1. System Overview\n"
        "2. File System Analysis\n"
        "3. Code Analysis\n"
        "4. Performance Issues Found\n"
        "5. Recommended Fixes\n\n"
        f"Evidence JSON:\n{json.dumps(evidence, indent=2)}"
    )


def build_local_report(evidence: dict[str, Any]) -> str:
    system_stats = evidence["system_stats"]
    project_summaries = evidence.get("project_summaries", [])
    large_files = evidence.get("large_files", [])
    search_results = evidence.get("search_results", [])
    code_analyses = evidence.get("code_analyses", [])

    issue_lines: list[str] = []
    for analysis in code_analyses:
        for finding in analysis.get("findings", []):
            issue_lines.append(f"- {analysis['path']}: {finding}")
    if not issue_lines:
        issue_lines.append("- No strong code performance issues were detected in the sampled files.")

    report_lines = [
        "1. System Overview",
        f"- CPU usage: {system_stats['cpu_percent']}%",
        f"- Memory usage: {system_stats['memory_percent']}%",
        f"- Disk usage: {system_stats['disk_percent']}%",
        "",
        "2. File System Analysis",
    ]

    if search_results:
        report_lines.append(f"- Search query returned {len(search_results)} matching files or folders.")
    else:
        report_lines.append("- No search query was provided or no matches were found.")

    if project_summaries:
        for summary in project_summaries:
            report_lines.append(f"- Project: {summary['path']} ({summary['file_count']} files scanned)")
            for finding in summary.get("findings", []):
                report_lines.append(f"  - {finding}")
    else:
        report_lines.append("- No project roots were identified in the scanned area.")

    if large_files:
        report_lines.append("- Large files detected:")
        for entry in large_files[:10]:
            report_lines.append(f"  - {entry['path']} ({entry['size_mb']} MB)")
    else:
        report_lines.append("- No large files crossed the configured threshold.")

    report_lines.extend(
        [
            "",
            "3. Code Analysis",
        ]
    )
    if code_analyses:
        for analysis in code_analyses[:10]:
            report_lines.append(f"- {analysis['path']} [{analysis['language']}] -> {analysis['issue_count']} findings")
            for finding in analysis.get("findings", []):
                report_lines.append(f"  - {finding}")
    else:
        report_lines.append("- No Python or Java files were sampled.")

    report_lines.extend(
        [
            "",
            "4. Performance Issues Found",
            *issue_lines,
            "",
            "5. Recommended Fixes",
            "- Reduce nested loops and repeated passes over the same data.",
            "- Stream large files instead of reading them fully into memory.",
            "- Split oversized source files into smaller units with a single responsibility.",
            "- Review large archive, cache, and backup files for cleanup candidates.",
        ]
    )
    return "\n".join(report_lines)


def run_crewai_report(evidence: dict[str, Any]) -> str:
    try:
        from crewai import Crew, Process, Task
    except ImportError as exc:  # pragma: no cover - runtime dependency guard
        raise RuntimeError("CrewAI is not installed. Use --no-llm for a local-only report or install dependencies.") from exc

    llm = build_llm()
    agent = create_system_performance_analyst(llm=llm)
    task = Task(
        description=build_analysis_prompt(evidence),
        expected_output="A structured report with the five requested sections.",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
    result = crew.kickoff()
    return str(result).strip()


def main() -> None:
    args = parse_args()
    root_dir = Path(args.root).expanduser().resolve()
    evidence = gather_evidence(
        root_dir=root_dir,
        search_query=args.search,
        min_size_mb=args.min_size_mb,
        max_projects=args.max_projects,
        max_code_files=args.max_code_files_per_project,
    )

    try:
        report = build_local_report(evidence) if args.no_llm else run_crewai_report(evidence)
    except Exception as exc:
        report = build_local_report(evidence)
        report = f"Ollama/CrewAI synthesis unavailable: {exc}\n\n{report}"

    print(report)


if __name__ == "__main__":
    main()
