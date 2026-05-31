from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import shlex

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
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive REPL to issue analysis tasks on demand.",
    )
    return parser.parse_args()


def interactive_loop(root_dir: Path) -> None:
    """Simple interactive loop to accept user tasks and run safe analysis commands.

    Commands:
      - system: print system stats
      - search <query>: search files under the root
      - large [min_mb]: list large files
      - read <path>: show a truncated file preview
      - analyze project [path]: analyze a project root (defaults to discovered roots)
      - report [--llm]: build and show full structured report (uses --no-llm fallback if CrewAI/Ollama unavailable)
      - help: show this help
      - exit: quit
    """
    print("Entering interactive mode. Type 'help' for commands, 'exit' to quit.")
    while True:
        try:
            raw = input("laggy> ")
        except EOFError:
            print()
            break
        if not raw.strip():
            continue
        parts = shlex.split(raw)
        cmd = parts[0].lower()
        args = parts[1:]

        try:
            if cmd in ("q", "quit", "exit"):
                break
            if cmd == "help":
                print(interactive_loop.__doc__)
                continue
            if cmd == "system":
                print(json.dumps(get_system_stats(), indent=2))
                continue
            if cmd == "search":
                query = " ".join(args)
                results = search_files(query, root_dir=root_dir)
                print(f"Found {len(results)} results")
                for r in results[:20]:
                    print(r["path"])
                continue
            if cmd == "large":
                min_mb = int(args[0]) if args else SETTINGS.large_file_threshold_mb
                entries = list_large_files(min_size_mb=min_mb, root_dir=root_dir)
                for e in entries[:50]:
                    print(f"{e['size_mb']} MB\t{e['path']}")
                continue
            if cmd == "read":
                if not args:
                    print("Usage: read <path>")
                    continue
                info = read_file(args[0])
                if not info.get("ok"):
                    print(f"Error: {info.get('error')}")
                else:
                    print(info.get("content", "")[:2000])
                continue
            if cmd == "analyze":
                sub = args[0] if args else "project"
                if sub == "project":
                    target = args[1] if len(args) > 1 else None
                    roots = discover_project_roots(target or root_dir)
                    if not roots:
                        print("No project roots found.")
                        continue
                    for r in roots:
                        print(f"Project: {r}")
                        summary = analyze_project_structure(r)
                        print(json.dumps(summary, indent=2))
                        files = collect_code_files(r, max_files=SETTINGS.max_code_files_per_project)
                        for f in files:
                            analysis = analyze_code_file(f)
                            print(f"- {f}: {analysis.get('issue_count')} findings")
                else:
                    print("Unknown analyze target. Try: analyze project [path]")
                continue
            if cmd == "report":
                use_llm = "--llm" in args
                evidence = gather_evidence(root_dir, "", SETTINGS.large_file_threshold_mb, SETTINGS.max_projects, SETTINGS.max_code_files_per_project)
                try:
                    report = run_crewai_report(evidence) if use_llm else build_local_report(evidence)
                except Exception as exc:
                    report = f"LLM unavailable: {exc}\n\n" + build_local_report(evidence)
                print(report)
                continue
            if cmd == "check_model":
                from config import verify_ollama_model
                model_arg = args[0] if args else None
                ok, details = verify_ollama_model(model=model_arg)
                print("Ollama model available:" , ok)
                print(details)
                continue
            if cmd == "list_models":
                from config import get_ollama_models
                base_arg = args[0] if args else None
                ok, details = get_ollama_models(base_url=base_arg)
                if ok:
                    print("Available models:")
                    print(details)
                else:
                    print("Could not fetch models:", details)
                continue

            print(f"Unknown command: {cmd}. Type 'help' for commands.")
        except Exception as exc:
            print(f"Command failed: {exc}")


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
    if args.interactive:
        return interactive_loop(root_dir)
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
