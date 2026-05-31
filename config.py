from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "ollama/llama3.1"
DEFAULT_CPU_SAMPLE_SECONDS = 0.5
DEFAULT_LARGE_FILE_THRESHOLD_MB = 100
DEFAULT_MAX_SEARCH_RESULTS = 200
DEFAULT_MAX_PROJECTS = 3
DEFAULT_MAX_CODE_FILES_PER_PROJECT = 6
DEFAULT_MAX_FILE_SNIPPET_CHARS = 4000


@dataclass(frozen=True)
class AppSettings:
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
    ollama_model: str = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    cpu_sample_seconds: float = float(os.getenv("CPU_SAMPLE_SECONDS", str(DEFAULT_CPU_SAMPLE_SECONDS)))
    large_file_threshold_mb: int = int(os.getenv("LARGE_FILE_THRESHOLD_MB", str(DEFAULT_LARGE_FILE_THRESHOLD_MB)))
    max_search_results: int = int(os.getenv("MAX_SEARCH_RESULTS", str(DEFAULT_MAX_SEARCH_RESULTS)))
    max_projects: int = int(os.getenv("MAX_PROJECTS", str(DEFAULT_MAX_PROJECTS)))
    max_code_files_per_project: int = int(
        os.getenv("MAX_CODE_FILES_PER_PROJECT", str(DEFAULT_MAX_CODE_FILES_PER_PROJECT))
    )
    max_file_snippet_chars: int = int(
        os.getenv("MAX_FILE_SNIPPET_CHARS", str(DEFAULT_MAX_FILE_SNIPPET_CHARS))
    )


SETTINGS = AppSettings()


def build_llm() -> LLM:
    """Create the local Ollama-backed LLM used by the CrewAI agent."""
    try:
        from crewai import LLM
    except ImportError as exc:  # pragma: no cover - runtime dependency guard
        raise RuntimeError("CrewAI is required for LLM synthesis. Install project dependencies first.") from exc

    return LLM(
        model=SETTINGS.ollama_model,
        base_url=SETTINGS.ollama_base_url,
        temperature=0.2,
    )
