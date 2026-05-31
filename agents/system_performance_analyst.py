from __future__ import annotations

from config import build_llm


def create_system_performance_analyst(llm=None) -> Agent:
    """Build the CrewAI agent that performs local system and code performance analysis."""
    try:
        from crewai import Agent
    except ImportError as exc:  # pragma: no cover - runtime dependency guard
        raise RuntimeError("CrewAI is required for agent synthesis. Install project dependencies first.") from exc

    return Agent(
        role="System Performance Analyst",
        goal="Analyze system health, file structure, and code performance to identify actionable optimization opportunities.",
        backstory=(
            "You are a senior system engineer and software performance expert who works entirely offline. "
            "You focus on safe diagnostics, clear explanation, and practical optimization advice."
        ),
        llm=llm or build_llm(),
        allow_delegation=False,
        verbose=False,
    )
