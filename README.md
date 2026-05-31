# Local System Performance Assistant

A fully local Python assistant that uses CrewAI and Ollama to analyze system health, filesystem structure, and source code performance.

## Features

- CPU, memory, and disk usage snapshot
- Recursive filesystem search under a chosen root
- Safe file reads with content truncation
- Large file discovery
- Python and Java performance heuristics
- CrewAI synthesis through a local Ollama model

## Requirements

- Python 3.10+
- Ollama running locally at `http://localhost:11434`
- A local model such as `ollama/llama3.1`

## Install

```bash
pip install -e .
```

## Run

```bash
python main.py
```

Optional search and scan controls:

```bash
python main.py --search crewai --min-size-mb 50 --root ~/Projects
python main.py --no-llm
```

## Notes

- The assistant does not delete or modify files.
- All analysis is local and offline.
- If Ollama is unavailable, the CLI falls back to a deterministic local report.
