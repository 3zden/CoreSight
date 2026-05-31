# Local System Performance Assistant

A fully local Python assistant that uses CrewAI and Ollama to analyze system health, filesystem structure, and source code performance.

## Features


## Requirements


## Install

```bash
pip install -e .
```

## Run

```bash
python main.py
```

Optional search and scan controls:


Interactive helper commands:
- `check_model [MODEL]`: verify the configured Ollama model (optionally pass a model identifier)
- `list_models [BASE_URL]`: request available models from the Ollama API (optionally pass a different base URL)

If `check_model` reports the model is not found, either:
- Run `ollama list` (if you have the Ollama CLI) to see installed models and use that identifier.
- Pull/install the desired model into your local Ollama (e.g. `ollama pull <model-identifier>`), or set the `OLLAMA_MODEL` environment variable to a model that exists on your server.
python main.py --no-llm
```

## Notes

- The assistant does not delete or modify files.
- All analysis is local and offline.
- If Ollama is unavailable, the CLI falls back to a deterministic local report.
