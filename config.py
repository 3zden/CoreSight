from __future__ import annotations

import os
from dataclasses import dataclass
import json
from typing import Any, Tuple
import urllib

try:
    import httpx
except Exception:  # pragma: no cover - optional runtime optimization
    httpx = None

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


def verify_ollama_model(model: str | None = None, base_url: str | None = None, timeout: float = 3.0) -> Tuple[bool, Any]:
    """Quick check whether the local Ollama HTTP API responds and accepts the model.

    Returns (available: bool, details: dict|string).
    Tries GET /api/models first; falls back to a tiny POST /api/generate probe.
    """
    model = model or SETTINGS.ollama_model
    base = (base_url or SETTINGS.ollama_base_url).rstrip("/")
    # Try both v1 and legacy api paths
    models_endpoint_v1 = urllib.parse.urljoin(base + '/', 'v1/models')
    models_endpoint_api = urllib.parse.urljoin(base + '/', 'api/models')
    generate_endpoint_api = urllib.parse.urljoin(base + '/', 'api/generate')

    # Prefer httpx (installed with crewai). If not available, fall back to urllib.
    if httpx:
        try:
            with httpx.Client(timeout=timeout) as client:
                # Prefer v1 models list (newer Ollama API)
                r = client.get(models_endpoint_v1)
                if r.status_code == 200:
                    try:
                        j = r.json()
                        items = j.get('data') or []
                        flat = json.dumps(items).lower()
                        if model.lower() in flat:
                            return True, {"method": "v1/models", "response": j}
                    except Exception:
                        # fall through to try legacy endpoint
                        pass
                # Try legacy /api/models
                r = client.get(models_endpoint_api)
                if r.status_code == 200:
                    text = r.text.lower()
                    if model.lower() in text:
                        return True, {"method": "api/models", "response": r.json()}
                # Fallback to a tiny generate probe
                payload = {"model": model, "prompt": "ping", "max_tokens": 1}
                # Try newer v1 generate paths, then legacy api generate
                try:
                    r2 = client.post(urllib.parse.urljoin(base + '/', 'v1/generate'), json=payload, timeout=timeout)
                except Exception:
                    r2 = client.post(generate_endpoint_api, json=payload, timeout=timeout)
                if r2.status_code == 200:
                    try:
                        return True, r2.json()
                    except Exception:
                        return True, r2.text
                return False, {"status_code": r2.status_code, "text": r2.text}
        except Exception as exc:
            return False, str(exc)

    # Minimal urllib fallback
    # urllib fallback: try v1/models then api/models
    try:
        req = urllib.request.Request(models_endpoint_v1, method='GET')
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode('utf-8', errors='ignore')
            try:
                j = json.loads(body)
                items = j.get('data') or []
                if model.lower() in json.dumps(items).lower():
                    return True, {"method": "v1/models", "response": j}
            except Exception:
                if model.lower() in body.lower():
                    return True, {"method": "v1/models", "response": body}
    except Exception:
        pass

    try:
        req = urllib.request.Request(models_endpoint_api, method='GET')
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode('utf-8', errors='ignore')
            if model.lower() in body.lower():
                try:
                    return True, {"method": "api/models", "response": json.loads(body)}
                except Exception:
                    return True, {"method": "api/models", "response": body}
    except Exception:
        pass

    # Try POST generate via urllib (v1 then legacy)
    try:
        payload = json.dumps({"model": model, "prompt": "ping", "max_tokens": 1}).encode('utf-8')
        try:
            req = urllib.request.Request(urllib.parse.urljoin(base + '/', 'v1/generate'), data=payload, headers={"Content-Type": "application/json"}, method='POST')
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode('utf-8', errors='ignore')
                return True, body
        except Exception:
            req = urllib.request.Request(generate_endpoint_api, data=payload, headers={"Content-Type": "application/json"}, method='POST')
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode('utf-8', errors='ignore')
                return True, body
    except Exception as exc:
        return False, str(exc)


def get_ollama_models(base_url: str | None = None, timeout: float = 3.0) -> Tuple[bool, Any]:
    """Return the available Ollama models from the local API (or an error)."""
    base = (base_url or SETTINGS.ollama_base_url).rstrip("/")
    models_endpoint = urllib.parse.urljoin(base + '/', 'api/models')

    if httpx:
        try:
            with httpx.Client(timeout=timeout) as client:
                r = client.get(models_endpoint)
                if r.status_code == 200:
                    try:
                        return True, r.json()
                    except Exception:
                        return True, r.text
                return False, {"status_code": r.status_code, "text": r.text}
        except Exception as exc:
            return False, str(exc)

    try:
        req = urllib.request.Request(models_endpoint, method='GET')
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode('utf-8', errors='ignore')
            return True, body
    except Exception as exc:
        return False, str(exc)
