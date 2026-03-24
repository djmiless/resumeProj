"""
Minimal Ollama client for local text generation.

This module only talks to a locally running Ollama server (no external APIs).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import requests


OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3"


@dataclass(frozen=True)
class OllamaUnavailableError(RuntimeError):
    """Raised when Ollama is not reachable on localhost."""

    message: str

    def __str__(self) -> str:  # pragma: no cover
        return self.message


def assert_ollama_reachable(timeout_s: float = 2.0) -> None:
    """
    Verify that Ollama is running locally and responding.

    This is intended to be called at the top of any file (or notebook cell)
    that will call generation, to fail fast with a clear message.
    """
    try:
        # /api/tags is a lightweight endpoint to confirm server is alive.
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=timeout_s)
        r.raise_for_status()
    except requests.exceptions.RequestException as e:
        raise OllamaUnavailableError(
            "Ollama is not reachable at http://localhost:11434.\n"
            "Start it first, then ensure you have the model pulled:\n"
            "  1) Install Ollama\n"
            "  2) Run: ollama serve\n"
            "  3) Run: ollama pull llama3\n"
            f"Original error: {e}"
        ) from e


def generate(prompt: str, model: str = DEFAULT_MODEL, timeout_s: float = 120.0) -> str:
    """
    Send a prompt to the local Ollama server and return the generated text.

    Uses /api/generate with stream=False for a single response payload.
    """
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data.get("response", "")
        return text.strip()
    except requests.exceptions.ConnectionError as e:
        raise OllamaUnavailableError(
            "Could not connect to Ollama at http://localhost:11434.\n"
            "Make sure Ollama is running locally (e.g., `ollama serve`).\n"
            f"Original error: {e}"
        ) from e
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Ollama request failed: {e}") from e
    except ValueError as e:
        # JSON decoding error
        raise RuntimeError(f"Unexpected non-JSON response from Ollama: {e}") from e

