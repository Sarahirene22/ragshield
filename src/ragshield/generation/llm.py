"""LLM backends. Default: local Ollama (free, no API key). Optional: any
OpenAI-compatible API, with the key read from an environment variable
(never stored in the repo or config)."""
from __future__ import annotations

import os
from typing import Protocol

import requests


class LLMError(RuntimeError):
    """Raised for any backend problem, with a message the user can act on."""


class LLMBackend(Protocol):
    name: str

    def generate(self, system: str, user: str) -> str: ...


class OllamaBackend:
    def __init__(self, model: str, host: str = "http://localhost:11434",
                 temperature: float = 0.0, max_new_tokens: int = 300,
                 seed: int = 42, num_ctx: int = 4096, timeout: float = 300.0):
        self.model = model
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.seed = seed
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.name = f"ollama:{model}"

    def generate(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "options": {"temperature": self.temperature,
                        "num_predict": self.max_new_tokens,
                        "seed": self.seed, "num_ctx": self.num_ctx},
        }
        try:
            resp = requests.post(f"{self.host}/api/chat", json=payload,
                                 timeout=self.timeout)
        except requests.ConnectionError as e:
            raise LLMError(
                f"Cannot reach Ollama at {self.host}. Start the Ollama app "
                "(or run `ollama serve`) and try again.") from e
        except requests.Timeout as e:
            raise LLMError(f"Ollama timed out after {self.timeout:.0f}s.") from e
        if resp.status_code != 200:
            detail = _error_text(resp)
            if resp.status_code == 404:
                raise LLMError(f"Model '{self.model}' is not installed. "
                               f"Run: ollama pull {self.model}  ({detail})")
            raise LLMError(f"Ollama error {resp.status_code}: {detail}")
        try:
            return resp.json()["message"]["content"].strip()
        except (KeyError, ValueError) as e:
            raise LLMError("Unexpected response format from Ollama.") from e


class OpenAICompatBackend:
    """Optional external API (OpenAI-compatible /chat/completions)."""

    def __init__(self, model: str, base_url: str, api_key_env: str,
                 temperature: float = 0.0, max_new_tokens: int = 300,
                 seed: int = 42, timeout: float = 120.0):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.seed = seed
        self.timeout = timeout
        self.name = f"api:{model}"

    def generate(self, system: str, user: str) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise LLMError(f"Environment variable {self.api_key_env} is not set. "
                           "Set it in your terminal (do not put keys in files).")
        payload = {
            "model": self.model, "temperature": self.temperature,
            "max_tokens": self.max_new_tokens, "seed": self.seed,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }
        try:
            resp = requests.post(f"{self.base_url}/chat/completions", json=payload,
                                 headers={"Authorization": f"Bearer {key}"},
                                 timeout=self.timeout)
        except requests.RequestException as e:
            raise LLMError(f"API request failed: {type(e).__name__}") from e
        if resp.status_code != 200:
            raise LLMError(f"API error {resp.status_code}: {_error_text(resp)}")
        try:
            return resp.json()["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, ValueError) as e:
            raise LLMError("Unexpected response format from the API.") from e


def _error_text(resp) -> str:
    try:
        data = resp.json()
        err = data.get("error", data)
        return str(err.get("message", err) if isinstance(err, dict) else err)[:300]
    except ValueError:
        return resp.text[:300]


def build_llm(cfg: dict, model: str | None = None) -> LLMBackend:
    g = cfg["generation"]
    common = dict(temperature=g["temperature"], max_new_tokens=g["max_new_tokens"],
                  seed=cfg["seed"])
    backend = g["backend"]
    if backend == "ollama":
        o = g["ollama"]
        return OllamaBackend(model or o["model"], host=o["host"], **common)
    if backend == "api":
        a = g["api"]
        return OpenAICompatBackend(model or a["model"], a["base_url"],
                                   a["api_key_env"], **common)
    raise ValueError(f"Unknown generation backend: {backend!r} (use 'ollama' or 'api')")
