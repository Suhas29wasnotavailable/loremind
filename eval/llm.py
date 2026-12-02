"""A deterministic, cached client for the local model the evaluation uses.

Every evaluation step that calls a language model goes through ``complete()``. Responses are cached
on disk keyed by (model, prompt, options), and the cache is committed, so:

* re-running an evaluation reproduces the published numbers exactly, with no model installed;
* changing a prompt changes its key, so a stale answer can never be read back for a new question.

Temperature is 0 throughout. That does not make an 8B model *right*, only repeatable.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

import httpx

CACHE_PATH = Path(__file__).resolve().parent / "cache" / "llm_cache.json"
MODEL = os.environ.get("LOREMIND_EVAL_MODEL", "llama3")
HOST = os.environ.get("LOREMIND_OLLAMA_HOST", "http://localhost:11434")

_lock = threading.Lock()
_cache: dict[str, str] | None = None


def _load() -> dict[str, str]:
    global _cache
    if _cache is None:
        _cache = json.loads(CACHE_PATH.read_text()) if CACHE_PATH.is_file() else {}
    return _cache


def _save() -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(_load(), indent=0, sort_keys=True, ensure_ascii=False))
    tmp.replace(CACHE_PATH)


def complete(prompt: str, *, max_tokens: int = 200, model: str = MODEL) -> str:
    """Greedy completion of ``prompt``, from the cache when it has been asked before."""
    options = {"temperature": 0, "num_predict": max_tokens, "seed": 0}
    key = hashlib.sha256(json.dumps([model, prompt, options]).encode()).hexdigest()
    with _lock:
        hit = _load().get(key)
    if hit is not None:
        return hit
    response = httpx.post(
        f"{HOST}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False, "options": options},
        timeout=300,
    )
    response.raise_for_status()
    text = response.json()["response"].strip()
    with _lock:
        _load()[key] = text
        _save()
    return text
