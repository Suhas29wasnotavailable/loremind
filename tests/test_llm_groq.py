"""The Groq generation path against mock_groq.py.

The deployed configuration uses Groq while local development uses Ollama, so a bug here would
otherwise surface only in production.
"""

import asyncio

import pytest

from backend import config, llm


@pytest.fixture
def groq(monkeypatch, groq_mock_url):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "GROQ_BASE_URL", groq_mock_url)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_faketestkey123456")
    monkeypatch.setattr(config, "GENERATION_TIMEOUT", 10.0)


def collect(prompt: str = "test") -> list[str]:
    async def run():
        return [token async for token in llm.stream_tokens(prompt)]

    return asyncio.run(run())


def test_streams_the_full_reply(groq):
    tokens = collect()
    text = "".join(tokens)
    assert len(tokens) > 10
    assert text.startswith("Darth Vader was once Anakin")
    assert "\n" in text, "newlines inside content must survive"


def test_skips_role_only_and_empty_chunks(groq):
    assert all(tokens for tokens in collect())


def test_rejects_an_invalid_key(groq, monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "bad")
    with pytest.raises(llm.LLMError, match="401"):
        collect()


def test_refuses_when_the_key_is_missing(groq, monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    with pytest.raises(llm.LLMError, match="GROQ_API_KEY"):
        collect()


def test_surfaces_an_unreachable_endpoint(groq, monkeypatch):
    monkeypatch.setattr(config, "GROQ_BASE_URL", "http://127.0.0.1:9/v1")
    with pytest.raises(llm.LLMError, match="cannot reach"):
        collect()


def test_unknown_provider_is_rejected(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    with pytest.raises(llm.LLMError, match="unknown LOREMIND_LLM_PROVIDER"):
        llm.stream_tokens("x")


def test_groq_health_reports_missing_key(groq, monkeypatch):
    assert asyncio.run(llm.health())["ok"] is True
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    assert asyncio.run(llm.health())["ok"] is False
