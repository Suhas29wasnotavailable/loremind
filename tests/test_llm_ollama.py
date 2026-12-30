"""The Ollama path, the provider switch, health probes and the query pipeline.

Ollama is the local-development backend, so nothing in CI ever talks to one. httpx's MockTransport
stands in for it: each test hands the client a function from request to response.
"""

import asyncio
import json

import httpx
import pytest

from backend import config, llm
from backend.generation import rag_pipeline


@pytest.fixture
def ollama(monkeypatch):
    """Route llm's httpx clients through a handler the test supplies."""
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(config, "OLLAMA_HOST", "http://ollama.test/")
    monkeypatch.setattr(config, "OLLAMA_MODEL", "llama3")
    real_client = httpx.AsyncClient

    def install(handler):
        def client(*args, **kwargs):
            return real_client(*args, transport=httpx.MockTransport(handler), **kwargs)

        monkeypatch.setattr(llm.httpx, "AsyncClient", client)

    return install


def ndjson(*events) -> str:
    return "\n".join(e if isinstance(e, str) else json.dumps(e) for e in events)


def collect(prompt: str = "q") -> list[str]:
    async def run():
        return [t async for t in llm.stream_tokens(prompt)]

    return asyncio.run(run())


def chunk(text, done=False):
    return {"message": {"role": "assistant", "content": text}, "done": done}


def test_streams_tokens_and_sends_the_configured_request(ollama):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, text=ndjson(chunk("The "), chunk("Force"), chunk("", done=True)))

    ollama(handler)
    assert collect("who?") == ["The ", "Force"]
    assert seen["url"] == "http://ollama.test/api/chat", "trailing slash on the host must not double"
    assert seen["body"]["model"] == "llama3"
    assert seen["body"]["stream"] is True
    assert seen["body"]["messages"] == [{"role": "user", "content": "who?"}]


def test_blank_and_malformed_lines_are_skipped_and_done_stops_the_stream(ollama):
    body = ndjson(chunk("a"), "", "not json", chunk("b", done=True), chunk("after done"))
    ollama(lambda request: httpx.Response(200, text=body))
    assert collect() == ["a", "b"]


def test_an_error_event_raises(ollama):
    ollama(lambda request: httpx.Response(200, text=ndjson(chunk("a"), {"error": "model not found"})))
    with pytest.raises(llm.LLMError, match="model not found"):
        collect()


def test_a_non_200_status_raises_with_the_body(ollama):
    ollama(lambda request: httpx.Response(500, text="out of memory"))
    with pytest.raises(llm.LLMError, match="500: out of memory"):
        collect()


def test_an_unreachable_host_raises_llm_error(ollama):
    def handler(request):
        raise httpx.ConnectError("connection refused", request=request)

    ollama(handler)
    with pytest.raises(llm.LLMError, match="cannot reach ollama"):
        collect()


def test_an_unknown_provider_is_rejected(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    with pytest.raises(llm.LLMError, match="unknown LOREMIND_LLM_PROVIDER 'openai'"):
        llm.stream_tokens("q")


# ------------------------------------------------------------------ health


def test_groq_health_reports_a_missing_key(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    assert asyncio.run(llm.health())["ok"] is False
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_faketestkey123456")
    assert asyncio.run(llm.health())["ok"] is True


@pytest.mark.parametrize(
    ("pulled", "ok"),
    [(["llama3:latest"], True), (["llama3"], True), (["mistral:7b"], False), ([], False)],
)
def test_ollama_health_checks_the_model_is_pulled(ollama, pulled, ok):
    ollama(lambda request: httpx.Response(200, json={"models": [{"name": n} for n in pulled]}))
    report = asyncio.run(llm.health())
    assert report["ok"] is ok
    assert (report["detail"] is None) is ok


def test_ollama_health_never_raises(ollama):
    def handler(request):
        raise httpx.ConnectError("connection refused", request=request)

    ollama(handler)
    report = asyncio.run(llm.health())
    assert report["ok"] is False and "connection refused" in report["detail"]


# ---------------------------------------------------------------- pipeline


def test_prompt_puts_fragments_first_and_the_question_last():
    prompt = rag_pipeline.build_prompt("Who trained Luke?", "Yoda trained Luke on Dagobah.")
    assert prompt.index("Yoda trained Luke") < prompt.index("INSTRUCTIONS") < prompt.index("Who trained Luke?")
    assert config.NO_CONTEXT_MESSAGE in prompt
    assert "{no_context}" not in prompt


class FakeRetriever:
    def __init__(self, result):
        self.result = result

    def retrieve(self, query):
        return self.result


def run_answer(monkeypatch, result):
    import backend.retrieval as retrieval

    monkeypatch.setattr(retrieval, "get_retriever", lambda: FakeRetriever(result))
    prompts = []
    monkeypatch.setattr(llm, "stream_tokens", lambda prompt: prompts.append(prompt) or "STREAM")
    return asyncio.run(rag_pipeline.answer("Who trained Luke?")), prompts


def test_an_ungrounded_query_returns_the_fallback_without_calling_the_model(monkeypatch):
    sources = [{"title": "Yoda"}]
    (stream, got_sources, fallback), prompts = run_answer(monkeypatch, ("ctx", sources, False))
    assert stream is None and fallback == config.NO_CONTEXT_MESSAGE and got_sources == sources
    assert prompts == [], "no generation call may be made for an ungrounded query"


def test_empty_context_is_treated_as_ungrounded(monkeypatch):
    (stream, _, fallback), prompts = run_answer(monkeypatch, ("", [], True))
    assert stream is None and fallback == config.NO_CONTEXT_MESSAGE and prompts == []


def test_a_grounded_query_streams_from_the_built_prompt(monkeypatch):
    (stream, _, fallback), prompts = run_answer(monkeypatch, ("Yoda trained Luke.", [], True))
    assert stream == "STREAM" and fallback is None
    assert prompts == [rag_pipeline.build_prompt("Who trained Luke?", "Yoda trained Luke.")]
