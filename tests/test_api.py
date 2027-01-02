"""HTTP layer: validation, SSE framing, rate limiting and proxy-header handling.

The RAG pipeline is replaced with a stub, and TestClient is used without a context manager so
the lifespan hook (which loads the models) never runs.
"""

import json

import pytest
from fastapi.testclient import TestClient

from backend import config, llm
from backend.api import main
from backend.ratelimit import RateLimiter


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "_limiter", RateLimiter(per_minute=60, burst=100))
    monkeypatch.setattr(config, "TRUST_PROXY_HEADERS", False)
    return TestClient(main.app)


def stub_answer(monkeypatch, tokens=None, fallback=None, fail_with=None):
    sources = [{"section": "YODA", "text": "[YODA] ...", "score": 5.0}]

    async def stream():
        for token in tokens or []:
            yield token
        if fail_with:
            raise fail_with

    async def answer(query):
        if fallback is not None:
            return None, [], fallback
        return stream(), sources, None

    monkeypatch.setattr(main, "answer", answer)
    return sources


def events(response) -> list[tuple[str, object]]:
    out = []
    for frame in response.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in frame.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_grounded_answer_streams_sources_tokens_done(client, monkeypatch):
    sources = stub_answer(monkeypatch, tokens=["Do or ", "do not.\n", "There is no try."])
    response = client.post("/query", json={"query": "What did Yoda say?"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert events(response) == [
        ("sources", sources),
        ("token", "Do or "),
        ("token", "do not.\n"),
        ("token", "There is no try."),
        ("done", {"grounded": True}),
    ]


def test_ungrounded_question_returns_the_fallback(client, monkeypatch):
    stub_answer(monkeypatch, fallback=config.NO_CONTEXT_MESSAGE)
    response = client.post("/query", json={"query": "Who is Jyn Erso?"})
    assert events(response) == [
        ("sources", []),
        ("token", config.NO_CONTEXT_MESSAGE),
        ("done", {"grounded": False}),
    ]


def test_provider_failure_becomes_an_error_event(client, monkeypatch):
    stub_answer(monkeypatch, tokens=["partial"], fail_with=llm.LLMError("groq returned 503"))
    names = [name for name, _ in events(client.post("/query", json={"query": "Yoda?"}))]
    assert names == ["sources", "token", "error", "done"]


def test_unexpected_failure_does_not_leak_a_traceback(client, monkeypatch):
    stub_answer(monkeypatch, fail_with=ValueError("secret internals"))
    response = client.post("/query", json={"query": "Yoda?"})
    assert "secret internals" not in response.text
    assert events(response)[-1] == ("done", {"grounded": False})


@pytest.mark.parametrize(
    "body",
    [
        {"query": ""},
        {"query": "   \n\t "},
        {"query": "x" * (config.MAX_QUERY_CHARS + 1)},
        {"query": "Yoda?", "extra": 1},
        {},
    ],
)
def test_invalid_queries_are_rejected(client, monkeypatch, body):
    stub_answer(monkeypatch, tokens=["unused"])
    assert client.post("/query", json=body).status_code == 422


def test_whitespace_in_query_is_normalised(client, monkeypatch):
    seen = []

    async def answer(query):
        seen.append(query)
        return None, [], "fallback"

    monkeypatch.setattr(main, "answer", answer)
    client.post("/query", json={"query": "  Who   is\nYoda? "})
    assert seen == ["Who is Yoda?"]


def test_oversized_body_is_refused_before_parsing(client):
    response = client.post(
        "/query",
        content=b"{}",
        headers={"content-type": "application/json", "content-length": str(10**7)},
    )
    assert response.status_code == 413


def test_oversized_chunked_body_is_refused_without_reading_it_all(client):
    # A chunked upload has no Content-Length, so checking the header alone let it through.
    response = client.post("/query", content=iter([b"x" * 1024] * 1000),
                           headers={"content-type": "application/json"})
    assert response.status_code == 413


def test_body_limit_stops_reading_a_chunked_body_at_the_limit():
    import asyncio

    received, sent, app_called = [], [], []

    async def receive():
        received.append(1)
        return {"type": "http.request", "body": b"x" * 1024, "more_body": True}

    async def send(message):
        sent.append(message)

    async def app(scope, receive, send):
        app_called.append(1)

    scope = {"type": "http", "method": "POST", "path": "/query", "headers": []}
    asyncio.run(main.BodyLimitMiddleware(app)(scope, receive, send))
    assert sent[0]["status"] == 413
    assert not app_called
    assert len(received) <= main._MAX_BODY_BYTES // 1024 + 1


def test_a_small_chunked_body_still_reaches_the_app(client, monkeypatch):
    seen = []

    async def answer(query):
        seen.append(query)
        return None, [], "fallback"

    monkeypatch.setattr(main, "answer", answer)
    response = client.post("/query", content=iter([b'{"query": "Who is ', b'Yoda?"}']),
                           headers={"content-type": "application/json"})
    assert response.status_code == 200
    assert seen == ["Who is Yoda?"]


def test_rate_limit_returns_429_with_retry_after(client, monkeypatch):
    stub_answer(monkeypatch, fallback="no")
    monkeypatch.setattr(main, "_limiter", RateLimiter(per_minute=6, burst=2))
    codes = [client.post("/query", json={"query": "Yoda?"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert int(client.post("/query", json={"query": "Yoda?"}).headers["retry-after"]) >= 1


def test_api_info(client):
    body = client.get("/api").json()
    assert body["max_query_chars"] == config.MAX_QUERY_CHARS


# ---------------------------------------------------------------- client identity


def whoami(client, **headers):
    return client.get("/whoami", headers=headers).json()


def test_proxy_headers_are_ignored_unless_trusted(client):
    body = whoami(client, **{"x-forwarded-for": "6.6.6.6", "cf-connecting-ip": "7.7.7.7"})
    assert body["source"] == "peer"
    assert body["client"] not in {"6.6.6.6", "7.7.7.7"}


@pytest.fixture
def behind_proxy(client, monkeypatch):
    monkeypatch.setattr(config, "TRUST_PROXY_HEADERS", True)
    monkeypatch.setattr(config, "CLIENT_IP_HEADER", "cf-connecting-ip")
    monkeypatch.setattr(config, "TRUSTED_PROXY_HOPS", 1)
    return client


def test_vouched_header_wins(behind_proxy):
    body = whoami(behind_proxy, **{"cf-connecting-ip": "7.7.7.7", "x-forwarded-for": "6.6.6.6"})
    assert (body["client"], body["source"]) == ("7.7.7.7", "cf-connecting-ip")


def test_forwarded_for_is_read_from_the_right(behind_proxy):
    # The client controls the left of the list; a spoofed entry there must not be trusted.
    body = whoami(behind_proxy, **{"x-forwarded-for": "1.1.1.1, 2.2.2.2, 3.3.3.3"})
    assert (body["client"], body["source"]) == ("3.3.3.3", "xff[-1]")


def test_forwarded_for_respects_hop_count(behind_proxy, monkeypatch):
    monkeypatch.setattr(config, "TRUSTED_PROXY_HOPS", 2)
    body = whoami(behind_proxy, **{"x-forwarded-for": "1.1.1.1, 2.2.2.2, 3.3.3.3"})
    assert (body["client"], body["source"]) == ("2.2.2.2", "xff[-2]")


def test_short_chain_never_falls_back_to_the_left(behind_proxy, monkeypatch):
    monkeypatch.setattr(config, "TRUSTED_PROXY_HOPS", 5)
    body = whoami(behind_proxy, **{"x-forwarded-for": "1.1.1.1, 2.2.2.2"})
    assert body["client"] == "2.2.2.2"


@pytest.mark.parametrize("client_ip,key", [
    ("7.7.7.7", "7.7.7.7"),
    ("2001:db8:1:2:aaaa::1", "2001:db8:1:2::/64"),
    ("2001:db8:1:2:ffff:ffff:ffff:ffff", "2001:db8:1:2::/64"),
    ("::ffff:7.7.7.7", "7.7.7.7"),
    ("unknown", "unknown"),
])
def test_rate_limit_key(client_ip, key):
    assert main._rate_key(client_ip) == key


def test_rotating_ipv6_addresses_in_one_network_cannot_bypass_the_limiter(behind_proxy, monkeypatch):
    stub_answer(monkeypatch, fallback="no")
    monkeypatch.setattr(main, "_limiter", RateLimiter(per_minute=6, burst=2))
    codes = [
        behind_proxy.post("/query", json={"query": "Who is Yoda?"},
                          headers={"cf-connecting-ip": f"2001:db8:1:2::{i:x}"}).status_code
        for i in range(1, 6)
    ]
    assert codes[:2] == [200, 200]
    assert set(codes[2:]) == {429}
    other = behind_proxy.post("/query", json={"query": "Who is Yoda?"},
                              headers={"cf-connecting-ip": "2001:db8:9:9::1"})
    assert other.status_code == 200, "a different /64 is a different client"


def test_rotating_spoofed_header_cannot_bypass_the_limiter(behind_proxy, monkeypatch):
    stub_answer(monkeypatch, fallback="no")
    monkeypatch.setattr(main, "_limiter", RateLimiter(per_minute=6, burst=2))
    codes = [
        behind_proxy.post(
            "/query",
            json={"query": "Yoda?"},
            headers={"x-forwarded-for": f"9.9.9.{i}, 10.0.0.1"},
        ).status_code
        for i in range(4)
    ]
    assert codes.count(429) == 2
