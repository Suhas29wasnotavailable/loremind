"""/metrics, request ids and structured logs."""

import json
import logging

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from backend import config, llm, observability as obs
from backend.api import main
from backend.ratelimit import RateLimiter


def sample(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "_limiter", RateLimiter(per_minute=60, burst=100))
    monkeypatch.setattr(config, "METRICS_ENABLED", True)
    monkeypatch.setattr(config, "METRICS_TOKEN", "")
    return TestClient(main.app)


def stub(monkeypatch, tokens=None, refuse=False, fail=None):
    async def stream():
        for t in tokens or []:
            yield t
        if fail:
            raise fail

    async def answer(query):
        return (None, [], "silent") if refuse else (stream(), [], None)

    monkeypatch.setattr(main, "answer", answer)


def test_metrics_endpoint_serves_prometheus_text(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    for name in ("loremind_http_requests_total", "loremind_queries_total", "loremind_rerank_best_score",
                 "loremind_time_to_first_token_seconds", "loremind_inflight_queries", "loremind_build_info"):
        assert name in response.text


def test_metrics_can_require_a_token(client, monkeypatch):
    monkeypatch.setattr(config, "METRICS_TOKEN", "s3cret")
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/metrics", headers={"authorization": "Bearer s3cret"}).status_code == 200


def test_metrics_can_be_disabled(client, monkeypatch):
    monkeypatch.setattr(config, "METRICS_ENABLED", False)
    assert client.get("/metrics").status_code == 404


@pytest.mark.parametrize(
    "kwargs, outcome",
    [
        ({"tokens": ["a", "b", "c"]}, "answered"),
        ({"refuse": True}, "refused"),
        ({"tokens": ["a"], "fail": llm.LLMError("503")}, "llm_error"),
        ({"fail": RuntimeError("boom")}, "error"),
    ],
)
def test_query_outcomes_are_counted(client, monkeypatch, kwargs, outcome):
    stub(monkeypatch, **kwargs)
    before = sample("loremind_queries_total", outcome=outcome)
    client.post("/query", json={"query": "Who is Yoda?"})
    assert sample("loremind_queries_total", outcome=outcome) == before + 1
    assert sample("loremind_inflight_queries") == 0


def test_streamed_answer_records_ttft_and_chunks(client, monkeypatch):
    stub(monkeypatch, tokens=["Do ", "or ", "do not."])
    ttft = sample("loremind_time_to_first_token_seconds_count")
    chunks = sample("loremind_generated_chunks_total")
    client.post("/query", json={"query": "Who is Yoda?"})
    assert sample("loremind_time_to_first_token_seconds_count") == ttft + 1
    assert sample("loremind_generated_chunks_total") == chunks + 3


def test_rate_limited_queries_are_counted(client, monkeypatch):
    stub(monkeypatch, refuse=True)
    monkeypatch.setattr(main, "_limiter", RateLimiter(per_minute=1, burst=1))
    before = sample("loremind_queries_total", outcome="rate_limited")
    client.post("/query", json={"query": "Yoda?"})
    client.post("/query", json={"query": "Yoda?"})
    assert sample("loremind_queries_total", outcome="rate_limited") == before + 1


def test_http_metrics_use_route_templates_and_statuses(client, monkeypatch):
    stub(monkeypatch, refuse=True)
    ok = sample("loremind_http_requests_total", method="POST", route="/query", status="200")
    bad = sample("loremind_http_requests_total", method="POST", route="/query", status="422")
    client.post("/query", json={"query": "Yoda?"})
    client.post("/query", json={"query": ""})
    assert sample("loremind_http_requests_total", method="POST", route="/query", status="200") == ok + 1
    assert sample("loremind_http_requests_total", method="POST", route="/query", status="422") == bad + 1


def test_oversized_bodies_are_still_counted(client):
    before = sample("loremind_http_requests_total", method="POST", route="unmatched", status="413")
    client.post("/query", content=b"{}", headers={"content-type": "application/json",
                                                  "content-length": str(10**7)})
    after = sum(sample("loremind_http_requests_total", method="POST", route=r, status="413")
                for r in ("unmatched", "/query"))
    assert after == before + 1


def test_unknown_paths_do_not_create_new_label_values(client):
    for i in range(3):
        client.get(f"/no-such-page-{i}")
    text = client.get("/metrics").text
    assert "no-such-page" not in text


def test_metrics_scrapes_are_not_counted(client):
    client.get("/metrics")
    assert 'route="/metrics"' not in client.get("/metrics").text


# ---------------------------------------------------------------- request ids and logs


def test_request_id_is_generated_and_returned(client):
    rid = client.get("/api").headers["x-request-id"]
    assert len(rid) == 16


def test_caller_request_id_is_honoured_only_if_plain(client):
    assert client.get("/api", headers={"x-request-id": "abc-123"}).headers["x-request-id"] == "abc-123"
    forged = client.get("/api", headers={"x-request-id": "x\" injected"}).headers["x-request-id"]
    assert forged != 'x" injected'


def test_json_formatter_emits_one_object_with_request_id_and_extras():
    token = obs.request_id.set("req-42")
    try:
        record = logging.LogRecord("loremind.api", logging.INFO, __file__, 1, "query %s", ("answered",), None)
        record.outcome = "answered"
        line = obs.JsonFormatter().format(record)
    finally:
        obs.request_id.reset(token)
    entry = json.loads(line)
    assert entry["msg"] == "query answered"
    assert entry["request_id"] == "req-42"
    assert entry["outcome"] == "answered"
    assert entry["level"] == "info" and entry["ts"].endswith("Z")


def test_json_formatter_includes_exceptions():
    try:
        raise ValueError("bad")
    except ValueError:
        import sys
        record = logging.LogRecord("x", logging.ERROR, __file__, 1, "failed", (), sys.exc_info())
    assert "ValueError: bad" in json.loads(obs.JsonFormatter().format(record))["exc"]


def test_every_log_line_during_a_request_carries_its_id(client, monkeypatch):
    """Including lines logged from inside the streamed body, after the headers have gone out."""
    stub(monkeypatch, refuse=True)
    seen = []

    class Capture(logging.Handler):
        def emit(self, record):
            seen.append((record.getMessage(), obs.request_id.get(), getattr(record, "outcome", None)))

    handler = Capture()
    logger = logging.getLogger("loremind.api")
    logger.addHandler(handler)
    try:
        client.post("/query", json={"query": "Yoda?"}, headers={"x-request-id": "trace-me"})
    finally:
        logger.removeHandler(handler)

    assert any(outcome == "refused" for _, _, outcome in seen), seen
    assert seen and all(rid == "trace-me" for _, rid, _ in seen), seen
    assert obs.request_id.get() == "-", "the id leaked out of the request"
