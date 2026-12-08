"""Metrics and structured logging.

**Metrics** are Prometheus, served at ``/metrics``. Besides the usual request rate, latency and errors, they
track the things that go wrong *quietly* in a RAG service:

* ``loremind_queries_total{outcome}`` -- answered vs. refused vs. failed. A refusal rate that creeps up
  means the corpus, the index or the grounding gate changed; it never shows up as an error.
* ``loremind_rerank_best_score`` -- the distribution the grounding gate thresholds. Calibration put
  answerable questions at 2.5..9.7 and unanswerable ones at -6.7..-11.2; mass drifting into that gap is
  the early warning that ``GROUNDING_MIN_SCORE`` no longer separates them.
* ``loremind_time_to_first_token_seconds`` -- what a user perceives as latency on a streamed answer,
  which the request-duration histogram (measured to the last byte) hides.

The process runs a single worker (see README), so the default in-process registry is correct.

**Logs** are one JSON object per line when ``LOREMIND_LOG_FORMAT=json`` (the container default), with
the request id from ``X-Request-ID`` -- generated if the caller sent none -- on every line logged while
handling that request.
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
import time
import uuid

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, Info, generate_latest

request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

# ---------------------------------------------------------------- metrics

_LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)

HTTP_REQUESTS = Counter(
    "loremind_http_requests_total", "HTTP requests by route template and status.",
    ["method", "route", "status"],
)
HTTP_LATENCY = Histogram(
    "loremind_http_request_duration_seconds", "Time to the last byte of the response.",
    ["method", "route"], buckets=_LATENCY_BUCKETS,
)
QUERIES = Counter(
    "loremind_queries_total",
    "Queries by outcome: answered, refused, llm_error, error, rate_limited, cancelled.",
    ["outcome"],
)
REFUSALS = Counter(
    "loremind_refusals_total", "Why the grounding gate refused: score, entity or no_candidates.", ["reason"],
)
INFLIGHT = Gauge("loremind_inflight_queries", "Queries currently being answered.")
RETRIEVAL_LATENCY = Histogram(
    "loremind_retrieval_seconds", "Embedding, BM25, fusion and reranking for one query.",
    buckets=(0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4),
)
BEST_SCORE = Histogram(
    "loremind_rerank_best_score", "Best cross-encoder score per query; the grounding gate thresholds this.",
    buckets=(-12, -10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10),
)
TTFT = Histogram(
    "loremind_time_to_first_token_seconds", "Request start to the first generated token.",
    buckets=_LATENCY_BUCKETS,
)
GENERATION_LATENCY = Histogram(
    "loremind_generation_seconds", "First to last generated token.", buckets=_LATENCY_BUCKETS,
)
TOKENS = Counter("loremind_generated_chunks_total", "Streamed chunks received from the LLM provider.")
BUILD = Info("loremind_build", "Static configuration of this process.")


def render() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST


def route_template(scope: dict) -> str:
    """The matched route's path template, never the raw path, so label cardinality stays bounded."""
    route = scope.get("route")
    path = getattr(route, "path", None)
    if path is None:
        return "unmatched"
    if path == "" or getattr(route, "name", "") == "frontend":
        return "/static"
    return path


# ---------------------------------------------------------------- logging

_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def new_request_id(incoming: str | None) -> str:
    """Honour a caller's id if it is short and plain; otherwise mint one (it is echoed into logs)."""
    if incoming and _SAFE_ID.match(incoming):
        return incoming
    return uuid.uuid4().hex[:16]


_STD_ATTRS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """One JSON object per line. Fields passed via ``extra=`` are kept as top-level keys."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": request_id.get(),
        }
        for key, value in vars(record).items():
            if key not in _STD_ATTRS and not key.startswith("_"):
                entry[key] = value
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str, ensure_ascii=False)


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id.get()
        return True
