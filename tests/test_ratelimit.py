"""Token-bucket rate limiter, driven by a fake clock."""

import pytest

from backend import ratelimit
from backend.ratelimit import RateLimiter


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(ratelimit.time, "monotonic", lambda: now[0])
    return now


def test_allows_burst_then_refuses(clock):
    limiter = RateLimiter(per_minute=12, burst=3)
    assert [limiter.check("a")[0] for _ in range(3)] == [True, True, True]
    allowed, retry_after = limiter.check("a")
    assert not allowed
    assert retry_after == pytest.approx(5.0)  # 12/min refills one token every 5s


def test_refills_over_time(clock):
    limiter = RateLimiter(per_minute=60, burst=1)
    assert limiter.check("a")[0]
    assert not limiter.check("a")[0]
    clock[0] += 1.0
    assert limiter.check("a") == (True, 0.0)


def test_refill_is_capped_at_burst(clock):
    limiter = RateLimiter(per_minute=60, burst=2)
    clock[0] += 3600
    assert [limiter.check("a")[0] for _ in range(3)] == [True, True, False]


def test_clients_are_independent(clock):
    limiter = RateLimiter(per_minute=1, burst=1)
    assert limiter.check("a")[0]
    assert not limiter.check("a")[0]
    assert limiter.check("b")[0]


def test_retry_after_is_at_least_one_second(clock):
    limiter = RateLimiter(per_minute=6000, burst=1)
    limiter.check("a")
    allowed, retry_after = limiter.check("a")
    assert not allowed and retry_after == 1.0


def test_client_table_is_bounded_lru(clock):
    limiter = RateLimiter(per_minute=1, burst=1, max_clients=3)
    for client in "abcd":
        limiter.check(client)
    assert list(limiter._buckets) == ["b", "c", "d"]
    # "a" was evicted, so it gets a fresh bucket rather than staying throttled.
    assert limiter.check("a")[0]
