"""Integer settings: a typo or a zero in the environment must fall back, not hang or divide by zero."""

from __future__ import annotations

import logging

import pytest

from backend.config import _env_int

NAME = "LOREMIND_TEST_SETTING"


def test_unset_uses_default(monkeypatch):
    monkeypatch.delenv(NAME, raising=False)
    assert _env_int(NAME, 7) == 7


def test_valid_value_is_used(monkeypatch):
    monkeypatch.setenv(NAME, "12")
    assert _env_int(NAME, 7) == 12


@pytest.mark.parametrize("raw", ["0", "-3"])
def test_zero_or_negative_falls_back_with_a_warning(monkeypatch, caplog, raw):
    monkeypatch.setenv(NAME, raw)
    with caplog.at_level(logging.WARNING, logger="backend.config"):
        assert _env_int(NAME, 7) == 7
    assert NAME in caplog.text and "below 1" in caplog.text


@pytest.mark.parametrize("raw", ["abc", "1.5", ""])
def test_non_integer_falls_back_with_a_warning(monkeypatch, caplog, raw):
    monkeypatch.setenv(NAME, raw)
    with caplog.at_level(logging.WARNING, logger="backend.config"):
        assert _env_int(NAME, 7) == 7
    assert "not an integer" in caplog.text


def test_a_lower_minimum_can_be_allowed(monkeypatch):
    monkeypatch.setenv(NAME, "0")
    assert _env_int(NAME, 7, minimum=0) == 0
