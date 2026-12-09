"""Shared fixtures. Everything here runs without models, a vector store or an API key."""

from __future__ import annotations

import socket
import threading
import time

import pytest
import uvicorn

from backend import config
from backend.grounding import load_vocabulary


@pytest.fixture(scope="session")
def vocab() -> frozenset[str]:
    return load_vocabulary(config.LORE_PATH)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def groq_mock_url() -> str:
    """Serve mock_groq.py on a free port for the session and return its /v1 base URL."""
    from mock_groq import app

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:
            pytest.fail("mock Groq server did not start")
        time.sleep(0.05)

    yield f"http://127.0.0.1:{port}/v1"

    server.should_exit = True
    thread.join(timeout=5)
