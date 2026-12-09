"""Logging configuration shared by the API and the CLI entrypoints."""

import logging
import os

from backend.observability import JsonFormatter, RequestIdFilter

# These libraries log every HTTP request at INFO, which buries our own output
# behind dozens of huggingface.co cache probes on every start.
_NOISY = ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock", "sentence_transformers")


def setup_logging(level: int = logging.INFO) -> None:
    """Human-readable lines by default; one JSON object per line with LOREMIND_LOG_FORMAT=json."""
    handler = logging.StreamHandler()
    handler.addFilter(RequestIdFilter())
    if os.environ.get("LOREMIND_LOG_FORMAT", "text").strip().lower() == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)-7s %(name)s [%(request_id)s]: %(message)s", datefmt="%H:%M:%S"))

    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    for name in _NOISY:
        logging.getLogger(name).setLevel(logging.WARNING)
