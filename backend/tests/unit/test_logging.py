"""Tests for structured logging and correlation helpers."""
from __future__ import annotations

import json
import logging

from core.correlation import reset_correlation_id, set_correlation_id
from core.logging import JsonLogFormatter


def test_json_formatter_includes_service_and_correlation_id():
    formatter = JsonLogFormatter("gateway")
    token = set_correlation_id("corr-123")
    try:
        record = logging.LogRecord(
            name="test.logger",
            level=logging.INFO,
            pathname=__file__,
            lineno=42,
            msg="hello %s",
            args=("world",),
            exc_info=None,
        )
        payload = json.loads(formatter.format(record))
    finally:
        reset_correlation_id(token)

    assert payload["message"] == "hello world"
    assert payload["service"] == "gateway"
    assert payload["correlation_id"] == "corr-123"
    assert payload["logger"] == "test.logger"
