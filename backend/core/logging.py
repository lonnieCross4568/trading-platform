"""Structured JSON logging setup shared by backend services."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

from core.config import get_settings
from core.correlation import get_correlation_id

try:
    from pythonjsonlogger import jsonlogger as _jsonlogger
except Exception:  # pragma: no cover - fallback covers environments without optional dependency
    _jsonlogger = None


class _CorrelationContextFilter(logging.Filter):
    def __init__(self, service_name: str) -> None:
        super().__init__()
        self.service_name = service_name

    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(record, "service", None):
            record.service = self.service_name
        if not getattr(record, "correlation_id", None):
            record.correlation_id = get_correlation_id()
        return True


class JsonLogFormatter(logging.Formatter):
    """Fallback JSON formatter when python-json-logger is unavailable."""

    def __init__(self, service_name: str) -> None:
        super().__init__()
        self.service_name = service_name

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "service": getattr(record, "service", self.service_name),
            "correlation_id": getattr(record, "correlation_id", get_correlation_id()),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        for key in (
            "method",
            "path",
            "status_code",
            "duration_ms",
            "client_ip",
            "user_agent",
        ):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


_CONFIGURED_SERVICE: str | None = None


def _build_formatter(service_name: str) -> logging.Formatter:
    if _jsonlogger is None:
        return JsonLogFormatter(service_name)

    formatter = _jsonlogger.JsonFormatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s %(service)s %(correlation_id)s "
        "%(module)s %(funcName)s %(lineno)d %(method)s %(path)s %(status_code)s %(duration_ms)s "
        "%(client_ip)s %(user_agent)s"
    )
    formatter.json_default = str
    return formatter


def configure_logging(service_name: str) -> None:
    global _CONFIGURED_SERVICE

    settings = get_settings()
    desired_level = str(getattr(settings, "log_level", "INFO")).upper()
    level = getattr(logging, desired_level, logging.INFO)

    root = logging.getLogger()
    root.setLevel(level)

    if _CONFIGURED_SERVICE == service_name and root.handlers:
        for handler in root.handlers:
            handler.setLevel(level)
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(_build_formatter(service_name))
    handler.addFilter(_CorrelationContextFilter(service_name))

    root.handlers = [handler]

    for logger_name in (
        "uvicorn",
        "uvicorn.error",
        "uvicorn.access",
        "fastapi",
        "sqlalchemy.engine",
    ):
        named = logging.getLogger(logger_name)
        named.handlers = [handler]
        named.setLevel(level)
        named.propagate = False
        named.filters = [f for f in named.filters if not isinstance(f, _CorrelationContextFilter)]
        named.addFilter(_CorrelationContextFilter(service_name))

    _CONFIGURED_SERVICE = service_name
