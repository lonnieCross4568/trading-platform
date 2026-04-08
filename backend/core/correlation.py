"""Correlation ID context and header helpers."""
from __future__ import annotations

import re
from contextvars import ContextVar, Token
from typing import Mapping
from uuid import uuid4

from core.config import get_settings

_CORRELATION_ID = ContextVar[str | None]("correlation_id", default=None)
_VALID_CORRELATION_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_DEFAULT_HEADER_NAME = "X-Correlation-ID"


def correlation_header_name() -> str:
    settings = get_settings()
    configured = getattr(settings, "correlation_id_header_name", _DEFAULT_HEADER_NAME)
    value = str(configured).strip()
    return value or _DEFAULT_HEADER_NAME


def generate_correlation_id() -> str:
    return str(uuid4())


def normalize_correlation_id(value: str | None) -> str:
    if value is None:
        return generate_correlation_id()

    candidate = str(value).strip()
    if candidate and _VALID_CORRELATION_ID.fullmatch(candidate):
        return candidate
    return generate_correlation_id()


def get_correlation_id() -> str | None:
    return _CORRELATION_ID.get()


def set_correlation_id(value: str | None) -> Token:
    return _CORRELATION_ID.set(normalize_correlation_id(value))


def reset_correlation_id(token: Token) -> None:
    _CORRELATION_ID.reset(token)


def extract_correlation_id(headers: Mapping[str, str] | None = None) -> str:
    if headers:
        header_name = correlation_header_name()
        header_value = headers.get(header_name) or headers.get(header_name.lower())
        if header_value:
            return normalize_correlation_id(header_value)
    return normalize_correlation_id(get_correlation_id())


def correlation_headers(
    headers: Mapping[str, str] | None = None,
    *,
    correlation_id: str | None = None,
) -> dict[str, str]:
    merged = dict(headers or {})
    header_name = correlation_header_name()
    if header_name not in merged:
        current = normalize_correlation_id(correlation_id or get_correlation_id())
        merged[header_name] = current
    return merged
