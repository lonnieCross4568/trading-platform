"""Correlation ID middleware for FastAPI services."""
from __future__ import annotations

import logging
import time

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from core.correlation import (
    correlation_header_name,
    extract_correlation_id,
    reset_correlation_id,
    set_correlation_id,
)

logger = logging.getLogger(__name__)


class CorrelationIdMiddleware(BaseHTTPMiddleware):
    """Assign or propagate a correlation ID for each HTTP request."""

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)
        self.header_name = correlation_header_name()

    async def dispatch(self, request: Request, call_next) -> Response:
        correlation_id = extract_correlation_id(request.headers)
        token = set_correlation_id(correlation_id)
        request.state.correlation_id = correlation_id
        started = time.perf_counter()

        try:
            response = await call_next(request)
        except Exception:
            duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
            logger.exception(
                "HTTP request failed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "duration_ms": duration_ms,
                    "client_ip": request.client.host if request.client else None,
                    "user_agent": request.headers.get("user-agent"),
                },
            )
            reset_correlation_id(token)
            raise

        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
        response.headers[self.header_name] = correlation_id
        logger.info(
            "HTTP request completed",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
                "client_ip": request.client.host if request.client else None,
                "user_agent": request.headers.get("user-agent"),
            },
        )
        reset_correlation_id(token)
        return response
