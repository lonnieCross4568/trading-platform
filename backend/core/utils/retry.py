"""
Retry utilities — exponential backoff, circuit breaker.
Used throughout the platform for resilient WebSocket connections and API calls.
"""
from __future__ import annotations

import asyncio
import logging
import time
from enum import Enum
from functools import wraps
from typing import Any, Callable, TypeVar

logger = logging.getLogger(__name__)
F = TypeVar("F", bound=Callable[..., Any])


async def exponential_backoff_retry(
    coro,
    *,
    max_retries: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    backoff_factor: float = 2.0,
    exceptions: tuple = (Exception,),
    on_retry: Callable[[int, Exception], None] | None = None,
):
    """
    Retry a coroutine with exponential backoff.
    """
    for attempt in range(max_retries + 1):
        try:
            return await coro()
        except exceptions as exc:
            if attempt == max_retries:
                raise
            delay = min(base_delay * (backoff_factor ** attempt), max_delay)
            if on_retry:
                on_retry(attempt + 1, exc)
            logger.warning("Attempt %d failed (%s), retrying in %.1fs", attempt + 1, exc, delay)
            await asyncio.sleep(delay)


class CircuitState(Enum):
    CLOSED = "closed"     # Normal operation
    OPEN = "open"         # Failing — blocking calls
    HALF_OPEN = "half_open"  # Testing recovery


class CircuitBreaker:
    """
    Circuit breaker for external service calls (WebSocket connections, API calls).
    Prevents cascading failures when an upstream service is degraded.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        name: str = "default",
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time: float = 0

    @property
    def state(self) -> CircuitState:
        if self._state == CircuitState.OPEN:
            if time.monotonic() - self._last_failure_time > self.recovery_timeout:
                self._state = CircuitState.HALF_OPEN
                logger.info("Circuit breaker '%s' entering HALF_OPEN state", self.name)
        return self._state

    def call_allowed(self) -> bool:
        return self.state in (CircuitState.CLOSED, CircuitState.HALF_OPEN)

    def record_success(self) -> None:
        if self._state == CircuitState.HALF_OPEN:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            logger.info("Circuit breaker '%s' recovered — CLOSED", self.name)

    def record_failure(self) -> None:
        self._failure_count += 1
        self._last_failure_time = time.monotonic()
        if self._failure_count >= self.failure_threshold:
            self._state = CircuitState.OPEN
            logger.warning(
                "Circuit breaker '%s' OPENED after %d failures",
                self.name,
                self._failure_count,
            )
