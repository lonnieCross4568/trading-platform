"""Tests for exponential backoff retry and circuit breaker."""
from __future__ import annotations

import asyncio
import time
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from core.utils.retry import CircuitBreaker, CircuitState, exponential_backoff_retry


class TestExponentialBackoffRetry:
    @pytest.mark.asyncio
    async def test_succeeds_on_first_try(self):
        called = []

        async def ok():
            called.append(1)
            return "done"

        result = await exponential_backoff_retry(ok, max_retries=3)
        assert result == "done"
        assert len(called) == 1

    @pytest.mark.asyncio
    async def test_retries_on_failure_then_succeeds(self):
        attempts = []

        async def flaky():
            attempts.append(1)
            if len(attempts) < 3:
                raise ValueError("not yet")
            return "ok"

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await exponential_backoff_retry(flaky, max_retries=5, base_delay=0.001)
        assert result == "ok"
        assert len(attempts) == 3

    @pytest.mark.asyncio
    async def test_raises_after_max_retries(self):
        async def always_fails():
            raise RuntimeError("always")

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(RuntimeError, match="always"):
                await exponential_backoff_retry(always_fails, max_retries=2, base_delay=0.001)

    @pytest.mark.asyncio
    async def test_on_retry_callback_called(self):
        retries = []

        async def fail():
            raise ValueError("x")

        def on_retry(attempt, exc):
            retries.append(attempt)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(ValueError):
                await exponential_backoff_retry(
                    fail, max_retries=2, base_delay=0.001, on_retry=on_retry
                )
        assert retries == [1, 2]

    @pytest.mark.asyncio
    async def test_delay_capped_at_max(self):
        sleep_args = []

        async def fail():
            raise ValueError()

        async def mock_sleep(seconds):
            sleep_args.append(seconds)

        with patch("asyncio.sleep", side_effect=mock_sleep):
            with pytest.raises(ValueError):
                await exponential_backoff_retry(
                    fail,
                    max_retries=5,
                    base_delay=1.0,
                    max_delay=5.0,
                    backoff_factor=10.0,
                )
        # All delays should be capped at max_delay=5.0
        assert all(d <= 5.0 for d in sleep_args)

    @pytest.mark.asyncio
    async def test_only_catches_specified_exceptions(self):
        async def fail():
            raise KeyError("key_error")

        with pytest.raises(KeyError):
            await exponential_backoff_retry(
                fail, max_retries=3, base_delay=0.001,
                exceptions=(ValueError,)  # Only catch ValueError
            )


class TestCircuitBreaker:
    def test_initial_state_is_closed(self):
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=60.0)
        assert cb.state == CircuitState.CLOSED
        assert cb.call_allowed()

    def test_open_after_threshold_failures(self):
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=60.0)
        cb.record_failure()
        cb.record_failure()
        assert cb.state == CircuitState.CLOSED  # Not yet at threshold
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
        assert not cb.call_allowed()

    def test_transitions_to_half_open_after_timeout(self):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.01)
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
        time.sleep(0.02)  # Wait for recovery timeout
        assert cb.state == CircuitState.HALF_OPEN
        assert cb.call_allowed()

    def test_record_success_in_half_open_closes_circuit(self):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.01)
        cb.record_failure()
        time.sleep(0.02)
        assert cb.state == CircuitState.HALF_OPEN
        cb.record_success()
        assert cb.state == CircuitState.CLOSED
        assert cb._failure_count == 0

    def test_record_success_in_closed_is_noop(self):
        cb = CircuitBreaker(failure_threshold=3)
        cb.record_success()  # Should not raise or change state
        assert cb.state == CircuitState.CLOSED

    def test_call_allowed_open_returns_false(self):
        cb = CircuitBreaker(failure_threshold=1)
        cb.record_failure()
        assert not cb.call_allowed()

    def test_call_allowed_half_open_returns_true(self):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.01)
        cb.record_failure()
        time.sleep(0.02)
        assert cb.call_allowed()

    def test_name_attribute(self):
        cb = CircuitBreaker(name="alpaca-stream")
        assert cb.name == "alpaca-stream"
