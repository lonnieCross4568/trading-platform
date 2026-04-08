"""Tests for Celery-backed backtest queue helpers and fallbacks."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class TestBacktestRouterDispatch:
    def test_schedule_backtest_job_uses_celery_when_available(self):
        from services.gateway.routers import backtests

        background_tasks = MagicMock()
        with (
            patch.object(backtests.settings, "backtest_task_queue_enabled", True),
            patch(
                "services.gateway.routers.backtests._try_enqueue_backtest_job",
                return_value="celery-task-123",
            ),
        ):
            result = backtests._schedule_backtest_job(
                background_tasks,
                "job-1",
                "user-1",
            )

        assert result == {
            "dispatch_mode": "celery",
            "worker_task_id": "celery-task-123",
        }
        background_tasks.add_task.assert_not_called()

    def test_schedule_backtest_job_falls_back_to_background_tasks(self):
        from services.gateway.routers import backtests

        background_tasks = MagicMock()
        with patch.object(backtests.settings, "backtest_task_queue_enabled", False):
            result = backtests._schedule_backtest_job(
                background_tasks,
                "job-1",
                "user-1",
            )

        assert result == {
            "dispatch_mode": "fastapi_background",
            "worker_task_id": None,
        }
        background_tasks.add_task.assert_called_once()

    def test_try_enqueue_backtest_job_returns_none_when_dispatch_fails(self):
        from services.gateway.routers import backtests

        with (
            patch.object(backtests.settings, "backtest_task_queue_enabled", True),
            patch(
                "services.backtest.task_queue.enqueue_backtest_job",
                side_effect=RuntimeError("broker unavailable"),
            ),
        ):
            assert backtests._try_enqueue_backtest_job("job-1", "user-1") is None


class TestBacktestTaskQueue:
    def test_enqueue_backtest_job_returns_celery_task_id(self):
        from services.backtest import task_queue

        mock_async_result = MagicMock(id="task-xyz")
        mock_task = MagicMock()
        mock_task.apply_async.return_value = mock_async_result

        with patch.object(task_queue, "run_backtest_task", mock_task):
            task_id = task_queue.enqueue_backtest_job("job-1", "user-1")

        assert task_id == "task-xyz"
        mock_task.apply_async.assert_called_once()

    @pytest.mark.asyncio
    async def test_run_backtest_task_async_disposes_engine_before_and_after(self):
        from services.backtest import task_queue

        mock_engine = MagicMock()
        mock_engine.dispose = AsyncMock()

        with (
            patch("core.db.engine", mock_engine),
            patch(
                "services.gateway.routers.backtests._run_backtest_bg",
                new=AsyncMock(),
            ) as mock_runner,
        ):
            result = await task_queue._run_backtest_task_async("job-1", "user-1")

        assert result == {"job_id": "job-1", "dispatched_by": "celery"}
        assert mock_engine.dispose.await_count == 2
        mock_runner.assert_awaited_once_with("job-1", "user-1")


class TestAIBacktestWaitHelper:
    @staticmethod
    def _session_ctx():
        session = MagicMock()
        session.commit = AsyncMock()
        session.rollback = AsyncMock()
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=session)
        ctx.__aexit__ = AsyncMock(return_value=False)
        return ctx

    @pytest.mark.asyncio
    async def test_wait_for_backtest_job_terminal_returns_completed_job(self):
        import uuid

        from services.gateway.routers import ai as ai_router

        running = MagicMock(status="running")
        completed = MagicMock(status="completed")
        repo = MagicMock()
        repo.get_for_user = AsyncMock(side_effect=[running, completed])

        with (
            patch("services.gateway.routers.ai.AsyncSessionFactory", side_effect=[self._session_ctx(), self._session_ctx()]),
            patch("services.gateway.routers.ai.BacktestRepository", return_value=repo),
            patch.object(ai_router.settings, "backtest_task_queue_timeout_seconds", 1),
            patch.object(ai_router.settings, "backtest_task_poll_interval_seconds", 0),
            patch("services.gateway.routers.ai.asyncio.sleep", new=AsyncMock()),
        ):
            job = await ai_router._wait_for_backtest_job_terminal(
                uuid.uuid4(),
                "00000000-0000-0000-0000-000000000001",
            )

        assert job is completed
        assert repo.get_for_user.await_count == 2

    @pytest.mark.asyncio
    async def test_wait_for_backtest_job_terminal_times_out(self):
        import uuid

        from services.gateway.routers import ai as ai_router

        repo = MagicMock()
        repo.get_for_user = AsyncMock(return_value=MagicMock(status="running"))

        with (
            patch("services.gateway.routers.ai.AsyncSessionFactory", return_value=self._session_ctx()),
            patch("services.gateway.routers.ai.BacktestRepository", return_value=repo),
            patch.object(ai_router.settings, "backtest_task_queue_timeout_seconds", 0),
            patch.object(ai_router.settings, "backtest_task_poll_interval_seconds", 0),
        ):
            with pytest.raises(TimeoutError):
                await ai_router._wait_for_backtest_job_terminal(
                    uuid.uuid4(),
                    "00000000-0000-0000-0000-000000000001",
                )
