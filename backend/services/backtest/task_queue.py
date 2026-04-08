"""
Optional Celery-backed task queue for backtest execution.

This module is import-safe when Celery is not installed so the rest of the
application can fall back to FastAPI background tasks in lightweight test and
dev environments.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

try:  # pragma: no cover - exercised indirectly when Celery is available
    from celery import Celery
except Exception:  # pragma: no cover - local test env intentionally omits Celery
    Celery = None  # type: ignore[assignment]


class _MissingCeleryTask:
    def apply_async(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(
            "Celery is not installed. Install backend dependencies or disable "
            "BACKTEST_TASK_QUEUE_ENABLED to use the in-process fallback."
        )


def _create_celery_app() -> Any:
    if Celery is None:
        return None

    redis_url = settings.redis_url.get_secret_value()
    app = Celery(
        "algotrade-backtests",
        broker=redis_url,
        backend=redis_url,
    )
    app.conf.update(
        task_default_queue=settings.backtest_task_queue_name,
        task_track_started=True,
        task_acks_late=True,
        worker_prefetch_multiplier=1,
        task_serializer="json",
        accept_content=["json"],
        result_serializer="json",
        timezone="UTC",
        enable_utc=True,
        broker_connection_retry_on_startup=True,
    )
    return app


celery_app = _create_celery_app()


async def _run_backtest_task_async(
    job_id_str: str,
    user_id_str: str,
) -> dict[str, str]:
    from core.db import engine
    from services.gateway.routers.backtests import _run_backtest_bg

    # Celery executes each task via a fresh asyncio.run(...) loop, but the
    # process-global async SQLAlchemy engine survives between tasks. Disposing
    # the pool at task boundaries prevents asyncpg connections created on a
    # previous event loop from being reused on the next one.
    await engine.dispose()
    try:
        await _run_backtest_bg(job_id_str, user_id_str)
        return {"job_id": job_id_str, "dispatched_by": "celery"}
    finally:
        await engine.dispose()


if celery_app is not None:

    @celery_app.task(name="backtests.run")
    def run_backtest_task(job_id_str: str, user_id_str: str) -> dict[str, str]:
        return asyncio.run(_run_backtest_task_async(job_id_str, user_id_str))

else:
    run_backtest_task = _MissingCeleryTask()


def enqueue_backtest_job(job_id_str: str, user_id_str: str) -> str:
    async_result = run_backtest_task.apply_async(
        args=[job_id_str, user_id_str],
        queue=settings.backtest_task_queue_name,
    )
    task_id = getattr(async_result, "id", None)
    if not task_id:
        raise RuntimeError("Celery accepted the task but did not return a task id.")
    logger.info(
        "Enqueued backtest %s onto Celery queue %s (task_id=%s)",
        job_id_str,
        settings.backtest_task_queue_name,
        task_id,
    )
    return str(task_id)
