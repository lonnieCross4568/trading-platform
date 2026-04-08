"""Tests for the autonomous live runtime worker."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from services.gateway.live_runtime_worker import LiveRuntimeWorker


class _AsyncSessionContext:
    def __init__(self, session) -> None:
        self._session = session

    async def __aenter__(self):
        return self._session

    async def __aexit__(self, exc_type, exc, tb):
        return False


def _session_factory(session):
    return lambda: _AsyncSessionContext(session)


@pytest.mark.asyncio
async def test_run_once_processes_all_active_sessions():
    worker = LiveRuntimeWorker(session_factory=MagicMock(), poll_interval_seconds=0.01)
    session_refs = [(uuid4(), uuid4()), (uuid4(), uuid4())]

    with patch.object(worker, "_list_active_session_refs", AsyncMock(return_value=session_refs)), \
         patch.object(worker, "_process_session_ref", AsyncMock()) as mock_process:
        await worker.run_once()

    assert worker.snapshot()["last_processed_sessions"] == 2
    assert worker.snapshot()["last_error_count"] == 0
    assert worker.snapshot()["last_tick_started_at"] is not None
    assert worker.snapshot()["last_tick_completed_at"] is not None
    assert mock_process.await_count == 2


@pytest.mark.asyncio
async def test_run_once_continues_after_session_error():
    worker = LiveRuntimeWorker(session_factory=MagicMock(), poll_interval_seconds=0.01)
    first_session = (uuid4(), uuid4())
    second_session = (uuid4(), uuid4())

    async def _process(*, session_id, user_id):
        if session_id == first_session[0]:
            raise RuntimeError("session failed")

    with patch.object(worker, "_list_active_session_refs", AsyncMock(return_value=[first_session, second_session])), \
         patch.object(worker, "_process_session_ref", AsyncMock(side_effect=_process)) as mock_process:
        await worker.run_once()

    assert mock_process.await_count == 2
    assert worker.snapshot()["last_error_count"] == 1
    assert worker.snapshot()["last_error"] == "session failed"


@pytest.mark.asyncio
async def test_process_session_ref_persists_snapshot_and_checks_auto_stage():
    now = datetime.now(timezone.utc)
    user_id = uuid4()
    strategy_id = uuid4()
    version_id = uuid4()
    session_id = uuid4()
    broker_connection = SimpleNamespace(
        id=uuid4(),
        broker="alpaca",
        account_id="PA-12345",
        account_type="paper",
        paper_trading=True,
        status="connected",
        last_verified_at=now,
    )
    session_row = SimpleNamespace(
        id=session_id,
        user_id=user_id,
        strategy_id=strategy_id,
        strategy_version_id=version_id,
        broker_connection_id=broker_connection.id,
        mode="paper",
        status="active",
        orders=[],
        broker_connection=broker_connection,
    )
    strategy_row = SimpleNamespace(
        id=strategy_id,
        user_id=user_id,
        type="momentum",
        current_version_id=version_id,
    )
    version_row = SimpleNamespace(
        id=version_id,
        config={
            "lookback_months": 3,
            "skip_recent_months": 1,
            "top_quantile": 0.5,
            "min_universe_size": 2,
            "universe": {"symbols": ["SPY", "QQQ"]},
            "risk": {"maxOpenPositions": 1, "maxPositionPercentOfAccount": 25},
            "dataSources": {"candleInterval": "1Day"},
        },
    )
    guardrail_row = SimpleNamespace(
        auto_stage_rebalance_plans=True,
        catastrophe_stop_pct=Decimal("12"),
        max_strategy_drawdown_pct=Decimal("18"),
        block_approval_on_broker_error=True,
        block_approval_with_open_orders=True,
        auto_pause_on_breach=True,
        kill_switch_active=False,
    )
    dummy_session = MagicMock()
    dummy_session.commit = AsyncMock()

    live_session_repo = MagicMock()
    live_session_repo.get_for_user = AsyncMock(return_value=session_row)
    strategy_repo = MagicMock()
    strategy_repo.get_for_user = AsyncMock(return_value=strategy_row)
    strategy_repo.get_version = AsyncMock(return_value=version_row)
    plan_repo = MagicMock()
    plan_repo.get_latest_for_strategy = AsyncMock(return_value=None)
    snapshot_repo = MagicMock()
    snapshot_repo.list_for_session = AsyncMock(return_value=[])

    worker = LiveRuntimeWorker(
        session_factory=_session_factory(dummy_session),
        poll_interval_seconds=0.01,
    )

    with patch("services.gateway.live_runtime_worker.LiveSessionRepository", return_value=live_session_repo), \
         patch("services.gateway.live_runtime_worker.StrategyRepository", return_value=strategy_repo), \
         patch("services.gateway.live_runtime_worker.live_router.LiveRebalancePlanRepository", return_value=plan_repo), \
         patch("services.gateway.live_runtime_worker.LivePortfolioSnapshotRepository", return_value=snapshot_repo), \
         patch("services.gateway.live_runtime_worker.persist_portfolio_snapshot", new_callable=AsyncMock) as mock_persist_snapshot, \
         patch("services.gateway.live_runtime_worker.alert_broker_runtime_degraded", new_callable=AsyncMock) as mock_broker_alert, \
         patch("services.gateway.live_runtime_worker.alert_guardrail_blocked_rebalance", new_callable=AsyncMock) as mock_blocked_alert, \
         patch("services.gateway.live_runtime_worker.alert_rebalance_plan_staged", new_callable=AsyncMock) as mock_staged_alert, \
         patch("services.gateway.live_runtime_worker.alert_session_auto_paused", new_callable=AsyncMock) as mock_paused_alert, \
         patch("services.gateway.live_runtime_worker.persist_audit_entry", new_callable=AsyncMock) as mock_persist_audit, \
         patch("services.gateway.live_runtime_worker.live_router._sync_session_orders_from_broker", new_callable=AsyncMock), \
         patch(
             "services.gateway.live_runtime_worker.live_router._fetch_broker_runtime_snapshot",
             return_value=(
                 {
                     "equity": Decimal("10000"),
                     "cash": Decimal("9500"),
                     "buying_power": Decimal("19000"),
                     "portfolio_value": Decimal("10000"),
                 },
                 [],
                 None,
             ),
         ), \
         patch(
             "services.gateway.live_runtime_worker.live_router._runtime_metrics",
             return_value={"open_position_count": 0, "open_order_count": 0},
         ), \
         patch(
             "services.gateway.live_runtime_worker.live_router._get_or_create_guardrail_row",
             new_callable=AsyncMock,
             return_value=guardrail_row,
         ), \
         patch(
             "services.gateway.live_runtime_worker.live_router._build_momentum_rebalance_preview",
             new_callable=AsyncMock,
             return_value={
                 "suggested_orders": [{"symbol": "QQQ", "side": "buy", "quantity": 1}],
                 "targets": [{"symbol": "QQQ"}],
                 "notes": [],
             },
         ) as mock_preview, \
         patch(
             "services.gateway.live_runtime_worker.live_router._maybe_auto_stage_rebalance_plan",
             new_callable=AsyncMock,
             return_value=(SimpleNamespace(id=uuid4(), items=[object()], rebalance_month="2026-04", status="staged"), "staged", "Auto-staged 1 rebalance line item."),
         ) as mock_auto_stage:
        await worker._process_session_ref(session_id=session_id, user_id=user_id)

    mock_persist_snapshot.assert_awaited_once()
    mock_preview.assert_awaited_once()
    mock_auto_stage.assert_awaited_once()
    mock_staged_alert.assert_awaited_once()
    mock_broker_alert.assert_not_called()
    mock_blocked_alert.assert_not_called()
    mock_paused_alert.assert_not_called()
    mock_persist_audit.assert_not_called()
    dummy_session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_process_session_ref_auto_pauses_and_alerts_on_drawdown_breach():
    now = datetime.now(timezone.utc)
    user_id = uuid4()
    strategy_id = uuid4()
    version_id = uuid4()
    session_id = uuid4()
    broker_connection = SimpleNamespace(
        id=uuid4(),
        broker="alpaca",
        account_id="PA-12345",
        account_type="paper",
        paper_trading=True,
        status="connected",
        last_verified_at=now,
    )
    session_row = SimpleNamespace(
        id=session_id,
        user_id=user_id,
        strategy_id=strategy_id,
        strategy_version_id=version_id,
        broker_connection_id=broker_connection.id,
        mode="paper",
        status="active",
        orders=[],
        broker_connection=broker_connection,
    )
    strategy_row = SimpleNamespace(
        id=strategy_id,
        user_id=user_id,
        type="momentum",
        name="Momentum - Core ETFs",
        current_version_id=version_id,
    )
    version_row = SimpleNamespace(
        id=version_id,
        config={
            "universe": {"symbols": ["SPY", "QQQ"]},
            "risk": {"maxOpenPositions": 1, "maxPositionPercentOfAccount": 25},
            "dataSources": {"candleInterval": "1Day"},
        },
    )
    guardrail_row = SimpleNamespace(
        auto_stage_rebalance_plans=True,
        catastrophe_stop_pct=Decimal("5"),
        max_strategy_drawdown_pct=Decimal("5"),
        block_approval_on_broker_error=True,
        block_approval_with_open_orders=True,
        auto_pause_on_breach=True,
        kill_switch_active=False,
    )
    snapshot_start = SimpleNamespace(
        id=uuid4(),
        equity=Decimal("10000"),
        snapshot_at=now,
    )
    snapshot_current = SimpleNamespace(
        id=uuid4(),
        equity=Decimal("9000"),
        snapshot_at=now + timedelta(seconds=1),
    )
    dummy_session = MagicMock()
    dummy_session.commit = AsyncMock()

    live_session_repo = MagicMock()
    live_session_repo.get_for_user = AsyncMock(return_value=session_row)
    strategy_repo = MagicMock()
    strategy_repo.get_for_user = AsyncMock(return_value=strategy_row)
    strategy_repo.get_version = AsyncMock(return_value=version_row)
    plan_repo = MagicMock()
    plan_repo.get_latest_for_strategy = AsyncMock(return_value=None)
    snapshot_repo = MagicMock()
    snapshot_repo.list_for_session = AsyncMock(return_value=[snapshot_start, snapshot_current])

    worker = LiveRuntimeWorker(
        session_factory=_session_factory(dummy_session),
        poll_interval_seconds=0.01,
    )

    with patch("services.gateway.live_runtime_worker.LiveSessionRepository", return_value=live_session_repo), \
         patch("services.gateway.live_runtime_worker.StrategyRepository", return_value=strategy_repo), \
         patch("services.gateway.live_runtime_worker.live_router.LiveRebalancePlanRepository", return_value=plan_repo), \
         patch("services.gateway.live_runtime_worker.LivePortfolioSnapshotRepository", return_value=snapshot_repo), \
         patch("services.gateway.live_runtime_worker.persist_portfolio_snapshot", new_callable=AsyncMock), \
         patch("services.gateway.live_runtime_worker.alert_broker_runtime_degraded", new_callable=AsyncMock), \
         patch("services.gateway.live_runtime_worker.alert_guardrail_blocked_rebalance", new_callable=AsyncMock) as mock_blocked_alert, \
         patch("services.gateway.live_runtime_worker.alert_rebalance_plan_staged", new_callable=AsyncMock), \
         patch("services.gateway.live_runtime_worker.alert_session_auto_paused", new_callable=AsyncMock) as mock_paused_alert, \
         patch("services.gateway.live_runtime_worker.persist_audit_entry", new_callable=AsyncMock) as mock_persist_audit, \
         patch("services.gateway.live_runtime_worker.live_router._sync_session_orders_from_broker", new_callable=AsyncMock), \
         patch(
             "services.gateway.live_runtime_worker.live_router._fetch_broker_runtime_snapshot",
             return_value=(
                 {
                     "equity": Decimal("9000"),
                     "cash": Decimal("9000"),
                     "buying_power": Decimal("18000"),
                     "portfolio_value": Decimal("9000"),
                 },
                 [],
                 None,
             ),
         ), \
         patch(
             "services.gateway.live_runtime_worker.live_router._runtime_metrics",
             return_value={"open_position_count": 0, "open_order_count": 0},
         ), \
         patch(
             "services.gateway.live_runtime_worker.live_router._get_or_create_guardrail_row",
             new_callable=AsyncMock,
             return_value=guardrail_row,
         ), \
         patch(
             "services.gateway.live_runtime_worker.live_router._build_momentum_rebalance_preview",
             new_callable=AsyncMock,
             return_value={
                 "suggested_orders": [{"symbol": "QQQ", "side": "buy", "quantity": 1}],
                 "targets": [{"symbol": "QQQ"}],
                 "notes": [],
                 "rebalance_month": "2026-04",
             },
         ), \
         patch(
             "services.gateway.live_runtime_worker.live_router._maybe_auto_stage_rebalance_plan",
             new_callable=AsyncMock,
             return_value=(None, "skipped_guardrails", "blocked"),
         ):
        await worker._process_session_ref(session_id=session_id, user_id=user_id)

    assert session_row.status == "paused"
    mock_paused_alert.assert_awaited_once()
    mock_blocked_alert.assert_awaited_once()
    mock_persist_audit.assert_awaited_once()
    dummy_session.commit.assert_awaited_once()
