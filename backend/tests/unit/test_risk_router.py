"""Focused tests for the live risk gateway router."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.db import get_db
from services.gateway.middleware.auth import get_current_user
from services.gateway.routers import risk

USER_ID = UUID("00000000-0000-0000-0000-000000000011")


def _connection_row(*, paper_trading: bool = True) -> SimpleNamespace:
    now = datetime.now(timezone.utc)
    return SimpleNamespace(
        id=uuid4(),
        user_id=USER_ID,
        broker="alpaca",
        account_id="PA-TEST",
        account_type="paper",
        paper_trading=paper_trading,
        credentials_vault_ref="alpaca-paper-creds",
        status="connected",
        created_at=now,
        last_verified_at=now,
    )


def _session_row(
    connection_row: SimpleNamespace,
    *,
    session_id: UUID | None = None,
    mode: str = "paper",
    status: str = "active",
    orders: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=session_id or uuid4(),
        user_id=USER_ID,
        strategy_id=uuid4(),
        strategy_version_id=uuid4(),
        broker_connection_id=connection_row.id,
        mode=mode,
        status=status,
        started_at=datetime.now(timezone.utc) - timedelta(hours=2),
        ended_at=None,
        broker_connection=connection_row,
        orders=orders or [],
    )


def _strategy_version_row() -> SimpleNamespace:
    return SimpleNamespace(
        id=uuid4(),
        config={
            "risk": {
                "maxOpenPositions": 4,
                "maxPositionPercentOfAccount": 25.0,
            },
            "universe": {
                "maxConcurrentSymbols": 4,
            },
        },
    )


def _guardrail_row() -> SimpleNamespace:
    return SimpleNamespace(
        max_daily_loss_pct=None,
        max_position_size_pct=None,
        max_positions=None,
        catastrophe_stop_pct=Decimal("25"),
        max_strategy_drawdown_pct=Decimal("15"),
        block_approval_on_broker_error=True,
        block_approval_with_open_orders=True,
        require_rebalance_confirmation=True,
        review_month_open_drift=True,
        auto_stage_rebalance_plans=False,
        auto_pause_on_breach=True,
        kill_switch_active=False,
    )


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(risk.router, prefix="/risk")

    dummy_session = MagicMock()
    dummy_session.add = MagicMock()
    dummy_session.flush = AsyncMock()
    dummy_session.commit = AsyncMock()

    app.dependency_overrides[get_db] = lambda: dummy_session
    app.dependency_overrides[get_current_user] = lambda: str(USER_ID)

    with patch("services.gateway.routers.risk.LiveSessionRepository") as MockSessionRepo, \
         patch("services.gateway.routers.risk.StrategyRepository") as MockStrategyRepo, \
         patch("services.gateway.routers.risk.LivePortfolioSnapshotRepository") as MockSnapshotRepo, \
         patch("services.gateway.routers.risk.live_router._build_strategy_news_review", new_callable=AsyncMock) as mock_news_review, \
         patch("services.gateway.routers.risk.live_router._get_or_create_guardrail_row", new_callable=AsyncMock) as mock_get_guardrail, \
         patch("services.gateway.routers.risk.live_router._sync_session_orders_from_broker", new_callable=AsyncMock) as mock_sync_orders, \
         patch("services.gateway.routers.risk.live_router._fetch_broker_runtime_snapshot") as mock_fetch_runtime, \
         patch("services.gateway.routers.risk.live_router._evaluate_guardrail_state") as mock_evaluate_guardrail, \
         patch("services.gateway.routers.risk.live_router._build_alpaca_connector") as mock_build_connector, \
         patch("services.gateway.routers.risk.persist_audit_entry", new_callable=AsyncMock) as mock_audit:
        session_repo = MagicMock()
        session_repo.get_for_user = AsyncMock(return_value=None)
        MockSessionRepo.return_value = session_repo

        strategy_repo = MagicMock()
        strategy_repo.get_version = AsyncMock(return_value=_strategy_version_row())
        MockStrategyRepo.return_value = strategy_repo

        snapshot_repo = MagicMock()
        snapshot_repo.list_for_session = AsyncMock(return_value=[])
        MockSnapshotRepo.return_value = snapshot_repo

        mock_news_review.return_value = None
        guardrail_row = _guardrail_row()
        mock_get_guardrail.return_value = guardrail_row

        mock_fetch_runtime.return_value = ({}, [], None)
        mock_evaluate_guardrail.return_value = {
            "kill_switch_active": False,
            "drawdown_breached": False,
            "catastrophe_breached": False,
            "current_drawdown_pct": 0.0,
            "max_strategy_drawdown_pct": 15.0,
            "current_equity": 100000.0,
            "current_loss_pct": 0.0,
            "catastrophe_stop_pct": 25.0,
            "blocking_reasons": [],
        }

        connector = MagicMock()
        connector.cancel_all_orders.return_value = 2
        connector.close_all_positions.return_value = None
        mock_build_connector.return_value = connector

        yield {
            "client": TestClient(app),
            "db": dummy_session,
            "session_repo": session_repo,
            "strategy_repo": strategy_repo,
            "snapshot_repo": snapshot_repo,
            "mock_news_review": mock_news_review,
            "guardrail_row": guardrail_row,
            "mock_get_guardrail": mock_get_guardrail,
            "mock_sync_orders": mock_sync_orders,
            "mock_fetch_runtime": mock_fetch_runtime,
            "mock_evaluate_guardrail": mock_evaluate_guardrail,
            "mock_build_connector": mock_build_connector,
            "mock_audit": mock_audit,
            "connector": connector,
        }


def test_get_limits_returns_effective_limits(client):
    connection = _connection_row()
    session = _session_row(connection)
    session.strategy_version_id = uuid4()
    client["session_repo"].get_for_user.return_value = session

    response = client["client"].get(f"/risk/sessions/{session.id}/limits")

    assert response.status_code == 200
    data = response.json()
    assert data["session_id"] == str(session.id)
    assert data["max_daily_loss_pct"] == 2.0
    assert data["max_position_size_pct"] == 25.0
    assert data["max_positions"] == 4


def test_update_limits_persists_guardrail_overrides(client):
    connection = _connection_row()
    session = _session_row(connection)
    session.strategy_version_id = uuid4()
    client["session_repo"].get_for_user.return_value = session

    payload = {
        "max_daily_loss_pct": 1.5,
        "max_position_size_pct": 8.0,
        "max_positions": 6,
    }
    response = client["client"].put(f"/risk/sessions/{session.id}/limits", json=payload)

    assert response.status_code == 200
    assert response.json()["max_daily_loss_pct"] == 1.5
    assert client["guardrail_row"].max_daily_loss_pct == Decimal("1.5")
    assert client["guardrail_row"].max_position_size_pct == Decimal("8.0")
    assert client["guardrail_row"].max_positions == 6
    client["db"].flush.assert_awaited()
    client["mock_audit"].assert_awaited()


def test_get_events_surfaces_real_runtime_breaches(client):
    connection = _connection_row()
    open_order = SimpleNamespace(status="submitted")
    session = _session_row(connection, orders=[open_order])
    session.strategy_version_id = uuid4()
    client["session_repo"].get_for_user.return_value = session

    now = datetime.now(timezone.utc)
    client["snapshot_repo"].list_for_session.return_value = [
        SimpleNamespace(id=uuid4(), snapshot_at=now.replace(hour=13, minute=0), equity=Decimal("100000")),
        SimpleNamespace(id=uuid4(), snapshot_at=now.replace(hour=15, minute=0), equity=Decimal("97000")),
    ]
    client["mock_fetch_runtime"].return_value = (
        {"equity": Decimal("97000"), "updated_at": now.isoformat()},
        [
            {"symbol": "SMH", "market_value": 32000},
            {"symbol": "GLD", "market_value": 24000},
            {"symbol": "IWM", "market_value": 22000},
            {"symbol": "XLE", "market_value": 18000},
            {"symbol": "TLT", "market_value": 12000},
        ],
        None,
    )
    client["mock_evaluate_guardrail"].return_value = {
        "kill_switch_active": False,
        "drawdown_breached": False,
        "catastrophe_breached": False,
        "current_drawdown_pct": 12.0,
        "max_strategy_drawdown_pct": 15.0,
        "current_equity": 97000.0,
        "current_loss_pct": 3.0,
        "catastrophe_stop_pct": 25.0,
        "blocking_reasons": ["open_orders"],
    }

    response = client["client"].get(f"/risk/sessions/{session.id}/events")

    assert response.status_code == 200
    event_types = {event["type"] for event in response.json()}
    assert "max_drawdown_warning" in event_types
    assert "daily_loss_breached" in event_types
    assert "position_count_limit" in event_types
    assert "position_size_limit" in event_types
    assert "open_orders_block" in event_types
    client["mock_sync_orders"].assert_awaited()


def test_get_events_includes_news_review_signal(client):
    connection = _connection_row()
    session = _session_row(connection)
    session.strategy_version_id = uuid4()
    client["session_repo"].get_for_user.return_value = session
    client["mock_fetch_runtime"].return_value = (
        {"equity": Decimal("100000"), "updated_at": datetime.now(timezone.utc).isoformat()},
        [{"symbol": "SMH", "market_value": 25000}],
        None,
    )
    client["mock_news_review"].return_value = {
        "status": "review",
        "headline": "News review suggested",
        "summary": "Recent headlines should be reviewed before the next rotation.",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "items": [
            {
                "headline": "Semiconductor ETF faces export-control headline",
                "symbols": ["SMH"],
            }
        ],
    }

    response = client["client"].get(f"/risk/sessions/{session.id}/events")

    assert response.status_code == 200
    event_types = {event["type"] for event in response.json()}
    assert "news_review_signal" in event_types


def test_kill_switch_blocks_live_session_when_live_trading_disabled(client):
    connection = _connection_row(paper_trading=False)
    session = _session_row(connection, mode="live")
    client["session_repo"].get_for_user.return_value = session

    with patch("services.gateway.routers.risk.settings") as mock_settings:
        mock_settings.live_trading_enabled = False
        response = client["client"].post(f"/risk/sessions/{session.id}/kill-switch")

    assert response.status_code == 403


def test_kill_switch_flattens_paper_session_and_pauses_runtime(client):
    connection = _connection_row()
    session = _session_row(connection)
    client["session_repo"].get_for_user.return_value = session

    response = client["client"].post(f"/risk/sessions/{session.id}/kill-switch")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "kill_switch_triggered"
    assert data["session_status"] == "paused"
    assert data["cancelled_orders"] == 2
    assert client["guardrail_row"].kill_switch_active is True
    client["connector"].cancel_all_orders.assert_called_once()
    client["connector"].close_all_positions.assert_called_once()
    client["mock_audit"].assert_awaited()
