"""Focused tests for live portfolio summary aggregation."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.db import get_db
from services.gateway.middleware.auth import get_current_user
from services.gateway.routers import portfolio

USER_ID = UUID("00000000-0000-0000-0000-000000000001")


def _connection_row(account_id: str = "PA-12345") -> SimpleNamespace:
    now = datetime.now(timezone.utc)
    return SimpleNamespace(
        id=uuid4(),
        user_id=USER_ID,
        broker="alpaca",
        account_id=account_id,
        account_type="paper",
        paper_trading=True,
        credentials_vault_ref="alpaca-paper-creds",
        status="connected",
        created_at=now,
        last_verified_at=now,
    )


def _session_row(
    connection_row: SimpleNamespace,
    *,
    strategy_id: UUID | None = None,
    status: str = "active",
) -> SimpleNamespace:
    return SimpleNamespace(
        id=uuid4(),
        user_id=USER_ID,
        strategy_id=strategy_id or uuid4(),
        strategy_version_id=uuid4(),
        broker_connection_id=connection_row.id,
        mode="paper",
        status=status,
        started_at=datetime.now(timezone.utc),
        ended_at=None,
        broker_connection=connection_row,
        orders=[],
    )


def _strategy_row(strategy_id: UUID, name: str) -> SimpleNamespace:
    return SimpleNamespace(id=strategy_id, name=name)


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(portfolio.router, prefix="/portfolio")

    dummy_session = MagicMock()
    app.dependency_overrides[get_db] = lambda: dummy_session
    app.dependency_overrides[get_current_user] = lambda: str(USER_ID)

    with patch("services.gateway.routers.portfolio.LiveSessionRepository") as MockSessionRepo, \
         patch("services.gateway.routers.portfolio.StrategyRepository") as MockStrategyRepo, \
         patch("services.gateway.routers.portfolio.LivePortfolioSnapshotRepository") as MockSnapshotRepo, \
         patch("services.gateway.routers.portfolio.LiveFillRepository") as MockFillRepo, \
         patch("services.gateway.routers.portfolio.persist_portfolio_snapshot", new_callable=AsyncMock) as mock_persist_snapshot, \
         patch("services.gateway.routers.portfolio._sync_session_orders_from_broker", new_callable=AsyncMock) as mock_sync_orders, \
         patch("services.gateway.routers.portfolio._fetch_broker_runtime_snapshot") as mock_runtime_snapshot:
        session_repo = MagicMock()
        session_repo.list_for_user = AsyncMock(return_value=[])
        session_repo.get_for_user = AsyncMock(return_value=None)
        MockSessionRepo.return_value = session_repo

        strategy_repo = MagicMock()
        strategy_repo.list_for_user = AsyncMock(return_value=[])
        MockStrategyRepo.return_value = strategy_repo

        snapshot_repo = MagicMock()
        snapshot_repo.list_for_session = AsyncMock(return_value=[])
        MockSnapshotRepo.return_value = snapshot_repo

        fill_repo = MagicMock()
        fill_repo.list_for_session = AsyncMock(return_value=[])
        MockFillRepo.return_value = fill_repo

        mock_runtime_snapshot.return_value = (None, [], None)

        yield (
            TestClient(app),
            session_repo,
            strategy_repo,
            snapshot_repo,
            fill_repo,
            mock_runtime_snapshot,
            mock_persist_snapshot,
            mock_sync_orders,
        )


def test_summary_returns_empty_shape_when_no_active_sessions(client):
    test_client, _, _, _, _, mock_runtime_snapshot, _, _ = client

    resp = test_client.get("/portfolio/summary")

    assert resp.status_code == 200
    data = resp.json()
    assert data["total_equity"] == 0.0
    assert data["num_positions"] == 0
    assert data["avg_daily_profit"] == 0.0
    assert data["avg_daily_return_pct"] == 0.0
    assert data["daily_observation_count"] == 0
    assert data["today_pnl"] == 0.0
    assert data["today_return_pct"] == 0.0
    assert data["accounts"] == []
    assert data["positions"] == []
    mock_runtime_snapshot.assert_not_called()


def test_summary_deduplicates_shared_broker_account_and_aggregates_positions(client):
    test_client, session_repo, strategy_repo, snapshot_repo, _, mock_runtime_snapshot, mock_persist_snapshot, mock_sync_orders = client
    connection = _connection_row("PA-SHARED")
    strategy_a = uuid4()
    strategy_b = uuid4()
    session_a = _session_row(connection, strategy_id=strategy_a, status="active")
    session_b = _session_row(connection, strategy_id=strategy_b, status="paused")
    session_a.orders = [SimpleNamespace(id=uuid4(), symbol="SPY", status="submitted")]
    session_b.orders = [SimpleNamespace(id=uuid4(), symbol="QQQ", status="filled")]
    session_repo.list_for_user.return_value = [session_a, session_b]
    strategy_repo.list_for_user.return_value = [
        _strategy_row(strategy_a, "Momentum - Core ETFs"),
        _strategy_row(strategy_b, "Breakout - Liquid Leaders"),
    ]
    snapshot_repo.list_for_session.return_value = [
        SimpleNamespace(
            id=uuid4(),
            snapshot_at=datetime(2026, 4, 1, 20, 0, tzinfo=timezone.utc),
            equity=Decimal("10000"),
        ),
        SimpleNamespace(
            id=uuid4(),
            snapshot_at=datetime(2026, 4, 2, 20, 0, tzinfo=timezone.utc),
            equity=Decimal("10100"),
        ),
        SimpleNamespace(
            id=uuid4(),
            snapshot_at=datetime(2026, 4, 3, 20, 0, tzinfo=timezone.utc),
            equity=Decimal("10300"),
        ),
    ]
    mock_runtime_snapshot.return_value = (
        {
            "equity": Decimal("10000"),
            "cash": Decimal("4000"),
            "buying_power": Decimal("18000"),
            "portfolio_value": Decimal("10000"),
        },
        [
            {
                "symbol": "SPY",
                "quantity": Decimal("10"),
                "current_price": Decimal("500"),
                "market_value": Decimal("5000"),
                "unrealized_pnl": Decimal("250"),
                "unrealized_pnl_pct": 0.05,
                "side": "long",
            },
            {
                "symbol": "BTC/USD",
                "quantity": Decimal("0.05"),
                "current_price": Decimal("60000"),
                "market_value": Decimal("3000"),
                "unrealized_pnl": Decimal("150"),
                "unrealized_pnl_pct": 0.052,
                "side": "long",
            },
        ],
        None,
    )

    resp = test_client.get("/portfolio/summary")

    assert resp.status_code == 200
    data = resp.json()
    assert data["total_equity"] == pytest.approx(10000)
    assert data["total_cash"] == pytest.approx(4000)
    assert data["num_active_sessions"] == 2
    assert data["num_accounts"] == 1
    assert data["num_positions"] == 2
    assert data["num_open_orders"] == 1
    assert data["avg_daily_profit"] == pytest.approx(150.0)
    assert data["avg_daily_return_pct"] == pytest.approx(1.490099, rel=1e-5)
    assert data["daily_observation_count"] == 2
    assert len(data["accounts"]) == 1
    assert data["accounts"][0]["linked_session_count"] == 2
    assert data["accounts"][0]["linked_strategies"] == [
        "Breakout - Liquid Leaders",
        "Momentum - Core ETFs",
    ]
    assert len(data["positions"]) == 2
    assert data["positions"][0]["symbol"] == "SPY"
    assert data["positions"][0]["strategy"] == "Shared book (2 sessions)"
    assert data["allocation"][0]["label"] in {"Cash", "Equity", "Crypto"}
    assert data["largest_position"]["symbol"] == "SPY"
    mock_runtime_snapshot.assert_called_once()
    assert mock_sync_orders.await_count == 2
    assert mock_persist_snapshot.await_count == 2


def test_summary_does_not_split_same_local_trading_day_at_utc_midnight(client):
    test_client, session_repo, strategy_repo, snapshot_repo, _, mock_runtime_snapshot, _, _ = client
    connection = _connection_row("PA-SHARED")
    strategy_id = uuid4()
    session = _session_row(connection, strategy_id=strategy_id, status="active")
    session_repo.list_for_user.return_value = [session]
    strategy_repo.list_for_user.return_value = [
        _strategy_row(strategy_id, "Momentum - Core ETFs"),
    ]
    snapshot_repo.list_for_session.return_value = [
        SimpleNamespace(
            id=uuid4(),
            snapshot_at=datetime(2026, 4, 7, 23, 30, tzinfo=timezone.utc),
            equity=Decimal("99000"),
        ),
        SimpleNamespace(
            id=uuid4(),
            snapshot_at=datetime(2026, 4, 8, 4, 30, tzinfo=timezone.utc),
            equity=Decimal("99200"),
        ),
    ]
    mock_runtime_snapshot.return_value = (
        {
            "equity": Decimal("99200"),
            "cash": Decimal("2000"),
            "buying_power": Decimal("101000"),
            "portfolio_value": Decimal("99200"),
        },
        [],
        None,
    )

    response = test_client.get("/portfolio/summary")

    assert response.status_code == 200
    data = response.json()
    assert data["daily_observation_count"] == 0
    assert data["avg_daily_profit"] == pytest.approx(0.0)
    assert data["avg_daily_return_pct"] == pytest.approx(0.0)


def test_summary_reports_today_pnl_from_first_local_snapshot(client):
    test_client, session_repo, strategy_repo, snapshot_repo, _, mock_runtime_snapshot, _, _ = client
    connection = _connection_row("PA-SHARED")
    strategy_id = uuid4()
    session = _session_row(connection, strategy_id=strategy_id, status="active")
    session_repo.list_for_user.return_value = [session]
    strategy_repo.list_for_user.return_value = [
        _strategy_row(strategy_id, "Momentum - Core ETFs"),
    ]
    reporting_zone = ZoneInfo("America/Chicago")
    now_local = datetime.now(reporting_zone)
    market_open_local = datetime(
        now_local.year,
        now_local.month,
        now_local.day,
        9,
        30,
        tzinfo=reporting_zone,
    )
    midday_local = datetime(
        now_local.year,
        now_local.month,
        now_local.day,
        11,
        30,
        tzinfo=reporting_zone,
    )
    snapshot_repo.list_for_session.return_value = [
        SimpleNamespace(
            id=uuid4(),
            snapshot_at=market_open_local.astimezone(timezone.utc),
            equity=Decimal("10000"),
        ),
        SimpleNamespace(
            id=uuid4(),
            snapshot_at=midday_local.astimezone(timezone.utc),
            equity=Decimal("10120"),
        ),
    ]
    mock_runtime_snapshot.return_value = (
        {
            "equity": Decimal("10150"),
            "cash": Decimal("2500"),
            "buying_power": Decimal("102000"),
            "portfolio_value": Decimal("10150"),
        },
        [],
        None,
    )

    response = test_client.get("/portfolio/summary")

    assert response.status_code == 200
    data = response.json()
    assert data["today_pnl"] == pytest.approx(150.0)
    assert data["today_return_pct"] == pytest.approx(1.5)


def test_positions_endpoint_returns_live_broker_positions_for_session(client):
    test_client, session_repo, _, _, _, mock_runtime_snapshot, _, _ = client
    session = _session_row(_connection_row(), status="active")
    session_repo.get_for_user.return_value = session
    mock_runtime_snapshot.return_value = (
        {"equity": Decimal("10000")},
        [
            {
                "symbol": "QQQ",
                "quantity": Decimal("4"),
                "current_price": Decimal("510"),
                "market_value": Decimal("2040"),
                "unrealized_pnl": Decimal("40"),
                "unrealized_pnl_pct": 0.02,
                "side": "long",
            }
        ],
        None,
    )

    resp = test_client.get(f"/portfolio/sessions/{session.id}/positions")

    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["symbol"] == "QQQ"


def test_snapshots_endpoint_returns_persisted_rows_for_session(client):
    test_client, session_repo, _, snapshot_repo, _, _, _, _ = client
    session = _session_row(_connection_row(), status="active")
    session_repo.get_for_user.return_value = session
    snapshot_repo.list_for_session.return_value = [
        SimpleNamespace(
            id=uuid4(),
            session_id=session.id,
            broker_connection_id=session.broker_connection_id,
            strategy_id=session.strategy_id,
            strategy_version_id=session.strategy_version_id,
            snapshot_at=datetime.now(timezone.utc),
            equity=Decimal("10100"),
            cash=Decimal("4100"),
            buying_power=Decimal("18200"),
            portfolio_value=Decimal("10100"),
            gross_market_value=Decimal("6000"),
            net_market_value=Decimal("6000"),
            unrealized_pnl=Decimal("110"),
            open_position_count=2,
            open_order_count=1,
            account={"equity": 10100},
            positions=[{"symbol": "SPY"}],
            metrics={"gross_exposure_pct": 59.4},
        )
    ]

    resp = test_client.get(f"/portfolio/sessions/{session.id}/snapshots")

    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["equity"] == pytest.approx(10100)
    assert data[0]["positions"][0]["symbol"] == "SPY"


def test_trade_history_endpoint_returns_persisted_fills_for_session(client):
    test_client, session_repo, _, _, fill_repo, _, _, _ = client
    session = _session_row(_connection_row(), status="active")
    session_repo.get_for_user.return_value = session
    fill_repo.list_for_session.return_value = [
        SimpleNamespace(
            id=uuid4(),
            session_id=session.id,
            order_id=uuid4(),
            broker_connection_id=session.broker_connection_id,
            strategy_id=session.strategy_id,
            strategy_version_id=session.strategy_version_id,
            broker_order_id="broker-1",
            symbol="SPY",
            side="buy",
            quantity=Decimal("5"),
            price=Decimal("510"),
            notional=Decimal("2550"),
            cumulative_quantity=Decimal("5"),
            cumulative_avg_fill_price=Decimal("510"),
            liquidity_type="unknown",
            filled_at=datetime.now(timezone.utc),
            observed_at=datetime.now(timezone.utc),
        )
    ]

    resp = test_client.get(f"/portfolio/sessions/{session.id}/trades")

    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["symbol"] == "SPY"
    assert data[0]["quantity"] == pytest.approx(5)
