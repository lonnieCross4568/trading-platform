"""Tests for live paper-trading session gateway router."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from core.db import get_db
from core.models.entities import UnifiedCandle
from core.models.enums import DataProvider
from core.models.enums import OrderStatus
from services.gateway.middleware.auth import get_current_user
from services.gateway.routers import live

USER_ID = UUID("00000000-0000-0000-0000-000000000001")


def _connection_row(*, paper_trading: bool = True, broker: str = "alpaca") -> SimpleNamespace:
    now = datetime.now(timezone.utc)
    return SimpleNamespace(
        id=uuid4(),
        user_id=USER_ID,
        broker=broker,
        account_id="PA-12345",
        account_type="paper",
        paper_trading=paper_trading,
        credentials_vault_ref="alpaca-paper-creds",
        status="connected",
        created_at=now,
        last_verified_at=now,
    )


def _strategy_row() -> SimpleNamespace:
    return SimpleNamespace(id=uuid4(), current_version_id=uuid4(), type="momentum")


def _strategy_version_row(
    *,
    version_id: UUID | None = None,
    symbols: list[str] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=version_id or uuid4(),
        config={
            "lookback_months": 3,
            "skip_recent_months": 1,
            "top_quantile": 0.25,
            "min_universe_size": 4,
            "universe": {
                "symbols": symbols or ["SPY", "QQQ", "IWM", "DIA"],
                "maxConcurrentSymbols": 1,
            },
            "risk": {
                "maxOpenPositions": 1,
                "maxPositionPercentOfAccount": 25.0,
                "sizingMethod": "equal_weight",
            },
            "dataSources": {
                "candleInterval": "1Day",
            },
        },
    )


def _session_row(connection_row: SimpleNamespace, *, status: str = "active") -> SimpleNamespace:
    return SimpleNamespace(
        id=uuid4(),
        user_id=USER_ID,
        strategy_id=uuid4(),
        strategy_version_id=uuid4(),
        broker_connection_id=connection_row.id,
        mode="paper",
        status=status,
        started_at=datetime.now(timezone.utc),
        ended_at=None,
        broker_connection=connection_row,
        orders=[],
    )


def _momentum_bars(symbol: str) -> list[UnifiedCandle]:
    closes = {
        "SPY": [100, 110, 120, 130, 130, 130],
        "QQQ": [100, 102, 104, 106, 150, 170],
        "IWM": [100, 101, 102, 103, 103, 103],
        "DIA": [100, 99, 98, 97, 97, 97],
    }[symbol]
    bars: list[UnifiedCandle] = []
    for month_offset, close in enumerate(closes):
        total_months = 2023 * 12 + month_offset
        year = total_months // 12
        month = total_months % 12 + 1
        ts = datetime(year, month, 2, 15, 0, tzinfo=timezone.utc)
        bars.append(
            UnifiedCandle(
                symbol=symbol,
                interval="1Day",
                timestamp=ts,
                open=Decimal(str(close)),
                high=Decimal(str(close * 1.01)),
                low=Decimal(str(close * 0.99)),
                close=Decimal(str(close)),
                volume=Decimal("1000000"),
                provider=DataProvider.ALPACA,
            )
        )
    return bars


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(live.router, prefix="/live")

    dummy_session = MagicMock()
    dummy_session.add = MagicMock()
    dummy_session.flush = AsyncMock()
    dummy_session.commit = AsyncMock()

    app.dependency_overrides[get_db] = lambda: dummy_session
    app.dependency_overrides[get_current_user] = lambda: str(USER_ID)

    with patch("services.gateway.routers.live.StrategyRepository") as MockStrategyRepo, \
         patch("services.gateway.routers.live.BrokerConnectionRepository") as MockBrokerRepo, \
         patch("services.gateway.routers.live.LiveRebalancePlanRepository") as MockPlanRepo, \
         patch("services.gateway.routers.live.LiveStrategyGuardrailRepository") as MockGuardrailRepo, \
         patch("services.gateway.routers.live.LivePortfolioSnapshotRepository") as MockSnapshotRepo, \
         patch("services.gateway.routers.live.LiveSessionRepository") as MockSessionRepo, \
         patch("services.gateway.routers.live.OrderRepository") as MockOrderRepo, \
         patch("services.gateway.routers.live._build_momentum_operator_summary_with_ai", new_callable=AsyncMock) as mock_operator_summary, \
         patch("services.gateway.routers.live.persist_portfolio_snapshot", new_callable=AsyncMock) as mock_persist_snapshot, \
         patch("services.gateway.routers.live.record_fill_from_broker_delta", new_callable=AsyncMock) as mock_record_fill, \
         patch("services.gateway.routers.live.AlpacaHistoricalFeed") as MockHistoricalFeed, \
         patch("services.gateway.routers.live.AlpacaBrokerConnector") as MockConnector, \
         patch("services.gateway.routers.live.persist_audit_entry", new_callable=AsyncMock) as mock_audit:
        strategy_repo = MagicMock()
        strategy_repo.get_for_user = AsyncMock()
        strategy_repo.get_version = AsyncMock(return_value=_strategy_version_row())
        MockStrategyRepo.return_value = strategy_repo

        broker_repo = MagicMock()
        broker_repo.get_for_user = AsyncMock()
        broker_repo.list_for_user = AsyncMock(return_value=[])
        MockBrokerRepo.return_value = broker_repo

        session_repo = MagicMock()
        session_repo.get_for_user = AsyncMock()
        session_repo.get_open_for_strategy = AsyncMock(return_value=None)
        session_repo.get_latest_for_strategy = AsyncMock(return_value=None)
        session_repo.list_for_user = AsyncMock(return_value=[])
        session_repo.add = AsyncMock(side_effect=lambda row: row)
        MockSessionRepo.return_value = session_repo

        plan_repo = MagicMock()
        plan_repo.get_latest_for_strategy = AsyncMock(return_value=None)
        plan_repo.list_recent_for_strategy = AsyncMock(return_value=[])
        plan_repo.list_pending_for_session = AsyncMock(return_value=[])
        plan_repo.get_for_user = AsyncMock(return_value=None)
        plan_repo.add = AsyncMock(side_effect=lambda row: row)
        MockPlanRepo.return_value = plan_repo

        guardrail_repo = MagicMock()
        guardrail_repo.get_for_strategy = AsyncMock(return_value=None)
        guardrail_repo.add = AsyncMock(side_effect=lambda row: row)
        MockGuardrailRepo.return_value = guardrail_repo

        snapshot_repo = MagicMock()
        snapshot_repo.list_for_session = AsyncMock(return_value=[])
        MockSnapshotRepo.return_value = snapshot_repo

        order_repo = MagicMock()
        order_repo.add = AsyncMock(side_effect=lambda row: row)
        order_repo.list_for_session = AsyncMock(return_value=[])
        order_repo.get_by_client_order_id = AsyncMock(return_value=None)
        order_repo.cancel_open_orders_for_session = AsyncMock(return_value=0)
        MockOrderRepo.return_value = order_repo

        historical_feed = MagicMock()
        historical_feed.get_bars = AsyncMock(side_effect=lambda symbol, timeframe, start, end: _momentum_bars(symbol))
        MockHistoricalFeed.return_value = historical_feed

        connector = MagicMock()
        connector.get_account.return_value = {
            "id": "acct-1",
            "equity": Decimal("10000"),
            "cash": Decimal("9000"),
            "buying_power": Decimal("18000"),
            "portfolio_value": Decimal("10000"),
            "daytrade_count": 0,
            "pattern_day_trader": False,
            "paper": True,
        }
        connector.get_positions.return_value = []
        connector.submit_order.return_value = "broker-123"
        connector.get_order.return_value = {
            "status": OrderStatus.SUBMITTED,
            "filled_quantity": Decimal("0"),
            "avg_fill_price": Decimal("0"),
            "submitted_at": datetime.now(timezone.utc),
            "filled_at": None,
        }
        connector.cancel_all_orders.return_value = 2
        connector.close_all_positions.return_value = None
        MockConnector.return_value = connector

        mock_operator_summary.return_value = {
            "source": "rules_engine",
            "tone": "positive",
            "headline": "Test operator summary",
            "summary": "The desk has a valid preview summary for tests.",
            "bullets": ["Rebalance month: 2023-06", "Suggested orders: 1"],
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "auto_stage_status": "disabled",
            "auto_stage_message": "Auto-stage is currently disabled.",
        }

        yield (
            TestClient(app),
            dummy_session,
            strategy_repo,
            broker_repo,
            session_repo,
            plan_repo,
            guardrail_repo,
            snapshot_repo,
            order_repo,
            historical_feed,
            connector,
            mock_audit,
            mock_persist_snapshot,
            mock_record_fill,
        )


@pytest.mark.asyncio
async def test_build_momentum_operator_summary_with_ai_uses_model_output():
    fallback = live._build_rules_operator_summary(
        preview={
            "rebalance_month": "2026-04",
            "targets": [{"symbol": "QQQ"}, {"symbol": "SPY"}],
            "suggested_orders": [{"symbol": "QQQ", "side": "buy"}],
            "missing_symbols": [],
        },
        account_snapshot={"equity": Decimal("10000")},
        positions=[{"symbol": "SPY"}],
        broker_error=None,
        open_order_count=0,
        latest_plan=None,
        auto_stage_status="enabled",
        auto_stage_message="Auto-stage is armed for the next clean monthly rotation.",
    )

    original_key = live.settings.anthropic_api_key
    try:
        live.settings.anthropic_api_key = SecretStr("test-key")
        with patch(
            "services.gateway.routers.live._call_operator_summary_model",
            return_value=json.dumps(
                {
                    "tone": "positive",
                    "headline": "AI operator brief is ready.",
                    "summary": "The book is clean and the next momentum rotation can stay staged for review.",
                    "bullets": ["Target leaders: QQQ, SPY", "Suggested orders: 1"],
                }
            ),
        ):
            summary = await live._build_momentum_operator_summary_with_ai(
                preview={
                    "rebalance_month": "2026-04",
                    "targets": [{"symbol": "QQQ"}, {"symbol": "SPY"}],
                    "suggested_orders": [{"symbol": "QQQ", "side": "buy"}],
                    "missing_symbols": [],
                },
                account_snapshot={"equity": Decimal("10000")},
                positions=[{"symbol": "SPY"}],
                broker_error=None,
                open_order_count=0,
                latest_plan=None,
                auto_stage_status="enabled",
                auto_stage_message="Auto-stage is armed for the next clean monthly rotation.",
            )
    finally:
        live.settings.anthropic_api_key = original_key

    assert summary["source"].startswith("model:")
    assert summary["headline"] == "AI operator brief is ready."
    assert summary["summary"].startswith("The book is clean")
    assert summary["auto_stage_status"] == fallback["auto_stage_status"]


@pytest.mark.asyncio
async def test_build_momentum_operator_summary_with_ai_falls_back_on_invalid_json():
    original_key = live.settings.anthropic_api_key
    try:
        live.settings.anthropic_api_key = SecretStr("test-key")
        with patch(
            "services.gateway.routers.live._call_operator_summary_model",
            return_value="not-json",
        ):
            summary = await live._build_momentum_operator_summary_with_ai(
                preview={
                    "rebalance_month": "2026-04",
                    "targets": [{"symbol": "QQQ"}],
                    "suggested_orders": [{"symbol": "QQQ", "side": "buy"}],
                    "missing_symbols": [],
                },
                account_snapshot={"equity": Decimal("10000")},
                positions=[{"symbol": "SPY"}],
                broker_error=None,
                open_order_count=0,
                latest_plan=None,
                auto_stage_status="enabled",
                auto_stage_message="Auto-stage is armed for the next clean monthly rotation.",
            )
    finally:
        live.settings.anthropic_api_key = original_key

    assert summary["source"] == "rules_engine"
    assert summary["headline"]


def test_get_strategy_live_status_returns_empty_runtime_without_session(client):
    test_client, _, strategy_repo, _, session_repo, _, _, _, _, _, connector, _, _, _ = client
    strategy = _strategy_row()
    strategy_repo.get_for_user.return_value = strategy
    strategy_repo.get_version.return_value = _strategy_version_row(
        version_id=strategy.current_version_id,
        symbols=["SPY", "QQQ", "IWM", "DIA"],
    )
    session_repo.get_latest_for_strategy.return_value = None

    resp = test_client.get(f"/live/strategies/{strategy.id}/status")

    assert resp.status_code == 200
    data = resp.json()
    assert data["session"] is None
    assert data["configured_version_id"] == str(strategy.current_version_id)
    assert data["configured_symbols"] == ["SPY", "QQQ", "IWM", "DIA"]
    assert data["orders"]["open"] == []
    assert data["positions"] == []
    assert data["metrics"]["open_position_count"] == 0
    assert data["metrics"]["configured_symbol_count"] == 4
    connector.get_account.assert_not_called()
    connector.get_positions.assert_not_called()


def test_get_strategy_live_status_uses_session_version_and_reports_runtime_metrics(client):
    test_client, _, strategy_repo, _, session_repo, _, _, _, _, _, connector, _, mock_persist_snapshot, _ = client
    strategy = _strategy_row()
    current_version = _strategy_version_row(
        version_id=strategy.current_version_id,
        symbols=["SPY", "QQQ"],
    )
    connection = _connection_row()
    session = _session_row(connection, status="active")
    session.strategy_id = strategy.id
    session.strategy_version_id = uuid4()
    session.orders = [
        SimpleNamespace(
            id=uuid4(),
            session_id=session.id,
            symbol="SPY",
            side="buy",
            type="market",
            quantity=Decimal("5"),
            limit_price=None,
            stop_price=None,
            time_in_force="day",
            status="submitted",
            broker_order_id="broker-open-1",
            client_order_id="paper-spy-1",
            submitted_at=datetime.now(timezone.utc),
            filled_at=None,
            filled_quantity=Decimal("0"),
            avg_fill_price=None,
            cancel_reason=None,
            strategy_signal={"source": "rebalance"},
        ),
        SimpleNamespace(
            id=uuid4(),
            session_id=session.id,
            symbol="QQQ",
            side="sell",
            type="market",
            quantity=Decimal("4"),
            limit_price=None,
            stop_price=None,
            time_in_force="day",
            status="filled",
            broker_order_id="broker-filled-1",
            client_order_id="paper-qqq-1",
            submitted_at=datetime.now(timezone.utc),
            filled_at=datetime.now(timezone.utc),
            filled_quantity=Decimal("4"),
            avg_fill_price=Decimal("497.5"),
            cancel_reason=None,
            strategy_signal={"source": "rebalance"},
        ),
    ]
    session_repo.get_latest_for_strategy.return_value = session

    session_version = _strategy_version_row(
        version_id=session.strategy_version_id,
        symbols=["SPY", "QQQ", "IWM", "DIA"],
    )

    async def get_version(version_id: UUID):
        if version_id == session.strategy_version_id:
            return session_version
        if version_id == strategy.current_version_id:
            return current_version
        return None

    strategy_repo.get_for_user.return_value = strategy
    strategy_repo.get_version.side_effect = get_version
    connector.get_positions.return_value = [
        {
            "symbol": "SPY",
            "quantity": Decimal("5"),
            "avg_cost": Decimal("500"),
            "current_price": Decimal("510"),
            "market_value": Decimal("2550"),
            "unrealized_pnl": Decimal("50"),
            "unrealized_pnl_pct": 0.02,
            "side": "long",
        },
        {
            "symbol": "GLD",
            "quantity": Decimal("3"),
            "avg_cost": Decimal("220"),
            "current_price": Decimal("225"),
            "market_value": Decimal("675"),
            "unrealized_pnl": Decimal("15"),
            "unrealized_pnl_pct": 0.022,
            "side": "long",
        },
    ]

    resp = test_client.get(f"/live/strategies/{strategy.id}/status")

    assert resp.status_code == 200
    data = resp.json()
    assert data["configured_version_id"] == str(session.strategy_version_id)
    assert data["configured_symbols"] == ["SPY", "QQQ", "IWM", "DIA"]
    assert data["session"]["strategy_version_id"] == str(session.strategy_version_id)
    assert data["account"]["equity"] == pytest.approx(10000)
    assert len(data["positions"]) == 2
    assert len(data["orders"]["open"]) == 1
    assert data["metrics"]["open_position_count"] == 2
    assert data["metrics"]["open_order_count"] == 1
    assert data["metrics"]["held_symbols"] == ["SPY", "GLD"]
    assert data["metrics"]["on_universe_symbols"] == ["SPY"]
    assert data["metrics"]["off_universe_symbols"] == ["GLD"]
    assert data["metrics"]["gross_exposure_pct"] == pytest.approx(32.25)
    assert data["metrics"]["configured_symbol_coverage_pct"] == pytest.approx(25.0)
    connector.get_account.assert_called_once()
    connector.get_positions.assert_called_once()
    mock_persist_snapshot.assert_awaited()


def test_get_strategy_live_status_gracefully_handles_broker_snapshot_failures(client):
    test_client, _, strategy_repo, _, session_repo, _, _, _, _, _, connector, _, _, _ = client
    strategy = _strategy_row()
    strategy_repo.get_for_user.return_value = strategy
    strategy_repo.get_version.return_value = _strategy_version_row(
        version_id=strategy.current_version_id,
        symbols=["SPY", "QQQ", "IWM"],
    )
    session_repo.get_latest_for_strategy.return_value = _session_row(_connection_row(), status="active")
    connector.get_account.side_effect = RuntimeError("broker temporarily unavailable")

    resp = test_client.get(f"/live/strategies/{strategy.id}/status")

    assert resp.status_code == 200
    data = resp.json()
    assert data["session"] is not None
    assert data["account"] is None
    assert data["positions"] == []
    assert "temporarily unavailable" in data["broker_error"]


def test_get_strategy_guardrails_returns_default_values(client):
    test_client, dummy_session, strategy_repo, _, _, _, guardrail_repo, _, _, _, _, _, _, _ = client
    strategy = _strategy_row()
    strategy_repo.get_for_user.return_value = strategy
    guardrail_repo.get_for_strategy.return_value = None

    resp = test_client.get(f"/live/strategies/{strategy.id}/guardrails")

    assert resp.status_code == 200
    data = resp.json()["guardrails"]
    assert data["catastrophe_stop_pct"] == pytest.approx(12.0)
    assert data["max_strategy_drawdown_pct"] == pytest.approx(18.0)
    assert data["block_approval_on_broker_error"] is True
    assert data["block_approval_with_open_orders"] is True
    assert data["block_after_hours_equity_rebalance"] is True
    assert data["auto_stage_rebalance_plans"] is False
    assert data["kill_switch_active"] is False
    guardrail_repo.add.assert_awaited()
    assert dummy_session.commit.await_count >= 1


def test_update_strategy_guardrails_persists_changes(client):
    test_client, dummy_session, strategy_repo, _, _, _, guardrail_repo, _, _, _, _, mock_audit, _, _ = client
    strategy = _strategy_row()
    strategy_repo.get_for_user.return_value = strategy
    guardrail_repo.get_for_strategy.return_value = None

    resp = test_client.put(
        f"/live/strategies/{strategy.id}/guardrails",
        json={
            "catastrophe_stop_pct": 9.5,
            "max_strategy_drawdown_pct": 14.0,
            "block_approval_on_broker_error": True,
            "block_approval_with_open_orders": False,
            "block_after_hours_equity_rebalance": False,
            "require_rebalance_confirmation": True,
            "review_month_open_drift": True,
            "auto_stage_rebalance_plans": True,
            "auto_pause_on_breach": False,
            "kill_switch_active": True,
        },
    )

    assert resp.status_code == 200
    data = resp.json()["guardrails"]
    assert data["catastrophe_stop_pct"] == pytest.approx(9.5)
    assert data["max_strategy_drawdown_pct"] == pytest.approx(14.0)
    assert data["block_approval_with_open_orders"] is False
    assert data["block_after_hours_equity_rebalance"] is False
    assert data["auto_stage_rebalance_plans"] is True
    assert data["auto_pause_on_breach"] is False
    assert data["kill_switch_active"] is True
    guardrail_repo.add.assert_awaited()
    mock_audit.assert_awaited()
    assert dummy_session.commit.await_count >= 1


def test_send_strategy_test_alert_returns_delivery_status(client):
    test_client, dummy_session, strategy_repo, _, session_repo, _, _, _, _, _, _, mock_audit, _, _ = client
    strategy = _strategy_row()
    session = _session_row(_connection_row(), status="active")
    session.strategy_id = strategy.id
    strategy_repo.get_for_user.return_value = strategy
    session_repo.get_latest_for_strategy.return_value = session

    with patch(
        "services.gateway.routers.live.alert_manual_test_delivery",
        new=AsyncMock(
            return_value={
                "status": "sent",
                "channels": [
                    {"channel": "webhook", "status": "disabled"},
                    {"channel": "sms", "status": "sent"},
                ],
            }
        ),
    ) as mock_alert:
        resp = test_client.post(f"/live/strategies/{strategy.id}/alerts/test")

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "sent"
    assert "sms" in data["message"].lower()
    assert data["strategy_id"] == str(strategy.id)
    assert data["session_id"] == str(session.id)
    assert data["channels"][0]["channel"] == "webhook"
    assert data["channels"][0]["status"] == "disabled"
    assert data["channels"][0]["reason"] is None
    assert data["channels"][1]["channel"] == "sms"
    assert data["channels"][1]["status"] == "sent"
    assert data["channels"][1]["reason"] is None
    mock_alert.assert_awaited_once()
    mock_audit.assert_awaited()
    assert dummy_session.commit.await_count >= 1


def test_send_settings_test_alert_returns_delivery_status(client):
    test_client, dummy_session, _, _, session_repo, _, _, _, _, _, _, mock_audit, _, _ = client
    session = _session_row(_connection_row(), status="active")
    session_repo.list_for_user.return_value = [session]

    with patch(
        "services.gateway.routers.live.alert_settings_test_delivery",
        new=AsyncMock(
            return_value={
                "status": "disabled",
                "channels": [
                    {"channel": "webhook", "status": "disabled"},
                    {"channel": "sms", "status": "disabled"},
                ],
            }
        ),
    ) as mock_alert:
        resp = test_client.post("/live/alerts/test")

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "disabled"
    assert data["strategy_id"] is None
    assert data["session_id"] == str(session.id)
    assert "disabled" in data["message"].lower()
    mock_alert.assert_awaited_once()
    mock_audit.assert_awaited()
    assert dummy_session.commit.await_count >= 1


def test_send_settings_test_alert_surfaces_failed_channel_reason(client):
    test_client, dummy_session, _, _, session_repo, _, _, _, _, _, _, mock_audit, _, _ = client
    session = _session_row(_connection_row(), status="active")
    session_repo.list_for_user.return_value = [session]

    with patch(
        "services.gateway.routers.live.alert_settings_test_delivery",
        new=AsyncMock(
            return_value={
                "status": "failed",
                "channels": [
                    {"channel": "webhook", "status": "disabled"},
                    {
                        "channel": "sms",
                        "status": "failed",
                        "reason": "Invalid connection string.",
                    },
                ],
            }
        ),
    ) as mock_alert:
        resp = test_client.post("/live/alerts/test")

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "failed"
    assert "invalid connection string" in data["message"].lower()
    assert data["channels"][0]["channel"] == "webhook"
    assert data["channels"][0]["status"] == "disabled"
    assert data["channels"][1]["channel"] == "sms"
    assert data["channels"][1]["status"] == "failed"
    assert data["channels"][1]["reason"] == "Invalid connection string."
    mock_alert.assert_awaited_once()
    mock_audit.assert_awaited()
    assert dummy_session.commit.await_count >= 1


def test_get_workspace_preferences_returns_account_defaults(client):
    test_client, _, _, _, _, _, _, _, _, _, _, _, _, _ = client
    now = datetime.now(timezone.utc)
    workspace_row = SimpleNamespace(
        id=uuid4(),
        default_landing="market",
        density="compact",
        chart_preset="analysis",
        theme_preference="dark",
        watch_symbols=["QQQ", "IWM", "SMH"],
        notifications={"risk": True, "execution": False, "ai": True, "reports": True},
        updated_at=now,
    )

    with patch(
        "services.gateway.routers.live._get_or_create_workspace_preferences_row",
        new=AsyncMock(return_value=workspace_row),
    ):
        response = test_client.get("/live/workspace/preferences")

    assert response.status_code == 200
    data = response.json()["preferences"]
    assert data["default_landing"] == "market"
    assert data["density"] == "compact"
    assert data["chart_preset"] == "analysis"
    assert data["theme_preference"] == "dark"
    assert data["watch_symbols"] == ["QQQ", "IWM", "SMH"]
    assert data["notifications"]["reports"] is True


def test_update_workspace_watchlist_normalizes_symbols_and_persists(client):
    test_client, _, _, _, _, _, _, _, _, _, _, mock_audit, _, _ = client
    now = datetime.now(timezone.utc)
    workspace_row = SimpleNamespace(
        id=uuid4(),
        watch_symbols=["AAPL"],
        updated_at=now,
    )

    with patch(
        "services.gateway.routers.live._get_or_create_workspace_preferences_row",
        new=AsyncMock(return_value=workspace_row),
    ):
        response = test_client.put(
            "/live/workspace/watchlist",
            json={"watch_symbols": [" qqq ", "IWM", "qqq", "", "smh"]},
        )

    assert response.status_code == 200
    assert response.json()["watch_symbols"] == ["QQQ", "IWM", "SMH"]
    assert workspace_row.watch_symbols == ["QQQ", "IWM", "SMH"]
    mock_audit.assert_awaited()


def test_update_workspace_preferences_returns_response_without_post_commit_reload(client):
    test_client, _, _, _, _, _, _, _, _, _, _, mock_audit, _, _ = client
    now = datetime.now(timezone.utc)
    workspace_row = SimpleNamespace(
        id=uuid4(),
        default_landing="market",
        density="compact",
        chart_preset="analysis",
        theme_preference="dark",
        watch_symbols=["QQQ", "IWM", "SMH"],
        notifications={"risk": True, "execution": False, "ai": True, "reports": True},
        updated_at=now,
    )

    with patch(
        "services.gateway.routers.live._get_or_create_workspace_preferences_row",
        new=AsyncMock(return_value=workspace_row),
    ):
        response = test_client.put(
            "/live/workspace/preferences",
            json={
                "default_landing": "dashboard",
                "density": "comfortable",
                "chart_preset": "execution",
                "theme_preference": "auto",
                "notifications": {
                    "risk": True,
                    "execution": True,
                    "ai": True,
                    "reports": False,
                },
            },
        )

    assert response.status_code == 200
    data = response.json()["preferences"]
    assert data["default_landing"] == "dashboard"
    assert data["density"] == "comfortable"
    assert data["chart_preset"] == "execution"
    assert data["theme_preference"] == "auto"
    assert data["notifications"]["execution"] is True
    assert data["updated_at"] is not None
    mock_audit.assert_awaited()


def test_receive_acs_alert_events_handles_subscription_validation(client):
    test_client, _, _, _, _, _, _, _, _, _, _, _, _, _ = client

    response = test_client.post(
        "/live/alerts/providers/acs-events",
        headers={"aeg-event-type": "SubscriptionValidation"},
        json=[
            {
                "eventType": "Microsoft.EventGrid.SubscriptionValidationEvent",
                "data": {"validationCode": "abc-123"},
            }
        ],
    )

    assert response.status_code == 200
    assert response.json() == {"validationResponse": "abc-123"}


def test_receive_acs_alert_events_updates_sms_receipts(client):
    test_client, _, _, _, _, _, _, _, _, _, _, _, _, _ = client
    repo = MagicMock()
    repo.update_sms_delivery_receipt = AsyncMock(return_value=1)

    with patch("services.gateway.routers.live.AlertDeliveryRepository", return_value=repo):
        response = test_client.post(
            "/live/alerts/providers/acs-events",
            json=[
                {
                    "eventType": "Microsoft.Communication.SMSDeliveryReportReceived",
                    "data": {
                        "messageId": "sms-123",
                        "deliveryStatus": "Delivered",
                        "statusDetails": "Carrier delivered",
                    },
                }
            ],
        )

    assert response.status_code == 200
    assert response.json()["handled_events"] == 1
    assert response.json()["updated_rows"] == 1
    repo.update_sms_delivery_receipt.assert_awaited_once()


def test_start_live_session_persists_and_returns_account_snapshot(client):
    test_client, _, strategy_repo, broker_repo, session_repo, _, _, _, _, _, connector, mock_audit, mock_persist_snapshot, _ = client
    strategy_repo.get_for_user.return_value = _strategy_row()
    broker_repo.get_for_user.return_value = _connection_row()
    session_repo.get_open_for_strategy.return_value = None

    resp = test_client.post(
        "/live/sessions",
        json={
            "strategy_id": str(strategy_repo.get_for_user.return_value.id),
            "broker_connection_id": str(broker_repo.get_for_user.return_value.id),
        },
    )

    assert resp.status_code == 201
    data = resp.json()
    assert data["session"]["status"] == "active"
    assert data["session"]["mode"] == "paper"
    assert data["account"]["paper"] is True
    connector.get_account.assert_called_once()
    mock_audit.assert_awaited()
    mock_persist_snapshot.assert_awaited()


def test_start_live_session_rejects_non_paper_connection(client):
    test_client, _, strategy_repo, broker_repo, session_repo, _, _, _, _, _, connector, _, _, _ = client
    strategy_repo.get_for_user.return_value = _strategy_row()
    broker_repo.get_for_user.return_value = _connection_row(paper_trading=False)
    session_repo.get_open_for_strategy.return_value = None

    resp = test_client.post(
        "/live/sessions",
        json={
            "strategy_id": str(strategy_repo.get_for_user.return_value.id),
            "broker_connection_id": str(broker_repo.get_for_user.return_value.id),
        },
    )

    assert resp.status_code == 409
    assert "paper-trading" in resp.json()["detail"]
    connector.get_account.assert_not_called()


def test_submit_manual_order_routes_to_alpaca_and_persists(client):
    test_client, dummy_session, _, _, session_repo, _, _, _, order_repo, _, connector, mock_audit, _, mock_record_fill = client
    connection_row = _connection_row()
    session_repo.get_for_user.return_value = _session_row(connection_row)

    resp = test_client.post(
        f"/live/sessions/{session_repo.get_for_user.return_value.id}/orders",
        json={
            "symbol": "aapl",
            "side": "buy",
            "type": "market",
            "quantity": 10,
            "client_order_id": "manual-aapl-1",
            "strategy_signal": {"source": "manual"},
        },
    )

    assert resp.status_code == 201
    data = resp.json()
    assert data["order"]["symbol"] == "AAPL"
    assert data["order"]["broker_order_id"] == "broker-123"
    assert data["idempotent_replay"] is False
    connector.submit_order.assert_called_once()
    assert dummy_session.commit.await_count >= 2
    mock_audit.assert_awaited()
    order_repo.add.assert_awaited()
    mock_record_fill.assert_awaited()


def test_submit_manual_order_reuses_matching_client_order_id(client):
    test_client, _, _, _, session_repo, _, _, _, order_repo, _, connector, _, _, _ = client
    connection_row = _connection_row()
    session = _session_row(connection_row)
    session_repo.get_for_user.return_value = session
    order_repo.get_by_client_order_id.return_value = SimpleNamespace(
        id=uuid4(),
        session_id=session.id,
        symbol="AAPL",
        side="buy",
        type="market",
        quantity=Decimal("10"),
        limit_price=None,
        stop_price=None,
        time_in_force="day",
        status="submitted",
        broker_order_id="broker-123",
        client_order_id="manual-aapl-1",
        submitted_at=datetime.now(timezone.utc),
        filled_at=None,
        filled_quantity=Decimal("0"),
        avg_fill_price=None,
        cancel_reason=None,
        strategy_signal={"source": "manual"},
    )

    resp = test_client.post(
        f"/live/sessions/{session.id}/orders",
        json={
            "symbol": "AAPL",
            "side": "buy",
            "type": "market",
            "quantity": 10,
            "client_order_id": "manual-aapl-1",
        },
    )

    assert resp.status_code == 200
    assert resp.json()["idempotent_replay"] is True
    connector.submit_order.assert_not_called()


def test_submit_manual_order_rejects_conflicting_client_order_id(client):
    test_client, _, _, _, session_repo, _, _, _, order_repo, _, connector, _, _, _ = client
    connection_row = _connection_row()
    session = _session_row(connection_row)
    session_repo.get_for_user.return_value = session
    order_repo.get_by_client_order_id.return_value = SimpleNamespace(
        id=uuid4(),
        session_id=session.id,
        symbol="AAPL",
        side="buy",
        type="market",
        quantity=Decimal("5"),
        limit_price=None,
        stop_price=None,
        time_in_force="day",
        status="submitted",
        broker_order_id="broker-123",
        client_order_id="manual-aapl-1",
        submitted_at=datetime.now(timezone.utc),
        filled_at=None,
        filled_quantity=Decimal("0"),
        avg_fill_price=None,
        cancel_reason=None,
        strategy_signal={},
    )

    resp = test_client.post(
        f"/live/sessions/{session.id}/orders",
        json={
            "symbol": "AAPL",
            "side": "buy",
            "type": "market",
            "quantity": 10,
            "client_order_id": "manual-aapl-1",
        },
    )

    assert resp.status_code == 409
    assert "different order payload" in resp.json()["detail"]
    connector.submit_order.assert_not_called()


def test_stop_live_session_cancels_orders_and_flattens_positions(client):
    test_client, _, _, _, session_repo, _, _, _, order_repo, _, connector, mock_audit, _, _ = client
    connection_row = _connection_row()
    session = _session_row(connection_row, status="active")
    session_repo.get_for_user.return_value = session
    order_repo.cancel_open_orders_for_session.return_value = 2

    resp = test_client.post(f"/live/sessions/{session.id}/stop")

    assert resp.status_code == 200
    data = resp.json()
    assert data["session"]["status"] == "stopped"
    assert data["positions_closed"] is True
    connector.cancel_all_orders.assert_called_once()
    connector.close_all_positions.assert_called_once()
    mock_audit.assert_awaited()


def test_stop_live_session_is_idempotent_once_stopped(client):
    test_client, _, _, _, session_repo, _, _, _, _, _, connector, _, _, _ = client
    connection_row = _connection_row()
    session = _session_row(connection_row, status="stopped")
    session.ended_at = datetime.now(timezone.utc)
    session_repo.get_for_user.return_value = session

    resp = test_client.post(f"/live/sessions/{session.id}/stop")

    assert resp.status_code == 200
    assert resp.json()["idempotent_replay"] is True
    connector.cancel_all_orders.assert_not_called()


def test_get_strategy_rebalance_preview_returns_targets_and_suggested_orders(client):
    test_client, _, strategy_repo, _, session_repo, _, _, _, _, historical_feed, connector, _, _, _ = client
    strategy = _strategy_row()
    strategy_repo.get_for_user.return_value = strategy
    strategy_repo.get_version.return_value = _strategy_version_row(
        version_id=strategy.current_version_id,
        symbols=["SPY", "QQQ", "IWM", "DIA"],
    )
    session = _session_row(_connection_row(), status="active")
    session.strategy_id = strategy.id
    session.orders = []
    session_repo.get_latest_for_strategy.return_value = session
    connector.get_positions.return_value = [
        {
            "symbol": "SPY",
            "quantity": Decimal("5"),
            "avg_cost": Decimal("130"),
            "current_price": Decimal("130"),
            "market_value": Decimal("650"),
            "unrealized_pnl": Decimal("0"),
            "unrealized_pnl_pct": 0.0,
            "side": "long",
        }
    ]

    resp = test_client.get(f"/live/strategies/{strategy.id}/rebalance-preview")

    assert resp.status_code == 200
    data = resp.json()
    assert data["strategy_id"] == str(strategy.id)
    assert data["preview_version_id"] == str(strategy.current_version_id)
    assert data["ranked_universe_size"] == 4
    assert data["selected_count"] == 1
    assert data["targets"][0]["symbol"] == "SPY"
    assert data["targets"][0]["rank"] == 1
    assert data["targets"][0]["target_quantity"] == pytest.approx(19)
    assert data["suggested_orders"][0]["symbol"] == "SPY"
    assert data["suggested_orders"][0]["side"] == "buy"
    assert data["suggested_orders"][0]["quantity"] == pytest.approx(14)
    assert data["operator_summary"]["headline"]
    assert data["operator_summary"]["summary"]
    historical_feed.get_bars.assert_awaited()


def test_get_strategy_rebalance_plan_auto_stages_when_enabled(client):
    test_client, _, strategy_repo, _, session_repo, plan_repo, guardrail_repo, _, _, historical_feed, connector, mock_audit, _, _ = client
    strategy = _strategy_row()
    strategy_repo.get_for_user.return_value = strategy
    strategy_repo.get_version.return_value = _strategy_version_row(
        version_id=strategy.current_version_id,
        symbols=["SPY", "QQQ", "IWM", "DIA"],
    )
    session = _session_row(_connection_row(), status="active")
    session.strategy_id = strategy.id
    session.orders = []
    session_repo.get_latest_for_strategy.return_value = session
    plan_repo.get_latest_for_strategy.return_value = None
    connector.get_positions.return_value = []
    guardrail_repo.get_for_strategy.return_value = SimpleNamespace(
        id=uuid4(),
        strategy_id=strategy.id,
        catastrophe_stop_pct=Decimal("12"),
        max_strategy_drawdown_pct=Decimal("18"),
        block_approval_on_broker_error=True,
        block_approval_with_open_orders=True,
        require_rebalance_confirmation=True,
        review_month_open_drift=True,
        auto_stage_rebalance_plans=True,
        auto_pause_on_breach=True,
        kill_switch_active=False,
        updated_at=datetime.now(timezone.utc),
    )

    resp = test_client.get(f"/live/strategies/{strategy.id}/rebalance-plan")

    assert resp.status_code == 200
    data = resp.json()["plan"]
    assert data["status"] == "staged"
    assert data["strategy_id"] == str(strategy.id)
    assert data["session_id"] == str(session.id)
    plan_repo.add.assert_awaited()
    historical_feed.get_bars.assert_awaited()
    mock_audit.assert_awaited()


def test_get_strategy_rebalance_preview_suppresses_within_month_trim_after_approved_plan(client):
    test_client, _, strategy_repo, _, session_repo, plan_repo, guardrail_repo, _, _, historical_feed, connector, _, _, _ = client
    strategy = _strategy_row()
    strategy_repo.get_for_user.return_value = strategy
    strategy_repo.get_version.return_value = _strategy_version_row(
        version_id=strategy.current_version_id,
        symbols=["SPY", "QQQ", "IWM", "DIA"],
    )
    session = _session_row(_connection_row(), status="active")
    session.strategy_id = strategy.id
    session.strategy_version_id = strategy.current_version_id
    session.orders = []
    session_repo.get_latest_for_strategy.return_value = session
    connector.get_account.return_value = {
        "id": "acct-1",
        "equity": Decimal("10500"),
        "cash": Decimal("8030"),
        "buying_power": Decimal("18000"),
        "portfolio_value": Decimal("10500"),
        "daytrade_count": 0,
        "pattern_day_trader": False,
        "paper": True,
    }
    connector.get_positions.return_value = [
        {
            "symbol": "SPY",
            "quantity": Decimal("19"),
            "avg_cost": Decimal("130"),
            "current_price": Decimal("130"),
            "market_value": Decimal("2470"),
            "unrealized_pnl": Decimal("0"),
            "unrealized_pnl_pct": 0.0,
            "side": "long",
        }
    ]
    guardrail_repo.get_for_strategy.return_value = SimpleNamespace(
        id=uuid4(),
        strategy_id=strategy.id,
        catastrophe_stop_pct=Decimal("12"),
        max_strategy_drawdown_pct=Decimal("18"),
        block_approval_on_broker_error=True,
        block_approval_with_open_orders=True,
        require_rebalance_confirmation=True,
        review_month_open_drift=True,
        auto_stage_rebalance_plans=True,
        auto_pause_on_breach=True,
        kill_switch_active=False,
        updated_at=datetime.now(timezone.utc),
    )
    approved_plan = SimpleNamespace(
        id=uuid4(),
        user_id=USER_ID,
        session_id=session.id,
        strategy_id=strategy.id,
        strategy_version_id=strategy.current_version_id,
        rebalance_month="2023-06",
        status="approved",
        snapshot_timestamp=datetime.now(timezone.utc),
        staged_at=datetime.now(timezone.utc),
        queued_at=None,
        queued_for_release_at=None,
        approved_at=datetime.now(timezone.utc),
        released_at=datetime.now(timezone.utc),
        rejected_at=None,
        rejection_reason=None,
        approval_error=None,
        release_error=None,
        data_granularity="1Day",
        ranked_universe_size=4,
        selected_count=1,
        target_position_pct=Decimal("25"),
        configured_symbols=["SPY", "QQQ", "IWM", "DIA"],
        missing_symbols=[],
        targets=[
            {
                "symbol": "SPY",
                "rank": 1,
                "momentum_score": 0.333333,
                "last_price": 130.0,
                "target_weight_pct": 25.0,
                "target_quantity": 19.0,
                "target_notional": 2470.0,
                "current_quantity": 0.0,
                "current_market_value": 0.0,
                "delta_quantity": 19.0,
            }
        ],
        notes=[],
        items=[
            SimpleNamespace(
                id=uuid4(),
                sequence=1,
                symbol="SPY",
                side="buy",
                quantity=Decimal("19"),
                reason="rebalance_to_target",
                current_quantity=Decimal("0"),
                target_quantity=Decimal("19"),
                last_price=Decimal("130"),
                status="submitted",
                submitted_order_id=str(uuid4()),
                submitted_at=datetime.now(timezone.utc),
                result_message=None,
                broker_order_id=str(uuid4()),
                submitted_order_status="filled",
            )
        ],
    )
    plan_repo.get_latest_for_strategy.return_value = approved_plan
    plan_repo.list_recent_for_strategy.return_value = [approved_plan]

    resp = test_client.get(f"/live/strategies/{strategy.id}/rebalance-preview")

    assert resp.status_code == 200
    data = resp.json()
    assert data["suggested_orders"] == []
    assert data["targets"][0]["symbol"] == "SPY"
    assert data["targets"][0]["target_quantity"] == pytest.approx(19)
    assert "already approved" in data["notes"][0].lower()
    historical_feed.get_bars.assert_awaited()


def test_get_strategy_rebalance_plan_does_not_auto_stage_new_trim_after_approved_plan(client):
    test_client, _, strategy_repo, _, session_repo, plan_repo, guardrail_repo, _, _, historical_feed, connector, mock_audit, _, _ = client
    strategy = _strategy_row()
    strategy_repo.get_for_user.return_value = strategy
    strategy_repo.get_version.return_value = _strategy_version_row(
        version_id=strategy.current_version_id,
        symbols=["SPY", "QQQ", "IWM", "DIA"],
    )
    session = _session_row(_connection_row(), status="active")
    session.strategy_id = strategy.id
    session.strategy_version_id = strategy.current_version_id
    session.orders = []
    session_repo.get_latest_for_strategy.return_value = session
    connector.get_account.return_value = {
        "id": "acct-1",
        "equity": Decimal("10500"),
        "cash": Decimal("8030"),
        "buying_power": Decimal("18000"),
        "portfolio_value": Decimal("10500"),
        "daytrade_count": 0,
        "pattern_day_trader": False,
        "paper": True,
    }
    connector.get_positions.return_value = [
        {
            "symbol": "SPY",
            "quantity": Decimal("19"),
            "avg_cost": Decimal("130"),
            "current_price": Decimal("130"),
            "market_value": Decimal("2470"),
            "unrealized_pnl": Decimal("0"),
            "unrealized_pnl_pct": 0.0,
            "side": "long",
        }
    ]
    guardrail_repo.get_for_strategy.return_value = SimpleNamespace(
        id=uuid4(),
        strategy_id=strategy.id,
        catastrophe_stop_pct=Decimal("12"),
        max_strategy_drawdown_pct=Decimal("18"),
        block_approval_on_broker_error=True,
        block_approval_with_open_orders=True,
        require_rebalance_confirmation=True,
        review_month_open_drift=True,
        auto_stage_rebalance_plans=True,
        auto_pause_on_breach=True,
        kill_switch_active=False,
        updated_at=datetime.now(timezone.utc),
    )
    approved_plan = SimpleNamespace(
        id=uuid4(),
        user_id=USER_ID,
        session_id=session.id,
        strategy_id=strategy.id,
        strategy_version_id=strategy.current_version_id,
        rebalance_month="2023-06",
        status="approved",
        snapshot_timestamp=datetime.now(timezone.utc),
        staged_at=datetime.now(timezone.utc),
        queued_at=None,
        queued_for_release_at=None,
        approved_at=datetime.now(timezone.utc),
        released_at=datetime.now(timezone.utc),
        rejected_at=None,
        rejection_reason=None,
        approval_error=None,
        release_error=None,
        data_granularity="1Day",
        ranked_universe_size=4,
        selected_count=1,
        target_position_pct=Decimal("25"),
        configured_symbols=["SPY", "QQQ", "IWM", "DIA"],
        missing_symbols=[],
        targets=[
            {
                "symbol": "SPY",
                "rank": 1,
                "momentum_score": 0.333333,
                "last_price": 130.0,
                "target_weight_pct": 25.0,
                "target_quantity": 19.0,
                "target_notional": 2470.0,
                "current_quantity": 0.0,
                "current_market_value": 0.0,
                "delta_quantity": 19.0,
            }
        ],
        notes=[],
        items=[
            SimpleNamespace(
                id=uuid4(),
                sequence=1,
                symbol="SPY",
                side="buy",
                quantity=Decimal("19"),
                reason="rebalance_to_target",
                current_quantity=Decimal("0"),
                target_quantity=Decimal("19"),
                last_price=Decimal("130"),
                status="submitted",
                submitted_order_id=str(uuid4()),
                submitted_at=datetime.now(timezone.utc),
                result_message=None,
                broker_order_id=str(uuid4()),
                submitted_order_status="filled",
            )
        ],
    )
    plan_repo.get_latest_for_strategy.return_value = approved_plan
    plan_repo.list_recent_for_strategy.return_value = [approved_plan]

    resp = test_client.get(f"/live/strategies/{strategy.id}/rebalance-plan")

    assert resp.status_code == 200
    data = resp.json()["plan"]
    assert data["status"] == "approved"
    assert data["session_id"] == str(session.id)
    assert len(data["items"]) == 1
    assert data["items"][0]["symbol"] == "SPY"
    plan_repo.add.assert_not_awaited()
    historical_feed.get_bars.assert_awaited()
    mock_audit.assert_not_awaited()


def test_get_strategy_rebalance_preview_rejects_non_momentum_strategies(client):
    test_client, _, strategy_repo, _, _, _, _, _, _, _, connector, _, _, _ = client
    strategy = _strategy_row()
    strategy.type = "breakout"
    strategy_repo.get_for_user.return_value = strategy

    resp = test_client.get(f"/live/strategies/{strategy.id}/rebalance-preview")

    assert resp.status_code == 409
    assert "momentum" in resp.json()["detail"].lower()


def test_stage_strategy_rebalance_persists_plan(client):
    test_client, _, strategy_repo, _, session_repo, plan_repo, _, _, _, historical_feed, connector, mock_audit, _, _ = client
    strategy = _strategy_row()
    strategy_repo.get_for_user.return_value = strategy
    strategy_repo.get_version.return_value = _strategy_version_row(
        version_id=strategy.current_version_id,
        symbols=["SPY", "QQQ", "IWM", "DIA"],
    )
    session = _session_row(_connection_row(), status="active")
    session.strategy_id = strategy.id
    session.orders = []
    session_repo.get_latest_for_strategy.return_value = session
    connector.get_positions.return_value = []

    resp = test_client.post(f"/live/strategies/{strategy.id}/rebalance-stage")

    assert resp.status_code == 201
    data = resp.json()["plan"]
    assert data["strategy_id"] == str(strategy.id)
    assert data["status"] == "staged"
    assert data["session_id"] == str(session.id)
    assert len(data["items"]) == 1
    assert data["items"][0]["symbol"] == "SPY"
    assert data["items"][0]["status"] == "staged"
    plan_repo.add.assert_awaited()
    historical_feed.get_bars.assert_awaited()
    mock_audit.assert_awaited()


def test_approve_rebalance_plan_submits_staged_orders(client):
    test_client, dummy_session, _, _, session_repo, plan_repo, _, _, order_repo, _, connector, mock_audit, _, mock_record_fill = client
    connection = _connection_row()
    session = _session_row(connection, status="active")
    session.orders = []
    session_repo.get_for_user.return_value = session
    order_repo.get_by_client_order_id.return_value = None

    item = SimpleNamespace(
        id=uuid4(),
        sequence=1,
        symbol="SPY",
        side="buy",
        quantity=Decimal("14"),
        reason="rebalance_to_target",
        current_quantity=Decimal("5"),
        target_quantity=Decimal("19"),
        last_price=Decimal("130"),
        status="staged",
        submitted_order_id=None,
        submitted_at=None,
        result_message=None,
    )
    plan = SimpleNamespace(
        id=uuid4(),
        user_id=USER_ID,
        session_id=session.id,
        strategy_id=uuid4(),
        strategy_version_id=uuid4(),
        status="staged",
        data_granularity="1Day",
        snapshot_timestamp=datetime.now(timezone.utc),
        rebalance_month="2023-06",
        ranked_universe_size=4,
        selected_count=1,
        target_position_pct=Decimal("25"),
        configured_symbols=["SPY", "QQQ", "IWM", "DIA"],
        missing_symbols=[],
        targets=[],
        notes=[],
        staged_at=datetime.now(timezone.utc),
        approved_at=None,
        rejected_at=None,
        rejection_reason=None,
        approval_error=None,
        items=[item],
    )
    plan_repo.get_for_user.return_value = plan

    with patch(
        "services.gateway.routers.live._is_regular_us_equity_session_open",
        return_value=True,
    ):
        resp = test_client.post(f"/live/rebalance-plans/{plan.id}/approve")

    assert resp.status_code == 200
    data = resp.json()["plan"]
    assert data["status"] == "approved"
    assert data["items"][0]["status"] == "submitted"
    assert order_repo.add.await_count == 1
    assert dummy_session.commit.await_count >= 2
    connector.submit_order.assert_called_once()
    mock_record_fill.assert_awaited()
    mock_audit.assert_awaited()


def test_approve_rebalance_plan_blocks_when_kill_switch_is_active(client):
    test_client, dummy_session, _, _, session_repo, plan_repo, guardrail_repo, snapshot_repo, _, _, _, mock_audit, _, _ = client
    connection = _connection_row()
    session = _session_row(connection, status="active")
    session.orders = []
    session_repo.get_for_user.return_value = session
    snapshot_repo.list_for_session.return_value = []
    guardrail_repo.get_for_strategy.return_value = SimpleNamespace(
        id=uuid4(),
        strategy_id=uuid4(),
        catastrophe_stop_pct=Decimal("12"),
        max_strategy_drawdown_pct=Decimal("18"),
        block_approval_on_broker_error=True,
        block_approval_with_open_orders=True,
        require_rebalance_confirmation=True,
        review_month_open_drift=True,
        auto_stage_rebalance_plans=False,
        auto_pause_on_breach=True,
        kill_switch_active=True,
        updated_at=datetime.now(timezone.utc),
    )

    item = SimpleNamespace(
        id=uuid4(),
        sequence=1,
        symbol="SPY",
        side="buy",
        quantity=Decimal("14"),
        reason="rebalance_to_target",
        current_quantity=Decimal("5"),
        target_quantity=Decimal("19"),
        last_price=Decimal("130"),
        status="staged",
        submitted_order_id=None,
        submitted_at=None,
        result_message=None,
    )
    plan = SimpleNamespace(
        id=uuid4(),
        user_id=USER_ID,
        session_id=session.id,
        strategy_id=uuid4(),
        strategy_version_id=uuid4(),
        status="staged",
        data_granularity="1Day",
        snapshot_timestamp=datetime.now(timezone.utc),
        rebalance_month="2023-06",
        ranked_universe_size=4,
        selected_count=1,
        target_position_pct=Decimal("25"),
        configured_symbols=["SPY", "QQQ", "IWM", "DIA"],
        missing_symbols=[],
        targets=[],
        notes=[],
        staged_at=datetime.now(timezone.utc),
        approved_at=None,
        rejected_at=None,
        rejection_reason=None,
        approval_error=None,
        items=[item],
    )
    plan_repo.get_for_user.return_value = plan

    with patch(
        "services.gateway.routers.live.alert_guardrail_blocked_rebalance",
        new=AsyncMock(return_value={"status": "sent"}),
    ) as mock_alert:
        resp = test_client.post(f"/live/rebalance-plans/{plan.id}/approve")

    assert resp.status_code == 409
    assert "manual_kill_switch" in resp.json()["detail"]
    assert plan.status == "approval_failed"
    assert plan.approval_error == "manual_kill_switch"
    assert session.status == "paused"
    mock_audit.assert_awaited()
    mock_alert.assert_awaited_once()
    assert dummy_session.commit.await_count >= 1


def test_approve_rebalance_plan_blocks_after_hours_equity_orders(client):
    test_client, dummy_session, _, _, session_repo, plan_repo, guardrail_repo, snapshot_repo, _, _, connector, mock_audit, _, _ = client
    connection = _connection_row()
    session = _session_row(connection, status="active")
    session.orders = []
    session_repo.get_for_user.return_value = session
    snapshot_repo.list_for_session.return_value = []
    guardrail_repo.get_for_strategy.return_value = SimpleNamespace(
        id=uuid4(),
        strategy_id=uuid4(),
        catastrophe_stop_pct=Decimal("12"),
        max_strategy_drawdown_pct=Decimal("18"),
        block_approval_on_broker_error=True,
        block_approval_with_open_orders=True,
        block_after_hours_equity_rebalance=True,
        require_rebalance_confirmation=True,
        review_month_open_drift=True,
        auto_stage_rebalance_plans=False,
        auto_pause_on_breach=True,
        kill_switch_active=False,
        updated_at=datetime.now(timezone.utc),
    )

    item = SimpleNamespace(
        id=uuid4(),
        sequence=1,
        symbol="SPY",
        side="buy",
        quantity=Decimal("14"),
        reason="rebalance_to_target",
        current_quantity=Decimal("5"),
        target_quantity=Decimal("19"),
        last_price=Decimal("130"),
        status="staged",
        submitted_order_id=None,
        submitted_at=None,
        result_message=None,
    )
    plan = SimpleNamespace(
        id=uuid4(),
        user_id=USER_ID,
        session_id=session.id,
        strategy_id=uuid4(),
        strategy_version_id=uuid4(),
        status="staged",
        data_granularity="1Day",
        snapshot_timestamp=datetime.now(timezone.utc),
        rebalance_month="2023-06",
        ranked_universe_size=4,
        selected_count=1,
        target_position_pct=Decimal("25"),
        configured_symbols=["SPY", "QQQ", "IWM", "DIA"],
        missing_symbols=[],
        targets=[],
        notes=[],
        staged_at=datetime.now(timezone.utc),
        approved_at=None,
        rejected_at=None,
        rejection_reason=None,
        approval_error=None,
        items=[item],
    )
    plan_repo.get_for_user.return_value = plan

    with patch(
        "services.gateway.routers.live._is_regular_us_equity_session_open",
        return_value=False,
    ):
        resp = test_client.post(f"/live/rebalance-plans/{plan.id}/approve")

    assert resp.status_code == 200
    data = resp.json()["plan"]
    assert data["status"] == "queued_for_open"
    assert plan.status == "queued_for_open"
    assert item.status == "queued"
    assert item.result_message == "queued_for_next_open"
    connector.submit_order.assert_not_called()
    mock_audit.assert_awaited()
    assert dummy_session.commit.await_count >= 1


def test_reject_rebalance_plan_marks_plan_rejected(client):
    test_client, _, _, _, _, plan_repo, _, _, _, _, _, mock_audit, _, _ = client
    plan = SimpleNamespace(
        id=uuid4(),
        user_id=USER_ID,
        session_id=uuid4(),
        strategy_id=uuid4(),
        strategy_version_id=uuid4(),
        status="staged",
        data_granularity="1Day",
        snapshot_timestamp=datetime.now(timezone.utc),
        rebalance_month="2023-06",
        ranked_universe_size=4,
        selected_count=1,
        target_position_pct=Decimal("25"),
        configured_symbols=["SPY", "QQQ"],
        missing_symbols=[],
        targets=[],
        notes=[],
        staged_at=datetime.now(timezone.utc),
        approved_at=None,
        rejected_at=None,
        rejection_reason=None,
        approval_error=None,
        items=[],
    )
    plan_repo.get_for_user.return_value = plan

    resp = test_client.post(f"/live/rebalance-plans/{plan.id}/reject", json={"reason": "operator_review"})

    assert resp.status_code == 200
    data = resp.json()["plan"]
    assert data["status"] == "rejected"
    assert data["rejection_reason"] == "operator_review"
    mock_audit.assert_awaited()
