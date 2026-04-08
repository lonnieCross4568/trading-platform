"""Tests for live runtime snapshot and fill persistence helpers."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest

from services.gateway.runtime_persistence import (
    persist_portfolio_snapshot,
    record_fill_from_broker_delta,
)

USER_ID = UUID("00000000-0000-0000-0000-000000000001")


def _session_row():
    return SimpleNamespace(
        id=uuid4(),
        broker_connection_id=uuid4(),
        strategy_id=uuid4(),
        strategy_version_id=uuid4(),
    )


@pytest.mark.asyncio
async def test_persist_portfolio_snapshot_adds_new_snapshot_when_none_exists():
    db = MagicMock()
    session = _session_row()

    with patch("services.gateway.runtime_persistence.LivePortfolioSnapshotRepository") as MockRepo:
        repo = MagicMock()
        repo.get_latest_for_session = AsyncMock(return_value=None)
        repo.add = AsyncMock(side_effect=lambda row: row)
        MockRepo.return_value = repo

        row = await persist_portfolio_snapshot(
            db=db,
            user_id=USER_ID,
            session_row=session,
            account_snapshot={
                "equity": Decimal("10000"),
                "cash": Decimal("4000"),
                "buying_power": Decimal("18000"),
                "portfolio_value": Decimal("10000"),
            },
            positions=[
                {
                    "symbol": "SPY",
                    "unrealized_pnl": Decimal("125"),
                }
            ],
            runtime_metrics={
                "gross_market_value": Decimal("6000"),
                "net_market_value": Decimal("6000"),
                "open_position_count": 1,
                "open_order_count": 1,
            },
            open_orders=[{"symbol": "SPY"}],
            force=False,
        )

        assert row is not None
        assert row.session_id == session.id
        assert row.unrealized_pnl == Decimal("125")
        repo.add.assert_awaited_once()


@pytest.mark.asyncio
async def test_persist_portfolio_snapshot_skips_duplicate_inside_throttle_window():
    db = MagicMock()
    session = _session_row()
    now = datetime.now(timezone.utc)

    latest = SimpleNamespace(
        snapshot_at=now - timedelta(seconds=15),
        equity=Decimal("10000"),
        cash=Decimal("4000"),
        buying_power=Decimal("18000"),
        portfolio_value=Decimal("10000"),
        gross_market_value=Decimal("6000"),
        net_market_value=Decimal("6000"),
        unrealized_pnl=Decimal("125"),
        open_position_count=1,
        open_order_count=1,
    )

    with patch("services.gateway.runtime_persistence.LivePortfolioSnapshotRepository") as MockRepo:
        repo = MagicMock()
        repo.get_latest_for_session = AsyncMock(return_value=latest)
        repo.add = AsyncMock()
        MockRepo.return_value = repo

        row = await persist_portfolio_snapshot(
            db=db,
            user_id=USER_ID,
            session_row=session,
            account_snapshot={
                "equity": Decimal("10000"),
                "cash": Decimal("4000"),
                "buying_power": Decimal("18000"),
                "portfolio_value": Decimal("10000"),
            },
            positions=[
                {
                    "symbol": "SPY",
                    "unrealized_pnl": Decimal("125"),
                }
            ],
            runtime_metrics={
                "gross_market_value": Decimal("6000"),
                "net_market_value": Decimal("6000"),
                "open_position_count": 1,
                "open_order_count": 1,
            },
            open_orders=[{"symbol": "SPY"}],
            force=False,
        )

        assert row is None
        repo.add.assert_not_called()


@pytest.mark.asyncio
async def test_record_fill_from_broker_delta_derives_incremental_price():
    db = MagicMock()
    session = _session_row()
    order = SimpleNamespace(
        id=uuid4(),
        broker_order_id="broker-123",
        symbol="SPY",
        side="buy",
    )
    fill_time = datetime.now(timezone.utc)

    with patch("services.gateway.runtime_persistence.LiveFillRepository") as MockRepo:
        repo = MagicMock()
        repo.get_by_cumulative_quantity = AsyncMock(return_value=None)
        repo.add = AsyncMock(side_effect=lambda row: row)
        MockRepo.return_value = repo

        row = await record_fill_from_broker_delta(
            db=db,
            user_id=USER_ID,
            session_row=session,
            order_row=order,
            previous_filled_quantity=Decimal("5"),
            previous_avg_fill_price=Decimal("100"),
            broker_snapshot={
                "filled_quantity": Decimal("10"),
                "avg_fill_price": Decimal("101"),
                "filled_at": fill_time,
            },
        )

        assert row is not None
        assert row.quantity == Decimal("5")
        assert row.price == Decimal("102")
        assert row.notional == Decimal("510")
        assert row.filled_at == fill_time
        repo.add.assert_awaited_once()
