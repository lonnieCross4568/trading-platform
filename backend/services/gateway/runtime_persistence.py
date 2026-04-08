"""Shared helpers for persisting live portfolio snapshots and fills."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from core.audit import to_jsonable
from core.orm_models import LiveFillRow, LivePortfolioSnapshotRow, LiveSessionRow, OrderRow
from core.repositories.live_fill_repository import LiveFillRepository
from core.repositories.live_portfolio_snapshot_repository import LivePortfolioSnapshotRepository

_SNAPSHOT_MIN_INTERVAL = timedelta(seconds=60)
_DECIMAL_TOLERANCE = Decimal("0.00000001")


def _to_decimal(value: Any) -> Decimal:
    try:
        return Decimal(str(value))
    except Exception:
        return Decimal("0")


def _unrealized_pnl_total(positions: list[dict[str, Any]]) -> Decimal:
    total = Decimal("0")
    for position in positions:
        total += _to_decimal(position.get("unrealized_pnl"))
    return total


def _snapshot_materially_changed(
    snapshot_row: LivePortfolioSnapshotRow,
    *,
    equity: Decimal,
    cash: Decimal,
    buying_power: Decimal,
    portfolio_value: Decimal,
    gross_market_value: Decimal,
    net_market_value: Decimal,
    unrealized_pnl: Decimal,
    open_position_count: int,
    open_order_count: int,
) -> bool:
    return any(
        abs(current - previous) > _DECIMAL_TOLERANCE
        for current, previous in (
            (equity, _to_decimal(snapshot_row.equity)),
            (cash, _to_decimal(snapshot_row.cash)),
            (buying_power, _to_decimal(snapshot_row.buying_power)),
            (portfolio_value, _to_decimal(snapshot_row.portfolio_value)),
            (gross_market_value, _to_decimal(snapshot_row.gross_market_value)),
            (net_market_value, _to_decimal(snapshot_row.net_market_value)),
            (unrealized_pnl, _to_decimal(snapshot_row.unrealized_pnl)),
        )
    ) or open_position_count != int(snapshot_row.open_position_count) or open_order_count != int(snapshot_row.open_order_count)


async def persist_portfolio_snapshot(
    *,
    db: AsyncSession,
    user_id: uuid.UUID,
    session_row: LiveSessionRow,
    account_snapshot: dict[str, Any] | None,
    positions: list[dict[str, Any]],
    runtime_metrics: dict[str, Any],
    open_orders: list[dict[str, Any]],
    force: bool = False,
) -> LivePortfolioSnapshotRow | None:
    if account_snapshot is None:
        return None

    snapshot_repo = LivePortfolioSnapshotRepository(db)
    latest = await snapshot_repo.get_latest_for_session(session_row.id)

    now = datetime.now(timezone.utc)
    equity = _to_decimal(account_snapshot.get("equity"))
    cash = _to_decimal(account_snapshot.get("cash"))
    buying_power = _to_decimal(account_snapshot.get("buying_power"))
    portfolio_value = _to_decimal(account_snapshot.get("portfolio_value")) or equity
    gross_market_value = _to_decimal(runtime_metrics.get("gross_market_value"))
    net_market_value = _to_decimal(runtime_metrics.get("net_market_value"))
    unrealized_pnl = _unrealized_pnl_total(positions)
    open_position_count = int(runtime_metrics.get("open_position_count") or len(positions))
    open_order_count = int(runtime_metrics.get("open_order_count") or len(open_orders))

    if (
        not force
        and latest is not None
        and latest.snapshot_at is not None
        and (now - latest.snapshot_at) < _SNAPSHOT_MIN_INTERVAL
        and not _snapshot_materially_changed(
            latest,
            equity=equity,
            cash=cash,
            buying_power=buying_power,
            portfolio_value=portfolio_value,
            gross_market_value=gross_market_value,
            net_market_value=net_market_value,
            unrealized_pnl=unrealized_pnl,
            open_position_count=open_position_count,
            open_order_count=open_order_count,
        )
    ):
        return None

    row = LivePortfolioSnapshotRow(
        id=uuid.uuid4(),
        user_id=user_id,
        session_id=session_row.id,
        broker_connection_id=session_row.broker_connection_id,
        strategy_id=session_row.strategy_id,
        strategy_version_id=session_row.strategy_version_id,
        account=to_jsonable(account_snapshot),
        positions=to_jsonable(positions),
        metrics=to_jsonable(runtime_metrics),
        equity=equity,
        cash=cash,
        buying_power=buying_power,
        portfolio_value=portfolio_value,
        gross_market_value=gross_market_value,
        net_market_value=net_market_value,
        unrealized_pnl=unrealized_pnl,
        open_position_count=open_position_count,
        open_order_count=open_order_count,
        snapshot_at=now,
    )
    await snapshot_repo.add(row)
    return row


def _resolve_fill_price(
    *,
    previous_filled_quantity: Decimal,
    previous_avg_fill_price: Decimal,
    new_filled_quantity: Decimal,
    new_avg_fill_price: Decimal,
    delta_quantity: Decimal,
) -> Decimal:
    if delta_quantity <= 0:
        return Decimal("0")
    if previous_filled_quantity > 0 and previous_avg_fill_price > 0 and new_avg_fill_price > 0:
        delta_notional = (new_filled_quantity * new_avg_fill_price) - (
            previous_filled_quantity * previous_avg_fill_price
        )
        if delta_notional > 0:
            return delta_notional / delta_quantity
    if new_avg_fill_price > 0:
        return new_avg_fill_price
    if previous_avg_fill_price > 0:
        return previous_avg_fill_price
    return Decimal("0")


async def record_fill_from_broker_delta(
    *,
    db: AsyncSession,
    user_id: uuid.UUID,
    session_row: LiveSessionRow,
    order_row: OrderRow,
    previous_filled_quantity: Decimal,
    previous_avg_fill_price: Decimal,
    broker_snapshot: dict[str, Any] | None,
) -> LiveFillRow | None:
    if broker_snapshot is None:
        return None

    new_filled_quantity = _to_decimal(broker_snapshot.get("filled_quantity"))
    if new_filled_quantity <= previous_filled_quantity + _DECIMAL_TOLERANCE:
        return None

    fill_repo = LiveFillRepository(db)
    existing = await fill_repo.get_by_cumulative_quantity(
        order_id=order_row.id,
        cumulative_quantity=new_filled_quantity,
    )
    if existing is not None:
        return existing

    delta_quantity = new_filled_quantity - previous_filled_quantity
    new_avg_fill_price = _to_decimal(broker_snapshot.get("avg_fill_price"))
    fill_price = _resolve_fill_price(
        previous_filled_quantity=previous_filled_quantity,
        previous_avg_fill_price=previous_avg_fill_price,
        new_filled_quantity=new_filled_quantity,
        new_avg_fill_price=new_avg_fill_price,
        delta_quantity=delta_quantity,
    )
    filled_at = broker_snapshot.get("filled_at") or broker_snapshot.get("submitted_at") or datetime.now(timezone.utc)
    if filled_at.tzinfo is None:
        filled_at = filled_at.replace(tzinfo=timezone.utc)

    row = LiveFillRow(
        id=uuid.uuid4(),
        user_id=user_id,
        session_id=session_row.id,
        order_id=order_row.id,
        broker_connection_id=session_row.broker_connection_id,
        strategy_id=session_row.strategy_id,
        strategy_version_id=session_row.strategy_version_id,
        broker_order_id=order_row.broker_order_id,
        symbol=order_row.symbol,
        side=order_row.side,
        quantity=delta_quantity,
        price=fill_price,
        notional=delta_quantity * fill_price,
        cumulative_quantity=new_filled_quantity,
        cumulative_avg_fill_price=new_avg_fill_price if new_avg_fill_price > 0 else None,
        filled_at=filled_at,
        observed_at=datetime.now(timezone.utc),
    )
    await fill_repo.add(row)
    return row
