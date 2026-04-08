"""Portfolio endpoints — aggregate live account, position, and exposure views."""
from __future__ import annotations

from decimal import Decimal
from datetime import date, datetime
from typing import Annotated, Any
from uuid import UUID
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from core.audit import to_jsonable
from core.config import get_settings
from core.db import get_db
from core.repositories.live_fill_repository import LiveFillRepository
from core.repositories.live_portfolio_snapshot_repository import LivePortfolioSnapshotRepository
from core.repositories.live_session_repository import LiveSessionRepository
from core.repositories.strategy_repository import StrategyRepository
from ..runtime_persistence import persist_portfolio_snapshot
from .live import (
    _OPEN_ORDER_STATUSES,
    _SESSION_STATUSES_WITH_BROKER_RUNTIME,
    _fetch_broker_runtime_snapshot,
    _parse_user_id,
    _runtime_metrics,
    _sync_session_orders_from_broker,
)
from ..middleware.auth import get_current_user

router = APIRouter()
settings = get_settings()


def _to_decimal(value: Any) -> Decimal:
    try:
        return Decimal(str(value))
    except Exception:
        return Decimal("0")


def _asset_class_for_symbol(symbol: str) -> str:
    return "Crypto" if "/" in symbol else "Equity"


def _as_position_row(
    *,
    account_label: str,
    strategy_label: str,
    position: dict[str, Any],
    total_portfolio_value: Decimal,
) -> dict[str, Any]:
    market_value = abs(_to_decimal(position.get("market_value")))
    exposure_pct = (
        float((market_value / total_portfolio_value) * Decimal("100"))
        if total_portfolio_value > 0
        else 0.0
    )
    side = str(position.get("side", "long")).strip().lower()
    return {
        "symbol": str(position.get("symbol", "")).strip().upper(),
        "side": "Long" if side != "short" else "Short",
        "strategy": strategy_label,
        "account": account_label,
        "quantity": to_jsonable(position.get("quantity")),
        "markPrice": to_jsonable(position.get("current_price")),
        "marketValue": to_jsonable(position.get("market_value")),
        "pnlPct": float(position.get("unrealized_pnl_pct") or 0) * 100.0,
        "pnlValue": to_jsonable(position.get("unrealized_pnl")),
        "status": "shared" if strategy_label.startswith("Shared book") else "open",
        "exposurePct": exposure_pct,
        "assetClass": _asset_class_for_symbol(str(position.get("symbol", "")).strip().upper()),
    }


def _empty_summary() -> dict[str, Any]:
    return {
        "total_equity": 0.0,
        "total_cash": 0.0,
        "total_buying_power": 0.0,
        "total_portfolio_value": 0.0,
        "total_unrealized_pnl": 0.0,
        "total_gross_market_value": 0.0,
        "total_net_market_value": 0.0,
        "gross_exposure_pct": 0.0,
        "net_exposure_pct": 0.0,
        "num_positions": 0,
        "num_active_sessions": 0,
        "num_accounts": 0,
        "num_open_orders": 0,
        "accounts": [],
        "positions": [],
        "allocation": [],
        "largest_position": None,
        "broker_error_count": 0,
        "avg_daily_profit": 0.0,
        "avg_daily_return_pct": 0.0,
        "daily_observation_count": 0,
        "today_pnl": 0.0,
        "today_return_pct": 0.0,
    }


def _portfolio_reporting_zone() -> ZoneInfo:
    try:
        return ZoneInfo(settings.portfolio_reporting_timezone)
    except Exception:
        return ZoneInfo("UTC")


def _daily_close_equity_series(snapshots: list[Any]) -> list[tuple[date, Decimal]]:
    closes_by_day: dict[date, Decimal] = {}
    reporting_zone = _portfolio_reporting_zone()
    ordered = sorted(
        list(snapshots or []),
        key=lambda snapshot: (
            snapshot.snapshot_at.isoformat() if getattr(snapshot, "snapshot_at", None) else "",
            str(getattr(snapshot, "id", "")),
        ),
    )
    for snapshot in ordered:
        snapshot_at = getattr(snapshot, "snapshot_at", None)
        if snapshot_at is None:
            continue
        if snapshot_at.tzinfo is None:
            snapshot_at = snapshot_at.replace(tzinfo=ZoneInfo("UTC"))
        closes_by_day[snapshot_at.astimezone(reporting_zone).date()] = _to_decimal(
            getattr(snapshot, "equity", 0)
        )
    return sorted(closes_by_day.items(), key=lambda item: item[0])


def _first_equity_for_reporting_day(
    snapshots: list[Any],
    reporting_day: date,
) -> Decimal | None:
    reporting_zone = _portfolio_reporting_zone()
    ordered = sorted(
        list(snapshots or []),
        key=lambda snapshot: (
            snapshot.snapshot_at.isoformat() if getattr(snapshot, "snapshot_at", None) else "",
            str(getattr(snapshot, "id", "")),
        ),
    )
    for snapshot in ordered:
        snapshot_at = getattr(snapshot, "snapshot_at", None)
        if snapshot_at is None:
            continue
        if snapshot_at.tzinfo is None:
            snapshot_at = snapshot_at.replace(tzinfo=ZoneInfo("UTC"))
        if snapshot_at.astimezone(reporting_zone).date() == reporting_day:
            return _to_decimal(getattr(snapshot, "equity", 0))
    return None


def _snapshot_to_dict(snapshot_row) -> dict[str, Any]:
    return {
        "id": str(snapshot_row.id),
        "session_id": str(snapshot_row.session_id),
        "broker_connection_id": str(snapshot_row.broker_connection_id),
        "strategy_id": str(snapshot_row.strategy_id) if snapshot_row.strategy_id else None,
        "strategy_version_id": str(snapshot_row.strategy_version_id) if snapshot_row.strategy_version_id else None,
        "snapshot_at": snapshot_row.snapshot_at.isoformat() if snapshot_row.snapshot_at else None,
        "equity": to_jsonable(snapshot_row.equity),
        "cash": to_jsonable(snapshot_row.cash),
        "buying_power": to_jsonable(snapshot_row.buying_power),
        "portfolio_value": to_jsonable(snapshot_row.portfolio_value),
        "gross_market_value": to_jsonable(snapshot_row.gross_market_value),
        "net_market_value": to_jsonable(snapshot_row.net_market_value),
        "unrealized_pnl": to_jsonable(snapshot_row.unrealized_pnl),
        "open_position_count": snapshot_row.open_position_count,
        "open_order_count": snapshot_row.open_order_count,
        "account": to_jsonable(snapshot_row.account),
        "positions": to_jsonable(snapshot_row.positions),
        "metrics": to_jsonable(snapshot_row.metrics),
    }


def _fill_to_dict(fill_row) -> dict[str, Any]:
    return {
        "id": str(fill_row.id),
        "session_id": str(fill_row.session_id),
        "order_id": str(fill_row.order_id),
        "broker_connection_id": str(fill_row.broker_connection_id),
        "strategy_id": str(fill_row.strategy_id) if fill_row.strategy_id else None,
        "strategy_version_id": str(fill_row.strategy_version_id) if fill_row.strategy_version_id else None,
        "broker_order_id": fill_row.broker_order_id,
        "symbol": fill_row.symbol,
        "side": fill_row.side,
        "quantity": to_jsonable(fill_row.quantity),
        "price": to_jsonable(fill_row.price),
        "notional": to_jsonable(fill_row.notional),
        "cumulative_quantity": to_jsonable(fill_row.cumulative_quantity),
        "cumulative_avg_fill_price": to_jsonable(fill_row.cumulative_avg_fill_price),
        "liquidity_type": fill_row.liquidity_type,
        "filled_at": fill_row.filled_at.isoformat() if fill_row.filled_at else None,
        "observed_at": fill_row.observed_at.isoformat() if fill_row.observed_at else None,
    }


@router.get("/summary")
async def get_portfolio_summary(
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    """
    Aggregate current portfolio state across active paper/live sessions.

    Important implementation note:
    positions and account equity are deduplicated by broker connection so the
    same paper account is not double-counted when multiple strategy sessions
    share it.
    """
    uid = _parse_user_id(user_id)
    session_repo = LiveSessionRepository(db)
    strategy_repo = StrategyRepository(db)
    snapshot_repo = LivePortfolioSnapshotRepository(db)

    sessions = await session_repo.list_for_user(uid)
    active_sessions = [
        session for session in sessions
        if session.status in _SESSION_STATUSES_WITH_BROKER_RUNTIME
    ]
    if not active_sessions:
        return _empty_summary()

    for session in active_sessions:
        await _sync_session_orders_from_broker(
            db=db,
            user_id=uid,
            session_row=session,
        )

    strategies = await strategy_repo.list_for_user(uid)
    strategy_map = {strategy.id: strategy for strategy in strategies}

    grouped_sessions: dict[str, list[Any]] = {}
    for session in active_sessions:
        grouped_sessions.setdefault(str(session.broker_connection_id), []).append(session)

    total_equity = Decimal("0")
    total_cash = Decimal("0")
    total_buying_power = Decimal("0")
    total_portfolio_value = Decimal("0")
    total_unrealized_pnl = Decimal("0")
    total_gross_market_value = Decimal("0")
    total_net_market_value = Decimal("0")
    total_open_orders = 0
    broker_error_count = 0
    positions_rows: list[dict[str, Any]] = []
    account_rows: list[dict[str, Any]] = []
    allocation_totals: dict[str, Decimal] = {
        "Cash": Decimal("0"),
        "Equity": Decimal("0"),
        "Crypto": Decimal("0"),
        "Short Exposure": Decimal("0"),
    }
    largest_position: dict[str, Any] | None = None
    aggregate_daily_profit_by_date: dict[date, Decimal] = {}
    aggregate_daily_base_by_date: dict[date, Decimal] = {}
    today_profit_total = Decimal("0")
    today_base_total = Decimal("0")
    reporting_zone = _portfolio_reporting_zone()
    reporting_day_now = datetime.now(reporting_zone).date()

    for grouped in grouped_sessions.values():
        primary_session = grouped[0]
        account_snapshot, positions, broker_error = _fetch_broker_runtime_snapshot(primary_session)
        if broker_error:
            broker_error_count += 1

        linked_strategy_names = sorted(
            {
                strategy_map[session.strategy_id].name
                for session in grouped
                if session.strategy_id in strategy_map
            }
        )
        strategy_label = (
            linked_strategy_names[0]
            if len(linked_strategy_names) == 1
            else f"Shared book ({len(linked_strategy_names) or len(grouped)} sessions)"
        )
        persisted_snapshots = await snapshot_repo.list_for_session(
            session_id=primary_session.id,
            limit=720,
        )
        daily_closes = _daily_close_equity_series(persisted_snapshots)
        for index in range(1, len(daily_closes)):
            observation_day, equity = daily_closes[index]
            _previous_day, previous_equity = daily_closes[index - 1]
            if previous_equity <= 0:
                continue
            aggregate_daily_profit_by_date[observation_day] = (
                aggregate_daily_profit_by_date.get(observation_day, Decimal("0"))
                + (equity - previous_equity)
            )
            aggregate_daily_base_by_date[observation_day] = (
                aggregate_daily_base_by_date.get(observation_day, Decimal("0"))
                + previous_equity
            )
        account_equity = _to_decimal(account_snapshot.get("equity")) if account_snapshot else Decimal("0")
        today_base = _first_equity_for_reporting_day(persisted_snapshots, reporting_day_now)
        if today_base is not None and today_base > 0 and account_equity > 0:
            today_base_total += today_base
            today_profit_total += account_equity - today_base
        account_label = f"{primary_session.broker_connection.broker.upper()} · {primary_session.broker_connection.account_id}"
        gross_market_value = Decimal("0")
        net_market_value = Decimal("0")
        unrealized_pnl = Decimal("0")

        for position in positions:
            symbol = str(position.get("symbol", "")).strip().upper()
            market_value = _to_decimal(position.get("market_value"))
            abs_market_value = abs(market_value)
            pnl_value = _to_decimal(position.get("unrealized_pnl"))
            side = str(position.get("side", "long")).strip().lower()

            gross_market_value += abs_market_value
            net_market_value += -abs_market_value if side == "short" else abs_market_value
            unrealized_pnl += pnl_value

            asset_class = _asset_class_for_symbol(symbol)
            if side == "short":
                allocation_totals["Short Exposure"] += abs_market_value
            elif asset_class == "Crypto":
                allocation_totals["Crypto"] += abs_market_value
            else:
                allocation_totals["Equity"] += abs_market_value

        account_cash = _to_decimal(account_snapshot.get("cash")) if account_snapshot else Decimal("0")
        account_buying_power = _to_decimal(account_snapshot.get("buying_power")) if account_snapshot else Decimal("0")
        account_portfolio_value = _to_decimal(account_snapshot.get("portfolio_value")) if account_snapshot else account_equity
        allocation_totals["Cash"] += max(account_cash, Decimal("0"))

        open_order_count = sum(
            1
            for session in grouped
            for order in list(getattr(session, "orders", []) or [])
            if getattr(order, "status", None) in _OPEN_ORDER_STATUSES
        )

        for session in grouped:
            session_open_orders = [
                {
                    "id": str(order.id),
                    "symbol": order.symbol,
                    "status": order.status,
                }
                for order in list(getattr(session, "orders", []) or [])
                if getattr(order, "status", None) in _OPEN_ORDER_STATUSES
            ]
            runtime_metrics = _runtime_metrics(
                configured_symbols=[],
                positions=positions,
                open_orders=session_open_orders,
                account=account_snapshot,
            )
            await persist_portfolio_snapshot(
                db=db,
                user_id=uid,
                session_row=session,
                account_snapshot=account_snapshot,
                positions=positions,
                runtime_metrics=runtime_metrics,
                open_orders=session_open_orders,
            )

        total_equity += account_equity
        total_cash += account_cash
        total_buying_power += account_buying_power
        total_portfolio_value += account_portfolio_value
        total_unrealized_pnl += unrealized_pnl
        total_gross_market_value += gross_market_value
        total_net_market_value += net_market_value
        total_open_orders += open_order_count

        account_rows.append({
            "connection_id": str(primary_session.broker_connection_id),
            "account_id": primary_session.broker_connection.account_id,
            "broker": primary_session.broker_connection.broker,
            "paper_trading": primary_session.broker_connection.paper_trading,
            "status": primary_session.status,
            "linked_session_count": len(grouped),
            "linked_strategies": linked_strategy_names,
            "equity": to_jsonable(account_equity),
            "cash": to_jsonable(account_cash),
            "buying_power": to_jsonable(account_buying_power),
            "portfolio_value": to_jsonable(account_portfolio_value),
            "gross_market_value": to_jsonable(gross_market_value),
            "net_market_value": to_jsonable(net_market_value),
            "gross_exposure_pct": float((gross_market_value / account_equity) * Decimal("100")) if account_equity > 0 else 0.0,
            "net_exposure_pct": float((net_market_value / account_equity) * Decimal("100")) if account_equity > 0 else 0.0,
            "open_position_count": len(positions),
            "open_order_count": open_order_count,
            "broker_error": broker_error,
        })

        for position in positions:
            row = _as_position_row(
                account_label=account_label,
                strategy_label=strategy_label,
                position=position,
                total_portfolio_value=total_portfolio_value + account_portfolio_value,
            )
            positions_rows.append(row)
            if largest_position is None or _to_decimal(row["marketValue"]) > _to_decimal(largest_position["marketValue"]):
                largest_position = row

    portfolio_base = total_portfolio_value if total_portfolio_value > 0 else total_equity
    if portfolio_base > 0:
        for row in positions_rows:
            row["exposurePct"] = float((_to_decimal(row["marketValue"]) / portfolio_base) * Decimal("100"))

    if largest_position is not None:
        largest_position = {
            **largest_position,
            "weightPct": float((_to_decimal(largest_position["marketValue"]) / portfolio_base) * Decimal("100")) if portfolio_base > 0 else 0.0,
        }

    allocation = [
        {"label": label, "value": to_jsonable(value)}
        for label, value in allocation_totals.items()
        if value > 0
    ]

    observed_days = sorted(
        day
        for day, base in aggregate_daily_base_by_date.items()
        if base > 0 and day in aggregate_daily_profit_by_date
    )
    avg_daily_profit = (
        sum((aggregate_daily_profit_by_date[day] for day in observed_days), Decimal("0"))
        / Decimal(len(observed_days))
        if observed_days
        else Decimal("0")
    )
    avg_daily_return_pct = (
        sum(
            (
                (aggregate_daily_profit_by_date[day] / aggregate_daily_base_by_date[day]) * Decimal("100")
                for day in observed_days
            ),
            Decimal("0"),
        )
        / Decimal(len(observed_days))
        if observed_days
        else Decimal("0")
    )
    today_return_pct = (
        (today_profit_total / today_base_total) * Decimal("100")
        if today_base_total > 0
        else Decimal("0")
    )

    positions_rows.sort(key=lambda row: _to_decimal(row["marketValue"]), reverse=True)
    account_rows.sort(key=lambda row: _to_decimal(row["equity"]), reverse=True)

    return {
        "total_equity": to_jsonable(total_equity),
        "total_cash": to_jsonable(total_cash),
        "total_buying_power": to_jsonable(total_buying_power),
        "total_portfolio_value": to_jsonable(total_portfolio_value),
        "total_unrealized_pnl": to_jsonable(total_unrealized_pnl),
        "total_gross_market_value": to_jsonable(total_gross_market_value),
        "total_net_market_value": to_jsonable(total_net_market_value),
        "gross_exposure_pct": float((total_gross_market_value / total_equity) * Decimal("100")) if total_equity > 0 else 0.0,
        "net_exposure_pct": float((total_net_market_value / total_equity) * Decimal("100")) if total_equity > 0 else 0.0,
        "num_positions": len(positions_rows),
        "num_active_sessions": len(active_sessions),
        "num_accounts": len(account_rows),
        "num_open_orders": total_open_orders,
        "accounts": account_rows,
        "positions": positions_rows,
        "allocation": allocation,
        "largest_position": largest_position,
        "broker_error_count": broker_error_count,
        "avg_daily_profit": to_jsonable(avg_daily_profit),
        "avg_daily_return_pct": float(avg_daily_return_pct),
        "daily_observation_count": len(observed_days),
        "today_pnl": to_jsonable(today_profit_total),
        "today_return_pct": float(today_return_pct),
    }


@router.get("/sessions/{session_id}/positions")
async def get_positions(
    session_id: UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[dict]:
    """All open positions visible to the broker account backing a live session."""
    uid = _parse_user_id(user_id)
    session_repo = LiveSessionRepository(db)
    session_row = await session_repo.get_for_user(session_id, uid)
    if session_row is None:
        return []
    _, positions, _ = _fetch_broker_runtime_snapshot(session_row)
    return positions


@router.get("/sessions/{session_id}/snapshots")
async def get_equity_snapshots(
    session_id: UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: int = 288,
) -> list[dict]:
    """Persisted live-session portfolio snapshots for equity and drawdown curves."""
    uid = _parse_user_id(user_id)
    session_repo = LiveSessionRepository(db)
    snapshot_repo = LivePortfolioSnapshotRepository(db)
    session_row = await session_repo.get_for_user(session_id, uid)
    if session_row is None:
        return []
    snapshots = await snapshot_repo.list_for_session(session_id=session_id, limit=limit)
    return [_snapshot_to_dict(snapshot) for snapshot in reversed(snapshots)]


@router.get("/sessions/{session_id}/trades")
async def get_trade_history(
    session_id: UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: int = 200,
) -> list[dict]:
    """Observed fill history for a live session, derived from broker order updates."""
    uid = _parse_user_id(user_id)
    session_repo = LiveSessionRepository(db)
    fill_repo = LiveFillRepository(db)
    session_row = await session_repo.get_for_user(session_id, uid)
    if session_row is None:
        return []
    fills = await fill_repo.list_for_session(session_id=session_id, limit=limit)
    return [_fill_to_dict(fill) for fill in fills]
