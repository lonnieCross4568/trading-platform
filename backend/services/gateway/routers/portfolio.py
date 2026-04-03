"""Portfolio endpoints — positions, P&L, equity snapshots."""
from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends

from ..middleware.auth import get_current_user

router = APIRouter()


@router.get("/summary")
async def get_portfolio_summary(
    user_id: Annotated[str, Depends(get_current_user)],
) -> dict:
    """
    Aggregate portfolio summary across all active sessions.
    In production: queries live_sessions + positions from PostgreSQL.
    """
    return {
        "total_equity": 0,
        "total_cash": 0,
        "total_unrealized_pnl": 0,
        "total_realized_pnl": 0,
        "num_positions": 0,
        "num_active_sessions": 0,
    }


@router.get("/sessions/{session_id}/positions")
async def get_positions(
    session_id: UUID,
    user_id: Annotated[str, Depends(get_current_user)],
) -> list[dict]:
    """All open positions for a live trading session."""
    return []


@router.get("/sessions/{session_id}/snapshots")
async def get_equity_snapshots(
    session_id: UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    limit: int = 288,
) -> list[dict]:
    """Equity curve snapshots (default last 288 = 24h at 5-min intervals)."""
    return []


@router.get("/sessions/{session_id}/trades")
async def get_trade_history(
    session_id: UUID,
    user_id: Annotated[str, Depends(get_current_user)],
) -> list[dict]:
    """Completed trades for a session."""
    return []
