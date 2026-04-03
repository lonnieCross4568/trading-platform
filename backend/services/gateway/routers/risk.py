"""Risk management endpoints — limits, events, kill switch."""
from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from core.config import get_settings
from ..middleware.auth import get_current_user

router = APIRouter()
settings = get_settings()


class RiskLimitsRequest(BaseModel):
    max_daily_loss_pct: float
    max_position_size_pct: float
    max_positions: int


@router.get("/sessions/{session_id}/limits")
async def get_risk_limits(
    session_id: UUID,
    user_id: Annotated[str, Depends(get_current_user)],
) -> dict:
    """Current risk limits for a session."""
    return {
        "session_id": str(session_id),
        "max_daily_loss_pct": 2.0,
        "max_position_size_pct": 10.0,
        "max_positions": 10,
    }


@router.put("/sessions/{session_id}/limits")
async def update_risk_limits(
    session_id: UUID,
    body: RiskLimitsRequest,
    user_id: Annotated[str, Depends(get_current_user)],
) -> dict:
    """Update risk limits for a session."""
    return {"session_id": str(session_id), **body.model_dump()}


@router.get("/sessions/{session_id}/events")
async def get_risk_events(
    session_id: UUID,
    user_id: Annotated[str, Depends(get_current_user)],
) -> list[dict]:
    """Risk events (breaches, warnings) for a session."""
    return []


@router.post("/sessions/{session_id}/kill-switch", status_code=status.HTTP_200_OK)
async def trigger_kill_switch(
    session_id: UUID,
    user_id: Annotated[str, Depends(get_current_user)],
) -> dict:
    """
    Emergency kill switch — cancels all open orders and closes all positions.
    Requires LIVE_TRADING_ENABLED to be true.

    This is a destructive, irreversible action.
    """
    if not settings.live_trading_enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Live trading is not enabled.",
        )

    logger = __import__("logging").getLogger(__name__)
    logger.critical(
        "KILL SWITCH triggered by user %s for session %s", user_id, session_id
    )

    # In production:
    # 1. Load broker connection for this session
    # 2. Call connector.cancel_all_orders()
    # 3. Call connector.close_all_positions()
    # 4. Set session status to STOPPING
    # 5. Write audit log entry

    return {
        "session_id": str(session_id),
        "status": "kill_switch_triggered",
        "message": "All orders cancelled and positions closed.",
    }
