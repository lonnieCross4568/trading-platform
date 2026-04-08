"""Persistence helpers for outbound alert delivery attempts."""
from __future__ import annotations

from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from core.orm_models import AlertDeliveryRow
from core.repositories.base import BaseRepository


class AlertDeliveryRepository(BaseRepository[AlertDeliveryRow]):
    model = AlertDeliveryRow

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def list_for_user(
        self,
        *,
        user_id: UUID,
        limit: int = 20,
    ) -> list[AlertDeliveryRow]:
        result = await self._session.execute(
            select(AlertDeliveryRow)
            .where(AlertDeliveryRow.user_id == user_id)
            .order_by(
                func.coalesce(AlertDeliveryRow.updated_at, AlertDeliveryRow.occurred_at).desc(),
                AlertDeliveryRow.id.desc(),
            )
            .limit(limit)
        )
        return list(result.scalars().all())

    async def update_sms_delivery_receipt(
        self,
        *,
        message_id: str,
        delivery_status: str | None,
        provider_status: str | None,
        reason: str | None,
        provider_event: dict,
    ) -> int:
        result = await self._session.execute(
            select(AlertDeliveryRow)
            .where(
                AlertDeliveryRow.channel == "sms",
                AlertDeliveryRow.message_id == message_id,
            )
            .order_by(AlertDeliveryRow.occurred_at.desc(), AlertDeliveryRow.id.desc())
        )
        rows = list(result.scalars().all())
        if not rows:
            return 0

        now = datetime.now(timezone.utc)
        for row in rows:
            if delivery_status:
                row.delivery_status = delivery_status
            if provider_status:
                row.provider_status = provider_status
            if reason:
                row.reason = reason
            elif row.delivery_status and row.delivery_status.lower() == "delivered":
                row.reason = None

            merged_details = dict(row.details or {})
            provider_events = list(merged_details.get("provider_events") or [])
            provider_events.append(provider_event)
            merged_details["provider_events"] = provider_events[-10:]
            row.details = merged_details
            row.updated_at = now

        await self._session.flush()
        return len(rows)
