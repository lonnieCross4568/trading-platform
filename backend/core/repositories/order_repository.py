"""Order persistence helpers."""
from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.orm_models import OrderRow
from core.repositories.base import BaseRepository

_OPEN_ORDER_STATUSES = ("pending", "submitted", "partially_filled")


class OrderRepository(BaseRepository[OrderRow]):
    model = OrderRow

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def list_for_session(self, session_id: UUID) -> list[OrderRow]:
        result = await self._session.execute(
            select(OrderRow)
            .where(OrderRow.session_id == session_id)
            .order_by(OrderRow.submitted_at.desc().nullslast(), OrderRow.id.desc())
        )
        return list(result.scalars().all())

    async def get_by_client_order_id(
        self,
        *,
        session_id: UUID,
        client_order_id: str,
    ) -> OrderRow | None:
        result = await self._session.execute(
            select(OrderRow).where(
                OrderRow.session_id == session_id,
                OrderRow.client_order_id == client_order_id,
            )
        )
        return result.scalar_one_or_none()

    async def cancel_open_orders_for_session(
        self,
        *,
        session_id: UUID,
        reason: str,
    ) -> int:
        result = await self._session.execute(
            select(OrderRow).where(
                OrderRow.session_id == session_id,
                OrderRow.status.in_(_OPEN_ORDER_STATUSES),
            )
        )
        orders = list(result.scalars().all())
        for order in orders:
            order.status = "cancelled"
            order.cancel_reason = reason
        await self._session.flush()
        return len(orders)
