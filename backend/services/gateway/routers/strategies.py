"""Strategy management endpoints."""
from __future__ import annotations

import hashlib
import json
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from core.db import get_db
from core.orm_models import StrategyRow, StrategyVersionRow
from core.repositories.strategy_repository import StrategyRepository
from ..middleware.auth import get_current_user

router = APIRouter()


class CreateStrategyRequest(BaseModel):
    name: str
    type: str
    description: str = ""
    config: dict
    tags: list[str] = []


class UpdateStrategyRequest(BaseModel):
    config: dict
    change_summary: str = ""


def _config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


def _strategy_to_dict(row: StrategyRow) -> dict:
    return {
        "id": str(row.id),
        "name": row.name,
        "type": row.type,
        "description": row.description,
        "status": row.status,
        "current_version_id": str(row.current_version_id) if row.current_version_id else None,
        "tags": row.tags,
        "created_at": row.created_at.isoformat(),
        "updated_at": row.updated_at.isoformat(),
    }


def _version_to_dict(v: StrategyVersionRow) -> dict:
    return {
        "id": str(v.id),
        "strategy_id": str(v.strategy_id),
        "version": v.version,
        "config": v.config,
        "config_hash": v.config_hash,
        "change_summary": v.change_summary,
        "created_at": v.created_at.isoformat(),
        "created_by": str(v.created_by),
    }


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_strategy(
    body: CreateStrategyRequest,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict:
    """Create a new strategy with version 1 — all in one transaction."""
    repo = StrategyRepository(db)
    uid = uuid.UUID(user_id)

    strategy_id = uuid.uuid4()
    version_id = uuid.uuid4()
    config_h = _config_hash(body.config)

    strategy = StrategyRow(
        id=strategy_id,
        user_id=uid,
        name=body.name,
        type=body.type,
        description=body.description,
        tags=body.tags,
        current_version_id=None,  # set after version insert
    )
    await repo.add(strategy)

    version = StrategyVersionRow(
        id=version_id,
        strategy_id=strategy_id,
        version=1,
        config=body.config,
        config_hash=config_h,
        created_by=uid,
    )
    await repo.add_version(version)

    # Point strategy at its first version
    strategy.current_version_id = version_id
    await db.flush()

    return {
        "id": str(strategy.id),
        "name": strategy.name,
        "type": strategy.type,
        "status": strategy.status,
        "current_version_id": str(version_id),
        "version": 1,
        "config_hash": config_h,
        "tags": strategy.tags,
    }


@router.get("")
async def list_strategies(
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[dict]:
    repo = StrategyRepository(db)
    rows = await repo.list_for_user(uuid.UUID(user_id))
    return [_strategy_to_dict(r) for r in rows]


@router.get("/{strategy_id}")
async def get_strategy(
    strategy_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict:
    repo = StrategyRepository(db)
    row = await repo.get_for_user(strategy_id, uuid.UUID(user_id))
    if row is None:
        raise HTTPException(status_code=404, detail="Strategy not found")
    result = _strategy_to_dict(row)
    if row.current_version_id:
        version = await repo.get_version(row.current_version_id)
        if version:
            result["config"] = version.config
    return result


@router.put("/{strategy_id}")
async def update_strategy(
    strategy_id: uuid.UUID,
    body: UpdateStrategyRequest,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict:
    """Create a new version — never overwrites history."""
    repo = StrategyRepository(db)
    uid = uuid.UUID(user_id)

    strategy = await repo.get_for_user(strategy_id, uid)
    if strategy is None:
        raise HTTPException(status_code=404, detail="Strategy not found")

    next_num = await repo.get_next_version_number(strategy_id)
    config_h = _config_hash(body.config)
    version_id = uuid.uuid4()

    version = StrategyVersionRow(
        id=version_id,
        strategy_id=strategy_id,
        version=next_num,
        config=body.config,
        config_hash=config_h,
        change_summary=body.change_summary,
        created_by=uid,
    )
    await repo.add_version(version)
    strategy.current_version_id = version_id
    await db.flush()

    return {
        "strategy_id": str(strategy_id),
        "version_id": str(version_id),
        "version": next_num,
        "config_hash": config_h,
        "change_summary": body.change_summary,
    }


@router.get("/{strategy_id}/versions")
async def list_versions(
    strategy_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[dict]:
    repo = StrategyRepository(db)
    # Ownership check
    if await repo.get_for_user(strategy_id, uuid.UUID(user_id)) is None:
        raise HTTPException(status_code=404, detail="Strategy not found")
    versions = await repo.list_versions(strategy_id)
    return [_version_to_dict(v) for v in versions]


@router.delete("/{strategy_id}", status_code=status.HTTP_204_NO_CONTENT, response_model=None)
async def delete_strategy(
    strategy_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> None:
    """Permanently delete a strategy and all its versions."""
    repo = StrategyRepository(db)
    row = await repo.get_for_user(strategy_id, uuid.UUID(user_id))
    if row is None:
        raise HTTPException(status_code=404, detail="Strategy not found")
    # Break the circular FK (strategies.current_version_id → strategy_versions.id)
    # so SQLAlchemy's cascade delete can remove the version rows.
    # All other dependent tables (backtest_jobs, live_sessions, ai_recommendations)
    # now have ON DELETE CASCADE at the DB level and will drop automatically.
    row.current_version_id = None
    await db.flush()
    await repo.delete(row)
    await db.commit()


@router.post("/{strategy_id}/activate")
async def activate_strategy(
    strategy_id: uuid.UUID,
    version_id: uuid.UUID,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict:
    """Point a strategy at an existing version."""
    repo = StrategyRepository(db)
    uid = uuid.UUID(user_id)

    strategy = await repo.get_for_user(strategy_id, uid)
    if strategy is None:
        raise HTTPException(status_code=404, detail="Strategy not found")

    strategy.current_version_id = version_id
    await db.flush()

    return {"strategy_id": str(strategy_id), "active_version_id": str(version_id)}


@router.post("/{strategy_id}/clone")
async def clone_strategy(
    strategy_id: uuid.UUID,
    new_name: str,
    user_id: Annotated[str, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict:
    repo = StrategyRepository(db)
    uid = uuid.UUID(user_id)

    source = await repo.get_for_user(strategy_id, uid)
    if source is None:
        raise HTTPException(status_code=404, detail="Strategy not found")

    # Copy current config from the active version if available
    source_versions = await repo.list_versions(strategy_id)
    config = {}
    if source_versions:
        latest = max(source_versions, key=lambda v: v.version)
        config = latest.config

    new_id = uuid.uuid4()
    new_ver_id = uuid.uuid4()

    clone = StrategyRow(
        id=new_id,
        user_id=uid,
        name=new_name,
        type=source.type,
        description=source.description,
        tags=list(source.tags),
        current_version_id=None,
    )
    await repo.add(clone)

    version = StrategyVersionRow(
        id=new_ver_id,
        strategy_id=new_id,
        version=1,
        config=config,
        config_hash=_config_hash(config),
        change_summary=f"Cloned from {strategy_id}",
        created_by=uid,
    )
    await repo.add_version(version)
    clone.current_version_id = new_ver_id
    await db.flush()

    return {"id": str(new_id), "name": new_name, "cloned_from": str(strategy_id)}
