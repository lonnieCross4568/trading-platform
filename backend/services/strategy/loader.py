"""
Strategy loader — maps strategy type string to the concrete strategy class
and instantiates it from a persisted strategy version config.
"""
from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy.ext.asyncio import AsyncSession

from core.repositories.strategy_repository import StrategyRepository

if TYPE_CHECKING:
    from services.strategy.base import BaseStrategy

# ── Registry ──────────────────────────────────────────────────────────────────
# Maps strategy type string (as stored in strategies.type) → module path + class.
# Add new strategy types here.

_STRATEGY_REGISTRY: dict[str, tuple[str, str]] = {
    "mean_reversion": (
        "services.strategy.types.mean_reversion",
        "RSIMeanReversionStrategy",
    ),
    "sma_crossover": (
        "services.strategy.types.sma_crossover",
        "SMAcrossoverStrategy",
    ),
    "ml_signal": (
        "services.strategy.types.ml_signal",
        "MLSignalStrategy",
    ),
    "ml_signal_swing": (
        "services.strategy.types.ml_signal_swing",
        "MLSignalSwing",
    ),
    "ml_signal_intraday": (
        "services.strategy.types.ml_signal_intraday",
        "MLSignalIntraday",
    ),
    "breakout": (
        "services.strategy.types.breakout",
        "BreakoutStrategy",
    ),
    "momentum": (
        "services.strategy.types.momentum",
        "MomentumStrategy",
    ),
    "pairs_trading": (
        "services.strategy.types.pairs_trading",
        "PairsTradingStrategy",
    ),
    "hybrid": (
        "services.strategy.types.hybrid",
        "HybridStrategy",
    ),
}


def _load_class(module_path: str, class_name: str) -> type:
    import importlib
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def get_strategy_class(strategy_type: str) -> type:
    """Return the strategy class for the given type string."""
    entry = _STRATEGY_REGISTRY.get(strategy_type)
    if entry is None:
        raise ValueError(
            f"Unknown strategy type '{strategy_type}'. "
            f"Registered types: {list(_STRATEGY_REGISTRY)}"
        )
    module_path, class_name = entry
    return _load_class(module_path, class_name)


async def load_strategy_from_db(
    strategy_version_id: uuid.UUID,
    session: AsyncSession,
) -> "BaseStrategy":
    """
    Load a strategy version config from the DB and return an instantiated strategy.

    Raises ValueError if strategy or version not found.
    """
    repo = StrategyRepository(session)

    # Find the version row
    from sqlalchemy import select
    from core.orm_models import StrategyVersionRow, StrategyRow
    result = await session.execute(
        select(StrategyVersionRow, StrategyRow)
        .join(StrategyRow, StrategyVersionRow.strategy_id == StrategyRow.id)
        .where(StrategyVersionRow.id == strategy_version_id)
    )
    row = result.one_or_none()
    if row is None:
        raise ValueError(f"Strategy version {strategy_version_id} not found")

    version_row, strategy_row = row
    strategy_class = get_strategy_class(strategy_row.type)

    config: dict = version_row.config or {}
    config["strategy_id"] = str(strategy_row.id)
    config["strategy_type"] = strategy_row.type

    return strategy_class(config=config)
