"""
SQLAlchemy ORM mapped classes — one per DB table.
These are the persistence layer; Pydantic entities in core/models/entities.py
are the domain layer. Routers convert between the two.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, Numeric, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class UserRow(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    email: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str] = mapped_column(Text, nullable=False, default="trader")
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    last_login: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    strategies: Mapped[list[StrategyRow]] = relationship(
        "StrategyRow", back_populates="user", cascade="all, delete-orphan"
    )
    workspace_preferences: Mapped["UserWorkspacePreferenceRow | None"] = relationship(
        "UserWorkspacePreferenceRow",
        back_populates="user",
        uselist=False,
        cascade="all, delete-orphan",
    )

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("role", "trader")
        kwargs.setdefault("is_active", True)
        super().__init__(**kwargs)


class StrategyRow(Base):
    __tablename__ = "strategies"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    type: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="draft")
    current_version_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("strategy_versions.id", use_alter=True), nullable=True
    )
    tags: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    user: Mapped[UserRow] = relationship("UserRow", back_populates="strategies")
    versions: Mapped[list[StrategyVersionRow]] = relationship(
        "StrategyVersionRow",
        back_populates="strategy",
        cascade="all, delete-orphan",
        foreign_keys="StrategyVersionRow.strategy_id",
    )

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("status", "draft")
        kwargs.setdefault("description", "")
        super().__init__(**kwargs)


class StrategyVersionRow(Base):
    __tablename__ = "strategy_versions"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    strategy_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("strategies.id", ondelete="CASCADE"), nullable=False
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    config: Mapped[dict] = mapped_column(JSONB, nullable=False)
    parameters: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    created_by: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    change_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    config_hash: Mapped[str] = mapped_column(Text, nullable=False, default="")

    strategy: Mapped[StrategyRow] = relationship(
        "StrategyRow",
        back_populates="versions",
        foreign_keys=[strategy_id],
    )

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("change_summary", "")
        kwargs.setdefault("config_hash", "")
        kwargs.setdefault("parameters", [])
        super().__init__(**kwargs)


class UserWorkspacePreferenceRow(Base):
    __tablename__ = "user_workspace_preferences"
    __table_args__ = (
        UniqueConstraint("user_id", name="uq_user_workspace_preferences_user"),
        Index("idx_user_workspace_preferences_updated", "updated_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    default_landing: Mapped[str] = mapped_column(Text, nullable=False, default="dashboard")
    density: Mapped[str] = mapped_column(Text, nullable=False, default="comfortable")
    chart_preset: Mapped[str] = mapped_column(Text, nullable=False, default="execution")
    theme_preference: Mapped[str] = mapped_column(Text, nullable=False, default="auto")
    watch_symbols: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    notifications: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    user: Mapped[UserRow] = relationship("UserRow", back_populates="workspace_preferences")

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("default_landing", "dashboard")
        kwargs.setdefault("density", "comfortable")
        kwargs.setdefault("chart_preset", "execution")
        kwargs.setdefault("theme_preference", "auto")
        kwargs.setdefault("watch_symbols", [])
        kwargs.setdefault("notifications", {})
        super().__init__(**kwargs)


# ── Backtests ─────────────────────────────────────────────────────────────────

class BacktestJobRow(Base):
    __tablename__ = "backtest_jobs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    strategy_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("strategies.id", ondelete="CASCADE"), nullable=False
    )
    strategy_version_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("strategy_versions.id", ondelete="CASCADE"), nullable=False
    )
    config: Mapped[dict] = mapped_column(JSONB, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="queued")
    progress_percent: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    result: Mapped["BacktestResultRow | None"] = relationship(
        "BacktestResultRow", back_populates="job", uselist=False, cascade="all, delete-orphan"
    )


class BacktestResultRow(Base):
    __tablename__ = "backtest_results"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    job_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("backtest_jobs.id", ondelete="CASCADE"),
        nullable=False, unique=True
    )
    strategy_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    strategy_version: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # All heavy payload stored as JSONB to avoid wide table migrations
    metrics: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    equity_curve: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)
    trade_records: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)
    per_symbol_metrics: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)
    monthly_returns: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)
    risk_warnings: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    job: Mapped["BacktestJobRow"] = relationship("BacktestJobRow", back_populates="result")


class OptimizationRunRow(Base):
    __tablename__ = "optimization_runs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    strategy_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("strategies.id", ondelete="CASCADE"), nullable=False
    )
    strategy_version_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("strategy_versions.id", ondelete="SET NULL"), nullable=True
    )
    strategy_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    resulting_strategy_version_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("strategy_versions.id", ondelete="SET NULL"), nullable=True
    )
    resulting_strategy_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    method: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="running")
    objective: Mapped[str | None] = mapped_column(Text, nullable=True)
    start_date: Mapped[str | None] = mapped_column(Text, nullable=True)
    end_date: Mapped[str | None] = mapped_column(Text, nullable=True)
    symbols: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    data_granularity: Mapped[str | None] = mapped_column(Text, nullable=True)
    initial_capital: Mapped[float | None] = mapped_column(Float, nullable=True)
    n_trials: Mapped[int | None] = mapped_column(Integer, nullable=True)
    max_iterations: Mapped[int | None] = mapped_column(Integer, nullable=True)
    walk_forward_folds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    apply_best: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    best_metrics: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    validation_metrics: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("status", "running")
        kwargs.setdefault("symbols", [])
        kwargs.setdefault("best_metrics", {})
        kwargs.setdefault("validation_metrics", {})
        super().__init__(**kwargs)


# ── Live Trading ──────────────────────────────────────────────────────────────

class BrokerConnectionRow(Base):
    __tablename__ = "broker_connections"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    broker: Mapped[str] = mapped_column(Text, nullable=False)
    account_id: Mapped[str] = mapped_column(Text, nullable=False)
    account_type: Mapped[str] = mapped_column(Text, nullable=False)
    paper_trading: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    credentials_vault_ref: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="connected")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    last_verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    sessions: Mapped[list["LiveSessionRow"]] = relationship(
        "LiveSessionRow",
        back_populates="broker_connection",
    )

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("paper_trading", True)
        kwargs.setdefault("status", "connected")
        super().__init__(**kwargs)


class LiveSessionRow(Base):
    __tablename__ = "live_sessions"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    strategy_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("strategies.id", ondelete="CASCADE"), nullable=False
    )
    strategy_version_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("strategy_versions.id", ondelete="CASCADE"), nullable=False
    )
    broker_connection_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("broker_connections.id"), nullable=False
    )
    mode: Mapped[str] = mapped_column(Text, nullable=False, default="paper")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="starting")
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    broker_connection: Mapped["BrokerConnectionRow"] = relationship(
        "BrokerConnectionRow",
        back_populates="sessions",
    )
    orders: Mapped[list["OrderRow"]] = relationship(
        "OrderRow",
        back_populates="session",
        cascade="all, delete-orphan",
    )
    portfolio_snapshots: Mapped[list["LivePortfolioSnapshotRow"]] = relationship(
        "LivePortfolioSnapshotRow",
        back_populates="session",
        cascade="all, delete-orphan",
    )
    fills: Mapped[list["LiveFillRow"]] = relationship(
        "LiveFillRow",
        back_populates="session",
        cascade="all, delete-orphan",
    )
    rebalance_plans: Mapped[list["LiveRebalancePlanRow"]] = relationship(
        "LiveRebalancePlanRow",
        back_populates="session",
        cascade="all, delete-orphan",
    )

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("mode", "paper")
        kwargs.setdefault("status", "starting")
        super().__init__(**kwargs)


class OrderRow(Base):
    __tablename__ = "orders"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("live_sessions.id", ondelete="CASCADE"), nullable=False
    )
    symbol: Mapped[str] = mapped_column(Text, nullable=False)
    side: Mapped[str] = mapped_column(Text, nullable=False)
    type: Mapped[str] = mapped_column(Text, nullable=False)
    quantity: Mapped[Decimal] = mapped_column(Numeric, nullable=False)
    limit_price: Mapped[Decimal | None] = mapped_column(Numeric, nullable=True)
    stop_price: Mapped[Decimal | None] = mapped_column(Numeric, nullable=True)
    time_in_force: Mapped[str] = mapped_column(Text, nullable=False, default="day")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="pending")
    broker_order_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    client_order_id: Mapped[str] = mapped_column(Text, nullable=False)
    submitted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    filled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    filled_quantity: Mapped[Decimal] = mapped_column(Numeric, nullable=False, default=Decimal("0"))
    avg_fill_price: Mapped[Decimal | None] = mapped_column(Numeric, nullable=True)
    cancel_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    strategy_signal: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)

    session: Mapped["LiveSessionRow"] = relationship(
        "LiveSessionRow",
        back_populates="orders",
    )
    fills: Mapped[list["LiveFillRow"]] = relationship(
        "LiveFillRow",
        back_populates="order",
        cascade="all, delete-orphan",
    )
    rebalance_plan_items: Mapped[list["LiveRebalancePlanItemRow"]] = relationship(
        "LiveRebalancePlanItemRow",
        back_populates="submitted_order",
    )

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("time_in_force", "day")
        kwargs.setdefault("status", "pending")
        kwargs.setdefault("filled_quantity", Decimal("0"))
        kwargs.setdefault("strategy_signal", {})
        super().__init__(**kwargs)


class LivePortfolioSnapshotRow(Base):
    __tablename__ = "live_portfolio_snapshots"
    __table_args__ = (
        Index("idx_live_portfolio_snapshots_session_time", "session_id", "snapshot_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("live_sessions.id", ondelete="CASCADE"), nullable=False
    )
    broker_connection_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("broker_connections.id", ondelete="CASCADE"), nullable=False
    )
    strategy_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("strategies.id", ondelete="SET NULL"), nullable=True
    )
    strategy_version_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("strategy_versions.id", ondelete="SET NULL"), nullable=True
    )
    account: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    positions: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)
    metrics: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    equity: Mapped[Decimal] = mapped_column(Numeric, nullable=False, default=Decimal("0"))
    cash: Mapped[Decimal] = mapped_column(Numeric, nullable=False, default=Decimal("0"))
    buying_power: Mapped[Decimal] = mapped_column(Numeric, nullable=False, default=Decimal("0"))
    portfolio_value: Mapped[Decimal] = mapped_column(Numeric, nullable=False, default=Decimal("0"))
    gross_market_value: Mapped[Decimal] = mapped_column(Numeric, nullable=False, default=Decimal("0"))
    net_market_value: Mapped[Decimal] = mapped_column(Numeric, nullable=False, default=Decimal("0"))
    unrealized_pnl: Mapped[Decimal] = mapped_column(Numeric, nullable=False, default=Decimal("0"))
    open_position_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    open_order_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    snapshot_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    session: Mapped["LiveSessionRow"] = relationship(
        "LiveSessionRow",
        back_populates="portfolio_snapshots",
    )

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("account", {})
        kwargs.setdefault("positions", [])
        kwargs.setdefault("metrics", {})
        kwargs.setdefault("equity", Decimal("0"))
        kwargs.setdefault("cash", Decimal("0"))
        kwargs.setdefault("buying_power", Decimal("0"))
        kwargs.setdefault("portfolio_value", Decimal("0"))
        kwargs.setdefault("gross_market_value", Decimal("0"))
        kwargs.setdefault("net_market_value", Decimal("0"))
        kwargs.setdefault("unrealized_pnl", Decimal("0"))
        kwargs.setdefault("open_position_count", 0)
        kwargs.setdefault("open_order_count", 0)
        super().__init__(**kwargs)


class LiveRebalancePlanRow(Base):
    __tablename__ = "live_rebalance_plans"
    __table_args__ = (
        Index("idx_live_rebalance_plans_strategy_time", "strategy_id", "staged_at"),
        Index("idx_live_rebalance_plans_session_status", "session_id", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("live_sessions.id", ondelete="CASCADE"), nullable=False
    )
    strategy_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("strategies.id", ondelete="CASCADE"), nullable=False
    )
    strategy_version_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("strategy_versions.id", ondelete="SET NULL"), nullable=True
    )
    status: Mapped[str] = mapped_column(Text, nullable=False, default="staged")
    data_granularity: Mapped[str | None] = mapped_column(Text, nullable=True)
    snapshot_timestamp: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    rebalance_month: Mapped[str | None] = mapped_column(Text, nullable=True)
    ranked_universe_size: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    selected_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    target_position_pct: Mapped[Decimal] = mapped_column(Numeric, nullable=False, default=Decimal("0"))
    configured_symbols: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)
    missing_symbols: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)
    targets: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)
    notes: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)
    staged_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    queued_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    queued_for_release_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    released_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    rejected_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    rejection_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    approval_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    release_error: Mapped[str | None] = mapped_column(Text, nullable=True)

    session: Mapped["LiveSessionRow"] = relationship(
        "LiveSessionRow",
        back_populates="rebalance_plans",
    )
    items: Mapped[list["LiveRebalancePlanItemRow"]] = relationship(
        "LiveRebalancePlanItemRow",
        back_populates="plan",
        cascade="all, delete-orphan",
        order_by="LiveRebalancePlanItemRow.sequence",
    )

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("status", "staged")
        kwargs.setdefault("ranked_universe_size", 0)
        kwargs.setdefault("selected_count", 0)
        kwargs.setdefault("target_position_pct", Decimal("0"))
        kwargs.setdefault("configured_symbols", [])
        kwargs.setdefault("missing_symbols", [])
        kwargs.setdefault("targets", [])
        kwargs.setdefault("notes", [])
        super().__init__(**kwargs)


class LiveRebalancePlanItemRow(Base):
    __tablename__ = "live_rebalance_plan_items"
    __table_args__ = (
        UniqueConstraint("plan_id", "sequence", name="uq_live_rebalance_plan_items_plan_sequence"),
        Index("idx_live_rebalance_plan_items_plan_status", "plan_id", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    plan_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("live_rebalance_plans.id", ondelete="CASCADE"), nullable=False
    )
    sequence: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    symbol: Mapped[str] = mapped_column(Text, nullable=False)
    side: Mapped[str] = mapped_column(Text, nullable=False)
    quantity: Mapped[Decimal] = mapped_column(Numeric, nullable=False, default=Decimal("0"))
    reason: Mapped[str] = mapped_column(Text, nullable=False, default="")
    current_quantity: Mapped[Decimal] = mapped_column(Numeric, nullable=False, default=Decimal("0"))
    target_quantity: Mapped[Decimal] = mapped_column(Numeric, nullable=False, default=Decimal("0"))
    last_price: Mapped[Decimal | None] = mapped_column(Numeric, nullable=True)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="staged")
    submitted_order_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orders.id", ondelete="SET NULL"), nullable=True
    )
    submitted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    result_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    plan: Mapped["LiveRebalancePlanRow"] = relationship(
        "LiveRebalancePlanRow",
        back_populates="items",
    )
    submitted_order: Mapped["OrderRow | None"] = relationship(
        "OrderRow",
        back_populates="rebalance_plan_items",
    )

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("sequence", 0)
        kwargs.setdefault("quantity", Decimal("0"))
        kwargs.setdefault("reason", "")
        kwargs.setdefault("current_quantity", Decimal("0"))
        kwargs.setdefault("target_quantity", Decimal("0"))
        kwargs.setdefault("status", "staged")
        super().__init__(**kwargs)


class LiveStrategyGuardrailRow(Base):
    __tablename__ = "live_strategy_guardrails"
    __table_args__ = (
        UniqueConstraint("user_id", "strategy_id", name="uq_live_strategy_guardrails_user_strategy"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    strategy_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("strategies.id", ondelete="CASCADE"), nullable=False
    )
    max_daily_loss_pct: Mapped[Decimal | None] = mapped_column(Numeric, nullable=True)
    max_position_size_pct: Mapped[Decimal | None] = mapped_column(Numeric, nullable=True)
    max_positions: Mapped[int | None] = mapped_column(Integer, nullable=True)
    catastrophe_stop_pct: Mapped[Decimal] = mapped_column(Numeric, nullable=False, default=Decimal("12"))
    max_strategy_drawdown_pct: Mapped[Decimal] = mapped_column(Numeric, nullable=False, default=Decimal("18"))
    block_approval_on_broker_error: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    block_approval_with_open_orders: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    block_after_hours_equity_rebalance: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    require_rebalance_confirmation: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    review_month_open_drift: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    auto_stage_rebalance_plans: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    auto_pause_on_breach: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    kill_switch_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("catastrophe_stop_pct", Decimal("12"))
        kwargs.setdefault("max_strategy_drawdown_pct", Decimal("18"))
        kwargs.setdefault("block_approval_on_broker_error", True)
        kwargs.setdefault("block_approval_with_open_orders", True)
        kwargs.setdefault("block_after_hours_equity_rebalance", True)
        kwargs.setdefault("require_rebalance_confirmation", True)
        kwargs.setdefault("review_month_open_drift", True)
        kwargs.setdefault("auto_stage_rebalance_plans", False)
        kwargs.setdefault("auto_pause_on_breach", True)
        kwargs.setdefault("kill_switch_active", False)
        super().__init__(**kwargs)


class LiveFillRow(Base):
    __tablename__ = "live_fills"
    __table_args__ = (
        Index("idx_live_fills_session_time", "session_id", "filled_at"),
        UniqueConstraint("order_id", "cumulative_quantity", name="uq_live_fills_order_cumulative_qty"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("live_sessions.id", ondelete="CASCADE"), nullable=False
    )
    order_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orders.id", ondelete="CASCADE"), nullable=False
    )
    broker_connection_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("broker_connections.id", ondelete="CASCADE"), nullable=False
    )
    strategy_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("strategies.id", ondelete="SET NULL"), nullable=True
    )
    strategy_version_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("strategy_versions.id", ondelete="SET NULL"), nullable=True
    )
    broker_order_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    symbol: Mapped[str] = mapped_column(Text, nullable=False)
    side: Mapped[str] = mapped_column(Text, nullable=False)
    quantity: Mapped[Decimal] = mapped_column(Numeric, nullable=False, default=Decimal("0"))
    price: Mapped[Decimal] = mapped_column(Numeric, nullable=False, default=Decimal("0"))
    notional: Mapped[Decimal] = mapped_column(Numeric, nullable=False, default=Decimal("0"))
    cumulative_quantity: Mapped[Decimal] = mapped_column(Numeric, nullable=False, default=Decimal("0"))
    cumulative_avg_fill_price: Mapped[Decimal | None] = mapped_column(Numeric, nullable=True)
    liquidity_type: Mapped[str] = mapped_column(Text, nullable=False, default="unknown")
    filled_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    session: Mapped["LiveSessionRow"] = relationship(
        "LiveSessionRow",
        back_populates="fills",
    )
    order: Mapped["OrderRow"] = relationship(
        "OrderRow",
        back_populates="fills",
    )

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("quantity", Decimal("0"))
        kwargs.setdefault("price", Decimal("0"))
        kwargs.setdefault("notional", Decimal("0"))
        kwargs.setdefault("cumulative_quantity", Decimal("0"))
        kwargs.setdefault("liquidity_type", "unknown")
        super().__init__(**kwargs)


class AlertDeliveryRow(Base):
    __tablename__ = "alert_deliveries"
    __table_args__ = (
        Index("idx_alert_deliveries_user_time", "user_id", "occurred_at"),
        Index("idx_alert_deliveries_strategy_time", "strategy_id", "occurred_at"),
        Index("idx_alert_deliveries_session_time", "session_id", "occurred_at"),
        Index("idx_alert_deliveries_channel_time", "channel", "occurred_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    strategy_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("strategies.id", ondelete="SET NULL"), nullable=True
    )
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("live_sessions.id", ondelete="SET NULL"), nullable=True
    )
    dedupe_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    service: Mapped[str] = mapped_column(Text, nullable=False, default="")
    title: Mapped[str] = mapped_column(Text, nullable=False, default="")
    message: Mapped[str] = mapped_column(Text, nullable=False, default="")
    severity: Mapped[str] = mapped_column(Text, nullable=False, default="info")
    channel: Mapped[str] = mapped_column(Text, nullable=False, default="unknown")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="unknown")
    delivery_status: Mapped[str | None] = mapped_column(Text, nullable=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    message_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    provider_status: Mapped[str | None] = mapped_column(Text, nullable=True)
    http_status_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    details: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("service", "")
        kwargs.setdefault("title", "")
        kwargs.setdefault("message", "")
        kwargs.setdefault("severity", "info")
        kwargs.setdefault("channel", "unknown")
        kwargs.setdefault("status", "unknown")
        kwargs.setdefault("details", {})
        super().__init__(**kwargs)


# ── AI Recommendations ────────────────────────────────────────────────────────

class AIRecommendationRow(Base):
    __tablename__ = "ai_recommendations"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    strategy_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("strategies.id", ondelete="CASCADE"), nullable=False
    )
    strategy_version: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    type: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="pending")
    priority: Mapped[str] = mapped_column(Text, nullable=False, default="medium")
    title: Mapped[str] = mapped_column(Text, nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    reasoning: Mapped[str] = mapped_column(Text, nullable=False)
    evidence: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    proposed_changes: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)
    risk_assessment: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    explainability: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    rejection_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    applied_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


# ── Audit Log ────────────────────────────────────────────────────────────────

class AuditLogRow(Base):
    __tablename__ = "audit_log"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    entity_type: Mapped[str] = mapped_column(Text, nullable=False)
    entity_id: Mapped[str] = mapped_column(Text, nullable=False)
    action: Mapped[str] = mapped_column(Text, nullable=False)
    old_value: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    new_value: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    ip_address: Mapped[str | None] = mapped_column(Text, nullable=True)
    service: Mapped[str] = mapped_column(Text, nullable=False, default="")
