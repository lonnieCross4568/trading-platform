"""
Unit tests for the backtest router and BacktestRepository.

All tests use mocked DB sessions — no real database required.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jose import jwt

from core.db import get_db

# ── JWT helpers (copied from test_gateway_routers.py) ────────────────────────

SECRET_KEY = "test_secret_key_32chars_minimum!!"
ALGORITHM = "HS256"
USER_ID = "00000000-0000-0000-0000-000000000001"
STRATEGY_ID = uuid.uuid4()
VERSION_ID = uuid.uuid4()


def _make_token(user_id: str = USER_ID) -> str:
    payload = {
        "sub": user_id,
        "exp": datetime.now(timezone.utc) + timedelta(minutes=60),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def _auth() -> dict:
    return {"Authorization": f"Bearer {_make_token()}"}


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_job_row(
    job_id=None,
    status="queued",
    progress=0.0,
    error=None,
) -> MagicMock:
    from core.orm_models import BacktestJobRow
    row = MagicMock(spec=BacktestJobRow)
    row.id = job_id or uuid.uuid4()
    row.user_id = uuid.UUID(USER_ID)
    row.strategy_id = STRATEGY_ID
    row.strategy_version_id = VERSION_ID
    row.config = {
        "strategy_version_id": str(VERSION_ID),
        "start_date": "2025-01-01",
        "end_date": "2025-03-01",
        "symbols": ["AAPL"],
        "initial_capital": "10000",
        "data_granularity": "5Min",
    }
    row.status = status
    row.progress_percent = progress
    row.error_message = error
    row.created_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    row.started_at = None
    row.completed_at = None
    return row


def _make_result_row(job_id) -> MagicMock:
    from core.orm_models import BacktestResultRow
    row = MagicMock(spec=BacktestResultRow)
    row.id = uuid.uuid4()
    row.job_id = job_id
    row.strategy_id = STRATEGY_ID
    row.strategy_version = 1
    row.metrics = {"total_return_pct": 5.2, "sharpe_ratio": 1.1, "total_trades": 8}
    row.equity_curve = [{"t": "2025-01-02T00:00:00Z", "v": 10200.0}]
    row.trade_records = [
        {
            "trade_id": "AAPL_1",
            "symbol": "AAPL",
            "entry_time": "2025-01-02T10:00:00Z",
            "exit_time": "2025-01-02T14:00:00Z",
            "side": "buy",
            "quantity": 10.0,
            "entry_price": 150.0,
            "exit_price": 140.0,
            "gross_pnl": 100.0,
            "commission": 1.5,
            "net_pnl": 98.5,
            "hold_duration_minutes": 240.0,
            "exit_reason": "take_profit",
        }
    ]
    row.per_symbol_metrics = []
    row.monthly_returns = []
    row.risk_warnings = []
    row.created_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return row


def test_sanitize_backtest_payload_replaces_non_finite_numbers():
    from services.gateway.routers.backtests import _sanitize_backtest_payload

    payload = {
        "metrics": {
            "sharpe_ratio": float("-inf"),
            "profit_factor": float("inf"),
            "sortino_ratio": float("nan"),
        },
        "per_symbol_metrics": [
            {"symbol": "AAPL", "sharpe": float("-inf")},
            {"symbol": "MSFT", "sharpe": 1.25},
        ],
    }

    sanitized = _sanitize_backtest_payload(payload)

    assert sanitized["metrics"]["sharpe_ratio"] is None
    assert sanitized["metrics"]["profit_factor"] is None
    assert sanitized["metrics"]["sortino_ratio"] is None
    assert sanitized["per_symbol_metrics"][0]["sharpe"] is None
    assert sanitized["per_symbol_metrics"][1]["sharpe"] == 1.25


# ── Router test class ─────────────────────────────────────────────────────────

class TestBacktestRouter:
    @pytest.fixture(autouse=True)
    def setup(self):
        from services.gateway.routers.backtests import router

        self.session = MagicMock()
        self.session.flush = AsyncMock()
        self.session.commit = AsyncMock()
        self.session.rollback = AsyncMock()
        self.session.get = AsyncMock(return_value=None)
        self.session.execute = AsyncMock()

        # Bypass JWT validation: patch _decode_token to return USER_ID directly.
        # (settings is module-level so patching it after import has no effect;
        # patching the function itself is the reliable approach.)
        self._auth_patch = patch(
            "services.gateway.middleware.auth._decode_token",
            return_value=USER_ID,
        )
        self._auth_patch.start()

        # Mock BacktestRepository
        self._repo_patch = patch("services.gateway.routers.backtests.BacktestRepository")
        MockRepo = self._repo_patch.start()
        self.mock_repo = MagicMock()
        self.mock_repo.add = AsyncMock(side_effect=lambda row: row)
        self.mock_repo.list_for_user = AsyncMock(return_value=[])
        self.mock_repo.get_for_user = AsyncMock(return_value=None)
        self.mock_repo.get_result = AsyncMock(return_value=None)
        self.mock_repo.update_status = AsyncMock()
        MockRepo.return_value = self.mock_repo

        # Mock StrategyRepository (not directly used in router but imported)
        self._strat_repo_patch = patch(
            "services.gateway.routers.backtests.StrategyRepository"
        )
        self._strat_repo_patch.start()

        app = FastAPI()
        app.include_router(router, prefix="/backtests")
        app.dependency_overrides[get_db] = lambda: self.session
        self.client = TestClient(app, raise_server_exceptions=False)
        yield
        self._auth_patch.stop()
        self._repo_patch.stop()
        self._strat_repo_patch.stop()

    # ── GET /backtests ─────────────────────────────────────────────────────────

    def test_list_backtests_empty(self):
        resp = self.client.get("/backtests", headers=_auth())
        assert resp.status_code == 200
        assert resp.json() == []

    def test_list_backtests_returns_jobs(self):
        job = _make_job_row()
        self.mock_repo.list_for_user = AsyncMock(return_value=[job])
        resp = self.client.get("/backtests", headers=_auth())
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert data[0]["status"] == "queued"
        assert "config" in data[0]

    def test_list_backtests_no_auth_401(self):
        resp = self.client.get("/backtests")
        assert resp.status_code in (401, 403)

    # ── GET /backtests/{job_id} ────────────────────────────────────────────────

    def test_get_status_not_found_404(self):
        job_id = uuid.uuid4()
        resp = self.client.get(f"/backtests/{job_id}", headers=_auth())
        assert resp.status_code == 404

    def test_get_status_returns_job(self):
        job_id = uuid.uuid4()
        job = _make_job_row(job_id=job_id, status="running", progress=42.0)
        self.mock_repo.get_for_user = AsyncMock(return_value=job)
        resp = self.client.get(f"/backtests/{job_id}", headers=_auth())
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "running"
        assert data["progress_percent"] == 42.0

    # ── GET /backtests/{job_id}/results ────────────────────────────────────────

    def test_get_results_not_complete_409(self):
        job_id = uuid.uuid4()
        job = _make_job_row(job_id=job_id, status="running")
        self.mock_repo.get_for_user = AsyncMock(return_value=job)
        resp = self.client.get(f"/backtests/{job_id}/results", headers=_auth())
        assert resp.status_code == 409

    def test_get_results_completed_returns_metrics(self):
        job_id = uuid.uuid4()
        job = _make_job_row(job_id=job_id, status="completed", progress=100.0)
        result = _make_result_row(job_id)
        self.mock_repo.get_for_user = AsyncMock(return_value=job)
        self.mock_repo.get_result = AsyncMock(return_value=result)
        resp = self.client.get(f"/backtests/{job_id}/results", headers=_auth())
        assert resp.status_code == 200
        data = resp.json()
        assert data["metrics"]["total_trades"] == 8
        assert data["metrics"]["sharpe_ratio"] == 1.1
        assert len(data["equity_curve"]) == 1

    def test_get_results_job_not_found_404(self):
        resp = self.client.get(f"/backtests/{uuid.uuid4()}/results", headers=_auth())
        assert resp.status_code == 404

    # ── GET /backtests/{job_id}/trades ─────────────────────────────────────────

    def test_get_trades_no_result_returns_empty(self):
        job_id = uuid.uuid4()
        job = _make_job_row(job_id=job_id, status="completed")
        self.mock_repo.get_for_user = AsyncMock(return_value=job)
        self.mock_repo.get_result = AsyncMock(return_value=None)
        resp = self.client.get(f"/backtests/{job_id}/trades", headers=_auth())
        assert resp.status_code == 200
        assert resp.json()["trades"] == []

    def test_get_trades_returns_paginated(self):
        job_id = uuid.uuid4()
        job = _make_job_row(job_id=job_id, status="completed")
        result = _make_result_row(job_id)
        self.mock_repo.get_for_user = AsyncMock(return_value=job)
        self.mock_repo.get_result = AsyncMock(return_value=result)
        resp = self.client.get(f"/backtests/{job_id}/trades", headers=_auth())
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        assert data["trades"][0]["symbol"] == "AAPL"
        assert data["trades"][0]["side"] == "sell"
        assert data["trades"][0]["exit_side"] == "buy"
        assert data["trades"][0]["entry_signal_quality"] is None
        assert data["trades"][0]["exit_timing_quality"] is None
        assert data["trades"][0]["slippage_drag_bps"] == 0.0
        assert data["trades"][0]["regime_at_entry"] is None

    def test_get_trades_symbol_filter(self):
        job_id = uuid.uuid4()
        job = _make_job_row(job_id=job_id, status="completed")
        result = _make_result_row(job_id)
        # Add a second trade for a different symbol
        result.trade_records = result.trade_records + [
            {**result.trade_records[0], "symbol": "MSFT", "trade_id": "MSFT_1"}
        ]
        self.mock_repo.get_for_user = AsyncMock(return_value=job)
        self.mock_repo.get_result = AsyncMock(return_value=result)
        resp = self.client.get(
            f"/backtests/{job_id}/trades?symbol=AAPL", headers=_auth()
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        assert data["trades"][0]["symbol"] == "AAPL"

    def test_get_trades_preserves_new_direction_and_exit_side_fields(self):
        job_id = uuid.uuid4()
        job = _make_job_row(job_id=job_id, status="completed")
        result = _make_result_row(job_id)
        result.trade_records = [
            {
                **result.trade_records[0],
                "side": "sell",
                "exit_side": "buy",
                "entry_signal_quality": 0.88,
                "exit_timing_quality": 0.34,
                "slippage_drag_bps": 18.5,
                "regime_at_entry": "trending_up_low_vol",
            }
        ]
        self.mock_repo.get_for_user = AsyncMock(return_value=job)
        self.mock_repo.get_result = AsyncMock(return_value=result)

        resp = self.client.get(f"/backtests/{job_id}/trades", headers=_auth())

        assert resp.status_code == 200
        data = resp.json()
        assert data["trades"][0]["side"] == "sell"
        assert data["trades"][0]["exit_side"] == "buy"
        assert data["trades"][0]["entry_signal_quality"] == pytest.approx(0.88)
        assert data["trades"][0]["exit_timing_quality"] == pytest.approx(0.34)
        assert data["trades"][0]["slippage_drag_bps"] == pytest.approx(18.5)
        assert data["trades"][0]["regime_at_entry"] == "trending_up_low_vol"

    # ── POST /backtests/{job_id}/cancel ────────────────────────────────────────

    def test_cancel_queued_job(self):
        job_id = uuid.uuid4()
        job = _make_job_row(job_id=job_id, status="queued")
        self.mock_repo.get_for_user = AsyncMock(return_value=job)
        resp = self.client.post(f"/backtests/{job_id}/cancel", headers=_auth())
        assert resp.status_code == 200
        assert resp.json()["status"] == "cancelled"

    def test_cancel_completed_job_409(self):
        job_id = uuid.uuid4()
        job = _make_job_row(job_id=job_id, status="completed")
        self.mock_repo.get_for_user = AsyncMock(return_value=job)
        resp = self.client.post(f"/backtests/{job_id}/cancel", headers=_auth())
        assert resp.status_code == 409

    def test_cancel_not_found_404(self):
        resp = self.client.post(
            f"/backtests/{uuid.uuid4()}/cancel", headers=_auth()
        )
        assert resp.status_code == 404


# ── BacktestRepository unit tests ─────────────────────────────────────────────

class TestBacktestRepository:
    """Tests that BacktestRepository SQL queries are constructed correctly."""

    def _make_session(self) -> MagicMock:
        session = MagicMock()
        session.execute = AsyncMock()
        session.get = AsyncMock(return_value=None)
        session.add = MagicMock()
        session.flush = AsyncMock()
        session.delete = AsyncMock()
        return session

    @pytest.mark.asyncio
    async def test_list_for_user_returns_scalars(self):
        from core.repositories.backtest_repository import BacktestRepository
        session = self._make_session()
        job = _make_job_row()
        result_mock = MagicMock()
        result_mock.scalars.return_value.all.return_value = [job]
        session.execute = AsyncMock(return_value=result_mock)

        repo = BacktestRepository(session)
        jobs = await repo.list_for_user(uuid.UUID(USER_ID))
        assert len(jobs) == 1

    @pytest.mark.asyncio
    async def test_get_for_user_returns_none_when_not_found(self):
        from core.repositories.backtest_repository import BacktestRepository
        session = self._make_session()
        result_mock = MagicMock()
        result_mock.scalar_one_or_none.return_value = None
        session.execute = AsyncMock(return_value=result_mock)

        repo = BacktestRepository(session)
        job = await repo.get_for_user(uuid.uuid4(), uuid.UUID(USER_ID))
        assert job is None

    @pytest.mark.asyncio
    async def test_update_status_to_running_sets_started_at(self):
        from core.repositories.backtest_repository import BacktestRepository
        from core.orm_models import BacktestJobRow

        job_id = uuid.uuid4()
        job_row = MagicMock(spec=BacktestJobRow)
        job_row.status = "queued"
        job_row.started_at = None
        session = self._make_session()
        session.get = AsyncMock(return_value=job_row)

        repo = BacktestRepository(session)
        await repo.update_status(job_id, "running", progress_percent=10.0)

        assert job_row.status == "running"
        assert job_row.started_at is not None

    @pytest.mark.asyncio
    async def test_update_status_to_completed_sets_progress_100(self):
        from core.repositories.backtest_repository import BacktestRepository
        from core.orm_models import BacktestJobRow

        job_id = uuid.uuid4()
        job_row = MagicMock(spec=BacktestJobRow)
        job_row.status = "running"
        job_row.started_at = datetime.now(timezone.utc)
        session = self._make_session()
        session.get = AsyncMock(return_value=job_row)

        repo = BacktestRepository(session)
        await repo.update_status(job_id, "completed")

        assert job_row.status == "completed"
        assert job_row.progress_percent == 100.0
        assert job_row.completed_at is not None

    @pytest.mark.asyncio
    async def test_update_status_noop_when_job_not_found(self):
        from core.repositories.backtest_repository import BacktestRepository
        session = self._make_session()
        session.get = AsyncMock(return_value=None)

        repo = BacktestRepository(session)
        # Should not raise
        await repo.update_status(uuid.uuid4(), "running")

    @pytest.mark.asyncio
    async def test_save_result_adds_to_session(self):
        from core.repositories.backtest_repository import BacktestRepository
        from core.orm_models import BacktestResultRow
        session = self._make_session()

        result_row = MagicMock(spec=BacktestResultRow)
        repo = BacktestRepository(session)
        returned = await repo.save_result(result_row)

        session.add.assert_called_once_with(result_row)
        assert returned is result_row


# ── Strategy loader tests ─────────────────────────────────────────────────────

class TestStrategyLoader:
    def test_get_strategy_class_mean_reversion(self):
        from services.strategy.loader import get_strategy_class
        from services.strategy.types.mean_reversion import RSIMeanReversionStrategy
        cls = get_strategy_class("mean_reversion")
        assert cls is RSIMeanReversionStrategy

    def test_get_strategy_class_unknown_raises(self):
        from services.strategy.loader import get_strategy_class
        with pytest.raises(ValueError, match="Unknown strategy type"):
            get_strategy_class("nonexistent_type")

    def test_instantiate_mean_reversion_strategy(self):
        from services.strategy.loader import get_strategy_class
        cls = get_strategy_class("mean_reversion")
        strategy = cls(config={"strategy_id": "test"})
        assert strategy is not None
        assert hasattr(strategy, "on_bar")

    def test_get_strategy_class_sma_crossover(self):
        from services.strategy.loader import get_strategy_class
        from services.strategy.types.sma_crossover import SMAcrossoverStrategy
        cls = get_strategy_class("sma_crossover")
        assert cls is SMAcrossoverStrategy

    def test_instantiate_sma_crossover_default_config(self):
        from services.strategy.types.sma_crossover import SMAcrossoverStrategy
        strategy = SMAcrossoverStrategy(config={"strategy_id": "test"})
        assert strategy is not None
        assert strategy.STRATEGY_TYPE == "sma_crossover"

    def test_sma_crossover_generates_golden_cross_signal(self):
        """Feed a rising price series and verify a buy signal is emitted at the crossover."""
        from decimal import Decimal
        from datetime import datetime, timezone
        from unittest.mock import MagicMock
        from services.strategy.types.sma_crossover import SMAcrossoverStrategy
        from core.models.events import BarEvent

        strategy = SMAcrossoverStrategy(config={
            "strategy_id": "test",
            "fast_period": 3,
            "slow_period": 5,
            "position_size_pct": 10.0,
        })
        strategy.initialize(symbols=["AAPL"], initial_capital=Decimal("10000"), is_backtest=True)

        def _make_bar(price: float) -> BarEvent:
            candle = MagicMock()
            candle.symbol = "AAPL"
            candle.close = Decimal(str(price))
            candle.high = Decimal(str(price + 0.5))
            candle.low = Decimal(str(price - 0.5))
            event = MagicMock(spec=BarEvent)
            event.candle = candle
            event.timestamp = datetime.now(timezone.utc)
            return event

        # Flat prices — no crossover yet
        for p in [100, 100, 100, 100, 100]:
            signals = strategy.on_bar(_make_bar(p))
            assert signals == []

        # Rising prices: fast SMA will eventually cross above slow SMA
        # After a few rising bars, fast(3) > slow(5) should trigger golden cross
        all_signals = []
        for p in [101, 102, 103, 104, 105]:
            all_signals.extend(strategy.on_bar(_make_bar(p)))

        buy_signals = [s for s in all_signals if str(s.side).endswith("BUY")]
        assert len(buy_signals) >= 1, "Expected at least one BUY signal on golden cross"

    def test_sma_crossover_generates_death_cross_exit(self):
        """After a golden cross, a declining series should produce a SELL exit."""
        from decimal import Decimal
        from datetime import datetime, timezone
        from unittest.mock import MagicMock
        from services.strategy.types.sma_crossover import SMAcrossoverStrategy
        from core.models.events import BarEvent

        strategy = SMAcrossoverStrategy(config={
            "strategy_id": "test",
            "fast_period": 3,
            "slow_period": 5,
            "position_size_pct": 10.0,
        })
        strategy.initialize(symbols=["AAPL"], initial_capital=Decimal("10000"), is_backtest=True)

        def _make_bar(price: float) -> BarEvent:
            candle = MagicMock()
            candle.symbol = "AAPL"
            candle.close = Decimal(str(price))
            candle.high = Decimal(str(price + 0.5))
            candle.low = Decimal(str(price - 0.5))
            event = MagicMock(spec=BarEvent)
            event.candle = candle
            event.timestamp = datetime.now(timezone.utc)
            return event

        # Establish golden cross (rising)
        for p in [100, 100, 100, 100, 100, 101, 102, 103, 104, 105]:
            strategy.on_bar(_make_bar(p))

        # Manually place a position so an exit can fire
        if "AAPL" not in strategy._open_positions:
            strategy._open_positions["AAPL"] = {
                "entry_price": 105.0,
                "quantity": 10.0,
                "entry_time": datetime.now(timezone.utc),
            }

        # Now decline — fast SMA should cross below slow SMA
        all_signals = []
        for p in [104, 103, 102, 101, 100, 99, 98]:
            all_signals.extend(strategy.on_bar(_make_bar(p)))

        sell_signals = [s for s in all_signals if str(s.side).endswith("SELL")]
        assert len(sell_signals) >= 1, "Expected at least one SELL signal on death cross"


class TestEventQueueOrdering:
    """Engine heap must not crash when events of different types share a timestamp."""

    def test_heap_tiebreak_different_event_types(self):
        import heapq
        from datetime import datetime, timezone
        from core.models.events import BarEvent, FillEvent
        from core.models.entities import UnifiedCandle
        from decimal import Decimal

        ts = datetime(2025, 1, 2, tzinfo=timezone.utc)
        from core.models.enums import DataProvider
        candle = UnifiedCandle(
            symbol="AAPL", interval="1D", timestamp=ts,
            open=Decimal("100"), high=Decimal("101"),
            low=Decimal("99"), close=Decimal("100"),
            volume=Decimal("1000"), provider=DataProvider.ALPACA,
        )
        bar = BarEvent(timestamp=ts, candle=candle)
        fill = FillEvent(timestamp=ts)

        heap = []
        seq = 0
        heapq.heappush(heap, (bar.timestamp, seq, bar)); seq += 1
        heapq.heappush(heap, (fill.timestamp, seq, fill)); seq += 1

        first = heapq.heappop(heap)
        second = heapq.heappop(heap)
        # Both pop without TypeError and seq order is preserved
        assert first[1] == 0
        assert second[1] == 1


# ── Background runner failure path tests ─────────────────────────────────────


class TestBackgroundRunnerFailurePath:
    """SILENT-06: _run_backtest_bg must update job status to 'failed' on crash."""

    def _make_session_ctx(self, job_row):
        """Return an async context manager that yields a mock session."""
        session = MagicMock()
        session.get = AsyncMock(return_value=job_row)
        session.commit = AsyncMock()
        session.rollback = AsyncMock()
        session.add = MagicMock()
        session.flush = AsyncMock()
        mock_ctx = MagicMock()
        mock_ctx.__aenter__ = AsyncMock(return_value=session)
        mock_ctx.__aexit__ = AsyncMock(return_value=False)
        return mock_ctx, session

    @pytest.mark.asyncio
    async def test_engine_crash_updates_status_to_failed(self):
        """When BacktestEngine.run() raises, job status must be set to 'failed'."""
        import asyncio
        from services.gateway.routers.backtests import _run_backtest_bg

        job_id = uuid.uuid4()
        job_row = _make_job_row(job_id=job_id, status="running")
        job_row.config = {
            "strategy_version_id": str(VERSION_ID),
            "start_date": "2025-01-01",
            "end_date": "2025-03-01",
            "symbols": ["AAPL"],
            "initial_capital": "10000",
            "data_granularity": "1Day",
        }
        job_row.strategy_id = STRATEGY_ID

        main_ctx, main_session = self._make_session_ctx(job_row)
        err_ctx, err_session = self._make_session_ctx(job_row)

        update_calls: list[tuple] = []

        async def mock_update_status(jid, status, **kwargs):
            update_calls.append((jid, status, kwargs))

        from core.repositories.backtest_repository import BacktestRepository
        main_repo = MagicMock(spec=BacktestRepository)
        main_repo.update_status = mock_update_status
        err_repo = MagicMock(spec=BacktestRepository)
        err_repo.update_status = mock_update_status

        session_call_count = 0

        def mock_factory():
            nonlocal session_call_count
            session_call_count += 1
            return main_ctx if session_call_count == 1 else err_ctx

        def mock_repo_factory(session):
            return main_repo if session is main_session else err_repo

        with (
            patch("services.gateway.routers.backtests.AsyncSessionFactory", mock_factory),
            patch("services.gateway.routers.backtests.BacktestRepository", mock_repo_factory),
            patch("services.gateway.routers.backtests.load_strategy_from_db",
                  new=AsyncMock(side_effect=RuntimeError("strategy load failed"))),
        ):
            await _run_backtest_bg(str(job_id), USER_ID)

        failed_calls = [(jid, s) for jid, s, _ in update_calls if s == "failed"]
        assert len(failed_calls) >= 1, "Status must be updated to 'failed' on crash"
        assert failed_calls[0][0] == job_id

    @pytest.mark.asyncio
    async def test_engine_crash_persists_error_message(self):
        """The error message from the exception must be stored in the DB row."""
        from services.gateway.routers.backtests import _run_backtest_bg

        job_id = uuid.uuid4()
        job_row = _make_job_row(job_id=job_id, status="running")
        job_row.config = {
            "strategy_version_id": str(VERSION_ID),
            "start_date": "2025-01-01",
            "end_date": "2025-03-01",
            "symbols": ["AAPL"],
            "initial_capital": "10000",
            "data_granularity": "1Day",
        }
        job_row.strategy_id = STRATEGY_ID

        main_ctx, main_session = self._make_session_ctx(job_row)
        err_ctx, err_session = self._make_session_ctx(job_row)

        update_calls: list[tuple] = []

        async def mock_update_status(jid, status, **kwargs):
            update_calls.append((jid, status, kwargs))

        from core.repositories.backtest_repository import BacktestRepository
        main_repo = MagicMock(spec=BacktestRepository)
        main_repo.update_status = mock_update_status
        err_repo = MagicMock(spec=BacktestRepository)
        err_repo.update_status = mock_update_status

        session_call_count = 0

        def mock_factory():
            nonlocal session_call_count
            session_call_count += 1
            return main_ctx if session_call_count == 1 else err_ctx

        def mock_repo_factory(session):
            return main_repo if session is main_session else err_repo

        error_msg = "data feed timeout after 30s"
        with (
            patch("services.gateway.routers.backtests.AsyncSessionFactory", mock_factory),
            patch("services.gateway.routers.backtests.BacktestRepository", mock_repo_factory),
            patch("services.gateway.routers.backtests.load_strategy_from_db",
                  new=AsyncMock(side_effect=RuntimeError(error_msg))),
        ):
            await _run_backtest_bg(str(job_id), USER_ID)

        failed_kwargs = [kw for _, s, kw in update_calls if s == "failed"]
        assert len(failed_kwargs) >= 1
        assert error_msg in failed_kwargs[0].get("error_message", "")
