import { createAction, props } from '@ngrx/store';
import {
  BacktestJob,
  BacktestResult,
  BacktestTradesPage,
  SubmitBacktestRequest,
} from '../../shared/models/backtest.model';

// ── Load list ────────────────────────────────────────────────────────────────
export const loadBacktests = createAction(
  '[Backtest] Load Backtests',
  props<{ strategyId?: string; status?: string }>()
);
export const loadBacktestsSuccess = createAction(
  '[Backtest] Load Backtests Success',
  props<{ jobs: BacktestJob[] }>()
);
export const loadBacktestsFailure = createAction(
  '[Backtest] Load Backtests Failure',
  props<{ error: string }>()
);

// ── Submit ───────────────────────────────────────────────────────────────────
export const submitBacktest = createAction(
  '[Backtest] Submit',
  props<{ request: SubmitBacktestRequest }>()
);
export const submitBacktestSuccess = createAction(
  '[Backtest] Submit Success',
  props<{ jobId: string }>()
);
export const submitBacktestFailure = createAction(
  '[Backtest] Submit Failure',
  props<{ error: string }>()
);

// ── Poll status ──────────────────────────────────────────────────────────────
export const pollBacktestStatus = createAction(
  '[Backtest] Poll Status',
  props<{ jobId: string }>()
);
export const pollBacktestStatusUpdate = createAction(
  '[Backtest] Poll Status Update',
  props<{ job: BacktestJob }>()
);
export const stopPolling = createAction(
  '[Backtest] Stop Polling',
  props<{ jobId: string }>()
);

// ── Load result ──────────────────────────────────────────────────────────────
export const loadBacktestResult = createAction(
  '[Backtest] Load Result',
  props<{ jobId: string }>()
);
export const loadBacktestResultSuccess = createAction(
  '[Backtest] Load Result Success',
  props<{ jobId: string; result: BacktestResult }>()
);
export const loadBacktestResultFailure = createAction(
  '[Backtest] Load Result Failure',
  props<{ error: string }>()
);

// ── Load trades ──────────────────────────────────────────────────────────────
export const loadBacktestTrades = createAction(
  '[Backtest] Load Trades',
  props<{ jobId: string; limit?: number; offset?: number; symbol?: string }>()
);
export const loadBacktestTradesSuccess = createAction(
  '[Backtest] Load Trades Success',
  props<{ jobId: string; page: BacktestTradesPage }>()
);
export const loadBacktestTradesFailure = createAction(
  '[Backtest] Load Trades Failure',
  props<{ error: string }>()
);

// ── Cancel ───────────────────────────────────────────────────────────────────
export const cancelBacktest = createAction(
  '[Backtest] Cancel',
  props<{ jobId: string }>()
);
export const cancelBacktestSuccess = createAction(
  '[Backtest] Cancel Success',
  props<{ jobId: string }>()
);
export const cancelBacktestFailure = createAction(
  '[Backtest] Cancel Failure',
  props<{ error: string }>()
);

// ── UI ───────────────────────────────────────────────────────────────────────
export const selectBacktest = createAction(
  '[Backtest] Select',
  props<{ jobId: string | null }>()
);
