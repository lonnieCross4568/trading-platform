import { createFeatureSelector, createSelector } from '@ngrx/store';
import { BacktestState, selectAll, selectEntities } from './backtest.reducer';

export const selectBacktestState =
  createFeatureSelector<BacktestState>('backtest');

export const selectAllBacktests = createSelector(selectBacktestState, selectAll);
export const selectBacktestEntities = createSelector(
  selectBacktestState,
  selectEntities
);
export const selectBacktestLoading = createSelector(
  selectBacktestState,
  (s) => s.loading
);
export const selectBacktestSubmitting = createSelector(
  selectBacktestState,
  (s) => s.submitting
);
export const selectBacktestError = createSelector(
  selectBacktestState,
  (s) => s.error
);
export const selectSelectedBacktestJobId = createSelector(
  selectBacktestState,
  (s) => s.selectedJobId
);
export const selectSelectedBacktestJob = createSelector(
  selectBacktestEntities,
  selectSelectedBacktestJobId,
  (entities, id) => (id ? (entities[id] ?? null) : null)
);
export const selectBacktestResultForJob = (jobId: string) =>
  createSelector(selectBacktestState, (s) => s.results[jobId] ?? null);

export const selectBacktestTradesForJob = (jobId: string) =>
  createSelector(selectBacktestState, (s) => s.trades[jobId] ?? null);

export const selectSelectedJobResult = createSelector(
  selectBacktestState,
  selectSelectedBacktestJobId,
  (s, id) => (id ? (s.results[id] ?? null) : null)
);

export const selectSelectedJobTrades = createSelector(
  selectBacktestState,
  selectSelectedBacktestJobId,
  (s, id) => (id ? (s.trades[id] ?? null) : null)
);
