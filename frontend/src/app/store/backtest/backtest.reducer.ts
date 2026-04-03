import { createEntityAdapter, EntityAdapter, EntityState } from '@ngrx/entity';
import { createReducer, on } from '@ngrx/store';
import { BacktestJob, BacktestResult, BacktestTradesPage } from '../../shared/models/backtest.model';
import * as BacktestActions from './backtest.actions';

export interface BacktestState extends EntityState<BacktestJob> {
  selectedJobId: string | null;
  results: Record<string, BacktestResult>;      // keyed by jobId
  trades: Record<string, BacktestTradesPage>;   // keyed by jobId
  loading: boolean;
  submitting: boolean;
  error: string | null;
}

const adapter: EntityAdapter<BacktestJob> = createEntityAdapter<BacktestJob>({
  selectId: (j) => j.id,
  sortComparer: (a, b) =>
    new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime(),
});

const initialState: BacktestState = adapter.getInitialState({
  selectedJobId: null,
  results: {},
  trades: {},
  loading: false,
  submitting: false,
  error: null,
});

export const backtestReducer = createReducer(
  initialState,

  // Load list
  on(BacktestActions.loadBacktests, (state) => ({
    ...state,
    loading: true,
    error: null,
  })),
  on(BacktestActions.loadBacktestsSuccess, (state, { jobs }) =>
    adapter.setAll(jobs, { ...state, loading: false })
  ),
  on(BacktestActions.loadBacktestsFailure, (state, { error }) => ({
    ...state,
    loading: false,
    error,
  })),

  // Submit
  on(BacktestActions.submitBacktest, (state) => ({
    ...state,
    submitting: true,
    error: null,
  })),
  on(BacktestActions.submitBacktestSuccess, (state) => ({
    ...state,
    submitting: false,
  })),
  on(BacktestActions.submitBacktestFailure, (state, { error }) => ({
    ...state,
    submitting: false,
    error,
  })),

  // Poll status update — upsert the job in the entity collection
  on(BacktestActions.pollBacktestStatusUpdate, (state, { job }) =>
    adapter.upsertOne(job, state)
  ),

  // Load result
  on(BacktestActions.loadBacktestResultSuccess, (state, { jobId, result }) => ({
    ...state,
    results: { ...state.results, [jobId]: result },
  })),
  on(BacktestActions.loadBacktestResultFailure, (state, { error }) => ({
    ...state,
    error,
  })),

  // Load trades
  on(BacktestActions.loadBacktestTradesSuccess, (state, { jobId, page }) => ({
    ...state,
    trades: { ...state.trades, [jobId]: page },
  })),
  on(BacktestActions.loadBacktestTradesFailure, (state, { error }) => ({
    ...state,
    error,
  })),

  // Cancel
  on(BacktestActions.cancelBacktestSuccess, (state, { jobId }) =>
    adapter.updateOne({ id: jobId, changes: { status: 'cancelled' } }, state)
  ),
  on(BacktestActions.cancelBacktestFailure, (state, { error }) => ({
    ...state,
    error,
  })),

  // UI
  on(BacktestActions.selectBacktest, (state, { jobId }) => ({
    ...state,
    selectedJobId: jobId,
  })),
);

export const { selectAll, selectEntities, selectIds, selectTotal } =
  adapter.getSelectors();
