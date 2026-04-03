import { Injectable, inject } from '@angular/core';
import { Actions, createEffect, ofType } from '@ngrx/effects';
import {
  catchError,
  filter,
  map,
  mergeMap,
  of,
  switchMap,
  interval,
  startWith,
  exhaustMap,
  EMPTY,
  from,
  takeUntil,
} from 'rxjs';
import { BacktestService } from '../../core/services/backtest.service';
import * as BacktestActions from './backtest.actions';

const TERMINAL_STATUSES = ['completed', 'failed', 'cancelled'];

@Injectable()
export class BacktestEffects {
  private readonly actions$ = inject(Actions);
  private readonly backtestService = inject(BacktestService);

  loadBacktests$ = createEffect(() =>
    this.actions$.pipe(
      ofType(BacktestActions.loadBacktests),
      switchMap(({ strategyId, status }) =>
        this.backtestService
          .list({ strategy_id: strategyId, status })
          .pipe(
            map((jobs) => BacktestActions.loadBacktestsSuccess({ jobs })),
            catchError((err) =>
              of(
                BacktestActions.loadBacktestsFailure({
                  error: err?.error?.detail ?? 'Failed to load backtests',
                })
              )
            )
          )
      )
    )
  );

  submitBacktest$ = createEffect(() =>
    this.actions$.pipe(
      ofType(BacktestActions.submitBacktest),
      switchMap(({ request }) =>
        this.backtestService.submit(request).pipe(
          mergeMap(({ job_id }) =>
            from([
              BacktestActions.submitBacktestSuccess({ jobId: job_id }),
              BacktestActions.loadBacktests({}),
              BacktestActions.pollBacktestStatus({ jobId: job_id }),
            ])
          ),
          catchError((err) =>
            of(
              BacktestActions.submitBacktestFailure({
                error: err?.error?.detail ?? 'Failed to submit backtest',
              })
            )
          )
        )
      )
    )
  );

  /**
   * Poll every 3 seconds until a terminal status is received or stopPolling fires.
   */
  pollStatus$ = createEffect(() =>
    this.actions$.pipe(
      ofType(BacktestActions.pollBacktestStatus),
      switchMap(({ jobId }) =>
        interval(3000).pipe(
          startWith(0),
          exhaustMap(() =>
            this.backtestService.getStatus(jobId).pipe(catchError(() => EMPTY))
          ),
          takeUntil(
            this.actions$.pipe(
              ofType(BacktestActions.stopPolling),
              filter((a) => a.jobId === jobId)
            )
          ),
          map((job) => BacktestActions.pollBacktestStatusUpdate({ job }))
        )
      )
    )
  );

  /** When a terminal status arrives, stop polling and auto-load results if completed. */
  onTerminalStatus$ = createEffect(() =>
    this.actions$.pipe(
      ofType(BacktestActions.pollBacktestStatusUpdate),
      filter(({ job }) => TERMINAL_STATUSES.includes(job.status)),
      mergeMap(({ job }) => {
        if (job.status === 'completed') {
          return from([
            BacktestActions.stopPolling({ jobId: job.id }),
            BacktestActions.loadBacktestResult({ jobId: job.id }),
          ]);
        }
        return of(BacktestActions.stopPolling({ jobId: job.id }));
      })
    )
  );

  loadBacktestResult$ = createEffect(() =>
    this.actions$.pipe(
      ofType(BacktestActions.loadBacktestResult),
      mergeMap(({ jobId }) =>
        this.backtestService.getResult(jobId).pipe(
          map((result) =>
            BacktestActions.loadBacktestResultSuccess({ jobId, result })
          ),
          catchError((err) =>
            of(
              BacktestActions.loadBacktestResultFailure({
                error: err?.error?.detail ?? 'Failed to load results',
              })
            )
          )
        )
      )
    )
  );

  loadBacktestTrades$ = createEffect(() =>
    this.actions$.pipe(
      ofType(BacktestActions.loadBacktestTrades),
      switchMap(({ jobId, limit, offset, symbol }) =>
        this.backtestService.getTrades(jobId, { limit, offset, symbol }).pipe(
          map((page) =>
            BacktestActions.loadBacktestTradesSuccess({ jobId, page })
          ),
          catchError((err) =>
            of(
              BacktestActions.loadBacktestTradesFailure({
                error: err?.error?.detail ?? 'Failed to load trades',
              })
            )
          )
        )
      )
    )
  );

  cancelBacktest$ = createEffect(() =>
    this.actions$.pipe(
      ofType(BacktestActions.cancelBacktest),
      switchMap(({ jobId }) =>
        this.backtestService.cancel(jobId).pipe(
          mergeMap(() =>
            from([
              BacktestActions.cancelBacktestSuccess({ jobId }),
              BacktestActions.stopPolling({ jobId }),
            ])
          ),
          catchError((err) =>
            of(
              BacktestActions.cancelBacktestFailure({
                error: err?.error?.detail ?? 'Failed to cancel backtest',
              })
            )
          )
        )
      )
    )
  );
}
