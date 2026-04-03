import { Injectable, inject } from '@angular/core';
import { Actions, createEffect, ofType } from '@ngrx/effects';
import { EMPTY, catchError, exhaustMap, interval, map, mergeMap, of, switchMap, takeWhile } from 'rxjs';
import { AiRecommendationService } from '../../core/services/ai-recommendation.service';
import * as AIRecActions from './ai-recommendation.actions';

@Injectable()
export class AIRecommendationEffects {
  private readonly actions$ = inject(Actions);
  private readonly service = inject(AiRecommendationService);

  loadRecommendations$ = createEffect(() =>
    this.actions$.pipe(
      ofType(AIRecActions.loadRecommendations),
      switchMap(({ strategyId }) =>
        this.service.listRecommendations({ strategy_id: strategyId }).pipe(
          map((recs) => AIRecActions.loadRecommendationsSuccess({ strategyId, recs })),
          catchError((err) =>
            of(AIRecActions.loadRecommendationsFailure({
              error: err?.error?.detail ?? 'Failed to load recommendations',
            }))
          )
        )
      )
    )
  );

  triggerAnalysis$ = createEffect(() =>
    this.actions$.pipe(
      ofType(AIRecActions.triggerAnalysis),
      switchMap(({ strategyId }) =>
        this.service.triggerAnalysis(strategyId).pipe(
          mergeMap(() => [
            AIRecActions.triggerAnalysisSuccess({ strategyId }),
            AIRecActions.loadRecommendations({ strategyId }),
          ]),
          catchError((err) =>
            of(AIRecActions.triggerAnalysisFailure({
              error: err?.error?.detail ?? 'Analysis failed',
            }))
          )
        )
      )
    )
  );

  approveRecommendation$ = createEffect(() =>
    this.actions$.pipe(
      ofType(AIRecActions.approveRecommendation),
      switchMap(({ recId }) =>
        this.service.approve(recId).pipe(
          map((rec) => AIRecActions.approveRecommendationSuccess({ rec })),
          catchError((err) =>
            of(AIRecActions.approveRecommendationFailure({
              error: err?.error?.detail ?? 'Failed to approve',
            }))
          )
        )
      )
    )
  );

  rejectRecommendation$ = createEffect(() =>
    this.actions$.pipe(
      ofType(AIRecActions.rejectRecommendation),
      switchMap(({ recId, reason }) =>
        this.service.reject(recId, reason).pipe(
          map((rec) => AIRecActions.rejectRecommendationSuccess({ rec })),
          catchError((err) =>
            of(AIRecActions.rejectRecommendationFailure({
              error: err?.error?.detail ?? 'Failed to reject',
            }))
          )
        )
      )
    )
  );

  startOptimizationLoop$ = createEffect(() =>
    this.actions$.pipe(
      ofType(AIRecActions.startOptimizationLoop),
      switchMap(({ strategyId, config }) =>
        this.service.startOptimizationLoop(strategyId, config).pipe(
          map((loopStatus) => AIRecActions.startOptimizationLoopSuccess({ strategyId, loopStatus })),
          catchError((err) =>
            of(AIRecActions.startOptimizationLoopFailure({
              error: err?.error?.detail ?? 'Failed to start optimization loop',
            }))
          )
        )
      )
    )
  );

  // Poll status every 6 seconds while the loop is running
  pollOptimizationStatus$ = createEffect(() =>
    this.actions$.pipe(
      ofType(AIRecActions.startOptimizationLoopSuccess),
      switchMap(({ strategyId }) =>
        interval(6000).pipe(
          exhaustMap(() =>
            this.service.getOptimizationStatus(strategyId).pipe(catchError(() => EMPTY))
          ),
          map((loopStatus) => AIRecActions.optimizationStatusUpdate({ strategyId, loopStatus })),
          takeWhile((action) => action.loopStatus.status === 'running', true)
        )
      )
    )
  );

  stopOptimizationLoop$ = createEffect(() =>
    this.actions$.pipe(
      ofType(AIRecActions.stopOptimizationLoop),
      switchMap(({ strategyId }) =>
        this.service.stopOptimizationLoop(strategyId).pipe(
          map((loopStatus) => AIRecActions.stopOptimizationLoopSuccess({ strategyId, loopStatus })),
          catchError(() => EMPTY)
        )
      )
    )
  );

  startBayesianOptimization$ = createEffect(() =>
    this.actions$.pipe(
      ofType(AIRecActions.startBayesianOptimization),
      switchMap(({ strategyId, config }) =>
        this.service.startBayesianOptimization(strategyId, config).pipe(
          map((jobStatus) => AIRecActions.startBayesianOptimizationSuccess({ strategyId, jobStatus })),
          catchError((err) =>
            of(AIRecActions.startBayesianOptimizationFailure({
              error: err?.error?.detail ?? 'Failed to start Bayesian optimization',
            }))
          )
        )
      )
    )
  );

  pollBayesianStatus$ = createEffect(() =>
    this.actions$.pipe(
      ofType(AIRecActions.startBayesianOptimizationSuccess),
      switchMap(({ strategyId }) =>
        interval(4000).pipe(
          exhaustMap(() =>
            this.service.getBayesianOptimizationStatus(strategyId).pipe(catchError(() => EMPTY))
          ),
          map((jobStatus) => AIRecActions.bayesianStatusUpdate({ strategyId, jobStatus })),
          takeWhile((action) => action.jobStatus.status === 'running', true)
        )
      )
    )
  );

  cancelBayesianOptimization$ = createEffect(() =>
    this.actions$.pipe(
      ofType(AIRecActions.cancelBayesianOptimization),
      switchMap(({ strategyId }) =>
        this.service.cancelBayesianOptimization(strategyId).pipe(
          map((jobStatus) => AIRecActions.cancelBayesianOptimizationSuccess({ strategyId, jobStatus })),
          catchError(() => EMPTY)
        )
      )
    )
  );

  applyBayesianBestParams$ = createEffect(() =>
    this.actions$.pipe(
      ofType(AIRecActions.applyBayesianBestParams),
      switchMap(({ strategyId }) =>
        this.service.applyBayesianBestParams(strategyId).pipe(
          map(({ newVersion }) =>
            AIRecActions.applyBayesianBestParamsSuccess({ strategyId, newVersion })
          ),
          catchError((err) =>
            of(AIRecActions.applyBayesianBestParamsFailure({
              error: err?.error?.detail ?? 'Failed to apply best parameters',
            }))
          )
        )
      )
    )
  );

  parseAnalysisToRecs$ = createEffect(() =>
    this.actions$.pipe(
      ofType(AIRecActions.parseAnalysisToRecs),
      switchMap(({ strategyId }) =>
        this.service.parseAnalysisToRecs(strategyId).pipe(
          mergeMap(() => [
            AIRecActions.parseAnalysisToRecsSuccess({ strategyId }),
            AIRecActions.loadRecommendations({ strategyId }),
          ]),
          catchError((err) =>
            of(AIRecActions.parseAnalysisToRecsFailure({
              error: err?.error?.detail ?? 'Failed to create recommendations from analysis',
            }))
          )
        )
      )
    )
  );
}
