import { Injectable, inject } from '@angular/core';
import { Actions, createEffect, ofType } from '@ngrx/effects';
import { catchError, map, of, switchMap } from 'rxjs';
import { StrategyService } from '../../core/services/strategy.service';
import * as StrategyActions from './strategy.actions';

@Injectable()
export class StrategyEffects {
  private readonly actions$ = inject(Actions);
  private readonly strategyService = inject(StrategyService);

  loadStrategies$ = createEffect(() =>
    this.actions$.pipe(
      ofType(StrategyActions.loadStrategies),
      switchMap(() =>
        this.strategyService.list().pipe(
          map((strategies) => StrategyActions.loadStrategiesSuccess({ strategies })),
          catchError((err) =>
            of(StrategyActions.loadStrategiesFailure({
              error: err?.error?.detail ?? 'Failed to load strategies',
            }))
          )
        )
      )
    )
  );

  loadStrategy$ = createEffect(() =>
    this.actions$.pipe(
      ofType(StrategyActions.loadStrategy),
      switchMap(({ id }) =>
        this.strategyService.get(id).pipe(
          map((strategy) => StrategyActions.loadStrategySuccess({ strategy })),
          catchError(() => of(StrategyActions.loadStrategiesFailure({ error: 'Strategy not found' })))
        )
      )
    )
  );

  createStrategy$ = createEffect(() =>
    this.actions$.pipe(
      ofType(StrategyActions.createStrategy),
      switchMap(({ config }) =>
        this.strategyService.create({
          name: config.name,
          type: config.type,
          description: config.description ?? '',
          config: config as unknown as Record<string, unknown>,
          tags: config.metadata?.tags ?? [],
        }).pipe(
          map((strategy) => StrategyActions.createStrategySuccess({ strategy })),
          catchError((err) =>
            of(StrategyActions.createStrategyFailure({
              error: err?.error?.detail ?? 'Failed to create strategy',
            }))
          )
        )
      )
    )
  );

  updateStrategy$ = createEffect(() =>
    this.actions$.pipe(
      ofType(StrategyActions.updateStrategy),
      switchMap(({ id, config, changeSummary }) =>
        this.strategyService.update(id, {
          config: config as unknown as Record<string, unknown>,
          change_summary: changeSummary ?? '',
        }).pipe(
          switchMap(({ versionId, configHash }) =>
            // Reload the full strategy so store.config reflects the new version
            this.strategyService.get(id).pipe(
              switchMap((strategy) => [
                StrategyActions.loadStrategySuccess({ strategy }),
                StrategyActions.updateStrategySuccess({ id, versionId, configHash }),
              ]),
              catchError(() => of(StrategyActions.updateStrategySuccess({ id, versionId, configHash }))),
            )
          ),
          catchError(() => of(StrategyActions.loadStrategiesFailure({ error: 'Failed to update strategy' })))
        )
      )
    )
  );

  deleteStrategy$ = createEffect(() =>
    this.actions$.pipe(
      ofType(StrategyActions.deleteStrategy),
      switchMap(({ id }) =>
        this.strategyService.delete(id).pipe(
          map(() => StrategyActions.deleteStrategySuccess({ id })),
          catchError((err) =>
            of(StrategyActions.deleteStrategyFailure({
              error: err?.error?.detail ?? 'Failed to delete strategy',
            }))
          )
        )
      )
    )
  );

  loadVersions$ = createEffect(() =>
    this.actions$.pipe(
      ofType(StrategyActions.loadStrategyVersions),
      switchMap(({ strategyId }) =>
        this.strategyService.listVersions(strategyId).pipe(
          map((versions) =>
            StrategyActions.loadStrategyVersionsSuccess({ strategyId, versions })
          ),
          catchError(() => of(StrategyActions.loadStrategiesFailure({ error: 'Failed to load versions' })))
        )
      )
    )
  );
}
