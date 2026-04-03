import { createAction, props } from '@ngrx/store';
import { Strategy, StrategyConfig, StrategyVersion } from '../../shared/models/strategy.model';

// ── Load Strategies ─────────────────────────────────────────────────────────
export const loadStrategies = createAction('[Strategy] Load Strategies');
export const loadStrategiesSuccess = createAction(
  '[Strategy] Load Strategies Success',
  props<{ strategies: Strategy[] }>()
);
export const loadStrategiesFailure = createAction(
  '[Strategy] Load Strategies Failure',
  props<{ error: string }>()
);

// ── Load Single Strategy ────────────────────────────────────────────────────
export const loadStrategy = createAction(
  '[Strategy] Load Strategy',
  props<{ id: string }>()
);
export const loadStrategySuccess = createAction(
  '[Strategy] Load Strategy Success',
  props<{ strategy: Strategy }>()
);

// ── Create Strategy ─────────────────────────────────────────────────────────
export const createStrategy = createAction(
  '[Strategy] Create Strategy',
  props<{ config: StrategyConfig }>()
);
export const createStrategySuccess = createAction(
  '[Strategy] Create Strategy Success',
  props<{ strategy: Strategy }>()
);
export const createStrategyFailure = createAction(
  '[Strategy] Create Strategy Failure',
  props<{ error: string }>()
);

// ── Update Strategy ─────────────────────────────────────────────────────────
export const updateStrategy = createAction(
  '[Strategy] Update Strategy',
  props<{ id: string; config: StrategyConfig; changeSummary?: string }>()
);
export const updateStrategySuccess = createAction(
  '[Strategy] Update Strategy Success',
  props<{ id: string; versionId: string; configHash: string }>()
);

// ── Activate Version ────────────────────────────────────────────────────────
export const activateStrategyVersion = createAction(
  '[Strategy] Activate Version',
  props<{ strategyId: string; versionId: string }>()
);

// ── Load Versions ───────────────────────────────────────────────────────────
export const loadStrategyVersions = createAction(
  '[Strategy] Load Versions',
  props<{ strategyId: string }>()
);
export const loadStrategyVersionsSuccess = createAction(
  '[Strategy] Load Versions Success',
  props<{ strategyId: string; versions: StrategyVersion[] }>()
);

// ── Delete Strategy ─────────────────────────────────────────────────────────
export const deleteStrategy = createAction(
  '[Strategy] Delete Strategy',
  props<{ id: string }>()
);
export const deleteStrategySuccess = createAction(
  '[Strategy] Delete Strategy Success',
  props<{ id: string }>()
);
export const deleteStrategyFailure = createAction(
  '[Strategy] Delete Strategy Failure',
  props<{ error: string }>()
);

// ── UI State ────────────────────────────────────────────────────────────────
export const selectStrategy = createAction(
  '[Strategy] Select Strategy',
  props<{ id: string | null }>()
);
export const setEditingConfig = createAction(
  '[Strategy] Set Editing Config',
  props<{ config: StrategyConfig }>()
);
export const clearEditingConfig = createAction('[Strategy] Clear Editing Config');
