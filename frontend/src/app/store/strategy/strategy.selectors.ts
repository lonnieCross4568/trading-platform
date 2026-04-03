import { createFeatureSelector, createSelector } from '@ngrx/store';
import { StrategyState, selectAll, selectEntities } from './strategy.reducer';

export const selectStrategyState = createFeatureSelector<StrategyState>('strategy');

export const selectAllStrategies = createSelector(selectStrategyState, selectAll);
export const selectStrategyEntities = createSelector(selectStrategyState, selectEntities);
export const selectStrategyLoading = createSelector(selectStrategyState, (s) => s.loading);
export const selectStrategyError = createSelector(selectStrategyState, (s) => s.error);
export const selectSelectedStrategyId = createSelector(selectStrategyState, (s) => s.selectedStrategyId);
export const selectEditingConfig = createSelector(selectStrategyState, (s) => s.editingConfig);

export const selectSelectedStrategy = createSelector(
  selectStrategyEntities,
  selectSelectedStrategyId,
  (entities, id) => (id ? entities[id] : null)
);

export const selectVersionsForStrategy = (strategyId: string) =>
  createSelector(selectStrategyState, (s) => s.versions[strategyId] ?? []);
