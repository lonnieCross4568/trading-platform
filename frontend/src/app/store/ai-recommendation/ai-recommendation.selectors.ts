import { createFeatureSelector, createSelector } from '@ngrx/store';
import { AIRecommendationState, selectAll, selectEntities } from './ai-recommendation.reducer';

export const selectAIRecState =
  createFeatureSelector<AIRecommendationState>('aiRecommendation');

export const selectAllRecommendations = createSelector(selectAIRecState, selectAll);
export const selectAIRecEntities = createSelector(selectAIRecState, selectEntities);
export const selectAIRecLoading = createSelector(selectAIRecState, (s) => s.loading);
export const selectAIRecTriggering = createSelector(selectAIRecState, (s) => s.triggering);
export const selectAIRecError = createSelector(selectAIRecState, (s) => s.error);
export const selectSelectedRecId = createSelector(selectAIRecState, (s) => s.selectedRecId);

export const selectRecsForStrategy = (strategyId: string) =>
  createSelector(selectAllRecommendations, (recs) =>
    recs.filter((r) => r.strategyId === strategyId)
  );

export const selectPendingRecsForStrategy = (strategyId: string) =>
  createSelector(selectAllRecommendations, (recs) =>
    recs.filter((r) => r.strategyId === strategyId && r.status === 'pending')
  );

export const selectSelectedRecommendation = createSelector(
  selectAIRecEntities,
  selectSelectedRecId,
  (entities, id) => (id ? (entities[id] ?? null) : null)
);

export const selectOptimizationLoop = createSelector(selectAIRecState, (s) => s.optimizationLoop);
export const selectLoopStarting = createSelector(selectAIRecState, (s) => s.loopStarting);
export const selectLoopError = createSelector(selectAIRecState, (s) => s.loopError);

export const selectBayesianJob = createSelector(selectAIRecState, (s) => s.bayesianJob);
export const selectBayesianStarting = createSelector(selectAIRecState, (s) => s.bayesianStarting);
export const selectBayesianError = createSelector(selectAIRecState, (s) => s.bayesianError);
export const selectBayesianApplying = createSelector(selectAIRecState, (s) => s.bayesianApplying);
export const selectBayesianApplied = createSelector(selectAIRecState, (s) => s.bayesianApplied);
export const selectBayesianParsing = createSelector(selectAIRecState, (s) => s.bayesianParsing);
