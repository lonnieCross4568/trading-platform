import { createEntityAdapter, EntityAdapter, EntityState } from '@ngrx/entity';
import { createReducer, on } from '@ngrx/store';
import { AIRecommendation } from '../../shared/models/ai-recommendation.model';
import * as AIRecActions from './ai-recommendation.actions';
import type { OptimizationLoopStatus } from './ai-recommendation.actions';

export interface AIRecommendationState extends EntityState<AIRecommendation> {
  loadedStrategyIds: string[];
  selectedRecId: string | null;
  triggering: boolean;
  loading: boolean;
  error: string | null;
  optimizationLoop: OptimizationLoopStatus | null;
  loopStarting: boolean;
  loopError: string | null;
  bayesianJob: import('./ai-recommendation.actions').BayesianJobStatus | null;
  bayesianStarting: boolean;
  bayesianError: string | null;
  bayesianApplying: boolean;
  bayesianApplied: boolean;
  bayesianParsing: boolean;
}

const adapter: EntityAdapter<AIRecommendation> = createEntityAdapter<AIRecommendation>({
  selectId: (r) => r.id,
  sortComparer: (a, b) => new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime(),
});

const initialState: AIRecommendationState = adapter.getInitialState({
  loadedStrategyIds: [],
  selectedRecId: null,
  triggering: false,
  loading: false,
  error: null,
  optimizationLoop: null,
  loopStarting: false,
  loopError: null,
  bayesianJob: null,
  bayesianStarting: false,
  bayesianError: null,
  bayesianApplying: false,
  bayesianApplied: false,
  bayesianParsing: false,
});

export const aiRecommendationReducer = createReducer(
  initialState,

  on(AIRecActions.loadRecommendations, (state) => ({ ...state, loading: true, error: null })),
  on(AIRecActions.loadRecommendationsSuccess, (state, { strategyId, recs }) =>
    adapter.upsertMany(recs, {
      ...state,
      loading: false,
      loadedStrategyIds: state.loadedStrategyIds.includes(strategyId)
        ? state.loadedStrategyIds
        : [...state.loadedStrategyIds, strategyId],
    })
  ),
  on(AIRecActions.loadRecommendationsFailure, (state, { error }) => ({ ...state, loading: false, error })),

  on(AIRecActions.triggerAnalysis, (state) => ({ ...state, triggering: true, error: null })),
  on(AIRecActions.triggerAnalysisSuccess, (state) => ({ ...state, triggering: false })),
  on(AIRecActions.triggerAnalysisFailure, (state, { error }) => ({ ...state, triggering: false, error })),

  on(AIRecActions.approveRecommendationSuccess, (state, { rec }) => adapter.upsertOne(rec, state)),
  on(AIRecActions.approveRecommendationFailure, (state, { error }) => ({ ...state, error })),

  on(AIRecActions.rejectRecommendationSuccess, (state, { rec }) => adapter.upsertOne(rec, state)),
  on(AIRecActions.rejectRecommendationFailure, (state, { error }) => ({ ...state, error })),

  on(AIRecActions.selectRecommendation, (state, { recId }) => ({ ...state, selectedRecId: recId })),

  on(AIRecActions.startOptimizationLoop, (state) => ({ ...state, loopStarting: true, loopError: null })),
  on(AIRecActions.startOptimizationLoopSuccess, (state, { loopStatus }) => ({
    ...state, loopStarting: false, optimizationLoop: loopStatus,
  })),
  on(AIRecActions.startOptimizationLoopFailure, (state, { error }) => ({
    ...state, loopStarting: false, loopError: error,
  })),

  on(AIRecActions.optimizationStatusUpdate, (state, { loopStatus }) => ({
    ...state, optimizationLoop: loopStatus,
  })),

  on(AIRecActions.stopOptimizationLoopSuccess, (state, { loopStatus }) => ({
    ...state, optimizationLoop: loopStatus,
  })),

  on(AIRecActions.startBayesianOptimization, (state) => ({
    ...state, bayesianStarting: true, bayesianError: null, bayesianApplied: false,
  })),
  on(AIRecActions.startBayesianOptimizationSuccess, (state, { jobStatus }) => ({
    ...state, bayesianStarting: false, bayesianJob: jobStatus,
  })),
  on(AIRecActions.startBayesianOptimizationFailure, (state, { error }) => ({
    ...state, bayesianStarting: false, bayesianError: error,
  })),
  on(AIRecActions.bayesianStatusUpdate, (state, { jobStatus }) => ({
    ...state, bayesianJob: jobStatus,
  })),
  on(AIRecActions.cancelBayesianOptimizationSuccess, (state, { jobStatus }) => ({
    ...state, bayesianJob: jobStatus,
  })),

  on(AIRecActions.applyBayesianBestParams, (state) => ({ ...state, bayesianApplying: true, bayesianError: null })),
  on(AIRecActions.applyBayesianBestParamsSuccess, (state) => ({
    ...state, bayesianApplying: false, bayesianApplied: true,
  })),
  on(AIRecActions.applyBayesianBestParamsFailure, (state, { error }) => ({
    ...state, bayesianApplying: false, bayesianError: error,
  })),

  on(AIRecActions.parseAnalysisToRecs, (state) => ({ ...state, bayesianParsing: true, bayesianError: null })),
  on(AIRecActions.parseAnalysisToRecsSuccess, (state) => ({ ...state, bayesianParsing: false })),
  on(AIRecActions.parseAnalysisToRecsFailure, (state, { error }) => ({
    ...state, bayesianParsing: false, bayesianError: error,
  })),
);

export const { selectAll, selectEntities, selectIds, selectTotal } = adapter.getSelectors();
