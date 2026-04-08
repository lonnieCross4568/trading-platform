import { createAction, props } from '@ngrx/store';
import { AIRecommendation } from '../../shared/models/ai-recommendation.model';

export const loadRecommendations = createAction(
  '[AIRec] Load',
  props<{ strategyId: string }>()
);
export const loadRecommendationsSuccess = createAction(
  '[AIRec] Load Success',
  props<{ strategyId: string; recs: AIRecommendation[] }>()
);
export const loadRecommendationsFailure = createAction(
  '[AIRec] Load Failure',
  props<{ error: string }>()
);

export const triggerAnalysis = createAction(
  '[AIRec] Trigger Analysis',
  props<{ strategyId: string }>()
);
export const triggerAnalysisSuccess = createAction(
  '[AIRec] Trigger Analysis Success',
  props<{ strategyId: string }>()
);
export const triggerAnalysisFailure = createAction(
  '[AIRec] Trigger Analysis Failure',
  props<{ error: string }>()
);

export const approveRecommendation = createAction(
  '[AIRec] Approve',
  props<{ recId: string }>()
);
export const approveRecommendationSuccess = createAction(
  '[AIRec] Approve Success',
  props<{ rec: AIRecommendation }>()
);
export const approveRecommendationFailure = createAction(
  '[AIRec] Approve Failure',
  props<{ error: string }>()
);

export const rejectRecommendation = createAction(
  '[AIRec] Reject',
  props<{ recId: string; reason: string }>()
);
export const rejectRecommendationSuccess = createAction(
  '[AIRec] Reject Success',
  props<{ rec: AIRecommendation }>()
);
export const rejectRecommendationFailure = createAction(
  '[AIRec] Reject Failure',
  props<{ error: string }>()
);

export const selectRecommendation = createAction(
  '[AIRec] Select',
  props<{ recId: string | null }>()
);

// ── Self-tuning optimization loop ─────────────────────────────────────────────

export interface OptimizationLoopConfig {
  startDate: string;
  endDate: string;
  symbols: string[];
  dataGranularity: string;
  initialCapital: number;
  maxIterations: number;
  targetSharpe: number | null;
  targetWinRate: number | null;
  maxDrawdownPct: number | null;
  noImprovementRounds: number;
}

export interface IterationRecord {
  iteration: number;
  strategyVersion: number;
  metrics: {
    sharpeRatio: number;
    winRate: number;
    totalReturnPct: number;
    maxDrawdownPct: number;
    totalTrades: number;
    profitFactor: number;
  };
  changesApplied: { parameter: string; currentValue: unknown; proposedValue: unknown }[];
}

export interface OptimizationLoopStatus {
  loopId: string;
  strategyId: string;
  status: 'running' | 'completed' | 'cancelled' | 'failed';
  iteration: number;
  maxIterations: number;
  stopReason: string | null;
  history: IterationRecord[];
  startedAt: string;
  completedAt: string | null;
}

export const startOptimizationLoop = createAction(
  '[AIRec] Start Optimization Loop',
  props<{ strategyId: string; config: OptimizationLoopConfig }>()
);
export const startOptimizationLoopSuccess = createAction(
  '[AIRec] Start Optimization Loop Success',
  props<{ strategyId: string; loopStatus: OptimizationLoopStatus }>()
);
export const startOptimizationLoopFailure = createAction(
  '[AIRec] Start Optimization Loop Failure',
  props<{ error: string }>()
);

export const pollOptimizationStatus = createAction(
  '[AIRec] Poll Optimization Status',
  props<{ strategyId: string }>()
);
export const optimizationStatusUpdate = createAction(
  '[AIRec] Optimization Status Update',
  props<{ strategyId: string; loopStatus: OptimizationLoopStatus }>()
);

export const stopOptimizationLoop = createAction(
  '[AIRec] Stop Optimization Loop',
  props<{ strategyId: string }>()
);
export const stopOptimizationLoopSuccess = createAction(
  '[AIRec] Stop Optimization Loop Success',
  props<{ strategyId: string; loopStatus: OptimizationLoopStatus }>()
);

// ── Bayesian (Optuna) optimization ────────────────────────────────────────────

export interface BayesianOptimizeConfig {
  startDate: string;
  endDate: string;
  symbols: string[];
  dataGranularity: string;
  initialCapital: number;
  nTrials: number;
  objective: string;
  applyBest: boolean;
  walkForwardFolds: number;
}

export interface TrialRecord {
  trial: number;
  params: Record<string, unknown>;
  metrics: {
    sharpe_ratio: number;
    win_rate: number;
    total_return_pct: number;
    max_drawdown_pct: number;
    total_trades: number;
    profit_factor: number;
  };
  objective_value: number;
  pruned: boolean;
}

export interface BayesianJobStatus {
  jobId: string;
  strategyId: string;
  status: 'running' | 'completed' | 'cancelled' | 'failed';
  nTrials: number;
  trialsDone: number;
  trials: TrialRecord[];
  bestParams: Record<string, unknown>;
  bestMetrics: Record<string, number>;
  parameterImportances: Record<string, number>;
  validationMetrics: Record<string, number>;
  objectiveValue: number;
  aiAnalysis: string;
  error: string | null;
  startedAt: string;
  completedAt: string | null;
}

export const startBayesianOptimization = createAction(
  '[AIRec] Start Bayesian Optimization',
  props<{ strategyId: string; config: BayesianOptimizeConfig }>()
);
export const startBayesianOptimizationSuccess = createAction(
  '[AIRec] Start Bayesian Optimization Success',
  props<{ strategyId: string; jobStatus: BayesianJobStatus }>()
);
export const startBayesianOptimizationFailure = createAction(
  '[AIRec] Start Bayesian Optimization Failure',
  props<{ error: string }>()
);
export const bayesianStatusUpdate = createAction(
  '[AIRec] Bayesian Status Update',
  props<{ strategyId: string; jobStatus: BayesianJobStatus }>()
);
export const cancelBayesianOptimization = createAction(
  '[AIRec] Cancel Bayesian Optimization',
  props<{ strategyId: string }>()
);
export const cancelBayesianOptimizationSuccess = createAction(
  '[AIRec] Cancel Bayesian Optimization Success',
  props<{ strategyId: string; jobStatus: BayesianJobStatus }>()
);

export const applyBayesianBestParams = createAction(
  '[AIRec] Apply Bayesian Best Params',
  props<{ strategyId: string }>()
);
export const applyBayesianBestParamsSuccess = createAction(
  '[AIRec] Apply Bayesian Best Params Success',
  props<{ strategyId: string; newVersion: number }>()
);
export const applyBayesianBestParamsFailure = createAction(
  '[AIRec] Apply Bayesian Best Params Failure',
  props<{ error: string }>()
);

export const parseAnalysisToRecs = createAction(
  '[AIRec] Parse Analysis To Recs',
  props<{ strategyId: string }>()
);
export const parseAnalysisToRecsSuccess = createAction(
  '[AIRec] Parse Analysis To Recs Success',
  props<{ strategyId: string }>()
);
export const parseAnalysisToRecsFailure = createAction(
  '[AIRec] Parse Analysis To Recs Failure',
  props<{ error: string }>()
);
