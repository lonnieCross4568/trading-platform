import { Injectable, inject } from '@angular/core';
import { HttpClient, HttpParams } from '@angular/common/http';
import { Observable } from 'rxjs';
import { map } from 'rxjs/operators';
import { AIRecommendation, RecommendationStatus, recommendationFromApi } from '../../shared/models/ai-recommendation.model';
import type { OptimizationLoopConfig, OptimizationLoopStatus, BayesianOptimizeConfig, BayesianJobStatus, TrialRecord } from '../../store/ai-recommendation/ai-recommendation.actions';

@Injectable({ providedIn: 'root' })
export class AiRecommendationService {
  private readonly http = inject(HttpClient);
  private readonly base = '/api/v1/ai';

  triggerAnalysis(strategyId: string): Observable<{ strategy_id: string; status: string }> {
    return this.http.post<{ strategy_id: string; status: string }>(
      `${this.base}/analyze/${strategyId}`,
      null
    );
  }

  listRecommendations(opts?: {
    strategy_id?: string;
    status?: RecommendationStatus;
    limit?: number;
  }): Observable<AIRecommendation[]> {
    let params = new HttpParams();
    if (opts?.strategy_id) params = params.set('strategy_id', opts.strategy_id);
    if (opts?.status) params = params.set('status', opts.status);
    if (opts?.limit != null) params = params.set('limit', String(opts.limit));
    return this.http
      .get<Record<string, unknown>[]>(`${this.base}/recommendations`, { params })
      .pipe(map((items) => items.map(recommendationFromApi)));
  }

  getRecommendation(recId: string): Observable<AIRecommendation> {
    return this.http
      .get<Record<string, unknown>>(`${this.base}/recommendations/${recId}`)
      .pipe(map(recommendationFromApi));
  }

  approve(recId: string): Observable<AIRecommendation> {
    return this.http
      .post<Record<string, unknown>>(`${this.base}/recommendations/${recId}/approve`, null)
      .pipe(map(recommendationFromApi));
  }

  reject(recId: string, reason: string): Observable<AIRecommendation> {
    return this.http
      .post<Record<string, unknown>>(`${this.base}/recommendations/${recId}/reject`, { reason })
      .pipe(map(recommendationFromApi));
  }

  startOptimizationLoop(strategyId: string, config: OptimizationLoopConfig): Observable<OptimizationLoopStatus> {
    return this.http.post<Record<string, unknown>>(
      `${this.base}/optimize/${strategyId}`,
      {
        backtest_config: {
          start_date: config.startDate,
          end_date: config.endDate,
          symbols: config.symbols,
          data_granularity: config.dataGranularity,
          initial_capital: config.initialCapital,
          warm_up_periods: 30,
          use_level2: false,
        },
        max_iterations: config.maxIterations,
        target_sharpe: config.targetSharpe,
        target_win_rate: config.targetWinRate,
        max_drawdown_pct: config.maxDrawdownPct,
        no_improvement_rounds: config.noImprovementRounds,
      }
    ).pipe(map(loopStatusFromApi));
  }

  getOptimizationStatus(strategyId: string): Observable<OptimizationLoopStatus> {
    return this.http
      .get<Record<string, unknown>>(`${this.base}/optimize/${strategyId}/status`)
      .pipe(map(loopStatusFromApi));
  }

  stopOptimizationLoop(strategyId: string): Observable<OptimizationLoopStatus> {
    return this.http
      .delete<Record<string, unknown>>(`${this.base}/optimize/${strategyId}`)
      .pipe(map(loopStatusFromApi));
  }

  startBayesianOptimization(strategyId: string, config: BayesianOptimizeConfig): Observable<BayesianJobStatus> {
    return this.http.post<Record<string, unknown>>(
      `${this.base}/bayesian-optimize/${strategyId}`,
      {
        backtest_config: {
          start_date: config.startDate,
          end_date: config.endDate,
          symbols: config.symbols,
          data_granularity: config.dataGranularity,
          initial_capital: config.initialCapital,
          warm_up_periods: 30,
          use_level2: false,
        },
        n_trials: config.nTrials,
        objective: config.objective,
        apply_best: config.applyBest,
        walk_forward_folds: config.walkForwardFolds,
      }
    ).pipe(map(bayesianJobFromApi));
  }

  getBayesianOptimizationStatus(strategyId: string): Observable<BayesianJobStatus> {
    return this.http
      .get<Record<string, unknown>>(`${this.base}/bayesian-optimize/${strategyId}/status`)
      .pipe(map(bayesianJobFromApi));
  }

  cancelBayesianOptimization(strategyId: string): Observable<BayesianJobStatus> {
    return this.http
      .delete<Record<string, unknown>>(`${this.base}/bayesian-optimize/${strategyId}`)
      .pipe(map(bayesianJobFromApi));
  }

  applyBayesianBestParams(strategyId: string): Observable<{ applied: boolean; newVersion: number }> {
    return this.http.post<{ applied: boolean; new_version: number }>(
      `${this.base}/bayesian-optimize/${strategyId}/apply`,
      null
    ).pipe(map((r) => ({ applied: r.applied, newVersion: r.new_version })));
  }

  parseAnalysisToRecs(strategyId: string): Observable<void> {
    return this.http
      .post<unknown>(`${this.base}/bayesian-optimize/${strategyId}/parse-analysis`, null)
      .pipe(map(() => undefined));
  }
}

function bayesianJobFromApi(raw: Record<string, unknown>): BayesianJobStatus {
  return {
    jobId: String(raw['job_id'] ?? ''),
    strategyId: String(raw['strategy_id'] ?? ''),
    status: (raw['status'] as BayesianJobStatus['status']) ?? 'failed',
    nTrials: Number(raw['n_trials'] ?? 0),
    trialsDone: Number(raw['trials_done'] ?? 0),
    trials: ((raw['trials'] as unknown[]) ?? []) as TrialRecord[],
    bestParams: (raw['best_params'] as Record<string, unknown>) ?? {},
    bestMetrics: (raw['best_metrics'] as Record<string, number>) ?? {},
    parameterImportances: (raw['parameter_importances'] as Record<string, number>) ?? {},
    validationMetrics: (raw['validation_metrics'] as Record<string, number>) ?? {},
    objectiveValue: Number(raw['objective_value'] ?? 0),
    aiAnalysis: String(raw['ai_analysis'] ?? ''),
    error: raw['error'] ? String(raw['error']) : null,
    startedAt: String(raw['started_at'] ?? ''),
    completedAt: raw['completed_at'] ? String(raw['completed_at']) : null,
  };
}

function loopStatusFromApi(raw: Record<string, unknown>): OptimizationLoopStatus {
  return {
    loopId: String(raw['loop_id'] ?? ''),
    strategyId: String(raw['strategy_id'] ?? ''),
    status: (raw['status'] as OptimizationLoopStatus['status']) ?? 'failed',
    iteration: Number(raw['iteration'] ?? 0),
    maxIterations: Number(raw['max_iterations'] ?? 0),
    stopReason: (raw['stop_reason'] as string) ?? null,
    history: ((raw['history'] as unknown[]) ?? []).map((h: any) => ({
      iteration: h.iteration,
      strategyVersion: h.strategy_version,
      metrics: {
        sharpeRatio: h.metrics?.sharpe_ratio ?? 0,
        winRate: h.metrics?.win_rate ?? 0,
        totalReturnPct: h.metrics?.total_return_pct ?? 0,
        maxDrawdownPct: h.metrics?.max_drawdown_pct ?? 0,
        totalTrades: h.metrics?.total_trades ?? 0,
        profitFactor: h.metrics?.profit_factor ?? 0,
      },
      changesApplied: h.changes_applied ?? [],
    })),
    startedAt: String(raw['started_at'] ?? ''),
    completedAt: raw['completed_at'] ? String(raw['completed_at']) : null,
  };
}
