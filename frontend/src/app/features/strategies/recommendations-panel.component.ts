import { Component, Input, OnInit, inject } from '@angular/core';
import { CommonModule, DatePipe, DecimalPipe, PercentPipe } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { BehaviorSubject, filter, switchMap } from 'rxjs';
import { Store } from '@ngrx/store';
import { AIRecommendation, RecommendationType } from '../../shared/models/ai-recommendation.model';
import {
  loadRecommendations,
  triggerAnalysis,
  approveRecommendation,
  rejectRecommendation,
  startOptimizationLoop,
  stopOptimizationLoop,
  startBayesianOptimization,
  cancelBayesianOptimization,
  applyBayesianBestParams,
  parseAnalysisToRecs,
  type OptimizationLoopConfig,
  type BayesianOptimizeConfig,
} from '../../store/ai-recommendation/ai-recommendation.actions';
import {
  selectRecsForStrategy,
  selectAIRecLoading,
  selectAIRecTriggering,
  selectAIRecError,
  selectOptimizationLoop,
  selectLoopStarting,
  selectLoopError,
  selectBayesianJob,
  selectBayesianStarting,
  selectBayesianError,
  selectBayesianApplying,
  selectBayesianApplied,
  selectBayesianParsing,
} from '../../store/ai-recommendation/ai-recommendation.selectors';

const TYPE_LABELS: Record<RecommendationType, string> = {
  parameter_adjustment: 'Parameter',
  new_signal: 'New Signal',
  risk_rule_change: 'Risk Rule',
  strategy_pause: 'Pause Strategy',
  regime_adaptation: 'Regime Adapt',
  symbol_change: 'Symbol Change',
};

@Component({
  selector: 'app-recommendations-panel',
  standalone: true,
  imports: [CommonModule, DecimalPipe, DatePipe, PercentPipe, FormsModule],
  template: `
    <section class="rec-panel">
      <div class="rec-header">
        <h3 class="rec-title">AI Recommendations</h3>
        <div class="header-actions">
          <button
            class="btn btn-bayesian"
            (click)="toggleBayesianForm()"
            [disabled]="(bayesianJob$ | async)?.status === 'running'"
            title="Bayesian optimization: uses Optuna to find optimal parameters across many backtests"
          >◈ Bayesian Optimize</button>
          <button
            class="btn btn-tune"
            (click)="toggleTuneForm()"
            [disabled]="!!(loop$ | async)?.status && (loop$ | async)?.status === 'running'"
            title="Self-tuning: continuously run backtests and apply AI parameter changes"
          >⟳ Self-Tune</button>
          <button
            class="btn btn-analyze"
            (click)="runAnalysis()"
            [disabled]="(triggering$ | async) || (loading$ | async)"
          >
            @if (triggering$ | async) {
              <span class="spinner"></span> Analyzing…
            } @else {
              ✦ Run Analysis
            }
          </button>
        </div>
      </div>

      <!-- Self-tuning config form -->
      @if (showTuneForm) {
        <div class="tune-form">
          <div class="tune-form-row">
            <label>Start Date</label>
            <input type="date" [(ngModel)]="tuneConfig.startDate" />
          </div>
          <div class="tune-form-row">
            <label>End Date</label>
            <input type="date" [(ngModel)]="tuneConfig.endDate" />
          </div>
          <div class="tune-form-row">
            <label>Symbols (comma-separated)</label>
            <input type="text" [(ngModel)]="tuneSymbols" placeholder="AAPL,MSFT" />
          </div>
          <div class="tune-form-row">
            <label>Max Iterations</label>
            <input type="number" [(ngModel)]="tuneConfig.maxIterations" min="1" max="20" />
          </div>
          <div class="tune-form-row">
            <label>Target Sharpe (optional)</label>
            <input type="number" [(ngModel)]="tuneConfig.targetSharpe" placeholder="e.g. 1.5" step="0.1" />
          </div>
          <div class="tune-form-row">
            <label>Target Win Rate % (optional)</label>
            <input type="number" [(ngModel)]="tuneTargetWinRatePct" placeholder="e.g. 55" min="0" max="100" />
          </div>
          <div class="tune-form-actions">
            <button class="btn btn-tune-start" (click)="startTuning()" [disabled]="!!(loopStarting$ | async)">
              @if (loopStarting$ | async) { <span class="spinner"></span> Starting… }
              @else { ▶ Start Self-Tuning }
            </button>
            <button class="btn btn-dismiss" (click)="showTuneForm = false">Cancel</button>
          </div>
          @if (loopError$ | async; as loopErr) {
            <div class="rec-error">{{ loopErr }}</div>
          }
        </div>
      }

      <!-- Self-tuning loop status panel -->
      @if (loop$ | async; as loop) {
        <div class="loop-panel" [class.loop-running]="loop.status === 'running'">
          <div class="loop-header">
            <span class="loop-status-badge status-{{ loop.status }}">{{ loop.status }}</span>
            <span class="loop-iter">
              Iteration {{ loop.iteration }} / {{ loop.maxIterations }}
            </span>
            @if (loop.stopReason) {
              <span class="loop-stop-reason">{{ formatStopReason(loop.stopReason) }}</span>
            }
            @if (loop.status === 'running') {
              <button class="btn btn-stop" (click)="stopTuning()">■ Stop</button>
            }
          </div>
          <!-- Progress bar -->
          <div class="loop-progress-track">
            <div class="loop-progress-fill" [style.width.%]="(loop.iteration / loop.maxIterations) * 100"></div>
          </div>
          <!-- Iteration history table -->
          @if (loop.history.length > 0) {
            <div class="loop-history">
              <table class="loop-table">
                <thead>
                  <tr>
                    <th>#</th><th>Ver</th><th>Sharpe</th><th>Win%</th>
                    <th>Return%</th><th>Drawdown%</th><th>Trades</th><th>Changes</th>
                  </tr>
                </thead>
                <tbody>
                  @for (row of loop.history; track row.iteration) {
                    <tr [class.best-row]="isBestIteration(row, loop.history)">
                      <td>{{ row.iteration }}</td>
                      <td>v{{ row.strategyVersion }}</td>
                      <td [class.pos]="row.metrics.sharpeRatio > 0" [class.neg]="row.metrics.sharpeRatio < 0">
                        {{ row.metrics.sharpeRatio | number:'1.2-2' }}
                      </td>
                      <td>{{ row.metrics.winRate | percent:'1.0-0' }}</td>
                      <td [class.pos]="row.metrics.totalReturnPct > 0" [class.neg]="row.metrics.totalReturnPct < 0">
                        {{ row.metrics.totalReturnPct | number:'1.1-1' }}%
                      </td>
                      <td class="neg">{{ row.metrics.maxDrawdownPct | number:'1.1-1' }}%</td>
                      <td>{{ row.metrics.totalTrades }}</td>
                      <td class="changes-cell">
                        @if (row.changesApplied.length > 0) {
                          @for (ch of row.changesApplied; track ch.parameter) {
                            <span class="change-chip">{{ ch.parameter }}: {{ ch.proposedValue }}</span>
                          }
                        } @else {
                          <span class="no-change">—</span>
                        }
                      </td>
                    </tr>
                  }
                </tbody>
              </table>
            </div>
          }
        </div>
      }

      <!-- Bayesian optimization config form -->
      @if (showBayesianForm) {
        <div class="tune-form">
          <div class="tune-form-row">
            <label>Start Date</label>
            <input type="date" [(ngModel)]="bayesianConfig.startDate" />
          </div>
          <div class="tune-form-row">
            <label>End Date</label>
            <input type="date" [(ngModel)]="bayesianConfig.endDate" />
          </div>
          <div class="tune-form-row">
            <label>Symbols (comma-separated)</label>
            <input type="text" [(ngModel)]="bayesianSymbols" placeholder="AAPL,MSFT" />
          </div>
          <div class="tune-form-row">
            <label>Trials</label>
            <input type="number" [(ngModel)]="bayesianConfig.nTrials" min="5" max="100" />
          </div>
          <div class="tune-form-row">
            <label>Objective</label>
            <select [(ngModel)]="bayesianConfig.objective" style="background:#0d1117;border:1px solid #30363d;border-radius:4px;color:#e6edf3;padding:0.3rem 0.5rem;font-size:0.8125rem">
              <option value="sharpe_ratio">Sharpe Ratio</option>
              <option value="sortino_ratio">Sortino Ratio</option>
              <option value="calmar_ratio">Calmar Ratio (penalizes drawdown)</option>
              <option value="profit_factor">Profit Factor</option>
            </select>
          </div>
          <div class="tune-form-row">
            <label>Walk-forward folds</label>
            <select [(ngModel)]="bayesianConfig.walkForwardFolds" style="background:#0d1117;border:1px solid #30363d;border-radius:4px;color:#e6edf3;padding:0.3rem 0.5rem;font-size:0.8125rem">
              <option [ngValue]="1">1 — full period (faster)</option>
              <option [ngValue]="2">2 — two folds</option>
              <option [ngValue]="3">3 — three folds (recommended)</option>
              <option [ngValue]="5">5 — five folds (slowest, most robust)</option>
            </select>
          </div>
          <div class="tune-form-row">
            <label>Apply best params</label>
            <input type="checkbox" [(ngModel)]="bayesianConfig.applyBest" style="width:auto" />
          </div>
          <div class="tune-form-actions">
            <button class="btn btn-bayesian" (click)="startBayesian()" [disabled]="!!(bayesianStarting$ | async)">
              @if (bayesianStarting$ | async) { <span class="spinner"></span> Starting… }
              @else { ◈ Start Bayesian Optimization }
            </button>
            <button class="btn btn-dismiss" (click)="showBayesianForm = false">Cancel</button>
          </div>
          @if (bayesianError$ | async; as bErr) {
            <div class="rec-error">{{ bErr }}</div>
          }
        </div>
      }

      <!-- Bayesian job status panel -->
      @if (bayesianJob$ | async; as bj) {
        <div class="loop-panel" [class.loop-running]="bj.status === 'running'">
          <div class="loop-header">
            <span class="loop-status-badge status-{{ bj.status }}">Bayesian · {{ bj.status }}</span>
            <span class="loop-iter">{{ bj.trialsDone }} / {{ bj.nTrials }} trials</span>
            @if (bj.status === 'running') {
              <button class="btn btn-stop" (click)="cancelBayesian()">■ Cancel</button>
            }
          </div>
          <div class="loop-progress-track">
            <div class="loop-progress-fill" [style.width.%]="(bj.trialsDone / bj.nTrials) * 100"></div>
          </div>

          @if (bj.status === 'completed' && objectKeys(bj.bestParams).length > 0) {
            <div class="bayes-results">
              <div class="bayes-section-title">Best Parameters (Sharpe {{ bj.bestMetrics['sharpe_ratio'] | number:'1.2-2' }})</div>
              <div class="bayes-params">
                @for (entry of objectEntries(bj.bestParams); track entry[0]) {
                  <div class="bayes-param-row">
                    <span class="param-name">{{ entry[0] }}</span>
                    <span class="param-val proposed">{{ entry[1] }}</span>
                  </div>
                }
              </div>
              @if (objectKeys(bj.parameterImportances).length > 0) {
                <div class="bayes-section-title" style="margin-top:0.75rem">Parameter Importance</div>
                <div class="importance-bars">
                  @for (entry of sortedImportances(bj.parameterImportances); track entry[0]) {
                    <div class="importance-row">
                      <span class="imp-name">{{ entry[0] }}</span>
                      <div class="imp-bar-track">
                        <div class="imp-bar-fill" [style.width.%]="entry[1] * 100"></div>
                      </div>
                      <span class="imp-val">{{ entry[1] | percent:'1.0-0' }}</span>
                    </div>
                  }
                </div>
              }
              @if (bj.aiAnalysis) {
                <div class="bayes-section-title" style="margin-top:0.75rem">AI Interpretation</div>
                <div class="bayes-analysis">{{ bj.aiAnalysis }}</div>
              }
              <div class="bayes-apply-actions">
                <button
                  class="btn btn-apply-params"
                  (click)="applyBestParams()"
                  [disabled]="!!(bayesianApplying$ | async) || !!(bayesianApplied$ | async)"
                  title="Create a new strategy version with the best parameters found"
                >
                  @if (bayesianApplying$ | async) {
                    <span class="spinner"></span> Applying…
                  } @else if (bayesianApplied$ | async) {
                    ✓ Parameters Applied
                  } @else {
                    ↑ Apply Best Parameters
                  }
                </button>
                @if (bj.aiAnalysis) {
                  <button
                    class="btn btn-parse-analysis"
                    (click)="createRecsFromAnalysis()"
                    [disabled]="!!(bayesianParsing$ | async)"
                    title="Extract AI analysis suggestions as structured recommendations you can review and approve"
                  >
                    @if (bayesianParsing$ | async) {
                      <span class="spinner"></span> Extracting…
                    } @else {
                      ✦ Create Recs from Analysis
                    }
                  </button>
                }
              </div>
              @if (bayesianError$ | async; as bApplyErr) {
                <div class="rec-error" style="margin-top:0.5rem">{{ bApplyErr }}</div>
              }
            </div>
          }

          @if (bj.trials.length > 0) {
            <details class="trial-details">
              <summary>All Trials ({{ bj.trials.length }})</summary>
              <div class="loop-history" style="margin-top:0.5rem">
                <table class="loop-table">
                  <thead><tr><th>#</th><th>Sharpe</th><th>Win%</th><th>Return%</th><th>Trades</th><th>Score</th></tr></thead>
                  <tbody>
                    @for (t of bj.trials; track t.trial) {
                      <tr [class.best-row]="t.objective_value === bj.objectiveValue">
                        <td>{{ t.trial }}</td>
                        <td [class.pos]="t.metrics.sharpe_ratio > 0" [class.neg]="t.metrics.sharpe_ratio < 0">
                          {{ t.metrics.sharpe_ratio | number:'1.2-2' }}
                        </td>
                        <td>{{ t.metrics.win_rate | percent:'1.0-0' }}</td>
                        <td [class.pos]="t.metrics.total_return_pct > 0" [class.neg]="t.metrics.total_return_pct < 0">
                          {{ t.metrics.total_return_pct | number:'1.1-1' }}%
                        </td>
                        <td>{{ t.metrics.total_trades }}</td>
                        <td [class.pos]="t.objective_value > 0" [class.neg]="t.objective_value < 0">
                          {{ t.objective_value | number:'1.2-2' }}
                        </td>
                      </tr>
                    }
                  </tbody>
                </table>
              </div>
            </details>
          }
        </div>
      }

      @if (error$ | async; as err) {
        <div class="rec-error">{{ err }}</div>
      }

      @if (loading$ | async) {
        <div class="skeleton-list">
          <div class="skeleton-card"></div>
          <div class="skeleton-card"></div>
        </div>
      } @else if (recs$ | async; as recs) {
        @if (recs.length === 0) {
          <div class="rec-empty">
            No recommendations yet. Run an analysis after a backtest to get AI suggestions.
          </div>
        } @else {
        <div class="rec-list">
          @for (rec of recs; track rec.id) {
            <div class="rec-card priority-{{ rec.priority }}">
              <div class="rec-card-top">
                <span class="type-badge type-{{ rec.type }}">{{ typeLabel(rec.type) }}</span>
                <span class="priority-pip priority-{{ rec.priority }}">{{ rec.priority }}</span>
                <span class="rec-date">{{ rec.createdAt | date:'MMM d' }}</span>
                @if (rec.status !== 'pending') {
                  <span class="status-chip status-{{ rec.status }}">{{ rec.status }}</span>
                }
              </div>

              <h4 class="rec-name">{{ rec.title }}</h4>
              <p class="rec-summary">{{ rec.summary }}</p>

              @if (rec.proposedChanges.length > 0) {
                <div class="changes-list">
                  @for (ch of rec.proposedChanges; track ch.parameter) {
                    <div class="change-row">
                      <span class="param-name">{{ ch.parameter }}</span>
                      <span class="param-val">{{ ch.currentValue }}</span>
                      <span class="arrow">→</span>
                      <span class="param-val proposed"
                        [class.up]="ch.changePct > 0"
                        [class.down]="ch.changePct < 0">
                        {{ ch.proposedValue }}
                        <span class="pct">({{ ch.changePct > 0 ? '+' : '' }}{{ ch.changePct | number:'1.1-1' }}%)</span>
                      </span>
                    </div>
                  }
                </div>
              }

              @if (rec.status === 'pending') {
                <div class="rec-actions">
                  <button class="btn btn-apply" (click)="approve(rec.id)">Apply</button>
                  <button class="btn btn-dismiss" (click)="dismiss(rec)">Dismiss</button>
                </div>
              }
            </div>
          }
        </div>
        }
      }
    </section>
  `,
  styles: [`
    .rec-panel {
      background: #0d1117; border: 1px solid #30363d; border-radius: 8px;
      padding: 1.25rem 1.5rem; margin-top: 1.5rem;
    }
    .rec-header {
      display: flex; align-items: center; justify-content: space-between;
      margin-bottom: 1rem;
    }
    .rec-title { color: #e6edf3; font-size: 1rem; font-weight: 600; margin: 0; }

    /* Buttons */
    .btn {
      border: none; border-radius: 6px; cursor: pointer;
      font-size: 0.8125rem; font-weight: 600; padding: 0.375rem 0.875rem;
      display: inline-flex; align-items: center; gap: 0.375rem; transition: opacity 0.15s;
      &:disabled { opacity: 0.45; cursor: not-allowed; }
    }
    .btn-analyze {
      background: #1f6feb; color: #fff;
      &:hover:not(:disabled) { background: #388bfd; }
    }
    .btn-apply {
      background: #238636; color: #fff;
      &:hover { background: #2ea043; }
    }
    .btn-dismiss {
      background: transparent; border: 1px solid #30363d; color: #8b949e;
      &:hover { border-color: #8b949e; color: #c9d1d9; }
    }

    /* Error */
    .rec-error {
      background: rgba(248,81,73,0.1); border: 1px solid rgba(248,81,73,0.3);
      border-radius: 6px; color: #f85149; font-size: 0.8125rem;
      padding: 0.625rem 0.875rem; margin-bottom: 0.875rem;
    }

    /* Empty */
    .rec-empty {
      color: #6e7681; font-size: 0.875rem; padding: 1.5rem 0; text-align: center;
    }

    /* Skeleton */
    .skeleton-list { display: flex; flex-direction: column; gap: 0.625rem; }
    .skeleton-card {
      background: #161b22; border-radius: 6px; height: 80px;
      background: linear-gradient(90deg, #161b22 25%, #21262d 50%, #161b22 75%);
      background-size: 200% 100%;
      animation: shimmer 1.4s infinite;
    }
    @keyframes shimmer { to { background-position: -200% 0; } }

    /* Rec list */
    .rec-list { display: flex; flex-direction: column; gap: 0.75rem; }
    .rec-card {
      background: #161b22; border: 1px solid #30363d; border-radius: 6px;
      padding: 1rem 1.125rem; border-left: 3px solid #30363d;
      &.priority-high { border-left-color: #f85149; }
      &.priority-medium { border-left-color: #d29922; }
      &.priority-low { border-left-color: #3fb950; }
    }
    .rec-card-top {
      display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem; flex-wrap: wrap;
    }
    .type-badge {
      border-radius: 4px; font-size: 0.7rem; font-weight: 600; letter-spacing: 0.4px;
      padding: 0.1rem 0.5rem; text-transform: uppercase;
    }
    .type-parameter_adjustment { background: rgba(88,166,255,0.15); color: #58a6ff; }
    .type-risk_rule_change      { background: rgba(248,81,73,0.12);  color: #f85149; }
    .type-strategy_pause        { background: rgba(248,81,73,0.12);  color: #f85149; }
    .type-new_signal            { background: rgba(63,185,80,0.12);  color: #3fb950; }
    .type-regime_adaptation     { background: rgba(210,153,34,0.12); color: #d29922; }
    .type-symbol_change         { background: rgba(163,113,247,0.12);color: #a371f7; }
    .priority-pip {
      border-radius: 10px; font-size: 0.7rem; font-weight: 600; padding: 0.1rem 0.5rem;
      text-transform: uppercase;
    }
    .priority-high   { background: rgba(248,81,73,0.1);  color: #f85149; }
    .priority-medium { background: rgba(210,153,34,0.1); color: #d29922; }
    .priority-low    { background: rgba(63,185,80,0.1);  color: #3fb950; }
    .rec-date { color: #6e7681; font-size: 0.75rem; margin-left: auto; }
    .status-chip {
      border-radius: 10px; font-size: 0.7rem; font-weight: 600; padding: 0.1rem 0.5rem;
      text-transform: uppercase;
    }
    .status-applied   { background: rgba(63,185,80,0.1);  color: #3fb950; }
    .status-rejected  { background: rgba(139,148,158,0.1);color: #8b949e; }
    .status-expired   { background: rgba(139,148,158,0.1);color: #6e7681; }

    .rec-name { color: #e6edf3; font-size: 0.9375rem; font-weight: 600; margin: 0 0 0.375rem; }
    .rec-summary { color: #8b949e; font-size: 0.8125rem; line-height: 1.5; margin: 0 0 0.75rem; }

    /* Changes */
    .changes-list {
      background: #0d1117; border: 1px solid #21262d; border-radius: 4px;
      margin-bottom: 0.875rem; padding: 0.5rem 0.75rem;
      display: flex; flex-direction: column; gap: 0.25rem;
    }
    .change-row {
      display: flex; align-items: center; gap: 0.5rem; font-size: 0.8125rem;
    }
    .param-name { color: #8b949e; font-family: monospace; font-size: 0.8rem; min-width: 120px; }
    .param-val { color: #c9d1d9; }
    .arrow { color: #6e7681; }
    .proposed.up   { color: #3fb950; }
    .proposed.down { color: #f85149; }
    .pct { color: inherit; opacity: 0.8; font-size: 0.75rem; }

    /* Actions */
    .rec-actions { display: flex; gap: 0.5rem; }

    /* Spinner */
    .spinner {
      display: inline-block; width: 0.875rem; height: 0.875rem;
      border: 2px solid rgba(255,255,255,0.2); border-top-color: #fff;
      border-radius: 50%; animation: spin 0.6s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }

    /* Header actions */
    .header-actions { display: flex; gap: 0.5rem; align-items: center; }
    .btn-tune {
      background: #1a2332; border: 1px solid #30363d; color: #58a6ff;
      &:hover:not(:disabled) { border-color: #58a6ff; background: #1f2d3d; }
    }
    .btn-stop {
      background: rgba(248,81,73,0.12); border: 1px solid rgba(248,81,73,0.4); color: #f85149;
      &:hover { background: rgba(248,81,73,0.2); }
    }

    /* Tune form */
    .tune-form {
      background: #161b22; border: 1px solid #30363d; border-radius: 6px;
      padding: 1rem; margin-bottom: 1rem; display: flex; flex-direction: column; gap: 0.625rem;
    }
    .tune-form-row {
      display: flex; align-items: center; gap: 0.75rem;
      label { color: #8b949e; font-size: 0.8125rem; min-width: 160px; }
      input {
        background: #0d1117; border: 1px solid #30363d; border-radius: 4px;
        color: #e6edf3; font-size: 0.8125rem; padding: 0.3rem 0.5rem;
        flex: 1;
        &:focus { outline: none; border-color: #58a6ff; }
      }
    }
    .tune-form-actions { display: flex; gap: 0.5rem; margin-top: 0.25rem; }
    .btn-tune-start {
      background: #1f6feb; color: #fff;
      &:hover:not(:disabled) { background: #388bfd; }
    }

    /* Loop status panel */
    .loop-panel {
      background: #161b22; border: 1px solid #30363d; border-radius: 6px;
      padding: 0.875rem 1rem; margin-bottom: 1rem;
      &.loop-running { border-color: #1f6feb; }
    }
    .loop-header {
      display: flex; align-items: center; gap: 0.75rem; margin-bottom: 0.625rem; flex-wrap: wrap;
    }
    .loop-status-badge {
      border-radius: 4px; font-size: 0.7rem; font-weight: 700; letter-spacing: 0.5px;
      padding: 0.15rem 0.5rem; text-transform: uppercase;
      &.status-running  { background: rgba(31,111,235,0.15); color: #58a6ff; }
      &.status-completed { background: rgba(63,185,80,0.12); color: #3fb950; }
      &.status-cancelled { background: rgba(139,148,158,0.1); color: #8b949e; }
      &.status-failed   { background: rgba(248,81,73,0.12);  color: #f85149; }
    }
    .loop-iter { color: #8b949e; font-size: 0.8125rem; }
    .loop-stop-reason { color: #6e7681; font-size: 0.75rem; font-style: italic; margin-left: auto; }
    .loop-progress-track {
      background: #21262d; border-radius: 3px; height: 4px; margin-bottom: 0.75rem; overflow: hidden;
    }
    .loop-progress-fill {
      background: #1f6feb; height: 100%; border-radius: 3px; transition: width 0.4s ease;
    }

    /* Loop history table */
    .loop-history { overflow-x: auto; }
    .loop-table {
      width: 100%; border-collapse: collapse; font-size: 0.75rem;
      th {
        color: #6e7681; font-weight: 600; padding: 0.375rem 0.5rem; text-align: left;
        border-bottom: 1px solid #21262d; white-space: nowrap;
      }
      td {
        color: #c9d1d9; padding: 0.3rem 0.5rem; border-bottom: 1px solid #21262d;
        white-space: nowrap;
      }
      tr:last-child td { border-bottom: none; }
      tr.best-row td { background: rgba(63,185,80,0.06); }
    }
    .pos { color: #3fb950; }
    .neg { color: #f85149; }
    .changes-cell { max-width: 220px; white-space: normal; }
    .change-chip {
      display: inline-block; background: rgba(88,166,255,0.1); border-radius: 3px;
      color: #58a6ff; font-size: 0.7rem; padding: 0.1rem 0.35rem; margin: 0.1rem 0.1rem 0.1rem 0;
    }
    .no-change { color: #6e7681; }
    .btn-bayesian {
      background: #1a2332; border: 1px solid #a371f7; color: #a371f7;
      &:hover:not(:disabled) { background: #221a33; }
    }

    /* Bayesian results */
    .bayes-results { margin-top: 0.75rem; }
    .bayes-section-title {
      color: #8b949e; font-size: 0.75rem; font-weight: 600; letter-spacing: 0.5px;
      text-transform: uppercase; margin-bottom: 0.375rem;
    }
    .bayes-params { display: flex; flex-direction: column; gap: 0.2rem; }
    .bayes-param-row {
      display: flex; align-items: center; gap: 0.5rem; font-size: 0.8125rem;
    }
    .importance-bars { display: flex; flex-direction: column; gap: 0.3rem; }
    .importance-row { display: flex; align-items: center; gap: 0.5rem; font-size: 0.75rem; }
    .imp-name { color: #8b949e; font-family: monospace; font-size: 0.75rem; min-width: 140px; }
    .imp-bar-track {
      flex: 1; background: #21262d; border-radius: 3px; height: 6px; overflow: hidden;
    }
    .imp-bar-fill { background: #a371f7; height: 100%; border-radius: 3px; }
    .imp-val { color: #8b949e; font-size: 0.7rem; min-width: 36px; text-align: right; }
    .bayes-analysis {
      color: #c9d1d9; font-size: 0.8125rem; line-height: 1.6; white-space: pre-wrap;
      background: #0d1117; border: 1px solid #21262d; border-radius: 4px;
      padding: 0.75rem; margin-top: 0.375rem;
    }
    details.trial-details {
      margin-top: 0.75rem;
      summary {
        color: #6e7681; cursor: pointer; font-size: 0.8rem;
        &:hover { color: #8b949e; }
      }
    }

    .bayes-apply-actions {
      display: flex; gap: 0.5rem; margin-top: 1rem; flex-wrap: wrap;
    }
    .btn-apply-params {
      background: rgba(63,185,80,0.12); border: 1px solid rgba(63,185,80,0.4); color: #3fb950;
      &:hover:not(:disabled) { background: rgba(63,185,80,0.2); }
      &:disabled { opacity: 0.6; cursor: default; }
    }
    .btn-parse-analysis {
      background: rgba(163,113,247,0.12); border: 1px solid rgba(163,113,247,0.4); color: #a371f7;
      &:hover:not(:disabled) { background: rgba(163,113,247,0.2); }
      &:disabled { opacity: 0.6; cursor: default; }
    }
  `],
})
export class RecommendationsPanelComponent implements OnInit {
  @Input() strategyId!: string;
  private readonly store = inject(Store);

  private readonly strategyId$ = new BehaviorSubject<string>('');

  readonly recs$ = this.strategyId$.pipe(
    filter((id) => !!id),
    switchMap((id) => this.store.select(selectRecsForStrategy(id)))
  );
  readonly loading$ = this.store.select(selectAIRecLoading);
  readonly triggering$ = this.store.select(selectAIRecTriggering);
  readonly error$ = this.store.select(selectAIRecError);
  readonly loop$ = this.store.select(selectOptimizationLoop);
  readonly loopStarting$ = this.store.select(selectLoopStarting);
  readonly loopError$ = this.store.select(selectLoopError);
  readonly bayesianJob$ = this.store.select(selectBayesianJob);
  readonly bayesianStarting$ = this.store.select(selectBayesianStarting);
  readonly bayesianError$ = this.store.select(selectBayesianError);
  readonly bayesianApplying$ = this.store.select(selectBayesianApplying);
  readonly bayesianApplied$ = this.store.select(selectBayesianApplied);
  readonly bayesianParsing$ = this.store.select(selectBayesianParsing);

  showTuneForm = false;
  showBayesianForm = false;
  bayesianSymbols = '';
  bayesianConfig: BayesianOptimizeConfig = {
    startDate: '',
    endDate: '',
    symbols: [],
    dataGranularity: '1Day',
    initialCapital: 10000,
    nTrials: 30,
    objective: 'sharpe_ratio',
    applyBest: true,
    walkForwardFolds: 1,
  };
  tuneSymbols = '';
  tuneTargetWinRatePct: number | null = null;
  tuneConfig: OptimizationLoopConfig = {
    startDate: '',
    endDate: '',
    symbols: [],
    dataGranularity: '1Day',
    initialCapital: 10000,
    maxIterations: 10,
    targetSharpe: null,
    targetWinRate: null,
    maxDrawdownPct: null,
    noImprovementRounds: 3,
  };

  ngOnInit(): void {
    // Default dates: last 2 years
    const end = new Date();
    const start = new Date(end);
    start.setFullYear(start.getFullYear() - 2);
    this.tuneConfig.endDate = end.toISOString().slice(0, 10);
    this.tuneConfig.startDate = start.toISOString().slice(0, 10);
    this.bayesianConfig.endDate = this.tuneConfig.endDate;
    this.bayesianConfig.startDate = this.tuneConfig.startDate;

    this.strategyId$.next(this.strategyId);
    this.store.dispatch(loadRecommendations({ strategyId: this.strategyId }));
  }

  typeLabel(type: RecommendationType): string {
    return TYPE_LABELS[type] ?? type;
  }

  runAnalysis(): void {
    this.store.dispatch(triggerAnalysis({ strategyId: this.strategyId }));
  }

  approve(recId: string): void {
    this.store.dispatch(approveRecommendation({ recId }));
  }

  dismiss(rec: AIRecommendation): void {
    const reason = prompt('Reason for dismissal (optional):') ?? '';
    this.store.dispatch(rejectRecommendation({ recId: rec.id, reason }));
  }

  toggleTuneForm(): void {
    this.showTuneForm = !this.showTuneForm;
  }

  startTuning(): void {
    const symbols = this.tuneSymbols.split(',').map((s) => s.trim()).filter(Boolean);
    if (!symbols.length) { alert('Enter at least one symbol'); return; }
    const config: OptimizationLoopConfig = {
      ...this.tuneConfig,
      symbols,
      targetWinRate: this.tuneTargetWinRatePct != null ? this.tuneTargetWinRatePct / 100 : null,
    };
    this.store.dispatch(startOptimizationLoop({ strategyId: this.strategyId, config }));
    this.showTuneForm = false;
  }

  stopTuning(): void {
    this.store.dispatch(stopOptimizationLoop({ strategyId: this.strategyId }));
  }

  isBestIteration(row: { metrics: { sharpeRatio: number } }, history: { metrics: { sharpeRatio: number } }[]): boolean {
    const best = Math.max(...history.map((h) => h.metrics.sharpeRatio));
    return row.metrics.sharpeRatio === best && best > 0;
  }

  formatStopReason(reason: string): string {
    return reason
      .replace(/_/g, ' ')
      .replace(/^./, (c) => c.toUpperCase());
  }

  toggleBayesianForm(): void {
    this.showBayesianForm = !this.showBayesianForm;
  }

  startBayesian(): void {
    const symbols = this.bayesianSymbols.split(',').map((s) => s.trim()).filter(Boolean);
    if (!symbols.length) { alert('Enter at least one symbol'); return; }
    const config: BayesianOptimizeConfig = { ...this.bayesianConfig, symbols };
    this.store.dispatch(startBayesianOptimization({ strategyId: this.strategyId, config }));
    this.showBayesianForm = false;
  }

  cancelBayesian(): void {
    this.store.dispatch(cancelBayesianOptimization({ strategyId: this.strategyId }));
  }

  applyBestParams(): void {
    this.store.dispatch(applyBayesianBestParams({ strategyId: this.strategyId }));
  }

  createRecsFromAnalysis(): void {
    this.store.dispatch(parseAnalysisToRecs({ strategyId: this.strategyId }));
  }

  readonly objectKeys = Object.keys;
  readonly objectEntries = (obj: Record<string, unknown>) => Object.entries(obj);

  sortedImportances(imp: Record<string, number>): [string, number][] {
    return Object.entries(imp).sort((a, b) => b[1] - a[1]);
  }
}
