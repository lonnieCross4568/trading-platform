import { Component, Input, OnChanges, OnInit, SimpleChanges, inject } from '@angular/core';
import { CommonModule, DatePipe, DecimalPipe, PercentPipe } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { BehaviorSubject, filter, switchMap } from 'rxjs';
import { Store } from '@ngrx/store';
import { AIRecommendation, RecommendationType } from '../../shared/models/ai-recommendation.model';
import { Strategy, isShelvedStrategyType } from '../../shared/models/strategy.model';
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

type OptimizationDateMode = 'rolling' | 'custom';
type RollingWindowPreset = '3M' | '6M' | '1Y' | '2Y' | '3Y' | '5Y';
type OptimizationGranularity = '5Min' | '15Min' | '30Min' | '1Hour' | '4Hour' | '1Day';
type PreflightSeverity = 'warning' | 'danger';

interface RollingWindowOption {
  value: RollingWindowPreset;
  label: string;
}

interface GranularityOption {
  value: OptimizationGranularity;
  label: string;
}

interface PreflightWarning {
  code: string;
  severity: PreflightSeverity;
  message: string;
  detail?: string;
}

interface BayesianPreflightSummary {
  estimatedBarsPerSymbol: number | null;
  requiredBarsPerSymbol: number;
  warnings: PreflightWarning[];
}

interface MomentumSearchSpaceSummary {
  universeSize: number;
  selectedSymbolCount: number;
  effectivePositionCap: number;
  topQuantileMin: number;
  topQuantileMax: number;
  topQuantileStep: number;
  minUniverseSizeMin: number;
  minUniverseSizeMax: number;
  selectedHoldings: number[];
  selectedBasketDiffers: boolean;
}

interface OptimizationPreferences {
  tuneSymbols: string;
  tuneTargetWinRatePct: number | null;
  tuneConfig: OptimizationLoopConfig;
  tuneDateMode: OptimizationDateMode;
  tuneRollingWindow: RollingWindowPreset;
  bayesianSymbols: string;
  bayesianConfig: BayesianOptimizeConfig;
  bayesianDateMode: OptimizationDateMode;
  bayesianRollingWindow: RollingWindowPreset;
}

const MOMENTUM_RECOMMENDED_SYMBOLS: readonly string[] = [
  'SPY',
  'QQQ',
  'IWM',
  'DIA',
  'XLK',
  'XLF',
  'XLE',
  'XLV',
  'SMH',
  'TLT',
  'GLD',
  'XLU',
];

const ROLLING_WINDOW_OPTIONS: readonly RollingWindowOption[] = [
  { value: '3M', label: 'Last 3 months' },
  { value: '6M', label: 'Last 6 months' },
  { value: '1Y', label: 'Last 1 year' },
  { value: '2Y', label: 'Last 2 years' },
  { value: '3Y', label: 'Last 3 years' },
  { value: '5Y', label: 'Last 5 years' },
];

const ALL_GRANULARITY_OPTIONS: readonly GranularityOption[] = [
  { value: '5Min', label: '5 minutes' },
  { value: '15Min', label: '15 minutes' },
  { value: '30Min', label: '30 minutes' },
  { value: '1Hour', label: '1 hour' },
  { value: '4Hour', label: '4 hours' },
  { value: '1Day', label: '1 day' },
];

const INTRADAY_GRANULARITY_OPTIONS: readonly GranularityOption[] = ALL_GRANULARITY_OPTIONS.filter(
  (option) => option.value !== '1Day',
);

const DEFAULT_TUNE_CONFIG: OptimizationLoopConfig = {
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

const DEFAULT_BAYESIAN_CONFIG: BayesianOptimizeConfig = {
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

@Component({
  selector: 'app-recommendations-panel',
  standalone: true,
  imports: [CommonModule, DecimalPipe, DatePipe, PercentPipe, FormsModule],
  template: `
    <section class="rec-panel">
      <div class="rec-header">
        <h3 class="rec-title">AI Recommendations</h3>
        <div class="header-actions">
          @if (isShelvedStrategy()) {
            <div class="shelved-message">
              ML Signal research is shelved. Existing history stays visible, but new analysis and optimization runs are disabled.
            </div>
          } @else {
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
          }
        </div>
      </div>

      <!-- Self-tuning config form -->
      @if (showTuneForm && !isShelvedStrategy()) {
        <div class="tune-form">
          <div class="tune-form-row">
            <label>Date Range Mode</label>
            <select [(ngModel)]="tuneDateMode" (ngModelChange)="handleTuneDateModeChange($event)">
              <option value="rolling">Rolling window</option>
              <option value="custom">Custom dates</option>
            </select>
          </div>
          @if (tuneDateMode === 'rolling') {
            <div class="tune-form-row">
              <label>Lookback Window</label>
              <select [(ngModel)]="tuneRollingWindow" (ngModelChange)="handleTuneWindowChange($event)">
                @for (option of rollingWindowOptions; track option.value) {
                  <option [value]="option.value">{{ option.label }}</option>
                }
              </select>
            </div>
          }
          <div class="tune-form-row">
            <label>Start Date</label>
            <input
              type="date"
              [(ngModel)]="tuneConfig.startDate"
              (ngModelChange)="handleTuneManualDateChange()"
              [disabled]="tuneDateMode === 'rolling'"
            />
          </div>
          <div class="tune-form-row">
            <label>End Date</label>
            <input
              type="date"
              [(ngModel)]="tuneConfig.endDate"
              (ngModelChange)="handleTuneManualDateChange()"
              [disabled]="tuneDateMode === 'rolling'"
            />
          </div>
          <div class="tune-form-row">
            <label>Symbols (comma-separated)</label>
            <input type="text" [(ngModel)]="tuneSymbols" (ngModelChange)="persistOptimizationPreferences()" placeholder="AAPL,MSFT" />
          </div>
          <div class="tune-form-row">
            <label>Granularity</label>
            <select [(ngModel)]="tuneConfig.dataGranularity" (ngModelChange)="persistOptimizationPreferences()" style="background:#0d1117;border:1px solid #30363d;border-radius:4px;color:#e6edf3;padding:0.3rem 0.5rem;font-size:0.8125rem">
              @for (option of optimizationGranularityOptions(); track option.value) {
                <option [value]="option.value">{{ option.label }}</option>
              }
            </select>
          </div>
          <div class="tune-form-row">
            <label>Max Iterations</label>
            <input type="number" [(ngModel)]="tuneConfig.maxIterations" (ngModelChange)="persistOptimizationPreferences()" min="1" max="20" />
          </div>
          <div class="tune-form-row">
            <label>Target Sharpe (optional)</label>
            <input type="number" [(ngModel)]="tuneConfig.targetSharpe" (ngModelChange)="persistOptimizationPreferences()" placeholder="e.g. 1.5" step="0.1" />
          </div>
          <div class="tune-form-row">
            <label>Target Win Rate % (optional)</label>
            <input type="number" [(ngModel)]="tuneTargetWinRatePct" (ngModelChange)="persistOptimizationPreferences()" placeholder="e.g. 55" min="0" max="100" />
          </div>
          @if (tuneDateMode === 'rolling') {
            <div class="tune-form-note">
              Dates auto-refresh from the selected lookback window each time you start an optimization run.
            </div>
          }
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
      @if (showBayesianForm && !isShelvedStrategy()) {
        <div class="tune-form">
          <div class="tune-form-row">
            <label>Date Range Mode</label>
            <select [(ngModel)]="bayesianDateMode" (ngModelChange)="handleBayesianDateModeChange($event)">
              <option value="rolling">Rolling window</option>
              <option value="custom">Custom dates</option>
            </select>
          </div>
          @if (bayesianDateMode === 'rolling') {
            <div class="tune-form-row">
              <label>Lookback Window</label>
              <select [(ngModel)]="bayesianRollingWindow" (ngModelChange)="handleBayesianWindowChange($event)">
                @for (option of rollingWindowOptions; track option.value) {
                  <option [value]="option.value">{{ option.label }}</option>
                }
              </select>
            </div>
          }
          <div class="tune-form-row">
            <label>Start Date</label>
            <input
              type="date"
              [(ngModel)]="bayesianConfig.startDate"
              (ngModelChange)="handleBayesianManualDateChange()"
              [disabled]="bayesianDateMode === 'rolling'"
            />
          </div>
          <div class="tune-form-row">
            <label>End Date</label>
            <input
              type="date"
              [(ngModel)]="bayesianConfig.endDate"
              (ngModelChange)="handleBayesianManualDateChange()"
              [disabled]="bayesianDateMode === 'rolling'"
            />
          </div>
          <div class="tune-form-row">
            <label>Symbols (comma-separated)</label>
            <input type="text" [(ngModel)]="bayesianSymbols" (ngModelChange)="persistOptimizationPreferences()" placeholder="AAPL,MSFT" />
          </div>
          <div class="tune-form-row">
            <label>Granularity</label>
            <select [(ngModel)]="bayesianConfig.dataGranularity" (ngModelChange)="persistOptimizationPreferences()" style="background:#0d1117;border:1px solid #30363d;border-radius:4px;color:#e6edf3;padding:0.3rem 0.5rem;font-size:0.8125rem">
              @for (option of optimizationGranularityOptions(); track option.value) {
                <option [value]="option.value">{{ option.label }}</option>
              }
            </select>
          </div>
          @if (showMomentumSetupAction()) {
            <div class="momentum-setup-row">
              <div>
                <div class="momentum-setup-row__title">Momentum setup hint</div>
                <div class="momentum-setup-row__copy">
                  Cross-sectional momentum is healthier with a broader daily universe and a moderate trial count.
                </div>
              </div>
              <button type="button" class="btn btn-dismiss momentum-setup-row__action" (click)="applyRecommendedMomentumSetup()">
                Use Recommended Momentum Setup
              </button>
            </div>
          }
          @if (momentumSearchSpaceSummary(); as momentumSummary) {
            <div class="preflight-card" style="background:rgba(126,226,168,0.06);border-color:rgba(126,226,168,0.18);display:flex;flex-direction:column;gap:.55rem">
              <div style="color:#7ee2a8;font-size:.72rem;font-weight:700;letter-spacing:.06em;text-transform:uppercase">Backend Search Space</div>
              <div style="color:#e6edf3;font-size:.83rem;font-weight:600;line-height:1.4">Momentum parameters are now discrete and position-aware.</div>
              <div style="color:#9fb3c8;font-size:.78rem;line-height:1.5">
                Based on the active version, the optimizer sees a {{ momentumSummary.universeSize }}-symbol universe and an effective cap of {{ momentumSummary.effectivePositionCap }} open position{{ momentumSummary.effectivePositionCap === 1 ? '' : 's' }}.
              </div>
              <div style="display:grid;gap:.45rem;grid-template-columns:repeat(auto-fit, minmax(210px, 1fr))">
                <div style="background:rgba(13,17,23,0.45);border:1px solid rgba(48,54,61,0.8);border-radius:5px;display:flex;flex-direction:column;gap:.15rem;padding:.55rem .65rem">
                  <span style="color:#8b949e;font-size:.7rem;font-weight:700;letter-spacing:.04em;text-transform:uppercase"><code>top_quantile</code></span>
                  <span style="color:#e6edf3;font-size:.8rem;line-height:1.45">
                    {{ formatMomentumPercent(momentumSummary.topQuantileMin) }}
                    to
                    {{ formatMomentumPercent(momentumSummary.topQuantileMax) }}
                    in {{ formatMomentumPercent(momentumSummary.topQuantileStep) }} steps
                  </span>
                </div>
                <div style="background:rgba(13,17,23,0.45);border:1px solid rgba(48,54,61,0.8);border-radius:5px;display:flex;flex-direction:column;gap:.15rem;padding:.55rem .65rem">
                  <span style="color:#8b949e;font-size:.7rem;font-weight:700;letter-spacing:.04em;text-transform:uppercase">Effective holdings</span>
                  <span style="color:#e6edf3;font-size:.8rem;line-height:1.45">{{ formatHoldingsOptions(momentumSummary.selectedHoldings) }}</span>
                </div>
                <div style="background:rgba(13,17,23,0.45);border:1px solid rgba(48,54,61,0.8);border-radius:5px;display:flex;flex-direction:column;gap:.15rem;padding:.55rem .65rem">
                  <span style="color:#8b949e;font-size:.7rem;font-weight:700;letter-spacing:.04em;text-transform:uppercase"><code>risk.maxOpenPositions</code></span>
                  <span style="color:#e6edf3;font-size:.8rem;line-height:1.45">1 to {{ momentumSummary.effectivePositionCap }}</span>
                </div>
                <div style="background:rgba(13,17,23,0.45);border:1px solid rgba(48,54,61,0.8);border-radius:5px;display:flex;flex-direction:column;gap:.15rem;padding:.55rem .65rem">
                  <span style="color:#8b949e;font-size:.7rem;font-weight:700;letter-spacing:.04em;text-transform:uppercase"><code>min_universe_size</code></span>
                  <span style="color:#e6edf3;font-size:.8rem;line-height:1.45">{{ momentumSummary.minUniverseSizeMin }} to {{ momentumSummary.minUniverseSizeMax }}</span>
                </div>
                <div style="background:rgba(13,17,23,0.45);border:1px solid rgba(48,54,61,0.8);border-radius:5px;display:flex;flex-direction:column;gap:.15rem;padding:.55rem .65rem">
                  <span style="color:#8b949e;font-size:.7rem;font-weight:700;letter-spacing:.04em;text-transform:uppercase"><code>lookback_months</code></span>
                  <span style="color:#e6edf3;font-size:.8rem;line-height:1.45">3 to 12 months</span>
                </div>
                <div style="background:rgba(13,17,23,0.45);border:1px solid rgba(48,54,61,0.8);border-radius:5px;display:flex;flex-direction:column;gap:.15rem;padding:.55rem .65rem">
                  <span style="color:#8b949e;font-size:.7rem;font-weight:700;letter-spacing:.04em;text-transform:uppercase"><code>skip_recent_months</code></span>
                  <span style="color:#e6edf3;font-size:.8rem;line-height:1.45">0 to 2 months</span>
                </div>
                <div style="background:rgba(13,17,23,0.45);border:1px solid rgba(48,54,61,0.8);border-radius:5px;display:flex;flex-direction:column;gap:.15rem;padding:.55rem .65rem">
                  <span style="color:#8b949e;font-size:.7rem;font-weight:700;letter-spacing:.04em;text-transform:uppercase"><code>position_size_pct</code></span>
                  <span style="color:#e6edf3;font-size:.8rem;line-height:1.45">5% to 25%</span>
                </div>
              </div>
              @if (momentumSummary.selectedBasketDiffers) {
                <div style="border-top:1px solid rgba(126,226,168,0.12);color:#9fb3c8;font-size:.78rem;line-height:1.5;margin-top:.1rem;padding-top:.55rem">
                  The optimization form currently has {{ momentumSummary.selectedSymbolCount }} symbol{{ momentumSummary.selectedSymbolCount === 1 ? '' : 's' }}, but these bounds are derived from the active strategy version's {{ momentumSummary.universeSize }}-symbol universe.
                </div>
              }
            </div>
          }
          @if (showIntradayMlSetupAction()) {
            <div class="momentum-setup-row">
              <div>
                <div class="momentum-setup-row__title">Intraday ML setup hint</div>
                <div class="momentum-setup-row__copy">
                  This strategy family expects intraday bars and gets very expensive when you add long windows, daily bars, or multiple folds.
                </div>
              </div>
              <button type="button" class="btn btn-dismiss momentum-setup-row__action" (click)="applyRecommendedIntradayMlSetup()">
                Use Recommended ML Setup
              </button>
            </div>
          }
          <div class="tune-form-row">
            <label>Trials</label>
            <input type="number" [(ngModel)]="bayesianConfig.nTrials" (ngModelChange)="persistOptimizationPreferences()" min="5" max="100" />
          </div>
          <div class="tune-form-row">
            <label>Objective</label>
            <select [(ngModel)]="bayesianConfig.objective" (ngModelChange)="persistOptimizationPreferences()" style="background:#0d1117;border:1px solid #30363d;border-radius:4px;color:#e6edf3;padding:0.3rem 0.5rem;font-size:0.8125rem">
              <option value="sharpe_ratio">Sharpe Ratio</option>
              <option value="sortino_ratio">Sortino Ratio</option>
              <option value="calmar_ratio">Calmar Ratio (penalizes drawdown)</option>
              <option value="profit_factor">Profit Factor</option>
            </select>
          </div>
          <div class="tune-form-row">
            <label>Walk-forward folds</label>
            <select [(ngModel)]="bayesianConfig.walkForwardFolds" (ngModelChange)="persistOptimizationPreferences()" style="background:#0d1117;border:1px solid #30363d;border-radius:4px;color:#e6edf3;padding:0.3rem 0.5rem;font-size:0.8125rem">
              <option [ngValue]="1">1 — full period (faster)</option>
              <option [ngValue]="2">2 — two folds</option>
              <option [ngValue]="3">3 — three folds (recommended)</option>
              <option [ngValue]="5">5 — five folds (slowest, most robust)</option>
            </select>
          </div>
          <div class="tune-form-row">
            <label>Apply best params</label>
            <input type="checkbox" [(ngModel)]="bayesianConfig.applyBest" (ngModelChange)="persistOptimizationPreferences()" style="width:auto" />
          </div>
          @if (bayesianPreflight(); as preflight) {
            <div class="preflight-card">
              <div style="color:#e6edf3;font-size:.75rem;font-weight:700;margin-bottom:.35rem;text-transform:uppercase">Run Check</div>
              <div style="color:#9fb3c8;font-size:.78rem;line-height:1.5">
                Estimated
                @if (preflight.estimatedBarsPerSymbol != null) {
                  ~{{ preflight.estimatedBarsPerSymbol | number:'1.0-0' }}
                } @else {
                  unknown
                }
                bars per symbol at {{ bayesianConfig.dataGranularity }}.
                @if (preflight.requiredBarsPerSymbol > 0) {
                  {{ preflight.requiredBarsPerSymbol | number:'1.0-0' }}+ bars per symbol are typically needed for {{ bayesianConfig.walkForwardFolds }} walk-forward folds.
                }
              </div>
              @if (preflight.warnings.length === 0) {
                <div style="color:#7ee2a8;font-size:.78rem;line-height:1.5;margin-top:.45rem">
                  This setup looks healthy enough to run with the selected fold count.
                </div>
              } @else {
                <div class="preflight-warnings">
                  @for (warning of preflight.warnings; track warning.code) {
                    <div class="preflight-warning" [class.is-danger]="warning.severity === 'danger'">
                      <strong>{{ warning.severity === 'danger' ? 'Attention:' : 'Heads up:' }}</strong>
                      {{ warning.message }}
                      @if (warning.detail) {
                        <div style="color:#d7dee6;margin-top:.2rem">{{ warning.detail }}</div>
                      }
                    </div>
                  }
                </div>
              }
              @if (showMomentumSetupAction()) {
                <button
                  type="button"
                  class="btn btn-dismiss preflight-action"
                  (click)="applyRecommendedMomentumSetup()"
                >
                  Use recommended momentum setup
                </button>
              }
            </div>
          }
          @if (bayesianDateMode === 'rolling') {
            <div class="tune-form-note">
              Dates auto-refresh from the selected lookback window each time you start Bayesian optimization.
            </div>
          }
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

          @if (bj.status === 'failed' && bj.error) {
            <div class="rec-error">
              <strong>{{ formatBayesianFailureHeadline(bj.error) }}</strong>
              <div class="failure-detail">{{ formatBayesianFailureDetail(bj.error) }}</div>
              @if (robustnessSummary(bj.validationMetrics); as robustness) {
                <div class="failure-metrics">
                  Robustness ratio {{ robustness.ratio | number:'1.3-3' }}
                  vs required {{ robustness.threshold | number:'1.3-3' }}
                  · median neighbor Sharpe {{ robustness.neighborMedianSharpe | number:'1.3-3' }}
                </div>
              }
            </div>
          }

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

              @if (rec.status === 'pending' && !isShelvedStrategy()) {
                <div class="rec-actions">
                  <button class="btn btn-apply" (click)="approve(rec.id)">Apply</button>
                  <button class="btn btn-dismiss" (click)="dismiss(rec)">Dismiss</button>
                </div>
              } @else if (rec.status === 'pending' && isShelvedStrategy()) {
                <div class="rec-readonly-note">Read only while this strategy family is shelved.</div>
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
    .failure-detail {
      color: #f0b7b3;
      line-height: 1.5;
      margin-top: 0.35rem;
    }
    .failure-metrics {
      color: #ffd7d3;
      font-family: monospace;
      font-size: 0.75rem;
      line-height: 1.5;
      margin-top: 0.45rem;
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
    .rec-readonly-note {
      color: #9fb3c8;
      font-size: 0.78rem;
      line-height: 1.5;
      margin-top: 0.4rem;
    }

    /* Spinner */
    .spinner {
      display: inline-block; width: 0.875rem; height: 0.875rem;
      border: 2px solid rgba(255,255,255,0.2); border-top-color: #fff;
      border-radius: 50%; animation: spin 0.6s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }

    /* Header actions */
    .header-actions { display: flex; gap: 0.5rem; align-items: center; }
    .shelved-message {
      background: rgba(210,153,34,0.1);
      border: 1px solid rgba(210,153,34,0.24);
      border-radius: 6px;
      color: #f3d49d;
      font-size: 0.78rem;
      line-height: 1.5;
      max-width: 28rem;
      padding: 0.55rem 0.75rem;
    }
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
      input,
      select {
        background: #0d1117; border: 1px solid #30363d; border-radius: 4px;
        color: #e6edf3; font-size: 0.8125rem; padding: 0.3rem 0.5rem;
        flex: 1;
        &:focus { outline: none; border-color: #58a6ff; }
        &:disabled { opacity: 0.65; cursor: not-allowed; }
      }
    }
    .tune-form-note {
      color: #6e7681;
      font-size: 0.75rem;
      line-height: 1.5;
      margin-top: -0.125rem;
      padding-left: calc(160px + 0.75rem);
    }
    .momentum-setup-row {
      align-items: center;
      background: rgba(31,111,235,0.08);
      border: 1px solid rgba(88,166,255,0.22);
      border-radius: 6px;
      color: #c9d1d9;
      display: flex;
      gap: 0.75rem;
      justify-content: space-between;
      margin-top: -0.125rem;
      padding: 0.75rem 0.875rem;
    }
    .momentum-setup-row__title {
      color: #e6edf3;
      font-size: 0.75rem;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }
    .momentum-setup-row__copy {
      color: #9fb3c8;
      font-size: 0.78rem;
      line-height: 1.5;
      margin-top: 0.2rem;
    }
    .momentum-setup-row__action,
    .preflight-action {
      flex-shrink: 0;
      white-space: nowrap;
    }
    .preflight-card { background: rgba(88,166,255,.08); border: 1px solid rgba(88,166,255,.22); border-radius: 6px; color: #c9d1d9; margin-top: .25rem; padding: .75rem .875rem; }
    .preflight-warnings { display: flex; flex-direction: column; gap: .4rem; margin-top: .55rem; }
    .preflight-warning { background: rgba(210,153,34,.08); border: 1px solid rgba(210,153,34,.2); border-radius: 5px; color: #f3d49d; font-size: .78rem; line-height: 1.5; padding: .55rem .65rem; }
    .preflight-warning.is-danger { background: rgba(248,81,73,.08); border-color: rgba(248,81,73,.24); color: #f7c0bc; }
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
export class RecommendationsPanelComponent implements OnInit, OnChanges {
  @Input() strategyId!: string;
  @Input() strategy: Strategy | null = null;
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
  readonly rollingWindowOptions = ROLLING_WINDOW_OPTIONS;

  showTuneForm = false;
  showBayesianForm = false;
  tuneDateMode: OptimizationDateMode = 'rolling';
  tuneRollingWindow: RollingWindowPreset = '2Y';
  bayesianSymbols = '';
  bayesianDateMode: OptimizationDateMode = 'rolling';
  bayesianRollingWindow: RollingWindowPreset = '2Y';
  bayesianConfig: BayesianOptimizeConfig = { ...DEFAULT_BAYESIAN_CONFIG };
  tuneSymbols = '';
  tuneTargetWinRatePct: number | null = null;
  tuneConfig: OptimizationLoopConfig = { ...DEFAULT_TUNE_CONFIG };

  ngOnInit(): void {
    if (this.strategyId$.value !== this.strategyId) {
      this.loadStrategyContext();
    }
  }

  ngOnChanges(changes: SimpleChanges): void {
    if (changes['strategyId'] || changes['strategy']) {
      this.loadStrategyContext();
    }
  }

  typeLabel(type: RecommendationType): string {
    return TYPE_LABELS[type] ?? type;
  }

  runAnalysis(): void {
    if (this.isShelvedStrategy()) {
      return;
    }
    this.store.dispatch(triggerAnalysis({ strategyId: this.strategyId }));
  }

  approve(recId: string): void {
    this.store.dispatch(approveRecommendation({ recId }));
  }

  dismiss(rec: AIRecommendation): void {
    if (this.isShelvedStrategy()) {
      return;
    }
    const reason = prompt('Reason for dismissal (optional):') ?? '';
    this.store.dispatch(rejectRecommendation({ recId: rec.id, reason }));
  }

  toggleTuneForm(): void {
    if (this.isShelvedStrategy()) {
      return;
    }
    this.showTuneForm = !this.showTuneForm;
    this.persistOptimizationPreferences();
  }

  startTuning(): void {
    if (this.isShelvedStrategy()) {
      return;
    }
    this.syncRollingDates('tune');
    const symbols = this.tuneSymbols.split(',').map((s) => s.trim()).filter(Boolean);
    if (!symbols.length) { alert('Enter at least one symbol'); return; }
    const config: OptimizationLoopConfig = {
      ...this.tuneConfig,
      symbols,
      targetWinRate: this.tuneTargetWinRatePct != null ? this.tuneTargetWinRatePct / 100 : null,
    };
    this.persistOptimizationPreferences();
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
    if (this.isShelvedStrategy()) {
      return;
    }
    this.showBayesianForm = !this.showBayesianForm;
    this.persistOptimizationPreferences();
  }

  optimizationGranularityOptions(): readonly GranularityOption[] {
    return this.isIntradayMlStrategy()
      ? INTRADAY_GRANULARITY_OPTIONS
      : ALL_GRANULARITY_OPTIONS;
  }

  showMomentumSetupAction(): boolean {
    if (this.strategy?.type !== 'momentum' || this.strategyAssetClass() !== 'equity') {
      return false;
    }

    const symbolCount = this.parseSymbols(this.bayesianSymbols).length;
    return symbolCount < 8 || this.bayesianConfig.nTrials > 30;
  }

  showIntradayMlSetupAction(): boolean {
    if (!this.isIntradayMlStrategy()) {
      return false;
    }

    const preferredGranularity = this.defaultDataGranularity();
    return (
      this.bayesianConfig.dataGranularity !== preferredGranularity ||
      this.bayesianConfig.walkForwardFolds > 1 ||
      this.bayesianConfig.nTrials > this.defaultBayesianTrials()
    );
  }

  momentumSearchSpaceSummary(): MomentumSearchSpaceSummary | null {
    if (this.strategy?.type !== 'momentum') {
      return null;
    }

    const strategyConfig = this.strategy.config as {
      universe?: { symbols?: string[]; maxConcurrentSymbols?: number };
      risk?: { maxOpenPositions?: number };
    } | undefined;
    const configuredSymbols = Array.isArray(strategyConfig?.universe?.symbols)
      ? strategyConfig.universe.symbols.map((symbol) => String(symbol).trim()).filter(Boolean)
      : [];
    const configuredUniverseSize = configuredSymbols.length > 0 ? configuredSymbols.length : 6;
    const configuredUniverseCap = this.positiveInt(strategyConfig?.universe?.maxConcurrentSymbols);
    const configuredRiskCap = this.positiveInt(strategyConfig?.risk?.maxOpenPositions);
    const effectivePositionCap = Math.max(
      1,
      Math.min(
        configuredUniverseSize,
        configuredUniverseCap ?? configuredUniverseSize,
        configuredRiskCap ?? configuredUniverseSize,
      ),
    );
    const topQuantileStep = 1 / configuredUniverseSize;
    const selectedHoldings = Array.from({ length: effectivePositionCap }, (_, index) => index + 1);
    const selectedSymbolCount = this.parseSymbols(this.bayesianSymbols).length;

    return {
      universeSize: configuredUniverseSize,
      selectedSymbolCount,
      effectivePositionCap,
      topQuantileMin: topQuantileStep,
      topQuantileMax: effectivePositionCap / configuredUniverseSize,
      topQuantileStep,
      minUniverseSizeMin: Math.min(2, configuredUniverseSize),
      minUniverseSizeMax: configuredUniverseSize,
      selectedHoldings,
      selectedBasketDiffers: selectedSymbolCount > 0 && selectedSymbolCount !== configuredUniverseSize,
    };
  }

  applyRecommendedMomentumSetup(): void {
    if (this.strategy?.type !== 'momentum') {
      return;
    }

    this.bayesianSymbols = MOMENTUM_RECOMMENDED_SYMBOLS.join(', ');
    this.bayesianDateMode = 'rolling';
    this.bayesianRollingWindow = '5Y';
    this.bayesianConfig = {
      ...this.bayesianConfig,
      nTrials: 20,
      objective: 'sharpe_ratio',
      walkForwardFolds: 1,
      dataGranularity: '1Day',
    };
    this.applyRollingWindow('bayesian', this.bayesianRollingWindow, false);
    this.persistOptimizationPreferences();
  }

  applyRecommendedIntradayMlSetup(): void {
    if (!this.isIntradayMlStrategy()) {
      return;
    }

    this.bayesianSymbols = this.defaultSymbols();
    this.bayesianDateMode = 'rolling';
    this.bayesianRollingWindow = this.defaultRollingWindow();
    this.bayesianConfig = {
      ...this.bayesianConfig,
      nTrials: this.defaultBayesianTrials(),
      objective: 'sharpe_ratio',
      walkForwardFolds: 1,
      dataGranularity: this.defaultDataGranularity(),
    };
    this.applyRollingWindow('bayesian', this.bayesianRollingWindow, false);
    this.persistOptimizationPreferences();
  }

  startBayesian(): void {
    if (this.isShelvedStrategy()) {
      return;
    }
    this.syncRollingDates('bayesian');
    const symbols = this.bayesianSymbols.split(',').map((s) => s.trim()).filter(Boolean);
    if (!symbols.length) { alert('Enter at least one symbol'); return; }
    const preflight = this.bayesianPreflight();
    const blockingWarnings = preflight.warnings.filter((warning) => warning.severity === 'danger');
    if (blockingWarnings.length > 0) {
      const confirmed = confirm(
        `This optimization setup looks thin and may fail validation:\n\n- ${blockingWarnings.map((warning) => warning.message).join('\n- ')}\n\nContinue anyway?`,
      );
      if (!confirmed) {
        return;
      }
    }
    const config: BayesianOptimizeConfig = { ...this.bayesianConfig, symbols };
    this.persistOptimizationPreferences();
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

  formatBayesianFailureHeadline(error: string): string {
    if (error.includes('Parameter robustness validation failed')) {
      return 'No robust parameter set passed validation';
    }

    if (error.includes('Walk-forward validation failed')) {
      return 'Walk-forward validation failed';
    }

    return 'Bayesian optimization failed';
  }

  formatBayesianFailureDetail(error: string): string {
    if (error.includes('Parameter robustness validation failed')) {
      return 'The optimizer found a promising candidate, but small parameter shifts broke down in validation. That usually means the result is too fragile for this symbol mix or date window.';
    }

    if (error.includes('Walk-forward validation failed')) {
      return 'The best in-sample result did not hold up on the walk-forward validation split. Try a shorter lookback, fewer folds, or a more liquid symbol set.';
    }

    return error;
  }

  robustnessSummary(
    metrics: Record<string, number> | null | undefined,
  ): { ratio: number; threshold: number; neighborMedianSharpe: number } | null {
    if (!metrics) {
      return null;
    }

    const ratio = metrics['parameter_robustness_neighbor_ratio'];
    const threshold = metrics['parameter_robustness_threshold'];
    const neighborMedianSharpe = metrics['parameter_robustness_neighbor_median_sharpe'];

    if (
      typeof ratio !== 'number' ||
      typeof threshold !== 'number' ||
      typeof neighborMedianSharpe !== 'number'
    ) {
      return null;
    }

    return {
      ratio,
      threshold,
      neighborMedianSharpe,
    };
  }

  bayesianPreflight(): BayesianPreflightSummary {
    const warnings: PreflightWarning[] = [];
    const startDate = this.bayesianConfig.startDate;
    const endDate = this.bayesianConfig.endDate;
    const estimatedBarsPerSymbol = this.estimateBarsPerSymbol(
      startDate,
      endDate,
      this.bayesianConfig.dataGranularity,
    );
    const requiredBarsPerSymbol = this.bayesianConfig.walkForwardFolds > 1
      ? 100 * (this.bayesianConfig.walkForwardFolds + 1)
      : 0;
    const selectedSymbols = this.parseSymbols(this.bayesianSymbols);

    if (!startDate || !endDate) {
      warnings.push({
        code: 'missing-dates',
        severity: 'danger',
        message: 'Choose a valid start and end date before launching optimization.',
      });
    } else if (new Date(`${startDate}T00:00:00`).getTime() > new Date(`${endDate}T00:00:00`).getTime()) {
      warnings.push({
        code: 'date-order',
        severity: 'danger',
        message: 'Start date is after the end date.',
      });
    }

    if (estimatedBarsPerSymbol != null && requiredBarsPerSymbol > 0 && estimatedBarsPerSymbol < requiredBarsPerSymbol) {
      warnings.push({
        code: 'walk-forward-thin',
        severity: 'danger',
        message: `${this.bayesianConfig.walkForwardFolds} walk-forward folds will likely be too thin for this window.`,
        detail: `The backend usually needs at least ${requiredBarsPerSymbol} bars per symbol here, and this setup estimates about ${estimatedBarsPerSymbol}.`,
      });
    } else if (
      estimatedBarsPerSymbol != null &&
      requiredBarsPerSymbol > 0 &&
      estimatedBarsPerSymbol < Math.ceil(requiredBarsPerSymbol * 1.3)
    ) {
      warnings.push({
        code: 'walk-forward-tight',
        severity: 'warning',
        message: 'The walk-forward split is likely to be tight, so validation may be noisy.',
        detail: 'A little more history or fewer folds usually produces more stable optimization results.',
      });
    }

    if (estimatedBarsPerSymbol != null && estimatedBarsPerSymbol < 250) {
      warnings.push({
        code: 'robustness-thin',
        severity: estimatedBarsPerSymbol < 150 ? 'danger' : 'warning',
        message: 'This date window is fairly thin for robust parameter validation.',
        detail: 'Bayesian optimization may still run, but fragile winners are much more likely to be rejected.',
      });
    }

    if (this.isIntradayMlStrategy() && this.bayesianConfig.dataGranularity === '1Day') {
      warnings.push({
        code: 'intraday-ml-daily-bars',
        severity: 'danger',
        message: 'ML Signal Intraday should not be optimized on daily bars.',
        detail: 'Its session features, confirmation logic, and retraining cadence are designed for intraday bars. Use 30 minutes by default, or another intraday interval.',
      });
    }

    if (this.isIntradayMlStrategy() && this.bayesianConfig.walkForwardFolds > 1) {
      warnings.push({
        code: 'intraday-ml-folds',
        severity: this.bayesianConfig.walkForwardFolds >= 3 ? 'danger' : 'warning',
        message: `${this.bayesianConfig.walkForwardFolds} walk-forward folds is expensive for intraday ML.`,
        detail: 'Each fold retrains models across the full bar history. Start with 1 fold, get a stable baseline, and only then add more validation depth.',
      });
    }

    if (this.isIntradayMlStrategy() && this.bayesianConfig.nTrials > 15) {
      warnings.push({
        code: 'intraday-ml-trials',
        severity: this.bayesianConfig.nTrials > 25 ? 'danger' : 'warning',
        message: `${this.bayesianConfig.nTrials} trials is heavy for intraday ML.`,
        detail: 'Each trial runs repeated model fitting and validation per symbol. Start around 8 to 12 trials unless you already have a clean baseline.',
      });
    }

    if (
      this.isIntradayMlStrategy() &&
      estimatedBarsPerSymbol != null &&
      estimatedBarsPerSymbol > 5000
    ) {
      warnings.push({
        code: 'intraday-ml-window-large',
        severity: estimatedBarsPerSymbol > 10000 ? 'danger' : 'warning',
        message: 'This intraday window is large enough to make each ML trial slow.',
        detail: 'Long intraday windows compound model training cost quickly. Shorter rolling windows are usually better for iteration speed and regime relevance.',
      });
    }

    if (this.strategy?.type === 'momentum' && selectedSymbols.length > 0 && selectedSymbols.length < 8) {
      warnings.push({
        code: 'momentum-universe-thin',
        severity: selectedSymbols.length < 6 ? 'danger' : 'warning',
        message: `Cross-sectional momentum is too thin on ${selectedSymbols.length} symbol${selectedSymbols.length === 1 ? '' : 's'}.`,
        detail: 'This monthly strategy is much more stable with 8 to 12 liquid symbols or a diversified ETF basket. Thin universes tend to overfit and fail validation.',
      });
    }

    if (
      this.strategy?.type === 'momentum' &&
      this.bayesianConfig.dataGranularity === '1Day' &&
      estimatedBarsPerSymbol != null &&
      estimatedBarsPerSymbol < 1000
    ) {
      warnings.push({
        code: 'momentum-window-short',
        severity: 'danger',
        message: 'Daily momentum usually needs a much longer lookback than this.',
        detail: 'This strategy rebalances monthly, so 2Y to 3Y often does not produce enough validated trades. Use a 5Y window when practical.',
      });
    }

    if (
      this.strategy?.type === 'momentum' &&
      this.bayesianConfig.dataGranularity === '1Day' &&
      this.bayesianConfig.nTrials > 30
    ) {
      warnings.push({
        code: 'momentum-trials-high',
        severity: this.bayesianConfig.nTrials > 60 ? 'danger' : 'warning',
        message: `${this.bayesianConfig.nTrials} trials is aggressive for daily momentum on this setup.`,
        detail: 'Higher trial counts can overfit a low-frequency strategy into fragile winners that later fail robustness checks. Start around 20 to 30 trials.',
      });
    }

    if (this.strategy?.type !== 'momentum' && selectedSymbols.length >= 6) {
      warnings.push({
        code: 'broad-basket',
        severity: 'warning',
        message: 'A broad symbol basket can produce compromise parameters instead of a strong fit.',
        detail: 'If you are tuning one regime or desk, try a smaller, more coherent symbol set first.',
      });
    }

    return {
      estimatedBarsPerSymbol,
      requiredBarsPerSymbol,
      warnings,
    };
  }

  hasDangerWarnings(warnings: readonly PreflightWarning[]): boolean {
    return warnings.some((warning) => warning.severity === 'danger');
  }

  handleTuneDateModeChange(mode: OptimizationDateMode): void {
    this.tuneDateMode = mode;
    if (mode === 'rolling') {
      this.applyRollingWindow('tune', this.tuneRollingWindow);
      return;
    }
    this.persistOptimizationPreferences();
  }

  handleTuneWindowChange(window: RollingWindowPreset): void {
    this.tuneRollingWindow = window;
    this.applyRollingWindow('tune', window);
  }

  handleTuneManualDateChange(): void {
    if (this.tuneDateMode === 'custom') {
      this.persistOptimizationPreferences();
    }
  }

  handleBayesianDateModeChange(mode: OptimizationDateMode): void {
    this.bayesianDateMode = mode;
    if (mode === 'rolling') {
      this.applyRollingWindow('bayesian', this.bayesianRollingWindow);
      return;
    }
    this.persistOptimizationPreferences();
  }

  handleBayesianWindowChange(window: RollingWindowPreset): void {
    this.bayesianRollingWindow = window;
    this.applyRollingWindow('bayesian', window);
  }

  handleBayesianManualDateChange(): void {
    if (this.bayesianDateMode === 'custom') {
      this.persistOptimizationPreferences();
    }
  }

  persistOptimizationPreferences(): void {
    const key = this.storageKey();
    if (!key || typeof localStorage === 'undefined') {
      return;
    }

    const payload: OptimizationPreferences = {
      tuneSymbols: this.tuneSymbols,
      tuneTargetWinRatePct: this.tuneTargetWinRatePct,
      tuneConfig: { ...this.tuneConfig },
      tuneDateMode: this.tuneDateMode,
      tuneRollingWindow: this.tuneRollingWindow,
      bayesianSymbols: this.bayesianSymbols,
      bayesianConfig: { ...this.bayesianConfig },
      bayesianDateMode: this.bayesianDateMode,
      bayesianRollingWindow: this.bayesianRollingWindow,
    };

    localStorage.setItem(key, JSON.stringify(payload));
  }

  private loadStrategyContext(): void {
    if (!this.strategyId) {
      return;
    }

    if (this.isShelvedStrategy()) {
      this.showTuneForm = false;
      this.showBayesianForm = false;
    }

    const restored = this.restoreOptimizationPreferences();
    if (!restored) {
      this.applyDefaultOptimizationPreferences();
    }

    this.strategyId$.next(this.strategyId);
    this.store.dispatch(loadRecommendations({ strategyId: this.strategyId }));
  }

  private applyDefaultOptimizationPreferences(): void {
    const defaultSymbols = this.defaultSymbols();
    const defaultWindow = this.defaultRollingWindow();
    const defaultGranularity = this.defaultDataGranularity();

    this.tuneConfig = {
      ...DEFAULT_TUNE_CONFIG,
      dataGranularity: defaultGranularity,
    };
    this.bayesianConfig = {
      ...DEFAULT_BAYESIAN_CONFIG,
      dataGranularity: defaultGranularity,
      nTrials: this.defaultBayesianTrials(),
    };
    this.tuneSymbols = defaultSymbols;
    this.bayesianSymbols = defaultSymbols;
    this.tuneTargetWinRatePct = null;
    this.tuneDateMode = 'rolling';
    this.bayesianDateMode = 'rolling';
    this.tuneRollingWindow = defaultWindow;
    this.bayesianRollingWindow = defaultWindow;
    this.applyRollingWindow('tune', this.tuneRollingWindow, false);
    this.applyRollingWindow('bayesian', this.bayesianRollingWindow, false);
    this.persistOptimizationPreferences();
  }

  private restoreOptimizationPreferences(): boolean {
    const key = this.storageKey();
    if (!key || typeof localStorage === 'undefined') {
      return false;
    }

    const raw = localStorage.getItem(key);
    if (!raw) {
      return false;
    }

    try {
      const parsed = JSON.parse(raw) as Partial<OptimizationPreferences>;
      const defaultSymbols = this.defaultSymbols();
      const defaultGranularity = this.defaultDataGranularity();
      this.tuneSymbols = parsed.tuneSymbols?.trim() || defaultSymbols;
      this.bayesianSymbols = parsed.bayesianSymbols?.trim() || defaultSymbols;
      this.tuneTargetWinRatePct = parsed.tuneTargetWinRatePct ?? null;
      this.tuneDateMode = parsed.tuneDateMode === 'custom' ? 'custom' : 'rolling';
      this.bayesianDateMode = parsed.bayesianDateMode === 'custom' ? 'custom' : 'rolling';
      this.tuneRollingWindow = this.normalizeRollingWindow(parsed.tuneRollingWindow);
      this.bayesianRollingWindow = this.normalizeRollingWindow(parsed.bayesianRollingWindow);
      this.tuneConfig = {
        ...DEFAULT_TUNE_CONFIG,
        ...(parsed.tuneConfig ?? {}),
        dataGranularity: this.normalizeGranularity(
          parsed.tuneConfig?.dataGranularity,
          defaultGranularity,
        ) ?? defaultGranularity,
      };
      this.bayesianConfig = {
        ...DEFAULT_BAYESIAN_CONFIG,
        ...(parsed.bayesianConfig ?? {}),
        dataGranularity: this.normalizeGranularity(
          parsed.bayesianConfig?.dataGranularity,
          defaultGranularity,
        ) ?? defaultGranularity,
      };

      if (this.isIntradayMlStrategy()) {
        if (this.tuneConfig.dataGranularity === '1Day') {
          this.tuneConfig = {
            ...this.tuneConfig,
            dataGranularity: defaultGranularity,
          };
        }
        if (this.bayesianConfig.dataGranularity === '1Day') {
          this.bayesianConfig = {
            ...this.bayesianConfig,
            dataGranularity: defaultGranularity,
          };
        }
      }

      if (this.tuneDateMode === 'rolling') {
        this.applyRollingWindow('tune', this.tuneRollingWindow, false);
      }

      if (this.bayesianDateMode === 'rolling') {
        this.applyRollingWindow('bayesian', this.bayesianRollingWindow, false);
      }

      return true;
    } catch {
      return false;
    }
  }

  private storageKey(): string | null {
    return this.strategyId ? `algotrade.optimization-preferences.${this.strategyId}` : null;
  }

  private normalizeRollingWindow(value: RollingWindowPreset | undefined): RollingWindowPreset {
    return ROLLING_WINDOW_OPTIONS.some((item) => item.value === value)
      ? (value as RollingWindowPreset)
      : this.defaultRollingWindow();
  }

  private syncRollingDates(target: 'tune' | 'bayesian'): void {
    if (target === 'tune' && this.tuneDateMode === 'rolling') {
      this.applyRollingWindow('tune', this.tuneRollingWindow, false);
    }

    if (target === 'bayesian' && this.bayesianDateMode === 'rolling') {
      this.applyRollingWindow('bayesian', this.bayesianRollingWindow, false);
    }
  }

  private applyRollingWindow(
    target: 'tune' | 'bayesian',
    preset: RollingWindowPreset,
    persist = true,
  ): void {
    const end = this.resolveLatestCompletedDate();
    const start = this.offsetDate(end, preset);

    if (target === 'tune') {
      this.tuneConfig = {
        ...this.tuneConfig,
        startDate: this.formatDateForInput(start),
        endDate: this.formatDateForInput(end),
      };
    } else {
      this.bayesianConfig = {
        ...this.bayesianConfig,
        startDate: this.formatDateForInput(start),
        endDate: this.formatDateForInput(end),
      };
    }

    if (persist) {
      this.persistOptimizationPreferences();
    }
  }

  private resolveLatestCompletedDate(): Date {
    const end = new Date();
    end.setHours(0, 0, 0, 0);
    end.setDate(end.getDate() - 1);

    if (this.strategyAssetClass() !== 'crypto') {
      while (end.getDay() === 0 || end.getDay() === 6) {
        end.setDate(end.getDate() - 1);
      }
    }

    return end;
  }

  private offsetDate(end: Date, preset: RollingWindowPreset): Date {
    const start = new Date(end);

    switch (preset) {
      case '3M':
        start.setMonth(start.getMonth() - 3);
        break;
      case '6M':
        start.setMonth(start.getMonth() - 6);
        break;
      case '1Y':
        start.setFullYear(start.getFullYear() - 1);
        break;
      case '2Y':
        start.setFullYear(start.getFullYear() - 2);
        break;
      case '3Y':
        start.setFullYear(start.getFullYear() - 3);
        break;
      case '5Y':
        start.setFullYear(start.getFullYear() - 5);
        break;
    }

    return start;
  }

  private formatDateForInput(date: Date): string {
    const year = date.getFullYear();
    const month = String(date.getMonth() + 1).padStart(2, '0');
    const day = String(date.getDate()).padStart(2, '0');
    return `${year}-${month}-${day}`;
  }

  formatMomentumPercent(value: number): string {
    return `${(value * 100).toFixed(1)}%`;
  }

  formatHoldingsOptions(values: readonly number[]): string {
    if (!values.length) {
      return 'No selectable holdings';
    }
    if (values.length === 1) {
      return `${values[0]} holding`;
    }
    if (values.length === 2) {
      return `${values[0]} or ${values[1]} holdings`;
    }
    return `${values.slice(0, -1).join(', ')}, or ${values[values.length - 1]} holdings`;
  }

  private parseSymbols(value: string): string[] {
    return value
      .split(',')
      .map((symbol) => symbol.trim())
      .filter(Boolean);
  }

  private positiveInt(value: unknown): number | null {
    const parsed = Number(value);
    if (!Number.isFinite(parsed)) {
      return null;
    }
    const normalized = Math.trunc(parsed);
    return normalized > 0 ? normalized : null;
  }

  private estimateBarsPerSymbol(
    startDate: string,
    endDate: string,
    granularity: string,
  ): number | null {
    if (!startDate || !endDate) {
      return null;
    }

    const start = new Date(`${startDate}T00:00:00`);
    const end = new Date(`${endDate}T00:00:00`);
    if (Number.isNaN(start.getTime()) || Number.isNaN(end.getTime()) || start > end) {
      return null;
    }

    const days = this.strategyAssetClass() === 'crypto'
      ? this.countCalendarDaysInclusive(start, end)
      : this.countWeekdaysInclusive(start, end);

    return Math.max(0, Math.floor(days * this.periodsPerDay(granularity)));
  }

  private countCalendarDaysInclusive(start: Date, end: Date): number {
    const diff = end.getTime() - start.getTime();
    return Math.floor(diff / 86_400_000) + 1;
  }

  private countWeekdaysInclusive(start: Date, end: Date): number {
    let count = 0;
    const cursor = new Date(start);
    while (cursor <= end) {
      const day = cursor.getDay();
      if (day !== 0 && day !== 6) {
        count += 1;
      }
      cursor.setDate(cursor.getDate() + 1);
    }
    return count;
  }

  private periodsPerDay(granularity: string): number {
    const assetClass = this.strategyAssetClass();
    switch (granularity) {
      case '1Min':
        return assetClass === 'crypto' ? 1440 : 390;
      case '5Min':
        return assetClass === 'crypto' ? 288 : 78;
      case '15Min':
        return assetClass === 'crypto' ? 96 : 26;
      case '30Min':
        return assetClass === 'crypto' ? 48 : 13;
      case '1Hour':
        return assetClass === 'crypto' ? 24 : 7;
      case '4Hour':
        return assetClass === 'crypto' ? 6 : 2;
      case '1Day':
      default:
        return 1;
    }
  }

  private defaultRollingWindow(): RollingWindowPreset {
    if (this.strategy?.type === 'momentum') {
      return '5Y';
    }

    if (this.isIntradayMlStrategy()) {
      return '6M';
    }

    return '2Y';
  }

  private defaultBayesianTrials(): number {
    if (this.strategy?.type === 'momentum') {
      return 20;
    }

    if (this.isIntradayMlStrategy()) {
      return 12;
    }

    return DEFAULT_BAYESIAN_CONFIG.nTrials;
  }

  private defaultDataGranularity(): OptimizationGranularity {
    const configured = this.normalizeGranularity(
      (this.strategy?.config as { data_granularity?: string } | undefined)?.data_granularity,
      null,
    );
    if (configured) {
      return configured;
    }

    if (this.isIntradayMlStrategy()) {
      return '30Min';
    }

    return '1Day';
  }

  private normalizeGranularity(
    value: string | undefined | null,
    fallback: OptimizationGranularity | null = '1Day',
  ): OptimizationGranularity | null {
    const normalized = String(value ?? '').trim().toLowerCase();
    switch (normalized) {
      case '5m':
      case '5min':
        return '5Min';
      case '15m':
      case '15min':
        return '15Min';
      case '30m':
      case '30min':
        return '30Min';
      case '1h':
      case '1hour':
      case '60m':
      case '60min':
        return '1Hour';
      case '4h':
      case '4hour':
      case '240m':
      case '240min':
        return '4Hour';
      case '1d':
      case '1day':
      case 'day':
        return '1Day';
      default:
        return fallback;
    }
  }

  private isIntradayMlStrategy(): boolean {
    return this.strategy?.type === 'ml_signal_intraday';
  }

  isShelvedStrategy(): boolean {
    return isShelvedStrategyType(this.strategy?.type);
  }

  private strategyAssetClass(): 'equity' | 'crypto' {
    const assetClass = (this.strategy?.config as { universe?: { assetClass?: 'equity' | 'crypto' } } | undefined)
      ?.universe?.assetClass;
    return assetClass === 'crypto' ? 'crypto' : 'equity';
  }

  private defaultSymbols(): string {
    const symbols = (this.strategy?.config as { universe?: { symbols?: string[] } } | undefined)
      ?.universe?.symbols;
    if (this.strategy?.type === 'momentum' && this.strategyAssetClass() === 'equity') {
      if (Array.isArray(symbols) && symbols.length >= 8) {
        return symbols.join(', ');
      }
      return MOMENTUM_RECOMMENDED_SYMBOLS.join(', ');
    }
    return Array.isArray(symbols) ? symbols.join(', ') : '';
  }
}
