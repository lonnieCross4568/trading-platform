import { Component, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { ActivatedRoute, RouterLink } from '@angular/router';
import { Store } from '@ngrx/store';
import { ChartData, ChartOptions } from 'chart.js';
import {
  BehaviorSubject,
  catchError,
  combineLatest,
  distinctUntilChanged,
  forkJoin,
  map,
  of,
  shareReplay,
  switchMap,
  take,
  tap,
  timer,
} from 'rxjs';
import { loadStrategy, loadStrategyVersions } from '../../store/strategy/strategy.actions';
import { selectStrategyLoading } from '../../store/strategy/strategy.selectors';
import { StrategyService } from '../../core/services/strategy.service';
import { StrategyFormComponent } from './strategy-form.component';
import { RecommendationsPanelComponent } from './recommendations-panel.component';
import { OptimizationHistoryService } from '../../core/services/optimization-history.service';
import { BacktestService } from '../../core/services/backtest.service';
import { PortfolioService } from '../../core/services/portfolio.service';
import { StrategyRuntimeService } from '../../core/services/strategy-runtime.service';
import { BacktestJob, BacktestResult, BacktestTradesPage, TradeRecord } from '../../shared/models/backtest.model';
import { StrategyRebalancePlan } from '../../shared/models/strategy-rebalance-plan.model';
import { StrategyRebalancePreview } from '../../shared/models/strategy-rebalance-preview.model';
import { ChartCardComponent } from '../../shared/ui/chart-card.component';
import { StrategyConfig, StrategyType, StrategyVersion, isShelvedStrategyType } from '../../shared/models/strategy.model';
import {
  StrategyOperatorJournalEntry,
  StrategyRuntimeFill,
  StrategyRuntimeGuardrails,
  StrategyRuntimeOrder,
  StrategyRuntimeRiskState,
  StrategyRuntimeSnapshot,
  StrategyRuntimeStatus,
} from '../../shared/models/strategy-runtime.model';
import {
  CandidateSummary,
  CandidateState,
  ClassifiedBacktestRun,
  buildCandidateSummary,
  extractBacktestSetup,
} from '../../shared/utils/validation-workflow';

interface CandidatePromotionRecord {
  versionId: string;
  promotedAt: string;
}

type MomentumDeskMode = 'research' | 'paper' | 'live_prep';
type MomentumChecklistKey =
  | 'paperBrokerReady'
  | 'alertsReviewed'
  | 'routingReviewed'
  | 'journalReady';

interface MomentumDeploymentPreferences {
  mode: MomentumDeskMode;
  catastropheStopPct: number;
  maxStrategyDrawdownPct: number;
  requireRebalanceConfirmation: boolean;
  reviewMonthOpenDrift: boolean;
  checklist: Record<MomentumChecklistKey, boolean>;
}

interface RebalanceWorkflowNotice {
  tone: 'positive' | 'negative' | 'neutral';
  message: string;
}

type RebalanceWorkflowAction = 'stage' | 'approve' | 'reject';

interface MomentumRotationSnapshot {
  sourceLabel: string;
  sourceWindow: string;
  benchmarkSymbol: string | null;
  dataGranularity: string | null;
  latestEntryDate: string | null;
  latestExitDate: string | null;
  latestEntries: string[];
  latestExits: string[];
  openSymbols: string[];
  totalTrades: number;
}

interface MomentumLiveOrderActivity {
  label: string;
  tone: 'positive' | 'negative' | 'neutral';
}

interface MomentumLiveSnapshot {
  sessionId: string;
  sessionStatus: string;
  sessionMode: string;
  brokerLabel: string | null;
  brokerAccountId: string | null;
  startedAt: string | null;
  strategyVersionId: string | null;
  configuredVersionId: string | null;
  currentVersionId: string | null;
  strategyVersionMatchesCurrent: boolean;
  paperTrading: boolean;
  equity: number | null;
  cash: number | null;
  grossExposurePct: number;
  netExposurePct: number;
  openPositionCount: number;
  openOrderCount: number;
  heldSymbols: string[];
  onUniverseSymbols: string[];
  offUniverseSymbols: string[];
  alignedValidatedSymbols: string[];
  missingValidatedSymbols: string[];
  extraLiveSymbols: string[];
  openOrders: MomentumLiveOrderActivity[];
  recentOrders: MomentumLiveOrderActivity[];
  brokerError: string | null;
}

interface MomentumFillLedgerRow {
  id: string;
  symbol: string;
  side: string;
  quantity: number;
  price: number;
  notional: number;
  filledAt: string | null;
  liquidityType: string;
}

interface MomentumLiveHistory {
  snapshotCount: number;
  latestEquity: number | null;
  equityChangePct: number | null;
  maxDrawdownPct: number | null;
  lastSnapshotAt: string | null;
  lastFillAt: string | null;
  recentFills: MomentumFillLedgerRow[];
  snapshots: StrategyRuntimeSnapshot[];
}

interface MomentumDeploymentDesk {
  preferences: MomentumDeploymentPreferences;
  guardrails: StrategyRuntimeGuardrails;
  riskState: StrategyRuntimeRiskState;
  validation: CandidateSummary | null;
  strategyVersion: StrategyVersion | null;
  universeSymbols: string[];
  lookbackMonths: number;
  skipRecentMonths: number;
  topQuantile: number;
  minUniverseSize: number;
  maxOpenPositions: number;
  maxPositionPercentOfAccount: number;
  sizingMethod: string;
  estimatedHoldings: number;
  perPositionCapPct: number;
  grossTargetExposurePct: number;
  nextRebalanceWindow: string;
  rebalanceCadence: string;
  dataGranularity: string;
  candidateState: CandidateState | null;
  canPaperTrade: boolean;
  cautionFlags: string[];
  holdoutDrawdownPct: number | null;
  holdoutSharpe: number | null;
  liveSnapshot: MomentumLiveSnapshot | null;
  liveHistory: MomentumLiveHistory | null;
  rebalancePreview: StrategyRebalancePreview | null;
  rebalancePlan: StrategyRebalancePlan | null;
  rotationSnapshot: MomentumRotationSnapshot | null;
  operatorJournal: StrategyOperatorJournalEntry[];
}

@Component({
  selector: 'app-strategy-detail',
  standalone: true,
  imports: [CommonModule, RouterLink, StrategyFormComponent, RecommendationsPanelComponent, ChartCardComponent],
  template: `
    @if (loading$ | async) {
      <div class="page-shell">
        <div class="loading-row">Loading strategy…</div>
      </div>
    } @else if (strategy$ | async; as strategy) {
      <div class="page-shell">
        <section class="page-header">
          <div>
            <p class="page-header__eyebrow">Research</p>
            <h1 class="page-header__title">{{ strategy.name }}</h1>
            <p class="page-header__description">
              Refine parameters, validate optimized versions cleanly, and decide
              whether the current build is ready for paper trading.
            </p>
          </div>
          <div class="page-header__actions">
            @if (currentVersion$ | async; as currentVersion) {
              <span class="header-chip">Current version: v{{ currentVersion.version }}</span>
            }
            @if (isShelvedStrategy(strategy.type)) {
              <span class="header-chip header-chip--warning">Shelved</span>
            }
            <a routerLink="/strategies" class="app-button--ghost">Back to library</a>
          </div>
        </section>

        @if (isShelvedStrategy(strategy.type)) {
          <section class="shelved-panel">
            <div>
              <p class="shelved-panel__eyebrow">Research Hold</p>
              <h2 class="shelved-panel__title">ML Signal work is paused for now</h2>
              <p class="shelved-panel__copy">
                This strategy is being kept for reference, but we are not treating it as an active research candidate while the ML path is reassessed. Existing settings stay visible, and optimization controls are intentionally disabled.
              </p>
            </div>
          </section>
        } @else if (validationSummary$ | async; as validation) {
          <section class="validation-panel">
            <div class="validation-panel__header">
              <div>
                <p class="validation-panel__eyebrow">Validation Workflow</p>
                <h2 class="validation-panel__title">Optimize, Reproduce, Hold Out, Promote</h2>
                <p class="validation-panel__copy">
                  The current version should first reproduce the optimized training run, then pass a clean holdout window before it becomes a serious candidate.
                </p>
              </div>
              <span
                class="validation-state-chip"
                [ngClass]="validationStateClass(validation.state)"
              >
                {{ validationStateLabel(validation.state) }}
              </span>
            </div>

            <div class="validation-banner" [ngClass]="validationStateClass(validation.state)">
              <div>
                <div class="validation-banner__title">{{ validation.title }}</div>
                <div class="validation-banner__copy">{{ validation.description }}</div>
              </div>
              <div class="validation-banner__actions">
                @if (validation.optimizationRun; as optimization) {
                  <span class="validation-chip">
                    Training window: {{ optimization.startDate }} to {{ optimization.endDate }}
                  </span>
                  <span class="validation-chip">
                    Basket: {{ optimization.symbols.length }} symbols
                  </span>
                  @if (optimization.bestMetrics['sharpe_ratio']; as sharpe) {
                    <span class="validation-chip">Best Sharpe: {{ sharpe | number:'1.2-2' }}</span>
                  }
                }

                @if (strategy.currentVersionId && validation.state === 'candidate_ready') {
                  <button
                    type="button"
                    class="app-button"
                    (click)="promoteCandidate(strategy.id, strategy.currentVersionId)"
                  >
                    Promote Candidate
                  </button>
                }

                @if (validation.state === 'candidate_promoted') {
                  <button
                    type="button"
                    class="app-button--ghost"
                    (click)="clearPromotedCandidate(strategy.id)"
                  >
                    Clear Candidate
                  </button>
                }

                <a routerLink="/backtests" class="app-button--ghost">Open Backtest Lab</a>
              </div>
            </div>

            <div class="validation-run-grid">
              <article class="validation-run-card" [ngClass]="runCardClass(validation.inSampleRun)">
                <div class="validation-run-card__header">
                  <div>
                    <p class="validation-run-card__eyebrow">Step 1</p>
                    <h3>In-Sample Reproduction</h3>
                  </div>
                  <span class="run-status" [ngClass]="runStatusClass(validation.inSampleRun)">
                    {{ runStatusLabel(validation.inSampleRun, 'Reproduce') }}
                  </span>
                </div>

                @if (validation.inSampleRun; as run) {
                  <div class="validation-run-card__meta">
                    <span class="validation-chip">{{ run.classification.label }}</span>
                    <span class="validation-chip">{{ runWindowLabel(run) }}</span>
                    <span class="validation-chip">{{ runSymbolCount(run) }} symbols</span>
                  </div>
                  <div class="validation-metrics">
                    <div class="validation-metric">
                      <span>Sharpe</span>
                      <strong>{{ run.result.metrics.sharpeRatio | number:'1.2-2' }}</strong>
                    </div>
                    <div class="validation-metric">
                      <span>Return</span>
                      <strong [class.positive]="run.result.metrics.totalReturnPct > 0" [class.negative]="run.result.metrics.totalReturnPct < 0">
                        {{ run.result.metrics.totalReturnPct | number:'1.1-1' }}%
                      </strong>
                    </div>
                    <div class="validation-metric">
                      <span>Trades</span>
                      <strong>{{ run.result.metrics.totalTrades }}</strong>
                    </div>
                    <div class="validation-metric">
                      <span>Drawdown</span>
                      <strong>{{ run.result.metrics.maxDrawdownPct | number:'1.1-1' }}%</strong>
                    </div>
                  </div>
                } @else {
                  <div class="validation-empty">
                    Run the current version on the same optimized window and basket first. This is the reproduction check that tells us whether the saved version really matches the optimization.
                  </div>
                }
              </article>

              <article class="validation-run-card" [ngClass]="runCardClass(validation.outOfSampleRun)">
                <div class="validation-run-card__header">
                  <div>
                    <p class="validation-run-card__eyebrow">Step 2</p>
                    <h3>Out-of-Sample Holdout</h3>
                  </div>
                  <span class="run-status" [ngClass]="runStatusClass(validation.outOfSampleRun)">
                    {{ runStatusLabel(validation.outOfSampleRun, 'Holdout') }}
                  </span>
                </div>

                @if (validation.outOfSampleRun; as run) {
                  <div class="validation-run-card__meta">
                    <span class="validation-chip">{{ run.classification.label }}</span>
                    <span class="validation-chip">{{ runWindowLabel(run) }}</span>
                    <span class="validation-chip">{{ runSymbolCount(run) }} symbols</span>
                  </div>
                  <div class="validation-metrics">
                    <div class="validation-metric">
                      <span>Sharpe</span>
                      <strong>{{ run.result.metrics.sharpeRatio | number:'1.2-2' }}</strong>
                    </div>
                    <div class="validation-metric">
                      <span>Return</span>
                      <strong [class.positive]="run.result.metrics.totalReturnPct > 0" [class.negative]="run.result.metrics.totalReturnPct < 0">
                        {{ run.result.metrics.totalReturnPct | number:'1.1-1' }}%
                      </strong>
                    </div>
                    <div class="validation-metric">
                      <span>Trades</span>
                      <strong>{{ run.result.metrics.totalTrades }}</strong>
                    </div>
                    <div class="validation-metric">
                      <span>Drawdown</span>
                      <strong>{{ run.result.metrics.maxDrawdownPct | number:'1.1-1' }}%</strong>
                    </div>
                  </div>
                } @else {
                  <div class="validation-empty">
                    Once the version reproduces in-sample, backtest it on a fresh non-overlapping window. That holdout run is what tells us whether the signal generalizes.
                  </div>
                }
              </article>
            </div>

            @if (validation.state === 'candidate_promoted') {
              <div class="promotion-note">
                Candidate promotion is currently stored locally in your browser. Backend persistence can be added once you want this state shared across sessions and users.
              </div>
            }
          </section>
        }

        @if (momentumDeploymentDesk$ | async; as momentumDesk) {
          <section class="deployment-panel">
            <div class="deployment-panel__header">
              <div>
                <p class="deployment-panel__eyebrow">Paper Trade Desk</p>
                <h2 class="deployment-panel__title">Momentum Live Readiness</h2>
                <p class="deployment-panel__copy">
                  Keep the candidate version frozen, monitor the next rebalance window, and stage the guardrails you want in place before real capital goes on.
                </p>
              </div>
              <div class="deployment-panel__actions">
                <span class="header-chip">{{ momentumModeLabel(momentumDesk.preferences.mode) }}</span>
                @if (momentumDesk.canPaperTrade) {
                  <span class="header-chip deployment-chip--positive">Candidate cleared for paper tracking</span>
                } @else {
                  <span class="header-chip header-chip--warning">Finish validation before paper deployment</span>
                }
              </div>
            </div>

            <div class="deployment-summary-grid">
              <article class="deployment-metric-card">
                <span>Next rebalance window</span>
                <strong>{{ momentumDesk.nextRebalanceWindow }}</strong>
                <small>{{ momentumDesk.rebalanceCadence }}</small>
              </article>
              <article class="deployment-metric-card">
                <span>Target holdings</span>
                <strong>{{ momentumDesk.estimatedHoldings }}</strong>
                <small>{{ momentumDesk.universeSymbols.length }} configured symbols</small>
              </article>
              <article class="deployment-metric-card">
                <span>Slot weight cap</span>
                <strong>{{ momentumDesk.perPositionCapPct | number:'1.1-1' }}%</strong>
                <small>{{ momentumDesk.sizingMethod | titlecase }} sizing</small>
              </article>
              <article class="deployment-metric-card">
                <span>Target gross deployment</span>
                <strong>{{ momentumDesk.grossTargetExposurePct | number:'1.1-1' }}%</strong>
                <small>Based on current max positions + sizing cap</small>
              </article>
              <article class="deployment-metric-card">
                <span>Holdout Sharpe</span>
                <strong>{{ momentumDesk.holdoutSharpe != null ? (momentumDesk.holdoutSharpe | number:'1.2-2') : '—' }}</strong>
                <small>Latest clean out-of-sample run</small>
              </article>
              <article class="deployment-metric-card">
                <span>Holdout drawdown</span>
                <strong [class.deployment-negative]="(momentumDesk.holdoutDrawdownPct ?? 0) > 20">
                  {{ momentumDesk.holdoutDrawdownPct != null ? ((momentumDesk.holdoutDrawdownPct | number:'1.1-1') + '%') : '—' }}
                </strong>
                <small>Use this to size paper capital expectations</small>
              </article>
              <article class="deployment-metric-card">
                <span>Session status</span>
                <strong>
                  {{ momentumDesk.liveSnapshot ? (momentumDesk.liveSnapshot.sessionStatus | titlecase) : 'Not started' }}
                </strong>
                <small>
                  @if (momentumDesk.liveSnapshot; as live) {
                    {{ (live.paperTrading ? 'Paper' : 'Live') + ' ' + (live.brokerLabel ?? 'broker') }}
                  } @else {
                    Start a broker session to stream runtime state here
                  }
                </small>
              </article>
              <article class="deployment-metric-card">
                <span>Live gross exposure</span>
                <strong>
                  @if (momentumDesk.liveSnapshot; as live) {
                    {{ live.grossExposurePct | number:'1.1-1' }}%
                  } @else {
                    —
                  }
                </strong>
                <small>
                  @if (momentumDesk.liveSnapshot; as live) {
                    {{ live.openPositionCount }} holdings · {{ live.openOrderCount }} open orders
                  } @else {
                    No live holdings yet
                  }
                </small>
              </article>
            </div>

            <div class="deployment-grid">
              <article class="deployment-card">
                <div class="deployment-card__header">
                  <div>
                    <p class="deployment-card__eyebrow">Playbook</p>
                    <h3>Target Book Model</h3>
                  </div>
                  <span class="validation-chip">{{ momentumDesk.dataGranularity }}</span>
                </div>
                <div class="deployment-kv">
                  <div><span>Lookback</span><strong>{{ momentumDesk.lookbackMonths }} months</strong></div>
                  <div><span>Skip recent</span><strong>{{ momentumDesk.skipRecentMonths }} months</strong></div>
                  <div><span>Top quantile</span><strong>{{ momentumDesk.topQuantile | number:'1.2-2' }}</strong></div>
                  <div><span>Min ranked symbols</span><strong>{{ momentumDesk.minUniverseSize }}</strong></div>
                  <div><span>Max open positions</span><strong>{{ momentumDesk.maxOpenPositions }}</strong></div>
                  <div><span>Per-position account cap</span><strong>{{ momentumDesk.maxPositionPercentOfAccount | number:'1.1-1' }}%</strong></div>
                </div>
                <p class="deployment-note">
                  This strategy rotates monthly into the leaders. There is no separate profit-target workflow, so the operational job is making sure the rebalance can happen cleanly and with the right book size.
                </p>
              </article>

              <article class="deployment-card">
                <div class="deployment-card__header">
                  <div>
                    <p class="deployment-card__eyebrow">Universe</p>
                    <h3>Configured Basket</h3>
                  </div>
                  <span class="validation-chip">{{ momentumDesk.universeSymbols.length }} symbols</span>
                </div>
                <div class="symbol-chip-grid">
                  @for (symbol of momentumDesk.universeSymbols; track symbol) {
                    <span class="symbol-chip">{{ symbol }}</span>
                  }
                </div>
                <p class="deployment-note">
                  Live trading will only rank and rotate across this configured basket. Expanding beyond it is a separate dynamic-universe project, not something the current strategy does automatically.
                </p>
              </article>

              <article class="deployment-card">
                <div class="deployment-card__header">
                  <div>
                    <p class="deployment-card__eyebrow">Broker Runtime</p>
                    <h3>Live Snapshot & Drift</h3>
                  </div>
                  @if (momentumDesk.liveSnapshot; as live) {
                    <span class="validation-chip">{{ live.sessionStatus | titlecase }}</span>
                  } @else {
                    <span class="validation-chip">No session</span>
                  }
                </div>

                @if (momentumDesk.liveSnapshot; as live) {
                  <div class="deployment-kv deployment-kv--compact">
                    <div><span>Account equity</span><strong>{{ live.equity != null ? (live.equity | currency:'USD':'symbol':'1.0-0') : '—' }}</strong></div>
                    <div><span>Cash</span><strong>{{ live.cash != null ? (live.cash | currency:'USD':'symbol':'1.0-0') : '—' }}</strong></div>
                    <div><span>Open holdings</span><strong>{{ live.openPositionCount }}</strong></div>
                    <div><span>Open orders</span><strong>{{ live.openOrderCount }}</strong></div>
                    <div><span>Gross exposure</span><strong>{{ live.grossExposurePct | number:'1.1-1' }}%</strong></div>
                    <div><span>Net exposure</span><strong>{{ live.netExposurePct | number:'1.1-1' }}%</strong></div>
                  </div>
                  <p class="deployment-note">
                    {{ live.sessionMode | titlecase }} session
                    @if (live.brokerLabel || live.brokerAccountId) {
                      · {{ live.brokerLabel ?? 'Broker' }} {{ live.brokerAccountId ?? '' }}
                    }
                    @if (live.startedAt) {
                      · Started {{ live.startedAt | date:'medium' }}
                    }
                  </p>
                  @if (!live.strategyVersionMatchesCurrent) {
                    <p class="deployment-note deployment-note--subtle">
                      This runtime session is still attached to a different strategy version than the current candidate, so treat the live holdings as stale until the session is restarted on the latest version.
                    </p>
                  }
                  @if (live.heldSymbols.length > 0) {
                    <div class="rotation-block">
                      <span class="rotation-label">Current live holdings</span>
                      <div class="symbol-chip-grid">
                        @for (symbol of live.heldSymbols; track symbol) {
                          <span class="symbol-chip">{{ symbol }}</span>
                        }
                      </div>
                    </div>
                  }
                  @if (live.openOrders.length > 0) {
                    <div class="rotation-block">
                      <span class="rotation-label">Open routed orders</span>
                      <div class="symbol-chip-grid">
                        @for (order of live.openOrders; track order.label) {
                          <span
                            class="symbol-chip"
                            [class.symbol-chip--positive]="order.tone === 'positive'"
                            [class.symbol-chip--negative]="order.tone === 'negative'"
                          >
                            {{ order.label }}
                          </span>
                        }
                      </div>
                    </div>
                  }
                  @if (live.offUniverseSymbols.length > 0) {
                    <div class="rotation-block">
                      <span class="rotation-label">Off-universe live holdings</span>
                      <div class="symbol-chip-grid">
                        @for (symbol of live.offUniverseSymbols; track symbol) {
                          <span class="symbol-chip symbol-chip--negative">{{ symbol }}</span>
                        }
                      </div>
                    </div>
                  }
                  @if (momentumDesk.rotationSnapshot && live.alignedValidatedSymbols.length > 0) {
                    <div class="rotation-block">
                      <span class="rotation-label">Aligned with latest validated book</span>
                      <div class="symbol-chip-grid">
                        @for (symbol of live.alignedValidatedSymbols; track symbol) {
                          <span class="symbol-chip symbol-chip--positive">{{ symbol }}</span>
                        }
                      </div>
                    </div>
                  }
                  @if (momentumDesk.rotationSnapshot && live.missingValidatedSymbols.length > 0) {
                    <div class="rotation-block">
                      <span class="rotation-label">Missing vs validated book</span>
                      <div class="symbol-chip-grid">
                        @for (symbol of live.missingValidatedSymbols; track symbol) {
                          <span class="symbol-chip symbol-chip--negative">{{ symbol }}</span>
                        }
                      </div>
                    </div>
                  }
                  @if (momentumDesk.rotationSnapshot && live.extraLiveSymbols.length > 0) {
                    <div class="rotation-block">
                      <span class="rotation-label">Extra live holdings vs validated book</span>
                      <div class="symbol-chip-grid">
                        @for (symbol of live.extraLiveSymbols; track symbol) {
                          <span class="symbol-chip symbol-chip--warning">{{ symbol }}</span>
                        }
                      </div>
                    </div>
                  }
                  @if (live.brokerError) {
                    <p class="deployment-note">
                      Broker snapshot degraded: {{ live.brokerError }}
                    </p>
                  }
                } @else {
                  <p class="deployment-note">
                    No paper session is active yet. Once you start paper tracking, this card will show current broker holdings, open routed orders, and drift against the validated rotation snapshot.
                  </p>
                }
              </article>

              <app-chart-card
                title="Paper Equity Ledger"
                [subtitle]="momentumLiveHistorySubtitle(momentumDesk)"
                type="line"
                [data]="momentumEquityHistoryChart(momentumDesk)"
                [options]="momentumHistoryChartOptions"
                height="16rem"
              ></app-chart-card>

              <article class="deployment-card">
                <div class="deployment-card__header">
                  <div>
                    <p class="deployment-card__eyebrow">Execution Ledger</p>
                    <h3>Recent Fills</h3>
                  </div>
                  @if (momentumDesk.liveHistory?.lastFillAt) {
                    <span class="validation-chip">
                      {{ momentumDesk.liveHistory?.lastFillAt | date:'short' }}
                    </span>
                  } @else {
                    <span class="validation-chip">Awaiting fills</span>
                  }
                </div>

                @if (momentumDesk.liveHistory; as history) {
                  <div class="deployment-kv deployment-kv--compact">
                    <div><span>Snapshots</span><strong>{{ history.snapshotCount }}</strong></div>
                    <div><span>Latest equity</span><strong>{{ history.latestEquity != null ? (history.latestEquity | currency:'USD':'symbol':'1.0-0') : '—' }}</strong></div>
                    <div><span>Ledger P&L</span><strong>{{ history.equityChangePct != null ? ((history.equityChangePct | number:'1.1-1') + '%') : '—' }}</strong></div>
                    <div><span>Max drawdown</span><strong>{{ history.maxDrawdownPct != null ? ((history.maxDrawdownPct | number:'1.1-1') + '%') : '—' }}</strong></div>
                  </div>
                  @if (history.recentFills.length > 0) {
                    <div class="ledger-fill-list">
                      @for (fill of history.recentFills; track fill.id) {
                        <div class="ledger-fill-row">
                          <div>
                            <strong>{{ fill.side }} {{ fill.symbol }}</strong>
                            <span>{{ formatLedgerTimestamp(fill.filledAt) }} · {{ fill.liquidityType }}</span>
                          </div>
                          <div class="ledger-fill-row__values">
                            <strong>{{ fill.quantity | number:'1.0-4' }} @ {{ fill.price | currency:'USD':'symbol':'1.2-4' }}</strong>
                            <span>{{ fill.notional | currency:'USD':'symbol':'1.0-0' }}</span>
                          </div>
                        </div>
                      }
                    </div>
                  } @else {
                    <p class="deployment-note">
                      No fills have been observed for the current paper session yet. Once orders start executing, this ledger will show actual fills instead of just routed-order intent.
                    </p>
                  }
                } @else {
                  <p class="deployment-note">
                    The paper session ledger has not started yet. Once snapshots and fills are persisted, this card will show real execution history instead of only the current order book.
                  </p>
                }
              </article>

              <article class="deployment-card">
                <div class="deployment-card__header">
                  <div>
                    <p class="deployment-card__eyebrow">Target Vs Validated</p>
                    <h3>Latest Rotation Snapshot</h3>
                  </div>
                  @if (momentumDesk.rotationSnapshot) {
                    <span class="validation-chip">{{ momentumDesk.rotationSnapshot.sourceLabel }}</span>
                  }
                </div>

                @if (momentumDesk.rotationSnapshot; as rotation) {
                  <div class="deployment-kv deployment-kv--compact">
                    <div><span>Target leaders</span><strong>{{ momentumDesk.estimatedHoldings }}</strong></div>
                    <div><span>Last entries</span><strong>{{ rotation.latestEntries.length }}</strong></div>
                    <div><span>Open at run end</span><strong>{{ rotation.openSymbols.length }}</strong></div>
                    <div><span>Total trades</span><strong>{{ rotation.totalTrades }}</strong></div>
                  </div>
                  <p class="deployment-note">
                    {{ rotation.sourceWindow }} {{ rotation.benchmarkSymbol ? '· Benchmark ' + rotation.benchmarkSymbol : '' }}
                  </p>
                  @if (rotation.latestEntryDate) {
                    <div class="rotation-block">
                      <span class="rotation-label">Latest entries · {{ rotation.latestEntryDate }}</span>
                      <div class="symbol-chip-grid">
                        @for (symbol of rotation.latestEntries; track symbol) {
                          <span class="symbol-chip symbol-chip--positive">{{ symbol }}</span>
                        }
                      </div>
                    </div>
                  }
                  @if (rotation.latestExitDate && rotation.latestExits.length > 0) {
                    <div class="rotation-block">
                      <span class="rotation-label">Latest rebalance exits · {{ rotation.latestExitDate }}</span>
                      <div class="symbol-chip-grid">
                        @for (symbol of rotation.latestExits; track symbol) {
                          <span class="symbol-chip symbol-chip--negative">{{ symbol }}</span>
                        }
                      </div>
                    </div>
                  }
                  @if (rotation.openSymbols.length > 0) {
                    <div class="rotation-block">
                      <span class="rotation-label">Open holdings at run end</span>
                      <div class="symbol-chip-grid">
                        @for (symbol of rotation.openSymbols; track symbol) {
                          <span class="symbol-chip">{{ symbol }}</span>
                        }
                      </div>
                    </div>
                  } @else {
                    <p class="deployment-note">
                      The validated run did not leave open holdings at the end of the simulation window, so this panel is showing the latest completed rotation instead of a live-position mirror.
                    </p>
                  }
                } @else {
                  <p class="deployment-note">
                    No validated trade history is available yet for a rotation snapshot. Once a reproduction or holdout run finishes, this card will summarize the latest rebalance activity.
                  </p>
                }
                <p class="deployment-note deployment-note--subtle">
                  This is the benchmark book used to interpret live drift. It remains useful even after a paper session starts because it shows what the validated strategy rotation actually looked like.
                </p>
              </article>

              <article class="deployment-card">
                <div class="deployment-card__header">
                  <div>
                    <p class="deployment-card__eyebrow">Rebalance Preview</p>
                    <h3>Next Rotation Plan</h3>
                  </div>
                  @if (momentumDesk.rebalancePlan; as stagedPlan) {
                    <span class="validation-chip">
                      {{ rebalancePlanStatusLabel(stagedPlan.status) }}
                    </span>
                  } @else if (momentumDesk.rebalancePreview?.snapshotTimestamp) {
                    <span class="validation-chip">
                      {{ momentumDesk.rebalancePreview?.snapshotTimestamp | date:'mediumDate' }}
                    </span>
                  } @else {
                    <span class="validation-chip">Awaiting snapshot</span>
                  }
                </div>

                <div class="deployment-action-row">
                  @if (effectiveRebalancePlanStatus(momentumDesk.rebalancePlan) === 'approved') {
                    <span class="validation-chip">Plan Approved</span>
                  } @else if (effectiveRebalancePlanStatus(momentumDesk.rebalancePlan) === 'queued_for_open') {
                    <span class="validation-chip">Queued For Open</span>
                  } @else if (effectiveRebalancePlanStatus(momentumDesk.rebalancePlan) === 'staged') {
                    <span class="validation-chip">Preview Staged</span>
                  } @else {
                    <button
                      type="button"
                      class="app-button"
                      [disabled]="rebalanceActionInFlight() !== null || !momentumDesk.rebalancePreview?.paperSessionActive || momentumDesk.rebalancePreview?.suggestedOrders?.length === 0"
                      (click)="stageMomentumRebalance(strategy.id)"
                    >
                      {{ rebalanceActionInFlight() === 'stage' ? 'Staging…' : 'Stage Preview' }}
                    </button>
                  }
                  @if (effectiveRebalancePlanStatus(momentumDesk.rebalancePlan) === 'staged' && momentumDesk.rebalancePlan; as plan) {
                    <button
                      type="button"
                      class="app-button--ghost"
                      [disabled]="rebalanceActionInFlight() !== null"
                      (click)="approveMomentumRebalance(plan.id)"
                    >
                      {{ rebalanceActionInFlight() === 'approve' ? 'Approving…' : 'Approve Plan' }}
                    </button>
                    <button
                      type="button"
                      class="app-button--danger"
                      [disabled]="rebalanceActionInFlight() !== null"
                      (click)="rejectMomentumRebalance(plan.id)"
                    >
                      {{ rebalanceActionInFlight() === 'reject' ? 'Rejecting…' : 'Reject' }}
                    </button>
                  } @else if (effectiveRebalancePlanStatus(momentumDesk.rebalancePlan) === 'queued_for_open' && momentumDesk.rebalancePlan; as plan) {
                    <button
                      type="button"
                      class="app-button--danger"
                      [disabled]="rebalanceActionInFlight() !== null"
                      (click)="rejectMomentumRebalance(plan.id)"
                    >
                      {{ rebalanceActionInFlight() === 'reject' ? 'Rejecting…' : 'Reject Queue' }}
                    </button>
                  }
                </div>

                @if (rebalanceActionInFlight(); as action) {
                  <p class="deployment-note deployment-note--subtle">
                    {{ action === 'stage'
                      ? 'Staging the current rebalance preview…'
                      : action === 'approve'
                        ? 'Submitting the staged rebalance plan…'
                        : 'Rejecting the staged rebalance plan…' }}
                  </p>
                }

                @if (rebalanceWorkflowNotice(); as notice) {
                  <p
                    class="deployment-note"
                    [style.color]="notice.tone === 'positive'
                      ? 'var(--positive-300)'
                      : notice.tone === 'negative'
                        ? 'var(--negative-300)'
                        : null"
                  >
                    {{ notice.message }}
                  </p>
                }

                @if (momentumDesk.rebalancePreview?.operatorSummary; as operatorSummary) {
                  <div class="rotation-block">
                    <span class="rotation-label">
                      Operator Summary
                      @if (operatorSummary.source.startsWith('model:')) {
                        · AI-authored
                      } @else {
                        · Rules brief
                      }
                      @if (momentumDesk.rebalancePreview?.autoStageEnabled) {
                        · Auto-stage on
                      }
                    </span>
                    <p
                      class="deployment-note"
                      [style.color]="operatorSummary.tone === 'positive'
                        ? 'var(--positive-300)'
                        : operatorSummary.tone === 'negative'
                          ? 'var(--negative-300)'
                          : null"
                    >
                      <strong>{{ operatorSummary.headline }}</strong>
                      {{ ' ' + operatorSummary.summary }}
                    </p>
                    @if (operatorSummary.bullets.length > 0) {
                      <div class="symbol-chip-grid">
                        @for (bullet of operatorSummary.bullets; track bullet) {
                          <span class="symbol-chip">{{ bullet }}</span>
                        }
                      </div>
                    }
                  </div>
                }

                @if (momentumDesk.rebalancePreview?.newsReview; as newsReview) {
                  <div class="rotation-block">
                    <span class="rotation-label">
                      News Review
                      @if (newsReview.status === 'pause') {
                        · Pause Suggested
                      } @else if (newsReview.status === 'review') {
                        · Review Suggested
                      } @else {
                        · Clear
                      }
                    </span>
                    <p
                      class="deployment-note"
                      [style.color]="newsReview.status === 'pause'
                        ? 'var(--negative-300)'
                        : newsReview.status === 'review'
                          ? 'var(--warning-500)'
                          : null"
                    >
                      <strong>{{ newsReview.headline }}</strong>
                      {{ ' ' + newsReview.summary }}
                    </p>
                    @if (newsReview.items.length > 0) {
                      <div class="symbol-chip-grid">
                        @for (item of newsReview.items; track item.headline + '-' + item.publishedAt) {
                          <span
                            class="symbol-chip"
                            [class.symbol-chip--negative]="item.reviewAction === 'pause'"
                            [class.symbol-chip--warning]="item.reviewAction === 'review'"
                            [class.symbol-chip--positive]="item.reviewAction === 'monitor'"
                          >
                            {{ item.reviewAction | uppercase }} · {{ item.symbols.join(', ') || 'Basket' }} · {{ item.impactType }} · {{ item.sentimentLabel }}
                          </span>
                        }
                      </div>
                    }
                  </div>
                }

                @if (momentumDesk.rebalancePlan; as stagedPlan) {
                  <div class="deployment-kv deployment-kv--compact">
                    <div><span>Staged items</span><strong>{{ stagedPlan.items.length }}</strong></div>
                    <div><span>Plan status</span><strong>{{ rebalancePlanStatusLabel(stagedPlan.status) }}</strong></div>
                    <div><span>Staged at</span><strong>{{ stagedPlan.stagedAt ? (stagedPlan.stagedAt | date:'short') : '—' }}</strong></div>
                    <div><span>Approval</span><strong>{{ stagedPlan.approvedAt ? (stagedPlan.approvedAt | date:'short') : 'Pending' }}</strong></div>
                    <div><span>Queued at</span><strong>{{ stagedPlan.queuedAt ? (stagedPlan.queuedAt | date:'short') : '—' }}</strong></div>
                    <div><span>Next release</span><strong>{{ stagedPlan.queuedForReleaseAt ? (stagedPlan.queuedForReleaseAt | date:'short') : '—' }}</strong></div>
                    <div><span>Released at</span><strong>{{ stagedPlan.releasedAt ? (stagedPlan.releasedAt | date:'short') : '—' }}</strong></div>
                  </div>
                  @if (stagedPlan.approvalError) {
                    <p class="deployment-note deployment-note--negative">
                      Approval failed: {{ stagedPlan.approvalError }}
                    </p>
                  }
                  @if (stagedPlan.releaseError) {
                    <p class="deployment-note deployment-note--negative">
                      Release issue: {{ stagedPlan.releaseError }}
                    </p>
                  }
                  @if (stagedPlan.rejectionReason) {
                    <p class="deployment-note deployment-note--subtle">
                      Rejection reason: {{ stagedPlan.rejectionReason }}
                    </p>
                  }
                  @if (stagedPlan.items.length > 0) {
                    <div class="rotation-block">
                      <span class="rotation-label">Staged line items</span>
                      <div class="symbol-chip-grid">
                        @for (item of stagedPlan.items; track item.id) {
                          <span
                            class="symbol-chip"
                            [class.symbol-chip--positive]="item.side === 'buy' && item.status !== 'rejected'"
                            [class.symbol-chip--negative]="item.side === 'sell' || item.status === 'rejected'"
                            [class.symbol-chip--warning]="item.status === 'submitted'"
                          >
                            {{ item.status | uppercase }} · {{ item.side | uppercase }} {{ item.symbol }} · {{ item.quantity | number:'1.0-4' }}
                          </span>
                        }
                      </div>
                    </div>
                  }
                }

                @if (momentumDesk.rebalancePreview; as preview) {
                  <div class="deployment-kv deployment-kv--compact">
                    <div><span>Ranked universe</span><strong>{{ preview.rankedUniverseSize }}</strong></div>
                    <div><span>Target leaders</span><strong>{{ preview.selectedCount }}</strong></div>
                    <div><span>Target slot weight</span><strong>{{ preview.targetPositionPct | number:'1.1-1' }}%</strong></div>
                    <div><span>Suggested orders</span><strong>{{ preview.suggestedOrders.length }}</strong></div>
                  </div>
                  @if (preview.targets.length > 0) {
                    <div class="rotation-block">
                      <span class="rotation-label">Target leaders</span>
                      <div class="deployment-kv deployment-kv--compact">
                        @for (target of preview.targets; track target.symbol) {
                          <div>
                            <span>{{ target.symbol }} · Rank {{ target.rank }} · Score {{ target.momentumScore | number:'1.2-2' }}</span>
                            <strong>
                              @if (target.targetQuantity != null) {
                                {{ target.targetQuantity | number:'1.0-4' }} sh · {{ target.targetWeightPct | number:'1.1-1' }}%
                              } @else {
                                {{ target.targetWeightPct | number:'1.1-1' }}% target weight
                              }
                            </strong>
                          </div>
                        }
                      </div>
                    </div>
                  }
                  @if (preview.suggestedOrders.length > 0) {
                    <div class="rotation-block">
                      <span class="rotation-label">Suggested rebalance orders</span>
                      <div class="symbol-chip-grid">
                        @for (order of preview.suggestedOrders; track order.symbol + '-' + order.side) {
                          <span
                            class="symbol-chip"
                            [class.symbol-chip--positive]="order.side === 'buy'"
                            [class.symbol-chip--negative]="order.side === 'sell'"
                          >
                            {{ order.side | uppercase }} {{ order.symbol }} · {{ order.quantity | number:'1.0-4' }}
                          </span>
                        }
                      </div>
                    </div>
                  } @else {
                    <p class="deployment-note">
                      No rebalance deltas are currently suggested. That usually means the live book already matches the preview targets, there is no paper session attached, or the latest complete snapshot could not build a tradeable target set.
                    </p>
                  }
                  @if (preview.missingSymbols.length > 0) {
                    <p class="deployment-note deployment-note--subtle">
                      Missing from the latest preview snapshot: {{ preview.missingSymbols.join(', ') }}
                    </p>
                  }
                } @else {
                  <p class="deployment-note">
                    Rebalance preview is not available yet. The desk will populate this once the backend can build a complete current momentum snapshot for the configured basket.
                  </p>
                }
              </article>

              <article class="deployment-card">
                <div class="deployment-card__header">
                  <div>
                    <p class="deployment-card__eyebrow">Operator Journal</p>
                    <h3>Rebalance Review Log</h3>
                  </div>
                  <span class="validation-chip">
                    {{ momentumDesk.operatorJournal.length }} entries
                  </span>
                </div>

                @if (momentumDesk.operatorJournal.length > 0) {
                  <div class="rotation-block">
                    <div class="deployment-kv deployment-kv--compact">
                      @for (entry of momentumDesk.operatorJournal; track entry.id) {
                        <div>
                          <span>
                            {{ entry.headline }}
                            @if (entry.occurredAt) {
                              · {{ entry.occurredAt | date:'short' }}
                            }
                          </span>
                          <strong>{{ entry.summary }}</strong>
                        </div>
                      }
                    </div>
                  </div>
                } @else {
                  <p class="deployment-note">
                    Journal entries will appear here as plans are staged, queued, released, approved, rejected, or blocked.
                  </p>
                }
              </article>

              <article class="deployment-card">
                <div class="deployment-card__header">
                  <div>
                    <p class="deployment-card__eyebrow">Guardrails</p>
                    <h3>Paper Deployment Controls</h3>
                  </div>
                  <span class="validation-chip">
                    {{ momentumDesk.guardrails.updatedAt ? 'Persisted' : 'Defaults' }}
                  </span>
                </div>

                <div class="mode-toggle">
                  @for (mode of momentumModes; track mode) {
                    <button
                      type="button"
                      class="mode-toggle__button"
                      [class.mode-toggle__button--active]="momentumDesk.preferences.mode === mode"
                      (click)="setMomentumDeskMode(strategy.id, mode)"
                    >
                      {{ momentumModeLabel(mode) }}
                    </button>
                  }
                </div>

                <div class="deployment-kv deployment-kv--compact">
                  <div><span>Current drawdown</span><strong>{{ momentumDesk.riskState.currentDrawdownPct | number:'1.1-1' }}%</strong></div>
                  <div><span>Loss from start</span><strong>{{ momentumDesk.riskState.currentLossPct | number:'1.1-1' }}%</strong></div>
                  <div><span>Approval state</span><strong>{{ momentumDesk.riskState.approvalBlocked ? 'Blocked' : 'Clear' }}</strong></div>
                  <div><span>Kill switch</span><strong>{{ momentumDesk.guardrails.killSwitchActive ? 'Active' : 'Off' }}</strong></div>
                </div>

                <div class="guardrail-grid">
                  <label class="guardrail-field">
                    <span>Catastrophe stop %</span>
                    <input
                      type="number"
                      min="1"
                      max="50"
                      step="0.5"
                      [value]="momentumDesk.guardrails.catastropheStopPct"
                      (change)="updateMomentumDeskNumber(strategy.id, 'catastropheStopPct', $event)"
                    />
                  </label>
                  <label class="guardrail-field">
                    <span>Max strategy drawdown %</span>
                    <input
                      type="number"
                      min="1"
                      max="50"
                      step="0.5"
                      [value]="momentumDesk.guardrails.maxStrategyDrawdownPct"
                      (change)="updateMomentumDeskNumber(strategy.id, 'maxStrategyDrawdownPct', $event)"
                    />
                  </label>
                </div>

                <div class="checklist">
                  <label class="checklist-item">
                    <input
                      type="checkbox"
                      [checked]="momentumDesk.guardrails.requireRebalanceConfirmation"
                      (change)="updateMomentumDeskBoolean(strategy.id, 'requireRebalanceConfirmation', $event)"
                    />
                    Require monthly rebalance confirmation before routing or queueing orders
                  </label>
                  <label class="checklist-item">
                    <input
                      type="checkbox"
                      [checked]="momentumDesk.guardrails.reviewMonthOpenDrift"
                      (change)="updateMomentumDeskBoolean(strategy.id, 'reviewMonthOpenDrift', $event)"
                    />
                    Review tracking drift at each month open
                  </label>
                  <label class="checklist-item">
                    <input
                      type="checkbox"
                      [checked]="momentumDesk.guardrails.autoStageRebalancePlans"
                      (change)="updateMomentumDeskBoolean(strategy.id, 'autoStageRebalancePlans', $event)"
                    />
                    Auto-stage clean monthly rebalance plans when a preview is available
                  </label>
                  <label class="checklist-item">
                    <input
                      type="checkbox"
                      [checked]="momentumDesk.guardrails.blockApprovalOnBrokerError"
                      (change)="updateMomentumDeskBoolean(strategy.id, 'blockApprovalOnBrokerError', $event)"
                    />
                    Block approval when the broker snapshot is degraded
                  </label>
                  <label class="checklist-item">
                    <input
                      type="checkbox"
                      [checked]="momentumDesk.guardrails.blockApprovalWithOpenOrders"
                      (change)="updateMomentumDeskBoolean(strategy.id, 'blockApprovalWithOpenOrders', $event)"
                    />
                    Block approval while routed orders are still open
                  </label>
                  <label class="checklist-item">
                    <input
                      type="checkbox"
                      [checked]="momentumDesk.guardrails.blockAfterHoursEquityRebalance"
                      (change)="updateMomentumDeskBoolean(strategy.id, 'blockAfterHoursEquityRebalance', $event)"
                    />
                    Block equity rebalance approvals outside regular U.S. market hours
                  </label>
                  <label class="checklist-item">
                    <input
                      type="checkbox"
                      [checked]="momentumDesk.guardrails.autoPauseOnBreach"
                      (change)="updateMomentumDeskBoolean(strategy.id, 'autoPauseOnBreach', $event)"
                    />
                    Auto-pause the paper session on a guardrail breach
                  </label>
                  <label class="checklist-item">
                    <input
                      type="checkbox"
                      [checked]="momentumDesk.guardrails.killSwitchActive"
                      (change)="updateMomentumDeskBoolean(strategy.id, 'killSwitchActive', $event)"
                    />
                    Manual kill switch: block any new rebalance approvals
                  </label>
                </div>

                @if (momentumDesk.riskState.blockingReasons.length > 0) {
                  <p class="deployment-note deployment-note--negative">
                    Active blocks: {{ momentumDesk.riskState.blockingReasons.join(', ') }}
                  </p>
                }

                <div class="checklist checklist--stacked">
                  @for (item of momentumChecklistItems; track item.key) {
                    <button
                      type="button"
                      class="checklist-toggle"
                      [class.checklist-toggle--done]="momentumDesk.preferences.checklist[item.key]"
                      (click)="toggleMomentumChecklistItem(strategy.id, item.key)"
                    >
                      <span>{{ momentumDesk.preferences.checklist[item.key] ? 'Done' : 'Pending' }}</span>
                      <strong>{{ item.label }}</strong>
                    </button>
                  }
                </div>

                @if (momentumDesk.cautionFlags.length > 0) {
                  <div class="deployment-alert-list">
                    @for (flag of momentumDesk.cautionFlags; track flag) {
                      <div class="deployment-alert">{{ flag }}</div>
                    }
                  </div>
                }
              </article>
            </div>
          </section>
        }

        <div class="detail-grid">
          <div class="detail-grid__form">
            <app-strategy-form [strategy]="strategy" />
          </div>
          <div class="detail-grid__recommendations">
            <app-recommendations-panel [strategyId]="strategy.id" [strategy]="strategy" />
          </div>
        </div>
      </div>
    } @else {
      <div class="page-shell">
        <div class="error-row">Strategy not found. <a routerLink="/strategies">Back</a></div>
      </div>
    }
  `,
  styles: [`
    .loading-row,
    .error-row {
      background: color-mix(in srgb, var(--surface-3) 82%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-xl);
      color: var(--text-muted);
      padding: 1.25rem;
    }

    .error-row {
      color: var(--negative-300);
    }

    .header-chip,
    .validation-chip,
    .validation-state-chip,
    .run-status {
      align-items: center;
      border: 1px solid color-mix(in srgb, currentColor 24%, transparent);
      border-radius: 999px;
      display: inline-flex;
      font-size: 0.74rem;
      font-weight: 650;
      gap: 0.35rem;
      letter-spacing: 0.03em;
      padding: 0.3rem 0.7rem;
      text-transform: uppercase;
    }

    .header-chip,
    .validation-chip {
      background: color-mix(in srgb, var(--surface-2) 72%, transparent);
      color: var(--text-soft);
    }

    .header-chip--warning {
      background: rgba(210, 153, 34, 0.12);
      color: #f3d49d;
    }

    .shelved-panel {
      background: linear-gradient(180deg, rgba(210, 153, 34, 0.08), rgba(22, 27, 34, 0.9));
      border: 1px solid rgba(210, 153, 34, 0.22);
      border-radius: var(--radius-xl);
      box-shadow: var(--shadow-soft);
      margin-bottom: 1rem;
      padding: 1.25rem 1.35rem;
    }

    .shelved-panel__eyebrow {
      color: #f3d49d;
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      margin: 0 0 0.2rem;
      text-transform: uppercase;
    }

    .shelved-panel__title {
      color: var(--text-strong);
      font-size: 1.2rem;
      margin: 0;
    }

    .shelved-panel__copy {
      color: var(--text-soft);
      line-height: 1.6;
      margin: 0.4rem 0 0;
      max-width: 52rem;
    }

    .validation-panel {
      background: linear-gradient(180deg, color-mix(in srgb, var(--surface-2) 94%, transparent), color-mix(in srgb, var(--surface-3) 88%, transparent));
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-xl);
      box-shadow: var(--shadow-soft);
      margin-bottom: 1rem;
      padding: 1.35rem;
    }

    .validation-panel__header {
      align-items: flex-start;
      display: flex;
      gap: 0.9rem;
      justify-content: space-between;
      margin-bottom: 1rem;
    }

    .validation-panel__eyebrow,
    .validation-run-card__eyebrow {
      color: var(--accent-300);
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      margin: 0 0 0.2rem;
      text-transform: uppercase;
    }

    .validation-panel__title {
      color: var(--text-strong);
      font-size: 1.25rem;
      margin: 0;
    }

    .validation-panel__copy {
      color: var(--text-soft);
      line-height: 1.6;
      margin: 0.35rem 0 0;
      max-width: 60rem;
    }

    .validation-banner {
      align-items: flex-start;
      border: 1px solid color-mix(in srgb, currentColor 18%, transparent);
      border-radius: 1rem;
      display: flex;
      gap: 1rem;
      justify-content: space-between;
      margin-bottom: 1rem;
      padding: 1rem;
    }

    .validation-banner__title {
      color: var(--text-strong);
      font-size: 1rem;
      font-weight: 700;
    }

    .validation-banner__copy {
      color: var(--text-soft);
      line-height: 1.55;
      margin-top: 0.35rem;
      max-width: 46rem;
    }

    .validation-banner__actions {
      display: flex;
      flex-wrap: wrap;
      gap: 0.55rem;
      justify-content: flex-end;
    }

    .validation-run-grid {
      display: grid;
      gap: 1rem;
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .validation-run-card {
      background: color-mix(in srgb, var(--surface-4) 72%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 1rem;
      min-width: 0;
      padding: 1rem;
    }

    .validation-run-card__header {
      align-items: flex-start;
      display: flex;
      gap: 0.9rem;
      justify-content: space-between;
    }

    .validation-run-card h3 {
      color: var(--text-strong);
      font-size: 1rem;
      margin: 0;
    }

    .validation-run-card__meta {
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
      margin-top: 0.8rem;
    }

    .validation-metrics {
      display: grid;
      gap: 0.75rem;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      margin-top: 0.9rem;
    }

    .validation-metric {
      background: color-mix(in srgb, var(--surface-2) 72%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 0.9rem;
      display: flex;
      flex-direction: column;
      gap: 0.25rem;
      padding: 0.75rem 0.85rem;
    }

    .validation-metric span {
      color: var(--text-soft);
      font-size: 0.74rem;
    }

    .validation-metric strong {
      color: var(--text-strong);
      font-size: 1rem;
    }

    .validation-empty,
    .promotion-note {
      color: var(--text-soft);
      line-height: 1.6;
      margin-top: 0.9rem;
    }

    .validation-state--no_optimization,
    .validation-state--awaiting_in_sample,
    .validation-state--awaiting_out_of_sample {
      background: rgba(123, 223, 242, 0.12);
      color: var(--accent-300);
    }

    .validation-state--in_sample_failed,
    .validation-state--holdout_failed {
      background: rgba(255, 127, 143, 0.12);
      color: var(--negative-300);
    }

    .validation-state--candidate_ready,
    .validation-state--candidate_promoted {
      background: rgba(95, 226, 161, 0.12);
      color: var(--positive-300);
    }

    .run-status--pending {
      background: rgba(123, 223, 242, 0.12);
      color: var(--accent-300);
    }

    .run-status--pass {
      background: rgba(95, 226, 161, 0.12);
      color: var(--positive-300);
    }

    .run-status--fail {
      background: rgba(255, 127, 143, 0.12);
      color: var(--negative-300);
    }

    .validation-run-card--pass {
      border-color: rgba(95, 226, 161, 0.2);
    }

    .validation-run-card--fail {
      border-color: rgba(255, 127, 143, 0.2);
    }

    .positive {
      color: var(--positive-300) !important;
    }

    .negative {
      color: var(--negative-300) !important;
    }

    .deployment-panel {
      background: linear-gradient(180deg, color-mix(in srgb, var(--surface-2) 94%, transparent), color-mix(in srgb, var(--surface-3) 88%, transparent));
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-xl);
      box-shadow: var(--shadow-soft);
      margin-bottom: 1rem;
      padding: 1.35rem;
    }

    .deployment-panel__header {
      align-items: flex-start;
      display: flex;
      gap: 1rem;
      justify-content: space-between;
      margin-bottom: 1rem;
    }

    .deployment-panel__eyebrow,
    .deployment-card__eyebrow {
      color: var(--accent-300);
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      margin: 0 0 0.2rem;
      text-transform: uppercase;
    }

    .deployment-panel__title {
      color: var(--text-strong);
      font-size: 1.25rem;
      margin: 0;
    }

    .deployment-panel__copy {
      color: var(--text-soft);
      line-height: 1.6;
      margin: 0.35rem 0 0;
      max-width: 58rem;
    }

    .deployment-panel__actions {
      display: flex;
      flex-wrap: wrap;
      gap: 0.55rem;
      justify-content: flex-end;
    }

    .deployment-chip--positive {
      background: rgba(95, 226, 161, 0.12);
      color: var(--positive-300);
    }

    .deployment-summary-grid {
      display: grid;
      gap: 0.75rem;
      grid-template-columns: repeat(auto-fit, minmax(10.5rem, 1fr));
      margin-bottom: 1rem;
    }

    .deployment-metric-card,
    .deployment-card {
      background: color-mix(in srgb, var(--surface-4) 72%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 1rem;
      min-width: 0;
      padding: 1rem;
    }

    .deployment-metric-card {
      display: flex;
      flex-direction: column;
      gap: 0.25rem;
    }

    .deployment-metric-card span {
      color: var(--text-soft);
      font-size: 0.74rem;
    }

    .deployment-metric-card strong {
      color: var(--text-strong);
      font-size: 1.1rem;
    }

    .deployment-metric-card small {
      color: var(--text-muted);
      font-size: 0.75rem;
    }

    .deployment-negative {
      color: var(--negative-300);
    }

    .deployment-grid {
      display: grid;
      gap: 1rem;
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .deployment-card__header {
      align-items: flex-start;
      display: flex;
      gap: 0.75rem;
      justify-content: space-between;
      margin-bottom: 0.85rem;
    }

    .deployment-card h3 {
      color: var(--text-strong);
      font-size: 1rem;
      margin: 0;
    }

    .deployment-kv {
      display: grid;
      gap: 0.7rem;
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .deployment-kv--compact {
      margin-bottom: 0.75rem;
    }

    .deployment-kv div {
      background: color-mix(in srgb, var(--surface-2) 70%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 0.9rem;
      display: flex;
      flex-direction: column;
      gap: 0.25rem;
      padding: 0.7rem 0.8rem;
    }

    .deployment-kv span {
      color: var(--text-soft);
      font-size: 0.74rem;
    }

    .deployment-kv strong {
      color: var(--text-strong);
      font-size: 0.98rem;
    }

    .deployment-note {
      color: var(--text-soft);
      line-height: 1.55;
      margin: 0.85rem 0 0;
    }

    .deployment-note--subtle { color: var(--text-muted); font-size: 0.82rem; margin-top: 0.75rem; }
    .symbol-chip-grid {
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
    }

    .symbol-chip {
      align-items: center;
      background: color-mix(in srgb, var(--surface-2) 72%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 999px;
      color: var(--text-main);
      display: inline-flex;
      font-size: 0.78rem;
      font-weight: 650;
      padding: 0.35rem 0.7rem;
    }

    .symbol-chip--positive {
      background: rgba(95, 226, 161, 0.12);
      color: var(--positive-300);
    }

    .symbol-chip--negative {
      background: rgba(255, 127, 143, 0.12);
      color: var(--negative-300);
    }

    .rotation-block + .rotation-block {
      margin-top: 0.8rem;
    }

    .rotation-label {
      color: var(--text-soft);
      display: block;
      font-size: 0.78rem;
      font-weight: 650;
      margin-bottom: 0.45rem;
    }

    .mode-toggle {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      margin-bottom: 0.9rem;
    }

    .mode-toggle__button {
      background: color-mix(in srgb, var(--surface-2) 68%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 999px;
      color: var(--text-main);
      cursor: pointer;
      font-size: 0.8rem;
      font-weight: 650;
      padding: 0.45rem 0.8rem;
    }

    .mode-toggle__button--active {
      background: rgba(123, 223, 242, 0.12);
      border-color: rgba(123, 223, 242, 0.28);
      color: var(--accent-300);
    }

    .guardrail-grid {
      display: grid;
      gap: 0.75rem;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      margin-bottom: 0.9rem;
    }

    .guardrail-field {
      display: flex;
      flex-direction: column;
      gap: 0.35rem;
    }

    .guardrail-field span {
      color: var(--text-soft);
      font-size: 0.78rem;
      font-weight: 600;
    }

    .guardrail-field input {
      background: color-mix(in srgb, var(--surface-2) 72%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 0.9rem;
      color: var(--text-strong);
      padding: 0.7rem 0.8rem;
      width: 100%;
    }

    .checklist {
      display: flex;
      flex-direction: column;
      gap: 0.55rem;
      margin-bottom: 0.85rem;
    }

    .checklist--stacked {
      gap: 0.6rem;
    }

    .checklist-item {
      align-items: center;
      color: var(--text-main);
      display: flex;
      gap: 0.55rem;
    }

    .checklist-toggle {
      align-items: flex-start;
      background: color-mix(in srgb, var(--surface-2) 68%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 0.95rem;
      color: var(--text-main);
      cursor: pointer;
      display: flex;
      flex-direction: column;
      gap: 0.2rem;
      padding: 0.8rem 0.9rem;
      text-align: left;
    }

    .checklist-toggle span {
      color: var(--text-soft);
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
    }

    .checklist-toggle strong {
      font-size: 0.86rem;
      font-weight: 650;
    }

    .checklist-toggle--done {
      background: rgba(95, 226, 161, 0.1);
      border-color: rgba(95, 226, 161, 0.24);
    }

    .detail-grid {
      display: grid;
      gap: 1rem;
      grid-template-columns: minmax(0, 1.2fr) minmax(0, 0.9fr);
    }

    .detail-grid__form,
    .detail-grid__recommendations {
      min-width: 0;
    }

    @media (max-width: 1200px) {
      .detail-grid,
      .validation-run-grid,
      .deployment-grid {
        grid-template-columns: 1fr;
      }

      .deployment-summary-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
    }

    @media (max-width: 900px) {
      .validation-panel__header,
      .validation-banner,
      .validation-run-card__header,
      .deployment-panel__header,
      .deployment-card__header {
        flex-direction: column;
      }

      .validation-banner__actions {
        justify-content: flex-start;
      }

      .deployment-panel__actions {
        justify-content: flex-start;
      }

      .guardrail-grid,
      .deployment-kv,
      .deployment-summary-grid {
        grid-template-columns: 1fr;
      }
    }
  `],
})
export class StrategyDetailComponent {
  private readonly store = inject(Store);
  private readonly route = inject(ActivatedRoute);
  private readonly strategyService = inject(StrategyService);
  private readonly optimizationHistoryService = inject(OptimizationHistoryService);
  private readonly backtestService = inject(BacktestService);
  private readonly portfolioService = inject(PortfolioService);
  private readonly strategyRuntimeService = inject(StrategyRuntimeService);
  private readonly promotionRefresh$ = new BehaviorSubject(0);
  private readonly candidateStorageKey = 'strategy_validation_candidates';
  readonly rebalanceWorkflowNotice = signal<RebalanceWorkflowNotice | null>(null);
  readonly rebalanceActionInFlight = signal<RebalanceWorkflowAction | null>(null);
  readonly rebalancePlanStatusOverride = signal<string | null>(null);
  private readonly momentumDeskRefresh$ = new BehaviorSubject(0);
  private readonly momentumDeskStorageKey = 'strategy_momentum_deployment';

  readonly loading$ = this.store.select(selectStrategyLoading);
  readonly momentumModes: MomentumDeskMode[] = ['research', 'paper', 'live_prep'];
  readonly momentumChecklistItems: Array<{ key: MomentumChecklistKey; label: string }> = [
    { key: 'paperBrokerReady', label: 'Paper broker/session is ready and isolated from live capital' },
    { key: 'alertsReviewed', label: 'Alerts, notifications, and manual kill procedures were reviewed' },
    { key: 'routingReviewed', label: 'Order routing and symbol mapping were checked for the full ETF basket' },
    { key: 'journalReady', label: 'Paper-trade journal is ready for monthly rebalance review' },
  ];

  readonly strategyId$ = this.route.paramMap.pipe(
    map((params) => params.get('id') ?? ''),
    distinctUntilChanged(),
    tap((id) => {
      if (!id) {
        return;
      }
      this.store.dispatch(loadStrategy({ id }));
      this.store.dispatch(loadStrategyVersions({ strategyId: id }));
    }),
    shareReplay({ bufferSize: 1, refCount: true }),
  );

  readonly strategy$ = this.strategyId$.pipe(
    switchMap((id) => {
      if (!id) {
        return of(null);
      }
      return this.strategyService.get(id).pipe(catchError(() => of(null)));
    }),
    shareReplay({ bufferSize: 1, refCount: true }),
  );

  readonly versions$ = this.strategyId$.pipe(
    switchMap((strategyId) => {
      if (!strategyId) {
        return of<StrategyVersion[]>([]);
      }
      return this.strategyService
        .listVersions(strategyId)
        .pipe(catchError(() => of<StrategyVersion[]>([])));
    }),
    shareReplay({ bufferSize: 1, refCount: true }),
  );

  readonly currentVersion$ = combineLatest([this.strategy$, this.versions$]).pipe(
    map(([strategy, versions]) => {
      if (!strategy) {
        return null;
      }
      return (
        versions.find((version) => version.id === strategy.currentVersionId) ??
        versions[0] ??
        null
      );
    }),
    shareReplay({ bufferSize: 1, refCount: true }),
  );

  readonly validationSummary$ = combineLatest([
    this.strategy$,
    this.currentVersion$,
    this.promotionRefresh$,
    timer(0, 15000),
  ]).pipe(
    switchMap(([strategy, currentVersion]) => {
      if (!strategy) {
        return of(null);
      }
      return this.loadValidationSummary(
        strategy.id,
        strategy.currentVersionId ?? currentVersion?.id ?? null,
      );
    }),
    shareReplay({ bufferSize: 1, refCount: true }),
  );

  readonly momentumDeploymentDesk$ = combineLatest([
    this.strategy$,
    this.currentVersion$,
    this.promotionRefresh$,
    this.momentumDeskRefresh$,
    timer(0, 15000),
  ]).pipe(
    switchMap(([strategy, currentVersion]) => {
      if (!strategy || strategy.type !== 'momentum') {
        return of(null);
      }
      return this.loadValidationSummary(
        strategy.id,
        strategy.currentVersionId ?? currentVersion?.id ?? null,
      ).pipe(
        switchMap((validation) => {
          const selectedRun = this.selectMomentumDeskRun(validation);
          const trades$ = selectedRun
            ? this.backtestService.getTrades(selectedRun.job.id, { limit: 500, offset: 0 }).pipe(
                catchError(() => of(null)),
              )
            : of(null);

          return forkJoin({
            runtimeStatus: this.strategyRuntimeService
              .getStrategyStatus(strategy.id)
              .pipe(catchError(() => of(null))),
            rebalancePreview: this.strategyRuntimeService
              .getRebalancePreview(strategy.id)
              .pipe(catchError(() => of(null))),
            rebalancePlan: this.strategyRuntimeService
              .getRebalancePlan(strategy.id)
              .pipe(catchError(() => of(null))),
            operatorJournal: this.strategyRuntimeService
              .getOperatorJournal(strategy.id, 8)
              .pipe(catchError(() => of([]))),
            tradesPage: trades$,
          }).pipe(
            switchMap(({ runtimeStatus, rebalancePreview, rebalancePlan, operatorJournal, tradesPage }) => {
              const sessionId = runtimeStatus?.session?.id ?? null;
              const history$ = sessionId
                ? forkJoin({
                    snapshots: this.portfolioService
                      .getSessionSnapshots(sessionId, 180)
                      .pipe(catchError(() => of<StrategyRuntimeSnapshot[]>([]))),
                    fills: this.portfolioService
                      .getSessionTrades(sessionId, 24)
                      .pipe(catchError(() => of<StrategyRuntimeFill[]>([]))),
                  })
                : of({
                    snapshots: [] as StrategyRuntimeSnapshot[],
                    fills: [] as StrategyRuntimeFill[],
                  });

              return history$.pipe(
                map(({ snapshots, fills }) => {
                  const statusOverride = this.rebalancePlanStatusOverride();
                  if (
                    statusOverride !== null
                    && rebalancePlan?.status
                    && rebalancePlan.status !== statusOverride
                  ) {
                    this.rebalancePlanStatusOverride.set(null);
                  }
                  return this.buildMomentumDeploymentDesk(
                    strategy.id,
                    currentVersion,
                    validation,
                    selectedRun,
                    tradesPage,
                    runtimeStatus,
                    rebalancePreview,
                    rebalancePlan,
                    operatorJournal,
                    snapshots,
                    fills,
                  );
                }),
              );
            }),
          );
        }),
      );
    }),
    shareReplay({ bufferSize: 1, refCount: true }),
  );

  promoteCandidate(strategyId: string, versionId: string): void {
    const records = this.readCandidatePromotions();
    records[strategyId] = {
      versionId,
      promotedAt: new Date().toISOString(),
    };
    this.writeCandidatePromotions(records);
    this.promotionRefresh$.next(this.promotionRefresh$.value + 1);
  }

  clearPromotedCandidate(strategyId: string): void {
    const records = this.readCandidatePromotions();
    delete records[strategyId];
    this.writeCandidatePromotions(records);
    this.promotionRefresh$.next(this.promotionRefresh$.value + 1);
  }

  isShelvedStrategy(type: StrategyType): boolean {
    return isShelvedStrategyType(type);
  }

  validationStateLabel(state: CandidateState): string {
    switch (state) {
      case 'candidate_promoted':
        return 'Promoted';
      case 'candidate_ready':
        return 'Candidate Ready';
      case 'holdout_failed':
        return 'Holdout Failed';
      case 'in_sample_failed':
        return 'Reproduction Failed';
      case 'awaiting_out_of_sample':
        return 'Need Holdout';
      case 'awaiting_in_sample':
        return 'Need Reproduction';
      default:
        return 'No Baseline';
    }
  }

  validationStateClass(state: CandidateState): string {
    return `validation-state--${state}`;
  }

  momentumModeLabel(mode: MomentumDeskMode): string {
    switch (mode) {
      case 'paper':
        return 'Paper Tracking';
      case 'live_prep':
        return 'Live Prep';
      default:
        return 'Research Hold';
    }
  }

  rebalancePlanStatusLabel(status: string | null | undefined): string {
    switch (status) {
      case 'staged':
        return 'Staged';
      case 'queued_for_open':
        return 'Queued For Open';
      case 'approved':
        return 'Approved';
      case 'rejected':
        return 'Rejected';
      case 'approval_failed':
        return 'Approval Failed';
      case 'superseded':
        return 'Superseded';
      default:
        return 'No plan';
    }
  }

  effectiveRebalancePlanStatus(plan: StrategyRebalancePlan | null): string | null {
    return this.rebalancePlanStatusOverride() ?? plan?.status ?? null;
  }

  runStatusLabel(run: ClassifiedBacktestRun | null, pendingLabel: string): string {
    if (!run) {
      return pendingLabel;
    }
    return run.passed ? 'Pass' : 'Needs Work';
  }

  runStatusClass(run: ClassifiedBacktestRun | null): string {
    if (!run) {
      return 'run-status--pending';
    }
    return run.passed ? 'run-status--pass' : 'run-status--fail';
  }

  runCardClass(run: ClassifiedBacktestRun | null): string {
    if (!run) {
      return '';
    }
    return run.passed ? 'validation-run-card--pass' : 'validation-run-card--fail';
  }

  runWindowLabel(run: ClassifiedBacktestRun): string {
    const setup = extractBacktestSetup(run.job);
    return setup ? `${setup.startDate} to ${setup.endDate}` : 'Unknown window';
  }

  readonly momentumHistoryChartOptions: ChartOptions<'line'> = {
    plugins: {
      legend: {
        display: false,
      },
    },
  };

  runSymbolCount(run: ClassifiedBacktestRun): number {
    return extractBacktestSetup(run.job)?.symbols.length ?? 0;
  }

  stageMomentumRebalance(strategyId: string): void {
    if (this.rebalanceActionInFlight() !== null) {
      return;
    }
    this.rebalanceActionInFlight.set('stage');
    this.rebalanceWorkflowNotice.set(null);
    this.strategyRuntimeService.stageRebalancePlan(strategyId).subscribe({
      next: (plan) => {
        this.rebalanceActionInFlight.set(null);
        this.rebalancePlanStatusOverride.set(plan?.status ?? 'staged');
        this.rebalanceWorkflowNotice.set({
          tone: 'positive',
          message: plan
            ? `Staged rebalance plan with ${plan.items.length} line item${plan.items.length === 1 ? '' : 's'}.`
            : 'Staged the current rebalance preview.',
        });
        this.momentumDeskRefresh$.next(this.momentumDeskRefresh$.value + 1);
      },
      error: (error) => {
        this.rebalanceActionInFlight.set(null);
        this.rebalanceWorkflowNotice.set({
          tone: 'negative',
          message: String(error?.error?.detail ?? 'Unable to stage the rebalance plan right now.'),
        });
      },
    });
  }

  approveMomentumRebalance(planId: string): void {
    if (this.rebalanceActionInFlight() !== null) {
      return;
    }
    this.rebalanceActionInFlight.set('approve');
    this.rebalanceWorkflowNotice.set(null);
    this.strategyRuntimeService.approveRebalancePlan(planId).subscribe({
      next: (plan) => {
        this.rebalanceActionInFlight.set(null);
        this.rebalancePlanStatusOverride.set(plan?.status ?? 'approved');
        this.rebalanceWorkflowNotice.set({
          tone: 'positive',
          message: plan
            ? plan.status === 'queued_for_open'
              ? `Approved the rebalance plan and queued it for the next market open${plan.queuedForReleaseAt ? ` (${this.formatLedgerTimestamp(plan.queuedForReleaseAt)})` : ''}.`
              : `Approved rebalance plan${plan.approvedAt ? ` at ${this.formatLedgerTimestamp(plan.approvedAt)}` : ''}.`
            : 'Approved the staged rebalance plan.',
        });
        this.momentumDeskRefresh$.next(this.momentumDeskRefresh$.value + 1);
      },
      error: (error) => {
        this.rebalanceActionInFlight.set(null);
        this.rebalanceWorkflowNotice.set({
          tone: 'negative',
          message: String(error?.error?.detail ?? 'Unable to approve the rebalance plan right now.'),
        });
      },
    });
  }

  rejectMomentumRebalance(planId: string): void {
    if (this.rebalanceActionInFlight() !== null) {
      return;
    }
    this.rebalanceActionInFlight.set('reject');
    this.rebalanceWorkflowNotice.set(null);
    this.strategyRuntimeService.rejectRebalancePlan(planId).subscribe({
      next: () => {
        this.rebalanceActionInFlight.set(null);
        this.rebalancePlanStatusOverride.set('rejected');
        this.rebalanceWorkflowNotice.set({
          tone: 'neutral',
          message: 'Rejected the staged rebalance plan.',
        });
        this.momentumDeskRefresh$.next(this.momentumDeskRefresh$.value + 1);
      },
      error: (error) => {
        this.rebalanceActionInFlight.set(null);
        this.rebalanceWorkflowNotice.set({
          tone: 'negative',
          message: String(error?.error?.detail ?? 'Unable to reject the rebalance plan right now.'),
        });
      },
    });
  }

  momentumLiveHistorySubtitle(desk: MomentumDeploymentDesk): string {
    if (!desk.liveSnapshot) {
      return 'Start a paper session to begin persisting broker snapshots and execution history.';
    }
    if (!desk.liveHistory || desk.liveHistory.snapshotCount === 0) {
      return 'The session is live, but the persisted snapshot ledger is still warming up.';
    }
    return `${desk.liveHistory.snapshotCount} persisted snapshots · Last update ${this.formatLedgerTimestamp(desk.liveHistory.lastSnapshotAt)}`;
  }

  momentumEquityHistoryChart(desk: MomentumDeploymentDesk): ChartData<'line'> {
    const snapshots = desk.liveHistory?.snapshots ?? [];
    return {
      labels: snapshots.map((snapshot) => this.formatLedgerTimestamp(snapshot.snapshotAt)),
      datasets: [
        {
          data: snapshots.map((snapshot) => snapshot.equity),
          borderColor: '#7bdff2',
          backgroundColor: 'rgba(123, 223, 242, 0.14)',
          fill: true,
          pointRadius: 0,
          pointHoverRadius: 3,
          tension: 0.25,
        },
      ],
    };
  }

  setMomentumDeskMode(strategyId: string, mode: MomentumDeskMode): void {
    this.updateMomentumDesk(strategyId, (current) => ({ ...current, mode }));
  }

  updateMomentumDeskNumber(
    strategyId: string,
    key: 'catastropheStopPct' | 'maxStrategyDrawdownPct',
    event: Event,
  ): void {
    const target = event.target as HTMLInputElement | null;
    const value = Number(target?.value ?? 0);
    if (!Number.isFinite(value)) {
      return;
    }
    const bounded = Math.max(0.5, Math.min(75, value));
    this.persistMomentumGuardrails(strategyId, (current) => ({
      ...current,
      [key]: bounded,
    }));
  }

  updateMomentumDeskBoolean(
    strategyId: string,
    key:
      | 'requireRebalanceConfirmation'
      | 'reviewMonthOpenDrift'
      | 'autoStageRebalancePlans'
      | 'blockApprovalOnBrokerError'
      | 'blockApprovalWithOpenOrders'
      | 'blockAfterHoursEquityRebalance'
      | 'autoPauseOnBreach'
      | 'killSwitchActive',
    event: Event,
  ): void {
    const target = event.target as HTMLInputElement | null;
    this.persistMomentumGuardrails(strategyId, (current) => ({
      ...current,
      [key]: Boolean(target?.checked),
    }));
  }

  toggleMomentumChecklistItem(strategyId: string, key: MomentumChecklistKey): void {
    this.updateMomentumDesk(strategyId, (current) => ({
      ...current,
      checklist: {
        ...current.checklist,
        [key]: !current.checklist[key],
      },
    }));
  }

  private persistMomentumGuardrails(
    strategyId: string,
    updater: (current: StrategyRuntimeGuardrails) => StrategyRuntimeGuardrails,
  ): void {
    this.rebalanceWorkflowNotice.set(null);
    this.strategyRuntimeService
      .getStrategyStatus(strategyId)
      .pipe(
        take(1),
        switchMap((status) =>
          this.strategyRuntimeService.updateGuardrails(
            strategyId,
            updater(status.guardrails),
          ),
        ),
      )
      .subscribe({
        next: () => {
          this.rebalanceWorkflowNotice.set({
            tone: 'positive',
            message: 'Live guardrails updated.',
          });
          this.momentumDeskRefresh$.next(this.momentumDeskRefresh$.value + 1);
        },
        error: (error) => {
          this.rebalanceWorkflowNotice.set({
            tone: 'negative',
            message: String(error?.error?.detail ?? 'Unable to update the live guardrails right now.'),
          });
        },
      });
  }

  private loadValidationSummary(
    strategyId: string,
    currentVersionId: string | null,
  ) {
    return forkJoin({
      optimizationHistory: this.optimizationHistoryService
        .listStrategyHistory(strategyId, { limit: 24 })
        .pipe(catchError(() => of([]))),
      jobs: this.backtestService
        .list({ strategy_id: strategyId, limit: 24 })
        .pipe(catchError(() => of([]))),
    }).pipe(
      switchMap(({ optimizationHistory, jobs }) => {
        const completedJobs = jobs.filter((job) => job.status === 'completed');
        if (completedJobs.length === 0) {
          return of(
            buildCandidateSummary(
              currentVersionId,
              optimizationHistory,
              [],
              this.getPromotedCandidateVersionId(strategyId),
            ),
          );
        }

        const resultRequests = completedJobs.map((job) =>
          this.backtestService.getResult(job.id).pipe(
            map((result) => ({ job, result })),
            catchError(() => of(null)),
          ),
        );

        return forkJoin(resultRequests).pipe(
          map((runs) =>
            buildCandidateSummary(
              currentVersionId,
              optimizationHistory,
              runs.filter((run): run is { job: BacktestJob; result: BacktestResult } => run !== null),
              this.getPromotedCandidateVersionId(strategyId),
            ),
          ),
        );
      }),
    );
  }

  private getPromotedCandidateVersionId(strategyId: string): string | null {
    return this.readCandidatePromotions()[strategyId]?.versionId ?? null;
  }

  private readCandidatePromotions(): Record<string, CandidatePromotionRecord> {
    if (typeof window === 'undefined') {
      return {};
    }

    try {
      const raw = window.localStorage.getItem(this.candidateStorageKey);
      return raw ? (JSON.parse(raw) as Record<string, CandidatePromotionRecord>) : {};
    } catch {
      return {};
    }
  }

  private writeCandidatePromotions(records: Record<string, CandidatePromotionRecord>): void {
    if (typeof window === 'undefined') {
      return;
    }

    window.localStorage.setItem(this.candidateStorageKey, JSON.stringify(records));
  }

  private selectMomentumDeskRun(validation: CandidateSummary | null): ClassifiedBacktestRun | null {
    if (!validation) {
      return null;
    }
    if (validation.outOfSampleRun?.passed) {
      return validation.outOfSampleRun;
    }
    if (validation.inSampleRun?.passed) {
      return validation.inSampleRun;
    }
    return validation.outOfSampleRun ?? validation.inSampleRun ?? null;
  }

  private buildMomentumDeploymentDesk(
    strategyId: string,
    strategyVersion: StrategyVersion | null,
    validation: CandidateSummary | null,
    selectedRun: ClassifiedBacktestRun | null,
    tradesPage: BacktestTradesPage | null,
    runtimeStatus: StrategyRuntimeStatus | null,
    rebalancePreview: StrategyRebalancePreview | null,
    rebalancePlan: StrategyRebalancePlan | null,
    operatorJournal: StrategyOperatorJournalEntry[],
    snapshots: StrategyRuntimeSnapshot[],
    fills: StrategyRuntimeFill[],
  ): MomentumDeploymentDesk {
    const config = (strategyVersion?.config ?? {}) as StrategyConfig & Record<string, unknown>;
    const universe = Array.isArray(config.universe?.symbols)
      ? config.universe.symbols.map((symbol) => String(symbol)).filter(Boolean)
      : [];
    const lookbackMonths = this.readNumericConfig(config, ['lookback_months', 'momentum_lookback_months'], 6);
    const skipRecentMonths = this.readNumericConfig(config, ['skip_recent_months', 'momentum_skip_recent_months'], 1);
    const topQuantile = Math.min(Math.max(this.readNumericConfig(config, ['top_quantile', 'momentum_top_quantile'], 0.35), 0.01), 1);
    const minUniverseSize = this.readNumericConfig(config, ['min_universe_size', 'momentum_min_universe_size'], 4);
    const maxOpenPositions = Math.max(1, Number(config.risk?.maxOpenPositions ?? 1));
    const maxPositionPercentOfAccount = this.readNumericConfig(
      config,
      ['position_size_pct'],
      Number(config.risk?.maxPositionPercentOfAccount ?? 10),
    );
    const estimatedHoldings = Math.min(maxOpenPositions, Math.max(1, Math.ceil(Math.max(universe.length, 1) * topQuantile)));
    const perPositionCapPct = this.resolveMomentumPerPositionCapPct(
      maxPositionPercentOfAccount,
      maxOpenPositions,
      estimatedHoldings,
      String(config.risk?.sizingMethod ?? 'equal_weight'),
    );
    const preferences = this.readMomentumDeskPreferences(strategyId);
    const guardrails = runtimeStatus?.guardrails ?? this.defaultGuardrails();
    const riskState = runtimeStatus?.riskState ?? this.defaultRiskState(guardrails);
    const rotationSnapshot = selectedRun
      ? this.buildMomentumRotationSnapshot(selectedRun, tradesPage)
      : null;
    const liveSnapshot = this.buildMomentumLiveSnapshot(
      runtimeStatus,
      rotationSnapshot,
      strategyVersion?.id ?? null,
    );
    const liveHistory = this.buildMomentumLiveHistory(snapshots, fills);
    const holdoutMetrics = validation?.outOfSampleRun?.result.metrics ?? null;
    const cautionFlags: string[] = [];

    if (validation && validation.state !== 'candidate_ready' && validation.state !== 'candidate_promoted') {
      cautionFlags.push('This version has not fully cleared the optimize → reproduce → holdout workflow yet, so paper trading should stay exploratory.');
    }
    if (holdoutMetrics && holdoutMetrics.maxDrawdownPct > 25) {
      cautionFlags.push(`Holdout drawdown reached ${holdoutMetrics.maxDrawdownPct.toFixed(1)}%, so keep paper capital conservative and review monthly risk before sizing up.`);
    }
    if (universe.length < minUniverseSize) {
      cautionFlags.push('The configured symbol basket is smaller than the minimum ranked-universe threshold, so monthly rotations can be skipped until the basket expands.');
    }
    if (!liveSnapshot) {
      cautionFlags.push('No paper session is active yet. Start a paper session to populate broker holdings, routed orders, and live drift checks here.');
    }
    if (liveSnapshot?.brokerError) {
      cautionFlags.push(`Broker snapshot degraded: ${liveSnapshot.brokerError}`);
    }
    if (riskState.approvalBlocked) {
      cautionFlags.push(`Guardrails are currently blocking rebalance approval: ${riskState.blockingReasons.join(', ')}.`);
    }
    if (riskState.drawdownBreached) {
      cautionFlags.push(`Live drawdown is ${riskState.currentDrawdownPct.toFixed(1)}%, above the configured ${riskState.maxStrategyDrawdownPct.toFixed(1)}% limit.`);
    }
    if (riskState.catastropheBreached) {
      cautionFlags.push(`Live loss from session start reached ${riskState.currentLossPct.toFixed(1)}%, above the catastrophe stop of ${riskState.catastropheStopPct.toFixed(1)}%.`);
    }
    if (liveSnapshot && !liveSnapshot.strategyVersionMatchesCurrent) {
      cautionFlags.push('The current paper session is still tied to an older strategy version. Reconcile the runtime version before trusting drift or holdings comparisons.');
    }
    if (liveSnapshot && liveSnapshot.offUniverseSymbols.length > 0) {
      cautionFlags.push(`The live book currently holds ${liveSnapshot.offUniverseSymbols.length} symbol(s) outside the configured momentum basket. Review manual trades or legacy holdings before the next rebalance.`);
    }
    if (rebalancePreview?.hasOpenOrders) {
      cautionFlags.push('Open routed orders are already working in the paper session. Reconcile those before trusting the next rebalance preview.');
    }
    if (rebalancePlan?.status === 'staged') {
      cautionFlags.push('A rebalance plan is currently staged for approval. Review the pending line items before submitting any manual orders into the same session.');
    }
    if (rebalancePlan?.status === 'queued_for_open') {
      cautionFlags.push(`A rebalance plan is queued for the next regular market open${rebalancePlan.queuedForReleaseAt ? ` (${this.formatLedgerTimestamp(rebalancePlan.queuedForReleaseAt)})` : ''}. It will release automatically once the session is open and guardrails are clear.`);
    }
    if (rebalancePlan?.status === 'approval_failed' && rebalancePlan.approvalError) {
      cautionFlags.push(`The latest rebalance approval attempt failed: ${rebalancePlan.approvalError}`);
    }
    if (rebalancePlan?.releaseError) {
      cautionFlags.push(`Queued release is waiting on clean conditions: ${rebalancePlan.releaseError}`);
    }
    if (rebalancePreview?.brokerError) {
      cautionFlags.push(`Rebalance preview could not load a clean broker snapshot: ${rebalancePreview.brokerError}`);
    }
    if (rebalancePreview?.newsReview?.status === 'pause') {
      cautionFlags.push('Recent news review is recommending a pause-and-review before the next rebalance approval.');
    } else if (rebalancePreview?.newsReview?.status === 'review') {
      cautionFlags.push('Recent news review found material headlines worth checking before the next rebalance approval.');
    }
    for (const note of rebalancePreview?.notes ?? []) {
      cautionFlags.push(note);
    }
    if (!rotationSnapshot) {
      cautionFlags.push('No validated rotation snapshot is available yet. Run a clean reproduction or holdout to get a benchmark for live drift comparisons.');
    }

    return {
      preferences,
      guardrails,
      riskState,
      validation,
      strategyVersion,
      universeSymbols: universe,
      lookbackMonths,
      skipRecentMonths,
      topQuantile,
      minUniverseSize,
      maxOpenPositions,
      maxPositionPercentOfAccount,
      sizingMethod: String(config.risk?.sizingMethod ?? 'equal_weight'),
      estimatedHoldings,
      perPositionCapPct,
      grossTargetExposurePct: perPositionCapPct * estimatedHoldings,
      nextRebalanceWindow: this.formatNextMomentumRebalanceWindow(),
      rebalanceCadence: 'Monthly, on the first complete cross-sectional snapshot of the month',
      dataGranularity: rotationSnapshot?.dataGranularity ?? String(config.dataSources?.candleInterval ?? '1d'),
      candidateState: validation?.state ?? null,
      canPaperTrade: validation?.state === 'candidate_ready' || validation?.state === 'candidate_promoted',
      cautionFlags,
      holdoutDrawdownPct: holdoutMetrics?.maxDrawdownPct ?? null,
      holdoutSharpe: holdoutMetrics?.sharpeRatio ?? null,
      liveSnapshot,
      liveHistory,
      rebalancePreview,
      rebalancePlan,
      rotationSnapshot,
      operatorJournal,
    };
  }

  private buildMomentumLiveSnapshot(
    runtimeStatus: StrategyRuntimeStatus | null,
    rotationSnapshot: MomentumRotationSnapshot | null,
    currentVersionId: string | null,
  ): MomentumLiveSnapshot | null {
    if (!runtimeStatus?.session) {
      return null;
    }

    const heldSymbols =
      runtimeStatus.metrics.heldSymbols.length > 0
        ? runtimeStatus.metrics.heldSymbols
        : this.uniqueSymbols(runtimeStatus.positions.map((position) => position.symbol));
    const validatedSymbols = rotationSnapshot?.openSymbols ?? [];
    const alignedValidatedSymbols = heldSymbols.filter((symbol) => validatedSymbols.includes(symbol));
    const missingValidatedSymbols = validatedSymbols.filter((symbol) => !heldSymbols.includes(symbol));
    const extraLiveSymbols = heldSymbols.filter((symbol) => !validatedSymbols.includes(symbol));

    return {
      sessionId: runtimeStatus.session.id,
      sessionStatus: runtimeStatus.session.status,
      sessionMode: runtimeStatus.session.mode,
      brokerLabel: runtimeStatus.session.brokerConnection?.broker ?? null,
      brokerAccountId: runtimeStatus.session.brokerConnection?.accountId ?? null,
      startedAt: runtimeStatus.session.startedAt,
      strategyVersionId: runtimeStatus.session.strategyVersionId,
      configuredVersionId: runtimeStatus.configuredVersionId,
      currentVersionId,
      strategyVersionMatchesCurrent:
        currentVersionId == null || runtimeStatus.session.strategyVersionId === currentVersionId,
      paperTrading: runtimeStatus.session.brokerConnection?.paperTrading ?? false,
      equity: runtimeStatus.account?.equity ?? null,
      cash: runtimeStatus.account?.cash ?? null,
      grossExposurePct: runtimeStatus.metrics.grossExposurePct,
      netExposurePct: runtimeStatus.metrics.netExposurePct,
      openPositionCount: runtimeStatus.metrics.openPositionCount,
      openOrderCount: runtimeStatus.metrics.openOrderCount,
      heldSymbols,
      onUniverseSymbols: runtimeStatus.metrics.onUniverseSymbols,
      offUniverseSymbols: runtimeStatus.metrics.offUniverseSymbols,
      alignedValidatedSymbols,
      missingValidatedSymbols,
      extraLiveSymbols,
      openOrders: this.buildMomentumOrderActivity(runtimeStatus.orders.open),
      recentOrders: this.buildMomentumOrderActivity(runtimeStatus.orders.recent),
      brokerError: runtimeStatus.brokerError,
    };
  }

  private buildMomentumLiveHistory(
    snapshots: StrategyRuntimeSnapshot[],
    fills: StrategyRuntimeFill[],
  ): MomentumLiveHistory | null {
    if (snapshots.length === 0 && fills.length === 0) {
      return null;
    }

    const orderedSnapshots = [...snapshots].sort((left, right) =>
      (left.snapshotAt ?? '').localeCompare(right.snapshotAt ?? ''),
    );
    const orderedFills = [...fills].sort((left, right) =>
      (right.filledAt ?? right.observedAt ?? '').localeCompare(
        left.filledAt ?? left.observedAt ?? '',
      ),
    );

    const firstSnapshot = orderedSnapshots[0] ?? null;
    const latestSnapshot = orderedSnapshots.at(-1) ?? null;
    let runningPeak = 0;
    let troughDrawdown = 0;
    for (const snapshot of orderedSnapshots) {
      runningPeak = Math.max(runningPeak, snapshot.equity);
      if (runningPeak <= 0) {
        continue;
      }
      const drawdown = ((snapshot.equity - runningPeak) / runningPeak) * 100;
      troughDrawdown = Math.min(troughDrawdown, drawdown);
    }

    return {
      snapshotCount: orderedSnapshots.length,
      latestEquity: latestSnapshot?.equity ?? null,
      equityChangePct:
        firstSnapshot && latestSnapshot && firstSnapshot.equity > 0
          ? ((latestSnapshot.equity - firstSnapshot.equity) / firstSnapshot.equity) * 100
          : null,
      maxDrawdownPct: Math.abs(troughDrawdown),
      lastSnapshotAt: latestSnapshot?.snapshotAt ?? null,
      lastFillAt: orderedFills[0]?.filledAt ?? orderedFills[0]?.observedAt ?? null,
      recentFills: orderedFills.slice(0, 8).map((fill) => ({
        id: fill.id,
        symbol: fill.symbol,
        side: String(fill.side || '').toUpperCase(),
        quantity: fill.quantity,
        price: fill.price,
        notional: fill.notional,
        filledAt: fill.filledAt,
        liquidityType: fill.liquidityType ?? 'Unknown',
      })),
      snapshots: orderedSnapshots,
    };
  }

  private buildMomentumRotationSnapshot(
    run: ClassifiedBacktestRun,
    tradesPage: BacktestTradesPage | null,
  ): MomentumRotationSnapshot | null {
    const trades = tradesPage?.trades ?? [];
    if (trades.length === 0) {
      return null;
    }

    const latestEntryDate = this.latestTradeDate(trades, 'entryTime');
    const latestExitDate = this.latestTradeDate(
      trades.filter((trade) => trade.exitReason === 'momentum_rebalance' && !!trade.exitTime),
      'exitTime',
    );

    return {
      sourceLabel: run.classification.label,
      sourceWindow: this.runWindowLabel(run),
      benchmarkSymbol: this.readStringConfig(run.job.config, ['benchmark_symbol', 'benchmarkSymbol']),
      dataGranularity: this.readStringConfig(run.job.config, ['data_granularity', 'dataGranularity']),
      latestEntryDate,
      latestExitDate,
      latestEntries: latestEntryDate ? this.uniqueSymbolsForDate(trades, 'entryTime', latestEntryDate) : [],
      latestExits: latestExitDate
        ? this.uniqueSymbolsForDate(
            trades.filter((trade) => trade.exitReason === 'momentum_rebalance'),
            'exitTime',
            latestExitDate,
          )
        : [],
      openSymbols: this.uniqueSymbols(trades.filter((trade) => !trade.exitTime).map((trade) => trade.symbol)),
      totalTrades: tradesPage?.total ?? trades.length,
    };
  }

  private latestTradeDate(
    trades: TradeRecord[],
    key: 'entryTime' | 'exitTime',
  ): string | null {
    const dates = trades
      .map((trade) => trade[key])
      .filter((value): value is string => typeof value === 'string' && value.length >= 10)
      .map((value) => value.slice(0, 10))
      .sort();
    return dates.at(-1) ?? null;
  }

  private uniqueSymbolsForDate(
    trades: TradeRecord[],
    key: 'entryTime' | 'exitTime',
    date: string,
  ): string[] {
    return this.uniqueSymbols(
      trades
        .filter((trade) => {
          const value = trade[key];
          return typeof value === 'string' && value.slice(0, 10) === date;
        })
        .map((trade) => trade.symbol),
    );
  }

  private uniqueSymbols(symbols: string[]): string[] {
    return [...new Set(symbols.map((symbol) => symbol.trim()).filter(Boolean))].sort();
  }

  formatLedgerTimestamp(value: string | null): string {
    if (!value) {
      return 'Pending';
    }
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) {
      return 'Pending';
    }
    return new Intl.DateTimeFormat('en-US', {
      month: 'short',
      day: 'numeric',
      hour: 'numeric',
      minute: '2-digit',
      timeZone: 'UTC',
    }).format(date);
  }

  private buildMomentumOrderActivity(
    orders: StrategyRuntimeOrder[],
    limit = 6,
  ): MomentumLiveOrderActivity[] {
    return orders.slice(0, limit).map((order) => ({
      label: `${String(order.side || 'order').toUpperCase()} ${order.symbol}`,
      tone:
        order.side === 'buy'
          ? 'positive'
          : order.side === 'sell'
            ? 'negative'
            : 'neutral',
    }));
  }

  private resolveMomentumPerPositionCapPct(
    configuredPct: number,
    maxOpenPositions: number,
    estimatedHoldings: number,
    sizingMethod: string,
  ): number {
    const normalizedConfigured = Math.min(Math.max(configuredPct, 0), 100);
    let cap = Math.min(normalizedConfigured, 100 / Math.max(maxOpenPositions, 1));
    if (sizingMethod === 'equal_weight' && estimatedHoldings > 0) {
      cap = Math.min(cap, 100 / estimatedHoldings);
    }
    return cap;
  }

  private formatNextMomentumRebalanceWindow(): string {
    const now = new Date();
    const nextMonth = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth() + 1, 1));
    while (nextMonth.getUTCDay() === 0 || nextMonth.getUTCDay() === 6) {
      nextMonth.setUTCDate(nextMonth.getUTCDate() + 1);
    }
    return new Intl.DateTimeFormat('en-US', {
      month: 'short',
      day: 'numeric',
      year: 'numeric',
      timeZone: 'UTC',
    }).format(nextMonth);
  }

  private readNumericConfig(
    config: Record<string, unknown>,
    keys: string[],
    fallback: number,
  ): number {
    for (const key of keys) {
      const value = config[key];
      if (value != null && Number.isFinite(Number(value))) {
        return Number(value);
      }
    }
    return fallback;
  }

  private readStringConfig(
    config: Record<string, unknown>,
    keys: string[],
  ): string | null {
    for (const key of keys) {
      const value = config[key];
      if (typeof value === 'string' && value.trim()) {
        return value.trim();
      }
    }
    return null;
  }

  private readMomentumDeskPreferences(strategyId: string): MomentumDeploymentPreferences {
    if (typeof window === 'undefined') {
      return this.defaultMomentumDeskPreferences();
    }

    try {
      const raw = window.localStorage.getItem(this.momentumDeskStorageKey);
      const records = raw
        ? (JSON.parse(raw) as Record<string, Partial<MomentumDeploymentPreferences>>)
        : {};
      const saved = records[strategyId];
      if (!saved) {
        return this.defaultMomentumDeskPreferences();
      }
      const defaults = this.defaultMomentumDeskPreferences();
      return {
        ...defaults,
        ...saved,
        checklist: {
          ...defaults.checklist,
          ...(saved.checklist ?? {}),
        },
      };
    } catch {
      return this.defaultMomentumDeskPreferences();
    }
  }

  private updateMomentumDesk(
    strategyId: string,
    updater: (current: MomentumDeploymentPreferences) => MomentumDeploymentPreferences,
  ): void {
    if (typeof window === 'undefined') {
      return;
    }

    const current = this.readMomentumDeskPreferences(strategyId);
    const next = updater(current);

    try {
      const raw = window.localStorage.getItem(this.momentumDeskStorageKey);
      const records = raw
        ? (JSON.parse(raw) as Record<string, MomentumDeploymentPreferences>)
        : {};
      records[strategyId] = next;
      window.localStorage.setItem(this.momentumDeskStorageKey, JSON.stringify(records));
      this.momentumDeskRefresh$.next(this.momentumDeskRefresh$.value + 1);
    } catch {
      // no-op if localStorage is unavailable
    }
  }

  private defaultMomentumDeskPreferences(): MomentumDeploymentPreferences {
    return {
      mode: 'research',
      catastropheStopPct: 12,
      maxStrategyDrawdownPct: 18,
      requireRebalanceConfirmation: true,
      reviewMonthOpenDrift: true,
      checklist: {
        paperBrokerReady: false,
        alertsReviewed: false,
        routingReviewed: false,
        journalReady: false,
      },
    };
  }

  private defaultGuardrails(): StrategyRuntimeGuardrails {
    return {
      id: null,
      strategyId: null,
      catastropheStopPct: 12,
      maxStrategyDrawdownPct: 18,
      blockApprovalOnBrokerError: true,
      blockApprovalWithOpenOrders: true,
      blockAfterHoursEquityRebalance: true,
      requireRebalanceConfirmation: true,
      reviewMonthOpenDrift: true,
      autoStageRebalancePlans: false,
      autoPauseOnBreach: true,
      killSwitchActive: false,
      updatedAt: null,
    };
  }

  private defaultRiskState(guardrails: StrategyRuntimeGuardrails): StrategyRuntimeRiskState {
    return {
      startEquity: 0,
      peakEquity: 0,
      currentEquity: 0,
      currentDrawdownPct: 0,
      currentLossPct: 0,
      catastropheStopPct: guardrails.catastropheStopPct,
      maxStrategyDrawdownPct: guardrails.maxStrategyDrawdownPct,
      catastropheBreached: false,
      drawdownBreached: false,
      killSwitchActive: guardrails.killSwitchActive,
      autoPauseOnBreach: guardrails.autoPauseOnBreach,
      approvalBlocked: false,
      blockingReasons: [],
    };
  }
}
