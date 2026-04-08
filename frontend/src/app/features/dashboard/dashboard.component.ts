import { CommonModule } from '@angular/common';
import {
  ChangeDetectionStrategy,
  Component,
  computed,
  effect,
  inject,
  signal,
} from '@angular/core';
import { FormsModule } from '@angular/forms';
import { Router, RouterLink } from '@angular/router';
import { toSignal } from '@angular/core/rxjs-interop';
import { Store } from '@ngrx/store';
import {
  catchError,
  combineLatest,
  forkJoin,
  map,
  of,
  shareReplay,
  switchMap,
  timer,
} from 'rxjs';
import {
  CandlestickChartComponent,
  DEFAULT_CHART_TIMEFRAMES,
} from '../market-data/candlestick-chart.component';
import { WatchlistComponent } from '../market-data/watchlist.component';
import { selectCurrentUser } from '../../store/auth/auth.selectors';
import {
  selectAllStrategies,
  selectStrategyLoading,
} from '../../store/strategy/strategy.selectors';
import { loadStrategies } from '../../store/strategy/strategy.actions';
import {
  selectAllQuotes,
  selectWatchSymbols,
} from '../../store/market-data/market-data.selectors';
import { loadBars } from '../../store/market-data/market-data.actions';
import { LiveQuote } from '../../shared/models/market-data.model';
import { MetricCardComponent } from '../../shared/ui/metric-card.component';
import {
  DataTableAction,
  DataTableColumn,
  DataTableComponent,
} from '../../shared/ui/data-table.component';
import { AppIconComponent } from '../../shared/ui/app-icon.component';
import { StatusPillComponent } from '../../shared/ui/status-pill.component';
import {
  KPI_STRIP,
} from '../../shared/demo/trading-terminal.demo';
import { loadBacktests } from '../../store/backtest/backtest.actions';
import { selectAllBacktests } from '../../store/backtest/backtest.selectors';
import { AiRecommendationService } from '../../core/services/ai-recommendation.service';
import { AIRecommendation } from '../../shared/models/ai-recommendation.model';
import {
  PortfolioPositionRow,
  PortfolioSummary,
} from '../../shared/models/portfolio.model';
import { Strategy } from '../../shared/models/strategy.model';
import { StrategyRebalancePreview } from '../../shared/models/strategy-rebalance-preview.model';
import {
  StrategyRuntimeOrder,
  StrategyRuntimeStatus,
} from '../../shared/models/strategy-runtime.model';
import { PortfolioService } from '../../core/services/portfolio.service';
import { StrategyRuntimeService } from '../../core/services/strategy-runtime.service';

type DeskView = 'positions' | 'orders' | 'signals' | 'activity';

type DashboardPositionRow = {
  id: string;
  symbol: string;
  side: string;
  strategy: string;
  quantity: number;
  markPrice: number;
  pnlPct: number;
  status: string;
};

type DashboardOrderRow = {
  id: string;
  symbol: string;
  side: string;
  type: string;
  quantity: number;
  priceLabel: string;
  status: string;
};

type DashboardLiveDeskState = {
  summary: PortfolioSummary | null;
  positions: DashboardPositionRow[];
  orders: DashboardOrderRow[];
  signals: DashboardSignalRow[];
  alerts: DashboardAlertRow[];
};

type DashboardHeadlineMetric = {
  label: string;
  value: string;
  caption: string;
  delta: string;
  deltaTone: 'positive' | 'negative' | 'neutral';
  icon: 'portfolio' | 'report' | 'risk' | 'trade' | 'chart';
};

type DashboardSignalRow = {
  id: string;
  symbol: string;
  direction: string;
  strategy: string;
  confidence: number;
  regime: string;
  eta: string;
  status: string;
};

type DashboardAlertRow = {
  id: string;
  title: string;
  detail: string;
  severity: 'warning' | 'risk' | 'info';
  time: string;
};

@Component({
  selector: 'app-dashboard',
  standalone: true,
  imports: [
    CommonModule,
    FormsModule,
    RouterLink,
    CandlestickChartComponent,
    WatchlistComponent,
    MetricCardComponent,
    DataTableComponent,
    AppIconComponent,
    StatusPillComponent,
  ],
  template: `
    <div class="page-shell">
      <section class="page-header">
        <div>
          <p class="page-header__eyebrow">Workspace</p>
          <h1 class="page-header__title">Trading Command Center</h1>
          <p class="page-header__description">
            {{ welcomeLine() }}
            The workspace is optimized for fast scanning, rapid order staging,
            and constant visibility into positions, orders, and alerts.
          </p>
        </div>

        <div class="page-header__actions">
          <a routerLink="/backtests" class="app-button--ghost">
            <app-icon name="backtest" [size]="15"></app-icon>
            Run backtest
          </a>
          <a routerLink="/strategies" class="app-button--ghost">
            <app-icon name="strategy" [size]="15"></app-icon>
            Review strategies
          </a>
          <button type="button" class="app-button" (click)="previewOrder()">
            <app-icon name="trade" [size]="15"></app-icon>
            Stage order
          </button>
        </div>
      </section>

      <section class="metric-grid">
        @for (metric of headlineMetrics(); track metric.label) {
          <app-metric-card
            [label]="metric.label"
            [value]="metric.value"
            [caption]="metric.caption"
            [delta]="metric.delta"
            [deltaTone]="metric.deltaTone"
            [icon]="metric.icon"
          ></app-metric-card>
        }
      </section>

      <section class="content-grid dashboard-grid">
        <div class="dashboard-grid__main stack">
          <div class="dashboard-grid__chart surface-card">
            <div class="panel-head panel-head--spread">
              <div>
                <h3>{{ selectedSymbol() || 'Execution chart' }}</h3>
                <p>
                  @if (selectedQuote(); as quote) {
                    Last {{ formatQuotePrice(quote.lastPrice ?? quote.bidPrice) }}
                    · Spread {{ formatQuoteSpread(quote.spread) }}
                  } @else {
                  Select a symbol from the watchlist to load price action and staged trade context.
                }
              </p>
            </div>
              <div class="chip-row">
                <span class="chip">{{ formatTimeframeLabel(selectedTimeframe()) }} bars</span>
                <span class="chip">{{ quoteAgeLabel() }}</span>
              </div>
            </div>

            @if (selectedQuote(); as quote) {
              <div class="instrument-strip">
                <article class="instrument-stat">
                  <span>Bid</span>
                  <strong>{{ formatQuotePrice(quote.bidPrice) }}</strong>
                </article>
                <article class="instrument-stat">
                  <span>Ask</span>
                  <strong>{{ formatQuotePrice(quote.askPrice) }}</strong>
                </article>
                <article class="instrument-stat">
                  <span>Spread</span>
                  <strong>{{ formatQuoteSpread(quote.spread) }}</strong>
                </article>
                <article class="instrument-stat">
                  <span>Last update</span>
                  <strong>{{ formatQuoteTimestamp(quote.timestamp) }}</strong>
                </article>
                <div class="instrument-actions">
                  <button type="button" class="desk-action desk-action--buy" (click)="stageQuickOrder('Buy')">
                    Buy @ Ask
                  </button>
                  <button type="button" class="desk-action desk-action--sell" (click)="stageQuickOrder('Sell')">
                    Sell @ Bid
                  </button>
                </div>
              </div>
            } @else {
              <div class="instrument-strip instrument-strip--empty">
                <p>Select a live symbol to unlock quick routing, chart timeframe controls, and staged pricing shortcuts.</p>
              </div>
            }

            <app-candlestick-chart
              [symbol]="selectedSymbol()"
              [timeframe]="selectedTimeframe()"
              [timeframeOptions]="timeframeOptions"
              (timeframeChange)="changeTimeframe($event)"
            ></app-candlestick-chart>
          </div>

          <div class="desk-switch app-shell-bg">
            <div class="desk-switch__tabs">
              @for (view of deskViews; track view.id) {
                <button
                  type="button"
                  class="desk-switch__tab"
                  [class.active]="activeDeskView() === view.id"
                  (click)="setDeskView(view.id)"
                >
                  <span>{{ view.label }}</span>
                  <strong>{{ deskViewCount(view.id) }}</strong>
                </button>
              }
            </div>
            <p class="desk-switch__summary">{{ deskViewSummary() }}</p>
          </div>

          @switch (activeDeskView()) {
            @case ('positions') {
              <div class="dashboard-grid__positions">
                <app-data-table
                  title="Positions"
                  subtitle="Open exposure with fast scan P&L treatment for active traders."
                  [columns]="positionColumns"
                  [rows]="positionRows"
                  [pageSize]="4"
                  [filterKeys]="['symbol', 'strategy', 'status']"
                ></app-data-table>
              </div>
            }
            @case ('orders') {
              <div class="dashboard-grid__orders">
                <app-data-table
                  title="Working Orders"
                  subtitle="Execution queue and recent order lifecycle."
                  [columns]="orderColumns"
                  [rows]="orderRows"
                  [pageSize]="4"
                  [filterKeys]="['symbol', 'side', 'type', 'status']"
                  [rowActions]="orderActions"
                  (actionTriggered)="handleOrderAction($event)"
                ></app-data-table>
              </div>
            }
            @case ('signals') {
              <div class="dashboard-grid__signals">
                <app-data-table
                  title="Signal Queue"
                  subtitle="Confidence-ranked trade ideas ready for triage."
                  [columns]="signalColumns"
                  [rows]="signalRows"
                  [pageSize]="4"
                  [filterKeys]="['symbol', 'strategy', 'regime', 'status']"
                ></app-data-table>
              </div>
            }
            @case ('activity') {
              <div class="dashboard-grid__activity surface-card">
                <div class="section-heading">
                  <h3 class="section-heading__title">Desk Activity</h3>
                  <span class="section-heading__meta">
                    {{ recentBacktests().length }} recent backtests
                  </span>
                </div>

                <div class="activity-grid">
                  <div class="activity-card">
                    <span class="label">Active strategies</span>
                    <strong>{{ activeStrategyCount() }}</strong>
                    <small>Live or paper-enabled strategies ready to deploy.</small>
                  </div>
                  <div class="activity-card">
                    <span class="label">Watchlist coverage</span>
                    <strong>{{ watchSymbols().length }}</strong>
                    <small>Symbols tracked for signals and execution.</small>
                  </div>
                  <div class="activity-card">
                    <span class="label">Backtest throughput</span>
                    <strong>{{ recentBacktests().length || 0 }}</strong>
                    <small>Recent runs surfaced for quick validation.</small>
                  </div>
                </div>

                <div class="backtest-list">
                  @if (recentBacktests().length === 0) {
                    <p class="muted">No recent backtests yet. Launch one to populate the activity stream.</p>
                  } @else {
                    @for (job of recentBacktests(); track job.id) {
                      <button type="button" class="backtest-row" (click)="openBacktest(job.id)">
                        <div>
                          <strong class="mono">{{ job.id.slice(0, 8) }}…</strong>
                          <p>{{ formatBacktestTimestamp(job.createdAt) }}</p>
                        </div>
                        <app-status-pill [value]="job.status"></app-status-pill>
                      </button>
                    }
                  }
                </div>
              </div>
            }
          }
        </div>

        <div class="dashboard-grid__sidebar stack">
          <div class="surface-card sidebar-panel">
            <div class="panel-head">
              <div>
                <h3>Live Watchlist</h3>
                <p>Quotes stay one click away from the execution chart.</p>
              </div>
            </div>
            <app-watchlist (symbolSelected)="selectSymbol($event)"></app-watchlist>
          </div>

          <div class="surface-card sidebar-panel">
            <div class="panel-head panel-head--spread">
              <div>
                <h3>Order Ticket</h3>
                <p>Fast staging for the current instrument.</p>
              </div>
              <app-status-pill value="paper"></app-status-pill>
            </div>

            <div class="ticket-quick-grid">
              <div class="ticket-quick-group">
                <span class="ticket-quick-label">Price from market</span>
                <div class="ticket-chip-row">
                  <button type="button" class="ticket-chip" (click)="applyQuotePrice('bid')" [disabled]="!selectedQuote()">
                    Bid
                  </button>
                  <button type="button" class="ticket-chip" (click)="applyQuotePrice('ask')" [disabled]="!selectedQuote()">
                    Ask
                  </button>
                  <button type="button" class="ticket-chip" (click)="applyQuotePrice('last')" [disabled]="!selectedQuote()">
                    Last
                  </button>
                </div>
              </div>
              <div class="ticket-quick-group">
                <span class="ticket-quick-label">Quantity presets</span>
                <div class="ticket-chip-row">
                  @for (quantity of quantityPresets; track quantity) {
                    <button type="button" class="ticket-chip" (click)="applyQuantityPreset(quantity)">
                      {{ quantity }}
                    </button>
                  }
                </div>
              </div>
            </div>

            <div class="field-grid ticket-grid">
              <div class="field">
                <label>Symbol</label>
                <input class="app-input" [ngModel]="orderForm.symbol" (ngModelChange)="orderForm.symbol = $event" />
              </div>
              <div class="field">
                <label>Side</label>
                <select class="app-input" [ngModel]="orderForm.side" (ngModelChange)="orderForm.side = $event">
                  <option value="Buy">Buy</option>
                  <option value="Sell">Sell</option>
                </select>
              </div>
              <div class="field">
                <label>Order type</label>
                <select class="app-input" [ngModel]="orderForm.type" (ngModelChange)="orderForm.type = $event">
                  <option value="Limit">Limit</option>
                  <option value="Market">Market</option>
                  <option value="Stop">Stop</option>
                </select>
              </div>
              <div class="field">
                <label>Quantity</label>
                <input class="app-input" type="number" [ngModel]="orderForm.quantity" (ngModelChange)="orderForm.quantity = +$event" />
              </div>
              <div class="field">
                <label>Limit / Stop</label>
                <input class="app-input" type="number" [ngModel]="orderForm.price" (ngModelChange)="orderForm.price = +$event" />
              </div>
              <div class="field">
                <label>Time in force</label>
                <select class="app-input" [ngModel]="orderForm.tif" (ngModelChange)="orderForm.tif = $event">
                  <option value="DAY">DAY</option>
                  <option value="GTC">GTC</option>
                  <option value="IOC">IOC</option>
                </select>
              </div>
            </div>

            <div class="ticket-summary">
              <div class="summary-row">
                <span>Estimated notional</span>
                <strong>{{ formatCurrency(getOrderNotional()) }}</strong>
              </div>
              <div class="summary-row">
                <span>Pre-trade check</span>
                <strong class="positive">Within guardrails</strong>
              </div>
            </div>

            <div class="ticket-route-row">
              <button type="button" class="desk-action desk-action--buy" (click)="stageQuickOrder('Buy')">
                Buy @ Ask
              </button>
              <button type="button" class="desk-action desk-action--sell" (click)="stageQuickOrder('Sell')">
                Sell @ Bid
              </button>
            </div>

            @if (orderPreviewMessage()) {
              <p class="ticket-message">{{ orderPreviewMessage() }}</p>
            }

            <div class="ticket-actions">
              <button type="button" class="app-button--ghost" (click)="resetOrderForm()">Reset</button>
              <button type="button" class="app-button" (click)="previewOrder()">Stage order</button>
            </div>
          </div>

          <div class="surface-card sidebar-panel">
            <div class="panel-head">
              <div>
                <h3>Alert Stack</h3>
                <p>Operational and risk items that need immediate visibility.</p>
              </div>
            </div>

            <div class="alert-list">
              @if (alerts.length === 0) {
                <p class="muted">No live desk alerts right now. Broker, guardrail, and AI workflow warnings will appear here.</p>
              } @else {
                @for (alert of alerts; track alert.id) {
                  <article class="alert-item">
                    <div>
                      <strong>{{ alert.title }}</strong>
                      <p>{{ alert.detail }}</p>
                    </div>
                    <div class="alert-meta">
                      <app-status-pill [value]="alert.severity"></app-status-pill>
                      <span>{{ alert.time }}</span>
                    </div>
                  </article>
                }
              }
            </div>
          </div>
        </div>
      </section>
    </div>
  `,
  styles: [`
    .dashboard-grid__main {
      grid-column: span 8;
      min-width: 0;
    }

    .dashboard-grid__sidebar {
      grid-column: span 4;
      min-width: 0;
    }

    .dashboard-grid__chart {
      display: flex;
      flex-direction: column;
      gap: 1rem;
      min-width: 0;
      overflow: hidden;
      padding: 1rem;
    }

    .dashboard-grid__chart app-candlestick-chart {
      display: block;
      min-width: 0;
      width: 100%;
    }

    .instrument-strip {
      align-items: stretch;
      background: color-mix(in srgb, var(--surface-4) 72%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-lg);
      display: grid;
      gap: 0.75rem;
      grid-template-columns: repeat(4, minmax(0, 1fr)) auto;
      padding: 0.85rem;
    }

    .instrument-strip--empty {
      align-items: center;
      display: flex;
      padding: 1rem;
    }

    .instrument-strip--empty p {
      color: var(--text-muted);
      font-size: 0.84rem;
      margin: 0;
    }

    .instrument-stat {
      background: color-mix(in srgb, var(--surface-5) 70%, transparent);
      border: 1px solid color-mix(in srgb, var(--border-subtle) 78%, transparent);
      border-radius: var(--radius-md);
      display: flex;
      flex-direction: column;
      gap: 0.3rem;
      min-width: 0;
      padding: 0.8rem 0.9rem;
    }

    .instrument-stat span {
      color: var(--text-soft);
      font-size: 0.73rem;
      letter-spacing: 0.06em;
      text-transform: uppercase;
    }

    .instrument-stat strong {
      color: var(--text-strong);
      font-size: 1rem;
      font-variant-numeric: tabular-nums;
    }

    .instrument-actions {
      display: flex;
      flex-direction: column;
      gap: 0.65rem;
      justify-content: center;
    }

    .desk-action {
      align-items: center;
      background: color-mix(in srgb, var(--surface-5) 76%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 999px;
      color: var(--text-main);
      cursor: pointer;
      display: inline-flex;
      font: inherit;
      font-size: 0.82rem;
      font-weight: 700;
      justify-content: center;
      min-height: 2.4rem;
      padding: 0 1rem;
      transition: border-color 140ms ease, transform 140ms ease, background 140ms ease;
      white-space: nowrap;
    }

    .desk-action:hover {
      transform: translateY(-1px);
    }

    .desk-action--buy {
      background: rgba(95, 226, 161, 0.12);
      border-color: rgba(95, 226, 161, 0.24);
      color: var(--positive-300);
    }

    .desk-action--sell {
      background: rgba(255, 127, 143, 0.12);
      border-color: rgba(255, 127, 143, 0.24);
      color: var(--negative-300);
    }

    .desk-switch {
      align-items: center;
      border-radius: var(--radius-xl);
      display: flex;
      gap: 1rem;
      justify-content: space-between;
      padding: 0.85rem 1rem;
    }

    .desk-switch__tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 0.55rem;
    }

    .desk-switch__tab {
      align-items: center;
      background: color-mix(in srgb, var(--surface-4) 78%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 999px;
      color: var(--text-main);
      cursor: pointer;
      display: inline-flex;
      font: inherit;
      gap: 0.55rem;
      min-height: 2.35rem;
      padding: 0 0.95rem;
      transition: border-color 140ms ease, background 140ms ease;
    }

    .desk-switch__tab strong {
      color: var(--text-strong);
      font-size: 0.78rem;
    }

    .desk-switch__tab.active {
      background: color-mix(in srgb, var(--surface-5) 82%, transparent);
      border-color: color-mix(in srgb, var(--accent-300) 34%, var(--border-subtle));
      color: var(--accent-300);
    }

    .desk-switch__summary {
      color: var(--text-muted);
      font-size: 0.82rem;
      margin: 0;
      text-align: right;
    }

    .dashboard-grid__positions,
    .dashboard-grid__signals,
    .dashboard-grid__orders,
    .dashboard-grid__activity {
      min-width: 0;
    }

    .sidebar-panel {
      padding: 1rem;
    }

    .panel-head {
      margin-bottom: 1rem;
    }

    .panel-head--spread {
      align-items: flex-start;
      display: flex;
      flex-wrap: wrap;
      gap: 1rem;
      justify-content: space-between;
      min-width: 0;
    }

    .panel-head--spread > div:first-child {
      flex: 1 1 18rem;
      min-width: 0;
    }

    .panel-head h3 {
      font-size: 1rem;
      margin: 0;
    }

    .panel-head p {
      color: var(--text-muted);
      font-size: 0.84rem;
      margin-top: 0.35rem;
    }

    .ticket-grid > * {
      grid-column: span 6;
    }

    .ticket-quick-grid {
      background: color-mix(in srgb, var(--surface-4) 72%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-lg);
      display: grid;
      gap: 0.9rem;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      margin-bottom: 1rem;
      padding: 0.9rem;
    }

    .ticket-quick-group {
      display: flex;
      flex-direction: column;
      gap: 0.55rem;
    }

    .ticket-quick-label {
      color: var(--text-soft);
      font-size: 0.74rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }

    .ticket-chip-row {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
    }

    .ticket-chip {
      align-items: center;
      background: color-mix(in srgb, var(--surface-5) 70%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 999px;
      color: var(--text-main);
      cursor: pointer;
      display: inline-flex;
      font: inherit;
      font-size: 0.78rem;
      font-weight: 700;
      justify-content: center;
      min-height: 2rem;
      min-width: 3.25rem;
      padding: 0 0.8rem;
    }

    .ticket-chip:disabled {
      cursor: not-allowed;
      opacity: 0.48;
    }

    .ticket-summary {
      border-top: 1px solid var(--border-subtle);
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
      margin-top: 1rem;
      padding-top: 1rem;
    }

    .ticket-route-row {
      display: grid;
      gap: 0.75rem;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      margin-top: 1rem;
    }

    .summary-row {
      align-items: center;
      display: flex;
      justify-content: space-between;
    }

    .summary-row span {
      color: var(--text-muted);
      font-size: 0.84rem;
    }

    .summary-row strong {
      color: var(--text-strong);
      font-size: 0.95rem;
    }

    .ticket-message {
      color: var(--accent-300);
      font-size: 0.84rem;
      margin-top: 0.8rem;
    }

    .ticket-actions {
      display: flex;
      gap: 0.75rem;
      justify-content: flex-end;
      margin-top: 1rem;
    }

    .alert-list {
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
    }

    .alert-item {
      background: color-mix(in srgb, var(--surface-4) 72%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      display: flex;
      gap: 1rem;
      justify-content: space-between;
      padding: 0.9rem;
    }

    .alert-item strong {
      color: var(--text-strong);
      font-size: 0.92rem;
    }

    .alert-item p {
      color: var(--text-muted);
      font-size: 0.82rem;
      margin-top: 0.25rem;
    }

    .alert-meta {
      align-items: flex-end;
      display: flex;
      flex-direction: column;
      gap: 0.45rem;
      white-space: nowrap;
    }

    .alert-meta span {
      color: var(--text-soft);
      font-size: 0.74rem;
    }

    .dashboard-grid__activity {
      padding: 1.2rem 1.25rem;
    }

    .activity-grid {
      display: grid;
      gap: 0.75rem;
      grid-template-columns: repeat(3, 1fr);
    }

    .activity-card {
      background: color-mix(in srgb, var(--surface-4) 72%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      display: flex;
      flex-direction: column;
      gap: 0.35rem;
      padding: 0.95rem;
    }

    .activity-card .label {
      color: var(--text-muted);
      font-size: 0.78rem;
    }

    .activity-card strong {
      color: var(--text-strong);
      font-size: 1.15rem;
    }

    .activity-card small {
      color: var(--text-soft);
      font-size: 0.75rem;
    }

    .backtest-list {
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
      margin-top: 1rem;
    }

    .backtest-row {
      align-items: center;
      background: color-mix(in srgb, var(--surface-4) 72%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      cursor: pointer;
      display: flex;
      gap: 1rem;
      justify-content: space-between;
      padding: 0.9rem;
      text-align: left;
      transition: border-color 140ms ease, transform 140ms ease;
    }

    .backtest-row:hover {
      border-color: color-mix(in srgb, var(--accent-400) 35%, var(--border-subtle));
      transform: translateY(-1px);
    }

    .backtest-row strong {
      color: var(--text-strong);
      display: block;
      font-size: 0.9rem;
    }

    .backtest-row p {
      color: var(--text-muted);
      font-size: 0.8rem;
      margin-top: 0.25rem;
    }

    @media (max-width: 1200px) {
      .dashboard-grid__main,
      .dashboard-grid__sidebar {
        grid-column: span 12;
      }

      .instrument-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }

      .instrument-actions {
        grid-column: 1 / -1;
        flex-direction: row;
      }

      .desk-switch {
        align-items: flex-start;
        flex-direction: column;
      }

      .desk-switch__summary {
        text-align: left;
      }
    }

    @media (max-width: 720px) {
      .instrument-strip,
      .ticket-quick-grid,
      .ticket-route-row {
        grid-template-columns: 1fr;
      }

      .ticket-grid > * {
        grid-column: span 12;
      }

      .activity-grid {
        grid-template-columns: 1fr;
      }

      .ticket-actions {
        flex-direction: column;
      }

      .instrument-actions {
        flex-direction: column;
      }
    }
  `],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class DashboardComponent {
  private readonly store = inject(Store);
  private readonly router = inject(Router);
  private readonly portfolioService = inject(PortfolioService);
  private readonly strategyRuntimeService = inject(StrategyRuntimeService);
  private readonly aiRecommendationService = inject(AiRecommendationService);

  readonly user = toSignal(this.store.select(selectCurrentUser), {
    initialValue: null,
  });
  readonly strategies = toSignal(this.store.select(selectAllStrategies), {
    initialValue: [],
  });
  readonly strategiesLoading = toSignal(this.store.select(selectStrategyLoading), {
    initialValue: false,
  });
  readonly backtests = toSignal(this.store.select(selectAllBacktests), {
    initialValue: [],
  });
  readonly watchSymbols = toSignal(this.store.select(selectWatchSymbols), {
    initialValue: [],
  });
  readonly quotes = toSignal(this.store.select(selectAllQuotes), {
    initialValue: {} as Record<string, LiveQuote>,
  });
  private readonly liveDeskState = toSignal(
    timer(0, 30000).pipe(
      switchMap(() =>
        combineLatest({
          summary: this.portfolioService.getSummary().pipe(
            catchError(() => of(null)),
          ),
          sessions: this.strategyRuntimeService.getLiveSessions().pipe(
            catchError(() => of([])),
          ),
          recommendations: this.aiRecommendationService.listRecommendations({
            status: 'pending',
            limit: 12,
          }).pipe(
            catchError(() => of([])),
          ),
        }).pipe(
          switchMap(({ summary, sessions, recommendations }) => {
            const activeStrategies = this.strategies().filter((strategy) => strategy.status === 'active');
            const strategyIds = [...new Set(sessions.map((session) => session.strategyId).filter(Boolean))];
            const momentumStrategyIds = activeStrategies
              .filter((strategy) => strategy.type === 'momentum')
              .map((strategy) => strategy.id);
            const statuses$ = strategyIds.length
              ? forkJoin(
                  strategyIds.map((strategyId) =>
                    this.strategyRuntimeService.getStrategyStatus(strategyId).pipe(
                      catchError(() => of(null)),
                    ),
                  ),
                ).pipe(
                  map((statuses) =>
                    statuses.filter((status): status is StrategyRuntimeStatus => status !== null),
                  ),
                )
              : of([] as StrategyRuntimeStatus[]);
            const previews$ = momentumStrategyIds.length
              ? forkJoin(
                  momentumStrategyIds.map((strategyId) =>
                    this.strategyRuntimeService.getRebalancePreview(strategyId).pipe(
                      catchError(() => of(null)),
                    ),
                  ),
                ).pipe(
                  map((previews) =>
                    previews.filter((preview): preview is StrategyRebalancePreview => preview !== null),
                  ),
                )
              : of([] as StrategyRebalancePreview[]);

            return combineLatest({
              statuses: statuses$,
              previews: previews$,
            }).pipe(
              map(({ statuses, previews }) =>
                this.buildLiveDeskState(
                  summary,
                  statuses,
                  previews,
                  recommendations,
                  activeStrategies,
                ),
              ),
            );
          }),
        ),
      ),
      shareReplay({ bufferSize: 1, refCount: true }),
    ),
    {
      initialValue: {
        summary: null,
        positions: [],
        orders: [],
        signals: [],
        alerts: [],
      },
    },
  );

  readonly timeframeOptions = DEFAULT_CHART_TIMEFRAMES;
  readonly selectedSymbol = signal('');
  readonly selectedTimeframe = signal('5Min');
  readonly activeDeskView = signal<DeskView>('positions');
  readonly orderPreviewMessage = signal('');

  readonly selectedQuote = computed(() => this.quotes()[this.selectedSymbol()] ?? null);
  readonly activeStrategyCount = computed(
    () => this.strategies().filter((strategy) => strategy.status === 'active').length
  );
  readonly recentBacktests = computed(() => this.backtests().slice(0, 4));
  readonly welcomeLine = computed(() => {
    const firstName = this.user()?.name?.split(' ')[0] ?? 'Trader';
    return `${firstName}, here’s the live state of your desk.`;
  });
  readonly deskViewSummary = computed(() => {
    switch (this.activeDeskView()) {
      case 'positions':
        return `${this.positionRows.length} open exposures with immediate P&L scan treatment.`;
      case 'orders':
        return `${this.orderRows.length} orders staged across working, filled, and cancelled states.`;
      case 'signals':
        return `${this.signalRows.length} ranked model events ready for triage.`;
      case 'activity':
        return `${this.recentBacktests().length} recent validation jobs and desk health indicators.`;
    }
  });
  readonly quoteAgeLabel = computed(() => {
    const timestamp = this.selectedQuote()?.timestamp;
    if (!timestamp) {
      return 'Waiting for live quote';
    }

    return `Updated ${this.formatQuoteTimestamp(timestamp)}`;
  });

  readonly headlineMetrics = computed<DashboardHeadlineMetric[]>(() => {
    const summary = this.liveDeskState().summary;
    if (summary) {
      const totalUnrealizedPnl = summary.totalUnrealizedPnl;
      const openOrderCount = this.orderRows.length;
      return [
        {
          label: 'Net Liquidation',
          value: this.formatCurrency(summary.totalEquity),
          delta: `${summary.numAccounts} linked ${this.pluralize('account', summary.numAccounts)}`,
          deltaTone: 'neutral' as const,
          caption:
            summary.numActiveSessions > 0
              ? `${summary.numActiveSessions} active ${this.pluralize('session', summary.numActiveSessions)}`
              : 'Awaiting active runtime sessions',
          icon: 'portfolio' as const,
        },
        {
          label: 'Open Book P&L',
          value: this.formatSignedCurrency(totalUnrealizedPnl),
          delta: `${summary.numPositions} open ${this.pluralize('position', summary.numPositions)}`,
          deltaTone:
            totalUnrealizedPnl > 0
              ? 'positive'
              : totalUnrealizedPnl < 0
                ? 'negative'
                : 'neutral',
          caption: 'Aggregate unrealized mark-to-market',
          icon: 'report' as const,
        },
        {
          label: 'Today P&L',
          value: this.formatSignedCurrency(summary.todayPnl),
          delta: this.formatSignedPercent(summary.todayReturnPct),
          deltaTone:
            summary.todayPnl > 0
              ? 'positive'
              : summary.todayPnl < 0
                ? 'negative'
                : 'neutral',
          caption: 'Since first local snapshot today',
          icon: 'report' as const,
        },
        {
          label: 'Today Return',
          value: this.formatSignedPercent(summary.todayReturnPct),
          delta: this.formatSignedCurrency(summary.todayPnl),
          deltaTone:
            summary.todayReturnPct > 0
              ? 'positive'
              : summary.todayReturnPct < 0
                ? 'negative'
                : 'neutral',
          caption: 'Since first local snapshot today',
          icon: 'chart' as const,
        },
        {
          label: 'Avg Daily P&L',
          value: this.formatSignedCurrency(summary.avgDailyProfit),
          delta: this.formatSignedPercent(summary.avgDailyReturnPct),
          deltaTone:
            summary.avgDailyProfit > 0
              ? 'positive'
              : summary.avgDailyProfit < 0
                ? 'negative'
                : 'neutral',
          caption: this.dailyObservationCaption(summary.dailyObservationCount),
          icon: 'report' as const,
        },
        {
          label: 'Avg Daily Return',
          value: this.formatSignedPercent(summary.avgDailyReturnPct),
          delta: this.formatSignedCurrency(summary.avgDailyProfit),
          deltaTone:
            summary.avgDailyReturnPct > 0
              ? 'positive'
              : summary.avgDailyReturnPct < 0
                ? 'negative'
                : 'neutral',
          caption: this.dailyObservationCaption(summary.dailyObservationCount),
          icon: 'chart' as const,
        },
        {
          label: 'Gross Exposure',
          value: this.formatPercent(summary.grossExposurePct),
          delta: `Net ${this.formatSignedPercent(summary.netExposurePct)}`,
          deltaTone: 'neutral' as const,
          caption: 'Deduplicated live book',
          icon: 'risk' as const,
        },
        {
          label: 'Execution Queue',
          value: String(openOrderCount),
          delta:
            openOrderCount > 0
              ? `${openOrderCount} routed ${this.pluralize('order', openOrderCount)} in focus`
              : 'No routed orders',
          deltaTone: 'neutral' as const,
          caption: 'Open + recent broker lifecycle',
          icon: 'trade' as const,
        },
      ];
    }

    const metrics = [...KPI_STRIP];
    if (this.activeStrategyCount() > 0) {
      metrics[0] = {
        ...metrics[0],
        caption: `${this.activeStrategyCount()} active strategies`,
      };
    }
    return metrics;
  });

  readonly positionColumns: DataTableColumn[] = [
    { key: 'symbol', label: 'Symbol', sortable: true },
    { key: 'side', label: 'Side' },
    { key: 'strategy', label: 'Strategy' },
    { key: 'quantity', label: 'Qty', type: 'number', align: 'right', sortable: true },
    { key: 'markPrice', label: 'Mark', type: 'currency', align: 'right', sortable: true },
    { key: 'pnlPct', label: 'P&L %', type: 'trend', align: 'right', sortable: true },
    { key: 'status', label: 'Status', type: 'status' },
  ];
  readonly orderColumns: DataTableColumn[] = [
    { key: 'symbol', label: 'Symbol', sortable: true },
    { key: 'side', label: 'Side' },
    { key: 'type', label: 'Type' },
    { key: 'quantity', label: 'Qty', type: 'number', align: 'right' },
    { key: 'priceLabel', label: 'Price', align: 'right' },
    { key: 'status', label: 'Status', type: 'status' },
  ];
  readonly signalColumns: DataTableColumn[] = [
    { key: 'symbol', label: 'Symbol', sortable: true },
    { key: 'direction', label: 'Side' },
    { key: 'strategy', label: 'Strategy' },
    { key: 'confidence', label: 'Confidence', type: 'percent', percentScale: 'fraction', align: 'right', sortable: true },
    { key: 'regime', label: 'Regime' },
    { key: 'status', label: 'Status', type: 'status' },
  ];

  readonly quantityPresets = [25, 100, 250, 500] as const;
  readonly deskViews: ReadonlyArray<{ id: DeskView; label: string }> = [
    { id: 'positions', label: 'Positions' },
    { id: 'orders', label: 'Orders' },
    { id: 'signals', label: 'Signals' },
    { id: 'activity', label: 'Activity' },
  ];

  readonly orderActions: DataTableAction[] = [
    { id: 'amend', label: 'Amend', icon: 'settings', tone: 'primary' },
    { id: 'cancel', label: 'Cancel', icon: 'alert', tone: 'danger' },
  ];

  private readonly priceFormatter = new Intl.NumberFormat('en-US', {
    maximumFractionDigits: 2,
    minimumFractionDigits: 2,
  });
  private readonly currencyFormatter = new Intl.NumberFormat('en-US', {
    currency: 'USD',
    maximumFractionDigits: 2,
    minimumFractionDigits: 2,
    style: 'currency',
  });
  private readonly timestampFormatter = new Intl.DateTimeFormat('en-US', {
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
    month: 'short',
  });
  private readonly quoteTimeFormatter = new Intl.DateTimeFormat('en-US', {
    hour: 'numeric',
    minute: '2-digit',
    second: '2-digit',
  });

  private readonly spreadFormatter = new Intl.NumberFormat('en-US', {
    maximumFractionDigits: 4,
    minimumFractionDigits: 2,
  });
  private readonly percentFormatter = new Intl.NumberFormat('en-US', {
    maximumFractionDigits: 1,
    minimumFractionDigits: 1,
  });
  private readonly relativeTimeFormatter = new Intl.RelativeTimeFormat('en-US', {
    numeric: 'auto',
  });

  orderForm = {
    symbol: 'AAPL',
    side: 'Buy',
    type: 'Limit',
    quantity: 100,
    price: 219.1,
    tif: 'DAY',
  };

  constructor() {
    this.store.dispatch(loadStrategies());
    this.store.dispatch(loadBacktests({}));

    effect(
      () => {
        const symbols = this.watchSymbols();
        if (!this.selectedSymbol() && symbols.length > 0) {
          this.selectSymbol(symbols[0]);
        }
      },
      { allowSignalWrites: true }
    );
  }

  selectSymbol(symbol: string): void {
    this.selectedSymbol.set(symbol);
    if (symbol) {
      this.orderForm.symbol = symbol;
      this.requestBars(symbol);
    }
  }

  changeTimeframe(timeframe: string): void {
    this.selectedTimeframe.set(timeframe);
    this.requestBars(this.selectedSymbol());
  }

  setDeskView(view: DeskView): void {
    this.activeDeskView.set(view);
  }

  deskViewCount(view: DeskView): number {
    switch (view) {
      case 'positions':
        return this.positionRows.length;
      case 'orders':
        return this.orderRows.length;
      case 'signals':
        return this.signalRows.length;
      case 'activity':
        return this.recentBacktests().length;
    }
  }

  get positionRows(): DashboardPositionRow[] {
    return this.liveDeskState().positions;
  }

  get orderRows(): DashboardOrderRow[] {
    return this.liveDeskState().orders;
  }

  get signalRows(): DashboardSignalRow[] {
    return this.liveDeskState().signals;
  }

  get alerts(): DashboardAlertRow[] {
    return this.liveDeskState().alerts;
  }

  applyQuotePrice(source: 'bid' | 'ask' | 'last'): void {
    const quote = this.selectedQuote();
    if (!quote) {
      return;
    }

    const nextPrice =
      source === 'bid'
        ? quote.bidPrice
        : source === 'ask'
          ? quote.askPrice
          : quote.lastPrice ?? quote.bidPrice;

    if (Number.isFinite(nextPrice)) {
      this.orderForm.price = nextPrice;
    }
  }

  applyQuantityPreset(quantity: number): void {
    this.orderForm.quantity = quantity;
  }

  stageQuickOrder(side: 'Buy' | 'Sell'): void {
    this.orderForm.side = side;
    this.orderForm.type = 'Limit';
    this.applyQuotePrice(side === 'Buy' ? 'ask' : 'bid');
    this.previewOrder();
  }

  previewOrder(): void {
    const safePrice = Number.isFinite(this.orderForm.price) ? this.orderForm.price : 0;
    this.orderPreviewMessage.set(
      `${this.orderForm.side} ${this.orderForm.quantity} ${this.orderForm.symbol} ${this.orderForm.type} @ ${this.priceFormatter.format(safePrice)} (${this.orderForm.tif}) staged for review.`
    );
  }

  resetOrderForm(): void {
    this.orderForm = {
      symbol: this.selectedSymbol() || 'AAPL',
      side: 'Buy',
      type: 'Limit',
      quantity: 100,
      price: this.selectedQuote()?.lastPrice ?? this.selectedQuote()?.bidPrice ?? 219.1,
      tif: 'DAY',
    };
    this.orderPreviewMessage.set('');
  }

  getOrderNotional(): number {
    const quantity = Number.isFinite(this.orderForm.quantity) ? this.orderForm.quantity : 0;
    const price = Number.isFinite(this.orderForm.price) ? this.orderForm.price : 0;
    return quantity * price;
  }

  formatQuotePrice(value: number | null | undefined): string {
    return typeof value === 'number' && Number.isFinite(value)
      ? this.priceFormatter.format(value)
      : '—';
  }

  formatCurrency(value: number | null | undefined): string {
    return typeof value === 'number' && Number.isFinite(value)
      ? this.currencyFormatter.format(value)
      : '—';
  }

  formatSignedCurrency(value: number | null | undefined): string {
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      return '—';
    }
    if (value === 0) {
      return this.currencyFormatter.format(0);
    }
    return `${value > 0 ? '+' : '-' }${this.currencyFormatter.format(Math.abs(value))}`;
  }

  formatQuoteSpread(value: number | null | undefined): string {
    return typeof value === 'number' && Number.isFinite(value)
      ? this.spreadFormatter.format(value)
      : '—';
  }

  formatPercent(value: number | null | undefined): string {
    return typeof value === 'number' && Number.isFinite(value)
      ? `${this.percentFormatter.format(value)}%`
      : '—';
  }

  formatSignedPercent(value: number | null | undefined): string {
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      return '—';
    }
    if (value === 0) {
      return this.formatPercent(0);
    }
    return `${value > 0 ? '+' : '-' }${this.percentFormatter.format(Math.abs(value))}%`;
  }

  formatQuoteTimestamp(value: string | null | undefined): string {
    const date = new Date(String(value ?? ''));
    return Number.isNaN(date.getTime())
      ? '—'
      : this.quoteTimeFormatter.format(date);
  }

  formatTimeframeLabel(timeframe: string): string {
    return this.timeframeOptions.find((item) => item.value === timeframe)?.label ?? timeframe;
  }

  formatBacktestTimestamp(value: string | null | undefined): string {
    const date = new Date(String(value ?? ''));
    return Number.isNaN(date.getTime())
      ? '—'
      : this.timestampFormatter.format(date);
  }

  handleOrderAction(event: { actionId: string; row: object }): void {
    const row = event.row as Record<string, unknown>;
    const orderId = String(row['id'] ?? '');
    this.orderPreviewMessage.set(
      `${event.actionId === 'cancel' ? 'Cancel' : 'Amend'} requested for ${orderId}. Backend order management endpoint still needs to be wired.`
    );
  }

  openBacktest(jobId: string): void {
    this.router.navigate(['/backtests', jobId]);
  }

  private requestBars(symbol: string): void {
    if (!symbol) {
      return;
    }

    this.store.dispatch(loadBars({ symbol, timeframe: this.selectedTimeframe() }));
  }

  private buildLiveDeskState(
    summary: PortfolioSummary | null,
    statuses: StrategyRuntimeStatus[],
    previews: StrategyRebalancePreview[],
    recommendations: AIRecommendation[],
    strategies: Strategy[],
  ): DashboardLiveDeskState {
    const strategiesById = new Map(strategies.map((strategy) => [strategy.id, strategy]));
    const statusesByStrategyId = new Map(statuses.map((status) => [status.strategyId, status]));
    return {
      summary,
      positions: this.buildPositionRows(summary?.positions ?? []),
      orders: this.buildOrderRows(statuses),
      signals: this.buildSignalRows(previews, strategiesById),
      alerts: this.buildAlertRows(previews, statusesByStrategyId, strategiesById, recommendations),
    };
  }

  private buildPositionRows(positions: PortfolioPositionRow[]): DashboardPositionRow[] {
    return [...positions]
      .sort((left, right) => Math.abs(right.marketValue) - Math.abs(left.marketValue))
      .map((position, index) => ({
        id: `${position.account}-${position.strategy}-${position.symbol}-${index}`,
        symbol: position.symbol,
        side: this.toLabelCase(position.side || (position.quantity < 0 ? 'short' : 'long')),
        strategy: position.strategy || position.account || 'Runtime position',
        quantity: Math.abs(position.quantity),
        markPrice: position.markPrice,
        pnlPct: position.pnlPct,
        status: position.status?.trim().toLowerCase() || 'open',
      }));
  }

  private buildOrderRows(statuses: StrategyRuntimeStatus[]): DashboardOrderRow[] {
    const ordersById = new Map<string, StrategyRuntimeOrder>();

    for (const status of statuses) {
      for (const order of status.orders.open) {
        ordersById.set(order.id, order);
      }
    }

    for (const status of statuses) {
      for (const order of status.orders.recent) {
        if (!ordersById.has(order.id)) {
          ordersById.set(order.id, order);
        }
      }
    }

    return [...ordersById.values()]
      .sort((left, right) => this.orderTimestamp(right) - this.orderTimestamp(left))
      .map((order) => ({
        id: order.id,
        symbol: order.symbol,
        side: this.toLabelCase(order.side || 'buy'),
        type: this.toLabelCase(order.type || 'market'),
        quantity: order.quantity,
        priceLabel: this.describeOrderPrice(order),
        status: this.normalizeOrderStatus(order.status),
      }));
  }

  private buildSignalRows(
    previews: StrategyRebalancePreview[],
    strategiesById: Map<string, Strategy>,
  ): DashboardSignalRow[] {
    const rows: DashboardSignalRow[] = [];
    const seen = new Set<string>();

    for (const preview of previews) {
      const strategyName = strategiesById.get(preview.strategyId)?.name ?? 'Momentum';
      const targetBySymbol = new Map(preview.targets.map((target) => [target.symbol, target]));

      for (const order of preview.suggestedOrders) {
        const target = targetBySymbol.get(order.symbol);
        const confidence = target
          ? this.rankConfidence(target.rank, preview.rankedUniverseSize)
          : 0.55;
        const id = `${preview.strategyId}-${order.symbol}-${order.side}-queued`;
        if (seen.has(id)) {
          continue;
        }
        seen.add(id);
        rows.push({
          id,
          symbol: order.symbol,
          direction: order.side.trim().toLowerCase() === 'sell' ? 'Short' : 'Long',
          strategy: strategyName,
          confidence,
          regime: this.formatSignalReason(order.reason),
          eta: preview.hasOpenOrders ? 'Await fills' : 'Ready now',
          status: 'queued',
        });
      }

      for (const target of preview.targets) {
        const id = `${preview.strategyId}-${target.symbol}-target`;
        if (seen.has(id)) {
          continue;
        }
        seen.add(id);
        rows.push({
          id,
          symbol: target.symbol,
          direction: 'Long',
          strategy: strategyName,
          confidence: this.rankConfidence(target.rank, preview.rankedUniverseSize),
          regime: preview.rebalanceMonth
            ? `Rotation ${preview.rebalanceMonth}`
            : 'Monthly rotation',
          eta: target.currentQuantity > 0 ? 'In book' : 'Next rotation',
          status: target.currentQuantity > 0 ? 'live' : 'monitoring',
        });
      }
    }

    const statusRank: Record<string, number> = {
      queued: 0,
      live: 1,
      monitoring: 2,
    };
    return rows
      .sort((left, right) => {
        const statusDelta = (statusRank[left.status] ?? 9) - (statusRank[right.status] ?? 9);
        if (statusDelta !== 0) {
          return statusDelta;
        }
        return right.confidence - left.confidence;
      })
      .slice(0, 12);
  }

  private buildAlertRows(
    previews: StrategyRebalancePreview[],
    statusesByStrategyId: Map<string, StrategyRuntimeStatus>,
    strategiesById: Map<string, Strategy>,
    recommendations: AIRecommendation[],
  ): DashboardAlertRow[] {
    const rows: Array<DashboardAlertRow & { severityRank: number; timeRank: number }> = [];

    for (const [strategyId, status] of statusesByStrategyId.entries()) {
      const strategyName = strategiesById.get(strategyId)?.name ?? 'Strategy';
      if (status.brokerError) {
        rows.push({
          id: `broker-${strategyId}`,
          title: `${strategyName}: broker runtime degraded`,
          detail: status.brokerError,
          severity: 'risk',
          time: this.formatRelativeTime(status.session?.startedAt),
          severityRank: 0,
          timeRank: this.parseTimestamp(status.session?.startedAt),
        });
      }

      const blockingReasons = status.riskState.blockingReasons;
      if (blockingReasons.length > 0) {
        const severe = blockingReasons.some((reason) =>
          ['manual_kill_switch', 'catastrophe_stop', 'max_drawdown', 'broker_error'].includes(reason),
        );
        rows.push({
          id: `guardrail-${strategyId}`,
          title: `${strategyName}: guardrails are active`,
          detail: `Current runtime is blocked by ${blockingReasons.join(', ')}.`,
          severity: severe ? 'risk' : 'warning',
          time: this.formatRelativeTime(status.session?.startedAt),
          severityRank: severe ? 0 : 1,
          timeRank: this.parseTimestamp(status.session?.startedAt),
        });
      }
    }

    for (const preview of previews) {
      const strategyName = strategiesById.get(preview.strategyId)?.name ?? 'Momentum';
      if (preview.newsReview?.status === 'pause' || preview.newsReview?.status === 'review') {
        rows.push({
          id: `news-review-${preview.strategyId}`,
          title: `${strategyName}: news review flag`,
          detail: preview.newsReview.summary,
          severity: preview.newsReview.status === 'pause' ? 'risk' : 'warning',
          time: this.formatRelativeTime(preview.newsReview.checkedAt ?? preview.snapshotTimestamp),
          severityRank: preview.newsReview.status === 'pause' ? 0 : 1,
          timeRank: this.parseTimestamp(preview.newsReview.checkedAt ?? preview.snapshotTimestamp),
        });
      }
      if (preview.notes.length > 0 || preview.missingSymbols.length > 0) {
        const detailParts = [...preview.notes];
        if (preview.missingSymbols.length > 0) {
          detailParts.push(`Missing symbols: ${preview.missingSymbols.join(', ')}.`);
        }
        rows.push({
          id: `preview-note-${preview.strategyId}`,
          title: `${strategyName}: rebalance preview needs review`,
          detail: detailParts.join(' '),
          severity: 'warning',
          time: this.formatRelativeTime(preview.snapshotTimestamp),
          severityRank: 1,
          timeRank: this.parseTimestamp(preview.snapshotTimestamp),
        });
      } else if (preview.suggestedOrders.length > 0 && !preview.hasOpenOrders) {
        rows.push({
          id: `preview-ready-${preview.strategyId}`,
          title: `${strategyName}: rebalance actions ready`,
          detail: `${preview.suggestedOrders.length} suggested order${preview.suggestedOrders.length === 1 ? '' : 's'} are ready for review.`,
          severity: 'info',
          time: this.formatRelativeTime(preview.snapshotTimestamp),
          severityRank: 2,
          timeRank: this.parseTimestamp(preview.snapshotTimestamp),
        });
      }
    }

    const recommendationCounts = new Map<string, number>();
    let latestRecommendationTimestamp = 0;
    for (const recommendation of recommendations) {
      recommendationCounts.set(
        recommendation.strategyId,
        (recommendationCounts.get(recommendation.strategyId) ?? 0) + 1,
      );
      latestRecommendationTimestamp = Math.max(
        latestRecommendationTimestamp,
        this.parseTimestamp(recommendation.createdAt),
      );
    }
    for (const [strategyId, count] of recommendationCounts.entries()) {
      const strategyName = strategiesById.get(strategyId)?.name ?? 'Strategy';
      rows.push({
        id: `rec-${strategyId}`,
        title: `${strategyName}: AI review queue`,
        detail: `${count} pending recommendation${count === 1 ? '' : 's'} are waiting for operator review.`,
        severity: 'info',
        time: this.formatRelativeTime(latestRecommendationTimestamp),
        severityRank: 2,
        timeRank: latestRecommendationTimestamp,
      });
    }

    return rows
      .sort((left, right) => {
        if (left.severityRank !== right.severityRank) {
          return left.severityRank - right.severityRank;
        }
        return right.timeRank - left.timeRank;
      })
      .slice(0, 6)
      .map(({ severityRank: _severityRank, timeRank: _timeRank, ...row }) => row);
  }

  private describeOrderPrice(order: StrategyRuntimeOrder): string {
    if (typeof order.avgFillPrice === 'number' && Number.isFinite(order.avgFillPrice)) {
      return this.formatCurrency(order.avgFillPrice);
    }
    if (typeof order.limitPrice === 'number' && Number.isFinite(order.limitPrice)) {
      return this.formatCurrency(order.limitPrice);
    }
    if (typeof order.stopPrice === 'number' && Number.isFinite(order.stopPrice)) {
      return `Stop ${this.formatCurrency(order.stopPrice)}`;
    }
    return order.type?.trim().toLowerCase() === 'market' ? 'Market' : '—';
  }

  private normalizeOrderStatus(status: string): string {
    const normalized = status.trim().toLowerCase();
    if ([
      'accepted',
      'accepted_for_bidding',
      'calculated',
      'new',
      'partially_filled',
      'pending_cancel',
      'pending_new',
      'pending_replace',
      'queued',
      'submitted',
    ].includes(normalized)) {
      return 'working';
    }
    if (normalized === 'filled') {
      return 'filled';
    }
    if (['canceled', 'cancelled', 'expired', 'rejected'].includes(normalized)) {
      return 'cancelled';
    }
    return normalized || 'queued';
  }

  private orderTimestamp(order: StrategyRuntimeOrder): number {
    const timestamp =
      order.submittedAt ??
      order.filledAt ??
      '';
    const parsed = new Date(timestamp).getTime();
    return Number.isFinite(parsed) ? parsed : 0;
  }

  private toLabelCase(value: string): string {
    return value
      .split(/[\s_-]+/)
      .filter(Boolean)
      .map((segment) => segment.charAt(0).toUpperCase() + segment.slice(1).toLowerCase())
      .join(' ');
  }

  private pluralize(noun: string, count: number): string {
    return count === 1 ? noun : `${noun}s`;
  }

  private dailyObservationCaption(count: number): string {
    if (count <= 0) {
      return 'Awaiting daily ledger history';
    }
    return `Based on ${count} daily close${count === 1 ? '' : 's'}`;
  }

  private rankConfidence(rank: number, universeSize: number): number {
    if (universeSize <= 1) {
      return 1;
    }
    return Math.max(0.35, 1 - ((rank - 1) / Math.max(universeSize - 1, 1)));
  }

  private formatSignalReason(reason: string): string {
    const normalized = reason.trim();
    if (!normalized) {
      return 'Rebalance action';
    }
    return this.toLabelCase(normalized);
  }

  private formatRelativeTime(value: string | number | null | undefined): string {
    const timestamp =
      typeof value === 'number'
        ? value
        : this.parseTimestamp(value);
    if (!timestamp) {
      return 'Now';
    }

    const deltaMs = timestamp - Date.now();
    const deltaMinutes = Math.round(deltaMs / 60000);
    if (Math.abs(deltaMinutes) < 60) {
      return this.relativeTimeFormatter.format(deltaMinutes, 'minute');
    }

    const deltaHours = Math.round(deltaMinutes / 60);
    if (Math.abs(deltaHours) < 24) {
      return this.relativeTimeFormatter.format(deltaHours, 'hour');
    }

    const deltaDays = Math.round(deltaHours / 24);
    return this.relativeTimeFormatter.format(deltaDays, 'day');
  }

  private parseTimestamp(value: string | null | undefined): number {
    const parsed = new Date(String(value ?? '')).getTime();
    return Number.isFinite(parsed) ? parsed : 0;
  }
}
