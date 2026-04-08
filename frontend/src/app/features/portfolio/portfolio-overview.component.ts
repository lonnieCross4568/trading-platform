import { CommonModule } from '@angular/common';
import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { toSignal } from '@angular/core/rxjs-interop';
import { ChartData, ChartOptions } from 'chart.js';
import { BehaviorSubject, catchError, combineLatest, forkJoin, map, of, shareReplay, startWith, switchMap, timer } from 'rxjs';
import { PortfolioService } from '../../core/services/portfolio.service';
import { StrategyRuntimeService } from '../../core/services/strategy-runtime.service';
import { PortfolioSummary } from '../../shared/models/portfolio.model';
import {
  StrategyRuntimeFill,
  StrategyRuntimeSession,
  StrategyRuntimeSnapshot,
} from '../../shared/models/strategy-runtime.model';
import { AppIconComponent } from '../../shared/ui/app-icon.component';
import { ChartCardComponent } from '../../shared/ui/chart-card.component';
import {
  DataTableColumn,
  DataTableComponent,
} from '../../shared/ui/data-table.component';
import { MetricCardComponent } from '../../shared/ui/metric-card.component';

type PortfolioViewState =
  | {
      status: 'loading';
      summary: null;
      sessions: [];
      selectedSession: null;
      snapshots: [];
      fills: [];
      error: null;
    }
  | {
      status: 'ready';
      summary: PortfolioSummary;
      sessions: StrategyRuntimeSession[];
      selectedSession: StrategyRuntimeSession | null;
      snapshots: StrategyRuntimeSnapshot[];
      fills: StrategyRuntimeFill[];
      error: null;
    }
  | {
      status: 'error';
      summary: null;
      sessions: [];
      selectedSession: null;
      snapshots: [];
      fills: [];
      error: string;
    };

type PortfolioMetric = {
  label: string;
  value: string;
  caption: string;
  helper: string;
  delta: string;
  deltaTone: 'positive' | 'negative' | 'neutral';
  icon: 'portfolio' | 'risk' | 'trade' | 'chart' | 'alert';
};

type PortfolioFillRow = {
  id: string;
  symbol: string;
  side: string;
  quantity: number;
  price: number;
  notional: number;
  filledAt: string | null;
  liquidityType: string;
};

@Component({
  selector: 'app-portfolio-overview',
  standalone: true,
  imports: [
    CommonModule,
    AppIconComponent,
    ChartCardComponent,
    DataTableComponent,
    MetricCardComponent,
  ],
  template: `
    <div class="page-shell">
      <section class="page-header">
        <div>
          <p class="page-header__eyebrow">Execution</p>
          <h1 class="page-header__title">Portfolio & Risk</h1>
          <p class="page-header__description">
            Monitor live capital, account exposure, and position concentration
            across active paper or live sessions. The top of the page is the
            real aggregate book, and the history section now pulls from the
            persisted live-session ledger.
          </p>
        </div>

        @if (summary(); as portfolio) {
          <div class="page-header__actions chip-row">
            <span class="chip">
              <app-icon name="portfolio" [size]="14"></app-icon>
              {{ portfolio.numAccounts }} linked accounts
            </span>
            <span class="chip">
              <app-icon name="strategy" [size]="14"></app-icon>
              {{ portfolio.numActiveSessions }} active sessions
            </span>
            <span class="chip">
              <app-icon name="trade" [size]="14"></app-icon>
              {{ portfolio.numPositions }} open positions
            </span>
          </div>
        }
      </section>

      @switch (viewState().status) {
        @case ('loading') {
          <section class="portfolio-state surface-card">
            <div class="portfolio-state__icon">
              <app-icon name="portfolio" [size]="20"></app-icon>
            </div>
            <div>
              <h3>Loading live portfolio state</h3>
              <p>Pulling account balances, exposure, and current broker positions.</p>
            </div>
          </section>
        }

        @case ('error') {
          <section class="portfolio-state portfolio-state--warning surface-card">
            <div class="portfolio-state__icon">
              <app-icon name="alert" [size]="20"></app-icon>
            </div>
            <div>
              <h3>Portfolio data is temporarily unavailable</h3>
              <p>{{ viewState().error }}</p>
            </div>
          </section>
        }

        @default {
          @if (hasLivePortfolio()) {
            <section class="metric-grid">
              @for (metric of metrics(); track metric.label) {
                <app-metric-card
                  [label]="metric.label"
                  [value]="metric.value"
                  [caption]="metric.caption"
                  [helper]="metric.helper"
                  [delta]="metric.delta"
                  [deltaTone]="metric.deltaTone"
                  [icon]="metric.icon"
                ></app-metric-card>
              }
            </section>

            @if (sessionChoices().length > 0) {
              <section class="portfolio-session-bar surface-card">
                <div>
                  <p class="portfolio-session-bar__eyebrow">Persisted Ledger</p>
                  <h3>Selected Session History</h3>
                  <p class="portfolio-session-bar__copy">
                    The aggregate portfolio is still deduplicated across
                    accounts, but the time-series below is tied to one live
                    session at a time so the history stays truthful.
                  </p>
                </div>

                <div class="portfolio-session-bar__chips">
                  @for (session of sessionChoices(); track session.id) {
                    <button
                      type="button"
                      class="portfolio-session-chip"
                      [class.portfolio-session-chip--active]="selectedSession()?.id === session.id"
                      (click)="selectSession(session.id)"
                    >
                      {{ sessionChipLabel(session) }}
                    </button>
                  }
                </div>

                @if (selectedSession(); as session) {
                  <p class="portfolio-session-bar__meta">
                    Showing persisted snapshots and fills for
                    {{ sessionRuntimeLabel(session) }}.
                  </p>
                }
              </section>
            }

            <section class="content-grid portfolio-grid">
              <div class="portfolio-grid__equity">
                <app-chart-card
                  title="Account Equity"
                  subtitle="Net liquidation by linked broker account."
                  type="bar"
                  [data]="accountEquityChartData()"
                  [options]="barChartOptions"
                  height="18rem"
                ></app-chart-card>
              </div>

              <div class="portfolio-grid__allocation">
                <app-chart-card
                  title="Capital Allocation"
                  subtitle="Cash and deployed sleeves right now."
                  type="doughnut"
                  [data]="allocationChartData()"
                  [options]="allocationOptions"
                  height="18rem"
                ></app-chart-card>
              </div>

              <div class="portfolio-grid__summary surface-card">
                <div class="section-heading">
                  <h3 class="section-heading__title">Risk Summary</h3>
                  <span class="section-heading__meta">Live aggregate view</span>
                </div>

                <div class="summary-list">
                  <div class="summary-row">
                    <span>Gross market value</span>
                    <strong>{{ formatCurrency(summaryValue()?.totalGrossMarketValue ?? 0) }}</strong>
                  </div>
                  <div class="summary-row">
                    <span>Net market value</span>
                    <strong>{{ formatSignedCurrency(summaryValue()?.totalNetMarketValue ?? 0) }}</strong>
                  </div>
                  <div class="summary-row">
                    <span>Cash buffer</span>
                    <strong>{{ formatCurrency(summaryValue()?.totalCash ?? 0) }}</strong>
                  </div>
                  <div class="summary-row">
                    <span>Buying power</span>
                    <strong>{{ formatCurrency(summaryValue()?.totalBuyingPower ?? 0) }}</strong>
                  </div>
                  <div class="summary-row">
                    <span>Largest position</span>
                    <strong>{{ largestPositionLabel() }}</strong>
                  </div>
                  <div class="summary-row">
                    <span>Broker health</span>
                    <strong
                      [class.warning]="(summaryValue()?.brokerErrorCount ?? 0) > 0"
                    >
                      {{ brokerHealthLabel() }}
                    </strong>
                  </div>
                </div>

                <div class="portfolio-note">
                  <app-icon name="clock" [size]="14"></app-icon>
                  <span>
                    Aggregate balances and exposure above are live and
                    deduplicated across accounts. The historical charts below
                    are session-level so the persisted ledger stays truthful
                    while we build a proper cross-account history layer.
                  </span>
                </div>
              </div>

              <div class="portfolio-grid__exposure">
                <app-chart-card
                  title="Account Exposure"
                  subtitle="Gross versus net exposure by account."
                  type="bar"
                  [data]="accountExposureChartData()"
                  [options]="exposureOptions"
                  height="18rem"
                ></app-chart-card>
              </div>

              <div class="portfolio-grid__history">
                <app-chart-card
                  title="Session Equity Curve"
                  [subtitle]="sessionHistorySubtitle()"
                  type="line"
                  [data]="sessionEquityChartData()"
                  [options]="historyOptions"
                  height="18rem"
                ></app-chart-card>
              </div>

              <div class="portfolio-grid__drawdown">
                <app-chart-card
                  title="Session Drawdown"
                  subtitle="Peak-to-current drawdown from the persisted snapshot stream."
                  type="line"
                  [data]="sessionDrawdownChartData()"
                  [options]="drawdownOptions"
                  height="18rem"
                ></app-chart-card>
              </div>

              <div class="portfolio-grid__accounts">
                <app-data-table
                  title="Linked Accounts"
                  subtitle="Broker account balances, open inventory, and routing pressure."
                  [columns]="accountColumns"
                  [rows]="accountRows()"
                  [pageSize]="4"
                  [filterKeys]="['accountId', 'broker', 'linkedStrategiesDisplay', 'status']"
                  emptyTitle="No linked accounts"
                  emptyDescription="Start a paper or live session to populate account coverage."
                ></app-data-table>
              </div>

              <div class="portfolio-grid__fills">
                <app-data-table
                  title="Session Fill Ledger"
                  [subtitle]="sessionFillSubtitle()"
                  [columns]="fillColumns"
                  [rows]="fillRows()"
                  [pageSize]="6"
                  [filterKeys]="['symbol', 'side', 'liquidityType']"
                  emptyTitle="No persisted fills yet"
                  emptyDescription="Once routed orders start filling, the observed execution ledger for the selected session will appear here."
                ></app-data-table>
              </div>

              <div class="portfolio-grid__positions">
                <app-data-table
                  title="Live Positions"
                  subtitle="Current broker inventory across all linked accounts."
                  [columns]="positionColumns"
                  [rows]="positionRows()"
                  [pageSize]="8"
                  [filterKeys]="['symbol', 'strategy', 'account', 'assetClass', 'status']"
                  emptyTitle="No live positions"
                  emptyDescription="Positions will appear once an active session holds inventory."
                ></app-data-table>
              </div>
            </section>
          } @else {
            <section class="portfolio-state surface-card">
              <div class="portfolio-state__icon">
                <app-icon name="portfolio" [size]="20"></app-icon>
              </div>
              <div>
                <h3>No live portfolio data yet</h3>
                <p>
                  This screen is wired to real account data now. Start a paper
                  or live strategy session and the portfolio, allocation, and
                  risk views will populate automatically.
                </p>
              </div>
            </section>
          }
        }
      }
    </div>
  `,
  styles: [`
    .portfolio-grid__equity {
      grid-column: span 7;
    }

    .portfolio-grid__allocation,
    .portfolio-grid__summary,
    .portfolio-grid__accounts,
    .portfolio-grid__drawdown {
      grid-column: span 5;
      min-width: 0;
    }

    .portfolio-grid__exposure,
    .portfolio-grid__history,
    .portfolio-grid__fills {
      grid-column: span 7;
      min-width: 0;
    }

    .portfolio-grid__positions {
      grid-column: span 12;
      min-width: 0;
    }

    .portfolio-session-bar {
      display: flex;
      flex-direction: column;
      gap: 0.9rem;
      margin: 1rem 0 1.15rem;
      padding: 1.15rem 1.25rem;
    }

    .portfolio-session-bar h3 {
      color: var(--text-strong);
      font-size: 1rem;
      margin: 0;
    }

    .portfolio-session-bar__eyebrow {
      color: var(--accent-300);
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      margin: 0 0 0.2rem;
      text-transform: uppercase;
    }

    .portfolio-session-bar__copy,
    .portfolio-session-bar__meta {
      color: var(--text-muted);
      margin: 0;
    }

    .portfolio-session-bar__chips {
      display: flex;
      flex-wrap: wrap;
      gap: 0.55rem;
    }

    .portfolio-session-chip {
      background: color-mix(in srgb, var(--surface-4) 76%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 999px;
      color: var(--text-main);
      cursor: pointer;
      font: inherit;
      padding: 0.55rem 0.8rem;
    }

    .portfolio-session-chip--active {
      background: rgba(123, 223, 242, 0.12);
      border-color: rgba(123, 223, 242, 0.28);
      color: var(--accent-300);
    }

    .portfolio-grid__summary {
      background: linear-gradient(180deg, color-mix(in srgb, var(--surface-2) 92%, transparent), color-mix(in srgb, var(--surface-3) 88%, transparent));
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-xl);
      box-shadow: var(--shadow-soft);
      display: flex;
      flex-direction: column;
      gap: 1rem;
      padding: 1.2rem 1.25rem;
    }

    .summary-list {
      display: flex;
      flex-direction: column;
      gap: 0.9rem;
    }

    .summary-row {
      align-items: center;
      display: flex;
      gap: 1rem;
      justify-content: space-between;
    }

    .summary-row span {
      color: var(--text-muted);
      font-size: 0.84rem;
    }

    .summary-row strong {
      color: var(--text-strong);
      font-size: 0.95rem;
      text-align: right;
    }

    .summary-row strong.warning {
      color: var(--warning-300, #f7bf53);
    }

    .portfolio-note {
      align-items: flex-start;
      background: color-mix(in srgb, var(--surface-4) 76%, transparent);
      border: 1px solid color-mix(in srgb, var(--border-subtle) 80%, transparent);
      border-radius: 1rem;
      color: var(--text-muted);
      display: flex;
      gap: 0.65rem;
      padding: 0.85rem 0.95rem;
    }

    .portfolio-note span {
      font-size: 0.82rem;
      line-height: 1.45;
    }

    .portfolio-state {
      align-items: center;
      display: flex;
      gap: 1rem;
      margin-top: 1rem;
      padding: 1.25rem;
    }

    .portfolio-state--warning {
      border-color: color-mix(in srgb, var(--negative-300) 28%, var(--border-subtle));
    }

    .portfolio-state h3 {
      color: var(--text-strong);
      font-size: 1rem;
      margin: 0;
    }

    .portfolio-state p {
      color: var(--text-muted);
      margin: 0.4rem 0 0;
      max-width: 40rem;
    }

    .portfolio-state__icon {
      align-items: center;
      background: color-mix(in srgb, var(--surface-4) 82%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 1rem;
      color: var(--accent-300);
      display: inline-flex;
      height: 2.6rem;
      justify-content: center;
      width: 2.6rem;
    }

    @media (max-width: 1200px) {
      .portfolio-grid__equity,
      .portfolio-grid__allocation,
      .portfolio-grid__summary,
      .portfolio-grid__exposure,
      .portfolio-grid__history,
      .portfolio-grid__drawdown,
      .portfolio-grid__accounts,
      .portfolio-grid__fills {
        grid-column: span 12;
      }
    }
  `],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class PortfolioOverviewComponent {
  private readonly portfolioService = inject(PortfolioService);
  private readonly strategyRuntimeService = inject(StrategyRuntimeService);
  private readonly selectedSessionOverride$ = new BehaviorSubject<string | null>(null);

  private readonly portfolioBase$ = timer(0, 15000).pipe(
    switchMap(() =>
      forkJoin({
        summary: this.portfolioService.getSummary(),
        sessions: this.strategyRuntimeService.getLiveSessions().pipe(
          catchError(() => of<StrategyRuntimeSession[]>([])),
        ),
      }),
    ),
    shareReplay({ bufferSize: 1, refCount: true }),
  );

  readonly viewState = toSignal(
    combineLatest([
      this.portfolioBase$,
      this.selectedSessionOverride$.pipe(startWith<string | null>(null)),
    ]).pipe(
      switchMap(([{ summary, sessions }, selectedSessionId]) => {
        const selectedSession = this.resolveSelectedSession(
          summary,
          sessions,
          selectedSessionId,
        );
        const history$ = selectedSession
          ? forkJoin({
              snapshots: this.portfolioService.getSessionSnapshots(selectedSession.id, 180).pipe(
                catchError(() => of<StrategyRuntimeSnapshot[]>([])),
              ),
              fills: this.portfolioService.getSessionTrades(selectedSession.id, 60).pipe(
                catchError(() => of<StrategyRuntimeFill[]>([])),
              ),
            })
          : of({
              snapshots: [] as StrategyRuntimeSnapshot[],
              fills: [] as StrategyRuntimeFill[],
            });

        return history$.pipe(
          map(
            ({ snapshots, fills }): PortfolioViewState => ({
              status: 'ready',
              summary,
              sessions,
              selectedSession,
              snapshots,
              fills,
              error: null,
            }),
          ),
        );
      }),
      catchError(() =>
        of<PortfolioViewState>({
          status: 'error',
          summary: null,
          sessions: [],
          selectedSession: null,
          snapshots: [],
          fills: [],
          error:
            'The portfolio API did not return a valid live account snapshot. Check the running session and broker connection, then try again.',
        }),
      ),
      startWith<PortfolioViewState>({
        status: 'loading',
        summary: null,
        sessions: [],
        selectedSession: null,
        snapshots: [],
        fills: [],
        error: null,
      }),
    ),
    {
      initialValue: {
        status: 'loading',
        summary: null,
        sessions: [],
        selectedSession: null,
        snapshots: [],
        fills: [],
        error: null,
      } satisfies PortfolioViewState,
    },
  );

  readonly summary = computed(() => {
    const state = this.viewState();
    return state.status === 'ready' ? state.summary : null;
  });

  readonly summaryValue = computed(() => this.summary());
  readonly selectedSession = computed(() => {
    const state = this.viewState();
    return state.status === 'ready' ? state.selectedSession : null;
  });
  readonly sessionChoices = computed(() => {
    const state = this.viewState();
    return state.status === 'ready'
      ? this.ledgerCandidateSessions(state.summary, state.sessions)
      : [];
  });
  readonly sessionSnapshots = computed(() => {
    const state = this.viewState();
    return state.status === 'ready' ? state.snapshots : [];
  });
  readonly sessionFills = computed(() => {
    const state = this.viewState();
    return state.status === 'ready' ? state.fills : [];
  });
  readonly hasLivePortfolio = computed(
    () =>
      (this.summaryValue()?.numAccounts ?? 0) > 0 ||
      (this.summaryValue()?.numPositions ?? 0) > 0,
  );

  readonly metrics = computed<PortfolioMetric[]>(() => {
    const summary = this.summaryValue();
    if (!summary) {
      return [];
    }

    return [
      {
        label: 'Total Equity',
        value: this.formatCompactCurrency(summary.totalEquity),
        caption: `${summary.numAccounts} linked accounts`,
        delta: this.formatSignedCurrency(summary.totalUnrealizedPnl),
        deltaTone: summary.totalUnrealizedPnl >= 0 ? 'positive' : 'negative',
        helper: 'Live net liquidation value',
        icon: 'portfolio' as const,
      },
      {
        label: 'Today P&L',
        value: this.formatSignedCurrency(summary.todayPnl),
        caption: 'Since first local snapshot today',
        helper: 'Current day mark-to-market change',
        delta: this.formatSignedPercent(summary.todayReturnPct),
        deltaTone:
          summary.todayPnl > 0
            ? 'positive'
            : summary.todayPnl < 0
              ? 'negative'
              : 'neutral',
        icon: 'chart' as const,
      },
      {
        label: 'Today Return',
        value: this.formatSignedPercent(summary.todayReturnPct),
        caption: 'Since first local snapshot today',
        helper: 'Current day return',
        delta: this.formatSignedCurrency(summary.todayPnl),
        deltaTone:
          summary.todayReturnPct > 0
            ? 'positive'
            : summary.todayReturnPct < 0
              ? 'negative'
              : 'neutral',
        icon: 'chart' as const,
      },
      {
        label: 'Avg Daily P&L',
        value: this.formatSignedCurrency(summary.avgDailyProfit),
        caption: this.dailyObservationCaption(summary.dailyObservationCount),
        helper: 'Average close-to-close equity change',
        delta: this.formatSignedPercent(summary.avgDailyReturnPct),
        deltaTone:
          summary.avgDailyProfit > 0
            ? 'positive'
            : summary.avgDailyProfit < 0
              ? 'negative'
              : 'neutral',
        icon: 'chart' as const,
      },
      {
        label: 'Avg Daily Return',
        value: this.formatSignedPercent(summary.avgDailyReturnPct),
        caption: this.dailyObservationCaption(summary.dailyObservationCount),
        helper: 'Average close-to-close return',
        delta: this.formatSignedCurrency(summary.avgDailyProfit),
        deltaTone:
          summary.avgDailyReturnPct > 0
            ? 'positive'
            : summary.avgDailyReturnPct < 0
              ? 'negative'
              : 'neutral',
        icon: 'chart' as const,
      },
      {
        label: 'Gross Exposure',
        value: this.formatPercent(summary.grossExposurePct),
        caption: this.formatCompactCurrency(summary.totalGrossMarketValue),
        helper: 'Portfolio gross market value',
        delta: this.formatPercent(summary.netExposurePct),
        deltaTone: 'neutral' as const,
        icon: 'risk' as const,
      },
      {
        label: 'Open Positions',
        value: this.formatInteger(summary.numPositions),
        caption: `${summary.numOpenOrders} working orders`,
        helper: 'Current broker inventory',
        delta: this.largestPositionShortLabel(),
        deltaTone: 'neutral' as const,
        icon: 'trade' as const,
      },
      {
        label: 'Cash Buffer',
        value: this.formatCompactCurrency(summary.totalCash),
        caption: this.formatPercent(
          summary.totalEquity > 0
            ? (summary.totalCash / summary.totalEquity) * 100
            : 0,
        ),
        helper: 'Cash as share of total equity',
        delta: this.formatCompactCurrency(summary.totalBuyingPower),
        deltaTone: 'neutral' as const,
        icon: 'chart' as const,
      },
      {
        label: 'Broker Health',
        value:
          summary.brokerErrorCount > 0
            ? `${summary.brokerErrorCount} issue${summary.brokerErrorCount === 1 ? '' : 's'}`
            : 'Healthy',
        caption: `${summary.numActiveSessions} active sessions`,
        helper: 'Runtime account connectivity',
        delta: `${summary.numAccounts - summary.brokerErrorCount}/${summary.numAccounts || 0} clean`,
        deltaTone: summary.brokerErrorCount > 0 ? 'negative' : 'positive',
        icon: 'alert' as const,
      },
    ];
  });

  readonly accountColumns: DataTableColumn[] = [
    { key: 'accountId', label: 'Account', sortable: true },
    { key: 'broker', label: 'Broker', sortable: true },
    { key: 'status', label: 'Status', type: 'status' },
    { key: 'linkedSessionCount', label: 'Sessions', type: 'number', align: 'right', sortable: true },
    { key: 'linkedStrategiesDisplay', label: 'Strategies' },
    { key: 'equity', label: 'Equity', type: 'currency', align: 'right', sortable: true },
    { key: 'cash', label: 'Cash', type: 'currency', align: 'right', sortable: true },
    { key: 'grossExposurePct', label: 'Gross %', type: 'percent', percentScale: 'whole', align: 'right', sortable: true },
    { key: 'openPositionCount', label: 'Pos', type: 'number', align: 'right', sortable: true },
    { key: 'openOrderCount', label: 'Orders', type: 'number', align: 'right', sortable: true },
  ];

  readonly positionColumns: DataTableColumn[] = [
    { key: 'symbol', label: 'Symbol', sortable: true },
    { key: 'assetClass', label: 'Asset' },
    { key: 'side', label: 'Side' },
    { key: 'strategy', label: 'Strategy' },
    { key: 'account', label: 'Account' },
    { key: 'quantity', label: 'Qty', type: 'number', align: 'right', sortable: true },
    { key: 'markPrice', label: 'Mark', type: 'currency', align: 'right', sortable: true },
    { key: 'marketValue', label: 'Value', type: 'currency', align: 'right', sortable: true },
    { key: 'exposurePct', label: 'Weight', type: 'percent', percentScale: 'whole', align: 'right', sortable: true },
    { key: 'pnlPct', label: 'P&L %', type: 'trend', align: 'right', sortable: true },
    { key: 'pnlValue', label: 'P&L $', type: 'currency', align: 'right', sortable: true },
    { key: 'status', label: 'Status', type: 'status' },
  ];

  readonly fillColumns: DataTableColumn[] = [
    { key: 'filledAt', label: 'Time', type: 'datetime', sortable: true },
    { key: 'symbol', label: 'Symbol', sortable: true },
    { key: 'side', label: 'Side' },
    { key: 'quantity', label: 'Qty', type: 'number', align: 'right', sortable: true },
    { key: 'price', label: 'Price', type: 'currency', align: 'right', sortable: true },
    { key: 'notional', label: 'Notional', type: 'currency', align: 'right', sortable: true },
    { key: 'liquidityType', label: 'Liquidity' },
  ];

  readonly accountRows = computed(() =>
    (this.summaryValue()?.accounts ?? []).map((account) => ({
      ...account,
      linkedStrategiesDisplay:
        account.linkedStrategies.length > 0
          ? account.linkedStrategies.join(', ')
          : 'No linked strategies',
    })),
  );

  readonly positionRows = computed(() =>
    (this.summaryValue()?.positions ?? []).map((position, index) => ({
      ...position,
      id: `${position.account}-${position.symbol}-${index}`,
    })),
  );

  readonly fillRows = computed<PortfolioFillRow[]>(() =>
    [...this.sessionFills()]
      .sort((left, right) =>
        (right.filledAt ?? right.observedAt ?? '').localeCompare(
          left.filledAt ?? left.observedAt ?? '',
        ),
      )
      .map((fill) => ({
        id: fill.id,
        symbol: fill.symbol,
        side: String(fill.side || '').toUpperCase(),
        quantity: fill.quantity,
        price: fill.price,
        notional: fill.notional,
        filledAt: fill.filledAt ?? fill.observedAt,
        liquidityType: fill.liquidityType ?? 'Unknown',
      })),
  );

  readonly accountEquityChartData = computed<ChartData<'bar'>>(() => ({
    labels: (this.summaryValue()?.accounts ?? []).map((account) =>
      this.accountLabel(account.accountId, account.paperTrading),
    ),
    datasets: [
      {
        data: (this.summaryValue()?.accounts ?? []).map((account) => account.equity),
        backgroundColor: 'rgba(123, 223, 242, 0.74)',
        borderColor: '#7bdff2',
        borderRadius: 10,
        borderWidth: 1,
        label: 'Equity',
      },
    ],
  }));

  readonly accountExposureChartData = computed<ChartData<'bar'>>(() => ({
    labels: (this.summaryValue()?.accounts ?? []).map((account) =>
      this.accountLabel(account.accountId, account.paperTrading),
    ),
    datasets: [
      {
        data: (this.summaryValue()?.accounts ?? []).map((account) => account.grossExposurePct),
        backgroundColor: 'rgba(95, 226, 161, 0.74)',
        borderColor: '#5fe2a1',
        borderRadius: 10,
        borderWidth: 1,
        label: 'Gross %',
      },
      {
        data: (this.summaryValue()?.accounts ?? []).map((account) => account.netExposurePct),
        backgroundColor: 'rgba(247, 191, 83, 0.66)',
        borderColor: '#f7bf53',
        borderRadius: 10,
        borderWidth: 1,
        label: 'Net %',
      },
    ],
  }));

  readonly allocationChartData = computed<ChartData<'doughnut'>>(() => ({
    labels: (this.summaryValue()?.allocation ?? []).map((slice) => slice.label),
    datasets: [
      {
        data: (this.summaryValue()?.allocation ?? []).map((slice) => slice.value),
        backgroundColor: ['#7bdff2', '#5fe2a1', '#f7bf53', '#4f5f8f', '#ff7f8f'],
        borderWidth: 0,
      },
    ],
  }));

  readonly sessionEquityChartData = computed<ChartData<'line'>>(() => ({
    labels: this.sessionSnapshots().map((snapshot) => this.formatHistoryLabel(snapshot.snapshotAt)),
    datasets: [
      {
        data: this.sessionSnapshots().map((snapshot) => snapshot.equity),
        borderColor: '#7bdff2',
        backgroundColor: 'rgba(123, 223, 242, 0.16)',
        fill: true,
        pointRadius: 0,
        pointHoverRadius: 3,
        tension: 0.28,
      },
    ],
  }));

  readonly sessionDrawdownChartData = computed<ChartData<'line'>>(() => ({
    labels: this.sessionSnapshots().map((snapshot) => this.formatHistoryLabel(snapshot.snapshotAt)),
    datasets: [
      {
        data: this.buildDrawdownSeries(this.sessionSnapshots()),
        borderColor: '#ff7f8f',
        backgroundColor: 'rgba(255, 127, 143, 0.14)',
        fill: true,
        pointRadius: 0,
        pointHoverRadius: 3,
        tension: 0.22,
      },
    ],
  }));

  readonly barChartOptions: ChartOptions<'bar'> = {
    plugins: {
      legend: {
        display: false,
      },
    },
  };

  readonly allocationOptions: ChartOptions<'doughnut'> = {
    cutout: '68%',
    plugins: {
      legend: {
        display: true,
        position: 'bottom' as const,
      },
    },
  };

  readonly exposureOptions: ChartOptions<'bar'> = {
    plugins: {
      legend: {
        display: true,
        position: 'bottom' as const,
      },
    },
  };

  readonly historyOptions: ChartOptions<'line'> = {
    plugins: {
      legend: {
        display: false,
      },
    },
  };

  readonly drawdownOptions: ChartOptions<'line'> = {
    plugins: {
      legend: {
        display: false,
      },
    },
    scales: {
      y: {
        ticks: {
          callback: (value) => `${value}%`,
        },
      },
    },
  };

  selectSession(sessionId: string): void {
    this.selectedSessionOverride$.next(sessionId);
  }

  sessionHistorySubtitle(): string {
    const session = this.selectedSession();
    const snapshots = this.sessionSnapshots();
    if (!session) {
      return 'Start a live or paper session to build a persisted equity ledger here.';
    }
    if (snapshots.length === 0) {
      return `Waiting for persisted snapshots from ${this.sessionRuntimeLabel(session)}.`;
    }
    const lastSnapshot = snapshots.at(-1);
    return `${this.sessionRuntimeLabel(session)} · ${snapshots.length} snapshots · Last update ${this.formatHistoryLabel(lastSnapshot?.snapshotAt ?? null)}`;
  }

  sessionFillSubtitle(): string {
    const session = this.selectedSession();
    if (!session) {
      return 'Select a live session to inspect recent execution history.';
    }
    return `${this.sessionRuntimeLabel(session)} · ${this.sessionFills().length} observed fills`;
  }

  sessionChipLabel(session: StrategyRuntimeSession): string {
    const accountId = session.brokerConnection?.accountId ?? 'Session';
    return `${accountId} · ${String(session.mode || '').replace('_', ' ')}`;
  }

  sessionRuntimeLabel(session: StrategyRuntimeSession): string {
    const broker = session.brokerConnection?.broker?.toUpperCase() ?? 'Broker';
    const accountId = session.brokerConnection?.accountId ?? 'Unknown account';
    return `${broker} ${accountId} · ${session.status}`;
  }

  largestPositionLabel(): string {
    const largest = this.summaryValue()?.largestPosition;
    if (!largest) {
      return 'No concentration yet';
    }
    return `${largest.symbol} · ${this.formatPercent(largest.weightPct)}`;
  }

  largestPositionShortLabel(): string {
    const largest = this.summaryValue()?.largestPosition;
    if (!largest) {
      return 'No lead position';
    }
    return `${largest.symbol} ${this.formatPercent(largest.weightPct)}`;
  }

  dailyObservationCaption(count: number): string {
    if (count <= 0) {
      return 'Awaiting daily ledger history';
    }
    return `Based on ${count} daily close${count === 1 ? '' : 's'}`;
  }

  brokerHealthLabel(): string {
    const summary = this.summaryValue();
    if (!summary || summary.numAccounts === 0) {
      return 'No linked accounts';
    }
    if (summary.brokerErrorCount === 0) {
      return 'All accounts healthy';
    }
    return `${summary.brokerErrorCount} account issue${summary.brokerErrorCount === 1 ? '' : 's'}`;
  }

  accountLabel(accountId: string, paperTrading: boolean): string {
    return paperTrading ? `${accountId} (paper)` : accountId;
  }

  private resolveSelectedSession(
    summary: PortfolioSummary,
    sessions: StrategyRuntimeSession[],
    overrideId: string | null,
  ): StrategyRuntimeSession | null {
    const candidateSessions = this.ledgerCandidateSessions(summary, sessions);

    if (candidateSessions.length === 0) {
      return null;
    }

    if (overrideId) {
      const overridden = candidateSessions.find((session) => session.id === overrideId);
      if (overridden) {
        return overridden;
      }
    }

    for (const account of summary.accounts) {
      const matchingSession = candidateSessions.find(
        (session) => session.brokerConnectionId === account.connectionId,
      );
      if (matchingSession) {
        return matchingSession;
      }
    }

    return candidateSessions[0] ?? null;
  }

  private ledgerCandidateSessions(
    summary: PortfolioSummary,
    sessions: StrategyRuntimeSession[],
  ): StrategyRuntimeSession[] {
    const activeConnectionIds = new Set(summary.accounts.map((account) => account.connectionId));
    return sessions
      .filter((session) => activeConnectionIds.has(session.brokerConnectionId))
      .sort((left, right) => {
        const statusRank = this.sessionStatusRank(right.status) - this.sessionStatusRank(left.status);
        if (statusRank !== 0) {
          return statusRank;
        }
        return (right.startedAt ?? '').localeCompare(left.startedAt ?? '');
      });
  }

  private sessionStatusRank(status: string): number {
    switch (status) {
      case 'active':
        return 5;
      case 'starting':
        return 4;
      case 'paused':
        return 3;
      case 'error':
        return 2;
      default:
        return 1;
    }
  }

  private buildDrawdownSeries(snapshots: StrategyRuntimeSnapshot[]): number[] {
    let peak = 0;
    return snapshots.map((snapshot) => {
      const equity = snapshot.equity;
      peak = Math.max(peak, equity);
      if (peak <= 0) {
        return 0;
      }
      return Number((((equity - peak) / peak) * 100).toFixed(2));
    });
  }

  private formatHistoryLabel(value: string | null): string {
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
    }).format(date);
  }

  formatCurrency(value: number): string {
    return new Intl.NumberFormat('en-US', {
      currency: 'USD',
      maximumFractionDigits: 0,
      style: 'currency',
    }).format(value);
  }

  formatCompactCurrency(value: number): string {
    return new Intl.NumberFormat('en-US', {
      currency: 'USD',
      maximumFractionDigits: 1,
      notation: Math.abs(value) >= 1000 ? 'compact' : 'standard',
      style: 'currency',
    }).format(value);
  }

  formatInteger(value: number): string {
    return new Intl.NumberFormat('en-US', {
      maximumFractionDigits: 0,
    }).format(value);
  }

  formatPercent(value: number): string {
    return `${new Intl.NumberFormat('en-US', {
      maximumFractionDigits: 1,
      minimumFractionDigits: 1,
    }).format(value)}%`;
  }

  formatSignedPercent(value: number): string {
    const formatted = this.formatPercent(Math.abs(value));
    return value > 0 ? `+${formatted}` : value < 0 ? `-${formatted}` : formatted;
  }

  formatSignedCurrency(value: number): string {
    const formatted = new Intl.NumberFormat('en-US', {
      currency: 'USD',
      maximumFractionDigits: 0,
      style: 'currency',
    }).format(Math.abs(value));
    return value > 0 ? `+${formatted}` : value < 0 ? `-${formatted}` : formatted;
  }
}
