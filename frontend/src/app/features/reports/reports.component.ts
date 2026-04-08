import { CommonModule } from '@angular/common';
import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { toSignal } from '@angular/core/rxjs-interop';
import { ChartData } from 'chart.js';
import { catchError, combineLatest, forkJoin, map, of, shareReplay, switchMap, timer } from 'rxjs';
import { BacktestService } from '../../core/services/backtest.service';
import { PortfolioService } from '../../core/services/portfolio.service';
import { StrategyRuntimeService } from '../../core/services/strategy-runtime.service';
import { StrategyService } from '../../core/services/strategy.service';
import { BacktestJob, BacktestResult } from '../../shared/models/backtest.model';
import { PortfolioSummary } from '../../shared/models/portfolio.model';
import {
  StrategyRuntimeFill,
  StrategyRuntimeSession,
  StrategyRuntimeSnapshot,
} from '../../shared/models/strategy-runtime.model';
import { Strategy } from '../../shared/models/strategy.model';
import { ChartCardComponent } from '../../shared/ui/chart-card.component';
import {
  DataTableColumn,
  DataTableComponent,
} from '../../shared/ui/data-table.component';
import { MetricCardComponent } from '../../shared/ui/metric-card.component';

type ReportsMetric = {
  label: string;
  value: string;
  caption: string;
  delta: string;
  deltaTone: 'positive' | 'negative' | 'neutral';
  icon: 'portfolio' | 'report' | 'risk' | 'trade' | 'chart';
};

type ReportExecutionRow = {
  id: string;
  symbol: string;
  side: string;
  quantity: number;
  price: number;
  notional: number;
  liquidityType: string;
  strategy: string;
  filledAt: string | null;
};

type StrategyPerformanceRow = {
  strategyId: string;
  strategyLabel: string;
  completedAt: string | null;
  totalReturnPct: number;
};

type ReportsState = {
  summary: PortfolioSummary | null;
  selectedSession: StrategyRuntimeSession | null;
  snapshots: StrategyRuntimeSnapshot[];
  fills: StrategyRuntimeFill[];
  strategyPerformance: StrategyPerformanceRow[];
  strategiesById: Map<string, Strategy>;
};

@Component({
  selector: 'app-reports',
  standalone: true,
  imports: [
    CommonModule,
    ChartCardComponent,
    DataTableComponent,
    MetricCardComponent,
  ],
  template: `
    <div class="page-shell">
      <section class="page-header">
        <div>
          <p class="page-header__eyebrow">Control</p>
          <h1 class="page-header__title">Reporting</h1>
          <p class="page-header__description">
            Review live portfolio history, recent execution, and the latest
            completed backtest outcomes without mixing mock metrics into the
            decision loop.
          </p>
        </div>
        <div class="page-header__actions">
          <span class="chip">{{ selectedSessionLabel() }}</span>
          <span class="chip">{{ strategyPerformance().length }} completed strategy summaries</span>
          <span class="chip">{{ executionRows().length }} recent fills</span>
        </div>
      </section>

      <section class="metric-grid">
        @for (metric of metrics(); track metric.label) {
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

      <section class="content-grid">
        <div class="report-chart">
          <app-chart-card
            title="Portfolio Performance"
            subtitle="Persisted equity path for the selected live session."
            [data]="equityChartData()"
            height="18rem"
          ></app-chart-card>
        </div>

        <div class="report-chart">
          <app-chart-card
            title="Drawdown & Recovery"
            subtitle="Session-level drawdown derived from the persisted equity ledger."
            [data]="drawdownChartData()"
            height="18rem"
          ></app-chart-card>
        </div>

        <div class="report-chart full-width">
          <app-chart-card
            title="Performance by Strategy"
            subtitle="Latest completed backtest result per strategy."
            type="bar"
            [data]="strategyChartData()"
            height="18rem"
          ></app-chart-card>
        </div>

        <div class="full-width">
          <app-data-table
            title="Recent Execution Activity"
            subtitle="Observed fills from the current live runtime sessions."
            [columns]="executionColumns"
            [rows]="executionRows()"
            [pageSize]="8"
            [filterKeys]="['symbol', 'side', 'strategy', 'liquidityType']"
            emptyTitle="No fills recorded yet"
            emptyDescription="Recent execution activity will appear here once routed orders start filling."
          ></app-data-table>
        </div>
      </section>
    </div>
  `,
  styles: [`
    .report-chart {
      grid-column: span 6;
    }

    .full-width {
      grid-column: span 12;
    }

    @media (max-width: 1200px) {
      .report-chart {
        grid-column: span 12;
      }
    }
  `],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ReportsComponent {
  private readonly portfolioService = inject(PortfolioService);
  private readonly strategyRuntimeService = inject(StrategyRuntimeService);
  private readonly backtestService = inject(BacktestService);
  private readonly strategyService = inject(StrategyService);
  private readonly currencyFormatter = new Intl.NumberFormat('en-US', {
    currency: 'USD',
    maximumFractionDigits: 2,
    minimumFractionDigits: 2,
    style: 'currency',
  });
  private readonly percentFormatter = new Intl.NumberFormat('en-US', {
    maximumFractionDigits: 1,
    minimumFractionDigits: 1,
  });
  private readonly timeFormatter = new Intl.DateTimeFormat('en-US', {
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
    month: 'short',
  });

  private readonly reportsState = toSignal(
    timer(0, 30000).pipe(
      switchMap(() =>
        forkJoin({
          summary: this.portfolioService.getSummary().pipe(
            catchError(() => of(null)),
          ),
          sessions: this.strategyRuntimeService.getLiveSessions().pipe(
            catchError(() => of([] as StrategyRuntimeSession[])),
          ),
          strategies: this.strategyService.list().pipe(
            catchError(() => of([] as Strategy[])),
          ),
          completedJobs: this.backtestService.list({
            status: 'completed',
            limit: 12,
          }).pipe(
            catchError(() => of([] as BacktestJob[])),
          ),
        }).pipe(
          switchMap(({ summary, sessions, strategies, completedJobs }) => {
            const selectedSession =
              sessions.find((session) => session.status === 'active') ??
              sessions[0] ??
              null;
            const snapshots$ = selectedSession
              ? this.portfolioService.getSessionSnapshots(selectedSession.id, 180).pipe(
                  catchError(() => of([] as StrategyRuntimeSnapshot[])),
                )
              : of([] as StrategyRuntimeSnapshot[]);
            const fills$ = sessions.length
              ? forkJoin(
                  sessions.slice(0, 4).map((session) =>
                    this.portfolioService.getSessionTrades(session.id, 25).pipe(
                      catchError(() => of([] as StrategyRuntimeFill[])),
                    ),
                  ),
                ).pipe(
                  map((pages) => pages.flat()),
                )
              : of([] as StrategyRuntimeFill[]);
            const resultPairs$ = completedJobs.length
              ? forkJoin(
                  completedJobs.slice(0, 8).map((job) =>
                    this.backtestService.getResult(job.id).pipe(
                      map((result) => ({ job, result })),
                      catchError(() => of(null)),
                    ),
                  ),
                ).pipe(
                  map((pairs) =>
                    pairs.filter((pair): pair is { job: BacktestJob; result: BacktestResult } => pair !== null),
                  ),
                )
              : of([] as Array<{ job: BacktestJob; result: BacktestResult }>);

            return forkJoin({
              snapshots: snapshots$,
              fills: fills$,
              resultPairs: resultPairs$,
            }).pipe(
              map(({ snapshots, fills, resultPairs }) =>
                this.buildReportsState(summary, selectedSession, snapshots, fills, strategies, resultPairs),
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
        selectedSession: null,
        snapshots: [],
        fills: [],
        strategyPerformance: [],
        strategiesById: new Map<string, Strategy>(),
      } as ReportsState,
    },
  );

  readonly executionColumns: DataTableColumn[] = [
    { key: 'symbol', label: 'Symbol', sortable: true },
    { key: 'side', label: 'Side' },
    { key: 'quantity', label: 'Qty', type: 'number', align: 'right' },
    { key: 'price', label: 'Price', type: 'currency', align: 'right' },
    { key: 'notional', label: 'Notional', type: 'currency', align: 'right' },
    { key: 'strategy', label: 'Strategy' },
    { key: 'liquidityType', label: 'Liquidity' },
    { key: 'filledAt', label: 'Filled', type: 'datetime', align: 'right', sortable: true },
  ];

  readonly summary = computed(() => this.reportsState().summary);
  readonly selectedSession = computed(() => this.reportsState().selectedSession);
  readonly snapshots = computed(() => this.reportsState().snapshots);
  readonly strategyPerformance = computed(() => this.reportsState().strategyPerformance);
  readonly executionRows = computed<ReportExecutionRow[]>(() =>
    [...this.reportsState().fills]
      .sort((left, right) => this.parseTimestamp(right.filledAt ?? right.observedAt) - this.parseTimestamp(left.filledAt ?? left.observedAt))
      .slice(0, 20)
      .map((fill) => ({
        id: fill.id,
        symbol: fill.symbol,
        side: this.toLabelCase(fill.side || 'buy'),
        quantity: fill.quantity,
        price: fill.price,
        notional: fill.notional,
        liquidityType: fill.liquidityType ? this.toLabelCase(fill.liquidityType) : 'Unknown',
        strategy: this.resolveStrategyName(fill.strategyId),
        filledAt: fill.filledAt ?? fill.observedAt,
      })),
  );
  readonly metrics = computed<ReportsMetric[]>(() => {
    const summary = this.summary();
    if (!summary) {
      return [
        {
          label: 'Net Liquidation',
          value: '—',
          caption: 'Awaiting portfolio summary',
          delta: 'No live summary yet',
          deltaTone: 'neutral',
          icon: 'portfolio',
        },
        {
          label: 'Today P&L',
          value: '—',
          caption: 'Awaiting local trading day baseline',
          delta: 'No live summary yet',
          deltaTone: 'neutral',
          icon: 'report',
        },
        {
          label: 'Avg Daily P&L',
          value: '—',
          caption: 'Strict day-over-day metric',
          delta: 'No live summary yet',
          deltaTone: 'neutral',
          icon: 'chart',
        },
        {
          label: 'Gross Exposure',
          value: '—',
          caption: 'Deduplicated live book',
          delta: 'No live summary yet',
          deltaTone: 'neutral',
          icon: 'risk',
        },
      ];
    }

    return [
      {
        label: 'Net Liquidation',
        value: this.formatCurrency(summary.totalEquity),
        caption: `${summary.numAccounts} linked account${summary.numAccounts === 1 ? '' : 's'}`,
        delta: `${summary.numActiveSessions} active runtime session${summary.numActiveSessions === 1 ? '' : 's'}`,
        deltaTone: 'neutral',
        icon: 'portfolio',
      },
      {
        label: 'Today P&L',
        value: this.formatSignedCurrency(summary.todayPnl),
        caption: 'Since first local snapshot today',
        delta: this.formatSignedPercent(summary.todayReturnPct),
        deltaTone: summary.todayPnl > 0 ? 'positive' : summary.todayPnl < 0 ? 'negative' : 'neutral',
        icon: 'report',
      },
      {
        label: 'Avg Daily P&L',
        value: this.formatSignedCurrency(summary.avgDailyProfit),
        caption: this.dailyObservationCaption(summary.dailyObservationCount),
        delta: this.formatSignedPercent(summary.avgDailyReturnPct),
        deltaTone:
          summary.avgDailyProfit > 0 ? 'positive' : summary.avgDailyProfit < 0 ? 'negative' : 'neutral',
        icon: 'chart',
      },
      {
        label: 'Gross Exposure',
        value: this.formatPercent(summary.grossExposurePct),
        caption: `${summary.numPositions} open position${summary.numPositions === 1 ? '' : 's'}`,
        delta: `Net ${this.formatSignedPercent(summary.netExposurePct)}`,
        deltaTone: 'neutral',
        icon: 'risk',
      },
      {
        label: 'Execution Count',
        value: String(this.executionRows().length),
        caption: 'Recent observed fills',
        delta: `${this.strategyPerformance().length} completed strategy summaries`,
        deltaTone: 'neutral',
        icon: 'trade',
      },
    ];
  });
  readonly equityChartData = computed<ChartData<'line'>>(() => {
    const snapshots = this.snapshots();
    return {
      labels: snapshots.map((snapshot) => this.formatTimestamp(snapshot.snapshotAt)),
      datasets: [
        {
          data: snapshots.map((snapshot) => snapshot.equity),
          borderColor: '#39c6df',
          backgroundColor: 'rgba(57, 198, 223, 0.16)',
          fill: true,
          tension: 0.32,
          pointRadius: 0,
        },
      ],
    };
  });
  readonly drawdownChartData = computed<ChartData<'line'>>(() => {
    const snapshots = this.snapshots();
    let peak = 0;
    const drawdowns = snapshots.map((snapshot) => {
      peak = Math.max(peak, snapshot.equity);
      if (peak <= 0) {
        return 0;
      }
      return Number((((snapshot.equity - peak) / peak) * 100).toFixed(2));
    });
    return {
      labels: snapshots.map((snapshot) => this.formatTimestamp(snapshot.snapshotAt)),
      datasets: [
        {
          data: drawdowns,
          borderColor: '#ff7f8f',
          backgroundColor: 'rgba(255, 127, 143, 0.14)',
          fill: true,
          tension: 0.28,
          pointRadius: 0,
        },
      ],
    };
  });
  readonly strategyChartData = computed<ChartData<'bar'>>(() => ({
    labels: this.strategyPerformance().map((row) => row.strategyLabel),
    datasets: [
      {
        data: this.strategyPerformance().map((row) => Number(row.totalReturnPct.toFixed(2))),
        backgroundColor: ['#39c6df', '#5fe2a1', '#f7bf53', '#ff7f8f', '#7bdff2', '#8ba0ff'],
        borderRadius: 12,
      },
    ],
  }));

  selectedSessionLabel(): string {
    const session = this.selectedSession();
    if (!session) {
      return 'No live session history yet';
    }
    return `Session ${session.id.slice(0, 8)} · ${this.toLabelCase(session.status)}`;
  }

  private buildReportsState(
    summary: PortfolioSummary | null,
    selectedSession: StrategyRuntimeSession | null,
    snapshots: StrategyRuntimeSnapshot[],
    fills: StrategyRuntimeFill[],
    strategies: Strategy[],
    resultPairs: Array<{ job: BacktestJob; result: BacktestResult }>,
  ): ReportsState {
    const strategiesById = new Map(strategies.map((strategy) => [strategy.id, strategy]));
    const latestByStrategy = new Map<string, StrategyPerformanceRow>();

    for (const pair of resultPairs) {
      const current = latestByStrategy.get(pair.result.strategyId);
      const nextTime = this.parseTimestamp(pair.job.completedAt ?? pair.job.createdAt);
      const currentTime = current ? this.parseTimestamp(current.completedAt) : 0;
      if (current && currentTime >= nextTime) {
        continue;
      }
      latestByStrategy.set(pair.result.strategyId, {
        strategyId: pair.result.strategyId,
        strategyLabel: strategiesById.get(pair.result.strategyId)?.name ?? `Strategy ${pair.result.strategyId.slice(0, 8)}`,
        completedAt: pair.job.completedAt ?? pair.job.createdAt,
        totalReturnPct: pair.result.metrics.totalReturnPct,
      });
    }

    return {
      summary,
      selectedSession,
      snapshots: [...snapshots].sort((left, right) => this.parseTimestamp(left.snapshotAt) - this.parseTimestamp(right.snapshotAt)),
      fills,
      strategyPerformance: [...latestByStrategy.values()]
        .sort((left, right) => right.totalReturnPct - left.totalReturnPct)
        .slice(0, 6),
      strategiesById,
    };
  }

  private resolveStrategyName(strategyId: string | null): string {
    if (!strategyId) {
      return 'Runtime session';
    }
    return this.reportsState().strategiesById.get(strategyId)?.name ?? `Strategy ${strategyId.slice(0, 8)}`;
  }

  private toLabelCase(value: string): string {
    return value
      .replace(/_/g, ' ')
      .replace(/\b\w/g, (match) => match.toUpperCase());
  }

  private dailyObservationCaption(observations: number): string {
    if (observations <= 1) {
      return 'Waiting for a second local trading day';
    }
    return `${observations} local trading days observed`;
  }

  private formatCurrency(value: number | null | undefined): string {
    return typeof value === 'number' && Number.isFinite(value)
      ? this.currencyFormatter.format(value)
      : '—';
  }

  private formatSignedCurrency(value: number | null | undefined): string {
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      return '—';
    }
    if (value === 0) {
      return this.currencyFormatter.format(0);
    }
    return `${value > 0 ? '+' : '-'}${this.currencyFormatter.format(Math.abs(value))}`;
  }

  private formatPercent(value: number | null | undefined): string {
    return typeof value === 'number' && Number.isFinite(value)
      ? `${this.percentFormatter.format(value)}%`
      : '—';
  }

  private formatSignedPercent(value: number | null | undefined): string {
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      return '—';
    }
    if (value === 0) {
      return this.formatPercent(0);
    }
    return `${value > 0 ? '+' : '-'}${this.percentFormatter.format(Math.abs(value))}%`;
  }

  private formatTimestamp(value: string | null | undefined): string {
    const date = new Date(String(value ?? ''));
    return Number.isNaN(date.getTime()) ? '—' : this.timeFormatter.format(date);
  }

  private parseTimestamp(value: string | null | undefined): number {
    const timestamp = Date.parse(String(value ?? ''));
    return Number.isNaN(timestamp) ? 0 : timestamp;
  }
}
