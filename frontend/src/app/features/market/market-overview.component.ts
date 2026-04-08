import { CommonModule } from '@angular/common';
import {
  ChangeDetectionStrategy,
  Component,
  computed,
  effect,
  inject,
  signal,
} from '@angular/core';
import { HttpClient, HttpParams } from '@angular/common/http';
import { toSignal } from '@angular/core/rxjs-interop';
import { Store } from '@ngrx/store';
import { catchError, combineLatest, forkJoin, map, of, shareReplay, startWith, switchMap, timer } from 'rxjs';
import {
  CandlestickChartComponent,
  DEFAULT_CHART_TIMEFRAMES,
} from '../market-data/candlestick-chart.component';
import { WatchlistComponent } from '../market-data/watchlist.component';
import { MetricCardComponent } from '../../shared/ui/metric-card.component';
import {
  DataTableColumn,
  DataTableComponent,
} from '../../shared/ui/data-table.component';
import { AppIconComponent } from '../../shared/ui/app-icon.component';
import { loadBars } from '../../store/market-data/market-data.actions';
import { LiveBar, LiveQuote } from '../../shared/models/market-data.model';
import {
  selectAllQuotes,
  selectWatchSymbols,
  selectWsConnected,
} from '../../store/market-data/market-data.selectors';
import { StrategyRuntimeService } from '../../core/services/strategy-runtime.service';
import { StrategyService } from '../../core/services/strategy.service';
import { Strategy } from '../../shared/models/strategy.model';
import { StrategyRebalancePreview } from '../../shared/models/strategy-rebalance-preview.model';

type MarketMoverRow = {
  symbol: string;
  last: number;
  changePct: number;
  spreadBps: number;
  updated: string;
  coverage: string;
  volumeLabel: string;
};

type SymbolCoverage = {
  label: string;
  targetCount: number;
  queuedCount: number;
};

@Component({
  selector: 'app-market-overview',
  standalone: true,
  imports: [
    CommonModule,
    CandlestickChartComponent,
    WatchlistComponent,
    MetricCardComponent,
    DataTableComponent,
    AppIconComponent,
  ],
  template: `
    <div class="page-shell">
      <section class="page-header">
        <div>
          <p class="page-header__eyebrow">Research</p>
          <h1 class="page-header__title">Market Overview</h1>
          <p class="page-header__description">
            Scan the live watchlist, inspect symbol structure, and keep context
            around current momentum coverage before moving into execution.
          </p>
        </div>
        <div class="page-header__actions chip-row">
          <span class="chip">
            <app-icon name="market" [size]="14"></app-icon>
            {{ wsConnected() ? 'Feed connected' : 'Feed reconnecting' }}
          </span>
          <span class="chip">
            <app-icon name="watchlist" [size]="14"></app-icon>
            {{ watchSymbols().length }} watched symbols
          </span>
        </div>
      </section>

      <section class="metric-grid">
        <app-metric-card
          label="Watched Symbols"
          [value]="watchSymbols().length.toString()"
          caption="Active radar list"
          [delta]="wsConnected() ? 'Live quotes flowing' : 'Awaiting feed recovery'"
          [deltaTone]="wsConnected() ? 'positive' : 'negative'"
          icon="market"
        ></app-metric-card>
        <app-metric-card
          label="Positive Movers"
          [value]="positiveMoverCount().toString()"
          caption="1D change across watched names"
          [delta]="positiveMoverCount() > 0 ? positiveMoverDelta() : 'No positive 1D movers yet'"
          [deltaTone]="positiveMoverCount() > 0 ? 'positive' : 'neutral'"
          icon="signal"
        ></app-metric-card>
        <app-metric-card
          label="Average Spread"
          [value]="averageSpreadBpsValue()"
          caption="Latest quoted spread across watchlist"
          [delta]="spreadDelta()"
          [deltaTone]="averageSpreadBps() <= 15 ? 'positive' : averageSpreadBps() <= 40 ? 'neutral' : 'negative'"
          icon="trade"
        ></app-metric-card>
        <app-metric-card
          label="Runtime Coverage"
          [value]="coveredSymbolCount().toString()"
          caption="Symbols referenced by live momentum previews"
          [delta]="coverageDelta()"
          [deltaTone]="coveredSymbolCount() > 0 ? 'positive' : 'neutral'"
          icon="strategy"
        ></app-metric-card>
      </section>

      <section class="content-grid market-grid">
        <div class="market-grid__sidebar stack">
          <div class="market-grid__watchlist surface-card">
            <div class="panel-head">
              <div>
                <h3>Symbol Radar</h3>
                <p>Watch live quotes and jump into chart detail fast.</p>
              </div>
            </div>
            <app-watchlist (symbolSelected)="selectSymbol($event)"></app-watchlist>
          </div>

          <div class="market-grid__snapshot surface-card stack">
            <div class="panel-head">
              <div>
                <h3>Instrument Snapshot</h3>
                <p>Live readout for the selected watchlist name.</p>
              </div>
            </div>

            <div class="snapshot-grid">
              <div class="snapshot-card">
                <span class="label">Relative strength</span>
                <strong>{{ relativeStrengthLabel() }}</strong>
              </div>
              <div class="snapshot-card">
                <span class="label">Spread quality</span>
                <strong>{{ spreadQualityLabel() }}</strong>
              </div>
              <div class="snapshot-card">
                <span class="label">Strategy coverage</span>
                <strong>{{ selectedCoverageLabel() }}</strong>
              </div>
              <div class="snapshot-card">
                <span class="label">Feed freshness</span>
                <strong>{{ selectedFreshnessLabel() }}</strong>
              </div>
            </div>

            <div class="theme-list">
              <div class="theme-row">
                <span>1D move</span>
                <strong [class.positive]="(selectedMover()?.changePct ?? 0) >= 0" [class.negative]="(selectedMover()?.changePct ?? 0) < 0">
                  {{ formatSignedPercent(selectedMover()?.changePct) }}
                </strong>
              </div>
              <div class="theme-row">
                <span>Last mark</span>
                <strong>{{ formatQuotePrice(selectedMover()?.last ?? (selectedQuote() ? selectedQuote().lastPrice : null) ?? null) }}</strong>
              </div>
              <div class="theme-row">
                <span>Volume</span>
                <strong>{{ selectedMover()?.volumeLabel ?? 'Awaiting 1D bars' }}</strong>
              </div>
            </div>
          </div>
        </div>

        <div class="market-grid__main stack">
          <div class="market-grid__chart surface-card">
            <div class="panel-head panel-head--spread">
              <div>
                <h3>{{ selectedSymbol() || 'Instrument detail' }}</h3>
                <p>
                  @if (selectedQuote(); as quote) {
                    Last {{ formatQuotePrice(quote.lastPrice ?? quote.bidPrice) }}
                    · Spread {{ spreadQualityLabel() }}
                  } @else {
                    Choose a symbol to inspect price structure and live watchlist context.
                  }
                </p>
              </div>
              <div class="symbol-tags">
                <span class="chip">{{ formatTimeframeLabel(selectedTimeframe()) }} bars</span>
                <span class="chip">{{ selectedCoverageLabel() }}</span>
              </div>
            </div>
            <app-candlestick-chart
              [symbol]="selectedSymbol()"
              [timeframe]="selectedTimeframe()"
              [timeframeOptions]="timeframeOptions"
              (timeframeChange)="changeTimeframe($event)"
            ></app-candlestick-chart>
          </div>

          <div class="market-grid__movers">
            <app-data-table
              title="Top Movers"
              subtitle="Live 1D leadership and spread quality across the current watchlist."
              [columns]="moverColumns"
              [rows]="moverRows()"
              [pageSize]="6"
              [showSearch]="false"
              emptyTitle="No movers available"
              emptyDescription="Top movers will populate once quotes and recent daily bars are available."
            ></app-data-table>
          </div>
        </div>
      </section>
    </div>
  `,
  styles: [`
    .market-grid__sidebar {
      grid-column: span 3;
      min-width: 0;
    }

    .market-grid__main {
      grid-column: span 9;
      min-width: 0;
    }

    .market-grid__watchlist,
    .market-grid__snapshot,
    .market-grid__chart,
    .market-grid__movers {
      min-width: 0;
    }

    .market-grid__watchlist,
    .market-grid__snapshot,
    .market-grid__chart {
      padding: 1rem;
    }

    .market-grid__chart {
      display: flex;
      flex-direction: column;
      gap: 1rem;
      overflow: hidden;
    }

    .market-grid__chart app-candlestick-chart {
      display: block;
      min-width: 0;
      width: 100%;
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
      flex: 1 1 16rem;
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

    .symbol-tags {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      justify-content: flex-end;
    }

    .snapshot-grid {
      display: grid;
      gap: 0.75rem;
      grid-template-columns: 1fr 1fr;
    }

    .snapshot-card {
      background: color-mix(in srgb, var(--surface-4) 72%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      display: flex;
      flex-direction: column;
      gap: 0.35rem;
      padding: 0.9rem;
    }

    .snapshot-card .label {
      color: var(--text-muted);
      font-size: 0.78rem;
    }

    .snapshot-card strong {
      color: var(--text-strong);
      font-size: 1rem;
    }

    .theme-list {
      border-top: 1px solid var(--border-subtle);
      display: flex;
      flex-direction: column;
      gap: 0.8rem;
      padding-top: 0.9rem;
    }

    .theme-row {
      align-items: center;
      display: flex;
      justify-content: space-between;
    }

    .theme-row span {
      color: var(--text-muted);
      font-size: 0.84rem;
    }

    .positive {
      color: var(--positive-300);
    }

    .negative {
      color: var(--negative-300);
    }

    @media (max-width: 1200px) {
      .market-grid__sidebar,
      .market-grid__main {
        grid-column: span 12;
      }
    }
  `],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class MarketOverviewComponent {
  private readonly store = inject(Store);
  private readonly http = inject(HttpClient);
  private readonly strategyService = inject(StrategyService);
  private readonly strategyRuntimeService = inject(StrategyRuntimeService);
  private readonly priceFormatter = new Intl.NumberFormat('en-US', {
    maximumFractionDigits: 2,
    minimumFractionDigits: 2,
  });
  private readonly spreadFormatter = new Intl.NumberFormat('en-US', {
    maximumFractionDigits: 1,
    minimumFractionDigits: 1,
  });
  private readonly compactNumberFormatter = new Intl.NumberFormat('en-US', {
    notation: 'compact',
    maximumFractionDigits: 1,
  });
  private readonly percentFormatter = new Intl.NumberFormat('en-US', {
    maximumFractionDigits: 1,
    minimumFractionDigits: 1,
  });
  private readonly relativeTimeFormatter = new Intl.RelativeTimeFormat('en-US', {
    numeric: 'auto',
  });

  readonly watchSymbols = toSignal(this.store.select(selectWatchSymbols), {
    initialValue: [],
  });
  readonly quotes = toSignal(this.store.select(selectAllQuotes), {
    initialValue: {} as Record<string, LiveQuote>,
  });
  readonly wsConnected = toSignal(this.store.select(selectWsConnected), {
    initialValue: false,
  });
  readonly timeframeOptions = DEFAULT_CHART_TIMEFRAMES;
  readonly selectedSymbol = signal('');
  readonly selectedTimeframe = signal('5Min');
  readonly selectedQuote = computed(() => this.quotes()[this.selectedSymbol()] ?? null);
  private readonly symbolCoverage = toSignal(
    timer(0, 30000).pipe(
      switchMap(() =>
        this.strategyService.list().pipe(
          catchError(() => of([] as Strategy[])),
          switchMap((strategies) => {
            const momentumStrategyIds = strategies
              .filter((strategy) => strategy.status === 'active' && strategy.type === 'momentum')
              .map((strategy) => strategy.id);
            if (!momentumStrategyIds.length) {
              return of(new Map<string, SymbolCoverage>());
            }
            return forkJoin(
              momentumStrategyIds.map((strategyId) =>
                this.strategyRuntimeService.getRebalancePreview(strategyId).pipe(
                  catchError(() => of(null)),
                ),
              ),
            ).pipe(
              map((previews) =>
                this.buildCoverageMap(
                  previews.filter((preview): preview is StrategyRebalancePreview => preview !== null),
                ),
              ),
            );
          }),
        ),
      ),
      shareReplay({ bufferSize: 1, refCount: true }),
    ),
    { initialValue: new Map<string, SymbolCoverage>() },
  );
  readonly moverRows = toSignal(
    combineLatest([
      this.store.select(selectWatchSymbols),
      this.store.select(selectAllQuotes),
      timer(0, 30000).pipe(startWith(0)),
    ]).pipe(
      switchMap(([symbols, quotes]) => this.loadMoverRows(symbols, quotes)),
      shareReplay({ bufferSize: 1, refCount: true }),
    ),
    { initialValue: [] as MarketMoverRow[] },
  );

  readonly selectedMover = computed(
    () => this.moverRows().find((row) => row.symbol === this.selectedSymbol()) ?? null,
  );
  readonly positiveMoverCount = computed(
    () => this.moverRows().filter((row) => row.changePct > 0).length,
  );
  readonly averageSpreadBps = computed(() => {
    const rows = this.moverRows().filter((row) => Number.isFinite(row.spreadBps) && row.spreadBps > 0);
    if (!rows.length) {
      return 0;
    }
    return rows.reduce((total, row) => total + row.spreadBps, 0) / rows.length;
  });
  readonly coveredSymbolCount = computed(() => this.symbolCoverage().size);

  readonly moverColumns: DataTableColumn[] = [
    { key: 'symbol', label: 'Symbol', sortable: true },
    { key: 'last', label: 'Last', type: 'currency', align: 'right', sortable: true },
    { key: 'changePct', label: '1D Change', type: 'trend', align: 'right', sortable: true },
    { key: 'spreadBps', label: 'Spread (bps)', type: 'number', align: 'right', sortable: true },
    { key: 'coverage', label: 'Coverage' },
    { key: 'updated', label: 'Updated', align: 'right' },
  ];

  constructor() {
    effect(
      () => {
        const symbols = this.watchSymbols();
        if (!this.selectedSymbol() && symbols.length > 0) {
          this.selectSymbol(symbols[0]);
        }
      },
      { allowSignalWrites: true },
    );
  }

  selectSymbol(symbol: string): void {
    this.selectedSymbol.set(symbol);
    if (symbol) {
      this.requestBars(symbol);
    }
  }

  changeTimeframe(timeframe: string): void {
    this.selectedTimeframe.set(timeframe);
    this.requestBars(this.selectedSymbol());
  }

  positiveMoverDelta(): string {
    const leaders = this.moverRows().filter((row) => row.changePct > 0).slice(0, 2);
    return leaders.length > 0
      ? leaders.map((row) => `${row.symbol} ${this.formatSignedPercent(row.changePct)}`).join(' · ')
      : 'No positive 1D movers yet';
  }

  averageSpreadBpsValue(): string {
    return `${this.spreadFormatter.format(this.averageSpreadBps())} bps`;
  }

  spreadDelta(): string {
    if (!this.moverRows().length) {
      return 'Waiting for quote depth';
    }
    const widest = [...this.moverRows()].sort((left, right) => right.spreadBps - left.spreadBps)[0];
    return widest ? `${widest.symbol} widest at ${this.spreadFormatter.format(widest.spreadBps)} bps` : 'Waiting for quote depth';
  }

  coverageDelta(): string {
    if (this.coveredSymbolCount() === 0) {
      return 'No live momentum targets yet';
    }
    const queued = [...this.symbolCoverage().values()].filter((coverage) => coverage.queuedCount > 0).length;
    return queued > 0
      ? `${queued} symbols have queued rebalance actions`
      : 'Coverage is currently in-book';
  }

  relativeStrengthLabel(): string {
    const mover = this.selectedMover();
    if (!mover) {
      return 'Awaiting 1D bars';
    }
    const sorted = [...this.moverRows()].sort((left, right) => right.changePct - left.changePct);
    const rank = sorted.findIndex((row) => row.symbol === mover.symbol);
    return rank >= 0 ? `#${rank + 1} of ${sorted.length}` : 'Awaiting rank';
  }

  spreadQualityLabel(): string {
    const mover = this.selectedMover();
    if (mover) {
      return `${this.spreadFormatter.format(mover.spreadBps)} bps`;
    }
    const quote = this.selectedQuote();
    if (!quote) {
      return 'Awaiting quote';
    }
    const last = quote.lastPrice ?? quote.bidPrice ?? quote.askPrice;
    const spreadBps = last > 0 ? (quote.spread / last) * 10000 : 0;
    return `${this.spreadFormatter.format(spreadBps)} bps`;
  }

  selectedCoverageLabel(): string {
    const coverage = this.symbolCoverage().get(this.selectedSymbol());
    if (!coverage) {
      return 'No live target';
    }
    return coverage.label;
  }

  selectedFreshnessLabel(): string {
    const quote = this.selectedQuote();
    if (!quote?.timestamp) {
      return 'Awaiting quote';
    }
    return this.formatRelativeTime(quote.timestamp);
  }

  formatQuotePrice(value: number | null | undefined): string {
    return typeof value === 'number' && Number.isFinite(value)
      ? this.priceFormatter.format(value)
      : '—';
  }

  formatSignedPercent(value: number | null | undefined): string {
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      return '—';
    }
    if (value === 0) {
      return '0.0%';
    }
    return `${value > 0 ? '+' : '-'}${this.percentFormatter.format(Math.abs(value))}%`;
  }

  formatTimeframeLabel(timeframe: string): string {
    return this.timeframeOptions.find((item) => item.value === timeframe)?.label ?? timeframe;
  }

  private buildCoverageMap(previews: StrategyRebalancePreview[]): Map<string, SymbolCoverage> {
    const coverage = new Map<string, SymbolCoverage>();
    for (const preview of previews) {
      for (const target of preview.targets) {
        const current = coverage.get(target.symbol) ?? {
          label: 'Rotation target',
          targetCount: 0,
          queuedCount: 0,
        };
        current.targetCount += 1;
        current.label = target.currentQuantity > 0
          ? 'Held target'
          : current.queuedCount > 0
            ? 'Queued rebalance'
            : 'Rotation target';
        coverage.set(target.symbol, current);
      }
      for (const order of preview.suggestedOrders) {
        const current = coverage.get(order.symbol) ?? {
          label: 'Queued rebalance',
          targetCount: 0,
          queuedCount: 0,
        };
        current.queuedCount += 1;
        current.label = 'Queued rebalance';
        coverage.set(order.symbol, current);
      }
    }
    return coverage;
  }

  private loadMoverRows(
    symbols: string[],
    quotes: Record<string, LiveQuote>,
  ) {
    if (!symbols.length) {
      return of([] as MarketMoverRow[]);
    }
    return forkJoin(
      symbols.map((symbol) =>
        this.http.get<LiveBar[]>(
          `/api/v1/market-data/bars/${encodeURIComponent(symbol)}`,
          {
            params: new HttpParams()
              .set('timeframe', '1Day')
              .set('limit', '2'),
          },
        ).pipe(
          map((bars) => this.buildMoverRow(symbol, bars, quotes[symbol] ?? null)),
          catchError(() => of(this.buildMoverRow(symbol, [], quotes[symbol] ?? null))),
        ),
      ),
    ).pipe(
      map((rows) =>
        rows
          .filter((row): row is MarketMoverRow => row !== null)
          .sort((left, right) => right.changePct - left.changePct),
      ),
    );
  }

  private buildMoverRow(
    symbol: string,
    bars: LiveBar[],
    quote: LiveQuote | null,
  ): MarketMoverRow | null {
    const sortedBars = [...bars].sort((left, right) =>
      Date.parse(left.timestamp) - Date.parse(right.timestamp),
    );
    const latestBar = sortedBars.at(-1) ?? null;
    const previousBar = sortedBars.length > 1 ? sortedBars.at(-2) ?? null : null;
    const last = quote?.lastPrice ?? latestBar?.close ?? null;
    if (last == null || !Number.isFinite(last)) {
      return null;
    }
    const previousClose = previousBar?.close ?? latestBar?.open ?? last;
    const changePct = previousClose > 0 ? ((last - previousClose) / previousClose) * 100 : 0;
    const spread = quote?.spread ?? 0;
    const spreadBps = last > 0 ? (spread / last) * 10000 : 0;
    const coverage = this.symbolCoverage().get(symbol);
    return {
      symbol,
      last,
      changePct,
      spreadBps: Number(spreadBps.toFixed(1)),
      updated: this.formatRelativeTime(quote?.timestamp ?? latestBar?.timestamp ?? null),
      coverage: coverage?.label ?? 'No live target',
      volumeLabel:
        latestBar && Number.isFinite(latestBar.volume)
          ? this.compactNumberFormatter.format(latestBar.volume)
          : '—',
    };
  }

  private formatRelativeTime(value: string | null | undefined): string {
    const timestamp = Date.parse(String(value ?? ''));
    if (Number.isNaN(timestamp)) {
      return 'Awaiting update';
    }
    const deltaMinutes = Math.round((timestamp - Date.now()) / 60000);
    if (Math.abs(deltaMinutes) < 60) {
      return this.relativeTimeFormatter.format(deltaMinutes, 'minute');
    }
    const deltaHours = Math.round(deltaMinutes / 60);
    if (Math.abs(deltaHours) < 24) {
      return this.relativeTimeFormatter.format(deltaHours, 'hour');
    }
    return this.relativeTimeFormatter.format(Math.round(deltaHours / 24), 'day');
  }

  private requestBars(symbol: string): void {
    if (!symbol) {
      return;
    }

    this.store.dispatch(loadBars({ symbol, timeframe: this.selectedTimeframe() }));
  }
}
