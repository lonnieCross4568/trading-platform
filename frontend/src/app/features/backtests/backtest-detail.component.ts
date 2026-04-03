import {
  Component,
  OnInit,
  OnDestroy,
  AfterViewInit,
  AfterViewChecked,
  ElementRef,
  ViewChild,
  inject,
} from '@angular/core';
import { CommonModule, DecimalPipe, PercentPipe } from '@angular/common';
import { ActivatedRoute, RouterLink } from '@angular/router';
import { Store } from '@ngrx/store';
import { Subject, takeUntil, filter, distinctUntilChanged } from 'rxjs';
import { createChart, IChartApi, ISeriesApi, LineData, UTCTimestamp } from 'lightweight-charts';

import {
  loadBacktestResult,
  loadBacktestTrades,
} from '../../store/backtest/backtest.actions';
import {
  selectBacktestEntities,
  selectBacktestResultForJob,
  selectBacktestTradesForJob,
} from '../../store/backtest/backtest.selectors';
import { BacktestService } from '../../core/services/backtest.service';
import { BacktestJob, BacktestResult, BacktestTradesPage } from '../../shared/models/backtest.model';

@Component({
  selector: 'app-backtest-detail',
  standalone: true,
  imports: [CommonModule, RouterLink, DecimalPipe, PercentPipe],
  template: `
    <div class="page">
      <div class="breadcrumb">
        <a routerLink="/backtests" class="back-link">← Backtests</a>
      </div>

      @if (!job) {
        <div class="loading-row"><span class="spinner"></span> Loading…</div>
      } @else {
        <div class="detail-header">
          <div>
            <h2 class="page-title">Backtest Result</h2>
            <div class="sub-meta">
              <span class="mono">{{ job.id }}</span>
              <span class="status-badge status-{{ job.status }}">{{ job.status }}</span>
            </div>
          </div>
        </div>

        @if (job.status === 'failed') {
          <div class="alert alert-error">{{ job.errorMessage || 'Backtest failed.' }}</div>
        }

        @if (job.status === 'running' || job.status === 'queued') {
          <div class="running-banner">
            <span class="spinner"></span>
            {{ job.status === 'running' ? 'Running — ' + (job.progressPercent | number:'1.0-0') + '%' : 'Queued, waiting to start…' }}
          </div>
        }

        @if (result) {
          <!-- Metrics grid -->
          <div class="metrics-section">
            <h3 class="section-title">Performance Metrics</h3>
            <div class="metrics-grid">
              <div class="metric-card highlight">
                <div class="metric-label">Total Return</div>
                <div class="metric-value" [class.positive]="result.metrics.totalReturnPct > 0" [class.negative]="result.metrics.totalReturnPct < 0">
                  {{ result.metrics.totalReturnPct | number:'1.2-2' }}%
                </div>
              </div>
              <div class="metric-card highlight">
                <div class="metric-label">Annualized Return</div>
                <div class="metric-value" [class.positive]="result.metrics.annualizedReturnPct > 0" [class.negative]="result.metrics.annualizedReturnPct < 0">
                  {{ result.metrics.annualizedReturnPct | number:'1.2-2' }}%
                </div>
              </div>
              <div class="metric-card highlight">
                <div class="metric-label">Sharpe Ratio</div>
                <div class="metric-value" [class.positive]="result.metrics.sharpeRatio > 1" [class.negative]="result.metrics.sharpeRatio < 0">
                  {{ result.metrics.sharpeRatio | number:'1.2-2' }}
                </div>
              </div>
              <div class="metric-card highlight">
                <div class="metric-label">Max Drawdown</div>
                <div class="metric-value negative">
                  {{ result.metrics.maxDrawdownPct | number:'1.2-2' }}%
                </div>
              </div>

              <div class="metric-card">
                <div class="metric-label">Sortino Ratio</div>
                <div class="metric-value">{{ result.metrics.sortinoRatio | number:'1.2-2' }}</div>
              </div>
              <div class="metric-card">
                <div class="metric-label">Calmar Ratio</div>
                <div class="metric-value">{{ result.metrics.calmarRatio | number:'1.2-2' }}</div>
              </div>
              <div class="metric-card">
                <div class="metric-label">Win Rate</div>
                <div class="metric-value">{{ result.metrics.winRate * 100 | number:'1.1-1' }}%</div>
              </div>
              <div class="metric-card">
                <div class="metric-label">Profit Factor</div>
                <div class="metric-value">{{ result.metrics.profitFactor | number:'1.2-2' }}</div>
              </div>

              <div class="metric-card">
                <div class="metric-label">Total Trades</div>
                <div class="metric-value">{{ result.metrics.totalTrades }}</div>
              </div>
              <div class="metric-card">
                <div class="metric-label">Avg Trades / Day</div>
                <div class="metric-value">{{ result.metrics.avgTradesPerDay | number:'1.2-2' }}</div>
              </div>
              <div class="metric-card">
                <div class="metric-label">Avg Hold (min)</div>
                <div class="metric-value">{{ result.metrics.avgHoldingMinutes | number:'1.0-0' }}</div>
              </div>
              <div class="metric-card">
                <div class="metric-label">Net Profit</div>
                <div class="metric-value" [class.positive]="result.metrics.netProfit > 0" [class.negative]="result.metrics.netProfit < 0">
                  &#36;{{ result.metrics.netProfit | number:'1.2-2' }}
                </div>
              </div>

              <div class="metric-card">
                <div class="metric-label">Commission Total</div>
                <div class="metric-value">&#36;{{ result.metrics.commissionTotal | number:'1.2-2' }}</div>
              </div>
              <div class="metric-card">
                <div class="metric-label">Commission Drag</div>
                <div class="metric-value">{{ result.metrics.commissionDragPct | number:'1.2-2' }}%</div>
              </div>
              <div class="metric-card">
                <div class="metric-label">Benchmark Return</div>
                <div class="metric-value">{{ result.metrics.benchmarkReturnPct | number:'1.2-2' }}%</div>
              </div>
              <div class="metric-card">
                <div class="metric-label">Alpha</div>
                <div class="metric-value" [class.positive]="result.metrics.alpha > 0" [class.negative]="result.metrics.alpha < 0">
                  {{ result.metrics.alpha | number:'1.4-4' }}
                </div>
              </div>
            </div>
          </div>

          <!-- Equity curve -->
          <div class="chart-section">
            <h3 class="section-title">Equity Curve</h3>
            <div #chartContainer class="chart-container"></div>
          </div>

          <!-- Trades table -->
          @if (trades) {
            <div class="trades-section">
              <div class="trades-header">
                <h3 class="section-title">Trades</h3>
                <span class="trade-count">{{ trades.total }} total</span>
              </div>
              @if (trades.trades.length === 0) {
                <p class="empty-trades">No trades found.</p>
              } @else {
                <div class="table-wrap">
                  <table class="trades-table">
                    <thead>
                      <tr>
                        <th>Symbol</th>
                        <th>Side</th>
                        <th>Entry Time</th>
                        <th>Exit Time</th>
                        <th>Entry $</th>
                        <th>Exit $</th>
                        <th>Qty</th>
                        <th>Gross PnL</th>
                        <th>Commission</th>
                        <th>Net PnL</th>
                        <th>Exit Reason</th>
                      </tr>
                    </thead>
                    <tbody>
                      @for (t of trades.trades; track t.tradeId) {
                        <tr [class.win]="t.netPnl > 0" [class.loss]="t.netPnl < 0">
                          <td class="symbol">{{ t.symbol }}</td>
                          <td class="side side-{{ t.side }}">{{ t.side }}</td>
                          <td class="mono">{{ t.entryTime | date:'MM/dd HH:mm' }}</td>
                          <td class="mono">{{ t.exitTime ? (t.exitTime | date:'MM/dd HH:mm') : '—' }}</td>
                          <td class="num">&#36;{{ t.entryPrice | number:'1.2-2' }}</td>
                          <td class="num">{{ t.exitPrice != null ? '$' + (t.exitPrice | number:'1.2-2') : '—' }}</td>
                          <td class="num">{{ t.quantity | number:'1.0-2' }}</td>
                          <td class="num pnl" [class.positive]="t.grossPnl > 0" [class.negative]="t.grossPnl < 0">
                            &#36;{{ t.grossPnl | number:'1.2-2' }}
                          </td>
                          <td class="num">&#36;{{ t.commission | number:'1.2-2' }}</td>
                          <td class="num pnl" [class.positive]="t.netPnl > 0" [class.negative]="t.netPnl < 0">
                            &#36;{{ t.netPnl | number:'1.2-2' }}
                          </td>
                          <td class="reason">{{ t.exitReason }}</td>
                        </tr>
                      }
                    </tbody>
                  </table>
                </div>

                <!-- Pagination -->
                @if (trades.total > tradesPageSize) {
                  <div class="pagination">
                    <button
                      class="btn btn-sm btn-ghost"
                      [disabled]="tradesOffset === 0"
                      (click)="prevPage()"
                    >← Prev</button>
                    <span class="page-info">
                      {{ tradesOffset + 1 }}–{{ tradesOffset + trades.trades.length }}
                      of {{ trades.total }}
                    </span>
                    <button
                      class="btn btn-sm btn-ghost"
                      [disabled]="tradesOffset + tradesPageSize >= trades.total"
                      (click)="nextPage()"
                    >Next →</button>
                  </div>
                }
              }
            </div>
          }
        }
      }
    </div>
  `,
  styles: [`
    .page { padding: 1.5rem 2rem; max-width: 1200px; }
    .breadcrumb { margin-bottom: 1rem; }
    .back-link { color: #58a6ff; font-size: 0.875rem; text-decoration: none; &:hover { text-decoration: underline; } }
    .detail-header { margin-bottom: 1.5rem; }
    .page-title { color: #e6edf3; font-size: 1.375rem; font-weight: 600; margin-bottom: 0.375rem; }
    .sub-meta { display: flex; align-items: center; gap: 0.75rem; }
    .mono { font-family: monospace; color: #6e7681; font-size: 0.875rem; }

    /* Status badges */
    .status-badge {
      border-radius: 12px; font-size: 0.75rem; font-weight: 600;
      padding: 0.125rem 0.625rem; text-transform: uppercase; letter-spacing: 0.4px;
    }
    .status-queued   { background: rgba(139,148,158,0.15); color: #8b949e; }
    .status-running  { background: rgba(88,166,255,0.15);  color: #58a6ff; }
    .status-completed{ background: rgba(35,134,54,0.15);   color: #3fb950; }
    .status-failed   { background: rgba(248,81,73,0.1);    color: #f85149; }
    .status-cancelled{ background: rgba(210,153,34,0.1);   color: #d29922; }

    .alert-error {
      background: rgba(248,81,73,0.1); border: 1px solid rgba(248,81,73,0.4);
      border-radius: 6px; color: #f85149; font-size: 0.875rem;
      padding: 0.75rem 1rem; margin-bottom: 1.5rem;
    }
    .running-banner {
      align-items: center; background: rgba(88,166,255,0.08);
      border: 1px solid rgba(88,166,255,0.3); border-radius: 6px;
      color: #58a6ff; display: flex; font-size: 0.875rem;
      gap: 0.625rem; margin-bottom: 1.5rem; padding: 0.875rem 1.25rem;
    }

    /* Metrics */
    .section-title {
      color: #e6edf3; font-size: 1rem; font-weight: 600; margin-bottom: 0.875rem;
    }
    .metrics-section { margin-bottom: 2rem; }
    .metrics-grid {
      display: grid; grid-template-columns: repeat(auto-fill, minmax(160px, 1fr)); gap: 0.75rem;
    }
    .metric-card {
      background: #161b22; border: 1px solid #30363d; border-radius: 8px;
      padding: 0.875rem 1rem;
    }
    .metric-card.highlight { border-color: #21262d; background: #0d1117; }
    .metric-label { color: #8b949e; font-size: 0.75rem; margin-bottom: 0.25rem; }
    .metric-value { color: #e6edf3; font-size: 1.25rem; font-weight: 700; }
    .metric-card.highlight .metric-value { font-size: 1.5rem; }
    .positive { color: #3fb950 !important; }
    .negative { color: #f85149 !important; }

    /* Chart */
    .chart-section { margin-bottom: 2rem; }
    .chart-container {
      background: #0d1117; border: 1px solid #30363d; border-radius: 8px;
      height: 280px; width: 100%;
    }

    /* Trades */
    .trades-section { margin-bottom: 2rem; }
    .trades-header { display: flex; align-items: baseline; gap: 0.75rem; margin-bottom: 0.875rem; }
    .trade-count { color: #6e7681; font-size: 0.875rem; }
    .empty-trades { color: #8b949e; }
    .table-wrap { overflow-x: auto; }
    .trades-table {
      border-collapse: collapse; font-size: 0.8125rem; min-width: 900px; width: 100%;
    }
    th {
      background: #0d1117; border-bottom: 1px solid #30363d; color: #8b949e;
      font-weight: 500; padding: 0.5rem 0.75rem; text-align: left; white-space: nowrap;
    }
    td { border-bottom: 1px solid #21262d; color: #c9d1d9; padding: 0.5rem 0.75rem; }
    tr:last-child td { border-bottom: none; }
    tr.win td { background: rgba(35,134,54,0.04); }
    tr.loss td { background: rgba(248,81,73,0.04); }
    .symbol { font-weight: 600; color: #e6edf3; }
    .side { font-weight: 600; text-transform: uppercase; font-size: 0.75rem; }
    .side-buy  { color: #3fb950; }
    .side-sell { color: #f85149; }
    .num { text-align: right; font-variant-numeric: tabular-nums; }
    .pnl { font-weight: 600; }
    .reason { color: #8b949e; font-size: 0.75rem; }

    .pagination {
      align-items: center; display: flex; gap: 1rem; justify-content: center;
      margin-top: 1rem;
    }
    .page-info { color: #8b949e; font-size: 0.875rem; }

    /* Shared buttons */
    .btn {
      border: none; border-radius: 6px; cursor: pointer;
      font-size: 0.875rem; font-weight: 600; padding: 0.5rem 1rem;
      text-decoration: none; transition: opacity 0.15s;
      &:disabled { opacity: 0.4; cursor: not-allowed; }
    }
    .btn-ghost {
      background: transparent; border: 1px solid #30363d; color: #c9d1d9;
      &:hover:not(:disabled) { border-color: #8b949e; }
    }
    .btn-sm { padding: 0.25rem 0.75rem; font-size: 0.8125rem; }
    .loading-row { align-items: center; color: #8b949e; display: flex; gap: 0.5rem; padding: 2rem; }
    .spinner {
      display: inline-block; width: 1rem; height: 1rem;
      border: 2px solid rgba(255,255,255,0.2); border-top-color: #58a6ff;
      border-radius: 50%; animation: spin 0.6s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
  `],
})
export class BacktestDetailComponent implements OnInit, AfterViewInit, AfterViewChecked, OnDestroy {
  private readonly store = inject(Store);
  private readonly route = inject(ActivatedRoute);
  private readonly destroy$ = new Subject<void>();

  @ViewChild('chartContainer') chartContainerRef!: ElementRef<HTMLDivElement>;

  jobId!: string;
  job: BacktestJob | null = null;
  result: BacktestResult | null = null;
  trades: BacktestTradesPage | null = null;
  tradesOffset = 0;
  readonly tradesPageSize = 50;

  private chart: IChartApi | null = null;
  private lineSeries: ISeriesApi<'Line'> | null = null;
  private chartReady = false;
  private pendingEquityCurve: LineData[] | null = null;

  ngOnInit(): void {
    this.jobId = this.route.snapshot.paramMap.get('jobId')!;

    // Watch the job entity
    this.store
      .select(selectBacktestEntities)
      .pipe(takeUntil(this.destroy$))
      .subscribe((entities) => {
        this.job = entities[this.jobId] ?? null;
      });

    // Load result if not yet in store
    this.store
      .select(selectBacktestResultForJob(this.jobId))
      .pipe(takeUntil(this.destroy$))
      .subscribe((result) => {
        this.result = result;
        if (result?.equityCurve?.length) {
          // Deduplicate by timestamp, keep last value, ensure ascending order
          const seen = new Map<number, number>();
          for (const pt of result.equityCurve) {
            // Append 'Z' if no timezone info so browser parses as UTC
            const iso = pt.t.endsWith('Z') || pt.t.includes('+') ? pt.t : pt.t + 'Z';
            const sec = Math.floor(new Date(iso).getTime() / 1000) as UTCTimestamp;
            seen.set(sec, pt.v);
          }
          const data: LineData[] = Array.from(seen.entries())
            .sort((a, b) => a[0] - b[0])
            .map(([time, value]) => ({ time: time as UTCTimestamp, value }));
          if (this.chartReady && this.lineSeries) {
            this.lineSeries.setData(data);
            this.chart?.timeScale().fitContent();
          } else {
            this.pendingEquityCurve = data;
            // _initChart will be called by ngAfterViewChecked once Angular
            // renders the @if(result) block and chartContainerRef is available
          }
        }
      });

    // Load trades
    this.store
      .select(selectBacktestTradesForJob(this.jobId))
      .pipe(takeUntil(this.destroy$))
      .subscribe((page) => {
        this.trades = page;
      });

    // Dispatch loads
    this.store.dispatch(loadBacktestResult({ jobId: this.jobId }));
    this.store.dispatch(
      loadBacktestTrades({ jobId: this.jobId, limit: this.tradesPageSize, offset: 0 })
    );
  }

  ngAfterViewInit(): void {
    this._initChart();
  }

  ngAfterViewChecked(): void {
    // Fires after every CD cycle — catches when @if(result) makes the container visible
    if (!this.chartReady && this.chartContainerRef?.nativeElement && this.pendingEquityCurve?.length) {
      this._initChart();
    }
  }

  private _initChart(): void {
    if (this.chartReady || !this.chartContainerRef?.nativeElement) return;
    const el = this.chartContainerRef.nativeElement;

    this.chart = createChart(el, {
      layout: {
        background: { color: '#0d1117' },
        textColor: '#8b949e',
      },
      grid: {
        vertLines: { color: '#21262d' },
        horzLines: { color: '#21262d' },
      },
      crosshair: { mode: 1 },
      rightPriceScale: { borderColor: '#30363d' },
      timeScale: { borderColor: '#30363d', timeVisible: true },
      width: el.clientWidth,
      height: el.clientHeight,
    });

    this.lineSeries = this.chart.addLineSeries({
      color: '#58a6ff',
      lineWidth: 2,
    });

    this.chartReady = true;

    if (this.pendingEquityCurve?.length) {
      this.lineSeries.setData(this.pendingEquityCurve);
      this.chart.timeScale().fitContent();
      this.pendingEquityCurve = null;
    }
  }

  ngOnDestroy(): void {
    this.destroy$.next();
    this.destroy$.complete();
    this.chart?.remove();
  }

  prevPage(): void {
    this.tradesOffset = Math.max(0, this.tradesOffset - this.tradesPageSize);
    this.store.dispatch(
      loadBacktestTrades({
        jobId: this.jobId,
        limit: this.tradesPageSize,
        offset: this.tradesOffset,
      })
    );
  }

  nextPage(): void {
    this.tradesOffset += this.tradesPageSize;
    this.store.dispatch(
      loadBacktestTrades({
        jobId: this.jobId,
        limit: this.tradesPageSize,
        offset: this.tradesOffset,
      })
    );
  }
}
