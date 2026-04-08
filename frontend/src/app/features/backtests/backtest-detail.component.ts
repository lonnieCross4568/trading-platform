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
import { CommonModule, DecimalPipe } from '@angular/common';
import { ActivatedRoute, RouterLink } from '@angular/router';
import { Store } from '@ngrx/store';
import { Subject, takeUntil, filter, distinctUntilChanged } from 'rxjs';
import { createChart, IChartApi, ISeriesApi, LineData, UTCTimestamp } from 'lightweight-charts';

import {
  loadBacktestResult,
  loadBacktestTrades,
  pollBacktestStatus,
} from '../../store/backtest/backtest.actions';
import {
  selectBacktestEntities,
  selectBacktestError,
  selectBacktestResultForJob,
  selectBacktestTradesForJob,
} from '../../store/backtest/backtest.selectors';
import { BacktestService } from '../../core/services/backtest.service';
import { BacktestJob, BacktestResult, BacktestTradesPage, jobFromApi } from '../../shared/models/backtest.model';

@Component({
  selector: 'app-backtest-detail',
  standalone: true,
  imports: [CommonModule, RouterLink, DecimalPipe],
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

        @if (resultError && !result) {
          <div class="alert alert-error">Failed to load results: {{ resultError }}</div>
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
              <div class="metric-card">
                <div class="metric-label">Hist VaR 95 (1d)</div>
                <div class="metric-value negative">{{ result.metrics.valueAtRisk95Pct | number:'1.2-2' }}%</div>
              </div>
              <div class="metric-card">
                <div class="metric-label">Hist CVaR 95 (1d)</div>
                <div class="metric-value negative">{{ result.metrics.conditionalValueAtRisk95Pct | number:'1.2-2' }}%</div>
              </div>
            </div>
          </div>

          @if (result.metrics.monteCarlo; as mc) {
            @if (mc.enabled) {
              <div class="analysis-section">
                <h3 class="section-title">Monte Carlo & Scenarios</h3>

                <div class="analysis-grid">
                  <div class="analysis-card">
                    <div class="metric-label">Simulations</div>
                    <div class="metric-value">{{ mc.simulations }}</div>
                    <div class="card-foot">Seed {{ mc.seed }}</div>
                  </div>
                  <div class="analysis-card">
                    <div class="metric-label">Expected Return</div>
                    <div class="metric-value" [class.positive]="mc.expectedReturnPct > 0" [class.negative]="mc.expectedReturnPct < 0">
                      {{ mc.expectedReturnPct | number:'1.2-2' }}%
                    </div>
                    <div class="card-foot">&#36;{{ mc.expectedNetProfit | number:'1.2-2' }} expected PnL</div>
                  </div>
                  <div class="analysis-card">
                    <div class="metric-label">Risk Of Loss</div>
                    <div class="metric-value negative">{{ mc.riskOfLossPct | number:'1.1-1' }}%</div>
                    <div class="card-foot">Based on 1,000 bootstrap paths</div>
                  </div>
                  <div class="analysis-card">
                    <div class="metric-label">20% DD Risk</div>
                    <div class="metric-value negative">{{ mc.riskOf20pctDrawdownPct | number:'1.1-1' }}%</div>
                    <div class="card-foot">10% DD risk: {{ mc.riskOf10pctDrawdownPct | number:'1.1-1' }}%</div>
                  </div>
                  <div class="analysis-card">
                    <div class="metric-label">VaR 95</div>
                    <div class="metric-value negative">{{ mc.valueAtRisk95Pct | number:'1.2-2' }}%</div>
                    <div class="card-foot">Expected loss threshold</div>
                  </div>
                  <div class="analysis-card">
                    <div class="metric-label">CVaR 95</div>
                    <div class="metric-value negative">{{ mc.conditionalValueAtRisk95Pct | number:'1.2-2' }}%</div>
                    <div class="card-foot">Average loss in the worst tail</div>
                  </div>
                </div>

                <div class="table-wrap analysis-table-wrap">
                  <table class="scenario-table">
                    <thead>
                      <tr>
                        <th>Distribution</th>
                        <th>P05</th>
                        <th>P25</th>
                        <th>P50</th>
                        <th>P75</th>
                        <th>P95</th>
                        <th>Mean</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>Terminal Return</td>
                        <td>{{ mc.terminalReturnPct.p05 | number:'1.2-2' }}%</td>
                        <td>{{ mc.terminalReturnPct.p25 | number:'1.2-2' }}%</td>
                        <td>{{ mc.terminalReturnPct.p50 | number:'1.2-2' }}%</td>
                        <td>{{ mc.terminalReturnPct.p75 | number:'1.2-2' }}%</td>
                        <td>{{ mc.terminalReturnPct.p95 | number:'1.2-2' }}%</td>
                        <td>{{ mc.terminalReturnPct.mean | number:'1.2-2' }}%</td>
                      </tr>
                      <tr>
                        <td>Terminal Equity</td>
                        <td>&#36;{{ mc.terminalEquity.p05 | number:'1.2-2' }}</td>
                        <td>&#36;{{ mc.terminalEquity.p25 | number:'1.2-2' }}</td>
                        <td>&#36;{{ mc.terminalEquity.p50 | number:'1.2-2' }}</td>
                        <td>&#36;{{ mc.terminalEquity.p75 | number:'1.2-2' }}</td>
                        <td>&#36;{{ mc.terminalEquity.p95 | number:'1.2-2' }}</td>
                        <td>&#36;{{ mc.terminalEquity.mean | number:'1.2-2' }}</td>
                      </tr>
                      <tr>
                        <td>Max Drawdown</td>
                        <td>{{ mc.maxDrawdownPct.p05 | number:'1.2-2' }}%</td>
                        <td>{{ mc.maxDrawdownPct.p25 | number:'1.2-2' }}%</td>
                        <td>{{ mc.maxDrawdownPct.p50 | number:'1.2-2' }}%</td>
                        <td>{{ mc.maxDrawdownPct.p75 | number:'1.2-2' }}%</td>
                        <td>{{ mc.maxDrawdownPct.p95 | number:'1.2-2' }}%</td>
                        <td>{{ mc.maxDrawdownPct.mean | number:'1.2-2' }}%</td>
                      </tr>
                    </tbody>
                  </table>
                </div>

                @if (mc.scenarios.baseline || mc.scenarios.stressTests.length || mc.scenarios.regimeFilters.length) {
                  <div class="table-wrap analysis-table-wrap">
                    <table class="scenario-table">
                      <thead>
                        <tr>
                          <th>Scenario</th>
                          <th>Trades</th>
                          <th>Return</th>
                          <th>Net PnL</th>
                          <th>Win Rate</th>
                          <th>Avg Trade</th>
                          <th>Max DD</th>
                          <th>Commission</th>
                        </tr>
                      </thead>
                      <tbody>
                        @if (mc.scenarios.baseline) {
                          <tr>
                            <td>
                              <div>{{ mc.scenarios.baseline.label }}</div>
                              <div class="table-note">{{ mc.scenarios.baseline.description }}</div>
                            </td>
                            <td class="num">{{ mc.scenarios.baseline.tradeCount }}</td>
                            <td class="num" [class.positive]="mc.scenarios.baseline.totalReturnPct > 0" [class.negative]="mc.scenarios.baseline.totalReturnPct < 0">
                              {{ mc.scenarios.baseline.totalReturnPct | number:'1.2-2' }}%
                            </td>
                            <td class="num" [class.positive]="mc.scenarios.baseline.netProfit > 0" [class.negative]="mc.scenarios.baseline.netProfit < 0">
                              &#36;{{ mc.scenarios.baseline.netProfit | number:'1.2-2' }}
                            </td>
                            <td class="num">{{ mc.scenarios.baseline.winRate * 100 | number:'1.1-1' }}%</td>
                            <td class="num">&#36;{{ mc.scenarios.baseline.avgTradePnl | number:'1.2-2' }}</td>
                            <td class="num negative">{{ mc.scenarios.baseline.maxDrawdownPct | number:'1.2-2' }}%</td>
                            <td class="num">&#36;{{ mc.scenarios.baseline.commissionTotal | number:'1.2-2' }}</td>
                          </tr>
                        }
                        @for (scenario of mc.scenarios.stressTests; track scenario.name) {
                          <tr>
                            <td>
                              <div>{{ scenario.label }}</div>
                              <div class="table-note">{{ scenario.description }}</div>
                            </td>
                            <td class="num">{{ scenario.tradeCount }}</td>
                            <td class="num" [class.positive]="scenario.totalReturnPct > 0" [class.negative]="scenario.totalReturnPct < 0">
                              {{ scenario.totalReturnPct | number:'1.2-2' }}%
                            </td>
                            <td class="num" [class.positive]="scenario.netProfit > 0" [class.negative]="scenario.netProfit < 0">
                              &#36;{{ scenario.netProfit | number:'1.2-2' }}
                            </td>
                            <td class="num">{{ scenario.winRate * 100 | number:'1.1-1' }}%</td>
                            <td class="num">&#36;{{ scenario.avgTradePnl | number:'1.2-2' }}</td>
                            <td class="num negative">{{ scenario.maxDrawdownPct | number:'1.2-2' }}%</td>
                            <td class="num">&#36;{{ scenario.commissionTotal | number:'1.2-2' }}</td>
                          </tr>
                        }
                        @for (scenario of mc.scenarios.regimeFilters; track scenario.name) {
                          <tr>
                            <td>
                              <div>{{ scenario.label }}</div>
                              <div class="table-note">{{ scenario.description }}</div>
                            </td>
                            <td class="num">{{ scenario.tradeCount }}</td>
                            <td class="num" [class.positive]="scenario.totalReturnPct > 0" [class.negative]="scenario.totalReturnPct < 0">
                              {{ scenario.totalReturnPct | number:'1.2-2' }}%
                            </td>
                            <td class="num" [class.positive]="scenario.netProfit > 0" [class.negative]="scenario.netProfit < 0">
                              &#36;{{ scenario.netProfit | number:'1.2-2' }}
                            </td>
                            <td class="num">{{ scenario.winRate * 100 | number:'1.1-1' }}%</td>
                            <td class="num">&#36;{{ scenario.avgTradePnl | number:'1.2-2' }}</td>
                            <td class="num negative">{{ scenario.maxDrawdownPct | number:'1.2-2' }}%</td>
                            <td class="num">&#36;{{ scenario.commissionTotal | number:'1.2-2' }}</td>
                          </tr>
                        }
                      </tbody>
                    </table>
                  </div>
                }
              </div>
            }
          }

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
                        <th>Direction</th>
                        <th>Entry Regime</th>
                        <th>Entry Quality</th>
                        <th>Exit Quality</th>
                        <th>Slip Drag</th>
                        <th>Exit Side</th>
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
                          <td class="reason">{{ t.regimeAtEntry || '—' }}</td>
                          <td class="num">{{ t.entrySignalQuality != null ? (t.entrySignalQuality | number:'1.2-2') : '—' }}</td>
                          <td class="num">{{ t.exitTimingQuality != null ? (t.exitTimingQuality | number:'1.2-2') : '—' }}</td>
                          <td class="num">{{ t.slippageDragBps | number:'1.1-1' }} bps</td>
                          <td
                            class="side"
                            [class.side-buy]="t.exitSide === 'buy'"
                            [class.side-sell]="t.exitSide === 'sell'"
                          >{{ t.exitSide || '—' }}</td>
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
    .page { padding: 1.25rem; margin: 0 auto; max-width: 1280px; }
    .breadcrumb { margin-bottom: 1rem; }
    .back-link { color: var(--accent-300); font-size: 0.875rem; text-decoration: none; }
    .detail-header { margin-bottom: 1.5rem; }
    .page-title { color: var(--text-strong); font-size: 1.65rem; font-weight: 650; margin-bottom: 0.375rem; }
    .sub-meta { display: flex; align-items: center; gap: 0.75rem; }
    .mono { font-family: monospace; color: var(--text-soft); font-size: 0.875rem; }

    .status-badge {
      border: 1px solid color-mix(in srgb, currentColor 28%, transparent);
      border-radius: 999px; font-size: 0.75rem; font-weight: 600;
      padding: 0.125rem 0.625rem; text-transform: uppercase; letter-spacing: 0.4px;
    }
    .status-queued   { background: rgba(115, 126, 166, 0.12); color: var(--text-muted); }
    .status-running  { background: rgba(123, 223, 242, 0.12);  color: var(--accent-300); }
    .status-completed{ background: rgba(95, 226, 161, 0.12);   color: var(--positive-300); }
    .status-failed   { background: rgba(255, 127, 143, 0.12);    color: var(--negative-300); }
    .status-cancelled{ background: rgba(247, 191, 83, 0.12);   color: var(--warning-300); }

    .alert-error {
      background: rgba(217, 78, 99, 0.12); border: 1px solid rgba(255, 127, 143, 0.24);
      border-radius: var(--radius-md); color: var(--negative-300); font-size: 0.875rem;
      padding: 0.75rem 1rem; margin-bottom: 1.5rem;
    }
    .running-banner {
      align-items: center; background: rgba(123, 223, 242, 0.08);
      border: 1px solid rgba(123, 223, 242, 0.24); border-radius: var(--radius-md);
      color: var(--accent-300); display: flex; font-size: 0.875rem;
      gap: 0.625rem; margin-bottom: 1.5rem; padding: 0.875rem 1.25rem;
    }

    .section-title {
      color: var(--text-strong); font-size: 1rem; font-weight: 650; margin-bottom: 0.875rem;
    }
    .metrics-section { margin-bottom: 2rem; }
    .metrics-grid {
      display: grid; grid-template-columns: repeat(auto-fill, minmax(160px, 1fr)); gap: 0.75rem;
    }
    .metric-card {
      background: linear-gradient(180deg, color-mix(in srgb, var(--surface-2) 92%, transparent), color-mix(in srgb, var(--surface-3) 88%, transparent));
      border: 1px solid var(--border-subtle); border-radius: var(--radius-lg);
      padding: 0.875rem 1rem;
    }
    .metric-card.highlight { border-color: color-mix(in srgb, var(--accent-400) 20%, var(--border-subtle)); background: color-mix(in srgb, var(--surface-4) 72%, transparent); }
    .metric-label { color: var(--text-muted); font-size: 0.75rem; margin-bottom: 0.25rem; }
    .metric-value { color: var(--text-strong); font-size: 1.25rem; font-weight: 700; }
    .metric-card.highlight .metric-value { font-size: 1.5rem; }
    .positive { color: var(--positive-300) !important; }
    .negative { color: var(--negative-300) !important; }

    .analysis-section { margin-bottom: 2rem; }
    .analysis-grid {
      display: grid; gap: 0.75rem; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
      margin-bottom: 1rem;
    }
    .analysis-card {
      background: linear-gradient(180deg, color-mix(in srgb, var(--surface-2) 92%, transparent), color-mix(in srgb, var(--surface-3) 88%, transparent));
      border: 1px solid var(--border-subtle); border-radius: var(--radius-lg); padding: 0.875rem 1rem;
    }
    .card-foot { color: var(--text-muted); font-size: 0.75rem; margin-top: 0.35rem; }
    .analysis-table-wrap { margin-bottom: 1rem; }
    .scenario-table {
      border-collapse: collapse; font-size: 0.8125rem; min-width: 920px; width: 100%;
    }
    .table-note { color: var(--text-muted); font-size: 0.75rem; margin-top: 0.2rem; }

    .chart-section { margin-bottom: 2rem; }
    .chart-container {
      background: #09101f; border: 1px solid var(--border-subtle); border-radius: var(--radius-xl);
      height: 280px; width: 100%;
    }

    .trades-section { margin-bottom: 2rem; }
    .trades-header { display: flex; align-items: baseline; gap: 0.75rem; margin-bottom: 0.875rem; }
    .trade-count { color: var(--text-soft); font-size: 0.875rem; }
    .empty-trades { color: var(--text-muted); }
    .table-wrap { overflow-x: auto; }
    .trades-table {
      border-collapse: collapse; font-size: 0.8125rem; min-width: 1220px; width: 100%;
    }
    th {
      background: color-mix(in srgb, var(--surface-4) 78%, transparent); border-bottom: 1px solid var(--border-subtle); color: var(--text-muted);
      font-weight: 500; padding: 0.5rem 0.75rem; text-align: left; white-space: nowrap;
    }
    td { border-bottom: 1px solid color-mix(in srgb, var(--border-subtle) 70%, transparent); color: var(--text-main); padding: 0.5rem 0.75rem; }
    tr:last-child td { border-bottom: none; }
    tr.win td { background: rgba(95, 226, 161, 0.04); }
    tr.loss td { background: rgba(255, 127, 143, 0.04); }
    .symbol { font-weight: 600; color: var(--text-strong); }
    .side { font-weight: 600; text-transform: uppercase; font-size: 0.75rem; }
    .side-buy  { color: var(--positive-300); }
    .side-sell { color: var(--negative-300); }
    .num { text-align: right; font-variant-numeric: tabular-nums; }
    .pnl { font-weight: 600; }
    .reason { color: var(--text-muted); font-size: 0.75rem; }

    .pagination {
      align-items: center; display: flex; gap: 1rem; justify-content: center;
      margin-top: 1rem;
    }
    .page-info { color: var(--text-muted); font-size: 0.875rem; }

    .btn {
      border-radius: 999px; cursor: pointer;
      font-size: 0.875rem; font-weight: 600; padding: 0.5rem 1rem;
      text-decoration: none; transition: opacity 0.15s;
      &:disabled { opacity: 0.4; cursor: not-allowed; }
    }
    .btn-ghost {
      background: color-mix(in srgb, var(--surface-4) 78%, transparent); border: 1px solid var(--border-subtle); color: var(--text-main);
      &:hover:not(:disabled) { border-color: color-mix(in srgb, var(--accent-400) 32%, var(--border-subtle)); }
    }
    .btn-sm { padding: 0.25rem 0.75rem; font-size: 0.8125rem; }
    .loading-row { align-items: center; color: var(--text-muted); display: flex; gap: 0.5rem; padding: 2rem; }
    .spinner {
      display: inline-block; width: 1rem; height: 1rem;
      border: 2px solid rgba(255,255,255,0.2); border-top-color: var(--accent-300);
      border-radius: 50%; animation: spin 0.6s linear infinite;
    }
    @media (max-width: 900px) {
      .page { padding: 1rem; }
    }
    @keyframes spin { to { transform: rotate(360deg); } }
  `],
})
export class BacktestDetailComponent implements OnInit, AfterViewInit, AfterViewChecked, OnDestroy {
  private readonly store = inject(Store);
  private readonly route = inject(ActivatedRoute);
  private readonly backtestService = inject(BacktestService);
  private readonly destroy$ = new Subject<void>();

  @ViewChild('chartContainer') chartContainerRef!: ElementRef<HTMLDivElement>;

  jobId!: string;
  job: BacktestJob | null = null;
  result: BacktestResult | null = null;
  trades: BacktestTradesPage | null = null;
  resultError: string | null = null;
  tradesOffset = 0;
  readonly tradesPageSize = 50;

  private chart: IChartApi | null = null;
  private lineSeries: ISeriesApi<'Line'> | null = null;
  private chartReady = false;
  private pendingEquityCurve: LineData[] | null = null;

  ngOnInit(): void {
    this.jobId = this.route.snapshot.paramMap.get('jobId')!;

    // Watch the job entity; if not in store (direct navigation), fetch it
    this.store
      .select(selectBacktestEntities)
      .pipe(takeUntil(this.destroy$))
      .subscribe((entities) => {
        this.job = entities[this.jobId] ?? null;
        if (!this.job) {
          this.backtestService.getStatus(this.jobId).pipe(takeUntil(this.destroy$)).subscribe((job) => {
            this.job = job;
          });
        }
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

    // Track result-load errors
    this.store
      .select(selectBacktestError)
      .pipe(takeUntil(this.destroy$))
      .subscribe((err) => {
        if (err && !this.result) {
          this.resultError = err;
        }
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
