// Backtest list & run form
import {
  Component,
  OnInit,
  OnDestroy,
  inject,
} from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { RouterLink } from '@angular/router';
import { Store } from '@ngrx/store';
import { Subject, takeUntil } from 'rxjs';

import {
  loadBacktests,
  submitBacktest,
  cancelBacktest,
  selectBacktest,
} from '../../store/backtest/backtest.actions';
import {
  selectAllBacktests,
  selectBacktestLoading,
  selectBacktestSubmitting,
  selectBacktestError,
} from '../../store/backtest/backtest.selectors';
import { loadStrategies, loadStrategyVersions } from '../../store/strategy/strategy.actions';
import {
  selectAllStrategies,
  selectVersionsForStrategy,
} from '../../store/strategy/strategy.selectors';
import { BacktestJob, SubmitBacktestRequest } from '../../shared/models/backtest.model';
import { StrategyVersion } from '../../shared/models/strategy.model';

interface RunForm {
  strategyId: string;
  versionId: string;
  startDate: string;
  endDate: string;
  symbols: string;           // comma-separated input
  initialCapital: number;
  commissionModel: string;
  slippageModel: string;
  dataGranularity: string;
  benchmarkSymbol: string;
  warmUpPeriods: number;
}

@Component({
  selector: 'app-backtest-list',
  standalone: true,
  imports: [CommonModule, FormsModule, RouterLink],
  template: `
    <div class="page">
      <div class="page-header">
        <h2 class="page-title">Backtests</h2>
        <button class="btn btn-primary" (click)="toggleForm()">
          {{ showForm ? '✕ Close' : '+ Run Backtest' }}
        </button>
      </div>

      <!-- Run Backtest Form -->
      @if (showForm) {
        <div class="run-panel">
          <h3 class="panel-title">New Backtest</h3>

          @if (submitError$ | async; as err) {
            <div class="alert alert-error">{{ err }}</div>
          }

          <div class="form-grid">
            <!-- Strategy -->
            <div class="field">
              <label>Strategy</label>
              <select [(ngModel)]="form.strategyId" (ngModelChange)="onStrategyChange($event)">
                <option value="">— select —</option>
                @for (s of strategies$ | async; track s.id) {
                  <option [value]="s.id">{{ s.name }} ({{ s.type }})</option>
                }
              </select>
            </div>

            <!-- Version -->
            <div class="field">
              <label>Version</label>
              <select [(ngModel)]="form.versionId" [disabled]="!form.strategyId">
                <option value="">— select —</option>
                @for (v of currentVersions; track v.id) {
                  <option [value]="v.id">v{{ v.version }} — {{ v.changeSummary || 'no summary' }}</option>
                }
              </select>
            </div>

            <!-- Date range -->
            <div class="field">
              <label>Start Date</label>
              <input type="date" [(ngModel)]="form.startDate" />
            </div>
            <div class="field">
              <label>End Date</label>
              <input type="date" [(ngModel)]="form.endDate" />
            </div>

            <!-- Symbols -->
            <div class="field field-wide">
              <label>Symbols <span class="hint">(comma-separated, e.g. AAPL,MSFT)</span></label>
              <input type="text" [(ngModel)]="form.symbols" placeholder="AAPL,MSFT" />
            </div>

            <!-- Capital -->
            <div class="field">
              <label>Initial Capital ($)</label>
              <input type="number" [(ngModel)]="form.initialCapital" min="100" />
            </div>

            <!-- Granularity -->
            <div class="field">
              <label>Data Granularity</label>
              <select [(ngModel)]="form.dataGranularity">
                <option value="1Min">1 Min</option>
                <option value="5Min">5 Min</option>
                <option value="15Min">15 Min</option>
                <option value="1Hour">1 Hour</option>
                <option value="1Day">1 Day</option>
              </select>
            </div>

            <!-- Commission -->
            <div class="field">
              <label>Commission Model</label>
              <select [(ngModel)]="form.commissionModel">
                <option value="zero">Zero</option>
                <option value="per_share">Per Share</option>
                <option value="percentage">Percentage</option>
              </select>
            </div>

            <!-- Slippage -->
            <div class="field">
              <label>Slippage Model</label>
              <select [(ngModel)]="form.slippageModel">
                <option value="zero">Zero</option>
                <option value="fixed_bps">Fixed BPS</option>
                <option value="market_impact">Market Impact</option>
              </select>
            </div>

            <!-- Benchmark -->
            <div class="field">
              <label>Benchmark Symbol</label>
              <input type="text" [(ngModel)]="form.benchmarkSymbol" placeholder="SPY" />
            </div>

            <!-- Warm-up -->
            <div class="field">
              <label>Warm-Up Periods</label>
              <input type="number" [(ngModel)]="form.warmUpPeriods" min="0" />
            </div>
          </div>

          <div class="form-actions">
            <button
              class="btn btn-primary"
              (click)="runBacktest()"
              [disabled]="(submitting$ | async) || !isFormValid()"
            >
              @if (submitting$ | async) { <span class="spinner"></span> Queuing… }
              @else { Run Backtest }
            </button>
            <button class="btn btn-ghost" (click)="toggleForm()">Cancel</button>
          </div>
        </div>
      }

      <!-- Job list -->
      @if (loading$ | async) {
        <div class="loading-row"><span class="spinner"></span> Loading…</div>
      }

      @if (submitError$ | async; as error) {
        <div class="alert alert-error">{{ error }}</div>
      }

      @if (jobs$ | async; as jobs) {
        @if (jobs.length === 0 && !(loading$ | async)) {
          <div class="empty-state">
            <p>No backtests yet.</p>
            <button class="btn btn-primary" (click)="toggleForm()">Run your first backtest</button>
          </div>
        } @else {
          <div class="job-list">
            @for (job of jobs; track job.id) {
              <div class="job-row" (click)="viewJob(job)">
                <div class="job-left">
                  <span class="job-id">{{ job.id.slice(0, 8) }}…</span>
                  <span class="status-badge status-{{ job.status }}">{{ job.status }}</span>
                  @if (job.status === 'running') {
                    <span class="progress-label">{{ job.progressPercent | number:'1.0-0' }}%</span>
                  }
                </div>
                <div class="job-meta">
                  <span>{{ job.createdAt | date:'MMM d, y HH:mm' }}</span>
                </div>
                <div class="job-actions" (click)="$event.stopPropagation()">
                  @if (job.status === 'completed') {
                    <a [routerLink]="['/backtests', job.id]" class="btn btn-sm btn-ghost">Results</a>
                  }
                  @if (job.status === 'queued' || job.status === 'running') {
                    <button
                      class="btn btn-sm btn-danger"
                      (click)="cancel(job.id)"
                    >Cancel</button>
                  }
                </div>
              </div>
            }
          </div>
        }
      }
    </div>
  `,
  styles: [`
    .page { padding: 1.5rem 2rem; max-width: 1100px; }
    .page-header {
      display: flex; align-items: center; justify-content: space-between;
      margin-bottom: 1.5rem;
    }
    .page-title { font-size: 1.375rem; font-weight: 600; color: #e6edf3; }

    /* Run panel */
    .run-panel {
      background: #161b22; border: 1px solid #30363d; border-radius: 8px;
      padding: 1.5rem; margin-bottom: 1.5rem;
    }
    .panel-title { color: #e6edf3; font-size: 1rem; font-weight: 600; margin-bottom: 1rem; }
    .form-grid {
      display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 0.875rem;
    }
    .field { display: flex; flex-direction: column; gap: 0.25rem; }
    .field-wide { grid-column: span 2; }
    label { color: #8b949e; font-size: 0.8125rem; font-weight: 500; }
    .hint { font-weight: 400; color: #6e7681; }
    input, select {
      background: #0d1117; border: 1px solid #30363d; border-radius: 6px;
      color: #e6edf3; font-size: 0.875rem; padding: 0.4rem 0.625rem;
      outline: none;
      &:focus { border-color: #58a6ff; }
      &:disabled { opacity: 0.4; }
    }
    .form-actions { display: flex; gap: 0.75rem; margin-top: 1.25rem; }

    /* Job list */
    .job-list { display: flex; flex-direction: column; gap: 0.5rem; }
    .job-row {
      background: #161b22; border: 1px solid #30363d; border-radius: 6px;
      cursor: pointer; display: flex; align-items: center;
      justify-content: space-between; padding: 0.875rem 1.25rem;
      transition: border-color 0.15s;
      &:hover { border-color: #58a6ff; }
    }
    .job-left { display: flex; align-items: center; gap: 0.75rem; }
    .job-id { color: #6e7681; font-family: monospace; font-size: 0.875rem; }
    .job-meta { color: #8b949e; font-size: 0.8125rem; }
    .job-actions { display: flex; gap: 0.5rem; }
    .progress-label { color: #58a6ff; font-size: 0.8125rem; }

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

    /* Shared */
    .btn {
      border: none; border-radius: 6px; cursor: pointer;
      font-size: 0.875rem; font-weight: 600; padding: 0.5rem 1rem;
      text-decoration: none; transition: opacity 0.15s; display: inline-flex;
      align-items: center; gap: 0.375rem;
      &:disabled { opacity: 0.5; cursor: not-allowed; }
    }
    .btn-primary { background: #238636; color: #fff; &:hover:not(:disabled) { background: #2ea043; } }
    .btn-ghost {
      background: transparent; border: 1px solid #30363d; color: #c9d1d9;
      &:hover { border-color: #8b949e; }
    }
    .btn-danger {
      background: transparent; border: 1px solid #f85149; color: #f85149;
      &:hover { background: rgba(248,81,73,0.1); }
    }
    .btn-sm { padding: 0.25rem 0.75rem; font-size: 0.8125rem; }
    .alert-error {
      background: rgba(248,81,73,0.1); border: 1px solid rgba(248,81,73,0.4);
      border-radius: 6px; color: #f85149; font-size: 0.875rem;
      padding: 0.75rem 1rem; margin-bottom: 1rem;
    }
    .empty-state {
      align-items: center; color: #8b949e; display: flex;
      flex-direction: column; gap: 1rem; padding: 4rem 1rem;
    }
    .loading-row {
      align-items: center; color: #8b949e; display: flex; gap: 0.5rem; padding: 2rem;
    }
    .spinner {
      display: inline-block; width: 1rem; height: 1rem;
      border: 2px solid rgba(255,255,255,0.2); border-top-color: #58a6ff;
      border-radius: 50%; animation: spin 0.6s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
  `],
})
export class BacktestListComponent implements OnInit, OnDestroy {
  private readonly store = inject(Store);
  private readonly destroy$ = new Subject<void>();

  readonly jobs$ = this.store.select(selectAllBacktests);
  readonly loading$ = this.store.select(selectBacktestLoading);
  readonly submitting$ = this.store.select(selectBacktestSubmitting);
  readonly submitError$ = this.store.select(selectBacktestError);
  readonly strategies$ = this.store.select(selectAllStrategies);

  showForm = false;
  currentVersions: StrategyVersion[] = [];

  form: RunForm = {
    strategyId: '',
    versionId: '',
    startDate: '',
    endDate: '',
    symbols: '',
    initialCapital: 10000,
    commissionModel: 'zero',
    slippageModel: 'zero',
    dataGranularity: '1Day',
    benchmarkSymbol: 'SPY',
    warmUpPeriods: 30,
  };

  ngOnInit(): void {
    this.store.dispatch(loadBacktests({}));
    this.store.dispatch(loadStrategies());

    const fmt = (d: Date) => d.toISOString().split('T')[0];
    const today = new Date();
    const yesterday = new Date(today);
    yesterday.setDate(today.getDate() - 1);
    const oneYearAgo = new Date(today);
    oneYearAgo.setFullYear(today.getFullYear() - 1);
    this.form.startDate = fmt(oneYearAgo);
    this.form.endDate = fmt(yesterday);
  }

  ngOnDestroy(): void {
    this.destroy$.next();
    this.destroy$.complete();
  }

  toggleForm(): void {
    this.showForm = !this.showForm;
  }

  onStrategyChange(strategyId: string): void {
    this.form.versionId = '';
    this.currentVersions = [];
    if (!strategyId) return;
    this.store.dispatch(loadStrategyVersions({ strategyId }));
    this.store
      .select(selectVersionsForStrategy(strategyId))
      .pipe(takeUntil(this.destroy$))
      .subscribe((versions) => {
        this.currentVersions = versions;
        if (versions.length > 0) {
          this.form.versionId = versions[0].id;
          const symbols = (versions[0].config as unknown as { universe?: { symbols?: string[] } })
            ?.universe?.symbols;
          if (symbols?.length) {
            this.form.symbols = symbols.join(', ');
          }
        }
      });
  }

  isFormValid(): boolean {
    return (
      !!this.form.strategyId &&
      !!this.form.versionId &&
      !!this.form.startDate &&
      !!this.form.endDate &&
      !!this.form.symbols.trim()
    );
  }

  runBacktest(): void {
    if (!this.isFormValid()) return;
    const request: SubmitBacktestRequest = {
      strategy_version_id: this.form.versionId,
      start_date: this.form.startDate,
      end_date: this.form.endDate,
      symbols: this.form.symbols
        .split(',')
        .map((s) => s.trim().toUpperCase())
        .filter(Boolean),
      initial_capital: this.form.initialCapital,
      commission_model: this.form.commissionModel,
      slippage_model: this.form.slippageModel,
      use_level2: false,
      data_granularity: this.form.dataGranularity,
      benchmark_symbol: this.form.benchmarkSymbol,
      warm_up_periods: this.form.warmUpPeriods,
    };
    this.store.dispatch(submitBacktest({ request }));
    this.showForm = false;
  }

  viewJob(job: BacktestJob): void {
    this.store.dispatch(selectBacktest({ jobId: job.id }));
  }

  cancel(jobId: string): void {
    if (confirm('Cancel this backtest?')) {
      this.store.dispatch(cancelBacktest({ jobId }));
    }
  }
}
