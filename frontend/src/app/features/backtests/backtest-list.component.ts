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
import { Subject, take, takeUntil } from 'rxjs';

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
import { OptimizationRunHistory } from '../../shared/models/optimization-history.model';
import { StrategyConfig, StrategyVersion } from '../../shared/models/strategy.model';
import { OptimizationHistoryService } from '../../core/services/optimization-history.service';
import { AppIconComponent } from '../../shared/ui/app-icon.component';
import {
  ValidationClassification,
  classifyBacktestSetup,
  extractBacktestSetup,
  latestOptimizationForVersion,
} from '../../shared/utils/validation-workflow';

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

interface SuggestedDateWindow {
  startDate: string;
  endDate: string;
  displacedRunCount: number;
}

@Component({
  selector: 'app-backtest-list',
  standalone: true,
  imports: [CommonModule, FormsModule, RouterLink, AppIconComponent],
  template: `
    <div class="page-shell">
      <section class="page-header">
        <div>
          <p class="page-header__eyebrow">Research</p>
          <h1 class="page-header__title">Backtest Lab</h1>
          <p class="page-header__description">
            Launch simulations, monitor execution progress, and jump into result
            analysis with a workflow built for frequent strategy iteration.
          </p>
        </div>
        <div class="page-header__actions">
          <button class="app-button" (click)="toggleForm()">
            <app-icon [name]="showForm ? 'alert' : 'plus'" [size]="15"></app-icon>
            {{ showForm ? 'Close runner' : 'Run backtest' }}
          </button>
        </div>
      </section>

      <!-- Run Backtest Form -->
      @if (showForm) {
        <div class="run-panel">
          <div class="run-panel__header">
            <h3 class="panel-title">New Backtest</h3>
            @if (stagedValidationMode) {
              <span
                class="validation-setup-badge"
                [ngClass]="stagedValidationMode === 'in_sample' ? 'validation-setup-badge--reproduction' : 'validation-setup-badge--holdout'"
              >
                {{ stagedValidationMode === 'in_sample' ? 'Loaded reproduction setup' : 'Loaded holdout setup' }}
              </span>
            }
          </div>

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
              <select
                [(ngModel)]="form.versionId"
                (ngModelChange)="onVersionChange($event)"
                [disabled]="!form.strategyId"
              >
                <option value="">— select —</option>
                @for (v of currentVersions; track v.id) {
                  <option [value]="v.id">v{{ v.version }} — {{ v.changeSummary || 'no summary' }}</option>
                }
              </select>
            </div>

            <!-- Date range -->
            <div class="field">
              <label>Start Date</label>
              <input type="date" [(ngModel)]="form.startDate" (ngModelChange)="onDateRangeChange()" />
            </div>
            <div class="field">
              <label>End Date</label>
              <input type="date" [(ngModel)]="form.endDate" (ngModelChange)="onDateRangeChange()" />
            </div>

            <div class="field field-wide">
              <div class="coverage-card">
                <div class="coverage-card__header">
                  <div>
                    <div class="coverage-card__title">Optimization Coverage</div>
                    <div class="coverage-card__copy">
                      Check which windows this strategy has already been optimized on before you reuse the same range in a backtest.
                    </div>
                  </div>
                  @if (historyLoading) {
                    <span class="coverage-chip">
                      <span class="spinner spinner-small"></span>
                      Checking…
                    </span>
                  }
                </div>

                @if (!form.strategyId) {
                  <div class="coverage-note">Select a strategy to load optimization history.</div>
                } @else if (historyError) {
                  <div class="coverage-note coverage-note--error">{{ historyError }}</div>
                } @else if (historyLoading) {
                  <div class="coverage-note">Loading optimization history…</div>
                } @else if (optimizationHistory.length === 0) {
                  <div class="coverage-note">No persisted optimization history yet for this strategy.</div>
                } @else if (completedOptimizationHistory.length === 0) {
                  <div class="coverage-note coverage-note--info">
                    No completed optimization windows yet. Previous attempts are listed below, but they will not block a fresh backtest range.
                  </div>
                } @else {
                  @if (currentValidationClassification; as validation) {
                    <div
                      class="coverage-note"
                      [ngClass]="validationToneClass(validation)"
                    >
                      <strong>{{ validation.label }}:</strong>
                      {{ validation.description }}
                    </div>
                  }

                  @if (matchingWindowRuns.length > 0) {
                    <div class="coverage-note coverage-note--warning">
                      This backtest window exactly matches {{ matchingWindowRuns.length }} completed optimization run{{ matchingWindowRuns.length === 1 ? '' : 's' }}.
                    </div>
                  } @else if (overlappingWindowRuns.length > 0) {
                    <div class="coverage-note coverage-note--info">
                      This backtest window overlaps {{ overlappingWindowRuns.length }} completed optimization run{{ overlappingWindowRuns.length === 1 ? '' : 's' }}.
                    </div>
                  } @else {
                    <div class="coverage-note coverage-note--ok">
                      This backtest window does not overlap any completed optimization windows.
                    </div>
                  }

                  @if (suggestedWindow) {
                    <div class="coverage-suggestion">
                      <div>
                        <div class="coverage-suggestion__title">Suggested fresh window</div>
                        <div class="coverage-suggestion__range">
                          {{ suggestedWindow.startDate }} to {{ suggestedWindow.endDate }}
                        </div>
                        <div class="coverage-suggestion__copy">
                          Same length as your current range, shifted away from {{ suggestedWindow.displacedRunCount }} completed optimization run{{ suggestedWindow.displacedRunCount === 1 ? '' : 's' }}.
                        </div>
                      </div>
                      <button
                        type="button"
                        class="app-button--ghost coverage-suggestion__action"
                        (click)="applySuggestedWindow()"
                      >
                        Use suggested window
                      </button>
                    </div>
                  }

                  <div class="coverage-summary">
                    <span class="coverage-chip">
                      Completed windows: {{ completedOptimizationHistory.length }}
                    </span>
                    @if (selectedVersionHistory.length > 0) {
                      <span class="coverage-chip">Selected version: {{ selectedVersionHistory.length }} run{{ selectedVersionHistory.length === 1 ? '' : 's' }}</span>
                    }
                    @if (otherVersionHistoryCount > 0) {
                      <span class="coverage-chip">{{ otherVersionHistoryCount }} other-version run{{ otherVersionHistoryCount === 1 ? '' : 's' }}</span>
                    }
                  </div>

                  @if (activeOptimizationPreset) {
                    <div class="coverage-shortcuts">
                      <div>
                        <div class="coverage-shortcuts__title">Validation Shortcuts</div>
                        <div class="coverage-shortcuts__copy">
                          Load the optimizer’s exact training setup for reproduction, or jump to a clean holdout window using the same basket and interval.
                        </div>
                        @if (holdoutValidationWindow) {
                          <div class="coverage-shortcuts__range">
                            Holdout suggestion: {{ holdoutValidationWindow.startDate }} to {{ holdoutValidationWindow.endDate }}
                          </div>
                        }
                      </div>
                      <div class="coverage-shortcuts__actions">
                        <button
                          type="button"
                          class="app-button--ghost coverage-suggestion__action"
                          (click)="applyInSampleReproduction()"
                        >
                          Load in-sample reproduction
                        </button>
                        <button
                          type="button"
                          class="app-button--ghost coverage-suggestion__action"
                          (click)="applyOutOfSampleHoldout()"
                          [disabled]="!holdoutValidationWindow"
                        >
                          Load out-of-sample holdout
                        </button>
                      </div>
                    </div>
                  }

                  <div class="coverage-list">
                    @for (run of optimizationHistoryPreview; track run.id) {
                      <div class="coverage-row">
                        <div class="coverage-row__main">
                          <span class="coverage-method">{{ optimizationMethodLabel(run) }}</span>
                          <span class="coverage-status coverage-status-{{ run.status }}">{{ run.status }}</span>
                          <span class="coverage-range">{{ run.startDate }} to {{ run.endDate }}</span>
                        </div>
                        <div class="coverage-row__meta">
                          <span>{{ optimizationVersionLabel(run) }}</span>
                          @if (run.dataGranularity) {
                            <span>{{ run.dataGranularity }}</span>
                          }
                          <span>{{ run.createdAt | date:'MMM d, y' }}</span>
                        </div>
                      </div>
                    }
                  </div>
                }
              </div>
            </div>

            <!-- Symbols -->
            <div class="field field-wide">
              <label>Symbols <span class="hint">(comma-separated, e.g. AAPL,MSFT)</span></label>
              <input
                type="text"
                [(ngModel)]="form.symbols"
                (ngModelChange)="onSymbolsInput()"
                placeholder="AAPL,MSFT"
              />

              @if (activeOptimizationPreset; as preset) {
                <div class="symbol-alignment-card">
                  <div>
                    <div class="symbol-alignment-card__title">Optimization-aligned symbol set available</div>
                    <div class="symbol-alignment-card__copy">
                      Latest completed {{ optimizationMethodLabel(preset) }} run for {{ optimizationVersionLabel(preset) }}
                      used {{ preset.symbols.length }} symbol{{ preset.symbols.length === 1 ? '' : 's' }}
                      @if (preset.startDate && preset.endDate) {
                        <span> across {{ preset.startDate }} to {{ preset.endDate }}</span>
                      }.
                    </div>
                    <div class="symbol-alignment-card__chips">
                      <span class="coverage-chip">{{ preset.symbols.join(', ') }}</span>
                    </div>
                  </div>
                  <div class="symbol-alignment-card__actions">
                    <button
                      type="button"
                      class="app-button--ghost coverage-suggestion__action"
                      (click)="applyOptimizedSymbols()"
                    >
                      Use optimized symbols
                    </button>
                    <button
                      type="button"
                      class="app-button--ghost coverage-suggestion__action"
                      (click)="applyOptimizationWindow()"
                    >
                      Use optimization window
                    </button>
                    <button
                      type="button"
                      class="app-button--ghost coverage-suggestion__action"
                      (click)="applyStrategyUniverseSymbols()"
                    >
                      Use strategy universe
                    </button>
                  </div>
                </div>
              }
            </div>

            <!-- Capital -->
            <div class="field">
              <label>Initial Capital ($)</label>
              <input type="number" [(ngModel)]="form.initialCapital" min="100" />
            </div>

            <!-- Granularity -->
            <div class="field">
              <label>Data Granularity</label>
              <select [(ngModel)]="form.dataGranularity" (ngModelChange)="onDataGranularityChange()">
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
              class="app-button"
              (click)="runBacktest()"
              [disabled]="(submitting$ | async) || !isFormValid()"
            >
              @if (submitting$ | async) { <span class="spinner"></span> Queuing… }
              @else { Run Backtest }
            </button>
            <button class="app-button--ghost" (click)="toggleForm()">Cancel</button>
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
            <button class="app-button" (click)="toggleForm()">Run your first backtest</button>
          </div>
        } @else {
          <div class="job-list">
            @for (job of jobs; track job.id) {
              <div class="job-row" (click)="viewJob(job)">
                <div class="job-left">
                  <span class="job-id">{{ job.id.slice(0, 8) }}…</span>
                  <span class="status-badge status-{{ job.status }}">{{ job.status }}</span>
                  @if (jobValidationClassification(job); as classification) {
                    <span class="validation-badge validation-badge--{{ classification.mode }}">
                      {{ classification.label }}
                    </span>
                  }
                  @if (job.status === 'running') {
                    <span class="progress-label">{{ job.progressPercent | number:'1.0-0' }}%</span>
                  }
                </div>
                <div class="job-meta">
                  <span>{{ job.createdAt | date:'MMM d, y HH:mm' }}</span>
                </div>
                <div class="job-actions" (click)="$event.stopPropagation()">
                  @if (job.status === 'completed') {
                    <a [routerLink]="['/backtests', job.id]" class="app-button--ghost action-button">Results</a>
                  }
                  @if (job.status === 'queued' || job.status === 'running') {
                    <button
                      class="app-button--danger action-button"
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
    .run-panel__header {
      align-items: center;
      display: flex;
      gap: 0.75rem;
      justify-content: space-between;
      margin-bottom: 1rem;
    }
    .run-panel {
      background: linear-gradient(180deg, color-mix(in srgb, var(--surface-2) 92%, transparent), color-mix(in srgb, var(--surface-3) 88%, transparent));
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-xl);
      box-shadow: var(--shadow-soft);
      padding: 1.5rem; margin-bottom: 1.5rem;
    }
    .panel-title { color: var(--text-strong); font-size: 1rem; font-weight: 650; margin: 0; }
    .validation-setup-badge {
      border: 1px solid color-mix(in srgb, currentColor 24%, transparent);
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.03em;
      padding: 0.3rem 0.7rem;
      text-transform: uppercase;
      white-space: nowrap;
    }
    .validation-setup-badge--reproduction {
      background: rgba(95, 226, 161, 0.12);
      color: var(--positive-300);
    }
    .validation-setup-badge--holdout {
      background: rgba(123, 223, 242, 0.12);
      color: var(--accent-300);
    }
    .form-grid {
      display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 0.875rem;
    }
    .field { display: flex; flex-direction: column; gap: 0.25rem; }
    .field-wide { grid-column: span 2; }
    label { color: var(--text-muted); font-size: 0.8125rem; font-weight: 600; }
    .hint { font-weight: 400; color: var(--text-soft); }
    input, select {
      background: color-mix(in srgb, var(--surface-4) 78%, transparent);
      border: 1px solid var(--border-subtle); border-radius: 1rem;
      color: var(--text-strong); font-size: 0.875rem; padding: 0.75rem 0.875rem;
      outline: none;
      &:focus { border-color: color-mix(in srgb, var(--accent-400) 42%, transparent); }
      &:disabled { opacity: 0.4; }
    }
    .form-actions { display: flex; gap: 0.75rem; margin-top: 1.25rem; }
    .coverage-card {
      background: color-mix(in srgb, var(--surface-4) 66%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 1rem;
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
      padding: 0.9rem 1rem;
    }
    .coverage-card__header {
      align-items: flex-start;
      display: flex;
      gap: 0.75rem;
      justify-content: space-between;
    }
    .coverage-card__title {
      color: var(--text-strong);
      font-size: 0.85rem;
      font-weight: 650;
    }
    .coverage-card__copy {
      color: var(--text-soft);
      font-size: 0.78rem;
      line-height: 1.5;
      margin-top: 0.2rem;
    }
    .coverage-summary {
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
    }
    .coverage-chip {
      align-items: center;
      background: color-mix(in srgb, var(--surface-2) 72%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 999px;
      color: var(--text-soft);
      display: inline-flex;
      font-size: 0.72rem;
      gap: 0.35rem;
      padding: 0.25rem 0.65rem;
    }
    .coverage-note {
      background: color-mix(in srgb, var(--surface-2) 72%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 0.9rem;
      color: var(--text-muted);
      font-size: 0.8rem;
      line-height: 1.5;
      padding: 0.7rem 0.85rem;
    }
    .coverage-note--warning {
      background: rgba(247, 191, 83, 0.12);
      border-color: rgba(247, 191, 83, 0.24);
      color: var(--warning-300);
    }
    .coverage-note--info {
      background: rgba(123, 223, 242, 0.12);
      border-color: rgba(123, 223, 242, 0.24);
      color: var(--accent-300);
    }
    .coverage-note--ok {
      background: rgba(95, 226, 161, 0.12);
      border-color: rgba(95, 226, 161, 0.24);
      color: var(--positive-300);
    }
    .coverage-note--error {
      background: rgba(217, 78, 99, 0.12);
      border-color: rgba(255, 127, 143, 0.24);
      color: var(--negative-300);
    }
    .coverage-list {
      display: flex;
      flex-direction: column;
      gap: 0.45rem;
    }
    .coverage-suggestion {
      align-items: center;
      background: color-mix(in srgb, var(--surface-2) 82%, transparent);
      border: 1px solid color-mix(in srgb, var(--accent-400) 24%, var(--border-subtle));
      border-radius: 1rem;
      display: flex;
      gap: 0.85rem;
      justify-content: space-between;
      padding: 0.85rem 0.95rem;
    }
    .coverage-suggestion__title {
      color: var(--text-strong);
      font-size: 0.76rem;
      font-weight: 700;
      letter-spacing: 0.03em;
      text-transform: uppercase;
    }
    .coverage-suggestion__range {
      color: var(--accent-200);
      font-size: 0.88rem;
      font-weight: 650;
      margin-top: 0.2rem;
    }
    .coverage-suggestion__copy {
      color: var(--text-soft);
      font-size: 0.76rem;
      line-height: 1.45;
      margin-top: 0.22rem;
    }
    .coverage-suggestion__action {
      flex-shrink: 0;
      min-height: 2.35rem;
      white-space: nowrap;
    }
    .coverage-shortcuts {
      align-items: center;
      background: color-mix(in srgb, var(--surface-2) 82%, transparent);
      border: 1px solid color-mix(in srgb, var(--accent-400) 18%, var(--border-subtle));
      border-radius: 1rem;
      display: flex;
      gap: 0.85rem;
      justify-content: space-between;
      padding: 0.85rem 0.95rem;
    }
    .coverage-shortcuts__title {
      color: var(--text-strong);
      font-size: 0.76rem;
      font-weight: 700;
      letter-spacing: 0.03em;
      text-transform: uppercase;
    }
    .coverage-shortcuts__copy {
      color: var(--text-soft);
      font-size: 0.76rem;
      line-height: 1.45;
      margin-top: 0.22rem;
    }
    .coverage-shortcuts__range {
      color: var(--accent-200);
      font-size: 0.82rem;
      font-weight: 650;
      margin-top: 0.3rem;
    }
    .coverage-shortcuts__actions {
      display: flex;
      flex-shrink: 0;
      gap: 0.6rem;
    }
    .coverage-row {
      align-items: center;
      border: 1px solid color-mix(in srgb, var(--border-subtle) 85%, transparent);
      border-radius: 0.9rem;
      display: flex;
      gap: 0.75rem;
      justify-content: space-between;
      padding: 0.65rem 0.8rem;
    }
    .coverage-row__main,
    .coverage-row__meta {
      align-items: center;
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
    }
    .coverage-method {
      color: var(--text-strong);
      font-size: 0.78rem;
      font-weight: 650;
      text-transform: capitalize;
    }
    .coverage-status {
      border: 1px solid color-mix(in srgb, currentColor 28%, transparent);
      border-radius: 999px;
      font-size: 0.68rem;
      font-weight: 700;
      letter-spacing: 0.03em;
      padding: 0.08rem 0.45rem;
      text-transform: uppercase;
    }
    .coverage-status-running { color: var(--accent-300); }
    .coverage-status-completed { color: var(--positive-300); }
    .coverage-status-failed { color: var(--negative-300); }
    .coverage-status-cancelled { color: var(--warning-300); }
    .coverage-range,
    .coverage-row__meta {
      color: var(--text-soft);
      font-size: 0.74rem;
    }
    .symbol-alignment-card {
      align-items: flex-start;
      background: color-mix(in srgb, var(--surface-2) 82%, transparent);
      border: 1px solid color-mix(in srgb, var(--accent-400) 18%, var(--border-subtle));
      border-radius: 1rem;
      display: flex;
      gap: 0.85rem;
      justify-content: space-between;
      margin-top: 0.75rem;
      padding: 0.85rem 0.95rem;
    }
    .symbol-alignment-card__title {
      color: var(--text-strong);
      font-size: 0.8rem;
      font-weight: 650;
    }
    .symbol-alignment-card__copy {
      color: var(--text-soft);
      font-size: 0.76rem;
      line-height: 1.5;
      margin-top: 0.2rem;
    }
    .symbol-alignment-card__chips {
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
      margin-top: 0.55rem;
    }
    .symbol-alignment-card__actions {
      display: flex;
      flex-shrink: 0;
      gap: 0.6rem;
    }

    .job-list { display: flex; flex-direction: column; gap: 0.5rem; }
    .job-row {
      background: linear-gradient(180deg, color-mix(in srgb, var(--surface-2) 92%, transparent), color-mix(in srgb, var(--surface-3) 88%, transparent));
      border: 1px solid var(--border-subtle); border-radius: var(--radius-xl);
      cursor: pointer; display: flex; align-items: center;
      justify-content: space-between; padding: 0.875rem 1.25rem;
      transition: border-color 0.15s, transform 0.15s;
      &:hover { border-color: color-mix(in srgb, var(--accent-400) 35%, var(--border-subtle)); transform: translateY(-1px); }
    }
    .job-left { display: flex; align-items: center; gap: 0.75rem; }
    .job-id { color: var(--text-soft); font-family: monospace; font-size: 0.875rem; }
    .job-meta { color: var(--text-muted); font-size: 0.8125rem; }
    .job-actions { display: flex; gap: 0.5rem; }
    .progress-label { color: var(--accent-300); font-size: 0.8125rem; }
    .action-button { min-height: 2.2rem; padding: 0.45rem 0.8rem; }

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
    .validation-badge {
      border: 1px solid color-mix(in srgb, currentColor 25%, transparent);
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 650;
      letter-spacing: 0.03em;
      padding: 0.125rem 0.55rem;
      text-transform: uppercase;
    }
    .validation-badge--in_sample,
    .validation-badge--out_of_sample {
      color: var(--positive-300);
      background: rgba(95, 226, 161, 0.12);
    }
    .validation-badge--partial_overlap,
    .validation-badge--mismatched_basket {
      color: var(--warning-300);
      background: rgba(247, 191, 83, 0.12);
    }
    .validation-badge--no_reference {
      color: var(--accent-300);
      background: rgba(123, 223, 242, 0.12);
    }

    .alert-error {
      background: rgba(217, 78, 99, 0.12); border: 1px solid rgba(255, 127, 143, 0.24);
      border-radius: var(--radius-md); color: var(--negative-300); font-size: 0.875rem;
      padding: 0.75rem 1rem; margin-bottom: 1rem;
    }
    .empty-state {
      align-items: center; color: var(--text-muted); display: flex;
      flex-direction: column; gap: 1rem; padding: 4rem 1rem;
    }
    .loading-row {
      align-items: center; color: var(--text-muted); display: flex; gap: 0.5rem; padding: 2rem;
    }
    .spinner {
      display: inline-block; width: 1rem; height: 1rem;
      border: 2px solid rgba(255,255,255,0.2); border-top-color: var(--accent-300);
      border-radius: 50%; animation: spin 0.6s linear infinite;
    }
    .spinner-small { height: 0.8rem; width: 0.8rem; }
    @keyframes spin { to { transform: rotate(360deg); } }

    @media (max-width: 900px) {
      .run-panel__header {
        align-items: flex-start;
        flex-direction: column;
      }
      .field-wide { grid-column: span 1; }
      .coverage-suggestion {
        align-items: flex-start;
        flex-direction: column;
      }
      .coverage-shortcuts {
        align-items: flex-start;
        flex-direction: column;
      }
      .coverage-row {
        align-items: flex-start;
        flex-direction: column;
      }
      .symbol-alignment-card {
        flex-direction: column;
      }
      .coverage-shortcuts__actions,
      .symbol-alignment-card__actions {
        flex-wrap: wrap;
      }
    }
  `],
})
export class BacktestListComponent implements OnInit, OnDestroy {
  private readonly store = inject(Store);
  private readonly optimizationHistoryService = inject(OptimizationHistoryService);
  private readonly destroy$ = new Subject<void>();

  readonly jobs$ = this.store.select(selectAllBacktests);
  readonly loading$ = this.store.select(selectBacktestLoading);
  readonly submitting$ = this.store.select(selectBacktestSubmitting);
  readonly submitError$ = this.store.select(selectBacktestError);
  readonly strategies$ = this.store.select(selectAllStrategies);

  showForm = false;
  currentVersions: StrategyVersion[] = [];
  optimizationHistory: OptimizationRunHistory[] = [];
  completedOptimizationHistory: OptimizationRunHistory[] = [];
  optimizationHistoryPreview: OptimizationRunHistory[] = [];
  selectedVersionHistory: OptimizationRunHistory[] = [];
  matchingWindowRuns: OptimizationRunHistory[] = [];
  overlappingWindowRuns: OptimizationRunHistory[] = [];
  suggestedWindow: SuggestedDateWindow | null = null;
  holdoutValidationWindow: SuggestedDateWindow | null = null;
  activeOptimizationPreset: OptimizationRunHistory | null = null;
  currentValidationClassification: ValidationClassification | null = null;
  otherVersionHistoryCount = 0;
  historyLoading = false;
  historyError: string | null = null;
  manualSymbolOverride = false;
  stagedValidationMode: 'in_sample' | 'out_of_sample' | null = null;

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
    this.optimizationHistory = [];
    this.completedOptimizationHistory = [];
    this.optimizationHistoryPreview = [];
    this.selectedVersionHistory = [];
    this.matchingWindowRuns = [];
    this.overlappingWindowRuns = [];
    this.suggestedWindow = null;
    this.holdoutValidationWindow = null;
    this.activeOptimizationPreset = null;
    this.otherVersionHistoryCount = 0;
    this.historyError = null;
    this.manualSymbolOverride = false;
    this.stagedValidationMode = null;
    if (!strategyId) return;

    this.loadOptimizationHistory(strategyId);
    this.store.dispatch(loadStrategyVersions({ strategyId }));
    this.store
      .select(selectVersionsForStrategy(strategyId))
      .pipe(takeUntil(this.destroy$))
      .subscribe((versions) => {
        this.currentVersions = versions;
        if (versions.length > 0) {
          const hasSelectedVersion = versions.some((version) => version.id === this.form.versionId);
          if (!hasSelectedVersion) {
            this.form.versionId = versions[0].id;
            this.manualSymbolOverride = false;
          }
          this.applyVersionSeed();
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

  onVersionChange(versionId: string): void {
    this.form.versionId = versionId;
    this.manualSymbolOverride = false;
    this.stagedValidationMode = null;
    this.applyVersionSeed();
  }

  onDateRangeChange(): void {
    this.stagedValidationMode = null;
    this.refreshOptimizationCoverage();
  }

  onSymbolsInput(): void {
    this.manualSymbolOverride = true;
    this.stagedValidationMode = null;
  }

  onDataGranularityChange(): void {
    this.stagedValidationMode = null;
  }

  applySuggestedWindow(): void {
    if (!this.suggestedWindow) {
      return;
    }

    this.form.startDate = this.suggestedWindow.startDate;
    this.form.endDate = this.suggestedWindow.endDate;
    this.stagedValidationMode = null;
    this.refreshOptimizationCoverage();
  }

  applyInSampleReproduction(): void {
    if (!this.activeOptimizationPreset?.startDate || !this.activeOptimizationPreset.endDate) {
      return;
    }

    this.applyOptimizationSetup({
      startDate: this.activeOptimizationPreset.startDate,
      endDate: this.activeOptimizationPreset.endDate,
      symbols: this.activeOptimizationPreset.symbols,
      dataGranularity: this.activeOptimizationPreset.dataGranularity,
    }, 'in_sample');
  }

  applyOutOfSampleHoldout(): void {
    if (!this.holdoutValidationWindow) {
      return;
    }

    this.applyOptimizationSetup({
      startDate: this.holdoutValidationWindow.startDate,
      endDate: this.holdoutValidationWindow.endDate,
      symbols: this.activeOptimizationPreset?.symbols ?? [],
      dataGranularity: this.activeOptimizationPreset?.dataGranularity ?? null,
    }, 'out_of_sample');
  }

  applyOptimizedSymbols(): void {
    if (!this.activeOptimizationPreset?.symbols.length) {
      return;
    }

    this.form.symbols = this.activeOptimizationPreset.symbols.join(', ');
    this.manualSymbolOverride = false;
    this.stagedValidationMode = null;
    this.refreshOptimizationCoverage();
  }

  applyOptimizationWindow(): void {
    if (!this.activeOptimizationPreset?.startDate || !this.activeOptimizationPreset.endDate) {
      return;
    }

    this.form.startDate = this.activeOptimizationPreset.startDate;
    this.form.endDate = this.activeOptimizationPreset.endDate;
    this.stagedValidationMode = null;
    this.refreshOptimizationCoverage();
  }

  applyStrategyUniverseSymbols(): void {
    const baseSymbols = this.getStrategyUniverseSymbols(this.form.versionId);
    if (baseSymbols.length === 0) {
      return;
    }

    this.form.symbols = baseSymbols.join(', ');
    this.manualSymbolOverride = false;
    this.stagedValidationMode = null;
    this.refreshOptimizationCoverage();
  }

  optimizationMethodLabel(run: OptimizationRunHistory): string {
    return run.method === 'self_tune' ? 'Self-tune' : 'Bayesian';
  }

  optimizationVersionLabel(run: OptimizationRunHistory): string {
    if (run.resultingStrategyVersion != null) {
      return `Result v${run.resultingStrategyVersion}`;
    }
    if (run.strategyVersion != null) {
      return `Base v${run.strategyVersion}`;
    }
    return 'Version unknown';
  }

  private loadOptimizationHistory(strategyId: string): void {
    this.historyLoading = true;
    this.historyError = null;

    this.optimizationHistoryService
      .listStrategyHistory(strategyId, { limit: 12 })
      .pipe(take(1))
      .subscribe({
        next: (history) => {
          this.optimizationHistory = history;
          this.completedOptimizationHistory = history.filter(
            (run) => run.status === 'completed' && run.startDate && run.endDate,
          );
          this.optimizationHistoryPreview = history.slice(0, 6);
          this.historyLoading = false;
          this.applyVersionSeed();
        },
        error: () => {
          this.historyLoading = false;
          this.historyError = 'Could not load optimization history right now.';
        },
      });
  }

  private applyVersionSeed(): void {
    this.activeOptimizationPreset = latestOptimizationForVersion(
      this.optimizationHistory,
      this.form.versionId,
    );
    if (!this.manualSymbolOverride) {
      const optimizedSymbols = this.activeOptimizationPreset?.symbols ?? [];
      const fallbackSymbols = this.getStrategyUniverseSymbols(this.form.versionId);
      const symbolsToUse = optimizedSymbols.length > 0 ? optimizedSymbols : fallbackSymbols;
      if (symbolsToUse.length > 0) {
        this.form.symbols = symbolsToUse.join(', ');
      }
    }

    this.refreshOptimizationCoverage();
  }

  private refreshOptimizationCoverage(): void {
    const versionId = this.form.versionId;
    this.optimizationHistoryPreview = this.optimizationHistory.slice(0, 6);
    this.selectedVersionHistory = versionId
      ? this.optimizationHistory.filter(
          (run) => run.strategyVersionId === versionId || run.resultingStrategyVersionId === versionId,
        )
      : [];
    this.otherVersionHistoryCount = versionId
      ? this.optimizationHistory.filter(
          (run) => run.strategyVersionId !== versionId && run.resultingStrategyVersionId !== versionId,
        ).length
      : 0;
    this.currentValidationClassification = classifyBacktestSetup(
      extractBacktestSetup({
        config: {
          start_date: this.form.startDate,
          end_date: this.form.endDate,
          symbols: this.form.symbols
            .split(',')
            .map((symbol) => symbol.trim().toUpperCase())
            .filter(Boolean),
        },
      }),
      this.activeOptimizationPreset,
    );
    this.holdoutValidationWindow = this.buildHoldoutValidationWindow();

    if (!this.form.startDate || !this.form.endDate) {
      this.matchingWindowRuns = [];
      this.overlappingWindowRuns = [];
      this.suggestedWindow = null;
      return;
    }

    const selectedWindowDays = this.dateWindowLengthInDays(this.form.startDate, this.form.endDate);
    if (selectedWindowDays == null) {
      this.matchingWindowRuns = [];
      this.overlappingWindowRuns = [];
      this.suggestedWindow = null;
      return;
    }

    this.matchingWindowRuns = this.completedOptimizationHistory.filter(
      (run) => run.startDate === this.form.startDate && run.endDate === this.form.endDate,
    );
    this.overlappingWindowRuns = this.completedOptimizationHistory.filter(
      (run) =>
        !(run.startDate === this.form.startDate && run.endDate === this.form.endDate) &&
        this.dateRangesOverlap(run.startDate!, run.endDate!, this.form.startDate, this.form.endDate),
    );
    this.suggestedWindow =
      this.matchingWindowRuns.length > 0 || this.overlappingWindowRuns.length > 0
        ? this.buildSuggestedWindow(selectedWindowDays)
        : null;
  }

  private dateRangesOverlap(
    firstStart: string,
    firstEnd: string,
    secondStart: string,
    secondEnd: string,
  ): boolean {
    const firstStartTime = this.dateStringToUtcTime(firstStart);
    const firstEndTime = this.dateStringToUtcTime(firstEnd);
    const secondStartTime = this.dateStringToUtcTime(secondStart);
    const secondEndTime = this.dateStringToUtcTime(secondEnd);
    return firstStartTime <= secondEndTime && secondStartTime <= firstEndTime;
  }

  private buildSuggestedWindow(selectedWindowDays: number): SuggestedDateWindow | null {
    if (selectedWindowDays < 1 || this.completedOptimizationHistory.length === 0) {
      return null;
    }

    let candidateEnd = this.dateStringToUtcTime(this.latestCompletedDate());
    const maxIterations = this.completedOptimizationHistory.length + 8;

    for (let iteration = 0; iteration < maxIterations; iteration += 1) {
      const candidateStart = candidateEnd - ((selectedWindowDays - 1) * this.dayMs);
      if (candidateStart < 0) {
        return null;
      }

      const overlaps = this.completedOptimizationHistory.filter((run) =>
        this.dateRangesOverlap(
          run.startDate!,
          run.endDate!,
          this.utcTimeToDateString(candidateStart),
          this.utcTimeToDateString(candidateEnd),
        ),
      );

      if (overlaps.length === 0) {
        const currentStart = this.dateStringToUtcTime(this.form.startDate);
        const currentEnd = this.dateStringToUtcTime(this.form.endDate);
        if (candidateStart === currentStart && candidateEnd === currentEnd) {
          return null;
        }

        return {
          startDate: this.utcTimeToDateString(candidateStart),
          endDate: this.utcTimeToDateString(candidateEnd),
          displacedRunCount: this.matchingWindowRuns.length + this.overlappingWindowRuns.length,
        };
      }

      const earliestOverlapStart = Math.min(
        ...overlaps.map((run) => this.dateStringToUtcTime(run.startDate!)),
      );
      candidateEnd = earliestOverlapStart - this.dayMs;
    }

    return null;
  }

  private buildHoldoutValidationWindow(): SuggestedDateWindow | null {
    if (!this.activeOptimizationPreset?.startDate || !this.activeOptimizationPreset.endDate) {
      return null;
    }

    const optimizationWindowDays = this.dateWindowLengthInDays(
      this.activeOptimizationPreset.startDate,
      this.activeOptimizationPreset.endDate,
    );
    if (optimizationWindowDays == null || optimizationWindowDays < 1) {
      return null;
    }

    const forwardWindow = this.buildForwardSuggestedWindow(
      this.dateStringToUtcTime(this.activeOptimizationPreset.endDate) + this.dayMs,
      optimizationWindowDays,
    );
    if (forwardWindow) {
      return forwardWindow;
    }

    return this.buildBackwardSuggestedWindow(
      this.dateStringToUtcTime(this.activeOptimizationPreset.startDate) - this.dayMs,
      optimizationWindowDays,
    );
  }

  private buildForwardSuggestedWindow(
    candidateStart: number,
    selectedWindowDays: number,
  ): SuggestedDateWindow | null {
    const latestEnd = this.dateStringToUtcTime(this.latestCompletedDate());
    const maxIterations = this.completedOptimizationHistory.length + 8;

    for (let iteration = 0; iteration < maxIterations; iteration += 1) {
      const candidateEnd = candidateStart + ((selectedWindowDays - 1) * this.dayMs);
      if (candidateEnd > latestEnd) {
        return null;
      }

      const overlaps = this.completedOptimizationHistory.filter((run) =>
        this.dateRangesOverlap(
          run.startDate!,
          run.endDate!,
          this.utcTimeToDateString(candidateStart),
          this.utcTimeToDateString(candidateEnd),
        ),
      );
      if (overlaps.length === 0) {
        return {
          startDate: this.utcTimeToDateString(candidateStart),
          endDate: this.utcTimeToDateString(candidateEnd),
          displacedRunCount: 1,
        };
      }

      const latestOverlapEnd = Math.max(
        ...overlaps.map((run) => this.dateStringToUtcTime(run.endDate!)),
      );
      candidateStart = latestOverlapEnd + this.dayMs;
    }

    return null;
  }

  private buildBackwardSuggestedWindow(
    candidateEnd: number,
    selectedWindowDays: number,
  ): SuggestedDateWindow | null {
    const maxIterations = this.completedOptimizationHistory.length + 8;

    for (let iteration = 0; iteration < maxIterations; iteration += 1) {
      const candidateStart = candidateEnd - ((selectedWindowDays - 1) * this.dayMs);
      if (candidateStart < 0) {
        return null;
      }

      const overlaps = this.completedOptimizationHistory.filter((run) =>
        this.dateRangesOverlap(
          run.startDate!,
          run.endDate!,
          this.utcTimeToDateString(candidateStart),
          this.utcTimeToDateString(candidateEnd),
        ),
      );
      if (overlaps.length === 0) {
        return {
          startDate: this.utcTimeToDateString(candidateStart),
          endDate: this.utcTimeToDateString(candidateEnd),
          displacedRunCount: 1,
        };
      }

      const earliestOverlapStart = Math.min(
        ...overlaps.map((run) => this.dateStringToUtcTime(run.startDate!)),
      );
      candidateEnd = earliestOverlapStart - this.dayMs;
    }

    return null;
  }

  private dateWindowLengthInDays(startDate: string, endDate: string): number | null {
    const start = this.dateStringToUtcTime(startDate);
    const end = this.dateStringToUtcTime(endDate);
    if (Number.isNaN(start) || Number.isNaN(end) || start > end) {
      return null;
    }

    return Math.floor((end - start) / this.dayMs) + 1;
  }

  private latestCompletedDate(): string {
    const now = new Date();
    const todayUtc = Date.UTC(now.getFullYear(), now.getMonth(), now.getDate());
    return this.utcTimeToDateString(todayUtc - this.dayMs);
  }

  private dateStringToUtcTime(date: string): number {
    const [year, month, day] = date.split('-').map(Number);
    return Date.UTC(year, month - 1, day);
  }

  private utcTimeToDateString(time: number): string {
    return new Date(time).toISOString().slice(0, 10);
  }

  private getStrategyUniverseSymbols(versionId: string): string[] {
    if (!versionId) {
      return [];
    }

    const selectedVersion = this.currentVersions.find((version) => version.id === versionId);
    const config = selectedVersion?.config as StrategyConfig | undefined;
    return config?.universe?.symbols ?? [];
  }

  private applyOptimizationSetup(setup: {
    startDate: string;
    endDate: string;
    symbols: string[];
    dataGranularity: string | null;
  }, mode: 'in_sample' | 'out_of_sample'): void {
    this.form.startDate = setup.startDate;
    this.form.endDate = setup.endDate;
    if (setup.symbols.length > 0) {
      this.form.symbols = setup.symbols.join(', ');
    }
    if (setup.dataGranularity) {
      this.form.dataGranularity = setup.dataGranularity;
    }
    this.manualSymbolOverride = false;
    this.stagedValidationMode = mode;
    this.refreshOptimizationCoverage();
  }

  validationToneClass(classification: ValidationClassification): string {
    if (classification.tone === 'ok') {
      return 'coverage-note--ok';
    }
    if (classification.tone === 'warning') {
      return 'coverage-note--warning';
    }
    return 'coverage-note--info';
  }

  jobValidationClassification(job: BacktestJob): ValidationClassification | null {
    if (!this.activeOptimizationPreset || job.strategyVersionId !== this.form.versionId) {
      return null;
    }

    return classifyBacktestSetup(extractBacktestSetup(job), this.activeOptimizationPreset);
  }

  private get dayMs(): number {
    return 24 * 60 * 60 * 1000;
  }
}
