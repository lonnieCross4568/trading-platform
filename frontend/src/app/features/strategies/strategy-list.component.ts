import { Component, OnInit, inject } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RouterLink } from '@angular/router';
import { Store } from '@ngrx/store';
import { loadStrategies, selectStrategy, deleteStrategy } from '../../store/strategy/strategy.actions';
import {
  selectAllStrategies,
  selectStrategyLoading,
  selectStrategyError,
} from '../../store/strategy/strategy.selectors';
import { Strategy, StrategyType, isShelvedStrategyType } from '../../shared/models/strategy.model';
import { StatusPillComponent } from '../../shared/ui/status-pill.component';
import { AppIconComponent } from '../../shared/ui/app-icon.component';

@Component({
  selector: 'app-strategy-list',
  standalone: true,
  imports: [CommonModule, RouterLink, StatusPillComponent, AppIconComponent],
  template: `
    <div class="page-shell">
      <section class="page-header">
        <div>
          <p class="page-header__eyebrow">Research</p>
          <h1 class="page-header__title">Strategy Library</h1>
          <p class="page-header__description">
            Manage deployable strategies, inspect current status, and jump straight
            into configuration or AI-guided refinement.
          </p>
        </div>
        <div class="page-header__actions">
          <a routerLink="/strategies/new" class="app-button">
            <app-icon name="plus" [size]="15"></app-icon>
            New strategy
          </a>
        </div>
      </section>

      @if (loading$ | async) {
        <div class="loading-row">
          <span class="spinner"></span> Loading strategies…
        </div>
      }

      @if (error$ | async; as error) {
        <div class="alert alert-error">{{ error }}</div>
      }

      @if (strategies$ | async; as strategies) {
        @if (strategies.length === 0 && !(loading$ | async)) {
          <div class="empty-state">
            <p>No strategies yet.</p>
            <a routerLink="/strategies/new" class="app-button">Create your first strategy</a>
          </div>
        } @else {
          <div class="strategy-grid">
            @for (strategy of strategies; track strategy.id) {
              <div
                class="strategy-card"
                [class.active]="strategy.status === 'active'"
                (click)="select(strategy)"
              >
                <div class="card-header">
                  <div>
                    <span class="strategy-name">{{ strategy.name }}</span>
                    <div class="strategy-type-row">
                      <div class="strategy-type">{{ strategyTypeLabel(strategy.type) }}</div>
                      @if (isShelvedStrategy(strategy.type)) {
                        <span class="shelved-chip">Shelved</span>
                      }
                    </div>
                  </div>
                  <app-status-pill [value]="strategy.status"></app-status-pill>
                </div>
                @if (strategy.description) {
                  <p class="strategy-desc">{{ strategy.description }}</p>
                }
                @if (strategy.tags.length > 0) {
                  <div class="tag-row">
                    @for (tag of strategy.tags; track tag) {
                      <span class="tag">{{ tag }}</span>
                    }
                  </div>
                }
                <div class="card-footer">
                  <span class="meta">Updated {{ strategy.updatedAt | date:'mediumDate' }}</span>
                  <div class="card-actions">
                    <a [routerLink]="['/strategies', strategy.id]" class="app-button--ghost action-button">Edit</a>
                    <button class="app-button--danger action-button" (click)="confirmDelete(strategy, $event)">Delete</button>
                  </div>
                </div>
              </div>
            }
          </div>
        }
      }
    </div>
  `,
  styles: [`
    .strategy-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
      gap: 1rem;
    }
    .strategy-card {
      background: linear-gradient(180deg, color-mix(in srgb, var(--surface-2) 92%, transparent), color-mix(in srgb, var(--surface-3) 88%, transparent));
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-xl);
      box-shadow: var(--shadow-soft);
      cursor: pointer;
      padding: 1.25rem;
      transition: border-color 0.15s, transform 0.15s;
      &:hover { border-color: color-mix(in srgb, var(--accent-400) 35%, var(--border-subtle)); transform: translateY(-1px); }
      &.active { border-color: rgba(95, 226, 161, 0.28); }
    }
    .card-header {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 1rem;
      margin-bottom: 0.75rem;
    }
    .strategy-name { font-weight: 650; color: var(--text-strong); font-size: 1.05rem; }
    .strategy-type-row {
      align-items: center;
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
      margin-top: 0.25rem;
    }
    .strategy-type { color: var(--text-muted); font-size: 0.8125rem; }
    .shelved-chip {
      background: rgba(210, 153, 34, 0.12);
      border: 1px solid rgba(210, 153, 34, 0.28);
      border-radius: 999px;
      color: #f3d49d;
      font-size: 0.68rem;
      font-weight: 700;
      letter-spacing: 0.04em;
      padding: 0.18rem 0.45rem;
      text-transform: uppercase;
    }
    .strategy-desc { color: var(--text-muted); font-size: 0.875rem; margin-bottom: 0.75rem; }
    .tag-row { display: flex; flex-wrap: wrap; gap: 0.375rem; margin-bottom: 0.75rem; }
    .tag {
      background: color-mix(in srgb, var(--surface-4) 76%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 999px;
      color: var(--accent-300);
      font-size: 0.75rem;
      padding: 0.3rem 0.6rem;
    }
    .card-footer {
      border-top: 1px solid var(--border-subtle);
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-top: 0.875rem;
      padding-top: 0.75rem;
    }
    .card-actions { display: flex; gap: 0.5rem; align-items: center; }
    .action-button { min-height: 2.2rem; padding: 0.45rem 0.8rem; }
    .meta { color: var(--text-soft); font-size: 0.8125rem; }
    .empty-state {
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 1rem;
      padding: 4rem 1rem;
      color: var(--text-muted);
    }
    .loading-row {
      align-items: center;
      color: var(--text-muted);
      display: flex;
      gap: 0.5rem;
      padding: 2rem;
    }
    .alert-error {
      background: rgba(217, 78, 99, 0.12);
      border: 1px solid rgba(255, 127, 143, 0.24);
      border-radius: var(--radius-md);
      color: var(--negative-300);
      font-size: 0.875rem;
      padding: 0.75rem 1rem;
      margin-bottom: 1rem;
    }
    .spinner {
      display: inline-block;
      width: 1rem; height: 1rem;
      border: 2px solid rgba(255,255,255,0.2);
      border-top-color: var(--accent-300);
      border-radius: 50%;
      animation: spin 0.6s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
  `],
})
export class StrategyListComponent implements OnInit {
  private readonly store = inject(Store);

  readonly strategies$ = this.store.select(selectAllStrategies);
  readonly loading$ = this.store.select(selectStrategyLoading);
  readonly error$ = this.store.select(selectStrategyError);

  ngOnInit(): void {
    this.store.dispatch(loadStrategies());
  }

  select(strategy: Strategy): void {
    this.store.dispatch(selectStrategy({ id: strategy.id }));
  }

  isShelvedStrategy(type: StrategyType): boolean {
    return isShelvedStrategyType(type);
  }

  strategyTypeLabel(type: StrategyType): string {
    switch (type) {
      case 'ml_signal':
        return 'ML Signal';
      case 'ml_signal_swing':
        return 'ML Signal — Swing';
      case 'ml_signal_intraday':
        return 'ML Signal — Intraday';
      case 'sma_crossover':
        return 'SMA Crossover';
      case 'mean_reversion':
        return 'Mean Reversion';
      case 'order_book_imbalance':
        return 'Order Book Imbalance';
      case 'market_making':
        return 'Market Making';
      default:
        return type.replace(/_/g, ' ').replace(/\b\w/g, (char) => char.toUpperCase());
    }
  }

  confirmDelete(strategy: Strategy, event: Event): void {
    event.stopPropagation();
    if (confirm(`Delete "${strategy.name}"? This cannot be undone.`)) {
      this.store.dispatch(deleteStrategy({ id: strategy.id }));
    }
  }
}
