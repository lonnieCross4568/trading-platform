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
import { Strategy } from '../../shared/models/strategy.model';

@Component({
  selector: 'app-strategy-list',
  standalone: true,
  imports: [CommonModule, RouterLink],
  template: `
    <div class="page">
      <div class="page-header">
        <h2 class="page-title">Strategies</h2>
        <a routerLink="/strategies/new" class="btn btn-primary">+ New Strategy</a>
      </div>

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
            <a routerLink="/strategies/new" class="btn btn-primary">Create your first strategy</a>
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
                  <span class="strategy-name">{{ strategy.name }}</span>
                  <span class="status-badge status-{{ strategy.status }}">{{ strategy.status }}</span>
                </div>
                <div class="strategy-type">{{ strategy.type | titlecase }}</div>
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
                    <a [routerLink]="['/strategies', strategy.id]" class="btn btn-sm btn-ghost">Edit</a>
                    <button class="btn btn-sm btn-danger" (click)="confirmDelete(strategy, $event)">Delete</button>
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
    .page { padding: 1.5rem 2rem; }
    .page-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 1.5rem;
    }
    .page-title { font-size: 1.375rem; font-weight: 600; color: #e6edf3; }
    .strategy-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
      gap: 1rem;
    }
    .strategy-card {
      background: #161b22;
      border: 1px solid #30363d;
      border-radius: 8px;
      cursor: pointer;
      padding: 1.25rem;
      transition: border-color 0.15s;
      &:hover { border-color: #58a6ff; }
      &.active { border-color: #238636; }
    }
    .card-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 0.375rem;
    }
    .strategy-name { font-weight: 600; color: #e6edf3; font-size: 1rem; }
    .strategy-type { color: #8b949e; font-size: 0.8125rem; margin-bottom: 0.5rem; text-transform: capitalize; }
    .strategy-desc { color: #8b949e; font-size: 0.875rem; margin-bottom: 0.75rem; }
    .status-badge {
      border-radius: 12px;
      font-size: 0.75rem;
      font-weight: 600;
      padding: 0.125rem 0.625rem;
      text-transform: uppercase;
      letter-spacing: 0.4px;
    }
    .status-draft { background: rgba(139, 148, 158, 0.15); color: #8b949e; }
    .status-active { background: rgba(35, 134, 54, 0.15); color: #3fb950; }
    .status-paused { background: rgba(210, 153, 34, 0.15); color: #d29922; }
    .status-archived { background: rgba(248, 81, 73, 0.1); color: #f85149; }
    .tag-row { display: flex; flex-wrap: wrap; gap: 0.375rem; margin-bottom: 0.75rem; }
    .tag {
      background: rgba(88, 166, 255, 0.1);
      border-radius: 4px;
      color: #58a6ff;
      font-size: 0.75rem;
      padding: 0.125rem 0.5rem;
    }
    .card-footer {
      border-top: 1px solid #21262d;
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-top: 0.875rem;
      padding-top: 0.75rem;
    }
    .card-actions { display: flex; gap: 0.5rem; align-items: center; }
    .btn-danger {
      background: transparent;
      border: 1px solid #f85149;
      color: #f85149;
      &:hover { background: rgba(248,81,73,0.1); }
    }
    .meta { color: #6e7681; font-size: 0.8125rem; }
    .empty-state {
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 1rem;
      padding: 4rem 1rem;
      color: #8b949e;
    }
    .loading-row {
      align-items: center;
      color: #8b949e;
      display: flex;
      gap: 0.5rem;
      padding: 2rem;
    }
    .alert-error {
      background: rgba(248, 81, 73, 0.1);
      border: 1px solid rgba(248, 81, 73, 0.4);
      border-radius: 6px;
      color: #f85149;
      font-size: 0.875rem;
      padding: 0.75rem 1rem;
      margin-bottom: 1rem;
    }
    .btn {
      border: none;
      border-radius: 6px;
      cursor: pointer;
      font-size: 0.875rem;
      font-weight: 600;
      padding: 0.5rem 1rem;
      text-decoration: none;
      transition: opacity 0.15s;
    }
    .btn-primary { background: #238636; color: #fff; &:hover { background: #2ea043; } }
    .btn-ghost {
      background: transparent;
      border: 1px solid #30363d;
      color: #c9d1d9;
      &:hover { border-color: #8b949e; }
    }
    .btn-sm { padding: 0.25rem 0.75rem; font-size: 0.8125rem; }
    .spinner {
      display: inline-block;
      width: 1rem; height: 1rem;
      border: 2px solid rgba(255,255,255,0.2);
      border-top-color: #58a6ff;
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

  confirmDelete(strategy: Strategy, event: Event): void {
    event.stopPropagation();
    if (confirm(`Delete "${strategy.name}"? This cannot be undone.`)) {
      this.store.dispatch(deleteStrategy({ id: strategy.id }));
    }
  }
}
