import { Component, OnInit, inject, computed } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RouterLink } from '@angular/router';
import { Store } from '@ngrx/store';
import { toSignal } from '@angular/core/rxjs-interop';
import { selectCurrentUser } from '../../store/auth/auth.selectors';
import { selectAllStrategies, selectStrategyLoading } from '../../store/strategy/strategy.selectors';
import { loadStrategies } from '../../store/strategy/strategy.actions';
import { selectAllQuotes, selectWsConnected, selectWatchSymbols } from '../../store/market-data/market-data.selectors';
import * as MarketDataActions from '../../store/market-data/market-data.actions';
import { WatchlistComponent } from '../market-data/watchlist.component';
import { CandlestickChartComponent } from '../market-data/candlestick-chart.component';

@Component({
  selector: 'app-dashboard',
  standalone: true,
  imports: [CommonModule, RouterLink, WatchlistComponent, CandlestickChartComponent],
  template: `
    <div class="dashboard">
      <div class="dashboard-header">
        @if (user$ | async; as user) {
          <h2 class="welcome">Good day, {{ user.name.split(' ')[0] }}</h2>
        } @else {
          <h2 class="welcome">Dashboard</h2>
        }
        <p class="subtitle">Paper trading mode</p>
      </div>

      <!-- Stats row -->
      <div class="stats-row">
        <div class="stat-card">
          <span class="stat-label">Strategies</span>
          <span class="stat-value">{{ (strategies$ | async)?.length ?? 0 }}</span>
        </div>
        <div class="stat-card">
          <span class="stat-label">Active Strategies</span>
          <span class="stat-value">{{ activeCount() }}</span>
        </div>
        <div class="stat-card">
          <span class="stat-label">Watching</span>
          <span class="stat-value">{{ (watchSymbols$ | async)?.length ?? 0 }}</span>
        </div>
        <div class="stat-card placeholder">
          <span class="stat-label">Today's P&amp;L</span>
          <span class="stat-value muted">—</span>
        </div>
      </div>

      <!-- Market data panel -->
      <div class="market-panel">
        <div class="watchlist-col">
          <app-watchlist (symbolSelected)="onSymbolSelected($event)" />
        </div>
        <div class="chart-col">
          <app-candlestick-chart [symbol]="selectedSymbol" />
        </div>
      </div>
    </div>
  `,
  styles: [`
    .dashboard { padding: 1.5rem 2rem; display: flex; flex-direction: column; gap: 1.5rem; height: 100%; overflow-y: auto; }
    .dashboard-header {}
    .welcome { font-size: 1.5rem; font-weight: 600; color: #e6edf3; }
    .subtitle { color: #8b949e; font-size: 0.9375rem; margin-top: 0.25rem; }
    .stats-row {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
      gap: 1rem;
    }
    .stat-card {
      background: #161b22;
      border: 1px solid #30363d;
      border-radius: 8px;
      display: flex;
      flex-direction: column;
      gap: 0.375rem;
      padding: 1.25rem;
      &.placeholder { opacity: 0.6; }
    }
    .stat-label { color: #8b949e; font-size: 0.8125rem; }
    .stat-value { color: #e6edf3; font-size: 1.75rem; font-weight: 700; }
    .stat-value.muted { color: #6e7681; font-size: 1.5rem; }
    .market-panel {
      display: grid;
      grid-template-columns: 220px 1fr;
      gap: 1rem;
      flex: 1;
      min-height: 400px;
    }
    .watchlist-col { min-width: 0; }
    .chart-col { min-width: 0; }
  `],
})
export class DashboardComponent implements OnInit {
  private readonly store = inject(Store);

  readonly user$ = this.store.select(selectCurrentUser);
  readonly strategies$ = this.store.select(selectAllStrategies);
  readonly watchSymbols$ = this.store.select(selectWatchSymbols);

  private readonly strategiesSignal = toSignal(this.strategies$, { initialValue: [] });
  readonly activeCount = computed(
    () => this.strategiesSignal().filter((s) => s.status === 'active').length
  );

  selectedSymbol = '';

  ngOnInit(): void {
    this.store.dispatch(loadStrategies());
  }

  onSymbolSelected(symbol: string): void {
    this.selectedSymbol = symbol;
    if (symbol) {
      this.store.dispatch(MarketDataActions.loadBars({ symbol }));
    }
  }
}
