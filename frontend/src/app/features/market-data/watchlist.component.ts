import { Component, inject, Output, EventEmitter, OnInit, OnDestroy } from '@angular/core';
import { Subscription } from 'rxjs';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { Store } from '@ngrx/store';
import { selectWatchSymbols, selectAllQuotes, selectWsConnected } from '../../store/market-data/market-data.selectors';
import { addWatchSymbol, removeWatchSymbol } from '../../store/market-data/market-data.actions';

@Component({
  selector: 'app-watchlist',
  standalone: true,
  imports: [CommonModule, FormsModule],
  template: `
    <div class="watchlist">
      <div class="watchlist-header">
        <span class="watchlist-title">Watchlist</span>
        <span class="ws-dot" [class.connected]="wsConnected$ | async" [title]="(wsConnected$ | async) ? 'Live' : 'Disconnected'"></span>
      </div>

      <div class="add-symbol">
        <input
          [(ngModel)]="newSymbol"
          (keyup.enter)="addSymbol()"
          placeholder="Add symbol…"
          maxlength="10"
        />
        <button (click)="addSymbol()" [disabled]="!newSymbol.trim()">+</button>
      </div>

      <ul class="symbol-list">
        @for (symbol of symbols$ | async; track symbol) {
          @let quote = (allQuotes$ | async)?.[symbol];
          <li
            class="symbol-row"
            [class.selected]="selectedSymbol === symbol"
            (click)="select(symbol)"
          >
            <div class="symbol-left">
              <span class="symbol-name">{{ symbol }}</span>
              @if (quote) {
                <span class="spread">{{ quote.spread | number:'1.2-4' }} spread</span>
              }
            </div>
            <div class="symbol-right">
              @if (quote) {
                <span class="price" [class.up]="priceDirMap[symbol] === 1" [class.down]="priceDirMap[symbol] === -1">
                  {{ (quote.lastPrice ?? quote.bidPrice) | number:'1.2-2' }}
                </span>
              } @else {
                <span class="price-placeholder">—</span>
              }
              <button class="remove-btn" (click)="remove(symbol, $event)" title="Remove">×</button>
            </div>
          </li>
        }
      </ul>
    </div>
  `,
  styles: [`
    .watchlist {
      background: #161b22;
      border: 1px solid #30363d;
      border-radius: 8px;
      display: flex;
      flex-direction: column;
      height: 100%;
    }
    .watchlist-header {
      align-items: center;
      border-bottom: 1px solid #30363d;
      display: flex;
      justify-content: space-between;
      padding: 0.75rem 1rem;
    }
    .watchlist-title { color: #c9d1d9; font-size: 0.875rem; font-weight: 600; }
    .ws-dot {
      background: #6e7681;
      border-radius: 50%;
      height: 8px;
      width: 8px;
      transition: background 0.3s;
      &.connected { background: #3fb950; box-shadow: 0 0 6px #3fb950; }
    }
    .add-symbol {
      display: flex;
      gap: 0.5rem;
      padding: 0.625rem 0.75rem;
      border-bottom: 1px solid #21262d;
    }
    .add-symbol input {
      background: #0d1117;
      border: 1px solid #30363d;
      border-radius: 4px;
      color: #e6edf3;
      flex: 1;
      font-size: 0.875rem;
      padding: 0.25rem 0.5rem;
      text-transform: uppercase;
      &:focus { outline: none; border-color: #58a6ff; }
    }
    .add-symbol button {
      background: #238636;
      border: none;
      border-radius: 4px;
      color: #fff;
      cursor: pointer;
      font-size: 1rem;
      line-height: 1;
      padding: 0.25rem 0.625rem;
      &:disabled { opacity: 0.4; cursor: not-allowed; }
      &:hover:not(:disabled) { background: #2ea043; }
    }
    .symbol-list { list-style: none; overflow-y: auto; flex: 1; }
    .symbol-row {
      align-items: center;
      border-bottom: 1px solid #21262d;
      cursor: pointer;
      display: flex;
      justify-content: space-between;
      padding: 0.625rem 0.75rem;
      transition: background 0.1s;
      &:hover { background: rgba(255,255,255,0.04); }
      &.selected { background: rgba(88,166,255,0.08); }
      &:last-child { border-bottom: none; }
    }
    .symbol-left { display: flex; flex-direction: column; gap: 0.125rem; }
    .symbol-name { color: #e6edf3; font-size: 0.9375rem; font-weight: 600; }
    .spread { color: #6e7681; font-size: 0.6875rem; }
    .symbol-right { align-items: center; display: flex; gap: 0.5rem; }
    .price { color: #e6edf3; font-size: 0.9375rem; font-weight: 600; font-variant-numeric: tabular-nums; }
    .price.up { color: #3fb950; }
    .price.down { color: #f85149; }
    .price-placeholder { color: #6e7681; font-size: 0.875rem; }
    .remove-btn {
      background: transparent;
      border: none;
      color: #6e7681;
      cursor: pointer;
      font-size: 1rem;
      line-height: 1;
      padding: 0.125rem 0.25rem;
      &:hover { color: #f85149; }
    }
  `],
})
export class WatchlistComponent implements OnInit, OnDestroy {
  private readonly store = inject(Store);

  @Output() symbolSelected = new EventEmitter<string>();

  readonly symbols$ = this.store.select(selectWatchSymbols);
  readonly allQuotes$ = this.store.select(selectAllQuotes);
  readonly wsConnected$ = this.store.select(selectWsConnected);

  newSymbol = '';
  selectedSymbol = '';
  // priceDirMap is updated via subscription (not in the template) to avoid
  // NG0100 ExpressionChangedAfterItHasBeenCheckedError caused by side effects
  // in template expressions.
  priceDirMap: Record<string, 1 | -1 | 0> = {};
  private prevPrices: Record<string, number> = {};
  private quotesSub?: Subscription;

  ngOnInit(): void {
    this.quotesSub = this.allQuotes$.subscribe(quotes => {
      for (const [symbol, quote] of Object.entries(quotes)) {
        if (!quote) continue;
        const price = quote.lastPrice ?? quote.bidPrice;
        const prev = this.prevPrices[symbol];
        this.prevPrices[symbol] = price;
        if (prev !== undefined) {
          this.priceDirMap[symbol] = price > prev ? 1 : price < prev ? -1 : 0;
        }
      }
    });
  }

  ngOnDestroy(): void {
    this.quotesSub?.unsubscribe();
  }

  addSymbol(): void {
    const s = this.newSymbol.trim().toUpperCase();
    if (!s) return;
    this.store.dispatch(addWatchSymbol({ symbol: s }));
    this.newSymbol = '';
  }

  remove(symbol: string, event: Event): void {
    event.stopPropagation();
    this.store.dispatch(removeWatchSymbol({ symbol }));
    if (this.selectedSymbol === symbol) {
      this.selectedSymbol = '';
      this.symbolSelected.emit('');
    }
  }

  select(symbol: string): void {
    this.selectedSymbol = symbol;
    this.symbolSelected.emit(symbol);
  }

}
