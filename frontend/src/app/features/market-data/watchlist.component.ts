import {
  ChangeDetectionStrategy,
  Component,
  EventEmitter,
  OnDestroy,
  OnInit,
  Output,
  inject,
} from '@angular/core';
import { toSignal } from '@angular/core/rxjs-interop';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { Subscription } from 'rxjs';
import { Store } from '@ngrx/store';
import {
  selectAllQuotes,
  selectWatchSymbols,
  selectWsConnected,
} from '../../store/market-data/market-data.selectors';
import {
  addWatchSymbol,
  removeWatchSymbol,
} from '../../store/market-data/market-data.actions';
import { LiveQuote } from '../../shared/models/market-data.model';
import { AppIconComponent } from '../../shared/ui/app-icon.component';

@Component({
  selector: 'app-watchlist',
  standalone: true,
  imports: [CommonModule, FormsModule, AppIconComponent],
  template: `
    <div class="watchlist">
      <div class="watchlist__header">
        <div>
          <p class="watchlist__eyebrow">Radar</p>
          <h3>Watchlist</h3>
        </div>
        <div class="watchlist__status" [class.connected]="wsConnected()">
          <span></span>
          {{ wsConnected() ? 'Live' : 'Offline' }}
        </div>
      </div>

      <label class="watchlist__input">
        <app-icon name="plus" [size]="14"></app-icon>
        <input
          [(ngModel)]="newSymbol"
          (keyup.enter)="addSymbol()"
          maxlength="12"
          placeholder="Add symbol"
        />
        <button type="button" (click)="addSymbol()" [disabled]="!newSymbol.trim()">Add</button>
      </label>

      <div class="watchlist__list">
        @for (symbol of symbols(); track symbol) {
          @let quote = allQuotes()[symbol];
          <button
            type="button"
            class="watchlist__row"
            [class.selected]="selectedSymbol === symbol"
            (click)="select(symbol)"
          >
            <div class="watchlist__left">
              <strong>{{ symbol }}</strong>
              <span>
                @if (quote) {
                  {{ formatSpread(quote.spread) }} spread
                } @else {
                  Waiting for quote
                }
              </span>
            </div>
            <div class="watchlist__right">
              @if (quote) {
                <div class="watchlist__price">
                  <span
                    [class.positive]="priceDirMap[symbol] === 1"
                    [class.negative]="priceDirMap[symbol] === -1"
                  >
                    {{ formatPrice(quote.lastPrice ?? quote.bidPrice) }}
                  </span>
                </div>
              } @else {
                <span class="watchlist__placeholder">—</span>
              }
              <button type="button" class="watchlist__remove" (click)="remove(symbol, $event)">
                <app-icon name="alert" [size]="13"></app-icon>
              </button>
            </div>
          </button>
        }

        @if (symbols().length === 0) {
          <div class="watchlist__empty">
            <app-icon name="watchlist" [size]="18"></app-icon>
            <p>Add a symbol to start tracking live quotes.</p>
          </div>
        }
      </div>
    </div>
  `,
  styles: [`
    .watchlist {
      display: flex;
      flex-direction: column;
      gap: 0.9rem;
      height: 100%;
      min-height: 18rem;
    }

    .watchlist__header {
      align-items: flex-start;
      display: flex;
      justify-content: space-between;
      gap: 0.75rem;
    }

    .watchlist__eyebrow {
      color: var(--text-soft);
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.1em;
      text-transform: uppercase;
    }

    .watchlist__header h3 {
      color: var(--text-strong);
      font-size: 1rem;
      margin-top: 0.25rem;
    }

    .watchlist__status {
      align-items: center;
      color: var(--text-muted);
      display: inline-flex;
      font-size: 0.78rem;
      font-weight: 600;
      gap: 0.45rem;
    }

    .watchlist__status span {
      background: var(--warning-300);
      border-radius: 999px;
      box-shadow: 0 0 12px rgba(247, 191, 83, 0.32);
      height: 0.45rem;
      width: 0.45rem;
    }

    .watchlist__status.connected span {
      background: var(--positive-300);
      box-shadow: 0 0 12px rgba(95, 226, 161, 0.32);
    }

    .watchlist__input {
      align-items: center;
      background: color-mix(in srgb, var(--surface-4) 78%, transparent);
      border: 1px solid var(--border-subtle);
      border-radius: 1rem;
      color: var(--text-muted);
      display: flex;
      gap: 0.6rem;
      min-height: 2.9rem;
      padding: 0.35rem 0.4rem 0.35rem 0.8rem;
    }

    .watchlist__input input {
      background: transparent;
      border: none;
      color: var(--text-strong);
      outline: none;
      text-transform: uppercase;
      width: 100%;
    }

    .watchlist__input button,
    .watchlist__remove,
    .watchlist__row {
      font: inherit;
    }

    .watchlist__input button {
      align-items: center;
      background: linear-gradient(135deg, var(--accent-500), var(--accent-400));
      border: none;
      border-radius: 0.9rem;
      color: var(--accent-contrast);
      cursor: pointer;
      font-size: 0.82rem;
      font-weight: 700;
      min-height: 2.2rem;
      padding: 0 0.9rem;
    }

    .watchlist__input button:disabled {
      cursor: not-allowed;
      opacity: 0.45;
    }

    .watchlist__list {
      display: flex;
      flex: 1;
      flex-direction: column;
      gap: 0.55rem;
      min-height: 0;
      overflow: auto;
    }

    .watchlist__row {
      align-items: center;
      background: color-mix(in srgb, var(--surface-4) 72%, transparent);
      border: 1px solid transparent;
      border-radius: 1rem;
      color: inherit;
      cursor: pointer;
      display: flex;
      gap: 0.75rem;
      justify-content: space-between;
      padding: 0.9rem;
      text-align: left;
      transition: border-color 140ms ease, background 140ms ease, transform 140ms ease;
      width: 100%;
    }

    .watchlist__row:hover,
    .watchlist__row.selected {
      background: color-mix(in srgb, var(--surface-5) 80%, transparent);
      border-color: color-mix(in srgb, var(--accent-400) 32%, var(--border-subtle));
      transform: translateY(-1px);
    }

    .watchlist__left {
      display: flex;
      flex-direction: column;
      gap: 0.25rem;
      min-width: 0;
    }

    .watchlist__left strong {
      color: var(--text-strong);
      font-size: 0.93rem;
      letter-spacing: 0.02em;
    }

    .watchlist__left span {
      color: var(--text-muted);
      font-size: 0.74rem;
    }

    .watchlist__right {
      align-items: center;
      display: flex;
      gap: 0.55rem;
    }

    .watchlist__price {
      display: flex;
      justify-content: flex-end;
      min-width: 4.75rem;
    }

    .watchlist__price span {
      color: var(--text-strong);
      font-size: 0.92rem;
      font-variant-numeric: tabular-nums;
      font-weight: 700;
    }

    .watchlist__placeholder {
      color: var(--text-soft);
      font-size: 0.9rem;
      min-width: 4rem;
      text-align: right;
    }

    .watchlist__remove {
      align-items: center;
      background: transparent;
      border: none;
      border-radius: 999px;
      color: var(--text-soft);
      cursor: pointer;
      display: inline-flex;
      justify-content: center;
      padding: 0.35rem;
    }

    .watchlist__remove:hover {
      color: var(--negative-300);
    }

    .watchlist__empty {
      align-items: center;
      color: var(--text-muted);
      display: flex;
      flex: 1;
      flex-direction: column;
      gap: 0.75rem;
      justify-content: center;
      min-height: 12rem;
      text-align: center;
    }
  `],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class WatchlistComponent implements OnInit, OnDestroy {
  private readonly store = inject(Store);
  private readonly priceFormatter = new Intl.NumberFormat('en-US', {
    maximumFractionDigits: 2,
    minimumFractionDigits: 2,
  });
  private readonly spreadFormatter = new Intl.NumberFormat('en-US', {
    maximumFractionDigits: 4,
    minimumFractionDigits: 2,
  });

  @Output() symbolSelected = new EventEmitter<string>();

  readonly symbols = toSignal(this.store.select(selectWatchSymbols), {
    initialValue: [] as string[],
  });
  readonly allQuotes = toSignal(this.store.select(selectAllQuotes), {
    initialValue: {} as Record<string, LiveQuote>,
  });
  readonly wsConnected = toSignal(this.store.select(selectWsConnected), {
    initialValue: false,
  });

  newSymbol = '';
  selectedSymbol = '';
  priceDirMap: Record<string, 1 | -1 | 0> = {};
  private prevPrices: Record<string, number> = {};
  private quotesSub?: Subscription;

  private isFinitePrice(value: number | null | undefined): value is number {
    return typeof value === 'number' && Number.isFinite(value);
  }

  formatPrice(value: number | null | undefined): string {
    if (!this.isFinitePrice(value)) {
      return '—';
    }

    return this.priceFormatter.format(value);
  }

  formatSpread(value: number | null | undefined): string {
    if (!this.isFinitePrice(value)) {
      return '—';
    }

    return this.spreadFormatter.format(value);
  }

  ngOnInit(): void {
    this.quotesSub = this.store.select(selectAllQuotes).subscribe((quotes) => {
      for (const [symbol, quote] of Object.entries(quotes)) {
        if (!quote) {
          continue;
        }
        const price = quote.lastPrice ?? quote.bidPrice;
        if (!this.isFinitePrice(price)) {
          continue;
        }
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
    const symbol = this.newSymbol.trim().toUpperCase();
    if (!symbol) {
      return;
    }
    this.store.dispatch(addWatchSymbol({ symbol }));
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
