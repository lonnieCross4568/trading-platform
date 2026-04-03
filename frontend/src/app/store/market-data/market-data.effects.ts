import { Injectable, inject, OnDestroy, OnInit } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Actions, createEffect, ofType } from '@ngrx/effects';
import { Store } from '@ngrx/store';
import { EMPTY, Subscription, of } from 'rxjs';
import { tap, switchMap, withLatestFrom, map, catchError, filter } from 'rxjs/operators';
import { WebSocketService } from '../../core/services/websocket.service';
import { loginSuccess, loadCurrentUserSuccess, logout } from '../auth/auth.actions';
import { selectWatchSymbols } from './market-data.selectors';
import * as MarketDataActions from './market-data.actions';
import { LiveQuote, LiveBar } from '../../shared/models/market-data.model';
import { environment } from '../../../environments/environment';

@Injectable()
export class MarketDataEffects implements OnDestroy {
  private readonly actions$ = inject(Actions);
  private readonly store = inject(Store);
  private readonly ws = inject(WebSocketService);
  private readonly http = inject(HttpClient);
  private quoteSub: Subscription | null = null;
  private barSub: Subscription | null = null;
  private wsSub: Subscription | null = null;

  // Connect WebSocket when user logs in or session is restored
  connectOnAuth$ = createEffect(
    () =>
      this.actions$.pipe(
        ofType(loginSuccess, loadCurrentUserSuccess),
        tap(() => {
          this._listenForConnection(); // set up before connect() so we catch the 'connected' event
          this.ws.connect();
          this.store.dispatch(MarketDataActions.wsConnected());
        })
      ),
    { dispatch: false }
  );

  // Re-subscribe when watchlist changes
  watchlistChanged$ = createEffect(
    () =>
      this.actions$.pipe(
        ofType(MarketDataActions.addWatchSymbol, MarketDataActions.removeWatchSymbol),
        withLatestFrom(this.store.select(selectWatchSymbols)),
        tap(([, symbols]) => {
          this.ws.unsubscribe([
            'market.quote.*',
            'market.bar.*',
          ]);
          if (symbols.length > 0) {
            const channels = [
              ...symbols.map((s) => `market.quote.${s}`),
              ...symbols.map((s) => `market.bar.${s}`),
            ];
            this.ws.subscribe(channels);
          }
        })
      ),
    { dispatch: false }
  );

  // Load historical bars when a symbol is selected
  loadBars$ = createEffect(() =>
    this.actions$.pipe(
      ofType(MarketDataActions.loadBars),
      switchMap(({ symbol }) =>
        this.http
          .get<LiveBar[]>(`${environment.apiUrl}/v1/market-data/bars?symbol=${encodeURIComponent(symbol)}&timeframe=5Min&limit=100`)
          .pipe(
            map((bars) => MarketDataActions.barsLoaded({ symbol, bars })),
            catchError(() => EMPTY),
          )
      )
    )
  );

  // Disconnect on logout
  disconnectOnLogout$ = createEffect(
    () =>
      this.actions$.pipe(
        ofType(logout),
        tap(() => {
          this._unsubscribeStreams();
          this.wsSub?.unsubscribe();
          this.wsSub = null;
          this.ws.disconnect();
          this.store.dispatch(MarketDataActions.wsDisconnected());
        })
      ),
    { dispatch: false }
  );

  /**
   * Subscribe to ws.status$ so that every time the connection is established
   * (initial connect or reconnect), we re-send subscriptions and wire up
   * the RxJS message handlers. This is more robust than relying solely on
   * the auth action firing — reconnects after server restarts work automatically.
   */
  private _listenForConnection(): void {
    if (this.wsSub) return; // already listening

    this.wsSub = this.ws.status$.pipe(
      filter(status => status === 'connected'),
      withLatestFrom(this.store.select(selectWatchSymbols)),
    ).subscribe(([, symbols]) => {
      this._subscribeStreams(symbols);
    });
  }

  private _subscribeStreams(symbols: string[]): void {
    this._unsubscribeStreams();

    if (symbols.length === 0) return;

    const quoteChannels = symbols.map((s) => `market.quote.${s}`);
    const barChannels = symbols.map((s) => `market.bar.${s}`);
    this.ws.subscribe([...quoteChannels, ...barChannels]);

    this.quoteSub = this.ws.channel<Record<string, unknown>>('market.quote.*').subscribe((msg) => {
      const d = msg.data;
      const quote: LiveQuote = {
        symbol: d['symbol'] as string,
        bidPrice: Number(d['bid_price']),
        askPrice: Number(d['ask_price']),
        lastPrice: d['last_price'] != null ? Number(d['last_price']) : null,
        spread: Number(d['spread'] ?? 0),
        timestamp: msg.timestamp,
      };
      this.store.dispatch(MarketDataActions.quoteReceived({ quote }));
    });

    this.barSub = this.ws.channel<Record<string, unknown>>('market.bar.*').subscribe((msg) => {
      const d = msg.data;
      const bar: LiveBar = {
        symbol: d['symbol'] as string,
        interval: d['interval'] as string,
        open: Number(d['open']),
        high: Number(d['high']),
        low: Number(d['low']),
        close: Number(d['close']),
        volume: Number(d['volume']),
        timestamp: d['timestamp'] as string,
      };
      this.store.dispatch(MarketDataActions.barReceived({ bar }));
    });
  }

  private _unsubscribeStreams(): void {
    this.quoteSub?.unsubscribe();
    this.barSub?.unsubscribe();
    this.quoteSub = null;
    this.barSub = null;
  }

  ngOnDestroy(): void {
    this._unsubscribeStreams();
    this.wsSub?.unsubscribe();
  }
}
