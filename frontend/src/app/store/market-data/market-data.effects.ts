import { Injectable, inject, OnDestroy, OnInit } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Actions, createEffect, ofType } from '@ngrx/effects';
import { Store } from '@ngrx/store';
import { EMPTY, Subscription, of } from 'rxjs';
import { tap, switchMap, withLatestFrom, map, catchError, filter, bufferTime } from 'rxjs/operators';
import { WebSocketService, WsMessage } from '../../core/services/websocket.service';
import { ThemeService } from '../../core/services/theme.service';
import { WorkspaceSettingsService } from '../../core/services/workspace-settings.service';
import { loginSuccess, loadCurrentUserSuccess, logout } from '../auth/auth.actions';
import { selectWatchSymbols } from './market-data.selectors';
import * as MarketDataActions from './market-data.actions';
import { LiveQuote, LiveBar } from '../../shared/models/market-data.model';
import { environment } from '../../../environments/environment';

function toFiniteNumber(value: unknown, fallback = 0): number {
  const parsed = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function toFiniteNullableNumber(value: unknown): number | null {
  if (value == null || value === '') {
    return null;
  }
  const parsed = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

@Injectable()
export class MarketDataEffects implements OnDestroy {
  private readonly watchlistStorageKey = 'market_data_watch_symbols';
  private readonly actions$ = inject(Actions);
  private readonly store = inject(Store);
  private readonly ws = inject(WebSocketService);
  private readonly http = inject(HttpClient);
  private readonly themeService = inject(ThemeService);
  private readonly workspaceSettingsService = inject(WorkspaceSettingsService);
  private quoteSub: Subscription | null = null;
  private barSub: Subscription | null = null;
  private wsSub: Subscription | null = null;
  private activeFeedChannels: string[] = [];

  // Connect WebSocket when user logs in or session is restored
  connectOnAuth$ = createEffect(
    () =>
      this.actions$.pipe(
        ofType(loginSuccess, loadCurrentUserSuccess),
        tap(() => {
          this._ensureStreamListeners();
          this._listenForConnection(); // set up before connect() so we catch the 'connected' event
          this.ws.connect();
        })
      ),
    { dispatch: false }
  );

  loadWorkspacePreferences$ = createEffect(() =>
    this.actions$.pipe(
      ofType(loginSuccess, loadCurrentUserSuccess),
      switchMap(() =>
        this.workspaceSettingsService.getPreferences().pipe(
          tap((preferences) => this.themeService.setPreference(preferences.themePreference)),
          map((preferences) => MarketDataActions.hydrateWatchSymbols({ symbols: preferences.watchSymbols })),
          catchError(() => EMPTY),
        ),
      ),
    )
  );

  // Re-subscribe when watchlist changes
  watchlistChanged$ = createEffect(
    () =>
      this.actions$.pipe(
        ofType(
          MarketDataActions.addWatchSymbol,
          MarketDataActions.removeWatchSymbol,
          MarketDataActions.hydrateWatchSymbols,
        ),
        withLatestFrom(this.store.select(selectWatchSymbols)),
        tap(([, symbols]) => {
          this.persistWatchSymbols(symbols);
          this._syncFeedSubscriptions(symbols);
        }),
        switchMap(([, symbols]) =>
          this.workspaceSettingsService.updateWatchlist(symbols).pipe(
            catchError(() => EMPTY),
          ),
        ),
      ),
    { dispatch: false }
  );

  // Load historical bars when a symbol is selected
  loadBars$ = createEffect(() =>
    this.actions$.pipe(
      ofType(MarketDataActions.loadBars),
      switchMap(({ symbol, timeframe }) =>
        this.http
          .get<LiveBar[]>(
            `${environment.apiUrl}/v1/market-data/bars/${encodeURIComponent(symbol)}?timeframe=${encodeURIComponent(timeframe ?? '5Min')}&limit=100`
          )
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
          this._clearFeedSubscriptions();
          this._teardownStreamListeners();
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
      withLatestFrom(this.store.select(selectWatchSymbols)),
    ).subscribe(([status, symbols]) => {
      if (status === 'connected') {
        this.store.dispatch(MarketDataActions.wsConnected());
        this._syncFeedSubscriptions(symbols, true);
        return;
      }

      if (status === 'disconnected' || status === 'error') {
        this.store.dispatch(MarketDataActions.wsDisconnected());
      }
    });
  }

  private _ensureStreamListeners(): void {
    if (!this.quoteSub) {
      this.quoteSub = this.ws
        .channel<Record<string, unknown>>('market.quote.*', false)
        .pipe(bufferTime(250), filter((messages) => messages.length > 0))
        .subscribe((messages) => {
          const latestBySymbol = new Map<string, WsMessage<Record<string, unknown>>>();

          for (const message of messages) {
            const symbol = String(message.data['symbol'] ?? '').trim();
            if (!symbol) {
              continue;
            }
            latestBySymbol.set(symbol, message);
          }

          for (const message of latestBySymbol.values()) {
            const quote = this._toQuote(message);
            if (!quote) {
              continue;
            }
            this.store.dispatch(MarketDataActions.quoteReceived({ quote }));
          }
        });
    }

    if (!this.barSub) {
      this.barSub = this.ws
        .channel<Record<string, unknown>>('market.bar.*', false)
        .subscribe((message) => {
          const bar = this._toBar(message);
          if (!bar) {
            return;
          }
          this.store.dispatch(MarketDataActions.barReceived({ bar }));
        });
    }
  }

  private _teardownStreamListeners(): void {
    this.quoteSub?.unsubscribe();
    this.barSub?.unsubscribe();
    this.quoteSub = null;
    this.barSub = null;
  }

  private _syncFeedSubscriptions(symbols: string[], force = false): void {
    const nextChannels = this._buildFeedChannels(symbols);

    if (!force && this._sameChannelSet(this.activeFeedChannels, nextChannels)) {
      return;
    }

    this._clearFeedSubscriptions();
    this.activeFeedChannels = nextChannels;

    if (this.activeFeedChannels.length > 0) {
      this.ws.subscribe(this.activeFeedChannels);
    }
  }

  private _clearFeedSubscriptions(): void {
    if (this.activeFeedChannels.length > 0) {
      this.ws.unsubscribe(this.activeFeedChannels);
      this.activeFeedChannels = [];
    }
  }

  private _buildFeedChannels(symbols: string[]): string[] {
    return symbols.flatMap((symbol) => [`market.quote.${symbol}`, `market.bar.${symbol}`]);
  }

  private _sameChannelSet(left: string[], right: string[]): boolean {
    if (left.length !== right.length) {
      return false;
    }

    return left.every((channel, index) => channel === right[index]);
  }

  private persistWatchSymbols(symbols: string[]): void {
    if (typeof window === 'undefined' || !window.localStorage) {
      return;
    }

    try {
      window.localStorage.setItem(this.watchlistStorageKey, JSON.stringify(symbols));
    } catch {
      // Ignore storage failures and keep the in-memory watchlist usable.
    }
  }

  private _toQuote(msg: WsMessage<Record<string, unknown>>): LiveQuote | null {
    const d = msg.data;
    const bidPrice = toFiniteNumber(d['bid_price']);
    const askPrice = toFiniteNumber(d['ask_price']);
    const lastPrice = toFiniteNullableNumber(d['last_price']);
    const spread = d['spread'] != null
      ? toFiniteNumber(d['spread'])
      : Math.max(askPrice - bidPrice, 0);
    const symbol = String(d['symbol'] ?? '').trim();

    if (!symbol) {
      return null;
    }

    return {
      symbol,
      bidPrice,
      askPrice,
      lastPrice,
      spread,
      timestamp: String(msg.timestamp ?? new Date().toISOString()),
    };
  }

  private _toBar(msg: WsMessage<Record<string, unknown>>): LiveBar | null {
    const d = msg.data;
    const symbol = String(d['symbol'] ?? '').trim();
    const timestamp = String(d['timestamp'] ?? '');

    if (!symbol || !timestamp) {
      return null;
    }

    return {
      symbol,
      interval: String(d['interval'] ?? '5Min'),
      open: toFiniteNumber(d['open']),
      high: toFiniteNumber(d['high']),
      low: toFiniteNumber(d['low']),
      close: toFiniteNumber(d['close']),
      volume: toFiniteNumber(d['volume']),
      timestamp,
    };
  }

  ngOnDestroy(): void {
    this._clearFeedSubscriptions();
    this._teardownStreamListeners();
    this.wsSub?.unsubscribe();
  }
}
