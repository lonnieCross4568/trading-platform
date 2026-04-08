import { createAction, props } from '@ngrx/store';
import { LiveQuote, LiveBar } from '../../shared/models/market-data.model';

export const addWatchSymbol = createAction(
  '[MarketData] Add Watch Symbol',
  props<{ symbol: string }>()
);
export const removeWatchSymbol = createAction(
  '[MarketData] Remove Watch Symbol',
  props<{ symbol: string }>()
);
export const hydrateWatchSymbols = createAction(
  '[MarketData] Hydrate Watch Symbols',
  props<{ symbols: string[] }>()
);

export const wsConnected = createAction('[MarketData] WS Connected');
export const wsDisconnected = createAction('[MarketData] WS Disconnected');

export const quoteReceived = createAction(
  '[MarketData] Quote Received',
  props<{ quote: LiveQuote }>()
);
export const barReceived = createAction(
  '[MarketData] Bar Received',
  props<{ bar: LiveBar }>()
);

export const loadBars = createAction(
  '[MarketData] Load Bars',
  props<{ symbol: string; timeframe?: string }>()
);

export const barsLoaded = createAction(
  '[MarketData] Bars Loaded',
  props<{ symbol: string; bars: LiveBar[] }>()
);
