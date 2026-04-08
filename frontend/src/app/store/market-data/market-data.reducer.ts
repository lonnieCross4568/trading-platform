import { createReducer, on } from '@ngrx/store';
import { LiveQuote, LiveBar } from '../../shared/models/market-data.model';
import * as MarketDataActions from './market-data.actions';

export interface MarketDataState {
  watchSymbols: string[];
  quotes: Record<string, LiveQuote>;        // symbol → latest quote
  bars: Record<string, LiveBar[]>;          // symbol → recent bars (last 200)
  barTimeframes: Record<string, string>;    // symbol → requested chart timeframe
  wsConnected: boolean;
}

const WATCHLIST_STORAGE_KEY = 'market_data_watch_symbols';
const DEFAULT_WATCH_SYMBOLS = ['AAPL', 'MSFT', 'NVDA', 'BTC/USD', 'ETH/USD'];

function normalizeWatchSymbols(value: unknown): string[] {
  if (!Array.isArray(value)) {
    return [];
  }

  const seen = new Set<string>();
  const normalized: string[] = [];
  for (const raw of value) {
    const symbol = String(raw ?? '').trim().toUpperCase();
    if (!symbol || seen.has(symbol)) {
      continue;
    }
    seen.add(symbol);
    normalized.push(symbol);
  }
  return normalized;
}

function loadInitialWatchSymbols(): string[] {
  if (typeof window === 'undefined' || !window.localStorage) {
    return [...DEFAULT_WATCH_SYMBOLS];
  }

  try {
    const raw = window.localStorage.getItem(WATCHLIST_STORAGE_KEY);
    if (raw == null) {
      return [...DEFAULT_WATCH_SYMBOLS];
    }
    return normalizeWatchSymbols(JSON.parse(raw));
  } catch {
    return [...DEFAULT_WATCH_SYMBOLS];
  }
}

const initialState: MarketDataState = {
  watchSymbols: loadInitialWatchSymbols(),
  quotes: {},
  bars: {},
  barTimeframes: {},
  wsConnected: false,
};

const MAX_BARS = 200;

export const marketDataReducer = createReducer(
  initialState,

  on(MarketDataActions.addWatchSymbol, (state, { symbol }) => ({
    ...state,
    watchSymbols: state.watchSymbols.includes(symbol)
      ? state.watchSymbols
      : [...state.watchSymbols, symbol.toUpperCase()],
  })),

  on(MarketDataActions.removeWatchSymbol, (state, { symbol }) => ({
    // Keep cleanup keyed to the normalized symbol stored in state.
    ...state,
    watchSymbols: state.watchSymbols.filter((s) => s !== symbol.toUpperCase()),
    quotes: Object.fromEntries(
      Object.entries(state.quotes).filter(([k]) => k !== symbol.toUpperCase())
    ),
    bars: Object.fromEntries(
      Object.entries(state.bars).filter(([k]) => k !== symbol.toUpperCase())
    ),
    barTimeframes: Object.fromEntries(
      Object.entries(state.barTimeframes).filter(([k]) => k !== symbol.toUpperCase())
    ),
  })),

  on(MarketDataActions.hydrateWatchSymbols, (state, { symbols }) => {
    const normalizedSymbols = normalizeWatchSymbols(symbols);
    const keep = new Set(normalizedSymbols);
    return {
      ...state,
      watchSymbols: normalizedSymbols,
      quotes: Object.fromEntries(
        Object.entries(state.quotes).filter(([k]) => keep.has(k))
      ),
      bars: Object.fromEntries(
        Object.entries(state.bars).filter(([k]) => keep.has(k))
      ),
      barTimeframes: Object.fromEntries(
        Object.entries(state.barTimeframes).filter(([k]) => keep.has(k))
      ),
    };
  }),

  on(MarketDataActions.wsConnected, (state) => ({ ...state, wsConnected: true })),
  on(MarketDataActions.wsDisconnected, (state) => ({ ...state, wsConnected: false })),

  on(MarketDataActions.quoteReceived, (state, { quote }) => ({
    ...state,
    quotes: { ...state.quotes, [quote.symbol]: quote },
  })),

  on(MarketDataActions.barReceived, (state, { bar }) => {
    const activeTimeframe = state.barTimeframes[bar.symbol] ?? '5Min';
    if (bar.interval !== activeTimeframe) {
      return state;
    }

    const existing = state.bars[bar.symbol] ?? [];
    const hasSameTimestamp =
      existing.length > 0 && existing[existing.length - 1].timestamp === bar.timestamp;
    const updated = hasSameTimestamp
      ? [...existing.slice(0, -1), bar].slice(-MAX_BARS)
      : [...existing, bar].slice(-MAX_BARS);
    return { ...state, bars: { ...state.bars, [bar.symbol]: updated } };
  }),

  on(MarketDataActions.loadBars, (state, { symbol, timeframe }) => ({
    ...state,
    barTimeframes: {
      ...state.barTimeframes,
      [symbol]: timeframe ?? '5Min',
    },
  })),

  on(MarketDataActions.barsLoaded, (state, { symbol, bars }) => ({
    ...state,
    bars: { ...state.bars, [symbol]: bars.slice(-MAX_BARS) },
  })),
);
