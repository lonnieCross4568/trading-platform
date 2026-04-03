import { createReducer, on } from '@ngrx/store';
import { LiveQuote, LiveBar } from '../../shared/models/market-data.model';
import * as MarketDataActions from './market-data.actions';

export interface MarketDataState {
  watchSymbols: string[];
  quotes: Record<string, LiveQuote>;        // symbol → latest quote
  bars: Record<string, LiveBar[]>;          // symbol → recent bars (last 200)
  wsConnected: boolean;
}

const initialState: MarketDataState = {
  watchSymbols: ['AAPL', 'MSFT', 'NVDA', 'BTC/USD', 'ETH/USD'],  // default watchlist
  quotes: {},
  bars: {},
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
    ...state,
    watchSymbols: state.watchSymbols.filter((s) => s !== symbol.toUpperCase()),
    quotes: Object.fromEntries(Object.entries(state.quotes).filter(([k]) => k !== symbol)),
    bars: Object.fromEntries(Object.entries(state.bars).filter(([k]) => k !== symbol)),
  })),

  on(MarketDataActions.wsConnected, (state) => ({ ...state, wsConnected: true })),
  on(MarketDataActions.wsDisconnected, (state) => ({ ...state, wsConnected: false })),

  on(MarketDataActions.quoteReceived, (state, { quote }) => ({
    ...state,
    quotes: { ...state.quotes, [quote.symbol]: quote },
  })),

  on(MarketDataActions.barReceived, (state, { bar }) => {
    const existing = state.bars[bar.symbol] ?? [];
    const updated = [...existing, bar].slice(-MAX_BARS);
    return { ...state, bars: { ...state.bars, [bar.symbol]: updated } };
  }),

  on(MarketDataActions.barsLoaded, (state, { symbol, bars }) => ({
    ...state,
    bars: { ...state.bars, [symbol]: bars.slice(-MAX_BARS) },
  })),
);
